"""Core orchestration: start training everywhere, synchronize t0, fire recalls at s_i,
serialize staging in pi order, bring every recalled node to Ready.

Timeline (main.tex sec:execution, sec:contention, eq:forward):
  1. phase2-handoff.sh --recall-barrier <own dir per node> starts training on every recalled
     node and blocks each one at its own barrier once it reaches steady state (first
     throughput log line). A *separate* barrier dir per node, not one shared dir, is what
     lets the executor release each node at its own s_i instead of all at once (the barrier
     primitive itself only supports one shared release gate; see T09-executor.md Steps).
  2. Once every recalled node's `<node>.ready` file exists, t0 is fixed.
  3. For each node, a timer thread touches `<node-dir>/go` at t0 + s_i. The barrier releases
     and phase2-handoff.sh immediately sends SIGTERM (recall_signal) — this is the moment
     s_i is measured from in the plan.
  4. --stage-after / --stage-done chain the nodes in pi (staging_order): node k's ISVC apply
     waits for node pi[k-1]'s model pull to finish. The first node's gate is pre-satisfied.
  5. Candidates outside recall_set train too (P0.6 choice B1, T09 Goal): they run the same
     phase2-handoff.sh behind a barrier that is never released, so their trainer runs from t0
     until the executor stops them (stop_training()) — the plan's retained work U assumes
     they keep training to H. Terminating that process is the expected end, not an error:
     its EXIT trap removes the trainer and uncordons, and no ISVC is ever applied.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .plan import NodeInfo, Plan

STEADY_TIMEOUT_S = 600  # trainer start -> first throughput line; phase2-handoff.sh's STEADY_TIMEOUT
                        # also bounds its barrier wait, so each child gets this plus how long
                        # it will sit at the barrier (s_i, or the whole episode for trainers).


class WallTimer(threading.Thread):
    """Run `fn` once time.time() reaches `at_wall`. Not threading.Timer: that waits on the
    monotonic clock, which on the WSL2 operator runs ~8% slow against wall/NTP time (bug #32),
    so a recall planned at t0+188 s fired at t0+202 s. The wall clock tracks the GPU nodes'
    NTP clocks within ~0.5-2.6 s (WSL steps it every ~35 s), so that is the recall error bound.
    Same interface as threading.Timer: daemon, cancel(), finished."""

    def __init__(self, at_wall: float, fn):
        super().__init__(daemon=True)
        self.at_wall, self.fn, self.finished = at_wall, fn, threading.Event()

    def cancel(self) -> None:
        self.finished.set()

    def run(self) -> None:
        while not self.finished.is_set():
            left = self.at_wall - time.time()
            if left <= 0:
                self.fn()
                break
            self.finished.wait(min(left, 0.05))
        self.finished.set()


@dataclass
class NodeRun:
    node: str
    op_id: str
    proc: subprocess.Popen | None = None
    log_path: Path | None = None
    barrier_dir: Path | None = None
    stage_after: Path | None = None   # gate file this node waits on before ISVC apply
    stage_done: Path | None = None    # gate file this node touches when its pull completes
    returncode: int | None = None
    started_wall_s: float = 0.0
    recalled: bool = True             # False: trainer-only candidate (never released)
    stopped_wall_s: float | None = None


@dataclass
class ExecutionResult:
    plan_id: str
    t0_wall: float
    nodes: dict[str, NodeRun] = field(default_factory=dict)
    non_recalled: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)   # executor-side events (summary.py)
    all_ready: bool = False
    errors: dict[str, str] = field(default_factory=dict)
    recall_timers: list[WallTimer] = field(default_factory=list)

    def cancel_recall_timers(self) -> None:
        for t in self.recall_timers:
            t.cancel()


    def event(self, kind: str, node: str | None = None, **meta) -> None:
        self.events.append({"event": kind, "node": node, "wall_ns": time.time_ns(), **meta})


def _phase2_cmd(script: Path, node: str, op_id: str, gpu_id: str, isvc: str,
                 barrier_dir: Path | None, stage_after: Path | None, stage_done: Path | None,
                 keep_checkpoint: bool, setup: dict) -> list[str]:
    cmd = [str(script), "--node", node, "--op-id", op_id, "--gpu-id", gpu_id,
           "--isvc-name", isvc]
    # the plan's own setup, so the run uses the profiles it was planned on (C3 v2 labels)
    for flag, key in (("--model", "model"), ("--runtime", "runtime"), ("--train-batch", "train_batch")):
        if setup.get(key) is not None:
            cmd += [flag, str(setup[key])]
    if barrier_dir is not None:
        cmd += ["--recall-barrier", str(barrier_dir)]
    if stage_after is not None:
        cmd += ["--stage-after", str(stage_after)]
    if stage_done is not None:
        cmd += ["--stage-done", str(stage_done)]
    if keep_checkpoint:
        cmd += ["--keep-checkpoint"]
    return cmd


def launch(plan: Plan, nodes: dict[str, NodeInfo], scripts_dir: Path, logs_dir: Path,
           plans_run_dir: Path, isvc_prefix: str, keep_checkpoint: bool,
           log, dry_run: bool, result: ExecutionResult | None = None,
           run_id: str | None = None) -> ExecutionResult:
    # `result` may be supplied by the caller (and registered for cleanup) *before* this call,
    # so a signal arriving while we're still inside the barrier-wait loop below can still see
    # every already-spawned phase2-handoff.sh process and clean it up — without this, a kill
    # during that window would leak a live trainer/cordon/ISVC with nothing tracking it.
    phase2 = scripts_dir / "phase2-handoff.sh"
    logs_dir.mkdir(parents=True, exist_ok=True)
    # A reused gates dir still holds the last run's `go` / `.ready` / stage-done files, which
    # release every barrier and staging gate at once (seen live 2026-10-20). Always fresh.
    if not dry_run:
        plans_run_dir.mkdir(parents=True, exist_ok=False)

    if result is None:
        result = ExecutionResult(plan_id=plan.plan_id, t0_wall=0.0)

    # One barrier dir per candidate; staging gates chained in pi = staging_order (not the
    # sorted recall_set: node k waits on pi[k-1]'s stage-done file).
    order = list(plan.staging_order)
    gate = {n: plans_run_dir / f"stage-done.{n}.touch" for n in order}
    setup = plan.raw["inputs"]
    episode_s = float(setup.get("horizon_s") or 2 * setup["deadline_s"])

    for node in order + [n for n in plan.candidate_nodes if n not in plan.recall_set]:
        info = nodes[node]
        recalled = node in plan.recall_set
        short = node.replace("serving-worker-", "")
        # run_id keeps repeated executions of one plan apart: C7 logs append per op_id
        base = f"{plan.plan_id}-{run_id}" if run_id else plan.plan_id
        op_id = f"{base}__{short}" + ("" if recalled else "__train")
        barrier_dir = plans_run_dir / f"barrier.{node}"
        barrier_dir.mkdir(parents=True, exist_ok=True)
        k = order.index(node) if recalled else -1
        stage_after = gate[order[k - 1]] if k > 0 else None
        stage_done = gate[node] if recalled else None
        isvc = f"{isvc_prefix}-{short}"
        nr = NodeRun(node=node, op_id=op_id, log_path=logs_dir / f"{op_id}.exec.log",
                     barrier_dir=barrier_dir, stage_after=stage_after, stage_done=stage_done,
                     recalled=recalled)
        result.nodes[node] = nr
        cmd = _phase2_cmd(phase2, node, op_id, info.gpu_id, isvc, barrier_dir,
                           stage_after, stage_done, keep_checkpoint, setup)
        hold = plan.stop_times_s[node] if recalled else episode_s
        if recalled:
            log(f"launch[{node}]: {' '.join(cmd)}")
        else:
            result.non_recalled.append(node)
            log(f"train[{node}] (candidate, not recalled; trains until stopped): {' '.join(cmd)}")
        if dry_run:
            continue
        env = {**os.environ, "STEADY_TIMEOUT": str(int(STEADY_TIMEOUT_S + hold + 120))}
        logf = open(nr.log_path, "w")
        nr.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        nr.started_wall_s = time.time()

    if dry_run:
        return result

    # ── Wait for every candidate to reach its own barrier (steady state) ───────────────
    log("waiting for all candidates to reach steady state (barrier)...")
    deadline = time.time() + STEADY_TIMEOUT_S
    pending = set(result.nodes)
    while pending and time.time() < deadline:
        for node in list(pending):
            nr = result.nodes[node]
            if nr.proc.poll() is not None:
                result.errors[node] = f"phase2-handoff.sh exited {nr.proc.returncode} " \
                                       f"before reaching steady state (see {nr.log_path})"
                pending.discard(node)
                continue
            if (nr.barrier_dir / f"{node}.ready").exists():
                pending.discard(node)
        if pending:
            time.sleep(0.5)
    if pending:
        for node in pending:
            result.errors[node] = "did not reach steady-state barrier within timeout"

    if result.errors:
        return result  # t0 never fixed — caller aborts and cleans up

    result.t0_wall = time.time()
    result.event("t0")
    log(f"t0 fixed at {result.t0_wall:.3f} (wall clock) — all {len(result.nodes)} "
        f"candidate(s) at steady state")

    # ── Fire each node's recall at t0 + s_i via its own barrier release ─────────────────
    # Daemon so a killed executor process can exit immediately rather than waiting out the
    # longest s_i (up to ~deadline_s); also cancelled explicitly by cleanup() so a killed run
    # never touches a barrier file after the executor has started tearing the plan down.
    for node in plan.recall_set:
        s_i = plan.stop_times_s[node]
        nr = result.nodes[node]
        t = WallTimer(result.t0_wall + s_i, lambda nr=nr, node=node, s_i=s_i: (
            log(f"t0+{s_i:.3f}s: releasing recall barrier for {node}"),
            result.event("recall_released", node, planned_s=s_i),
            (nr.barrier_dir / "go").touch(),
        ))
        t.start()
        result.recall_timers.append(t)

    return result


def wait_for_completion(plan: Plan, result: ExecutionResult, log) -> None:
    """Block until every recalled node's phase2-handoff.sh process exits (trainer-only
    candidates keep running; stop_training() ends them). Also records when each staging gate
    opened, so summary.py can split the lock wait out of p_i.

    Polls with a short timeout rather than one uninterruptible Popen.wait(): subprocess's
    wait() takes a non-reentrant lock on the Popen object, so if a signal handler on this
    same thread ever called .wait() again on a process this loop is already blocked waiting
    on, the two calls would deadlock against each other (self-deadlock on the same thread)
    until the handler's own wait(timeout=...) gave up. Polling means this thread is never
    stuck inside an uninterruptible call in the first place.
    """
    pending = {n: nr for n, nr in result.nodes.items() if nr.recalled}
    gates = {n: nr.stage_after for n, nr in pending.items() if nr.stage_after is not None}
    while pending:
        for node, g in list(gates.items()):
            if g.exists():
                result.event("staging_gate_open", node, gate=g.name)
                del gates[node]
        for node in list(pending):
            nr = pending[node]
            if nr.proc is None:
                del pending[node]
                continue
            try:
                nr.returncode = nr.proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                continue
            status = "ok" if nr.returncode == 0 else f"FAILED (exit {nr.returncode})"
            log(f"{node}: phase2-handoff.sh {status} — log: {nr.log_path}")
            if nr.returncode != 0:
                result.errors.setdefault(node, f"phase2-handoff.sh exited {nr.returncode}")
            del pending[node]
    result.all_ready = not result.errors


def _stop_trainers(result: ExecutionResult, log) -> None:
    for nr in result.nodes.values():
        if not nr.recalled and nr.proc and nr.proc.poll() is None:
            nr.stopped_wall_s = time.time()
            result.event("training_stopped", nr.node)
            log(f"stopping trainer on {nr.node} (t0+{nr.stopped_wall_s - result.t0_wall:.1f}s)")
            nr.proc.terminate()


def schedule_training_stop(result: ExecutionResult, at_wall: float, log) -> None:
    """SIGTERM trainer-only candidates at `at_wall` (t0 + H or t0 + d_t), on the wall clock and
    independent of how long the recalled nodes take, so trained time = the planned span."""
    t = WallTimer(at_wall, lambda: _stop_trainers(result, log))
    t.start()
    result.recall_timers.append(t)


def stop_training(result: ExecutionResult, until_wall: float, log) -> None:
    """Wait until `until_wall` (the scheduled stop), stop any trainer still running, and reap
    them. Their phase2-handoff.sh is still at the barrier, so its EXIT trap only removes the
    trainer and uncordons; exit 143 here is the expected end, not an error."""
    trainers = [nr for nr in result.nodes.values() if not nr.recalled and nr.proc]
    if not trainers:
        return
    wait = until_wall - time.time()
    if wait > 0:
        log(f"trainers {[nr.node for nr in trainers]} keep training {wait:.0f}s more")
        time.sleep(wait)
    _stop_trainers(result, log)
    end = time.time() + 60
    for nr in trainers:
        while nr.proc.poll() is None and time.time() < end:
            time.sleep(0.2)
        nr.returncode = nr.proc.poll()
        if nr.stopped_wall_s is None:  # died on its own before the stop
            result.errors.setdefault(nr.node, f"trainer-only phase2-handoff.sh exited "
                                                f"{nr.returncode} before the stop")
        log(f"{nr.node}: trainer stopped (exit {nr.returncode}) — log: {nr.log_path}")
