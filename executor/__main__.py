"""CLI: apply a C8 plan on the cluster.

  python -m executor plans/ragl-20261011-01.json
  python -m executor plans/ragl-20261011-01.json --dry-run
  python -m executor plans/ragl-20261011-01.json --keep-checkpoint

Prints the timeline (--dry-run) or runs it live: starts training on every candidate node,
synchronizes t0, fires SIGTERM at t0+s_i per node, serializes the shared model pull in
staging_order, waits for every recalled node Ready, keeps the other candidates training until
--train-until, writes results/executor/<plan_id>/<run_id>/{summary.json,events.jsonl}.

A killed run (SIGTERM/SIGINT to this process) leaves no cordon, no ISVC, no lease: cleanup()
always runs before exit.
"""
from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from . import cleanup, leases
from .plan import load_inventory_nodes, load_plan
from .run import (ExecutionResult, launch, schedule_training_stop, stop_training,
                  wait_for_completion)
from .summary import build_summary, write_summary

EXPERIMENT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = EXPERIMENT_DIR / "scripts"
LOGS_DIR = EXPERIMENT_DIR / "logs"
RESULTS_DIR = EXPERIMENT_DIR / "results" / "executor"


class _State:
    """Shared between the main flow and the signal handler so cleanup can see what to undo."""
    result: ExecutionResult | None = None
    isvc_names: dict[str, str] = {}
    leased_nodes: list[str] = []
    cleaned_up: bool = False


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _do_cleanup(state: _State) -> None:
    if state.cleaned_up:
        return
    state.cleaned_up = True
    if state.result:
        state.result.cancel_recall_timers()
    nodes_touched = list(state.result.nodes.keys()) if state.result else []
    for node, nr in (state.result.nodes.items() if state.result else []):
        if nr.proc and nr.proc.poll() is None:
            _log(f"cleanup: terminating phase2-handoff.sh for {node}")
            nr.proc.terminate()
    # Give terminate() a moment to land, then force anything still alive. Polling .poll()
    # instead of .wait() here too: this can run nested inside wait_for_completion()'s own
    # polling loop (same thread, signal handler), and .wait() takes a lock that loop might
    # already hold, which would self-deadlock (see wait_for_completion()'s docstring).
    deadline = time.time() + 10
    for node, nr in (state.result.nodes.items() if state.result else []):
        while nr.proc and nr.proc.poll() is None and time.time() < deadline:
            time.sleep(0.2)
        if nr.proc and nr.proc.poll() is None:
            _log(f"cleanup: force-killing phase2-handoff.sh for {node} (terminate timed out)")
            nr.proc.kill()
    cleanup.cleanup(nodes_touched, list(state.isvc_names.values()), state.leased_nodes, _log)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m executor", description=__doc__)
    ap.add_argument("plan_path", help="plans/<plan_id>.json (CONTRACTS.md C8)")
    ap.add_argument("--inventory", default=str(EXPERIMENT_DIR / "gpu-inventory.yaml"))
    ap.add_argument("--isvc-prefix", default=None,
                     help="default: ragl-<model>-<policy>")
    ap.add_argument("--keep-checkpoint", action="store_true",
                     help="don't delete S3 checkpoint prefixes on exit (default: delete, bug #27)")
    ap.add_argument("--train-until", choices=("horizon", "deadline"), default="horizon",
                     help="when non-recalled candidates stop training: t0 + H (the plan's U "
                          "assumes this) or t0 + d_t (shorter runs). The run itself still waits "
                          "for every recalled node.")
    ap.add_argument("--serve-until", choices=("ready", "horizon"), default="ready",
                     help="when the ISVCs are deleted: once every recalled node is ready "
                          "(default) or at t0 + H, so a request driver can load them (T10)")
    ap.add_argument("--serve-grace", type=float, default=0.0,
                     help="with --serve-until horizon: keep the ISVCs this many s past H, so "
                          "requests that arrived before H can finish")
    ap.add_argument("--run-id", default=None,
                     help="default: UTC timestamp. Output goes to results/executor/<plan_id>/<run_id>/; "
                          "the file t0 there holds the t0 wall-clock epoch (s) once t0 is fixed")
    ap.add_argument("--dry-run", action="store_true",
                     help="print the timeline without touching the cluster")
    ap.add_argument("--skip-lease-check", action="store_true",
                     help="for local testing without a real cluster; never use live")
    args = ap.parse_args(argv)

    plan = load_plan(args.plan_path)
    nodes = load_inventory_nodes(args.inventory)

    if not plan.feasible:
        _log(f"plan {plan.plan_id} feasible=false, fallback={plan.fallback!r} "
             f"(notes={plan.raw.get('notes')}) — still runnable per CONTRACTS.md C8")

    missing = [n for n in plan.candidate_nodes if n not in nodes]
    if missing:
        _log(f"ERROR: candidate nodes not in inventory: {missing}")
        return 1

    isvc_prefix = args.isvc_prefix or f"ragl-{plan.model}-{plan.policy}"
    isvc_names = {n: f"{isvc_prefix}-{n.replace('serving-worker-', '')}" for n in plan.recall_set}

    state = _State()
    state.isvc_names = isvc_names

    if args.dry_run:
        _log(f"DRY RUN — plan {plan.plan_id} ({plan.policy}), model={plan.model}")
        _log(f"  recall_set:     {plan.recall_set}")
        _log(f"  staging_order:  {plan.staging_order}")
        _log(f"  stop_times_s:   {plan.stop_times_s}")
        _log(f"  isvc names:     {isvc_names}")
        non_recalled = [n for n in plan.candidate_nodes if n not in plan.recall_set]
        if non_recalled:
            _log(f"  train only (candidate, not recalled; until {args.train_until}): {non_recalled}")
        plans_run_dir = Path("/tmp") / f"ragl-executor-dryrun-{plan.plan_id}"
        launch(plan, nodes, SCRIPTS_DIR, LOGS_DIR, plans_run_dir, isvc_prefix,
               args.keep_checkpoint, _log, dry_run=True)
        return 0

    def _handle_signal(signum, frame):
        _log(f"received signal {signum}, cleaning up...")
        _do_cleanup(state)
        sys.exit(130 if signum == signal.SIGINT else 143)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    context = cleanup.CONTEXT
    if not args.skip_lease_check:
        leases.check_free(context, plan.candidate_nodes)
    try:
        state.leased_nodes = leases.take(context, plan.candidate_nodes) \
            if not args.skip_lease_check else []

        run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out_dir = RESULTS_DIR / plan.plan_id / run_id
        plans_run_dir = out_dir / "gates"
        _log(f"run {plan.plan_id}/{run_id}")
        # Registered before launch() blocks on the steady-state barrier, so a signal during
        # that wait still sees every already-spawned phase2-handoff.sh process (see launch()'s
        # docstring note on `result`).
        result = ExecutionResult(plan_id=plan.plan_id, t0_wall=0.0)
        state.result = result
        launch(plan, nodes, SCRIPTS_DIR, LOGS_DIR, plans_run_dir, isvc_prefix,
               args.keep_checkpoint, _log, dry_run=False, result=result, run_id=run_id)

        if result.errors:
            _log(f"ERRORS before t0 was fixed: {result.errors}")
            return 1
        (out_dir / "t0").write_text(f"{result.t0_wall:.6f}\n")

        inp = plan.raw["inputs"]
        span = inp.get("horizon_s") or 2 * inp["deadline_s"]
        if args.train_until == "deadline":
            span = inp["deadline_s"]
        schedule_training_stop(result, result.t0_wall + span, _log)
        wait_for_completion(plan, result, _log)
        stop_training(result, result.t0_wall + span, _log)
        if args.serve_until == "horizon":
            hold = (result.t0_wall + (inp.get("horizon_s") or 2 * inp["deadline_s"])
                    + args.serve_grace - time.time())
            if hold > 0:
                _log(f"serving until the horizon: ISVCs stay up {hold:.0f}s more")
                time.sleep(hold)

        t0_epoch_ns = int(result.t0_wall * 1e9)
        summary = build_summary(plan, result, LOGS_DIR, t0_epoch_ns)
        summary["run_id"] = run_id
        path = write_summary(summary, out_dir, result.events)
        _log(f"summary written: {path}")
        for node, info in summary["nodes"].items():
            if info["recalled"]:
                _log(f"  {node}: predicted={info['predicted_ready_s']} measured={info['measured_ready_s']} "
                     f"lock_wait={info['lock_wait_s']} deadline_met={info['deadline_met']}")
            else:
                _log(f"  {node}: trained {info['trained_s']} s after t0 (not recalled)")
        _log(f"  capacity at deadline: measured {summary['capacity_at_deadline_rps']} / "
             f"predicted {summary['predicted_capacity_at_deadline_rps']} rps, target "
             f"{summary['target_capacity_rps']}")

        return 0 if result.all_ready else 1
    finally:
        _do_cleanup(state)


if __name__ == "__main__":
    sys.exit(main())
