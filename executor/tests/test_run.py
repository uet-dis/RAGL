from pathlib import Path

from executor.plan import load_inventory_nodes, load_plan
from executor.run import ExecutionResult, launch
from .test_plan import FIX
from .test_plan import write_plan


def test_launch_dry_run_chains_staging_gates(tmp_path):
    plan = load_plan(write_plan(tmp_path))
    nodes = load_inventory_nodes(str(Path(FIX) / "inventory.yaml"))
    logged = []
    result = launch(plan, nodes, scripts_dir=tmp_path, logs_dir=tmp_path / "logs",
                     plans_run_dir=tmp_path / "run", isvc_prefix="ragl-distilgpt2-ragl",
                     keep_checkpoint=False, log=logged.append, dry_run=True)

    # First node in staging_order has no --stage-after; second node gates on the first's
    # stage-done file (eq:forward serial pull order, main.tex l.468).
    first_cmd = next(l for l in logged if "gpu-1" in l and "launch" in l)
    second_cmd = next(l for l in logged if "gpu-3" in l and "launch" in l)
    assert "--stage-after" not in first_cmd
    assert "--stage-done" in first_cmd
    assert "--stage-after" in second_cmd
    # the stage-after path in node 2's command must be node 1's stage-done path
    done_path = first_cmd.split("--stage-done ")[1].split()[0]
    after_path = second_cmd.split("--stage-after ")[1].split()[0]
    assert done_path == after_path

    assert result.non_recalled == ["serving-worker-gpu-2"]


def test_launch_dry_run_isvc_names_unique_per_node(tmp_path):
    plan = load_plan(write_plan(tmp_path))
    nodes = load_inventory_nodes(str(Path(FIX) / "inventory.yaml"))
    logged = []
    launch(plan, nodes, scripts_dir=tmp_path, logs_dir=tmp_path / "logs",
           plans_run_dir=tmp_path / "run", isvc_prefix="ragl-distilgpt2-ragl",
           keep_checkpoint=False, log=logged.append, dry_run=True)
    gpu1_line = next(l for l in logged if "launch[serving-worker-gpu-1]" in l)
    gpu3_line = next(l for l in logged if "launch[serving-worker-gpu-3]" in l)
    assert "ragl-distilgpt2-ragl-gpu-1" in gpu1_line
    assert "ragl-distilgpt2-ragl-gpu-3" in gpu3_line


def test_recall_timers_are_daemon_and_cancellable(tmp_path, monkeypatch):
    # Regression for the bug this caught live: non-daemon, uncancelled timers kept the
    # executor process alive (and could still touch a barrier file) long after a kill.
    plan = load_plan(write_plan(tmp_path, stop_times_s={"serving-worker-gpu-1": 999.0,
                                                          "serving-worker-gpu-3": 999.0}))
    nodes = load_inventory_nodes(str(Path(FIX) / "inventory.yaml"))

    # Fake phase2-handoff.sh: touches its own barrier .ready immediately, no sleep.
    fake = tmp_path / "scripts"
    fake.mkdir()
    script = fake / "phase2-handoff.sh"
    script.write_text(
        "#!/usr/bin/env bash\nset -e\n"
        'args=("$@"); barrier=""; node=""\n'
        'for ((i=0;i<${#args[@]};i++)); do '
        '[[ "${args[i]}" == --recall-barrier ]] && barrier="${args[i+1]}"; '
        '[[ "${args[i]}" == --node ]] && node="${args[i+1]}"; done\n'
        'mkdir -p "$barrier"; touch "$barrier/$node.ready"\n'
        'sleep 60\n'
    )
    script.chmod(0o755)

    result = ExecutionResult(plan_id=plan.plan_id, t0_wall=0.0)
    launch(plan, nodes, fake, tmp_path / "logs", tmp_path / "run", "ragl-distilgpt2-ragl",
           False, print, dry_run=False, result=result)

    assert len(result.recall_timers) == 2
    assert all(t.daemon for t in result.recall_timers)
    result.cancel_recall_timers()
    assert all(not t.is_alive() or t.finished.is_set() for t in result.recall_timers)

    for nr in result.nodes.values():
        nr.proc.kill()
        nr.proc.wait()


def test_gates_follow_staging_order_not_recall_set(tmp_path):
    # pi = (gpu-3, gpu-1) while recall_set is sorted (gpu-1, gpu-3): gpu-1 must wait on
    # gpu-3's gate, gpu-3 on none. Indexing gates by recall_set position deadlocked gpu-3.
    plan = load_plan(write_plan(tmp_path, staging_order=["serving-worker-gpu-3",
                                                          "serving-worker-gpu-1"]))
    nodes = load_inventory_nodes(str(Path(FIX) / "inventory.yaml"))
    res = launch(plan, nodes, tmp_path, tmp_path / "logs", tmp_path / "run", "x",
                 False, lambda m: None, dry_run=True)
    g1, g3 = res.nodes["serving-worker-gpu-1"], res.nodes["serving-worker-gpu-3"]
    assert g3.stage_after is None
    assert g1.stage_after == g3.stage_done
    assert g1.stage_done != g1.stage_after


def test_non_recalled_candidate_trains_without_gates(tmp_path):
    plan = load_plan(write_plan(tmp_path))
    nodes = load_inventory_nodes(str(Path(FIX) / "inventory.yaml"))
    logged = []
    res = launch(plan, nodes, tmp_path, tmp_path / "logs", tmp_path / "run", "x",
                 False, logged.append, dry_run=True)
    g2 = res.nodes["serving-worker-gpu-2"]
    assert not g2.recalled and g2.stage_after is None and g2.stage_done is None
    line = next(l for l in logged if l.startswith("train[serving-worker-gpu-2]"))
    assert "--recall-barrier" in line and "--stage-" not in line
    assert g2.op_id.endswith("__train")


def test_plan_setup_passed_to_phase2(tmp_path):
    plan = load_plan(write_plan(tmp_path))
    plan.raw["inputs"].update(runtime="vllm", train_batch=32, model="qwen25-3b")
    nodes = load_inventory_nodes(str(Path(FIX) / "inventory.yaml"))
    logged = []
    launch(plan, nodes, tmp_path, tmp_path / "logs", tmp_path / "run", "x",
           False, logged.append, dry_run=True)
    line = next(l for l in logged if "launch[serving-worker-gpu-1]" in l)
    assert "--model qwen25-3b" in line and "--runtime vllm" in line and "--train-batch 32" in line


def test_wall_timer_fires_on_wall_clock(monkeypatch):
    import time as _t
    from executor import run as R
    fired = []
    fake = [1000.0]
    monkeypatch.setattr(R.time, "time", lambda: fake[0])
    t = R.WallTimer(1010.0, lambda: fired.append(fake[0]))
    t.start()
    _t.sleep(0.15)
    assert not fired
    fake[0] = 1010.0  # wall jumps (WSL step) — must fire without waiting on monotonic time
    t.join(1.0)
    assert fired == [1010.0] and t.finished.is_set()


def test_run_id_in_op_ids(tmp_path):
    plan = load_plan(write_plan(tmp_path))
    nodes = load_inventory_nodes(str(Path(FIX) / "inventory.yaml"))
    res = launch(plan, nodes, tmp_path, tmp_path / "logs", tmp_path / "run", "x",
                 False, lambda m: None, dry_run=True, run_id="20261020T000000Z")
    assert res.nodes["serving-worker-gpu-1"].op_id == "ragl-20261011-01-20261020T000000Z__gpu-1"


def test_live_launch_refuses_reused_gates_dir(tmp_path):
    import pytest
    plan = load_plan(write_plan(tmp_path))
    nodes = load_inventory_nodes(str(Path(FIX) / "inventory.yaml"))
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        launch(plan, nodes, tmp_path, tmp_path / "logs", tmp_path / "run", "x",
               False, lambda m: None, dry_run=False)
