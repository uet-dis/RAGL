import math
import os

import pytest

from planner.loader import load_problem, stage_stat

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")
EXP = os.path.dirname(os.path.dirname(HERE))  # RAGL/experiment


def load(**kw):
    args = dict(inventory="inventory.yaml", model="tiny", precision="fp32", workload="w1",
                demand=2.0, deadline=100.0, base_dir=FIX)
    args.update(kw)
    dirs = args.pop("dirs", ["profiles/H", "profiles/M"])
    return load_problem(dirs, **args)


def test_stage_stat():
    assert stage_stat([3, 1, 2], "median") == 2
    assert stage_stat([1, 2, 3, 4], "median") == 2.5
    assert stage_stat([5, 1, 4, 2, 3], "p90") == 5        # ceil(4.5)=5th
    assert stage_stat(list(range(1, 11)), "p90") == 9     # ceil(9)=9th
    assert stage_stat([2, 4, 6], "p50") == 4
    assert stage_stat([1, 9, 3], "max") == 9
    with pytest.raises(ValueError):
        stage_stat([1], "mean")
    with pytest.raises(ValueError):
        stage_stat([], "median")


def test_warm_median_and_basics():
    pr = load()
    assert [c.node for c in pr.candidates] == ["node-a", "node-b", "node-c"]  # sorted, serve-only dropped
    assert pr.horizon == 200.0
    c = pr.by_node()
    a, b, m = c["node-a"], c["node-b"], c["node-c"]
    assert (a.p, a.b, a.w) == pytest.approx((3.0, 0.3, 30.0))   # concurrency-2 row ignored
    assert (m.p, m.b, m.w) == pytest.approx((4.0, 0.4, 40.0))   # empty b cell skipped
    assert a.gpu_class == "H" and m.gpu_class == "M"
    assert a.mu == 1.5           # node-specific median
    assert b.mu == 2.0           # class median over [1, 2, 4]
    assert m.mu == 3.0
    assert a.v == b.v == 300.0   # median of all training rows
    assert m.v == 100.0
    assert all(x.cache_state == "warm" for x in pr.candidates)
    assert pr.meta["sources"]["node-a"]["readiness_rows"] == 5
    for k in ("profiles", "workload_id", "model", "precision", "stat", "cache_state",
              "time_factor", "excluded", "fallbacks", "sources"):
        assert k in pr.meta


def test_class_fallback_for_warm():
    pr = load()
    b = pr.by_node()["node-b"]
    assert (b.p, b.b, b.w) == pytest.approx((3.0, 0.3, 30.0))   # node-a's warm rows (class)
    assert any("readiness" in s for s in pr.meta["fallbacks"]["node-b"])
    assert "node-a" not in pr.meta["fallbacks"]


def test_p90():
    c = load(stat="p90").by_node()
    assert (c["node-a"].p, c["node-a"].b, c["node-a"].w) == pytest.approx((5.0, 0.5, 50.0))
    assert c["node-c"].p == pytest.approx(6.0)


def test_cold_and_per_node_cache_state():
    c = load(cache_state="cold").by_node()
    assert c["node-a"].p == pytest.approx(9.0)
    assert c["node-b"].p == pytest.approx(7.0)
    assert c["node-c"].p == pytest.approx(8.0)
    assert c["node-a"].cache_state == "cold"
    c = load(cache_state={"node-a": "cold"}).by_node()
    assert c["node-a"].p == pytest.approx(9.0) and c["node-a"].cache_state == "cold"
    assert c["node-c"].p == pytest.approx(4.0) and c["node-c"].cache_state == "warm"


def test_time_factor():
    c = load(time_factor=1.5).by_node()["node-a"]
    assert (c.p, c.b, c.w) == pytest.approx((4.5, 0.45, 45.0))


def test_train_model_filter():
    assert load(train_model="trainer").by_node()["node-a"].v == 250.0


def test_chi0_exclusion():
    pr = load(model="big")
    assert [c.node for c in pr.candidates] == ["node-a", "node-b"]
    assert "node-c" in pr.meta["excluded"]
    assert "out of memory" in pr.meta["excluded"]["node-c"]
    assert pr.by_node()["node-a"].mu == 0.5


def test_protect_expiry_nodes_filter():
    pr = load(protect={"node-a": 10.0}, expiry={"node-c": 50.0}, horizon=120.0)
    c = pr.by_node()
    assert c["node-a"].s_lo == 10.0 and c["node-b"].s_lo == 0.0
    assert c["node-c"].s_hi == 50.0 and math.isinf(c["node-a"].s_hi)
    assert pr.s_hi(c["node-a"]) == 120.0
    pr = load(nodes=["node-c"])
    assert [x.node for x in pr.candidates] == ["node-c"]


def test_missing_profile_dir_skips_class():
    pr = load(dirs=["profiles/H"])
    assert [c.node for c in pr.candidates] == ["node-a", "node-b"]


def test_missing_mu_raises():
    with pytest.raises(ValueError, match="mu_at_slo_rps"):
        load(precision="fp16")          # H has fp16 rows, M does not
    with pytest.raises(ValueError, match="mu_at_slo_rps"):
        load(workload="w9")


def _labeled_fixture(tmp_path, labels):
    """Copy the fixtures, giving node-a's H readiness rows (model, runtime, train_batch) labels."""
    import csv
    import shutil
    dst = tmp_path / "fx"
    shutil.copytree(FIX, dst)
    p = dst / "profiles" / "H" / "readiness-stages.csv"
    rows = list(csv.DictReader(open(p, newline="")))
    cols = list(rows[0].keys()) + ["model", "runtime", "train_batch"]
    for r, lab in zip(rows, labels * len(rows)):
        r.update(zip(("model", "runtime", "train_batch"), lab))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    return str(dst)


def test_runtime_filter_keeps_only_matching_setup(tmp_path):
    base = _labeled_fixture(tmp_path, [("tiny", "vllm", "32"), ("tiny", "transformers", "4")])
    all_rows = load(base_dir=base, dirs=["profiles/H"]).meta["sources"]["node-a"]["readiness_rows"]
    pr = load(base_dir=base, dirs=["profiles/H"], runtime="vllm", train_batch=32)
    assert pr.meta["sources"]["node-a"]["readiness_rows"] < all_rows
    assert pr.meta["runtime"] == "vllm" and pr.meta["train_batch"] == 32


def test_runtime_filter_rejects_unlabeled_rows():
    with pytest.raises(ValueError, match="unlabeled"):
        load(dirs=["profiles/H"], runtime="vllm")


def test_train_batch_falls_back_with_note(tmp_path):
    base = _labeled_fixture(tmp_path, [("tiny", "vllm", "32")])
    pr = load(base_dir=base, dirs=["profiles/H"], runtime="vllm", train_batch=32)
    notes = pr.meta["fallbacks"]["node-a"]
    assert any("no batch_size=32" in n for n in notes)
    assert pr.by_node()["node-a"].v == load(dirs=["profiles/H"]).by_node()["node-a"].v


def test_real_profiles_smoke():
    inv = os.path.join(EXP, "gpu-inventory.yaml")
    need = [inv] + [os.path.join(EXP, "profiles", c, f) for c in ("H", "M")
                    for f in ("readiness-stages.csv", "serving-capacity.csv", "training.csv")]
    if not all(os.path.exists(p) for p in need):
        pytest.skip("real profiles not present")
    # The main-run setup since the P0.1 revision (inventory serving[0] + training batch).
    pr = load_problem(["profiles/H", "profiles/M"], inventory="gpu-inventory.yaml",
                      model="qwen25-3b", precision="fp16", workload="w2", cache_state="warm",
                      runtime="vllm", train_batch=32, demand=1.0, deadline=300.0, base_dir=EXP)
    assert len(pr.candidates) == 3
    for c in pr.candidates:
        assert c.p > 0 and c.b > 0 and c.w > 0 and c.mu > 0 and c.v > 0
