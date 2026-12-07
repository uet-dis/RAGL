from unittest.mock import patch

import pytest

from executor import leases


def _cp(stdout="", returncode=0):
    class CP:
        pass
    c = CP()
    c.stdout, c.returncode, c.stderr = stdout, returncode, ""
    return c


def test_current_lease_empty():
    with patch("subprocess.run", return_value=_cp(stdout="")):
        assert leases.current_lease("ctx", "node-a") is None


def test_current_lease_set():
    with patch("subprocess.run", return_value=_cp(stdout="T02")):
        assert leases.current_lease("ctx", "node-a") == "T02"


def test_check_free_raises_on_foreign_lease():
    calls = iter([_cp(stdout=""), _cp(stdout="T02")])
    with patch("subprocess.run", side_effect=lambda *a, **k: next(calls)):
        with pytest.raises(RuntimeError, match="T02"):
            leases.check_free("ctx", ["node-a", "node-b"])


def test_check_free_passes_when_all_free_or_ours():
    calls = iter([_cp(stdout=""), _cp(stdout="T09")])
    with patch("subprocess.run", side_effect=lambda *a, **k: next(calls)):
        leases.check_free("ctx", ["node-a", "node-b"])  # no raise


def test_take_labels_only_free_nodes():
    # current_lease(node-a) -> "", label succeeds; current_lease(node-b) -> "T09" (already ours)
    calls = iter([_cp(stdout=""), _cp(returncode=0), _cp(stdout="T09")])
    with patch("subprocess.run", side_effect=lambda *a, **k: next(calls)):
        taken = leases.take("ctx", ["node-a", "node-b"])
    assert taken == ["node-a"]


def test_take_raises_on_foreign_lease():
    calls = iter([_cp(stdout="T02")])
    with patch("subprocess.run", side_effect=lambda *a, **k: next(calls)):
        with pytest.raises(RuntimeError, match="T02"):
            leases.take("ctx", ["node-a"])


def test_release_only_releases_ours():
    # current_lease -> "T09" then the label- call; second node -> "" (not ours, skip)
    calls = iter([_cp(stdout="T09"), _cp(returncode=0), _cp(stdout="")])
    with patch("subprocess.run", side_effect=lambda *a, **k: next(calls)) as m:
        leases.release("ctx", ["node-a", "node-b"])
    # 3 calls: get(a), label-(a), get(b) — no label- for b
    assert m.call_count == 3
