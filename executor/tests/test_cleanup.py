from unittest.mock import patch

from executor import cleanup


class FakeCluster:
    """Answers kubectl argv like the cluster would; the first `fail_writes` writes are lost
    (a stalled request that never reached the API server — bug #39)."""

    def __init__(self, fail_writes=0):
        self.isvcs = {"isvc-a"}
        self.cordoned = {"node-a"}
        self.leases = {"node-a": "T09", "node-b": "T09"}
        self.fail_writes = fail_writes
        self.writes = 0

    def run(self, argv, **_):
        args = argv[3:]  # drop kubectl --context --request-timeout
        out, rc = "", 0
        if args[0] in ("delete", "uncordon", "label"):
            self.writes += 1
            if self.writes <= self.fail_writes:
                return _cp("", 1)
            if args[0] == "delete":
                self.isvcs.discard(args[2])
            elif args[0] == "uncordon":
                self.cordoned.discard(args[1])
            else:
                self.leases.pop(args[2], None)
        elif args[:2] == ["get", "isvc"]:
            out = f"inferenceservice/{args[2]}" if args[2] in self.isvcs else ""
        elif args[:2] == ["get", "node"] and "unschedulable" in args[-1]:
            out = "true" if args[2] in self.cordoned else ""
        elif args[:2] == ["get", "node"]:
            out = self.leases.get(args[2], "")
        return _cp(out, rc)


def _cp(stdout="", returncode=0):
    class CP:
        pass
    c = CP()
    c.stdout, c.returncode, c.stderr = stdout, returncode, ""
    return c


def _run(cluster, deadline_s=60):
    logs = []
    with patch("subprocess.run", side_effect=cluster.run):
        ok = cleanup.cleanup(["node-a"], ["isvc-a"], ["node-a", "node-b"], logs.append,
                             deadline_s=deadline_s, pause_s=0)
    return ok, logs


def test_clean_first_try():
    c = FakeCluster()
    ok, logs = _run(c)
    assert ok and not c.isvcs and not c.cordoned and not c.leases
    assert logs[-1] == "cleanup: verified clean (attempt 1)"


def test_lost_writes_are_retried_until_verified():
    c = FakeCluster(fail_writes=3)  # ISVC delete, uncordon, first lease release all lost
    ok, logs = _run(c)
    assert ok and not c.isvcs and not c.cordoned and not c.leases
    assert any("not verified" in m for m in logs)
    assert logs[-1] == "cleanup: verified clean (attempt 2)"


def test_reports_what_is_left_at_deadline():
    c = FakeCluster(fail_writes=10**6)
    ok, logs = _run(c, deadline_s=0)
    assert not ok
    assert "INCOMPLETE" in logs[-1] and "ISVC isvc-a" in logs[-1] and "lease on node-b" in logs[-1]
