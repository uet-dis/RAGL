"""Safety net: a killed executor must leave no cordon, no ISVC, no lease (T09 "Done when").

phase2-handoff.sh already uncordons its own node and removes its own trainer container on
any exit (bug #16 pattern — keyed on a flag, not $?, so SIGTERM/SIGINT still clean up). This
module covers what only the executor can see: the ISVCs it applied (phase2 does NOT delete
the ISVC it creates — see phase2-handoff.sh's module docstring: "the caller deletes the ISVC")
and the leases it took.

Every step is verified by a fresh read and retried until VERIFY_DEADLINE_S (bug #39): a
kube-API stall on the operator's path once made the ISVC delete and one lease release fail
silently, and the next run's preflight stopped the batch.
"""
from __future__ import annotations

import subprocess
import time

from . import leases

CONTEXT = "serving-cluster"
NAMESPACE = "ragl"
VERIFY_DEADLINE_S = 180
RETRY_PAUSE_S = 5


def _kubectl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["kubectl", f"--context={CONTEXT}", "--request-timeout=15s", *args],
                          capture_output=True, text=True)


def delete_isvc(isvc_name: str) -> None:
    _kubectl("delete", "isvc", isvc_name, "-n", NAMESPACE, "--ignore-not-found",
             "--wait=false")


def isvc_gone(isvc_name: str) -> bool:
    cp = _kubectl("get", "isvc", isvc_name, "-n", NAMESPACE, "--ignore-not-found", "-o", "name")
    return cp.returncode == 0 and not cp.stdout.strip()


def uncordon(node: str) -> None:
    _kubectl("uncordon", node)


def schedulable(node: str) -> bool:
    cp = _kubectl("get", "node", node, "-o", "jsonpath={.spec.unschedulable}")
    return cp.returncode == 0 and cp.stdout.strip() != "true"


def lease_released(node: str) -> bool:
    try:
        return leases.current_lease(CONTEXT, node) != leases.TASK
    except RuntimeError:
        return False


def cleanup(nodes_touched: list[str], isvc_names: list[str], leased_by_us: list[str],
            log, deadline_s: float = VERIFY_DEADLINE_S, pause_s: float = RETRY_PAUSE_S) -> bool:
    """Undo everything, verifying each step. Returns True when all is confirmed clean;
    False (with a loud log line naming what is left) when the deadline passed first."""
    for isvc in isvc_names:
        log(f"cleanup: deleting ISVC {isvc}")
    for node in nodes_touched:
        log(f"cleanup: uncordoning {node} (best-effort, phase2-handoff.sh should have already)")
    if leased_by_us:
        log(f"cleanup: releasing leases on {leased_by_us}")
    # (description, do, verify) — retried in this order until verified
    todo = ([(f"ISVC {i}", lambda i=i: delete_isvc(i), lambda i=i: isvc_gone(i))
             for i in isvc_names]
            + [(f"cordon on {n}", lambda n=n: uncordon(n), lambda n=n: schedulable(n))
               for n in nodes_touched]
            + [(f"lease on {n}", lambda n=n: leases.release(CONTEXT, [n]),
                lambda n=n: lease_released(n)) for n in leased_by_us])
    end = time.time() + deadline_s
    attempt = 0
    while todo:
        attempt += 1
        for _, do, _ in todo:
            do()
        todo = [t for t in todo if not t[2]()]
        if not todo:
            break
        if time.time() >= end:
            log(f"cleanup INCOMPLETE after {attempt} attempts: {[t[0] for t in todo]} left")
            return False
        log(f"cleanup: attempt {attempt} not verified for {[t[0] for t in todo]}, retrying")
        time.sleep(pause_s)
    log(f"cleanup: verified clean (attempt {attempt})")
    return True
