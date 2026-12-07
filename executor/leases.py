"""Node leases (docs/tasks/README.md "Node leases") — a label naming the task that owns a
node right now, so two cluster tasks never run on the same node at once.

The executor only ever takes/releases leases it itself took (never steals or force-releases
another task's lease) and only on nodes it is about to touch.
"""
from __future__ import annotations

import subprocess

LEASE_KEY = "ragl.io/lease"
TASK = "T09"


def _kubectl(context: str, *args: str) -> str:
    cp = subprocess.run(["kubectl", f"--context={context}", "--request-timeout=15s", *args],
                         capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)} failed: {cp.stderr.strip()}")
    return cp.stdout.strip()


def current_lease(context: str, node: str) -> str | None:
    out = _kubectl(context, "get", "node", node, "-o",
                    f"jsonpath={{.metadata.labels.{LEASE_KEY.replace('.', chr(92) + '.')}}}")
    return out or None


def check_free(context: str, nodes: list[str]) -> None:
    """Raise if any node is leased by a task other than us."""
    held = {}
    for n in nodes:
        lease = current_lease(context, n)
        if lease and lease != TASK:
            held[n] = lease
    if held:
        raise RuntimeError(f"nodes already leased by another task, refusing to run: {held}")


def take(context: str, nodes: list[str]) -> list[str]:
    """Label every node ragl.io/lease=T09. Returns the nodes this call actually labeled
    (so release() only releases what this run took, not a lease held before it started)."""
    taken = []
    for n in nodes:
        lease = current_lease(context, n)
        if lease == TASK:
            continue  # already ours (e.g. resumed run) — don't re-take, but track for release
        if lease:
            raise RuntimeError(f"{n} leased by {lease}, not T09 — aborting before taking more")
        _kubectl(context, "label", "node", n, f"{LEASE_KEY}={TASK}")
        taken.append(n)
    return taken


def release(context: str, nodes: list[str]) -> None:
    for n in nodes:
        try:
            if current_lease(context, n) == TASK:
                _kubectl(context, "label", "node", n, f"{LEASE_KEY}-")
        except RuntimeError:
            pass  # best-effort on cleanup path
