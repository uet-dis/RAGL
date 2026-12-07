#!/usr/bin/env python3
"""logts.py — pull nanosecond timestamps out of container logs (stdin), for phase2-handoff.sh.

  logts.py first              first line of `kubectl logs --timestamps` output
  logts.py last               last line
  logts.py match REGEX        first line whose message matches REGEX
  logts.py trainer EVENT      ts_ns of the first train.py JSON record with event == EVENT
                              (EVENT "step" = first throughput record, i.e. steady state)
  logts.py trainer-field EVENT FIELD
                              FIELD of that record (e.g. checkpoint bytes / resumable)
  logts.py pulls              image-pull summary from `kubectl get events -o json`, as JSON

kubectl --timestamps prefixes each line with RFC3339Nano in the node's clock, e.g.
"2026-10-06T14:56:20.123456789Z msg" or with a +07:00 offset. datetime can't hold the 9
fractional digits, so they are split off and added back as integer nanoseconds.
Prints nothing and exits 1 when no line qualifies, so callers can test for it.
"""
import datetime
import json
import re
import sys

_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)\s?(.*)$")


def rfc3339_ns(line):
    """Return (ns, message) for a timestamped log line, or None."""
    m = _TS.match(line.rstrip("\n"))
    if not m:
        return None
    base, frac, tz, msg = m.groups()
    dt = datetime.datetime.fromisoformat(base + ("+00:00" if tz == "Z" else tz))
    return int(dt.timestamp()) * 10**9 + int(((frac or "") + "0" * 9)[:9]), msg


def _trainer_records(lines):
    for line in lines:
        # tolerate a --timestamps prefix and non-JSON lines (tqdm, HF warnings)
        start = line.find("{")
        if start < 0:
            continue
        try:
            yield json.loads(line[start:])
        except json.JSONDecodeError:
            continue


def _trainer_match(rec, event):
    if event == "step":
        return "samples_per_sec" in rec
    return rec.get("event") == event


def _pulls(doc):
    out = []
    for ev in doc.get("items", []):
        if ev.get("reason") not in ("Pulled", "Pulling"):
            continue
        msg = ev.get("message", "")
        if ev["reason"] == "Pulled":
            # Go duration: "812ms", "41.2s", "2m26.666s", "1h0m3s" (bug #26).
            m = re.search(r'image "([^"]+)" in ((?:[0-9.]+(?:h|ms|m|s))+)', msg)
            if m:
                unit = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
                secs = sum(float(n) * unit[u] for n, u in re.findall(r'([0-9.]+)(h|ms|m|s)', m.group(2)))
                out.append({"image": m.group(1), "pulled_s": round(secs, 3)})
            elif "already present" in msg:
                m = re.search(r'image "([^"]+)"', msg)
                out.append({"image": m.group(1) if m else msg, "cached": True})
    return out


def main(argv, stdin):
    cmd = argv[1]
    if cmd == "pulls":
        print(json.dumps(_pulls(json.load(stdin))))
        return 0
    if cmd in ("trainer", "trainer-field"):
        for rec in _trainer_records(stdin):
            if _trainer_match(rec, argv[2]):
                val = rec.get("ts_ns") if cmd == "trainer" else rec.get(argv[3])
                if val is None:
                    return 1
                print(json.dumps(val) if isinstance(val, bool) else val)
                return 0
        return 1
    parsed = [p for p in (rfc3339_ns(l) for l in stdin) if p]
    if cmd == "match":
        rx = re.compile(argv[2])
        parsed = [p for p in parsed if rx.search(p[1])]
    if not parsed:
        return 1
    print((parsed[-1] if cmd == "last" else parsed[0])[0])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv, sys.stdin))
