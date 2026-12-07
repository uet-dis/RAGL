"""executor — apply a C8 plan (docs/tasks/CONTRACTS.md) on the cluster (T09, todo.md #4/#7/#8).

Given plans/<plan_id>.json, starts training on every node in the plan's candidate set (not
just the recall set), fires SIGTERM on each recalled node at t0 + s_i, serializes the shared
model pull in staging_order (main.tex l.468, eq:forward), and brings each recalled node up to
serving — reusing phase2-handoff.sh per node so the 16 C7 stages are identical to phase1/phase2.

See __main__.py for the CLI, run.py for the orchestration, and docs/tasks/T09-executor.md.
"""
