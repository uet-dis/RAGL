# RAGL experiment code

Code behind the **physical GPU testbed** experiments in *RAGL: Readiness-Aware GPU Leasing for
Joint Training and Inference in Heterogeneous Clusters*.

Testbed: Docker for training, KServe + vLLM on an RKE2 cluster for serving, HAMi, and a
self-hosted SeaweedFS S3 store; 2× RTX 3090 (class H) + 1× RTX 2080 Ti (class M).

## How the code maps to the paper

| Paper | Code |
|-------|------|
| Sec. Method: fixed-order recurrence (eq. forward/backward), Alg. RAGL beam search | `planner/recurrence.py`, `planner/search.py`, `planner/policies.py` (`ragl`) |
| Sec. Baselines, physical: Startup, CapFirst, RAGL-blind, ServerlessLLM-style, ServerlessLLM-q | `planner/policies.py` (`startup`, `capfirst`, `ragl_blind`, `serverlessllm`, `serverlessllm_q`) |
| Sec. Deployment: Docker→Kubernetes ownership transfer, executor-serialized staging | `executor/`, `scripts/phase2-handoff.sh`, `k8s/` |
| Sec. Lease Execution, Fig. ownership: epochs, CUDA fence, quarantine (6/6 fault injection) | `scripts/phase2-handoff.sh`, `scripts/lib/events.sh`, `scripts/lib/fence_quarantine_test.sh` |
| Table infra: testbed and software | `scripts/testbed-spec.sh`, `scripts/phase0-setup.sh`, `gpu-inventory.yaml` |
| Training workload, rates v_H / v_M | `training/`, `scripts/phase4-training.sh` |
| Serving workload, capacity μ at SLO, Table compat | `workloads/w2.yaml`, `scripts/phase3-slo.sh`, `scripts/lib/slo_loadgen.py`, `scripts/lib/slo_stats.py` |
| Table stages: conversion stages, handover gap, concurrent staging | `scripts/phase1-profile.sh`, `scripts/lib/stage_rows.py`, `scripts/lib/stage_overlap.py` |
| Table live: every executed plan, 5 runs each | `runs/p06/` (RAGL, Startup, CapFirst, ServerlessLLM, RAGL-blind, median-h=0 ablation), `runs/p08/` (ServerlessLLM-q), `scripts/live_batch.py`, `scripts/live_run.py`, `scripts/lib/pool_loadgen.py`, `scripts/lib/live_metrics.py` |
| Restart cost and checkpoint preservation | `training/train.py` (SIGTERM checkpoint), `training/phase4_summary.py`, `scripts/phase4-training.sh` |

`runs/<id>/make_spec.py` builds each plan from the measured profiles and writes
`runs/<id>/plans/*.json` and `spec.json` (randomized run order, arrival seed 1000 + r).

> **Disclaimer — synthetic results.** The planner and its offline timing model in this repo
> (`planner/`) were reimplemented for the physical testbed. They are **not** the simulator that
> produced the paper's original CPU-only synthetic runs (Tables nominal and stress, the staging
> sweep, the planner-overhead study, the 32 deterministic tests), and running them will not
> reproduce those numbers. That simulator and its generator configuration are not included.

Profiling outputs and operator logs are not included. Code comments mention internal design
notes (`STATUS.md`, `CONTRACTS.md`, `todo.md`) that are not published.

## Live-run data (Table live)

`data/live-n5/` holds every run behind Table live: 60 valid runs (12 plan groups × 5
repetitions, executed 2026-12-04), 433,249 requests.

| File | Content |
|------|---------|
| `runs.csv` | One row per run: plan group, repetition, arrival seed, request rate, SLO attainment, fail rate, TTFT / ITL / e2e p50·p95·p99, goodput, retained work `U`, deadline misses |
| `<campaign>/<cell>/<plan>/rep<r>-<run_id>/run.json` | Load-generator configuration for the run: workload `w2` (prompt mix, 64 output tokens, greedy), Poisson arrivals with seed 1000 + r, request rate, SLO targets, plan id |
| `.../metrics.json` | Per-run latency metrics (`scripts/lib/live_metrics.py run`), incl. 30-s window verdicts |
| `.../summary.json` | Executor summary: recall stop times, staging order, measured ready time per GPU |
| `.../requests.jsonl.gz` | Every request: arrival time, result, TTFT, all inter-token gaps, e2e latency, replica |

`P0.6` = RAGL, Startup, CapFirst, ServerlessLLM-style, RAGL-blind and the median/h = 0 ablation;
`P0.8` = ServerlessLLM-q. Cells `hm030/hm055/hm085` are demand at 30/55/85 % of aggregate
capacity. Plans are in `runs/p06/plans/` and `runs/p08/plans/`. Percentiles are nearest-rank;
an empty TTFT p95/p99 means more than 5 % / 1 % of requests failed, so the value is unbounded.
Cluster service IPs in `run.json` are replaced with `<cluster-ip>`.

Excluded attempts (infrastructure faults, operator stops), with their logs and replacement runs:
[`data/live-n5/excluded/`](data/live-n5/excluded/README.md).

## Layout

| Path | What it is |
|------|------------|
| `planner/` | RAGL planner and baselines |
| `executor/` | Runs a plan: starts training, recalls GPUs at their stop times, brings up serving, writes a summary |
| `scripts/phase{0..5}-*.sh` | Runbook: setup check, profiling, hand-off, SLO capacity, training, baseline table |
| `scripts/lib/` | Shared helpers (node access, kubectl, events, load generators, statistics) |
| `training/`, `serving/`, `k8s/` | Training job, serving images, KServe runtimes and ISVC templates |
| `workloads/`, `plans/`, `runs/` | Request workloads, plans and run specs |
| `data/live-n5/` | Per-run results behind Table live (see above) |
| `gpu-inventory.yaml` | Single config every script reads. Node access entries are removed; add your own |

## Run the tests

```sh
nix-shell                      # all operator-side tools come from shell.nix
python -m pytest -q
for t in scripts/lib/test_*.sh; do bash "$t"; done
```
