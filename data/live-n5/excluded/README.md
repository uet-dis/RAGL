# Excluded live-run attempts

Every live-run attempt of the 2026-12-02/04 campaign that is **not** in `../runs.csv`, why it
was excluded, the evidence, and the run that replaced it. `evidence/batch.log` is the batch
runner's full log: every attempt (valid or not) in execution order, so nothing else was dropped.

Rule: an attempt is excluded only when a fault outside the scheduling policy stops the plan from
running as specified. Policy-caused failures, delays, fallbacks and deadline or SLO misses stay
in the results. A replacement reuses the same plan, repetition and arrival seed.

All times UTC. `t0` = start of the plan; first recall is at t0 + 138 s or later.

| # | Attempt (`runs/...`) | Started | How far it got | Cause | Evidence | Replaced by |
|---|---|---|---|---|---|---|
| 1 | `P0.6/hm055/ragl/rep1-20261202T085227Z` | 12-02 08:52 | ran to the end; gpu-1 never ready | gpu-1 had to download the vLLM image again (313 s pull; image not cached) | `run.json` (`invalid_reason`), `node-gpu-1.exec.log`, `node-gpu-1.jsonl` | `rep1-20261204T041431Z` |
| 2 | `P0.6/hm055/ragl/rep1-20261202T090505Z` | 12-02 09:05 | stopped before t0 | gpu-3 network link down: could not copy a file to gpu-3 (`scp: Connection closed`) | `node-gpu-3__train.exec.log`; `evidence/gpu3-nic-20261202.txt` (link down 08:57–09:04, repeated drops 09:05–09:06) | `rep1-20261204T041431Z` |
| 3 | `P0.8/hm085/serverlessllm-q/rep3-20261202T090544Z` | 12-02 09:05 | stopped before t0 | same gpu-3 network outage as #2 | `node-gpu-3.exec.log`; `evidence/gpu3-nic-20261202.txt` | `rep3-20261204T165234Z` |
| 4 | `P0.6/hm085-median/ragl/rep1-20261204T042544Z` | 12-04 04:25 | ran; gpu-3's serving pod never started | gpu-3's serving pod waited 600 s without its model download starting (pod not scheduled). Cause recorded at the time: another workload holding GPU memory on gpu-3. Scheduler events were not saved | `node-gpu-3.exec.log` (`still waiting ... reason=''`, then `model staging timed out after 600s`) | `rep1-20261204T060707Z` |
| 5 | `P0.6/hm085-median/ragl/rep1-20261204T044046Z` | 12-04 04:40 | stopped by the operator at t0 + 36 s, before any recall | operator stop to add a `ragl.io/reserved` taint to gpu-1 and gpu-3, keeping other workloads off them after #4 | `live_run.log` (`signal 15`). Its `run.json` still says `valid: true`, but it has no metrics and is not in `runs.csv` | `rep1-20261204T060707Z` |
| 6 | `P0.6/hm055/ragl-blind/rep5-20261204T072541Z` | 12-04 07:25 | stopped before t0 | gpu-3 power reset seconds after its trainer started | `node-gpu-3.exec.log` (`trainer exited before reaching steady state`); `evidence/gpu3-boots.txt` (boot ended 07:25:55) | `rep5-20261204T085106Z` |
| 7 | `P0.6/hm055/ragl-blind/rep5-20261204T072711Z` | 12-04 07:27 | stopped before t0 | gpu-3 power reset, as #6 | `node-gpu-3.exec.log`; `evidence/gpu3-boots.txt` (boot ended 07:27:27) | `rep5-20261204T085106Z` |
| 8 | `P0.6/hm055/ragl-blind/rep5-20261204T073507Z` | 12-04 07:35 | stopped before t0 | gpu-3 power reset, as #6 | `node-gpu-3.exec.log`; `evidence/gpu3-boots.txt` (boot ended 07:35:22) | `rep5-20261204T085106Z` |
| 9 | `P0.6/hm055/serverlessllm/rep1-20261204T091407Z` | 12-04 09:14 | stopped by the operator at t0 + 404 s (gpu-1 ready at t0 + 399.9 s, gpu-3 not yet) | our monitoring script falsely reported a node reboot (bug in how it compared boot IDs); no testbed fault occurred | `live_run.log`, `run.json` (`invalid_reason`); partial `requests.jsonl.gz` | `rep1-20261204T092206Z` |
| 10 | `P0.6/hm085/startup/rep1-20261204T164059Z` | 12-04 16:40 | stopped before t0 | Kubernetes API timeout while taking the node lease (`kubectl label node ... context deadline exceeded`), before the policy acted | `executor.log` (traceback) | `rep1-20261204T164121Z` |

Notes:

- The manuscript lists nine exclusions; #5 is the tenth.
- The taint from #5 was in place for every valid run except `P0.6/hm055/ragl/rep1-20261204T041431Z`,
  which ran just before it.
- Before the batch above, eight attempts on 2026-12-02 08:15 failed at their first step (copying
  the load generator from the operator machine, because of a local SSH configuration error). No
  node was touched and no plan started. Log: `evidence/batch-aborted-scp-20261202.log`.
- Cluster IPs and local paths in the logs are replaced with `<cluster-ip>` or removed.
