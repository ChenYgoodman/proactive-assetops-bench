# Chiller6 result evidence — Ran Tao

Selected original outputs from `complete_new_20261214_045814_4cbc25f4` (2026-12-14 UTC). Files are copied unchanged from the completed handoff.

| Path | Contents |
| --- | --- |
| `behavior_off/`, `behavior_on/` | One closed-loop episode per cache mode: original decision/tool logs, run summaries, and recorded behavior scores |
| `performance/all_formal_requests.csv` | 1,800 measured request records from the 30 formal timing groups |
| `performance/per_trial.csv` | One row per formal timing group |
| `performance/pooled_summary.csv` | OFF/ON TTFT, latency, throughput and PPS by concurrency |
| `performance/repeat_statistics.csv` | Across-repeat timing statistics |
| `performance/comparison_c1.json`, `comparison_c4.json`, `comparison_c8.json` | Original benchmark OFF/ON comparison reports |
| `experiment_config.json`, `run_manifest.json` | Configuration, model/source identities, workload hash and experiment design |

## Interpretation

The live Chiller6 episodes both record Need Discovery F1=1.00, timely intervention 1/1, verified task success 1/1, and unnecessary intervention 0/5 ticks. Approval constraints are not covered; use N/A rather than treating the aggregate zero count as evidence of permission handling.

Live-episode latency/PPS and controlled fixed-message replay timing/PPS are different measurement scopes. For performance comparisons use `performance/pooled_summary.csv` and the corresponding comparison JSON; live behavior score reports retain their original episode-based timing and fixed 500 ms budget. The comparison reports distinguish fixed-budget and baseline-anchored PPS.

Performance: cache ON median TTFT reductions are approximately 14.33% at concurrency 1 and 26.59% at concurrency 4. At concurrency 8 median TTFT increases approximately 10.54%. Retain the unfavorable result. Each cache/concurrency configuration has five timed groups; repeated timing groups are not additional independent behavior episodes.

Scripts and pinned-revision reproduction instructions: [experiments/chiller6](../../experiments/chiller6/).

This minimal evidence set excludes full server logs, resource samples and large CPU/CUDA traces. Those remain in `complete_new_20261214_045814_4cbc25f4_HANDOFF.tar.gz`; a filename is provenance, not a download link. The group must supply an accessible full-handoff/trace location separately. This directory contains Chiller6 only; Pump3 evidence is a separate team contribution.
