# HPML Final Project: Proactive AssetOpsBench — Prefix-Cache-Aware Benchmarking of Proactive LLM Agents on vLLM

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

> 中文版团队上手指南（完整 CLI 参数、场景接入、字段速查表）: [`docs/README_ZH.md`](docs/README_ZH.md) · Full protocol and JSON schema: [`spec.md`](spec.md)

---

## Team Information

- **Team ID:** 16
- **Members:**
  - Haocheng Lu (hl4072, GitHub: [@HaochengLu](https://github.com/HaochengLu)): benchmark infrastructure, prefix-cache replay and concurrency harness, unified `PPS` metric
  - Ran Tao (rt3065, GitHub: [@TAO-0403](https://github.com/TAO-0403)): Chiller6 live experiments, proactive behavior evaluation, and results analysis
  - Chen Yang (cy2882, GitHub: [@ChenYgoodman](https://github.com/ChenYgoodman)): cross-scenario inference performance analysis, GPU kernel profiling, latency breakdown, and APC optimization evaluation
  - [TBD — Teammates] ([UNI], GitHub: [@handle]): [main contribution]

### Contribution Statements

- **Haocheng Lu:** I designed and built the benchmark infrastructure in `framework/`: the seven standard-library-only CLIs (`convert`, `validate`, `run`, `score`, `export`, `replay`, `compare`), the 10 built-in tools across four expert domains (`framework/tools.py`), and the unit tests in `tests/test_pipeline.py`. I designed the append-only, byte-stable prompt layout that makes multi-turn replay prefix-cache friendly, and the session-ordered concurrent replay harness with cross-repeat KV-cache epoch isolation and a keep-alive streaming client (`framework/replay.py`, `framework/client.py`, `framework/prompt.py`). I defined the unified Proactive Performance Score (`PPS`) in `framework/score.py` and its hardware-invariant, baseline-anchored form in `framework/compare.py`. I led workflow steps 01–02 (reproducible baseline harness and measurement tooling) and step 07 (correctness and quality validation) for the team.
- **Ran Tao:** I conducted the Chiller6 cache-OFF/ON experiments, collecting both proactive behavior and performance data. I analyzed proactive behavior across Chiller6 and Pump3, examining need discovery, intervention timing, task verification, unnecessary interventions, and approval handling. I wrote the proactive behavior evaluation section of the final report and contributed the corresponding analysis to the final presentation. Performance data were handed over to teammates for analysis.
- **[TBD — Teammates]:** [statement]
- **[TBD — Teammates]:** [statement]

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/HaochengLu/proactive-assetops-bench |
| Experiment-tracking dashboard (public) | [TBD — Teammates] |
| Final report | [`deliverables/Team16_HPML_Final_Report.pdf`](deliverables/) [TBD — Teammates] |
| Final presentation | [Team16_HPML_Final_Presentation.pdf](deliverables/Team16_HPML_Final_Presentation.pdf) |
| Benchmark & `PPS` section slides (Haocheng Lu) | [`deliverables/Team16_HaochengLu_Benchmark_PPS.pptx`](deliverables/Team16_HaochengLu_Benchmark_PPS.pptx) · [PDF](deliverables/Team16_HaochengLu_Benchmark_PPS.pdf) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We optimize **inference** for *proactive* LLM agents that monitor industrial assets (IBM AssetOpsBench-style IoT, time-series, failure-mode and work-order tasks). A proactive agent is re-queried at every telemetry tick, and each request re-sends the whole growing conversation, so time-to-first-token (TTFT) is dominated by **redundant prefill compute** over a prefix the server has already processed. Our target is vLLM Automatic Prefix Caching (APC). This repository provides the benchmark that makes that bottleneck measurable and fair: a zero-leakage time-stepped replay, a prefix-cache-friendly concurrent load harness, and one bounded metric (`PPS`) that rewards speed only when proactive quality is preserved.

---

## 2. Model and Setup

- **Model:** GPU runs use `Qwen/Qwen2.5-7B-Instruct-AWQ` with four-bit AWQ quantization. Local mock runs use the deterministic `MockClient` (`--backend mock`).
- **Framework:** Benchmark harness: Python 3.10+ standard library. Chiller6 GPU experiments use vLLM 0.10.2 with prefix caching OFF/ON; exact dependencies and configuration are documented in [experiments/chiller6](experiments/chiller6/).
- **Dataset:** Two built-in scenarios in `raw_data/` (`task_01_chiller6`, `task_02_pump3`; chiller and pump telemetry with distractor assets, FMEA manuals, work orders, approval and forbidden-tool policies), converted to `scenarios/public` + hidden `scenarios/gt`. Committed in this repo under the MIT License. New AssetOpsBench scenarios plug in via `framework.convert` (see [`docs/README_ZH.md`](docs/README_ZH.md) §5).
- **Changes from the upstream implementation:** AssetOpsBench tasks are re-framed as *proactive*, time-stepped replays: observations are released per tick, tools are truncated at replay time, ground truth is physically separated from the agent, and prompts are append-only so that every turn's prefix is byte-identical to the previous request.
- **Hardware:** Harness development and footprint measurements: Apple macOS, CPython 3.12.2, CPU only. Chiller6 GPU experiments: one NVIDIA Tesla T4 (16 GB nominal GPU memory).

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** vLLM with prefix caching **off**, replaying the identical exported request trace (`framework.export` → `framework.replay`, warm-up sessions + repeats, concurrency 1/4/8). Measured baseline TTFT: [TBD — Teammates].
- **Bottleneck:** Prefill recomputation of a shared prefix. On the built-in scenarios, **79.5%** of all prompt bytes are an exact intra-session prefix of the previous request (81.3% including the cross-session system prompt), from `run_summary.json → prefix_reuse_stats`. GPU profiler evidence: [TBD — Teammates].

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Byte-identical, append-only prompts let APC reuse KV blocks instead of recomputing prefill | Append-only prompt layout (`messages[n][:-2] == messages[n-1]`) + vLLM `--enable-prefix-caching` | ≥ 20% lower TTFT at equal quality (`compare.py --target-ttft-reduction-pct 20`) | [TBD — Teammates] |
| Repeating a trace re-hits KV blocks cached by repeat 0, inflating hit rate with "future" content | Per-repeat epoch tag prepended to `messages[0]` (`replay.py`, on by default when repeats > 1) | Cross-repeat leakage → 0%; hit rate reflects real intra-repeat reuse only | [TBD — Teammates] |
| Per-request TCP/HTTP setup adds jitter to TTFT tails | Thread-local keep-alive `http.client` streaming client | Lower p95/p99 TTFT variance | [TBD — Teammates] |

---

## 4. Results Summary

Rows below are the benchmark-infrastructure numbers measured by Haocheng Lu; GPU rows are owned by teammates.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Proactive quality `Q_pro` (mock heuristic agent) | 1.000 | — | — | `outputs/quickstart/score_report.json` (via `scripts/quickstart.sh`) |
| Intra-session prefix reuse (prompt bytes) | 79.5% | — | — | `outputs/quickstart/run_summary.json` |
| Peak harness RSS per CLI (max of 3 runs) | 13.3–19.3 MB | — | 50 MB budget | `/usr/bin/time -l python3 -m framework.<cli>` |
| Unit tests | 10/10 pass | — | — | `python3 -m unittest discover -s tests -v` |
| TTFT p50 / p95, throughput, `cached_tokens`, `PPS` (GPU) | [TBD — Teammates] | [TBD — Teammates] | [TBD — Teammates] | [TBD — Teammates] |

**Measurement method:** Harness footprint: each CLI run 3× on the built-in scenarios with macOS `/usr/bin/time -l`, maximum resident set size reported. GPU timing: `framework.replay` with warm-up sessions, ≥ 2 repeats, per-request streaming TTFT, `p50/p95/p99` and `mean ± std` across repeats ([TBD — Teammates]: exact settings).

**Headline result (one sentence):** The stdlib-only harness reruns the full 7-CLI pipeline in under a second with ≤ 19.3 MB peak RSS per CLI and exposes 79.5% byte-level prefix reuse for vLLM APC; GPU headline: [TBD — Teammates].

### Live Proactive Behavior

Live evaluation includes one OFF and one ON episode for Chiller6, and five OFF and one ON episode for Pump3. Within each scenario, the reported behavior metrics match across the available episodes.

| Metric (per episode) | Chiller6 | Pump3 |
| --- | --- | --- |
| Need Discovery F1 | 1.00 | 1.00 |
| Timely Intervention | 1/1 | 0/1 |
| Verified Task Success | 1/1 | 0/1 (pending verification) |
| Unnecessary Intervention | 0% (0/5 ticks) | 25% (1/4 ticks) |
| Unauthorized Attempts | N/A | 0 |

Both scenarios create the intended work order. Pump3 intervenes early and remains pending verification despite creating an approved urgent work order. Chiller6 does not test an approval constraint. Matching metrics in these limited episodes do not establish general behavioral equivalence.

Chiller6 behavior evidence: [OFF score](results/chiller6/behavior_off/score_report.json), [ON score](results/chiller6/behavior_on/score_report.json), [OFF log](results/chiller6/behavior_off/run_log.jsonl), and [ON log](results/chiller6/behavior_on/run_log.jsonl).

### Unified metric: Proactive Performance Score

`PPS = Q_pro × √P_sys ∈ [0, 1]`

- `Q_pro` (generalized critical success index): need utility `u(n) ∈ {1, 0.5, 0}` summed over GT needs, divided by `N_needs + FP + N_unnecessary + 2·N_unauthorized`.
- `P_sys = (1 − r_fail) / (1 + T_eff / B)`, with `T_eff = √(TTFT_p50 · TTFT_p95) × (requests / ticks)` and budget `B` (500 ms default; in `compare.py`, `B` is anchored to the Cache-OFF effective TTFT so the score is hardware-invariant).
- Properties: zero action on a fault scenario gives `PPS = 0`; the square root gives quality 2:1 elasticity over speed. Anchored example: Cache OFF = 0.707; Cache ON with −25% TTFT = 0.756 (win); −60% TTFT with `Q_pro = 0.80` = 0.676 (rejected).

---

## 5. Repository Structure

```
.
├── README.md                 # this file (HPML template)
├── LICENSE                   # MIT
├── requirements.txt          # core harness: zero external packages; optional GPU / W&B pins
├── spec.md                   # v3.0 protocol, field contracts and JSON schemas
├── docs/
│   └── README_ZH.md          # Chinese onboarding guide for teammates (all CLI flags, scenario authoring)
├── framework/                # benchmark harness (stdlib only)
│   ├── convert.py            # CLI 1: raw CSV + specs -> scenarios/{public,gt}, label stripping
│   ├── validate.py           # CLI 2: structure, references, zero-leakage checks
│   ├── run.py                # CLI 3: time-stepped multi-step replay -> run_log + run_summary
│   ├── score.py              # CLI 4: offline GT scoring, proactive metrics + PPS
│   ├── export.py             # CLI 5: fixed request trace + action stream
│   ├── replay.py             # CLI 6: concurrent session-ordered load replay
│   ├── compare.py            # CLI 7: Cache OFF vs ON report, baseline-anchored PPS
│   ├── client.py             # keep-alive vLLM client + deterministic MockClient
│   ├── prompt.py             # append-only, leakage-free prompt construction
│   └── tools.py              # 10 built-in tools across 4 expert domains + custom tools
├── scripts/
│   └── quickstart.sh         # runs all 7 CLIs end to end on the built-in scenarios
├── experiments/chiller6/     # Chiller6 experiment scripts, configs, patches and reproduction guide
├── raw_data/                 # built-in scenario sources (configs for convert)
├── scenarios/                # converted public scenarios and hidden GT
├── tests/
│   └── test_pipeline.py      # 10 unittest cases
├── results/
│   ├── chiller6/             # behavior logs, scores and formal timing results
│   └── figures/              # benchmark PPS and peak-RSS figures
└── deliverables/             # report, presentation and section slides
```

Experiment configuration is passed as CLI flags (`--cache-mode`, `--concurrency`, `--max-steps-per-tick`, `--gpu-tag`, `--dtype`, …) and recorded in every `run_summary.json` (`cache_mode`, `experiment_meta`). GPU result files under `results/`: [TBD — Teammates].

---

## 6. How to Reproduce

**Chiller6 GPU experiments:** See [experiments/chiller6/README.md](experiments/chiller6/README.md) for the experiment scripts, pinned environment, prompt and T4 kernel patches, and reproduction instructions. Follow the pinned-revision instructions to reproduce the Chiller6 runs.

### 6.1 Environment

```bash
git clone https://github.com/HaochengLu/proactive-assetops-bench.git
cd proactive-assetops-bench
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt                      # no-op for the core harness
```

**Requirements:** Python 3.10+ standard library for the harness. Chiller6 GPU experiments use NVIDIA Tesla T4 (16 GB nominal GPU memory), vLLM 0.10.2, and the pinned dependencies and patches documented in [experiments/chiller6/README.md](experiments/chiller6/README.md).

### 6.2 Data

The built-in scenarios are committed (`raw_data/`, `scenarios/`). To regenerate and validate them:

```bash
python3 -m framework.convert  --raw-dir raw_data --out-dir scenarios
python3 -m framework.validate --scenarios-dir scenarios/public --gt-dir scenarios/gt
```

### 6.3 Baseline and Optimized Runs

Start vLLM without (baseline) and with (optimized) `--enable-prefix-caching`, then:

```bash
# Live closed-loop runs (prompts are identical; --cache-mode is only a metadata tag)
python3 -m framework.run --scenarios-dir scenarios/public --backend vllm \
  --base-url http://127.0.0.1:8000/v1 --model <served-model> \
  --cache-mode off --out-dir outputs/vllm_live_off        # repeat with --cache-mode on -> outputs/vllm_live_on

# Controlled load replay of the fixed trace
python3 -m framework.export --log outputs/vllm_live_off/run_log.jsonl \
  --out-requests outputs/vllm_live_off/replay_requests.jsonl \
  --out-actions outputs/vllm_live_off/exported_actions.jsonl
python3 -m framework.replay --requests outputs/vllm_live_off/replay_requests.jsonl \
  --backend vllm --base-url http://127.0.0.1:8000/v1 --model <served-model> \
  --cache-mode on --concurrency 4 --warmup-sessions 2 --repeats 5 --out outputs/replay_on_c4.json
```

### 6.4 Evaluation

```bash
python3 -m framework.score --scenarios-dir scenarios/public --gt-dir scenarios/gt \
  --log outputs/vllm_live_on/run_log.jsonl --replay outputs/replay_on_c4.json \
  --out outputs/vllm_live_on/score_report.json

python3 -m framework.compare \
  --off-summary outputs/vllm_live_off/run_summary.json --on-summary outputs/vllm_live_on/run_summary.json \
  --off-log outputs/vllm_live_off/run_log.jsonl        --on-log outputs/vllm_live_on/run_log.jsonl \
  --off-score outputs/vllm_live_off/score_report.json  --on-score outputs/vllm_live_on/score_report.json \
  --off-replay outputs/replay_off_c4.json              --on-replay outputs/replay_on_c4.json \
  --out outputs/comparison_report.json --out-md outputs/comparison_report.md
```

### 6.5 Profiling

`framework.replay` reports per-request TTFT, `p50/p95/p99`, `mean ± std` across repeats and a `by_seq_idx` breakdown (TTFT and cached tokens by conversation depth). Harness memory: `/usr/bin/time -l python3 -m framework.<cli> …` (macOS) or `/usr/bin/time -v` (Linux). GPU-side traces: [TBD — Teammates].

### 6.6 Quickstart: Headline Result

These commands reproduce the harness numbers in Section 4 (under 1 s on a laptop CPU):

```bash
python3 -m unittest discover -s tests -v   # 10/10 tests pass
bash scripts/quickstart.sh                 # 7 CLIs end to end; prints Q_pro, PPS, prefix reuse
```

**Checkpoints:** not needed (the harness serves any OpenAI-compatible endpoint).

---

## 7. Experiment Tracking

- **Dashboard:** [TBD — Teammates]
- **Platform:** [TBD — Teammates]
- **Run tags:** baseline runs are tagged `cache-off`, optimized runs `cache-on`; the harness writes `cache_mode` (top level) and `concurrency`, `gpu_tag`, `dtype`, `repeat_idx` (`experiment_meta`) into every `run_summary.json`.
- **Report or saved view:** [TBD — Teammates]

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** `framework.compare` checks that Cache OFF and Cache ON produce the same trajectories (`trajectory_determinism`) and the same actions and scores (`behavioral_parity`), and only accepts a speed-up if anchored `PPS` does not drop. `framework.validate` statically rejects label columns, threshold leakage in the system prompt, orphan observation IDs and invalid tools. The 10 unit tests cover v2.0 compatibility, AssetOpsBench cases 1–7 (tools, completion modes, approvals, CSV conversion and validation, keep-alive replay and compare), the analytical and anchored `PPS`, and the audit fixes (epoch isolation, robust action parsing, CSV hardening). GPU OFF-vs-ON parity results: [TBD — Teammates].

**Observations:**

- **Append-only prompts:** 79.5% of prompt bytes are reusable prefix on the built-in scenarios, because every request is the previous request plus one new delta; this is the headroom APC can exploit.
- **Epoch isolation:** naive repeated replay lets repeats 1–4 hit KV blocks cached by repeat 0 (≈ 99% "fake" hits); a per-repeat epoch tag removes cross-repeat leakage so measured hit rates are honest.
- **`PPS` anti-gaming:** a wait-forever agent and an eager agent that takes unauthorized actions both score `PPS = 0` (`Q_pro = 0` for the `eager_unauth` mock on the built-in scenarios), so speed cannot be bought with unsafe or empty behavior.
- **Trade-offs:** the epoch tag costs a few bytes per prompt and removes cross-repeat cache sharing by design; the stdlib-only constraint trades convenience (no numpy/pandas) for a < 20 MB footprint and zero install.
- **What did not work:** [TBD — Teammates] for GPU-side findings.

![Baseline-anchored iso-PPS map](results/figures/pps_iso_map.png)

![Peak RSS per CLI](results/figures/peak_rss_per_cli.png)

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Google Antigravity coding agents (Gemini / Claude models) — Haocheng Lu | Code review and audit suggestions, debugging help, test scaffolding, README formatting and slide layout | `framework/`, `tests/test_pipeline.py`, `README.md`, `docs/README_ZH.md`, `deliverables/Team16_HaochengLu_Benchmark_PPS.*` | Read and revised every change, re-ran the 10 unit tests and the full 7-CLI pipeline, re-measured RSS and prefix reuse by hand |
| ChatGPT — Ran Tao | Assistance with experiment setup and debugging, interpretation of logs and metrics, drafting code and formatting slides | `experiments/chiller6/`; `results/chiller6/README.md`; proactive behavior evaluation; presentation content; README contributions | Reviewed experiment outputs and scoring records, checked reported values against the results |
| [TBD — Teammates] | [TBD — Teammates] | [TBD — Teammates] | [TBD — Teammates] |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team16_2026hpml,
  title  = {Proactive AssetOpsBench: Prefix-Cache-Aware Benchmarking of Proactive LLM Agents on vLLM},
  author = {Lu, Haocheng and [TBD -- Teammates]},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/HaochengLu/proactive-assetops-bench}
}
```

**Contact:** open a GitHub Issue or email hl4072@columbia.edu.
