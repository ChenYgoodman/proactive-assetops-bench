#!/usr/bin/env bash
# Quickstart: run the full 7-CLI Proactive AssetOpsBench pipeline on the built-in
# scenarios with the deterministic mock backend (CPU only, stdlib Python 3.10+, < 1 s).
# Artifacts go to outputs/quickstart/ (git-ignored); the committed scenarios/ are not touched.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=outputs/quickstart
SCN="$OUT/scenarios"
mkdir -p "$OUT"

python3 -m framework.convert  --raw-dir raw_data --out-dir "$SCN"
python3 -m framework.validate --scenarios-dir "$SCN/public" --gt-dir "$SCN/gt"
python3 -m framework.run      --scenarios-dir "$SCN/public" --backend mock --cache-mode off \
                              --max-steps-per-tick 3 --concurrency 1 --out-dir "$OUT"
python3 -m framework.score    --scenarios-dir "$SCN/public" --gt-dir "$SCN/gt" \
                              --log "$OUT/run_log.jsonl" --out "$OUT/score_report.json"
python3 -m framework.export   --log "$OUT/run_log.jsonl" \
                              --out-requests "$OUT/replay_requests.jsonl" --out-actions "$OUT/exported_actions.jsonl"
python3 -m framework.replay   --requests "$OUT/replay_requests.jsonl" --backend mock --cache-mode off \
                              --concurrency 2 --warmup-sessions 1 --repeats 2 --out "$OUT/replay_benchmark_report.json"
# Same run on both sides only demonstrates the report format; real experiments pass Cache-OFF and Cache-ON artifacts.
python3 -m framework.compare  --off-summary "$OUT/run_summary.json" --on-summary "$OUT/run_summary.json" \
                              --off-log "$OUT/run_log.jsonl" --on-log "$OUT/run_log.jsonl" \
                              --off-score "$OUT/score_report.json" --on-score "$OUT/score_report.json" \
                              --off-replay "$OUT/replay_benchmark_report.json" --on-replay "$OUT/replay_benchmark_report.json" \
                              --out "$OUT/comparison_report.json" --out-md "$OUT/comparison_report.md"

python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
summary = json.load(open(f"{out}/run_summary.json"))
score = json.load(open(f"{out}/score_report.json"))["overall"]["proactive_performance_score"]
reuse = summary["prefix_reuse_stats"]["intra_session_reuse_ratio"]
print(f"[quickstart] Q_pro={score['q_pro']:.3f}  PPS={score['pps']:.3f}  intra-session prefix reuse={reuse:.1%}")
print(f"[quickstart] artifacts in {out}/")
PY
