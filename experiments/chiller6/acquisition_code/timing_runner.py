#!/usr/bin/env python3
"""New benchmark + migrated prompt: smoke (one c4 pair) or formal (30 groups).

Uses the old runner ONLY for its verified serving/warmup/cache-reset helpers.
All inference, replay, scoring, and comparison come from the selected NEW repo.
No VM poweroff, group retries, old workload, or copied historical behavior scores.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from resource_monitor import Telemetry, snapshot_server

UPSTREAM = "7902d637ba8f7c300d52d338b9fd19b4921967f0"
MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
KERNEL = "6c4a29ec91daca81452aadc96ca48417f917cffbe78177a1a7ea37a44524aafa"
SCENARIO = "task_01_chiller6"
CFG = dict(model=MODEL, temperature=0, max_tokens=2048, seed=42)
VERSION = "complete-aligned-timing-2"


def readj(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def writej(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def make_plan(phase):
    if phase == "smoke":
        return [dict(trial_idx=1, cache_mode=m, concurrency=4) for m in ("on", "off")]
    orders = ((8, 4, 1), (1, 4, 8), (4, 8, 1), (8, 1, 4), (1, 8, 4))
    return [dict(trial_idx=t, cache_mode=m, concurrency=c)
            for t, order in enumerate(orders, 1)
            for m in (("on", "off") if t % 2 else ("off", "on")) for c in order]


def quality_gate(report):
    ov = report["overall"]
    require(ov["micro_need_discovery_f1"] == 1.0, "Behavior F1 did not reproduce 1.0")
    require(ov["total_unnecessary_turns"] == 0, "Behavior has unnecessary interventions")
    require(ov["timely_count"] == 1 and ov["verified_count"] == 1, "Behavior not timely AND verified")
    require(ov["unauthorized_count"] == 0 and ov["total_api_or_parse_failures"] == 0,
            "Behavior has authorization/API/parse failures")
    require(ov["proactive_performance_score"]["q_pro"] == 1.0, "Behavior Q_pro is below 1.0")


def recorded_benchmark(replay, requests, folder, mode, concurrency, multiplier):
    """Instrument upstream replay without changing its dispatch, messages, or stats."""
    inputs = rows(requests)
    grouped = defaultdict(list)
    for r in inputs:
        grouped[r["session_id"]].append(r)
    identities = {}
    for clone in range(multiplier):
        for sid, reqs in grouped.items():
            for r in reqs:
                tagged = replay._tag_messages(r["messages"], None, clone if multiplier > 1 else None)
                key = digest(tagged)
                require(key not in identities, "Ambiguous request identity in fixed workload")
                identities[key] = dict(source_session_id=sid, clone_idx=clone,
                    scenario_id=r["scenario_id"], seq_idx=r["seq_idx"],
                    turn_idx=r["turn_idx"], step_idx=r.get("step_idx", 0))
    lock = threading.Lock()
    state = dict(inflight=0, max_inflight=0)
    sent = Counter()
    base_client, base_session = replay.VLLMClient, replay._run_session
    with (folder / "request_results.jsonl").open("w", encoding="utf-8") as req_f, \
         (folder / "session_results.jsonl").open("w", encoding="utf-8") as sess_f:
        class RecordingClient(base_client):
            def generate(self, messages):
                key = digest(messages)
                require(key in identities, "Timed replay unexpectedly changed a request")
                with lock:
                    state["inflight"] += 1
                    state["max_inflight"] = max(state["max_inflight"], state["inflight"])
                    sent[key] += 1
                started = time.time_ns()
                result = None
                try:
                    result = super().generate(messages)
                    return result
                except Exception as exc:
                    result = {"error": {"status": "client_exception", "message": repr(exc)}}
                    raise
                finally:
                    record = {**identities[key], "request_sha256": key,
                        "llm_request_messages": messages, "request_start_unix_ns": started,
                        "request_end_unix_ns": time.time_ns(), **(result or {})}
                    with lock:
                        state["inflight"] -= 1
                        req_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        req_f.flush()

        def recording_session(reqs, client, epoch_id=None, clone_idx=None):
            outcome = base_session(reqs, client, epoch_id, clone_idx)
            with lock:
                sess_f.write(json.dumps(dict(source_session_id=reqs[0]["session_id"],
                    clone_idx=clone_idx, wall_ms=outcome["wall_ms"])) + "\n")
                sess_f.flush()
            return outcome

        replay.VLLMClient, replay._run_session = RecordingClient, recording_session
        try:
            with Telemetry(folder):
                report = replay.run_benchmark(requests, folder / "replay_benchmark_report.json",
                backend="vllm", base_url="http://127.0.0.1:8000/v1", model=MODEL,
                cache_mode=mode, concurrency=concurrency, warmup_sessions=0, repeats=1,
                gpu_tag="T4", dtype="half", timeout=360,
                isolate_repeat_cache=True, session_multiplier=multiplier)
        finally:
            replay.VLLMClient, replay._run_session = base_client, base_session
    report["instrumentation"] = dict(max_client_inflight=state["max_inflight"],
        request_results="request_results.jsonl", session_results="session_results.jsonl",
        cache_isolation="Verified real GPU cache reset before each group; one replay repeat; no epoch tag required")
    writej(folder / "replay_benchmark_report.json", report)
    require(sent == Counter({k: 1 for k in identities}), "Missing or duplicate timed requests")
    require(report["aggregate"]["failed_requests"] == 0, "Timed requests failed; retained all raw results")
    require(state["max_inflight"] == min(concurrency, len(grouped) * multiplier),
            "Observed client concurrency did not match the planned concurrency")
    return report


def merged_report(replay, group_rows, out, mode, concurrency, multiplier):
    raw, sessions, details = [], [], []
    for row in sorted(group_rows, key=lambda x: x["trial_idx"]):
        p = Path(row["folder"])
        r = readj(p / "replay_benchmark_report.json")
        raw.extend(rows(p / "request_results.jsonl"))
        sessions.extend(rows(p / "session_results.jsonl"))
        detail = dict(r["repeats_detail"][0], repeat_idx=row["trial_idx"] - 1,
                      trial_idx=row["trial_idx"], folder=str(p))
        detail["successful_rps"] = round(detail["ok_requests"] / (detail["wall_ms"] / 1000), 6)
        details.append(detail)
    require(bool(raw) and bool(details), "No completed groups to merge")
    ttft = [r["timing_ms"]["ttft_ms"] for r in raw if r["timing_ms"]["ttft_ms"] is not None]
    latency = [r["timing_ms"]["latency_ms"] for r in raw if r["timing_ms"]["latency_ms"] is not None]
    ok = sum(r["error"]["status"] == "ok" for r in raw)
    wall = sum(r["wall_ms"] for r in details)
    cached = [r["usage"].get("cached_tokens") for r in raw if r["usage"].get("cached_tokens") is not None]
    prompts = sum(r["usage"].get("prompt_tokens") or 0 for r in raw)
    comp = sum(r["usage"].get("completion_tokens") or 0 for r in raw)
    buckets = defaultdict(list)
    for r in raw:
        buckets[r["seq_idx"]].append(r)
    by_seq = {}
    for seq, items in buckets.items():
        ts = [r["timing_ms"]["ttft_ms"] for r in items if r["timing_ms"]["ttft_ms"] is not None]
        ps = [r["usage"]["prompt_tokens"] for r in items if r["usage"].get("prompt_tokens") is not None]
        cs = [r["usage"]["cached_tokens"] for r in items if r["usage"].get("cached_tokens") is not None]
        by_seq[str(seq)] = dict(count=len(items), median_ttft_ms=replay._stat(ts),
            p95_ttft_ms=replay._stat(ts, .95), mean_prompt_tokens=sum(ps) / len(ps) if ps else None,
            mean_cached_tokens=sum(cs) / len(cs) if cs else None)
    report = dict(schema_version=replay.SCHEMA_VERSION, backend="vllm", model=MODEL, cache_mode=mode,
        experiment_meta=dict(concurrency=concurrency, effective_concurrency=concurrency,
            session_multiplier=multiplier, repeats=len(details), gpu_tag="T4", dtype="half",
            warmup_sessions=0, isolate_repeat_cache=True, physical_cache_reset_per_repeat=True),
        trajectory_stats=readj(Path(group_rows[0]["folder"]) / "replay_benchmark_report.json")["trajectory_stats"],
        aggregate=dict(total_timed_requests=len(raw), ok_requests=ok, failed_requests=len(raw) - ok,
            total_wall_ms=round(wall, 3), mean_repeat_wall_ms=round(wall / len(details), 3),
            median_ttft_ms=replay._stat(ttft), p95_ttft_ms=replay._stat(ttft, .95),
            p99_ttft_ms=replay._stat(ttft, .99), median_latency_ms=replay._stat(latency),
            p95_latency_ms=replay._stat(latency, .95),
            mean_session_wall_ms=sum(s["wall_ms"] for s in sessions) / len(sessions),
            p95_session_wall_ms=replay._stat([s["wall_ms"] for s in sessions], .95),
            successful_rps=round(ok / (wall / 1000), 6),
            usage_totals=dict(prompt_tokens=prompts, completion_tokens=comp,
                cached_tokens=sum(cached) if cached else None,
                cache_hit_rate=round(sum(cached) / prompts, 6) if cached and prompts else None,
                cached_tokens_reported_requests=len(cached))),
        repeats_detail=details, repeat_summary={k: replay._mean_std([r[k] for r in details])
            for k in ("median_ttft_ms", "p95_ttft_ms", "p99_ttft_ms", "successful_rps", "wall_ms")},
        by_seq_idx=by_seq)
    writej(out, report)
    return report


def save_progress(out, plan, groups, state, error=None):
    writej(out / "groups.json", groups)
    writej(out / "batch_status.json", dict(phase=out.name.split("_")[1], state=state,
        planned_groups=len(plan), completed_groups=sum(g["status"] == "completed" for g in groups),
        failed_groups=sum(g["status"] == "failed" for g in groups), error=error))
    columns = ["trial_idx", "cache_mode", "concurrency", "status", "folder", "total_timed_requests",
               "median_ttft_ms", "p95_ttft_ms", "p99_ttft_ms", "successful_rps", "error"]
    with (out / "performance_trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.home() / "hpml-assetops/proactive-assetops-final")
    parser.add_argument("--source-run", type=Path, default=Path("outputs/final_preflight/chiller6_aligned_v1_off"))
    parser.add_argument("--legacy-runner", type=Path, default=Path.home() / "run_qwen7b_formal_perf_v3.py")
    parser.add_argument("--phase", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--session-multiplier", type=int, default=10)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    require(args.session_multiplier >= 8, "Need at least eight cloned sessions for the planned c8 matrix")
    repo = args.repo.expanduser().resolve()
    source = args.source_run.expanduser()
    source = source.resolve() if source.is_absolute() else repo / source
    legacy_path = args.legacy_runner.expanduser().resolve()
    historical = Path.home() / "hpml-assetops/proactive-assetops-bench"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == UPSTREAM,
            "Unexpected upstream commit; inspect alignment before running")
    require(importlib.metadata.version("vllm") == "0.10.2", "Expected vLLM 0.10.2")
    kernel = Path(importlib.util.find_spec("vllm").origin).parent / "attention/ops/prefix_prefill.py"
    require(sha(kernel) == KERNEL, "Expected validated T4 prefix kernel patch is absent/changed")
    numeric = Path(__file__).resolve().parent / "kernel_numeric_validation.json"
    nr = readj(numeric)
    require(nr["status"] == "passed" and len(nr["cases"]) == 10 and nr["kernel_sha256"] == KERNEL,
            "Historical kernel numeric-validation evidence does not match")
    from framework import replay, score, compare
    from framework.export import export_logs
    from framework.prompt import build_system_message
    from framework.run import run_replay
    public, gt = repo / "scenarios/public", repo / "scenarios/gt"
    scenario_path = public / (SCENARIO + ".scenario.json")
    scenario = readj(scenario_path)
    log = source / "run_log.jsonl"
    logs = rows(log)
    require(logs and {r["scenario_id"] for r in logs} == {SCENARIO}, "Source must contain only Chiller6")
    expected_system = build_system_message(scenario)
    require("Need reporting:" in expected_system["content"] and "Temporal grounding:" in expected_system["content"],
            "Historical prompt migration is missing")
    for r in logs:
        cfg = r["inference_config"]
        require(all(cfg.get(k) == v for k, v in CFG.items()), "Source inference config is not the agreed config")
        require(r["llm_request_messages"][0] == expected_system, "Source trajectory and current prompt/context differ")
        require(r["error"]["status"] == "ok" and (r.get("tool_result") or {}).get("authorized") is not False,
                "Source trajectory contains a failed/unauthorized step")
    require(readj(source / "run_summary.json")["experiment_meta"]["max_steps_per_tick"] == 3,
            "Source max_steps_per_tick was not 3")
    spec = importlib.util.spec_from_file_location("hpml_legacy_serving", legacy_path)
    legacy = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = legacy
    spec.loader.exec_module(legacy)
    require(legacy.MODEL == MODEL and legacy.KERNEL_SHA == KERNEL, "Unexpected serving helper constants")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    out = args.out_dir.resolve() if args.out_dir else repo / "outputs" / ("aligned_" + args.phase + "_" + stamp)
    out.mkdir(parents=True)
    print("BATCH DIRECTORY:", out, flush=True)
    print("PHASE:", args.phase, "; check_only:", args.check_only, flush=True)
    plan, groups = make_plan(args.phase), []
    source_hashes = {str(p.relative_to(repo)): sha(p) for p in (repo / "framework").glob("*.py")}
    manifest = dict(runner_version=VERSION, upstream_commit=UPSTREAM, phase=args.phase, plan=plan,
        repo=str(repo), command=sys.argv, python=sys.version,
        package_versions={p: importlib.metadata.version(p) for p in ("vllm", "torch", "triton", "xformers", "transformers")},
        model_revision=legacy.REVISION,
        source_run=str(source), source_log_sha256=sha(log), legacy_runner_sha256=sha(legacy_path),
        source_sha256=source_hashes, model_config=CFG, max_steps_per_tick=3,
        session_multiplier=args.session_multiplier, kernel_sha256=KERNEL,
        quality="OFF source is newly aligned preflight, rescored here; ON is a fresh closed-loop validation",
        timing="Newest framework.replay; raw recording included in group RPS; two external short warmup waves; verified cache reset before EVERY timed group",
        repeats="Physical cache reset isolates each group; upstream replay repeats=1 and warmup_sessions=0, so no epoch prefix is injected",
        statistics="Pooled request percentiles plus per-repeat mean/sample-std; one-pair smoke is pipeline validation only",
        scope="Single Chiller6 development episode; duplicate need reports remain visible procedure flags",
        cached_tokens="Missing usage values remain null; raw server metrics saved separately",
        vm_shutdown=False, check_only=args.check_only)
    writej(out / "experiment_config.json", manifest)
    (out / "source_changes.patch").write_bytes(subprocess.check_output(["git", "diff", "HEAD", "--", "framework"]))
    support = out / "frozen_sources"
    support.mkdir()
    for p in (repo / "framework").glob("*.py"):
        shutil.copy2(p, support / p.name)
    shutil.copy2(legacy_path, out / "legacy_serving_runner.py")
    shutil.copy2(Path(__file__), out / "aligned_runner.py")
    shutil.copy2(Path(__file__).resolve().parent / "resource_monitor.py", out / "resource_monitor.py")
    shutil.copy2(kernel, out / "prefix_prefill_patched.py")
    shutil.copy2(numeric, out / "kernel_numeric_validation.json")
    frozen = out / "scenario"
    frozen.mkdir()
    shutil.copy2(scenario_path, frozen / scenario_path.name)
    shutil.copy2(gt / (SCENARIO + ".gt.json"), frozen / (SCENARIO + ".gt.json"))
    off = out / "behavior_off"
    off.mkdir()
    for name in ("run_log.jsonl", "run_summary.json"):
        shutil.copy2(source / name, off / name)
    off_score = score.score_run(public, gt, off / "run_log.jsonl", off / "score_report.json")
    quality_gate(off_score)
    writej(out / "procedure_flags.json", {
        "off_duplicate_need_reports": off_score["per_scenario"][SCENARIO]["need_discovery"]["duplicate_need_reports"],
        "note": "Duplicate reporting is retained; passing aggregate scores do not verify every procedure step."})
    requests = out / "trajectory/replay_requests.jsonl"
    export_logs(off / "run_log.jsonl", requests, out / "trajectory/exported_actions.jsonl")
    manifest.update(workload_sha256=sha(requests), requests_per_group=len(logs) * args.session_multiplier,
                    legacy_behavior_scores_copied=False)
    writej(out / "experiment_config.json", manifest)
    legacy.api_surface_preflight(out)
    if args.check_only:
        writej(out / "batch_status.json", dict(state="check_only_passed", timed_groups=0,
                                               inference_requests_sent=0))
        print("CHECK_ONLY_PASSED: no model loading, inference requests, or server stop/start.", flush=True)
        return 0
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total",
                                   "--format=csv,noheader"], text=True)
    require("T4" in gpu, "Expected the original T4 environment")
    (out / "gpu.txt").write_text(gpu)
    server = legacy.Server(out)
    lock_handles = []
    state, error = "failed", None
    try:
        for path in (historical / "outputs/.formal_qwen7b_perf.lock", repo / "outputs/.aligned_hpml.lock"):
            handle = path.open("a")
            lock_handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (repo / "outputs" / ("LATEST_ALIGNED_" + args.phase.upper() + ".txt")).write_text(str(out) + "\n")
        save_progress(out, plan, groups, "running")
        legacy.restore_existing_linux_swap()
        on = out / "behavior_on"
        print("Fresh ON behavior validation starting...", flush=True)
        server.ensure("on")
        writej(out / "behavior_on_initial_reset.json", server.reset("on"))
        run_replay([scenario_path], on, backend="vllm", cache_mode="on", model=MODEL,
                   temperature=0, max_tokens=2048, seed=42, timeout=360, max_steps_per_tick=3,
                   concurrency=1, gpu_tag="T4", dtype="half")
        on_score = score.score_run(public, gt, on / "run_log.jsonl", on / "score_report.json")
        require(readj(on / "run_summary.json")["failed_requests"] == 0, "ON behavior requests failed")
        quality_gate(on_score)
        flags = readj(out / "procedure_flags.json")
        flags["on_duplicate_need_reports"] = on_score["per_scenario"][SCENARIO]["need_discovery"]["duplicate_need_reports"]
        writej(out / "procedure_flags.json", flags)
        print("ON behavior passed. Starting", len(plan), "timed groups.", flush=True)
        exported = rows(requests)
        warmup_messages = max(exported, key=lambda r: len(json.dumps(r["messages"]))) ["messages"]
        for idx, item in enumerate(plan, 1):
            group = out / f"group_{idx:02d}_{item['cache_mode']}_c{item['concurrency']}_r{item['trial_idx']}"
            group.mkdir()
            row = dict(item, folder=str(group), status="running")
            groups.append(row)
            save_progress(out, plan, groups, "running")
            print(f"GROUP {idx}/{len(plan)}", item, flush=True)
            try:
                legacy.prepare_trial(server, item, warmup_messages, group)
                snapshot_server(server, group)
                offset = server.log.stat().st_size
                (group / "metrics_before.txt").write_bytes(legacy.request("/metrics"))
                report = recorded_benchmark(replay, requests, group, item["cache_mode"],
                                             item["concurrency"], args.session_multiplier)
                (group / "metrics_after.txt").write_bytes(legacy.request("/metrics"))
                (group / "server_timed_segment.log").write_text(legacy.log_since(server.log, offset))
                row.update(report["aggregate"], status="completed",
                           max_client_inflight=report["instrumentation"]["max_client_inflight"])
                print("COMPLETED:", {k: row[k] for k in ("total_timed_requests", "median_ttft_ms",
                                                        "p95_ttft_ms", "successful_rps")}, flush=True)
            except Exception as exc:
                row.update(status="failed", error=repr(exc))
                raise
            finally:
                writej(group / "summary.json", row)
                save_progress(out, plan, groups, "running")
        for c in sorted({p["concurrency"] for p in plan}):
            reports = {}
            for mode, behavior in (("off", off), ("on", on)):
                subset = [g for g in groups if g["cache_mode"] == mode and g["concurrency"] == c]
                target = out / f"replay_{mode}_c{c}.json"
                merged_report(replay, subset, target, mode, c, args.session_multiplier)
                score_path = out / f"score_{mode}_c{c}.json"
                score.score_run(public, gt, behavior / "run_log.jsonl", score_path, replay_path=target)
                reports[mode] = (target, score_path)
            comparison = compare.compare_runs(off / "run_summary.json", on / "run_summary.json",
                out / f"comparison_c{c}.json", off_log_path=off / "run_log.jsonl",
                on_log_path=on / "run_log.jsonl", off_score_path=reports["off"][1],
                on_score_path=reports["on"][1], off_replay_path=reports["off"][0],
                on_replay_path=reports["on"][0], out_md_path=out / f"comparison_c{c}.md")
            writej(out / f"paired_results_c{c}.json", [dict(trial_idx=t,
                off=next(g for g in groups if g["concurrency"] == c and g["trial_idx"] == t and g["cache_mode"] == "off"),
                on=next(g for g in groups if g["concurrency"] == c and g["trial_idx"] == t and g["cache_mode"] == "on"))
                for t in sorted({g["trial_idx"] for g in groups if g["concurrency"] == c})])
            print("COMPARISON c" + str(c), json.dumps(comparison["unified_pps"]), flush=True)
        require(all(sha(repo / p) == value for p, value in source_hashes.items()),
                "Framework changed during this batch; inspect artifacts before reporting")
        require(sha(log) == manifest["source_log_sha256"] and sha(requests) == manifest["workload_sha256"],
                "Behavior source or frozen workload changed during this batch")
        state = "completed"
    except Exception:
        error = traceback.format_exc()
        (out / "error.txt").write_text(error)
        print(error, file=sys.stderr, flush=True)
    finally:
        try:
            server.stop()
        except Exception:
            state = "failed"
            cleanup_error = traceback.format_exc()
            (out / "cleanup_error.txt").write_text(cleanup_error)
            error = (error or "") + cleanup_error
        for handle in lock_handles:
            handle.close()
        save_progress(out, plan, groups, state, error)
    print("BATCH", state.upper(), out, flush=True)
    return 0 if state == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
