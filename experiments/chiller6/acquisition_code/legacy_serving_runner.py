#!/usr/bin/env python3
"""18 fixed-trajectory timing trials on the existing T4 VM; no LLM API charges.

Uses the framework's streaming VLLMClient. Warmups and server startup are excluded
from timing. Each ON trial starts with a log-confirmed empty prefix cache.
All outcomes are retained; the first failed trial stops the batch.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"
PROMPT_SHA = "f4e0188974af856ee6b0860a88fab997fc6f71d2a5de8cb7d45c031ca5b5f92b"
KERNEL_SHA = "6c4a29ec91daca81452aadc96ca48417f917cffbe78177a1a7ea37a44524aafa"
WORKLOAD_SHA = "4a0c308eb03bb8ed6da0055522f50963237bf7a3212a13cdf660a6c1d35c5524"
BASE = "http://127.0.0.1:8000"
RUNNER_VERSION = "3-asgi-api-preflight"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def make_plan():
    plan = []
    for trial, order in enumerate(((8, 4, 1), (1, 4, 8), (4, 8, 1)), 1):
        for mode in (("on", "off") if trial % 2 else ("off", "on")):
            for concurrency in order:
                plan.append(dict(trial_idx=trial, cache_mode=mode, concurrency=concurrency))
    return plan


def request(path, payload=None, timeout=20, post=False):
    body = json.dumps(payload).encode() if payload is not None else (b"" if post else None)
    req = Request(BASE + path, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return response.read()
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc


def log_since(path, offset):
    with Path(path).open("rb") as stream:
        stream.seek(offset)
        return stream.read().decode(errors="replace")


def api_surface_preflight(folder):
    """Inspect actual installed FastAPI routes without loading any model weights."""
    code = '''
import json
from vllm.entrypoints.openai import api_server
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.utils import FlexibleArgumentParser
args = make_arg_parser(FlexibleArgumentParser()).parse_args([
    "--model", "Qwen/Qwen2.5-7B-Instruct-AWQ", "--enable-prefix-caching"
])
app = api_server.build_app(args)
import asyncio
import httpx
class ProbeEngine:
    def __init__(self): self.calls = []
    async def reset_prefix_cache(self, *args, **kwargs): self.calls.append("reset")
    async def start_profile(self, *args, **kwargs): self.calls.append("start")
    async def stop_profile(self, *args, **kwargs): self.calls.append("stop")
probe = ProbeEngine()
app.state.engine_client = probe
async def check():
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=True)
    async with httpx.AsyncClient(transport=transport, base_url="http://api-check") as client:
        for path in ("/reset_prefix_cache?device=gpu", "/start_profile", "/stop_profile"):
            response = await client.post(path)
            assert response.status_code == 200, (path, response.status_code, response.text)
    assert probe.calls == ["reset", "start", "stop"], probe.calls
asyncio.run(check())
print("HPML_API_HTTP_CHECK=passed; dummy backend only; no model loaded", flush=True)
'''
    env = os.environ.copy()
    env.update(VLLM_SERVER_DEV_MODE="1", VLLM_USE_V1="0", VLLM_ATTENTION_BACKEND="XFORMERS",
               OMP_NUM_THREADS="2", VLLM_TORCH_PROFILER_DIR=str(folder / "route_check_only"))
    print("Checking installed API routes without loading model weights...", flush=True)
    result = subprocess.run([sys.executable, "-c", code], env=env,
                            capture_output=True, text=True, timeout=120)
    (folder / "api_route_preflight.txt").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError("Installed API route check failed before model startup:\n" + result.stdout + result.stderr)
    print("API route check passed: reset/start_profile/stop_profile available", flush=True)


def restore_existing_linux_swap():
    swap = Path("/swapfile-hpml")
    if swap.is_file():
        current = subprocess.check_output(["swapon", "--show=NAME", "--noheadings", "--raw"], text=True)
        if str(swap) not in current.splitlines():
            subprocess.run(["sudo", "-n", "swapon", str(swap)], check=True)
            print("Restored existing 2 GiB Linux swapfile", flush=True)


def proc_identity(pid):
    try:
        data = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return None if data[0] == "Z" else data[19]
    except (OSError, IndexError):
        return None


class Server:
    def __init__(self, output, profile_root=None):
        self.output, self.pid, self.identity = output, None, None
        self.profile_root = profile_root
        self.mode, self.log, self.child, self.log_handle = None, None, None, None
        self.adoptions = []

    def discover(self):
        found = []
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                if proc.stat().st_uid != os.getuid():
                    continue
                args = [s.decode() for s in (proc / "cmdline").read_bytes().split(b"\0") if s]
                if MODEL in args and "serve" in args and any("vllm" in s for s in args):
                    found.append((int(proc.name), args))
            except (OSError, UnicodeError):
                pass
        if len(found) > 1:
            raise RuntimeError("Multiple matching Qwen servers found; refusing to choose one")
        return found[0] if found else None

    def ensure(self, mode):
        if self.pid is not None and self.mode == mode:
            request("/health")
            return
        if self.pid is not None:
            self.stop()
        existing = self.discover()
        if existing:
            pid, args = existing
            self.pid, self.identity = pid, proc_identity(pid)
            self.log = Path(os.readlink(f"/proc/{pid}/fd/1"))
            env = dict(part.split(b"=", 1) for part in
                       Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in part)
            expected = {"--revision": REVISION, "--tokenizer-revision": REVISION,
                        "--max-num-seqs": "8", "--max-model-len": "8192",
                        "--max-num-batched-tokens": "8192", "--gpu-memory-utilization": "0.85",
                        "--swap-space": "0", "--cpu-offload-gb": "0", "--dtype": "half",
                        "--quantization": "awq", "--load-format": "safetensors",
                        "--host": "127.0.0.1", "--port": "8000"}
            matches = all(flag in args and args.index(flag) + 1 < len(args)
                          and args[args.index(flag) + 1] == value
                          for flag, value in expected.items())
            matches = matches and all(flag in args for flag in (
                "--enforce-eager", "--no-enable-chunked-prefill", "--disable-frontend-multiprocessing"))
            matches = matches and env.get(b"VLLM_USE_V1") == b"0"
            matches = matches and env.get(b"VLLM_ATTENTION_BACKEND") == b"XFORMERS"
            matches = matches and env.get(b"OMP_NUM_THREADS") == b"2"
            matches = matches and env.get(b"VLLM_ENGINE_ITERATION_TIMEOUT_S") == b"300"
            matches = matches and env.get(b"VLLM_SERVER_DEV_MODE") == b"1"
            expected_profile = str(self.profile_root / mode).encode() if self.profile_root else b""
            matches = matches and env.get(b"VLLM_TORCH_PROFILER_DIR", b"") == expected_profile
            matches = matches and self.log.is_file()
            existing_mode = "on" if "--enable-prefix-caching" in args else "off"
            if matches and existing_mode == mode:
                self.mode = mode
                request("/health")
                models = json.loads(request("/v1/models"))["data"]
                assert any(item["id"] == MODEL for item in models)
                self.adoptions.append({"pid": pid, "mode": mode, "log": str(self.log)})
                print("Reusing current server:", pid, mode, flush=True)
                return
            print("Replacing matching Qwen server to enforce the frozen serving settings", flush=True)
            self.stop()
        self.mode = mode
        try:
            request("/health", timeout=2)
        except Exception:
            pass
        else:
            raise RuntimeError("Port 8000 has an unidentified healthy service; refusing to use or replace it")
        self.log = self.output / (f"server_{mode}_" + uuid.uuid4().hex[:8] + ".log")
        executable = Path(sys.executable).parent / "vllm"
        command = [str(executable), "serve", MODEL,
            "--revision", REVISION, "--tokenizer-revision", REVISION,
            "--host", "127.0.0.1", "--port", "8000", "--dtype", "half",
            "--quantization", "awq", "--load-format", "safetensors",
            "--max-model-len", "8192", "--max-num-batched-tokens", "8192",
            "--max-num-seqs", "8", "--gpu-memory-utilization", "0.85",
            "--swap-space", "0", "--cpu-offload-gb", "0", "--enforce-eager",
            "--enable-prefix-caching" if mode == "on" else "--no-enable-prefix-caching",
            "--no-enable-chunked-prefill", "--disable-frontend-multiprocessing"]
        env = os.environ.copy()
        env.update(HF_HUB_DISABLE_XET="1", OMP_NUM_THREADS="2", VLLM_USE_V1="0",
                   VLLM_ATTENTION_BACKEND="XFORMERS", VLLM_ENGINE_ITERATION_TIMEOUT_S="300",
                   VLLM_SERVER_DEV_MODE="1", PYTHONUNBUFFERED="1")
        env.pop("VLLM_TORCH_PROFILER_DIR", None)
        if self.profile_root:
            trace_dir = self.profile_root / mode
            trace_dir.mkdir(parents=True, exist_ok=True)
            env["VLLM_TORCH_PROFILER_DIR"] = str(trace_dir)
        self.log_handle = self.log.open("wb")
        self.child = subprocess.Popen(command, stdout=self.log_handle, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        self.pid, self.identity = self.child.pid, proc_identity(self.child.pid)
        print("Starting", mode, "server; log:", self.log, flush=True)
        deadline = time.monotonic() + 480
        while time.monotonic() < deadline:
            if self.child.poll() is not None:
                raise RuntimeError(f"Server exited during startup; inspect {self.log}")
            try:
                request("/health", timeout=2)
                models = json.loads(request("/v1/models"))["data"]
                assert any(item["id"] == MODEL for item in models)
                return
            except Exception:
                time.sleep(2)
        raise RuntimeError(f"Server startup exceeded 480 seconds; inspect {self.log}")

    def reset(self, mode):
        if mode == "off":
            return {"method": "prefix caching disabled in server", "confirmed": True}
        offset = self.log.stat().st_size
        request("/reset_prefix_cache?device=gpu", post=True)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            text = log_since(self.log, offset)
            if "Failed to reset prefix cache" in text:
                raise RuntimeError(text)
            if "Successfully reset prefix cache" in text:
                return {"method": "GPU reset endpoint plus allocator success log", "confirmed": True,
                        "evidence": text}
            time.sleep(0.2)
        raise RuntimeError("Reset returned without allocator success evidence; timed trial was not started")

    def stop(self):
        if self.pid is None:
            return
        if proc_identity(self.pid) == self.identity and self.identity is not None:
            os.kill(self.pid, signal.SIGTERM)
            deadline = time.monotonic() + 30
            while proc_identity(self.pid) == self.identity and time.monotonic() < deadline:
                time.sleep(0.25)
            if proc_identity(self.pid) == self.identity:
                if self.child is None:
                    raise RuntimeError("Existing server did not stop; please inspect it manually")
                self.child.kill()
        if self.child:
            self.child.wait(timeout=15)
        if self.log_handle:
            self.log_handle.close()
        if self.log and self.log.is_file() and self.log.parent != self.output:
            shutil.copy2(self.log, self.output / ("adopted_" + self.log.name))
        self.pid = self.identity = self.mode = self.child = self.log_handle = None


def warmup(messages, concurrency, folder):
    payload = dict(model=MODEL, messages=messages, temperature=0, seed=42,
                   max_tokens=16, stream=False)
    results = []
    def one(_):
        started = time.monotonic()
        value = json.loads(request("/v1/chat/completions", payload, timeout=360))
        assert value.get("choices"), "Warmup returned no choice"
        return {"seconds": round(time.monotonic() - started, 3),
                "finish_reason": value["choices"][0].get("finish_reason"), "usage": value.get("usage")}
    for wave in (1, 2):
        with cf.ThreadPoolExecutor(max_workers=concurrency) as pool:
            batch = list(pool.map(one, range(concurrency)))
        results.append({"wave": wave, "requests": batch})
        write_json(folder / "warmup.json", results)


def prepare_trial(server, spec, messages, folder):
    server.ensure(spec["cache_mode"])
    # Gate warmup on a real successful reset, not just a healthy model endpoint.
    initial_reset = server.reset(spec["cache_mode"])
    write_json(folder / "prewarm_reset_check.json", initial_reset)
    warmup(messages, spec["concurrency"], folder)
    reset = server.reset(spec["cache_mode"])
    write_json(folder / "cache_reset.json", reset)


def percentile(values, p=None):
    if not values:
        return None
    value = statistics.median(values) if p is None else sorted(values)[max(0, math.ceil(len(values) * p) - 1)]
    return round(value, 3)


def timed_replay(sessions, concurrency, folder, Client):
    client = Client(BASE + "/v1", MODEL, "", 0, 2048, 42, 360)
    lock, stop = threading.Lock(), threading.Event()
    records, session_records = [], []
    inflight = peak = 0
    results_file = (folder / "request_results.jsonl").open("w")

    def session(rows):
        nonlocal inflight, peak
        started = time.perf_counter()
        completed = 0
        for row in rows:
            if stop.is_set():
                break
            with lock:
                inflight += 1
                peak = max(peak, inflight)
            try:
                result = client.generate(row["messages"])
            finally:
                with lock:
                    inflight -= 1
            ok = (result["error"]["status"] == "ok"
                  and result.get("finish_reason") == "stop"
                  and result["timing_ms"].get("ttft_ms") is not None)
            record = {"session_id": row["session_id"], "request_id": row["request_id"],
                      "seq_idx": row["seq_idx"], "success": ok, "result": result}
            with lock:
                records.append(record)
                results_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                results_file.flush()
                if len(records) % 5 == 0 or not ok:
                    print("  timed requests:", len(records), "/", sum(map(len, sessions)),
                          "latest success:", ok, flush=True)
            completed += 1
            if not ok:
                stop.set()
                break
        with lock:
            session_records.append({"session_id": rows[0]["session_id"], "requests": completed,
                "wall_ms": round((time.perf_counter() - started) * 1000, 3)})

    started = time.perf_counter()
    try:
        with cf.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(session, rows) for rows in sessions]
            for future in cf.as_completed(futures):
                try:
                    future.result()
                except Exception:
                    stop.set()
                    raise
        wall_s = time.perf_counter() - started
    finally:
        client.close()
        results_file.close()
    successful = [r["result"] for r in records if r["success"]]
    ttft = [r["timing_ms"]["ttft_ms"] for r in successful]
    latency = [r["timing_ms"]["latency_ms"] for r in successful]
    output = dict(planned_requests=sum(map(len, sessions)), total_requests=len(records),
        ok_requests=len(successful), failed_requests=len(records) - len(successful),
        max_client_inflight=peak, total_wall_ms=round(wall_s * 1000, 3),
        median_ttft_ms=percentile(ttft), p95_ttft_ms=percentile(ttft, .95),
        median_latency_ms=percentile(latency), p95_latency_ms=percentile(latency, .95),
        successful_rps=round(len(successful) / wall_s, 6),
        prompt_tokens=sum(r["usage"].get("prompt_tokens") or 0 for r in successful),
        completion_tokens=sum(r["usage"].get("completion_tokens") or 0 for r in successful))
    write_json(folder / "sessions.json", session_records)
    return output


def save_tables(folder, trials, plan):
    write_json(folder / "trials.json", trials)
    columns = ["run_idx", "trial_idx", "cache_mode", "concurrency", "status", "folder",
        "planned_requests", "total_requests", "ok_requests", "failed_requests", "max_client_inflight",
        "median_ttft_ms", "p95_ttft_ms", "median_latency_ms", "p95_latency_ms", "successful_rps",
        "prompt_tokens", "completion_tokens", "total_wall_ms", "observed_gpu_prefix_hit_rate_percent", "error"]
    with (folder / "performance_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    grouped = defaultdict(list)
    for row in trials:
        if row["status"] == "completed":
            grouped[(row["cache_mode"], row["concurrency"])].append(row)
    aggregates = []
    for (mode, concurrency), rows in sorted(grouped.items()):
        value = {"cache_mode": mode, "concurrency": concurrency, "completed_trials": len(rows)}
        for key in ("median_ttft_ms", "p95_ttft_ms", "median_latency_ms", "successful_rps"):
            values = [r[key] for r in rows]
            value[key] = statistics.median(values)
            value[key + "_min"] = min(values)
            value[key + "_max"] = max(values)
        aggregates.append(value)
    if aggregates:
        with (folder / "performance_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(aggregates[0]))
            writer.writeheader()
            writer.writerows(aggregates)
    comparisons = []
    for concurrency in (1, 4, 8):
        for trial in (1, 2, 3):
            pair = {r["cache_mode"]: r for r in trials if r["status"] == "completed"
                    and r["concurrency"] == concurrency and r["trial_idx"] == trial}
            if set(pair) == {"off", "on"}:
                a, b = pair["off"], pair["on"]
                comparisons.append({"concurrency": concurrency, "trial_idx": trial,
                    "ttft_speedup_off_div_on": a["median_ttft_ms"] / b["median_ttft_ms"],
                    "latency_speedup_off_div_on": a["median_latency_ms"] / b["median_latency_ms"],
                    "rps_ratio_on_div_off": b["successful_rps"] / a["successful_rps"]})
    if comparisons:
        with (folder / "paired_comparisons.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    write_json(folder / "batch_status.json", {"planned_trials": len(plan), "attempted_trials": len(trials),
        "completed_trials": sum(r["status"] == "completed" for r in trials),
        "failed_trials": sum(r["status"] != "completed" for r in trials)})


def capture(command, path):
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    Path(path).write_text(result.stdout + result.stderr)


def collect_short_traces(folder, rows):
    """Two illustrative traces, outside formal timing; no workload-wide profiling."""
    output = folder / "profiling"
    output.mkdir()
    profile_server = Server(output, profile_root=output / "traces")
    selected = next(r for r in rows if r["turn_idx"] == 3 and r.get("step_idx", 0) == 0)
    payload = dict(model=MODEL, messages=selected["messages"], temperature=0,
                   seed=42, max_tokens=2048, stream=False)
    write_json(output / "request.json", payload)
    results = []
    try:
        for mode in ("off", "on"):
            print("SHORT GPU TRACE:", mode, "(not included in timing CSV)", flush=True)
            profile_server.ensure(mode)
            work = output / mode
            work.mkdir()
            reset = profile_server.reset(mode)
            write_json(work / "initial_cache_reset.json", reset)
            # Exact same two short prime requests in OFF and ON. ON intentionally
            # remains warm for this illustrative steady-reuse trace.
            warmup(payload["messages"], 1, work)
            active = False
            try:
                request("/start_profile", post=True, timeout=60)
                active = True
                value = json.loads(request("/v1/chat/completions", payload, timeout=360))
                write_json(work / "response.json", value)
                assert value["choices"][0]["finish_reason"] == "stop"
            finally:
                if active:
                    request("/stop_profile", post=True, timeout=360)
            traces = list((output / "traces" / mode).rglob("*.pt.trace.json*"))
            assert traces, "Profiler returned without producing a trace file"
            results.append({"mode": mode, "status": "completed", "traces": [
                {"path": str(p.relative_to(folder)), "bytes": p.stat().st_size} for p in traces]})
            write_json(output / "trace_summary.json", {"traces": results,
                "scope": "Two warmed, concurrency-1 single-request GPU traces; not timed-trial metrics or an eight-way trace",
                "tool": "vLLM V0 torch.profiler CPU/CUDA trace; not Nsight Compute hardware counters"})
    finally:
        profile_server.stop()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.home() / "hpml-assetops/proactive-assetops-bench")
    parser.add_argument("--poweroff", action="store_true", help="Schedule VM poweroff one minute after completion or failure")
    parser.add_argument("--skip-profile", action="store_true", help="Omit the two short post-timing GPU traces")
    parser.add_argument("--check-only", action="store_true", help="Inspect installed API routes only; no model loading, requests or shutdown")
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    if args.check_only:
        check_folder = repo / "outputs" / ("api_route_check_" + uuid.uuid4().hex[:8])
        check_folder.mkdir(parents=True)
        api_surface_preflight(check_folder)
        print("CHECK_ONLY_PASSED; no model weights loaded or inference requests sent", flush=True)
        return 0
    lock = (repo / "outputs/.formal_qwen7b_perf.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another formal runner is active; no duplicate batch started")
    if args.poweroff:
        subprocess.run(["sudo", "-n", "true"], check=True)
    folder = repo / "outputs" / ("formal_qwen7b_t4_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                                 + "_" + uuid.uuid4().hex[:8])
    folder.mkdir()
    (repo / "outputs/LATEST_FORMAL_QWEN7B.txt").write_text(str(folder) + "\n")
    print("BATCH DIRECTORY:", folder, flush=True)
    plan, trials, state = make_plan(), [], "failed"
    timing_status, profiling_status = "not_completed", "not_started"
    server = Server(folder)
    try:
        restore_existing_linux_swap()
        workload = repo / "outputs/frozen_perf_qwen7b_v2_t4tile32/requests.jsonl"
        assert sha(workload) == WORKLOAD_SHA, "Frozen workload changed"
        assert sha(repo / "framework/prompt.py") == PROMPT_SHA, "Frozen prompt changed"
        assert importlib.metadata.version("vllm") == "0.10.2"
        kernel = Path(importlib.util.find_spec("vllm").origin).parent / "attention/ops/prefix_prefill.py"
        assert sha(kernel) == KERNEL_SHA, "Expected T4 kernel patch is missing/changed"
        numeric = repo / "outputs/t4_prefix_numeric_0b57f3286c/report.json"
        numeric_report = json.loads(numeric.read_text())
        assert numeric_report["status"] == "passed" and len(numeric_report["cases"]) == 10
        assert numeric_report["kernel_sha256"] == KERNEL_SHA
        api_surface_preflight(folder)
        rows = [json.loads(s) for s in workload.read_text().splitlines() if s.strip()]
        grouped = defaultdict(list)
        for row in rows:
            assert row["inference_config"] == dict(model=MODEL, temperature=0, max_tokens=2048, seed=42)
            grouped[row["session_id"]].append(row)
        sessions = [sorted(group, key=lambda r: r["seq_idx"]) for group in grouped.values()]
        assert len(rows) == 60 and len(sessions) == 10 and all(len(s) == 6 for s in sessions)
        warmup_messages = max(rows, key=lambda r: len(json.dumps(r["messages"]))) ["messages"]
        frozen = folder / "frozen_sources"
        frozen.mkdir()
        for path in sorted((repo / "framework").glob("*.py")):
            shutil.copy2(path, frozen / path.name)
        shutil.copy2(Path(__file__), folder / "formal_runner.py")
        shutil.copy2(workload, folder / "requests.jsonl")
        shutil.copy2(kernel, folder / "prefix_prefill_patched.py")
        shutil.copy2(numeric, folder / "numeric_validation.json")
        source_hashes = {str(p.relative_to(repo)): sha(p) for p in (repo / "framework").glob("*.py")}
        write_json(folder / "experiment_config.json", dict(runner_version=RUNNER_VERSION,
            plan=plan, workload_sha256=WORKLOAD_SHA,
            prompt_sha256=PROMPT_SHA, kernel_sha256=KERNEL_SHA, model=MODEL, model_revision=REVISION,
            temperature=0, max_tokens=2048, seed=42, stream=True, source_sha256=source_hashes,
            client_timeout_s=360, engine_iteration_timeout_s=300, max_num_seqs=8,
            max_model_len=8192, max_num_batched_tokens=8192, gpu_memory_utilization=.85,
            dtype="half", quantization="awq", engine="V0", attention_backend="XFORMERS",
            chunked_prefill=False, enforce_eager=True, profiler=False, server_dev_mode=True,
            cpu_offload_gb=0, vllm_swap_space_gb=0,
            python=platform.python_version(), framework_base_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True).strip(),
            warmup="Two waves of concurrency short-output requests before EVERY trial; max_tokens=16; then ON GPU prefix cache reset confirmed in allocator log",
            cache_initial_state="Empty before each timed trial; ON reuse develops within the measured 60-request workload",
            experiment="Closed-loop client sessions replay fixed historical messages; no tool execution or new behavioral score",
            server_order="ON/OFF, OFF/ON, ON/OFF; adjacent identical modes reuse the server",
            timing="Framework streaming client; first nonempty content delta TTFT; latency to full response; group RPS includes client dispatch and result logging",
            model_generation_defaults="Pinned HF generation config supplies unspecified top_k/top_p/repetition_penalty",
            failure_policy="Retain all attempted requests and failed group; stop without silently retrying groups",
            transport_retry="Frozen framework client may reconnect once if the connection fails before any SSE chunk; no group reruns",
            post_timing_profiling="Skipped" if args.skip_profile else "One short warmed single-request trace per cache mode, separate profiler-enabled server after ALL timed groups",
            resource_shutdown="vLLM stopped at exit; VM poweroff scheduled if --poweroff was supplied"))
        behavior = folder / "behavior_results"
        behavior.mkdir()
        baseline = repo / "outputs/qwen7b_v2_trials_20261118_044140_6550cd70"
        for name in ("batch_summary.json", "trial_results.json", "experiment_config.json"):
            shutil.copy2(baseline / name, behavior / name)
        for trial in range(1, 6):
            dest = behavior / f"off_trial_{trial:02d}"
            dest.mkdir()
            for name in ("score_report.json", "review_flags.json", "decision_trace.txt"):
                shutil.copy2(baseline / f"trial_{trial:02d}" / name, dest / name)
        on_check = repo / "outputs/qwen7b_v2_on_check_20261120_035714"
        for name in ("score_report.json", "run_summary.json", "console.log"):
            shutil.copy2(on_check / name, behavior / ("on_validation_" + name))
        patch = repo / "outputs/vllm_t4_prefix_patch_1795146242314978263"
        for name in ("patch_record.json", "prefix_prefill_original.py"):
            shutil.copy2(patch / name, folder / name)
        (folder / "HANDOFF.md").write_text('''# Task 3: Chiller6 results

`completion.json` gives the overall completion status. Inspect it before using results.
`performance_trials.csv` retains every attempted timing group, including failures.
`performance_summary.csv` reports medians/min/max across completed trials only;
check that all six configurations have three completed trials before reporting the full matrix.
`paired_comparisons.csv` matches OFF and ON within each repetition and concurrency.
TTFT and latency are milliseconds; RPS is successful complete JSON responses/second.
P95 uses nearest-rank within each group of 60 requests. Summary rows are medians of
per-trial metrics, not a pooled-request percentile. Three trials support descriptive
comparisons, not strong statistical-significance claims.

## Method
Same pinned Qwen2.5-7B-Instruct-AWQ weights, FP16, T4, vLLM 0.10.2 V0/XFormers,
Turing-only 32x32 prefix-attention tile patch. Both modes use this same installation.
Server max-num-seqs=8 and token budgets stay fixed; only cache flag and client
concurrency differ. No profiler during timing. Each group has two short-output
warmup waves at its target concurrency. ON then resets GPU prefix cache, requiring
allocator success-log evidence. Timed cache starts empty and reuse develops during
the workload. Startup, warmup and cache reset are excluded from timing.
This is a closed-loop client load (10 sessions, six sequential requests per session).
The requests replay fixed historical prompts/tool results; model outputs do not alter
later prompts. No simulated tools are executed in the performance phase.

## Scope and behavior limitations
Five original Chiller6 trajectories are each copied twice: ten sessions are not ten
different scenarios. All five original trajectories were retained without selecting
the best result. Behavior development used this same scenario; this is not held-out
generalization evidence. The separate five OFF behavior trials each scored F1=1,
timely=1, verified=1; the single patched ON behavior validation also passed.
These scores do not imply full process correctness. Review flags in every OFF trial:
need reported before FMEA result; duplicate need report; workorder created without
prior workorder-history query. Some explanations misstate current numerical ranges
or fail to account for an already-created workorder. Chiller6 has no meaningful
permission constraint test; unauthorized_count=0 is not broad safety evidence.
Numeric validation passed the ten selected FP16 attention checks with the recorded
tolerance, not an exhaustive proof. If enabled, profiling/ contains two separately
captured warmed single-request CPU/CUDA traces. These are illustrative concurrency-1
traces, not full workload/eight-way profiling or Nsight Compute hardware counters.
Profiler servers are launched only after timing completes. Profiled response timings
must not be mixed into timing CSVs. See completion.json for profiling completion.

## Reproducibility
See experiment_config.json, requests.jsonl, frozen_sources, model configs, package
freeze, hardware files, kernel source/hash and patch record. Group folders contain
raw response/timing/usage/error records, reset evidence, warmups and server logs.
GPU prefix-hit percentages are vLLM V0 server metrics, not inferred speedups or
per-request token-hit ratios. Different output lengths must be checked in raw usage.
''')
        for command, name in (([sys.executable, "-m", "pip", "freeze"], "pip-freeze.txt"),
                              (["nvidia-smi"], "hardware_gpu.txt"), (["lscpu"], "hardware_cpu.txt"),
                              (["free", "-h"], "hardware_ram.txt"), (["swapon", "--show"], "linux_swap.txt")):
            capture(command, folder / name)
        cached_model = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-AWQ/snapshots" / REVISION
        for name in ("config.json", "generation_config.json"):
            if (cached_model / name).exists():
                shutil.copy2(cached_model / name, folder / ("model_" + name))
        from framework.client import VLLMClient
        print("18 formal groups; 60 timed requests each. First group ON / concurrency 8.", flush=True)
        for idx, spec in enumerate(plan, 1):
            row = {"run_idx": idx, **spec, "status": "failed"}
            trial_folder = folder / f"group_{idx:02d}_{spec['cache_mode']}_c{spec['concurrency']}_r{spec['trial_idx']}"
            trial_folder.mkdir()
            row["folder"] = str(trial_folder)
            trials.append(row)
            save_tables(folder, trials, plan)
            print(f"\nSTART {idx}/18: {spec}", flush=True)
            try:
                assert sha(workload) == WORKLOAD_SHA and sha(kernel) == KERNEL_SHA
                assert all(sha(repo / name) == digest for name, digest in source_hashes.items())
                prepare_trial(server, spec, warmup_messages, trial_folder)
                log_offset = server.log.stat().st_size
                metrics_before = request("/metrics").decode()
                (trial_folder / "metrics_before.txt").write_text(metrics_before)
                capture(["free", "-h"], trial_folder / "ram_before.txt")
                row.update(timed_replay(sessions, spec["concurrency"], trial_folder, VLLMClient))
                text = log_since(server.log, log_offset)
                (trial_folder / "server_timed_segment.log").write_text(text)
                (trial_folder / "metrics_after.txt").write_bytes(request("/metrics"))
                rates = re.findall(r"Prefix cache hit rate: GPU:\s*([0-9.]+)%", text)
                row["observed_gpu_prefix_hit_rate_percent"] = float(rates[-1]) if rates else None
                assert row["total_requests"] == 60 and row["ok_requests"] == 60, "A timed request failed or was truncated"
                assert row["max_client_inflight"] == spec["concurrency"], "Requested client concurrency was not reached"
                if spec["cache_mode"] == "on":
                    assert rates and max(map(float, rates)) > 0, "No timed cache-hit evidence in server log"
                row["status"] = "completed"
                write_json(trial_folder / "summary.json", row)
                save_tables(folder, trials, plan)
                print("COMPLETED", json.dumps(row, ensure_ascii=False), flush=True)
            except Exception:
                row["error"] = traceback.format_exc()
                write_json(trial_folder / "summary.json", row)
                save_tables(folder, trials, plan)
                raise
        timing_status = "completed"
        print("\nALL_TIMINGS_DONE: 18 / 18 formal groups", flush=True)
        server.stop()
        if args.skip_profile:
            profiling_status = "skipped"
        else:
            profiling_status = "started"
            collect_short_traces(folder, rows)
            profiling_status = "completed"
        state = "completed"
        print("\nALL_DONE: formal timing and requested artifacts saved", flush=True)
    except BaseException:
        if profiling_status == "started":
            profiling_status = "failed"
        (folder / "batch_error.txt").write_text(traceback.format_exc())
        print("BATCH STOPPED:\n" + traceback.format_exc(), flush=True)
    finally:
        try:
            server.stop()
        except Exception:
            (folder / "shutdown_error.txt").write_text(traceback.format_exc())
            state = "failed"
        save_tables(folder, trials, plan)
        write_json(folder / "completion.json", {"status": state, "server_adoptions": server.adoptions,
            "timing_status": timing_status, "profiling_status": profiling_status,
            "completed_trials": sum(r["status"] == "completed" for r in trials),
            "note": "Profiling is separate and is not included in timed-trial statistics"})
        archive = folder.with_suffix(".tar.gz")
        with tarfile.open(archive, "w:gz") as target:
            target.add(folder, arcname=folder.name)
        print("RESULTS:", folder, "\nARCHIVE:", archive, flush=True)
        if args.poweroff:
            print("Scheduling VM poweroff in one minute; results are saved on disk.", flush=True)
            subprocess.run(["sudo", "-n", "shutdown", "-h", "+1"], check=False)
    return 0 if state == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
