"""CLI 6: Concurrent fixed-trajectory replay benchmarker with strict intra-session ordering."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from framework import SCHEMA_VERSION
from framework.client import MockClient, VLLMClient


def _stat(values: list[float], pct: float | None = None) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if pct is None:
        mid = len(s) // 2
        val = s[mid] if len(s) % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0
    else:
        val = s[max(0, min(len(s) - 1, math.ceil(pct * len(s)) - 1))]
    return round(val, 3)


def _mean_std(values: list[float | None]) -> dict[str, float | None]:
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return {"mean": None, "std": None}
    mean = sum(xs) / len(xs)
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return {"mean": round(mean, 3), "std": round(std, 3)}


def _tag_messages(messages: list[dict[str, str]], epoch_id: int | None, clone_idx: int | None) -> list[dict[str, str]]:
    if not messages or (epoch_id is None and clone_idx is None):
        return messages
    m0 = messages[0]
    content = m0["content"]
    if clone_idx is not None:
        marker = "SCENARIO_CONTEXT_JSON:"
        pos = content.find(marker)
        tag = f"[SESSION_CLONE:{clone_idx:02d}]\n"
        content = (content[:pos] + tag + content[pos:]) if pos != -1 else (content + "\n" + tag)
    if epoch_id is not None:
        content = f"[BENCH_EPOCH:{epoch_id:04d}]\n{content}"
    return [{"role": m0["role"], "content": content}, *messages[1:]]


def _run_session(
    reqs: list[dict[str, Any]],
    client: MockClient | VLLMClient,
    epoch_id: int | None = None,
    clone_idx: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    results = []
    for r in reqs:
        seq_idx = int(r.get("seq_idx", r.get("turn_idx", 0)))
        res = client.generate(_tag_messages(r["messages"], epoch_id, clone_idx))
        results.append((seq_idx, res))
    return {"wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 3), "results": results}


def run_benchmark(
    requests_path: Path,
    out_path: Path,
    backend: str = "mock",
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str | None = None,
    api_key: str = "",
    cache_mode: str = "off",
    concurrency: int = 1,
    warmup_sessions: int = 0,
    repeats: int = 1,
    gpu_tag: str = "local_cpu",
    dtype: str = "na",
    timeout: float = 60.0,
    isolate_repeat_cache: bool = True,
    session_multiplier: int = 1,
) -> dict[str, Any]:
    """Replay fixed request trajectories concurrently across sessions while preserving intra-session order."""
    if session_multiplier < 1:
        raise ValueError(f"session_multiplier must be >= 1, got {session_multiplier}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    first_cfg: dict[str, Any] = {}
    with requests_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if not first_cfg:
                first_cfg = row.get("inference_config") or {}
            grouped[row["session_id"]].append(row)

    base_sessions: list[list[dict[str, Any]]] = []
    for reqs in grouped.values():
        reqs.sort(key=lambda r: (int(r.get("seq_idx", r.get("replay_seq", r.get("turn_idx", 0)))), int(r.get("replay_seq", 0))))
        base_sessions.append(reqs)
    if not base_sessions:
        raise ValueError(f"No sessions found in {requests_path}")

    # Expand sessions if session_multiplier > 1 (preserving shared GLOBAL_SYSTEM_PREFIX across clones)
    sessions: list[tuple[list[dict[str, Any]], int | None]] = [
        (sess, c_idx if session_multiplier > 1 else None)
        for c_idx in range(session_multiplier)
        for sess in base_sessions
    ]
    use_epoch = isolate_repeat_cache and (warmup_sessions > 0 or repeats > 1)

    resolved_model = model or first_cfg.get("model") or ("mock-heuristic" if backend == "mock" else "Qwen/Qwen2.5-7B-Instruct")
    temperature = float(first_cfg.get("temperature", 0.0))
    max_tokens = int(first_cfg.get("max_tokens", 256))
    raw_seed = first_cfg.get("seed", 42)
    seed: int | None = int(raw_seed) if raw_seed is not None else None

    client: MockClient | VLLMClient
    if backend == "mock":
        client = MockClient(mode="heuristic")
    elif backend == "vllm":
        client = VLLMClient(base_url, resolved_model, api_key, temperature, max_tokens, seed, timeout)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    def _dispatch(sess_list: list[tuple[list[dict[str, Any]], int | None]], epoch_id: int | None) -> list[dict[str, Any]]:
        if concurrency <= 1:
            return [_run_session(s, client, epoch_id, c_idx) for s, c_idx in sess_list]
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            return [f.result() for f in [pool.submit(_run_session, s, client, epoch_id, c_idx) for s, c_idx in sess_list]]

    all_ttft: list[float] = []
    all_lat: list[float] = []
    all_sess_wall: list[float] = []
    repeat_walls: list[float] = []
    repeats_detail: list[dict[str, Any]] = []
    seq_buckets: dict[int, list[tuple[float | None, int | None, int | None]]] = defaultdict(list)
    tot_reqs = tot_ok = tot_fail = tot_prompt = tot_comp = tot_cached = 0
    saw_cached = False

    try:
        if warmup_sessions > 0:
            warmup_list = [sessions[i % len(sessions)] for i in range(warmup_sessions)]
            _dispatch(warmup_list, 0 if use_epoch else None)

        for rep_idx in range(repeats):
            rep_t0 = time.perf_counter_ns()
            sess_outcomes = _dispatch(sessions, (rep_idx + 1) if use_epoch else None)
            rep_wall = round((time.perf_counter_ns() - rep_t0) / 1e6, 3)
            repeat_walls.append(rep_wall)

            rep_ttft: list[float] = []
            rep_lat: list[float] = []
            rep_ok = rep_fail = rep_cached = 0
            rep_saw_cached = False
            for so in sess_outcomes:
                all_sess_wall.append(so["wall_ms"])
                for seq_idx, res in so["results"]:
                    tot_reqs += 1
                    if res["error"]["status"] == "ok":
                        rep_ok += 1
                        tot_ok += 1
                    else:
                        rep_fail += 1
                        tot_fail += 1
                    t_val = float(res["timing_ms"]["ttft_ms"]) if res["timing_ms"]["ttft_ms"] is not None else None
                    if t_val is not None:
                        rep_ttft.append(t_val)
                        all_ttft.append(t_val)
                    if res["timing_ms"]["latency_ms"] is not None:
                        v = float(res["timing_ms"]["latency_ms"])
                        rep_lat.append(v)
                        all_lat.append(v)
                    p_tok = res["usage"].get("prompt_tokens")
                    c_tok = res["usage"].get("cached_tokens")
                    seq_buckets[seq_idx].append((t_val, int(p_tok) if p_tok is not None else None, int(c_tok) if c_tok is not None else None))
                    tot_prompt += int(p_tok or 0)
                    tot_comp += int(res["usage"].get("completion_tokens") or 0)
                    if c_tok is not None:
                        c_val = int(c_tok)
                        rep_saw_cached = saw_cached = True
                        rep_cached += c_val
                        tot_cached += c_val

            repeats_detail.append({
                "repeat_idx": rep_idx,
                "wall_ms": rep_wall,
                "ok_requests": rep_ok,
                "failed_requests": rep_fail,
                "median_ttft_ms": _stat(rep_ttft),
                "p95_ttft_ms": _stat(rep_ttft, 0.95),
                "p99_ttft_ms": _stat(rep_ttft, 0.99),
                "median_latency_ms": _stat(rep_lat),
                "p95_latency_ms": _stat(rep_lat, 0.95),
                "successful_rps": round(rep_ok / (rep_wall / 1000.0), 2) if rep_wall > 0 else 0.0,
                "cached_tokens": rep_cached if rep_saw_cached else None,
            })
    finally:
        if isinstance(client, VLLMClient):
            client.close()

    by_seq_idx: dict[str, dict[str, Any]] = {}
    for k in sorted(seq_buckets):
        items = seq_buckets[k]
        ttfts = [t for t, _, _ in items if t is not None]
        ps = [p for _, p, _ in items if p is not None]
        cs = [c for _, _, c in items if c is not None]
        by_seq_idx[str(k)] = {
            "count": len(items),
            "median_ttft_ms": _stat(ttfts),
            "p95_ttft_ms": _stat(ttfts, 0.95),
            "mean_prompt_tokens": round(sum(ps) / len(ps), 2) if ps else None,
            "mean_cached_tokens": round(sum(cs) / len(cs), 2) if cs else None,
        }

    total_wall_ms = round(sum(repeat_walls), 3)
    hit_rate = round(tot_cached / tot_prompt, 6) if (saw_cached and tot_prompt > 0) else None
    report = {
        "schema_version": SCHEMA_VERSION,
        "backend": backend,
        "model": resolved_model,
        "cache_mode": cache_mode,
        "experiment_meta": {
            "concurrency": concurrency,
            "effective_concurrency": min(concurrency, len(sessions)),
            "session_multiplier": session_multiplier,
            "isolate_repeat_cache": isolate_repeat_cache,
            "warmup_sessions": warmup_sessions,
            "repeats": repeats,
            "gpu_tag": gpu_tag,
            "dtype": dtype,
        },
        "trajectory_stats": {
            "num_sessions": len(sessions),
            "requests_per_repeat": sum(len(s) for s, _ in sessions),
        },
        "aggregate": {
            "total_timed_requests": tot_reqs,
            "ok_requests": tot_ok,
            "failed_requests": tot_fail,
            "total_wall_ms": total_wall_ms,
            "mean_repeat_wall_ms": round(total_wall_ms / repeats, 3) if repeats else 0.0,
            "median_ttft_ms": _stat(all_ttft),
            "p95_ttft_ms": _stat(all_ttft, 0.95),
            "p99_ttft_ms": _stat(all_ttft, 0.99),
            "median_latency_ms": _stat(all_lat),
            "p95_latency_ms": _stat(all_lat, 0.95),
            "mean_session_wall_ms": round(sum(all_sess_wall) / len(all_sess_wall), 3) if all_sess_wall else 0.0,
            "p95_session_wall_ms": _stat(all_sess_wall, 0.95),
            "successful_rps": round(tot_ok / (total_wall_ms / 1000.0), 2) if total_wall_ms > 0 else 0.0,
            "usage_totals": {
                "prompt_tokens": tot_prompt,
                "completion_tokens": tot_comp,
                "cached_tokens": tot_cached if saw_cached else None,
                "cache_hit_rate": hit_rate,
            },
        },
        "repeat_summary": {
            "median_ttft_ms": _mean_std([r["median_ttft_ms"] for r in repeats_detail]),
            "p95_ttft_ms": _mean_std([r["p95_ttft_ms"] for r in repeats_detail]),
            "p99_ttft_ms": _mean_std([r["p99_ttft_ms"] for r in repeats_detail]),
            "successful_rps": _mean_std([r["successful_rps"] for r in repeats_detail]),
            "wall_ms": _mean_std([r["wall_ms"] for r in repeats_detail]),
        },
        "by_seq_idx": by_seq_idx,
        "repeats_detail": repeats_detail,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Concurrent fixed-trajectory replay benchmarker.")
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--backend", choices=["mock", "vllm"], default="mock")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default=None)
    p.add_argument("--api-key", default="")
    p.add_argument("--cache-mode", choices=["off", "on", "na"], default="off")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--warmup-sessions", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--session-multiplier", type=int, default=1)
    p.add_argument("--no-isolate-repeat-cache", action="store_false", dest="isolate_repeat_cache")
    p.add_argument("--gpu-tag", default="local_cpu")
    p.add_argument("--dtype", default="na")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    run_benchmark(
        a.requests, a.out, a.backend, a.base_url, a.model, a.api_key, a.cache_mode,
        a.concurrency, a.warmup_sessions, a.repeats, a.gpu_tag, a.dtype, a.timeout,
        a.isolate_repeat_cache, a.session_multiplier,
    )


if __name__ == "__main__":
    main()
