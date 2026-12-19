"""Create a self-contained, dynamically measured handoff and enforce its data contract."""
from __future__ import annotations
import csv
import hashlib
import html
import json
import re
import tarfile
import shutil
from collections import Counter
from pathlib import Path

def load(p): return json.loads(Path(p).read_text())
def jsonl(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def write(p,v): Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def csvout(p,rr,fields=None):
    rr=list(rr)
    if not rr and not fields: raise RuntimeError('Empty required table: '+str(p))
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fields or list(rr[0]));w.writeheader();w.writerows(rr)

def build_report(root):
    root=Path(root);formal=root/'aligned_formal';a=root/'analysis'
    manifest=load(root/'run_manifest.json');audit=load(a/'audit_summary.json')
    records=[];resources=[];hits=[];kernel_rows=[]
    groups=load(formal/'groups.json')
    for g in groups:
        p=formal/Path(g['folder']).name
        for r in jsonl(p/'request_results.jsonl'):
            records.append(dict(group=p.name,mode=g['cache_mode'],concurrency=g['concurrency'],trial_idx=g['trial_idx'],
                clone_idx=r['clone_idx'],seq_idx=r['seq_idx'],turn_idx=r['turn_idx'],step_idx=r['step_idx'],
                ttft_ms=r['timing_ms']['ttft_ms'],latency_ms=r['timing_ms']['latency_ms'],
                prompt_tokens=r['usage'].get('prompt_tokens'),completion_tokens=r['usage'].get('completion_tokens'),
                cached_tokens=r['usage'].get('cached_tokens'),status=r['error']['status'],request_sha256=r['request_sha256'],
                start_unix_ns=r['request_start_unix_ns'],end_unix_ns=r['request_end_unix_ns']))
        for line in (p/'server_timed_segment.log').read_text().splitlines():
            match=re.search(r'Prefix cache hit rate: GPU: ([0-9.]+)%',line)
            if match:hits.append(dict(group=p.name,mode=g['cache_mode'],concurrency=g['concurrency'],trial_idx=g['trial_idx'],gpu_block_query_hit_pct=float(match[1]),raw_log_line=line))
    csvout(a/'all_formal_requests.csv',records)
    csvout(a/'cache_log_samples_long.csv',hits, ['group','mode','concurrency','trial_idx','gpu_block_query_hit_pct','raw_log_line'])
    for p in root.rglob('resource_samples.csv'):
        with p.open() as f:
            resources.extend(dict(context=str(p.parent.relative_to(root)),**r) for r in csv.DictReader(f))
    csvout(a/'all_resource_samples.csv',resources)
    cases=load(root/'profiling/trace_summary.json')['cases']
    for case in cases:
        for trace in case['trace_files']:
            with (root/'profiling'/trace['kernel_summary_csv']).open() as f:
                kernel_rows.extend(dict(case_id=case['case_id'],cache_mode=case['cache_mode'],concurrency=case['concurrency'],trace=trace['path'],**r) for r in csv.DictReader(f))
    csvout(a/'all_profile_kernels.csv',kernel_rows)
    table=['| Concurrency | Median TTFT OFF→ON (ms) | Reduction | P95 OFF→ON (ms) | RPS OFF→ON | Fixed PPS OFF→ON | Anchored PPS gain |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for p in audit['pooled']:
        table.append(f"| {p['concurrency']} | {p['median_ttft_off_ms']:.3f} → {p['median_ttft_on_ms']:.3f} | {p['median_ttft_reduction_pct']:.3f}% | {p['p95_off_ms']:.3f} → {p['p95_on_ms']:.3f} | {p['rps_off']:.6f} → {p['rps_on']:.6f} | {p['pps_fixed_off']:.6f} → {p['pps_fixed_on']:.6f} | {p['pps_anchored_gain_pct']:.3f}% |")
    c4=next(p for p in audit['pooled'] if p['concurrency']==4)
    behavior=[]
    for mode in ('off','on'):
        ov=load(formal/f'behavior_{mode}/score_report.json')['overall']
        behavior.append(f"{mode.upper()}: F1={ov['micro_need_discovery_f1']}, timely={ov['timely_count']}, verified={ov['verified_count']}, unnecessary turns={ov['total_unnecessary_turns']}, duplicate need reports={audit['behavior'][mode]['duplicate_need_reports']}.")
    text=f'''# NEW Chiller6 complete acquisition

Run: `{root.name}`. Upstream `{manifest['alignment']['upstream_commit']}` plus the two frozen prompt adapters. All measured data in this bundle were acquired in this run. Historical serving-control code and kernel numerical proof are explicitly identified as reused validation/control assets.

## Formal measurements

OFF/ON × concurrency 1/4/8 × five repeats: {len(groups)} groups, {audit['request_count']} measured requests; {sum(g['failed_requests'] for g in groups)} request failures. The source trajectory contains {manifest['requests_per_group']//10} model steps and is cloned into ten tagged sessions per group. Fresh behavior validation, the two-group pilot, warmups, server startup and profiled replays are excluded from formal timing.

{chr(10).join(table)}

The declared c4 median TTFT reduction target is ≥20%. This run's pooled result is {c4['median_ttft_reduction_pct']:.3f}%; target {'MET' if c4['median_ttft_reduction_pct']>=20 else 'NOT MET'}. Five paired changes and their sample standard deviations are reported separately in CSV; do not substitute their mean for the pooled statistic to assess this target.

## Behavior and PPS

{chr(10).join(behavior)}

Behavior scores come from the fresh closed-loop OFF/ON episodes. The repeated fixed-trajectory timing requests do not execute tools and are not independent business-success trials. Retained procedure flags: `analysis/audit_summary.json` and `aligned_formal/procedure_flags.json`. Passing aggregate scores does not prove every procedure step was correct.

Native score/compare JSONs include Q_pro, P_sys, PPS, geometric TTFT, effective tick TTFT, step inflation and failure rate. Fixed PPS uses the benchmark's 500 ms budget. OFF-anchored PPS uses the measured OFF effective TTFT as a per-concurrency derived budget; it is a secondary relative comparison, not a replacement absolute benchmark score. OFF's anchored score of about 0.707107 follows from that calibration.

## New GPU profiling and resource observations

Six new OFF/ON × c1/c4/c8 CPU/CUDA traces are included. The ON/c4 trace is the pilot from this same run; its workload hash matches the formal matrix. Each case replays the full frozen workload but profiles only one bounded, loaded window (requested {manifest['profile_window_seconds']} s), rather than tracing all 30 groups in full. See per-case API wall timestamps, request spans, trace hashes, original kernel names and summaries. GPU kernel duration sums can overlap across streams and are not end-to-end latency; category labels are name-based heuristics. This is PyTorch CPU/CUDA profiling, not Nsight hardware counters or an allocation-memory timeline.

Per-replay one-Hz `nvidia-smi` samples contain GPU utilization, memory utilization, allocated device memory, power/temperature/clocks where supported, plus host memory/swap/load. Raw samples and coverage summaries are retained. Sampling is enabled identically for OFF and ON and has small unquantified overhead. Missing optional counters remain N/A.

## Cache and token accounting

Input tokens: {audit['input_tokens']}; output tokens: {audit['output_tokens']}. Request-level cached_tokens {'are all unavailable' if audit['all_cached_tokens_missing'] else 'are preserved where reported'}. Missing cache-token information remains null; no token-level hit rate or monetary cost is fabricated. Local requests have no billed model-API charges; GPU VM cost requires separate billing data.

Raw Prometheus snapshots and server logs are included. vLLM V0's logged GPU prefix hit percentage is the allocator's block-query hit rate since reset, not a prompt-token cache rate. Zero preemptions, if observed, does not prove zero prefix eviction. Queue/prefill/decode/inference means in CSV are histogram-counter deltas over each measured group. Never use theoretical shared-prefix bytes as a measured cache-hit rate.

## Files for performance analysis

- `analysis/`: raw-recomputed pooled/per-trial/paired/repeat/sequence tables, flattened formal request records, cache samples, resource observations, kernel summaries, behavior audit and frozen-source reexecution evidence.
- `figures/`: standalone SVG/PNG and a multipage PDF generated only from this run.
- `aligned_formal/`: all 30 raw request/session logs, warmups/resets, engine logs/metrics, native replay/score/compare reports, model/config/source/scenario snapshots.
- `profiling/`: original NEW .pt.trace.json(.gz), case metadata, kernel CSVs, complete diagnostic replay and resource samples for every case. Profiled timings must never be pooled into the formal measurements.
- `fresh_off/`, `aligned_smoke/`, `off_server/`: new behavior/pilot evidence. These are acquisition checks, not extra formal repeats.
- `acquisition_code/`, `run_manifest.json`, `report_environment.txt`: exact scripts, identity lock, pinned reporting packages and configuration provenance.
- `validation_report.json`, `SHA256SUMS.json`, `completion.json`: completeness and integrity checks. Only a validated bundle prints `COMPLETE_HANDOFF_READY`.

## Reproduce CPU analysis

From the extracted root, use the inference environment to run `python acquisition_code/audit_results.py aligned_formal --out analysis_recheck` and `python acquisition_code/verify_scores.py aligned_formal --out score_recheck`. Use the separate reporting environment for `python acquisition_code/render_figures.py .`. GPU acquisition commands are in `acquisition_code/README.md`.

Analyze repeat variability, c8 tails, queue/prefill/decode balance and small throughput gains alongside reduced median TTFT. Profiling windows are representative evidence and cannot alone establish causation across every group. This single Chiller6 development episode does not establish multi-scenario generalization.
'''
    (root/'REPORT.md').write_text(text)
    images=''.join(f'<h2>{html.escape(p.stem)}</h2>{p.read_text()}' for p in sorted((root/'figures').glob('*.svg')))
    (root/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>NEW Chiller6 results</title><style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:20px}pre{white-space:pre-wrap}svg{width:100%;height:auto}</style><h1>NEW Chiller6 results</h1><pre>'+html.escape(text)+'</pre>'+images)
    (root/'HANDOFF.md').write_text(f'''# Performance analysis handoff

This NEW run contains {len(groups)} formal groups and {audit['request_count']} measured requests, six new GPU profiling cases and their matching frozen workload/configuration. See REPORT.html or REPORT.md first, then analysis/pooled_summary.csv, paired_changes.csv, repeat_statistics.csv and figures/Figures.pdf. Inspect validation_report.json and verify SHA256SUMS.json before reporting.

Formal timings, the pilot, behavior validations and profile diagnostics are labeled separately. All retained measurements were acquired in this run; historical midpoint traces and the previous formal batch are not copied in as new measurements.

Priorities: five-repeat variability; concurrency-8 tails; prefill versus decode/queue balance; why TTFT and throughput gains differ; cache block-rate versus missing token-rate; bounded kernel-window interpretation. Retain unfavorable and incomplete findings. The complete machine-readable reports permit recomputation of the new benchmark metrics.
''')

def validate_bundle(root):
    root=Path(root);checks=[]
    def check(ok,msg):
        checks.append(dict(passed=bool(ok),check=msg))
        if not ok:
            write(root/'validation_report.json',dict(passed=False,checks=checks))
            raise RuntimeError('Incomplete handoff: '+msg)
    m=load(root/'run_manifest.json');f=root/'aligned_formal';cfg=load(f/'experiment_config.json')
    check(load(f/'batch_status.json')['state']=='completed','Formal acquisition completed')
    groups=load(f/'groups.json')
    check(Counter((g['cache_mode'],g['concurrency']) for g in groups)==Counter({(mode,c):5 for mode in ('off','on') for c in (1,4,8)}),'Exactly 30 balanced formal groups')
    check(load(root/'analysis/audit_summary.json')['all_checks_passed'],'Raw numerical audit passed')
    check(load(root/'analysis/score_reexecution/source_reexecution.json')['all_exact_matches'],'Frozen-source score/compare reexecution passed')
    check(sha(f/'trajectory/replay_requests.jsonl')==m['workload_sha256']==cfg['workload_sha256'],'One exact NEW formal workload')
    check(cfg['source_sha256']==m['alignment']['source_sha256'],'Formal source equals alignment lock')
    check(sha(root/'fresh_off/run_log.jsonl')==sha(f/'behavior_off/run_log.jsonl'),'Formal OFF behavior belongs to this acquisition')
    check(sha(root/'aligned_smoke/trajectory/replay_requests.jsonl')==cfg['workload_sha256'],'Pilot and formal workload identities match')
    expected=None
    def telemetry(folder,raw):
        s=load(folder/'resource_summary.json')
        check(s['sample_count']>=2 and not s['errors'] and s['max_gap_s']<=10,'Resource coverage '+str(folder.relative_to(root)))
        with (folder/'resource_samples.csv').open() as h: samples=list(csv.DictReader(h))
        check(len(samples)==s['sample_count'],'Resource row count '+str(folder.relative_to(root)))
        stamps=[int(r['unix_ns']) for r in samples]
        check(stamps==sorted(stamps) and stamps[0]==s['first_sample_unix_ns'] and stamps[-1]==s['last_sample_unix_ns'],
              'Resource timestamps rechecked '+str(folder.relative_to(root)))
        check(max((b-a)/1e9 for a,b in zip(stamps,stamps[1:]))<=10,'Resource gaps rechecked '+str(folder.relative_to(root)))
        check({r['gpu_uuid'] for r in samples}=={m['hardware_gpu_uuid']},'Same GPU across stages '+str(folder.relative_to(root)))
        begin=min(r['request_start_unix_ns'] for r in raw);end=max(r['request_end_unix_ns'] for r in raw)
        check(s['first_sample_unix_ns']<=begin and s['last_sample_unix_ns']>=end,'Resource samples span every replay request '+str(folder.relative_to(root)))
    for g in groups:
        p=f/Path(g['folder']).name
        for name in ('warmup.json','cache_reset.json','prewarm_reset_check.json','metrics_before.txt','metrics_after.txt','server_timed_segment.log','session_results.jsonl','server_process.json'):
            check((p/name).is_file() and (p/name).stat().st_size>0,'Required formal evidence '+str((p/name).relative_to(root)))
        raw=jsonl(p/'request_results.jsonl')
        check(len(raw)==cfg['requests_per_group'] and all(r['error']['status']=='ok' for r in raw),'Complete successful formal raw requests '+p.name)
        check(all(r['request_start_unix_ns']>=m['started_unix_ns'] for r in raw),'Formal measurements newly acquired '+p.name)
        fingerprints=Counter(r['request_sha256'] for r in raw)
        if expected is None:expected=fingerprints
        check(fingerprints==expected,'Formal input equality '+p.name)
        telemetry(p,raw)
    traces=load(root/'profiling/trace_summary.json')['cases']
    check(Counter((c['cache_mode'],c['concurrency']) for c in traces)==Counter({(mode,c):1 for mode in ('off','on') for c in (1,4,8)}),'Six newly acquired profile configurations')
    for case in traces:
        p=root/'profiling'/case['case_id'];info=load(p/'case_config.json')
        check(info['status']=='completed' and not info['formal_metrics_eligible'],'Profile is complete and excluded from formal metrics '+case['case_id'])
        check(info['requests_sha256']==m['workload_sha256'],'Profile workload matches formal '+case['case_id'])
        check(info['start_api_call_unix_ns']>=m['started_unix_ns'],'Profile window newly acquired '+case['case_id'])
        check(sum(t['cuda_kernel_events'] for t in info['trace_files'])>0,'Real CUDA events '+case['case_id'])
        for trace in info['trace_files']:
            path=root/'profiling'/trace['path']
            check(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to((root/'profiling').resolve()) and sha(path)==trace['sha256'],'NEW trace integrity '+trace['path'])
            check((root/'profiling'/trace['kernel_summary_csv']).stat().st_size>0,'Original kernel summary '+case['case_id'])
        for name in ('cache_reset.json','prewarm_reset_check.json','warmup.json','metrics_before_replay.txt','metrics_after_replay.txt','server_process.json'):
            check((p/name).is_file() and (p/name).stat().st_size>0,'Profile engine evidence '+case['case_id']+'/'+name)
        raw=jsonl(p/'profiled_replay_diagnostics/request_results.jsonl')
        check(Counter(r['request_sha256'] for r in raw)==expected and all(r['error']['status']=='ok' for r in raw),'Profile inputs equal formal inputs '+case['case_id'])
        rr=load(p/'profiled_replay_diagnostics/replay_benchmark_report.json')
        check(rr['instrumentation']['max_client_inflight']==case['concurrency'] and rr['cache_mode']==case['cache_mode'],
              'Profile dispatch/cache configuration '+case['case_id'])
        telemetry(p/'profiled_replay_diagnostics',raw)
    for name in ('REPORT.md','REPORT.html','HANDOFF.md','report_environment.txt','figures/Figures.pdf',
                 'environment/inference_packages.txt','environment/cpu.txt','environment/ram.txt','environment/gpu.txt',
                 'environment/model/config.json','environment/model/generation_config.json','environment/model/tokenizer_config.json','environment/model/file_hashes.json',
                 'analysis/all_formal_requests.csv','analysis/all_resource_samples.csv','analysis/all_profile_kernels.csv',
                 'analysis/pooled_summary.csv','analysis/per_trial.csv','analysis/paired_changes.csv','analysis/repeat_statistics.csv','analysis/by_sequence.csv'):
        check((root/name).is_file() and (root/name).stat().st_size>0,'Reporting artifact '+name)
    for name in ('median_ttft','p95','rps','paired_repeats','ttft_ecdf','new_profile_kernel_mix','gpu_resources'):
        for ext in ('svg','png'):check((root/'figures'/f'{name}.{ext}').is_file(),'Standalone plot '+name+'.'+ext)
    write(root/'validation_report.json',dict(passed=True,checks=checks,total_checks=len(checks)))
    return checks

def inventory(root):
    root=Path(root)
    paths=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json')
    if any(p.is_symlink() for p in paths):raise RuntimeError('Handoff files must not be external symlinks')
    write(root/'SHA256SUMS.json',{str(p.relative_to(root)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in paths})

def archive_bundle(root):
    root=Path(root)
    archive=root.with_name(root.name+'_HANDOFF.tar.gz')
    temporary=archive.with_name(archive.name+'.partial')
    required=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if shutil.disk_usage(root).free<required*1.05+512*1024**2:raise RuntimeError('Insufficient remaining disk space for the complete archive')
    with tarfile.open(temporary,'w:gz') as t:t.add(root,arcname=root.name)
    with tarfile.open(temporary,'r:gz') as t:
        actual={x.name.removeprefix(root.name+'/'):x for x in t.getmembers() if x.isfile()}
        expected=load(root/'SHA256SUMS.json')
        for name,record in expected.items():
            if name not in actual or actual[name].size!=record['bytes']:raise RuntimeError('Archive member mismatch: '+name)
            h=hashlib.sha256()
            with t.extractfile(actual[name]) as member:
                for chunk in iter(lambda:member.read(1024*1024),b''):h.update(chunk)
            if h.hexdigest()!=record['sha256']:raise RuntimeError('Archive hash mismatch: '+name)
    temporary.replace(archive)
    archive.with_name(archive.name+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    return archive
