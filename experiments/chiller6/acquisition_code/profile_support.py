#!/usr/bin/env python3
"""Capture NEW bounded CPU/CUDA profiles against the completed aligned batch.

Smoke: one ON/c4 case. Full: OFF/ON at c1/c4/c8, one replay per case.
Each replay uses the EXACT frozen 60-request workload. Only a bounded in-flight
window is profiled. Profiled timings are diagnostics, never formal performance.
No historical trace is read or copied. Original formal files are read-only.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import uuid
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from resource_monitor import snapshot_server

UPSTREAM='7902d637ba8f7c300d52d338b9fd19b4921967f0'
VERSION='new-formal-bounded-profiles-1'
def load(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def write(p,obj):
    p=Path(p);tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m
    before=sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode=True;spec.loader.exec_module(m)
    finally:sys.dont_write_bytecode=before
    return m
def plan(phase):
    if phase=='smoke':return [dict(case_id='smoke_on_c4',cache_mode='on',concurrency=4)]
    return [dict(case_id=f'{m}_c{c}',cache_mode=m,concurrency=c)
            for c,modes in ((4,('on','off')),(1,('off','on')),(8,('on','off'))) for m in modes]

def events(path,chunk_size=65536):
    """Stream traceEvents without retaining a potentially large CPU trace in RAM."""
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8') as f:
        buf='';found=False;decoder=json.JSONDecoder();eof=False
        while not found:
            data=f.read(chunk_size)
            require(bool(data),'traceEvents array not found')
            buf+=data
            import re
            match=re.search(r'"traceEvents"\s*:\s*\[',buf)
            if match:buf=buf[match.end():];found=True
            else:buf=buf[-256:]
        while True:
            buf=buf.lstrip(' \r\n\t,')
            if buf.startswith(']'):
                # Drain to EOF to check gzip CRC; ensure a complete outer object.
                tail=buf
                while True:
                    data=f.read(chunk_size)
                    if not data:break
                    tail=(tail+data)[-512:]
                require(tail.rstrip().endswith('}'),'Trace outer JSON object is incomplete')
                return
            if not buf:
                data=f.read(chunk_size)
                require(bool(data),'Truncated traceEvents array');buf=data;continue
            try:event,end=decoder.raw_decode(buf)
            except json.JSONDecodeError:
                data=f.read(chunk_size)
                require(bool(data),'Malformed or truncated trace event')
                buf+=data;require(len(buf)<64*1024*1024,'One trace event exceeds bounded parser memory');continue
            require(isinstance(event,dict),'Trace event must be an object')
            yield event;buf=buf[end:]

def kernel_category(name):
    s=name.lower()
    if any(x in s for x in ('attention','attn','fmha')):return 'attention'
    if any(x in s for x in ('gemm','matmul','cutlass','cublas','awq','marlin')):return 'gemm_or_quantized_matmul'
    if any(x in s for x in ('rotary','rope')):return 'rotary'
    if 'norm' in s:return 'normalization'
    if any(x in s for x in ('cache','copy_blocks')):return 'kv_cache_or_copy'
    return 'other_gpu_kernel'

def inspect_trace(path,csv_path):
    categories=Counter();kernels=defaultdict(lambda:[0,0.0]);intervals=[];total=0
    for e in events(path):
        total+=1;cat=str(e.get('cat',''));categories[cat]+=1
        if cat in ('kernel','gpu_kernel') and e.get('ph')=='X':
            start=float(e.get('ts',0));duration=float(e.get('dur',0))
            require(math.isfinite(start) and math.isfinite(duration) and duration>=0,'Invalid CUDA event timing')
            name=str(e.get('name','<unnamed>'));kernels[name][0]+=1;kernels[name][1]+=duration
            intervals.append((start,start+duration))
    union=0.0
    if intervals:
        left,right=sorted(intervals)[0]
        for a,b in sorted(intervals)[1:]:
            if a<=right:right=max(right,b)
            else:union+=right-left;left,right=a,b
        union+=right-left
    with Path(csv_path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['kernel_name','heuristic_category','event_count','summed_duration_us'])
        w.writeheader()
        for name,(count,duration) in sorted(kernels.items(),key=lambda x:x[1][1],reverse=True):
            w.writerow(dict(kernel_name=name,heuristic_category=kernel_category(name),event_count=count,summed_duration_us=duration))
    return dict(path=str(path),sha256=sha(path),bytes=Path(path).stat().st_size,total_events=total,
        event_categories=dict(categories),cuda_kernel_events=sum(v[0] for v in kernels.values()),
        summed_cuda_kernel_duration_us=sum(v[1] for v in kernels.values()),
        cuda_kernel_interval_union_us=union,kernel_summary_csv=str(csv_path),
        meaning='Summed events may overlap across streams; union is observed CUDA kernel busy intervals in this file, not end-to-end latency or a hardware utilization counter')

def capture_case(legacy,aligned,replay,requests,case,out,seconds,start_timeout=180,replay_timeout=900):
    """Replay a full new workload; capture only a fresh in-flight GPU window."""
    folder=out/case['case_id'];folder.mkdir()
    diagnostics=folder/'profiled_replay_diagnostics';diagnostics.mkdir()
    server=legacy.Server(folder,profile_root=folder/'traces')
    rows=[json.loads(s) for s in requests.read_text().splitlines() if s.strip()]
    warmup_messages=max(rows,key=lambda r:len(json.dumps(r['messages'])))['messages']
    cond=threading.Condition();progress=dict(active=0,completed=0,started=0,peak=0)
    base=replay.VLLMClient
    class ProgressClient(base):
        def generate(self,messages):
            with cond:
                progress['active']+=1;progress['started']+=1;progress['peak']=max(progress['peak'],progress['active']);cond.notify_all()
            try:return super().generate(messages)
            finally:
                with cond:progress['active']-=1;progress['completed']+=1;cond.notify_all()
    info=dict(**case,source='NEW GPU acquisition',scope='One complete frozen replay with 10 cloned sessions and a bounded CPU/CUDA profiling window',
        formal_metrics_eligible=False,profile_seconds_requested=seconds,profile_start_after_completed=max(2,case['concurrency']),
        profiler='vLLM V0 torch.profiler CPU/CUDA; with_stack enabled by V0 worker; no Nsight hardware counters or allocation-memory timeline',
        load_model_revision=legacy.REVISION,requests_sha256=sha(requests),status='running')
    write(folder/'case_config.json',info)
    executor=None;job=None;profile_active=False;failure=None
    try:
        print('PREPARING PROFILE CASE',case,flush=True)
        legacy.prepare_trial(server,case,warmup_messages,folder)
        snapshot_server(server,folder)
        before=set((folder/'traces').rglob('*.pt.trace.json*'))
        require(not before,'New case directory already contains trace files')
        (folder/'metrics_before_replay.txt').write_bytes(legacy.request('/metrics'))
        replay.VLLMClient=ProgressClient
        executor=ThreadPoolExecutor(max_workers=1)
        job=executor.submit(aligned.recorded_benchmark,replay,requests,diagnostics,case['cache_mode'],case['concurrency'],10)
        deadline=time.monotonic()+start_timeout
        while True:
            with cond:
                ready=progress['completed']>=info['profile_start_after_completed'] and progress['active']>=case['concurrency']
                snapshot=dict(progress)
            if ready:break
            if job.done():job.result();raise RuntimeError('Replay ended before a loaded profiling window could be selected')
            require(time.monotonic()<deadline,'No loaded profiling window before timeout')
            with cond:cond.wait(.05)
        info['progress_before_start_api']=snapshot
        info['start_api_call_unix_ns']=time.time_ns()
        profile_active=True
        legacy.request('/start_profile',post=True,timeout=60)
        info['start_api_return_unix_ns']=time.time_ns()
        print('GPU PROFILER ACTIVE',case['case_id'],'for up to',seconds,'seconds',flush=True)
        end=time.monotonic()+seconds
        while time.monotonic()<end and not job.done():
            with cond:cond.wait(min(.1,max(0,end-time.monotonic())))
        info['stop_api_call_unix_ns']=time.time_ns()
        legacy.request('/stop_profile',post=True,timeout=360)
        profile_active=False;info['stop_api_return_unix_ns']=time.time_ns()
        print('GPU PROFILER EXPORTED; finishing the remaining replay requests',flush=True)
        report=job.result(timeout=replay_timeout)
        info['profiled_replay_requests']=report['aggregate']['total_timed_requests']
        info['profiled_replay_failed_requests']=report['aggregate']['failed_requests']
        (folder/'metrics_after_replay.txt').write_bytes(legacy.request('/metrics'))
        require(info['profiled_replay_requests']==len(rows)*10 and info['profiled_replay_failed_requests']==0,'Profiled replay request count or success mismatch')
        with cond:info['progress_at_end']=dict(progress)
    except BaseException:
        failure=traceback.format_exc();raise
    finally:
        if profile_active:
            try:legacy.request('/stop_profile',post=True,timeout=360)
            except Exception:
                failure=(failure or '')+'\nProfiler stop cleanup:\n'+traceback.format_exc()
        # Let an already running replay finish before changing its global hooks.
        if job is not None and not job.done():
            try:server.stop()
            except Exception:failure=(failure or '')+'\nServer cleanup:\n'+traceback.format_exc()
        if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
        replay.VLLMClient=base
        try:server.stop()
        except Exception:
            failure=(failure or '')+'\nServer stop:\n'+traceback.format_exc()
        if failure:
            info.update(status='failed',error=failure);write(folder/'case_config.json',info)
    require(not failure,failure or 'Unknown collection failure')
    # Parse after stopping the server so trace analysis does not compete for RAM.
    new_files=sorted(set((folder/'traces').rglob('*.pt.trace.json*'))-before)
    require(bool(new_files),'Profiler returned without exporting NEW trace files')
    summaries=[]
    try:
        for i,p in enumerate(new_files):
            require(not p.is_symlink() and p.resolve().is_relative_to(folder.resolve()),'Trace is outside the newly created case')
            summary=inspect_trace(p,folder/f'kernel_summary_{i:02d}.csv')
            summary['path']=str(p.relative_to(out));summary['kernel_summary_csv']=str((folder/f'kernel_summary_{i:02d}.csv').relative_to(out));summaries.append(summary)
        require(sum(s['cuda_kernel_events'] for s in summaries)>0,'Exported traces contain ZERO CUDA kernel events; CPU-only traces are not accepted')
        require(sum(s['summed_cuda_kernel_duration_us'] for s in summaries)>0,'CUDA events have zero total measured duration')
        info.update(status='completed',trace_files=summaries,primary_gpu_trace=max(summaries,key=lambda x:x['cuda_kernel_events'])['path'])
        write(folder/'case_config.json',info)
    except BaseException:
        info.update(status='failed',error=traceback.format_exc(),trace_files=summaries);write(folder/'case_config.json',info);raise
    print('PROFILE CASE COMPLETED',case['case_id'],'CUDA events:',sum(s['cuda_kernel_events'] for s in summaries),flush=True)
    return info

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.home()/'hpml-assetops/proactive-assetops-final')
    p.add_argument('--formal-batch',type=Path,default=Path('outputs/aligned_formal_20261213_234941_ce21f5e9'))
    p.add_argument('--phase',choices=['smoke','full'],default='smoke')
    p.add_argument('--profile-seconds',type=float,default=10)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args();require(0<args.profile_seconds<=30,'Choose a bounded capture window in (0,30] seconds')
    repo=args.repo.expanduser().resolve();formal=args.formal_batch.expanduser()
    formal=formal.resolve() if formal.is_absolute() else repo/formal
    os.chdir(repo);sys.path.insert(0,str(repo))
    cfg=load(formal/'experiment_config.json')
    require(cfg['upstream_commit']==UPSTREAM,'Source batch is not the aligned NEW version')
    require(load(formal/'batch_status.json')['state']=='completed','Source formal matrix is not complete')
    require(subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==UPSTREAM,'Current repository HEAD changed')
    for name,h in cfg['source_sha256'].items():
        require(sha(repo/name)==h,'Current source differs from formal batch: '+name)
        require(sha(formal/'frozen_sources'/Path(name).name)==h,'Frozen source hash mismatch: '+name)
    for package,version in cfg['package_versions'].items():require(importlib.metadata.version(package)==version,'Package version changed: '+package)
    kernel=Path(importlib.util.find_spec('vllm').origin).parent/'attention/ops/prefix_prefill.py'
    require(sha(kernel)==cfg['kernel_sha256'],'T4 attention patch changed')
    source=formal/'trajectory/replay_requests.jsonl'
    require(sha(source)==cfg['workload_sha256'],'NEW source trajectory changed')
    reqs=[json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    require(bool(reqs) and {r['scenario_id'] for r in reqs}=={'task_01_chiller6'},'Unexpected source episode')
    require(all(all(r['inference_config'].get(k)==v for k,v in cfg['model_config'].items()) for r in reqs),'Source generation settings differ')
    require(sha(formal/'legacy_serving_runner.py')==cfg['legacy_runner_sha256'],'Frozen service-control helper changed')
    aligned=module('hpml_aligned_profile_support',formal/'aligned_runner.py')
    legacy=module('hpml_profile_legacy_helpers',formal/'legacy_serving_runner.py')
    require(legacy.REVISION==cfg['model_revision'],'Serving model revision differs')
    from framework import replay
    import torch
    activities=torch.profiler.supported_activities()
    require(torch.profiler.kineto_available() and torch.profiler.ProfilerActivity.CUDA in activities,'Torch profiler CUDA support unavailable')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    out=repo/'outputs'/('new_gpu_profiles_'+args.phase+'_'+stamp);out.mkdir(parents=True)
    shutil.copy2(Path(__file__),out/'collection_runner.py')
    shutil.copy2(formal/'aligned_runner.py',out/'aligned_replay_support.py')
    shutil.copy2(formal/'legacy_serving_runner.py',out/'serving_helpers.py')
    shutil.copy2(formal/'experiment_config.json',out/'source_formal_config.json')
    shutil.copy2(source,out/'replay_requests.jsonl')
    snapshots=out/'frozen_sources';snapshots.mkdir()
    for path in (repo/'framework').glob('*.py'):shutil.copy2(path,snapshots/path.name)
    cases=plan(args.phase)
    manifest=dict(version=VERSION,acquisition='NEW; no old profiler trace files read or copied',phase=args.phase,
        acquisition_started_utc=datetime.now(timezone.utc).isoformat(),collector_sha256=sha(Path(__file__)),
        aligned_replay_support_sha256=sha(formal/'aligned_runner.py'),serving_helper_sha256=sha(formal/'legacy_serving_runner.py'),
        source_formal_batch=str(formal),upstream_commit=UPSTREAM,source_sha256=cfg['source_sha256'],
        source_formal_config_sha256=sha(formal/'experiment_config.json'),requests_sha256=sha(source),
        model_config=cfg['model_config'],model_revision=cfg['model_revision'],kernel_sha256=cfg['kernel_sha256'],
        package_versions=cfg['package_versions'],cases=cases,profile_seconds=args.profile_seconds,
        workload='Same frozen episode as formal timing, with 10 tagged cloned sessions',
        cache_state='Same two short warmup waves and confirmed real reset after warmup; captured window occurs later during the replay as reuse develops',
        capture_window='Start after max(2,concurrency) completions with target inflight concurrency; stop after bounded seconds or replay completion',
        scope='Representative bounded CPU/CUDA windows at each configuration; not all 30 timed groups, not full-duration traces of every request, not Nsight counters',
        timing_warning='All replay timings in this profiling batch have profiler/control overhead; do not merge into the 30-group performance matrix',
        requested_cuda_trace_required=True,check_only=args.check_only,vm_poweroff=False)
    write(out/'profiling_manifest.json',manifest)
    legacy.api_surface_preflight(out)
    print('PROFILE BATCH DIRECTORY:',out,flush=True)
    if args.check_only:
        write(out/'completion.json',dict(state='check_only_passed',model_loaded=False,inference_requests_sent=0))
        print('PROFILE_CHECK_ONLY_PASSED: source/workload/package/kernel/CUDA-profiler/API checks passed; no LLM inference',flush=True);return 0
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True)
    require('T4' in gpu,'Expected original T4 model');(out/'gpu.txt').write_text(gpu)
    historical=Path.home()/'hpml-assetops/proactive-assetops-bench'
    handles=[];results=[];state='failed';error=None
    try:
        for path in (historical/'outputs/.formal_qwen7b_perf.lock',repo/'outputs/.aligned_hpml.lock'):
            handle=path.open('a');handles.append(handle);fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (repo/'outputs'/('LATEST_NEW_GPU_PROFILE_'+args.phase.upper()+'.txt')).write_text(str(out)+'\n')
        legacy.restore_existing_linux_swap()
        for i,case in enumerate(cases,1):
            write(out/'completion.json',dict(state='running',planned_cases=len(cases),completed_cases=len(results),current_case=case['case_id']))
            print(f'PROFILE CASE {i}/{len(cases)}',case,flush=True)
            result=capture_case(legacy,aligned,replay,out/'replay_requests.jsonl',case,out,args.profile_seconds)
            results.append(result);write(out/'trace_summary.json',dict(cases=results,scope=manifest['scope']))
        require(all(sha(repo/name)==h for name,h in cfg['source_sha256'].items()),'Source changed during profiling')
        require(sha(source)==cfg['workload_sha256'],'Source workload changed during profiling')
        state='completed'
    except BaseException:
        error=traceback.format_exc();(out/'error.txt').write_text(error);print(error,file=sys.stderr,flush=True)
    finally:
        for h in handles:h.close()
        write(out/'completion.json',dict(state=state,phase=args.phase,planned_cases=len(cases),completed_cases=len(results),
            cuda_validated_cases=sum(sum(t['cuda_kernel_events'] for t in c.get('trace_files',[]))>0 for c in results),error=error))
    (out/'README_PROFILE_SCOPE.md').write_text('''# NEW CPU/CUDA profiling supplement\n\nThese files were newly acquired using the source_formal_config and frozen NEW workload. Historical midpoint trace files were not accessed.\n\nEach case replays the exact 60-request workload, but captures ONLY a bounded representative in-flight CPU/CUDA window. Raw client spans and API start/stop wall timestamps provide context; batched GPU kernels cannot be exclusively attributed to one request merely by overlap.\n\nUse trace_summary.json, each case_config.json, gzip .pt.trace.json files and kernel_summary CSVs. GPU kernel-event sums may overlap across streams and are not end-to-end latency. The interval union is a trace-derived busy interval, not a Nsight hardware utilization counter. Kernel categories in CSV are name-based heuristics; retain the original names for analysis.\n\nAll replay latency/RPS records here are PROFILING DIAGNOSTICS with overhead. Keep the original 30-group performance results unchanged. CPU-only exports fail validation; each completed case must contain actual CUDA kernel events. This supplement does not claim GPU allocation-memory profiling, hardware counters, all-request/full-duration coverage or five independent profiling repeats.\n''')
    archive=out.with_name(out.name+'.tar.gz')
    with tarfile.open(archive,'w:gz') as t:t.add(out,arcname=out.name)
    print('PROFILE BATCH',state.upper(),out,flush=True);print('PROFILE ARCHIVE:',archive,flush=True)
    return 0 if state=='completed' else 1

if __name__=='__main__':raise SystemExit(main())
