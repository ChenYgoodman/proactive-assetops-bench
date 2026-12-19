#!/usr/bin/env python3
"""Fresh Chiller6 validation, pilot, 30 timing groups, six NEW GPU windows, audit and handoff."""
from __future__ import annotations
import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from profile_support import module, sha, load, write, require, capture_case, plan
from resource_monitor import Telemetry, query, snapshot_server

def cached_model_files(revision):
    from huggingface_hub import try_to_load_from_cache
    result = {}
    for name in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.json'):
        path = try_to_load_from_cache('Qwen/Qwen2.5-7B-Instruct-AWQ', name, revision=revision)
        require(isinstance(path, str) and Path(path).is_file(), 'Missing pinned cached model/tokenizer file: ' + name)
        result[name] = Path(path)
    return result

def prepare_reporting(path):
    require(path.absolute() != Path(sys.executable).absolute(), 'Reporting must use a separate environment')
    if not path.exists():
        subprocess.run([sys.executable, '-m', 'venv', str(path.parent.parent)], check=True)
    subprocess.run([str(path), '-m', 'pip', 'install', 'matplotlib==3.9.4', 'numpy==1.26.4'], check=True)

def preflight(repo, report_python, disk_min_gib=8):
    lock = load(HERE / 'alignment_lock.json')
    package = load(HERE / 'package_checksums.json')
    for name, expected in package.items():
        require(sha(HERE / name) == expected, 'Acquisition package changed: ' + name)
    head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    require(head == lock['upstream_commit'], 'Upstream commit differs from the agreed NEW version')
    current = {str(p.relative_to(repo)): sha(p) for p in (repo / 'framework').glob('*.py')}
    require(current == lock['source_sha256'], 'Current framework differs from the validated new code + two prompt adapters')
    for name, expected in lock['scenario_sha256'].items():
        kind = 'public' if '.scenario.' in name else 'gt'
        require(sha(repo / 'scenarios' / kind / name) == expected, 'Scenario/GT changed: ' + name)
    for name, expected in lock['package_versions'].items():
        require(importlib.metadata.version(name) == expected, 'Inference package changed: ' + name)
    kernel = Path(importlib.util.find_spec('vllm').origin).parent / 'attention/ops/prefix_prefill.py'
    require(sha(kernel) == lock['kernel_sha256'], 'Validated T4 kernel patch changed')
    require(sha(HERE / 'legacy_serving_runner.py') == lock['legacy_runner_sha256'], 'Serving helper changed')
    cached_model_files(lock['model_revision'])
    nr = load(HERE / 'kernel_numeric_validation.json')
    require(nr['status'] == 'passed' and len(nr['cases']) == 10 and nr['kernel_sha256'] == lock['kernel_sha256'], 'Kernel proof mismatches')
    import torch
    require(torch.profiler.kineto_available() and torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities(), 'CUDA profiler is unavailable')
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv,noheader'], text=True)
    require('T4' in gpu, 'Expected the validated T4 environment')
    observation = query()
    require(shutil.disk_usage(repo).free > disk_min_gib * 1024**3, 'Insufficient disk space for new traces and archive')
    require(report_python.is_file(), 'Prepare the isolated plotting environment with --prepare-report-env --check-only first')
    require(subprocess.check_output([str(report_python), '-c', 'import sys; print(sys.prefix)'], text=True).strip() != sys.prefix,
            'Reporting and inference environments must be separate')
    subprocess.run([str(report_python), '-c', 'import matplotlib,numpy; assert matplotlib.__version__=="3.9.4"; assert numpy.__version__=="1.26.4"'], check=True)
    return lock, gpu, observation

@contextlib.contextmanager
def gpu_locks(repo):
    handles = []
    try:
        for path in (Path.home() / 'hpml-assetops/proactive-assetops-bench/outputs/.formal_qwen7b_perf.lock',
                     repo / 'outputs/.aligned_hpml.lock'):
            path.parent.mkdir(parents=True, exist_ok=True)
            h = path.open('a'); handles.append(h)
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        for h in handles:
            h.close()

def child(command, logfile):
    print('STAGE COMMAND:', command, flush=True)
    with logfile.open('w') as log:
        p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line); log.flush(); print(line, end='', flush=True)
        require(p.wait() == 0, 'Stage failed; inspect ' + str(logfile))

def profile_case(legacy, aligned, replay, source, case, profiles, seconds, repo):
    with gpu_locks(repo):
        return capture_case(legacy, aligned, replay, source, case, profiles, seconds)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=Path.home() / 'hpml-assetops/proactive-assetops-final')
    ap.add_argument('--check-only', action='store_true', help='Verify identities, GPU queries and profiler/API availability without loading the LLM')
    ap.add_argument('--profile-seconds', type=float, default=10)
    ap.add_argument('--report-python', type=Path, default=Path.home() / 'hpml-report-env/bin/python')
    ap.add_argument('--prepare-report-env', action='store_true', help='Install pinned plotting packages in a separate environment before checking/running')
    args = ap.parse_args()
    require(0 < args.profile_seconds <= 30, 'Profile window must be in (0,30] seconds')
    repo = args.repo.expanduser().resolve()
    report_python = args.report_python.expanduser().absolute()
    if args.prepare_report_env:
        prepare_reporting(report_python)
    os.chdir(repo); sys.path.insert(0, str(repo))
    lock, gpu, observation = preflight(repo, report_python)
    legacy = module('complete_serving', HERE / 'legacy_serving_runner.py')
    aligned = module('complete_timing', HERE / 'timing_runner.py')
    from framework import replay, score
    from framework.run import run_replay
    from framework.export import export_logs
    if args.check_only:
        import tempfile
        with tempfile.TemporaryDirectory(prefix='hpml_api_check_') as d:
            legacy.api_surface_preflight(Path(d))
        print('COMPLETE_CHECK_ONLY_PASSED: code/scenario/model settings/packages/kernel/GPU telemetry/CUDA profiler/API routes checked; no LLM requests or server stop/start.', flush=True)
        return 0
    (repo / 'outputs').mkdir(exist_ok=True)
    master = (repo / 'outputs/.complete_hpml.lock').open('a')
    fcntl.flock(master, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    out = repo / 'outputs' / ('complete_new_' + stamp)
    out.mkdir(parents=True)
    print('COMPLETE BATCH DIRECTORY:', out, flush=True)
    (repo / 'outputs/LATEST_COMPLETE_NEW.txt').write_text(str(out) + '\n')
    (out / 'gpu.txt').write_text(gpu)
    shutil.copytree(HERE, out / 'acquisition_code', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    started = time.time_ns()
    manifest = dict(version='complete-new-chiller6-1', started_unix_ns=started,
                    started_utc=datetime.now(timezone.utc).isoformat(), repo=str(repo), command=sys.argv,
                    alignment=lock, pipeline_sha256=sha(HERE / 'run_complete.py'),
                    hardware_gpu_uuid=observation[1],
                    timing_repeats=5, concurrencies=[1,4,8], cache_modes=['off','on'],
                    profile_cases=plan('full'), profile_window_seconds=args.profile_seconds,
                    source='All behavior, timed requests, resource observations and GPU traces acquired by this run',
                    history='Historical serving helper and kernel numerical proof are reused as control/validation code only; no prior measured requests, scores or traces are imported',
                    profile_timing_separation=True, vm_poweroff=False)
    write(out / 'run_manifest.json', manifest)
    status = dict(state='running', current_stage='preflight', started_unix_ns=started)
    def stage(name):
        status.update(current_stage=name, updated_unix_ns=time.time_ns())
        write(out / 'completion.json', status)
        print('COMPLETE STAGE:', name, flush=True)
    # Each GPU stage also holds the legacy locks. Retain one master lock across child stages.
    try:
        stage('environment_snapshot')
        envdir=out/'environment';envdir.mkdir()
        for command,name in (([sys.executable,'-m','pip','freeze'],'inference_packages.txt'),
                             (['lscpu'],'cpu.txt'),(['free','-h'],'ram.txt'),(['swapon','--show'],'swap.txt'),
                             (['nvidia-smi'],'gpu.txt'),(['uname','-a'],'os.txt'),
                             (['git','diff','HEAD','--','framework'],'source_changes.patch')):
            (envdir/name).write_bytes(subprocess.check_output(command))
        modeldir=envdir/'model';modeldir.mkdir()
        model_files=cached_model_files(lock['model_revision'])
        write(modeldir/'file_hashes.json',{name:sha(path) for name,path in model_files.items()})
        for name in ('config.json','generation_config.json','tokenizer_config.json'):
            shutil.copy2(model_files[name],modeldir/name)
        stage('api_route_preflight')
        legacy.api_surface_preflight(out)
        stage('fresh_off_behavior')
        public, gt = repo / 'scenarios/public', repo / 'scenarios/gt'
        scenario = public / 'task_01_chiller6.scenario.json'
        source = out / 'fresh_off'
        server = legacy.Server(out / 'off_server')
        (out / 'off_server').mkdir()
        with gpu_locks(repo):
            try:
                legacy.restore_existing_linux_swap()
                server.ensure('off')
                if server.adoptions:
                    server.stop(); server.ensure('off')
                snapshot_server(server, out/'off_server')
                write(out / 'fresh_off_initial_reset.json', server.reset('off'))
                with Telemetry(out / 'off_server'):
                    run_replay([scenario], source, backend='vllm', cache_mode='off', model=aligned.MODEL,
                               temperature=0, max_tokens=2048, seed=42, timeout=360, max_steps_per_tick=3,
                               concurrency=1, gpu_tag='T4', dtype='half')
                quality = score.score_run(public, gt, source / 'run_log.jsonl', source / 'score_report.json')
                aligned.quality_gate(quality)
            finally:
                server.stop()
        stage('small_timing_pilot')
        common = [sys.executable, '-u', str(HERE / 'timing_runner.py'), '--repo', str(repo),
                  '--source-run', str(source), '--legacy-runner', str(HERE / 'legacy_serving_runner.py')]
        smoke = out / 'aligned_smoke'
        child(common + ['--phase', 'smoke', '--out-dir', str(smoke)], out / 'smoke.log')
        require(load(smoke / 'batch_status.json')['state'] == 'completed', 'Timing pilot incomplete')
        profiles = out / 'profiling'; profiles.mkdir()
        stage('cuda_profile_pilot_on_c4')
        pilot = profile_case(legacy, aligned, replay, smoke / 'trajectory/replay_requests.jsonl',
                             plan('full')[0], profiles, args.profile_seconds, repo)
        results = [pilot]
        write(profiles / 'trace_summary.json', dict(cases=results))
        stage('formal_30_unprofiled_groups')
        formal = out / 'aligned_formal'
        child(common + ['--phase', 'formal', '--out-dir', str(formal)], out / 'formal.log')
        cfg = load(formal / 'experiment_config.json')
        requests = formal / 'trajectory/replay_requests.jsonl'
        require(sha(requests) == sha(smoke / 'trajectory/replay_requests.jsonl'), 'Pilot and formal workloads differ')
        manifest.update(workload_sha256=sha(requests), requests_per_group=cfg['requests_per_group'],
                        total_formal_requests=30 * cfg['requests_per_group'])
        write(out / 'run_manifest.json', manifest)
        write(profiles / 'profiling_manifest.json', dict(
            source_formal_batch=str(formal), source_formal_config_sha256=sha(formal / 'experiment_config.json'),
            workload_sha256=sha(requests), source_sha256=cfg['source_sha256'], model_config=cfg['model_config'],
            model_revision=cfg['model_revision'], kernel_sha256=cfg['kernel_sha256'], cases=plan('full'),
            note='The new ON/c4 pilot was acquired earlier in THIS run with the exact same workload; the five other cases follow formal timing. One bounded window per case, no historical trace imported. Profiled timings are diagnostics only.'))
        for case in plan('full')[1:]:
            stage('new_profile_' + case['case_id'])
            results.append(profile_case(legacy, aligned, replay, requests, case, profiles, args.profile_seconds, repo))
            write(profiles / 'trace_summary.json', dict(cases=results))
        write(profiles / 'completion.json', dict(state='completed', completed_cases=len(results), planned_cases=6))
        stage('audit_and_dynamic_report')
        derived = out / 'analysis'; derived.mkdir()
        child([sys.executable, str(HERE / 'audit_results.py'), str(formal), '--out', str(derived)], out / 'audit.log')
        child([sys.executable, str(HERE / 'verify_scores.py'), str(formal), '--out', str(derived / 'score_reexecution')], out / 'score_reproduction.log')
        (out / 'report_environment.txt').write_bytes(subprocess.check_output([str(report_python), '-m', 'pip', 'freeze']))
        child([str(report_python), str(HERE / 'render_figures.py'), str(out)], out / 'render.log')
        from report_bundle import build_report, validate_bundle, inventory, archive_bundle
        build_report(out)
        stage('completeness_validation')
        validate_bundle(out)
        # Recheck identities after acquisition. This also checks remaining disk for packaging.
        preflight(repo, report_python, disk_min_gib=0)
        status.update(state='completed', current_stage='validated_handoff', ended_unix_ns=time.time_ns(),
                      formal_groups=30, formal_requests=manifest['total_formal_requests'], cuda_profile_cases=6,
                      completeness='Required acquisition, reports, figures, raw data and provenance validated')
        write(out / 'completion.json', status)
        inventory(out)
        archive = archive_bundle(out)
        print('COMPLETE_HANDOFF_READY:', archive, flush=True)
        return 0
    except BaseException:
        error = traceback.format_exc()
        (out / 'error.txt').write_text(error)
        status.update(state='incomplete', error=error, ended_unix_ns=time.time_ns())
        write(out / 'completion.json', status)
        print(error, file=sys.stderr, flush=True)
        print('INCOMPLETE: all acquired files retained at', out, '; do not label this as a complete handoff.', flush=True)
        return 1
    finally:
        master.close()

if __name__ == '__main__':
    raise SystemExit(main())
