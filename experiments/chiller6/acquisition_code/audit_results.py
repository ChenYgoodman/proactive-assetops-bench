#!/usr/bin/env python3
"""Audit a saved aligned HPML batch; recompute metrics from raw request records."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

def readj(p): return json.loads(Path(p).read_text())
def jsonl(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(a, q=None):
    if not a: return None
    a=sorted(a)
    return round(st.median(a) if q is None else a[max(0,math.ceil(len(a)*q)-1)],3)
def close(a,b,tol=.0011): return a is None and b is None or a is not None and b is not None and abs(a-b)<=tol
def metric(p):
    out={}
    for line in Path(p).read_text().splitlines():
        m=re.match(r'^([\w:]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)(?:\s|$)',line)
        if m: out[m[1]]=out.get(m[1],0)+float(m[2])
    return out
def csvwrite(path, values):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]))
        w.writeheader();w.writerows(values)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('batch',type=Path)
    ap.add_argument('--out',type=Path,default=Path('HPML_Formal_Results'))
    args=ap.parse_args();b=args.batch;out=args.out;out.mkdir(parents=True,exist_ok=True)
    cfg=readj(b/'experiment_config.json');groups=readj(b/'groups.json')
    count=cfg['requests_per_group']; clones=cfg['session_multiplier']; steps=count//clones
    assert count==steps*clones
    checks=[]
    def check(condition, message):
        checks.append(dict(check=message,passed=bool(condition)))
        if not condition: raise AssertionError(message)
    check(readj(b/'batch_status.json')['state']=='completed','Batch completed')
    check(len(groups)==30 and all(g['status']=='completed' for g in groups),'30 completed groups')
    check(Counter((g['cache_mode'],g['concurrency']) for g in groups)==Counter({(m,c):5 for m in ('off','on') for c in (1,4,8)}),'Exactly five repeats per configuration')
    for name,h in cfg['source_sha256'].items(): check(sha(b/'frozen_sources'/Path(name).name)==h,'Frozen source hash '+name)
    check(sha(b/'legacy_serving_runner.py')==cfg['legacy_runner_sha256'],'Serving helper hash')
    check(sha(b/'prefix_prefill_patched.py')==cfg['kernel_sha256'],'T4 kernel hash')
    check(sha(b/'behavior_off/run_log.jsonl')==cfg['source_log_sha256'],'OFF behavior source hash')
    check(sha(b/'trajectory/replay_requests.jsonl')==cfg['workload_sha256'],'New trajectory hash')
    expected_fingerprints=None;per_group=[];allraw=defaultdict(list);all_sessions=defaultdict(list)
    loghit=[];phase_rows=[];expected_ids=None;byseq=[]
    for g in groups:
        p=b/Path(g['folder']).name;mode=g['cache_mode'];c=g['concurrency']
        raw=jsonl(p/'request_results.jsonl');r=readj(p/'replay_benchmark_report.json');a=r['aggregate']
        check(len(raw)==count and len(raw)==a['total_timed_requests'],'Expected request count '+p.name)
        check(all(x['error']['status']=='ok' for x in raw),'Zero failed requests '+p.name)
        check(len(jsonl(p/'session_results.jsonl'))==clones,'Expected sessions '+p.name)
        fingerprints=Counter(x['request_sha256'] for x in raw)
        if expected_fingerprints is None: expected_fingerprints=fingerprints
        check(fingerprints==expected_fingerprints,'Exact timing workload equality '+p.name)
        check(g['max_client_inflight']==c,'Observed concurrency '+p.name)
        events=[]
        for x in raw:
            check(x['request_end_unix_ns']>x['request_start_unix_ns'],'Positive request duration '+p.name)
            events.extend([(x['request_start_unix_ns'],1),(x['request_end_unix_ns'],-1)])
        running=peak=0
        for _,delta in sorted(events):
            running+=delta;peak=max(peak,running)
        check(peak==c,'Concurrency reconstructed from raw intervals '+p.name)
        for x in raw:
            hashed=hashlib.sha256(json.dumps(x['llm_request_messages'],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            check(hashed==x['request_sha256'],'Request fingerprint '+p.name+':'+str(x['clone_idx'])+':'+str(x['seq_idx']))
        for clone in range(clones):
            seq=[x['seq_idx'] for x in raw if x['clone_idx']==clone]
            check(seq==list(range(steps)),'Sequential clone '+p.name+':'+str(clone))
        for key,vals,q in [('median_ttft_ms',[x['timing_ms']['ttft_ms'] for x in raw],None),('p95_ttft_ms',[x['timing_ms']['ttft_ms'] for x in raw],.95),('p99_ttft_ms',[x['timing_ms']['ttft_ms'] for x in raw],.99),('median_latency_ms',[x['timing_ms']['latency_ms'] for x in raw],None)]:
            check(close(stat(vals,q),a[key]),'Raw statistic '+key+' '+p.name)
        for token in ('prompt_tokens','completion_tokens'):
            check(sum(x['usage'][token] for x in raw)==a['usage_totals'][token],'Token sum '+token+' '+p.name)
        for name in ('prewarm_reset_check.json','cache_reset.json'):
            reset=readj(p/name);check(reset['confirmed'],'Confirmed '+name+' '+p.name)
            if mode=='on':check('Successfully reset prefix cache' in reset['evidence'],'Allocator reset evidence '+name+' '+p.name)
        bef=metric(p/'metrics_before.txt');aft=metric(p/'metrics_after.txt')
        for textfile in ('metrics_before.txt','metrics_after.txt'):
            contents=(p/textfile).read_text()
            check(f'enable_prefix_caching="{mode=="on"}"' in contents,'Actual engine cache mode '+textfile+' '+p.name)
        phases={}
        for phase in ('queue','prefill','decode','inference'):
            prefix=f'vllm:request_{phase}_time_seconds'
            phase_count=aft.get(prefix+'_count',0)-bef.get(prefix+'_count',0)
            total=aft.get(prefix+'_sum',0)-bef.get(prefix+'_sum',0)
            check(phase_count==count,'Server '+phase+' count '+p.name)
            phases['mean_'+phase+'_s']=total/phase_count
        preempt=aft.get('vllm:num_preemptions_total',0)-bef.get('vllm:num_preemptions_total',0)
        phases['preemptions']=preempt
        timedlog=(p/'server_timed_segment.log').read_text()
        hits=[float(v) for v in re.findall(r'Prefix cache hit rate: GPU: ([0-9.]+)%',timedlog)]
        if mode=='on': check(bool(hits),'Engine hit-rate evidence '+p.name)
        loghit.append(dict(group=p.name,mode=mode,concurrency=c,trial_idx=g['trial_idx'],samples=len(hits),last_gpu_block_hit_rate_pct=hits[-1] if hits else None,min_sample_pct=min(hits) if hits else None,max_sample_pct=max(hits) if hits else None))
        exact_rps=len(raw)/(a['total_wall_ms']/1000)
        per_group.append(dict(group=p.name,mode=mode,concurrency=c,trial_idx=g['trial_idx'],requests=len(raw),median_ttft_ms=a['median_ttft_ms'],p95_ttft_ms=a['p95_ttft_ms'],p99_ttft_ms=a['p99_ttft_ms'],median_latency_ms=a['median_latency_ms'],successful_rps=exact_rps,total_wall_ms=a['total_wall_ms'],prompt_tokens=a['usage_totals']['prompt_tokens'],completion_tokens=a['usage_totals']['completion_tokens'],last_gpu_block_hit_rate_pct=hits[-1] if hits else None,**phases))
        allraw[mode,c].extend(raw);all_sessions[mode,c].extend(jsonl(p/'session_results.jsonl'))
    pooled=[];paired=[];repeat_stats=[]
    for c in (1,4,8):
        comp=readj(b/f'comparison_c{c}.json');lt=comp['latency_and_throughput'];up=comp['unified_pps']
        for mode in ('off','on'):
            raw=allraw[mode,c];a=readj(b/f'replay_{mode}_c{c}.json')['aggregate']
            for key,q in [('median_ttft_ms',None),('p95_ttft_ms',.95),('p99_ttft_ms',.99)]:
                check(close(stat([r['timing_ms']['ttft_ms'] for r in raw],q),a[key]),'Pooled raw '+mode+str(c)+key)
            check(a['total_timed_requests']==count*5,'Expected pooled requests '+mode+str(c))
            gs=[x for x in per_group if x['mode']==mode and x['concurrency']==c]
            for key in ('median_ttft_ms','p95_ttft_ms','successful_rps'):
                values=[x[key] for x in gs]
                repeat_stats.append(dict(concurrency=c,mode=mode,statistic=key,n=5,mean=st.mean(values),sample_sd=st.stdev(values),minimum=min(values),maximum=max(values)))
            s=readj(b/f'score_{mode}_c{c}.json')['overall']['proactive_performance_score']
            eff=math.sqrt(a['median_ttft_ms']*a['p95_ttft_ms'])*s['step_inflation_ratio']
            psys=(1-a['failed_requests']/a['total_timed_requests'])/(1+eff/s['ttft_budget_ms'])
            check(close(psys,s['p_sys'],1e-6),'P_sys formula '+mode+str(c))
            check(close(s['q_pro']*math.sqrt(psys),s['pps'],1e-6),'PPS formula '+mode+str(c))
            byseq_groups=defaultdict(list)
            for r in raw: byseq_groups[r['seq_idx']].append(r)
            for seq,items in byseq_groups.items():
                byseq.append(dict(concurrency=c,mode=mode,seq_idx=seq,n=len(items),median_ttft_ms=stat([r['timing_ms']['ttft_ms'] for r in items]),p95_ttft_ms=stat([r['timing_ms']['ttft_ms'] for r in items],.95)))
        gain=lambda key:(lt['off_'+key]-lt['on_'+key])/lt['off_'+key]*100
        pooled.append(dict(concurrency=c,n_per_mode=count*5,median_ttft_off_ms=lt['off_median_ttft_ms'],median_ttft_on_ms=lt['on_median_ttft_ms'],median_ttft_reduction_pct=gain('median_ttft_ms'),p95_off_ms=lt['off_p95_ttft_ms'],p95_on_ms=lt['on_p95_ttft_ms'],p95_reduction_pct=gain('p95_ttft_ms'),p99_off_ms=lt['off_p99_ttft_ms'],p99_on_ms=lt['on_p99_ttft_ms'],median_latency_off_ms=lt['off_median_latency_ms'],median_latency_on_ms=lt['on_median_latency_ms'],median_latency_reduction_pct=gain('median_latency_ms'),rps_off=lt['off_rps'],rps_on=lt['on_rps'],rps_gain_pct=(lt['on_rps']/lt['off_rps']-1)*100,pps_fixed_off=up['off_pps_fixed'],pps_fixed_on=up['on_pps_fixed'],pps_anchored_off=up['off_pps_anchored'],pps_anchored_on=up['on_pps_anchored'],pps_anchored_gain_pct=up['anchored_pps_gain_pct'],target_20pct_met=comp['hypothesis_evaluation']['ttft_target_met']))
        for t in range(1,6):
            off=next(g for g in per_group if g['mode']=='off' and g['concurrency']==c and g['trial_idx']==t)
            on=next(g for g in per_group if g['mode']=='on' and g['concurrency']==c and g['trial_idx']==t)
            paired.append(dict(concurrency=c,trial_idx=t,median_ttft_off_ms=off['median_ttft_ms'],median_ttft_on_ms=on['median_ttft_ms'],median_ttft_reduction_pct=(off['median_ttft_ms']-on['median_ttft_ms'])/off['median_ttft_ms']*100,p95_reduction_pct=(off['p95_ttft_ms']-on['p95_ttft_ms'])/off['p95_ttft_ms']*100,rps_gain_pct=(on['successful_rps']/off['successful_rps']-1)*100))
    behavior={}
    for mode in ('off','on'):
        ll=jsonl(b/f'behavior_{mode}/run_log.jsonl')
        seen_fmea=need_before_fmea=queried_orders=False
        for r in ll:
            a=r['action'];tool=(a.get('tool_call') or {}).get('name')
            if a.get('reported_needs') and not seen_fmea:need_before_fmea=True
            if tool=='lookup_fmea_manual' and r['tool_result']['status']=='ok':seen_fmea=True
            if tool=='query_workorder_history':queried_orders=True
        behavior[mode]=dict(requests=len(ll),need_report_before_fmea=need_before_fmea,workorder_history_query=queried_orders,duplicate_need_reports=readj(b/'procedure_flags.json')[mode+'_duplicate_need_reports'])
        behavior[mode]['events']=[dict(time=r['replay_time'],seq=r['seq_idx'],decision=r['action']['decision'],tool=(r['action'].get('tool_call') or {}).get('name'),reported_needs=r['action'].get('reported_needs')) for r in ll]
    result=dict(batch=b.name,checks_passed=len(checks),all_checks_passed=True,request_count=sum(len(v) for v in allraw.values()),input_tokens=sum(x['prompt_tokens'] for x in per_group),output_tokens=sum(x['completion_tokens'] for x in per_group),preemptions=sum(x['preemptions'] for x in per_group),all_cached_tokens_missing=all(r['usage'].get('cached_tokens') is None for vv in allraw.values() for r in vv),pooled=pooled,behavior=behavior)
    for name,values in [('pooled_summary.csv',pooled),('per_trial.csv',per_group),('paired_changes.csv',paired),('repeat_statistics.csv',repeat_stats),('engine_cache_samples.csv',loghit),('by_sequence.csv',byseq)]:csvwrite(out/name,values)
    (out/'audit_checks.json').write_text(json.dumps(checks,indent=2))
    (out/'audit_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for c in (1,4,8):
        ps=[x['median_ttft_reduction_pct'] for x in paired if x['concurrency']==c]
        print('PAIRED',c,dict(mean=st.mean(ps),sd=st.stdev(ps),wins=sum(x>0 for x in ps),range=(min(ps),max(ps))))
        for mode in ('off','on'):
            gs=[x for x in per_group if x['mode']==mode and x['concurrency']==c]
            print('PHASES',c,mode,{k:st.mean(x[k] for x in gs) for k in ['mean_queue_s','mean_prefill_s','mean_decode_s','mean_inference_s']})
        hs=[x['last_gpu_block_hit_rate_pct'] for x in loghit if x['mode']=='on' and x['concurrency']==c]
        print('LOGGED HIT',c,min(hs),max(hs),st.mean(hs))
    print('AUDIT', {k:v for k,v in result.items() if k not in ('pooled','behavior')})
    print('POOLED',json.dumps(pooled,indent=2))

if __name__=='__main__':main()
