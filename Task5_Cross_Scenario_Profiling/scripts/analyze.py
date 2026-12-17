"""Audit diagnostic pairs and independent Pump3 timing and behavior evidence."""
import hashlib, json, math, re
from statistics import mean, median, stdev
from traces import SOURCES, TEAM, ROOT, read, lines, rows, save, sha

def metrics(path):
    return {k:float(v) for k,v in re.findall(r'^vllm:(\w+)\{[^\n]+\} ([0-9.e+-]+)',path.read_text(encoding="utf8"),re.M)}

def action(r):
    a=r["action"]
    return (a["decision"], (a.get("tool_call") or {}).get("name"),len(a["reported_needs"]))

def without_reason(a):
    if isinstance(a,dict):
        return {k:without_reason(v) for k,v in a.items() if k!="reason"}
    if isinstance(a,list):
        return list(map(without_reason,a))
    return a

def audit():
    reuse=[]
    summaries, depths, matches, samples, frozen = [],[],[],[],[]
    for asset,p in SOURCES.items():
        cfg=read(p/"protocol/experiment.json")
        assert sha(p/"protocol/fixed.jsonl")==cfg["workload_sha256"]
        assert sha(p/"protocol/prefix_prefill_patched.py")==cfg.get("alignment",cfg)["kernel_sha256"]
        seq=lines(p/"protocol/fixed.jsonl")[:6]
        for i,r in enumerate(seq):
            ms=r["messages"]
            clock=json.loads(ms[-1]["content"].split("TURN_OBSERVATIONS_JSON:")[-1])["replay_time"]
            a={} if i==5 else json.loads(seq[i+1]["messages"][-2]["content"])
            frozen.append(dict(asset=asset,seq_idx=i,time=clock,turn=r["turn_idx"],step=r["step_idx"],
                decision=a.get("decision"),tool=(a.get("tool_call") or {}).get("name"),
                reported_needs=len(a["reported_needs"]) if a else None,
                evidence="next prompt, first source session" if a else "no subsequent prompt"))
        for c in [1,4,8]:
            paired=[]
            for mode in ["off","on"]:
                case=f"{mode}_c{c}"
                key=dict(asset=asset,case=case)
                folder=p/"cases"/case
                d=folder/"diagnostics"
                conf=read(folder/"case_config.original.json")
                assert conf["progress_at_end"]["peak"]==c and not conf["formal_metrics_eligible"]
                stop,done=conf["stop_api_call_unix_ns"],conf["stop_api_return_unix_ns"]
                req=lines(d/"request_results.jsonl")
                report=read(d/"replay_benchmark_report.json")["aggregate"]
                assert len(req)==report["ok_requests"]==60
                keyed={}
                for r in req:
                    assert r["error"]["status"]=="ok" and r["parse_ok"]
                    msg=json.dumps(r["llm_request_messages"],ensure_ascii=False,sort_keys=True)
                    assert hashlib.sha256(msg.encode()).hexdigest()==r["request_sha256"]
                    keyed[r["source_session_id"],r["clone_idx"],r["seq_idx"]]=r
                    r["overlap"]=r["request_start_unix_ns"]<done and r["request_end_unix_ns"]>stop
                assert len(keyed)==60
                paired.append(keyed)
                before,after=[metrics(folder/f"metrics_{tag}_replay.txt") for tag in ["before","after"]]
                def delta(k):
                    return after[k]-before[k]
                stages={}
                for k in ["request_queue_time","request_prefill_time","request_decode_time",
                          "time_to_first_token","e2e_request_latency"]:
                    n=delta(k+"_seconds_count")
                    assert n==60
                    stages[k+"_s"]=delta(k+"_seconds_sum")/n
                resources=rows(d/"resource_samples.csv")
                def vals(k):
                    return [float(r[k]) for r in resources]
                samples.append(dict(**key,n=len(resources),gpu_util_mean_pct=mean(vals("gpu_util_pct")),
                    memory_peak_mib=max(vals("gpu_memory_used_mib")),power_mean_w=mean(vals("power_w")),
                    temp_peak_c=max(vals("temperature_c")),sm_clock_mean_mhz=mean(vals("sm_clock_mhz"))))
                tt=lambda r:r["timing_ms"]["ttft_ms"]
                for r in req:
                    r["prior"]=any(s["request_sha256"]==r["request_sha256"] and
                                   s["request_end_unix_ns"]<=r["request_start_unix_ns"] for s in req)
                for prior in [False,True]:
                    subset=[r for r in req if r["prior"]==prior]
                    if subset:
                        reuse.append(dict(**key,previously_completed_exact_input=prior,n=len(subset),
                            median_ms=median(map(tt,subset)),overlap_n=sum(r["overlap"] for r in subset),
                            avg_prompt_tokens=mean(r["usage"]["prompt_tokens"] for r in subset)))
                assert abs(median(map(tt,req))-report["median_ttft_ms"])<.001
                summaries.append(dict(**key,n=len(req),unique_prompts=len({r["request_sha256"] for r in req}),
                    client_median_ms=report["median_ttft_ms"],client_p95_ms=report["p95_ttft_ms"],
                    client_p99_ms=report["p99_ttft_ms"],success_rps=len(req)*1000/report["total_wall_ms"],
                    stop_api_s=(done-stop)/1e9,overlap_n=sum(r["overlap"] for r in req),
                    nonoverlap_median_ms=median(tt(r) for r in req if not r["overlap"]),
                    nonoverlap_max_ms=max(tt(r) for r in req if not r["overlap"]),
                    preemptions=delta("num_preemptions_total"),**stages))
                for i in range(6):
                    group=[r for r in req if r["seq_idx"]==i]
                    assert len(group)==10
                    depths.append(dict(**key,seq_idx=i,n=len(group),
                        mean_prompt_tokens=mean(r["usage"]["prompt_tokens"] for r in group),
                        median_ttft_ms=median(map(tt,group)),max_ttft_ms=max(map(tt,group)),
                        stop_overlap_n=sum(r["overlap"] for r in group),
                        fmea_calls=sum(action(r)[1]=="lookup_fmea_manual" for r in group),
                        missing_investigation_tool=sum(action(r)[:2]==("investigate",None) for r in group)))
            off,on=paired
            assert off.keys()==on.keys()
            for k,a in sorted(off.items()):
                b=on[k]
                assert a["request_sha256"]==b["request_sha256"]
                matches.append(dict(asset=asset,concurrency=c,source=k[0],clone=k[1],seq_idx=k[2],
                    sha256=a["request_sha256"],identical_raw=int(a["raw_response"]==b["raw_response"]),
                    identical_action=int(a["action"]==b["action"]),same_decision_tool_count=int(action(a)==action(b)),
                    same_except_reason=int(without_reason(a["action"])==without_reason(b["action"])),
                    off_ms=tt(a),on_ms=tt(b),off_stop_overlap=a["overlap"],on_stop_overlap=b["overlap"]))
    save("diagnostic_reuse",reuse)
    sensitivity=[]
    for asset in SOURCES:
        for c in [1,4,8]:
            pairs=[r for r in matches if r["asset"]==asset and r["concurrency"]==c]
            subset=[r for r in pairs if not (r["off_stop_overlap"] or r["on_stop_overlap"])]
            sensitivity.append(dict(asset=asset,concurrency=c,pairs=len(pairs),retained=len(subset),
                **{m+"_"+label+"_ms":median(r[m+"_ms"] for r in group)
                    for m in ["off","on"] for label,group in [("all",pairs),("retained",subset)]},
                identical_raw=sum(r["identical_raw"] for r in pairs),
                identical_except_reason=sum(r["same_except_reason"] for r in pairs)))
    save("diagnostic_sensitivity",sensitivity)
    for name,data in zip(["diagnostic_replay","diagnostic_depth","diagnostic_pairs","resources","fixed_history"],
                         [summaries,depths,matches,samples,frozen]):
        save(name,data)

def formal():
    evidence=TEAM/"evidence"
    assert sha(evidence/"fixed.jsonl")==sha(SOURCES["Pump3"]/"protocol/fixed.jsonl")
    wide,depth,stats,behavior=[],[],[],[]
    for row in rows(TEAM/"behavior.csv"):
        folder=evidence/row["run"]
        report=read(folder/"score.json")
        sc=report["per_scenario"]["task_02_pump3_governance_v1"]
        log=lines(folder/"run_log.jsonl")
        assert len(log)==6
        for k,v in row.items():
            if k!="run":
                assert float(v)==report["overall"].get(k,report["overall"]["proactive_performance_score"].get(k))
        calls=[r for r in log if r["tool_result"]["executed"]]
        behavior.append(dict(**row,first=sc["timely_valid_interventions"][0]["first_intervention_time"],
            verification=sc["verified_task_success"][0]["status"],
            tools=" > ".join(action(r)[1] for r in calls),
            order=calls[-1]["tool_result"]["output"]["workorder_id"],
            tool_ms=sum(r["timing_ms"]["tool_ms"] for r in calls),
            llm_ms=sum(r["timing_ms"]["latency_ms"] for r in log)))
    assert len(behavior)==6
    for c in [1,4,8]:
        comp=read(evidence/f"compare{c}.json")
        records=[]
        for mode in ["off","on"]:
            rep=read(evidence/f"{mode}_c{c}.json")
            a=rep["aggregate"]
            trials=rep["repeats_detail"]
            assert len(trials)==5 and a["ok_requests"]==a["total_timed_requests"]==300
            assert abs(sum(t["wall_ms"] for t in trials)-a["total_wall_ms"])<.01
            a["rps"]=300000/a["total_wall_ms"]
            for t in trials:
                assert t["ok_requests"]==60
                t["rps"]=60000/t["wall_ms"]
            for k in ["median_ttft_ms","p95_ttft_ms","p99_ttft_ms","rps","median_latency_ms"]:
                x=[t[k] for t in trials]
                stats.append(dict(concurrency=c,mode=mode,metric=k,pooled=a[k],
                    mean=mean(x),sample_sd=stdev(x),**{f"repeat_{i}":v for i,v in enumerate(x)}))
            summary=next(r for r in rows(TEAM/"summary.csv") if int(r["concurrency"])==c and r["cache"]==mode)
            for k in ["median_ttft_ms","p95_ttft_ms","p99_ttft_ms","rps"]:
                assert math.isclose(float(summary[k+"_pooled"]),a[k],rel_tol=1e-7)
            records.append(rep)
        off,on=records
        def compare(x,y):
            return 100*(1-y/x)
        d=dict(concurrency=c)
        for k in ["median_ttft_ms","p95_ttft_ms","p99_ttft_ms","median_latency_ms","p95_latency_ms","rps"]:
            x,y=off["aggregate"][k],on["aggregate"][k]
            d["off_"+k],d["on_"+k]=x,y
            d[k+("_gain_pct" if k=="rps" else "_reduction_pct")]=compare(x,y)*(-1 if k=="rps" else 1)
        pairs=[compare(a["median_ttft_ms"],b["median_ttft_ms"]) for a in off["repeats_detail"] for b in on["repeats_detail"]]
        assert abs(comp["latency_and_throughput"]["median_ttft_reduction_pct"]-d["median_ttft_ms_reduction_pct"])<.001
        wide.append(dict(**d,all_cross_min_reduction_pct=min(pairs),all_cross_max_reduction_pct=max(pairs),
            cross_pairs_over_20=sum(x>=20 for x in pairs),**comp["hypothesis_evaluation"],**comp["unified_pps"]))
        for i in range(6):
            a,b=[r["by_seq_idx"][str(i)] for r in records]
            assert a["count"]==b["count"]==50 and a["mean_prompt_tokens"]==b["mean_prompt_tokens"]
            depth.append(dict(concurrency=c,seq_idx=i,n_per_mode=a["count"],tokens=a["mean_prompt_tokens"],
                off_ms=a["median_ttft_ms"],on_ms=b["median_ttft_ms"],reduction_pct=compare(a["median_ttft_ms"],b["median_ttft_ms"]),
                off_p95_ms=a["p95_ttft_ms"],on_p95_ms=b["p95_ttft_ms"]))
    for name,data in zip(["comparison","depth","repeats","behavior"],[wide,depth,stats,behavior]):
        save("pump3_"+name,data)

if __name__=="__main__":
    audit()
    formal()
    print("Validated 720 diagnostic requests, 30 formal trial summaries and six behavior runs.")
