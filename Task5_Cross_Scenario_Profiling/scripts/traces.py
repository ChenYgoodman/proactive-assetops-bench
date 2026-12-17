"""Recompute trace composition and source links. Standard library, bounded memory."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import csv, gzip, hashlib, json

HOME = Path(__file__).resolve().parents[1]
OUT = HOME / "tables"
ROOT = HOME.parent
SOURCES = {"Chiller6": ROOT/"Chiller6_ScenarioA_Profiling", "Pump3": ROOT/"Pump3_ScenarioB_Profiling"}
TEAM = SOURCES["Pump3"]/"Pump3_ScenarioB_Team"

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def lines(p):
    return list(map(json.loads, p.read_text(encoding="utf-8-sig").splitlines()))

def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def save(name, data):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def events(path):
    # Kineto emits one object per indented block. Skip unrelated Python frames.
    with gzip.open(path,"rb") as f:
        for line in f:
            if b'"traceEvents": [' in line:
                break
        carry = b""
        while chunk := f.read(2**21):
            blocks = (carry+chunk).split(b"\n  },")
            carry = blocks.pop()
            for block in blocks:
                if (b'"cat": "kernel"' in block or b'prefix_prefill.py' in block
                        or b'LaunchKernel' in block or b'"cat": "gpu_mem' in block):
                    yield json.loads(block+b"}")
        # Last event in this export is trace metadata. Counts validated below.
        if b'"cat": "kernel"' in carry:
            yield json.JSONDecoder().raw_decode(carry.strip().decode())[0]

def profile(asset, folder, idx, review):
    path = folder/idx["trace_file"]
    assert sha(path)==idx["sha256"]
    names = {r["kernel_name"]:r for r in review if r["case"]==idx["case"]}
    frames, launches, kernels = defaultdict(list), {}, []
    counts, durations, groups = Counter(), Counter(), Counter()
    start, stop = float("inf"), 0
    for e in events(path):
        cat,n,t = e.get("cat"),e["name"],e.get("ts",0)
        dur = e.get("dur",0)
        args = e.get("args",{})
        if cat=="python_function" and "prefix_prefill.py" in n:
            frames[e["tid"]].append((t,t+dur))
        if cat in ("cuda_runtime","cuda_driver") and "LaunchKernel" in n:
            launches[args["correlation"]] = (e["tid"],t)
        if cat in ("kernel","gpu_memset","gpu_memcpy"):
            start,stop = min(start,t),max(stop,t+dur)
        if cat=="kernel":
            counts[n]+=1
            durations[n]+=dur
            label=names[n]["reviewed_category"]
            groups[label]+=dur
            kernels.append((t,t+dur,n,args.get("correlation"),dur))
    assert len(kernels)==idx["cuda_events"] and set(names)==set(counts)
    for n,r in names.items():
        assert counts[n]==int(r["event_count"]) and abs(durations[n]-float(r["summed_duration_us"]))<.01
    end, union = start,0
    prefix=[]
    bands = [Counter() for _ in range(20)]
    for t,b,n,co,dur in sorted(kernels):
        union+=max(0,b-max(t,end))
        end=max(end,b)
        if n=="_fwd_kernel":
            tid,ts=launches[co]
            assert any(lo<=ts<=hi for lo,hi in frames[tid])
            assert names[n]["reviewed_category"]=="prefix_prefill_attention"
            prefix.append(dur/1000)
        # Fractional overlap with each 5% of the observed CUDA window.
        width=(stop-start)/len(bands)
        for j in range(int((t-start)/width),min(20,int((b-start)/width)+1)):
            bands[j][names[n]["reviewed_category"]]+=max(0,min(b,start+(j+1)*width)-max(t,start+j*width))
    total=sum(durations.values())
    assert abs(sum(sum(x.values()) for x in bands)-total)<100
    key=dict(asset=asset,case=idx["case"])
    results=dict(**key,kernels=len(kernels),cuda_span_s=(stop-start)/1e6,kernel_sum_s=total/1e6,
                 kernel_union_s=union/1e6,linked_prefix_launches=len(prefix),
                 prefix_median_ms=median(prefix) if prefix else None,
                 prefix_max_ms=max(prefix,default=None),trace_sha256=idx["sha256"])
    labels=sorted(set(r["reviewed_category"] for r in review))
    results.update({k+"_pct":100*groups[k]/total for k in labels})
    timeline=[dict(**key,bin_idx=j,start_s=j*width/1e6,end_s=(j+1)*width/1e6,
                   **{k+"_ms":band[k]/1000 for k in labels}) for j,band in enumerate(bands)]
    return results,timeline

if __name__=="__main__":
    full,bins=[],[]
    for asset,folder in SOURCES.items():
        review=rows(folder/"analysis/reviewed_kernel_categories.csv")
        for idx in read(folder/"index.json"):
            print(asset,idx["case"],flush=True)
            result,timeline=profile(asset,folder,idx,review)
            full.append(result)
            bins.extend(timeline)
    assert len(full)==12
    save("gpu_windows",full)
    save("gpu_timeline",bins)
