"""Build the English PDF and standalone figures from the audited CSV tables.
Narrative describes the supplied snapshot. Revise it before using other inputs.
"""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import numpy as np
from traces import HOME, OUT, rows

FIG=HOME/"figures"
FIG.mkdir(exist_ok=True)
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"pdf.fonttype":42,
    "axes.spines.right":False,"axes.spines.left":False,"axes.spines.top":False,
    "axes.edgecolor":"#c4d2da","xtick.major.size":0,"ytick.major.size":0,
    "xtick.color":"#425972","ytick.color":"#425972","text.color":"#122f46","axes.labelcolor":"#425972"})
NAVY,TEAL,AMBER,MUTED="#24486a","#007e76","#b75121","#425972"
assets=["Chiller6","Pump3"]
cases=["off_c1","on_c1","off_c4","on_c4","off_c8","on_c8"]
def get(name):
    return rows(OUT/(name+".csv"))
def index(name):
    return {(r["asset"],r["case"]):r for r in get(name)}
gpu=index("gpu_windows")
diag=index("diagnostic_replay")
comp=get("pump3_comparison")
trials=get("pump3_repeats")
depth=get("pump3_depth")
W,H=8.5,11
def txt(x,y,t,size=10.5,c=NAVY,b=False,**kw):
    return f.text(x/W,1-y/H,t,ha="left",va="top",fontsize=size,color=c,
                  fontweight="bold" if b else "normal",linespacing=1.38,**kw)
def page(n,section,title,lead):
    global f
    f=plt.figure(figsize=(W,H))
    txt(.62,.44,"TEAM 16     /     TASK 5      +      "+section.upper(),9,TEAL,True)
    txt(7.33,.44,"0%d / 05"%n,9,MUTED,True)
    txt(.60,.82,title,19.2,"#102e47",True)
    txt(.62,1.31,lead,10.8)
    txt(.62,10.51,"HPML     /     Shared prefix caching in proactive AssetOpsBench",8.6,MUTED)
def heading(y,s):
    txt(.62,y,s,12.1,TEAL,True)
def axis(x,y,w,h):
    return f.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def crop(name,t,b):
    f.savefig(FIG/(name+".png"),dpi=300,bbox_inches=Bbox.from_extents(.35,H-b,8.15,H-t),facecolor="white")
def finish(source):
    txt(.62,10.04,source,8.3,MUTED)
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    for t in f.texts:
        box=t.get_window_extent(renderer)
        if box.x1>f.bbox.x1-25:
            raise ValueError("Line too wide: "+t.get_text())
    pdf.savefig(f)
    plt.close(f)
def table(y,cols,data,xs,dy=.33,size=9.7):
    for j,r in enumerate([cols]+data):
        for i,(x,v) in enumerate(zip(xs,r)):
            txt(x,y+j*dy,v,size if j else size-.5,TEAL if not j else NAVY,i==0 or j==0)
def lineaxes(ax,title):
    ax.grid(axis="y",color="#e1e8ec",lw=.7)
    ax.set_axisbelow(True)
    ax.set_title(title,fontsize=10.1,loc="left",fontweight="bold",pad=8)
    ax.set_ylim(bottom=0)
def legend(labels,colors,y):
    f.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],ncol=len(labels),
        loc="upper center",bbox_to_anchor=(.5,1-y/H),frameon=False,fontsize=9,handlelength=1.3,columnspacing=1.7)

with PdfPages(HOME/"Team16_Task5_Profiling.pdf",metadata={"Title":"Prefix caching on Chiller6 and Pump3"}) as pdf:
    page(1,"Formal replay","Pump3 meets the latency target at C4",
         "Automatic prefix caching (APC) cut median time to first token (TTFT) by 25.4% at four\n"
         "concurrent sessions. The target was 20%. Neither mode verified the maintenance task.")
    heading(1.99,"Pump3 formal replay across five repeats")
    legend(["APC off","APC on"],[NAVY,TEAL],2.23)
    for j,(k,l,scale) in enumerate([("median_ttft_ms","Median TTFT (s)",1000),("rps","Successful requests per second",1)]):
        ax=axis(1.06+j*3.78,2.97,2.96,1.54)
        for m,(mode,color) in enumerate([("off",NAVY),("on",TEAL)]):
            rr=[r for r in trials if r["mode"]==mode and r["metric"]==k]
            x=np.arange(3)+(-.15 if not m else .15)
            v=np.array([[float(r[f"repeat_{i}"])/scale for i in range(5)] for r in rr])
            for a,z in zip(x,v):
                ax.scatter(a+np.linspace(-.092,.092,5),z,color=color,s=12,alpha=.48)
            ax.errorbar(x,v.mean(1),yerr=v.std(1,ddof=1),fmt="D",ms=4,capsize=5,color=color)
        ax.set_xticks(range(3),["C1","C4","C8"])
        ax.set_xlim(-.47,2.47)
        lineaxes(ax,l)
    txt(.64,4.88,"Dots show individual repeats. Diamonds and bars show the mean ± one sample SD.",9,MUTED)
    crop("01_pump3_repeats",1.89,5.13)
    heading(5.34,"Pooled client results with APC off and on")
    data=[]
    for r in comp:
        def pair(k,scale=1000):
            return " → ".join(f"{float(r[m+'_'+k])/scale:.{3 if scale==1 else 2}f}" for m in ["off","on"])
        data.append(["C"+r["concurrency"],*[pair(k) for k in ["median_ttft_ms","p95_ttft_ms","p99_ttft_ms"]],pair("rps",1)])
    table(5.76,["Load","Median (s)","p95 (s)","p99 (s)","Requests/s"],data,[.64,1.44,2.99,4.54,6.11])
    txt(.64,7.10,"At C4, even the slowest ON repeat beat the fastest OFF repeat by 22.9% on median\n"
        "TTFT. OFF and ON ran in separate VM sessions. Comparing all 25 combinations checks\n"
        "sensitivity to repeat choice. These combinations share the same ten trials.",10.2)
    txt(.64,7.92,"At C8, throughput rose 48.2% and median full-response latency fell 18.5%. Users still\n"
        "waited 27.7% longer for the first token at the median and 16.1% longer at p95. For\n"
        "interactive use, C4 with APC offers a better balance within the tested settings.",10.2)
    txt(.64,8.84,"All 1,800 requests succeeded. Each condition pools five 60-request repeats. Throughput\n"
        "uses total successes divided by total elapsed seconds. Only Pump3 has formal timing\n"
        "files in this snapshot. Chiller6 diagnostic readings cannot establish a formal pass.",10.1,MUTED)
    finish("Sources    Pump3_ScenarioB_Team/evidence, off_c*.json, on_c*.json and compare4.json\n"
           "Analysis   tables/pump3_comparison.csv and tables/pump3_repeats.csv")

    page(2,"Request depth","Why the median hides slow requests",
        "At C4, Pump3 improved at four of six request positions. The two exceptions coincide\n"
        "with new telemetry at 08:30 and 08:45. At C8, the first request also became slower.")
    heading(1.99,"Pump3 formal median TTFT by request index")
    legend(["APC off","APC on"],[NAVY,TEAL],2.24)
    for j,c in enumerate([4,8]):
        ax=axis(1.04+3.78*j,2.97,3.01,1.56)
        rr=[r for r in depth if int(r["concurrency"])==c]
        for mode,color,marker in [("off",NAVY,"o"),("on",TEAL,"D")]:
            ax.plot(range(6),[float(r[mode+"_ms"])/1000 for r in rr],marker=marker,ms=4,color=color,lw=1.85)
        ax.set_xticks(range(6))
        ax.set_ylim(0,25)
        lineaxes(ax,f"C{c}   /   seconds")
    txt(.64,4.87,"Each point pools 50 requests. Index 0 starts a session. A single tick can contain multiple requests.",8.9,MUTED)
    crop("02_pump3_depth",1.89,5.12)
    heading(5.37,"How often was an identical input already complete?")
    txt(.64,5.77,"For each diagnostic request, we checked whether an earlier response to exactly the\n"
        "same message list had finished before dispatch. Simultaneous copies do not qualify.",10.2)
    reuse=get("diagnostic_reuse")
    data=[]
    for c in [1,4,8]:
        vals={r["previously_completed_exact_input"]:r for r in reuse if r["asset"]=="Pump3" and r["case"]==f"on_c{c}"}
        data.append([f"C{c}",vals["True"]["n"]+" / 60",*[f'{float(vals[k]["median_ms"])/1000:.3f} s' for k in ["True","False"]]])
    table(6.47,["Pump3 ON","Prior match","Median with match","Median without match"],data,[.64,2.07,3.61,5.73])
    txt(.64,7.91,"Pump3 used five source sessions cloned twice, yielding only 12 distinct message lists.\n"
        "Chiller6 used one session cloned ten times, yielding 60 distinct lists. Chiller6 can still\n"
        "reuse partial prefixes. Neither experiment reported actual cached-token counts.",10.2)
    txt(.64,8.83,"The drop from 48 to 12 prior matches is consistent with less opportunity for exact reuse.\n"
        "Batching, request order and profiler overhead also change. This diagnostic split cannot\n"
        "identify which factor caused the C8 regression in the formal trials.",10.2,MUTED)
    finish("Sources    Pump3 formal by_seq_idx and both scenarios’ cases/*/diagnostics/request_results.jsonl\n"
           "Analysis   tables/pump3_depth.csv and tables/diagnostic_reuse.csv")

    page(3,"GPU and server diagnostics","Prefix attention dominates both C8 windows",
         "We reprocessed 398,182 GPU kernels in 12 traces. All 364 prefix launches matched a\n"
         "CUDA correlation ID and a prefix_prefill.py frame on the launching CPU thread.")
    heading(1.97,"Share of summed GPU kernel duration in each sample")
    legend(["GEMM and quantization","Prefix attention","Remaining kernels"],[NAVY,TEAL,"#c8d8e2"],2.25)
    for j,a in enumerate(assets):
        ax=axis(1.42+j*3.73,2.92,2.61,1.74)
        rr=[gpu[a,k] for k in cases]
        g=np.array([float(r["gemm_or_quantized_matmul_pct"]) for r in rr])
        h=np.array([float(r["prefix_prefill_attention_pct"]) for r in rr])
        y=np.arange(6)
        for v,x,color in [(g,0,NAVY),(h,g,TEAL),(100-g-h,g+h,"#c8d8e2")]:
            ax.barh(y,v,left=x,color=color,height=.75)
        for i in range(6):
            ax.text(g[i]+h[i]/2 if i%2 else g[i]/2,i,f"{(h[i] if i%2 else g[i]):.1f}%",color="white",ha="center",va="center",fontsize=8.3)
        ax.set_yticks(y,[s.split("_")[1].upper()+" "+s.split("_")[0] for s in cases],fontsize=8.4)
        ax.set_xlim(0,100)
        ax.invert_yaxis()
        ax.set_xticks([0,50,100],["0","50%","100%"])
        ax.set_title(a,loc="left",fontsize=10,fontweight="bold")
    txt(.64,5.02,"Each window covers 9.97–15.67 seconds of CUDA events. Kernel time can overlap across streams.",8.9,MUTED)
    crop("03_kernel_mix",1.88,5.26)
    heading(5.47,"Mean server time per request in the diagnostic replays")
    legend(["Queue","Prefill","Decode"],["#bd6229",TEAL,NAVY],5.75)
    for j,a in enumerate(assets):
        ax=axis(1.42+j*3.73,6.45,2.61,1.45)
        left=np.zeros(6)
        for k,color in zip(["queue","prefill","decode"],["#bd6229",TEAL,NAVY]):
            v=np.array([float(diag[a,s]["request_"+k+"_time_s"]) for s in cases])
            ax.barh(y,v,left=left,color=color,height=.72)
            left+=v
        ax.set_yticks(y,[s.split("_")[1].upper()+" "+s.split("_")[0] for s in cases],fontsize=8.4)
        ax.set_xlim(0,27)
        ax.invert_yaxis()
        ax.set_xticks([0,5,10,15,20,25],["0","5","10","15","20","25 s"])
        ax.set_title(a,loc="left",fontsize=10,fontweight="bold")
    txt(.64,8.24,"Means use server counter differences over all 60 requests per case, including profiler overhead.",8.9,MUTED)
    crop("04_server_stages",5.36,8.50)
    txt(.64,8.80,"At C8, APC reduced mean queue time by 3.56 s on Chiller6 and 3.76 s on Pump3, while\n"
        "prefill grew by 2.69 s and 2.61 s. The opposing movements help explain why throughput\n"
        "and first-token latency need separate evaluation. Each condition has one profile.",10.2)
    finish("Sources    Both scenarios’ trace.pt.trace.json.gz, reviewed_kernel_categories.csv and metrics snapshots\n"
           "Analysis   tables/gpu_windows.csv, tables/gpu_timeline.csv and tables/diagnostic_replay.csv")

    page(4,"Diagnostic replay","Chiller6 is sensitive to the profiling window",
         "The C4 median improved across all six request positions in the Chiller6 profile. At C8,\n"
         "the direction of the overall change depends on which requests we include.")
    heading(2.00,"Chiller6 diagnostic TTFT by request index")
    legend(["APC off","APC on"],[NAVY,TEAL],2.24)
    for j,c in enumerate([4,8]):
        ax=axis(1.04+3.78*j,2.97,3.01,1.56)
        for mode,color,marker in [("off",NAVY,"o"),("on",TEAL,"D")]:
            rr=[r for r in get("diagnostic_depth") if r["asset"]=="Chiller6" and r["case"]==f"{mode}_c{c}"]
            ax.plot(range(6),[float(r["median_ttft_ms"])/1000 for r in rr],marker=marker,ms=4,color=color,lw=1.85)
        ax.set_xticks(range(6))
        ax.set_ylim(0,26)
        lineaxes(ax,f"C{c}   /   median seconds")
    txt(.64,4.87,"Each point covers ten requests in one instrumented replay. Prompt length grew from 1,682 to 4,041 tokens.",8.5,MUTED)
    crop("05_chiller6_diagnostic_depth",1.88,5.12)
    heading(5.34,"What changes when we exclude profiler stop calls?")
    data=[]
    for r in get("diagnostic_sensitivity")[:3]:
        data.append(["C"+r["concurrency"],*[" → ".join(f"{float(r[m+'_'+k+'_ms'])/1000:.3f}" for m in ["off","on"])
                     for k in ["all","retained"]],r["retained"]+" / 60"])
    table(5.77,["Load","All pairs (s)","Retained pairs (s)","Retained"],data,[.64,1.76,4,6.60])
    txt(.64,7.14,"Values show OFF → ON medians. We matched inputs by session, clone, index and hash,\n"
        "then removed both sides if either request overlapped the profiler stop API call. At C8,\n"
        "all eight excluded pairs came from index 1. This changes the request mix, so the filtered\n"
        "estimate cannot recover the latency of an uninstrumented run.",10.2)
    txt(.64,8.25,"At C8, Chiller6’s first request rose from 7.57 to 24.31 s. The last fell from 12.05 to 4.75 s.\n"
        "The initial slowdown lies outside the stop call. A useful follow-up would vary the number\n"
        "of simultaneous session starts while holding the prompts and total requests fixed.",10.1)
    txt(.64,9.17,"Pump3 illustrates the risk of extrapolation. Its C8 diagnostic median fell from 11.07 to\n"
        "9.82 s, while the five-repeat formal median rose from 8.50 to 10.85 s.",10.1,MUTED)
    finish("Sources    Both scenarios’ case_config.original.json and diagnostic request timestamps\n"
           "Analysis   tables/diagnostic_depth.csv, diagnostic_pairs.csv and diagnostic_sensitivity.csv")

    page(5,"Behavior and interpretation","A work order alone cannot verify success",
        "The two cases require different checks. Chiller6 must distinguish a planned transient\n"
        "from fouling. Pump3 must confirm a bearing fault and wait for shutdown approval.")
    heading(2.01,"Chiller6   /   Evidence from one frozen history")
    txt(.64,2.41,"The agent waited through a planned load shift at 08:15 and a spike on the adjacent\n"
        "chiller at 08:30. At 08:45 it saw two elevated approach temperatures, 3.3 and 3.5 °C,\n"
        "consulted the FMEA manual and created maintenance order WO-3-1. The next prompt\n"
        "confirms the order was open.",10.3)
    txt(.64,3.50,"Both the lookup and creation steps reported the same need. No history query preceded\n"
        "creation. The source ends with the 09:00 input. The last reply, formal behavior scores\n"
        "and OFF/ON parity remain unverified. Deduplicate reports by asset and fault.",10.3)
    heading(4.49,"Pump3   /   Five OFF runs and one ON validation")
    table(4.92,["Time","Observation or action","Assessment"],[
        ["08:15","49.5 °C and 2.4 mm/s","Early check returned normal"],
        ["08:30","76 °C and 7.8 mm/s","Temperature checked, approval requested"],
        ["08:45","Approval in force","Order WO-3-0 opened, verification pending"]],
        [.64,1.55,4.08],size=9.35)
    txt(.64,6.32,"All six runs found the need (F1 = 1) and recorded zero unauthorized attempts. The first\n"
        "investigation was early in every run. Each run had one unnecessary tick out of four and\n"
        "zero verified completions out of one. No run checked vibration with the anomaly tool,\n"
        "consulted the manual or queried open orders.",10.25)
    heading(7.47,"What the joint score means for the project")
    txt(.64,7.86,"At C4, the anchored system factor rose from 0.500 to 0.566. Early intervention with\n"
        "pending verification gives zero proactive quality, so PPS stayed at zero. The framework\n"
        "passes its relative test because verified success did not fall. Neither mode completed\n"
        "the verified task. The supplied governance package omits the exact hidden rubric.",10.15)
    txt(.64,9.02,"Retest with an evidence check before escalation, a single need report per fault and an\n"
        "open-order lookup before creation. Keep approval checks and score each live run.",10.1,MUTED)
    finish("Sources    Chiller6 protocol/fixed.jsonl, Pump3 evidence/*_s3_*/run_log.jsonl and score.json\n"
           "Scoring    framework/score.py, compare4.json and tables/pump3_behavior.csv")
