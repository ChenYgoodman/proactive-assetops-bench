"""Publication/export plots from THIS run only. Execute in the isolated reporting env."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def render(root):
    a = root / 'analysis'
    out = root / 'figures'; out.mkdir(exist_ok=True)
    pooled = rows(a / 'pooled_summary.csv')
    paired = rows(a / 'paired_changes.csv')
    colors = {'off':'#64748b', 'on':'#0284c7'}
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False,
                         'figure.constrained_layout.use':True})
    with PdfPages(out / 'Figures.pdf') as pdf:
        def save(fig, name):
            fig.savefig(out / (name + '.svg'))
            fig.savefig(out / (name + '.png'), dpi=180)
            pdf.savefig(fig); plt.close(fig)
        for key, title, ylabel in (
            ('median_ttft','Pooled median TTFT (five repeats per mode)','Milliseconds'),
            ('p95','Pooled P95 TTFT (five repeats per mode)','Milliseconds'),
            ('rps','Successful throughput (total requests / total measured seconds)','Requests / second')):
            fig, ax = plt.subplots(figsize=(8,4.6))
            for mode, offset in [('off',-.18),('on',.18)]:
                field = f'{key}_{mode}_ms' if key != 'rps' else f'rps_{mode}'
                vals = [float(p[field]) for p in pooled]
                bars = ax.bar([i+offset for i in range(3)], vals, .35, label=mode.upper(), color=colors[mode])
                ax.bar_label(bars, fmt='%.3f' if key=='rps' else '%.0f', padding=3, fontsize=9)
            ax.set_xticks(range(3), [p['concurrency'] for p in pooled]); ax.set_xlabel('Client concurrency')
            ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(); ax.margins(y=.17)
            save(fig, key)
        fig, axes = plt.subplots(1,3,figsize=(11,4),sharey=True)
        for c,ax in zip((1,4,8),axes):
            rr = [p for p in paired if int(p['concurrency'])==c]
            ax.plot([int(p['trial_idx']) for p in rr], [float(p['median_ttft_reduction_pct']) for p in rr], 'o-', color=colors['on'])
            ax.axhline(0,color='gray',lw=.8); ax.axhline(20,color='orange',ls='--',lw=.8)
            ax.set_title(f'Concurrency {c}'); ax.set_xticks(range(1,6)); ax.set_xlabel('Paired repeat')
        axes[0].set_ylabel('Paired median TTFT reduction (%)')
        fig.suptitle('Repeat variability; dashed line is the declared 20% target (at c4)')
        save(fig, 'paired_repeats')
        fig, axes = plt.subplots(1,3,figsize=(11,4.5))
        groups = json.loads((root / 'aligned_formal/groups.json').read_text())
        for c, ax in zip((1,4,8),axes):
            for mode in ('off','on'):
                data=[]
                for g in groups:
                    if g['concurrency']==c and g['cache_mode']==mode:
                        p=root/'aligned_formal'/Path(g['folder']).name/'request_results.jsonl'
                        data.extend(json.loads(s)['timing_ms']['ttft_ms']/1000 for s in p.read_text().splitlines() if s.strip())
                data.sort(); ax.step(data, [(i+1)/len(data) for i in range(len(data))],label=mode.upper(),color=colors[mode])
            ax.set_title(f'Concurrency {c}');ax.set_xlabel('TTFT (seconds)');ax.grid(alpha=.2);ax.legend()
        axes[0].set_ylabel('Empirical cumulative probability');fig.suptitle('TTFT distribution; raw requests pooled across five repeats')
        save(fig,'ttft_ecdf')
        fig,axes=plt.subplots(1,2,figsize=(10,4.5))
        for ax,field,label in zip(axes,('gpu_util_pct','gpu_memory_used_mib'),('Mean sampled GPU utilization (%)','Mean sampled GPU memory (MiB)')):
            for mode,offset in [('off',-.12),('on',.12)]:
                for i,c in enumerate((1,4,8)):
                    means=[]
                    for g in groups:
                        if g['concurrency']==c and g['cache_mode']==mode:
                            rr=rows(root/'aligned_formal'/Path(g['folder']).name/'resource_samples.csv')
                            means.append(sum(float(r[field]) for r in rr)/len(rr))
                    ax.scatter([i+offset]*len(means),means,color=colors[mode],label=mode.upper() if i==0 else None,alpha=.8)
            ax.set_xticks(range(3),[1,4,8]);ax.set_xlabel('Client concurrency');ax.set_ylabel(label);ax.legend()
        fig.suptitle('One point per formal repeat; one-Hz nvidia-smi observations')
        save(fig,'gpu_resources')
        # New profiling event sums, grouped by name-based heuristics, not hardware counters.
        summary=json.loads((root/'profiling/trace_summary.json').read_text())
        fig,ax=plt.subplots(figsize=(10,5))
        buckets={};labels=[]
        for case in summary['cases']:
            labels.append(case['case_id']); values={}
            for trace in case['trace_files']:
                for r in rows(root/'profiling'/trace['kernel_summary_csv']):
                    k=r['heuristic_category'];values[k]=values.get(k,0)+float(r['summed_duration_us'])
            buckets[case['case_id']]=values
        bottoms=[0.0]*len(labels)
        for category in sorted({k for v in buckets.values() for k in v}):
            vals=[buckets[label].get(category,0)/sum(buckets[label].values())*100 for label in labels]
            ax.bar(labels,vals,bottom=bottoms,label=category)
            bottoms=[a+b for a,b in zip(bottoms,vals)]
        ax.set_ylabel('Share of summed CUDA kernel-event durations (%)')
        ax.set_title('NEW bounded profiling windows; categories inferred from kernel names')
        ax.legend(fontsize=8,bbox_to_anchor=(1.01,1),loc='upper left')
        save(fig,'new_profile_kernel_mix')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('batch',type=Path)
    render(ap.parse_args().batch.resolve())
