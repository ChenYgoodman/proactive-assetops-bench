#!/usr/bin/env python3
"""Recompute stored scores/comparisons using the batch's frozen Python source."""
import argparse,json,shutil,sys,tempfile
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('batch',type=Path)
ap.add_argument('--out',type=Path,default=Path('HPML_Formal_Results'))
args=ap.parse_args();b=args.batch.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);shutil.copytree(b/'frozen_sources',root/'framework');sys.path.insert(0,temp)
    from framework.score import score_run
    from framework.compare import compare_runs
    checks=[]
    for mode in ('off','on'):
        live=b/f'behavior_{mode}'
        r=score_run(b/'scenario',b/'scenario',live/'run_log.jsonl',out/f'recomputed_behavior_{mode}.json')
        assert r==json.loads((live/'score_report.json').read_text())
        checks.append('behavior_'+mode)
        for c in (1,4,8):
            r=score_run(b/'scenario',b/'scenario',live/'run_log.jsonl',out/f'recomputed_score_{mode}_c{c}.json',replay_path=b/f'replay_{mode}_c{c}.json')
            assert r==json.loads((b/f'score_{mode}_c{c}.json').read_text())
            checks.append(f'score_{mode}_c{c}')
    for c in (1,4,8):
        r=compare_runs(b/'behavior_off/run_summary.json',b/'behavior_on/run_summary.json',out/f'recomputed_comparison_c{c}.json',off_log_path=b/'behavior_off/run_log.jsonl',on_log_path=b/'behavior_on/run_log.jsonl',off_score_path=b/f'score_off_c{c}.json',on_score_path=b/f'score_on_c{c}.json',off_replay_path=b/f'replay_off_c{c}.json',on_replay_path=b/f'replay_on_c{c}.json')
        assert r==json.loads((b/f'comparison_c{c}.json').read_text())
        checks.append(f'compare_c{c}')
    (out/'source_reexecution.json').write_text(json.dumps(dict(all_exact_matches=True,reproduced_reports=checks),indent=2))
    print('Exact re-execution matches:',len(checks))
