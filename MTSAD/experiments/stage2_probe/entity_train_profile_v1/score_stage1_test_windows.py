"""Compare fixed SMD Stage1 candidate windows with entity/channel train profiles.

Reads train, test, Stage1 intervals, and the train-only channel profile CSV.
Does not read GT labels. Intervals are treated as half-open [start, end).
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MTSAD = HERE.parents[2]
DATA = MTSAD / 'mv_data' / 'SMD'
STAGE1 = MTSAD / 'experiments' / 'stage1_final' / 'output'
PROFILE = HERE / 'channel_profiles.csv'
OUT = HERE / 'stage1_test_candidate_scores.csv'
SUMMARY = HERE / 'stage1_test_entity_summary.json'

profiles={}
with PROFILE.open(encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f): profiles[(r['entity'],int(r['channel']))]=r
rows=[]; entity_summaries=[]
for train_path in sorted((DATA/'train').glob('*.txt')):
    entity=train_path.stem
    train=np.loadtxt(train_path,delimiter=',',dtype=float)
    test=np.loadtxt(DATA/'test'/f'{entity}.txt',delimiter=',',dtype=float)
    ivs=json.loads((STAGE1/f'{entity}.json').read_text(encoding='utf-8'))['intervals']
    n_test,c=test.shape
    entity_rows=[]
    for i,iv in enumerate(ivs,1):
        a=max(0,int(iv['start'])); b=min(n_test,int(iv['end']))
        if b<=a: continue
        for cand in iv['channels']:
            ch=int(cand['channel']); vals=test[a:b,ch]
            p=profiles[(entity,ch)]
            q05=float(p['fit_q05']); q95=float(p['fit_q95'])
            med=float(p['fit_median']); iqr=float(p['fit_iqr'])
            dq99=float(p['abs_step_q99'])
            outside=(vals<q05)|(vals>q95)
            excess=np.maximum(np.maximum(q05-vals,vals-q95),0.0)
            steps=np.abs(np.diff(vals))
            flat_steps=(steps==0)
            # Runs count consecutive samples outside the fitted central range.
            longest_out=cur=0
            for flag in outside:
                cur=cur+1 if flag else 0
                longest_out=max(longest_out,cur)
            longest_flat=cur_flat=0
            for flag in flat_steps:
                cur_flat=cur_flat+1 if flag else 0
                longest_flat=max(longest_flat,cur_flat)
            row={
                'entity':entity,'interval':i,'start':a,'end_exclusive':b,'length':b-a,
                'channel':ch,'stage1_spike_score':cand.get('spike_score'),
                'fit_median':med,'fit_q05':q05,'fit_q95':q95,'fit_iqr':iqr,
                'fit_abs_step_q50':float(p['abs_step_q50']),'fit_abs_step_q95':float(p['abs_step_q95']),
                'fit_abs_step_q99':dq99,
                'test_fraction_outside_fit_q05_q95':float(np.mean(outside)),
                'test_max_range_excess':float(np.max(excess)),
                'test_max_abs_deviation_from_fit_median':float(np.max(np.abs(vals-med))),
                'test_max_deviation_over_fit_iqr':float(np.max(np.abs(vals-med))/iqr) if iqr>0 else '',
                'test_longest_outside_run':int(longest_out),
                'test_max_abs_step':float(np.max(steps)) if len(steps) else 0.0,
                'test_count_steps_above_fit_abs_step_q99':int(np.sum(steps>dq99)),
                'test_max_step_over_fit_q99':float(np.max(steps)/dq99) if len(steps) and dq99>0 else '',
                'test_longest_exact_flat_run_steps':int(longest_flat),
                'fit_constant_channel':p['constant_in_fit'],
                'cal_fraction_outside_fit_q05_q95':float(p['cal_fraction_outside_fit_q05_q95']),
                'cal_fraction_steps_above_fit_q99':float(p['cal_fraction_above_fit_abs_step_q99']),
            }
            rows.append(row); entity_rows.append(row)
    if entity_rows:
        entity_summaries.append({
            'entity':entity,'stage1_intervals':len(ivs),'candidate_rows':len(entity_rows),
            'median_candidate_outside_fraction':float(np.median([r['test_fraction_outside_fit_q05_q95'] for r in entity_rows])),
            'candidates_with_any_range_deviation':int(sum(r['test_max_range_excess']>0 for r in entity_rows)),
            'candidates_on_fit_constant_channels':int(sum(r['fit_constant_channel']=='True' for r in entity_rows)),
            'candidates_with_finite_step_ratio':int(sum(r['test_max_step_over_fit_q99']!='' for r in entity_rows)),
        })
fields=list(rows[0])
with OUT.open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
SUMMARY.write_text(json.dumps(entity_summaries,ensure_ascii=False,indent=2),encoding='utf-8')
print(f'entities={len(entity_summaries)} stage1_intervals={sum(x["stage1_intervals"] for x in entity_summaries)} candidate_rows={len(rows)}')
print('entity,candidates,median_outside_fraction,candidates_any_deviation,constant_channel_candidates')
for r in entity_summaries:
    print(f'{r["entity"]},{r["candidate_rows"]},{r["median_candidate_outside_fraction"]:.3f},{r["candidates_with_any_range_deviation"]},{r["candidates_on_fit_constant_channels"]}')
