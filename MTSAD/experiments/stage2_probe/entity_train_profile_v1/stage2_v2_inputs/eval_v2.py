"""v2 사후 평가 (GT는 여기서만). 기존 Stage1/Stage2(continuous)와 같은 정렬·지표."""
import sys, json
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent; BASE=HERE.parent; sys.path.insert(0,str(BASE))
from evaluate_vlm_three_pilot_ranking import PILOTS, STAGE1, gt_channels_for_overlap, ranking_metrics
RUNS={'stage2_old':BASE/'vlm_three_pilot_results_continuous','v2_group':HERE/'vlm_results_group','v2_norel':HERE/'vlm_results_norel','v2_group_grid8':HERE/'vlm_results_group_grid8','shape_group':HERE/'shape_group_run','single_turn':HERE/'single_turn_run','single_shape_first':HERE/'single_turn_shape_run'}
s1=pd.read_csv(STAGE1); rows=[]; lists=[]
for e,iv in PILOTS:
    c=s1[(s1.entity==e)&(s1.interval==iv)]; s1s=dict(zip(c.channel.astype(int),c.stage1_spike_score.astype(float)))
    gt,_=gt_channels_for_overlap(e,int(c.start.iloc[0]),int(c.end_exclusive.iloc[0])); k=len(gt); ids=sorted(s1s)
    orders={'stage1':sorted(ids,key=lambda ch:(-s1s[ch],ch))}
    for m,d in RUNS.items():
        sc={int(a):int(b['score']) for a,b in json.loads((d/f'{e}_iv{iv}.json').read_text())['response']['channel_scores'].items()}
        orders[m]=sorted(ids,key=lambda ch:(-sc[ch],-s1s[ch],ch))
    for m,o in orders.items():
        rows.append(dict(entity=e,method=m,**ranking_metrics(o,gt,len(ids))))
        lists.append(dict(entity=e,method=m,missed_gt=[ch for ch in o[k:] if ch in gt],nongt_in_top=[ch for ch in o[:k] if ch not in gt]))
d=pd.DataFrame(rows); d.to_csv(HERE/'eval_per_window.csv',index=False); pd.DataFrame(lists).to_csv(HERE/'eval_missed_lists.csv',index=False)
cols=['HitRate@100%','average_precision','precision_at_5']
print(d.pivot(index='entity',columns='method',values='HitRate@100%').round(3).to_string())
print('\nmacro'); print(d.groupby('method')[cols].mean().round(3).to_string())
print(); print(pd.DataFrame(lists).to_string(index=False))
