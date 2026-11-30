"""확장 10구간 사후 평가 (GT는 여기서만). 정렬: Stage2 점수↓, 동점 Stage1↓. 후보 밖 GT는 놓친 것으로 셈(기존 지표와 동일)."""
import sys, json
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent; BASE=HERE.parents[1]; sys.path.insert(0,str(BASE))
from evaluate_vlm_three_pilot_ranking import gt_channels_for_overlap, ranking_metrics
c=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); rows=[]; lists=[]
for w in json.load(open(HERE/'windows.json')):
    e,iv=w['entity'],w['interval']; z=c[(c.entity==e)&(c.interval==iv)]
    s1={int(a):float(b) for a,b in zip(z.channel,z.stage1_spike_score)}; ids=sorted(s1)
    gt,_=gt_channels_for_overlap(e,int(z.start.iloc[0]),int(z.end_exclusive.iloc[0]))
    sc={int(k):v['score'] for k,v in json.load(open(HERE/'runs'/f'{e}_iv{iv}.json'))['response']['channel_scores'].items()}
    o={'stage1':sorted(ids,key=lambda ch:(-s1[ch],ch)),'stage2':sorted(ids,key=lambda ch:(-sc[ch],-s1[ch],ch))}
    k=min(len(gt),len(ids))
    for m,od in o.items():
        rows.append(dict(stratum=w['stratum'],entity=e,interval=iv,n=len(ids),n_gt=len(gt),gt_in_cand=len(set(ids)&gt),method=m,**ranking_metrics(od,gt,len(ids))))
        lists.append(dict(entity=e,method=m,top_k=k,missed_gt_in_cand=[ch for ch in od[k:] if ch in gt],nongt_in_top=[ch for ch in od[:k] if ch not in gt]))
d=pd.DataFrame(rows); d.to_csv(HERE/'eval_per_window.csv',index=False); pd.DataFrame(lists).to_csv(HERE/'eval_lists.csv',index=False)
p=d.pivot_table(index=['stratum','entity','n','n_gt','gt_in_cand'],columns='method',values=['HitRate@100%','average_precision']).round(3)
print(p.to_string()); print('\nmacro'); print(d.groupby('method')[['HitRate@100%','average_precision','precision_at_3']].mean().round(3).to_string())
print('\nby stratum'); print(d.groupby(['stratum','method'])[['HitRate@100%','average_precision']].mean().round(3).to_string())
print(); print(pd.DataFrame(lists).to_string(index=False))
