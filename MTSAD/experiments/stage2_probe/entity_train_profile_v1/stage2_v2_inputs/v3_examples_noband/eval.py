"""13구간 비교 (GT는 여기서만): Stage1 / 이전(모양 먼저, 초록 띠 있음) / v3(초록 띠 없음 + 점수 예시)."""
import sys, json
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent; V2=HERE.parent; BASE=V2.parent; sys.path.insert(0,str(BASE))
from evaluate_vlm_three_pilot_ranking import gt_channels_for_overlap, ranking_metrics
c=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); rows=[]; lists=[]
def prev_path(e,iv,st): return (V2/'single_turn_shape_run' if st=='pilot' else V2/'expand10'/'runs')/f'{e}_iv{iv}.json'
for w in json.load(open(HERE/'windows13.json')):
    e,iv,st=w['entity'],w['interval'],w['stratum']; z=c[(c.entity==e)&(c.interval==iv)]
    s1={int(a):float(b) for a,b in zip(z.channel,z.stage1_spike_score)}; ids=sorted(s1)
    gt,_=gt_channels_for_overlap(e,int(z.start.iloc[0]),int(z.end_exclusive.iloc[0])); k=min(len(gt),len(ids))
    o={'stage1':sorted(ids,key=lambda ch:(-s1[ch],ch))}
    for m,pth in (('prev_shape_first',prev_path(e,iv,st)),('v3',HERE/'runs'/f'{e}_iv{iv}.json')):
        sc={int(a):v['score'] for a,v in json.load(open(pth))['response']['channel_scores'].items()}
        o[m]=sorted(ids,key=lambda ch:(-sc[ch],-s1[ch],ch))
        if m=='v3': nuniq=len(set(sc.values()))
    for m,od in o.items():
        rows.append(dict(stratum=st,entity=e,interval=iv,n=len(ids),method=m,**ranking_metrics(od,gt,len(ids))))
        lists.append(dict(win=f'{e}_iv{iv}',method=m,missed=[ch for ch in od[k:] if ch in gt],nongt_top=[ch for ch in od[:k] if ch not in gt]))
    rows[-1]['distinct_scores']=nuniq
d=pd.DataFrame(rows); d.to_csv(HERE/'eval_per_window.csv',index=False); pd.DataFrame(lists).to_csv(HERE/'eval_lists.csv',index=False)
print(d.pivot_table(index=['stratum','entity','interval','n'],columns='method',values='HitRate@100%').round(3).to_string())
print('\nmacro (13)'); print(d.groupby('method')[['HitRate@100%','average_precision','precision_at_3']].mean().round(3).to_string())
print('\nmacro (new 10)'); print(d[d.stratum!='pilot'].groupby('method')[['HitRate@100%','average_precision']].mean().round(3).to_string())
print('\nv3 distinct scores per window:',d[d.method=='v3'].set_index('entity').distinct_scores.to_dict())
L=pd.DataFrame(lists); print(L[L.method!='prev_shape_first'].to_string(index=False))
