"""13구간을 SOTA 채점 방식(eval_channel.py 고정 모드: TP 틱마다 채널 순위)으로: Stage1 vs Stage1+v4(VLM이 '이상'으로 고른 채널을 앞으로)."""
import sys, json, types
from pathlib import Path
import numpy as np, pandas as pd
for m in ['TSB_AD','TSB_AD.evaluation','TSB_AD.evaluation.basic_metrics','TSB_AD.evaluation.metrics']: sys.modules[m]=types.ModuleType(m)   # oracle 미사용 → 빈 모듈
sys.modules['TSB_AD.evaluation.basic_metrics'].basic_metricor=None; sys.modules['TSB_AD.evaluation.metrics'].get_metrics=None
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[3]; sys.path.insert(0,str(EXP/'sota_comparison/eval'))
from eval_channel import gt_channel_map, score_machine
DATA=EXP.parent/'mv_data/SMD'; OUT=EXP/'stage1_final/output'; SC=EXP/'stage1_final/scores'; rows=[]
for w in json.load(open(HERE/'windows13.json')):
    e,iv=w['entity'],w['interval']; r=json.loads((OUT/f'{e}.json').read_text()); T=r['length']; I=r['intervals'][iv-1]
    y=np.loadtxt(DATA/'test_label'/f'{e}.txt',delimiter=',').astype(int)[:T]; S=np.load(SC/f'{e}.npz')['channel_score'][:,:T].astype(float)
    gts=gt_channel_map(DATA,e,T); pred=np.zeros(T,bool); pred[I['start']:I['end']]=True; tp=pred&(y>0)
    v=json.load(open(HERE/'runs'/f'{e}_iv{iv}.json'))['response']['channel_scores']
    boost=np.zeros_like(S,bool); boost[[int(c) for c,x in v.items() if x['is_anomaly']],I['start']:I['end']]=True
    a=score_machine(S,tp,gts,np.zeros_like(S,bool)); b=score_machine(S,tp,gts,boost)
    rows.append(dict(win=f'{e} iv{iv}',ticks=a['TP ticks'],**{f's1 {k}':a[k] for k in ['HitRate@100%','HitRate@150%','IPS@100%']},**{f's1+v4 {k}':b[k] for k in ['HitRate@100%','HitRate@150%','IPS@100%']}))
d=pd.DataFrame(rows); d.to_csv(HERE/'eval_sota_style.csv',index=False); print(d.round(3).to_string(index=False))
cols=[c for c in d.columns if c.startswith('s1')]
print('\n구간 평균'); print(d[cols].mean().round(3).to_string())
print('\nTP틱 가중 평균'); print(pd.Series({c:np.average(d[c],weights=d.ticks) for c in cols}).round(3).to_string())
