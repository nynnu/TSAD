"""VLM 점수로 순위 매기기 (eval_full.py와 같은 채점). 후보 채널은 VLM score 순서로 맨 앞, 후보 밖 채널은 그 뒤 Stage1 순서.
A: VLM score만 / B: is_anomaly 먼저, 그 안에서 VLM score / 기존: is_anomaly만 앞으로, 순서는 Stage1. 동점·후보 밖은 Stage1 순서."""
import sys, json, types
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
for m in ['TSB_AD','TSB_AD.evaluation','TSB_AD.evaluation.basic_metrics','TSB_AD.evaluation.metrics']: sys.modules[m]=types.ModuleType(m)
sys.modules['TSB_AD.evaluation.basic_metrics'].basic_metricor=None; sys.modules['TSB_AD.evaluation.metrics'].get_metrics=None
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[3]; sys.path.insert(0,str(EXP/'sota_comparison/eval'))
from eval_channel import gt_channel_map, score_machine
DATA=EXP.parent/'mv_data/SMD'; OUT=EXP/'stage1_final/output'; SC=EXP/'stage1_final/scores'; RUNS=HERE/'runs'
K=['HitRate@100%','HitRate@150%','NDCG@5','IPS@100%','IPS@150%']; rows=[]
for f in sorted(OUT.glob('machine-*.json')):
    r=json.loads(f.read_text()); e,T=r['machine'],r['length']
    if not (DATA/'interpretation_label'/f'{e}.txt').exists(): continue
    y=np.loadtxt(DATA/'test_label'/f'{e}.txt',delimiter=',').astype(int)[:T]; S=np.load(SC/f'{e}.npz')['channel_score'][:,:T].astype(float)
    gts=gt_channel_map(DATA,e,T); pred=np.zeros(T,bool)
    tb=rankdata(np.where(np.isfinite(S),S,-1e18),axis=0)/(S.shape[0]+1)   # Stage1 순서 (0~1), 동점 깨기용
    old=np.zeros_like(S,bool); A=tb.copy(); B=tb.copy()
    for i,iv in enumerate(r['intervals'],1):
        a,b=iv['start'],iv['end']; pred[a:b]=True; p=RUNS/f'{e}_iv{i}.json'
        if not p.exists(): continue
        for c,x in json.loads(p.read_text())['response']['channel_scores'].items():
            c=int(c); s=float(x['score']); A[c,a:b]+=10+s; B[c,a:b]+=10+s+1000*bool(x['is_anomaly']); old[c,a:b]|=bool(x['is_anomaly'])
    tp=pred&(y>0); row={'machine':e}; z=np.zeros_like(S,bool)
    for name,(SS,bo) in {'Stage1':(S,z),'기존(is_anomaly만)':(S,old),'A: VLM score만':(A,z),'B: is_anomaly→score':(B,z)}.items():
        o=score_machine(SS,tp,gts,bo); row.update({f'{name}|{k}':o[k] for k in K}); row['TP ticks']=o['TP ticks']
    rows.append(row)
d=pd.DataFrame(rows).set_index('machine'); w=d['TP ticks']; cols=[c for c in d.columns if '|' in c]
res=pd.DataFrame({'TP 틱 가중':pd.Series({c:np.average(d[c].dropna(),weights=w[d[c].notna()]) for c in cols}),'machine 평균':d[cols].mean()})
res.index=pd.MultiIndex.from_tuples([tuple(c.split('|')) for c in res.index]); res=res.round(3); res.to_csv(HERE/'eval_vlm_score_summary.csv')
print(res['TP 틱 가중'].unstack(1)[K].to_string()); print(); print(res['machine 평균'].unstack(1)[K].to_string())
