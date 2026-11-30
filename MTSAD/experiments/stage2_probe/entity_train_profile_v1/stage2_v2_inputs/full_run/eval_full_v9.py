"""28대 전체 평가 (eval_full.py와 같은 채점, TP 틱 가중 + 기계 평균): Stage1 / v4 / v9-under, 각각 O/X + Stage1 순서, VLM 점수 순서. 완벽한 Stage2 상한도 출력.
사용: python eval_full_v9.py"""
import sys, json, types
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
for m in ['TSB_AD','TSB_AD.evaluation','TSB_AD.evaluation.basic_metrics','TSB_AD.evaluation.metrics']: sys.modules[m]=types.ModuleType(m)
sys.modules['TSB_AD.evaluation.basic_metrics'].basic_metricor=None; sys.modules['TSB_AD.evaluation.metrics'].get_metrics=None
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[3]; sys.path.insert(0,str(EXP/'sota_comparison/eval'))
from eval_channel import gt_channel_map, score_machine
DATA=EXP.parent/'mv_data/SMD'; OUT=EXP/'stage1_final/output'; SC=EXP/'stage1_final/scores'
RUNS={'v4':HERE/'runs','v9-under':HERE.parent/'v9_heat/runs_under_full'}; K=['HitRate@100%','HitRate@150%','NDCG@5','IPS@100%']
rows=[]; miss={k:0 for k in RUNS}
for f in sorted(OUT.glob('machine-*.json')):
    r=json.loads(f.read_text()); e,T=r['machine'],r['length']
    if not (DATA/'interpretation_label'/f'{e}.txt').exists(): continue
    y=np.loadtxt(DATA/'test_label'/f'{e}.txt',delimiter=',').astype(int)[:T]; S=np.load(SC/f'{e}.npz')['channel_score'][:,:T].astype(float); gts=gt_channel_map(DATA,e,T)
    tb=rankdata(np.where(np.isfinite(S),S,-1e18),axis=0)/(S.shape[0]+1); pred=np.zeros(T,bool); perf=np.zeros_like(S,bool); z=np.zeros_like(S,bool)
    B={k:(tb.copy(),z.copy()) for k in RUNS}
    for i,iv in enumerate(r['intervals'],1):
        a,b=iv['start'],iv['end']; pred[a:b]=True; cand={int(c['channel']) for c in iv['channels']}
        for t in range(a,min(b,T)):
            if gts[t]: perf[list(cand&gts[t]),t]=True
        for k,R in RUNS.items():
            p=R/f'{e}_iv{i}.json'
            if not p.exists():
                if ((y[a:b]>0)&np.array([bool(gts[t]) for t in range(a,min(b,T))])).any(): miss[k]+=1
                continue
            A,bo=B[k]
            for c,x in json.loads(p.read_text())['response']['channel_scores'].items(): A[int(c),a:b]+=10+x['score']; bo[int(c),a:b]|=x['is_anomaly']
    tp=pred&(y>0); row={'machine':e}
    o=score_machine(S,tp,gts,z); row.update({f'Stage1만|{q}':o[q] for q in K}); row['w']=o['TP ticks']
    o=score_machine(S,tp,gts,perf); row.update({f'완벽한 Stage2|{q}':o[q] for q in K})
    for k,(A,bo) in B.items():
        o=score_machine(S,tp,gts,bo); row.update({f'{k} O/X+Stage1순서|{q}':o[q] for q in K})
        o=score_machine(A,tp,gts,z); row.update({f'{k} VLM점수순서|{q}':o[q] for q in K})
    rows.append(row)
d=pd.DataFrame(rows).set_index('machine'); cols=[c for c in d.columns if '|' in c]
res=pd.DataFrame({'TP 틱 가중':pd.Series({c:np.average(d[c].dropna(),weights=d.w[d[c].notna()]) for c in cols}),'machine 평균':d[cols].mean()})
res.index=pd.MultiIndex.from_tuples([tuple(c.split('|')) for c in res.index]); res=res.round(3); res.to_csv(HERE/'eval_full_v9.csv')
print('VLM 결과 없는 대상 구간:',miss); print(res['TP 틱 가중'].unstack(1)[K].to_string()); print(); print(res['machine 평균'].unstack(1)[K].to_string())
