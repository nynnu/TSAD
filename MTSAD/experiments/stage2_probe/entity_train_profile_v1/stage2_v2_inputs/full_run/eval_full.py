"""SMD 전체 채널 점수 (eval_channel 고정 모드와 같은 계산): Stage1 / Stage1→v4 (VLM이 '이상'으로 고른 채널을 그 구간에서 앞으로) / 완벽한 Stage2 상한.
VLM 결과가 없는 구간(TP 틱 없음)은 채점에 들어가지 않음. 분석용: GT 채널 유지율, 정상 채널 유지율."""
import sys, json, types
from pathlib import Path
import numpy as np, pandas as pd
for m in ['TSB_AD','TSB_AD.evaluation','TSB_AD.evaluation.basic_metrics','TSB_AD.evaluation.metrics']: sys.modules[m]=types.ModuleType(m)
sys.modules['TSB_AD.evaluation.basic_metrics'].basic_metricor=None; sys.modules['TSB_AD.evaluation.metrics'].get_metrics=None
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[3]; sys.path.insert(0,str(EXP/'sota_comparison/eval'))
from eval_channel import gt_channel_map, score_machine
DATA=EXP.parent/'mv_data/SMD'; OUT=EXP/'stage1_final/output'; SC=EXP/'stage1_final/scores'; RUNS=HERE/'runs'
rows=[]; keep={'gt_total':0,'gt_kept':0,'non_total':0,'non_kept':0}; done=0
for f in sorted(OUT.glob('machine-*.json')):
    r=json.loads(f.read_text()); e,T=r['machine'],r['length']
    if not (DATA/'interpretation_label'/f'{e}.txt').exists(): continue
    y=np.loadtxt(DATA/'test_label'/f'{e}.txt',delimiter=',').astype(int)[:T]; S=np.load(SC/f'{e}.npz')['channel_score'][:,:T].astype(float)
    gts=gt_channel_map(DATA,e,T); pred=np.zeros(T,bool); vlm=np.zeros_like(S,bool); perfect=np.zeros_like(S,bool)
    for i,iv in enumerate(r['intervals'],1):
        a,b=iv['start'],iv['end']; pred[a:b]=True; cand={int(c['channel']) for c in iv['channels']}
        p=RUNS/f'{e}_iv{i}.json'
        if p.exists():
            done+=1; pick={int(c) for c,x in json.loads(p.read_text())['response']['channel_scores'].items() if x['is_anomaly']}
            vlm[list(pick),a:b]=True
            g=set().union(*[gts[t] for t in range(a,min(b,T)) if gts[t] and y[t]>0])
            keep['gt_total']+=len(cand&g); keep['gt_kept']+=len(pick&g); keep['non_total']+=len(cand-g); keep['non_kept']+=len(pick-g)
        for t in range(a,min(b,T)):
            if gts[t]: perfect[list(cand&gts[t]),t]=True
    tp=pred&(y>0); row={'machine':e}
    for name,boost in (('Stage1',np.zeros_like(S,bool)),('Stage1→v4',vlm),('완벽한 Stage2',perfect)):
        o=score_machine(S,tp,gts,boost); row.update({f'{name}|{k}':o[k] for k in ['HitRate@100%','HitRate@150%','NDCG@5','IPS@100%','IPS@150%']}); row['TP ticks']=o['TP ticks']
    rows.append(row)
d=pd.DataFrame(rows).set_index('machine'); d.to_csv(HERE/'eval_full_per_machine.csv')
w=d['TP ticks']; cols=[c for c in d.columns if '|' in c]
res=pd.DataFrame({'machine 평균':d[cols].mean(),'TP 틱 가중':pd.Series({c:np.average(d[c].dropna(),weights=w[d[c].notna()]) for c in cols})})
res.index=pd.MultiIndex.from_tuples([tuple(c.split('|')) for c in res.index]); res=res.round(3); res.to_csv(HERE/'eval_full_summary.csv')
print(f'VLM 결과 있는 구간: {done}/323'); print(res.unstack(0).to_string())
print('GT 채널 유지율 %.3f (%d/%d), 정상 채널 유지율 %.3f (%d/%d)'%(keep['gt_kept']/keep['gt_total'],keep['gt_kept'],keep['gt_total'],keep['non_kept']/keep['non_total'],keep['non_kept'],keep['non_total']))
