"""Stage2 상한: 모든 Stage1 구간에서 Stage2가 '후보 ∩ GT'를 정확히 고른다고 가정한 SMD 채널 점수(eval_channel 고정 모드와 같은 계산).
비교: Stage1, 후보 전체를 앞으로(=아무것도 안 거름). GT를 '완벽한 Stage2' 자리에 넣는 사고실험이라 결과는 상한."""
import sys, json, types
from pathlib import Path
import numpy as np, pandas as pd
for m in ['TSB_AD','TSB_AD.evaluation','TSB_AD.evaluation.basic_metrics','TSB_AD.evaluation.metrics']: sys.modules[m]=types.ModuleType(m)
sys.modules['TSB_AD.evaluation.basic_metrics'].basic_metricor=None; sys.modules['TSB_AD.evaluation.metrics'].get_metrics=None
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[2]; sys.path.insert(0,str(EXP/'sota_comparison/eval'))
from eval_channel import gt_channel_map, score_machine
DATA=EXP.parent/'mv_data/SMD'; OUT=EXP/'stage1_final/output'; SC=EXP/'stage1_final/scores'; rows=[]
for f in sorted(OUT.glob('machine-*.json')):
    r=json.loads(f.read_text()); e,T=r['machine'],r['length']
    if not (DATA/'interpretation_label'/f'{e}.txt').exists(): continue
    y=np.loadtxt(DATA/'test_label'/f'{e}.txt',delimiter=',').astype(int)[:T]; S=np.load(SC/f'{e}.npz')['channel_score'][:,:T].astype(float)
    gts=gt_channel_map(DATA,e,T); pred=np.zeros(T,bool); perfect=np.zeros_like(S,bool)
    for iv in r['intervals']:
        a,b=iv['start'],iv['end']; pred[a:b]=True; cand={int(c['channel']) for c in iv['channels']}
        for t in range(a,min(b,T)):
            if gts[t]: perfect[list(cand&gts[t]),t]=True     # 틱마다 그 틱의 GT ∩ 후보
    tp=pred&(y>0)
    row={'machine':e}
    for name,boost in (('stage1',np.zeros_like(S,bool)),('perfect_stage2',perfect)):
        o=score_machine(S,tp,gts,boost); row.update({f'{name} {k}':o[k] for k in ['HitRate@100%','HitRate@150%','IPS@100%','TP ticks']})
    rows.append(row)
d=pd.DataFrame(rows).set_index('machine'); d.to_csv(HERE/'stage2_upper_bound.csv')
w=d['stage1 TP ticks']; cols=[c for c in d.columns if 'TP ticks' not in c]
print(pd.DataFrame({'machine 평균':d[cols].mean(),'TP 틱 가중':pd.Series({c:np.average(d[c].dropna(),weights=w[d[c].notna()]) for c in cols})}).round(3).to_string())
