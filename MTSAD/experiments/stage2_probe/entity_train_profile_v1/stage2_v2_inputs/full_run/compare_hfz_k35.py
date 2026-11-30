"""팀원 HFZ(K35) vs 우리 Stage1→Stage2, 같은 GT 구간 48개(K35 summary.json, machine-1-1~1-5)에서 채널 집합 F1 (K35 f1_of와 같은 정의, 구간 평균).
HFZ: GT 구간을 받아(가운데 맞춘 창) 채널 집합을 냄 = Stage2만 평가(구간은 정답 제공).
우리: GT 구간과 겹치는 우리 Stage1 구간들의 채널을 합침 (겹치는 Stage1 구간이 없으면 빈 집합 → F1 0) = Stage1→Stage2 전체.
 - 우리 Stage1 후보 전체 / v4 O 판정 / v9-under O 판정 / VLM 점수 상위 k_gt (k를 정답 개수로 주는 오라클 참고용).
사용: python compare_hfz_k35.py"""
import json, numpy as np, pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[3]; BR=EXP.parents[2]/'TSAD_structure-review-20261111/VLM4TS/experiments'
K35=BR/'results_stage2_k35_evidence_contract'; RUNS={'v4':HERE/'runs','v9-under':HERE.parent/'v9_heat/runs_under_full'}
seg={f"{s['entity']}_{s['start']}_{s['end']}":set(d-1 for d in s['dims']) for s in json.load(open(BR/'20주차실험/results_gt_channel_count/segments.json'))}
def f1(p,g):
    p=set(p)
    if not p and not g: return 1.0
    tp=len(p&g); P=tp/len(p) if p else 0; R=tp/len(g) if g else 0; return 2*P*R/(P+R) if P+R else 0.
rows=[]
for fn,tag in (('summary.json','전체 48'),('summary_holdout36.json','holdout 36')):
    for r in json.load(open(K35/fn))['rows']:
        sid=r['seg_id']; e,cs,ce=sid.rsplit('_',2); cs,ce=int(cs),int(ce); g=seg[sid]
        o=json.load(open(EXP/f'stage1_final/output/{e}.json')); cand=set(); o4=set(); o9=set(); sc9={}
        for i,iv in enumerate(o['intervals'],1):
            if iv['start']<=ce and cs<iv['end']:
                cand|={c['channel'] for c in iv['channels']}
                for k,R in RUNS.items():
                    p=R/f'{e}_iv{i}.json'
                    if not p.exists(): continue
                    s=json.load(open(p))['response']['channel_scores']
                    for c,x in s.items():
                        if x['is_anomaly']: (o4 if k=='v4' else o9).add(int(c))
                        if k=='v9-under': sc9[int(c)]=max(sc9.get(int(c),-1),x['score'])
        topk=sorted(sc9,key=lambda c:-sc9[c])[:len(g)]
        rows.append(dict(set=tag,seg=sid,k=len(g),overlap=bool(cand),HFZ=r['f1_HFZ'],K35_stage1=r['stage1_oracle_f1'],
                         우리_Stage1후보=f1(cand,g),우리_v4_O=f1(o4,g),우리_v9_O=f1(o9,g),우리_v9_점수상위k=f1(topk,g)))
d=pd.DataFrame(rows); d.to_csv(HERE/'compare_hfz_k35.csv',index=False)
cols=['K35_stage1','HFZ','우리_Stage1후보','우리_v4_O','우리_v9_O','우리_v9_점수상위k']
for tag,x in d.groupby('set',sort=False):
    print(f'== {tag} (구간 {len(x)}, 우리 Stage1 구간이 겹친 GT 구간 {int(x.overlap.sum())})'); print(x[cols].mean().round(3).to_string())
    y=x[x.overlap]; print(f'  -- 우리 Stage1이 잡은 구간만 ({len(y)}):'); print(y[cols].mean().round(3).to_string())
