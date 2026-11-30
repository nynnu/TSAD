"""확장 시험 구간 10개 선택. GT는 '후보 중 GT 비율' 층 나누기에만 사용(VLM 입력에는 없음). 파일럿 3구간 제외, machine 중복 없음, seed 고정."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; BASE=HERE.parents[1]; sys.path.insert(0,str(BASE))
from evaluate_vlm_three_pilot_ranking import gt_channels_for_overlap
PILOTS={('machine-2-6',26),('machine-2-7',23),('machine-3-10',18)}
c=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); rows=[]
for (e,iv),z in c.groupby(['entity','interval']):
    if (e,iv) in PILOTS: continue
    gt,_=gt_channels_for_overlap(e,int(z.start.iloc[0]),int(z.end_exclusive.iloc[0]))
    if not gt: continue
    ids=set(z.channel.astype(int)); rows.append(dict(entity=e,interval=int(iv),n=len(ids),ratio=len(ids&gt)/len(ids),length=int(z.end_exclusive.iloc[0]-z.start.iloc[0])))
d=pd.DataFrame(rows); rng=np.random.default_rng(0); used=set(); pick=[]
for name,lo,hi,k in (('low',0,.3,3),('mid',.3,.6,4),('high',.6,1.01,3)):
    pool=d[(d.ratio>=lo)&(d.ratio<hi)].sample(frac=1,random_state=int(rng.integers(1e6)))
    for r in pool.itertuples():
        if len([p for p in pick if p['stratum']==name])==k: break
        if r.entity in used: continue
        used.add(r.entity); pick.append(dict(stratum=name,entity=r.entity,interval=r.interval,n=r.n,length=r.length))
json.dump(pick,open(HERE/'windows.json','w'),indent=1); print(pd.DataFrame(pick).to_string(index=False))
