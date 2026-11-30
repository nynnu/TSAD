"""전체 평가 대상: TP 틱(구간 ∩ test_label>0 ∩ 채널 정답 있음)이 하나라도 있는 Stage1 구간. eval_channel 고정 모드와 같은 기준."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; EXP=HERE.parents[3]; DATA=EXP.parent/'mv_data/SMD'; OUT=EXP/'stage1_final/output'; wins=[]
for f in sorted(OUT.glob('machine-*.json')):
    r=json.loads(f.read_text()); e,T=r['machine'],r['length']
    lab=DATA/'interpretation_label'/f'{e}.txt'
    if not lab.exists(): continue
    y=np.loadtxt(DATA/'test_label'/f'{e}.txt',delimiter=',').astype(int)[:T]; has=np.zeros(T,bool)
    for line in open(lab):
        a,b=map(int,line.split(':')[0].split('-')); has[a:min(b,T-1)+1]=True
    for i,iv in enumerate(r['intervals'],1):
        if ((y[iv['start']:iv['end']]>0)&has[iv['start']:iv['end']]).any(): wins.append(dict(entity=e,interval=i,n=len(iv['channels']),length=iv['end']-iv['start']))
json.dump(wins,open(HERE/'windows.json','w'),indent=0)
import pandas as pd; d=pd.DataFrame(wins); print(len(d),'windows',d.entity.nunique(),'machines'); print(d[['n','length']].describe().round(0).to_string())
