"""VLM이 보는 범위를 사건 단위로 넓히기 (GT 미사용): Stage1 구간에서 시작해, 평활한 Stage1 tick_score가 τ 이상인 동안 앞뒤로 늘림(최대 MAXL틱).
평가 구간·후보 채널은 그대로, 그림의 주황 범위와 양옆만 바뀜. 비교: GT 후보 채널에서 (1) 양옆 오염(양옆 PAD틱 중 같은 채널 GT 비율 ≥ 0.3), (2) 이 채널 GT 사건이 주황 안에 들어온 비율, (3) 주황 범위 길이, (4) 주황 안 정상 틱 비율.
사용: python expand_view.py"""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.ndimage import uniform_filter1d
EXP=Path.cwd().parents[3]; DATA=EXP.parent/'mv_data/SMD'; PAD=60; MAXL=1000
d=pd.read_csv('dropped_gt_shape_check.csv'); d=d[d.isgt]
def load(e):
    o=json.load(open(EXP/f'stage1_final/output/{e}.json')); T=o['length']; ts=np.load(EXP/f'stage1_final/scores/{e}.npz')['tick_score'][:T].astype(float)
    y=np.loadtxt(DATA/'test_label'/f'{e}.txt',delimiter=',')[:T]>0; m={}
    for l in open(DATA/'interpretation_label'/f'{e}.txt'):
        sp,cs=l.split(':'); a0,b0=map(int,sp.split('-'))
        for c in cs.split(','): m.setdefault(int(c)-1,np.zeros(T,bool))[a0:min(b0+1,T)]=True
    return o,T,ts,y,m
C={e:load(e) for e in d.e.unique()}
def view(ts,s,t,tau,sm):
    if tau is None: return s,t
    z=uniform_filter1d(np.nan_to_num(ts),sm) if sm>1 else np.nan_to_num(ts); a,b=s,t
    while a>0 and z[a-1]>=tau and t-a<MAXL: a-=1
    while b<len(z) and z[b]>=tau and b-s<MAXL: b+=1
    return a,b
def ev_of(g,s,t):   # 이 채널 GT 중 [s,t)와 겹치는 연속 구간
    idx=np.flatnonzero(g[s:t]); 
    if not len(idx): return None
    a=s+idx[0]; b=s+idx[-1]+1
    while a>0 and g[a-1]: a-=1
    while b<len(g) and g[b]: b+=1
    return a,b
rows=[]
for tau,sm in [(None,1),(0.8,1),(0.6,1),(0.5,1),(0.6,15),(0.5,15),(0.4,15)]:
    R=[]
    for r in d.itertuples():
        o,T,ts,y,m=C[r.e]; s,t=o['intervals'][r.iv-1]['start'],o['intervals'][r.iv-1]['end']; a,b=view(ts,s,t,tau,sm); g=m[r.c]
        pad=max(b-a,PAD); side=np.r_[g[max(0,a-pad):a],g[b:b+pad]]; ev=ev_of(g,s,t)
        cov=(min(b,ev[1])-max(a,ev[0]))/(ev[1]-ev[0]) if ev else np.nan
        R.append(dict(keep=r.keep,L=b-a,contam=side.mean()>=0.3 if len(side) else False,cov=cov,normal=1-y[a:b].mean()))
    R=pd.DataFrame(R); dr=R[~R.keep]
    rows.append({'범위':'원래 Stage1' if tau is None else f'τ={tau}'+(f', 평활{sm}' if sm>1 else ''),'길이 중앙':int(R.L.median()),'길이 p90':int(R.L.quantile(.9)),
                 '양옆 오염 (GT 전체)':round(R.contam.mean(),2),'양옆 오염 (버린 GT)':round(dr.contam.mean(),2),'GT 사건이 주황 안 (중앙)':round(R['cov'].median(),2),'주황 안 정상틱':round(R.normal.mean(),2)})
t=pd.DataFrame(rows); print(t.to_string(index=False)); t.to_csv('expand_view.csv',index=False)
