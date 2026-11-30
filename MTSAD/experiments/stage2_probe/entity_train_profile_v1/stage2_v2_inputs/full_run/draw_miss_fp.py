"""VLM이 버린 GT 채널 / 이상으로 잘못 남긴 정상 채널 예시 그림 (우리 Stage1→v4 28대 결과). 입력: dropped_gt_shape_check.csv, runs/.
주황 = Stage1 구간, 빨강 막대 = 이 채널 GT 시점, 회색 막대 = 같은 구간의 다른 채널 GT 시점(정상 채널 그림에서). 사용: python draw_miss_fp.py"""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams['font.family']='AppleGothic'; plt.rcParams['axes.unicode_minus']=False
EXP=Path.cwd().parents[3]; DATA=EXP.parent/'mv_data/SMD'; d=pd.read_csv('dropped_gt_shape_check.csv')
def gtmask(e,T):
    m={}; 
    for l in open(DATA/'interpretation_label'/f'{e}.txt'):
        sp,cs=l.split(':'); a0,b0=map(int,sp.split('-'))
        for c in cs.split(','): m.setdefault(int(c)-1,np.zeros(T,bool))[a0:b0+1]=True
    return m
def draw(rows,title,out):
    fig,ax=plt.subplots(4,2,figsize=(14,12))
    for a,r in zip(ax.ravel(),rows):
        te=np.loadtxt(DATA/'test'/f'{r.e}.txt',delimiter=','); T=len(te); o=json.load(open(EXP/f'stage1_final/output/{r.e}.json'))['intervals'][r.iv-1]; s,t=o['start'],o['end']
        pad=max(t-s,60); lo,hi=max(0,s-pad),min(T,t+pad); v=te[lo:hi,r.c]; gm=gtmask(r.e,T); x=range(lo,hi)
        a.plot(x,v,lw=1,color='#1f3b73'); a.axvspan(s,t,color='orange',alpha=.25)
        rg=np.ptp(v)+1e-9; y0=v.min()-0.07*rg; y1=v.min()-0.01*rg
        other=np.zeros(T,bool)
        for c,mm in gm.items():
            if c!=r.c: other|=mm
        a.fill_between(x,y0,y1,where=other[lo:hi],color='gray',alpha=.5,step='mid')
        if r.c in gm: a.fill_between(x,y0,y1,where=gm[r.c][lo:hi],color='red',alpha=.8,step='mid')
        sc=json.load(open(f'runs/{r.e}_iv{r.iv}.json'))['response']['channel_scores'][str(r.c)]
        a.set_title(f'{r.e} 구간{r.iv} ch{r.c} | VLM: "{r.shape}" {sc["score"]}점 ({"이상" if sc["is_anomaly"] else "정상"})\nStage1: {r.source}, 후보 {r.ncand}개 중 {r.s1rank}위 | 급변 {r.step:.1f}배, 이탈률 {r.out:.2f}\n이유: {sc["reason"][:60]}',fontsize=8)
        a.tick_params(labelsize=7)
    fig.suptitle(title,fontsize=11); fig.tight_layout(); fig.savefig(out,dpi=110); plt.close(fig)
def sample(x,n,seed,used=()):
    x=x[~x.set_index(['e','iv','c']).index.isin(used)]; x=x.sample(frac=1,random_state=seed).drop_duplicates('e'); return list(x.head(n).itertuples())
prev=[('machine-2-4',25,10),('machine-2-4',28,32),('machine-1-1',9,12),('machine-3-8',23,29),('machine-2-5',26,22),('machine-3-3',27,35),('machine-1-7',16,18),('machine-1-6',14,10)]
draw(sample(d[d.isgt&~d.keep],8,7,prev),'VLM이 버린 GT 채널 예시 8개 (새 표본) — 주황=Stage1 구간, 빨강=이 채널 GT, 회색=다른 채널 GT','dropped_gt_examples2.png')
fp=d[~d.isgt&d.keep]
draw(sample(fp[fp.s1rank>3],4,3)+sample(fp[fp.s1rank<=3],4,4),'VLM이 이상으로 잘못 남긴 정상 채널 예시 8개 (위 4개: Stage1 순위 4위 이하, 아래 4개: Stage1 1~3위) — 빨강 없음=이 채널은 GT 아님, 회색=다른 채널 GT','false_pos_examples.png')
print('ok')
