"""Stage2 v2 그림: 채널별 패널, 한 장 최대 8개. GT 미사용, 그룹 표시 없음.
배치: train 그룹(2개 이상)끼리 한 장에 묶어 8개까지 채움(8개 초과 그룹만 균등 분할), 단독 채널은 단독끼리.
열 수: 표시 구간이 길어 2열이면 틱당 1.5px 미만이 되면 1열(8줄), 아니면 2열×4줄."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='AppleGothic'; plt.rcParams['axes.unicode_minus']=False
HERE=Path(__file__).resolve().parent; BASE=HERE.parent; DATA=BASE.parents[2]/'mv_data/SMD'
PILOTS=[('machine-2-6',26),('machine-2-7',23),('machine-3-10',18)]; PAD=100
import sys, json
NOBAND='--noband' in sys.argv; _args=[a for a in sys.argv[1:] if a!='--noband']
if _args: PILOTS=[(w['entity'],int(w['interval'])) for w in json.load(open(_args[0]))]; PER=8; DPI=110; MIN_PX_PER_TICK=1.5
HALF_PANEL_PX=6.2*DPI   # 2열일 때 패널 하나 대략 폭(14인치 그림)
cand=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); prof=pd.read_csv(BASE/'channel_profiles.csv'); grp=pd.read_csv(HERE/'group_summary.csv')
OUT=HERE/'images_grid8'

def pack(units):
    """큰 덩어리부터 첫 맞춤(덩어리는 쪼개지 않음)."""
    pages=[]
    for u in sorted(units,key=len,reverse=True):
        for pg in pages:
            if len(pg)+len(u)<=PER: pg.extend(u); break
        else: pages.append(list(u))
    return pages

if NOBAND: OUT=HERE/'images_grid8_noband'
OUT.mkdir(exist_ok=True)
for e,iv in PILOTS:
    c=cand[(cand.entity==e)&(cand.interval==iv)]; a,b=int(c.start.iloc[0]),int(c.end_exclusive.iloc[0])
    g=grp[(grp.entity==e)&(grp.interval==iv)]
    groups=[];
    for m in g[g['size']>1].members:
        u=sorted(map(int,str(m).split(','))); n=-(-len(u)//PER); size=-(-len(u)//n); groups+=[u[k:k+size] for k in range(0,len(u),size)]
    singles=sorted(int(m) for m in g[g['size']==1].members)
    ns=-(-len(singles)//PER) if singles else 0; ss=-(-len(singles)//ns) if ns else 1
    pages=pack(groups)+[singles[k:k+ss] for k in range(0,len(singles),ss)]   # 단독은 단독끼리 균등 분할
    test=np.loadtxt(DATA/'test'/f'{e}.txt',delimiter=','); lo,hi=max(0,a-PAD),min(len(test),b+PAD); t=np.arange(lo,hi)
    ncol=2 if HALF_PANEL_PX/(hi-lo)>=MIN_PX_PER_TICK else 1
    p=prof[prof.entity==e].set_index('channel')
    for pi,chs in enumerate(pages,1):
        nrow=-(-len(chs)//ncol)
        fig,axs=plt.subplots(nrow,ncol,figsize=(14,(2.1 if ncol==2 else 1.5)*nrow+.5),squeeze=False)
        for ax,ch in zip(axs.flat,chs):
            if not NOBAND: ax.axhspan(p.loc[ch].fit_q05,p.loc[ch].fit_q95,color='green',alpha=.18)
            ax.axvspan(a,b,color='orange',alpha=.15)
            ax.plot(t,test[lo:hi,ch],lw=.9,color='C0'); ax.set_xlim(lo,hi); ax.set_title(f'ch{ch}',fontsize=10,loc='left'); ax.tick_params(labelsize=7)
        for ax in axs.flat[len(chs):]: ax.axis('off')
        fig.suptitle(f'{e} | Stage1 interval {iv} [{a},{b}) | {pi}/{len(pages)} | '+('주황=후보 구간' if NOBAND else '초록=train q05–q95, 주황=후보 구간'),fontsize=10)
        fig.tight_layout(); fig.savefig(OUT/f'{e}_iv{iv}_p{pi}.png',dpi=DPI); plt.close(fig)
    print(e,f'표시 {hi-lo}틱 → {ncol}열','pages',pages)
