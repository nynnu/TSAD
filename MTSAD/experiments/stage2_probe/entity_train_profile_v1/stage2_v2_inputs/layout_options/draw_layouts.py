"""그룹 요약 기반 그림 배치 시안 3종 (machine-3-10 iv18). GT 미표시."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent; V2=HERE.parent; BASE=V2.parent; DATA=BASE.parents[2]/'mv_data/SMD'
E,IV,PAD=('machine-3-10',18,100)
c=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); c=c[(c.entity==E)&(c.interval==IV)]
a,b=int(c.start.iloc[0]),int(c.end_exclusive.iloc[0]); prof=pd.read_csv(BASE/'channel_profiles.csv'); prof=prof[prof.entity==E].set_index('channel')
g=pd.read_csv(V2/'group_summary.csv'); g=g[(g.entity==E)&(g.interval==IV)]
test=np.loadtxt(DATA/'test'/f'{E}.txt',delimiter=','); lo,hi=max(0,a-PAD),min(len(test),b+PAD); t=np.arange(lo,hi)
groups=[list(map(int,str(m).split(','))) for m in g[g['size']>1].members]; singles=[int(m) for m in g[g['size']==1].members]
titles={tuple(map(int,str(r.members).split(','))):r.summary for r in g.itertuples()}
COL=plt.cm.tab10.colors; plt.rcParams['font.family']='AppleGothic'; plt.rcParams['axes.unicode_minus']=False

def base(ax,title):
    ax.axvspan(a,b,color='orange',alpha=.15); ax.set_title(title,fontsize=9,loc='left'); ax.tick_params(labelsize=7); ax.set_xlim(lo,hi)
def one(ax,ch,title=None):
    p=prof.loc[ch]; ax.axhspan(p.fit_q05,p.fit_q95,color='green',alpha=.18); ax.plot(t,test[lo:hi,ch],lw=.9,color='C0'); base(ax,title or f'ch{ch}')

# 시안 A: 그룹=한 패널에 겹쳐 그리기(최대 5개씩), 단독은 채널별, 2열
panels=[]
for mem in groups:
    for k in range(0,len(mem),5): panels.append(('grp',mem[k:k+5],mem))
panels+=[('one',[ch],None) for ch in singles]
n=len(panels); rows=(n+1)//2; fig,axs=plt.subplots(rows,2,figsize=(14,2.1*rows),squeeze=False)
for ax,(kind,chs,mem) in zip(axs.flat,panels):
    if kind=='one': one(ax,chs[0],f'단독 ch{chs[0]}')
    else:
        for i,ch in enumerate(chs): ax.plot(t,test[lo:hi,ch],lw=.9,color=COL[i],label=f'ch{ch}')
        base(ax,f'그룹 {{{",".join(map(str,mem))}}}'+(' (일부)' if len(chs)<len(mem) else '')); ax.legend(fontsize=7,ncol=5,loc='upper left')
for ax in axs.flat[n:]: ax.axis('off')
fig.suptitle(f'{E} | Stage1 interval {IV} [{a},{b}) | 그룹은 겹쳐 그림, 단독은 초록=train q05–q95 | 주황=후보',fontsize=10); fig.tight_layout(); fig.savefig(HERE/'A_group_overlay_2col.png',dpi=110); plt.close(fig)

# 시안 B: 채널별 패널, 그룹 순서 2열, 그룹별 테두리 색
order=[(ch,gi) for gi,mem in enumerate(groups) for ch in mem]+[(ch,-1) for ch in singles]
rows=(len(order)+1)//2; fig,axs=plt.subplots(rows,2,figsize=(14,1.5*rows),squeeze=False)
for ax,(ch,gi) in zip(axs.flat,order):
    one(ax,ch,f'ch{ch}  ['+(f'그룹{gi+1}' if gi>=0 else '단독')+']')
    if gi>=0:
        for s in ax.spines.values(): s.set_edgecolor(COL[gi]); s.set_linewidth(2.2)
for ax in axs.flat[len(order):]: ax.axis('off')
fig.suptitle(f'{E} | 채널별 패널, 같은 그룹=같은 테두리 색 | 초록=train q05–q95, 주황=후보',fontsize=10); fig.tight_layout(); fig.savefig(HERE/'B_per_channel_2col.png',dpi=110); plt.close(fig)

# 시안 C: 그룹마다 이미지 따로(채널별 패널 최대 5개), 단독 묶음 이미지
sets=[(f'그룹{gi+1}',mem[k:k+5]) for gi,mem in enumerate(groups) for k in range(0,len(mem),5)]+[('단독',singles[k:k+5]) for k in range(0,len(singles),5)]
for i,(name,chs) in enumerate(sets,1):
    fig,axs=plt.subplots(len(chs),1,figsize=(10,1.6*len(chs)+.6),squeeze=False,sharex=True)
    for ax,ch in zip(axs[:,0],chs): one(ax,ch)
    fig.suptitle(f'{E} | {name} {chs}',fontsize=10); fig.tight_layout(); fig.savefig(HERE/f'C_{i:02d}_{name}.png',dpi=110); plt.close(fig)
print('panels A',n,'B',len(order),'C images',len(sets))
