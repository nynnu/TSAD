"""v3 vs Stage1: 구간별로 상위 k(=GT 수) 안팎이 바뀐 채널을 정리. GT는 사후 비교에만 사용."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='AppleGothic'; plt.rcParams['axes.unicode_minus']=False
HERE=Path(__file__).resolve().parent; RUN=HERE.parent; V2=RUN.parent; BASE=V2.parent; DATA=BASE.parents[2]/'mv_data/SMD'
sys.path.insert(0,str(BASE)); from evaluate_vlm_three_pilot_ranking import gt_channels_for_overlap
c=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); feat=pd.read_csv(V2/'channel_extra_features.csv'); PAD=100
rows=[]; detail=[]
for w in json.load(open(RUN/'windows13.json')):
    e,iv=w['entity'],w['interval']; z=c[(c.entity==e)&(c.interval==iv)]; a,b=int(z.start.iloc[0]),int(z.end_exclusive.iloc[0])
    s1={int(x):float(y) for x,y in zip(z.channel,z.stage1_spike_score)}; ids=sorted(s1)
    gt,_=gt_channels_for_overlap(e,a,b); k=min(len(gt),len(ids))
    rec=json.load(open(RUN/'runs'/f'{e}_iv{iv}.json')); r=rec['response']; sc={int(x):v['score'] for x,v in r['channel_scores'].items()}
    o1=sorted(ids,key=lambda ch:(-s1[ch],ch)); o2=sorted(ids,key=lambda ch:(-sc[ch],-s1[ch],ch)); t1,t2=set(o1[:k]),set(o2[:k])
    hit1=len(t1&gt)/len(gt); hit2=len(t2&gt)/len(gt)
    verdict='좋아짐' if hit2>hit1 else ('나빠짐' if hit2<hit1 else '같음')
    ties=pd.Series(sc).value_counts(); tie_share=float(ties[ties>1].sum()/len(ids))
    rows.append(dict(window=f'{e} iv{iv}',stratum=w['stratum'],n=len(ids),n_gt_in_cand=len(set(ids)&gt),k=k,length=b-a,pages=len(rec['images']),
        hit_stage1=round(hit1,3),hit_v3=round(hit2,3),verdict=verdict,distinct_scores=len(set(sc.values())),tie_share=round(tie_share,2)))
    f=feat[(feat.entity==e)&(feat.interval==iv)].set_index('channel')
    changes=[('살린 GT',ch) for ch in sorted((t2-t1)&gt)]+[('놓친 GT',ch) for ch in sorted((t1-t2)&gt)]+[('새로 끼어든 정상',ch) for ch in sorted((t2-t1)-gt)]+[('걸러낸 정상',ch) for ch in sorted((t1-t2)-gt)]
    if not changes: continue
    x=np.loadtxt(DATA/'test'/f'{e}.txt',delimiter=','); lo,hi=max(0,a-PAD),min(len(x),b+PAD); t=np.arange(lo,hi)
    for kind,ch in changes:
        fn=f'{e}_iv{iv}_ch{ch}.png'; fig,ax=plt.subplots(figsize=(11,1.9)); ax.axvspan(a,b,color='orange',alpha=.15); ax.plot(t,x[lo:hi,ch],lw=.9)
        ax.set_xlim(lo,hi); ax.set_title(f'{e} ch{ch} (VLM이 본 것과 같은 방식, 초록 띠 없음)',fontsize=9,loc='left'); ax.tick_params(labelsize=7); fig.tight_layout(); fig.savefig(HERE/fn,dpi=100); plt.close(fig)
        ff=f.loc[ch]
        detail.append(dict(window=f'{e} iv{iv}',verdict=verdict,kind=kind,ch=ch,is_gt=ch in gt,s1_rank=o1.index(ch)+1,v3_rank=o2.index(ch)+1,v3_score=sc[ch],
            shape=r['channel_shapes'][str(ch)]['shape'],amp=r['channel_shapes'][str(ch)]['amplitude'],reason=r['channel_scores'][str(ch)]['reason'],
            outside=round(float(ff.test_outside),3),wiggle=None if pd.isna(ff.wiggle_ratio) else round(float(ff.wiggle_ratio),1),flat=ff.flat_label if isinstance(ff.flat_label,str) else '',img=fn))
W=pd.DataFrame(rows); D=pd.DataFrame(detail); W.to_csv(HERE/'windows.csv',index=False); D.to_csv(HERE/'changed_channels.csv',index=False)
print(W.to_string(index=False)); print(); print(D.drop(columns=['img','reason']).to_string(index=False))
