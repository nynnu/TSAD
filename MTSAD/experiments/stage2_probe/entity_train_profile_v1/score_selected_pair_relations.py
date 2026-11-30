"""Pairwise train-vs-test relation breakdown for three pilot windows; no GT."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/'mv_data/SMD'
PAIRS=pd.read_csv(HERE/'train_channel_pair_relations.csv')
PILOTS=[('machine-2-6',26),('machine-2-7',23),('machine-3-10',18)]
DAY=1440
RADIUS=15

def phase_profile(cycles):
    out=np.empty((DAY,cycles.shape[2])); offsets=np.arange(-RADIUS,RADIUS+1)
    for phase in range(DAY):
        ids=(phase+offsets)%DAY
        out[phase]=np.median(cycles[:,ids,:].reshape(-1,cycles.shape[2]),axis=0)
    return out

def orient(zdays,i,j,lag):
    if lag>=0:
        x=zdays[:,:-lag or None,i].reshape(-1) if lag else zdays[:,:,i].reshape(-1)
        y=zdays[:,lag:,j].reshape(-1) if lag else zdays[:,:,j].reshape(-1)
        lead,follow,delay=i,j,lag
    else:
        delay=-lag; x=zdays[:,:-delay,j].reshape(-1); y=zdays[:,delay:,i].reshape(-1)
        lead,follow=j,i
    xm,ym=x.mean(),y.mean(); den=np.sum((x-xm)**2)
    slope=np.sum((x-xm)*(y-ym))/den if den>1e-10 else 0.
    return lead,follow,delay,float(slope),float(ym-slope*xm)

rows=[]
for entity,interval in PILOTS:
    train=np.loadtxt(DATA/'train'/f'{entity}.txt',delimiter=',')
    test=np.loadtxt(DATA/'test'/f'{entity}.txt',delimiter=',')
    cycles=train[:len(train)//DAY*DAY].reshape(-1,DAY,train.shape[1])
    nd=len(cycles); nf=max(3,min(nd-2,int(np.floor(nd*.70))))
    fit,cal=cycles[:nf],cycles[nf:]; profile=phase_profile(fit)
    fit_res=np.stack([fit[d]-phase_profile(np.delete(fit,d,axis=0)) for d in range(nf)])
    cal_res=cal-profile[None,:,:]
    df=np.diff(fit_res,axis=1); dc=np.diff(cal_res,axis=1)
    flat=df.reshape(-1,df.shape[-1]); med=np.median(flat,axis=0)
    scale=1.4826*np.median(np.abs(flat-med),axis=0)
    fallback=np.quantile(np.abs(flat-med),.95,axis=0)
    scale=np.where(scale>1e-8,scale,np.where(fallback>1e-8,fallback,1.0))
    zfit=(df-med)/scale; zcal=(dc-med)/scale
    n=len(train); phases=(n+np.arange(len(test)))%DAY
    dtest=np.diff(test-profile[phases],axis=0); ztest=(dtest-med)/scale
    iv=json.loads((ROOT/'experiments/stage1_final/output'/f'{entity}.json').read_text())['intervals'][interval-1]
    a,b=int(iv['start']),int(iv['end']); selected={int(q['channel']) for q in iv['channels']}
    edges=PAIRS[(PAIRS.entity==entity)&(PAIRS.phase_removed_fit_stable==True)]
    for r in edges.itertuples(index=False):
        i,j=int(r.channel_i),int(r.channel_j); hm=r.phase_removed_holdout_relation_match_fraction
        if i not in selected or j not in selected or pd.isna(hm) or hm<.60: continue
        lag=int(r.phase_removed_lag_i_leads_j_ticks); sign=int(r.phase_removed_sign_i_to_j)
        lead,follow,delay,slope,intercept=orient(zfit,i,j,lag)
        if delay:
            xc=zcal[:,:-delay,lead]; yc=zcal[:,delay:,follow]
        else: xc=zcal[:,:,lead]; yc=zcal[:,:,follow]
        calres=np.abs(yc-(slope*xc+intercept)).reshape(-1)
        q99=max(float(np.quantile(calres,.99)),1e-6)
        lo=max(0,a-1); hi=min(len(ztest),b-1)
        if delay:
            st=max(0,lo-delay); en=min(len(ztest)-delay,hi-delay)
            xt=ztest[st:en,lead]; yt=ztest[st+delay:en+delay,follow]
        else: xt=ztest[lo:hi,lead]; yt=ztest[lo:hi,follow]
        er=np.abs(yt-(slope*xt+intercept))
        rows.append(dict(entity=entity,interval=interval,channel_i=i,channel_j=j,
            train_relation='same direction' if sign>0 else 'opposite direction',
            train_lag_i_leads_j=lag,train_abs_rho=r.phase_removed_fit_median_abs_rho,
            train_supported_days=r.phase_removed_fit_supported_days,train_holdout_match_fraction=hm,
            calibration_residual_q99=q99,
            candidate_max_residual_over_q99=float(er.max()/q99) if len(er) else np.nan,
            candidate_fraction_residual_over_q99=float(np.mean(er>q99)) if len(er) else np.nan,
            candidate_ticks=len(er)))
out=pd.DataFrame(rows).sort_values(['entity','interval','candidate_max_residual_over_q99'],ascending=[True,True,False])
out.to_csv(HERE/'pilot_pairwise_relation_evidence.csv',index=False)
print('pair rows',len(out)); print(out.groupby(['entity','interval']).size().to_string())
for (e,k),g in out.groupby(['entity','interval']):
    print('\n',e,k); print(g.head(8).to_string(index=False))
