"""Apply train-only stable channel relations to Stage1 SMD test windows.

Outputs two complementary contexts: pairwise relation residuals (possible
relation break) and group common-mode projection/off-axis residual (coherent
group movement vs relation departure). No labels are read.
"""
from __future__ import annotations
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
MTSAD=HERE.parents[2]
DATA=MTSAD/'mv_data'/'SMD'
STAGE1=MTSAD/'experiments'/'stage1_final'/'output'
PAIR_CSV=HERE/'train_channel_pair_relations.csv'
DAY=1440; RADIUS=15; MAX_PEERS=3
GROUP_MIN_RHO=.80; GROUP_MIN_HOLDOUT_MATCH=.80; MIN_GROUP_SIZE=3


def phase_profile(cycles):
    p=cycles.shape[1]; c=cycles.shape[2]
    out=np.empty((p,c)); offsets=np.arange(-RADIUS,RADIUS+1)
    for phase in range(p):
        idx=(phase+offsets)%p
        out[phase]=np.median(cycles[:,idx,:].reshape(-1,c),axis=0)
    return out


def robust_location_scale(x):
    med=np.median(x,axis=0)
    scale=1.4826*np.median(np.abs(x-med),axis=0)
    fallback=np.quantile(np.abs(x-med),.95,axis=0)
    scale=np.where(scale>1e-8,scale,np.where(fallback>1e-8,fallback,1.0))
    return med,scale


def make_groups(entity,pair_rows,channels):
    adj={i:set() for i in range(channels)}
    for r in pair_rows:
        if r['entity']!=entity or r['phase_removed_fit_stable']!='True':continue
        if r['phase_removed_holdout_relation_match_fraction'] in ('','None'):continue
        if float(r['phase_removed_holdout_relation_match_fraction'])<GROUP_MIN_HOLDOUT_MATCH:continue
        if int(r['phase_removed_lag_i_leads_j_ticks'])!=0 or int(r['phase_removed_sign_i_to_j'])!=1:continue
        if float(r['phase_removed_fit_median_abs_rho'])<GROUP_MIN_RHO:continue
        i=int(r['channel_i']);j=int(r['channel_j']);adj[i].add(j);adj[j].add(i)
    groups=[];seen=set()
    for i in range(channels):
        if i in seen or not adj[i]:continue
        todo=[i];seen.add(i);g=[]
        while todo:
            u=todo.pop();g.append(u)
            for v in adj[u]:
                if v not in seen:seen.add(v);todo.append(v)
        if len(g)>=MIN_GROUP_SIZE:groups.append(sorted(g))
    return groups


def oriented_pair(i,j,lag,sign,zdays):
    """Fit leader->follower linear relation on standardized daily changes."""
    if lag>=0:
        x=zdays[:,:-lag or None,i].reshape(-1) if lag else zdays[:,:,i].reshape(-1)
        y=zdays[:,lag:,j].reshape(-1) if lag else zdays[:,:,j].reshape(-1)
        leader=i;follower=j;delay=lag
    else:
        delay=-lag;x=zdays[:,:-delay,j].reshape(-1);y=zdays[:,delay:,i].reshape(-1)
        leader=j;follower=i
    xm=float(np.mean(x));ym=float(np.mean(y));den=float(np.sum((x-xm)**2))
    slope=float(np.sum((x-xm)*(y-ym))/den) if den>1e-10 else 0.0
    intercept=ym-slope*xm
    return dict(leader=leader,follower=follower,delay=delay,sign=sign,slope=slope,intercept=intercept)


def pair_xy(zdays,model):
    lag=model['delay'];lead=model['leader'];follow=model['follower']
    if lag:
        x=zdays[:,:-lag,lead];y=zdays[:,lag:,follow]
    else:x=zdays[:,:,lead];y=zdays[:,:,follow]
    return x,y


def pair_residuals(zdays,model):
    x,y=pair_xy(zdays,model)
    return y-(model['slope']*x+model['intercept'])


def phase_residual_differences(x,profile,offset=0):
    t=np.arange(len(x)); phases=(offset+t)%DAY
    return np.diff(x-profile[phases],axis=0)


def fit_group_models(zfit,zcal,groups):
    out=[]
    for group in groups:
        ix=np.asarray(group,dtype=int);xf=zfit[:,:,ix].reshape(-1,len(ix))
        center=xf.mean(0);xc=xf-center
        cov=xc.T@xc/max(len(xc)-1,1)
        vals,vecs=np.linalg.eigh(cov);loading=vecs[:,-1]
        cal=zcal[:,:,ix].reshape(-1,len(ix))-center
        cal_proj=cal@loading
        cal_orth=np.linalg.norm(cal-cal_proj[:,None]*loading[None,:],axis=1)
        q90_member=np.quantile(np.abs(cal),.90,axis=0)
        effective_channels=float(1.0/max(np.sum(loading**4),1e-12))
        out.append(dict(group=group,ix=ix,center=center,loading=loading,
                        q95_amp=max(float(np.quantile(np.abs(cal_proj),.95)),1e-8),
                        q99_amp=max(float(np.quantile(np.abs(cal_proj),.99)),1e-8),
                        q95_orth=max(float(np.quantile(cal_orth,.95)),1e-8),
                        q99_orth=max(float(np.quantile(cal_orth,.99)),1e-8),
                        q90_member=q90_member,effective_channels=effective_channels,
                        explained=float(vals[-1]/max(vals.sum(),1e-12))))
    return out


def main():
    pair_rows=list(csv.DictReader(PAIR_CSV.open(encoding='utf-8')))
    all_rows=[];entity_summary=[];groups_out={}
    for train_path in sorted((DATA/'train').glob('*.txt')):
        entity=train_path.stem
        train=np.loadtxt(train_path,delimiter=',',dtype=float)
        test=np.loadtxt(DATA/'test'/f'{entity}.txt',delimiter=',',dtype=float)
        n,c=train.shape;n_days=n//DAY;cycles=train[:n_days*DAY].reshape(n_days,DAY,c)
        n_fit=max(3,min(n_days-2,int(np.floor(n_days*.70))))
        fit_cycles=cycles[:n_fit];cal_cycles=cycles[n_fit:]
        profile=phase_profile(fit_cycles)
        # Leave-one-day-out phase removal for fitting and fit-only profile for calibration.
        fit_res=[]
        for d in range(n_fit):
            ref=phase_profile(np.delete(fit_cycles,d,axis=0))
            fit_res.append(fit_cycles[d]-ref)
        fit_res=np.stack(fit_res)
        cal_res=cal_cycles-profile[None,:,:]
        dfit=np.diff(fit_res,axis=1);dcal=np.diff(cal_res,axis=1)
        med,scale=robust_location_scale(dfit.reshape(-1,c))
        zfit=(dfit-med)/scale;zcal=(dcal-med)/scale
        model_edges=[];per_ch=defaultdict(list)
        for r in pair_rows:
            if r['entity']!=entity or r['phase_removed_fit_stable']!='True':continue
            hm=r['phase_removed_holdout_relation_match_fraction']
            if hm in ('','None') or float(hm)<.60:continue
            i=int(r['channel_i']);j=int(r['channel_j']);lag=int(r['phase_removed_lag_i_leads_j_ticks']);sign=int(r['phase_removed_sign_i_to_j'])
            m=oriented_pair(i,j,lag,sign,zfit)
            residual=pair_residuals(zcal,m).reshape(-1)
            q99=max(float(np.quantile(np.abs(residual),.99)),1e-6)
            m.update(dict(i=i,j=j,fit_rho=float(r['phase_removed_fit_median_abs_rho']),
                          hold_match=float(hm),q95=max(float(np.quantile(np.abs(residual),.95)),1e-6),q99=q99))
            model_edges.append(m);per_ch[i].append(m);per_ch[j].append(m)
        for ch in per_ch:
            per_ch[ch].sort(key=lambda m:(-m['fit_rho'],-m['hold_match']))
            per_ch[ch]=per_ch[ch][:MAX_PEERS]
        groups=make_groups(entity,pair_rows,c);groups_out[entity]=groups
        group_models=fit_group_models(zfit,zcal,groups)
        # Test phases are assumed to continue immediately after train. Index phase
        # is relative to the first train row because wall-clock timestamps are absent.
        dtest=phase_residual_differences(test,profile,offset=n)
        ztest=(dtest-med)/scale
        ivs=json.loads((STAGE1/f'{entity}.json').read_text(encoding='utf-8'))['intervals']
        ent_rows=[]
        for iv_id,iv in enumerate(ivs,1):
            a=max(0,int(iv['start']));b=min(len(test),int(iv['end']))
            if b<=a:continue
            # Include the step entering the interval; no exit step.
            lo=max(0,a-1);hi=min(len(dtest),b-1)
            gctx={}
            for gm in group_models:
                ix=gm['ix'];group=gm['group']
                z=ztest[lo:hi][:,ix]-gm['center']
                proj=z@gm['loading'];orth=np.linalg.norm(z-proj[:,None]*gm['loading'][None,:],axis=1)
                amp_ratio=float(np.max(np.abs(proj))/gm['q99_amp']) if len(proj) else 0.0
                orth_ratio=float(np.max(orth)/gm['q99_orth']) if len(orth) else 0.0
                expected=proj[:,None]*gm['loading'][None,:]
                support=(np.abs(z)>=gm['q90_member'][None,:])&(np.sign(z)==np.sign(expected))
                support_count=support.sum(axis=1) if len(support) else np.zeros(0,dtype=int)
                max_support=int(np.max(support_count)) if len(support_count) else 0
                support2=float(np.mean(support_count>=2)) if len(support_count) else 0.0
                support3=float(np.mean(support_count>=3)) if len(support_count) else 0.0
                for k,ch in enumerate(group):
                    cur=gctx.get(ch)
                    if cur is None or amp_ratio>cur['group_shared_amp_q99_ratio']:
                        gctx[ch]=dict(group_channels=','.join(map(str,group)),group_size=len(group),
                                      group_shared_amp_q99_ratio=amp_ratio,
                                      group_shared_amp_fraction_gt_q95=float(np.mean(np.abs(proj)>gm['q95_amp'])) if len(proj) else 0.0,
                                      group_off_axis_q99_ratio=orth_ratio,
                                      group_pc1_variance_fraction=gm['explained'],
                                      group_pc1_effective_channels=gm['effective_channels'],
                                      group_max_simultaneous_support=max_support,
                                      group_fraction_support_ge2=support2,
                                      group_fraction_support_ge3=support3,
                                      group_channel_loading=float(gm['loading'][k]))
            for ci in iv['channels']:
                ch=int(ci['channel']);edge_evidence=[]
                for m in per_ch.get(ch,[]):
                    delay=m['delay'];target_start=lo;target_end=hi
                    source_start=max(0,target_start-delay);source_end=min(len(dtest)-delay,target_end-delay)
                    if source_end<=source_start:continue
                    if m['leader']==m['i']:
                        xx=ztest[source_start:source_end,m['leader']];yy=ztest[source_start+delay:source_end+delay,m['follower']]
                    else:
                        xx=ztest[source_start:source_end,m['leader']];yy=ztest[source_start+delay:source_end+delay,m['follower']]
                    er=np.abs(yy-(m['slope']*xx+m['intercept']))
                    edge_evidence.append((float(np.max(er)/m['q99']) if len(er) else 0.0,
                                          float(np.mean(er>m['q99'])) if len(er) else 0.0,m))
                edge_evidence.sort(key=lambda x:-x[0])
                best=edge_evidence[0] if edge_evidence else None
                row=dict(entity=entity,interval=iv_id,start=a,end_exclusive=b,length=b-a,
                         channel=ch,stage1_spike_score=ci.get('spike_score'),
                         stable_relation_peers=len(per_ch.get(ch,[])),
                         relation_break_max_q99_ratio=best[0] if best else '',
                         relation_break_fraction_gt_q99=best[1] if best else '',
                         strongest_peer=(best[2]['follower'] if best and best[2]['leader']==ch else best[2]['leader'] if best else ''),
                         relation_expected_sign=best[2]['sign'] if best else '',
                         relation_lead_lag_ticks=(best[2]['delay'] if best and best[2]['leader']==ch else -best[2]['delay'] if best else ''),
                         relation_fit_abs_rho=best[2]['fit_rho'] if best else '',
                         relation_holdout_match_fraction=best[2]['hold_match'] if best else '')
                row.update(gctx.get(ch,dict(group_channels='',group_size=0,group_shared_amp_q99_ratio='',
                                             group_shared_amp_fraction_gt_q95='',group_off_axis_q99_ratio='',
                                             group_pc1_variance_fraction='',group_pc1_effective_channels='',
                                             group_max_simultaneous_support='',group_fraction_support_ge2='',
                                             group_fraction_support_ge3='',group_channel_loading='')))
                all_rows.append(row);ent_rows.append(row)
        entity_summary.append(dict(entity=entity,fit_days=n_fit,holdout_days=len(cal_cycles),
                                   validated_relation_edges=len(model_edges),groups=len(groups),
                                   group_sizes=','.join(str(len(g)) for g in groups),
                                   stage1_intervals=len(ivs),candidate_rows=len(ent_rows),
                                   candidates_with_pair_relation=sum(bool(r['relation_break_max_q99_ratio']!='') for r in ent_rows),
                                   candidates_with_group_context=sum(bool(r['group_size']) for r in ent_rows)))
        print(f'{entity}: validated edges={len(model_edges)}, groups={len(groups)}, candidates={len(ent_rows)}',flush=True)
    out=HERE/'stage1_test_relation_context.csv'
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    with (HERE/'stage1_test_relation_entity_summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(entity_summary[0]));w.writeheader();w.writerows(entity_summary)
    (HERE/'test_relation_groups.json').write_text(json.dumps(groups_out,ensure_ascii=False,indent=2),encoding='utf-8')
    meta={'data':'SMD train and test values plus Stage1 intervals; no GT labels read',
          'stable_relations':'daily_phase_removed fit stable and holdout-match >=0.60 from train-only relation analysis',
          'pair_relation_break':'linear residual of follower standardized phase-removed change from stable leader, calibrated by holdout train residual q99',
          'group_shift':'PCA first mode and off-axis residual for positive zero-lag stable relation components; group edges require abs(rho)>=0.80 and holdout match>=0.80',
          'group_coherence_audit':'reports effective number of PC1 channels and simultaneous signed member support above each member q90; high PC projection alone is insufficient to call a group-wide shift',
          'test_window':'Stage1 interval [start,end), with entering difference included and exit difference excluded',
          'phase_alignment':'assumes test immediately follows train; phases are relative to first train row, not wall-clock time',
          'caveats':['Window max/q99 is descriptive; q99 is a per-tick calibration and not adjusted for interval length.',
                     'Groups and thresholds are exploratory and should be reviewed before VLM use.',
                     'Pair association is not causal; no labels were used.']}
    (HERE/'test_relation_context_method.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'rows={len(all_rows)} output={out}')

if __name__=='__main__':main()
