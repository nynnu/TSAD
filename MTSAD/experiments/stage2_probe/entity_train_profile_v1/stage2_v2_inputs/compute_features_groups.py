"""Stage2 v2 입력 후보: (A) test 흔들림 비율 (B) 평평 채널 라벨 (C) train 그룹 + test 그룹 요약. GT 미사용."""
from pathlib import Path
import json
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; BASE=HERE.parent; ROOT=BASE.parents[2]
DATA=ROOT/'mv_data/SMD'
import sys
PILOTS=[('machine-2-6',26),('machine-2-7',23),('machine-3-10',18)]
if len(sys.argv)>1: PILOTS=[(w['entity'],int(w['interval'])) for w in json.load(open(sys.argv[1]))]   # 구간 목록 JSON
HOLD_MIN,RHO_MIN,TEST_CORR_MIN=0.60,0.70,0.50          # 그룹 기준
FLAT_H,SPIKE_RUN=0.05,5                                # 평평 채널 라벨 기준
CHG_OUT,CHG_WIGGLE=0.30,2.0                            # "변했다": 이탈률≥30% 또는 흔들림≥2배 또는 평평라벨이 튐/수준이동
prof=pd.read_csv(BASE/'channel_profiles.csv'); pairs=pd.read_csv(BASE/'train_channel_pair_relations.csv')
cand=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv')

def longest(mask):
    best=cur=0
    for f in mask: cur=cur+1 if f else 0; best=max(best,cur)
    return best

feat_rows=[]; group_rows=[]
for e,iv in PILOTS:
    train=np.loadtxt(DATA/'train'/f'{e}.txt',delimiter=','); test=np.loadtxt(DATA/'test'/f'{e}.txt',delimiter=',')
    c=cand[(cand.entity==e)&(cand.interval==iv)]; a,b=int(c.start.iloc[0]),int(c.end_exclusive.iloc[0])
    ids=sorted(c.channel.astype(int)); changed={}
    for ch in ids:
        p=prof[(prof.entity==e)&(prof.channel==ch)].iloc[0]
        fit=train[:int(p.fit_points),ch]; x=test[a:b,ch]
        tr_step=np.abs(np.diff(fit)).mean(); te_step=np.abs(np.diff(x)).mean()
        flat=float(p.abs_step_q99)==0
        out=float(np.mean((x<p.fit_q05)|(x>p.fit_q95)))
        r=dict(entity=e,interval=iv,channel=ch,train_flat=flat,test_outside=out)
        if flat:
            dev=np.abs(x-p.fit_median); h=float(dev.max()); run=longest(dev>=FLAT_H)
            lab='변화 없음/미세' if h<FLAT_H else ('튐' if run<=SPIKE_RUN else '수준 이동')
            r.update(wiggle_ratio=np.nan,flat_height=h,flat_run=run,flat_label=lab)
            changed[ch]=lab!='변화 없음/미세'
        else:
            wr=te_step/tr_step if tr_step>0 else np.nan
            r.update(wiggle_ratio=wr,flat_height=np.nan,flat_run=np.nan,flat_label='')
            changed[ch]=out>=CHG_OUT or (wr>=CHG_WIGGLE)
        r['changed']=changed[ch]; feat_rows.append(r)
    # train 그룹: 안정 쌍 연결 → 연결 성분
    ed=pairs[(pairs.entity==e)&(pairs.phase_removed_fit_stable==True)&(pairs.phase_removed_holdout_relation_match_fraction>=HOLD_MIN)
             &(pairs.phase_removed_fit_median_abs_rho>=RHO_MIN)&pairs.channel_i.isin(ids)&pairs.channel_j.isin(ids)]
    parent={ch:ch for ch in ids}
    def find(u):
        while parent[u]!=u: parent[u]=parent[parent[u]]; u=parent[u]
        return u
    for r in ed.itertuples(): parent[find(int(r.channel_i))]=find(int(r.channel_j))
    comps={}
    for ch in ids: comps.setdefault(find(ch),[]).append(ch)
    dx=np.diff(test[a:b],axis=0)
    for gi,mem in enumerate(sorted(comps.values(),key=len,reverse=True)):
        mem=sorted(mem)
        if len(mem)==1:
            group_rows.append(dict(entity=e,interval=iv,group=gi,members=str(mem[0]),size=1,changed='',broken='',summary='단독',edges=0)); continue
        ge=ed[ed.channel_i.isin(mem)&ed.channel_j.isin(mem)]; broken=set()
        for r in ge.itertuples():
            i,j=int(r.channel_i),int(r.channel_j); lag=int(r.phase_removed_lag_i_leads_j_ticks); s=int(r.phase_removed_sign_i_to_j)
            xi,xj=(dx[:len(dx)-lag,i],dx[lag:,j]) if lag>=0 else (dx[-lag:,i],dx[:len(dx)+lag,j])
            if xi.std()==0 or xj.std()==0: continue   # 한쪽이 안 움직이면 상관 판정 보류(변화 여부에서 드러남)
            rho=np.corrcoef(xi,xj)[0,1]
            if not (np.sign(rho)==s and abs(rho)>=TEST_CORR_MIN): broken.update([i,j])
        chg=[m for m in mem if changed[m]]; same=[m for m in mem if not changed[m]]
        if not chg: s='전원 변화 없음'
        elif same: s=f'{chg} 만 변함, {same} 는 평소대로'
        elif broken: s=f'전원 같이 변함, 그중 {sorted(broken)} 은 train 관계와 어긋남'
        else: s='전원 train 관계대로 같이 변함'
        group_rows.append(dict(entity=e,interval=iv,group=gi,members=','.join(map(str,mem)),size=len(mem),
            changed=','.join(map(str,chg)),broken=','.join(map(str,sorted(broken))),summary=s,edges=len(ge)))
def merge(rows,path):   # 이번 구간만 교체하고 나머지 구간 행은 유지
    new=pd.DataFrame(rows)
    if path.exists():
        old=pd.read_csv(path); keys=set(zip(new.entity,new.interval))
        new=pd.concat([old[[k not in keys for k in zip(old.entity,old.interval)]],new],ignore_index=True)
    new.to_csv(path,index=False)
merge(feat_rows,HERE/'channel_extra_features.csv'); merge(group_rows,HERE/'group_summary.csv')
json.dump(dict(HOLD_MIN=HOLD_MIN,RHO_MIN=RHO_MIN,TEST_CORR_MIN=TEST_CORR_MIN,FLAT_H=FLAT_H,SPIKE_RUN=SPIKE_RUN,CHG_OUT=CHG_OUT,CHG_WIGGLE=CHG_WIGGLE,
  wiggle='mean|diff| in candidate / mean|diff| in train fit (first 70%)',test_corr='raw test diff corr at train lag; sign must match train'),
  open(HERE/'method.json','w'),ensure_ascii=False,indent=1)
print('saved')
