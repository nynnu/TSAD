"""13구간 평가 (GT는 여기서만). 순위: Stage1 / v3 / v4. 판정: v4 is_anomaly vs '후보 전부 이상' 기준."""
import sys, json
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent; V2=HERE.parent; BASE=V2.parent; sys.path.insert(0,str(BASE))
from evaluate_vlm_three_pilot_ranking import gt_channels_for_overlap, ranking_metrics
c=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); R=[]; B=[]; L=[]
for w in json.load(open(HERE/'windows13.json')):
    e,iv,st=w['entity'],w['interval'],w['stratum']; z=c[(c.entity==e)&(c.interval==iv)]
    s1={int(a):float(b) for a,b in zip(z.channel,z.stage1_spike_score)}; ids=sorted(s1)
    gt,_=gt_channels_for_overlap(e,int(z.start.iloc[0]),int(z.end_exclusive.iloc[0])); k=min(len(gt),len(ids)); gin=set(ids)&gt
    o={'stage1':sorted(ids,key=lambda ch:(-s1[ch],ch))}
    for m,d in (('v3',V2/'v3_examples_noband'/'runs'),('v4',HERE/'runs')):
        r=json.load(open(d/f'{e}_iv{iv}.json'))['response']['channel_scores']; sc={int(a):v['score'] for a,v in r.items()}
        o[m]=sorted(ids,key=lambda ch:(-sc[ch],-s1[ch],ch))
        if m=='v4': pred={int(a) for a,v in r.items() if v['is_anomaly']}; nd=len(set(sc.values()))
    for m,od in o.items():
        R.append(dict(stratum=st,win=f'{e} iv{iv}',method=m,**ranking_metrics(od,gt,len(ids))))
        L.append(dict(win=f'{e} iv{iv}',method=m,missed=[ch for ch in od[k:] if ch in gt],nongt_top=[ch for ch in od[:k] if ch not in gt]))
    tp=len(pred&gt)
    B.append(dict(stratum=st,win=f'{e} iv{iv}',n=len(ids),gt_in_cand=len(gin),gt_all=len(gt),distinct=nd,
        v4_pred=len(pred),v4_precision=tp/len(pred) if pred else 0,v4_recall_cand=tp/len(gin) if gin else 0,v4_recall_all=tp/len(gt),
        all_precision=len(gin)/len(ids),all_recall_all=len(gin)/len(gt),missed_by_v4=sorted(gin-pred),false_by_v4=sorted(pred-gt)))
R=pd.DataFrame(R); B=pd.DataFrame(B); R.to_csv(HERE/'eval_rank.csv',index=False); B.to_csv(HERE/'eval_binary.csv',index=False); pd.DataFrame(L).to_csv(HERE/'eval_lists.csv',index=False)
print(R.pivot_table(index=['stratum','win'],columns='method',values='HitRate@100%').round(3).to_string())
print('\nmacro rank (13)'); print(R.groupby('method')[['HitRate@100%','average_precision']].mean().round(3).to_string())
print('\nbinary'); print(B.drop(columns=['stratum']).round(2).to_string(index=False))
f=lambda p,r:2*p*r/(p+r) if p+r else 0
print('\nmacro binary: v4 P %.3f R(cand) %.3f R(all) %.3f F1(all) %.3f | all-candidates P %.3f R(all) %.3f F1(all) %.3f'%(
 B.v4_precision.mean(),B.v4_recall_cand.mean(),B.v4_recall_all.mean(),B.apply(lambda r:f(r.v4_precision,r.v4_recall_all),axis=1).mean(),
 B.all_precision.mean(),B.all_recall_all.mean(),B.apply(lambda r:f(r.all_precision,r.all_recall_all),axis=1).mean()))
