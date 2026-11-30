"""v2 그룹+새그림 결과: @100% 컷에서 놓친 GT / 컷 안에 들어온 정상 채널을 VLM 입력·응답과 함께 정리. GT는 사후 비교에만 사용."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='AppleGothic'; plt.rcParams['axes.unicode_minus']=False
HERE=Path(__file__).resolve().parent; RES=HERE.parent; V2=RES.parent; BASE=V2.parent; DATA=BASE.parents[2]/'mv_data/SMD'
sys.path.insert(0,str(BASE)); from evaluate_vlm_three_pilot_ranking import PILOTS, gt_channels_for_overlap
cand=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); prof=pd.read_csv(BASE/'channel_profiles.csv'); PAD=100
md=['# v2 그룹 요약 + 새 그림: 놓친 GT / 잘못 잡은 정상 (@100% 컷)','',
    '- 컷 = GT 채널 수만큼 상위 k개. 정렬 = Stage2 점수 ↓, 동점은 Stage1 점수 ↓.',
    '- 패널 그림은 VLM이 본 그림과 같은 방식(초록=train q05–q95, 주황=후보 구간)으로 그 채널만 다시 그린 것. VLM이 실제로 받은 여러 장 그림은 ../../images_grid8/ 폴더.',
    '- 채널표 행·그룹 문장은 VLM 프롬프트 텍스트 그대로.','']
for e,iv in PILOTS:
    rec=json.loads((RES/f'{e}_iv{iv}.json').read_text()); resp=rec['response']; text=(RES/f'{e}_iv{iv}_prompt.txt').read_text().splitlines()
    c=cand[(cand.entity==e)&(cand.interval==iv)]; a,b=int(c.start.iloc[0]),int(c.end_exclusive.iloc[0])
    s1={int(ch):float(v) for ch,v in zip(c.channel,c.stage1_spike_score)}; sc={int(k):int(v['score']) for k,v in resp['channel_scores'].items()}
    gt,_=gt_channels_for_overlap(e,a,b); k=len(gt); ids=sorted(sc)
    o1=sorted(ids,key=lambda ch:(-s1[ch],ch)); o2=sorted(ids,key=lambda ch:(-sc[ch],-s1[ch],ch))
    miss=[ch for ch in o2[k:] if ch in gt]; fp=[ch for ch in o2[:k] if ch not in gt]
    test=np.loadtxt(DATA/'test'/f'{e}.txt',delimiter=','); lo,hi=max(0,a-PAD),min(len(test),b+PAD); t=np.arange(lo,hi); p=prof[prof.entity==e].set_index('channel')
    hdr=[l for l in text if l.startswith('|채널|')][0]; sep=text[text.index(hdr)+1]
    md+=[f'## {e} interval {iv}',f'후보 {len(ids)}, GT {k} → 상위 {k}개 컷. 컷 경계 점수: {k}위 {sc[o2[k-1]]}점 / {k+1}위 {sc[o2[k]]}점.',
         f'- 놓친 GT: {miss}  /  잘못 잡은 정상: {fp}','',
         '점수 순위 전체 (*=GT, |=컷): '+' '.join(f'{ch}{"*" if ch in gt else ""}({sc[ch]})'+(' |' if i==k-1 else '') for i,ch in enumerate(o2)),'']
    for kind,chs in (('놓친 GT',miss),('잘못 잡은 정상',fp)):
        for ch in chs:
            fig,ax=plt.subplots(figsize=(12,2.2)); ax.axhspan(p.loc[ch].fit_q05,p.loc[ch].fit_q95,color='green',alpha=.18); ax.axvspan(a,b,color='orange',alpha=.15)
            ax.plot(t,test[lo:hi,ch],lw=.9); ax.set_xlim(lo,hi); ax.set_title(f'{e} ch{ch}',fontsize=10,loc='left'); ax.tick_params(labelsize=7); fig.tight_layout()
            fn=f'{e}_ch{ch}.png'; fig.savefig(HERE/fn,dpi=110); plt.close(fig)
            asm=resp['channel_assessments'][str(ch)]; s=resp['channel_scores'][str(ch)]
            grp=[l for l in text if l.startswith('- 그룹 {') and ch in map(int,l.split('{')[1].split('}')[0].split(','))]
            single=[l for l in text if l.startswith('- train에서 안정 관계가') and ch in map(int,l.split(':')[1].split(','))]
            md+=[f'### [{kind}] ch{ch} — Stage1 {o1.index(ch)+1}위 → Stage2 {o2.index(ch)+1}위 (점수 {sc[ch]})','',f'![]({fn})','',
                 '**채널표 행**','',hdr,sep,*[l for l in text if l.startswith(f'|{ch}|')],'',
                 '**그룹 요약**: '+(grp[0][2:] if grp else ('단독 채널' if single else '—')),'',
                 f'**기준 신뢰도**: {asm["baseline_reliability"]}','',
                 '**VLM 응답**','',f'- 표 근거: {asm["table_evidence"]}',f'- 그래프 근거: {asm["graph_evidence"]}',f'- 점수 이유: {s["reason"]} (확신도 {s["confidence"]})']
            md+=[f'- 관계 해석 ch{f["channels"]}: {f["test_interpretation"]}' for f in resp['relation_findings'] if ch in f['channels']]
            md+=['']
(HERE/'README.md').write_text('\n'.join(md)); print('ok')
