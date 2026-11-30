"""Stage2 @100%에서 빠진 GT 채널: VLM이 본 패널 + 표 행 + 관계표 행 + VLM 응답을 한 파일로."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent; BASE=HERE.parents[1]
sys.path.insert(0,str(BASE))
import pandas as pd
from run_vlm_three_pilots import IMAGES, make_text, profiles, pairs  # noqa (load_dotenv/OpenAI 생성만 함, 호출 없음)

ev=pd.read_csv(HERE.parent/'gt_ranking_evaluation/per_window_metrics.csv')
md=['# Stage2에서 빠진 GT 채널 (@100% 기준)','','패널 이미지는 VLM이 받은 overview 그림에서 해당 채널 줄만 잘라낸 것. 표 행·관계 행은 VLM 입력 텍스트 그대로.','']
for (e,iv),img_path in IMAGES.items():
    r=ev[(ev.entity==e)&(ev.method=='stage2')].iloc[0]
    gt=set(map(int,r.gt_channels_0based.split(','))); k=len(gt)
    s1=list(map(int,r.stage1_order.split(','))); s2=list(map(int,r.stage2_order_score_then_stage1.split(',')))
    missed=[c for c in s2[k:] if c in gt]
    rec=json.load(open(HERE.parent/f'{e}_iv{iv}.json')); resp=rec['response']
    text=make_text(e,iv).splitlines()
    # 패널 경계: 검은 테두리 가로줄 찾기
    im=Image.open(img_path).convert('RGB'); a=np.asarray(im).mean(2); W=a.shape[1]
    dark=np.where((a[:,int(W*.1):int(W*.9)]<60).mean(1)>.9)[0]
    lines=[dark[0]]+[y for p,y in zip(dark[:-1],dark[1:]) if y-p>3]
    tops,bots=lines[0::2],lines[1::2]   # 패널마다 위·아래 테두리
    assert len(tops)==len(s1), (e,len(tops),len(s1))  # 그림 패널 순서 = Stage1 순서
    md+=[f'## {e} interval {iv}  (후보 {len(s2)}, GT {k}, 상위 {k}개 컷)','',f'전체 그림: ![]({img_path.relative_to(HERE.parents[0].parent).as_posix() if False else "../../examples/"+img_path.name})','']
    for c in missed:
        i=s1.index(c); y0=max(0,tops[i]-14); y1=bots[i]+28
        crop=f'{e}_ch{c}.png'; im.crop((0,y0,W,y1)).save(HERE/crop)
        sc=resp['channel_scores'][str(c)]; asm=resp['channel_assessments'][str(c)]
        row=[l for l in text if l.startswith(f'|{c}|')]
        rel=[l for l in text if f'ch{c}–' in l or f'–ch{c}|' in l]
        relf=[f for f in resp['relation_findings'] if c in f['channels']]
        md+=[f'### ch{c}  — Stage1 {i+1}위 → Stage2 {s2.index(c)+1}위 (점수 {sc["score"]})','',f'![]({crop})','',
             '**VLM이 받은 채널표 행**','',text[2],text[3],*row,'',
             f'기준 신뢰도: {rec["computed_baseline_reliability"][str(c)]}','',
             f'**관계표 행 ({len(rel)}개)**','']
        md+=([text[text.index('# 채널쌍 관계표')+2],text[text.index('# 채널쌍 관계표')+3],*rel] if rel else ['(없음)'])
        md+=['','**VLM 응답**','',f'- 표 근거: {asm["table_evidence"]}',f'- 그래프 근거: {asm["graph_evidence"]}',
             f'- 확신도: {asm["confidence"]} / 점수 이유: {sc["reason"]}']
        md+=[f'- 관계 해석 ch{f["channels"]}: {f["test_interpretation"]} | 그래프: {f["graph_evidence"]}' for f in relf]
        md+=['']
(HERE/'README.md').write_text('\n'.join(md))
print('done', HERE/'README.md')
