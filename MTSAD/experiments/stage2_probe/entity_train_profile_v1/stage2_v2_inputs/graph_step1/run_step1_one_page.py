"""1단계 시험: 그림 한 장(2-6 p1, 8채널)만 주고 채널별 모양을 구조화해서 기술하게 함. 표·GT 미사용.
응답 후 실제 데이터에서 계산한 시작 틱·전후 수준과 나란히 비교(정답 라벨 아님, 데이터 기술값)."""
import sys, json, base64
from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; V2=HERE.parent; BASE=V2.parent; sys.path.insert(0,str(BASE))
import run_vlm_three_pilots  # noqa: .env 로드
from openai import OpenAI
DATA=BASE.parents[2]/'mv_data/SMD'; E,IV,PAGE=('machine-2-6',26,1); PAD=100
IMG=V2/'images_grid8'/f'{E}_iv{IV}_p{PAGE}.png'; IDS=[18,19,20,21,24,1,2,3]   # draw_grid8 출력의 p1 구성
c=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv'); c=c[(c.entity==E)&(c.interval==IV)]; a,b=int(c.start.iloc[0]),int(c.end_exclusive.iloc[0])
SHAPES=['수준 상승','수준 하강','진동 시작','단발 튐','서서히 변함','변화 없음']
item={"type":"object","additionalProperties":False,"required":["shape","onset_tick","level_before","level_during","returns_after_candidate","description"],"properties":{
 "shape":{"type":"string","enum":SHAPES},"onset_tick":{"type":["integer","null"]},
 "level_before":{"type":"number"},"level_during":{"type":"number"},
 "returns_after_candidate":{"type":"string","enum":["예","아니오","불분명"]},"description":{"type":"string"}}}
schema={"type":"json_schema","json_schema":{"name":"graph_only","strict":True,"schema":{"type":"object","additionalProperties":False,
 "required":[str(i) for i in IDS],"properties":{str(i):item for i in IDS}}}}
prompt=f'''그림에는 다변량 시계열의 채널 {len(IDS)}개가 패널 하나씩 그려져 있습니다(패널 제목=채널 번호). 가로축은 시간 틱, 세로축은 원래 값(0–1 정규화)입니다.
초록 띠는 과거(train) 값의 q05–q95 범위, 주황 영역은 검토 대상 구간 [{a}, {b})입니다.
표나 다른 정보 없이 그림만 보고, 각 채널의 모양을 있는 그대로 기술하세요. 이상 여부나 원인은 판단하지 마세요.
- shape: 가장 두드러진 변화 하나. {", ".join(SHAPES)}
- onset_tick: 그 변화가 시작된 가로축 값(눈금을 읽어 추정). 변화 없음이면 null
- level_before / level_during: 변화 전 / 주황 구간 동안의 대표 세로축 값
- returns_after_candidate: 주황 구간이 끝난 뒤 변화 전 수준으로 돌아오는지
- description: 1–2문장. 변화가 언제, 어떤 모양으로, 어느 값에서 어느 값으로 갔는지, 초록 띠 기준 어디에 있는지 구체적으로.
채널: {IDS}'''
resp=OpenAI(max_retries=4,timeout=300).chat.completions.create(model='gpt-4o',temperature=0,max_tokens=3000,response_format=schema,
    messages=[{'role':'user','content':[{'type':'text','text':prompt},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(IMG.read_bytes()).decode(),'detail':'high'}}]}])
data=json.loads(resp.choices[0].message.content)
json.dump(dict(entity=E,interval=IV,page=PAGE,image=IMG.name,channels=IDS,prompt=prompt,response=data,usage=resp.usage.model_dump()),open(HERE/'step1_machine-2-6_p1.json','w'),ensure_ascii=False,indent=2)
# 데이터 기술값: 시작 틱 = 직전 100틱 중앙값에서 max(0.05, 5×MAD) 이상 처음 벗어난 틱
test=np.loadtxt(DATA/'test'/f'{E}.txt',delimiter=','); lo,hi=max(0,a-PAD),min(len(test),b+PAD)
rows=[]
for ch in IDS:
    x=test[:,ch]; pre=x[lo:a]; m=np.median(pre); thr=max(.05,5*np.median(np.abs(pre-m)))
    idx=np.where(np.abs(x[a-20:hi]-m)>thr)[0]; onset=int(a-20+idx[0]) if len(idx) else None
    after=np.median(x[b:hi]); dur=np.median(x[a:b]); back='예' if abs(after-m)<.5*abs(dur-m) else '아니오'
    r=data[str(ch)]
    rows.append(dict(ch=ch,vlm_shape=r['shape'],vlm_onset=r['onset_tick'],data_onset=onset,vlm_before=r['level_before'],data_before=round(m,3),
        vlm_during=r['level_during'],data_during_median=round(dur,3),data_during_range=f'{np.quantile(x[a:b],.05):.2f}–{np.quantile(x[a:b],.95):.2f}',
        vlm_back=r['returns_after_candidate'],data_back=back))
df=pd.DataFrame(rows); df.to_csv(HERE/'step1_machine-2-6_p1_vs_data.csv',index=False)
print(df.to_string(index=False)); print()
for ch in IDS: print(f'ch{ch}: {data[str(ch)]["description"]}')
