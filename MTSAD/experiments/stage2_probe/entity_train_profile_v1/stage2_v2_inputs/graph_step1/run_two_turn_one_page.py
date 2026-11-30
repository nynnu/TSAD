"""2턴 시험 (machine-2-6 iv26, 1쪽 8채널). 1턴: 그림만 보고 자유 기술. 2턴: 채널표+그룹 요약 주고 자유 판단(관계는 그래프 다시 보기). GT 미사용."""
import sys, json, base64
from pathlib import Path
HERE=Path(__file__).resolve().parent; V2=HERE.parent; BASE=V2.parent; sys.path.insert(0,str(BASE))
import run_vlm_three_pilots  # noqa: .env 로드
from openai import OpenAI
E,IV,PAGE=('machine-2-6',26,1); IDS=[18,19,20,21,24,1,2,3]
IMG=V2/'images_grid8'/f'{E}_iv{IV}_p{PAGE}.png'; client=OpenAI(max_retries=4,timeout=300)
src=(V2/'vlm_results_group'/f'{E}_iv{IV}_prompt.txt').read_text().splitlines()   # v2 그룹 버전 입력 텍스트 재사용
hdr=[l for l in src if l.startswith('|채널|')][0]; i=src.index(hdr)
table='\n'.join([src[1],src[2],hdr,src[i+1]]+[l for l in src if any(l.startswith(f'|{c}|') for c in IDS)])
groups='\n'.join([l for l in src if l.startswith('- 그룹 {') and set(map(int,l.split('{')[1].split('}')[0].split(',')))&set(IDS)])
rel='\n'.join(l for l in src if any(l.startswith(f'ch{c}: train 뒤쪽') for c in IDS))
def schema(name): return {"type":"json_schema","json_schema":{"name":name,"strict":True,"schema":{"type":"object","additionalProperties":False,
    "required":[str(c) for c in IDS],"properties":{str(c):{"type":"string"} for c in IDS}}}}
t1=f'''그림에는 다변량 시계열의 채널 {len(IDS)}개가 패널 하나씩 그려져 있습니다(패널 제목=채널 번호). 가로축은 시간 틱, 세로축은 원래 값(0–1 정규화)입니다. 초록 띠는 과거(train) 값의 q05–q95 범위, 주황 영역은 검토 대상 구간입니다.

각 채널의 변화 양상을 그림에서 보이는 대로 자세히 기술하세요. 예: "주황 구간 시작점부터 상승한 뒤 다시 내려감", "spike가 주황 구간 내내 반복해서 지속됨", "초록 띠 위로 완만히 솟았다가 원래 추세로 돌아옴".
spike, 주기(진동), trend, 수준 이동 같은 점을 바탕으로 살펴보세요. 채널마다 실제로 보이는 차이(크기, 폭, 모양, 초록 띠와의 위치)를 구체적으로 쓰고, 다른 채널과 같은 문장을 복사하지 마세요. 이상인지 판단하지는 마세요.
채널: {IDS}'''
img={'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(IMG.read_bytes()).decode(),'detail':'high'}}
msgs=[{'role':'user','content':[{'type':'text','text':t1},img]}]
r1=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=4000,response_format=schema('graph_description'),messages=msgs)
a1=r1.choices[0].message.content; msgs.append({'role':'assistant','content':a1})
t2=f'''아래는 같은 채널들의 train 기준 채널표와, train에서 함께 움직이던 채널 그룹 요약입니다.

{table}

# 기준 신뢰도
{rel}

# 채널 그룹 요약
{groups}

앞에서 기술한 각 채널의 변화가 train 기준으로 볼 때 원래 그럴 수 있는 변화인지, 아닌지 판단해 서술하세요.
같은 그룹에 속한 채널은 그림에서 그 채널들의 패널을 한 번 더 함께 보고, 관계 측면에서 어떤지도 같이 서술하세요. 채널 역할이나 원인은 추측하지 마세요.'''
msgs.append({'role':'user','content':t2})
r2=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=4000,response_format=schema('judgment'),messages=msgs)
a2=r2.choices[0].message.content
d1,d2=json.loads(a1),json.loads(a2)
json.dump(dict(entity=E,interval=IV,image=IMG.name,channels=IDS,turn1_prompt=t1,turn1=d1,turn2_prompt=t2,turn2=d2,
    usage=[r1.usage.model_dump(),r2.usage.model_dump()]),open(HERE/'two_turn_machine-2-6_p1.json','w'),ensure_ascii=False,indent=2)
md=[f'# 2턴 시험: 그래프 자유 기술 → 표·그룹 보고 판단 (machine-2-6 iv26, 1쪽)','',
    f'- 채널: {IDS} (이전 결과: ch1 = 놓친 GT, ch3 = 잘못 잡은 정상)','- GPT-4o, temperature 0, 같은 대화 2턴. GT 미사용.','',
    f'![](../images_grid8/{IMG.name})','','## 1턴 프롬프트','','```',t1,'```','','## 2턴 프롬프트','','```',t2,'```','','## 채널별 응답','']
for c in IDS: md+=[f'### ch{c}','',f'**1턴 (그래프만)**: {d1[str(c)]}','',f'**2턴 (표·그룹 후 판단)**: {d2[str(c)]}','']
(HERE/'README_two_turn.md').write_text('\n'.join(md))
for c in IDS: print(f'ch{c}\n  1: {d1[str(c)]}\n  2: {d2[str(c)]}')
