"""모양 묶기 2턴 (3구간). 1턴: 그림(images_grid8)만 보고 모양 비슷한 채널끼리 묶기. 2턴: 채널표(+새 두 칸)·기준 신뢰도 보고 0–100 점수. 그룹 요약 미사용. GT 미사용."""
import sys, json, base64
from pathlib import Path
HERE=Path(__file__).resolve().parent; V2=HERE.parent; BASE=V2.parent; sys.path.insert(0,str(BASE))
import run_vlm_three_pilots  # noqa: .env
from openai import OpenAI
client=OpenAI(max_retries=4,timeout=300)
PILOTS=[('machine-2-6',26),('machine-2-7',23),('machine-3-10',18)]
for e,iv in PILOTS:
    target=HERE/f'{e}_iv{iv}.json'
    if target.exists(): continue
    src=(V2/'vlm_results_norel'/f'{e}_iv{iv}_prompt.txt').read_text()
    table=src.split('# 검토 지시')[0].strip()           # 채널표+새 두 칸, 구간 정보, 후보 목록, 기준 신뢰도
    ids=json.loads((V2/'vlm_results_norel'/f'{e}_iv{iv}.json').read_text())['candidate_ids']
    imgs=sorted((V2/'images_grid8').glob(f'{e}_iv{iv}_p*.png'),key=lambda p:int(p.stem.split('_p')[-1]))
    t1=f'''그림 {len(imgs)}장에 다변량 시계열의 후보 채널 {len(ids)}개가 패널 하나씩 그려져 있습니다(패널 제목=채널 번호). 가로축은 시간 틱, 세로축은 원래 값(0–1 정규화)입니다. 초록 띠는 과거(train) 값의 q05–q95, 주황 영역은 검토 대상 구간입니다. 장 배치는 순위나 이상 여부와 무관합니다.

모든 장의 모든 패널을 보고, 주황 구간에서의 변화 모양이 서로 비슷한 채널끼리 묶으세요. 진폭(작음/중간/세로축 전 범위), spike·진동·trend·수준 이동 같은 모양, 변화 시점이 비슷한지를 기준으로 봅니다. 장이 달라도 같은 모양이면 같은 묶음입니다.
모든 채널을 정확히 한 묶음에 한 번씩 넣으세요(혼자인 채널은 혼자 한 묶음). 묶음마다 공통 모양을 한 줄로 쓰세요. 이상 여부는 판단하지 마세요.
채널: {ids}'''
    s1={"type":"json_schema","json_schema":{"name":"shape_groups","strict":True,"schema":{"type":"object","additionalProperties":False,"required":["groups"],"properties":{
        "groups":{"type":"array","items":{"type":"object","additionalProperties":False,"required":["channels","shape"],"properties":{
            "channels":{"type":"array","items":{"type":"integer","enum":ids}},"shape":{"type":"string"}}}}}}}}
    content=[{'type':'text','text':t1}]+[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode(),'detail':'high'}} for p in imgs]
    msgs=[{'role':'user','content':content}]
    r1=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=3000,response_format=s1,messages=msgs)
    a1=r1.choices[0].message.content; msgs.append({'role':'assistant','content':a1})
    t2=f'''아래는 같은 후보 채널들의 train 기준 채널표입니다.

{table}

앞에서 묶은 모양 묶음과 이 표를 함께 보고, 각 후보 채널의 검토 우선순위를 0–100 정수로 매기세요. 점수는 이상 확률이 아닙니다. 100은 train에서 보기 어려운 강한 변화, 0은 train에서도 흔한 변화나 변화 없음입니다.
- 표의 비율(흔들림, 급변)은 train 기준이 원래 큰 채널에서는 작게 나올 수 있으니, 그림에서 본 모양과 함께 판단하세요.
- 같은 묶음 안 채널은 모양이 같다면 비슷한 점수를 주되, 표가 분명히 다르면 차이를 두세요.
- 기준 신뢰도가 '낮음'이면 train 범위 자체가 불안정하다는 뜻이니 범위 이탈률만으로 점수를 올리지 마세요.
채널마다 점수와 한 줄 이유를 쓰세요.'''
    msgs.append({'role':'user','content':t2})
    item={"type":"object","additionalProperties":False,"required":["score","reason"],"properties":{"score":{"type":"integer","minimum":0,"maximum":100},"reason":{"type":"string"}}}
    s2={"type":"json_schema","json_schema":{"name":"scores","strict":True,"schema":{"type":"object","additionalProperties":False,"required":[str(c) for c in ids],"properties":{str(c):item for c in ids}}}}
    r2=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=4000,response_format=s2,messages=msgs)
    d1,d2=json.loads(a1),json.loads(r2.choices[0].message.content)
    flat=[c for g in d1['groups'] for c in g['channels']]
    json.dump(dict(entity=e,interval=iv,candidate_ids=ids,images=[p.name for p in imgs],turn1_prompt=t1,turn1=d1,turn2_prompt=t2,
        response={'channel_scores':d2},partition_ok=sorted(flat)==sorted(ids),usage=[r1.usage.model_dump(),r2.usage.model_dump()]),
        open(target,'w'),ensure_ascii=False,indent=2)
    print(e,'groups',len(d1['groups']),'partition_ok',sorted(flat)==sorted(ids),'missing',sorted(set(ids)-set(flat)),'dup',len(flat)-len(set(flat)),flush=True)
