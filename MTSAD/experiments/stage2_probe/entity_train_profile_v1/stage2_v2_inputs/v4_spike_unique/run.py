"""v4: v3 + 짧은 spike도 모양에 적기 + 양옆 spike 확인 한 줄 + 서로 다른 점수 + 이상/정상 판정. 기존 v3: 초록 띠 없는 그림(images_grid8_noband) + 점수 예시 2개(machine-1-1 iv25, 평가 구간과 다른 machine). 한 번 호출(모양 먼저): 그림만 보고 채널별 모양·진폭 → 채널표 → train 함께 움직이던 묶음(사실만) → 점수. 모양 묶기·"함께 검토" 문장 없음. GT 미사용."""
import sys, json, base64
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent; V2=HERE.parent; BASE=V2.parent; sys.path.insert(0,str(BASE)); sys.path.insert(0,str(V2))
from run_vlm_three_pilots import PILOTS  # .env
from run_vlm_v2 import status_of, build_text
from openai import OpenAI
grp=pd.read_csv(V2/'group_summary.csv')

def build(e,iv):
    src=build_text(e,iv,'norel')[0].split('# 기준 신뢰도')[0].strip().splitlines()
    out=[]
    for l in src:
        if l.startswith(('필수 후보 채널 번호 목록','요청된 후보 채널 수')): continue   # 이전 프롬프트의 '정확히 한 번씩' 문구 제거
        if l.startswith('|채널|'): l+='기준 신뢰도|'
        elif l.startswith('|---:'): l+='---|'
        elif l.startswith('|') and l.split('|')[1].isdigit(): l+=status_of(e,int(l.split('|')[1]))[1]+'|'
        out.append(l)
    table='\n'.join(out).replace('뒤쪽 train 이탈률은 기준 안정성 점검.','뒤쪽 train 이탈률은 기준 안정성 점검(15% 이하 안정, 15–25% 주의, 25% 초과 낮음 = 기준 신뢰도 칸).')
    ids=build_text(e,iv,'norel')[1]
    g=grp[(grp.entity==e)&(grp.interval==iv)&(grp['size']>1)]
    groups=', '.join('{'+str(m)+'}' for m in g.members)
    imgs=sorted((V2/'images_grid8_noband').glob(f'{e}_iv{iv}_p*.png'),key=lambda p:int(p.stem.split('_p')[-1]))
    text=f'''당신은 다변량 시계열 이상 탐지 전문가입니다. 채널 역할과 원인은 추측하지 마세요. 답변은 한국어로 쓰세요.

# 그림
그림 {len(imgs)}장에 후보 채널 {len(ids)}개가 패널 하나씩 그려져 있습니다(패널 제목=채널 번호). 가로축은 시간 틱, 세로축은 원래 값(0–1 정규화)입니다. 주황 영역은 검토 대상 구간입니다. train 범위는 그림에 없고 아래 표에 있습니다. 주황 구간 양옆은 같은 test의 앞뒤 구간입니다. 장 배치는 순위나 이상 여부와 무관합니다.

# 1단계: 그림만 보고 모양 확인 (아래 표와 관계 정보를 보기 전에)
후보 채널 중에는 이상 채널도 있고 이상이 아닌 채널도 있습니다. 채널마다 주황 구간의 모양을 양옆(앞뒤 구간)과 비교해 확인하세요.
- shape: 짧은 말로. 예: "spike 반복", "진동", "trend(상승/하강)", "수준 이동", "솟았다 복귀", "단발 튐", "양옆과 비슷함(변화 없음)". 여러 개면 함께 써도 됩니다.
- amplitude: 주황 구간 변화의 진폭. 작음 / 중간 / 세로축 전 범위
다른 채널과 같은 묶음이라는 이유로 같은 모양을 쓰지 말고, 각 패널에서 보이는 그대로 쓰세요.
주황 구간 일부에만 있는 짧은 spike도 모양에 적으세요.

# 2단계 자료
{table}

# train에서 함께 움직이던 채널 묶음
{groups}
(위 묶음에 없는 후보 채널은 train에서 안정적으로 함께 움직인 상대가 없음)

# 2단계: 점수
1단계 모양과 위 자료를 함께 보고, 아래 세 관점으로 판단하세요.
1. test 그림 자체: 1단계에서 본 모양이 양옆과 다르고 그림만으로도 이상해 보이는지. spike가 있어도 양옆에 비슷한 spike가 있으면 이 구간만의 변화가 아닐 수 있습니다.
2. train과 비교: 표의 train 기준(범위, 변화량)과 비교해 원래 그럴 수 있는 변화인지. 표의 비율(흔들림, 급변)은 train 변화량이 원래 큰 채널에서는 작게 나올 수 있으니 그림과 함께 판단하세요. 기준 신뢰도가 '낮음'이면 범위 이탈률만으로 판단하지 마세요.
3. 채널 사이 관계: train에서 함께 움직이던 묶음 안에서 test 모양이 같이 변했는지, 일부만 다른지.
아래는 다른 machine에서 가져온 판단 예시 두 개입니다. 판단하는 방식과 점수 폭을 참고만 하고, 문장을 그대로 따라 쓰지 마세요.

[예시 1] 그림: 주황 구간 전 0.02 근처에서 거의 평평. 주황 구간 시작 약 10틱 뒤 0.85까지 한 번 날카롭게 솟았다가 몇 틱 만에 원래 수준으로 돌아옴. 이후와 양옆은 다시 평평. 진폭이 평소 수준의 40배 이상.
표: train 범위 0.004–0.033, 한 틱 변화 q99 0.013으로 train에서 매우 잔잔. test 최대 급변 61배, 흔들림 8배. 범위 이탈률 16.7%로 낮지만 짧은 spike 하나라 이탈 틱 수가 적을 뿐. 기준 신뢰도 '주의'는 범위 기준이 조금 흔들린다는 뜻이고 61배 급변을 설명하지 못함.
그래프와 대조: 표의 급변 61배가 그림의 단발 spike와 일치. 양옆에 비슷한 spike 없음.
판단: train에서도 양옆에서도 보기 어려운 큰 단발 spike. 이탈률이 낮다는 것은 정상 근거가 아님. 한 번뿐이라 지속 변화보다 확신은 조금 낮음. → 점수 88

[예시 2] 그림: 0.15 근처에서 위로 짧은 spike(0.3–0.4)가 불규칙하게 튀는 채널. 주황 구간 안에도 spike가 있지만 앞뒤에도 같은 높이·빈도의 spike가 계속됨. 주황 구간만의 모양 변화 없음.
표: train 범위 0.097–0.192, 한 틱 변화 q99 0.181로 원래 많이 튀는 채널. test 범위 이탈률 11.9%로 train 뒤쪽 11.6%와 거의 같음. 최대 급변 1.1배, 흔들림 1.0배. 기준 신뢰도 '안정'.
그래프와 대조: 그림의 spike는 train 변화량 범위 안의 평소 튐이고 표 수치도 평소와 같음.
판단: spike가 보여도 양옆과 train에서 흔한 모양이라 이 구간만의 변화로 보기 어려움. → 점수 17

후보 채널마다 이상/정상 판정(is_anomaly), 검토 우선순위 0–100 정수, 한 줄 이유를 쓰세요. 점수는 10 단위로 맞추지 말고 판단한 만큼 세밀하게 주고, 모든 채널에 서로 다른 점수를 주세요(같은 점수 금지). 점수는 이상 확률이 아닙니다. 100은 강한 검토 근거, 0은 검토할 신호가 거의 없음.
후보 채널: {ids}'''
    return text,ids,imgs

def main(dry):
    global HERE
    wins=PILOTS
    args=[a for a in sys.argv[1:] if a!='--dry']
    if args:   # 사용법: run.py windows.json 출력폴더 [--dry]
        wins=[(w['entity'],int(w['interval'])) for w in json.load(open(args[0]))]; HERE=Path(args[1]); HERE.mkdir(exist_ok=True)
    client=None if dry else OpenAI(max_retries=4,timeout=300)
    for e,iv in wins:
        text,ids,imgs=build(e,iv); (HERE/f'{e}_iv{iv}_prompt.txt').write_text(text)
        target=HERE/f'{e}_iv{iv}.json'
        if dry or target.exists(): continue
        item={"type":"object","additionalProperties":False,"required":["is_anomaly","score","reason"],"properties":{"is_anomaly":{"type":"boolean"},"score":{"type":"integer","minimum":0,"maximum":100},"reason":{"type":"string"}}}
        shp={"type":"object","additionalProperties":False,"required":["shape","amplitude"],"properties":{"shape":{"type":"string"},"amplitude":{"type":"string","enum":["작음","중간","세로축 전 범위"]}}}
        schema={"type":"json_schema","json_schema":{"name":"single","strict":True,"schema":{"type":"object","additionalProperties":False,"required":["channel_shapes","channel_scores"],"properties":{
            "channel_shapes":{"type":"object","additionalProperties":False,"required":[str(c) for c in ids],"properties":{str(c):shp for c in ids}},
            "channel_scores":{"type":"object","additionalProperties":False,"required":[str(c) for c in ids],"properties":{str(c):item for c in ids}}}}}}
        content=[{'type':'text','text':text}]+[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode(),'detail':'high'}} for p in imgs]
        r=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=5000,response_format=schema,messages=[{'role':'user','content':content}])
        d=json.loads(r.choices[0].message.content)
        json.dump(dict(entity=e,interval=iv,candidate_ids=ids,images=[p.name for p in imgs],prompt=text,response=d,usage=r.usage.model_dump()),open(target,'w'),ensure_ascii=False,indent=2)
        sc=[v['score'] for v in d['channel_scores'].values()]
        print(e,'scored',len(sc),'/',len(ids),'distinct',len(set(sc)),'anomaly',sum(v['is_anomaly'] for v in d['channel_scores'].values()),flush=True)

if __name__=='__main__': main('--dry' in sys.argv)
