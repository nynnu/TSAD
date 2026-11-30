"""한 번 호출(모양 먼저): 그림만 보고 채널별 모양·진폭 → 채널표 → train 함께 움직이던 묶음(사실만) → 점수. 모양 묶기·"함께 검토" 문장 없음. GT 미사용."""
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
    imgs=sorted((V2/'images_grid8').glob(f'{e}_iv{iv}_p*.png'),key=lambda p:int(p.stem.split('_p')[-1]))
    text=f'''당신은 다변량 시계열 이상 탐지 전문가입니다. 채널 역할과 원인은 추측하지 마세요. 답변은 한국어로 쓰세요.

# 그림
그림 {len(imgs)}장에 후보 채널 {len(ids)}개가 패널 하나씩 그려져 있습니다(패널 제목=채널 번호). 가로축은 시간 틱, 세로축은 원래 값(0–1 정규화)입니다. 초록 띠는 train q05–q95, 주황 영역은 검토 대상 구간입니다. 주황 구간 양옆은 같은 test의 앞뒤 구간입니다. 장 배치는 순위나 이상 여부와 무관합니다.

# 1단계: 그림만 보고 모양 확인 (아래 표와 관계 정보를 보기 전에)
후보 채널 중에는 이상 채널도 있고 이상이 아닌 채널도 있습니다. 채널마다 주황 구간의 모양을 양옆(앞뒤 구간)과 비교해 확인하세요.
- shape: 짧은 말로. 예: "spike 반복", "진동", "trend(상승/하강)", "수준 이동", "솟았다 복귀", "단발 튐", "양옆과 비슷함(변화 없음)". 여러 개면 함께 써도 됩니다.
- amplitude: 주황 구간 변화의 진폭. 작음 / 중간 / 세로축 전 범위
다른 채널과 같은 묶음이라는 이유로 같은 모양을 쓰지 말고, 각 패널에서 보이는 그대로 쓰세요.

# 2단계 자료
{table}

# train에서 함께 움직이던 채널 묶음
{groups}
(위 묶음에 없는 후보 채널은 train에서 안정적으로 함께 움직인 상대가 없음)

# 2단계: 점수
1단계 모양과 위 자료를 함께 보고, 아래 세 관점으로 판단하세요.
1. test 그림 자체: 1단계에서 본 모양이 양옆과 다르고 그림만으로도 이상해 보이는지.
2. train과 비교: 표의 train 기준(초록 띠, 변화량)과 비교해 원래 그럴 수 있는 변화인지. 표의 비율(흔들림, 급변)은 train 변화량이 원래 큰 채널에서는 작게 나올 수 있으니 그림과 함께 판단하세요. 기준 신뢰도가 '낮음'이면 범위 이탈률만으로 판단하지 마세요.
3. 채널 사이 관계: train에서 함께 움직이던 묶음 안에서 test 모양이 같이 변했는지, 일부만 다른지.
후보 채널마다 검토 우선순위 0–100 정수와 한 줄 이유를 쓰세요. 점수는 이상 확률이 아닙니다. 100은 강한 검토 근거, 0은 검토할 신호가 거의 없음.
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
        item={"type":"object","additionalProperties":False,"required":["score","reason"],"properties":{"score":{"type":"integer","minimum":0,"maximum":100},"reason":{"type":"string"}}}
        shp={"type":"object","additionalProperties":False,"required":["shape","amplitude"],"properties":{"shape":{"type":"string"},"amplitude":{"type":"string","enum":["작음","중간","세로축 전 범위"]}}}
        schema={"type":"json_schema","json_schema":{"name":"single","strict":True,"schema":{"type":"object","additionalProperties":False,"required":["channel_shapes","channel_scores"],"properties":{
            "channel_shapes":{"type":"object","additionalProperties":False,"required":[str(c) for c in ids],"properties":{str(c):shp for c in ids}},
            "channel_scores":{"type":"object","additionalProperties":False,"required":[str(c) for c in ids],"properties":{str(c):item for c in ids}}}}}}
        content=[{'type':'text','text':text}]+[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode(),'detail':'high'}} for p in imgs]
        r=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=5000,response_format=schema,messages=[{'role':'user','content':content}])
        d=json.loads(r.choices[0].message.content)
        json.dump(dict(entity=e,interval=iv,candidate_ids=ids,images=[p.name for p in imgs],prompt=text,response=d,usage=r.usage.model_dump()),open(target,'w'),ensure_ascii=False,indent=2)
        print(e,'scored',len(d['channel_scores']),'/',len(ids),'shapes',len(d['channel_shapes']),flush=True)

if __name__=='__main__': main('--dry' in sys.argv)
