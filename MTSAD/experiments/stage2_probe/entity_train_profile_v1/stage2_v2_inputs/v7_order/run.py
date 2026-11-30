"""v7 = v6(표 축소, 넓힌 그림, 판단 관점 1 수정) + 순서 변경: 판단 방식·예시 → 1단계 지시 → 그림 → 표·묶음 → 2단계. 모양은 자유 기술. 예시 교체(1: machine-1-3 iv16 ch32 GT, 2: machine-3-7 iv14 ch1 정상; 둘 다 시험 36구간에 없는 machine). 사용: run.py windows.json 출력폴더 --img orig|expand [--dry]"""
import sys, json, base64
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent; V2=HERE.parent; BASE=V2.parent; sys.path.insert(0,str(BASE)); sys.path.insert(0,str(V2))
from run_vlm_three_pilots import PILOTS  # .env
from run_vlm_v2 import status_of, build_text
from openai import OpenAI
grp=pd.read_csv(V2/'group_summary.csv')
IMG=HERE.parent/'v5_expand'/'images_expand' if sys.argv[sys.argv.index('--img')+1]=='expand' else V2/'images_grid8_noband'

EV=pd.read_csv(BASE/'stage1_test_combined_evidence_pre_gt.csv').set_index(['entity','interval','channel']); FEAT=pd.read_csv(V2/'channel_extra_features.csv').set_index(['entity','interval','channel'])
def x_(v): return '—' if v!=v else ('100배 초과' if v>100 else f'{v:.1f}배')
def build_table(e,iv,ids):
    """v6 표: 칸 4개 + 평평 라벨. test 값은 원래 Stage1 구간 기준."""
    L=['# 채널표',
       '모든 배수는 같은 채널의 train(정상 기준)과 비교한 값입니다. 1배 근처면 train에서도 보이던 수준, 클수록 train에서 보기 어려운 변화입니다. test 값은 Stage1 원래 구간에서 계산했습니다.',
       '- test 범위 이탈률: 구간 값이 train 중앙 90% 범위(q05–q95)를 벗어난 틱 비율. train 자체가 이 범위를 자주 벗어나는 채널은 "(기준 불안정)"으로 표시하며, 이 경우 이탈률은 참고만 하세요.',
       '- 급변 배수: 구간에서 가장 큰 한 틱 변화 ÷ train 한 틱 변화의 q99.',
       '- 흔들림 배수: 구간의 평균 한 틱 변화 ÷ train 평균 한 틱 변화.',
       '- 같은 시각대 대비 배수: 구간 값과 train에서 같은 하루 시각대의 평균 값의 차이 중 최대 ÷ train 점검 구간에서 같은 차이의 q99. 주기·trend상 이 시각에 올 값인지 봅니다.',
       '- 평평 채널: train에서 값이 변하지 않는 채널. 배수 대신 test에서 벗어난 최대 높이(0–1 정규화 단위)와 연속 틱을 씁니다.',
       '|채널|test 범위 이탈률|급변 배수|흔들림 배수|같은 시각대 대비 배수|평평 채널|','|---:|---:|---:|---:|---:|---|']
    for c in ids:
        z=EV.loc[(e,iv,c)]; f=FEAT.loc[(e,iv,c)]; out=f'{100*float(z.test_fraction_outside_fit_q05_q95):.1f}%'+(' (기준 불안정)' if status_of(e,c)[1]=='낮음' else '')
        if f.train_flat: L.append(f'|{c}|{out}|—|—|—|test {f.flat_label} (최대 높이 {f.flat_height:.2f}, 연속 {int(f.flat_run)}틱)|')
        else: L.append(f'|{c}|{out}|{x_(float(z.test_max_step_over_fit_q99))}|{x_(float(f.wiggle_ratio))}|{x_(float(z.daily_phase_max_residual_over_holdout_q99))}|—|')
    return '\n'.join(L)

def build(e,iv):
    """v7: 글(판단 방식+예시+1단계) → 그림 → 글(표+묶음+2단계). 반환: text_a, text_b, ids, imgs"""
    ids=build_text(e,iv,'norel')[1]; table=build_table(e,iv,ids)
    g=grp[(grp.entity==e)&(grp.interval==iv)&(grp['size']>1)]
    groups=', '.join('{'+str(m)+'}' for m in g.members)
    imgs=sorted(IMG.glob(f'{e}_iv{iv}_p*.png'),key=lambda p:int(p.stem.split('_p')[-1]))
    text_a=f'''당신은 다변량 시계열 이상 탐지 전문가입니다. 채널 역할과 원인은 추측하지 마세요. 답변은 한국어로 쓰세요.

# 판단 방식
후보 채널마다 그림의 모양을 먼저 보고, 그다음 train과 비교한 표로 확인해 이상/정상을 판단합니다. 아래는 다른 machine에서 가져온 판단 예시 두 개입니다. 이런 방식으로 판단하세요. 문장을 그대로 따라 쓰지는 마세요.

[예시 1] 그림: 평소 0과 0.12 사이를 짧게 깜빡이듯 오가는 채널. 주황 구간 안에서 0.12에서 0.75–0.87까지 올라가 약 20틱 동안 높은 수준을 유지한 뒤 0.12로 돌아옴. 앞뒤 구간에는 0.25를 넘는 값이 거의 없음.
표: 범위 이탈률 38%, 급변 5배, 흔들림 1.2배, 같은 시각대 대비 7배.
그래프와 대조: 흔들림 배수가 1배 근처인 것은 평소에도 깜빡이는 채널이라서이고, 같은 시각대 대비 7배와 이탈률 38%가 그림의 높은 수준 유지와 일치.
판단: 평소 깜빡임과 다른 새 모양(높은 수준으로 올라가 유지 후 복귀)이 이 구간에만 있음. 일부 배수가 작아도 그림에서 뚜렷하므로 이상. → 점수 86

[예시 2] 그림: 0.55 근처에서 시작해 주황 구간 앞부터 뒤까지 잔떨림을 동반하며 0.1 근처까지 꾸준히 내려가는 채널. 주황 구간 안의 기울기와 떨림이 앞뒤 구간과 같고, 주황 구간에서 새로 시작되거나 끊긴 변화 없음.
표: 범위 이탈률 0%, 급변 1.0배, 흔들림 1.1배, 같은 시각대 대비 1.0배로 모두 train 수준.
그래프와 대조: 하강 trend는 앞뒤로 이어지는 흐름이고, 같은 시각대 대비 1배라 이 시각에 올 만한 값.
판단: 하강 trend가 보여도 앞뒤로 같은 흐름이 계속되고 train 기준으로도 평소 수준이라 이 구간만의 변화로 보기 어려움. → 점수 14

# 1단계: 그림만 보고 모양 확인
바로 다음에 그림 {len(imgs)}장이 있습니다. 후보 채널 {len(ids)}개가 패널 하나씩 그려져 있습니다(패널 제목=채널 번호). 가로축은 시간 틱, 세로축은 원래 값(0–1 정규화)입니다. 주황 영역은 검토 대상 구간이고, 양옆은 같은 test의 앞뒤 구간입니다. 장 배치는 순위나 이상 여부와 무관합니다.
후보 채널 중에는 이상 채널도 있고 이상이 아닌 채널도 있습니다. 채널마다 주황 구간에서 보이는 모양을 확인하세요.
- shape: 보이는 변화를 짧은 말로 직접 적으세요(무엇이 어떻게 변했는지). 아래는 참고 예일 뿐이며 목록에서 고를 필요는 없습니다. 같은 모양이 양옆에도 반복되면 그것도 적으세요.
  예: "단발 튐", "급락 후 복귀", "평평하다가 요동 시작", "여러 번 진동", "trend(하강)", "수준 이동", "변화 없음"
- amplitude: 주황 구간 변화의 진폭. 작음 / 중간 / 세로축 전 범위
다른 채널과 같은 묶음이라는 이유로 같은 모양을 쓰지 말고, 각 패널에서 보이는 그대로 쓰세요.
주황 구간 일부에만 있는 짧은 spike도 모양에 적으세요.'''
    text_b=f'''# 2단계 자료
{table}

# train에서 함께 움직이던 채널 묶음
{groups or '없음'}
(위 묶음에 없는 후보 채널은 train에서 안정적으로 함께 움직인 상대가 없음)

# 2단계: 점수
1단계 모양과 위 자료를 함께 보고, 아래 세 관점으로 판단하세요. 처음의 예시처럼 판단하세요.
1. test 그림 자체: 1단계에서 본 모양이 그림만으로도 이상해 보이는지. 단, 같은 모양(spike, 진동 등)이 양옆에도 반복되면 이 구간만의 변화가 아닐 수 있습니다.
2. train과 비교: 표의 배수(급변, 흔들림, 같은 시각대 대비)로 train에서 원래 그럴 수 있는 변화인지. 배수는 train 변화량이 원래 큰 채널에서는 작게 나올 수 있으니 그림과 함께 판단하세요. '(기준 불안정)'이면 범위 이탈률만으로 판단하지 마세요.
3. 채널 사이 관계: train에서 함께 움직이던 묶음 안에서 test 모양이 같이 변했는지, 일부만 다른지.

후보 채널마다 이상/정상 판정(is_anomaly), 검토 우선순위 0–100 정수, 한 줄 이유를 쓰세요. 점수는 10 단위로 맞추지 말고 판단한 만큼 세밀하게 주고, 모든 채널에 서로 다른 점수를 주세요(같은 점수 금지). 점수는 이상 확률이 아닙니다. 100은 강한 검토 근거, 0은 검토할 신호가 거의 없음.
후보 채널: {ids}'''
    return text_a,text_b,ids,imgs

def main(dry):
    global HERE
    wins=PILOTS
    args=[a for a in sys.argv[1:] if a not in ('--dry','--img','orig','expand')]
    if args:   # 사용법: run.py windows.json 출력폴더 [--dry]
        wins=[(w['entity'],int(w['interval'])) for w in json.load(open(args[0]))]; HERE=Path(args[1]); HERE.mkdir(exist_ok=True)
    client=None if dry else OpenAI(max_retries=4,timeout=300)
    for e,iv in wins:
        text_a,text_b,ids,imgs=build(e,iv); text=text_a+'\n\n[그림 '+str(len(imgs))+'장]\n\n'+text_b; (HERE/f'{e}_iv{iv}_prompt.txt').write_text(text)
        target=HERE/f'{e}_iv{iv}.json'
        if dry or target.exists(): continue
        item={"type":"object","additionalProperties":False,"required":["is_anomaly","score","reason"],"properties":{"is_anomaly":{"type":"boolean"},"score":{"type":"integer","minimum":0,"maximum":100},"reason":{"type":"string"}}}
        shp={"type":"object","additionalProperties":False,"required":["shape","amplitude"],"properties":{"shape":{"type":"string"},"amplitude":{"type":"string","enum":["작음","중간","세로축 전 범위"]}}}
        schema={"type":"json_schema","json_schema":{"name":"single","strict":True,"schema":{"type":"object","additionalProperties":False,"required":["channel_shapes","channel_scores"],"properties":{
            "channel_shapes":{"type":"object","additionalProperties":False,"required":[str(c) for c in ids],"properties":{str(c):shp for c in ids}},
            "channel_scores":{"type":"object","additionalProperties":False,"required":[str(c) for c in ids],"properties":{str(c):item for c in ids}}}}}}
        content=[{'type':'text','text':text_a}]+[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode(),'detail':'high'}} for p in imgs]+[{'type':'text','text':text_b}]
        r=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=5000,response_format=schema,messages=[{'role':'user','content':content}])
        d=json.loads(r.choices[0].message.content)
        json.dump(dict(entity=e,interval=iv,candidate_ids=ids,images=[p.name for p in imgs],prompt=text,response=d,usage=r.usage.model_dump()),open(target,'w'),ensure_ascii=False,indent=2)
        sc=[v['score'] for v in d['channel_scores'].values()]
        print(e,'scored',len(sc),'/',len(ids),'distinct',len(set(sc)),'anomaly',sum(v['is_anomaly'] for v in d['channel_scores'].values()),flush=True)

if __name__=='__main__': main('--dry' in sys.argv)
