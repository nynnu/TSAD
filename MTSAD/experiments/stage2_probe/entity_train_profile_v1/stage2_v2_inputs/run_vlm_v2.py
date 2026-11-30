"""Stage2 v2 파일럿: 채널표 + (test 흔들림, 평평 라벨) 두 칸 추가, 관계 정보는 ① 그룹 요약 ② 없음. GT 미사용."""
import sys, json, base64
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent; BASE=HERE.parent; sys.path.insert(0,str(BASE))
from run_vlm_three_pilots import PILOTS, IMAGES, make_text, profiles, channels  # .env 로드
from run_vlm_three_pilots_continuous import schema_for
from openai import OpenAI
client=OpenAI(max_retries=4,timeout=300)
feat=pd.read_csv(HERE/'channel_extra_features.csv'); groups=pd.read_csv(HERE/'group_summary.csv')

def status_of(e,ch):
    rate=float(profiles[(profiles.entity==e)&(profiles.channel==ch)].iloc[0].cal_fraction_outside_fit_q05_q95)
    return rate,('안정' if rate<=.15 else ('주의' if rate<=.25 else '낮음'))

def build_text(e,iv,version):
    lines=make_text(e,iv).splitlines()
    rel0=lines.index('# 채널쌍 관계표'); info0=lines.index('# 구간 정보')
    table=lines[:rel0]; tail=lines[info0:]
    f=feat[(feat.entity==e)&(feat.interval==iv)].set_index('channel')
    table[2]+='test 흔들림/train 평균 변화량|평평 채널 라벨|'; table[3]+='---:|---|'
    for k in range(4,len(table)):
        if not table[k].startswith('|'): continue
        z=f.loc[int(table[k].split('|')[1])]
        if z.train_flat: table[k]+=f'—|train 평평 → test {z.flat_label} (최대 높이 {z.flat_height:.2f}, 연속 {int(z.flat_run)}틱)|'
        else: table[k]+=f'{z.wiggle_ratio:.1f}배|—|'
    table.insert(2,'test 흔들림 = 후보 구간의 평균 |한 틱 변화| ÷ train 앞쪽의 평균 |한 틱 변화| (1배=평소 수준). 평평 채널 = train 한 틱 변화 q99가 0인 채널로, 비율 대신 train 고정값에서 test가 벗어난 최대 높이(0–1 정규화 단위)와 0.05 이상 벗어난 최장 연속 틱으로 표시.')
    out=table
    if version=='group':
        g=groups[(groups.entity==e)&(groups.interval==iv)]
        out+=['# 채널 그룹 요약','그룹 = train에서 변화량이 안정적으로 함께 움직인 후보 채널 묶음. "변함"은 각 채널이 자기 train 기준 대비 변했다는 뜻(채널별 판정). "train 관계와 어긋남"은 test 후보 구간에서 그룹 안 채널끼리 train 때 방향·강도로 함께 움직이지 않았다는 뜻. 그룹 요약은 채널표에서 계산한 것이므로 독립 증거로 중복 계산하지 마세요.']
        for z in g[g['size']>1].itertuples(): out.append(f'- 그룹 {{{z.members}}}: {z.summary}')
        out.append('- train에서 안정 관계가 확인된 상대가 없는 단독 채널: '+', '.join(g[g['size']==1].members.astype(str)))
        out.append('')
    out+=tail
    text='\n'.join(out)
    ids=sorted(channels[(channels.entity==e)&(channels.interval==iv)].channel.astype(int))
    text+='\n\n# 기준 신뢰도 (train 점검 구간으로 산정)\n'+'\n'.join(f'ch{ch}: train 뒤쪽 범위 이탈률 {status_of(e,ch)[0]:.1%} → 기준 신뢰도 {status_of(e,ch)[1]}' for ch in ids)
    step2=('2. 그룹 요약에서 함께 움직이는 채널 묶음이 test에서 같이 변했는지, 일부만 변했는지, train 관계와 어긋났는지 확인합니다. 관계 어긋남 하나만으로 이상을 단정하지 마세요.\n' if version=='group' else '')
    n=3 if version=='group' else 2
    text+=f'''\n\n# 검토 지시\n당신은 다변량 시계열 이상 탐지 전문가입니다. 채널 역할과 원인은 추측하지 마세요.
채널표{'와 그룹 요약' if version=='group' else ''}을 먼저 읽고, 그다음 그래프에서 test의 실제 모양을 살펴 종합하세요. 초록 띠는 train q05–q95이며 표와 같은 원래 값 단위입니다. 수치와 그래프는 같은 test 자료의 두 표현이므로 중복 근거로 세지 마세요.

모든 후보 채널을 빠짐없이 평가해야 합니다. 누락을 막기 위해 JSON 출력 구조에 후보 ID 전체를 필수 키로 지정했습니다. 채널을 묶어 생략하지 마세요. 근거가 부족해도 해당 채널 키를 채우고 판단을 보수적으로 하세요. 점수는 모든 평가가 끝난 뒤 마지막에 매기고, 모델이 순위 목록을 직접 만들지 않습니다.

train 기준 신뢰도는 위에 제공된 상태를 그대로 반영하세요. 기준이 '낮음'인 채널은 test 이탈 수치가 크더라도 확신도를 '높음'으로 줄 수 없습니다. '주의'도 확신도는 최대 '보통'입니다. train 기준 신뢰도와 이상 의심 정도를 혼동하지 마세요.

평가 순서를 지키세요.
1. 채널표에서 train 기준의 안정성과 각 test 후보의 변화(범위 이탈, 급변, 흔들림, 평평 채널 라벨)를 확인합니다.
{step2}{n}. 그래프에서 후보 채널 전체의 test 모양을 확인합니다. 표와 그래프는 같은 test 자료의 두 표현이므로 중복 근거로 세지 않습니다.
{n+1}. 위 검토를 모두 마친 다음, 각 후보 채널에 점수를 매깁니다. 후보 ID마다 점수 객체를 정확히 하나씩 채우고, 점수에서 순위는 후처리로 계산합니다.

모든 평가를 마친 뒤 각 후보의 검토 우선순위를 0–100 사이 정수로 매기세요. 점수는 이상 확률이 아닙니다. 0은 우선 검토할 이상 신호가 거의 없다는 뜻이고, 100은 강한 검토 근거가 있다는 뜻입니다. 앞서 확인한 변화의 크기·급격함·지속성·train 기준의 신뢰도를 종합하세요. 근거가 비슷하면 점수도 비슷하거나 같게 주세요. 모든 후보를 한 번씩 포함하고, 순위는 점수에서 계산합니다.

후보 채널 ID: {ids}'''
    return text,ids

def main(dry=False):
    for version in ('group','norel'):
        out=HERE/f'vlm_results_{version}'; out.mkdir(exist_ok=True)
        for e,iv in PILOTS:
            text,ids=build_text(e,iv,version)
            (out/f'{e}_iv{iv}_prompt.txt').write_text(text)
            target=out/f'{e}_iv{iv}.json'
            if dry or target.exists(): continue
            img=IMAGES[(e,iv)]
            content=[{'type':'text','text':text},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(img.read_bytes()).decode(),'detail':'high'}}]
            resp=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=8000,response_format=schema_for(ids),messages=[{'role':'user','content':content}])
            data=json.loads(resp.choices[0].message.content)
            for ch in ids:
                st=status_of(e,ch)[1]; data['channel_assessments'][str(ch)]['baseline_reliability']=st
                for o in (data['channel_assessments'][str(ch)],data['channel_scores'][str(ch)]):
                    if st=='낮음': o['confidence']='낮음'
                    elif st=='주의' and o['confidence']=='높음': o['confidence']='보통'
            target.write_text(json.dumps(dict(entity=e,interval=iv,model='gpt-4o',version=version,candidate_ids=ids,response=data,
                usage=resp.usage.model_dump() if resp.usage else None),ensure_ascii=False,indent=2))
            print(version,e,'scored',len(data['channel_scores']),'/',len(ids),flush=True)

if __name__=='__main__': main(dry='--dry' in sys.argv)
