"""Strict-coverage GPT-4o pilot: channel IDs are required JSON object keys."""
from pathlib import Path
import base64, json
from openai import OpenAI
from run_vlm_three_pilots import HERE, ROOT, PILOTS, IMAGES, channels, profiles, pairs, make_text

OUT=HERE/'vlm_three_pilot_results_scored'; OUT.mkdir(exist_ok=True)
client=OpenAI(max_retries=4,timeout=300)

def schema_for(ids):
    assessment={"type":"object","additionalProperties":False,"required":["baseline_reliability","table_evidence","graph_evidence","confidence"],"properties":{
        "baseline_reliability":{"type":"string","enum":["안정","주의","낮음"]},
        "table_evidence":{"type":"string"},"graph_evidence":{"type":"string"},
        "confidence":{"type":"string","enum":["높음","보통","낮음"]}}}
    priority={"type":"object","additionalProperties":False,"required":["score","reason","confidence"],"properties":{
        "score":{"type":"integer","minimum":0,"maximum":100},"reason":{"type":"string"},
        "confidence":{"type":"string","enum":["높음","보통","낮음"]}}}
    pair={"type":"object","additionalProperties":False,"required":["channels","train_relation","test_interpretation","graph_evidence","confidence"],"properties":{
        "channels":{"type":"array","items":{"type":"integer","enum":ids},"minItems":2,"maxItems":2},
        "train_relation":{"type":"string"},"test_interpretation":{"type":"string"},
        "graph_evidence":{"type":"string"},"confidence":{"type":"string","enum":["높음","보통","낮음"]}}}
    return {"type":"json_schema","json_schema":{"name":"stage2_pilot_review","strict":True,"schema":{
        "type":"object","additionalProperties":False,
        "required":["initial_table_cues","channel_assessments","relation_findings","uncertainties","channel_scores"],
        "properties":{
            "initial_table_cues":{"type":"array","items":{"type":"string"}},
            "channel_assessments":{"type":"object","additionalProperties":False,"required":[str(i) for i in ids],"properties":{str(i):assessment for i in ids}},
            "relation_findings":{"type":"array","items":pair,"maxItems":8},
            "uncertainties":{"type":"array","items":{"type":"string"}},
            "channel_scores":{"type":"object","additionalProperties":False,"required":[str(i) for i in ids],"properties":{str(i):priority for i in ids}}
        }}}}

def main():
  for entity,interval in PILOTS:
    target=OUT/f'{entity}_iv{interval}.json'
    if target.exists(): print('exists; skip',target.name,flush=True); continue
    subset=channels[(channels.entity==entity)&(channels.interval==interval)]
    ids=sorted(subset.channel.astype(int).tolist())
    text=make_text(entity,interval)
    statuses=[]
    for ch in ids:
      p=profiles[(profiles.entity==entity)&(profiles.channel==ch)].iloc[0]
      rate=float(p.cal_fraction_outside_fit_q05_q95)
      status='안정' if rate<=.15 else ('주의' if rate<=.25 else '낮음')
      statuses.append(f'ch{ch}: train 뒤쪽 범위 이탈률 {rate:.1%} → 기준 신뢰도 {status}')
    text+='\n\n# 기준 신뢰도 (train 점검 구간으로 산정)\n'+'\n'.join(statuses)
    text+=f'''\n\n# 검토 지시\n당신은 다변량 시계열 이상 탐지 전문가입니다. 채널 역할과 원인은 추측하지 마세요.
채널표와 관계표를 먼저 읽고, 그다음 그래프에서 test의 실제 모양을 살펴 종합하세요. 초록 띠는 train q05–q95이며 표와 같은 원래 값 단위입니다. 수치와 그래프는 같은 test 자료의 두 표현이므로 중복 근거로 세지 마세요.

모든 후보 채널을 빠짐없이 평가해야 합니다. 누락을 막기 위해 JSON 출력 구조에 후보 ID 전체를 필수 키로 지정했습니다. 채널을 묶어 생략하지 마세요. 근거가 부족해도 해당 채널 키를 채우고 판단을 보수적으로 하세요. 점수는 모든 평가가 끝난 뒤 마지막에 매기고, 모델이 순위 목록을 직접 만들지 않습니다.

train 기준 신뢰도는 위에 제공된 상태를 그대로 반영하세요. 기준이 '낮음'인 채널은 test 이탈 수치가 크더라도 확신도를 '높음'으로 줄 수 없습니다. '주의'도 확신도는 최대 '보통'입니다. train 기준 신뢰도와 이상 의심 정도를 혼동하지 마세요.

평가 순서를 지키세요.
1. 채널표에서 train 기준의 안정성과 각 test 후보의 변화를 확인합니다.
2. 관계표에서 실제로 제시된 채널쌍의 train 관계와 test 관계 변화를 확인합니다. 관계 이탈 하나만으로 이상을 단정하지 말고 여러 채널의 공동 변화를 구분합니다.
3. 그래프에서 후보 채널 전체의 test 모양을 확인합니다. 표와 그래프는 같은 test 자료의 두 표현이므로 중복 근거로 세지 않습니다.
4. 위 검토를 모두 마친 다음, 각 후보 채널에 점수를 매깁니다. 후보 ID마다 점수 객체를 정확히 하나씩 채우고, 점수에서 순위는 후처리로 계산합니다.

점수는 이상 확률이나 확신도가 아니라 0–100의 상대적 검토 우선순위입니다. 기준점은 0=뚜렷한 이상 신호 없음, 25=약하거나 고립된 단서, 50=중간 또는 해석이 엇갈리는 단서, 75=강하고 그래프에서도 확인되는 변화, 100=이 구간에서 가장 강하고 일관된 변화입니다. 중간 점수도 사용할 수 있습니다. 근거가 비슷하면 점수도 비슷하게, 구분할 근거가 없으면 동점으로 주세요. train 기준이 불안정하면 그 점을 확신도에 반영하되, 큰 test 변화 자체를 숨기지는 마세요. 관계 이탈만으로 높은 점수를 주지 마세요.

후보 채널 ID: {ids}'''
    image=IMAGES[(entity,interval)]
    content=[{'type':'text','text':text},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode(),'detail':'high'}}]
    resp=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=8000,
      response_format=schema_for(ids),messages=[{'role':'user','content':content}])
    data=json.loads(resp.choices[0].message.content)
    # Enforce the train-baseline confidence cap before surfacing the output.
    computed_status={}
    for ch in ids:
      key=str(ch)
      p=profiles[(profiles.entity==entity)&(profiles.channel==ch)].iloc[0]
      rate=float(p.cal_fraction_outside_fit_q05_q95)
      status='안정' if rate<=.15 else ('주의' if rate<=.25 else '낮음')
      computed_status[key]=status
      data['channel_assessments'][key]['baseline_reliability']=status
      for obj in (data['channel_assessments'][key],data['channel_scores'][key]):
        conf=obj['confidence']
        if status=='낮음': obj['confidence']='낮음'
        elif status=='주의' and conf=='높음': obj['confidence']='보통'
    ordered=sorted(ids,key=lambda ch:(-data['channel_scores'][str(ch)]['score'],ch))
    rank=[]; previous_score=None; current_rank=0
    for position,ch in enumerate(ordered,1):
      score=data['channel_scores'][str(ch)]['score']
      if score!=previous_score: current_rank=position
      rank.append({'rank':current_rank,'channel':ch,'score':score})
      previous_score=score
    record={'entity':entity,'interval':interval,'model':'gpt-4o','prompt_version':'all_candidates_score_last_0_100_v1','candidate_ids':ids,'candidate_count':len(ids),
      'relation_rows_in_input':len(pairs[(pairs.entity==entity)&(pairs.interval==interval)]),
      'image':image.name,'response':data,'derived_ranking':rank,'computed_baseline_reliability':computed_status,
      'usage':resp.usage.model_dump() if resp.usage else None}
    target.write_text(json.dumps(record,ensure_ascii=False,indent=2))
    assessed=set(map(int,data['channel_assessments'].keys())); scored=set(map(int,data['channel_scores'].keys()))
    print(entity,interval,'assessed',len(assessed),'scored',len(scored),'expected',len(ids),'complete',assessed==set(ids) and scored==set(ids),'relations',len(data['relation_findings']),flush=True)

if __name__=='__main__': main()
