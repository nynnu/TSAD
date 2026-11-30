"""Call GPT-4o on three fixed Stage1-only pilot intervals (no labels in prompt)."""
from pathlib import Path
import base64, json, os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PILOTS=[('machine-2-6',26),('machine-2-7',23),('machine-3-10',18)]
IMAGES={
 ('machine-2-6',26): HERE/'examples/vlm_example_machine-2-6_iv26.png',
 ('machine-2-7',23): HERE/'examples/vlm_example_machine-2-7_iv23.png',
 ('machine-3-10',18): HERE/'examples/vlm_example_machine-3-10_iv18.png',
}
OUT=HERE/'vlm_three_pilot_results_v2'; OUT.mkdir(exist_ok=True)
load_dotenv(ROOT/'.env',override=True)
channels=pd.read_csv(HERE/'stage1_test_combined_evidence_pre_gt.csv')
profiles=pd.read_csv(HERE/'channel_profiles.csv')
pairs=pd.read_csv(HERE/'pilot_pairwise_relation_evidence.csv')
client=OpenAI(api_key=os.environ['OPENAI_API_KEY'],max_retries=4,timeout=300)

PROMPT='''당신은 다변량 시계열 이상 탐지 전문가입니다.

입력 순서는 채널표, 채널쌍 관계표, 그래프입니다.
채널 번호는 데이터 인덱스이며 실제 측정 역할은 알려져 있지 않습니다.
train 통계는 정답 라벨이 아니라 test를 비교하기 위한 과거 기준입니다.

다음 순서로 검토하세요.
1. 채널표에서 train 기준의 범위, 변화량, 뒤쪽 train에서의 안정성과 test 후보의 변화 수치를 읽고 먼저 볼 채널 단서를 정하세요.
   train q05–q95 범위는 중앙 90% 범위이므로 뒤쪽 train 범위 이탈률 약 10%는 기준 기대치입니다. 15–25%면 주의, 25%를 넘으면 해당 채널의 train 범위 기준 신뢰도를 낮게 보세요. 이 기준이 불안정한 채널은 test 이탈 수치가 커도 확신도를 높음으로 주지 마세요.
2. 관계표에서 채널쌍별 train 방향·시차·강도·유지율과 test 후보의 관계 이탈을 읽으세요. 관계 이탈은 이상 확정이 아니며, 함께 움직이는 그룹 변화와 구분하세요.
3. 그래프를 보고 Stage1 후보 채널 전체를 확인하세요. 표에서 눈에 띈 단서뿐 아니라 표에서 두드러지지 않은 변화도 살펴보세요. 각 패널의 세로축은 채널표와 같은 원래 값 단위이고, 초록색은 train q05–q95, 주황색은 후보 구간입니다.
4. 표와 그래프를 종합하세요. 숫자와 그래프는 같은 test 구간을 설명하는 두 표현이므로 독립 증거처럼 중복 계산하지 마세요. 그래프 모양이 수치 해석을 지지하거나 수정하는 근거를 적으세요.
5. 먼저 아래 후보 목록의 모든 채널에 대해 한 행씩 평가를 완료하세요. 일부 상위 채널만 쓰거나 그룹으로 합치지 마세요. 표에 수치나 그래프 근거가 부족한 채널도 생략하지 말고 '근거 부족'으로 포함하세요.
6. 모든 채널 평가를 마친 다음에만 상대적 검토 우선순위와 점수를 정하세요. 점수 0–100은 이상 확률이 아닙니다. 근거가 비슷하면 같은 순위를 허용하세요. train 기준 신뢰도가 낮으면 confidence를 낮추고 점수에도 반영하세요.

채널의 역할, 변화 원인, 정답 라벨을 추측하지 마세요. 내부 사고과정은 출력하지 말고 아래 JSON 형식의 확인 가능한 근거만 반환하세요.
{
  "initial_table_cues": ["표에서 먼저 찾은 단서"],
  "visual_observations": ["그래프에서 확인한 채널·시점·모양"],
  "channel_assessments": [{"channel": 0, "train_baseline_reliability": "안정/주의/낮음", "table_evidence": "", "graph_evidence": "", "confidence": "높음/보통/낮음"}],
  "channel_ranking": [{"rank": 1, "channel": 0, "priority_score": 80, "reason": "표와 그래프를 함께 사용한 간결한 근거", "confidence": "높음/보통/낮음"}],
  "relation_findings": [{"channel_pair": [0, 1], "train_relation": "", "test_change": "", "graph_evidence": "", "confidence": "높음"}],
  "coverage_check": {"expected_ids": [{IDS}], "returned_assessment_ids": [], "returned_rank_ids": []},
  "uncertainties": ["기준 불안정, 표와 그래프 불일치, 해석 한계"]
}'''

def fnum(v, digits=3):
    return '—' if pd.isna(v) else f'{float(v):.{digits}f}'

def make_text(entity,interval):
    r=channels[(channels.entity==entity)&(channels.interval==interval)].copy()
    prof=profiles[profiles.entity==entity].set_index('channel')
    out=['# 채널표', 'train 기준: 앞쪽 train으로 계산. 뒤쪽 train 이탈률은 기준 안정성 점검. test 후보 값은 같은 채널의 train 기준과 비교한 값.',
         '|채널|train q05–q95|train 중앙값|train 변화량 q99|뒤쪽 train 범위 이탈률|test 후보 범위 이탈률|test 최장 이탈(틱)|test 최대 급변/train q99|',
         '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for z in r.itertuples(index=False):
        pr=prof.loc[int(z.channel)]
        out.append(f'|{int(z.channel)}|{fnum(z.fit_q05)}–{fnum(z.fit_q95)}|{fnum(z.fit_median)}|{fnum(z.fit_abs_step_q99)}|{100*float(pr.cal_fraction_outside_fit_q05_q95):.1f}%|{100*float(z.test_fraction_outside_fit_q05_q95):.1f}%|{int(z.test_longest_outside_run)}|{fnum(z.test_max_step_over_fit_q99)}|')
    rel=pairs[(pairs.entity==entity)&(pairs.interval==interval)]
    out+=['', '# 채널쌍 관계표', '방향은 train 변화량 관계, 시차 단위는 tick. 유지율은 뒤쪽 train에서 방향·시차 관계가 유지된 비율. test 이탈값은 해당 채널쌍 잔차의 보류 train q99 대비 값이며 확률이 아님.',
          '|채널쌍|train 방향|train 시차 (i가 j보다 먼저)|train 관계 강도|train 지지 일수|뒤쪽 train 유지율|test 최대 이탈/train q99|test q99 초과 비율|',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for z in rel.itertuples(index=False):
        direction='같은 방향' if z.train_relation=='same direction' else '반대 방향'
        out.append(f'|ch{z.channel_i}–ch{z.channel_j}|{direction}|{int(z.train_lag_i_leads_j)}|{fnum(z.train_abs_rho,2)}|{int(z.train_supported_days)}|{100*z.train_holdout_match_fraction:.0f}%|{fnum(z.candidate_max_residual_over_q99,1)}|{100*z.candidate_fraction_residual_over_q99:.1f}%|')
    out+=['', '# 구간 정보',f'Entity: {entity}; Stage1 interval #{interval}; test [{int(r.start.iloc[0])}, {int(r.end_exclusive.iloc[0])}); 후보 채널 {len(r)}개.']
    ids=', '.join(str(int(x)) for x in sorted(r.channel.astype(int).tolist()))
    out+=['',f'필수 후보 채널 번호 목록(각 채널 평가와 최종 순위에 모두 정확히 한 번씩 포함): {ids}',
          '요청된 후보 채널 수: '+str(len(r))]
    return '\n'.join(out)

def main():
    for entity,interval in PILOTS:
        target=OUT/f'{entity}_iv{interval}.json'
        if target.exists():
            print('exists; skip',target.name,flush=True); continue
        table=make_text(entity,interval)
        ids=channels[(channels.entity==entity)&(channels.interval==interval)].channel.astype(int).tolist()
        text=table+'\n\n'+PROMPT.replace('{IDS}',', '.join(str(x) for x in ids))
        image=IMAGES[(entity,interval)]
        content=[{'type':'text','text':text}, {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode(),'detail':'high'}}]
        response=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=5000,
            response_format={'type':'json_object'},messages=[{'role':'user','content':content}])
        result=json.loads(response.choices[0].message.content)
        record={'entity':entity,'interval':interval,'model':'gpt-4o','prompt_version':'table_then_graph_all_channels_reliability_v2',
                'input_image':image.name,'candidate_count':len(channels[(channels.entity==entity)&(channels.interval==interval)]),
                'relation_pair_count':len(pairs[(pairs.entity==entity)&(pairs.interval==interval)]),
                'response':result,'usage':response.usage.model_dump() if response.usage else None}
        target.write_text(json.dumps(record,ensure_ascii=False,indent=2))
        print(entity,interval,'channels ranked',len(result.get('channel_ranking',[])),'relations',len(result.get('relation_findings',[])),flush=True)

if __name__=='__main__': main()
