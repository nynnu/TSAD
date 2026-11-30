"""v2 그룹 요약 + 새 그림(images_grid8, 여러 장). 텍스트는 run_vlm_v2.build_text('group') 그대로 + 그림 안내 한 줄. GT 미사용."""
import json, base64
from pathlib import Path
from run_vlm_v2 import build_text, status_of, client, schema_for, PILOTS
HERE=Path(__file__).resolve().parent; OUT=HERE/'vlm_results_group_grid8'; OUT.mkdir(exist_ok=True)
for e,iv in PILOTS:
    target=OUT/f'{e}_iv{iv}.json'
    if target.exists(): continue
    text,ids=build_text(e,iv,'group')
    imgs=sorted((HERE/'images_grid8').glob(f'{e}_iv{iv}_p*.png'),key=lambda p:int(p.stem.split('_p')[-1]))
    text=text.replace('# 검토 지시',f'# 그래프 안내\n그래프는 {len(imgs)}장이며 각 패널이 후보 채널 하나입니다(패널 제목=채널 번호). 모든 장의 모든 패널을 확인하세요. 장 배치는 순위나 이상 여부와 무관합니다.\n\n# 검토 지시',1)
    (OUT/f'{e}_iv{iv}_prompt.txt').write_text(text)
    content=[{'type':'text','text':text}]+[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode(),'detail':'high'}} for p in imgs]
    resp=client.chat.completions.create(model='gpt-4o',temperature=0,max_tokens=8000,response_format=schema_for(ids),messages=[{'role':'user','content':content}])
    data=json.loads(resp.choices[0].message.content)
    for ch in ids:
        st=status_of(e,ch)[1]; data['channel_assessments'][str(ch)]['baseline_reliability']=st
        for o in (data['channel_assessments'][str(ch)],data['channel_scores'][str(ch)]):
            if st=='낮음': o['confidence']='낮음'
            elif st=='주의' and o['confidence']=='높음': o['confidence']='보통'
    target.write_text(json.dumps(dict(entity=e,interval=iv,model='gpt-4o',version='group_grid8',images=[p.name for p in imgs],candidate_ids=ids,response=data,
        usage=resp.usage.model_dump() if resp.usage else None),ensure_ascii=False,indent=2))
    print(e,'images',len(imgs),'scored',len(data['channel_scores']),'/',len(ids),flush=True)
