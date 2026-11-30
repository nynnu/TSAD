# Train 채널 간 관계 점검

## 분석 방법

- SMD train만 사용했다. test와 GT 라벨을 읽지 않았다.
- Entity별로 1,440틱 단위의 완전한 일 사이클을 시간 순으로 나눴다. 앞 약 70% 일 사이클에서 관계를 찾고 뒤 30%에서 확인했다.
- 채널 값 자체가 아니라 1틱 변화량을 비교했다. 매일 Spearman 상관을 계산하고 ±5틱 시차를 탐색했다.
- 두 관점을 비교했다: 원 변화량 관계(raw), 앞쪽 train에서 배운 하루 위상별 중앙 패턴을 제거한 뒤의 변화량 관계(phase removed). fit day의 phase residual은 해당 날짜를 제외한 profile로 만들어 자기 자신의 값이 기준에 들어가는 것을 막았다.
- 안정 관계는 abs(rho)≥0.35인 fit day가 70% 이상이고, 방향이 75% 이상 일치하며, 대표 시차 ±1틱에 75% 이상 모이는 경우로 정의했다. 이는 탐색 기준이지 최종 Stage2 임계값은 아니다.
- holdout 재현은 fit에서 정한 방향·시차와 abs(rho)≥0.35가 holdout 일의 60% 이상에서 함께 맞는지로 요약했다.

## 결과 요약

- 28개 Entity에서 raw 관점의 fit 안정 쌍은 총 **1,646개**(Entity당 중앙값 54, 범위 31~107)였다.
- 하루 위상 패턴을 제거한 뒤에도 **1,608개**가 안정 관계로 남았다. 두 관점의 교집합은 1,605개로, raw 쌍의 대부분은 하루 모양만으로 설명되지 않았다.
- Raw 안정 쌍 중 **1,589/1,646 (96.5%)**는 보류 일의 60% 이상에서 같은 방향·시차로 재현됐다. Phase-removed 쌍은 **1,564/1,608 (97.3%)**였다.
- 대부분 동시 관계였다. raw 안정 쌍 1,646개 중 1,609개가 lag=0, 37개만 비영 시차였다. 같은 방향이 1,622개, 반대 방향이 24개였다.

## 예시

- `machine-1-3` channel 34와 35: fit 11일 모두 같은 방향·동시 변화, median abs(rho) 약 1.00. 뒤 5일에서도 관계 일치율 100%였고, 하루 위상 패턴을 제거해도 거의 같았다.
- `machine-3-11` channel 18과 25: fit 기준에서는 channel 25가 channel 18보다 약 1틱 앞서고 변화 방향은 반대였다. fit median abs(rho)는 약 0.62, 뒤 6일 관계 일치율은 100%였다.

두 예시는 train의 관측 관계만 보여준다. 센서 역할이나 인과관계를 뜻하지 않는다. 최대 탐색 시차가 ±5틱이므로 그보다 긴 지연은 평가하지 않았다.

## 파일

- `train_channel_pair_relations.csv`: Entity별 전체 19,684 채널 쌍, raw/phase-removed fit 및 holdout 근거
- `train_channel_relation_summary.csv`: Entity별 안정 쌍 수와 holdout 재현 요약
- `train_channel_relation_method.json`: 세부 정의와 임계값
- `analyze_train_channel_relations.py`: 재현 스크립트
