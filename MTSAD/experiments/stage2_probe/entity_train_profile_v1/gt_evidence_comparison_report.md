# Stage1 후보 근거와 GT의 사후 대조

## 해석 범위

- 모든 특징은 train 기준 및 Stage1 후보 구간만으로 먼저 결합해 `stage1_test_combined_evidence_pre_gt.csv`에 저장했다.
- 그 다음 SMD interpretation label을 읽어 후보의 채널별 GT 중첩을 표시했다. GT는 특징 산출이나 임계값 설정에 쓰지 않았다.
- GT 양성은 해당 Stage1 후보 [start,end)와 같은 채널의 라벨 구간이 1 tick 이상 겹치는 경우다. `gt_labeled_tick_fraction`은 후보 길이 중 라벨과 겹친 비율이다.
- 후보 구간 행은 겹칠 수 있고 Stage1이 만든 후보에 한정되므로 아래 AUC/중앙값은 설명적 비교다. 독립 샘플 성능이나 인과 증거로 해석하면 안 된다.

## GT 후보와 비GT 후보의 특징 비교

| 특징 | GT 중앙값 | 비GT 중앙값 | GT-비GT | AUC (높은 값=GT) |
|---|---:|---:|---:|---:|
| self_range_outside_fraction | 0.3571 | 0.1508 | 0.2063 | 0.589 |
| self_max_deviation_iqr | 11.2 | 3.325 | 7.876 | 0.663 |
| self_longest_outside_run | 7 | 2 | 5 | 0.656 |
| self_max_step_q99_ratio | 6.768 | 1.2 | 5.568 | 0.811 |
| daily_phase_max_surprise | 3.857 | 2.653 | 1.204 | 0.697 |
| daily_phase_fraction_p01 | 0.25 | 0.07143 | 0.1786 | 0.652 |
| daily_train_shape_repeatability | 0.6935 | 0.704 | -0.01054 | 0.494 |
| daily_vs_global_advantage | 0 | 0 | 0 | 0.466 |
| relation_break_max_q99 | 6.749 | 1.334 | 5.415 | 0.799 |
| relation_break_fraction | 0.1667 | 0.05357 | 0.1131 | 0.736 |
| group_shared_amp_q99 | 4.079 | 1.099 | 2.98 | 0.804 |
| group_off_axis_q99 | 5.253 | 1.154 | 4.1 | 0.818 |
| group_effective_channels | 5.232 | 4.602 | 0.6299 | 0.550 |
| group_support_ge2_fraction | 0.3571 | 0.2143 | 0.1429 | 0.700 |

## Entity 간 일관성

`gt_evidence_entity_macro_auc.csv`는 두 클래스가 모두 있는 Entity 안에서만 AUC를 계산한 뒤 Entity별로 평균한다. 특정 Entity가 샘플 수가 많아 전체 결과를 좌우하는 문제를 줄이는 기술 통계다. Entity 수가 28보다 적을 수 있고, 작은 수의 라벨 구간에 민감하다.
`gt_evidence_overlap_sensitivity.csv`는 라벨과 1 tick만 겹쳐도 양성으로 보는 기본 기준 외에, 후보 길이의 25%, 50%, 75% 초과가 라벨인 경우를 비교한다.

## 다음 해석 원칙

- self 특징은 채널 자신의 train 분포/변화량에서 얼마나 벗어났는지 설명한다.
- daily-phase 특징은 train에서 반복성이 확인된 채널에 한해 상대 위상 패턴과 맞지 않는 정도를 설명한다. timestamp가 없는 SMD에서 위상은 파일 첫 행 기준이다.
- relation-break는 train에서 안정적으로 관찰된 채널쌍 관계가 테스트 후보에서 어긋난 정도다. shared-amplitude는 여러 채널의 공동 이동 가능성, off-axis는 train의 공동 방향에서 벗어남을 뜻한다. PC 투영값만으로 그룹 이상을 선언하지 않고 동시 support/effective channel 수를 같이 본다.
- 의미/측정 역할은 관측값만으로 알 수 없으므로 VLM에는 원인 단정 대신 관찰 가능한 근거와 신뢰도를 전달한다.
