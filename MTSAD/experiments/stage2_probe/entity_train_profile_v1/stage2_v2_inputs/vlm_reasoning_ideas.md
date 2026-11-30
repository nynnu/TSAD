# Stage2: VLM이 답변·추론을 잘하게 하는 방안 (아이디어, 2026-11-25)

모두 가능성 수준의 아이디어. 논문 내용은 초록·검색 요약 기준이고 본문 수치는 확인하지 않았음.

## 1. 지금까지 본 문제 (세 구간 파일럿)

| # | 관찰 | 예 |
|---|---|---|
| F1 | 채널이 많으면 문장이 틀처럼 복사됨 | 2-6 1쪽 8채널: "0.3→0.5, 초록 띠 중간에서 위쪽" 반복 |
| F2 | 그림에서 값(세로축)을 실제로 안 읽음 | 변화 전 수준 8개 모두 0.3 (실제 0.20–0.51) |
| F3 | 텍스트 라벨을 그대로 판단으로 옮김 | "train 관계대로 같이 변함" → "기준 안 벗어남, 정상"으로 해석 (ch1, 자기 1턴 기술과 모순) |
| F4 | 점수가 몇 단계로 뭉침, 컷 경계가 5점 차 | 2-6: 65점 정상 2개 vs 60점 GT |
| F5 | 그래프 근거가 표 숫자 반복이라 검증 불가 | "test 구간 변동이 있음" |

## 2. 관련 연구에서 얻을 수 있는 단서

| 연구 | 내용(요약) | 우리 문제와 연결 |
|---|---|---|
| Chat BCG (arXiv 2407.12875), ChartVRBench (arXiv 2509.04457) | GPT-4o는 숫자 표기가 없는 차트에서 값 읽기 오류가 큼 | F2: 값 읽기는 VLM에 맡기지 말 것 |
| Visual Self-Refine (arXiv 2602.16455, ICLR 2026) | 모델이 읽은 값을 그림 위에 다시 겹쳐 보여주면 스스로 오류를 찾음 | F2/F5: 자기 기술을 그림에 대조시키는 검증 단계 |
| TAMA (arXiv 2411.02465) | 정상 구간 그림을 먼저 보여주고 "정상 패턴 기술"을 만든 뒤 test와 비교, 다중 스케일 자기 반성 | "원래 그럴 수 있다/아니다"를 그림으로 직접 비교 |
| VL-Time (arXiv 2411.06018), Plots unlock… (arXiv 2410.02637) | 그림 입력이 텍스트보다 추세 과제에 유리, 범례·시간 표기 같은 그림 요소가 성능에 영향 | 그림 설계 자체가 변수 |
| Prism (NeurIPS 2024), From Seeing to Thinking (arXiv 2605.20177) | 지각(보기)과 추론을 나누면 어느 쪽이 실패하는지 분리 가능, 성능 병목은 주로 지각 | 1턴(그림만)→2턴(표) 구조의 근거, 지각 단계를 더 작게 |
| TS-Debate (arXiv 2601.19151) | 그림·숫자·텍스트 담당을 나누고 숫자 주장은 코드 실행으로 검증 | 숫자는 코드가, 모양은 VLM이 (단, 후속 MAD-TS는 일관된 이득 없음 보고) |
| Likert or Not (arXiv 2505.19334), LLM-RankFusion (arXiv 2406.00231) | 점수형은 촘촘한 척도면 순위형과 격차 줄어듦. 쌍 비교는 위치 편향 → 순서 바꿔 평균 | F4: 점수 방식 개선 |
| Anomalies in MTS Benchmarks Are Mostly Univariate (arXiv 2606.02670) | SMD 이상 구간의 단변량 비율 중앙값 0.77, 채널 간 관계 파괴는 단변량 이탈 없이 거의 안 나옴 | 관계 정보의 추가 가치가 제한적일 수 있음 → 관계는 짧고 중립적으로 |

## 3. 방안 (우선순위 순 제안)

### A. 정상 기준을 "그림으로" 보여주기 (TAMA 방식)
- 각 채널 패널에 같은 채널의 train 구간(예: 같은 하루 시각대의 과거 하루) 을 옆에 붙이거나 회색으로 겹침.
- VLM은 "train에서도 이런 모양이 있었나"를 그림끼리 비교 → 사용자가 원한 "원래 그럴 수 있다/아니다" 판단을 표 숫자 없이 직접.
- 31주차 계획("같은 시계열의 정상 구간과 후보를 한 화면에서 상대 비교")과 같은 방향.

### B. 역할 분담: 숫자는 코드, 모양은 VLM (F2, F5)
- 수준·폭·시작 시점 같은 값은 코드가 계산해 패널 안에 작은 글씨로 표기하거나 표로 줌.
- VLM에게는 모양(spike, 진동, trend, 수준 이동, 솟았다 복귀 등)과 train 그림과의 차이만 묻기.
- 선택: VLM 기술을 코드 값과 자동 대조해 어긋나면 "그림 다시 보기" 1회 (Visual Self-Refine 아이디어).

### C. 지각 단위를 더 작게 (F1)
- 1턴(그림만) 호출을 채널 1–2개 단위로. 8채널 한 장에서도 복사가 남았음.
- 비용: 구간당 20–30회 → 지각 단계만 저렴한 모델로 시험해볼 수도 있음.

### D. 텍스트 라벨은 사실만, 평가어 빼기 (F3)
- "train 관계대로 같이 변함" 대신 "세 채널 모두 각자 train 범위를 벗어남. 서로의 변화 방향은 train 때와 같음" 처럼 사실 두 개로 분리.
- SMD는 이상이 대부분 단변량이라는 보고가 있어, 관계 정보는 보조로만.

### E. 점수는 VLM 판단에서 코드가 계산하거나, 컷 근처만 비교 (F4)
- E1: VLM은 채널별로 "train 대비 처음 보는 모양인가(예/아니오/애매)" 같은 범주만, 점수는 코드가 합산.
- E2: 1차 점수 후 컷 경계 ±3개 채널만 쌍 비교(두 패널 나란히, 순서 바꿔 2번) 로 재정렬.

## 4. 바로 해볼 수 있는 작은 시험 후보
- 2-6 1쪽 8채널 그대로, A + B + C 조합: 채널 1개씩, "train 같은 시각대 하루 + test 구간" 나란히 그림, 숫자는 패널에 표기, 질문은 자유 기술 + "train 그림에서 본 적 있는 모양인가".
- 확인할 것: 문장 복사가 사라지는지, ch1(GT)과 ch3(정상)을 다르게 판단하는지.

## 출처
- https://arxiv.org/abs/2502.17812 (VisualTimeAnomaly, WWW'26)
- https://arxiv.org/abs/2411.02465 (TAMA)
- https://arxiv.org/html/2411.06018 (VL-Time)
- https://arxiv.org/html/2410.02637 (Plots unlock time-series understanding)
- https://arxiv.org/abs/2601.19151 (TS-Debate)
- https://arxiv.org/html/2407.12875v1 (Chat BCG)
- https://arxiv.org/html/2509.04457v2 (Do MLLMs Really Understand the Charts? / ChartVRBench)
- https://arxiv.org/html/2602.16455 (Visual Self-Refine)
- https://arxiv.org/abs/2605.20177 (From Seeing to Thinking)
- https://proceedings.neurips.cc/paper_files/paper/2024/file/cac9e747a1d480c78312226959566cef-Paper-Conference.pdf (Prism)
- https://arxiv.org/html/2505.19334v1 (Likert or Not)
- https://arxiv.org/pdf/2406.00231 (LLM-RankFusion)
- https://arxiv.org/abs/2606.02670 (Anomalies in MTS Benchmarks Are Mostly Univariate)
- https://arxiv.org/abs/2507.15066 (Time-RA), https://arxiv.org/pdf/2509.24378 (AXIS)
