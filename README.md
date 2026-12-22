# Zero-shot 다변량 시계열 이상탐지: 그림으로 보는 이상 구간과 이상 채널

> 한양대학교 졸업프로젝트 (2026) · 팀: 김나영, 김나연

**[최종 논문 PDF](docs/final/paper.pdf) · [최종 포스터 PDF](docs/final/poster.pdf)**

서버의 여러 지표를 동시에 관찰할 때, **언제 이상이 발생했고 어느 채널을 먼저 점검해야 할까?**
이 프로젝트는 시계열 그래프에서 이상 구간을 찾고, 각 구간에서 이상 징후가 뚜렷한 채널을 순위로 제시합니다.

## 최종 연구 방법

```mermaid
flowchart LR
    A["다변량 시계열"] --> B["Stage 1<br/>DINOv2로 이상 구간 탐지"]
    B --> C["이상 구간의 시작·종료 시점"]
    C --> D["Stage 2<br/>통계 점수와 VLM 판단 결합"]
    D --> E["구간별 이상 채널 순위"]
```

1. **이상 구간 탐지** — 채널별 시계열을 224시점씩 잘라 선 그래프로 그립니다. 가중치를 고정한 DINOv2에서 급격한 변화와 높이 정보를 읽고, 다른 구간과 시각적으로 얼마나 다른지도 측정합니다. 두 점수를 결합해 이상 구간을 찾습니다.
2. **이상 채널 식별** — Stage 1에서 구간 경계만 전달받습니다. 해당 구간과 전후 맥락을 보여 주는 그래프를 비전 언어 모델(VLM)이 분석합니다. 모델의 판단과 채널별 robust z-score의 최댓값을 결합해 순위를 정합니다.

## 최종 논문 결과

이상 구간 탐지 성능(VUS-PR)은 **SMD 0.540**, **ASD 0.596**이었습니다.
채널 식별 실험에서는 통계 점수와 VLM을 결합했을 때 통계 단독 대비 HR@100이 **0.067** 높아졌습니다.

| 채널 순위 산정 방법 | HR@100 | HR@150 | NDCG@5 |
|---|---:|---:|---:|
| Robust z-score | 0.681 | 0.818 | 0.786 |
| VLM | 0.704 | 0.847 | 0.748 |
| **통계 + VLM** | **0.748** | **0.858** | **0.837** |

- **평가 범위** — 채널 순위는 SMD 서버 17대의 139개 이벤트에서 평가했습니다. Stage 1이 탐지한 구간 안의 정답 시점 7,630개만 포함하므로 탐지 단계에서 놓친 이벤트는 표에 반영되지 않습니다.
- **Zero-shot 적용 범위** — Stage 1의 일부 판별기는 SMD 정상 구간에 합성한 이상 신호로 학습했습니다. SMD와 ASD의 결과를 확인한 뒤 점수 결합 방식도 선택했습니다. 새로운 데이터에서의 일반화 성능은 추가 검증이 필요합니다.

## 초기 실험과 실행 방법

아래 그림과 `main` 브랜치의 실행 예시는 초기 실험을 보여 줍니다. 최종 방법과 평가 조건은 [논문](docs/final/paper.pdf)을 참고하세요.
초기 실험은 단변량 시계열을 다루는 [VLM4TS](https://arxiv.org/abs/2506.06836)를 다변량 시계열과 채널 단위 판단으로 확장했습니다.

### 초기 Stage 2 입력 예시

![Stage2 입력 예시 (SMD machine-1-1)](assets/example_machine-1-1.png)

SMD machine-1-1, Stage1이 찾은 구간 [3920, 3934] (주황색).
- **위:** 38채널 전체 heatmap. 왼쪽 빨간 띠는 Stage1이 고른 채널 후보입니다.
- **아래:** 후보 채널을 원래 창(왼쪽)과 확대(오른쪽)로 그린 그림입니다. 여러 채널에서 같은 시점에 튐이 함께 보입니다.

### 초기 Stage 1 성능 (SMD 28대)

정답 라벨 없이 고정 threshold로 잘랐을 때의 값입니다.

| 지표 | 우리 (Stage1) | 참고 (논문 값) |
|---|---|---|
| 이상 구간 event Precision / Recall | 0.392 / 0.875 | – |
| AUC-ROC | 0.874 | OracleAD 0.836 |
| VUS-PR | 0.519 | OracleAD 0.475 |
| Aff-F1 | 0.844 | OracleAD 0.847 |
| point-wise F1 | 0.356 | OracleAD 0.430 |
| HitRate@100% (채널) | 0.722 | OmniAnomaly 0.800 |

- event Precision / Recall은 [`stage1_final/`](MTSAD/experiments/stage1_final/)의 `evaluate.py` 값입니다(후보 구간 829개). 나머지 지표는 machine마다 계산해 평균을 냈습니다.
- 논문 값은 논문에 적힌 수치입니다. OracleAD는 코드가 공개되지 않아 직접 돌리지 못했습니다.

자세한 채점 방식과 SOTA 비교: [`MTSAD/experiments/sota_comparison/`](MTSAD/experiments/sota_comparison/)

### 초기 채널 필터링 실험의 한계

점수만 올리는 대신 실패 사례를 그림으로 직접 보며 원인을 찾았습니다.

- **VLM이 분명한 이상을 놓치는 경우:** 한눈에 이상인데도 "train과 유사함"이라며 놓치는 경우가 있었습니다. 원인 후보로 한 장에 채널이 많은 것, 줄마다 눈금이 다른 것(눈금 착시)을 검토했습니다.
- **Stage2가 정답 채널도 버림:** Stage2는 후보 채널을 줄이면서 오탐을 많이 걸러냈지만(남긴 비율 31%), 정답 채널도 34%를 버렸습니다. 이 실험에서는 Stage 1 점수로 매긴 순위가 더 정확했습니다.
- **라벨 점검:** SMD 정답 라벨에는 train에도 있는 사건, 같은 사건에 다른 라벨, 크게 튀었는데 빠진 채널이 섞여 있었습니다. 정답 채널의 약 29%는 train과 어떻게 비교해도 구별되지 않아, 평가에서 따로 떼어 볼 필요가 있다고 봅니다.

### 초기 Stage 1 실행 방법

```bash
cd MTSAD/experiments/stage1_final
pip install numpy scipy scikit-learn pillow torch torchvision
python stage1.py --data ../../mv_data/SMD --out output     # SMD 28대 전부
python evaluate.py --data ../../mv_data/SMD --out output   # 성능 확인
```

저장소에는 SMD 데이터 일부만 들어 있습니다. 실행하려면 [OmniAnomaly 저장소](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset)에서 SMD를 받아 `MTSAD/mv_data/SMD/` 아래에 `train/`, `test/`, `test_label/`, `interpretation_label/`로 넣어 주세요.
DINOv2(ViT-B/14)는 처음 실행할 때 torch hub에서 내려받습니다. 자세한 옵션과 출력 형식은 [`stage1_final/README.md`](MTSAD/experiments/stage1_final/README.md)에 있습니다.

## 폴더 안내

| 폴더 | 내용 |
|---|---|
| [`docs/final/`](docs/final/) | 최종 논문과 포스터 PDF |
| [`MTSAD/experiments/stage1_final/`](MTSAD/experiments/stage1_final/) | 초기 Stage 1 구현 (실행법·출력 형식은 폴더 README) |
| [`MTSAD/experiments/stage2_link/`](MTSAD/experiments/stage2_link/) | Stage1 → Stage2 연결, VLM 채널 판정 |
| [`MTSAD/experiments/stage2_probe/`](MTSAD/experiments/stage2_probe/) | GT 채널 특징 분석, VLM 입력 그림·프롬프트 단계별 실험 |
| [`MTSAD/experiments/sota_comparison/`](MTSAD/experiments/sota_comparison/) | SOTA와 같은 지표로 채점 (SMD 28 / ASD 12) |
| [`MTSAD/sanity/`](MTSAD/sanity/) | 초기 검증: GPT-4o가 그림에서 채널 관계를 읽을 수 있는가 (가짜 데이터) |
| `MTSAD/experiments/` 의 주차별 폴더 | 탐색 단계 실험 기록 (20주차, 24~26주차, 10월 분석) |

## 팀

김나영, 김나연 두 명이 전 과정을 함께 진행했습니다.
매주 실험 결과를 함께 검토하며 서로 피드백하고, 부족한 부분을 보완해 나갔습니다.

## 데이터

- SMD (Server Machine Dataset, OmniAnomaly KDD 2019), ASD (InterFusion KDD 2021)
