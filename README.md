# 다변량 시계열 이상 탐지와 이상 채널 식별

한양대학교 데이터사이언스학부 졸업 프로젝트 · 2026 · 김나영, 김나연

**[논문 PDF](docs/final/paper.pdf)　[포스터 PDF](docs/final/poster.pdf)　[실험 결과](results/)　[실행 가이드](docs/run.md)**

서버 지표 수십 개가 동시에 변할 때 **언제 이상이 시작됐고, 어떤 지표부터 점검해야 할까?** 시계열을 선 그래프로 변환해 이상 구간을 탐지하고, 구간마다 점검할 채널을 순위와 설명으로 제시한다.

## 연구 방법

```mermaid
flowchart LR
    A["다변량 시계열"] --> B["DINOv2 패치 특징"]
    B --> C["변화 폭과 높이"]
    B --> D["다른 구간과의 거리"]
    C --> E["이상 구간"]
    D --> E
    E --> F["통계 순위 + VLM 순위"]
    F --> G["채널별 순위와 설명"]
```

**[Stage 1 · 이상 구간 탐지](src/stage1.py)**

채널별로 224시점씩 선 그래프를 그리고 [DINOv2](https://github.com/facebookresearch/dinov2)의 패치 특징을 추출한다. 급격한 변화와 높이를 측정하는 경로와 같은 채널의 다른 구간에서 유사한 패턴을 찾는 경로를 결합한다. 두 단계의 임계값으로 이상 구간의 시작과 끝을 정한다.

**[Stage 2 · 이상 채널 식별](src/stage2.py)**

구간의 앞뒤 맥락을 포함한 그래프를 비전 언어 모델(VLM)에 제시한다. 값이 일정한 채널을 제외한 모든 채널을 대상으로 VLM 점수와 구간 내 최대 절대 robust z-score의 순위를 합산한다. 채널별 설명은 [실제 관측값과 대조](src/explain.py)한다.

## 주요 결과

[이상 구간 탐지](results/stage1.json)에서 VUS-PR은 SMD 0.540, ASD 0.596이었다. 아래는 [SMD 채널 순위 평가](results/stage2.txt)에서 각 시점에 같은 가중치를 준 결과다.

| 채널 순위 산정 방법 | HR@100 | HR@150 | NDCG@5 |
|---|---:|---:|---:|
| 통계 점수 | 0.681 | 0.818 | 0.786 |
| VLM 점수 | 0.704 | 0.847 | 0.748 |
| **두 순위의 합** | **0.748** | **0.858** | **0.837** |

통계 점수만 사용했을 때보다 HR@100이 **0.067** 높았다. 이벤트 단위 부트스트랩에 따른 95% 신뢰구간은 +0.008에서 +0.150이었다. [평가 계획과 기록](results/preregistration.md) · [설명 검증 결과](results/explanation.json)

### 결과 해석

- **평가 범위** — SMD 서버 17대에서 탐지한 238개 구간 중 채널 정답이 있는 139개 이벤트, 7,630시점을 채점했다. 탐지에 실패한 이벤트는 채널 지표에 포함되지 않는다. 순위는 이상과 관련된 채널을 나타내며 인과관계를 확정하지 않는다.
- **일반화 범위** — DINOv2의 가중치는 고정했다. 일부 판별기는 SMD 정상 데이터에 합성한 이상 신호로 학습했고, SMD와 ASD 결과를 확인한 뒤 점수 결합 방식을 선택했다. 두 데이터셋 모두 독립적인 제로샷 검증에는 한계가 있다.

## 실행과 코드

[실행 가이드](docs/run.md)에서 저장된 예측을 이용한 재평가와 새 추론을 각각 설명한다. 저장된 예측을 사용하면 API 키 없이 논문의 채널 순위와 설명 검증 결과를 확인할 수 있다.

| 작업 | 코드 |
|---|---|
| 그래프 생성과 특징 추출 | [vision.py](src/vision.py) · [판별기 가중치](src/models/) |
| 이상 구간 탐지 및 평가 | [stage1.py](src/stage1.py) · [evaluate_stage1.py](src/evaluate_stage1.py) |
| 채널 순위와 설명 검증 | [stage2.py](src/stage2.py) · [explain.py](src/explain.py) |
| 평가 대상과 지표 | [common.py](src/common.py) · [protocol.py](src/protocol.py) |
| 저장된 실험 결과 복원 | [restore.py](src/restore.py) |

데이터 출처 · [SMD / OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset) · ASD / InterFusion · [TSB-AD](https://github.com/TheDatumOrg/TSB-AD)
