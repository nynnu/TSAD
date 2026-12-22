# TSAD · 다변량 시계열 이상 탐지와 이상 채널 식별

**Multivariate Time Series Anomaly Detection and Channel Localization**

한양대학교 데이터사이언스학부 졸업 프로젝트 · 2026 · 김나영, 김나연

[논문 PDF](docs/final/paper.pdf) · [포스터 PDF](docs/final/poster.pdf) · [실험 결과](results/) · [실행 가이드](docs/run.md)

서버의 여러 지표가 동시에 움직일 때, **언제 이상이 시작됐고 어떤 지표부터 점검해야 할까?** 이 프로젝트는 시계열을 선 그래프로 그려 이상 구간을 찾고, 각 구간에서 점검할 채널을 순서대로 제시한다. 각 채널에는 급등, 하락, 수준 변화처럼 그래프에서 관찰한 현상을 한 문장으로 덧붙인다.

SMD 서버 17대에서 통계 점수와 비전 언어 모델(VLM)의 순위를 결합했을 때, 이상 채널 회수율 **HR@100이 0.681에서 0.748로 높아졌다.** 이 수치는 탐지에 성공한 구간 안에서 채널 순위를 평가한 결과다.

[실제 탐지 사례](#실제-탐지-사례) · [연구 방법](#연구-방법) · [실험 결과](#실험-결과) · [빠른 시작](#빠른-시작) · [새 추론](#새-추론) · [저장소 구조](#저장소-구조) · [한계](#한계)

## 실제 탐지 사례

SMD의 `machine-1-1`에서 발견한 열 번째 구간이다. Stage 1은 원본 시계열에서 **인덱스 18,048부터 18,137까지**를 이상 구간으로 표시했다. Stage 2는 이 구간을 앞뒤 맥락과 함께 살펴보고, 변화가 두드러진 채널을 골랐다.

![machine-1-1의 10번째 탐지 구간. 주황색 영역에서 채널 0은 높은 수준으로 올라가고 채널 8은 짧게 치솟는다.](docs/figures/smd-machine-1-1-event-10.png)

*VLM이 받은 그래프 4장 중 첫 장. 주황색은 탐지 구간이다. 행마다 세로축 범위가 다르다. 가로축은 원본 3시점을 한 묶음으로 줄인 그래프 안의 위치다.*

| 최종 순위 | 채널 | VLM이 관찰한 변화 요약 |
|---:|---:|---|
| 1 | 8 | 위치 140~141에서 크게 치솟은 뒤 작은 피크가 이어졌다. |
| 2 | 13 | 구간 초반의 큰 피크 뒤로 작은 피크가 여러 번 나타났다. |
| 3 | 12 | 구간 안에서 여러 번 치솟았고, 뒤쪽에도 비슷한 묶음이 나타났다. |
| 4 | 9 | 위치 150과 159~161 부근에 피크가 있었고, 구간 밖인 217 부근에 더 큰 피크가 있었다. |
| 5 | 0 | 위치 141 부근에서 한 단계 올라간 뒤 약 225까지 높은 수준을 유지했다. |

이 구간과 겹치는 정답 이벤트의 채널은 `[0, 1, 8, 9, 11, 12, 13, 14]`다. 상위 5개가 모두 정답에 포함됐다. 다만 정답 이벤트는 원본 인덱스 18,071~18,528로, 탐지 구간보다 훨씬 길다. 이 사례처럼 **어느 채널을 잘 찾았는지**와 **이상 구간을 얼마나 정확히 찾았는지**는 따로 평가한다.

<details>
<summary>재평가한 JSON에서 같은 사례 확인하기</summary>

아래 [빠른 시작](#빠른-시작)의 재평가를 마친 터미널에서 실행한다. 파일의 채널 번호는 0부터 시작하며, 구간은 시작을 포함하고 끝을 제외한다.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

path = Path(os.environ["TSAD_OUTPUT"]) / "stage2" / "rankings_gpt-6.1-terra_none.json"
rows = json.loads(path.read_text(encoding="utf-8"))
event = next(r for r in rows if r["entity"] == "machine-1-1" and r["interval"] == 10)
print(event["start"], event["end"], event["ranking"][:5])
for channel in event["ranking"][:5]:
    print(channel, event["observations"][str(channel)]["observation"])
PY
```

첫 줄의 예상 출력은 `18048 18138 [8, 13, 12, 9, 0]`이다.

</details>

## 연구 방법

```mermaid
flowchart TD
    A["다변량 시계열"] --> B["채널별 224시점 선 그래프"]
    B --> C["DINOv2 패치 특징"]
    C --> D["A · 급등과 높이 변화"]
    C --> E["B · 다른 구간과의 패턴 거리"]
    D --> F["점수 결합과 이중 임계값"]
    E --> F
    F --> G["이상 구간의 시작과 끝"]
    G --> H["채널별 통계 순위"]
    G --> I["앞뒤 맥락을 본 VLM 순위와 설명"]
    A --> H
    A --> I
    H --> J["순위 합산"]
    I --> J
    J --> K["점검할 채널 순서와 관찰 내용"]
```

### Stage 1 · 언제 이상이 발생했는가?

[특징 추출](src/vision.py) · [이상 점수와 구간 결정](src/stage1.py)

1. **시각화** — 각 채널을 겹치지 않는 224시점 구간으로 나눠 224×224 선 그래프로 그린다. 가중치를 고정한 DINOv2 ViT-B/14가 이미지마다 16×16개의 패치 특징을 만든다. 패치 한 열은 원본 14시점에 대응한다.
2. **경로 A** — 두 판별기가 패치에서 급격한 변화와 선의 높이를 읽는다. 채널에 주기성이 있으면 같은 주기 위치에서 반복되는 변화를 기준으로 편차를 계산한다.
3. **경로 B** — 같은 채널의 다른 구간에서 가장 닮은 패치 열을 찾는다. 비슷한 모양이 여러 구간에 반복되면 낮은 점수를, 다른 곳에서 보기 드문 모양이면 높은 점수를 부여한다.
4. **구간 결정** — 두 경로의 점수를 각각 평활화하고 중앙값과 사분위 범위로 표준화한 뒤 더한다. 낮은 임계값으로 구간의 범위를 정하고 높은 임계값으로 피크를 확인한다. 간격이 50시점 미만인 구간은 합친다. 높은 임계값을 넘는 구간이 없으면 낮은 임계값을 넘은 구간 중 피크가 가장 큰 하나를 남긴다.

### Stage 2 · 어느 채널부터 점검해야 하는가?

[그래프 생성과 순위 결합](src/stage2.py) · [설명 검증](src/explain.py)

탐지 구간을 기준으로 값이 일정한 채널을 제외한 모든 채널을 평가한다. 통계와 VLM은 서로 다른 정보를 사용한다.

| 기준 | 입력과 계산 |
|---|---|
| 통계 | 채널별 전체 테스트 시계열의 중앙값과 MAD를 기준으로 편차를 구하고, 탐지 구간 안에서 절대 편차가 가장 큰 값을 사용한다. |
| VLM | 구간 앞뒤로 각각 구간 길이의 4배 이상, 최소 400시점을 확보하되 데이터 경계에서 자른다. 같은 시간축에 그린 그래프와 변화가 큰 위치를 보고 채널마다 0~100점과 관찰 문장을 반환한다. |
| 최종 순위 | 두 점수를 각각 순위로 변환해 합산한다. 합이 큰 채널이 먼저 오고 동점이면 통계 점수가 큰 채널을 우선한다. |

예를 들어 한 채널에서 큰 피크가 반복되면 순간 편차는 커도 해당 구간만의 특이성은 낮을 수 있다. VLM은 앞뒤의 반복 패턴을 비교하고, 통계 점수는 각 채널의 평소 변동 폭에 비해 얼마나 크게 움직였는지 반영한다.

## 실험 결과

### 이상 구간 탐지

[전체 지표 JSON](results/stage1.json) · [평가 코드](src/evaluate_stage1.py)

| 데이터셋 | 평가 대상 | AUC-PR | VUS-PR | AUC-ROC | Affiliation-F | Standard-F1 |
|---|---|---:|---:|---:|---:|---:|
| SMD | TSB-AD-M 기준 20개 시계열 | 0.4883 | 0.5398 | 0.8988 | 0.8850 | 0.5208 |
| ASD | 12개 시계열 | 0.5237 | 0.5963 | 0.8992 | 0.8290 | 0.5688 |

VUS-PR은 이상 구간 경계의 허용 범위를 달리하며 정밀도와 재현율을 평가한다. Standard-F1은 정답 라벨을 이용해 임계값을 선택한 값이므로 실제 운영 임계값에서의 성능과 구분해야 한다.

### 이상 채널 순위

[전체 결과와 신뢰구간](results/stage2.txt) · [평가 계획 및 실험 기록](results/preregistration.md) · [평가 프로토콜](src/protocol.py)

SMD 서버 17대에서 탐지한 238개 구간 중 이상 라벨과 채널 정답이 함께 있는 139개 이벤트, 7,630시점을 평가했다. 아래 표는 각 시점에 같은 가중치를 부여한 결과다.

| 채널 순위 기준 | HR@100 | HR@150 | NDCG@5 |
|---|---:|---:|---:|
| Stage 1 시점 점수 | 0.627 | 0.743 | 0.684 |
| Stage 1 구간 최대 점수 | 0.674 | 0.807 | 0.697 |
| 통계 점수 | 0.681 | 0.818 | 0.786 |
| VLM 점수 | 0.704 | 0.847 | 0.748 |
| **통계와 VLM 순위 결합** | **0.748** | **0.858** | **0.837** |

**지표 읽는 법** · 정답 채널이 4개라면 HR@100은 상위 4개, HR@150은 상위 6개에서 정답 4개 중 몇 개를 찾았는지 비율로 계산한다. NDCG@5는 상위 5개 안에서 정답이 앞에 등장할수록 높아진다.

긴 이벤트가 결과에 미치는 영향을 확인하기 위해 이벤트마다 같은 가중치를 주고 HR@100을 다시 계산했다. 아래 신뢰구간은 이벤트를 단위로 2,000회 재표집해 구했다.

| 평균 방식 | 통계 단독 | 순위 결합 | 차이의 95% 신뢰구간 |
|---|---:|---:|---:|
| 시점별 | 0.681 | 0.748 | +0.008 ~ +0.150 |
| 이벤트별 | 0.673 | 0.713 | +0.010 ~ +0.070 |

두 평균 방식 모두 HR@100의 차이는 양수였다. 시점별 NDCG@5도 0.786에서 0.837로 올랐지만, 차이의 95% 신뢰구간은 −0.018~+0.143으로 0을 포함한다.

### VLM 설명 검증

[검증 결과 JSON](results/explanation.json)에서 채널별 설명 7,678건을 실제 그래프와 대조했다.

| 확인한 내용 | 결과 |
|---|---:|
| 구간 내 최대 편차로 모델의 변화 언급 여부를 구분한 AUC | 0.789 |
| 상승 또는 하락 한 방향을 언급한 4,296건 중 최대 편차 방향과 일치한 비율 | 83% |
| 언급된 위치 16,182개 중 허용 범위 안에 들어온 비율 | 86% |

위치 검증은 그래프 너비의 10%만큼 양쪽으로 범위를 넓혀 계산했다. 검증기는 영어 표현과 숫자를 규칙으로 추출하므로 복합적인 변화나 문장 전체의 정확성까지 평가하지는 않는다.

## 빠른 시작

**저장된 예측으로 Stage 2를 재평가하는 방법**이다. 원본 SMD 데이터가 필요하며, API 키와 GPU 없이 실행할 수 있다. 아래 명령은 macOS와 Linux 셸 기준이다.

### 1. 설치 및 테스트

```bash
git clone https://github.com/nynnu/TSAD.git
cd TSAD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

단위 테스트 4개는 데이터 없이 실행할 수 있다. 구간의 경계 처리와 병합, 동점 순위 처리, 상수 채널 제외를 확인한다.

### 2. SMD 데이터 준비

[OmniAnomaly의 ServerMachineDataset](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset)에서 아래 세 폴더를 복사한다. 각 서버의 파일명은 세 폴더에서 같아야 한다. 평가 대상 서버 목록은 [common.py](src/common.py)에 있다.

```text
data/SMD/
├── test/                  # 시점 × 채널, 쉼표로 구분한 관측값
├── test_label/            # 시점별 이상 여부
└── interpretation_label/  # 이벤트별 이상 채널 목록
```

데이터가 이미 있다면 복사하지 않고 `export TSAD_DATA=/path/to/data`로 **SMD 폴더의 상위 경로**를 지정할 수 있다.

### 3. 저장된 점수와 응답 복원

[논문 실험 커밋](https://github.com/nynnu/TSAD/tree/a865331b8b75ef66256f0a7aa7a4d052da9f933d)에서 서버별 점수 파일 17개와 VLM 응답 238개를 읽는다. Git 이력이 필요하므로 저장소를 Git으로 복제해야 한다.

```bash
git cat-file -e a865331b8b75ef66256f0a7aa7a4d052da9f933d 2>/dev/null || git fetch origin structure-review-20261111
export TSAD_OUTPUT=outputs/replay
python src/restore.py
python src/stage2.py rank
```

`restore.py`는 빈 출력 경로에서 한 번만 실행한다. 이미 복원했다면 같은 출력 경로를 지정하고 `rank`부터 실행한다. 이 단계에서 [앞의 사례](#실제-탐지-사례)를 포함한 238개 구간의 순위를 확인할 수 있다.

### 4. 논문 수치와 비교

```bash
python src/protocol.py
python src/stage2.py eval > "$TSAD_OUTPUT/metrics.txt"
python src/explain.py
diff -u results/stage2.txt "$TSAD_OUTPUT/metrics.txt"
diff -u results/explanation.json "$TSAD_OUTPUT"/stage2/explain_check_*.json
```

두 `diff` 명령이 아무 차이도 출력하지 않으면 저장된 논문 결과와 일치한다.

| 출력 경로 · `TSAD_OUTPUT` 기준 | 내용 |
|---|---|
| `stage1/SMD/*.npz` | 시점 점수 `S`, 채널 점수 `Z`, 이상 마스크 `mask`, 평활화 길이 `w` |
| `stage2/rankings_*.json` | 구간별 채널 순위, VLM 점수와 설명 |
| `protocol/protocol.json` | 비교 기준별 성능과 평가 대상 통계 |
| `metrics.txt` | 순위 지표, 평균 방식별 비교와 신뢰구간 |
| `stage2/explain_check_*.json` | 변화 여부, 방향 및 위치에 대한 검증 결과 |

## 새 추론

원본 데이터에서 직접 구간을 탐지하려면 복원한 결과와 다른 출력 경로를 지정한다. 첫 실행 시 PyTorch Hub에서 DINOv2를 내려받는다.

```bash
export TSAD_OUTPUT=outputs/new
python -m pip install torch torchvision
python src/stage1.py SMD machine-1-1
```

서버 하나에서 동작을 확인한 뒤 전체 SMD를 처리하면 Stage 2용 그래프와 프롬프트를 로컬에서 생성할 수 있다.

```bash
python src/stage1.py SMD
python src/stage2.py prepare
```

> [!IMPORTANT]
> 여기까지는 외부 VLM 호출이 없다. `stage2.py run --execute`를 실행하면 그래프와 프롬프트가 외부 API에 전송되고 요금이 발생할 수 있다. 요청 한 건으로 먼저 확인하는 방법과 모델 설정은 [실행 가이드](docs/run.md)에 정리했다.

Stage 1의 SMD·ASD 평가에는 별도 데이터와 TSB-AD 평가 패키지가 필요하다. [데이터 배치와 지표 계산 방법](docs/run.md)을 참고한다.

## 저장소 구조

```text
TSAD/
├── docs/
│   ├── final/              논문과 포스터 PDF
│   ├── figures/            실제 모델 입력 예시
│   └── run.md              실험별 설치 및 실행 절차
├── src/
│   ├── models/             급등과 높이를 판별하는 두 모델
│   ├── vision.py           이미지 변환과 DINOv2 특징 추출
│   ├── stage1.py           두 경로의 점수 결합과 구간 탐지
│   ├── evaluate_stage1.py  SMD·ASD 탐지 지표 계산
│   ├── stage2.py           그래프 준비, VLM 호출, 순위 결합과 평가
│   ├── common.py           평가 서버 목록과 공통 지표
│   ├── protocol.py         기준선과 하위 집단 평가
│   ├── explain.py          VLM 관찰 문장 검증
│   └── restore.py          논문 실험의 저장된 예측 복원
├── results/                논문 수치와 평가 기록
├── tests/                  오프라인 단위 테스트
└── requirements.txt        저장된 예측 재평가에 필요한 패키지
```

## 한계

- **제로샷 범위** — DINOv2의 가중치는 고정했지만 두 판별기는 SMD 정상 구간에 합성한 이상 신호로 학습했다. SMD와 ASD 결과를 확인한 뒤 점수 결합 방식도 선택했으므로, 두 데이터셋만으로 새로운 환경에서의 일반화 성능을 확정할 수 없다.
- **오프라인 분석** — 같은 테스트 시계열의 다른 구간과 전체 분포를 사용한다. 실시간 경보에 적용하려면 미래 시점을 사용하지 않는 조건에서 별도로 평가해야 한다.
- **채널 순위의 평가 범위** — Stage 1이 놓친 이벤트는 채널 순위 평가에서 제외된다. 상위 채널은 우선 점검할 대상이며 실제 장애의 인과적 원인을 입증하지 않는다.

## 저자와 참고 자료

김나영 · 김나연 — 한양대학교 데이터사이언스학부, 2026년 졸업 프로젝트

[최종 논문](docs/final/paper.pdf) · [포스터](docs/final/poster.pdf) · [DINOv2](https://github.com/facebookresearch/dinov2) · [SMD / OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset) · [TSB-AD](https://github.com/TheDatumOrg/TSB-AD)
