# 실험 실행 가이드

저장소 루트에서 실행한다. 기본 경로는 입력 `data/`, 결과 `outputs/`이며 환경 변수 `TSAD_DATA`, `TSAD_OUTPUT`으로 변경할 수 있다. 원본 데이터와 API 키는 저장소에 포함하지 않는다.

## 1. 환경과 데이터

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

[ServerMachineDataset](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset)의 하위 폴더를 다음과 같이 배치한다. 각 테스트 파일은 한 행이 한 시점인 쉼표 구분 텍스트다.

```text
data/
  SMD/
    test/machine-1-1.txt
    test_label/machine-1-1.txt
    interpretation_label/machine-1-1.txt
    ...
  ASD/                 # Stage 1 추가 실험용
    test/
    test_label/
  TSB-AD-M/            # SMD의 Stage 1 평가 구간 확인용 CSV
```

Stage 2 재평가에는 [common.py](../src/common.py)의 SMD 서버 17대에 대한 세 폴더가 필요하다.

## 2. 저장된 예측으로 재평가하기

Git으로 복제한 저장소에서 [논문 실험 커밋](https://github.com/nynnu/TSAD/tree/a865331b8b75ef66256f0a7aa7a4d052da9f933d)의 점수와 응답을 복원한다. ZIP 다운로드나 얕은 복제에는 해당 커밋이 없을 수 있다. 아래 첫 명령은 커밋이 없을 때만 브랜치를 가져온다.

```bash
git cat-file -e a865331b8b75ef66256f0a7aa7a4d052da9f933d 2>/dev/null || git fetch origin structure-review-20261111
export TSAD_OUTPUT=outputs/replay
python src/restore.py
python src/stage2.py rank
python src/protocol.py
python src/stage2.py eval
python src/explain.py
```

복원은 빈 출력 경로에서 한 번만 실행한다. 이후에는 필요한 명령만 반복한다. 이 경로에서는 DINOv2 다운로드나 유료 모델 호출이 없다.

- `stage2/rankings_*.json`에는 238개 구간별 채널 순위와 관측 설명이 기록된다. 채널 번호는 0부터 시작하고 구간의 끝 인덱스는 포함하지 않는다.
- `protocol.py`는 기준선과 평가 하위 집단을 계산한다. `eval`의 출력을 [논문 결과](../results/stage2.txt)와 비교할 수 있다.
- `stage2/explain_check_*.json`은 설명에 언급된 변화 방향과 시점을 확인한 결과다.

## 3. 원본 데이터에서 새로 추론하기

복원한 결과와 섞이지 않도록 별도 경로를 사용한다. 입력이나 설정을 바꿀 때도 새 경로를 지정한다. 첫 실행 시 PyTorch Hub에서 DINOv2를 다운로드한다. GPU 환경에 맞는 PyTorch와 torchvision을 사용한다.

```bash
export TSAD_OUTPUT=outputs/new
python -m pip install torch torchvision
python src/stage1.py SMD machine-1-1
python src/stage1.py SMD
python src/stage2.py prepare
```

첫 Stage 1 명령은 한 서버의 탐지 예시다. 전체 SMD를 실행하면 이미 처리한 서버의 캐시를 재사용한다. `stage1/SMD/*.npz`에 시점 점수 S, 채널 점수 Z, 이상 마스크 mask, 평활화 길이 w가 저장된다. `prepare`는 17대의 입력 그래프와 프롬프트를 로컬에 생성한다.

### 선택 사항 · 외부 VLM 추론

**비용과 데이터 전송에 주의한다.** 아래 `run --execute`는 그래프와 프롬프트를 외부 API에 보낸다. 사용 권한이 있는 데이터만 사용하고 환경 변수 `OPENAI_API_KEY`와 `VLM_MODEL`을 설정한다. 모델은 이미지 입력, 구조화된 응답과 코드의 추론 옵션을 지원해야 한다. 논문 당시 모델의 이용 가능 여부와 새 응답의 일치 여부는 보장되지 않는다.

```bash
python -m pip install openai
python src/stage2.py run --execute --pilot 1 --model "$VLM_MODEL"
python src/stage2.py rank --model "$VLM_MODEL"
```

전체 구간 추론은 비용을 확인한 후 `--pilot 1`을 빼고 실행한다. 전체 추론을 마치면 `rank`를 다시 실행하고 `protocol.py`, `stage2.py eval --model "$VLM_MODEL"`, `explain.py --model "$VLM_MODEL"` 순서로 평가한다. 기본 추론 옵션은 `--effort none`이다. 변경했다면 모든 명령에 같은 옵션을 사용한다.

### 선택 사항 · Stage 1 지표

[TSB-AD](https://github.com/TheDatumOrg/TSB-AD) 평가 패키지와 해당 데이터를 준비한다. SMD는 TSB-AD-M CSV 길이와 서버별 오프셋에 맞춰 20개 시계열을 평가한다. ASD는 테스트 파일 전체를 평가한다.

```bash
python -m pip install TSB-AD
python src/evaluate_stage1.py SMD
python src/stage1.py ASD
python src/evaluate_stage1.py ASD
```

[README로 돌아가기](../README.md)
