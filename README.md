# ZViAD: Zero-Shot Visual Anomaly Detection in Multivariate Time Series

ZViAD detects anomalies in multivariate time series, identifies **when** they occur and **which** channels are affected, and explains **why** those channels stand out.

**Nayeon Kim and Nayoung Kim** · Advisor: Sungyong Baik

Department of Data Science, Hanyang University · Graduation Project, 2026

[Paper (PDF)](docs/final/paper.pdf) · [Poster (PDF)](docs/final/poster.pdf) · [Results](results/) · [Run guide (Korean)](docs/run.md)

The [paper](docs/final/paper.pdf), *Zero-Shot Anomaly Detection and Channel Diagnosis in Multivariate Time Series with Vision Models*, uses a frozen vision encoder to detect anomalous intervals in line plots. For each interval, ZViAD combines statistical deviations with observations from a vision-language model (VLM) to rank channels for inspection.

On 17 SMD servers, combining statistical and vision-language model (VLM) rankings raised **HR@100 from 0.681 to 0.748**. This measures channel recovery at labeled time steps inside detected intervals. It excludes events missed by the detector.

[Method](#method) · [Example](#example) · [Results](#results) · [Quick start](#quick-start) · [New inference](#new-inference) · [Repository structure](#repository-structure) · [Limitations](#limitations)

## Method

### Stage 1 — When did the anomaly occur?

[![Stage 1 from the poster. A frozen DINOv2 encoder feeds two scoring branches. Their combined score determines the start and end of each anomalous interval.](docs/figures/poster-stage1.png)](docs/figures/poster-stage1.png)

[Feature extraction](src/vision.py) · [Interval detection](src/stage1.py) · [Full-size figure](docs/figures/poster-stage1.png)

1. **Render each channel.** Split the signal into non-overlapping windows of 224 time steps. Render each window as a 224 × 224 line plot. DINOv2 ViT-B/14 produces a 16 × 16 grid of patch features. Each column covers 14 time steps.
2. **Score spikes and changes in level.** Two fixed probes read spike and height information from the patch features. For periodic channels, the method estimates the usual value at each phase and measures departures from that pattern.
3. **Look for recurring shapes.** For each patch column, find the closest matching column in every other window of the same channel. A shape that appears frequently receives a lower anomaly score than a rare shape.
4. **Find interval boundaries.** Smooth each branch score, normalize it using the median and interquartile range, and add the two scores. A lower threshold defines candidate intervals. Gaps shorter than 50 time steps are merged. A higher threshold tests each peak. If none passes, the detector retains the strongest candidate, if one exists.

### Stage 2 — Which channels should we inspect, and why?

[![Stage 2 from the poster. The VLM reads each channel in context, scores its changes and provides an observation. Rank fusion combines its scores with robust statistical deviations.](docs/figures/poster-stage2.png)](docs/figures/poster-stage2.png)

[Channel ranking](src/stage2.py) · [Explanation checks](src/explain.py) · [Full-size figure](docs/figures/poster-stage2.png)

Stage 1 supplies the interval boundaries. Stage 2 examines **every nonconstant channel** in the original series. It uses two signals that capture different aspects of a change.

| Signal | How it contributes |
|---|---|
| Statistical deviation | Estimate each channel’s typical level and variability using its full test-series median and median absolute deviation (MAD). Take the largest absolute robust z-score inside the interval. |
| Visual context | Show the VLM aligned plots and a list of large deviations. On each side, the context spans four interval lengths or 400 time steps, whichever is larger, up to the series boundary. The model returns a score from 0 to 100 and a short observation per channel. |
| Combined ranking | Rank channels separately by each score, assigning larger ranks to larger scores. Add the ranks and sort in descending order. The larger statistical deviation breaks ties. |

A large spike may occur regularly on one channel. Another channel may shift to a slightly higher level and stay there. The statistical score measures the size of each departure, while the surrounding plots show whether it recurs or persists.

Both method figures come from the [project poster](docs/final/poster.pdf). Select either figure to inspect its equations and labels at full resolution.

## Example

On SMD server `machine-1-1`, Stage 1 flagged the interval **[18048, 18138)**. Stage 2 compared 32 nonconstant channels over the same time range.

![The first eight channels shown to the VLM. Channel 0 steps up and channel 8 spikes inside the orange band.](docs/figures/smd-machine-1-1-event-10.png)

*First of four input panels for interval 10. Orange marks the detected interval. Each row has its own vertical scale. One horizontal position represents a block of three original time steps.*

| Final rank | Channel | Observation summarized from the saved VLM response |
|---:|---:|---|
| 1 | 8 | A large spike at positions 140–141 is followed by smaller spikes. |
| 2 | 13 | A sharp peak near the start of the band precedes several smaller peaks. |
| 3 | 12 | Several spikes appear inside the band. A similar cluster appears later. |
| 4 | 9 | Spikes appear near 150 and 159–161, with an even larger spike outside the band near 217. |
| 5 | 0 | A step up near 141 starts a plateau that lasts until about 225. |

The overlapping labeled event lists channels `[0, 1, 8, 9, 11, 12, 13, 14]` using zero-based indices. All five top-ranked channels appear in that set. The labeled event nevertheless extends from index 18071 through 18528, well beyond the detected interval. This illustrates why the project evaluates **channel ranking** and **interval detection** separately.

<details>
<summary>Inspect this example in the saved predictions</summary>

Run this in the same shell after completing the [quick start](#quick-start). Channel IDs start at zero. Each interval includes its start and excludes its end.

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

Expected first line: `18048 18138 [8, 13, 12, 9, 0]`.

</details>

## Results

### Interval detection

[All metrics](results/stage1.json) · [Evaluation code](src/evaluate_stage1.py)

| Dataset | Evaluation set | AUC-PR | VUS-PR | AUC-ROC | Affiliation-F | Standard-F1 |
|---|---|---:|---:|---:|---:|---:|
| SMD | 20 series aligned to TSB-AD-M | 0.4883 | 0.5398 | 0.8988 | 0.8850 | 0.5208 |
| ASD | 12 series | 0.5237 | 0.5963 | 0.8992 | 0.8290 | 0.5688 |

VUS-PR summarizes precision and recall across different tolerances around anomaly boundaries. Standard-F1 uses a threshold selected with ground-truth labels. It does not estimate performance at the detector’s label-free operating threshold.

### Channel localization

[Full results and confidence intervals](results/stage2.txt) · [Experiment plan and amendments](results/preregistration.md) · [Evaluation protocol](src/protocol.py)

Across 17 SMD servers, the detector identified 238 intervals. Of these, 139 contained time steps with both anomaly and channel labels. The following table weights each of the 7,630 eligible time steps equally.

| Ranking method | HR@100 | HR@150 | NDCG@5 |
|---|---:|---:|---:|
| Stage 1 score at each time step | 0.627 | 0.743 | 0.684 |
| Stage 1 peak over the interval | 0.674 | 0.807 | 0.697 |
| Robust z-score peak | 0.681 | 0.818 | 0.786 |
| VLM | 0.704 | 0.847 | 0.748 |
| **VLM + statistical rank fusion** | **0.748** | **0.858** | **0.837** |

**Reading the metrics.** If four channels are labeled anomalous, HR@100 measures the fraction recovered in the top four predictions. HR@150 uses the top six. NDCG@5 rewards placing relevant channels closer to the top of the first five results.

Long events contribute more time steps. To check their influence, we also averaged HR@100 with equal weight per event. The confidence intervals below use 2,000 bootstrap samples drawn at the event level.

| HR@100 weighting | Statistical baseline | Rank fusion | 95% CI for the difference |
|---|---:|---:|---:|
| Per time step | 0.681 | 0.748 | +0.008 to +0.150 |
| Per event | 0.673 | 0.713 | +0.010 to +0.070 |

Both HR@100 intervals lie above zero. Time-weighted NDCG@5 also rose from 0.786 to 0.837, but the 95% confidence interval for that difference includes zero (−0.018 to +0.143).

### Explanation checks

The [automated checks](results/explanation.json) compare 7,678 channel observations with the plotted values.

| Check | Result |
|---|---:|
| AUC of peak deviation for predicting whether the VLM described a change | 0.789 |
| Direction agreement among 4,296 observations that mentioned only a rise or only a fall | 83% |
| Fraction of 16,182 mentioned positions inside the expanded interval | 86% |

The position check extends each side of the interval by 10% of the plot width. The checker extracts English words and numbers with rules. It can miss complex changes and does not establish the accuracy of an entire sentence.

## Quick start

**Replay the published Stage 2 evaluation without a GPU or API key.** You need the original SMD data and a Git clone. The commands below use a macOS or Linux shell.

### 1. Install and test

```bash
git clone https://github.com/gnaynn/ZViAD.git
cd ZViAD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The four offline tests cover interval boundaries, merging nearby peaks, breaking ranking ties and handling constant channels.

### 2. Prepare the SMD data

Copy these three directories from [ServerMachineDataset](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset). Use matching file names across directories for the [17 evaluation servers](src/common.py).

```text
data/SMD/
├── test/                  # Comma-separated observations, one row per time step
├── test_label/            # Anomaly labels for each time step
└── interpretation_label/  # Labeled channels for each event
```

If the data already exists elsewhere, set `TSAD_DATA` to the **parent of the SMD directory**. For example, use `export TSAD_DATA=/path/to/data` for `/path/to/data/SMD`.

### 3. Restore scores and model responses

The [experiment snapshot](https://github.com/gnaynn/ZViAD/tree/a865331b8b75ef66256f0a7aa7a4d052da9f933d) contains 17 score files and 238 VLM responses. A ZIP download lacks the Git history needed to retrieve them.

```bash
git cat-file -e a865331b8b75ef66256f0a7aa7a4d052da9f933d 2>/dev/null || git fetch origin structure-review-20261111
export TSAD_OUTPUT=outputs/replay
python src/restore.py
python src/stage2.py rank
```

Run `restore.py` once in an unused output directory. On subsequent runs, set the same output path and start with `rank`. The ranking file includes the [worked example](#example).

### 4. Compare with the published results

```bash
python src/protocol.py
python src/stage2.py eval > "$TSAD_OUTPUT/metrics.txt"
python src/explain.py
diff -u results/stage2.txt "$TSAD_OUTPUT/metrics.txt"
diff -u results/explanation.json "$TSAD_OUTPUT"/stage2/explain_check_*.json
```

If both `diff` commands finish silently with exit status zero, the generated files match the published results.

| Path under `TSAD_OUTPUT` | Contents |
|---|---|
| `stage1/SMD/*.npz` | Time scores `S`, channel scores `Z`, anomaly mask `mask` and smoothing width `w` |
| `stage2/rankings_*.json` | Ranked channels, VLM scores and observations by interval |
| `protocol/protocol.json` | Baseline metrics and evaluation subsets |
| `metrics.txt` | Ranking metrics, weighting schemes and confidence intervals |
| `stage2/explain_check_*.json` | Change, direction and position checks |

## New inference

Use a fresh output directory for each new dataset or configuration to avoid reusing cached results. The first Stage 1 run downloads DINOv2 via PyTorch Hub.

```bash
export TSAD_OUTPUT=outputs/new
python -m pip install torch torchvision
python src/stage1.py SMD machine-1-1
```

After checking one server, process the full SMD test set and prepare Stage 2 images and prompts locally.

```bash
python src/stage1.py SMD
python src/stage2.py prepare
```

<details>
<summary>Optional: run the VLM on one interval</summary>

**This step sends graphs and prompts to an external API and may incur charges.** Use data you have permission to share. Set `OPENAI_API_KEY` in your environment and set `VLM_MODEL` to a model that supports images, structured outputs and the requested reasoning settings.

```bash
python -m pip install openai
python src/stage2.py run --execute --pilot 1 --model "$VLM_MODEL"
python src/stage2.py rank --model "$VLM_MODEL"
```

To process all intervals, remove `--pilot 1` after reviewing the cost. Run `rank` again, followed by `python src/protocol.py`, `python src/stage2.py eval --model "$VLM_MODEL"` and `python src/explain.py --model "$VLM_MODEL"`. Keep the same `--effort` value across model-specific commands. It defaults to `none`. New model responses may differ from the saved ones.

</details>

<details>
<summary>Optional: evaluate Stage 1 on SMD and ASD</summary>

Place the TSB-AD-M CSV files in `data/TSB-AD-M/` and the ASD series and labels in `data/ASD/test/` and `data/ASD/test_label/`. The evaluator uses the CSV lengths and server-specific offsets for SMD and the full test series for ASD.

```bash
python -m pip install TSB-AD
python src/evaluate_stage1.py SMD
python src/stage1.py ASD
python src/evaluate_stage1.py ASD
```

</details>

## Repository structure

```text
.
├── docs/
│   ├── final/              Paper and poster PDFs
│   ├── figures/            Poster diagrams and sample VLM input
│   └── run.md              Detailed run guide in Korean
├── src/
│   ├── models/             Fixed spike and height probes
│   ├── vision.py           Plot rendering and DINOv2 feature extraction
│   ├── stage1.py           Branch scoring and interval detection
│   ├── evaluate_stage1.py  SMD and ASD evaluation
│   ├── stage2.py           VLM requests, channel ranking and evaluation
│   ├── common.py           Evaluation cohort and shared metrics
│   ├── protocol.py         Baselines and evaluation subsets
│   ├── explain.py          Checks against observed signals
│   └── restore.py          Recovery of the published predictions
├── results/                Reported metrics and experiment records
├── tests/                  Offline unit tests
└── requirements.txt        Dependencies for replaying saved predictions
```

## Limitations

- **Zero-shot scope.** DINOv2 is frozen, but the probes were fitted on synthetic spikes added to normal SMD windows. The fusion rule was selected after inspecting both SMD and ASD results. Independent datasets are needed to assess generalization.
- **Offline evaluation.** The detector uses other windows and distribution statistics from the full test series. A streaming deployment would need a separate evaluation using only past observations.
- **Conditional diagnosis.** The ranking metrics exclude missed events. The ranked channels suggest where to investigate and do not establish the cause of a failure.

## Project and references

Developed by Nayeon Kim and Nayoung Kim at Hanyang University. This repository is a fork of [nynnu/TSAD](https://github.com/nynnu/TSAD).

[Paper](docs/final/paper.pdf) · [Poster](docs/final/poster.pdf) · [DINOv2](https://github.com/facebookresearch/dinov2) · [SMD / OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset) · [TSB-AD](https://github.com/TheDatumOrg/TSB-AD)
