"""Post-hoc channel-ranking evaluation for the three VLM prompt pilots.

GT labels are read only here, after VLM outputs are frozen. Stage2 score ranks
first; ties are broken by the original Stage1 spike score, then channel ID.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "mv_data" / "SMD"
STAGE1 = HERE / "stage1_test_combined_evidence_pre_gt.csv"
RESULTS = HERE / "vlm_three_pilot_results_continuous"
OUT = RESULTS / "gt_ranking_evaluation"
PILOTS = [
    ("machine-2-6", 26),
    ("machine-2-7", 23),
    ("machine-3-10", 18),
]
KS = [1, 3, 5, 8]
SOTA_PS = [100, 150]


def gt_channels_for_overlap(entity, start, end):
    """Union 0-based GT channels for annotation spans overlapping [start,end)."""
    found = set()
    label_path = DATA / "interpretation_label" / f"{entity}.txt"
    spans = []
    for line in label_path.read_text().splitlines():
        span, channels = line.strip().split(":")
        a, b_inclusive = map(int, span.split("-"))
        b = b_inclusive + 1
        if a < end and start < b:
            chs = {int(c) - 1 for c in channels.split(",")}
            found.update(chs)
            spans.append((a, b, chs))
    return found, spans


def ranking_metrics(order, gt, n_candidates):
    row = {}
    for k in KS:
        selected = order[:k]
        hits = len(set(selected) & gt)
        row[f"precision_at_{k}"] = hits / len(selected) if selected else 0.0
        row[f"recall_at_{k}"] = hits / len(gt) if gt else 0.0
    hits_all = len(set(order) & gt)
    row["precision_all"] = hits_all / n_candidates if n_candidates else 0.0
    row["recall_all"] = hits_all / len(gt) if gt else 0.0
    # Average precision with GT channels absent from candidates counted as misses.
    hit_count = 0
    ap = 0.0
    for idx, channel in enumerate(order, 1):
        if channel in gt:
            hit_count += 1
            ap += hit_count / idx
    row["average_precision"] = ap / len(gt) if gt else 0.0
    # Match experiments/sota_comparison/eval/eval_channel.py::hit exactly:
    # k=floor(P% * |GT|), capped by the available ranking length.
    for percent in SOTA_PS:
        k = min(int(percent / 100 * len(gt)), len(order))
        selected = order[:k]
        hits = len(set(selected) & gt)
        row[f"HitRate@{percent}%"] = hits / len(gt) if gt else 0.0
        row[f"Precision@{percent}%"] = hits / len(selected) if selected else 0.0
    return row


def main():
    stage1 = pd.read_csv(STAGE1)
    per_window = []
    for entity, interval in PILOTS:
        result_path = RESULTS / f"{entity}_iv{interval}.json"
        record = json.loads(result_path.read_text())
        candidates = stage1[(stage1.entity == entity) & (stage1.interval == interval)].copy()
        candidates["channel"] = candidates.channel.astype(int)
        candidates["stage1_spike_score"] = candidates.stage1_spike_score.astype(float)
        stage1_score = dict(zip(candidates.channel, candidates.stage1_spike_score))
        stage2_scores = {
            int(ch): int(info["score"])
            for ch, info in record["response"]["channel_scores"].items()
        }
        ids = sorted(stage2_scores)
        if set(ids) != set(candidates.channel):
            raise ValueError(f"Candidate mismatch for {entity} interval {interval}")

        start = int(candidates.start.iloc[0])
        end = int(candidates.end_exclusive.iloc[0])
        gt, gt_spans = gt_channels_for_overlap(entity, start, end)
        stage1_order = sorted(ids, key=lambda ch: (-stage1_score[ch], ch))
        stage2_order = sorted(ids, key=lambda ch: (-stage2_scores[ch], -stage1_score[ch], ch))
        covered = len(set(ids) & gt)
        common = {
            "entity": entity,
            "interval": interval,
            "start": start,
            "end_exclusive": end,
            "n_candidates": len(ids),
            "n_gt_channels": len(gt),
            "n_gt_in_candidates": covered,
            "candidate_gt_recall": covered / len(gt) if gt else 0.0,
            "gt_channels_0based": ",".join(map(str, sorted(gt))),
            "overlapping_gt_spans": json.dumps(
                [{"start": a, "end_exclusive": b, "n_channels": len(chs)} for a, b, chs in gt_spans]
            ),
            "stage1_order": ",".join(map(str, stage1_order)),
            "stage2_order_score_then_stage1": ",".join(map(str, stage2_order)),
        }
        for method, order in (("stage1", stage1_order), ("stage2", stage2_order)):
            metrics = ranking_metrics(order, gt, len(ids))
            per_window.append({**common, "method": method, **metrics})

    OUT.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(per_window)
    detail.to_csv(OUT / "per_window_metrics.csv", index=False)
    metric_cols = [c for c in detail.columns if c.startswith(("precision_", "recall_", "HitRate@", "Precision@", "average_precision"))]
    macro = detail.groupby("method", as_index=False)[metric_cols].mean()
    macro.to_csv(OUT / "macro_summary.csv", index=False)
    print("Per-window metrics")
    print(detail[["entity", "method", "n_candidates", "n_gt_channels", "candidate_gt_recall",
                  "precision_at_1", "recall_at_1", "precision_at_3", "recall_at_3",
                  "precision_at_5", "recall_at_5", "precision_at_8", "recall_at_8",
                  "HitRate@100%", "Precision@100%", "HitRate@150%", "Precision@150%",
                  "average_precision"]].round(4).to_string(index=False))
    print("\nMacro average")
    print(macro.round(4).to_string(index=False))
    stage1_m = macro[macro.method == "stage1"].iloc[0]
    stage2_m = macro[macro.method == "stage2"].iloc[0]
    print("\nStage2 - Stage1")
    print((stage2_m[metric_cols].astype(float) - stage1_m[metric_cols].astype(float)).round(4).to_string())
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
