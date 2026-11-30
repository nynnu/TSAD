#!/usr/bin/env python3
"""Join precomputed train-only evidence, then evaluate it against SMD GT labels.

The feature table is written before labels are read; GT is only used for the
subsequent descriptive evaluation. All intervals use [start, end) indexing.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
LABEL_DIR = ROOT / "mv_data/SMD/interpretation_label"
INPUTS = [
    "stage1_test_candidate_scores.csv",
    "stage1_test_daily_phase_scores.csv",
    "stage1_test_relation_context.csv",
]
KEY = ["entity", "interval", "start", "end_exclusive", "length", "channel"]


def labels_for(entity):
    result = []
    path = LABEL_DIR / f"{entity}.txt"
    if not path.exists():
        return result
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        span, channels = line.split(":", 1)
        a, b = map(int, span.split("-"))
        # SMD interpretation channels are one-based; convert to zero-based.
        result.append((a, b, {int(c.strip()) - 1 for c in channels.split(",") if c.strip()}))
    return result


def auc_rank(x, y):
    """Mann-Whitney AUC without sklearn; returns NaN for degenerate labels."""
    x = pd.Series(x, dtype=float)
    y = pd.Series(y).astype(bool)
    valid = x.notna()
    x, y = x[valid], y[valid]
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return np.nan
    ranks = x.rank(method="average")
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    frames = [pd.read_csv(OUT / name) for name in INPUTS]
    base = frames[0]
    for frame in frames[1:]:
        base = base.merge(frame.drop(columns=["stage1_spike_score"], errors="ignore"),
                          on=KEY, how="left", validate="one_to_one")
    # Freeze a feature-only artifact before looking at GT.
    feature_path = OUT / "stage1_test_combined_evidence_pre_gt.csv"
    base.to_csv(feature_path, index=False)

    all_labels = {e: labels_for(e) for e in base.entity.unique()}
    gt_flags, overlap_fractions = [], []
    for row in base.itertuples(index=False):
        any_overlap = False
        covered = np.zeros(int(row.end_exclusive - row.start), dtype=bool)
        for a, b, channels in all_labels[row.entity]:
            if row.channel not in channels:
                continue
            lo, hi = max(int(row.start), a), min(int(row.end_exclusive), b)
            if lo < hi:
                any_overlap = True
                covered[lo - int(row.start):hi - int(row.start)] = True
        gt_flags.append(any_overlap)
        overlap_fractions.append(float(covered.mean()) if len(covered) else 0.0)
    base["gt_channel_overlap"] = gt_flags
    base["gt_labeled_tick_fraction"] = overlap_fractions
    gt_path = OUT / "stage1_test_combined_evidence_gt.csv"
    base.to_csv(gt_path, index=False)

    # Higher values mean more evidence for an unusual event. Some features are
    # context/reliability measures rather than anomaly scores; direction is noted.
    metrics = {
        "self_range_outside_fraction": ("test_fraction_outside_fit_q05_q95", "high=more"),
        "self_max_deviation_iqr": ("test_max_deviation_over_fit_iqr", "high=more"),
        "self_longest_outside_run": ("test_longest_outside_run", "high=more"),
        "self_max_step_q99_ratio": ("test_max_step_over_fit_q99", "high=more"),
        "daily_phase_max_surprise": ("daily_phase_max_tail_surprise", "high=more"),
        "daily_phase_fraction_p01": ("daily_phase_fraction_p_lt_0_01", "high=more"),
        "daily_train_shape_repeatability": ("train_daily_shape_correlation", "high=more reliable repetition"),
        "daily_vs_global_advantage": ("phase_minus_global_max_surprise", "positive=phase more surprising"),
        "relation_break_max_q99": ("relation_break_max_q99_ratio", "high=more"),
        "relation_break_fraction": ("relation_break_fraction_gt_q99", "high=more"),
        "group_shared_amp_q99": ("group_shared_amp_q99_ratio", "high=shared mode"),
        "group_off_axis_q99": ("group_off_axis_q99_ratio", "high=relationship change"),
        "group_effective_channels": ("group_pc1_effective_channels", "high=broader group"),
        "group_support_ge2_fraction": ("group_fraction_support_ge2", "high=broader support"),
    }
    rows = []
    for name, (col, direction) in metrics.items():
        g, n = base.loc[base.gt_channel_overlap, col], base.loc[~base.gt_channel_overlap, col]
        rows.append({"feature": name, "column": col, "interpretation": direction,
                     "gt_n": int(g.notna().sum()), "non_gt_n": int(n.notna().sum()),
                     "gt_median": g.median(), "non_gt_median": n.median(),
                     "median_difference_gt_minus_non_gt": g.median() - n.median(),
                     "auc_gt_positive": auc_rank(base[col], base.gt_channel_overlap)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "gt_evidence_feature_summary.csv", index=False)

    per_entity = []
    for entity, part in base.groupby("entity"):
        pos, neg = int(part.gt_channel_overlap.sum()), int((~part.gt_channel_overlap).sum())
        per_entity.append({"entity": entity, "candidate_channel_rows": len(part),
                           "gt_rows": pos, "non_gt_rows": neg,
                           "gt_fraction": pos / len(part) if len(part) else np.nan,
                           "gt_labeled_ticks_median": part.loc[part.gt_channel_overlap, "gt_labeled_tick_fraction"].median()})
    pd.DataFrame(per_entity).to_csv(OUT / "gt_evidence_entity_summary.csv", index=False)

    # Check whether the broad effects persist across entities and whether the
    # any-overlap label rule is driving them. These are sensitivity summaries.
    macro_rows = []
    for name, (col, direction) in metrics.items():
        aucs = []
        for entity, part in base.groupby("entity"):
            if part.gt_channel_overlap.nunique() < 2:
                continue
            value = auc_rank(part[col], part.gt_channel_overlap)
            if np.isfinite(value):
                aucs.append(value)
        macro_rows.append({"feature": name, "column": col, "entities_with_both_classes": len(aucs),
                           "entity_macro_auc": float(np.mean(aucs)) if aucs else np.nan,
                           "entity_auc_median": float(np.median(aucs)) if aucs else np.nan,
                           "entities_auc_gt_0_5": int(np.sum(np.array(aucs) > .5)),
                           "entities_auc_gt_0_6": int(np.sum(np.array(aucs) > .6))})
    pd.DataFrame(macro_rows).to_csv(OUT / "gt_evidence_entity_macro_auc.csv", index=False)
    # Any label overlap is useful for recall-oriented review but may include a
    # single boundary tick. Report feature separation at stronger overlap too.
    sens_rows = []
    for threshold in (0.0, 0.25, 0.5, 0.75):
        positive = base.gt_labeled_tick_fraction > threshold
        for name, (col, direction) in metrics.items():
            g, n = base.loc[positive, col], base.loc[~positive, col]
            sens_rows.append({"minimum_labeled_tick_fraction_exclusive": threshold,
                              "feature": name, "positive_n": int(positive.sum()),
                              "gt_median": g.median(), "other_median": n.median(),
                              "auc": auc_rank(base[col], positive)})
    pd.DataFrame(sens_rows).to_csv(OUT / "gt_evidence_overlap_sensitivity.csv", index=False)

    lines = ["# Stage1 후보 근거와 GT의 사후 대조", "",
             "## 해석 범위", "",
             "- 모든 특징은 train 기준 및 Stage1 후보 구간만으로 먼저 결합해 `stage1_test_combined_evidence_pre_gt.csv`에 저장했다.",
             "- 그 다음 SMD interpretation label을 읽어 후보의 채널별 GT 중첩을 표시했다. GT는 특징 산출이나 임계값 설정에 쓰지 않았다.",
             "- GT 양성은 해당 Stage1 후보 [start,end)와 같은 채널의 라벨 구간이 1 tick 이상 겹치는 경우다. `gt_labeled_tick_fraction`은 후보 길이 중 라벨과 겹친 비율이다.",
             "- 후보 구간 행은 겹칠 수 있고 Stage1이 만든 후보에 한정되므로 아래 AUC/중앙값은 설명적 비교다. 독립 샘플 성능이나 인과 증거로 해석하면 안 된다.", "",
             "## GT 후보와 비GT 후보의 특징 비교", "",
             "| 특징 | GT 중앙값 | 비GT 중앙값 | GT-비GT | AUC (높은 값=GT) |", "|---|---:|---:|---:|---:|"]
    for r in summary.itertuples(index=False):
        lines.append(f"| {r.feature} | {r.gt_median:.4g} | {r.non_gt_median:.4g} | {r.median_difference_gt_minus_non_gt:.4g} | {r.auc_gt_positive:.3f} |")
    lines += ["", "## Entity 간 일관성", "",
              "`gt_evidence_entity_macro_auc.csv`는 두 클래스가 모두 있는 Entity 안에서만 AUC를 계산한 뒤 Entity별로 평균한다. 특정 Entity가 샘플 수가 많아 전체 결과를 좌우하는 문제를 줄이는 기술 통계다. Entity 수가 28보다 적을 수 있고, 작은 수의 라벨 구간에 민감하다.",
              "`gt_evidence_overlap_sensitivity.csv`는 라벨과 1 tick만 겹쳐도 양성으로 보는 기본 기준 외에, 후보 길이의 25%, 50%, 75% 초과가 라벨인 경우를 비교한다.", "",
              "## 다음 해석 원칙", "",
              "- self 특징은 채널 자신의 train 분포/변화량에서 얼마나 벗어났는지 설명한다.",
              "- daily-phase 특징은 train에서 반복성이 확인된 채널에 한해 상대 위상 패턴과 맞지 않는 정도를 설명한다. timestamp가 없는 SMD에서 위상은 파일 첫 행 기준이다.",
              "- relation-break는 train에서 안정적으로 관찰된 채널쌍 관계가 테스트 후보에서 어긋난 정도다. shared-amplitude는 여러 채널의 공동 이동 가능성, off-axis는 train의 공동 방향에서 벗어남을 뜻한다. PC 투영값만으로 그룹 이상을 선언하지 않고 동시 support/effective channel 수를 같이 본다.",
              "- 의미/측정 역할은 관측값만으로 알 수 없으므로 VLM에는 원인 단정 대신 관찰 가능한 근거와 신뢰도를 전달한다.", ""]
    (OUT / "gt_evidence_comparison_report.md").write_text("\n".join(lines))
    method = {"feature_table": feature_path.name, "gt_table": gt_path.name,
              "label_dir": str(LABEL_DIR), "positive_definition": "same entity and zero-based channel; half-open intervals overlap by at least one tick",
              "warning": "Post-hoc descriptive analysis restricted to Stage1 candidate rows; overlapping windows and entity clustering mean AUC is not an independent-sample estimate."}
    (OUT / "gt_evidence_evaluation_method.json").write_text(json.dumps(method, indent=2) + "\n")
    print(f"feature rows={len(base)} GT={sum(gt_flags)} nonGT={len(base)-sum(gt_flags)}")
    print(summary[["feature", "gt_median", "non_gt_median", "auc_gt_positive"]].to_string(index=False))


if __name__ == "__main__":
    main()
