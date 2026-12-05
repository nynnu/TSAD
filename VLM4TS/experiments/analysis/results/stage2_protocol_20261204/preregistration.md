# Pre-registered comparison for the full terra run (written 2026-12-04, before the run)
Run: stage2_rca.py, gpt-6.1-terra, effort none, all 238 Stage1 intervals (139 with labelled ticks).
Primary: VLM order (candidates by VLM score, ties by Z) vs the strongest label-free floor of the event protocol,
  raw robust-z peak over the interval (HR@100 0.681 tick-weighted, 0.673 event-weighted), and vs Stage1 peak Z.
Report: HR@100, HR@150, NDCG@5; tick-weighted AND event-weighted; interval-level bootstrap CI of the difference.
Subsets: all events; ambiguous events (cv of candidates' peak Z < 1.706, list in ambiguous_events.json).
Note: the step-2 check found statistics are NOT weaker on the ambiguous half (event-weighted lift 0.55 vs 0.47 on the clear half),
  so this subset is kept as registered but is not expected to favour the VLM.
Decision: the VLM is kept as a ranker only if it beats the raw-rz-peak floor with CI > 0 on HR@100 under both weightings.
  Otherwise the final Stage2 = statistical ranking + VLM explanation (checked for faithfulness in step 4).

## Addendum (written while the run was at ~90/238, before any full-run result was read)
Evidence so far: raw-domain deviation ranks candidates far better than Stage1 Z (E0 AUC 0.81-0.85 vs 0.67); Stage1 candidates hold only
0.767 of each event's labelled channels (raw-rz top-16: 0.796, union: 0.877), so candidate recall caps every ranking built on them.
Pre-registered fusion (parameter-free, one rule only): within the Stage1 candidates, order by rankdata(VLM score) + rankdata(raw rz peak);
the rest by raw rz peak. Compared with raw rz peak alone, same weightings, same bootstrap. It is kept only if CI > 0 on HR@100 under both weightings.

## Result of the candidate run (238/238, 12-05) and registration for the all-channel run (written at 28/238 of that run, before reading it)
Candidate run: fused - raw rz peak, HR@100: tick +0.055 [-0.012, +0.143], event +0.032 [-0.002, +0.064] -> primary criterion NOT met.
Registered ambiguous subset: fused - raw rz peak, HR@100: tick +0.146 [+0.008, +0.319], event +0.070 [+0.017, +0.124] -> met on that subset.
All-channel run (every non-constant channel shown): same primary criterion (fused vs raw rz peak, HR@100, CI > 0 under both weightings),
same secondary subset; fusion rule unchanged (rank sum over all shown channels). No other variant will be reported as a result.

## Result of the all-channel run (238/238, 12-05, cost $3.47)
Primary: fused - raw rz peak, HR@100: tick +0.067 [+0.008, +0.150], event +0.041 [+0.010, +0.070] -> primary criterion MET.
  (HR@150 +0.040 [+0.000, +0.087] / +0.028 [-0.005, +0.060]; NDCG@5 +0.051 [-0.018, +0.143] / +0.026 [-0.010, +0.059])
Ambiguous subset: HR@100 tick +0.129 [+0.007, +0.298], event +0.066 [+0.023, +0.110]; NDCG@5 +0.151 [+0.014, +0.333] / +0.074 [+0.023, +0.126].
VLM alone vs Stage1 peak Z: CI > 0 on all three metrics under event weighting. VLM alone vs raw rz peak: not significant.
Per-interval AUC over all shown channels: VLM 0.834, Stage1 peak Z 0.829, raw rz peak 0.826; Spearman(VLM, raw rz) 0.53.
Explanations (7678 channels): change-claim AUC 0.789, direction agreement 0.83 (lower bound; top mismatches are checker misparses of
"pulse ... falls back" sentences), mentioned indices in band 0.86.
Final Stage2 = all non-constant channels shown to the VLM; order by rankdata(VLM score) + rankdata(raw rz peak); VLM sentence as explanation.
