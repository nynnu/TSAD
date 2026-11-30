from pathlib import Path
import numpy as np
import pandas as pd

d = Path(__file__).resolve().parent
x = np.loadtxt(d.parents[2] / "mv_data/SMD/test/machine-2-6.txt", delimiter=",")
profiles = pd.read_csv(d / "channel_profiles.csv").set_index(["entity", "channel"])
candidate = pd.read_csv(d / "stage1_test_combined_evidence_pre_gt.csv")
candidate = candidate[(candidate.entity == "machine-2-6") & (candidate.interval == 26)]
channels = candidate.channel.astype(int).tolist()
a, b = 27880, 28012
lo, hi = a - 100, b + 100
W, panel_h, left, right = 1100, 70, 80, 20
H = 70 + len(channels) * panel_h
parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<style>text{font:12px sans-serif;fill:#222}.grid{stroke:#ddd;stroke-width:1}.line{fill:none;stroke:#2563eb;stroke-width:1.2}</style>',
         '<text x="80" y="25" font-size="18">machine-2-6 · Stage1 candidates only · interval 26 [27880,28012)</text>',
         '<text x="80" y="45">Green: train q05–q95 · Orange: candidate window · channel axis: zero based</text>']
for idx, ch in enumerate(channels):
    top = 55 + idx * panel_h
    p = profiles.loc[("machine-2-6", ch)]
    vals = x[lo:hi, ch]
    ymin, ymax = float(min(vals.min(), p.fit_q05)), float(max(vals.max(), p.fit_q95))
    if ymax == ymin: ymax += 1
    def sy(y): return top + 55 - (y-ymin)/(ymax-ymin)*45
    def sx(t): return left + (t-lo)/(hi-lo)*(W-left-right)
    parts.append(f'<rect x="{sx(a):.1f}" y="{top}" width="{sx(b)-sx(a):.1f}" height="55" fill="#f59e0b" opacity=".18"/>')
    parts.append(f'<rect x="{left}" y="{sy(p.fit_q95):.1f}" width="{W-left-right}" height="{max(0.7,sy(p.fit_q05)-sy(p.fit_q95)):.1f}" fill="#16a34a" opacity=".18"/>')
    for g in range(3):
        yy=top+10+g*20
        parts.append(f'<line class="grid" x1="{left}" y1="{yy}" x2="{W-right}" y2="{yy}"/>')
    coords=' '.join(f'{sx(t):.1f},{sy(v):.1f}' for t,v in zip(range(lo,hi),vals))
    parts.append(f'<polyline class="line" points="{coords}"/>')
    parts.append(f'<text x="22" y="{top+33}">ch {ch}</text>')
parts.append(f'<text x="{left}" y="{H-8}">test tick, file relative (±100 tick context)</text></svg>')
(d / "examples/vlm_example_machine-2-6_iv26.svg").write_text('\n'.join(parts))
