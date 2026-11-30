from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

d = Path(__file__).resolve().parent
row = pd.read_csv(d / "stage1_test_combined_evidence_gt.csv")
row = row[(row.entity == "machine-1-5") & (row.interval == 10) & (row.channel == 3)].iloc[0]
x = np.loadtxt(d.parents[2] / "mv_data/SMD/test/machine-1-5.txt", delimiter=",")
profiles = pd.read_csv(d / "channel_profiles.csv").set_index(["entity", "channel"])
a, b = int(row.start), int(row.end_exclusive)
lo, hi = max(0, a - 100), min(len(x), b + 100)
fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
for ax, ch in zip(axes, [1, 2, 3]):
    p = profiles.loc[("machine-1-5", ch)]
    ax.plot(np.arange(lo, hi), x[lo:hi, ch], lw=1)
    ax.axhspan(p.fit_q05, p.fit_q95, color="green", alpha=.15, label="train q05–q95")
    ax.axvspan(a, b, color="orange", alpha=.2, label="candidate")
    ax.set_ylabel(f"ch {ch}")
    ax.grid(alpha=.2)
axes[0].set_title("machine-1-5 interval 10 [14496,14552): train range and candidate")
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("test tick (file relative)")
fig.tight_layout()
fig.savefig(d / "examples/vlm_example_machine-1-5_iv10.png", dpi=130)
