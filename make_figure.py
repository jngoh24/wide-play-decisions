"""Figure 1 of the README from results/placebo_deltas.csv and results/placebo_summary.csv (written by completion_check.py)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

p = pd.read_csv("results/placebo_deltas.csv").placebo_change
s = pd.read_csv("results/placebo_summary.csv", index_col=0).value
fig, ax = plt.subplots(figsize=(7.5, 3.6)); fig.patch.set_facecolor("#faf8f3"); ax.set_facecolor("#faf8f3")
ax.hist(p, bins=24, color="#bdb9ac", edgecolor="white")
ax.axvline(s.real_change, color="#c4552b", lw=2.5)
top = ax.get_ylim()[1]
ax.text(s.real_change, top * 0.97, f"  real tracking\n  {s.real_change:+.4f}", color="#c4552b", va="top", ha="left", fontsize=10)
ax.axvline(0, color="#6b6b63", lw=1, ls="--")
ax.set_xlabel("Change in log loss versus SkillCorner's pass-completion model alone (left = better)")
ax.set_ylabel(f"Shuffles (of {int(s.n_perm)})")
ax.set_title("Shuffling the defender measurements between passes removes the gain", fontsize=11, loc="left")
for k in ("top", "right"): ax.spines[k].set_visible(False)
fig.tight_layout(); Path("results").mkdir(exist_ok=True)
fig.savefig("results/placebo.png", dpi=160, facecolor=fig.get_facecolor())
print("saved results/placebo.png")
