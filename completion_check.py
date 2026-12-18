"""
One follow-up on the single positive result in completion.py, then we stop modeling.

    python completion_check.py --root opendata --cache cache            # about 5-10 minutes

The positive result: logistic model, ALL passes, "SkillCorner xpass + our tracking receiver features" (A4) beat the
xpass baseline by -0.0067 log loss, 99% interval [-0.0147, -0.0001]. The upper end is a hair below zero, it appeared in
1 of 4 specifications, and we ran 16 comparisons. So: is it real or is it luck? Three checks, all fixed in advance.

  1. PLACEBO  Shuffle the six tracking columns among passes of the SAME match (same values, wrong passes), refit, and record the
              change versus the baseline. Repeat 200 times. If our real result sits inside the shuffled results, it is noise.
              We report the share of shuffles that did at least as well as the real data (a p-value).
  2. SEEDS    The bootstrap interval uses random resampling. Recompute it with 5 different seeds. If the upper end flips above
              zero for some seeds, the result is too fragile to claim.
  3. WHICH    Add each tracking feature alone to the baseline (exploratory, no verdict, just where the gain comes from).

DECISION RULE (fixed now):
  Treat the gain as real-but-small only if (placebo p < 0.05) AND (the upper end stays below zero for at least 4 of 5 seeds).
  Otherwise report it as "no reliable gain over SkillCorner's xpass".
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from completion import prepare, design, TRK_COLS
from model import point_loss
from model_check import oof, boot


def delta(X, y, g, cols, base_cols, base_loss=None):
    l = point_loss(y, oof(X, y, g, cols, "logit", 0.3))
    return l, (l.mean() - base_loss.mean())


def main(root, cache="cache", n_perm=200, out="results"):
    d = prepare(root, cache, tracking=True)
    X, sets = design(d)
    y = d.ok.astype(int).values; g = d.match_id.values
    A1 = sets["A1  + SkillCorner xpass (baseline)"]
    A4 = sets["A4  xpass + our tracking receiver"]
    base_loss = point_loss(y, oof(X, y, g, A1, "logit", 0.3))
    real_loss = point_loss(y, oof(X, y, g, A4, "logit", 0.3))
    real = real_loss.mean() - base_loss.mean()
    p4 = oof(X, y, g, A4, "logit", 0.3); p1 = oof(X, y, g, A1, "logit", 0.3)
    print(f"\nPasses {len(y)} | baseline log loss {base_loss.mean():.4f} | with tracking {real_loss.mean():.4f} | "
          f"change {real:+.4f} | AUC {roc_auc_score(y, p1):.4f} -> {roc_auc_score(y, p4):.4f}")

    # 1. placebo: shuffle tracking columns within each match
    rng = np.random.default_rng(0)
    perm = []
    for i in range(n_perm):
        Xp = X.copy()
        for m in np.unique(g):
            idx = np.where(g == m)[0]
            sh = rng.permutation(idx)
            Xp.loc[idx, TRK_COLS] = X.loc[sh, TRK_COLS].values
        l = point_loss(y, oof(Xp, y, g, A4, "logit", 0.3))
        perm.append(l.mean() - base_loss.mean())
        if (i + 1) % 50 == 0:
            print(f"  placebo {i + 1}/{n_perm}")
    perm = np.array(perm)
    pval = (np.sum(perm <= real) + 1) / (n_perm + 1)
    print(f"\n1. PLACEBO: shuffled tracking changes log loss by {perm.mean():+.4f} on average "
          f"(range {perm.min():+.4f} to {perm.max():+.4f}); real data {real:+.4f}; "
          f"share of shuffles at least as good as real: p = {pval:.3f}")

    # 2. seeds
    ups = []
    print("\n2. BOOTSTRAP SEEDS (99% interval for the change vs baseline):")
    for s in range(5):
        est, lo, hi = boot(real_loss, base_loss, g, seed=s)
        ups.append(hi)
        print(f"   seed {s}: {est:+.4f} [{lo:+.4f}, {hi:+.4f}]  {'below zero' if hi < 0 else 'includes zero'}")
    n_below = sum(u < 0 for u in ups)

    # 3. which feature
    print("\n3. WHICH FEATURE (each alone added to the baseline; exploratory):")
    for c in TRK_COLS:
        l = point_loss(y, oof(X, y, g, A1 + [c], "logit", 0.3))
        est, lo, hi = boot(l, base_loss, g, lo=2.5, hi=97.5)
        print(f"   {c:20s} {est:+.4f} [{lo:+.4f}, {hi:+.4f}] (95%)")

    Path(out).mkdir(exist_ok=True)
    pd.DataFrame({"placebo_change": perm}).to_csv(Path(out) / "placebo_deltas.csv", index=False)
    pd.Series({"real_change": real, "p_value": pval, "seeds_below_zero": n_below, "n_perm": n_perm, "n_passes": len(y),
               "baseline_log_loss": base_loss.mean(), "with_tracking_log_loss": real_loss.mean()}).to_csv(
        Path(out) / "placebo_summary.csv", header=["value"])
    ok = (pval < 0.05) and (n_below >= 4)
    print("\nDECISION RULE: placebo p < 0.05 AND upper end below zero in >= 4 of 5 seeds ->",
          "REAL BUT SMALL" if ok else "NO RELIABLE GAIN over SkillCorner's xpass")
    print(f"   (placebo p = {pval:.3f}; seeds below zero: {n_below} of 5)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.root, a.cache, a.perms, a.out)
