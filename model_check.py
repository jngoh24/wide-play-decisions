"""
Bounded robustness check for Gate 1. Run AFTER model.py:   python model_check.py --cache cache

Question: was the "tracking/SkillCorner context does not help" result just a weak model?
Everything here was fixed BEFORE looking at results; do not add variants after seeing them.

Variants (each compared with the SAME model class using only location + action, "B"):
  1. Logistic, B + compact tracking (4 release-moment features), at C = 0.03, 0.1, 0.3
  2. Boosted trees (sklearn HistGradientBoosting, shallow, strongly regularized):
       B + compact tracking | B + full tracking | B + SkillCorner labels | B + both
Validation: leave-one-match-out, same as model.py.

KILL RULE: a variant counts as "context helps" only if the 99% interval for the change in log loss versus its own B
is entirely below zero. (99% instead of 95% because we look at about ten variants.)
If none passes, the answer is a null and we stop tuning.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from model import ACTIONS, design, point_loss

COMPACT = ["nearest_opp_m_rel", "def_in_box_ex_gk_rel", "def_goalside_rel", "att_in_box_rel"]


def oof(X, y, g, cols, kind, C=0.3):
    p = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        if kind == "logit":
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        else:
            m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=40,
                                               l2_regularization=1.0, random_state=0)
        m.fit(X.iloc[tr][cols], y[tr])
        p[te] = m.predict_proba(X.iloc[te][cols])[:, 1]
    return np.clip(p, 1e-6, 1 - 1e-6)


def boot(loss_a, loss_b, g, lo=0.5, hi=99.5, n=3000, seed=0):
    df = pd.DataFrame(dict(g=g, d=loss_a - loss_b)).groupby("g").d.agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(df), size=(n, len(df)))
    s, c = df["sum"].values, df["count"].values
    est = s[idx].sum(1) / c[idx].sum(1)
    return df["sum"].sum() / df["count"].sum(), np.percentile(est, lo), np.percentile(est, hi)


def main(cache="cache"):
    f = Path(cache) / "decisions_tracking.csv"
    if not f.exists():
        f = Path(cache) / "decisions.csv"
    d = pd.read_csv(f)
    d = d[d.action.isin(ACTIONS)].reset_index(drop=True)
    X, sets, have_trk = design(d)
    y = d.shot10.astype(int).values; g = d.match_id.values
    B = sets["B  + action"]; SC = [c for c in sets["C  + SkillCorner labels"] if c not in B]
    comp = [c for c in COMPACT if c in X] if have_trk else []
    full = [c for c in sets.get("D  + tracking & run", B) if c not in B]
    print(f"file: {f.name} | decisions {len(d)} | shots {y.sum()} | tracking features: {'yes' if have_trk else 'NO (those variants skipped)'}")

    rows = []

    def compare(name, base_loss, cols, kind, C=0.3):
        p = oof(X, y, g, cols, kind, C)
        l = point_loss(y, p)
        est, lo, hi = boot(l, base_loss, g)
        verdict = "HELPS" if hi < 0 else ("hurts" if lo > 0 else "no clear effect")
        rows.append((name, l.mean(), est, lo, hi, verdict))

    for C in (0.03, 0.1, 0.3):
        bl = point_loss(y, oof(X, y, g, B, "logit", C))
        if comp:
            compare(f"logit C={C}: B + compact tracking", bl, B + comp, "logit", C)
        compare(f"logit C={C}: B + SkillCorner", bl, B + SC, "logit", C)
    bl = point_loss(y, oof(X, y, g, B, "gb"))
    rows.insert(0, ("(boosted trees: B baseline)", bl.mean(), 0.0, np.nan, np.nan, "reference"))
    if comp:
        compare("boosted: B + compact tracking", bl, B + comp, "gb")
    if full:
        compare("boosted: B + full tracking & run", bl, B + full, "gb")
    compare("boosted: B + SkillCorner", bl, B + SC, "gb")
    if full:
        compare("boosted: B + SkillCorner + tracking", bl, B + SC + full, "gb")

    res = pd.DataFrame(rows, columns=["variant", "log_loss", "change_vs_own_B", "ci99_lo", "ci99_hi", "verdict"]).round(4)
    pd.set_option("display.width", 220, "display.max_colwidth", 48)
    print("\n", res.to_string(index=False))
    n_help = (res.verdict == "HELPS").sum()
    print(f"\nKill rule: {n_help} variant(s) passed. " +
          ("Context helps in at least one specification; look at which and why before trusting it." if n_help
           else "None passed: treat as a null and stop tuning."))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    main(ap.parse_args().cache)
