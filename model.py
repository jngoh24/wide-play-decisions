"""
Gate 1: does context beat location alone at predicting a shot within 10 s of a wide decision?

    python model.py --cache cache

Reads cache/decisions_tracking.csv if present (tracking features), else cache/decisions.csv.
Dependencies: pandas, numpy, scikit-learn.

Rows: decisions whose action is pass_to_box, pass_att3, recycle or lost_ball.
      (shots are excluded: they always have shot10 = True. 'other' is excluded: 67 rows of fouls/unknowns.)
Target: shot10 (same team shoots within 10 s after the possession ends).
Validation: leave-one-match-out (20 folds). Every prediction comes from a model that never saw that match.

Feature sets (each adds to the one before it)
  A  location only      : distance to goal line at release, distance from center line, wide vs half-space
  B  + action           : which of the four things he actually did
  C  + SkillCorner      : SkillCorner's pressure / space / time-to-impact / difficulty / option-ease labels and EPV at reception
  D  + tracking         : our own measurements (nearest defender, defenders in the box, goal-side defenders...) and his prior run
  E  + both             : C and D together
Left out on purpose: epv_total, possession_epv_for_end (they describe the outcome), carry / opponents bypassed / duration
(measured during the possession, so they partly encode how it unfolded).

Reported: log loss and Brier (lower is better), ROC-AUC and PR-AUC (higher is better), and for C, D, E the change in
log loss versus B with a 95% interval from resampling whole matches. If the interval includes 0, the extra
information has not been shown to help.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ACTIONS = ["pass_to_box", "pass_att3", "recycle", "lost_ball"]
LOC = ["dist_goal_line_end", "abs_y_end"]
PRESSURE_ORDER = {"no_pressure": 0, "low_pressure": 1, "medium_pressure": 2, "high_pressure": 3, "very_high_pressure": 4}
SC_CAT = ["space_constraint_start", "time_to_impact_start", "reception_difficulty_start", "passing_option_ease_start",
          "time_to_impact_end", "passing_option_ease_end"]
SC_NUM = ["possession_epv_for_start"]
TRK = ["nearest_opp_m", "opp_within5", "opp_within10", "att_in_box", "def_in_box_ex_gk", "def_goalside"]


def design(d: pd.DataFrame):
    X = pd.DataFrame(index=d.index)
    X["dist_goal_line_end"] = d.dist_goal_line_end
    X["abs_y_end"] = d.abs_y_end
    X["side_wide"] = (d.side == "wide").astype(float)
    sets = {"A  location only": list(X.columns)}
    act = pd.get_dummies(d.action).reindex(columns=ACTIONS, fill_value=0).astype(float).add_prefix("act_")
    X = pd.concat([X, act], axis=1)
    sets["B  + action"] = sets["A  location only"] + list(act.columns)

    sc = pd.DataFrame(index=d.index)
    for c in ("overall_pressure_start", "overall_pressure_end"):
        if c in d: sc[c] = d[c].map(PRESSURE_ORDER)
    for c in SC_NUM:
        if c in d: sc[c] = d[c]
    cats = [c for c in SC_CAT if c in d]
    if cats:
        sc = pd.concat([sc, pd.get_dummies(d[cats].fillna("missing"), prefix=cats).astype(float)], axis=1)
    X = pd.concat([X, sc], axis=1)
    sets["C  + SkillCorner labels"] = sets["B  + action"] + list(sc.columns)

    have_trk = f"{TRK[0]}_rec" in d
    if have_trk:
        t = pd.DataFrame(index=d.index)
        for k in TRK:
            for tag in ("rec", "rel"):
                if f"{k}_{tag}" in d: t[f"{k}_{tag}"] = d[f"{k}_{tag}"]
        t["has_run"] = (d.prior_run != "none").astype(float)
        X = pd.concat([X, t], axis=1)
        sets["D  + tracking & run"] = sets["B  + action"] + list(t.columns)
        sets["E  + SkillCorner + tracking"] = sets["C  + SkillCorner labels"] + list(t.columns)
    return X, sets, have_trk


def oof_predict(X, y, groups, cols, C=0.3):
    p = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, max_iter=2000))
        m.fit(X.iloc[tr][cols], y[tr])
        p[te] = m.predict_proba(X.iloc[te][cols])[:, 1]
    return np.clip(p, 1e-6, 1 - 1e-6)


def point_loss(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_diff(loss_a, loss_b, groups, n=3000, seed=0):
    """mean(loss_a - loss_b) with 95% interval from resampling whole matches."""
    df = pd.DataFrame(dict(g=groups, d=loss_a - loss_b)).groupby("g").d.agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(df), size=(n, len(df)))
    s, c = df["sum"].values, df["count"].values
    est = s[idx].sum(1) / c[idx].sum(1)
    return df["sum"].sum() / df["count"].sum(), np.percentile(est, 2.5), np.percentile(est, 97.5)


def main(cache="cache"):
    f = Path(cache) / "decisions_tracking.csv"
    if not f.exists():
        f = Path(cache) / "decisions.csv"
    d = pd.read_csv(f)
    d = d[d.action.isin(ACTIONS)].reset_index(drop=True)
    X, sets, have_trk = design(d)
    y = d.shot10.astype(int).values
    g = d.match_id.values
    print(f"file: {f.name} | decisions: {len(d)} | shots within 10 s: {y.sum()} ({y.mean():.1%}) | matches: {len(set(g))}")
    if not have_trk:
        print("(no tracking columns found: sets D and E are skipped. Run decisions.py with --tracking.)")

    # no-model reference: always predict the training-fold base rate
    p0 = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        p0[te] = y[tr].mean()
    rows, loss = [], {}
    rows.append(("0  no model (base rate)", point_loss(y, p0).mean(), brier_score_loss(y, p0),
                 0.5, average_precision_score(y, p0)))  # a constant prediction has no ranking skill
    preds = {}
    for name, cols in sets.items():
        p = oof_predict(X, y, g, cols)
        preds[name] = p; loss[name] = point_loss(y, p)
        rows.append((name, loss[name].mean(), brier_score_loss(y, p), roc_auc_score(y, p), average_precision_score(y, p)))
    res = pd.DataFrame(rows, columns=["model", "log_loss", "brier", "roc_auc", "pr_auc"]).set_index("model").round(4)
    pd.set_option("display.width", 200)
    print("\nLeave-one-match-out results\n", res)

    base = "B  + action"
    print(f"\nChange in log loss versus '{base}' (negative = better), 95% interval from resampling matches")
    for name in sets:
        if name.startswith(("C", "D", "E")):
            est, lo, hi = boot_diff(loss[name], loss[base], g)
            verdict = "helps" if hi < 0 else ("hurts" if lo > 0 else "not shown to help")
            print(f"  {name:32s} {est:+.4f}  [{lo:+.4f}, {hi:+.4f}]  -> {verdict}")
    est, lo, hi = boot_diff(loss[base], loss["A  location only"], g)
    print(f"  {'B vs A (does action add?)':32s} {est:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    out = d[["match_id", "event_id", "action", "shot10"]].copy()
    for name, p in preds.items():
        out["p_" + name[0]] = p
    out.to_csv(Path(cache) / "model_oof.csv", index=False)
    print(f"\nsaved {Path(cache) / 'model_oof.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    main(ap.parse_args().cache)
