"""
Completion test: does anything beat SkillCorner's own pass-completion model?

    python completion.py --root opendata --cache cache            # SkillCorner columns only (no tracking needed)
    python completion.py --root opendata --cache cache --tracking # adds our receiver-side tracking features

Needs ingest.py, decisions.py, model.py, model_check.py in the same folder, and cache/decisions.csv
(or decisions_tracking.csv). Dependencies: pandas, numpy, scikit-learn.

Target: the pass reached a teammate (pass_outcome == "successful"; offside passes dropped).
Rows: decisions whose action is pass_to_box or pass_att3 and that link to a targeted passing option.
Two populations: ALL such passes, and BOX passes only (crosses and other passes into the box), because
SkillCorner's completion model is weakest there.

Feature sets
  A0  location + action                       (distance to goal line, distance from center line, wide/half-space, box pass or not)
  A1  A0 + SkillCorner xpass_completion       <- THE BASELINE: SkillCorner's own model of whether this pass completes
  A2  A0 + SkillCorner receiver context       (target's separation at the start of the option, height of the opposing defensive line,
                                               dangerous / difficult-target flags: all known before the pass)
  A3  A1 + SkillCorner receiver context
  A4  A1 + our tracking receiver features     (nearest opponent to the receiver, opponents within 3 m / 5 m, opponents in the passing
                                               lane, tracked passer-receiver distance, receiver in the box)       [--tracking]
  A5  A1 + A2 + A4                                                                                              [--tracking]

  P   PROBE: A1 + separation_end and passer-target distance at the end of the option. These are measured after the pass
      begins and can carry information about how it ended. If P looks good while A2/A3 do not, the gain is a leak, not signal.
      (In the first run exactly that happened, so they were moved out of A2/A3.)

Left out on purpose because they only exist for completed passes (using them would leak the answer):
  pass_distance, received_in_space, anything measured at reception.

KILL RULE (fixed before running): a set "adds information" only if its 99% interval for the change in log loss versus A1
is entirely below zero. The probe P is never counted. 99% because we look at several sets, two model classes and two populations. If none passes,
SkillCorner's xpass_completion already captures what we can measure, and that is the answer.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from ingest import load_events, load_match_meta, load_tracking
from model import point_loss
from model_check import oof, boot

BOX_DEPTH, BOX_HALF_W = 16.5, 20.16
CTX_COLS = ["separation_start", "last_defensive_line_x_start", "dangerous", "difficult_pass_target"]   # known before the pass
END_COLS = ["separation_end", "distance_to_player_in_possession_end"]   # measured at the END of the option: leakage probe only
TRK_COLS = ["recv_nearest_opp_m", "recv_opp_within3", "recv_opp_within5", "lane_opp", "recv_dist_m", "recv_in_box"]


def targeted_options(root, match_ids=None) -> pd.DataFrame:
    ev = load_events(root, match_ids)
    po = ev[(ev.event_type == "passing_option") & (ev.targeted == True)]  # noqa: E712
    keep = ["match_id", "associated_player_possession_event_id", "player_id", "xpass_completion"] + \
           [c for c in CTX_COLS + END_COLS if c in po.columns]
    t = po[keep].rename(columns={"associated_player_possession_event_id": "event_id", "player_id": "receiver_id"})
    return t.drop_duplicates(["match_id", "event_id"])


def add_receiver_tracking(d: pd.DataFrame, root, cache="cache") -> pd.DataFrame:
    rows = []
    for mid, g in d.groupby("match_id"):
        mid = int(mid)
        try:
            meta = load_match_meta(root, mid)
            trk, _, _ = load_tracking(root, mid, cache)
        except Exception as e:
            print(f"match {mid}: tracking unavailable ({str(e)[:80]})")
            continue
        pl = meta["players"].set_index("player_id")
        team = pl.team_id.to_dict()
        half_L = meta["pitch"][0] / 2.0
        trk = trk.sort_values("frame").set_index("frame")
        frames = trk.index.unique().values
        for _, r in g.iterrows():
            rec = dict(match_id=mid, event_id=r.event_id)
            if pd.isna(r.receiver_id):
                rows.append(rec); continue
            j = np.abs(frames - int(r.frame_end)).argmin(); f = int(frames[j])
            if abs(f - int(r.frame_end)) > 3:
                rows.append(rec); continue
            cur = trk.loc[f]
            if isinstance(cur, pd.Series):
                cur = cur.to_frame().T
            me = cur[cur.player_id == int(r.player_id)]
            rv = cur[cur.player_id == int(r.receiver_id)]
            if not len(me) or not len(rv):
                rows.append(rec); continue
            px, py = float(me.x.iloc[0]), float(me.y.iloc[0])
            dp, dm = np.hypot(px - r.x_end, py - r.y_end), np.hypot(px + r.x_end, py + r.y_end)
            if min(dp, dm) > 3.0:
                rows.append(rec); continue          # orientation unclear: leave NaN
            sgn = 1.0 if dp <= dm else -1.0
            x = cur.x.values * sgn; y = cur.y.values * sgn
            tm = cur.player_id.map(team).values
            opp = (tm != r.team_id) & pd.notna(tm)
            cx, cy = px * sgn, py * sgn
            rx, ry = float(rv.x.iloc[0]) * sgn, float(rv.y.iloc[0]) * sgn
            ox, oy = x[opp], y[opp]
            dr = np.hypot(ox - rx, oy - ry)
            seg = np.array([rx - cx, ry - cy]); L2 = float(seg @ seg)
            if L2 > 1e-6:
                t = np.clip(((ox - cx) * seg[0] + (oy - cy) * seg[1]) / L2, 0, 1)
                lane = np.hypot(ox - (cx + t * seg[0]), oy - (cy + t * seg[1]))
                lane_n = int(((lane <= 2.0) & (t > 0.05) & (t < 0.95)).sum())
            else:
                lane_n = 0
            rec.update(recv_nearest_opp_m=float(dr.min()) if len(dr) else np.nan,
                       recv_opp_within3=int((dr <= 3).sum()), recv_opp_within5=int((dr <= 5).sum()),
                       lane_opp=lane_n, recv_dist_m=float(np.sqrt(L2)),
                       recv_in_box=float(rx >= half_L - BOX_DEPTH and abs(ry) <= BOX_HALF_W))
            rows.append(rec)
        print(f"match {mid}: {len(g)} passes done")
    return d.merge(pd.DataFrame(rows), on=["match_id", "event_id"], how="left")


def design(d: pd.DataFrame):
    X = pd.DataFrame(index=d.index)
    X["dist_goal_line_end"] = d.dist_goal_line_end
    X["abs_y_end"] = d.abs_y_end
    X["side_wide"] = (d.side == "wide").astype(float)
    X["act_box"] = (d.action == "pass_to_box").astype(float)
    A0 = list(X.columns)
    X["xpass"] = d.xpass_completion
    ctx = pd.DataFrame(index=d.index)
    if "separation_start" in d: ctx["separation_start"] = d.separation_start
    if "last_defensive_line_x_start" in d:
        ctx["def_line_ahead_of_passer"] = d.last_defensive_line_x_start - d.x_end
    for c in ("dangerous", "difficult_pass_target"):
        if c in d: ctx[c] = d[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    end = d[[c for c in END_COLS if c in d]].astype(float)
    X = pd.concat([X, ctx, end], axis=1)
    sets = {"A0  location + action": A0,
            "A1  + SkillCorner xpass (baseline)": A0 + ["xpass"],
            "A2  + SkillCorner receiver context": A0 + list(ctx.columns),
            "A3  xpass + receiver context": A0 + ["xpass"] + list(ctx.columns),
            "P   PROBE xpass + end-of-option cols": A0 + ["xpass"] + list(end.columns)}
    if f"{TRK_COLS[0]}" in d:
        trk = d[TRK_COLS].astype(float)
        X = pd.concat([X, trk], axis=1)
        sets["A4  xpass + our tracking receiver"] = A0 + ["xpass"] + TRK_COLS
        sets["A5  everything"] = A0 + ["xpass"] + list(ctx.columns) + TRK_COLS
    return X, sets


def run(d: pd.DataFrame, label: str, rows_out: list):
    X, sets = design(d)
    y = d.ok.astype(int).values; g = d.match_id.values
    print(f"\n=== {label}: {len(d)} passes, {y.mean():.1%} completed, {len(set(g))} matches ===")
    res, loss = [], {}
    base_name = "A1  + SkillCorner xpass (baseline)"
    for kind, C in (("logit", 0.3), ("gb", None)):
        for name, cols in sets.items():
            p = oof(X, y, g, cols, kind, C or 0.3)
            l = point_loss(y, p); loss[(kind, name)] = l
            res.append((kind, name, l.mean(), brier_score_loss(y, p), roc_auc_score(y, p)))
    t = pd.DataFrame(res, columns=["model", "set", "log_loss", "brier", "roc_auc"]).round(4)
    pd.set_option("display.width", 200, "display.max_colwidth", 44)
    print(t.to_string(index=False))
    print(f"\nChange in log loss versus the baseline A1 of the same model class (negative = better), 99% interval:")
    for kind in ("logit", "gb"):
        for name in sets:
            if name.startswith("A1"):
                continue
            est, lo, hi = boot(loss[(kind, name)], loss[(kind, base_name)], g)
            verdict = "ADDS" if hi < 0 else ("hurts" if lo > 0 else "no clear effect")
            if name.startswith("P"):
                verdict = "(probe: likely leak)" if hi < 0 else "(probe)"
            print(f"  {kind:5s} {name:38s} {est:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {verdict}")
            rows_out.append((label, kind, name, est, lo, hi, verdict))


def prepare(root, cache="cache", tracking=False) -> pd.DataFrame:
    """The analysis table: one row per decision pass with SkillCorner xpass, context and (optionally) tracking features."""
    f = Path(cache) / "decisions_tracking.csv"
    if not f.exists():
        f = Path(cache) / "decisions.csv"
    d = pd.read_csv(f)
    d = d[d.action.isin(["pass_to_box", "pass_att3"]) & d.pass_outcome.isin(["successful", "unsuccessful"])].copy()
    d["ok"] = d.pass_outcome == "successful"
    t = targeted_options(root)
    d = d.merge(t, on=["match_id", "event_id"], how="left")
    print(f"decisions {len(d)} | linked to a targeted option: {d.receiver_id.notna().mean():.1%}")
    d = d[d.receiver_id.notna() & d.xpass_completion.notna()].reset_index(drop=True)
    if tracking:
        d = add_receiver_tracking(d, root, cache)
        print(f"receiver tracking features available for {d.recv_nearest_opp_m.notna().mean():.0%} of passes")
    return d


def main(root, cache="cache", tracking=False):
    d = prepare(root, cache, tracking)
    out = []
    run(d, "ALL passes into the final third", out)
    run(d[d.action == "pass_to_box"].reset_index(drop=True), "BOX passes only", out)
    n_add = sum(1 for r in out if r[-1] == "ADDS")  # probe rows carry a different verdict string and are not counted
    print(f"\nKill rule: {n_add} comparison(s) passed. " +
          ("Something adds to SkillCorner's xpass in at least one specification; check which and why before trusting it."
           if n_add else "None passed: SkillCorner's xpass_completion already captures what we measure. Report as a null."))
    Path(cache).mkdir(exist_ok=True)
    pd.DataFrame(out, columns=["population", "model", "set", "change", "lo99", "hi99", "verdict"]).to_csv(
        Path(cache) / "completion_results.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--tracking", action="store_true")
    a = ap.parse_args()
    main(a.root, a.cache, a.tracking)
