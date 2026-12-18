"""
Winger/wide-channel decision table.

One row per possession that STARTS in the attacking third in a wide or half-space channel
(any player; position is kept as a column). Needs ingest.py in the same folder.
Dependencies: pandas, numpy.

    python decisions.py --root opendata --cache cache                 # events only (fast, no tracking needed)
    python decisions.py --root opendata --cache cache --tracking      # also adds tracking features (needs git lfs pull)

Outputs
    cache/decisions.csv            events-only table
    cache/decisions_tracking.csv   same rows + tracking features (with --tracking)

ACTION (how the possession ended; first rule that matches)
    shot         ended in a shot
    pass_to_box  ended in a pass whose target was inside the penalty area
                 (is_cross = True when the passer started in a WIDE channel; False = half-space start)
    pass_att3    pass to a teammate in the attacking third, not in the box
    recycle      any other pass that went backward or sideways
    lost_ball    possession_loss or clearance (mostly failed dribbles / heavy touches) -> treated as an outcome
    other        foul won, unknown, leftover passes

OUTCOMES
    shot10   a shot by the same team starts within 10 s (100 frames) after this possession ends
             (for action == 'shot' this is always True, so compare shots on shot quality, not on this)
    sc_shot  SkillCorner's own lead_to_shot flag (sanity check for shot10)
    epv_total  SkillCorner possession_epv_total

TRACKING FEATURES (suffix _rec = at frame_start / reception, _rel = at frame_end / release)
    nearest_opp_m, opp_within5, opp_within10, opp10_seen (how many of those were seen on camera),
    att_in_box, def_in_box, def_in_box_ex_gk, def_goalside (opponents, not GK, closer to goal than the ball carrier)
    orient_ok_*: False when the carrier's tracked position disagrees with the event position by > 3 m
    (orientation is decided per frame by comparing the carrier's tracked position with the event coordinates,
    as in goal_snapshots.py and frame_viewer.py)

RUN FLAG (from events): prior_run = type of the carrier's own off-ball run that ended within 3 s before
    reception (or up to 0.5 s after), else 'none'.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ingest import load_index, load_events, load_match_meta, load_tracking

WIDE_CH = ["wide_left", "wide_right"]
HALF_CH = ["half_space_left", "half_space_right"]
BOX_DEPTH, BOX_HALF_W = 16.5, 20.16
SHOT_WINDOW = 100  # frames (10 s)

LABEL_COLS = ["overall_pressure_start", "space_constraint_start", "time_to_impact_start",
              "reception_difficulty_start", "passing_option_ease_start", "possession_epv_for_start",
              "overall_pressure_end", "time_to_impact_end", "passing_option_ease_end", "possession_epv_for_end"]


def role_of(pos: str) -> str:
    if pos in ("LW", "RW", "LM", "RM"): return "winger"
    if pos in ("LWB", "RWB"): return "wingback"
    if pos in ("LB", "RB"): return "fullback"
    if pos in ("CF", "LF", "RF", "SS"): return "forward"
    return "other"


def classify(r) -> str:
    e = r.end_type
    if e == "shot":
        return "shot"
    if e == "pass":
        if r.player_targeted_penalty_area_pass == True:  # noqa: E712
            return "pass_to_box"
        if r.player_targeted_third_pass == "attacking_third":
            return "pass_att3"
        if r.pass_direction in ("backward", "sideway_left", "sideway_right"):
            return "recycle"
        return "other"
    if e in ("possession_loss", "clearance"):
        return "lost_ball"
    return "other"


def build_decisions(root, match_ids=None) -> pd.DataFrame:
    ev = load_events(root, match_ids)
    pp = ev[ev.event_type == "player_possession"].sort_values(["match_id", "period", "frame_start"]).reset_index(drop=True)

    # shot within 10 s flag (same team, same period)
    pp["_row"] = np.arange(len(pp))
    shots = pp[pp.end_type == "shot"][["match_id", "team_id", "period", "frame_start", "frame_end"]]
    shots = shots.rename(columns={"frame_start": "sfs", "frame_end": "sfe"})
    m = pp[["_row", "match_id", "team_id", "period", "frame_end"]].merge(shots, on=["match_id", "team_id", "period"])
    m = m[(m.sfe >= m.frame_end) & (m.sfs <= m.frame_end + SHOT_WINDOW)]
    pp["shot10"] = pp._row.isin(m._row)

    # carrier's own off-ball run just before reception
    runs = ev[ev.event_type == "off_ball_run"][["match_id", "player_id", "frame_end", "event_subtype"]]
    runs = runs.rename(columns={"frame_end": "run_end", "event_subtype": "run"})
    j = pp[["_row", "match_id", "player_id", "frame_start"]].merge(runs, on=["match_id", "player_id"])
    j = j[(j.run_end >= j.frame_start - 30) & (j.run_end <= j.frame_start + 5)]
    j = j.sort_values("run_end").drop_duplicates("_row", keep="last").set_index("_row").run
    pp["prior_run"] = pp._row.map(j).fillna("none")

    # half-length per match (pitch length differs slightly by venue)
    halfL = {int(mid): load_match_meta(root, int(mid))["pitch"][0] / 2.0 for mid in pp.match_id.unique()}
    pp["half_L"] = pp.match_id.map(halfL)

    d = pp[(pp.third_start == "attacking_third") & pp.channel_start.isin(WIDE_CH + HALF_CH)].copy()
    d["action"] = d.apply(classify, axis=1)
    d["is_cross"] = (d.action == "pass_to_box") & d.channel_start.isin(WIDE_CH)
    d["role"] = d.player_position.map(role_of)
    d["side"] = np.where(d.channel_start.isin(WIDE_CH), "wide", "half_space")
    d["dist_goal_line_start"] = d.half_L - d.x_start
    d["dist_goal_line_end"] = d.half_L - d.x_end     # where the carrier is when he releases the ball
    d["abs_y_end"] = d.y_end.abs()
    d["dur_frames"] = d.frame_end - d.frame_start
    d["epv_total"] = d.possession_epv_total
    d["sc_shot"] = d.lead_to_shot == True  # noqa: E712

    keep = ["match_id", "event_id", "period", "minute_start", "time_start", "frame_start", "frame_end", "team_id", "team_shortname",
            "player_id", "player_name", "player_position", "role", "side", "channel_start", "start_type", "game_state",
            "x_start", "y_start", "x_end", "y_end", "half_L", "dist_goal_line_start", "dist_goal_line_end", "abs_y_end",
            "carry", "n_opponents_bypassed", "n_opponents_overtaken", "speed_avg", "distance_covered", "dur_frames", "prior_run",
            "action", "is_cross", "high_pass", "pass_outcome", "shot10", "sc_shot", "epv_total"] + \
           [c for c in LABEL_COLS if c in d.columns]
    return d[keep].reset_index(drop=True)


# ----------------------------------------------------------------------------- tracking features
def _frame_arrays(trk_idx, f):
    cur = trk_idx.loc[f]
    return cur.to_frame().T if isinstance(cur, pd.Series) else cur


def add_tracking(d: pd.DataFrame, root, cache="cache") -> pd.DataFrame:
    rows = []
    for mid, g in d.groupby("match_id"):
        mid = int(mid)
        try:
            meta = load_match_meta(root, mid)
            trk, ball, _ = load_tracking(root, mid, cache)
        except Exception as e:
            print(f"match {mid}: tracking unavailable ({str(e)[:80]})")
            continue
        pl = meta["players"].set_index("player_id")
        team = pl.team_id.to_dict(); pos = pl.position.to_dict()
        trk = trk.sort_values("frame").set_index("frame")
        frames = trk.index.unique().values
        half_L = meta["pitch"][0] / 2.0
        for _, r in g.iterrows():
            rec = dict(match_id=mid, event_id=r.event_id)
            for tag, fr, ex, ey in (("rec", r.frame_start, r.x_start, r.y_start), ("rel", r.frame_end, r.x_end, r.y_end)):
                j = np.abs(frames - int(fr)).argmin(); f = int(frames[j])
                if abs(f - int(fr)) > 3:
                    rec.update({f"{k}_{tag}": np.nan for k in
                                ("nearest_opp_m", "opp_within5", "opp_within10", "opp10_seen", "att_in_box",
                                 "def_in_box", "def_in_box_ex_gk", "def_goalside", "orient_ok")})
                    continue
                cur = _frame_arrays(trk, f)
                me = cur[cur.player_id == int(r.player_id)]
                if len(me):
                    px, py = float(me.x.iloc[0]), float(me.y.iloc[0])
                    dp, dm = np.hypot(px - ex, py - ey), np.hypot(px + ex, py + ey)
                    sgn = 1.0 if dp <= dm else -1.0
                    ok = min(dp, dm) <= 3.0
                else:
                    sgn, ok = 1.0, False   # carrier not in frame: orientation unknown
                x = cur.x.values * sgn; y = cur.y.values * sgn
                tm = cur.player_id.map(team).values
                ps = cur.player_id.map(pos).values
                det = cur.detected.fillna(False).astype(bool).values
                mine = tm == r.team_id
                opp = (tm != r.team_id) & pd.notna(tm)
                gk = ps == "GK"
                inbox = (x >= half_L - BOX_DEPTH) & (np.abs(y) <= BOX_HALF_W)
                if len(me) and ok:
                    cx, cy = float(me.x.iloc[0]) * sgn, float(me.y.iloc[0]) * sgn
                    dist = np.hypot(x[opp] - cx, y[opp] - cy)
                    rec[f"nearest_opp_m_{tag}"] = float(dist.min()) if len(dist) else np.nan
                    rec[f"opp_within5_{tag}"] = int((dist <= 5).sum())
                    rec[f"opp_within10_{tag}"] = int((dist <= 10).sum())
                    rec[f"opp10_seen_{tag}"] = int(det[opp][dist <= 10].sum())
                    rec[f"def_goalside_{tag}"] = int(((x[opp & ~gk]) > cx).sum())
                else:
                    for k in ("nearest_opp_m", "opp_within5", "opp_within10", "opp10_seen", "def_goalside"):
                        rec[f"{k}_{tag}"] = np.nan
                rec[f"att_in_box_{tag}"] = int((inbox & mine).sum())
                rec[f"def_in_box_{tag}"] = int((inbox & opp).sum())
                rec[f"def_in_box_ex_gk_{tag}"] = int((inbox & opp & ~gk).sum())
                rec[f"orient_ok_{tag}"] = bool(ok)
            rows.append(rec)
        print(f"match {mid}: {len(g)} decisions done")
    feats = pd.DataFrame(rows)
    return d.merge(feats, on=["match_id", "event_id"], how="left")


def summarize(d: pd.DataFrame):
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("decisions:", len(d), "| matches:", d.match_id.nunique())
    t = d.groupby("action").agg(n=("shot10", "size"), shot10=("shot10", "mean"), sc_shot=("sc_shot", "mean"))
    t[["shot10", "sc_shot"]] = (100 * t[["shot10", "sc_shot"]]).round(1)
    print(t.sort_values("n", ascending=False))
    print("\nby role:", d.role.value_counts().to_dict())
    print("prior run:", d.prior_run.value_counts().head(6).to_dict())
    if "nearest_opp_m_rec" in d:
        ok = d.orient_ok_rec.fillna(False).astype(bool)
        print(f"\ntracking: {d.nearest_opp_m_rec.notna().mean():.0%} of decisions have reception features; orientation ok {ok.mean():.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--matches", nargs="*", type=int)
    ap.add_argument("--tracking", action="store_true", help="add tracking features (needs the LFS tracking files)")
    a = ap.parse_args()
    Path(a.cache).mkdir(exist_ok=True)
    d = build_decisions(a.root, a.matches)
    d.to_csv(Path(a.cache) / "decisions.csv", index=False)
    print(f"saved {Path(a.cache) / 'decisions.csv'}")
    if a.tracking:
        d = add_tracking(d, a.root, a.cache)
        d.to_csv(Path(a.cache) / "decisions_tracking.csv", index=False)
        print(f"saved {Path(a.cache) / 'decisions_tracking.csv'}")
    summarize(d)
