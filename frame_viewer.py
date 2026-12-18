"""
Frame viewer: draw the pitch at the moment a player receives the ball, with
SkillCorner's labels (pressure, space, difficulty...) beside it.

Needs ingest.py in the same folder. Dependencies: pandas, numpy, matplotlib
(ipywidgets only for the optional browse() slider; it ships with `pip install jupyter`).

Quick use in a notebook:
    from frame_viewer import *
    ev  = load_events("opendata")
    recs = list_receptions(ev, wide_only=True, n=40, seed=1)   # candidate moments
    plot_event("opendata", int(recs.match_id[0]), recs.event_id[0])
    browse("opendata", recs)                                   # slider + checkboxes

Find a specific moment you remember:
    find(ev, match_id=1925299, minute=(30, 40), name="Jelacic")

What you see: possession team in blue, opponents in red, attacking up the page, receiver
circled, ball as the white dot, faint trails = last second of movement, hollow circles =
positions SkillCorner estimated (player not seen on camera), numbers = shirt numbers.
Everything under "Measured from tracking" is computed here from the plotted positions.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc, Rectangle
from ingest import load_events, load_match_meta, load_tracking

WIDE = ["LW", "RW", "LM", "RM", "LWB", "RWB", "LF", "RF"]
BLUE, RED, LINE = "#2f6fb0", "#c4552b", "#9a9a8f"
_MATCH, _EV = {}, {}


# ----------------------------------------------------------------------------- data access
def _match(root, mid, cache):
    if mid not in _MATCH:
        meta = load_match_meta(root, mid)
        trk, ball, _ = load_tracking(root, mid, cache)
        _MATCH[mid] = (meta, trk.sort_values("frame").set_index("frame"), ball.set_index("frame"))
    return _MATCH[mid]


def _events(root, mid):
    if mid not in _EV:
        e = load_events(root, [mid])
        _EV[mid] = e[e.event_type == "player_possession"].set_index("event_id", drop=False)
    return _EV[mid]


def list_receptions(ev, match_id=None, wide_only=True, positions=None,
                    start_types=("pass_reception",), pressure=None, n=None, seed=0):
    """Candidate moments: player possessions that begin with a reception."""
    d = ev[ev.event_type == "player_possession"].copy()
    if match_id is not None:
        d = d[d.match_id == match_id]
    if start_types:
        d = d[d.start_type.isin(start_types)]
    if positions or wide_only:
        d = d[d.player_position.isin(positions or WIDE)]
    if pressure:
        d = d[d.overall_pressure_start.isin([pressure] if isinstance(pressure, str) else pressure)]
    cols = ["match_id", "event_id", "period", "minute_start", "player_name", "player_position",
            "start_type", "overall_pressure_start", "reception_difficulty_start", "end_type", "pass_outcome"]
    d = d[cols].reset_index(drop=True)
    if n and len(d) > n:
        d = d.sample(n, random_state=seed).reset_index(drop=True)
    return d


def find(ev, match_id=None, minute=None, name=None, positions=None):
    """Look up moments by match, minute (int or (lo, hi)), and part of a player's name."""
    d = ev[ev.event_type == "player_possession"]
    if match_id is not None:
        d = d[d.match_id == match_id]
    if minute is not None:
        lo, hi = (minute, minute) if np.isscalar(minute) else minute
        d = d[(d.minute_start >= lo) & (d.minute_start <= hi)]
    if name:
        d = d[d.player_name.fillna("").str.contains(name, case=False)]
    if positions:
        d = d[d.player_position.isin(positions)]
    return d[["match_id", "event_id", "period", "minute_start", "second_start", "player_name",
              "player_position", "start_type", "overall_pressure_start", "end_type"]].reset_index(drop=True)


# ----------------------------------------------------------------------------- drawing
def _hv(x, y):
    """Pitch (x forward, y toward the attacker's left) -> screen (left is left, forward is up)."""
    return -np.asarray(y), np.asarray(x)


def draw_pitch(ax, L, W):
    def line(xs, ys):
        h, v = _hv(xs, ys); ax.plot(h, v, color=LINE, lw=1.4, zorder=1)
    hl, hw = L / 2, W / 2
    line([-hl, hl, hl, -hl, -hl], [-hw, -hw, hw, hw, -hw])
    line([0, 0], [-hw, hw])
    h, v = _hv(0, 0); ax.add_patch(Circle((h, v), 9.15, fill=False, ec=LINE, lw=1.4, zorder=1))
    ax.scatter(*_hv(0, 0), s=8, c=LINE, zorder=1)
    for e in (1, -1):
        line([e * (hl - 16.5), e * (hl - 16.5), e * hl], [-20.16, 20.16, 20.16]); line([e * (hl - 16.5), e * hl], [-20.16, -20.16])
        line([e * (hl - 5.5), e * (hl - 5.5), e * hl], [-9.16, 9.16, 9.16]); line([e * (hl - 5.5), e * hl], [-9.16, -9.16])
        line([e * hl, e * (hl + 1.6), e * (hl + 1.6), e * hl], [-3.66, -3.66, 3.66, 3.66])
        ax.scatter(*_hv(e * (hl - 11), 0), s=8, c=LINE, zorder=1)
        th = (216.9, 323.1) if e == 1 else (36.9, 143.1)
        ax.add_patch(Arc((0, e * (hl - 11)), 18.3, 18.3, theta1=th[0], theta2=th[1], color=LINE, lw=1.4, zorder=1))


def _fmt(v, nd=None):
    if v is None or (isinstance(v, float) and np.isnan(v)) or (v is pd.NA):
        return "n/a"
    if nd is not None:
        try:
            return f"{float(v):.{nd}f}"
        except Exception:
            return str(v)
    return str(v).replace("_", " ")


def plot_event(root, match_id, event_id, cache="cache", show_labels=True, show_outcome=False,
               trail_s=1.0, back=32, ahead=22, figsize=(12.5, 7.0), offset=0, follow_ball=True):
    meta, trk, ball = _match(root, int(match_id), cache)
    ev = _events(root, int(match_id))
    if event_id not in ev.index:
        raise KeyError(f"event {event_id} is not a player_possession in match {match_id}")
    r = ev.loc[event_id]
    L, W = meta["pitch"]
    pl = meta["players"].set_index("player_id")

    frames = trk.index.unique().values
    f0 = int(frames[np.abs(frames - int(r.frame_start)).argmin()])
    if abs(f0 - int(r.frame_start)) > 3:
        raise ValueError(f"no tracking within 0.3 s of this event (nearest frame is {f0 - int(r.frame_start):+d} frames away)")
    f = int(frames[np.abs(frames - (int(r.frame_start) + int(offset))).argmin()])
    if abs(f - (int(r.frame_start) + int(offset))) > 3:
        raise ValueError(f"no tracking near offset {offset:+d} frames (gap in the tracking data)")
    cur = trk.loc[f]
    if isinstance(cur, pd.Series):
        cur = cur.to_frame().T

    # orientation: decided at the event's own frame (events use the possession team's attacking frame;
    # tracking may be flipped). The same flip is then applied to every frame you step to.
    rid = int(r.player_id)
    c0 = trk.loc[f0]
    if isinstance(c0, pd.Series):
        c0 = c0.to_frame().T
    me0 = c0[c0.player_id == rid]
    me = cur[cur.player_id == rid]
    note = ""
    if len(me0):
        px, py = float(me0.x.iloc[0]), float(me0.y.iloc[0])
        dp = np.hypot(px - r.x_start, py - r.y_start); dm = np.hypot(px + r.x_start, py + r.y_start)
        sgn = 1.0 if dp <= dm else -1.0
        if min(dp, dm) > 3.0:
            note = f"orientation uncertain ({min(dp, dm):.1f} m mismatch)"
    else:
        sgn = 1.0 if r.attacking_side == "left_to_right" else -1.0
        note = "receiver not in frame; orientation from attacking side"

    def tf(df):
        return df.assign(x=df.x * sgn, y=df.y * sgn)

    cur = tf(cur)
    cur["team_id"] = cur.player_id.map(pl.team_id)
    cur["num"] = cur.player_id.map(pl.number)
    mine = cur.team_id == r.team_id
    seen = cur.detected.fillna(False).astype(bool)

    fig = plt.figure(figsize=figsize, dpi=110)
    bg = "#f4f1ea"; fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0.02, 0.10, 0.62, 0.78]); ax.set_facecolor("#e6eddf")
    draw_pitch(ax, L, W)
    cx = float(r.x_start)
    if follow_ball and f in ball.index and pd.notna(ball.loc[f, "x"]):
        cx = float(ball.loc[f, "x"]) * sgn
    ax.set_xlim(-W / 2 - 3, W / 2 + 3)
    ax.set_ylim(max(cx - back, -L / 2 - 3), min(cx + ahead, L / 2 + 4))
    ax.set_aspect("equal"); ax.axis("off")

    # trails (last trail_s seconds)
    nf = int(round(trail_s * 10))
    past = trk.loc[f - nf:f]
    if len(past):
        past = tf(past)
        for pid, g in past.groupby("player_id"):
            g = g.sort_index()
            col = BLUE if pl.team_id.get(pid) == r.team_id else RED
            h, v = _hv(g.x.values, g.y.values)
            ax.plot(h, v, color=col, lw=1.8, alpha=.38, solid_capstyle="round", zorder=2)
    # players
    for _, p in cur.iterrows():
        col = BLUE if p.team_id == r.team_id else RED
        h, v = _hv(p.x, p.y)
        ok = bool(p.detected) if pd.notna(p.detected) else False
        ax.scatter(h, v, s=300, zorder=5, facecolor=col if ok else "none", edgecolor=col, linewidth=1.9)
        if pd.notna(p.num):
            ax.text(h, v, str(int(p.num)), ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color="white" if ok else col, zorder=6, clip_on=True)
    if len(me):
        h, v = _hv(me.x.iloc[0] * sgn, me.y.iloc[0] * sgn)
        ax.add_patch(Circle((h, v), 2.3, fill=False, ec="#111", lw=2.4, zorder=7))
    # ball
    ball_ok = f in ball.index and pd.notna(ball.loc[f, "x"])
    if ball_ok:
        h, v = _hv(float(ball.loc[f, "x"]) * sgn, float(ball.loc[f, "y"]) * sgn)
        ax.scatter(h, v, s=70, c="white", edgecolor="#111", linewidth=1.5, zorder=8)

    # measurements from tracking
    meas = {}
    if len(me):
        opp = cur[~mine & cur.team_id.notna()]
        d = np.hypot(opp.x - me.x.iloc[0] * sgn, opp.y - me.y.iloc[0] * sgn)
        meas["Nearest opponent"] = f"{d.min():.1f} m"
        meas["Opponents within 5 m"] = str(int((d <= 5).sum()))
        meas["Opponents within 10 m"] = str(int((d <= 10).sum()))
        near = opp[d <= 10]
        meas["Of those, seen on camera"] = f"{int(near.detected.fillna(False).astype(bool).sum())} of {len(near)}"
        h0, v0 = _hv(me.x.iloc[0] * sgn, me.y.iloc[0] * sgn)
        j = d.values.argmin()
        h1, v1 = _hv(opp.x.iloc[j], opp.y.iloc[j])
        ax.plot([h0, h1], [v0, v1], ls=(0, (3, 3)), color="#111", lw=1.2, zorder=4)
        ax.text((h0 + h1) / 2 + 1.5, (v0 + v1) / 2 - 1.0, f"{d.min():.1f} m", fontsize=10, fontweight="bold", zorder=9, clip_on=True)

    # header
    mm = f"{int(r.minute_start)}'" if pd.notna(r.minute_start) else ""
    name = f"#{int(pl.number.get(rid))} {r.player_name}" if rid in pl.index and pd.notna(pl.number.get(rid)) else str(r.player_name)
    fig.text(0.02, 0.945, f"{name}  ({r.player_position})   {mm}   period {int(r.period)}   [{offset / 10:+.1f} s from reception]", fontsize=14, fontweight="bold", color="#222")
    fig.text(0.02, 0.905, f"{r.team_shortname}   match {match_id}   event {event_id}   start: {_fmt(r.start_type)}   "
             f"game state: {_fmt(r.game_state)}", fontsize=10, color="#555")

    # side panel
    pa = fig.add_axes([0.66, 0.10, 0.32, 0.78]); pa.axis("off"); pa.set_xlim(0, 1); pa.set_ylim(0, 1)
    y = 0.98

    def block(title, rows, hidden=False):
        nonlocal y
        pa.text(0, y, title, fontsize=11, fontweight="bold", color="#222", va="top"); y -= 0.065
        if hidden:
            pa.text(0, y, "hidden (tick the box to show)", fontsize=9.5, color="#999", va="top"); y -= 0.07
        else:
            for k, v in rows.items():
                pa.text(0, y, k, fontsize=9.5, color="#555", va="top")
                pa.text(1, y, v, fontsize=9.5, color="#111", va="top", ha="right", fontweight="bold"); y -= 0.058
        y -= 0.035

    block("SkillCorner labels at reception", {
        "Overall pressure": _fmt(r.overall_pressure_start),
        "Space constraint": _fmt(r.space_constraint_start),
        "Time to impact": _fmt(r.time_to_impact_start),
        "Reception difficulty": _fmt(r.reception_difficulty_start),
        "Passing option ease": _fmt(r.passing_option_ease_start),
        "EPV at reception": _fmt(r.possession_epv_for_start, 3)}, hidden=not show_labels)
    block("Measured from tracking (computed here)", meas)
    block("What happened next", {
        "Possession ended with": _fmt(r.end_type),
        "Pass outcome": _fmt(r.pass_outcome),
        "EPV added": _fmt(r.possession_epv_total, 3),
        "Led to a shot": _fmt(r.lead_to_shot)}, hidden=not show_outcome)

    leg = "solid = seen on camera    hollow = position estimated    faint trail = last second    white dot = ball"
    if not ball_ok:
        leg += "    (ball not tracked this frame)"
    fig.text(0.02, 0.035, leg, fontsize=9, color="#666")
    if note:
        fig.text(0.02, 0.012, note, fontsize=8.5, color="#b04a2a")
    return fig


# ----------------------------------------------------------------------------- step through frames
def play(root, match_id, event_id, start=-20, stop=40, step=1, cache="cache", **kw):
    """Step through consecutive frames around a moment (10 frames = 1 second; -20..40 = 2 s before to 4 s after).
    Slider + play button. Outcome panel stays hidden unless show_outcome=True."""
    import ipywidgets as w
    from IPython.display import display, clear_output
    out = w.Output()
    sl = w.IntSlider(value=0, min=start, max=stop, step=step, description="frame", continuous_update=False,
                     layout=w.Layout(width="520px"))
    pl = w.Play(value=0, min=start, max=stop, step=step, interval=300)
    w.jslink((pl, "value"), (sl, "value"))

    def draw(*_):
        with out:
            clear_output(wait=True)
            try:
                fig = plot_event(root, match_id, event_id, cache=cache, offset=sl.value, **kw)
                plt.show(); plt.close(fig)
            except Exception as e:
                print(f"Skipped offset {sl.value}: {e}")
    sl.observe(draw, names="value")
    display(w.VBox([w.HBox([pl, sl]), out]))
    draw()


def strip(root, match_id, event_id, offsets=(-20, -10, 0, 10, 20, 30), cache="cache", **kw):
    """Static row of snapshots (default: 2 s before to 3 s after, one per second) saved as one wide figure."""
    figs = [plot_event(root, match_id, event_id, cache=cache, offset=o, **kw) for o in offsets]
    for o, f in zip(offsets, figs):
        plt.figure(f.number); plt.show()
    return figs


# ----------------------------------------------------------------------------- notebook browser
def browse(root, recs, cache="cache", **kw):
    """Slider + checkboxes. Needs ipywidgets (installed with jupyter)."""
    import ipywidgets as w
    from IPython.display import display, clear_output
    out = w.Output()
    slider = w.IntSlider(min=0, max=len(recs) - 1, value=0, description="moment", continuous_update=False,
                         layout=w.Layout(width="520px"))
    lab = w.Checkbox(True, description="show SkillCorner labels", indent=False)
    res = w.Checkbox(False, description="show what happened next", indent=False)

    def draw(*_):
        with out:
            clear_output(wait=True)
            r = recs.iloc[slider.value]
            try:
                fig = plot_event(root, int(r.match_id), r.event_id, cache=cache,
                                 show_labels=lab.value, show_outcome=res.value, **kw)
                plt.show(); plt.close(fig)
            except Exception as e:
                print(f"Skipped moment {slider.value}: {e}")

    for c in (slider, lab, res):
        c.observe(draw, names="value")
    display(w.VBox([slider, w.HBox([lab, res]), out]))
    draw()
