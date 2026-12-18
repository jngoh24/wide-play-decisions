"""
SkillCorner open-data ingestion + audit.
Dependencies: pandas, numpy  (pyarrow optional: faster cache; falls back to pickle)

Usage (CLI):
    python ingest.py --root path/to/opendata --cache cache            # build caches + audit
    python ingest.py --root path/to/opendata --cache cache --matches 1925299 1996435

Usage (notebook):
    from ingest import *
    idx   = load_index(ROOT)
    meta  = load_match_meta(ROOT, 1925299)
    ev    = load_events(ROOT)                  # all matches, one frame
    ph    = load_phases(ROOT)
    trk, ball, poss = load_tracking(ROOT, 1925299, cache="cache")

NOTE: the *_tracking_extrapolated.jsonl files are stored in Git LFS (~90 MB each).
Run `git lfs install && git lfs pull` inside the repo first, otherwise you only get
133-byte pointer files (this module detects that and tells you).
"""
from __future__ import annotations
import argparse, gzip, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd

FPS = 10  # tracking frame rate


# --------------------------------------------------------------------------- paths
def _mdir(root, mid) -> Path:
    return Path(root) / "data" / "matches" / str(mid)


def _is_lfs_pointer(p: Path) -> bool:
    return p.stat().st_size < 1024 and p.read_bytes().startswith(b"version https://git-lfs")


# --------------------------------------------------------------------------- index + metadata
def load_index(root) -> pd.DataFrame:
    """One row per match in matches.json (this lists ALL matches in the repo)."""
    raw = json.load(open(Path(root) / "data" / "matches.json"))
    return pd.DataFrame(
        [
            dict(
                match_id=m["id"],
                date=m["date_time"],
                home=m["home_team"]["short_name"],
                away=m["away_team"]["short_name"],
                home_id=m["home_team"]["id"],
                away_id=m["away_team"]["id"],
            )
            for m in raw
        ]
    ).sort_values("date").reset_index(drop=True)


def load_match_meta(root, mid) -> dict:
    """Returns dict with: raw, players (DataFrame), periods (DataFrame), pitch (L, W)."""
    m = json.load(open(_mdir(root, mid) / f"{mid}_match.json"))
    pl = []
    for p in m["players"]:
        pt = p.get("playing_time", {}).get("total", {}) or {}
        pl.append(
            dict(
                match_id=mid,
                player_id=p["id"],
                team_id=p["team_id"],
                name=p.get("short_name"),
                number=p.get("number"),
                position=p["player_role"]["acronym"],
                position_group=p["player_role"]["position_group"],
                minutes=pt.get("minutes_played"),
                start_frame=pt.get("start_frame"),
                end_frame=pt.get("end_frame"),
                is_home=p["team_id"] == m["home_team"]["id"],
            )
        )
    return dict(
        raw=m,
        players=pd.DataFrame(pl),
        periods=pd.DataFrame(m["match_periods"]),
        pitch=(m["pitch_length"], m["pitch_width"]),
        home_id=m["home_team"]["id"],
        away_id=m["away_team"]["id"],
        home_side=m.get("home_team_side"),  # which direction home attacks per period
    )


# --------------------------------------------------------------------------- events + phases
def load_events(root, match_ids=None) -> pd.DataFrame:
    """All dynamic events concatenated. 322 columns; many are only filled for one event_type."""
    ids = match_ids or load_index(root).match_id.tolist()
    frames = [pd.read_csv(_mdir(root, i) / f"{i}_dynamic_events.csv", low_memory=False) for i in ids]
    return pd.concat(frames, ignore_index=True)


def load_phases(root, match_ids=None) -> pd.DataFrame:
    ids = match_ids or load_index(root).match_id.tolist()
    frames = [pd.read_csv(_mdir(root, i) / f"{i}_phases_of_play.csv", low_memory=False) for i in ids]
    return pd.concat(frames, ignore_index=True)


def load_aggregates(root) -> dict[str, pd.DataFrame]:
    d = Path(root) / "data" / "aggregates"
    return {
        "physical": pd.read_csv(d / "aus1league_physicalaggregates_20242025.csv"),
        "obr": pd.read_csv(d / "aus1league_obraggregates_20242025.csv"),
        "passing": pd.read_csv(d / "aus1league_passingaggregates_20242025.csv"),
    }


# --------------------------------------------------------------------------- tracking
def _iter_frames(path: Path):
    """Yield frame dicts from a .jsonl (one frame per line) or a single JSON list."""
    with open(path, "rb") as f:
        head = f.read(1)
    if head == b"[":
        yield from json.load(open(path))
        return
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_tracking(path: Path, mid: int):
    """
    Returns
      trk  : long DataFrame  (match_id, frame, period, player_id, x, y, detected)
      ball : DataFrame       (frame, period, ts, x, y, z, detected)   one row per frame
      poss : DataFrame       (frame, poss_player_id, poss_group)      who has the ball
    Schema follows the repo README; fields are read defensively with .get().
    """
    pf, pp, pid, px, py, pdet = [], [], [], [], [], []
    bf, bper, bts, bx, by, bz, bdet = [], [], [], [], [], [], []
    qf, qpl, qgr = [], [], []

    for fr in _iter_frames(path):
        f, per = fr["frame"], fr.get("period")
        b = fr.get("ball_data") or {}
        bf.append(f); bper.append(per); bts.append(fr.get("timestamp"))
        bx.append(b.get("x", np.nan)); by.append(b.get("y", np.nan)); bz.append(b.get("z", np.nan))
        bdet.append(b.get("is_detected"))
        q = fr.get("possession") or {}
        qf.append(f); qpl.append(q.get("player_id")); qgr.append(q.get("group"))
        for p in fr.get("player_data") or []:
            pf.append(f); pp.append(per); pid.append(p["player_id"])
            px.append(p.get("x", np.nan)); py.append(p.get("y", np.nan)); pdet.append(p.get("is_detected"))

    trk = pd.DataFrame(
        dict(
            match_id=np.int32(mid),
            frame=np.asarray(pf, dtype=np.int32),
            period=pd.array(pp, dtype="Int8"),
            player_id=np.asarray(pid, dtype=np.int32),
            x=np.asarray(px, dtype=np.float32),
            y=np.asarray(py, dtype=np.float32),
            detected=pd.array(pdet, dtype="boolean"),
        )
    )
    ball = pd.DataFrame(dict(frame=bf, period=bper, ts=bts, x=bx, y=by, z=bz, detected=bdet))
    poss = pd.DataFrame(dict(frame=qf, poss_player_id=qpl, poss_group=qgr))
    return trk, ball, poss


def _save(df, path: Path):
    try:
        df.to_parquet(path.with_suffix(".parquet"))
    except Exception:
        with gzip.open(path.with_suffix(".pkl.gz"), "wb") as f:
            pickle.dump(df, f)


def _load(path: Path):
    if path.with_suffix(".parquet").exists():
        return pd.read_parquet(path.with_suffix(".parquet"))
    gz = path.with_suffix(".pkl.gz")
    if gz.exists():
        with gzip.open(gz, "rb") as f:
            return pickle.load(f)
    return None


def load_tracking(root, mid, cache: str | None = "cache"):
    """Cached loader. First call parses the jsonl (~tens of seconds); later calls are fast."""
    cdir = Path(cache) if cache else None
    if cdir:
        cdir.mkdir(parents=True, exist_ok=True)
        got = [_load(cdir / f"{mid}_{k}") for k in ("trk", "ball", "poss")]
        if all(g is not None for g in got):
            return tuple(got)
    p = _mdir(root, mid) / f"{mid}_tracking_extrapolated.jsonl"
    if _is_lfs_pointer(p):
        raise RuntimeError(f"{p.name} is a Git LFS pointer. Run `git lfs install && git lfs pull` in the repo.")
    trk, ball, poss = parse_tracking(p, mid)
    if cdir:
        for k, d in zip(("trk", "ball", "poss"), (trk, ball, poss)):
            _save(d, cdir / f"{mid}_{k}")
    return trk, ball, poss


# --------------------------------------------------------------------------- audit
def audit_match(root, mid, cache="cache") -> dict:
    meta = load_match_meta(root, mid)
    ev = load_events(root, [mid])
    ph = load_phases(root, [mid])
    L, W = meta["pitch"]
    out = dict(match_id=mid, pitch=f"{L}x{W}", n_events=len(ev), n_phases=len(ph))

    for t, n in ev.event_type.value_counts().items():
        out[f"ev_{t}"] = n
    pp = ev[ev.event_type == "player_possession"]
    out["epv_filled_pct"] = round(100 * pp.possession_epv_total.notna().mean(), 1) if len(pp) else np.nan
    out["pressure_filled_pct"] = round(100 * pp.overall_pressure_start.notna().mean(), 1) if len(pp) else np.nan
    if "fully_extrapolated" in ev:
        out["events_fully_extrapolated_pct"] = round(100 * ev.fully_extrapolated.fillna(False).astype(bool).mean(), 1)
    out["event_x_range"] = f"{ev.x_start.min():.1f}..{ev.x_start.max():.1f}"
    out["event_y_range"] = f"{ev.y_start.min():.1f}..{ev.y_start.max():.1f}"
    out["ev_max_frame"] = int(ev.frame_end.max())

    try:
        trk, ball, poss = load_tracking(root, mid, cache)
    except Exception as e:  # LFS pointer, missing file, etc.
        out["tracking_error"] = str(e)[:120]
        return out

    out["n_frames"] = int(trk.frame.nunique())
    out["max_frame"] = int(trk.frame.max())
    out["minutes"] = round(out["n_frames"] / FPS / 60, 1)
    out["objs_per_frame"] = round(len(trk) / out["n_frames"], 1)
    out["player_detected_pct"] = round(100 * trk.detected.astype("float").mean(), 1)
    out["ball_detected_pct"] = round(100 * pd.Series(ball.detected).astype("float").mean(), 1)
    out["ball_missing_pct"] = round(100 * ball.x.isna().mean(), 1)
    # share of ALL frames in the match span with a usable ball position
    span = int(trk.frame.max() - trk.frame.min() + 1)
    out["ball_usable_pct_of_span"] = round(100 * ball.x.notna().sum() / span, 1)
    out["trk_x_range"] = f"{trk.x.min():.1f}..{trk.x.max():.1f}"
    out["trk_y_range"] = f"{trk.y.min():.1f}..{trk.y.max():.1f}"
    out["unknown_player_ids"] = int(len(set(trk.player_id.unique()) - set(meta["players"].player_id)))
    out["possession_frames_pct"] = round(100 * poss.poss_group.notna().mean(), 1)
    return out


def audit_all(root, match_ids=None, cache="cache") -> pd.DataFrame:
    ids = match_ids or load_index(root).match_id.tolist()
    return pd.DataFrame([audit_match(root, i, cache) for i in ids]).set_index("match_id")


# --------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="path to cloned SkillCorner/opendata repo")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--matches", nargs="*", type=int)
    a = ap.parse_args()
    pd.set_option("display.width", 220, "display.max_columns", 50)
    res = audit_all(a.root, a.matches, a.cache)
    print(res.T)
    Path(a.cache).mkdir(exist_ok=True)
    res.to_csv(Path(a.cache) / "audit.csv")
    print(f"\nSaved {Path(a.cache) / 'audit.csv'}")
