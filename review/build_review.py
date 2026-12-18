"""
Build a blind review set from the model's misses.   python misses.py --cache cache

Needs cache/decisions.csv (or decisions_tracking.csv) and cache/model_oof.csv (written by model.py).
Dependencies: pandas, numpy.

Uses the location + action model (column p_B), because that is the model nothing else improved on.
Three groups, 25 decisions each:
  surprise_shot : a shot followed within 10 s although p_B was among the LOWEST
  blanked       : no shot followed although p_B was among the HIGHEST
  control       : typical decisions (prediction close to the outcome's base rate), random
Controls are not selected on the prediction, so the comparison is misses versus ordinary cases of the same action.

Outputs
  cache/review_blind.csv   shuffled list (match_id, event_id, review_id) with NO group or prediction:
                           watch these first, write your note, THEN open the key.
  cache/review_key.csv     review_id -> group, prediction, action, player, minute
  cache/review_notes.csv   empty template: review_id, my_note

In the notebook:
    import pandas as pd
    from frame_viewer import *
    blind = pd.read_csv("cache/review_blind.csv")
    play(ROOT, int(blind.match_id[0]), blind.event_id[0], start=-10, stop=40)    # or browse(ROOT, blind)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

N = 25


def main(cache="cache", seed=7):
    f = Path(cache) / "decisions_tracking.csv"
    if not f.exists():
        f = Path(cache) / "decisions.csv"
    d = pd.read_csv(f)
    o = pd.read_csv(Path(cache) / "model_oof.csv")[["match_id", "event_id", "p_B"]]
    d = d.merge(o, on=["match_id", "event_id"])
    d = d[d.action.isin(["pass_to_box", "pass_att3", "recycle"])].copy()   # lost balls are not a choice we compare
    rng = np.random.default_rng(seed)

    surprise = d[d.shot10].nsmallest(N, "p_B").assign(group="surprise_shot")
    blanked = d[~d.shot10].nlargest(N, "p_B").assign(group="blanked")
    base = d.shot10.mean()
    # controls mirror the action mix of the misses (random within each action, misses excluded),
    # otherwise "group" would just be a proxy for "which action was taken"
    mix = pd.concat([surprise, blanked]).action.value_counts(normalize=True)
    pool = d[~d.event_id.isin(surprise.event_id) & ~d.event_id.isin(blanked.event_id)]
    parts = []
    for act, share in mix.items():
        k = int(round(share * N))
        cand = pool[pool.action == act]
        parts.append(cand.sample(min(k, len(cand)), random_state=seed))
    control = pd.concat(parts).assign(group="control")

    rv = pd.concat([surprise, blanked, control]).sample(frac=1, random_state=seed).reset_index(drop=True)
    rv["review_id"] = np.arange(1, len(rv) + 1)
    Path(cache).mkdir(exist_ok=True)
    rv[["review_id", "match_id", "event_id"]].to_csv(Path(cache) / "review_blind.csv", index=False)
    keep = ["review_id", "group", "p_B", "shot10", "action", "player_name", "role", "minute_start", "match_id", "event_id"]
    rv[keep].to_csv(Path(cache) / "review_key.csv", index=False)
    pd.DataFrame(dict(review_id=rv.review_id, my_note="")).to_csv(Path(cache) / "review_notes.csv", index=False)

    print(f"decisions considered: {len(d)} | base rate of a shot within 10 s: {base:.1%}")
    print(rv.groupby("group").agg(n=("review_id", "size"), mean_pred=("p_B", "mean"), shot_rate=("shot10", "mean")).round(3))
    print("\nactions in the review set:\n", rv.groupby(["group", "action"]).size().unstack(fill_value=0))
    print("\nsaved cache/review_blind.csv, review_key.csv, review_notes.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    main(ap.parse_args().cache)
