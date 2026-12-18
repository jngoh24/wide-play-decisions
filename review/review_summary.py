"""
Table 1 of the README: the blind review, by group.   python review/review_summary.py

Reads review/review_key.csv (review_id -> group) and review/review_notes.csv (my labels, written BEFORE I opened the key).
Only rows with a written note count; the rest of the 75 were not reviewed.

Labels (y = yes, blank = no)
  good_idea      the choice was sound given what was on, whatever happened next
  worked         the ball reached a teammate (a delivery that was blocked or went out is "no")
  second_phase   the play went on into a further phase (more passes, a recycled ball) before any shot
  label_wrong    SkillCorner's pass or outcome label does not match what happened (e.g. a blocked shot logged as a pass)
"""
from pathlib import Path
import pandas as pd

here = Path(__file__).parent
key = pd.read_csv(here / "review_key.csv")
notes = pd.read_csv(here / "review_notes.csv")
m = key.merge(notes, on="review_id")
m = m[m.my_note.fillna("").str.len() > 0].copy()
for c in ["good_idea", "worked", "second_phase", "label_wrong"]:
    m[c] = m[c].fillna("").astype(str).str.strip().str.lower().eq("y")

names = {"surprise_shot": "Shot followed, model thought it very unlikely", "blanked": "No shot, model thought it very likely",
         "control": "Typical plays"}
g = m.groupby("group").agg(reviewed=("review_id", "size"), sound=("good_idea", "sum"), reached=("worked", "sum"),
                           later=("second_phase", "sum"), label=("label_wrong", "sum"))
g = g.loc[["surprise_shot", "blanked", "control"]]
tot = g.sum()
lines = ["| Group (hidden while reviewing) | Reviewed | Sound idea | Reached a teammate | Shot or outcome came from a later phase | Label questionable |",
         "|---|---|---|---|---|---|"]
for k, r in g.iterrows():
    lines.append(f"| {names[k]} | {r.reviewed} | {r.sound} | {r.reached} | {r.later} | {r.label} |")
lines.append(f"| **All** | **{tot.reviewed}** | **{tot.sound}** | **{tot.reached}** | **{tot.later}** | **{tot.label}** |")
out = "\n".join(lines)
print(out)
Path("results").mkdir(exist_ok=True)
Path("results/table1_review.md").write_text(out + "\n")
print(f"\n{int(tot.reviewed)} of {len(key)} decisions reviewed.")
