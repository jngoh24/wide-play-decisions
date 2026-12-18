# What decides a winger's final-third choice?

SkillCorner x PySport Analytics Cup 2.0 · Football · USA edition · A-League 2024/25 open data · Julian Ngoh (former professional winger)

## The question

A winger or full-back gets the ball wide in the final third. He can cross or pass into the box, play another forward pass, recycle, or shoot. Coaches judge the choice by what happens next. I asked two questions:

1. Beyond where he is and what he does, does anything measurable at that moment predict a shot within 10 seconds?
2. Do the defenders around the receiver (a defensive-positioning question) tell us anything about whether a pass completes that SkillCorner's own completion model does not already know?

## Method

3,344 possessions across all 20 matches that start in the attacking third in a wide or half-space channel, built from the dynamic events and 10 fps tracking. Models are logistic regression and gradient boosting (scikit-learn), validated by leaving one whole match out. Gains are changes in log loss against a baseline, with intervals from resampling matches.

The decision rules were written into the code before I saw results: a feature set only "helps" if its 99% interval sits entirely below zero. I added a shuffle placebo, seed-stability checks and a leakage probe, then watched 45 plays with the predictions hidden.

## Findings

**1. Where and what explain shots. Nothing else does.** Location plus action (box pass, other forward pass, recycle, lost ball) scores a log loss of 0.383 against 0.420 for the base rate. SkillCorner's pressure, space and difficulty labels added nothing (+0.004, 95% interval -0.001 to +0.010). Neither did my tracking measures (nearest defender, defenders in the box, goal-side defenders), nor any of ten pre-specified robustness variants, including boosted trees.

**2. A blind review shows why (Table 1).** I took the 25 shots the model thought least likely, the 25 box passes it thought most likely to lead to a shot (none did), and 25 typical plays. I watched 45 of them on the tracking and wrote my read of each before opening the key.

| Group (hidden while reviewing) | Reviewed | Sound idea | Reached a teammate | Outcome came from a later phase | Label questionable |
|---|---|---|---|---|---|
| Shot followed, model thought it very unlikely | 13 | 12 | 12 | 7 | 1 |
| No shot, model thought it very likely | 17 | 12 | 4 | 0 | 3 |
| Typical plays | 15 | 11 | 8 | 3 | 0 |
| **All** | **45** | **35** | **24** | **10** | **4** |

*Table 1. My labels of the plays; the choice counts as sound if it was right given what was on, whatever happened next.*

The surprise shots were mostly good passes whose shot came from a later phase of the same attack. The blanked box passes were mostly sound ideas that did not connect: 12 of 17 were good choices, 4 reached a teammate. In three, SkillCorner's label did not match the play, for example a blocked shot logged as an unsuccessful pass. "Shot within 10 seconds" is decided after the decision, so it punishes good choices.

**3. Defenders near the receiver add a small, checked gain to pass completion.** SkillCorner's completion model is already strong (AUC 0.857 on 2,172 final-third passes, 0.71 inside the box). Six measures around the receiver (nearest opponent, opponents within 3 and 5 m, opponents in the passing lane, passer-to-receiver distance) lowered log loss from 0.4002 to 0.3935 (99% interval -0.0147 to -0.0001). Shuffling those measures between passes of the same match, 200 times, never matched that (p = 0.005, Figure 1), and the interval stayed below zero for 5 of 5 bootstrap seeds.

![Figure 1](results/placebo.png)

*Figure 1. Change in log loss when the defender measurements are shuffled among passes of the same match (grey) versus the real ones (orange).*

Caveats: this was the best of 16 comparisons (a Bonferroni-corrected p is about 0.08), and it disappears in boosted trees and in box-only passes. A deliberately leaky probe, using columns recorded after the pass, gains about as much (-0.006). That shows how little room there is, and how easily leakage would fake a result.

## Why it matters

For analysts: judge a winger's choice by the situation, not by whether a shot came within 10 seconds. A failed box pass is often a good idea that did not connect. For builders: `decisions.py` turns SkillCorner events and tracking into one table of wide final-third decisions, and the evaluation comes with leakage checks and fixed stopping rules.

## Reproduce

Needs Python 3.10+, Git and Git LFS. The tracking files are several GB.

```
git clone https://github.com/jngoh24/wide-play-decisions.git
cd wide-play-decisions
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git lfs install
git clone https://github.com/SkillCorner/opendata.git opendata
(cd opendata && git lfs pull)
python run_all.py --root opendata
```

The first run takes about 30 minutes, mostly parsing tracking once. Add `--quick` to use 20 placebo shuffles instead of 200. Output files land in `results/`. If the tracking files are still LFS placeholders, `run_all.py` says so and runs the event-only steps.

- `decisions.py`: the decision table. `ingest.py`: loaders.
- `model.py`, `model_check.py`: shot models and robustness variants.
- `completion.py`, `completion_check.py`: pass-completion models and the placebo test.
- `review/`: the blind-review key and my notes. `build_review.py` made them; do not rerun it, it overwrites the notes.
- `frame_viewer.py`: the pitch viewer I used for the review.

## Limits

Twenty matches, one league. Only about 58% of tracked player positions were seen on camera; the rest are estimated. I reviewed 45 of the 75 sampled plays, alone, and the labels are my judgment.

## Licence

MIT (`LICENSE.md`). The SkillCorner data is not included and belongs to SkillCorner.
