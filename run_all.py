"""
Reproduce every number, table and figure in the README.

    python run_all.py --root opendata            # full run (needs the Git LFS tracking files), about 30 minutes the first time
    python run_all.py --root opendata --quick    # 20 placebo shuffles instead of 200, for a fast check

Each step's output is saved in results/. If the tracking files are still Git LFS placeholders the tracking steps are skipped and
the event-only steps still run.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from ingest import _is_lfs_pointer, _mdir


def tracking_available(root):
    matches = sorted((Path(root) / "data" / "matches").iterdir())
    if not matches:
        return False
    mid = matches[0].name
    p = _mdir(root, int(mid)) / f"{mid}_tracking_extrapolated.jsonl"
    return p.exists() and not _is_lfs_pointer(p)


def step(n, name, cmd, log):
    print(f"\n[{n}] {name}\n    $ {' '.join(cmd)}", flush=True)
    t = time.time()
    with open(Path("results") / log, "w") as f:
        proc = subprocess.run([sys.executable] + cmd, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode:
        print(f"    FAILED. See results/{log}\n" + "".join(open(Path("results") / log).readlines()[-15:]))
        sys.exit(proc.returncode)
    print(f"    done in {time.time() - t:.0f}s -> results/{log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="opendata", help="folder of the cloned SkillCorner/opendata repo")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if not (Path(a.root) / "data" / "matches.json").exists():
        sys.exit(f"Cannot find {a.root}/data/matches.json. Clone https://github.com/SkillCorner/opendata into {a.root} first.")
    Path("results").mkdir(exist_ok=True)
    trk = tracking_available(a.root)
    if not trk:
        print("NOTE: the tracking files are Git LFS placeholders (run `git lfs install && git lfs pull` inside the data folder).\n"
              "      Running the event-only steps; the tracking steps and Figure 1 are skipped.")
    t = ["--tracking"] if trk else []
    step(1, "Build the decision table", ["decisions.py", "--root", a.root, "--cache", a.cache] + t, "1_decisions.txt")
    step(2, "Shot model: location, action, SkillCorner labels, tracking", ["model.py", "--cache", a.cache], "2_shot_model.txt")
    step(3, "Shot model: ten pre-specified robustness variants", ["model_check.py", "--cache", a.cache], "3_shot_robustness.txt")
    step(4, "Pass-completion models", ["completion.py", "--root", a.root, "--cache", a.cache] + t, "4_completion.txt")
    if trk:
        step(5, "Placebo, seed and feature checks", ["completion_check.py", "--root", a.root, "--cache", a.cache,
                                                      "--perms", "20" if a.quick else "200", "--out", "results"], "5_completion_check.txt")
        step(6, "Figure 1", ["make_figure.py"], "6_figure.txt")
    step(7, "Table 1: blind review", ["review/review_summary.py"], "7_review_table.txt")
    print("\nAll done. Results are in results/.")


if __name__ == "__main__":
    main()
