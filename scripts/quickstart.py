"""Quick check that the installation and the dataset work (about 1 minute on a laptop, no GPU, no LLM).

    python scripts/quickstart.py                                  # baseline SA on 2026-1, 2 seeds x 10 s
    python scripts/quickstart.py --files heuristics/baselines/*.py   # also other heuristics
    python scripts/quickstart.py --term 2023-2 --seconds 30 --seeds 0 1 2

For each run: build a timetable greedily, improve it with simulated annealing for --seconds of CPU time,
then re-score the final timetable from scratch. Prints the objective (1000 x hard violations + weighted
soft cost; lower is better) and, for each heuristic file, its mean ratio to the baseline on the same seeds.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from heuristic_api import BASELINE_CODE  # noqa: E402
from instance import list_terms  # noqa: E402
from runner import run_sa  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--term", default="2026-1")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--files", nargs="*", default=[], help="heuristic .py files (select_move)")
    a = ap.parse_args()

    terms = list_terms()
    print(f"dataset: {C.PROCESSED_DIR}  ({len(terms)} terms: {terms[0]} .. {terms[-1]})")
    if a.term not in terms:
        sys.exit(f"unknown term {a.term}")

    progs = [("baseline", BASELINE_CODE)]
    for f in a.files:
        code = Path(f).read_text(encoding="utf-8")
        name = Path(f).parent.name if Path(f).name == "best.py" else Path(f).stem
        progs.append((name, code))

    res = {}
    for name, code in progs:
        for s in a.seeds:
            t = time.time()
            r = run_sa(code, a.term, s, seconds=a.seconds)
            res[name, s] = r["objective"]
            msg = f"objective {r['objective']:.1f}  hard {r['hard']}" if r["objective"] is not None else r["error"]
            print(f"{name:28s} seed {s}: {msg}   ({time.time() - t:.0f} s)")

    if len(progs) > 1:
        print("\nratio to baseline (mean over seeds; < 1 is better):")
        for name, _ in progs[1:]:
            rs = [res[name, s] / res["baseline", s] for s in a.seeds
                  if res[name, s] is not None and res["baseline", s]]
            print(f"  {name:28s} {sum(rs) / len(rs):.3f}" if rs else f"  {name:28s} failed")
        print("(two short runs only show that things work; the paper's comparisons use scripts/evaluate.py)")


if __name__ == "__main__":
    main()
