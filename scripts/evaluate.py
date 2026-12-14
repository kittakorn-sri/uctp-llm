"""Test heuristics on terms never used during design, with fresh seeds, at equal CPU time.

    python scripts/evaluate.py --tag main240 --time 240 --seeds 100-139 --files H1.py H2.py ...
    python scripts/evaluate.py --tag old60 --time 60 --seeds 100-109 --terms-set old_test --files ...

Every heuristic is run on the same (term, seed) pairs with the same CPU seconds per run (construction
included). Runs are paired: all heuristics of one (term, seed) are submitted together, so they run under the
same machine load; --jobs defaults to half the logical cores. baseline_AA (plain SA run again under another
name) shows the size of the measurement noise. Put every heuristic of a comparison into ONE call: results
of separate calls (batches) differ by 1-2% from machine load alone.

Resumable: each finished run is appended to runs.csv at once, and a call with the same --tag skips the
(heuristic, term, seed) runs already there (the heuristic files must not have changed).

Statistics per heuristic vs plain SA, paired by (term, seed): mean objective, sd, best, mean ratio, wins and
losses, two-sided paired permutation test (sign flips, 20,000 resamples), failed runs. Gap to the CP-SAT
lower bound (results/cpsat/summary*.csv, if present) uses the same objective.

Outputs: results/evaluate/<tag>/runs.csv, report.md, run.json and a copy of every heuristic tested.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from heuristic_api import BASELINE_CODE  # noqa: E402
from runner import env_info, limit_memory, lower_bounds, md_table, parse_seeds, perm_test, run_sa  # noqa: E402

warnings.filterwarnings("ignore")


def run(name, code, term, seed, seconds):
    r = run_sa(code, term, seed, seconds=seconds)
    r.pop("breakdown", None)
    r.pop("op_stats", None)
    return dict(heuristic=name, term=term, seed=seed, **r)


def file_name(f):
    """Name of a heuristic file in the tables: results/evolve/<tag>/best.py -> <tag>, else the file stem."""
    p = Path(f)
    return p.parent.name if p.stem == "best" else p.stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--files", nargs="*", default=[], help="heuristic .py files")
    ap.add_argument("--terms-set", choices=["test", "old_test"], default="test", help="terms of config.py")
    ap.add_argument("--terms", nargs="*", help="explicit terms (overrides --terms-set; tests only)")
    ap.add_argument("--seeds", nargs="*", default=[C.SEEDS["test_short"]])
    ap.add_argument("--time", type=float, default=C.BUDGET_SECONDS, help="CPU seconds per run")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--no-aa", dest="aa", action="store_false", help="skip the A/A copy of the baseline")
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    terms = args.terms or C.split()[args.terms_set]

    heur = {"baseline": BASELINE_CODE}
    if args.aa:
        heur["baseline_AA"] = BASELINE_CODE          # same code again: shows the measurement noise
    for f in args.files:
        name = file_name(f)
        if name in heur:
            raise SystemExit(f"two heuristics are named {name}: rename one file")
        heur[name] = Path(f).read_text(encoding="utf-8")

    out = C.RESULTS_DIR / "evaluate" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    for name, code in heur.items():
        fp = out / f"{name}.py"
        if fp.exists() and fp.read_text(encoding="utf-8") != code:
            raise SystemExit(f"{fp} differs from the heuristic given now: use a new --tag")
        fp.write_text(code, encoding="utf-8")

    runs_csv = out / "runs.csv"
    done = set()
    if runs_csv.exists():
        old = pd.read_csv(runs_csv)
        done = set(zip(old.heuristic, old.term, old.seed))
    # paired design: all heuristics of one (term, seed) are submitted together, so they run at the same time
    tasks = [(n, c, t, s) for t in terms for s in seeds for n, c in heur.items() if (n, t, s) not in done]
    print(f"{len(tasks)} runs to do ({len(heur)} heuristics x {len(terms)} terms x {len(seeds)} seeds, "
          f"{len(done)} already done), {args.time} CPU s each", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=limit_memory) as ex:
        futs = [ex.submit(run, n, c, t, s, args.time) for n, c, t, s in tasks]
        for k, f in enumerate(futs, 1):
            row = pd.DataFrame([f.result()])
            row.to_csv(runs_csv, mode="a", header=not runs_csv.exists(), index=False)
            if k % 20 == 0:
                print(f"  {k}/{len(futs)} done", flush=True)
    R = pd.read_csv(runs_csv)
    R = R[R.heuristic.isin(heur) & R.term.isin(terms) & R.seed.isin(seeds)]
    bad = R[R.objective.isna()]
    if len(bad):
        print("FAILED runs:\n", bad[["heuristic", "term", "seed", "error"]].to_string(index=False), flush=True)

    lb = lower_bounds()
    base = R[R.heuristic == "baseline"].set_index(["term", "seed"]).objective
    summ = []
    for name, g in R.groupby("heuristic", sort=False):
        failed = int(g.objective.isna().sum())                # e.g. a heuristic that hangs on one term
        g = g.dropna(subset=["objective"]).set_index(["term", "seed"])
        if g.empty:
            summ.append(dict(heuristic=name, runs=0, failed=failed))
            continue
        row = dict(heuristic=name, runs=len(g), failed=failed, mean=round(g.objective.mean(), 1),
                   sd=round(g.objective.std(), 1),
                   best=g.objective.min(), mean_evals=int(g.evals.mean()), mean_seconds=round(g.seconds.mean(), 1))
        for t in terms:
            if t not in g.index.get_level_values("term"):
                row[f"{t}_mean"] = None
                continue
            gt = g.xs(t, level="term").objective
            row[f"{t}_mean"] = round(gt.mean(), 1)
            if name != "baseline" and t in base.index.get_level_values("term"):
                kt = gt.index.intersection(base.xs(t, level="term").index)
                row[f"{t}_ratio"] = round((gt[kt] / base.xs(t, level="term")[kt]).mean(), 3) if len(kt) else None
            if t in lb:
                row[f"{t}_gap_to_LB_%"] = round(100 * (gt.mean() - lb[t]) / lb[t], 1)
        if name != "baseline":
            common = g.index.intersection(base.index)
            diffs = [g.objective[k] - base[k] for k in common]
            if common.size:
                row.update(pairs=len(common),
                           ratio_vs_base=round(sum(g.objective[k] / base[k] for k in common) / len(common), 4),
                           wins=sum(d < 0 for d in diffs), losses=sum(d > 0 for d in diffs),
                           p_perm=round(perm_test(diffs), 4))
        summ.append(row)
    S = pd.DataFrame(summ)
    with open(out / "report.md", "w", encoding="utf-8") as f:
        f.write(f"# Test {args.tag}\n\n")
        f.write(f"Terms {terms}, seeds {seeds[0]}..{seeds[-1]} ({len(seeds)}), {args.time} CPU s per run. "
                f"Lower bounds (CP-SAT): {lb}. Objective = hard x 1000 + soft. Failed runs are counted in "
                "'failed' and left out of the paired statistics.\n\n")
        f.write(md_table(S) + "\n")
    (out / "run.json").write_text(json.dumps(dict(vars(args), terms=terms, seeds=seeds, heuristics=list(heur),
                                                  minutes=round((time.time() - t0) / 60, 1), env=env_info()),
                                             indent=1))
    print(S.to_string(index=False))
    print("Done. Report in", out / "report.md", flush=True)


if __name__ == "__main__":
    main()
