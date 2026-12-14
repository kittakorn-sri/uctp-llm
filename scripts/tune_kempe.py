"""Check the Kempe-chain probability of the Kempe SA baseline (config.P_KEMPE) on the training terms.

    python scripts/tune_kempe.py --tag kempe1

Each P_KEMPE of --grid is scored like a design candidate (TRAIN_TERMS x 4 seeds, BUDGET_SECONDS of CPU time,
fitness relative to plain SA); the best two on training and config.P_KEMPE are then run on VAL_TERMS.
result.json says whether config.P_KEMPE is within --tolerance of the best validation fitness ("ok"): the
baselines in heuristics/baselines/ and the operator library use config.P_KEMPE, so experiments/run_all.sh
stops if it is not, and P_KEMPE must then be changed by hand.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from kempe import make_code  # noqa: E402
from runner import Evaluator, env_info, parse_terms  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="kempe1")
    ap.add_argument("--grid", nargs="*", type=float, default=[0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--train", nargs="*", default=C.TRAIN_TERMS, help=argparse.SUPPRESS)
    ap.add_argument("--val", nargs="*", default=C.VAL_TERMS, help=argparse.SUPPRESS)
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--time", type=float, default=C.BUDGET_SECONDS)
    ap.add_argument("--tolerance", type=float, default=0.01, help="accepted validation gap of config.P_KEMPE")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    out = C.RESULTS_DIR / "kempe" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ev = Evaluator(args.time, args.jobs)

    def score(points, terms, seeds, label):
        ev.set_runs(parse_terms(terms), seeds)
        hs = [(p, ev.submit(make_code(p))) for p in points]
        rows = []
        for p, h in hs:
            fit, cost, res, err = ev.collect(h)
            rows.append(dict(p_kempe=p, fitness=fit, cost=cost, error=err))
            print(f"[{label}] P_KEMPE={p}: fitness {fit} cost {cost} err {err}", flush=True)
        return rows

    tr = score(args.grid, args.train, [7000 + i for i in range(args.n_seeds)], "train")
    ok = sorted([r for r in tr if r["fitness"] is not None], key=lambda r: r["fitness"])
    top = list(dict.fromkeys([r["p_kempe"] for r in ok[:2]] + [C.P_KEMPE]))
    va = score(top, args.val, [7900 + i for i in range(args.n_seeds)], "validation")
    best = min([r for r in va if r["fitness"] is not None], key=lambda r: r["fitness"])
    used = next((r for r in va if r["p_kempe"] == C.P_KEMPE), None)
    ok_used = bool(used and used["fitness"] is not None and used["fitness"] <= best["fitness"] * (1 + args.tolerance))
    (out / "kempe_best.py").write_text(make_code(best["p_kempe"]), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(dict(train=tr, validation=va, best=best, config_p_kempe=C.P_KEMPE,
                                                     config_fitness=used and used["fitness"], ok=ok_used,
                                                     tolerance=args.tolerance, env=env_info()), indent=1))
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Best P_KEMPE={best['p_kempe']} (validation fitness "
          f"{best['fitness']}); config P_KEMPE={C.P_KEMPE}: {used and used['fitness']} -> "
          f"{'ok' if ok_used else 'NOT within ' + str(args.tolerance)}", flush=True)
    ev.close()


if __name__ == "__main__":
    main()
