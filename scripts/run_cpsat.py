"""Phase 3 baseline: solve each term with CP-SAT and compare with the real timetable.

    cd ~/work/uctp-llm
    nohup python scripts/run_cpsat.py --terms 2026-1 2026-2 --time 300 > logs/cpsat.log 2>&1 &
    nohup python scripts/run_cpsat.py --all --time 300 > logs/cpsat.log 2>&1 &     # 22 terms

Outputs: results/cpsat/<term>.csv (timetable found), results/cpsat/summary.csv
(real vs CP-SAT: hard violations, weighted soft score, each soft term), results/cpsat/report.md.
Both timetables are scored by the same checker (uctp/checker.py).
"""
import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from checker import evaluate, hard_total, weighted_soft  # noqa: E402
from events import build_events, events_to_assignment  # noqa: E402
from instance import list_terms, load_term  # noqa: E402
from runner import md_table  # noqa: E402
from cpsat import solve  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", nargs="*", default=["2026-1"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--time", type=float, default=C.CPSAT_TIME_LIMIT_S)
    ap.add_argument("--workers", type=int, default=C.CPSAT_WORKERS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    terms = list_terms() if args.all else args.terms

    rooms = pd.read_csv(C.ROOMS_FILE, dtype={"room": str})
    seats = dict(zip(rooms.room, rooms.seats))
    out_dir = C.RESULTS_DIR / "cpsat"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for term in terms:
        inst = load_term(term)
        events = build_events(inst)
        placed, info = solve(events, seats, learned=inst.learned, time_limit=args.time, workers=args.workers,
                             seed=args.seed)
        real = evaluate(inst, inst.meetings)
        row = dict(term=term, **{f"cpsat_{k}": v for k, v in info.items()},
                   real_hard=hard_total(real), real_weighted_soft=weighted_soft(real))
        if placed:
            assign = events_to_assignment(events, placed)
            assign.to_csv(out_dir / f"{term}.csv", index=False, encoding="utf-8-sig")
            res = evaluate(inst, assign)
            row.update(cpsat_hard=hard_total(res), cpsat_weighted_soft=weighted_soft(res),
                       **{f"cpsat_{k}": v for k, v in res.hard.items() if v is not None},
                       **{f"cpsat_{k}": res.soft[k] for k in C.SOFT_WEIGHTS})
        row.update(**{f"real_{k}": v for k, v in real.hard.items() if v is not None},
                   **{f"real_{k}": real.soft[k] for k in C.SOFT_WEIGHTS})
        rows.append(row)
        print(f"{term}: {info['status']} in {info['seconds']} s | events {info['n_events']} (locked {info['n_locked']}) | "
              f"real hard={row['real_hard']} soft={row['real_weighted_soft']:.0f} | "
              f"cpsat hard={row.get('cpsat_hard')} soft={row.get('cpsat_weighted_soft')}", flush=True)

    S = pd.DataFrame(rows)
    S.to_csv(C.RESULTS_DIR / "cpsat" / "summary.csv", index=False, encoding="utf-8-sig")
    cols = ["term", "cpsat_status", "cpsat_seconds", "real_hard", "cpsat_hard", "real_weighted_soft", "cpsat_weighted_soft"]
    with open(C.RESULTS_DIR / "cpsat" / "report.md", "w", encoding="utf-8") as f:
        f.write("# Phase 3: CP-SAT baseline vs the real timetable\n\n")
        f.write(f"Time limit {args.time} s per term, {args.workers} workers, seed {args.seed}. Weights: {C.SOFT_WEIGHTS}\n\n")
        f.write(md_table(S[[c for c in cols if c in S.columns]]) + "\n\n")
        soft_cols = [c for c in S.columns if c.startswith(("real_S", "cpsat_S"))]
        f.write("## Soft terms (unweighted)\n\n" + md_table(S[["term"] + sorted(soft_cols, key=lambda c: c.split("_", 1)[1])]) + "\n")
    print("Done. Summary in", C.RESULTS_DIR / "cpsat" / "summary.csv")


if __name__ == "__main__":
    main()
