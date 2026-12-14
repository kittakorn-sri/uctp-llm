"""Run only the validation step of an evolve.py run from its saved last population (for a run that stopped
after its last generation, e.g. when a worker process died during validation).

    python scripts/revalidate.py --tag ops_s0 --components move,ops --baseline-file heuristics/baselines/kempe_ops.py

The same choice as evolve.py: the top --val-top candidates of the last population (the baseline excluded) on
the validation terms with seeds 900.., the lowest validation fitness wins. Writes validation.json, best.py and
run.json into results/evolve/<tag>/ (run.json marks the run as revalidated).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from heuristic_api import BASELINE_CODE  # noqa: E402
from runner import Evaluator, env_info, parse_terms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--components", default="move", choices=["move", "move,ops"])
    ap.add_argument("--time", type=float, default=C.BUDGET_SECONDS)
    ap.add_argument("--val", nargs="*", default=C.VAL_TERMS, help=argparse.SUPPRESS)
    ap.add_argument("--val-seeds", type=int, default=8)
    ap.add_argument("--val-top", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--baseline-file")
    args = ap.parse_args()

    out = C.RESULTS_DIR / "evolve" / args.tag
    pops = sorted(out.glob("population_g*.json"), key=lambda p: int(p.stem.split("_g")[1]))
    if not pops:
        raise SystemExit(f"no population_g*.json in {out}")
    pop = json.loads(pops[-1].read_text(encoding="utf-8"))
    comps = tuple(c.strip() for c in args.components.split(",") if c.strip())
    ref_code = Path(args.baseline_file).read_text(encoding="utf-8") if args.baseline_file else BASELINE_CODE
    val = parse_terms(args.val)
    t0 = time.time()

    ev = Evaluator(args.time, args.jobs, ref_code)
    ev.set_runs(val, [900 + i for i in range(args.val_seeds)])
    cands = [i for i in pop if i["id"] != 0][:args.val_top]
    print(f"{pops[-1].name}: validating", [(f"#{i['id']}", i["fitness"]) for i in cands], flush=True)
    vres = []
    for ind in cands:
        fit, sp, res, err = ev.collect(ev.submit(ind["code"]))
        vres.append(dict(id=ind["id"], train_fitness=ind["fitness"], val_fitness=fit, val_cost=sp, error=err))
        print(f"validation #{ind['id']}: train {ind['fitness']} -> val {fit} (cost {sp}) err={err}", flush=True)
    ok = [v for v in vres if v["val_fitness"] is not None]
    best_v = min(ok, key=lambda v: v["val_fitness"]) if ok else None
    if best_v is None or best_v["val_fitness"] >= 1.0:
        print("No evolved heuristic beats the baseline on validation.", flush=True)
    (out / "validation.json").write_text(json.dumps(dict(terms=val, seeds=ev.seeds, results=vres), indent=1))
    best = next(i for i in cands if best_v and i["id"] == best_v["id"]) if best_v else pop[0]
    (out / "best.py").write_text(
        f"# train fitness {best['fitness']}, validation fitness {best_v['val_fitness'] if best_v else None} "
        f"(candidate #{best['id']}, gen {best['gen']})\n# components: {','.join(comps)}\n"
        f"# idea: {best['thought']}\n{best['code']}", encoding="utf-8")
    (out / "run.json").write_text(json.dumps(dict(
        vars(args), components_list=list(comps), val_terms=val, best_id=best["id"],
        best_train_fitness=best["fitness"], best_val_fitness=best_v["val_fitness"] if best_v else None,
        revalidated_from=pops[-1].name, env=env_info(),
        minutes=round((time.time() - t0) / 60, 1)), indent=1))
    print("Done. best.py =", f"#{best['id']}", "->", out / "best.py", flush=True)
    ev.close()


if __name__ == "__main__":
    main()
