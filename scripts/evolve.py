"""LLM-designed move selection for SA, evolved with an EoH-style loop (Liu et al., ICML 2024).

    python scripts/evolve.py --tag move_s0 --seed 0                                    # free code
    python scripts/evolve.py --tag ops_s0  --seed 0 --components move,ops \
           --baseline-file results/kempe/kempe1/kempe_ops.py                           # operator library

What the LLM writes: select_move(st, rng, ctx) (uctp/heuristic_api.py); with --components move,ops it may
also call the operators of uctp/operators.py. The reference heuristic (--baseline-file, default plain SA) is
shown to the LLM and is the denominator of the fitness.

Protocol (uctp/config.py):
  * every run (construction + SA) has the same CPU time, BUDGET_SECONDS (20 s);
  * fitness = mean over TRAIN_TERMS x --n-seeds of objective(candidate) / objective(reference), same term,
    seed and budget; seeds change every generation and the survivors are re-run on them (running mean);
  * the final heuristic is the best of the top --val-top candidates on VAL_TERMS x --val-seeds fresh seeds;
  * TEST_TERMS and OLD_TEST_TERMS are never used here (scripts/evaluate.py).
Operators (EoH): i1 new, e1 different from parents, e2 common idea of parents, m1 change, m2 parameters.
One repair round shows a failing candidate its error. Heuristics that modify the state are rejected.

Outputs in results/evolve/<tag>/: candidates.jsonl (every candidate: prompt, reply, code, runs, fitness),
population_g<gen>.json, validation.json, best.py, run.json (settings, model digest, versions, LLM time).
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from heuristic_api import BASELINE_CODE, COMPONENT_FUNCS, api_doc  # noqa: E402
from llm_client import LLM, model_info, parse_reply  # noqa: E402
from runner import Evaluator, env_info, parse_terms  # noqa: E402
from operators import late_accept, op_summary  # noqa: E402

warnings.filterwarnings("ignore")

SYSTEM = ("You are an expert in combinatorial optimisation and metaheuristics. You write correct, fast, "
          "self-contained Python. Answer with one sentence describing the idea in curly braces {...}, then "
          "one ```python``` block that defines the requested functions.")

# ---------------------------------------------------------------- prompts
def _show(ind):
    c = ind.get("cost")
    cs = f"{c:.2f} (baseline 1.00; lower is faster)" if c else "n/a"
    bd = ind.get("breakdown")
    bline = ("\nIts final soft cost per run, by constraint: " +
             ", ".join(f"{k} {v}" for k, v in sorted(bd.items(), key=lambda x: -x[1]) if v)) if bd else ""
    runs = f" (mean over {ind['n_runs']} runs)" if ind.get("n_runs") else ""
    epc = ind.get("evals_per_call")
    eline = (f"\nEvaluations per select_move call: {epc} (baseline ~0.9; more means budget spent looking instead "
             f"of moving)") if epc is not None and ind.get("show_epc") else ""
    ops = ind.get("ops")
    oline = ("\nMoves by operator (share of moves tried / accepted / share of total improvement): " +
             "; ".join(f"{k} {v['share']:.0%} / {v['accept']:.0%} / {v['improve_share']:.0%}" for k, v in ops.items())
             ) if ops and ind.get("show_ops") else ""
    la = ind.get("late_accept")
    lline = (f"\nAcceptance rate in the last 20% of the run: {la:.2%}" if la is not None and ind.get("show_ops") else "")
    return (f"Idea: {ind['thought']}\nFitness: {ind['fitness']}{runs}   CPU time per evaluation: {cs}{bline}{eline}{oline}{lline}\n"
            f"```python\n{ind['code']}\n```")


def prompt(op, parents, n_runs, ref_code=BASELINE_CODE, components=("move",), base_breakdown=None,
           base_res=None):
    base_ops = op_summary(base_res) if base_res else None
    base_late = late_accept(base_res) if base_res else None
    bb = ("\nWhere the baseline's remaining soft cost comes from (mean per run): " +
          ", ".join(f"{k} {v}" for k, v in sorted(base_breakdown.items(), key=lambda x: -x[1]) if v) +
          ". The biggest parts are where improvement is possible.\n") if base_breakdown else ""
    if base_ops and "ops" in components:
        bb += ("How the baseline's moves did (share of moves tried / accepted / share of total improvement): " +
               "; ".join(f"{k} {v['share']:.0%} / {v['accept']:.0%} / {v['improve_share']:.0%}"
                         for k, v in base_ops.items()) + ".\n")
        if base_late is not None:
            bb += f"The baseline's acceptance rate in the last 20% of the run: {base_late:.2%}.\n"
    head = api_doc(components) + bb + (
        f"\nFitness = mean over {n_runs} runs (several timetabling instances and seeds) of (objective with your "
        "heuristic) / (objective with the baseline below, same instance, seed and CPU time); lower is better, "
        "1.0 = as good as the baseline. Every heuristic starts from the same greedy initial timetable, then "
        "simulated annealing runs with its select_move. The baseline's select_move:"
        f"\n```python\n{ref_code}```\n")
    if op == "i1":
        return head + "\nDesign a new heuristic that should beat the baseline."
    shown = "\n\n".join(f"Heuristic {i + 1}:\n"
                          f"{_show(dict(p, show_epc=True, show_ops='ops' in components))}"
                          for i, p in enumerate(parents))
    task = {
        "e1": "Design a new heuristic whose idea is totally different from all of them.",
        "e2": "Find the common backbone idea of these heuristics, then design a new heuristic that builds on "
              "that backbone but adds a different, better idea.",
        "m1": "Modify this heuristic to make it better (for example a different move type or better targeting), "
              "without making it slower than it needs to be.",
        "m2": "Keep the structure of this heuristic but change its parameters (probabilities, sample sizes, "
              "thresholds) to make it better.",
    }[op]
    funcs = ", ".join(f for c in components for f in COMPONENT_FUNCS[c])
    return head + f"\nExisting heuristics:\n\n{shown}\n\n{task} Write {funcs}."


def repair_prompt(code, err, components=("move",)):
    return (api_doc(components) + f"\nThis heuristic fails with the error below. Fix it, keeping its idea.\n\n"
            f"Error: {err}\n\n```python\n{code}\n```")


# ---------------------------------------------------------------- evolution
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai", "dummy"])
    ap.add_argument("--model", default=C.LLM_MAIN)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--pop", type=int, default=6)
    ap.add_argument("--gens", type=int, default=6)
    ap.add_argument("--n-seeds", type=int, default=2, help="seeds per training term (new seeds every generation)")
    ap.add_argument("--val-seeds", type=int, default=8)
    ap.add_argument("--val-top", type=int, default=4)
    ap.add_argument("--components", default="move", choices=["move", "move,ops"],
                    help="move: free code; move,ops: free code that may call the operator library")
    ap.add_argument("--time", type=float, default=C.BUDGET_SECONDS, help="CPU seconds per run")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-repair", dest="repair", action="store_false")
    ap.add_argument("--baseline-file", help="reference heuristic (default: plain SA, heuristic_api.BASELINE_CODE)")
    ap.add_argument("--train", nargs="*", default=C.TRAIN_TERMS, help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--val", nargs="*", default=C.VAL_TERMS, help=argparse.SUPPRESS)
    args = ap.parse_args()
    sp = C.split()                                            # raises if the protocol's term sets overlap
    train, val = parse_terms(args.train), parse_terms(args.val)
    comps = tuple(args.components.split(","))
    required = ("select_move",)
    for t in sp["test"] + sp["old_test"]:
        assert t not in train and t not in val, f"test term {t} must not be used during design"
    assert not set(train) & set(val), "training and validation terms overlap"

    rng = random.Random(args.seed)
    llm = LLM(args.backend, args.model, args.temperature, args.think, seed=args.seed)
    if args.backend != "dummy":                               # check the model answers before any work
        try:
            t = time.time()
            llm.chat("You are terse.", "Reply with the single word OK.")
            print(f"LLM check: {args.model} answered in {time.time() - t:.0f} s", flush=True)
        except Exception as e:                                # noqa: BLE001
            raise SystemExit(f"LLM check failed: {e}. Is Ollama running on the GPU? Check `nvidia-smi` and "
                             "`ollama ps` (a model load error shows in logs/ollama.log).")
    minfo = model_info(args.model) if args.backend == "ollama" else dict(model=args.model, backend=args.backend)
    out = C.RESULTS_DIR / "evolve" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    ref_code = Path(args.baseline_file).read_text(encoding="utf-8") if args.baseline_file else BASELINE_CODE
    ev = Evaluator(args.time, args.jobs, ref_code)
    log = open(out / "candidates.jsonl", "w", encoding="utf-8")          # a new run starts a new log
    t_start = time.time()
    n_cand = 0
    n_runs = len(train) * args.n_seeds
    print(f"train {train} | val {val} | {args.time} CPU s per run | jobs {args.jobs} | model {minfo}", flush=True)

    def gen_seeds(gen):
        return [args.seed * 100000 + gen * 100 + i for i in range(args.n_seeds)]

    fails = {"n": 0}

    def ask(p):
        t = time.time()
        try:
            reply = llm.chat(SYSTEM, p)
            fails["n"] = 0
        except Exception as e:                                # noqa: BLE001
            reply = ""
            fails["n"] += 1
            print("LLM error:", e, flush=True)
            if fails["n"] >= 5:                               # do not run on for hours without a model
                raise SystemExit(f"Stopping: 5 LLM calls in a row failed (last: {e}). Is Ollama running on the GPU? "
                                 "Check `nvidia-smi` and `ollama ps`.")
        return reply, round(time.time() - t, 1)

    def record(ind):
        log.write(json.dumps(ind, ensure_ascii=False) + "\n")
        log.flush()

    def batch(jobs, gen):
        """jobs = [(op, parents)]. The LLM writes candidates one by one while earlier ones are evaluated."""
        nonlocal n_cand
        items = []
        for op, parents in jobs:
            p = prompt(op, parents, n_runs, ref_code, comps, ev.base_breakdown, ev.base)
            reply, llm_s = ask(p)
            thought, code = parse_reply(reply, required)
            items.append(dict(op=op, parents=parents, prompt=p, reply=reply, thought=thought, code=code,
                              llm_s=llm_s, handle=ev.submit(code) if code else None))
        for it in items:
            it["fit"], it["speed"], it["res"], it["err"] = (None, None, {}, "no code in reply") \
                if it["handle"] is None else ev.collect(it["handle"])
        if args.repair:
            fix = [it for it in items if it["err"] and it["code"]]
            for it in fix:
                r2, s2 = ask(repair_prompt(it["code"], it["err"], comps))
                it["llm_s"] += s2
                th2, code2 = parse_reply(r2, required)
                it.update(r2=r2, code2=code2, th2=th2, h2=ev.submit(code2) if code2 else None)
            for it in fix:
                if it["h2"] is None:
                    continue
                f2, sp2, res2, err2 = ev.collect(it["h2"])
                print(f"   repair of {it['op']}: {it['err'][:70]} -> fit={f2} err={err2}", flush=True)
                if err2 is None:
                    it.update(code=it["code2"], fit=f2, cost=sp2, res=res2, err=None, repaired=True,
                              thought=it["thought"] or it["th2"], reply=it["reply"] + "\n\n[REPAIR]\n" + it["r2"])
        inds = []
        for it in items:
            n_cand += 1
            ind = dict(id=n_cand, gen=gen, op=it["op"], parents=[q["id"] for q in it["parents"]],
                       thought=it["thought"], code=it["code"], fitness=it["fit"], cost=it["speed"],
                       ratio_sum=ev.ratio_sum(it["res"])[0] if it["fit"] is not None else None,
                       n_runs=len(it["res"]) if it["fit"] is not None else 0,
                       breakdown=ev.mean_breakdown(it["res"]) if it["fit"] is not None else None,
                       evals_per_call=ev.evals_per_call(it["res"]) if it["fit"] is not None else None,
                       ops=op_summary(it["res"]) if it["fit"] is not None else None,
                       late_accept=late_accept(it["res"]) if it["fit"] is not None else None,
                       error=it["err"], repaired=it.get("repaired", False), llm_seconds=it["llm_s"],
                       seeds=ev.seeds, runs={f"{k[0]}|{k[1]}": v for k, v in it["res"].items()},
                       prompt=it["prompt"], reply=it["reply"])
            record(ind)
            print(f"g{gen} #{n_cand} {it['op']} fit={it['fit']} cost={it['speed']} llm={it['llm_s']}s "
                  f"err={it['err']} | {(it['thought'] or '')[:80]}", flush=True)
            inds.append(ind)
        return inds

    def reevaluate(pop, gen):
        """Re-run the surviving population on this generation's seeds."""
        hs = [(ind, ev.submit(ind["code"])) for ind in pop if ind["id"] != 0]
        for ind, h in hs:
            fit, sp, res, err = ev.collect(h)
            if fit is None:                                   # fails on new seeds: out
                ind.update(fitness=None, error=err)
            else:                                             # running mean over every seed set seen so far
                sr, n = ev.ratio_sum(res)
                ind["ratio_sum"] = (ind.get("ratio_sum") or 0.0) + sr
                ind["n_runs"] = (ind.get("n_runs") or 0) + n
                cost = sp if sp is not None else ind.get("cost")
                ind.update(fitness=round(ind["ratio_sum"] / ind["n_runs"], 4), cost=cost,
                           error=None, breakdown=ev.mean_breakdown(res), evals_per_call=ev.evals_per_call(res),
                           ops=op_summary(res), late_accept=late_accept(res))
            record(dict(id=ind["id"], gen=gen, op="reeval", fitness=ind["fitness"], gen_fitness=fit, cost=sp,
                        n_runs=ind.get("n_runs"), error=err, seeds=ev.seeds,
                        runs={f"{k[0]}|{k[1]}": v for k, v in res.items()}))
        return pop

    def valid(pop):
        return sorted([i for i in pop if i["fitness"] is not None], key=lambda i: i["fitness"])

    baseline = dict(id=0, gen=0, op="baseline", parents=[], code=ref_code, fitness=1.0, cost=1.0, error=None,
                    thought=(f"Baseline from {Path(args.baseline_file).name} (its code is shown above)."
                             if args.baseline_file else "Baseline: random move, room change or time swap."))

    # generation 0
    ev.set_runs(train, gen_seeds(0))
    pop = [baseline]
    for _ in range(3):
        need = args.pop + 1 - len(valid(pop))
        if need <= 0:
            break
        pop += batch([("i1", [])] * need, 0)
    pop = valid(pop)[:args.pop]
    (out / "population_g0.json").write_text(json.dumps(pop, ensure_ascii=False, indent=1))
    print(f"== gen 0: best {pop[0]['fitness']} (#{pop[0]['id']}), elapsed {(time.time() - t_start) / 60:.1f} min",
          flush=True)

    for gen in range(1, args.gens + 1):
        ev.set_runs(train, gen_seeds(gen))                    # new seeds; the baseline is 1.0 by definition
        pop = valid(reevaluate(pop, gen))
        jobs = []
        for op in ("e1", "e2", "m1", "m2"):
            for _ in range(max(1, args.pop // 2)):
                k = 2 if op in ("e1", "e2") else 1
                w = [1 / (r + 1) for r in range(len(pop))]          # rank-based parent selection
                parents = []
                while len(parents) < min(k, len(pop)):
                    c = rng.choices(pop, weights=w)[0]
                    if c not in parents:
                        parents.append(c)
                jobs.append((op, parents))
        children = batch(jobs, gen)
        seen, merged = set(), []
        for i in valid(pop + children):                              # drop duplicate code
            key = (i["code"] or "").strip()
            if key not in seen:
                seen.add(key)
                merged.append(i)
        pop = merged[:args.pop]
        (out / f"population_g{gen}.json").write_text(json.dumps(pop, ensure_ascii=False, indent=1))
        print(f"== gen {gen}: best {pop[0]['fitness']} (#{pop[0]['id']}, cost {pop[0].get('cost')}), "
              f"LLM {llm.calls} calls {llm.seconds / 60:.1f} min, elapsed {(time.time() - t_start) / 60:.1f} min",
              flush=True)

    # validation: pick the final heuristic on unseen terms and seeds
    ev.set_runs(val, [900 + i for i in range(args.val_seeds)])
    cands = [i for i in pop if i["id"] != 0][:args.val_top]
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
        vars(args), components_list=list(comps), train_terms=train, val_terms=val, best_id=best["id"],
        best_train_fitness=best["fitness"], best_val_fitness=best_v["val_fitness"] if best_v else None,
        candidates=n_cand, llm_calls=llm.calls, llm_retries=llm.retries, llm_minutes=round(llm.seconds / 60, 1),
        llm_tokens=llm.tokens_out, model_info=minfo, env=env_info(),
        minutes=round((time.time() - t_start) / 60, 1)), indent=1))
    print("Done. best.py =", f"#{best['id']}", "->", out / "best.py", flush=True)
    ev.close()


if __name__ == "__main__":
    main()
