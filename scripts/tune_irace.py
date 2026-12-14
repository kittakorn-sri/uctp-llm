"""Human-standard control for the LLM 'ops' runs: irace tunes a fixed mix of the same five operators.

    python scripts/tune_irace.py --check                 # is irace installed? (no runs)
    python scripts/tune_irace.py --seed 0 --parallel 24

Same footing as the LLM run it is compared with (results/evolve/ops_s<seed> by default):
  search space  weights of op_kempe, op_cheaper, op_relocate, op_room, op_swap and op_cheaper's samples
                (uctp/opmix.py), the kind of mix the LLM wrote; starts from Kempe SA, as the LLM did;
  training      the same 8 terms (irace/instances.txt), 20 CPU s per run, as the LLM fitness runs;
  budget        as many training runs as the LLM run made (16 per evaluated candidate and per baseline
                evaluation), read from its candidates.jsonl, unless --budget is given;
  selection     irace's final elites (at most 4), each run on VAL_TERMS x 8 seeds (seeds 900..) like the
                LLM's top 4, lowest validation fitness wins.
Writes results/irace/irace_s<seed>/: irace.log, elites.json, validation.json, best.py, run.json.

irace (R package) must be installed, e.g.  conda create -y -p ~/work/envs/irace -c conda-forge r-base r-irace
and found through --r-prefix (default ~/work/envs/irace) or an Rscript already on PATH.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "uctp"))
import config as C  # noqa: E402
from opmix import NAMES, make_code  # noqa: E402
from runner import env_info, parse_terms  # noqa: E402

IRACE_DIR = ROOT / "irace"


def find_irace(r_prefix: Path) -> tuple[str | None, dict]:
    env = dict(os.environ)
    if (r_prefix / "bin" / "Rscript").exists():
        env["PATH"] = f"{r_prefix / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    rs = shutil.which("Rscript", path=env["PATH"])
    if not rs:
        return None, env
    out = subprocess.run([rs, "-e", 'cat(system.file(package="irace", "bin/irace"))'],
                         capture_output=True, text=True, env=env)
    path = out.stdout.strip()
    return (path if path and Path(path).exists() else None), env


def llm_budget(tag: str) -> tuple[int, dict]:
    """Training runs made by the LLM evolution run `tag`: 16 per evaluated candidate, plus the baseline once
    per generation."""
    d = C.RESULTS_DIR / "evolve" / tag
    cands = [json.loads(line) for line in open(d / "candidates.jsonl", encoding="utf-8")]
    evaluated = len({c["id"] for c in cands if c.get("fitness") is not None})
    gens = len(list(d.glob("population_g*.json")))
    runs = 16 * (evaluated + gens)
    return runs, dict(llm_run=tag, evaluated_candidates=evaluated, generations=gens, training_runs=runs)


def parse_elites(log: str) -> list[dict]:
    """The 'Best configurations as commandlines' block that irace prints at the end (best first)."""
    i = log.rfind("as commandlines")
    if i < 0:
        return []
    out = []
    for line in log[i:].splitlines()[1:]:
        m = re.match(r"\s*(\d+)\s+(--.*)$", line)
        if not m:
            if out:
                break
            continue
        p = dict(re.findall(r"--(\w+)\s+(\S+)", m.group(2)))
        if all(n in p for n in (*NAMES, "k")):
            out.append(dict(id=int(m.group(1)), **{n: float(p[n]) for n in NAMES}, k=int(float(p["k"]))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="only check that irace can be found")
    ap.add_argument("--budget", type=int, help="training runs for irace (default: as the LLM run)")
    ap.add_argument("--llm-run", help="evolve.py run whose budget irace gets (default ops_s<seed>)")
    ap.add_argument("--time", type=float, default=C.BUDGET_SECONDS)
    ap.add_argument("--parallel", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--val", nargs="*", default=C.VAL_TERMS, help=argparse.SUPPRESS)
    ap.add_argument("--val-seeds", type=int, default=8)
    ap.add_argument("--val-top", type=int, default=4)
    ap.add_argument("--r-prefix", default=str(Path.home() / "work" / "envs" / "irace"))
    args = ap.parse_args()
    args.llm_run = args.llm_run or f"ops_s{args.seed}"
    sp = C.split()
    train = [line.strip() for line in open(IRACE_DIR / "instances.txt") if line.strip()]
    if train != sp["train"]:
        raise SystemExit(f"irace/instances.txt {train} differs from config.TRAIN_TERMS {sp['train']}")

    irace, env = find_irace(Path(args.r_prefix))
    if not irace:
        raise SystemExit("irace not found. Install it, e.g.\n"
                         f"  conda create -y -p {args.r_prefix} -c conda-forge r-base r-irace\n"
                         "or put an Rscript with the irace package on PATH.")
    if args.check:
        v = subprocess.run([shutil.which("Rscript", path=env["PATH"]), "-e",
                            'cat(as.character(packageVersion("irace")))'], capture_output=True, text=True, env=env)
        print("irace", v.stdout.strip(), "at", irace)
        return

    from runner import Evaluator  # heavy imports only for a real run
    out = C.RESULTS_DIR / "irace" / f"irace_s{args.seed}"
    exec_dir = out / "exec"
    exec_dir.mkdir(parents=True, exist_ok=True)
    if args.budget:
        budget, binfo = args.budget, dict(given=args.budget)
    else:
        budget, binfo = llm_budget(args.llm_run)
    print(f"irace seed {args.seed}: budget {budget} training runs ({binfo}), {args.parallel} in parallel", flush=True)

    scen = out / "scenario.txt"
    scen.write_text("\n".join([
        f'parameterFile = "{IRACE_DIR / "parameters.txt"}"',
        f'trainInstancesFile = "{IRACE_DIR / "instances.txt"}"',
        f'configurationsFile = "{IRACE_DIR / "kempe_sa.txt"}"',
        f'targetRunner = "{IRACE_DIR / "target_runner.sh"}"',
        f'execDir = "{exec_dir}"',
        f'logFile = "{exec_dir / "irace.Rdata"}"',
        f"maxExperiments = {budget}",
        f"parallel = {args.parallel}",
        f"seed = {args.seed + 1}",
        "deterministic = 0",
    ]) + "\n")
    env["UCTP_PY"] = sys.executable
    env["UCTP_IRACE_TIME"] = str(args.time)
    t0 = time.time()
    with open(out / "irace.log", "w", encoding="utf-8") as logf:
        proc = subprocess.run([irace, "--scenario", str(scen)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, env=env, cwd=exec_dir)
        logf.write(proc.stdout)
    elites = parse_elites(proc.stdout)
    if proc.returncode != 0 or not elites:
        print(proc.stdout[-3000:])
        raise SystemExit(f"irace failed (exit {proc.returncode}); see {out / 'irace.log'}")
    minutes_irace = round((time.time() - t0) / 60, 1)
    (out / "elites.json").write_text(json.dumps(elites, indent=1))
    print("irace elites:", elites, flush=True)

    ref = (ROOT / "heuristics" / "baselines" / "kempe_ops.py").read_text(encoding="utf-8")
    val = parse_terms(args.val)
    ev = Evaluator(args.time, args.parallel, ref)
    ev.set_runs(val, [900 + i for i in range(args.val_seeds)])
    vres = []
    for e in elites[:args.val_top]:
        code = make_code(*(e[n] for n in NAMES), e["k"], note=f"\n# irace seed {args.seed}, configuration {e['id']}")
        fit, sp, _, err = ev.collect(ev.submit(code))
        vres.append(dict(e, val_fitness=fit, error=err, code=code))
        print(f"validation irace #{e['id']}: val {fit} err={err}", flush=True)
    ev.close()
    ok = [v for v in vres if v["val_fitness"] is not None]
    best = min(ok, key=lambda v: v["val_fitness"])
    (out / "validation.json").write_text(json.dumps(dict(terms=val, seeds=ev.seeds, results=vres), indent=1))
    (out / "best.py").write_text(f"# validation fitness {best['val_fitness']} (irace seed {args.seed}, "
                                 f"configuration {best['id']})\n" + best["code"], encoding="utf-8")
    (out / "run.json").write_text(json.dumps(dict(vars(args), budget=budget, budget_info=binfo, irace=irace,
                                                  best_id=best["id"], best_val_fitness=best["val_fitness"],
                                                  minutes_irace=minutes_irace, env=env_info(),
                                                  minutes=round((time.time() - t0) / 60, 1)), indent=1))
    print("Done. best.py = irace configuration", best["id"], "->", out / "best.py", flush=True)


if __name__ == "__main__":
    main()
