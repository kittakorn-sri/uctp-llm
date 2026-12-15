"""Other LLM-based heuristic-design methods (LLM4AD platform, version 1.20.0) on our problem, for comparison
with scripts/evolve.py.

    python scripts/llm4ad_run.py --method reevo     --tag reevo_s0
    python scripts/llm4ad_run.py --method hillclimb --tag hillclimb_s0      # (1+1)-EPS
    python scripts/llm4ad_run.py --method mcts_ahd  --tag mcts_s0
    python scripts/llm4ad_run.py --method reevo --tag smoke --backend dummy --samples 4 --time 2

Same conditions as the 'move' runs of scripts/evolve.py, so the methods differ only in how they search:
  * the same LLM (config.LLM_MAIN through Ollama, temperature 0.8, 16k context, a new sampling seed per call),
    the same task text (heuristic_api.api_doc for select_move) and the plain SA select_move as template;
  * the same fitness: mean objective ratio to plain SA on TRAIN_TERMS x 2 seeds at BUDGET_SECONDS of CPU
    time per run (runner.Evaluator). LLM4AD maximises, so the score is -fitness; a failing program scores None;
  * about the same number of programs: --samples (default 100, about what one evolve.py run asks for);
  * the same selection afterwards: the 4 best on training are run on VAL_TERMS x 8 seeds, the best there is
    written to best.py.
Differences that remain: LLM4AD evaluates every program once on a fixed seed set (evolve.py re-runs
survivors on new seeds), and ReEvo / MCTS-AHD also spend LLM calls on reflections or tree expansion; the
number of LLM calls is recorded in run.json.

Output in results/llm4ad/<tag>/: candidates.jsonl (every program), validation.json, best.py, run.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from heuristic_api import BASELINE_CODE, api_doc  # noqa: E402
from llm_client import model_info  # noqa: E402
from runner import Evaluator, env_info, parse_terms  # noqa: E402

from llm4ad.base import LLM, Evaluation  # noqa: E402


class CountingLLM(LLM):
    """Wraps an LLM4AD LLM to count calls and time, and to give every call the same Ollama settings as
    evolve.py's client: a new sampling seed per call (LLM4AD's client sends one fixed seed, so identical
    prompts got identical replies) and a 16k-token context (its client leaves Ollama's smaller default,
    which cuts our prompts)."""

    def __init__(self, inner, seed=0, num_ctx=16384):
        super().__init__()
        import random
        self.inner, self.calls, self.seconds, self.failures, self.retries = inner, 0, 0.0, 0, 0
        self.rng, self.num_ctx = random.Random(seed), num_ctx

    RETRIES = 4                                      # as llm_client.LLM: waits 30, 60, 120 s between tries

    def draw_sample(self, prompt, *args, **kwargs):
        t = time.time()
        self.calls += 1
        try:
            for attempt in range(self.RETRIES):
                if hasattr(self.inner, "_options"):
                    self.inner._options.update(seed=self.rng.randrange(1 << 30), num_ctx=self.num_ctx)
                try:
                    out = self.inner.draw_sample(prompt, *args, **kwargs)
                    self.failures = 0
                    return out
                except Exception as e:                # noqa: BLE001  (HTTP 500, timeout, dropped connection)
                    if attempt < self.RETRIES - 1:
                        self.retries += 1
                        print(f"LLM call failed ({type(e).__name__}: {str(e)[:120]}); retry in "
                              f"{30 * 2 ** attempt} s", flush=True)
                        time.sleep(30 * 2 ** attempt)
                        continue
                    self.failures += 1               # every try failed: count, stop after 5 such calls in a row
                    if self.failures >= 5:
                        raise RuntimeError(f"LLM failed 5 times in a row: {e}")
                    return ""
        finally:
            self.seconds += time.time() - t


class DummyLLM(LLM):
    """No model: returns the baseline with random move probabilities (for testing the pipeline)."""

    def __init__(self, seed=0):
        super().__init__()
        import random
        self.rng = random.Random(seed)

    def draw_sample(self, prompt, *args, **kwargs):
        a = round(self.rng.uniform(0.3, 0.7), 2)
        b = round(self.rng.uniform(0.1, 0.3), 2)
        code = BASELINE_CODE.replace("P_MOVE = 0.5", f"P_MOVE = {a}").replace("P_ROOM = 0.2", f"P_ROOM = {b}")
        return f"{{Baseline with move probabilities {a} / {b}.}}\n```python\n{code}```"


class UCTPEvaluation(Evaluation):
    """Scores a select_move program with our Evaluator; every call is logged to candidates.jsonl."""

    def __init__(self, ev: Evaluator, log_path: Path, task_text: str):
        super().__init__(template_program=BASELINE_CODE, task_description=task_text,
                         timeout_seconds=None, exec_code=False, safe_evaluate=False)
        self.ev, self.log_path, self.n = ev, log_path, 0

    def evaluate_program(self, program_str, callable_func, **kwargs):
        self.n += 1
        t = time.time()
        code = re.sub(r"^(import|from) .*\n", "", program_str, flags=re.M).strip() + "\n"
        try:
            fit, cost, res, err = self.ev.collect(self.ev.submit(code))
        except Exception as e:                                       # never let one program stop the search
            fit, cost, res, err = None, None, {}, f"{type(e).__name__}: {e}"
        rec = dict(id=self.n, fitness=fit, cost=cost, error=err, seconds=round(time.time() - t, 1), code=code)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"#{self.n} fit={fit} cost={cost} err={(err or '')[:90]} ({rec['seconds']} s)", flush=True)
        return None if fit is None else -fit


def make_method(name, llm, evaluation, samples):
    common = dict(llm=llm, evaluation=evaluation, profiler=None, max_sample_nums=samples,
                  num_samplers=1, num_evaluators=1)
    if name == "reevo":
        from llm4ad.method.reevo import ReEvo
        return ReEvo(**common)
    if name == "hillclimb":
        from llm4ad.method.hillclimb import HillClimb
        return HillClimb(**common)
    if name == "randsample":
        from llm4ad.method.randsample import RandSample
        return RandSample(**common)
    if name == "mcts_ahd":
        from llm4ad.method.mcts_ahd import MCTS_AHD
        return MCTS_AHD(**common)
    if name == "funsearch":
        from llm4ad.method.funsearch import FunSearch
        return FunSearch(**common)
    raise SystemExit(f"unknown method {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["reevo", "hillclimb", "randsample", "mcts_ahd", "funsearch"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "dummy"])
    ap.add_argument("--model", default=C.LLM_MAIN)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--think", action="store_true", help="let a thinking model think (off, as in evolve.py)")
    ap.add_argument("--samples", type=int, default=100, help="programs the method may generate")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--val-seeds", type=int, default=8)
    ap.add_argument("--val-top", type=int, default=4)
    ap.add_argument("--time", type=float, default=C.BUDGET_SECONDS, help="CPU seconds per run")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", nargs="*", default=C.TRAIN_TERMS, help=argparse.SUPPRESS)   # tests only
    ap.add_argument("--val", nargs="*", default=C.VAL_TERMS, help=argparse.SUPPRESS)
    a = ap.parse_args()
    sp = C.split()
    for t in sp["test"] + sp["old_test"]:
        assert t not in parse_terms(a.train) + parse_terms(a.val), f"test term {t} must not be used during design"

    out = C.RESULTS_DIR / "llm4ad" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    log = out / "candidates.jsonl"
    log.unlink(missing_ok=True)
    t0 = time.time()

    ev = Evaluator(a.time, a.jobs, BASELINE_CODE)
    train = parse_terms(a.train)
    ev.set_runs(train, [a.seed * 100000 + i for i in range(a.n_seeds)])     # = evolve.py's generation-0 seeds
    print(f"baseline done on {len(train)} terms x {a.n_seeds} seeds ({time.time() - t0:.0f} s)", flush=True)

    if a.backend == "dummy":
        inner = DummyLLM(a.seed)
    else:
        from llm4ad.tools.llm.ollama_http import OllamaHTTP
        inner = OllamaHTTP(a.model, temperature=a.temperature, seed=a.seed, timeout=900)
        send = inner._json                       # LLM4AD's client sends no "think" field, so a model with a
                                                 # thinking mode (qwen3.8) would think by default; send the
        def _json(path, payload=None):           # same setting as scripts/evolve.py (llm_client.LLM.think)
            if payload is not None and path == "/api/chat":
                payload = dict(payload, think=a.think)
            return send(path, payload)
        inner._json = _json
    llm = CountingLLM(inner, seed=a.seed)
    minfo = model_info(a.model) if a.backend == "ollama" else dict(model=a.model, backend=a.backend)
    task = api_doc(("move",)) + (
        f"\nScore = minus the mean over {len(train) * a.n_seeds} runs of (objective with your select_move) / (objective with the "
        "template select_move); higher is better, -1.0 = as good as the template.")
    evaluation = UCTPEvaluation(ev, log, task)
    method = make_method(a.method, llm, evaluation, a.samples)
    try:
        method.run()
    except Exception as e:                                           # e.g. LLM down: keep what was found
        print(f"search stopped: {type(e).__name__}: {e}", flush=True)
    search_min = (time.time() - t0) / 60

    # validation of the best programs on training (same procedure as evolve.py)
    cands = [json.loads(l) for l in open(log, encoding="utf-8")] if log.exists() else []
    ok = sorted([c for c in cands if c["fitness"] is not None], key=lambda c: c["fitness"])[:a.val_top]
    val_terms = parse_terms(a.val)
    ev.set_runs(val_terms, [900 + i for i in range(a.val_seeds)])            # = evolve.py's validation seeds
    vals = []
    for c in ok:
        fit, cost, res, err = ev.collect(ev.submit(c["code"]))
        vals.append(dict(id=c["id"], train=c["fitness"], val=fit, cost=cost, error=err))
        print(f"validation #{c['id']}: train {c['fitness']} -> val {fit} (cost {cost}) err={err}", flush=True)
    json.dump(vals, open(out / "validation.json", "w"), indent=1)
    good = [v for v in vals if v["val"] is not None]
    if good:
        b = min(good, key=lambda v: v["val"])
        code = next(c["code"] for c in cands if c["id"] == b["id"])
        (out / "best.py").write_text(
            f"# {a.method} (LLM4AD), train fitness {b['train']}, validation fitness {b['val']} (program #{b['id']})\n"
            "# components: move\n" + code, encoding="utf-8")
        print(f"best.py = #{b['id']} (validation {b['val']})" +
              ("" if b["val"] < 1 else "  [does not beat the baseline on validation]"), flush=True)
    else:
        print("no valid program: no best.py", flush=True)
    json.dump(dict(vars(a), programs=len(cands), valid=sum(c["fitness"] is not None for c in cands),
                   distinct=len({c["code"] for c in cands}),
                   llm_calls=llm.calls, llm_retries=llm.retries, llm_minutes=round(llm.seconds / 60, 1),
                   search_minutes=round(search_min, 1), model_info=minfo, env=env_info(),
                   best_id=b["id"] if good else None, best_val_fitness=b["val"] if good else None,
                   total_minutes=round((time.time() - t0) / 60, 1)), open(out / "run.json", "w"), indent=1)
    print(f"Done. {len(cands)} programs, {llm.calls} LLM calls, {(time.time() - t0) / 60:.0f} min -> {out}", flush=True)
    ev.close()                                   # LLM4AD may leave threads and workers behind: end the pool's
    os._exit(0)                                  # workers, then this process


if __name__ == "__main__":
    main()
