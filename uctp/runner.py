"""Shared evaluation code: one run of a heuristic program, its CPU cost, the fitness evaluator used by the
evolution, and small helpers (term/seed lists, lower bounds, permutation test, markdown tables).

Used by scripts/evolve.py, scripts/llm4ad_run.py, scripts/tune_irace.py, scripts/tune_kempe.py,
scripts/revalidate.py, scripts/evaluate.py and scripts/quickstart.py. Every budget is CPU time
(time.process_time of the worker process), construction included.
"""
from __future__ import annotations

import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pandas as pd

import config as C
from heuristic_api import BASELINE_CODE

warnings.filterwarnings("ignore")

_CACHE = {}


def _state(term):
    """Fresh State for a term (instance and options cached per process)."""
    import copy
    import pandas as pd
    from events import build_events
    from evaluator import State
    from instance import load_term
    if term not in _CACHE:
        inst = load_term(term)
        rooms = pd.read_csv(C.ROOMS_FILE, dtype={"room": str})
        _CACHE[term] = State(build_events(inst), dict(zip(rooms.room, rooms.seats)), inst.learned)
    return copy.deepcopy(_CACHE[term])


class _Hang(BaseException):      # not Exception: the guards around LLM code must not swallow it
    pass


def _alarm(seconds):
    """Wall-clock limit for the current worker task: raises _Hang inside any Python loop (for example a
    heuristic that never returns), so one bad candidate cannot block the whole run. Returns a canceller."""
    import signal

    def handler(signum, frame):
        raise _Hang(f"no result after {seconds} s (endless loop?)")
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(int(seconds))

    def cancel():
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return cancel


RUN_WALL_LIMIT = 900        # s of wall clock per run at least; normal 20-s runs take 30-90 s on a loaded machine


def run_sa(code, term, seed, seconds=20.0):
    """One run (construction + SA) of a heuristic for `seconds` of CPU time. Never raises: a failure is
    returned as objective None with the error text."""
    warnings.filterwarnings("ignore")
    from heuristic_api import run_program
    cancel = _alarm(max(RUN_WALL_LIMIT, int(3 * seconds) + 300))
    try:
        st = _state(term)
        stats = run_program(code, st, seed, seconds=seconds)
        h, s = st.full_recompute()                     # the heuristic must not have changed the state
        fresh = _state(term)                           # rebuild the final timetable from scratch and re-score it
        for k, o in enumerate(st.place):
            fresh.try_moves([(k, o)])
        if h != st.hard or abs(s - st.soft) > 0.5 or abs(fresh.penalty - st.penalty) > 0.5:
            return dict(objective=None, error="the heuristic modified st (it must be read-only)")
        return dict(objective=stats["penalty"], hard=stats["hard"], evals=stats["total_evals"],
                    construct_evals=stats["construct_evals"], construct_objective=stats["construct_objective"],
                    calls=stats["calls"], seconds=stats["total_seconds"], exc=stats["exc"],
                    invalid=stats["invalid"], breakdown=stats.get("breakdown"), op_stats=stats.get("op_stats"),
                    late_accept=stats.get("late_accept"), error=None)
    except _Hang as e:
        return dict(objective=None, error=f"Timeout: {e}")
    except Exception as e:                                     # noqa: BLE001
        return dict(objective=None, error=f"{type(e).__name__}: {str(e)[:400]}")
    finally:
        cancel()


def limit_memory():
    """Process-pool initializer: cap each worker's data memory (config.WORKER_MEM_GB; heap and private mappings,
    not the shared libraries), so heuristic code that grows without bound raises MemoryError inside its run
    instead of being killed by the system."""
    try:
        import resource
        if C.WORKER_MEM_GB <= 0:
            return
        cap = int(C.WORKER_MEM_GB * 1024 ** 3)
        resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))
    except (ImportError, ValueError, OSError):
        pass


class Evaluator:
    """Runs candidates on terms x seeds in a process pool; fitness = mean objective ratio to the reference
    heuristic on the same runs (lower is better, 1.0 = as good as the reference)."""

    def __init__(self, seconds, jobs, ref_code=BASELINE_CODE):
        self.seconds, self.ref_code, self.jobs = seconds, ref_code, jobs
        self.ex = ProcessPoolExecutor(max_workers=jobs, initializer=limit_memory)
        self.terms, self.seeds, self.base = [], [], {}

    def set_runs(self, terms, seeds):
        """Choose terms and seeds and run the reference on them (the denominator of every fitness)."""
        self.terms, self.seeds = list(terms), list(seeds)
        res = {k: f.result() for k, f in self.submit(self.ref_code).items()}
        bad = {k: r["error"] for k, r in res.items() if r["error"]}
        if bad:
            raise RuntimeError(f"reference heuristic failed: {bad}")
        self.base = res
        self.base_breakdown = self.mean_breakdown(res)
        return res

    def submit(self, code):
        return {(t, s): self.ex.submit(run_sa, code, t, s, self.seconds) for t in self.terms for s in self.seeds}

    def fitness(self, code):
        return self.collect(self.submit(code))

    def ratio_sum(self, res):
        """(sum of objective ratios, number of runs) of a candidate's runs."""
        return sum(res[k]["objective"] / self.base[k]["objective"] for k in res), len(res)

    @staticmethod
    def evals_per_call(res):
        """Mean SA evaluations per select_move call (peeks and event_cost included); baseline ~0.9."""
        v = [(r["evals"] - r["construct_evals"]) / r["calls"] for r in res.values()
             if r.get("calls") and r.get("evals") is not None and r.get("construct_evals") is not None]
        return round(sum(v) / len(v), 2) if v else None

    @staticmethod
    def mean_breakdown(res):
        bs = [r.get("breakdown") for r in res.values() if r.get("breakdown")]
        if not bs:
            return None
        return {c: round(sum(b[c] for b in bs) / len(bs), 1) for c in bs[0]}

    def speed(self, res):
        """Evaluations per CPU second of the reference / of the candidate (1.0 = as fast; shown to the LLM)."""
        try:
            return round(sum((self.base[k]["evals"] / max(self.base[k]["seconds"], 1e-6)) /
                             (res[k]["evals"] / max(res[k]["seconds"], 1e-6)) for k in res) / len(res), 3)
        except (KeyError, TypeError, ZeroDivisionError):
            return None

    def collect(self, handle):
        """-> (fitness, cost, runs, error). Any failed run fails the candidate."""
        try:
            res = {k: f.result() for k, f in handle.items()}
        except BrokenProcessPool:                     # a worker died (e.g. killed for memory): fail this candidate,
            self.ex.shutdown(wait=False, cancel_futures=True)       # start a fresh pool and go on
            self.ex = ProcessPoolExecutor(max_workers=self.jobs, initializer=limit_memory)
            return None, None, {}, "a worker process died while running this heuristic (out of memory or crash)"
        errs = [r["error"] for r in res.values() if r["error"]]
        if errs:
            return None, None, res, errs[0]
        sr, n = self.ratio_sum(res)
        return round(sr / n, 4), self.speed(res), res, None

    def close(self):
        """End the pool and its worker processes (also when a library left threads behind)."""
        procs = list(getattr(self.ex, "_processes", {}).values())
        self.ex.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            try:
                p.kill()
            except Exception:                         # noqa: BLE001
                pass


parse_terms = C.parse_terms                     # kept here for the scripts that import it from runner


def perm_test(diffs, n=20000, seed=0):
    """Two-sided paired permutation test on the mean difference (random sign flips)."""
    rng = random.Random(seed)
    obs = abs(sum(diffs))
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def lower_bounds():
    """Best CP-SAT lower bound per term (results/cpsat/summary*.csv), same objective as every solver."""
    out = {}
    for f in sorted((C.RESULTS_DIR / "cpsat").glob("summary*.csv")):
        d = pd.read_csv(f)
        if "cpsat_bound" in d:
            for r in d.itertuples():
                if pd.notna(r.cpsat_bound):
                    out[r.term] = max(out.get(r.term, 0), float(r.cpsat_bound))
    return out


def parse_seeds(spec):
    out = []
    for part in spec:
        if "-" in part:
            a, b = map(int, part.split("-"))
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return out


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional 'tabulate' package."""
    if df is None or len(df) == 0:
        return "none"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def env_info():
    """Versions and machine facts written into every run.json, so a result can be traced to its software."""
    import os
    import platform
    import subprocess
    import sys
    from datetime import datetime
    from importlib import metadata
    pk = {}
    for p in ("numpy", "pandas", "ortools", "llm4ad"):
        try:
            pk[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    try:
        commit = subprocess.run(["git", "-C", str(C.ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "-C", str(C.ROOT), "status", "--porcelain", "uctp", "scripts"],
                                    capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:                                          # noqa: BLE001
        commit, dirty = None, None
    return dict(date=datetime.now().isoformat(timespec="seconds"), host=platform.node(),
                python=sys.version.split()[0], packages=pk, cpu_count=os.cpu_count(), git_commit=commit,
                git_dirty=dirty, data_dir=str(C.PROCESSED_DIR))
