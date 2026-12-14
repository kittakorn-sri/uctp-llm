"""What an LLM-designed heuristic may use, how it is loaded safely, and how it is run.

A heuristic program defines select_move(st, rng, ctx) -> [(event, option), ...] | None, the move proposal of
simulated annealing (default: BASELINE_CODE). Everything else (construction of the initial timetable,
acceptance, cooling) is the same for every heuristic: run_program() builds the timetable greedily (hardest
event first) and runs SA (uctp/sa.py) for a fixed CPU time, construction included.

Two designs (components): 'move' = free code against the read-only state below; 'ops' = the same plus the
move-operator library of uctp/operators.py (op_relocate, op_room, op_swap, op_cheaper, op_kempe).

Loading: the code runs with a small set of builtins and may import only math, random, itertools,
collections, heapq, bisect and functools. This guards against mistakes, it is not a security sandbox;
the code comes from a local model and runs in its own process.
"""
from __future__ import annotations

import builtins

API_DOC = """
You design heuristic components for simulated annealing (SA) on a university course timetabling problem.
Events (teaching blocks) must each get one option = (day, start period, room). The objective (minimise) is
1000 x hard violations + weighted soft costs. Hard: clashes of a room, an instructor or a student group, more
than 11 periods a day, two sessions of one section on the same day. Soft: room preference, seats, time
preference of instructors, lunch period, evening periods, days over 8 periods, runs of 5+ periods, idle gaps
in a group's day, instructors without a free day, a section's lab session (LAB room) before its lecture session
(Lecture room).

{COMPONENTS}

Read-only state you may use (all indices are ints):
  st.free            list of movable event indices k
  st.place[k]        current option index of event k (None while not placed)
  st.opts[k][o]      (day 0-4, start period 1-13, room index) of option o of event k
  st.ocost[k][o]     placement cost of option o for event k (room rank, seats, time preference, ...);
                     st.ocost[k] is a plain list (no numpy methods: use sum(st.ocost[k]), not .sum())
  st.opt_by_time[k]  dict (day, start) -> list of option indices of event k at that time (different rooms)
  st.length[k]       number of periods of event k
  st.ev_i[k]         instructor indices of event k;  st.ev_g[k]  student-group indices of event k
  st.oi[i][d][t]     how many events instructor i has at day d, period t (t = 1..13); st.og[g][d][t] for
                     groups; st.orr[r][d][t] for rooms. A value > 1 means a clash.
  st.hard, st.soft   current hard count and soft cost;  st.penalty = 1000*hard + soft
  st.pairs_of[k]     events that must not be on the same day as k
Helper:
  peek(st, moves)    the change in penalty if `moves` were applied (state unchanged). It costs about as much
                     time as a move SA tries, so look ahead only if it pays for that time.
  event_cost(st, k)  how much penalty event k causes where it is now (placement cost plus its share of
                     clashes, gaps, days over 8 periods, ...): the drop in penalty if it were taken out.
                     EXPENSIVE: each call costs about as much time as a move SA tries.
                     Never call event_cost or peek for many events on every select_move call (a loop over
                     st.free calling event_cost spends ~150 evaluations per move and ruins the search).
                     For a free, cheap signal use st.ocost[k][st.place[k]] (placement cost of event k now).
rng is a random.Random; ctx is a dict with 'progress' (0..1 of the budget), 'T' (temperature) and 'best'
(best penalty so far).
The modules math, random, itertools, collections, heapq, bisect, functools are already available (no import
needed). No other imports, no file, network or I/O. Never modify st: treat it as read-only.
"""

COMPONENT_TEXT = {
    "move": """
* select_move(st, rng, ctx) returns a move: a list of (k, o) pairs, meaning "put event k at
  option o" (one pair = a single move, two pairs = a swap or chain), or None to skip. SA does the acceptance;
  your function only proposes. It is called many thousands of times per second, so it must be fast (avoid
  loops over all events on every call; sample instead). Keep every option reachable: SA needs to explore,
  and a move restricted to "good-looking" options gets stuck in a local optimum. The whole run has a fixed
  CPU time: slower code means fewer moves tried, so speed matters as much as quality; every peek or
  event_cost call inside select_move takes about as long as a move SA tries.""",
}

COMPONENT_FUNCS = {"move": ["select_move"], "ops": []}
COMPONENTS = tuple(COMPONENT_FUNCS)


def api_doc(components=("move",)):
    from operators import OPS_TEXT
    text = dict(COMPONENT_TEXT, ops=OPS_TEXT)
    funcs = ", ".join(f for c in components for f in COMPONENT_FUNCS[c])
    comp = f"Write the Python function {funcs} (in one code block).\n" + "\n".join(text[c] for c in components)
    return API_DOC.replace("{COMPONENTS}", comp)


BASELINE_CODE = '''def select_move(st, rng, ctx):
    P_MOVE = 0.5
    P_ROOM = 0.2
    k = rng.choice(st.free)
    r = rng.random()
    if r < P_MOVE:
        return [(k, rng.randrange(len(st.opts[k])))]
    if r < P_MOVE + P_ROOM:
        d, p, _ = st.opts[k][st.place[k]]
        same = st.opt_by_time[k][(d, p)]
        return [(k, rng.choice(same))] if len(same) > 1 else None
    k2 = rng.choice(st.free)
    if k2 == k or st.length[k2] != st.length[k]:
        return None
    d1, p1, r1 = st.opts[k][st.place[k]]
    d2, p2, r2 = st.opts[k2][st.place[k2]]
    a = st.opt_by_time[k].get((d2, p2))
    b = st.opt_by_time[k2].get((d1, p1))
    if not a or not b:
        return None
    oa = next((o for o in a if st.opts[k][o][2] == r2), rng.choice(a))
    ob = next((o for o in b if st.opts[k2][o][2] == r1), rng.choice(b))
    return [(k, oa), (k2, ob)]
'''

ALLOWED_MODULES = {"math", "random", "itertools", "collections", "heapq", "bisect", "functools"}
SAFE_BUILTINS = {n: getattr(builtins, n) for n in (
    "abs all any bool dict enumerate filter float frozenset int isinstance len list map max min next "
    "range reversed round set sorted str sum tuple zip ValueError IndexError KeyError Exception "
    "ZeroDivisionError True False None print").split()}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"import of {name} is not allowed")
    return __import__(name, globals, locals, fromlist, level)


def peek(st, moves):
    d = st.try_moves(moves)
    st.undo()
    return d


def event_cost(st, k):
    return st.event_cost(k)


def events_at(st, d, t):
    """Events (indices) that occupy day d, period t now (read-only view)."""
    return tuple(st.at[d][t])


def conflicts(st, k):
    """Events that share an instructor or a student group with event k (they must not overlap it)."""
    return st.nbr[k]


def free_options(st, k, d, p):
    """Options of event k starting at day d, period p whose room is empty for all its periods
    (ignoring k itself)."""
    out = []
    cur = st.place[k]
    for o in st.opt_by_time[k].get((d, p), ()):
        r = st.opts[k][o][2]
        if r < 0:
            continue
        if all(st.orr[r][d][t] - (1 if cur is not None and st.opts[k][cur][2] == r and st.opts[k][cur][0] == d
                                  and st.opts[k][cur][1] <= t < st.opts[k][cur][1] + st.length[k] else 0) == 0
               for t in range(p, p + st.length[k])):
            out.append(o)
    return out


def load_program(code: str, extra: dict | None = None) -> dict:
    """Compile code; returns {"select_move": function}.
    extra: more names for the code's namespace (the move operators of operators.make_ops)."""
    for bad in ("open(", "exec(", "eval(", "__import__", "compile(", "globals(", "subprocess", "os.", "sys.",
                "st.try_moves", "st.undo", "st.place_all", "st.load_placed", "st._", "n_evals", "setattr(",
                "__class__", "__dict__", "vars(", "getattr("):
        if bad in code:
            raise ValueError(f"forbidden: {bad}")
    import bisect, collections, functools, heapq, itertools, math, random   # noqa: E401
    g = {"__builtins__": {**SAFE_BUILTINS, "__import__": _safe_import}, "peek": peek, "event_cost": event_cost,
         "events_at": events_at, "conflicts": conflicts, "free_options": free_options,
         "math": math,
         "random": random, "itertools": itertools, "collections": collections, "heapq": heapq,
         "bisect": bisect, "functools": functools, **(extra or {})}
    exec(compile(code, "<heuristic>", "exec"), g)
    if not callable(g.get("select_move")):
        raise ValueError("the code does not define select_move(st, rng, ctx)")
    return {"select_move": g["select_move"]}


def _where(e, code):
    import traceback
    tb = [x for x in traceback.extract_tb(e.__traceback__) if x.filename == "<heuristic>"]
    lines = (code or "").splitlines()
    n = tb[-1].lineno if tb else 0
    return f" (line {n}: {lines[n - 1].strip()})" if tb and 0 < n <= len(lines) else ""


def guarded(f, max_errors=1000, code=None):
    """Wrap select_move: bad return values or exceptions become None; too many errors abort the run."""
    state = {"err": 0, "bad": 0, "first": None}

    def pick(st, rng, ctx):
        try:
            mv = f(st, rng, ctx)
        except Exception as e:                                 # noqa: BLE001
            state["err"] += 1
            if state["first"] is None:
                state["first"] = f"{type(e).__name__}: {str(e)[:150]}{_where(e, code)}"
            if state["err"] > max_errors:
                raise RuntimeError(f"select_move keeps failing; first error: {state['first']}")
            return None
        if not mv:
            return None
        try:
            seen = set()
            for k, o in mv:
                if k in seen or st.locked[k] or not (0 <= o < len(st.opts[k])):
                    raise ValueError
                seen.add(k)
        except Exception:
            state["bad"] += 1
            if state["bad"] > 50 * max_errors:
                raise RuntimeError(f"select_move keeps returning invalid moves, e.g. {str(mv)[:100]}; a move is "
                                   "a list of (k, o) with k in st.free and 0 <= o < len(st.opts[k])")
            return None
        return mv
    pick.stats = state
    return pick


def run_program(code, st, seed, seconds=20.0, cap=None):
    """Construction + SA of one heuristic on State st (in place) for `seconds` of CPU time in total
    (construction included). Returns run statistics."""
    import random
    import time
    from sa import anneal
    from operators import make_ops
    tag = {"op": None}                                              # which operator made the last move
    prog = load_program(code, extra=make_ops(tag))
    pick = guarded(prog["select_move"], code=code)
    rng = random.Random(seed)
    t0, e0 = time.process_time(), st.n_evals
    st.initial_greedy(rng)
    c_evals, c_sec, c_obj = st.n_evals - e0, time.process_time() - t0, round(st.penalty, 1)
    stats = anneal(st, max(0.1, seconds - c_sec), seed=seed, pick=pick, clock=time.process_time, op_tag=tag)
    stats.update(construct_evals=c_evals, construct_seconds=round(c_sec, 2), construct_objective=c_obj,
                 total_evals=st.n_evals - e0, total_seconds=round(time.process_time() - t0, 2),
                 exc=pick.stats["err"], invalid=pick.stats["bad"], breakdown=st.breakdown(),
                 op_stats=tag.get("stats"), late_accept=stats.get("late_accept"))
    return stats
