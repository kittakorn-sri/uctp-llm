"""Baseline: simulated annealing on the fast evaluator (uctp/evaluator.py), hand-designed moves.

This is the hand-written reference that Phase 4 compares against: the LLM-designed heuristics replace the
move selection / acceptance parts of this loop, under the same evaluator and time budget.

Moves (probabilities in MOVE_P):
    move   one free event to a random option (new day, start and room)
    room   same day and start, another allowed room
    swap   two free events of equal length exchange day and start (each keeps a room it may use there)
Acceptance: Metropolis, temperature cooled geometrically over the budget from T0 (see T0_SCALE) to t_end.
"""
from __future__ import annotations

import math
import random
import time

from evaluator import State

MOVE_P = {"move": 0.5, "room": 0.2, "swap": 0.3}
# Starting temperature = T0_SCALE x mean uphill delta of random baseline moves. Tuned on the training terms
# (2024-1..2025-2, 2 seeds, 500k evaluations; grid 1, 0.3, 0.1, 0.03, 0.01, 0.003): 0.03 was best (mean 319.1
# vs 343.8 with 1.0). The schedule belongs to the framework: every heuristic gets the same temperatures.
T0_SCALE = 0.03


def _pick_move(st: State, rng: random.Random):
    r = rng.random()
    k = rng.choice(st.free)
    if r < MOVE_P["move"]:
        return [(k, rng.randrange(len(st.opts[k])))]
    if r < MOVE_P["move"] + MOVE_P["room"]:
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


def anneal(st: State, time_limit: float, seed: int = 0, t0: float | None = None, t_end: float = 0.05,
           log_every: float = 0, pick=None, max_calls: int | None = None, op_tag: dict | None = None,
           max_evals: int | None = None, clock=None):
    """Improve st in place for time_limit seconds; returns a dict of run statistics.

    pick(st, rng, ctx) -> list of (event index, option index) or None chooses each move; default: the
    hand-designed _pick_move. ctx holds 'progress' (0..1 of the budget), 'T' and 'best'.
    max_calls: budget in calls of pick; max_evals: budget in move evaluations (st.n_evals, including the
    heuristic's own peeks), the fair budget for heuristics that look ahead. Both are deterministic for a
    seed; time_limit then only caps slow heuristics. clock: time function for time_limit (default wall clock;
    time.process_time gives CPU seconds of this process, much less sensitive to other jobs on the machine).
    """
    rng = random.Random(seed)
    ctx = {"progress": 0.0, "T": None, "best": st.penalty}
    # per-operator counts when select_move uses the operator library (operators.make_ops):
    # name -> [moves tried, accepted, improving, total improvement]
    op_stats = None
    if op_tag is not None:
        op_stats = op_tag.setdefault("stats", {})
        ctx["op_stats"] = op_stats
    if pick is None:
        def pick(s, r, c):
            return _pick_move(s, r)
    if t0 is None:                                       # T0 from baseline moves, the same for every heuristic
        ups = []
        for _ in range(300):
            mv = _pick_move(st, rng)
            if not mv:
                continue
            d = st.try_moves(mv)
            st.undo()
            if 0 < d < 1000:
                ups.append(d)
        t0 = T0_SCALE * (sum(ups) / len(ups) if ups else 10.0)
    best_pen, best = st.penalty, list(st.place)
    ev0 = st.n_evals
    clock = clock or time.time
    start = clock()
    it = acc = calls = 0
    it_late = acc_late = 0
    trace = [(0.0, st.penalty)]
    next_log = log_every
    while True:
        el = clock() - start
        used = st.n_evals - ev0
        if el >= time_limit or (max_calls and calls >= max_calls) or (max_evals and used >= max_evals):
            break
        frac = used / max_evals if max_evals else calls / max_calls if max_calls else el / time_limit
        T = t0 * (t_end / t0) ** frac
        ctx.update(progress=frac, T=T, best=best_pen)
        for _ in range(500):
            calls += 1
            mv = pick(st, rng, ctx)
            if op_stats is not None:
                op = op_tag["op"]
                op_tag["op"] = None
            if not mv:
                continue
            if op_stats is not None and op is None:          # own moves: by how many events they change
                n_ev = len({k for k, _ in mv})
                op = "own_1_event" if n_ev == 1 else "own_2_events" if n_ev == 2 else "own_3plus_events"
            it += 1
            d = st.try_moves(mv)
            ok = d <= 0 or rng.random() < math.exp(-d / T)
            if frac >= 0.8:
                it_late += 1
                acc_late += ok
            if ok:
                acc += 1
                if st.penalty < best_pen - 1e-9:
                    best_pen, best = st.penalty, list(st.place)
            else:
                st.undo()
            if op_stats is not None:
                v = op_stats.get(op)
                if v is None:
                    v = op_stats[op] = [0, 0, 0, 0.0]
                v[0] += 1
                if ok:
                    v[1] += 1
                    if d < 0:
                        v[2] += 1
                        v[3] -= d
        if log_every and el >= next_log:
            trace.append((round(el, 1), round(best_pen, 1)))
            next_log += log_every
    # restore the best timetable found
    st.place_all({k: o for k, o in enumerate(best) if st.place[k] != o})
    trace.append((round(clock() - start, 1), round(st.penalty, 1)))
    return dict(iterations=it, calls=calls, evals=st.n_evals - ev0, accepted=acc,
                late_accept=round(acc_late / it_late, 4) if it_late else None, t0=round(t0, 2), seconds=round(clock() - start, 1),
                penalty=round(st.penalty, 1), hard=st.hard, soft=round(st.soft, 1), trace=trace)
