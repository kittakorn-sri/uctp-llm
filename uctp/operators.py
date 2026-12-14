"""Move operators an LLM-designed select_move can call (the 'ops' design): the moves of the hand-designed
baseline plus two stronger ones (cost-guided relocation and Kempe chains).

Each operator returns a move (a list of (event index, option index) pairs) or None, exactly what select_move
returns, so a heuristic can be as simple as `return op_kempe(st, rng)`. Each call also records which operator
produced the move; SA then counts, per operator, the moves tried, accepted and improving and the total
improvement. Those counts are in ctx['op_stats'] during the run (for adaptive choices) and are reported back
to the LLM after evaluation.
"""
from __future__ import annotations

from kempe import make_code

_K = {}
exec(make_code(0.3), _K)                       # gives _K["_kempe"], the Kempe chain of the baseline


def make_ops(tag: dict):
    """Operators bound to one run; tag['op'] is set to the name of the operator that made the last move."""

    def op_relocate(st, rng, k=None):
        """Event k (random if None) to a random option: any day, start and allowed room."""
        tag["op"] = "relocate"
        k = rng.choice(st.free) if k is None else k
        return [(k, rng.randrange(len(st.opts[k])))]

    def op_room(st, rng, k=None):
        """Event k to another room at the same day and start."""
        tag["op"] = "room"
        k = rng.choice(st.free) if k is None else k
        d, p, _ = st.opts[k][st.place[k]]
        same = st.opt_by_time[k][(d, p)]
        return [(k, rng.choice(same))] if len(same) > 1 else None

    def op_swap(st, rng, k=None, k2=None):
        """Swap the times of two events of the same length, each keeping its room when it can."""
        tag["op"] = "swap"
        k = rng.choice(st.free) if k is None else k
        k2 = rng.choice(st.free) if k2 is None else k2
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

    def op_cheaper(st, rng, k=None, samples=10):
        """Event k to the option with the lowest placement cost (st.ocost) among `samples` random options,
        if it is cheaper than its current one; None otherwise."""
        tag["op"] = "cheaper"
        k = rng.choice(st.free) if k is None else k
        cost = st.ocost[k]
        best, bc = None, cost[st.place[k]]
        n = len(st.opts[k])
        for _ in range(samples):
            o = rng.randrange(n)
            if cost[o] < bc:
                best, bc = o, cost[o]
        return [(k, best)] if best is not None else None

    def op_kempe(st, rng):
        """Kempe chain: exchange two start times A and B among a chain of same-length events that share an
        instructor or a student group (at most 12 events), each keeping its room when it can."""
        tag["op"] = "kempe"
        return _K["_kempe"](st, rng)

    # ---- second library ('ops2'): five more, from the per-operator statistics of the 'ops' runs and the
    # timetabling literature ----
    def _span_free(st, r, d, p, L, own=None):
        """Room r is empty at day d, periods p..p+L-1 (own: an event whose current use of r does not count)."""
        if r < 0:
            return True
        busy = 0
        if own is not None and st.place[own] is not None:
            do, po, ro = st.opts[own][st.place[own]]
            if ro == r and do == d:
                busy = set(range(po, po + st.length[own]))
        return all(st.orr[r][d][t] - (1 if busy and t in busy else 0) == 0 for t in range(p, p + L))

    def _room_clash(st, k):
        d, p, r = st.opts[k][st.place[k]]
        return r >= 0 and any(st.orr[r][d][t] > 1 for t in range(p, p + st.length[k]))

    def pick_costly(st, rng, samples=5):
        """The most costly of `samples` random events, by a cheap estimate: its placement cost plus 1000 per
        period where it clashes (instructor, group or room used twice). Not a move: pass it as k=."""
        best, bc = None, -1.0
        for _ in range(samples):
            k = rng.choice(st.free)
            d, p, r = st.opts[k][st.place[k]]
            c = st.ocost[k][st.place[k]]
            for t in range(p, p + st.length[k]):
                c += 1000 * (any(st.oi[i][d][t] > 1 for i in st.ev_i[k]) or
                             any(st.og[g][d][t] > 1 for g in st.ev_g[k]) or (r >= 0 and st.orr[r][d][t] > 1))
            if c > bc:
                best, bc = k, c
        return best

    def op_room_cheaper(st, rng, k=None):
        """Event k to the empty room with the lowest placement cost at the same day and start: if its room is
        double-booked, any empty room; otherwise only a cheaper one. None if there is none."""
        tag["op"] = "room_cheaper"
        k = rng.choice(st.free) if k is None else k
        d, p, _ = st.opts[k][st.place[k]]
        cost, cur, L = st.ocost[k], st.place[k], st.length[k]
        bc = float("inf") if _room_clash(st, k) else cost[cur]
        best = None
        for o in st.opt_by_time[k][(d, p)]:
            if o != cur and cost[o] < bc and _span_free(st, st.opts[k][o][2], d, p, L):
                best, bc = o, cost[o]
        return [(k, best)] if best is not None else None

    def op_room_swap(st, rng, k=None):
        """Two events that overlap in time exchange rooms, each keeping its day and start."""
        tag["op"] = "room_swap"
        k = rng.choice(st.free) if k is None else k
        d, p, r1 = st.opts[k][st.place[k]]
        if r1 < 0:
            return None
        others = [e for t in range(p, p + st.length[k]) for e in st.at[d][t]]
        rng.shuffle(others)
        for k2 in others:
            if k2 == k or st.locked[k2]:
                continue
            d2, p2, r2 = st.opts[k2][st.place[k2]]
            if r2 < 0 or r2 == r1:
                continue
            oa = next((o for o in st.opt_by_time[k][(d, p)] if st.opts[k][o][2] == r2), None)
            ob = next((o for o in st.opt_by_time[k2][(d2, p2)] if st.opts[k2][o][2] == r1), None)
            if oa is not None and ob is not None:
                return [(k, oa), (k2, ob)]
        return None

    def op_shift(st, rng, k=None, max_shift=2):
        """Event k 1..max_shift periods earlier or later on the same day, keeping its room when it can (else
        the cheapest room there)."""
        tag["op"] = "shift"
        k = rng.choice(st.free) if k is None else k
        d, p, r = st.opts[k][st.place[k]]
        s = rng.randint(1, max_shift) * rng.choice((-1, 1))
        cand = st.opt_by_time[k].get((d, p + s))
        if not cand:
            return None
        o = next((o for o in cand if st.opts[k][o][2] == r), None)
        if o is None:
            o = min(cand, key=lambda o: st.ocost[k][o])
        return [(k, o)]

    def op_double_kempe(st, rng):
        """Two Kempe chains on independent pairs of start times, applied together (None if they share an
        event). A larger structural move than one chain (double Kempe chains, Lü & Hao 2010)."""
        tag["op"] = "double_kempe"
        a = _K["_kempe"](st, rng)
        if not a:
            return None
        b = _K["_kempe"](st, rng)
        if not b or {k for k, _ in a} & {k for k, _ in b}:
            return None
        return a + b

    return {"op_relocate": op_relocate, "op_room": op_room, "op_swap": op_swap, "op_cheaper": op_cheaper,
            "op_kempe": op_kempe, "op_room_cheaper": op_room_cheaper, "op_room_swap": op_room_swap,
            "op_shift": op_shift, "op_double_kempe": op_double_kempe, "pick_costly": pick_costly}


OPS_TEXT = """
* Move operators you may call inside select_move (each returns a move or None, like select_move):
  op_relocate(st, rng, k=None)  event k (random if None) to a random option;
  op_room(st, rng, k=None)      event k to another room, same day and start;
  op_swap(st, rng, k=None, k2=None)  swap the times of two same-length events;
  op_cheaper(st, rng, k=None, samples=10)  event k to the cheapest of `samples` random options by placement
      cost st.ocost (None if none is cheaper than its current option);
  op_kempe(st, rng)             a Kempe-chain move: exchange two start times among a chain of same-length
      events that share instructors or groups (a strong structural move for timetabling).
  You may also build moves yourself. During the run ctx['op_stats'] maps each operator name ('relocate',
  'room', 'swap', 'cheaper', 'kempe', or 'custom' for your own moves) to [moves tried, accepted, improving,
  total improvement], so select_move can adapt which operators it uses as the search goes on. After the
  evaluation you are shown the same counts for each heuristic.
"""


def op_summary(res: dict):
    """Per operator over all runs of a candidate: share of moves, acceptance rate, share of total improvement."""
    tot = {}
    for r in res.values():
        for op, v in (r.get("op_stats") or {}).items():
            t = tot.setdefault(op, [0, 0, 0, 0.0])
            for i in range(4):
                t[i] += v[i]
    n = sum(v[0] for v in tot.values())
    g = sum(v[3] for v in tot.values())
    if not n:
        return None
    return {op: dict(share=round(v[0] / n, 3), accept=round(v[1] / v[0], 3) if v[0] else 0.0,
                     improve_share=round(v[3] / g, 3) if g else 0.0)
            for op, v in sorted(tot.items(), key=lambda x: -x[1][0])}


OPS2_TEXT = OPS_TEXT.replace("""  You may also build moves yourself.""", """  More operators (same calling style, each returns a move or None):
  op_room_cheaper(st, rng, k=None)  event k to the empty room with the lowest placement cost at the same day
      and start (any empty room if its room is double-booked, else only a cheaper one);
  op_room_swap(st, rng, k=None)  event k and an event overlapping it in time exchange rooms;
  op_shift(st, rng, k=None, max_shift=2)  event k 1..max_shift periods earlier or later, same day;
  op_double_kempe(st, rng)      two Kempe chains on independent pairs of start times at once.
  And a helper that is not a move: pick_costly(st, rng, samples=5) returns the most costly of `samples`
  random events (placement cost + clashes); pass it as k= to any operator to target costly events.
  You may also build moves yourself.""").replace("""('relocate',
  'room', 'swap', 'cheaper', 'kempe', or 'custom' for your own moves)""", """('relocate',
  'room', 'swap', 'cheaper', 'kempe', 'room_cheaper', 'room_swap', 'shift', 'double_kempe'; your own moves
  are 'own_1_event', 'own_2_events' or 'own_3plus_events')""")
assert OPS2_TEXT != OPS_TEXT and "room_cheaper', 'room_swap'" in OPS2_TEXT


STRUCT_TEXT = """
* Structure of the problem. Events that share an instructor or a student group must not overlap: they form
  a conflict graph, and a timetable is a colouring of that graph with (day, start) slots plus a room per
  event. Late in the run, SA is stuck where moving ONE event to another slot or room almost always creates
  a clash or a worse placement (look at the acceptance rate in the last 20% of the run and at which move
  sizes still improve). Escaping such a state needs COMPOUND moves that change several events at once and
  keep the timetable clash-free: think about which events would have to move together, and where to.
  Design such moves; you decide what they are.
* Helpers for this (cheap, read-only):
  events_at(st, d, t)        events that occupy day d, period t now;
  conflicts(st, k)           events sharing an instructor or group with event k;
  free_options(st, k, d, p)  options of event k at day d, start p whose room is empty for all its periods.
  st.opt_by_time[k][(d, p)] gives all options of k at (d, p); st.length[k] its number of periods.
  A move may list several (event, option) pairs; they are applied together and scored as one move.
"""


def late_accept(res: dict):
    """Mean acceptance rate in the last 20% of the runs of a candidate."""
    v = [r["late_accept"] for r in res.values() if r.get("late_accept") is not None]
    return round(sum(v) / len(v), 4) if v else None
