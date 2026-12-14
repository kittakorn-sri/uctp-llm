"""Hand-designed baseline from the timetabling literature: SA moves + a Kempe-chain move.

A Kempe chain exchanges two start times A and B: starting from one event, every event of the same length
that starts at A or B and conflicts (shares an instructor or a student group) with an event already in the
chain joins it, and all chain events switch to the other start time, each keeping its room when that room is
an option at the new time. The classic neighbourhood for graph-colouring-based timetabling (Kempe chains /
"Kempe chain interchange", e.g. Thompson & Dowsland; used in ITC solvers).

Events in this problem have different lengths, so the chain is built over events of the moving event's length
only; clashes with other events are left to SA's acceptance (they cost 1000 each).

make_code(p_kempe) returns a select_move program for evaluate.py / evolve.py: with probability p_kempe a
Kempe-chain move, otherwise the hand-designed baseline moves in their usual proportions (0.5 / 0.2 / 0.3).
"""

KEMPE_TEMPLATE = '''# components: move
# Hand-designed baseline + Kempe-chain move (P_KEMPE = {p})
def _kempe(st, rng):
    k = rng.choice(st.free)
    L = st.length[k]
    d1, p1, _ = st.opts[k][st.place[k]]
    d2, p2, _ = st.opts[k][rng.randrange(len(st.opts[k]))]
    if (d1, p1) == (d2, p2):
        return None
    A, B = (d1, p1), (d2, p2)
    pool = []
    for e in st.free:
        if st.length[e] != L:
            continue
        de, pe, _ = st.opts[e][st.place[e]]
        if (de, pe) == A or (de, pe) == B:
            pool.append(e)
    people = {{e: (set(st.ev_i[e]), set(st.ev_g[e])) for e in pool}}
    chain, todo = {{k}}, [k]
    while todo:
        a = todo.pop()
        ia, ga = people[a]
        for b in pool:
            if b in chain:
                continue
            ib, gb = people[b]
            if ia & ib or ga & gb:
                chain.add(b)
                todo.append(b)
        if len(chain) > 12:
            return None
    moves = []
    for e in chain:
        de, pe, re = st.opts[e][st.place[e]]
        target = B if (de, pe) == A else A
        cand = st.opt_by_time[e].get(target)
        if not cand:
            return None
        o = next((o for o in cand if st.opts[e][o][2] == re), rng.choice(cand))
        moves.append((e, o))
    return moves


def select_move(st, rng, ctx):
    P_KEMPE = {p}
    if rng.random() < P_KEMPE:
        return _kempe(st, rng)
    k = rng.choice(st.free)
    r = rng.random()
    if r < 0.5:
        return [(k, rng.randrange(len(st.opts[k])))]
    if r < 0.7:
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


def make_code(p_kempe: float) -> str:
    return KEMPE_TEMPLATE.format(p=p_kempe)
