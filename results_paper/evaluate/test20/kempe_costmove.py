# components: move
# Hand-made control: Kempe SA (P_KEMPE = 0.3) + 20% cost-guided relocation (best of 10 options by placement
# cost), the idea the LLM designs of the first round of experiments shared. Tests whether a design adds more.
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
    people = {e: (set(st.ev_i[e]), set(st.ev_g[e])) for e in pool}
    chain, todo = {k}, [k]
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
    P_KEMPE = 0.3
    if rng.random() < P_KEMPE:
        return _kempe(st, rng)
    k = rng.choice(st.free)
    if rng.random() < 0.2:                      # cost-guided relocation (distilled from the LLM moves)
        cost = st.ocost[k]
        best, bc = None, cost[st.place[k]]
        for _ in range(10):
            o = rng.randrange(len(st.opts[k]))
            if cost[o] < bc:
                best, bc = o, cost[o]
        return [(k, best)] if best is not None else None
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
