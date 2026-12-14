# components: move
# Hand-made control: plain SA with its random relocation replaced by the cheapest of 10 random options
# by placement cost (st.ocost). Does a cost-guided relocation alone explain what the LLM designs gain?
def select_move(st, rng, ctx):
    P_MOVE = 0.5
    P_ROOM = 0.2
    K = 10
    k = rng.choice(st.free)
    r = rng.random()
    if r < P_MOVE:
        cost = st.ocost[k]
        n = len(st.opts[k])
        best, bc = None, float("inf")
        for _ in range(K):
            o = rng.randrange(n)
            if o != st.place[k] and cost[o] < bc:
                best, bc = o, cost[o]
        return [(k, best)] if best is not None else None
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
