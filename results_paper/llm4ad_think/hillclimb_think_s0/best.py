# hillclimb (LLM4AD), train fitness 0.997, validation fitness 1.004 (program #1)
# components: move
def select_move(st, rng, ctx):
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
