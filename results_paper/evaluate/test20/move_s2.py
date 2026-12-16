# train fitness 0.936, validation fitness 0.936 (candidate #64, gen 5)
# components: move
# idea: Keep the 4-branch structure (biased single-move, same-time room, same-day shuffle, cross-swap) but re-tune the branch probabilities to weight the dominant soft costs—raise the biased single-move to 60% with more candidates, shrink the same-day shuffle to 10%, and slightly raise same-time room to 15%—while using a temperature-adaptive beta with a soft cap to avoid over-peaky sampling and falling back to pure random when the sample is too small.
def select_move(st, rng, ctx):
    if not st.free:
        return None

    k = rng.choice(st.free)
    n_opts = len(st.opts[k])
    current_place = st.place[k]
    if current_place is None:
        return [(k, rng.randrange(n_opts))]

    r = rng.random()

    # 60%: biased-random single move (temperature-scaled)
    if r < 0.60:
        if n_opts > 4:
            T = max(ctx.get('T', 1.0), 0.05)
            sample_size = min(16, n_opts)
            candidates = list(set(rng.randrange(n_opts) for _ in range(sample_size)))
            costs = [st.ocost[k][o] for o in candidates]
            min_cost = min(costs)
            # Adapt beta: lower T -> sharper, but cap to avoid under-exploration
            beta = min(8.0, 1.0 / max(T, 0.1))
            weights = [math.exp(-beta * (c - min_cost)) for c in costs]
            total = sum(weights)
            if total > 0:
                x = rng.random() * total
                cum = 0.0
                chosen = candidates[-1]
                for i, w in enumerate(weights):
                    cum += w
                    if x <= cum:
                        chosen = candidates[i]
                        break
                return [(k, chosen)]
        return [(k, rng.randrange(n_opts))]

    # 15%: same-time room swap (targets room rank/seats)
    if r < 0.75:
        d, p, _ = st.opts[k][current_place]
        same_time_opts = st.opt_by_time[k].get((d, p))
        if same_time_opts and len(same_time_opts) > 1:
            others = [o for o in same_time_opts if o != current_place]
            if others:
                best_o = min(others, key=lambda o: st.ocost[k][o])
                return [(k, best_o)]
        return [(k, rng.randrange(n_opts))]

    # 10%: same-day shuffle (targets time preference, lunch, evening, gaps)
    if r < 0.85:
        d, p, rrm = st.opts[k][current_place]
        sample_size = min(12, n_opts)
        same_day_opts = []
        for _ in range(sample_size):
            o = rng.randrange(n_opts)
            if o != current_place and st.opts[k][o][0] == d:
                same_day_opts.append(o)
        if same_day_opts:
            best_o = min(same_day_opts, key=lambda o: st.ocost[k][o])
            return [(k, best_o)]
        return [(k, rng.randrange(n_opts))]

    # 15%: cross-event swap (preserves reachability, helps with clashes)
    k2 = rng.choice(st.free)
    if k2 == k or st.length[k2] != st.length[k]:
        return None
    d1, p1, r1 = st.opts[k][current_place]
    d2, p2, r2 = st.opts[k2][st.place[k2]]
    a = st.opt_by_time[k].get((d2, p2))
    b = st.opt_by_time[k2].get((d1, p1))
    if not a or not b:
        return None
    # Prefer the option that lands in the same room as the other event's current room
    oa = min(a, key=lambda o: st.ocost[k][o] + (0 if st.opts[k][o][2] == r2 else 100))
    ob = min(b, key=lambda o: st.ocost[k2][o] + (0 if st.opts[k2][o][2] == r1 else 100))
    return [(k, oa), (k2, ob)]
