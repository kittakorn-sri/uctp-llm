# mcts_ahd (LLM4AD), train fitness 0.9443, validation fitness 0.9667 (program #21)
# components: move
def select_move(st, rng, ctx):
    n_free = len(st.free)
    if n_free == 0:
        return None

    progress = ctx.get('progress', 0.0)
    T = max(1e-9, ctx.get('T', 1.0))

    # 1. Dynamic Swap Probability: Higher early, lower late; boosted if stuck
    base_swap = 0.20
    if ctx.get('best', 0) > 0:
        ratio = st.penalty / ctx['best']
        if ratio > 1.05:
            base_swap *= 1.8
    swap_prob = base_swap * (1.0 - progress * 0.7)

    if n_free >= 2 and rng.random() < swap_prob:
        i1 = rng.randrange(n_free)
        i2 = rng.randrange(n_free)
        if i1 == i2:
            i2 = (i2 + 1) % n_free
        k1 = st.free[i1]
        k2 = st.free[i2]
        o1 = st.place[k1]
        o2 = st.place[k2]
        if o1 is not None and o2 is not None and o1 != o2:
            return [(k1, o2), (k2, o1)]

    # 2. Event Selection with Conflict-Aware Weighting
    sample_size = min(8, n_free)
    candidates = []
    weights = []

    for _ in range(sample_size):
        k = st.free[rng.randrange(n_free)]
        candidates.append(k)
        
        w = 1.0
        cur_o = st.place[k]
        if cur_o is None:
            w = 8000.0
        else:
            cost_cur = st.ocost[k][cur_o]
            w += cost_cur * 0.15
            
            day, start, room = st.opts[k][cur_o]
            clash_boost = 0.0
            for i in st.ev_i[k]:
                if st.oi[i][day][start] > 1:
                    clash_boost += 15.0
            for g in st.ev_g[k]:
                if st.og[g][day][start] > 1:
                    clash_boost += 15.0
            w += clash_boost

        weights.append(w)

    total_w = sum(weights)
    if total_w <= 0:
        k = candidates[0]
    else:
        r = rng.random() * total_w
        cum = 0.0
        k = candidates[0]
        for i, wk in enumerate(weights):
            cum += wk
            if r <= cum:
                k = candidates[i]
                break

    n_opts = len(st.opts[k])
    if n_opts == 0:
        return None

    current_o = st.place[k]

    # 3. Option Selection using Gumbel-Max with Temperature
    check_count = min(n_opts, 15)
    best_val = float('inf')
    best_o = -1

    for _ in range(check_count):
        o = rng.randrange(n_opts)
        if o == current_o and n_opts > 1:
            continue
        
        cost_o = st.ocost[k][o]
        
        u = rng.random()
        if u < 1e-15:
            u = 1e-15
        if u > 1 - 1e-15:
            u = 1 - 1e-15
        g = -math.log(-math.log(u))
        
        val = cost_o / T - g
        
        if val < best_val:
            best_val = val
            best_o = o

    if best_o == -1:
        if n_opts == 1:
            return None
        new_o = rng.randrange(n_opts)
        if new_o == current_o:
            new_o = (new_o + 1) % n_opts
        return [(k, new_o)]

    # 4. Structural Kick: Occasionally force day change in mid-stage if cost is high
    cost_selected = st.ocost[k][best_o]
    if cost_selected > 40 and 0.15 < progress < 0.85 and rng.random() < 0.08:
        new_o = rng.randrange(n_opts)
        if new_o == current_o and n_opts > 1:
            new_o = (new_o + 1) % n_opts
        old_day = st.opts[k][current_o][0] if current_o is not None else -1
        new_day = st.opts[k][new_o][0]
        if new_day == old_day:
            for _ in range(5):
                candidate_o = rng.randrange(n_opts)
                if candidate_o != current_o and st.opts[k][candidate_o][0] != old_day:
                    new_o = candidate_o
                    break
        best_o = new_o

    return [(k, best_o)]
