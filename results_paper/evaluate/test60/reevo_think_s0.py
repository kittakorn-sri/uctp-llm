# reevo (LLM4AD), train fitness 0.9582, validation fitness 0.9611 (program #89)
# components: move
def select_move(st, rng, ctx):
    free = st.free
    n_free = len(free)
    if n_free == 0:
        return None

    progress = ctx.get('progress', 0.0)
    T = ctx.get('T', 0.0)
    t_norm = min(1.0, T / 300.0) if T > 0 else 0.0

    # === Event selection: tournament of 2, clash-aware, temp-noised ===
    def _ev_score(k):
        pk = st.place[k]
        if pk is None:
            return 9999.0 + t_norm * rng.random() * 200.0
        s = float(st.ocost[k][pk])
        d, p, r = st.opts[k][pk]
        if st.orr[r][d][p] > 1:
            s += 500.0
        else:
            clash = False
            for ii in st.ev_i[k]:
                if st.oi[ii][d][p] > 1:
                    clash = True
                    break
            if not clash:
                for gg in st.ev_g[k]:
                    if st.og[gg][d][p] > 1:
                        clash = True
                        break
            if clash:
                s += 500.0
        return s + t_norm * rng.random() * 400.0

    i1 = rng.randrange(n_free)
    i2 = rng.randrange(n_free)
    if i1 == i2:
        k = free[i1]
    else:
        k1 = free[i1]
        k2 = free[i2]
        k = k1 if _ev_score(k1) >= _ev_score(k2) else k2

    n_opts = len(st.opts[k])
    if n_opts == 0:
        return None

    pk = st.place[k]

    def _rand_o():
        o = rng.randrange(n_opts)
        if o == pk and n_opts > 1:
            o = (o + 1 + rng.randrange(n_opts - 1)) % n_opts
        return o

    # === Temperature-scaled move type probabilities ===
    p_rand = 0.20 + 0.25 * t_norm
    p_swap = 0.12 + 0.08 * t_norm
    r = rng.random()

    # === Branch 1: Random exploration (full reachability) ===
    if r < p_rand:
        o = _rand_o()
        if pk is not None and t_norm > 0.25 and rng.random() < 0.35:
            d0 = st.opts[k][pk][0]
            for _ in range(4):
                o = _rand_o()
                if st.opts[k][o][0] != d0:
                    break
        return [(k, o)]

    # === Branch 2: Structural swap (equal-length, room-matched) ===
    if r < p_rand + p_swap:
        k2 = free[rng.randrange(n_free)]
        if k2 == k:
            return [(k, _rand_o())]
        p2 = st.place[k2]
        if p2 is None or pk is None:
            return [(k, _rand_o())]

        d1, p1, r1 = st.opts[k][pk]
        d2, p2v, r2 = st.opts[k2][p2]

        a = st.opt_by_time[k].get((d2, p2v))
        b = st.opt_by_time[k2].get((d1, p1))
        if not a or not b:
            return [(k, _rand_o())]

        oa = a[0]
        for oi in a:
            if st.opts[k][oi][2] == r2:
                oa = oi
                break
        ob = b[0]
        for oi in b:
            if st.opts[k2][oi][2] == r1:
                ob = oi
                break

        # Pairs_of guard for both events
        pairs_k = st.pairs_of[k]
        if pairs_k and len(pairs_k) <= 4:
            for pkx in pairs_k:
                pox = st.place[pkx]
                if pox is not None and st.opts[pkx][pox][0] == d2:
                    return [(k, _rand_o())]

        pairs_k2 = st.pairs_of[k2]
        if pairs_k2 and len(pairs_k2) <= 4:
            for pkx in pairs_k2:
                pox = st.place[pkx]
                if pox is not None and st.opts[pkx][pox][0] == d1:
                    return [(k, _rand_o())]

        return [(k, oa), (k2, ob)]

    # === Branch 3: Proximity-aware exploitation with temp-scaled noise ===
    if pk is None:
        best_o = 0
        best_c = st.ocost[k][0]
        for _ in range(3):
            o = rng.randrange(n_opts)
            c = st.ocost[k][o]
            if c < best_c:
                best_c = c
                best_o = o
        return [(k, best_o)]

    d_cur, p_cur, r_cur = st.opts[k][pk]
    pairs = st.pairs_of[k]
    has_pairs = pairs is not None and len(pairs) <= 4

    nsamp = min(5, n_opts)
    best_o = pk
    best_score = -1e18
    seen = set()

    for _ in range(nsamp):
        o = rng.randrange(n_opts)
        if o == pk or o in seen:
            continue
        seen.add(o)

        c = st.ocost[k][o]
        d_o, p_o, r_o = st.opts[k][o]

        # Proximity: closer is better for fine-tuning
        prox = -(abs(d_o - d_cur) * 3.0 + abs(p_o - p_cur) * 0.5)
        if r_o == r_cur:
            prox += 4.0
        if p_o == p_cur:
            prox += 2.0

        # Temp-scaled day-jump bonus: escape day-level local optima when hot
        if d_o != d_cur:
            prox += t_norm * 8.0

        # Pairs_of hard guard (same-day section conflict)
        if has_pairs:
            skip = False
            for pkx in pairs:
                pox = st.place[pkx]
                if pox is not None and st.opts[pkx][pox][0] == d_o:
                    skip = True
                    break
            if skip:
                continue

        # Combine: proximity weight grows with progress; cost weight grows as T drops
        w_prox = 1.0 + progress * 1.5
        w_cost = 0.3 + 0.7 * (1.0 - t_norm)
        score = prox * w_prox - c * w_cost
        # Temperature-scaled random noise
        score += rng.random() * 10.0 * (0.5 + t_norm)

        if score > best_score:
            best_score = score
            best_o = o

    if best_o == pk:
        best_o = _rand_o()

    return [(k, best_o)]
