# mcts_ahd (LLM4AD), train fitness 0.9514, validation fitness 0.964 (program #86)
# components: move
def select_move(st, rng, ctx):
    progress = ctx['progress']
    free = st.free
    n = len(free)
    if n == 0:
        return None

    T = max(ctx.get('T', 1.0), 0.01)
    inv_T = 1.0 / T

    # Weight schedule (No. 2 base, slightly more swap late)
    swap_p = 0.06 + 0.09 * progress
    rand_p = 0.38 - 0.04 * progress
    shift_p = 0.13
    # targeted ≈ 0.43 → 0.37

    # 5-sample softmax event pick (No. 1 idea, cheaper than 8)
    def biased_pick():
        if n <= 5:
            return free[rng.randrange(n)]
        idxs = [rng.randrange(n) for _ in range(5)]
        weights = []
        for idx in idxs:
            k = free[idx]
            p = st.place[k]
            c = st.ocost[k][p] if p is not None else 0
            weights.append(math.exp(c * 0.5 * inv_T))
        total = sum(weights)
        r = rng.random() * total
        cum = 0.0
        for i in range(5):
            cum += weights[i]
            if r <= cum:
                return free[idxs[i]]
        return free[idxs[-1]]

    r = rng.random()

    # ---- SWAP (correlated, No. 1) ----
    if r < swap_p:
        k1 = biased_pick()
        k2 = None
        if n > 1 and rng.random() < 0.6:
            ev_i1 = st.ev_i[k1]
            ev_g1 = st.ev_g[k1]
            for _ in range(3):
                cand = free[rng.randrange(n)]
                if cand == k1:
                    continue
                if any(i in st.ev_i[cand] for i in ev_i1) or any(g in st.ev_g[cand] for g in ev_g1):
                    k2 = cand
                    break
        if k2 is None:
            k2 = free[rng.randrange(n)]
            if k2 == k1 and n > 1:
                k2 = free[(free.index(k1) + 1) % n]

        po1 = st.place[k1]
        po2 = st.place[k2]
        if po1 is None:
            return [(k1, rng.randrange(len(st.opts[k1])))]
        if po2 is None:
            return [(k2, rng.randrange(len(st.opts[k2])))]

        d1, s1, rm1 = st.opts[k1][po1]
        d2, s2, rm2 = st.opts[k2][po2]

        cands = st.opt_by_time[k1].get((d2, s2))
        o1_new = -1
        if cands:
            for j in cands:
                if st.opts[k1][j][2] == rm2:
                    o1_new = j
                    break

        cands2 = st.opt_by_time[k2].get((d1, s1))
        o2_new = -1
        if cands2:
            for j in cands2:
                if st.opts[k2][j][2] == rm1:
                    o2_new = j
                    break

        if o1_new == -1 or o2_new == -1:
            o1_new = rng.randrange(len(st.opts[k1]))
            if o1_new == po1:
                o1_new = (o1_new + 1) % len(st.opts[k1])
            return [(k1, o1_new)]

        if o1_new == po1 and o2_new == po2:
            o1_new = (o1_new + 1) % len(st.opts[k1])

        return [(k1, o1_new), (k2, o2_new)]

    # ---- RANDOM (uniform, guarantees reachability) ----
    elif r < swap_p + rand_p:
        k = free[rng.randrange(n)]
        no = len(st.opts[k])
        o = rng.randrange(no)
        cur = st.place[k]
        if cur is not None and o == cur:
            o = (o + 1 + rng.randrange(no - 1)) % no
        return [(k, o)]

    # ---- SHIFT (adaptive grid, No. 1) ----
    elif r < swap_p + rand_p + shift_p:
        k = biased_pick()
        no = len(st.opts[k])
        cur = st.place[k]
        if cur is None:
            return [(k, rng.randrange(no))]

        d, s, _ = st.opts[k][cur]
        max_shift = 1 + int(3 * (1 - progress) ** 2)
        shifts = []
        for dd in range(-max_shift, max_shift + 1):
            for ss in range(-max_shift, max_shift + 1):
                if dd == 0 and ss == 0:
                    continue
                nd, ns = d + dd, s + ss
                if 0 <= nd <= 4 and 1 <= ns <= 13:
                    shifts.append((nd, ns))

        if not shifts:
            o = (cur + 1 + rng.randrange(no - 1)) % no
            return [(k, o)]

        nd, ns = shifts[rng.randrange(len(shifts))]
        cands = st.opt_by_time[k].get((nd, ns))
        if cands:
            o_new = cands[rng.randrange(len(cands))]
            if o_new != cur:
                return [(k, o_new)]
        o = (cur + 1 + rng.randrange(no - 1)) % no
        return [(k, o)]

    # ---- TARGETED: Gumbel-max + spatial repulsion (No. 1) ----
    else:
        k = biased_pick()
        no = len(st.opts[k])
        cur = st.place[k]
        if cur is None:
            return [(k, rng.randrange(no))]

        cur_d, cur_s, _ = st.opts[k][cur]
        nsamp = 6 + int(4 * (1 - progress))

        best_score = -1e18
        best_o = cur
        for _ in range(nsamp):
            o = rng.randrange(no)
            g = -math.log(-math.log(rng.random() + 1e-10) + 1e-10)
            od, os_, _ = st.opts[k][o]
            spatial = abs(od - cur_d) + 0.3 * abs(os_ - cur_s)
            repulsion = 0.3 / (1.0 + spatial)
            score = -st.ocost[k][o] * inv_T + g - repulsion * inv_T * 0.5
            if score > best_score:
                best_score = score
                best_o = o

        if best_o == cur:
            best_o = (cur + 1 + rng.randrange(no - 1)) % no
        return [(k, best_o)]
