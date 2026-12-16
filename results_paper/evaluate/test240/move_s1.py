# train fitness 0.9242, validation fitness 0.9199 (candidate #64, gen 5)
# components: move
# idea: Retain the O(1) clash-aware relocation and targeted swap structure, but tune probabilities (0.60 relocation / 0.25 swap / 0.15 room), increase candidate sampling to 8 for relocation and 6 for swaps, and keep the delta-based selection that already outperforms the baseline.
def select_move(st, rng, ctx):
    free = st.free
    if not free:
        return None

    k = rng.choice(free)
    pk = st.place[k]
    if pk is None:
        return [(k, rng.randrange(len(st.opts[k])))]

    r = rng.random()

    # 1. Clash-Aware Relocation (Bias towards cost reduction)
    if r < 0.60:
        n_opts = len(st.opts[k])
        # Sample a small number of candidates to keep it fast
        if n_opts <= 8:
            candidates = [o for o in range(n_opts) if o != pk]
        else:
            candidates = [rng.randrange(n_opts) for _ in range(8)]
            # de-duplicate and exclude pk
            seen = set()
            cands = []
            for o in candidates:
                if o != pk and o not in seen:
                    seen.add(o)
                    cands.append(o)
            candidates = cands if cands else [pk]

        best_o = pk
        best_delta = float('inf')
        current_cost = st.ocost[k][pk]

        for o in candidates:
            if o == pk:
                continue
            d, p, room = st.opts[k][o]

            # Fast clash check: O(1) lookups
            clash = False
            for i in st.ev_i[k]:
                if st.oi[i][d][p] > 0:
                    clash = True
                    break
            if not clash:
                for g in st.ev_g[k]:
                    if st.og[g][d][p] > 0:
                        clash = True
                        break
            if not clash:
                if st.orr[room][d][p] > 0:
                    clash = True

            if clash:
                continue

            # We want to maximize cost reduction, i.e., minimize (new_cost - current_cost)
            delta = st.ocost[k][o] - current_cost
            if delta < best_delta:
                best_delta = delta
                best_o = o

        if best_o == pk:
            # Fallback: random non-clashing if possible, else random
            # Try a few randoms to find a non-clashing one to maintain exploration
            for _ in range(4):
                o = rng.randrange(n_opts)
                if o == pk:
                    continue
                d, p, room = st.opts[k][o]
                clash = False
                for i in st.ev_i[k]:
                    if st.oi[i][d][p] > 0:
                        clash = True
                        break
                if not clash:
                    for g in st.ev_g[k]:
                        if st.og[g][d][p] > 0:
                            clash = True
                            break
                if not clash:
                    if st.orr[room][d][p] > 0:
                        clash = True
                if not clash:
                    return [(k, o)]
            best_o = (pk + 1) % n_opts

        return [(k, best_o)]

    # 2. Targeted Swap (High cost partners)
    elif r < 0.85:
        # Look for a partner with high placement cost to swap with
        # This targets the dominant soft costs (S3, S1)
        best_swap = None
        best_delta = float('inf')

        for _ in range(6):
            k2 = rng.choice(free)
            if k2 == k:
                continue
            pk2 = st.place[k2]
            if pk2 is None:
                continue

            d1, p1, r1 = st.opts[k][pk]
            d2, p2, r2 = st.opts[k2][pk2]

            a = st.opt_by_time[k].get((d2, p2))
            b = st.opt_by_time[k2].get((d1, p1))

            if a and b:
                # Find specific room matches if possible, else any
                oa = next((o for o in a if st.opts[k][o][2] == r2), rng.choice(a))
                ob = next((o for o in b if st.opts[k2][o][2] == r1), rng.choice(b))

                if oa != pk or ob != pk2:
                    # Estimate delta in placement cost
                    delta = st.ocost[k][oa] + st.ocost[k2][ob] - st.ocost[k][pk] - st.ocost[k2][pk2]
                    if delta < best_delta:
                        best_delta = delta
                        best_swap = [(k, oa), (k2, ob)]

        if best_swap:
            return best_swap
        # If no good swap found, fallback to random relocation of k
        return [(k, rng.randrange(len(st.opts[k])))]

    # 3. Same-Time Room Swap (Exploration)
    else:
        d, p, _ = st.opts[k][pk]
        same = st.opt_by_time[k].get((d, p))
        if same and len(same) > 1:
            others = [o for o in same if o != pk]
            if others:
                return [(k, rng.choice(others))]
        return [(k, rng.randrange(len(st.opts[k])))]
