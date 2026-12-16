# reevo (LLM4AD), train fitness 0.9242, validation fitness 0.9276 (program #86)
# components: move
def select_move(st, rng, ctx):
    progress = ctx.get('progress', 0.0)
    T = ctx.get('T', 1.0)
    
    # Adapt probabilities based on progress, favoring exploitation
    if progress < 0.3:
        P_RANDOM = 0.20
        P_BEST_OPT = 0.40
        P_SWAP = 0.20
        P_ROOM = 0.10
        P_PAIR = 0.10
    elif progress < 0.6:
        P_RANDOM = 0.15
        P_BEST_OPT = 0.45
        P_SWAP = 0.25
        P_ROOM = 0.10
        P_PAIR = 0.05
    else:
        P_RANDOM = 0.10
        P_BEST_OPT = 0.50
        P_SWAP = 0.30
        P_ROOM = 0.05
        P_PAIR = 0.05
    
    # Select a random event
    k = rng.choice(st.free)
    n_opts = len(st.opts[k])
    if n_opts == 0:
        return None
    current_place = st.place[k]
    
    def best_of_sample(n_opts, sample_size):
        sample_size = min(sample_size, n_opts)
        best_o = 0
        best_cost = float('inf')
        for _ in range(sample_size):
            o = rng.randrange(n_opts)
            c = st.ocost[k][o]
            if c < best_cost:
                best_cost = c
                best_o = o
        return best_o
    
    r = rng.random()
    
    if r < P_RANDOM:
        # Fully random option - keep all options reachable
        return [(k, rng.randrange(n_opts))]
    
    elif r < P_RANDOM + P_BEST_OPT:
        # Best-of-sample: pick the best option from a small random sample
        sample_size = 15 if n_opts > 15 else n_opts
        best_o = best_of_sample(n_opts, sample_size)
        return [(k, best_o)]
    
    elif r < P_RANDOM + P_BEST_OPT + P_SWAP:
        # Swap with another event (chain move of 2)
        k2 = rng.choice(st.free)
        if k2 == k or st.length[k2] != st.length[k]:
            # Fall back to best-of-sample
            best_o = best_of_sample(n_opts, 10)
            return [(k, best_o)]
        
        d1, p1, r1 = st.opts[k][current_place]
        d2, p2, r2 = st.opts[k2][st.place[k2]]
        
        a = st.opt_by_time[k].get((d2, p2))
        b = st.opt_by_time[k2].get((d1, p1))
        
        if not a or not b:
            # Fall back to best-of-sample
            best_o = best_of_sample(n_opts, 10)
            return [(k, best_o)]
        
        # Pick options that prefer matching rooms
        oa = rng.choice(a)
        ob = rng.choice(b)
        
        for o in a:
            if st.opts[k][o][2] == r2:
                oa = o
                break
        for o in b:
            if st.opts[k2][o][2] == r1:
                ob = o
                break
        
        return [(k, oa), (k2, ob)]
    
    elif r < P_RANDOM + P_BEST_OPT + P_SWAP + P_ROOM:
        # Room change: same time slot, different room
        d, p, _ = st.opts[k][current_place]
        same = st.opt_by_time[k].get((d, p), [])
        if len(same) > 1:
            best_o = None
            best_cost = float('inf')
            for o in same:
                if o == current_place:
                    continue
                c = st.ocost[k][o]
                if c < best_cost:
                    best_cost = c
                    best_o = o
            if best_o is not None:
                return [(k, best_o)]
        # Fall back to best-of-sample
        best_o = best_of_sample(n_opts, 10)
        return [(k, best_o)]
    
    else:
        # Pair-aware move: target events that share resources with k
        ev_i_k = st.ev_i[k]
        ev_g_k = st.ev_g[k]
        
        # Sample a few candidates to find one sharing resources
        best_k2 = None
        for _ in range(5):
            k2 = rng.choice(st.free)
            if k2 == k:
                continue
            ev_i_2 = st.ev_i[k2]
            ev_g_2 = st.ev_g[k2]
            # Check for shared resources
            shared = False
            for i in ev_i_k:
                if i in ev_i_2:
                    shared = True
                    break
            if not shared:
                for g in ev_g_k:
                    if g in ev_g_2:
                        shared = True
                        break
            if shared:
                best_k2 = k2
                break
        
        if best_k2 is None:
            # Just pick a random event
            best_k2 = rng.choice(st.free)
            if best_k2 == k:
                best_o = best_of_sample(n_opts, 10)
                return [(k, best_o)]
        
        n_opts2 = len(st.opts[best_k2])
        if n_opts2 == 0:
            return [(k, rng.randrange(n_opts))]
        
        # Move best_k2 to a random option
        return [(best_k2, rng.randrange(n_opts2))]
