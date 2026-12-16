# train fitness 0.9257, validation fitness 0.9394 (candidate #77, gen 6)
# components: move
# idea: Keep the multi-channel structure but rebalance toward the dominant soft costs by sampling more candidates with a clash-aware heuristic at low temperature, preserving a uniform exploration floor, a same-time room channel, and a same-length swap channel while avoiding any event_cost/peek calls to stay fast.
def select_move(st, rng, ctx):
    T = ctx.get('T', 1.0)
    progress = ctx.get('progress', 0.0)
    
    # Temperature scaling: assume T starts high (e.g., 1000+) and decays to ~0
    if T > 500:
        t_norm = 1.0
    elif T < 1:
        t_norm = 0.0
    else:
        t_norm = T / 500.0
        
    # Heuristic strength increases as temperature decreases.
    # At high T (t_norm=1), P_HEUR_MOVE = 0.2
    # At low T (t_norm=0), P_HEUR_MOVE = 0.75
    P_HEUR_MOVE = 0.2 + 0.55 * (1.0 - t_norm)
    
    # Exploration channels:
    # P_RANDOM: pure random move (keep 0.15 for reachability)
    # P_ROOM: same time, different room (0.10)
    # P_SWAP: swap two events (0.10)
    P_RANDOM = 0.15
    P_ROOM = 0.10
    P_SWAP = 0.10
    
    # Adjust P_HEUR_MOVE if sum > 1
    total = P_HEUR_MOVE + P_RANDOM + P_ROOM + P_SWAP
    if total > 1.0:
        scale = 1.0 / total
        P_HEUR_MOVE *= scale
        P_RANDOM *= scale
        P_ROOM *= scale
        P_SWAP *= scale
    elif total < 1.0:
        P_HEUR_MOVE += (1.0 - total)

    r = rng.random()
    k = rng.choice(st.free)
    curr_o = st.place[k]
    if curr_o is None:
        return None
        
    if r < P_HEUR_MOVE:
        # Heuristic Move: Sample candidates, pick the best (low cost, no clash)
        opts = st.opts[k]
        L = len(opts)
        if L <= 1:
            return None
        
        # Sample up to 8 distinct options (increased for better local search)
        candidates = set()
        attempts = 0
        max_attempts = 16
        while len(candidates) < 8 and attempts < max_attempts:
            o = rng.randrange(L)
            if o != curr_o:
                candidates.add(o)
            attempts += 1
        
        if not candidates:
            return None
            
        best_o = None
        best_score = float('inf')
        
        for o in candidates:
            d, p, room = st.opts[k][o]
            # Check hard clashes
            clash = False
            for i in st.ev_i[k]:
                if st.oi[i][d][p] > 1:
                    clash = True
                    break
            if not clash:
                for g in st.ev_g[k]:
                    if st.og[g][d][p] > 1:
                        clash = True
                        break
            if not clash and st.orr[room][d][p] > 1:
                clash = True
            
            soft_c = st.ocost[k][o]
            # Penalty for clashes is high to avoid them, but SA can accept them
            score = soft_c + (5000 if clash else 0)
            
            if score < best_score:
                best_score = score
                best_o = o
        
        if best_o is None:
            return None
            
        return [(k, best_o)]
        
    elif r < P_HEUR_MOVE + P_RANDOM:
        # Pure Random Move: This is the exploration component
        opts = st.opts[k]
        L = len(opts)
        if L <= 1:
            return None
        
        # Pick a random option, ensuring it's different from current if possible
        o = rng.randrange(L)
        if o == curr_o and L > 1:
            o = (o + 1) % L
            
        return [(k, o)]
        
    elif r < P_HEUR_MOVE + P_RANDOM + P_ROOM:
        # Room Change: Same time, different room
        d, p, _ = st.opts[k][curr_o]
        same = st.opt_by_time[k].get((d, p))
        if not same or len(same) <= 1:
            return None
        
        # Pick the best room based on cost, excluding current
        best_o = None
        best_c = float('inf')
        for o in same:
            if o == curr_o:
                continue
            c = st.ocost[k][o]
            if c < best_c:
                best_c = c
                best_o = o
                
        if best_o is None:
            # If all others are worse, maybe pick a random one? Or return None?
            # Let's pick a random one to allow exploration
            others = [o for o in same if o != curr_o]
            if not others:
                return None
            best_o = rng.choice(others)
            
        return [(k, best_o)]
        
    else:
        # Swap: Find a partner with same length
        k2 = rng.choice(st.free)
        if k2 == k:
            return None
            
        # Try to find a partner with same length
        for _ in range(3):
            if st.length[k2] == st.length[k]:
                break
            k2 = rng.choice(st.free)
            if k2 == k:
                return None
                
        if st.length[k2] != st.length[k] or k2 == k:
            return None
            
        d1, p1, r1 = st.opts[k][curr_o]
        curr_o2 = st.place[k2]
        if curr_o2 is None:
            return None
        d2, p2, r2 = st.opts[k2][curr_o2]
        
        a = st.opt_by_time[k].get((d2, p2))
        b = st.opt_by_time[k2].get((d1, p1))
        
        if not a or not b:
            return None
            
        # Pick best option for k at (d2, p2)
        best_oa = None
        best_ca = float('inf')
        for o in a:
            if o == curr_o:
                continue
            c = st.ocost[k][o]
            if c < best_ca:
                best_ca = c
                best_oa = o
        if best_oa is None:
            best_oa = rng.choice(a)
            
        # Pick best option for k2 at (d1, p1)
        best_ob = None
        best_cb = float('inf')
        for o in b:
            if o == curr_o2:
                continue
            c = st.ocost[k2][o]
            if c < best_cb:
                best_cb = c
                best_ob = o
        if best_ob is None:
            best_ob = rng.choice(b)
            
        return [(k, best_oa), (k2, best_ob)]
