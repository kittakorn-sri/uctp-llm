# hillclimb (LLM4AD), train fitness 0.9886, validation fitness 1.0071 (program #68)
# components: move
def select_move(st, rng, ctx):
    if not st.free:
        return None

    # Weighted probabilities: move, room, swap
    P_MOVE = 0.5
    P_ROOM = 0.2
    P_SWAP = 0.3

    r = rng.random()

    # Helper to pick a random option for a key
    def random_option(k):
        return rng.randrange(len(st.opts[k]))

    if r < P_MOVE:
        # Simple move: pick a random free item and a random option for it.
        k = rng.choice(st.free)
        return [(k, random_option(k))]

    if r < P_MOVE + P_ROOM:
        # Room change: pick a random free item, then a different option
        # that shares the same (distance, position) pair.
        k = rng.choice(st.free)
        cur_idx = st.place[k]
        d, p, _ = st.opts[k][cur_idx]
        same = st.opt_by_time[k].get((d, p), [])
        # Exclude the current option index to ensure a real change.
        candidates = [i for i in same if i != cur_idx]
        if not candidates:
            # Fallback to a simple move if no room change is possible
            return [(k, random_option(k))]
        return [(k, rng.choice(candidates))]

    # Swap branch: pick two distinct free items of the same length
    # such that each can adopt an option from the other's (d, p) group
    # with matching resource value.
    free_list = list(st.free)
    n = len(free_list)

    if n < 2:
        # Cannot swap with fewer than 2 items; fall back to simple move
        k = rng.choice(st.free)
        return [(k, random_option(k))]

    # Shuffle to maintain stochastic nature
    shuffled = free_list[:]
    rng.shuffle(shuffled)

    # For efficiency, precompute current (d, p, r) for each item in shuffled
    # and also build a quick lookup for valid swap partners.
    # But to keep it simple and consistent with v0's approach, we do a nested loop
    # with early breaks. For typical problem sizes this is acceptable.

    for i in range(n):
        k = shuffled[i]
        length_k = st.length[k]
        d1, p1, r1 = st.opts[k][st.place[k]]

        for j in range(i + 1, n):
            k2 = shuffled[j]
            if st.length[k2] != length_k:
                continue

            d2, p2, r2 = st.opts[k2][st.place[k2]]

            # Check if k can swap into k2's slot: k must have an option with (d2, p2) and resource r2
            a = st.opt_by_time[k].get((d2, p2), [])
            if not a:
                continue
            # Find all options in k's (d2,p2) group that have resource r2
            a_matches = [idx for idx in a if st.opts[k][idx][2] == r2]
            if not a_matches:
                continue

            # Check if k2 can swap into k's slot: k2 must have an option with (d1, p1) and resource r1
            b = st.opt_by_time[k2].get((d1, p1), [])
            if not b:
                continue
            # Find all options in k2's (d1,p1) group that have resource r1
            b_matches = [idx for idx in b if st.opts[k2][idx][2] == r1]
            if not b_matches:
                continue

            # Valid swap found; pick random options from the matching sets
            oa = rng.choice(a_matches)
            ob = rng.choice(b_matches)
            return [(k, oa), (k2, ob)]

    # If no valid swap found, fall back to a simple move
    k = rng.choice(st.free)
    return [(k, random_option(k))]
