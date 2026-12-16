# train fitness 0.9799, validation fitness 0.9675 (candidate #48, gen 4)
# components: move,ops
# idea: Adaptive operator scheduling that boosts the high-acceptance/high-improvement 'room' and 'kempe' operators while suppressing low-acceptance 'relocate', combined with a progress-dependent, lightweight cost-based targeting strategy that preferentially applies 'cheaper' and 'kempe' moves to events with high current placement costs to aggressively reduce the dominant time-preference and room-rank soft costs without expensive event_cost lookups.
def select_move(st, rng, ctx):
    progress = ctx.get('progress', 0.5)
    op_stats = ctx.get('op_stats', {})
    
    def get_stat(name, idx):
        stats = op_stats.get(name, [0, 0, 0, 0])
        if len(stats) > idx:
            return stats[idx]
        return 0

    def acceptance_rate(name):
        tried = get_stat(name, 0)
        accepted = get_stat(name, 1)
        if tried == 0:
            return 0.0
        return accepted / tried

    ar_relocate = acceptance_rate('relocate')
    ar_room = acceptance_rate('room')
    ar_swap = acceptance_rate('swap')
    ar_cheaper = acceptance_rate('cheaper')
    ar_kempe = acceptance_rate('kempe')

    # Heavily dampen relocate (lowest acceptance, lowest improvement)
    # Boost room (highest acceptance & improvement) and kempe (high improvement)
    if progress < 0.3:
        # Early phase: still need some exploration, but heavily favor room/kempe
        w_relocate = max(0.05, 0.15 * (1 + ar_relocate))
        w_room = max(0.20, 0.30 * (1 + ar_room))
        w_swap = max(0.08, 0.15 * (1 + ar_swap))
        w_cheaper = max(0.10, 0.20 * (1 + ar_cheaper))
        w_kempe = max(0.15, 0.25 * (1 + ar_kempe))
    elif progress < 0.7:
        # Mid phase: shift focus to exploitation via room, cheaper, kempe
        w_relocate = max(0.03, 0.08 * (1 + ar_relocate))
        w_room = max(0.25, 0.35 * (1 + ar_room))
        w_swap = max(0.05, 0.10 * (1 + ar_swap))
        w_cheaper = max(0.15, 0.25 * (1 + ar_cheaper))
        w_kempe = max(0.20, 0.30 * (1 + ar_kempe))
    else:
        # Late phase: pure exploitation, minimize low-acceptance moves
        w_relocate = max(0.02, 0.04 * (1 + ar_relocate))
        w_room = max(0.30, 0.40 * (1 + ar_room))
        w_swap = max(0.02, 0.05 * (1 + ar_swap))
        w_cheaper = max(0.20, 0.30 * (1 + ar_cheaper))
        w_kempe = max(0.25, 0.35 * (1 + ar_kempe))

    total_w = w_relocate + w_room + w_swap + w_cheaper + w_kempe
    if total_w <= 0:
        total_w = 1.0
        w_relocate = w_room = w_swap = w_cheaper = w_kempe = 0.2

    w_relocate /= total_w
    w_room /= total_w
    w_swap /= total_w
    w_cheaper /= total_w
    w_kempe /= total_w

    r = rng.random()
    if r < w_relocate:
        return op_relocate(st, rng)
    elif r < w_relocate + w_room:
        return op_room(st, rng)
    elif r < w_relocate + w_room + w_swap:
        return op_swap(st, rng)
    elif r < w_relocate + w_room + w_swap + w_cheaper:
        # Target events with high placement cost to reduce dominant S3_time_preference and S1_room_rank
        # Use lightweight sampling instead of expensive event_cost loops
        free = st.free
        if not free:
            return op_cheaper(st, rng, samples=15)
        
        # Sample a small subset to find high-cost events
        sample_size = min(5, len(free))
        best_k = None
        best_cost = -1
        
        for _ in range(sample_size):
            k = rng.choice(free)
            place = st.place[k]
            if place is not None:
                cost = st.ocost[k][place]
                if cost > best_cost:
                    best_cost = cost
                    best_k = k
        
        if best_k is not None and best_cost > 0:
            # Increase samples for targeted event to find a significantly better option
            return op_cheaper(st, rng, k=best_k, samples=15)
        else:
            return op_cheaper(st, rng, samples=15)
    else:
        # Kempe is the strongest structural mover; use it without targeting to explore global structure
        return op_kempe(st, rng)
