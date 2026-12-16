# train fitness 0.9687, validation fitness 0.9884 (candidate #77, gen 6)
# components: move,ops
# idea: Adaptively re-weight operators toward the high-yield room and kempe moves while suppressing wasteful relocate/swap as temperature drops, and inject a light look-ahead via op_cheaper only when it promises a drop, all while keeping per-call overhead near baseline by caching a high-cost target and using modest sample sizes.
def select_move(st, rng, ctx):
    if not st.free:
        return None

    progress = ctx.get('progress', 0.0)
    T = ctx.get('T', 1.0)
    stats = ctx.get('op_stats', {})

    # --- Adaptive weights: push harder toward room/kempe late, keep relocate/swap minimal ---
    # Baseline: relocate 38%, kempe 32%, room 15%, swap 14%
    # Heuristic-1 final: kempe 37%, room 33%, relocate 22%, cheaper 4%, swap 3%
    # Room acceptance ~19% and improvement share ~59% => strongest per-move signal.
    # Kempe acceptance ~2% but improvement share ~18-30% => valuable structural moves.
    # Relocate acceptance ~1% and improvement share ~8-16% => weakest.
    # We want to shift more mass to room/kempe than baseline, but not as aggressively as
    # heuristic-1 (which cost 4% extra CPU). Keep relocate/swap low but non-zero for exploration.

    late_boost = progress  # 0..1

    # Historical effectiveness from stats (improving / tried)
    def _eff(name):
        s = stats.get(name, [0, 0, 0, 0])
        if s[0] < 5:
            return 0.0
        return s[2] / s[0]

    room_eff = _eff('room')
    kempe_eff = _eff('kempe')
    reloc_eff = _eff('relocate')
    swap_eff = _eff('swap')

    # Base weights tuned between baseline and heuristic-1, with mild stat-driven nudges
    w_room = 0.25 + late_boost * 0.20 + (0.05 if room_eff > 0.10 else 0.0)
    w_kempe = 0.30 + late_boost * 0.15 + (0.05 if kempe_eff > 0.08 else 0.0)
    w_relocate = max(0.02, 0.22 - late_boost * 0.35 - (0.03 if reloc_eff < 0.02 else 0.0))
    w_swap = max(0.01, 0.06 - late_boost * 0.10 - (0.02 if swap_eff < 0.02 else 0.0))
    w_cheaper = 0.10 + late_boost * 0.05

    total = w_room + w_kempe + w_relocate + w_swap + w_cheaper
    r = rng.random() * total

    # --- Cheap target cache: occasionally sample a few events, pick highest current placement cost ---
    # Update with low probability to keep overhead minimal (~1 ocost read per ~40 calls)
    if '_tgt' not in ctx or rng.random() < 0.03:
        n = min(4, len(st.free))
        best_k = None
        best_c = -1
        for _ in range(n):
            k = st.free[rng.randrange(len(st.free))]
            if st.place[k] is not None:
                c = st.ocost[k][st.place[k]]
                if c > best_c:
                    best_c = c
                    best_k = k
        ctx['_tgt'] = best_k if best_c > 0 else None

    tgt = ctx.get('_tgt')

    # --- Dispatch operator ---
    if r < w_relocate:
        if tgt and rng.random() < 0.55:
            m = op_relocate(st, rng, k=tgt)
            if m:
                return m
        return op_relocate(st, rng)
    r -= w_relocate

    if r < w_room:
        if tgt and rng.random() < 0.65:
            m = op_room(st, rng, k=tgt)
            if m:
                return m
        return op_room(st, rng)
    r -= w_room

    if r < w_kempe:
        return op_kempe(st, rng)
    r -= w_kempe

    if r < w_swap:
        return op_swap(st, rng)
    r -= w_swap

    # cheaper: small sample to bound cost; only return if it found something cheaper
    if tgt:
        m = op_cheaper(st, rng, k=tgt, samples=8)
        if m:
            return m
    return op_cheaper(st, rng, samples=8)
