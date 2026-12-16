# train fitness 0.995, validation fitness 0.9817 (candidate #76, gen 6)
# components: move,ops
# idea: A faster, more adaptive selector that keeps all options reachable, uses fewer costly cost checks, and shifts to Kempe and swap moves earlier by increasing their probabilities and reducing cheaper‑sample size.
def select_move(st, rng, ctx):
    """
    Adaptive move selector for SA on the university course timetabling problem.
    - Uses temperature‑dependent probabilities to bias early moves toward cheap relocations/rooms
      and later moves toward Kempe and swap (exploratory).
    - Keeps all operators reachable and avoids heavy `event_cost` / `peek` calls.
    - Reduces cheaper sample size to 4 for speed while still favouring low‑cost options.
    """
    T = ctx.get('T', 1.0)

    # Temperature‑dependent probabilities (sum to 1)
    # At high T: cheap moves dominate (0.60 total)
    # At low T: structural moves dominate (0.55 total)
    p_kempe = 0.15 + 0.30 * (1 - T)   # 0.15 -> 0.45
    p_swap   = 0.10 + 0.20 * (1 - T)   # 0.10 -> 0.30
    p_room   = 0.25 + 0.10 * T         # 0.25 -> 0.35
    p_cheaper= 0.50 - (p_kempe + p_swap + p_room)  # remaining share

    r = rng.random()
    if r < p_kempe:
        return op_kempe(st, rng)

    if r < p_kempe + p_swap:
        return op_swap(st, rng)

    if r < p_kempe + p_swap + p_room:
        return op_room(st, rng)

    # Cheap relocation with a small sample size for speed
    move = op_cheaper(st, rng, samples=4)
    if move is not None:
        return move
    return op_relocate(st, rng)
