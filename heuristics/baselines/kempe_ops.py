# components: move
# Kempe SA (P_KEMPE = 0.3) written with the operator library: the same moves as kempe_best.py, so its
# per-operator statistics can be shown to the LLM. Baseline of the 'ops' runs.
def select_move(st, rng, ctx):
    if rng.random() < 0.3:
        return op_kempe(st, rng)
    r = rng.random()
    if r < 0.5:
        return op_relocate(st, rng)
    if r < 0.7:
        return op_room(st, rng)
    return op_swap(st, rng)
