# validation fitness 0.9536 (irace seed 0, configuration 173)
# components: move,ops
# fixed operator mix (kempe 0.339, cheaper 0.236, relocate 0.044, room 0.285, swap 0.095; cheaper samples 22)
# irace seed 0, configuration 173
def select_move(st, rng, ctx):
    r = rng.random()
    if r < 0.339258:
        return op_kempe(st, rng)
    if r < 0.575509:
        return op_cheaper(st, rng, samples=22)
    if r < 0.619495:
        return op_relocate(st, rng)
    if r < 0.90493:
        return op_room(st, rng)
    return op_swap(st, rng)
