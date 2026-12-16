# validation fitness 0.9626 (irace seed 1, configuration 175)
# components: move,ops
# fixed operator mix (kempe 0.374, cheaper 0.246, relocate 0.080, room 0.244, swap 0.055; cheaper samples 25)
# irace seed 1, configuration 175
def select_move(st, rng, ctx):
    r = rng.random()
    if r < 0.37432:
        return op_kempe(st, rng)
    if r < 0.620157:
        return op_cheaper(st, rng, samples=25)
    if r < 0.700495:
        return op_relocate(st, rng)
    if r < 0.944971:
        return op_room(st, rng)
    return op_swap(st, rng)
