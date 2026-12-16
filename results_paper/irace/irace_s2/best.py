# validation fitness 0.981 (irace seed 2, configuration 176)
# components: move,ops
# fixed operator mix (kempe 0.234, cheaper 0.281, relocate 0.220, room 0.126, swap 0.140; cheaper samples 14)
# irace seed 2, configuration 176
def select_move(st, rng, ctx):
    r = rng.random()
    if r < 0.233762:
        return op_kempe(st, rng)
    if r < 0.514699:
        return op_cheaper(st, rng, samples=14)
    if r < 0.734602:
        return op_relocate(st, rng)
    if r < 0.860157:
        return op_room(st, rng)
    return op_swap(st, rng)
