# train fitness 0.984, validation fitness 0.9858 (candidate #70, gen 5)
# components: move,ops
# idea: Idea: Adjust the probabilities and sample sizes of the operators to balance exploration and exploitation more effectively, focusing on leveraging `op_cheaper` and `op_kempe` to improve solution quality while maintaining a high acceptance rate.
def select_move(st, rng, ctx):
    if rng.random() < 0.4:  # Increase probability of kempe for structural changes
        return op_kempe(st, rng)
    r = rng.random()
    if r < 0.5:  # Increase probability of cheaper for better placements
        return op_cheaper(st, rng, samples=15)  # Increase samples for better exploration
    if r < 0.7:  # Decrease probability of relocate to reduce random moves
        return op_relocate(st, rng)
    return op_room(st, rng)  # Keep room operator to explore different rooms
