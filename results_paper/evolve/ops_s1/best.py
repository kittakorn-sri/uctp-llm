# train fitness 0.9872, validation fitness 0.9812 (candidate #1, gen 0)
# components: move,ops
# idea: Adaptive operator selection with a 70% preference for the high-impact 'room' and 'kempe' moves, 30% 'cheaper' greedy search, and a late-stage cooling bias toward 'cheaper' to exploit local structure while avoiding the low-acceptance 'relocate' and 'swap' operators.
def select_move(st, rng, ctx):
    progress = ctx.get('progress', 0.0)
    
    # Define operator weights.
    # Early: Balanced between structural (kempe), local (room), and greedy (cheaper).
    # Late: Shift more weight to 'cheaper' and 'room' as the search converges,
    #       avoiding destructive 'relocate' and 'swap' which have low acceptance/improvement ratio.
    if progress < 0.5:
        weights = {'room': 0.35, 'kempe': 0.35, 'cheaper': 0.30}
    else:
        weights = {'room': 0.40, 'kempe': 0.30, 'cheaper': 0.30}
    
    # Select operator
    r = rng.random()
    if r < weights['room']:
        return op_room(st, rng)
    elif r < weights['room'] + weights['kempe']:
        return op_kempe(st, rng)
    else:
        # Use 'cheaper' with a higher sample size for better local optimization
        # since it's a direct improvement move and costs are pre-computed in st.ocost.
        return op_cheaper(st, rng, samples=15)
