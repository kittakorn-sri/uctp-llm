"""A fixed mix of the 'ops' move operators as a select_move heuristic: the search space of the irace control.

Each call draws one operator with probability proportional to its weight; op_cheaper samples `k` options.
With the weights of Kempe SA (kempe 0.3, relocate 0.35, room 0.14, swap 0.21, cheaper 0) it is the same
heuristic as heuristics/baselines/kempe_ops.py, the starting point of the LLM 'ops' runs.
"""
from __future__ import annotations

NAMES = ("kempe", "cheaper", "relocate", "room", "swap")
KEMPE_SA = dict(kempe=0.3, cheaper=0.0, relocate=0.35, room=0.14, swap=0.21, k=10)


def make_code(kempe: float, cheaper: float, relocate: float, room: float, swap: float, k: int,
              note: str = "") -> str:
    w = [max(0.0, float(x)) for x in (kempe, cheaper, relocate, room, swap)]
    tot = sum(w)
    if tot <= 0:
        raise ValueError("all operator weights are zero")
    cum, acc = [], 0.0
    for x in w[:-1]:
        acc += x / tot
        cum.append(round(acc, 6))
    share = ", ".join(f"{n} {x / tot:.3f}" for n, x in zip(NAMES, w))
    return (f"# components: move,ops\n# fixed operator mix ({share}; cheaper samples {int(k)}){note}\n"
            "def select_move(st, rng, ctx):\n"
            "    r = rng.random()\n"
            f"    if r < {cum[0]}:\n        return op_kempe(st, rng)\n"
            f"    if r < {cum[1]}:\n        return op_cheaper(st, rng, samples={int(k)})\n"
            f"    if r < {cum[2]}:\n        return op_relocate(st, rng)\n"
            f"    if r < {cum[3]}:\n        return op_room(st, rng)\n"
            "    return op_swap(st, rng)\n")
