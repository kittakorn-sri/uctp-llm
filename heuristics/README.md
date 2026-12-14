# Hand-designed heuristics

Plain Python files with `select_move(st, rng, ctx)` (see `uctp/heuristic_api.py`), for
`scripts/evaluate.py --files ...` and `scripts/quickstart.py --files ...`.

| file | what |
|---|---|
| baselines/kempe_sa.py | SA moves plus Kempe-chain moves (P_KEMPE = 0.3, `config.P_KEMPE`), written as plain code |
| baselines/kempe_ops.py | the same heuristic written with the operator library: reference of the 'ops' design and start of irace |
| baselines/kempe_costmove.py | Kempe SA plus 20% cost-guided relocation (best of 10 options by placement cost) |
| ablation/human_best{2,4,10}.py | plain SA with its random relocation replaced by the cheapest of k random options |

Plain SA itself is `BASELINE_CODE` in `uctp/heuristic_api.py`. The heuristics designed by the LLMs and by
irace are written by the experiments to `results/evolve/`, `results/llm4ad/` and `results/irace/`.
