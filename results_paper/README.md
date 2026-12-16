# Results of the paper (round 2, release v1.0.1)

Outputs of experiments/run_all.sh as used in the paper. Term labels are Gregorian (2026-1 = first
term of the academic year starting June 2026). No logs and no names: instructors appear as codes only.

- evolve/        EoH design runs: every candidate program (candidates.jsonl, with prompts and replies),
                 populations per generation, validation, and the final design (best.py).
                 move_s* = free code; ops_s* = operator library (qwen3.8); ops_q25_s0, ops_gpt_s0 = other LLMs.
- llm4ad/        ReEvo, (1+1)-EPS (HillClimb) and MCTS-AHD with thinking off (the runs reported).
- llm4ad_think/  the same three methods with thinking on (side comparison).
- irace/         three irace runs: elites and the resulting heuristic.
- kempe/         check of the Kempe-move probability.
- evaluate/      all test runs: test20, test60, test240 (2026-1, 2026-2) and old60 (2017-1 .. 2019-2);
                 runs.csv has one row per run (heuristic, term, seed, objective, hard, evaluations, errors).
- cpsat/         CP-SAT solutions and lower bounds for the test terms.
- check_real/    violations of the faculty's own timetables under the model.

The tables and the figure of the paper are computed from evaluate/*/runs.csv.
