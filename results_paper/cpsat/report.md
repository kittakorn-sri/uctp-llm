# Phase 3: CP-SAT baseline vs the real timetable

Time limit 1800.0 s per term, 16 workers, seed 0. Weights: {'S2_over_seats': 1, 'S5_instr_day_over8': 10, 'S8_group_day_over8': 10, 'S8_group_gaps': 2, 'S11_lunch_periods': 5, 'S12_instr_consecutive': 5, 'S12_group_consecutive': 5, 'S13_no_free_day': 20, 'S14_evening_periods': 3, 'S1_room_rank': 2, 'S3_time_preference': 1, 'S15_learned_unavailable': 30, 'S16_lecture_before_lab': 5}

| term | cpsat_status | cpsat_seconds | real_hard | cpsat_hard | real_weighted_soft | cpsat_weighted_soft |
|---|---|---|---|---|---|---|
| 2026-1 | FEASIBLE | 1801.4 | 8 | 0 | 1853.85 | 246.05 |
| 2026-2 | FEASIBLE | 1801.3 | 12 | 0 | 1728.67 | 345.62 |

## Soft terms (unweighted)

| term | cpsat_S11_lunch_periods | real_S11_lunch_periods | cpsat_S12_group_consecutive | real_S12_group_consecutive | cpsat_S12_instr_consecutive | real_S12_instr_consecutive | cpsat_S13_no_free_day | real_S13_no_free_day | cpsat_S14_evening_periods | real_S14_evening_periods | cpsat_S15_learned_unavailable | real_S15_learned_unavailable | cpsat_S16_lecture_before_lab | real_S16_lecture_before_lab | cpsat_S1_room_rank | real_S1_room_rank | cpsat_S2_over_seats | real_S2_over_seats | cpsat_S3_time_preference | real_S3_time_preference | cpsat_S5_instr_day_over8 | real_S5_instr_day_over8 | cpsat_S8_group_day_over8 | real_S8_group_day_over8 | cpsat_S8_group_gaps | real_S8_group_gaps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-1 | 0 | 0 | 0 | 4 | 0 | 10 | 0 | 5 | 4 | 15 | 1 | 31 | 0 | 0 | 26 | 102 | 14 | 154 | 138.05 | 182.85 | 0 | 8 | 0 | 0 | 0 | 44 |
| 2026-2 | 0 | 1 | 2 | 6 | 0 | 11 | 0 | 6 | 2 | 19 | 4 | 24 | 0 | 0 | 40 | 98 | 1 | 204 | 126.62 | 173.67 | 0 | 8 | 0 | 0 | 1 | 44 |
