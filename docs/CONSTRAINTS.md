# Problem definition: constraints and objective

Each term is one instance. Every **event** (one weekly teaching block of a section, or of sections taught
together) gets a weekday, a start period and a room. Periods are numbered 1-13 (60 min from 2026-1, 08:30-21:30).

**Objective** (lower is better), used by every solver and every comparison:

    objective = 1000 x (number of hard violations) + weighted soft cost

Weights are in `uctp/config.py` (`SOFT_WEIGHTS`). They are defaults; the faculty decides.

## Hard constraints

| code | rule |
|---|---|
| H1 | every event is placed exactly once |
| H2 | a room holds one event at a time |
| H3 | an instructor teaches one event at a time (all co-teachers of an event) |
| H4 | a student group attends one event at a time |
| H5 | an event uses a room from its room set: the rooms the course used most in the 6 previous terms (P), or other rooms of the same type that can hold the class (B) |
| H6 | no teaching on Wednesday periods 8-12 (student activities) |
| H9 | two sessions of a section that were on different days in the real timetable stay on different days |
| H10 | sessions in rooms outside building 49 keep their real day, time and room (locked) |
| H12 | at most 11 periods a day for an instructor or a student group |

## Soft constraints

| code | penalty | default weight |
|---|---|---|
| S1 | room rank: position of the room in the course's ranked room list P; a backup room (B) costs \|P\| | 2 per step |
| S2 | students above the room's seats | 1 per student |
| S3 | instructor time preference learned from the 6 previous terms: 1 - share of terms taught in that slot | 1 per instructor-period |
| S5 | instructor periods above 8 in a day, squared | 10 |
| S8 | student-group periods above 8 in a day, squared; idle periods between a group's classes (lunch excluded) | 10; 2 per idle period |
| S11 | session covering the lunch period (period 5) | 5 |
| S12 | runs of more than 4 consecutive periods (instructor or group) | 5 per extra period |
| S13 | instructor teaching all five weekdays although the weekly load (<= 32 periods) fits in four | 20 |
| S14 | evening periods 10-13 | 3 per period |
| S15 | instructor teaching in a slot never used in the 6 previous terms although teaching in at least 4 of them (learned unavailability) | 30 per instructor-period |
| S16 | lab session (LAB room) before the lecture session (Lecture room) of a section with lecture and lab hours; same day allowed if the lecture comes first | 5 |

Learned defaults (P/B room sets, S3, S15) use only the 6 terms before the term being solved, never the
term itself. S16 was added in December 2026; results before that date (results/archive_v1/) use the
objective without S16.

## Implementations

The same objective is computed three times, and the three agree on every tested timetable:

- `uctp/evaluator.py`: incremental evaluator used by SA and by LLM-designed heuristics,
- `uctp/cpsat.py`: CP-SAT model (OR-Tools), which also gives a lower bound,
- `uctp/checker.py`: independent checker for any timetable, including the real ones.
