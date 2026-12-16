# UCTP-CRRU: multi-year course timetables of a Thai faculty (coded)

Real course timetables of the Faculty of Digital Technology, Chiang Rai Rajabhat University, Thailand,
for 22 regular terms (first and second semester of the academic years 2016–2026; a Thai academic
year starts in June, so the last term, 2026-2, ends in March 2027). The data were built from the faculty's timetable workbooks and are
released with the faculty's permission.

Each term is one instance of a university course timetabling problem: place the weekly meetings of
every section into a day, a start period and a room, without clashes for instructors, student groups
and rooms. The real timetable of every term is included, so instances can be used both to test solvers
and to study how a real faculty timetable changes over the years.

## Privacy

- Instructors appear only as codes (`I001` …). A code is stable across all terms.
- Names, academic ranks, official workloads and free-text notes were removed. The name ↔ code map is
  kept by the authors and is not released.
- The data are **coded, not anonymous**: someone who already knows who taught a given course in a given
  term may be able to link that code to a person. Please do not attempt to re-identify instructors.
- No student-level data are included; student groups are cohorts (programme, entry year, group number).

## Layout

```
processed/   the timetable data (one CSV per table, UTF-8)
reference/   rooms.csv (rooms of building 49 with seat counts)
DATA.md      this file
LICENSE      CC BY 4.0
SHA256SUMS   checksums
```

## Keys and conventions

- `term`: `2026-1` = first semester of the academic year that starts in June 2026; `2026-2` = second
  semester. (The faculty's own labels use the Thai Buddhist-era year: 2026-1 is "T1-69", year 2569.)
- `sec_id`: `<term>:<course code>:<section>`, e.g. `2026-1:CPE2210:AA`. Unique across the dataset.
- `day`: `Mon` … `Fri`, `Sat`, `Sun`. Weekend meetings (5 rows) are flagged in `weekend` and are outside
  the problem.
- Periods: numbered 1–13 as in the timetable. Periods are 50 minutes up to 2025-2 and 60 minutes from
  2026-1 (`period_minutes`); from 2026-1 period 1 starts at 08:30. A meeting covers `p_start`…`p_end`
  inclusive.
- `program`: CPE computer engineering, CPE-NET computer engineering (network track), CS computer
  science, IT information technology, BC business computer, DTB digital technology for business, GD
  graphic design, DMT digital media technology, MAD media arts and design, AI artificial intelligence,
  EXT students of another faculty. Renamed curricula are mapped to one code.
- `cohort`: entry year (Gregorian). `transfer`: transfer-programme group.
- `room`: room numbers of building 49 as in the timetable (e.g. `4901`); the few rooms elsewhere on
  campus are given generic English names (`Bldg 101`, `Lecture room`, `Meeting room`, ...).
- All values are in English. Course titles (Thai in the source) are not included; courses are
  identified by their codes.
- Empty cell = not given in the source.

## Tables (`processed/`)

| file | one row per | columns |
|---|---|---|
| `sections.csv` | section | term, sec_id, code, sec, credit_str (e.g. `3(2-2-5)`), credits, lecture_h, lab_h (hours per week), periods_per_week, max_students, n_instructors, external_lecturer (taught by a guest lecturer or another faculty), instructors (`;`-separated codes) |
| `section_groups.csv` | section × student group | term, sec_id, group_id (`<program>-<cohort>-<group_no>`, e.g. `CPE-2023-1`), program, transfer, cohort, year_level, group_no, max_students |
| `section_instructors.csv` | section × instructor | term, sec_id, instr_id, share (equal split among the section's instructors) |
| `meetings.csv` | timetabled weekly meeting (the real timetable) | term, sec_id, meeting_no, day, p_start, p_end, n_periods, weekend, room, period_minutes |
| `ge_sections.csv` | general-education section taught by faculty instructors (no time slot in the faculty timetable) | term, code, sec, cohort_only, n_students, instructors, external_lecturer |
| `instructor_terms.csv` | instructor × term | term, instr_id, role: `top_admin` (dean, vice-president, director), `associate_admin` (associate dean, deputy director), `program_chair`, `lecturer` |
| `instructors.csv` | instructor | instr_id, first_term, last_term, n_terms |
| `rooms_observed.csv` | room string seen in the timetables | room, n_meetings, first_term, last_term |
| `term_summary.csv` | term | counts of sections, meetings, instructors, groups, rooms, GE sections; period_minutes |

`reference/rooms.csv`: room, type (`LAB` or `Lecture`), seats, floor, source. Rooms outside building 49
appear in `meetings.csv` but have no seat count.

## Size

22 terms; about 2,400 sections, 3,400 meetings, 66 instructor codes and 2,400 section–group links in
total; one term has roughly 90–130 sections.

## Constraints and objective

The hard and soft constraints, their weights and an independent checker are in the code repository
(`src/checker.py`, `src/config.py`). Defaults that a real faculty would supply (preferred rooms,
preferred times, unavailability) are learned only from the six terms before the term being solved.

## Citation

If you use the data, please cite the dataset (DOI on the Zenodo record) and the accompanying paper.

## Known issue: instructor codes

Codes I055/I065 and I053/I056 may each denote one instructor whose name was spelled in two ways in
the source timetables. The two codes of a pair never occur in the same term, so no instance (term)
is affected; merge them for analyses across terms.

## Licence

Creative Commons Attribution 4.0 International (CC BY 4.0).
