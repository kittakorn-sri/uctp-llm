# UCTP-CRRU: multi-year course timetables of a Thai faculty (coded)

Real course timetables of the Faculty of Digital Technology, Chiang Rai Rajabhat University, Thailand,
for 22 regular terms (first and second semester of academic years 2559–2569 in the Buddhist era,
i.e. 2016–2027 in the Common Era). The data were built from the faculty's timetable workbooks and are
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

- `term`: `T1-59` = first semester of academic year 2559; `T2-59` = second semester.
- `sec_id`: `<term>:<course code>:<section>`, e.g. `T1-69:CPE2210:AA`. Unique across the dataset.
- `day`: Thai weekday letter as used in the timetable: `จ` Mon, `อ` Tue, `พ` Wed, `ฤ` Thu, `ศ` Fri,
  `ส` Sat, `อา` Sun. Weekend meetings (5 rows) are flagged in `weekend` and are outside the problem.
- Periods: numbered 1–13 as in the timetable. Periods are 50 minutes up to 2568 and 60 minutes from
  2569 (`period_minutes`); in 2569 period 1 starts at 08:30. A meeting covers `p_start`…`p_end`
  inclusive.
- `program`: CPE computer engineering, CPE-NET computer engineering (network track), CS computer
  science, IT information technology, BC business computer, DTB digital technology for business, GD
  graphic design, DMT digital media technology, MAD media arts and design, AI artificial intelligence,
  EXT students of another faculty. Renamed curricula are mapped to one code.
- `cohort`: entry year (Buddhist era). `transfer`: transfer-programme group.
- Course titles are in Thai, as in the source.
- Empty cell = not given in the source.

## Tables (`processed/`)

| file | one row per | columns |
|---|---|---|
| `sections.csv` | section | term, sec_id, code, sec, title, credit_str (e.g. `3(2-2-5)`), credits, lecture_h, lab_h (hours per week), periods_per_week, max_students, n_instructors, external_lecturer (taught by a guest lecturer or another faculty), instructors (`;`-separated codes) |
| `section_groups.csv` | section × student group | term, sec_id, group_id (`<program>-<cohort>-<group_no>`), program, transfer, cohort, year_level, group_no, max_students |
| `section_instructors.csv` | section × instructor | term, sec_id, instr_id, share (equal split among the section's instructors) |
| `meetings.csv` | timetabled weekly meeting (the real timetable) | term, sec_id, meeting_no, day, p_start, p_end, n_periods, weekend, room, period_minutes |
| `ge_sections.csv` | general-education section taught by faculty instructors (no time slot in the faculty timetable) | term, code, sec, title, cohort_only, n_students, instructors, external_lecturer |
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

## Licence

Creative Commons Attribution 4.0 International (CC BY 4.0).
