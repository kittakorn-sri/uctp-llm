"""Constraint checker for the faculty timetabling problem.

One function, `evaluate(inst, assign)`, scores any timetable in the same way, whether it was made by a
person (the real timetables) or by a solver. Constraint codes follow the problem-definition Doc.

    inst   = load_term("2026-1")            # data for one term (instance.py)
    assign = inst.meetings                 # real timetable, or a solver's output with the same columns:
                                           #   sec_id, day, p_start, p_end, room
    res    = evaluate(inst, assign)
    res.hard   -> {"H2_room_clash": 0, ...}       counts of violations
    res.soft   -> {"S5_instr_day_over8": 3, ...}  penalties (unweighted)
    res.violations  -> DataFrame, one row per violation (for inspection)
    res.per_instructor, res.per_group -> per-entity metrics

Constraints that need inputs the faculty has not supplied yet (room sets A_s, unavailability U_i,
preferences, locked set L, curriculum plans) are reported as None ("not checkable yet").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

import config as C

DAYS = C.WEEKDAYS


@dataclass
class Result:
    hard: dict = field(default_factory=dict)
    soft: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    violations: pd.DataFrame = None
    per_instructor: pd.DataFrame = None
    per_group: pd.DataFrame = None


# ----------------------------------------------------------------- building blocks
def make_units(assign: pd.DataFrame) -> pd.DataFrame:
    """A unit = one block of time in one room. Sections meeting at the same day/periods/room are taught
    together (merged sections) and count as one unit, as in the Doc (H2, H3)."""
    a = assign[assign.day.isin(DAYS)].copy()
    a["room_key"] = a.room.fillna("").astype(str)
    a.loc[a.room_key == "", "room_key"] = "?" + a.sec_id     # no room given: never merge across sections
    keys = ["day", "p_start", "p_end", "room_key"]
    a["unit"] = a.groupby(keys, sort=False).ngroup()
    return a


def overlaps(a1, a2, b1, b2) -> bool:
    return a1 <= b2 and b1 <= a2


def clashes(entity_units: pd.DataFrame, entity_col: str, kind: str, term: str) -> list[dict]:
    """Pairs of different units of one entity (room/instructor/group) that overlap in time."""
    out = []
    for (ent, day), g in entity_units.groupby([entity_col, "day"]):
        u = g.drop_duplicates("unit")[["unit", "p_start", "p_end"]].sort_values("p_start").values.tolist()
        for i in range(len(u)):
            for j in range(i + 1, len(u)):
                if u[j][1] > u[i][2]:
                    break
                if overlaps(u[i][1], u[i][2], u[j][1], u[j][2]):
                    secs = sorted(set(g[g.unit.isin([u[i][0], u[j][0]])].sec_id))
                    out.append(dict(term=term, constraint=kind, entity=ent, day=day,
                                    periods=f"{max(u[i][1], u[j][1])}-{min(u[i][2], u[j][2])}",
                                    sec_ids=";".join(secs)))
    return out


def day_periods(entity_units: pd.DataFrame, entity_col: str) -> pd.DataFrame:
    """Entity x day -> set of occupied periods (union over units)."""
    rows = []
    for (ent, day), g in entity_units.drop_duplicates([entity_col, "unit"]).groupby([entity_col, "day"]):
        ps = set()
        for s, e in zip(g.p_start, g.p_end):
            ps.update(range(int(s), int(e) + 1))
        rows.append((ent, day, frozenset(ps)))
    return pd.DataFrame(rows, columns=[entity_col, "day", "periods"])


def max_run(ps) -> int:
    best = cur = 0
    for p in range(1, C.N_PERIODS + 1):
        cur = cur + 1 if p in ps else 0
        best = max(best, cur)
    return best


def runs_over(ps, limit) -> int:
    """Periods beyond `limit` in every run of consecutive occupied periods."""
    tot = cur = 0
    for p in range(1, C.N_PERIODS + 2):
        if p in ps:
            cur += 1
        else:
            tot += max(0, cur - limit)
            cur = 0
    return tot


def gaps(ps) -> int:
    """Idle periods between the first and last class of a day (the lunch period is not a gap)."""
    if not ps:
        return 0
    return sum(1 for p in range(min(ps), max(ps) + 1) if p not in ps and p != C.LUNCH_PERIOD)


def free_blocks(day_sets: dict, block=C.GE_BLOCK) -> int:
    """Non-overlapping free blocks of `block` consecutive periods in the GE window, over the week."""
    n = 0
    for d in DAYS:
        busy = day_sets.get(d, frozenset())
        cur = 0
        for p in C.GE_PERIODS:
            free = p not in busy and (d, p) not in C.CLOSED_SLOTS
            cur = cur + 1 if free else 0
            if cur == block:
                n += 1
                cur = 0
    return n


def balance_excess(per_day: list[int]) -> float:
    """Variance of daily periods minus the variance of the most even spread of the same total over 5 days."""
    tot = sum(per_day)
    base, extra = divmod(tot, len(DAYS))
    even = [base + 1] * extra + [base] * (len(DAYS) - extra)
    var = lambda xs: sum((x - tot / len(DAYS)) ** 2 for x in xs) / len(DAYS)  # noqa: E731
    return round(var(per_day) - var(even), 3)


# ----------------------------------------------------------------- main evaluation
def evaluate(inst, assign: pd.DataFrame) -> Result:
    term = inst.term
    res = Result()
    viol = []
    weekend = assign[~assign.day.isin(DAYS)]
    u = make_units(assign)
    secs = inst.sections.set_index("sec_id")

    # ---- H1: every section of the term placed with the number of periods it needs.
    # Requirement = periods in the real timetable (the credit code is often not what is taught,
    # e.g. 3(3-0-6) taught as 2+2 periods); a credit/real mismatch is reported as information only.
    def periods_by_sec(df):
        d = df[df.day.isin(DAYS)].drop_duplicates(["sec_id", "day", "p_start", "p_end"])
        return (d.p_end - d.p_start + 1).groupby(d.sec_id).sum()
    req = periods_by_sec(inst.meetings)
    got = periods_by_sec(assign).reindex(req.index).fillna(0)
    bad = got[got != req]
    for sid, n in bad.items():
        viol.append(dict(term=term, constraint="H1_periods_missing", entity=sid, day="",
                         periods=f"{int(n)} placed vs {int(req[sid])} required", sec_ids=sid))
    res.hard["H1_periods_missing"] = len(bad)
    cred = (secs.lecture_h.fillna(0) + secs.lab_h.fillna(0)).reindex(req.index)
    res.info["credit_vs_real_periods_mismatch"] = int(((cred > 0) & (cred != req)).sum())

    # ---- H2: room clash (partial overlaps between different units in one room)
    ru = u[~u.room_key.str.startswith("?")]
    v = clashes(ru, "room_key", "H2_room_clash", term)
    viol += v
    res.hard["H2_room_clash"] = len(v)

    # ---- H3: instructor clash
    iu = u.merge(inst.teach[["sec_id", "instr_id"]], on="sec_id")
    v = clashes(iu, "instr_id", "H3_instructor_clash", term)
    viol += v
    res.hard["H3_instructor_clash"] = len(v)

    # ---- H4: student-group clash (all courses; electives cannot be told apart without curriculum plans)
    gu = u.merge(inst.groups[["sec_id", "group_id", "program", "year_level"]], on="sec_id")
    gu = gu[~gu.program.isin(["EXT", ""]) & gu.program.notna()]
    v = clashes(gu, "group_id", "H4_group_clash", term)
    viol += v
    res.hard["H4_group_clash"] = len(v)

    # ---- H5, H7, H9, H10: need faculty inputs
    for k in ("H7_instructor_unavailable", "H9_pattern", "H10_locked"):
        res.hard[k] = None

    # ---- H6: closed slots (Wednesday 8-12)
    h6 = u.drop_duplicates("unit")
    h6 = h6[[any((d, p) in C.CLOSED_SLOTS for p in range(s, e + 1))
             for d, s, e in zip(h6.day, h6.p_start, h6.p_end)]]
    for _, r in h6.iterrows():
        viol.append(dict(term=term, constraint="H6_closed_slot", entity=r.room_key, day=r.day,
                         periods=f"{r.p_start}-{r.p_end}", sec_ids=";".join(sorted(set(u[u.unit == r.unit].sec_id)))))
    res.hard["H6_closed_slot"] = len(h6)

    # ---- H8: needs capmax(r) from programme chairs; report seats only (S2)
    res.hard["H8_over_capmax"] = None

    # ---- per-day loads
    idp = day_periods(iu, "instr_id")
    gdp = day_periods(gu, "group_id")
    for df in (idp, gdp):
        df["n"] = df.periods.map(len)
        df["run"] = df.periods.map(max_run)

    # ---- H12: more than 11 periods a day
    for df, col, who in ((idp, "instr_id", "instructor"), (gdp, "group_id", "group")):
        over = df[df.n > C.MAX_PERIODS_PER_DAY]
        for _, r in over.iterrows():
            viol.append(dict(term=term, constraint=f"H12_{who}_day_over11", entity=r[col], day=r.day,
                             periods=str(r.n), sec_ids=""))
        res.hard[f"H12_{who}_day_over11"] = len(over)

    # ---- soft constraints
    res.soft["S1_room_rank"] = None
    seats = inst.rooms.set_index("room").seats
    uu = u.drop_duplicates(["sec_id", "unit"]).copy()
    unit_n = uu.merge(secs[["max_students"]], left_on="sec_id", right_index=True).groupby("unit").agg(
        n=("max_students", "sum"), room=("room_key", "first"))
    unit_n["seats"] = unit_n.room.map(seats)
    known = unit_n.dropna(subset=["seats", "n"])
    res.soft["S2_over_seats"] = int((known.n - known.seats).clip(lower=0).sum())
    res.info["S2_units_over_seats"] = int((known.n > known.seats).sum())
    res.info["S2_units_with_seat_data"] = len(known)
    res.info["units_room_without_seat_data"] = int(unit_n.seats.isna().sum())
    # S1 room rank and H5 room set (learned room sets P_s/B_s; rooms outside the faculty are locked, skipped)
    faculty_rooms = set(inst.rooms.room)
    s1, h5 = 0, 0
    for unit, g in uu.groupby("unit"):
        room = g.room_key.iloc[0]
        if room not in faculty_rooms:
            continue
        n = float(secs.max_students.reindex(g.sec_id).fillna(0).sum())
        P, B = inst.room_sets(list(g.sec_id), n)
        if room in P:
            s1 += P.index(room)
        elif room in B:
            s1 += len(P)
        else:
            h5 += 1
            viol.append(dict(term=term, constraint="H5_room_not_in_set", entity=room, day=g.day.iloc[0],
                             periods=f"{g.p_start.iloc[0]}-{g.p_end.iloc[0]}", sec_ids=";".join(sorted(g.sec_id))))
    res.soft["S1_room_rank"] = s1
    res.hard["H5_room_not_in_set"] = h5

    # S3 time preference and S15 learned unavailability (instructor-periods)
    L = inst.learned
    if L is not None and L.history_terms:
        s3, s15 = 0.0, 0
        for r in iu.drop_duplicates(["instr_id", "unit"]).itertuples():
            if r.instr_id not in L.known_instructors:
                continue
            un = L.unavailable.get(r.instr_id, set())
            for t in range(int(r.p_start), int(r.p_end) + 1):
                s3 += 1 - L.pref.get((r.instr_id, r.day, t), 0)
                s15 += (r.day, t) in un
        res.soft["S3_time_preference"] = round(s3, 2)
        res.soft["S15_learned_unavailable"] = s15
    else:
        res.soft["S3_time_preference"] = None
        res.soft["S15_learned_unavailable"] = None
    for k in ("S4_pattern_rank", "S6_retake_clash", "S7_elective_clash", "S9_change"):
        res.soft[k] = None

    # S16: sections with lecture and lab hours: a session in a LAB room before a session in a Lecture room
    from events import lab_before_lecture
    rtype = inst.rooms.set_index("room").type
    ll = secs[(secs.lecture_h.fillna(0) > 0) & (secs.lab_h.fillna(0) > 0)].index
    s16 = 0
    for sid, g in uu[uu.sec_id.isin(ll)].groupby("sec_id"):
        ms = g[["day", "p_start", "room_key"]].values.tolist()
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = ms[i], ms[j]
                if lab_before_lecture(a[0], int(a[1]), rtype.get(a[2]), b[0], int(b[1]), rtype.get(b[2])):
                    s16 += 1
                    viol.append(dict(term=term, constraint="S16_lecture_before_lab", entity=sid, day=f"{a[0]}/{b[0]}",
                                     periods=f"{a[1]}/{b[1]}", sec_ids=sid))
    res.soft["S16_lecture_before_lab"] = s16

    # instructor-level metrics (S5, S12, S13, S10a)
    loads = (iu.drop_duplicates(["instr_id", "unit"]).assign(n=lambda d: d.p_end - d.p_start + 1)
             .merge(inst.teach[["sec_id", "instr_id", "share"]], on=["sec_id", "instr_id"]))
    hours = loads.groupby("instr_id").apply(lambda g: (g.n * g.share).sum(), include_groups=False)
    roles = inst.instr_terms.set_index("instr_id")
    rows = []
    for i, g in idp.groupby("instr_id"):
        per_day = [len(g[g.day == d].periods.iloc[0]) if (g.day == d).any() else 0 for d in DAYS]
        sets = dict(zip(g.day, g.periods))
        tot = sum(per_day)
        role = roles.role.get(i, "lecturer") if i in roles.index else "lecturer"
        target = C.GE_TARGET_HOURS.get(role, 17)
        h = float(hours.get(i, 0.0))
        n_ge = 0 if target == 0 else math.ceil(max(0.0, target - h) / C.GE_BLOCK)
        fb = free_blocks(sets)
        rows.append(dict(term=term, instr_id=i, role=role, periods=tot, hours_shared=round(h, 2),
                         days=sum(1 for x in per_day if x), max_day=max(per_day),
                         S5_over8=sum(max(0, x - C.SOFT_DAY_LIMIT) ** 2 for x in per_day),
                         S5_balance=balance_excess(per_day),
                         S12_over4=sum(runs_over(s, C.CONSECUTIVE_LIMIT) for s in sets.values()),
                         S13_no_free_day=int(sum(1 for x in per_day if x) == 5 and tot <= C.FREE_DAY_LOAD_LIMIT),
                         ge_target=target, ge_n_expected=n_ge, ge_free_blocks=fb,
                         S10a_short=max(0, n_ge - fb)))
    PI = pd.DataFrame(rows)
    res.per_instructor = PI
    res.soft["S5_instr_day_over8"] = int(PI.S5_over8.sum()) if len(PI) else 0
    res.soft["S5_instr_balance"] = round(float(PI.S5_balance.sum()), 2) if len(PI) else 0
    res.soft["S12_instr_consecutive"] = int(PI.S12_over4.sum()) if len(PI) else 0
    res.soft["S13_no_free_day"] = int(PI.S13_no_free_day.sum()) if len(PI) else 0
    res.soft["S10a_instr_ge_short"] = int(PI.S10a_short.sum()) if len(PI) else 0
    # faculty level: usable blocks vs GE sections the faculty actually received that term
    g_exp = inst.ge_count
    usable = int(PI.apply(lambda r: min(r.ge_free_blocks, r.ge_n_expected), axis=1).sum()) if len(PI) else 0
    res.soft["S10a_faculty_ge_short"] = max(0, g_exp - usable)
    res.info["GE_sections_actual"] = g_exp
    res.info["GE_usable_blocks"] = usable

    # group-level metrics (S8, S12, S10b)
    rows = []
    ylev = inst.groups.drop_duplicates("group_id").set_index("group_id").year_level
    for gid, g in gdp.groupby("group_id"):
        sets = dict(zip(g.day, g.periods))
        per_day = [len(sets.get(d, ())) for d in DAYS]
        yl = ylev.get(gid)
        fb = free_blocks(sets)
        need = C.GROUP_GE_MIN_BLOCKS if (pd.notna(yl) and int(yl) in C.GROUP_GE_YEAR_LEVELS) else 0
        rows.append(dict(term=term, group_id=gid, year_level=yl, periods=sum(per_day),
                         days=sum(1 for x in per_day if x), max_day=max(per_day),
                         S8_over8=sum(max(0, x - C.SOFT_DAY_LIMIT) ** 2 for x in per_day),
                         S8_gaps=sum(gaps(s) for s in sets.values()),
                         S12_over4=sum(runs_over(s, C.CONSECUTIVE_LIMIT) for s in sets.values()),
                         ge_free_blocks=fb, S10b_short=max(0, need - fb)))
    PG = pd.DataFrame(rows)
    res.per_group = PG
    res.soft["S8_group_day_over8"] = int(PG.S8_over8.sum()) if len(PG) else 0
    res.soft["S8_group_gaps"] = int(PG.S8_gaps.sum()) if len(PG) else 0
    res.soft["S12_group_consecutive"] = int(PG.S12_over4.sum()) if len(PG) else 0
    res.soft["S10b_group_ge_short"] = int(PG.S10b_short.sum()) if len(PG) else 0

    # S11 lunch period and S14 evening periods, counted per unit
    uniq = u.drop_duplicates("unit")
    res.soft["S11_lunch_periods"] = int(sum(s <= C.LUNCH_PERIOD <= e for s, e in zip(uniq.p_start, uniq.p_end)))
    res.soft["S14_evening_periods"] = int(sum(len(set(range(s, e + 1)) & set(C.EVENING_PERIODS))
                                              for s, e in zip(uniq.p_start, uniq.p_end)))

    # information
    mu = u.groupby("unit").agg(n_sec=("sec_id", "nunique"), codes=("sec_id", lambda s: len({x.split(":")[1] for x in s})))
    res.info.update(units=len(mu), merged_units=int((mu.n_sec > 1).sum()),
                    merged_across_codes=int((mu.codes > 1).sum()), weekend_meetings_ignored=len(weekend))
    res.violations = pd.DataFrame(viol, columns=["term", "constraint", "entity", "day", "periods", "sec_ids"])
    return res


def weighted_soft(res: Result, weights: dict = None) -> float:
    """Weighted sum of the soft penalties that are checkable (the solvers' objective)."""
    w = weights or C.SOFT_WEIGHTS
    return float(sum(w[k] * (res.soft.get(k) or 0) for k in w))


def hard_total(res: Result) -> int:
    return int(sum(v for v in res.hard.values() if v))
