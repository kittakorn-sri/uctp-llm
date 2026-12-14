"""Baseline: CP-SAT model of the timetabling problem (OR-Tools).

Hard constraints modelled: H1 (every event placed once), H2 (room), H3 (instructor, all co-teachers),
H4 (student group, all courses), H6 (closed Wednesday slots), H9 (sessions of a section on different days
when they were so in the real timetable), H10 (locked events), H12 (<= 11 periods a day).
Soft constraints in the objective (weights in config.SOFT_WEIGHTS): S1, S2, S3, S5 (>8 a day, squared), S8
(>8 a day squared, gaps), S11, S12, S13, S14, S15, S16 (lecture session before the lab session).

Where locked events alone already break a hard constraint (they come from the real timetable), the
capacity there is raised to what the locked events use, so the model stays feasible.
"""
from __future__ import annotations

import time
from collections import defaultdict

from ortools.sat.python import cp_model

import config as C
from events import Event, lecture_lab_pairs, section_day_rules


def solve(events: list[Event], seats: dict, learned=None, time_limit=None, workers=None, seed=0, hint=False, log=False,
          params=None):
    """hint: True = the real timetable, or a dict eid -> (day, start, room) (e.g. the current LNS solution)."""
    m = cp_model.CpModel()
    W = C.SOFT_WEIGHTS
    SCALE = 10                                 # objective in tenths (S3 is fractional)
    L = learned
    D, P = C.WEEKDAYS, range(1, C.N_PERIODS + 1)
    x = {}                                    # (eid, d, p, r) -> BoolVar
    cover = defaultdict(lambda: defaultdict(list))   # eid -> (d, t) -> [vars or 1]
    room_cover = defaultdict(list)            # (r, d, t) -> [vars]
    fixed_room = defaultdict(int)
    obj = []

    for e in events:
        if e.locked:
            (d, p), r = e.allowed_starts[0], e.allowed_rooms[0]
            for t in range(p, p + e.length):
                cover[e.eid][(d, t)].append(1)
                if r:
                    fixed_room[(r, d, t)] += 1
            continue
        vs = []
        for (d, p) in e.allowed_starts:
            for r in e.allowed_rooms:
                v = m.NewBoolVar(f"x{e.eid}_{d}{p}_{r}")
                x[(e.eid, d, p, r)] = v
                vs.append(v)
                for t in range(p, p + e.length):
                    cover[e.eid][(d, t)].append(v)
                    room_cover[(r, d, t)].append(v)
                # per-placement penalties
                cost = W["S2_over_seats"] * max(0, int(e.n_students - seats.get(r, 1e9)))
                if p <= C.LUNCH_PERIOD <= p + e.length - 1:
                    cost += W["S11_lunch_periods"]
                cost += W["S14_evening_periods"] * len(set(range(p, p + e.length)) & set(C.EVENING_PERIODS))
                cost += W["S1_room_rank"] * (e.P.index(r) if r in e.P else len(e.P))
                if L is not None and L.history_terms:
                    for i in e.instructors:
                        if i not in L.known_instructors:
                            continue
                        un = L.unavailable.get(i, set())
                        for t in range(p, p + e.length):
                            cost += W["S3_time_preference"] * (1 - L.pref.get((i, d, t), 0))
                            cost += W["S15_learned_unavailable"] * ((d, t) in un)
                c = int(round(SCALE * cost))
                if c:
                    obj.append(c * v)
                if hint and (d, p, r) == (hint.get(e.eid) if isinstance(hint, dict)
                                           else (e.real_day, e.real_start, e.real_room)):
                    m.AddHint(v, 1)
                elif isinstance(hint, dict):
                    m.AddHint(v, 0)                   # complete hint: CP-SAT can start from it at once
        m.AddExactlyOne(vs)                                                   # H1

    # H2 rooms
    for key, vs in room_cover.items():
        m.Add(sum(vs) <= max(1, fixed_room.get(key, 0)) - fixed_room.get(key, 0))

    def entity_occupancy(members: dict):
        """members[entity] = list of events -> occ[(entity, d, t)] linear expr, with H3/H4 and H12."""
        occ = {}
        for ent, evs in members.items():
            for d in D:
                for t in P:
                    terms = [v for e in evs for v in cover[e.eid].get((d, t), [])]
                    if not terms:
                        continue
                    const = sum(1 for v in terms if isinstance(v, int))
                    var = [v for v in terms if not isinstance(v, int)]
                    cap = max(1, const)
                    if var:
                        m.Add(sum(var) + const <= cap)                         # H3 / H4
                    occ[(ent, d, t)] = sum(var) + const
        return occ

    instr_members, group_members = defaultdict(list), defaultdict(list)
    for e in events:
        for i in e.instructors:
            instr_members[i].append(e)
        for g in e.groups:
            group_members[g].append(e)
    occ_i = entity_occupancy(instr_members)
    occ_g = entity_occupancy(group_members)

    def day_terms(occ, ent, d):
        return [occ[(ent, d, t)] for t in P if (ent, d, t) in occ]

    def add_day_load_and_runs(occ, members, w_over, w_run):
        for ent in members:
            for d in D:
                ts = day_terms(occ, ent, d)
                if not ts:
                    continue
                load = sum(ts)
                m.Add(load <= C.MAX_PERIODS_PER_DAY)                           # H12 (soft cap 11)
                over = m.NewIntVar(0, C.N_PERIODS, f"ov_{ent}_{d}")
                m.Add(over >= load - C.SOFT_DAY_LIMIT)
                sq = m.NewIntVar(0, C.N_PERIODS ** 2, f"sq_{ent}_{d}")
                m.AddMultiplicationEquality(sq, [over, over])
                obj.append(SCALE * w_over * sq)
                # S12: every window of 5 consecutive occupied periods = one period beyond 4
                for t0 in range(1, C.N_PERIODS - C.CONSECUTIVE_LIMIT + 1):
                    win = [occ[(ent, d, t)] for t in range(t0, t0 + C.CONSECUTIVE_LIMIT + 1) if (ent, d, t) in occ]
                    if len(win) == C.CONSECUTIVE_LIMIT + 1:
                        b = m.NewBoolVar("")
                        m.Add(sum(win) - C.CONSECUTIVE_LIMIT <= b)
                        obj.append(SCALE * w_run * b)

    add_day_load_and_runs(occ_i, instr_members, W["S5_instr_day_over8"], W["S12_instr_consecutive"])
    add_day_load_and_runs(occ_g, group_members, W["S8_group_day_over8"], W["S12_group_consecutive"])

    # S13: instructor teaching all 5 days although the load fits in 4 days of <= 8 periods
    for i, evs in instr_members.items():
        load = sum(e.length for e in evs)
        if load > C.FREE_DAY_LOAD_LIMIT:
            continue
        used = []
        for d in D:
            ts = day_terms(occ_i, i, d)
            if not ts:
                continue
            u = m.NewBoolVar("")
            for t_expr in ts:
                m.Add(t_expr <= u)
            used.append(u)
        if len(used) == 5:
            nf = m.NewBoolVar("")
            m.Add(sum(used) - 4 <= nf)
            obj.append(SCALE * W["S13_no_free_day"] * nf)

    # S8 gaps: idle period between the first and last class of a group's day (lunch period excluded)
    def bool_or(u, v):
        if isinstance(u, int) and isinstance(v, int):
            return int(u or v)
        if isinstance(u, int):
            return 1 if u else v
        if isinstance(v, int):
            return 1 if v else u
        z = m.NewBoolVar("")
        m.AddMaxEquality(z, [u, v])
        return z

    for g in group_members:
        for d in D:
            if not day_terms(occ_g, g, d):
                continue
            o = {}
            for t in P:
                if (g, d, t) in occ_g:
                    b = m.NewBoolVar("")
                    m.Add(b == occ_g[(g, d, t)])
                    o[t] = b
                else:
                    o[t] = 0
            before, after, acc = {}, {}, 0
            for t in P:
                before[t] = acc
                acc = bool_or(acc, o[t])
            acc = 0
            for t in reversed(P):
                after[t] = acc
                acc = bool_or(acc, o[t])
            for t in P:
                if t == C.LUNCH_PERIOD or isinstance(before[t], int) or isinstance(after[t], int):
                    continue
                gap = m.NewBoolVar("")
                m.Add(gap >= before[t] + after[t] - o[t] - 1)
                obj.append(SCALE * W["S8_group_gaps"] * gap)

    # H9 (simplified): sessions of one section that were on different days stay apart
    by_event_day = defaultdict(list)
    for (eid, d, p, r), v in x.items():
        by_event_day[(eid, d)].append(v)
    ev_by_id = {e.eid: e for e in events}

    def on_day(eid, d):
        e = ev_by_id[eid]
        return int(e.allowed_starts[0][0] == d) if e.locked else sum(by_event_day[(eid, d)])

    for a_, b_ in section_day_rules(events):
        for d in D:
            ea, eb = on_day(a_, d), on_day(b_, d)
            if isinstance(ea, int) and isinstance(eb, int):
                continue
            m.Add(ea + eb <= 1)

    # S16: a section's lab session (LAB room) must not come before its lecture session (Lecture room)
    import pandas as pd
    rtype = dict(pd.read_csv(C.ROOMS_FILE, dtype={"room": str})[["room", "type"]].values)
    lin = {}

    def session_terms(eid):
        """(in a Lecture room, in a LAB room, time = day index * 100 + start) as linear expressions."""
        if eid in lin:
            return lin[eid]
        e = ev_by_id[eid]
        if e.locked:
            (d, p), r = e.allowed_starts[0], e.allowed_rooms[0]
            out = (int(rtype.get(r) == "Lecture"), int(rtype.get(r) == "LAB"), D.index(d) * 100 + p)
        else:
            # one small variable each (defined once), so the pair constraints below stay short
            vs = [(k, v) for k, v in x.items() if k[0] == eid]
            lec, lab = m.NewBoolVar(f"lec{eid}"), m.NewBoolVar(f"lab{eid}")
            m.Add(lec == sum(v for (_, d, p, r), v in vs if rtype.get(r) == "Lecture"))
            m.Add(lab == sum(v for (_, d, p, r), v in vs if rtype.get(r) == "LAB"))
            t = m.NewIntVar(0, 5 * 100, f"t{eid}")
            m.Add(t == sum((D.index(d) * 100 + p) * v for (_, d, p, r), v in vs))
            out = (lec, lab, t)
        lin[eid] = out
        return out

    for a_, b_, n in lecture_lab_pairs(events):
        la, ba, ta = session_terms(a_)
        lb, bb, tb = session_terms(b_)
        if all(isinstance(v, int) for v in (la, ba, ta, lb, bb, tb)):
            continue                                       # both locked: constant, not optimised
        if (isinstance(la, int) and isinstance(ba, int) and not la and not ba) or \
           (isinstance(lb, int) and isinstance(bb, int) and not lb and not bb):
            continue                                       # a session locked outside building 49
        b_first = m.NewBoolVar("")                         # b starts before a
        m.Add(tb <= ta - 1).OnlyEnforceIf(b_first)
        m.Add(tb >= ta + 1).OnlyEnforceIf(b_first.Not())   # sessions of one section never start together
        for lec, lab, lab_first in ((la, bb, b_first), (lb, ba, b_first.Not())):
            v = m.NewBoolVar("")
            m.Add(v >= lec + lab + lab_first - 2)
            obj.append(int(round(SCALE * W["S16_lecture_before_lab"] * n)) * v)

    m.Minimize(sum(obj))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit or C.CPSAT_TIME_LIMIT_S
    s.parameters.num_workers = workers or C.CPSAT_WORKERS
    s.parameters.random_seed = seed
    s.parameters.log_search_progress = log
    for k, v in (params or {}).items():          # extra CP-SAT parameters, e.g. for LNS sub-problems
        setattr(s.parameters, k, v)
    t0 = time.time()
    status = s.Solve(m)
    info = dict(status=s.StatusName(status), objective=s.ObjectiveValue() / SCALE if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
                bound=s.BestObjectiveBound() / SCALE, seconds=round(time.time() - t0, 1), n_vars=len(x),
                n_events=len(events), n_locked=sum(e.locked for e in events))
    placed = {}
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for e in events:
            if e.locked:
                placed[e.eid] = (e.allowed_starts[0][0], e.allowed_starts[0][1], e.allowed_rooms[0])
        for (eid, d, p, r), v in x.items():
            if s.Value(v):
                placed[eid] = (d, p, r)
    return placed, info
