"""Fast incremental evaluator on the event representation (for SA and the LLM-designed heuristics).

It scores exactly what the CP-SAT model optimises (uctp/cpsat.py), so CP-SAT, SA and LLM heuristics
are compared on one objective:

    penalty = HARD_WEIGHT * hard + soft

hard: room clashes (H2), instructor clashes (H3), group clashes (H4), > 11 periods a day (H12) and
sessions of a section that must be on different days (H9). Capacities are raised where locked events
already overlap, as in CP-SAT. H1/H6/H5/H10 hold by construction: every event takes one of its options.
soft: placement costs (S1, S2, S3, S11, S14, S15) plus entity-day costs (S5/S8 over 8 squared,
S12 runs of 5, S8 gaps), S13 (no free day) and S16 (lab session before the lecture session of a section).

The final timetable is still scored by uctp/checker.py for reporting.

Use:
    st = State(events, seats, learned)          # nothing placed
    st.place_all(st.initial_greedy())           # or st.place_all({eid: opt_index})
    d = st.try_moves([(k, new_opt)])            # delta, moves applied; st.undo() reverts the last try
"""
from __future__ import annotations

import random

import config as C
from events import Event, lecture_lab_pairs, section_day_rules

HARD_WEIGHT = 1000.0
NP = C.N_PERIODS


class State:
    def __init__(self, events: list[Event], seats: dict, learned=None):
        W = C.SOFT_WEIGHTS
        self.W = W
        self.events = events
        self.n = len(events)
        self.days = list(C.WEEKDAYS)
        di = {d: k for k, d in enumerate(self.days)}
        instr = sorted({i for e in events for i in e.instructors})
        groups = sorted({g for e in events for g in e.groups})
        rooms = sorted({r for e in events for r in e.allowed_rooms if r})
        self.instr, self.groups, self.rooms = instr, groups, rooms
        ii = {x: k for k, x in enumerate(instr)}
        gi = {x: k for k, x in enumerate(groups)}
        ri = {x: k for k, x in enumerate(rooms)}
        self.ev_i = [[ii[i] for i in e.instructors] for e in events]
        self.ev_g = [[gi[g] for g in e.groups] for e in events]
        self.length = [e.length for e in events]
        self.locked = [e.locked for e in events]
        self.free = [k for k, e in enumerate(events) if not e.locked]
        self.eid = [e.eid for e in events]
        self.by_eid = {e.eid: k for k, e in enumerate(events)}

        # options per event: (day index, start, room index or -1) and their placement cost
        L = learned
        self._seats, self._learned = seats, learned          # for breakdown()
        self.opts, self.ocost = [], []
        for e in events:
            ops, cs = [], []
            rooms_e = e.allowed_rooms if not e.locked else e.allowed_rooms[:1]
            for (d, p) in e.allowed_starts:
                for r in rooms_e:
                    c = 0.0
                    if not e.locked:
                        c += W["S2_over_seats"] * max(0, int(e.n_students - seats.get(r, 1e9)))
                        if p <= C.LUNCH_PERIOD <= p + e.length - 1:
                            c += W["S11_lunch_periods"]
                        c += W["S14_evening_periods"] * len(set(range(p, p + e.length)) & set(C.EVENING_PERIODS))
                        c += W["S1_room_rank"] * (e.P.index(r) if r in e.P else len(e.P))
                        if L is not None and L.history_terms:
                            for i in e.instructors:
                                if i not in L.known_instructors:
                                    continue
                                un = L.unavailable.get(i, set())
                                for t in range(p, p + e.length):
                                    c += W["S3_time_preference"] * (1 - L.pref.get((i, d, t), 0))
                                    c += W["S15_learned_unavailable"] * ((d, t) in un)
                    ops.append((di[d], p, ri.get(r, -1)))
                    cs.append(round(c, 1))       # same rounding as CP-SAT (tenths)
            self.opts.append(ops)
            self.ocost.append(cs)
        self.opt_by_time = []                     # (day, start) -> option indices
        for ops in self.opts:
            m = {}
            for k, (d, p, r) in enumerate(ops):
                m.setdefault((d, p), []).append(k)
            self.opt_by_time.append(m)

        # occupancy [entity][day][period 0..NP], and the capacity raised by locked overlaps
        def grid(n):
            return [[[0] * (NP + 2) for _ in range(5)] for _ in range(n)]
        self.oi, self.og, self.orr = grid(len(instr)), grid(len(groups)), grid(len(rooms))
        # structure helpers (read-only for heuristics): which events cover (day, period), and each event's
        # conflict neighbours (events sharing an instructor or a student group)
        self.at = [[set() for _ in range(NP + 2)] for _ in range(5)]
        by_ent = {}
        for k in range(len(events)):
            for i in self.ev_i[k]:
                by_ent.setdefault(("i", i), []).append(k)
            for g in self.ev_g[k]:
                by_ent.setdefault(("g", g), []).append(k)
        nbr = [set() for _ in range(len(events))]
        for ks in by_ent.values():
            for a in ks:
                nbr[a].update(ks)
        self.nbr = [sorted(nb - {k}) for k, nb in enumerate(nbr)]
        self.ci, self.cg, self.cr = grid(len(instr)), grid(len(groups)), grid(len(rooms))
        for k, e in enumerate(events):
            if not e.locked:
                continue
            d, p, r = self.opts[k][0]
            for t in range(p, p + e.length):
                for i in self.ev_i[k]:
                    self.ci[i][d][t] += 1
                for g in self.ev_g[k]:
                    self.cg[g][d][t] += 1
                if r >= 0:
                    self.cr[r][d][t] += 1
        for cap in (self.ci, self.cg, self.cr):
            for a in cap:
                for row in a:
                    for t in range(NP + 2):
                        row[t] = max(1, row[t])

        self.load_i = [0] * len(instr)            # S13 applies only when the term load fits in 4 days
        for k in range(self.n):
            for i in self.ev_i[k]:
                self.load_i[i] += self.length[k]
        # S16: room type per room index (None outside building 49) and the lecture/lab session pairs
        import pandas as pd
        rt = dict(pd.read_csv(C.ROOMS_FILE, dtype={"room": str})[["room", "type"]].values)
        self.room_type = [rt.get(r) for r in rooms]
        self.ll_pairs = [(self.by_eid[a], self.by_eid[b], n) for a, b, n in lecture_lab_pairs(events)]
        self.ll_of = [[] for _ in range(self.n)]
        for t in self.ll_pairs:
            self.ll_of[t[0]].append(t)
            self.ll_of[t[1]].append(t)
        self.pairs = [(self.by_eid[a], self.by_eid[b]) for a, b in section_day_rules(events)]
        self.pairs_of = [[] for _ in range(self.n)]
        for a, b in self.pairs:
            self.pairs_of[a].append(b)
            self.pairs_of[b].append(a)

        self.place = [None] * self.n              # option index or None
        self.hard = 0
        self.soft = 0.0
        self._undo = []
        self.n_evals = 0                          # every try_moves (also inside peek) counts: the fair budget

    # ---------- cost pieces ----------
    def _ent_day(self, occ, cap, w_over, w_run, gaps):
        """(hard, soft) of one entity's day."""
        h = 0
        load = 0
        run = 0
        runs = 0
        first = last = -1
        for t in range(1, NP + 1):
            o = occ[t]
            if o:
                load += o
                if o > cap[t]:
                    h += o - cap[t]
                run += 1
                if run >= C.CONSECUTIVE_LIMIT + 1:
                    runs += 1
                if first < 0:
                    first = t
                last = t
            else:
                run = 0
        if load > C.MAX_PERIODS_PER_DAY:
            h += load - C.MAX_PERIODS_PER_DAY
        s = 0.0
        if load > C.SOFT_DAY_LIMIT:
            s += w_over * (load - C.SOFT_DAY_LIMIT) ** 2
        s += w_run * runs
        if gaps and first >= 0:
            g = sum(1 for t in range(first + 1, last) if not occ[t] and t != C.LUNCH_PERIOD)
            s += self.W["S8_group_gaps"] * g
        return h, s

    def _instr_days(self, i):
        if self.load_i[i] > C.FREE_DAY_LOAD_LIMIT:
            return 0.0
        used = sum(1 for d in range(5) if any(self.oi[i][d][1:NP + 1]))
        return self.W["S13_no_free_day"] if used == 5 else 0.0

    def _ll_cost(self, a, b, n):
        """S16 for one session pair: n x weight if one is in a LAB room, the other in a Lecture room and the
        lab comes first (earlier day, or same day and earlier start)."""
        pa, pb = self.place[a], self.place[b]
        if pa is None or pb is None:
            return 0.0
        da, sa, ra = self.opts[a][pa]
        db, sb, rb = self.opts[b][pb]
        ta = self.room_type[ra] if ra >= 0 else None
        tb = self.room_type[rb] if rb >= 0 else None
        if ta == "Lecture" and tb == "LAB":
            bad = (db, sb) < (da, sa)
        elif ta == "LAB" and tb == "Lecture":
            bad = (da, sa) < (db, sb)
        else:
            return 0.0
        return self.W["S16_lecture_before_lab"] * n if bad else 0.0

    def _keys_cost(self, ki, kg, kr, ks13, kpairs, kll=()):
        W = self.W
        h, s = 0, 0.0
        for (i, d) in ki:
            a, b = self._ent_day(self.oi[i][d], self.ci[i][d], W["S5_instr_day_over8"], W["S12_instr_consecutive"], False)
            h += a; s += b
        for (g, d) in kg:
            a, b = self._ent_day(self.og[g][d], self.cg[g][d], W["S8_group_day_over8"], W["S12_group_consecutive"], True)
            h += a; s += b
        for (r, d) in kr:
            occ, cap = self.orr[r][d], self.cr[r][d]
            h += sum(occ[t] - cap[t] for t in range(1, NP + 1) if occ[t] > cap[t])
        for i in ks13:
            s += self._instr_days(i)
        for (a, b) in kpairs:
            pa, pb = self.place[a], self.place[b]
            if pa is not None and pb is not None and self.opts[a][pa][0] == self.opts[b][pb][0]:
                if not (self.locked[a] and self.locked[b]):
                    h += 1
        for (a, b, n) in kll:
            s += self._ll_cost(a, b, n)
        return h, s

    def _touch(self, k, opt, sign):
        d, p, r = self.opts[k][opt]
        for t in range(p, p + self.length[k]):
            if sign > 0:
                self.at[d][t].add(k)
            else:
                self.at[d][t].discard(k)
            for i in self.ev_i[k]:
                self.oi[i][d][t] += sign
            for g in self.ev_g[k]:
                self.og[g][d][t] += sign
            if r >= 0:
                self.orr[r][d][t] += sign

    def _affected(self, moves):
        ki, kg, kr, ks, kp, kl = set(), set(), set(), set(), set(), set()
        for k, new in moves:
            for opt in (self.place[k], new):
                if opt is None:
                    continue
                d, p, r = self.opts[k][opt]
                ki.update((i, d) for i in self.ev_i[k])
                kg.update((g, d) for g in self.ev_g[k])
                if r >= 0:
                    kr.add((r, d))
            ks.update(self.ev_i[k])
            kp.update((min(k, b), max(k, b)) for b in self.pairs_of[k])
            kl.update(self.ll_of[k])
        return ki, kg, kr, ks, kp, kl

    # ---------- public ----------
    def try_moves(self, moves):
        """Apply moves [(event index, new option index or None)]; return the penalty change. undo() reverts."""
        self.n_evals += 1
        keys = self._affected(moves)
        h0, s0 = self._keys_cost(*keys)
        pc0 = sum(self.ocost[k][self.place[k]] for k, _ in moves if self.place[k] is not None)
        old = [(k, self.place[k]) for k, _ in moves]
        for k, new in moves:
            if self.place[k] is not None:
                self._touch(k, self.place[k], -1)
            self.place[k] = new
            if new is not None:
                self._touch(k, new, +1)
        h1, s1 = self._keys_cost(*keys)
        pc1 = sum(self.ocost[k][self.place[k]] for k, _ in moves if self.place[k] is not None)
        dh, ds = h1 - h0, (s1 - s0) + (pc1 - pc0)
        self.hard += dh
        self.soft += ds
        self._undo = [old, dh, ds]
        return HARD_WEIGHT * dh + ds

    def undo(self):
        old, dh, ds = self._undo
        for k, prev in old:
            if self.place[k] is not None:
                self._touch(k, self.place[k], -1)
            self.place[k] = prev
            if prev is not None:
                self._touch(k, prev, +1)
        self.hard -= dh
        self.soft -= ds
        self._undo = None

    @property
    def penalty(self):
        return HARD_WEIGHT * self.hard + self.soft

    def place_all(self, assignment: dict):
        for k, opt in assignment.items():
            self.try_moves([(k, opt)])

    def full_recompute(self):
        """(hard, soft) from scratch, to check the incremental bookkeeping."""
        ki = {(i, d) for i in range(len(self.instr)) for d in range(5)}
        kg = {(g, d) for g in range(len(self.groups)) for d in range(5)}
        kr = {(r, d) for r in range(len(self.rooms)) for d in range(5)}
        h, s = self._keys_cost(ki, kg, kr, set(range(len(self.instr))), set(self.pairs), set(self.ll_pairs))
        s += sum(self.ocost[k][o] for k, o in enumerate(self.place) if o is not None)
        return h, round(s, 2)

    def default_order(self, rng: random.Random):
        """Hardest-first order of the free events: few options per instructor/group involved, longer first."""
        return sorted(self.free, key=lambda k: (len(self.opts[k]) / (1 + len(self.ev_i[k]) + len(self.ev_g[k])),
                                                -self.length[k], rng.random()))

    def insert_greedy(self, order, candidates=None):
        """Place each event of order (unplaced or placed) at its cheapest option among candidates(k)
        (all options if candidates is None or returns None/empty). Every option tried costs one evaluation."""
        for k in order:
            if self.place[k] is not None:
                self.try_moves([(k, None)])
            cand = candidates(k) if candidates else None
            if not cand:
                cand = range(len(self.opts[k]))
            best, bo = None, None
            for o in cand:
                d = self.try_moves([(k, o)])
                self.undo()
                if best is None or d < best - 1e-9:
                    best, bo = d, o
            self.try_moves([(k, bo)])

    def initial_greedy(self, rng: random.Random | None = None, order=None, candidates=None):
        """Place locked events, then the free events in order (default: hardest first), each at its cheapest
        option. order/candidates are the hooks an LLM-designed construction may replace."""
        rng = rng or random.Random(0)
        for k in range(self.n):
            if self.locked[k] and self.place[k] is None:
                self.try_moves([(k, 0)])
        order = list(order) if order is not None else self.default_order(rng)
        seen = set(order)
        order += [k for k in self.free if k not in seen]          # never leave an event out
        self.insert_greedy([k for k in order if self.place[k] is None], candidates)
        return {k: self.place[k] for k in range(self.n)}

    def breakdown(self):
        """Soft cost of the current timetable split by constraint (weighted), for reports and LLM feedback.
        Placement parts are recomputed for the placed events; day parts from the occupancy grids."""
        W, L, seats = self.W, self._learned, self._seats
        out = dict(S1_room_rank=0.0, S2_over_seats=0.0, S3_time_preference=0.0, S11_lunch=0.0,
                   S14_evening=0.0, S15_learned_unavailable=0.0, S5_S8_day_over8=0.0, S12_runs_of_5=0.0,
                   S8_group_gaps=0.0, S13_no_free_day=0.0, S16_lecture_before_lab=0.0)
        for k in self.free:
            o = self.place[k]
            if o is None:
                continue
            e = self.events[k]
            d, p, ri = self.opts[k][o]
            r = self.rooms[ri] if ri >= 0 else ""
            out["S2_over_seats"] += W["S2_over_seats"] * max(0, int(e.n_students - seats.get(r, 1e9)))
            out["S11_lunch"] += W["S11_lunch_periods"] * (p <= C.LUNCH_PERIOD <= p + e.length - 1)
            out["S14_evening"] += W["S14_evening_periods"] * len(set(range(p, p + e.length)) & set(C.EVENING_PERIODS))
            out["S1_room_rank"] += W["S1_room_rank"] * (e.P.index(r) if r in e.P else len(e.P))
            if L is not None and L.history_terms:
                dd = self.days[d]
                for i in e.instructors:
                    if i not in L.known_instructors:
                        continue
                    un = L.unavailable.get(i, set())
                    for t in range(p, p + e.length):
                        out["S3_time_preference"] += W["S3_time_preference"] * (1 - L.pref.get((i, dd, t), 0))
                        out["S15_learned_unavailable"] += W["S15_learned_unavailable"] * ((dd, t) in un)

        def day_parts(occ, w_over, w_run, gaps):
            load = sum(occ[1:NP + 1])
            run = runs = 0
            first = last = -1
            for t in range(1, NP + 1):
                if occ[t]:
                    run += 1
                    runs += run >= C.CONSECUTIVE_LIMIT + 1
                    first = t if first < 0 else first
                    last = t
                else:
                    run = 0
            over = w_over * max(0, load - C.SOFT_DAY_LIMIT) ** 2
            g = sum(1 for t in range(first + 1, last) if not occ[t] and t != C.LUNCH_PERIOD) if gaps and first >= 0 else 0
            return over, w_run * runs, W["S8_group_gaps"] * g
        for i in range(len(self.instr)):
            for d in range(5):
                a, b, _ = day_parts(self.oi[i][d], W["S5_instr_day_over8"], W["S12_instr_consecutive"], False)
                out["S5_S8_day_over8"] += a
                out["S12_runs_of_5"] += b
            out["S13_no_free_day"] += self._instr_days(i)
        for g in range(len(self.groups)):
            for d in range(5):
                a, b, c = day_parts(self.og[g][d], W["S8_group_day_over8"], W["S12_group_consecutive"], True)
                out["S5_S8_day_over8"] += a
                out["S12_runs_of_5"] += b
                out["S8_group_gaps"] += c
        out["S16_lecture_before_lab"] = sum(self._ll_cost(a, b, n) for a, b, n in self.ll_pairs)
        return {k: round(v, 1) for k, v in out.items()}

    def event_cost(self, k):
        """Penalty the event k causes where it is now (its placement cost plus its share of clashes and day
        costs): the decrease in penalty if it were taken out. Costs one evaluation."""
        if self.place[k] is None:
            return 0.0
        d = self.try_moves([(k, None)])
        self.undo()
        return -d

    def placed(self):
        """eid -> (day, start, room) for events_to_assignment."""
        out = {}
        for k, o in enumerate(self.place):
            d, p, r = self.opts[k][o]
            e = self.events[k]
            out[e.eid] = (self.days[d], p, self.rooms[r] if r >= 0 else e.allowed_rooms[0])
        return out

    def load_placed(self, placed: dict):
        """Set the state from eid -> (day, start, room) (e.g. a CP-SAT solution)."""
        di = {d: k for k, d in enumerate(self.days)}
        ri = {r: k for k, r in enumerate(self.rooms)}
        for k, e in enumerate(self.events):
            d, p, r = placed[e.eid]
            key = (di[d], p, ri.get(r, -1))
            self.try_moves([(k, self.opts[k].index(key))])
