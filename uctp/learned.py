"""Defaults learned from earlier terms (the problem-definition Doc's section on defaults learned from data).

For a target term only terms strictly BEFORE it are used, so nothing leaks from the real timetable that
the solver is compared with.

  course_rooms[code]   rooms the course used, most used first        -> room sets P_s (top k) and B_s (S1, H5)
  pref[(i, d, t)]      how often instructor i taught at day d period t, scaled to [0, 1]   -> S3
  unavailable[i]       slots i never taught in the window although i taught in most terms  -> soft H7 (S15)

Not confirmed by the instructors or programme chairs: these are the starting values the Doc says the
system proposes and people then confirm or correct.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import pandas as pd

import config as C


@dataclass
class Learned:
    term: str
    history_terms: list
    course_rooms: dict = field(default_factory=dict)     # code -> [(room, count), ...] sorted
    pref: dict = field(default_factory=dict)             # (instr, day, period) -> [0, 1]
    unavailable: dict = field(default_factory=dict)      # instr -> set of (day, period)
    known_instructors: set = field(default_factory=set)

    def room_sets(self, code: str, room_types: dict, n: float, capmax: dict, lab_needed: bool):
        """(P_s ranked list, B_s list). P = the course's k most used faculty rooms; B = other faculty rooms of
        the same type(s) that can hold the class. Courses without history: B = all rooms of the needed type."""
        hist = [r for r, _ in self.course_rooms.get(code, []) if r in room_types]
        P = hist[:C.ROOM_SET_TOP_K]
        if P:
            types = {room_types[r] for r in hist}
        else:
            types = {"LAB"} if lab_needed else {"LAB", "Lecture"}
        B = [r for r in sorted(room_types) if r not in P and room_types[r] in types and n <= capmax.get(r, 0)]
        P = [r for r in P if n <= capmax.get(r, 0)] or P
        return P, B


def term_key(term: str):
    t, yy = term.split("-")
    return 2500 + int(yy), int(t[1])


def learn(term: str, meetings: pd.DataFrame, sections: pd.DataFrame, teach: pd.DataFrame) -> Learned:
    terms = sorted(set(meetings.term), key=term_key)
    past = [t for t in terms if term_key(t) < term_key(term)][-C.HISTORY_WINDOW_TERMS:]
    L = Learned(term=term, history_terms=past)
    if not past:
        return L
    m = meetings[meetings.term.isin(past) & meetings.day.isin(C.WEEKDAYS)].copy()
    m["room"] = m.room.fillna("").astype(str)
    m["code"] = m.sec_id.str.split(":").str[1]

    # course -> rooms
    rm = m[m.room != ""].drop_duplicates(["term", "sec_id", "day", "p_start", "room"])
    for code, g in rm.groupby("code"):
        L.course_rooms[code] = Counter(g.room).most_common()

    # instructor time profile
    mt = m.merge(teach[teach.term.isin(past)][["sec_id", "instr_id"]], on="sec_id")
    mt = mt.drop_duplicates(["term", "instr_id", "day", "p_start", "p_end"])
    cnt = defaultdict(Counter)
    terms_taught = mt.groupby("instr_id").term.nunique()
    for r in mt.itertuples():
        for t in range(int(r.p_start), int(r.p_end) + 1):
            cnt[r.instr_id][(r.day, t)] += 1
    for i, c in cnt.items():
        mx = max(c.values())
        for d in C.WEEKDAYS:
            for t in range(1, C.N_PERIODS + 1):
                L.pref[(i, d, t)] = c.get((d, t), 0) / mx
        if terms_taught.get(i, 0) >= C.UNAVAILABLE_MIN_TERMS:
            L.unavailable[i] = {(d, t) for d in C.WEEKDAYS for t in range(1, C.N_PERIODS + 1)
                                if c.get((d, t), 0) == 0 and (d, t) not in C.CLOSED_SLOTS}
    L.known_instructors = set(cnt)
    return L
