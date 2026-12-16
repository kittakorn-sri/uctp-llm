"""Turn one term into scheduling events for the solvers.

An event is one block of teaching that must get a day, a start period and a room. Events come from the
real timetable's structure (how many sessions a section has and how long each is); the solver then
chooses new times and rooms. Sections that the real timetable taught together in one room at one time
(merged sections) stay one event, with the students added up.

Locked events (H10): sessions in rooms outside the 18 rooms of building 49 (other buildings, TRAINING,
MIROT, ...) or with no room keep their real day, time and room, as the Doc prescribes for rooms outside
the faculty.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

import config as C
from checker import make_units


@dataclass
class Event:
    eid: int
    sec_ids: list
    length: int
    n_students: float
    instructors: list
    groups: list
    real_day: str
    real_start: int
    real_room: str
    locked: bool
    allowed_rooms: list = field(default_factory=list)
    P: list = field(default_factory=list)                 # primary rooms, ranked (S1)
    B: list = field(default_factory=list)                 # backup rooms (S1)
    allowed_starts: list = field(default_factory=list)   # (day, start period)
    lec_lab_secs: list = field(default_factory=list)     # its sections with both lecture and lab hours (S16)


def room_capmax(all_meetings: pd.DataFrame, sections: pd.DataFrame, rooms: pd.DataFrame) -> dict:
    """capmax(r) learned from history: the most students any class ever had in room r (at least its seats)."""
    m = all_meetings[all_meetings.day.isin(C.WEEKDAYS)].copy()
    m["room"] = m.room.fillna("").astype(str)
    m = m.merge(sections[["sec_id", "max_students"]], on="sec_id", how="left")
    per_unit = m.groupby(["term", "day", "p_start", "p_end", "room"]).max_students.sum()
    hist = per_unit.groupby(level="room").max()
    cap = {}
    for _, r in rooms.iterrows():
        cap[r.room] = max(float(r.seats), float(hist.get(r.room, 0) or 0))
    return cap


def allowed_starts(length: int) -> list:
    out = []
    for d in C.WEEKDAYS:
        for p in range(1, C.N_PERIODS - length + 2):
            cover = range(p, p + length)
            if any((d, q) in C.CLOSED_SLOTS for q in cover):
                continue
            out.append((d, p))
    return out


def build_events(inst, capmax: dict = None) -> list[Event]:
    capmax = capmax or inst.capmax
    u = make_units(inst.meetings)
    secs = inst.sections.set_index("sec_id")
    teach = inst.teach.groupby("sec_id").instr_id.apply(list).to_dict()
    grp = inst.groups[~inst.groups.program.isin(["EXT", ""]) & inst.groups.program.notna()]
    groups = grp.groupby("sec_id").group_id.apply(list).to_dict()
    faculty_rooms = set(inst.rooms.room)
    events = []
    for k, g in u.groupby("unit", sort=True):
        r0 = g.iloc[0]
        sids = sorted(set(g.sec_id))
        # missing max_students (8 sections of 2024-2) count as 0: no seat penalty for unknown sizes
        n = float(sum(v for v in (secs.max_students.get(s, 0) for s in sids) if pd.notna(v)))
        room = str(r0.room or "")
        locked = room not in faculty_rooms
        length = int(r0.p_end - r0.p_start + 1)
        lec_lab = [s for s in sids if (secs.lecture_h.get(s, 0) or 0) > 0 and (secs.lab_h.get(s, 0) or 0) > 0]
        ev = Event(eid=len(events), sec_ids=sids, length=length, n_students=n, lec_lab_secs=lec_lab,
                   instructors=sorted({i for s in sids for i in teach.get(s, [])}),
                   groups=sorted({x for s in sids for x in groups.get(s, [])}),
                   real_day=r0.day, real_start=int(r0.p_start), real_room=room, locked=locked)
        if locked:
            ev.allowed_rooms = [room]
            ev.allowed_starts = [(r0.day, int(r0.p_start))]
        else:
            P, B = inst.room_sets(sids, n)
            ok = P + B
            if not ok:   # larger than any room ever held: allow the three largest
                ok = sorted(faculty_rooms, key=lambda r: -capmax[r])[:3]
                B = ok
            ev.P, ev.B, ev.allowed_rooms = P, B, ok
            ev.allowed_starts = allowed_starts(length)
        events.append(ev)
    return events


def section_day_rules(events: list[Event]) -> list[tuple[int, int]]:
    """H9 (simplified): two sessions of one section that were on different days stay on different days."""
    by_sec = {}
    for e in events:
        for s in e.sec_ids:
            by_sec.setdefault(s, []).append(e)
    pairs = set()
    for evs in by_sec.values():
        for i in range(len(evs)):
            for j in range(i + 1, len(evs)):
                a, b = evs[i], evs[j]
                if a.real_day != b.real_day:
                    pairs.add((min(a.eid, b.eid), max(a.eid, b.eid)))
    return sorted(pairs)


def lecture_lab_pairs(events: list[Event]) -> list[tuple[int, int, int]]:
    """S16: pairs of sessions (eid a < eid b, n) that share n sections with both lecture and lab hours.
    The penalty applies when one is in a Lecture room and the other in a LAB room and the lab comes first."""
    by_sec = {}
    for e in events:
        for s in e.lec_lab_secs:
            by_sec.setdefault(s, []).append(e.eid)
    cnt = {}
    for eids in by_sec.values():
        eids = sorted(set(eids))
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                cnt[(eids[i], eids[j])] = cnt.get((eids[i], eids[j]), 0) + 1
    return sorted((a, b, n) for (a, b), n in cnt.items())


def lab_before_lecture(day_a, start_a, type_a, day_b, start_b, type_b) -> bool:
    """True if one session is in a LAB room, the other in a Lecture room, and the lab comes first."""
    if {type_a, type_b} != {"LAB", "Lecture"}:
        return False
    ta = (C.WEEKDAYS.index(day_a), start_a)
    tb = (C.WEEKDAYS.index(day_b), start_b)
    return tb < ta if type_a == "Lecture" else ta < tb


def events_to_assignment(events: list[Event], placed: dict) -> pd.DataFrame:
    """placed[eid] = (day, start, room) -> timetable rows for the checker."""
    rows = []
    for e in events:
        d, p, r = placed[e.eid]
        for s in e.sec_ids:
            rows.append(dict(sec_id=s, day=d, p_start=p, p_end=p + e.length - 1, room=r))
    return pd.DataFrame(rows)
