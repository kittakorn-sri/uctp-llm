"""Load one term of the processed dataset as an instance for the checker and the solvers."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config as C


@dataclass
class Instance:
    term: str
    sections: pd.DataFrame       # one row per section
    groups: pd.DataFrame         # section x student group
    teach: pd.DataFrame          # section x instructor (with share)
    meetings: pd.DataFrame       # real timetable: sec_id, day, p_start, p_end, room
    instr_terms: pd.DataFrame    # instructor role, rank, official hours this term
    rooms: pd.DataFrame          # room, type, seats
    ge_count: int                # GE sections the faculty received this term
    capmax: dict = None          # room -> most students ever held (learned, all terms)
    learned: object = None       # learned.Learned from earlier terms only (room sets, time profiles)

    @property
    def room_types(self) -> dict:
        return dict(zip(self.rooms.room, self.rooms.type))

    def room_sets(self, sec_ids, n: float):
        """P_s and B_s for a block of these sections (learned defaults; see learned.py)."""
        code = sorted(sec_ids)[0].split(":")[1]
        secs = self.sections.set_index("sec_id")
        lab = any((secs.lab_h.get(s, 0) or 0) > 0 for s in sec_ids)
        if self.learned is None:
            return [], [r for r in self.room_types if n <= self.capmax.get(r, 0)]
        return self.learned.room_sets(code, self.room_types, n, self.capmax, lab)

    @property
    def scheduled_sections(self) -> pd.DataFrame:
        """Sections that have meetings in the faculty timetable (the ones a solver must place)."""
        return self.sections[self.sections.sec_id.isin(self.meetings.sec_id)]


_cache: dict[str, pd.DataFrame] = {}


def _read(name: str) -> pd.DataFrame:
    if name not in _cache:
        _cache[name] = pd.read_csv(C.PROCESSED_DIR / f"{name}.csv", dtype={"room": str, "sec": str})
    return _cache[name]


def list_terms() -> list[str]:
    return _read("term_summary").term.tolist()


def load_term(term: str, learn_defaults: bool = True) -> Instance:
    pick = lambda df: df[df.term == term].reset_index(drop=True)  # noqa: E731
    meetings = pick(_read("meetings"))
    meetings["room"] = meetings.room.fillna("").astype(str)
    ge = pick(_read("ge_sections"))
    rooms = pd.read_csv(C.ROOMS_FILE, dtype={"room": str})
    from events import room_capmax
    from learned import learn
    capmax = room_capmax(_read("meetings"), _read("sections"), rooms)
    L = learn(term, _read("meetings"), _read("sections"), _read("section_instructors")) if learn_defaults else None
    return Instance(term=term, sections=pick(_read("sections")), groups=pick(_read("section_groups")),
                    teach=pick(_read("section_instructors")), meetings=meetings,
                    instr_terms=pick(_read("instructor_terms")), rooms=rooms,
                    ge_count=int(ge.drop_duplicates(["code", "sec"]).shape[0]) if len(ge) else 0,
                    capmax=capmax, learned=L)
