"""Build the public release of the coded timetable dataset.

    python scripts/make_release.py                    # -> release/uctp-crru-v1/ and release/uctp-crru-v1.zip
    python scripts/make_release.py --repo             # also refresh dataset/ (the copy committed to GitHub)

What it does
  1. Reads data/processed/*.csv and data/reference/rooms.csv.
  2. Keeps only the columns the solvers and the checker need, and drops columns that describe people
     beyond their code (academic rank, official teaching hours) or that echo raw workbook text
     (file and sheet names, raw room strings, Excel row numbers), and the Thai course titles: the release
     is in English only (courses are identified by their codes).
  3. Checks the result: instructor ids look like I###, no column holds personal titles, and, if
     data/private/instructor_map.csv exists on this machine, that no instructor name key appears in any
     cell. Hits are reported by file, column and instructor code only; names are never printed.
  4. Writes the CSV files, DATA.md (schema), LICENSE (CC BY 4.0) and SHA256SUMS, and zips the folder.

The release folder has the same layout the code expects, so users can point the code at it with
    export UCTP_DATA_DIR=release/uctp-crru-v1/processed
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402

# file -> columns kept (in this order)
KEEP = {
    "sections": ["term", "sec_id", "code", "sec", "credit_str", "credits", "lecture_h", "lab_h",
                 "periods_per_week", "max_students", "n_instructors", "external_lecturer", "instructors"],
    "section_groups": ["term", "sec_id", "group_id", "program", "transfer", "cohort", "year_level",
                       "group_no", "max_students"],
    "section_instructors": ["term", "sec_id", "instr_id", "share"],
    "meetings": ["term", "sec_id", "meeting_no", "day", "p_start", "p_end", "n_periods", "weekend", "room",
                 "period_minutes"],
    "ge_sections": ["term", "code", "sec", "cohort_only", "n_students", "instructors",
                    "external_lecturer"],
    "instructor_terms": ["term", "instr_id", "role"],
    "instructors": ["instr_id", "first_term", "last_term", "n_terms"],
    "rooms_observed": ["room", "n_meetings", "first_term", "last_term"],
    "term_summary": ["term", "sections", "with_meetings", "no_meeting", "meetings", "weekend_meetings",
                     "meetings_no_room", "instructors", "no_instructor", "external", "groups", "rooms",
                     "ge_sections", "period_minutes"],
}
ID_COLS = {"instr_id"}
LIST_ID_COLS = {("sections", "instructors"), ("ge_sections", "instructors")}   # ';'-separated codes
TITLE_RE = re.compile(r"(?:ผู้ช่วยศาสตราจารย์|รองศาสตราจารย์|ผศ\.|รศ\.|ดร\.|อาจารย์|นางสาว|นาย|Dr\.|Mr\.|Mrs\.|Ms\.)")
ID_RE = re.compile(r"^I\d{3}$")
THAI_RE = re.compile("[\u0E00-\u0E7F]")
TERM_RE = re.compile(r"^\d{4}-[12]$")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def check(tables: dict[str, pd.DataFrame]) -> list[str]:
    problems = []
    for name, df in tables.items():
        for c in df.columns:
            s = df[c].dropna().astype(str)
            if c in ID_COLS:
                bad = s[~s.str.match(ID_RE)]
                if len(bad):
                    problems.append(f"{name}.{c}: {len(bad)} values are not I### codes")
            if (name, c) in LIST_ID_COLS:
                parts = s.str.split(r"[;,\s]+").explode().str.strip()
                parts = parts[parts != ""]
                bad = parts[~parts.str.match(ID_RE)]
                if len(bad):
                    problems.append(f"{name}.{c}: {len(bad)} entries are not I### codes")
            thai = sum(1 for x in s if THAI_RE.search(x))
            if thai:
                problems.append(f"{name}.{c}: {thai} cells contain Thai text (the release must be English)")
            if c in ("term", "first_term", "last_term"):
                bad = [x for x in s if not TERM_RE.match(x)]
                if bad:
                    problems.append(f"{name}.{c}: {len(bad)} values are not Gregorian term labels (e.g. 2026-1)")
            hits = s[s.str.contains(TITLE_RE)]
            if len(hits):
                problems.append(f"{name}.{c}: {len(hits)} cells contain a personal title")
    private_map = C.PRIVATE_DIR / "instructor_map.csv"
    if private_map.exists():
        names = pd.read_csv(private_map, dtype=str, encoding="utf-8-sig")
        names = names[names.name_key.str.len() >= 3]
        for name, df in tables.items():
            for c in df.columns:      # every column was read as text
                col = df[c].dropna().astype(str)
                for _, row in names.iterrows():
                    n = int(col.str.contains(row.name_key, regex=False).sum())
                    if n:   # report the code, never the name
                        problems.append(f"{name}.{c}: name key of {row.instr_id} found in {n} cells")
        print(f"checked {len(names)} private name keys against every text column")
    else:
        print("note: data/private/instructor_map.csv not found; name-key check skipped")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--out", default=str(C.ROOT / "release"))
    ap.add_argument("--repo", action="store_true", help="also copy the release into dataset/ (the folder committed to git)")
    a = ap.parse_args()

    out = Path(a.out) / f"uctp-crru-{a.version}"
    if out.exists():
        shutil.rmtree(out)
    (out / "processed").mkdir(parents=True)
    (out / "reference").mkdir(parents=True)

    tables = {}
    for name, cols in KEEP.items():
        df = pd.read_csv(C.PROCESSED_DIR / f"{name}.csv", dtype=str, encoding="utf-8-sig", keep_default_na=False,
                         na_values=[""])
        missing = [c for c in cols if c not in df.columns]
        if missing:
            sys.exit(f"{name}.csv lacks columns {missing}")
        tables[name] = df[cols]
    rooms = pd.read_csv(C.ROOMS_FILE, dtype=str)
    tables["rooms"] = rooms

    problems = check(tables)
    if problems:
        print("Release NOT written. Fix these first:")
        for p in problems:
            print("  -", p)
        sys.exit(1)

    for name, df in tables.items():
        sub = "reference" if name == "rooms" else "processed"
        df.to_csv(out / sub / f"{name}.csv", index=False, encoding="utf-8")
    here = Path(__file__).resolve().parent.parent / "docs"
    shutil.copy(here / "DATA.md", out / "DATA.md")
    shutil.copy(here / "LICENSE-DATA", out / "LICENSE")

    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in files))
    zip_path = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)

    if a.repo:
        ds = C.ROOT / "dataset"
        if ds.exists():
            shutil.rmtree(ds)
        shutil.copytree(out, ds)
        print(f"copied to {ds}")
    n = {k: len(v) for k, v in tables.items()}
    print(f"terms: {tables['term_summary'].term.nunique()}  sections: {n['sections']}  meetings: {n['meetings']}"
          f"  instructors: {n['instructors']}  rooms: {n['rooms']}")
    print(f"Done. {out}  and  {zip_path}")


if __name__ == "__main__":
    main()
