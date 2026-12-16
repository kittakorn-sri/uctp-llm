"""Phase 1: turn the faculty's raw timetable workbooks into one standard, anonymised dataset.

Input : data/raw/ปีการศึกษา 25xx/T1-xx|T2-xx/<workbook>.xlsx|.xls   (Thai labels, academic years 2559-2569 B.E.)
        Output terms are Gregorian: folder T1-69 -> term 2026-1; days are Mon..Sun; cohorts are Gregorian.
Output: data/processed/*.csv         instructor names replaced by codes (I001, I002, ...)
        data/private/instructor_map.csv   code <-> name key (keep private)
        results/dataset/quality_report.md  what was read and what was skipped, per term

Run from the project folder:
    cd ~/work/uctp-llm
    nohup python scripts/build_dataset.py > logs/build_dataset.log 2>&1 &
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from runner import md_table  # noqa: E402

SLOT_RE = re.compile(r"^\s*(จ|อ|พ|ฤ|ศ|ส|อา)\.?\s*(\d+)\s*(?:-\s*(\d+))?\s*$")   # day letter Mon..Sun + periods, e.g. "พ 2-4"
CODE_RE = re.compile(r"^[A-Z]{2,}[A-Z0-9]*\d")
CREDIT_RE = re.compile(r"^\s*(\d+)\s*\(\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)\s*\)")


# ----------------------------------------------------------------- helpers
term_key = C.term_key   # '2024-2' -> (2024, 2); raw folders 'T2-67' are renamed with C.ce_term on reading


def clean(v) -> str:
    s = "" if v is None else str(v)
    return "" if s.strip().lower() == "nan" else re.sub(r"\s+", " ", s).strip()


def find_col(header: list[str], pattern: str):
    for i, h in enumerate(header):
        if re.match(pattern, h):
            return i
    return None


def header_row(df: pd.DataFrame, must=("รหัสวิชา", "ผู้สอน")):   # column titles "course code", "instructor"
    for i in range(min(15, len(df))):
        row = " ".join(df.iloc[i].fillna("").astype(str))
        if all(m in row for m in must):
            return i
    return None


def is_person(key: str) -> bool:
    return not (not key or key in C.NAME_JUNK or key.startswith(C.EXTERNAL_PREFIX)
                or re.fullmatch(r"[A-Za-z]{1,3}\d*", key) or any(w in key for w in C.NAME_JUNK_SUBSTR))


def split_names(cell) -> tuple[list[str], bool]:
    """Instructor cell -> (list of first-name keys, has_external_lecturer)."""
    s = clean(cell)
    if not s:
        return [], False
    external = any(w in s for w in C.EXTERNAL_WORDS)
    s = re.sub(r"\(.*?\)", "", s)
    out = []
    for part in re.split(r"[,+/]|และ", s):          # "และ" = "and"
        p = part.strip()
        if not p or any(w in p for w in C.EXTERNAL_WORDS):
            continue
        p = re.sub(C.TITLE_PATTERN, "", p).strip()
        p = re.sub(r"^(ดร\.)\s*", "", p)           # "ดร." = Dr.
        if not p or any(w in p for w in C.NAME_SKIP_WORDS) or re.match(r"^[\d\s\-.]+$", p):
            continue
        key = p.split()[0].strip(".")
        key = C.NAME_FIX.get(key, key)
        if key.startswith(C.EXTERNAL_PREFIX):
            external = True
            continue
        if not is_person(key):
            continue
        if key not in out:
            out.append(key)
    return out, external


def possible_duplicates(names) -> pd.DataFrame:
    """Pairs of name keys that look like spelling variants of one person (for a human to check)."""
    import difflib
    names = sorted(set(names))
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = difflib.SequenceMatcher(None, a, b).ratio()
            if r >= 0.8:
                pairs.append(dict(name_a=a, name_b=b, similarity=round(r, 2)))
    return pd.DataFrame(pairs, columns=["name_a", "name_b", "similarity"])


def parse_slot(cell):
    m = SLOT_RE.match(clean(cell))
    if not m:
        return None
    p1 = int(m.group(2))
    p2 = int(m.group(3) or p1)
    return m.group(1), min(p1, p2), max(p1, p2)


def parse_program(raw: str, cohort_raw: str):
    """Programme cell -> (program code, transfer flag, group no., cohort year)."""
    s = clean(raw)
    m = re.match(r"^(25\d\d)\s*-\s*(.*)$", s)        # e.g. '2564-กราฟิกดีไซน์ ...'
    cohort = int(m.group(1)) - C.BE_OFFSET if m else None   # B.E. cohort year -> Gregorian
    if m:
        s = m.group(2)
    code = next((c for pat, c in C.PROGRAM_MAP if re.search(pat, s)), "EXT" if s else "")
    transfer = "เทียบโอน" in s                       # credit-transfer group
    g = re.search(r"หมู่\s*(\d+)", s)               # "หมู่" = section/group number
    group_no = int(g.group(1)) if g else 1
    if cohort is None:
        c = re.search(r"25\d\d", clean(cohort_raw))
        cohort = int(c.group(0)) - C.BE_OFFSET if c else None
    return code, transfer, group_no, cohort


def parse_credit(raw: str):
    m = CREDIT_RE.match(clean(raw))
    if m:
        return tuple(int(x) for x in m.groups())
    n = re.match(r"^\s*(\d+)", clean(raw))
    return (int(n.group(1)) if n else None, None, None, None)


def room_norm(raw: str) -> str:
    s = clean(raw).replace("\n", " ")
    if s in ("", "-", "ห้อง"):                       # "ห้อง" = room (column title)
        return ""
    m = re.search(r"\b(\d{4,5})\b", s)
    if m:
        return m.group(1)
    low = s.lower()
    if "training" in low:
        return "TRAINING"
    if "mirot" in low:
        return "MIROT"
    return s


def role_category(status: str) -> str:
    s = clean(status)
    if s.startswith("รอง"):                          # "deputy ..." (deputy dean, deputy director)
        return "associate_admin"          # รองคณบดี, รองผู้อำนวยการ ...
    if s in ("คณบดี",) or s.startswith("ผู้อำนวยการ"):   # dean, director
        return "top_admin"
    if "อธิการ" in s:                                # president / vice-president of the university
        return "top_admin"
    if s.startswith("ประธานโปรแกรม"):                # programme chair
        return "program_chair"
    return "lecturer"


# ----------------------------------------------------------------- discovery
def discover_terms(raw_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for d in sorted(p for p in raw_dir.rglob("*") if p.is_dir()):
        m = re.fullmatch(r"(T[123])-(\d\d)", d.name)
        if not m or m.group(1) not in C.TERMS_INCLUDED:
            continue
        cand = [f for f in d.iterdir()
                if f.suffix.lower() in (".xls", ".xlsx") and not f.name.startswith("~$")
                and not ("(ส-อา)" in f.name and "วิชาเอก" not in f.name)]   # skip weekend-only files
        if not cand:
            continue
        cand.sort(key=lambda f: (("รวม" not in f.name), f.name))        # prefer the combined ("รวม") workbook
        if len(cand) > 1:
            print(f"[warn] {d.name}: several workbooks, using {cand[0].name}")
        files[C.ce_term(d.name)] = cand[0]   # 'T1-69' -> '2026-1'
    return dict(sorted(files.items(), key=lambda kv: term_key(kv[0])))


# ----------------------------------------------------------------- readers
def read_main(term: str, path: Path, log: dict):
    xl = pd.ExcelFile(path)
    for sh in xl.sheet_names:
        if re.search(C.SKIP_SHEET_PATTERN, sh):
            continue
        df = pd.read_excel(path, sheet_name=sh, header=None, dtype=str)
        h = header_row(df)
        if h is None:
            continue
        hdr = [re.sub(r"\s+", "", str(v)) for v in df.iloc[h]]
        # Thai column titles: รหัสวิชา course code, ชื่อวิชา course title, ผู้สอน instructor, สาขา programme,
        # เข้า... cohort, จน.สูงสุด max students, จน.(ที่)รับ accepted, คาบN / ห้องN periods / room of meeting N
        if not any(x.startswith("คาบ1") for x in hdr):
            continue
        col = {k: find_col(hdr, p) for k, p in {
            "code": r"^รหัสวิชา", "sec": r"^Sec", "title": r"^ชื่อวิชา", "credit": r"^น\(",
            "teacher": r"^ผู้สอน", "prog": r"^สาขา", "cohort": r"^เข้าปี",
            "max": r"^จน\.สูงสุด", "accepted": r"^จน\.(ที่)?รับ", "nper": r"^จน\.คาบ",
            "t1": r"^คาบ1", "r1": r"^ห้อง1", "t2": r"^คาบ2", "r2": r"^ห้อง2", "note": r"^หมายเหตุ",
        }.items()}
        log["sheet"] = sh
        rows = []
        for i in range(h + 1, len(df)):
            r = df.iloc[i]
            get = lambda k: clean(r[col[k]]) if col[k] is not None else ""  # noqa: E731
            code = get("code").replace(" ", "")
            if not code:
                continue
            if not CODE_RE.match(code):
                reason = ("free-elective placeholder" if re.fullmatch(r"000[A-Z]\d+", code)
                          else "not a course code (note or footer row)")
                log["skipped"].append(dict(term=term, excel_row=i + 1, code=code if reason.startswith("free") else "",
                                           reason=reason))
                continue
            rows.append(dict(excel_row=i + 1, code=code, sec=get("sec"), title=get("title"),
                             credit=get("credit"), teacher=r[col["teacher"]] if col["teacher"] is not None else "",
                             prog=get("prog"), cohort=get("cohort"), max=get("max"), accepted=get("accepted"),
                             nper=get("nper"), t1=get("t1"), r1=get("r1"), t2=get("t2"), r2=get("r2"),
                             note=get("note")))
        return rows
    log["error"] = "no main timetable sheet found"
    return []


def read_ge(term: str, path: Path):
    xl = pd.ExcelFile(path)
    out = []
    for sh in xl.sheet_names:
        if not re.search(C.GE_SHEET_PATTERN, sh) or "ส-อา" in sh:
            continue
        df = pd.read_excel(path, sheet_name=sh, header=None, dtype=str)
        h = header_row(df)
        if h is None:
            continue
        hdr = [re.sub(r"\s+", "", str(v)) for v in df.iloc[h]]
        cc, cs, ct, cn, cy, cti = (find_col(hdr, p) for p in
                                   (r"^รหัสวิชา", r"^Sec", r"^ผู้สอน", r"^จำนวน|^จน", r"^เฉพาะเข้าปี", r"^ชื่อวิชา"))
        for i in range(h + 1, len(df)):
            r = df.iloc[i]
            code = clean(r[cc]).replace(" ", "")
            if not CODE_RE.match(code):
                continue
            names, ext = split_names(r[ct]) if ct is not None else ([], False)
            out.append(dict(term=term, sheet=sh, code=code, sec=clean(r[cs]) if cs is not None else "",
                            title=clean(r[cti]) if cti is not None else "",
                            cohort_only=clean(r[cy]) if cy is not None else "",
                            n_students=pd.to_numeric(clean(r[cn]), errors="coerce") if cn is not None else None,
                            names=names, external=ext))
    return out


def read_workload(term: str, path: Path):
    xl = pd.ExcelFile(path)
    sh = next((s for s in xl.sheet_names if "สรุปภาระ" in s), None)     # the workload-summary sheet
    if sh is None:
        return []
    df = pd.read_excel(path, sheet_name=sh, header=None, dtype=str)
    hours_col = None
    for i in range(min(15, len(df))):
        row = [clean(v) for v in df.iloc[i]]
        js = [j for j, v in enumerate(row) if v.startswith("จน.วิชา")]     # "number of courses" columns
        if js:
            hours_col = js[0] + 1
            break
    out = []
    for _, r in df.iterrows():
        if not clean(r[0]).isdigit():
            continue
        full = clean(r[1])
        rank = C.RANK_EN["ศ." if re.match(r"^ศ\.", full) else "รศ." if full.startswith("รศ")
                         else "ผศ." if full.startswith("ผศ") else "อ."]
        key = re.sub(r"^(ดร\.)\s*", "", re.sub(C.TITLE_PATTERN, "", full)).split()
        if not key:
            continue
        name = C.NAME_FIX.get(key[0].strip("."), key[0].strip("."))
        if not is_person(name):
            continue
        hrs = pd.to_numeric(clean(r[hours_col]), errors="coerce") if hours_col is not None else None
        out.append(dict(term=term, name=name, rank=rank, role=role_category(r[3]), official_hours=hrs))
    return out


# ----------------------------------------------------------------- instructor codes
def build_instructor_map(first_seen: dict[str, str]) -> pd.DataFrame:
    """Keep codes stable across re-runs: reuse the private map, append new names."""
    C.PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    path = C.PRIVATE_DIR / "instructor_map.csv"
    old = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=["instr_id", "name_key", "first_term"])
    known = dict(zip(old.name_key, old.instr_id))
    n = max([int(x[1:]) for x in old.instr_id] + [0])
    new = []
    for name, term in sorted(first_seen.items(), key=lambda kv: (term_key(kv[1]), kv[0])):
        if name not in known:
            n += 1
            known[name] = f"I{n:03d}"
            new.append(dict(instr_id=known[name], name_key=name, first_term=term))
    m = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
    m.to_csv(path, index=False, encoding="utf-8-sig")
    return m


# ----------------------------------------------------------------- main
def main():
    terms = discover_terms(C.RAW_DIR)
    if not terms:
        sys.exit(f"No T1-xx/T2-xx folders with workbooks found under {C.RAW_DIR}")
    print(f"Found {len(terms)} terms: {', '.join(terms)}")

    logs, raw_main, raw_ge, raw_wl = {}, {}, {}, {}
    for term, path in terms.items():
        logs[term] = dict(file=path.name, sheet=None, skipped=[], error=None)
        raw_main[term] = read_main(term, path, logs[term])
        raw_ge[term] = read_ge(term, path)
        raw_wl[term] = read_workload(term, path)
        print(f"  {term}: {len(raw_main[term])} rows (sheet '{logs[term]['sheet']}'), "
              f"{len(raw_ge[term])} GE rows, {len(raw_wl[term])} workload rows")

    # instructor codes, ordered by first appearance
    first_seen: dict[str, str] = {}
    for term in terms:
        names = [n for r in raw_main[term] for n in split_names(r["teacher"])[0]]
        names += [n for g in raw_ge[term] for n in g["names"]]
        names += [w["name"] for w in raw_wl[term]]
        for n in names:
            first_seen.setdefault(n, term)
    imap = build_instructor_map(first_seen)
    possible_duplicates(first_seen).to_csv(C.PRIVATE_DIR / "possible_name_duplicates.csv", index=False,
                                           encoding="utf-8-sig")
    code_of = dict(zip(imap.name_key, imap.instr_id))

    sections, groups, teach, meetings, unparsed, notes = [], [], [], [], [], []
    for term in terms:
        year = term_key(term)[0]
        by_sec = defaultdict(list)
        for r in raw_main[term]:
            by_sec[(r["code"], r["sec"])].append(r)
        units = []   # (code, sec, sec_id, rows)
        for (code, sec), rows in by_sec.items():
            # rows with the same code+sec but different time slots are different classes
            # (e.g. sec AA listed for two programmes at two times); rows without slots join the first one
            sig = lambda r: (r["t1"], room_norm(r["r1"]), r["t2"], room_norm(r["r2"]))  # noqa: E731
            parts: dict = {}
            for r in rows:
                key = sig(r) if (r["t1"] or r["t2"]) else None
                parts.setdefault(key, []).append(r)
            keyed = [k for k in parts if k is not None]
            if parts.get(None):
                if keyed:
                    parts[keyed[0]] = parts[keyed[0]] + parts.pop(None)
                else:
                    keyed = [None]
            for n, k in enumerate(keyed):
                sid = f"{term}:{code}:{sec}" + (f"#{n + 1}" if n else "")
                units.append((code, sec, sid, parts[k]))
        for code, sec, sid, rows in units:
            r0 = rows[0]
            cr, lec, lab, self_h = parse_credit(r0["credit"])
            names, ext = [], False
            for r in rows:
                nm, e = split_names(r["teacher"])
                names += [n for n in nm if n not in names]
                ext |= e
            ids = [code_of[n] for n in names]
            maxes = [pd.to_numeric(r["max"], errors="coerce") for r in rows]
            sections.append(dict(term=term, sec_id=sid, code=code, sec=sec, title=r0["title"],
                                 credit_str=r0["credit"], credits=cr, lecture_h=lec, lab_h=lab,
                                 periods_per_week=pd.to_numeric(r0["nper"], errors="coerce"),
                                 max_students=pd.Series(maxes).sum(min_count=1),
                                 n_rows=len(rows), n_instructors=len(ids), external_lecturer=ext,
                                 instructors=";".join(ids)))
            if r0["note"]:   # free-text notes often name instructors -> keep private
                notes.append(dict(term=term, sec_id=sid, note=r0["note"]))
            for i in ids:
                teach.append(dict(term=term, sec_id=sid, instr_id=i, share=round(1 / len(ids), 4)))
            seen_groups = set()
            for r in rows:
                prog, transfer, gno, cohort = parse_program(r["prog"], r["cohort"])
                gid = f"{prog}{'-T' if transfer else ''}-{cohort or 'NA'}-{gno}"
                if gid in seen_groups:
                    continue
                seen_groups.add(gid)
                groups.append(dict(term=term, sec_id=sid, group_id=gid, program=prog, transfer=transfer,
                                   cohort=cohort, year_level=(year - cohort + 1) if cohort else None,
                                   group_no=gno, max_students=pd.to_numeric(r["max"], errors="coerce")))
            seen_meet = set()
            for r in rows:
                for k, (tc, rc) in enumerate((("t1", "r1"), ("t2", "r2")), start=1):
                    if not r[tc] or r[tc] == "-":
                        continue
                    s = parse_slot(r[tc])
                    if s is None:
                        unparsed.append(dict(term=term, sec_id=sid, excel_row=r["excel_row"], value=r[tc]))
                        continue
                    day, p1, p2 = s
                    day = C.THAI_DAY[day]                      # Thai letter -> Mon..Sun
                    key = (day, p1, p2, room_norm(r[rc]))
                    if key in seen_meet:
                        continue
                    seen_meet.add(key)
                    meetings.append(dict(term=term, sec_id=sid, meeting_no=k, day=day, p_start=p1, p_end=p2,
                                         n_periods=p2 - p1 + 1, weekend=day in C.WEEKEND,
                                         room=C.room_en(key[3]), room_raw=clean(r[rc]),
                                         period_minutes=C.period_minutes(term)))

    ge_rows = []
    for term in terms:
        for g in raw_ge[term]:
            ids = [code_of[n] for n in g["names"]]
            ge_rows.append(dict(term=term, sheet=g["sheet"], code=g["code"], sec=g["sec"], title=g["title"],
                                cohort_only=g["cohort_only"], n_students=g["n_students"],
                                instructors=";".join(ids), external_lecturer=g["external"]))
    wl = [dict(term=w["term"], instr_id=code_of[w["name"]], rank=w["rank"], role=w["role"],
               official_hours=w["official_hours"]) for t in terms for w in raw_wl[t]]

    S, G, T, M = (pd.DataFrame(x) for x in (sections, groups, teach, meetings))
    GE, WL, U = pd.DataFrame(ge_rows), pd.DataFrame(wl).drop_duplicates(["term", "instr_id"]), pd.DataFrame(unparsed)
    SK = pd.DataFrame([s for t in terms for s in logs[t]["skipped"]])

    # instructors seen per term (public, codes only)
    seen = pd.concat([T[["term", "instr_id"]], WL[["term", "instr_id"]]]).drop_duplicates()
    seen["k"] = seen.term.map(term_key)
    inst = seen.sort_values("k").groupby("instr_id").agg(first_term=("term", "first"), last_term=("term", "last"),
                                                       n_terms=("term", "nunique")).reset_index()
    rooms = (M[M.room != ""].groupby("room").agg(n_meetings=("sec_id", "size"), first_term=("term", "first"),
                                                last_term=("term", "last")).reset_index()
             .sort_values("n_meetings", ascending=False))

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = {"sections": S, "section_groups": G, "section_instructors": T, "meetings": M,
           "ge_sections": GE, "instructor_terms": WL, "instructors": inst, "rooms_observed": rooms,
           "unparsed_slots": U, "skipped_rows": SK}
    for name, df in out.items():
        df.to_csv(C.PROCESSED_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(notes).to_csv(C.PRIVATE_DIR / "section_notes.csv", index=False, encoding="utf-8-sig")

    # ---------------- per-term summary + report
    summ = []
    for term in terms:
        s, m = S[S.term == term], M[M.term == term]
        summ.append(dict(
            term=term, file=logs[term]["file"], sheet=logs[term]["sheet"],
            sections=len(s), with_meetings=s.sec_id.isin(m.sec_id).sum(),
            no_meeting=(~s.sec_id.isin(m.sec_id)).sum(), meetings=len(m), weekend_meetings=int(m.weekend.sum()),
            meetings_no_room=int((m.room == "").sum()), instructors=T[T.term == term].instr_id.nunique(),
            no_instructor=int((s.n_instructors == 0).sum()), external=int(s.external_lecturer.sum()),
            groups=G[G.term == term].group_id.nunique(), rooms=m[m.room != ""].room.nunique(),
            ge_sections=int((GE.term == term).sum()) if len(GE) else 0,
            workload_rows=int((WL.term == term).sum()) if len(WL) else 0,
            unparsed_slots=int((U.term == term).sum()) if len(U) else 0,
            skipped_rows=int((SK.term == term).sum()) if len(SK) else 0,
            period_minutes=C.period_minutes(term), error=logs[term]["error"] or ""))
    SUM = pd.DataFrame(summ)
    SUM.to_csv(C.PROCESSED_DIR / "term_summary.csv", index=False, encoding="utf-8-sig")

    (C.RESULTS_DIR / "dataset").mkdir(parents=True, exist_ok=True)
    with open(C.RESULTS_DIR / "dataset" / "quality_report.md", "w", encoding="utf-8") as f:
        f.write("# Phase 1 data quality report\n\n")
        f.write(f"Terms read: {len(terms)} | sections: {len(S)} | meetings: {len(M)} | "
                f"instructor codes: {len(imap)} | rooms observed: {len(rooms)}\n\n")
        f.write("## Per term\n\n" + md_table(SUM.drop(columns=["error"])) + "\n\n")
        if (SUM.error != "").any():
            f.write("## Errors\n\n" + md_table(SUM[SUM.error != ""][["term", "error"]]) + "\n\n")
        f.write("## Slot cells that could not be read\n\n")
        f.write(md_table(U.drop_duplicates()) + "\n\n")
        f.write("## Rows skipped\n\n")
        f.write((md_table(SK.groupby(["term", "reason"]).size().rename("rows").reset_index())
                 if len(SK) else "none") + "\n\n")
        f.write("## Programme codes\n\n" + md_table(G.groupby("program").size().rename("section-group rows")
                .reset_index()) + "\n\n")
        f.write("## Roles in workload sheets\n\n" + md_table(WL.groupby(["role"]).size().rename("instructor-terms")
                .reset_index() if len(WL) else None) + "\n")
    # safety check: no instructor name key may appear in the anonymised outputs
    leaks = {}
    for f in list(C.PROCESSED_DIR.glob("*.csv")) + [C.RESULTS_DIR / "dataset" / "quality_report.md"]:
        text = f.read_text(encoding="utf-8-sig")
        hit = [n for n in imap.name_key if n in text]
        if hit:
            leaks[f.name] = len(hit)
    print("Anonymisation check:", "OK, no instructor names found" if not leaks else f"NAMES FOUND in {leaks}")
    print(f"Done. Processed files in {C.PROCESSED_DIR}, report in {C.RESULTS_DIR / 'dataset' / 'quality_report.md'}")


if __name__ == "__main__":
    main()
