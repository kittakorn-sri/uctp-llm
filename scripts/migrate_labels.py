"""One-off: relabel the existing dataset and results from Thai to international labels.

    python scripts/migrate_labels.py            # dry run: says what would change, writes nothing
    python scripts/migrate_labels.py --apply    # backs up, then rewrites in place

What changes (values only; no run is repeated and no number changes):
  terms     T1-69 -> 2026-1 (Buddhist-era year 2569 - 543), in every text file under data/processed,
            data/private and results, and in file and folder names under results
  days      จ อ พ ฤ ศ ส อา -> Mon Tue Wed Thu Fri Sat Sun  (data/processed and results CSV cells)
  cohorts   2564 -> 2021 in cohort columns and inside group_id (CPE-2564-1 -> CPE-2021-1)
  rooms     Thai names of rooms outside building 49 -> English (config.room_en); room_raw is left as is
  ranks     ผศ. -> Asst. Prof., ...                     (instructor_terms.rank, not part of the release)

Before --apply it writes backup_before_relabel.tar.gz with data/processed, data/private and results.
Thai course titles, raw sheet/file names and raw room strings stay in data/processed (internal); the
release built by make_release.py drops them and refuses any cell with Thai text.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "uctp"))
import config as C  # noqa: E402

TERM = re.compile(r"(?<![A-Za-z0-9])T([12])-(\d\d)(?!\d)")
THAI = re.compile("[฀-๿]")
BE_YEAR = re.compile(r"(?<!\d)(25[5-7]\d)(?!\d)")
TEXT_EXT = {".csv", ".tsv", ".json", ".jsonl", ".md", ".txt", ".yaml", ".yml"}


def ce(m):
    return f"{2500 + int(m.group(2)) - C.BE_OFFSET}-{m.group(1)}"


def relabel_terms(text: str) -> str:
    return TERM.sub(ce, text)


def be_to_ce(v: str) -> str:
    return BE_YEAR.sub(lambda m: str(int(m.group(1)) - C.BE_OFFSET), v)


def fix_cells(df: pd.DataFrame, name: str, processed: bool) -> tuple[pd.DataFrame, dict]:
    n = {}
    for c in df.columns:
        old = df[c].copy()
        if c == "day" or old.isin(list(C.THAI_DAY)).all() and old.ne("").any():
            df[c] = old.map(lambda x: C.THAI_DAY.get(x, x))
        elif c == "room" or (not processed and "room" in c and c != "room_raw"):
            df[c] = old.map(lambda x: C.room_en(x) if THAI.search(x) else x)
        elif processed and (c.startswith("cohort") or c == "group_id"):
            df[c] = old.map(be_to_ce)
        elif processed and name == "instructor_terms" and c == "rank":
            df[c] = old.map(lambda x: C.RANK_EN.get(x, x))
        k = int((df[c] != old).sum())
        if k:
            n[c] = k
    return df, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    roots = [ROOT / "data" / "processed", ROOT / "data" / "private", ROOT / "results"]
    files = [p for r in roots if r.exists() for p in sorted(r.rglob("*")) if p.is_file() and p.suffix in TEXT_EXT]
    print(f"{'APPLY' if a.apply else 'DRY RUN'}: {len(files)} text files under data/processed, data/private, results")

    if a.apply:
        bk = ROOT / "backup_before_relabel.tar.gz"
        if bk.exists():
            sys.exit(f"{bk} exists: this migration was already applied (or remove the backup to run it again)")
        with tarfile.open(bk, "w:gz") as t:
            for r in roots:
                if r.exists():
                    t.add(r, arcname=r.relative_to(ROOT))
        print(f"backup: {bk}")

    changed = 0
    for p in files:
        raw = p.read_bytes()
        bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8-sig")
        new = relabel_terms(text)
        cells = {}
        if p.suffix in (".csv", ".tsv") and new.strip():
            sep = "," if p.suffix == ".csv" else "\t"
            from io import StringIO
            df = pd.read_csv(StringIO(new), dtype=str, keep_default_na=False, sep=sep)
            processed = "processed" in p.parts
            df, cells = fix_cells(df, p.stem, processed)
            if cells:
                new = df.to_csv(index=False, sep=sep, lineterminator="\n")
        if new != text:
            changed += 1
            nterm = len(TERM.findall(text))
            print(f"  {p.relative_to(ROOT)}: {nterm} term labels" + (f", cells {cells}" if cells else ""))
            if a.apply:
                p.write_bytes((b"\xef\xbb\xbf" if bom else b"") + new.encode("utf-8"))

    # file and folder names (deepest first)
    renames = []
    for r in roots[2:]:
        if r.exists():
            for p in sorted(r.rglob("*"), key=lambda q: -len(q.parts)):
                if TERM.search(p.name):
                    renames.append((p, p.with_name(relabel_terms(p.name))))
    for old, new in renames:
        print(f"  rename {old.relative_to(ROOT)} -> {new.name}")
        if a.apply:
            old.rename(new)

    print(f"{changed} files {'changed' if a.apply else 'would change'}, {len(renames)} renames")
    # what Thai text is left (internal columns only are expected)
    left = {}
    for r in roots[:1] + roots[2:]:
        for p in sorted(r.rglob("*.csv")) if r.exists() else []:
            try:
                df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            except Exception:
                continue
            for c in df.columns:
                k = sum(1 for x in df[c] if THAI.search(x))
                if k:
                    left[f"{p.relative_to(ROOT)}:{c}"] = k
    if a.apply:
        print("Thai text left (expected only in internal columns: title, sheet, file, room_raw, value):")
        for k, v in left.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
