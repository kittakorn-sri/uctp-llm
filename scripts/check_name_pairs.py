"""Check the possible duplicate instructor names in data/private/possible_name_duplicates.csv.

For each pair it prints only instructor codes and terms (no names): the terms each code appears in, the terms
where both appear, and in those terms how many sections each teaches and whether they share a section.
Two spellings of one person matter for the constraints only if both appear in the same term.

    cd ~/work/uctp-llm
    python scripts/check_name_pairs.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRIV, PROC = ROOT / "data" / "private", ROOT / "data" / "processed"

imap = pd.read_csv(PRIV / "instructor_map.csv", dtype=str, encoding="utf-8-sig")
pairs = pd.read_csv(PRIV / "possible_name_duplicates.csv", dtype=str, encoding="utf-8-sig")
code_of = dict(zip(imap.name_key.str.strip(), imap.instr_id))

# every processed table that links a term to an instructor code
rows = []
for f in sorted(PROC.glob("*.csv")):
    df = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
    if {"term", "instr_id"} <= set(df.columns):
        cols = ["term", "instr_id"] + (["sec_id"] if "sec_id" in df.columns else [])
        rows.append(df[cols].assign(file=f.name))
seen = pd.concat(rows, ignore_index=True)

for k, p in pairs.iterrows():
    a, b = code_of.get(str(p.name_a).strip()), code_of.get(str(p.name_b).strip())
    print(f"\npair {k + 1}: {a} vs {b}  (similarity {p.similarity})")
    if a is None or b is None:
        print("  a name in this pair has no code (not a person, or dropped); nothing to check")
        continue
    ta = sorted(set(seen.term[seen.instr_id == a]))
    tb = sorted(set(seen.term[seen.instr_id == b]))
    print(f"  {a} terms: {', '.join(ta) or '-'}")
    print(f"  {b} terms: {', '.join(tb) or '-'}")
    both = sorted(set(ta) & set(tb))
    if not both:
        print("  -> never in the same term: no effect on any instance")
        continue
    print(f"  -> BOTH in: {', '.join(both)}")
    for t in both:
        s = seen[(seen.term == t) & seen.sec_id.notna()] if "sec_id" in seen else seen.iloc[0:0]
        sa, sb = set(s.sec_id[s.instr_id == a]), set(s.sec_id[s.instr_id == b])
        print(f"     {t}: {a} {len(sa)} sections, {b} {len(sb)} sections, shared {len(sa & sb)}")
