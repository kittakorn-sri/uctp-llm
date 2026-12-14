"""Phase 2: score the real (human-made) timetables of all terms with the constraint checker.

Output (results/):
  results/check_real/hard_by_term.csv      hard-constraint violation counts per term
  results/check_real/soft_by_term.csv      soft-constraint penalties per term (unweighted) + info columns
  results/check_real/violations.csv        one row per violation, for inspection
  results/check_real/instructor_terms.csv  per instructor-term metrics (loads, days, S5/S12/S13, GE gaps)
  results/check_real/group_terms.csv       per student-group-term metrics (S8, S12, S10b)
  results/check_real/report.md             summary

Run from the project folder:
    cd ~/work/uctp-llm
    nohup python scripts/check_real.py > logs/check_real.log 2>&1 &
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
import config as C  # noqa: E402
from checker import evaluate  # noqa: E402
from instance import list_terms, load_term  # noqa: E402
from runner import md_table  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    hard, soft, viol, pins, pgrp = [], [], [], [], []
    for term in list_terms():
        inst = load_term(term)
        r = evaluate(inst, inst.meetings)
        hard.append(dict(term=term, **r.hard))
        soft.append(dict(term=term, **r.soft, **r.info))
        viol.append(r.violations)
        pins.append(r.per_instructor)
        pgrp.append(r.per_group)
        h = {k: v for k, v in r.hard.items() if v}
        print(f"{term}: hard {h if h else 'none'}")

    H, S = pd.DataFrame(hard), pd.DataFrame(soft)
    V, PI, PG = pd.concat(viol), pd.concat(pins), pd.concat(pgrp)
    out = C.RESULTS_DIR / "check_real"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in (("hard_by_term", H), ("soft_by_term", S), ("violations", V),
                     ("instructor_terms", PI), ("group_terms", PG)):
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")

    checkable_h = [c for c in H.columns if c != "term" and H[c].notna().any()]
    checkable_s = [c for c in S.columns if c.startswith("S") and S[c].notna().any()]
    with open(out / "report.md", "w", encoding="utf-8") as f:
        f.write("# Phase 2: constraint check of the real timetables\n\n")
        f.write("Not checkable yet (need faculty inputs): "
                + ", ".join(c for c in list(H.columns) + list(S.columns)
                            if (c.startswith("H") or c.startswith("S")) and H.get(c, S.get(c)).isna().all())
                + "\n\n")
        f.write("## Hard constraints (violations per term)\n\n" + md_table(H[["term"] + checkable_h]) + "\n\n")
        f.write("Total: " + ", ".join(f"{c} = {int(H[c].sum())}" for c in checkable_h) + "\n\n")
        f.write("## Soft constraints (unweighted penalties per term)\n\n" + md_table(S[["term"] + checkable_s]) + "\n\n")
        info = [c for c in S.columns if c not in checkable_s and c != "term" and not c.startswith(("S1_", "S3_", "S4_", "S6_", "S7_", "S9_"))]
        f.write("## Information\n\n" + md_table(S[["term"] + info]) + "\n\n")
        f.write("## Instructor-day loads over all terms\n\n")
        f.write(f"- instructor-terms: {len(PI)}, teaching all 5 days: {int((PI.days == 5).sum())}, "
                f"max periods in a day: {int(PI.max_day.max())}\n")
        f.write(f"- instructor-terms with S10a shortfall (fewer free 3-period blocks than expected GE sections): "
                f"{int((PI.S10a_short > 0).sum())}\n\n")
        # H3 clashes that involve team-taught sections (3+ instructors, e.g. project/seminar courses)
        h3 = V[V.constraint == "H3_instructor_clash"]
        if len(h3):
            secs = pd.concat([load_term(t).sections[["sec_id", "n_instructors"]] for t in H.term])
            team = secs.set_index("sec_id").n_instructors
            h3_team = h3.sec_ids.map(lambda x: any(team.get(s, 1) >= 3 for s in x.split(";")))
            f.write(f"## H3 instructor clashes\n\n{len(h3)} clashes in total; {int(h3_team.sum())} involve a section "
                    "taught by 3 or more instructors (project/seminar-type courses, where co-teachers usually "
                    "rotate rather than all attend every session).\n\n")
        f.write("## Most frequent violation types\n\n"
                + md_table(V.groupby("constraint").size().rename("count").reset_index()) + "\n")
    print("Done. Results in", out)


if __name__ == "__main__":
    main()
