"""Paired comparison of every heuristic in one or more evaluate runs against a chosen reference.

    python scripts/ablate_report.py --ref kempe_best results/evaluate/abl20_time results/evaluate/abl60_time ...

For each run folder (runs.csv of scripts/evaluate.py): mean objective, mean ratio to the reference on the same
(term, seed), wins/losses and a two-sided paired permutation test. Writes ablation_vs_<ref>.md beside it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uctp"))
from runner import md_table, perm_test  # noqa: E402


def report(folder: Path, ref: str) -> pd.DataFrame:
    R = pd.read_csv(folder / "runs.csv").dropna(subset=["objective"])
    P = R.pivot_table(index=["term", "seed"], columns="heuristic", values="objective")
    if ref not in P:
        raise SystemExit(f"{folder}: no heuristic named {ref}; have {list(P.columns)}")
    rows = []
    for h in P.columns:
        both = pd.DataFrame({"h": P[h], "r": P[ref]}).dropna()
        d = (both.h - both.r).tolist()
        rows.append(dict(heuristic=h, runs=len(both), mean=round(both.h.mean(), 1),
                         ratio_vs_ref=round((both.h / both.r).mean(), 4),
                         wins=int(sum(x < -1e-9 for x in d)), losses=int(sum(x > 1e-9 for x in d)),
                         p=None if h == ref else round(perm_test(d), 4)))
    return pd.DataFrame(rows).sort_values("ratio_vs_ref")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--ref", default="kempe_best")
    a = ap.parse_args()
    for f in map(Path, a.folders):
        t = report(f, a.ref)
        text = f"## {f.name}: ratio < 1 = better than {a.ref}\n\n" + md_table(t) + "\n"
        (f / f"ablation_vs_{a.ref}.md").write_text(text, encoding="utf-8")
        print(text, flush=True)
