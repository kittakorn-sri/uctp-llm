"""Tables and figures of the paper from one round of results (runs_round2.zip unpacked into a folder).

    python paper_tables.py <results_root> <out_dir>
    python analysis/paper_tables.py results_paper results_paper/tables      # in the repository

<results_root> is the folder that holds results/, or the results folder itself (results_paper/). Reads:
  results/evaluate/{test20,test60,old60,test240}/runs.csv   test runs (one batch per budget)
  results/evolve/*/run.json, results/llm4ad*/*/run.json, results/irace/*/run.json   design runs
  results/cpsat/summary*.csv                                CP-SAT objective and lower bound
Writes CSV tables, LaTeX tables and two figures (PDF and PNG) to <out_dir>, and prints a summary.

Statistics (Section 5 of the paper): per (term, seed) pair, ratio = cost(heuristic) / cost(Kempe SA);
mean ratio with a t-based 95% CI; two-sided paired permutation test on the mean difference of costs
(20,000 sign flips, fixed seed); Holm adjustment over the comparisons of each table. Failed runs are
counted; a pair with a failed run is left out of that heuristic's statistics only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REF = "kempe_sa"
BUDGETS = [("test20", "20 s"), ("test60", "60 s"), ("test240", "240 s"), ("old60", "Older terms, 60 s")]
GROUPS = {  # display order and group of every heuristic name that evaluate.py gives
    "baseline": "human", "baseline_AA": "human", "kempe_sa": "human", "kempe_costmove": "human",
    "human_best2": "ablation", "human_best4": "ablation", "human_best10": "ablation",
    "move_s0": "EoH move", "move_s1": "EoH move", "move_s2": "EoH move",
    "reevo_s0": "LLM4AD", "hillclimb_s0": "LLM4AD", "mcts_s0": "LLM4AD",
    "reevo_think_s0": "LLM4AD (thinking)", "hillclimb_think_s0": "LLM4AD (thinking)",
    "mcts_think_s0": "LLM4AD (thinking)",
    "ops_s0": "EoH ops", "ops_s1": "EoH ops", "ops_s2": "EoH ops",
    "ops_q25_s0": "EoH ops (other LLM)", "ops_gpt_s0": "EoH ops (other LLM)",
    "irace_s0": "irace", "irace_s1": "irace", "irace_s2": "irace",
}
LABEL = {"baseline": "Plain SA", "baseline_AA": "Plain SA (A/A copy)", "kempe_sa": "Kempe SA",
         "kempe_costmove": "Kempe + cost move", "human_best2": "Best-of-2", "human_best4": "Best-of-4",
         "human_best10": "Best-of-10", "reevo_s0": "ReEvo", "hillclimb_s0": "(1+1)-EPS",
         "mcts_s0": "MCTS-AHD", "reevo_think_s0": "ReEvo", "hillclimb_think_s0": "(1+1)-EPS",
         "mcts_think_s0": "MCTS-AHD", "ops_q25_s0": "EoH, Qwen2.5-Coder", "ops_gpt_s0": "EoH, gpt-oss"}
for k in range(3):
    LABEL[f"move_s{k}"] = f"EoH, seed {k}"
    LABEL[f"ops_s{k}"] = f"EoH, Qwen3.8, seed {k}"
    LABEL[f"irace_s{k}"] = f"Seed {k}"
# header row shown above each block of rows in the table and the figure
HEADER = {"human": "Human designs", "ablation": "Ablation controls: plain SA with best-of-k relocation",
          "EoH move": "LLM, free code", "LLM4AD": "LLM, free code",
          "LLM4AD (thinking)": "LLM, free code, thinking on",
          "EoH ops": "LLM, operator library", "EoH ops (other LLM)": "LLM, operator library",
          "irace": "irace, operator library (no LLM)"}
POOLS = {"EoH free code (3 seeds)": [f"move_s{k}" for k in range(3)],
         "EoH operators (3 seeds)": [f"ops_s{k}" for k in range(3)],
         "irace (3 seeds)": [f"irace_s{k}" for k in range(3)]}
PAIRS = [("EoH operators (3 seeds)", "irace (3 seeds)"), ("EoH free code (3 seeds)", "EoH operators (3 seeds)")]
# pooled LLM setup against a single human heuristic other than the reference
VS_HUMAN = [("EoH operators (3 seeds)", "kempe_costmove")]
# extra rows for the supplementary tables only: outside Table 4, so not part of its Holm adjustment (p_holm empty)
SUPPLEMENT_ONLY = [("EoH free code (3 seeds)", "human_best4")]


def perm_p(d, n=20000, seed=0):
    """Two-sided paired permutation test (random sign flips) on the mean of differences d."""
    d = np.asarray(d, float)
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    obs = abs(d.mean())
    return float((np.sum(np.abs((flips * d).mean(axis=1)) >= obs - 1e-12) + 1) / (n + 1))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def ratio_stats(a, b):
    """a, b: costs on the same pairs. Mean of a/b with t 95% CI, wins (a<b), losses, permutation p on a-b."""
    r = a / b
    m, se = r.mean(), r.std(ddof=1) / np.sqrt(len(r))
    h = stats.t.ppf(0.975, len(r) - 1) * se
    return dict(n=len(r), ratio=m, lo=m - h, hi=m + h, wins=int((a < b - 1e-9).sum()),
                losses=int((a > b + 1e-9).sum()), p=perm_p(a - b))


def res_dir(root):
    """The folder that holds evaluate/, evolve/, irace/, cpsat/ ...: root/results, or root itself
    (results_paper/ in the repository)."""
    return root / "results" if (root / "results" / "evaluate").is_dir() else root


def load_runs(root, tag):
    f = res_dir(root) / "evaluate" / tag / "runs.csv"
    if not f.exists():
        return None
    R = pd.read_csv(f)
    return R.drop_duplicates(["heuristic", "term", "seed"], keep="last")


def table_vs_ref(R):
    P = R.pivot_table(index=["term", "seed"], columns="heuristic", values="objective", aggfunc="first")
    fail = R[R.objective.isna()].groupby("heuristic").size()
    rows = []
    for h in [h for h in GROUPS if h in P.columns and h != REF] + [h for h in P.columns if h not in GROUPS]:
        ok = P[[h, REF]].dropna()
        s = ratio_stats(ok[h].to_numpy(), ok[REF].to_numpy())
        rows.append(dict(heuristic=h, label=LABEL.get(h, h), group=GROUPS.get(h, "other"),
                         failed=int(fail.get(h, 0)), mean_cost=ok[h].mean(), **s))
    T = pd.DataFrame(rows)
    T["p_holm"] = holm(T.p)
    return T, P


def pooled(P, names):
    cols = [c for c in names if c in P.columns]
    return P[cols].mean(axis=1) if cols else None


def table_pools(P):
    rows = []
    pools = {k: pooled(P, v) for k, v in POOLS.items()}
    for k, s in pools.items():
        if s is None:
            continue
        ok = pd.concat([s, P[REF]], axis=1).dropna()
        rows.append(dict(comparison=f"{k} vs Kempe SA", **ratio_stats(ok.iloc[:, 0].to_numpy(), ok.iloc[:, 1].to_numpy())))
    for a, b in PAIRS:
        if pools.get(a) is None or pools.get(b) is None:
            continue
        ok = pd.concat([pools[a], pools[b]], axis=1).dropna()
        rows.append(dict(comparison=f"{a} vs {b}", **ratio_stats(ok.iloc[:, 0].to_numpy(), ok.iloc[:, 1].to_numpy())))
    for a, h in VS_HUMAN:
        if pools.get(a) is None or h not in P.columns:
            continue
        ok = pd.concat([pools[a], P[h]], axis=1).dropna()
        rows.append(dict(comparison=f"{a} vs {LABEL[h]}", **ratio_stats(ok.iloc[:, 0].to_numpy(), ok.iloc[:, 1].to_numpy())))
    T = pd.DataFrame(rows)
    if len(T):
        T["p_holm"] = holm(T.p)
    extra = []
    for a, h in SUPPLEMENT_ONLY:
        if pools.get(a) is None or h not in P.columns:
            continue
        ok = pd.concat([pools[a], P[h]], axis=1).dropna()
        extra.append(dict(comparison=f"{a} vs {LABEL[h]}", **ratio_stats(ok.iloc[:, 0].to_numpy(), ok.iloc[:, 1].to_numpy())))
    if extra:
        T = pd.concat([T, pd.DataFrame(extra)], ignore_index=True)
    return T


def design_costs(root):
    rows = []
    for f in sorted(res_dir(root).glob("*/*/run.json")):
        kind = f.parent.parent.name
        if kind not in ("evolve", "llm4ad", "llm4ad_think", "irace"):
            continue
        d = json.loads(f.read_text())
        rows.append(dict(run=f.parent.name, kind=kind, model=(d.get("model_info") or {}).get("model") or d.get("model"),
                         digest=((d.get("model_info") or {}).get("digest") or "")[:12],
                         llm_calls=d.get("llm_calls"), llm_retries=d.get("llm_retries"),
                         llm_minutes=d.get("llm_minutes"), minutes=d.get("minutes") or d.get("minutes_irace"),
                         programs=d.get("candidates") or d.get("programs"),
                         train_fitness=d.get("best_train_fitness"), val_fitness=d.get("best_val_fitness"),
                         budget_runs=d.get("budget")))
    return pd.DataFrame(rows)


def cpsat_gap(root, P240):
    """Gap of the heuristics (240 s) and of CP-SAT (30 min) to the CP-SAT lower bound, per test term, and the
    objective of the real (hand-made) timetable."""
    f = sorted((res_dir(root) / "cpsat").glob("summary*.csv"))
    if not f or P240 is None:
        return None
    S = pd.read_csv(f[-1], encoding="utf-8-sig")
    rows = []
    for _, r in S.iterrows():
        t = r["term"]
        if t not in P240.index.get_level_values(0):
            continue
        sub = P240.loc[t]
        means = sub.mean()
        best_h = means.idxmin()
        rows.append(dict(term=t, lower_bound=r["cpsat_bound"], cpsat_objective=r["cpsat_objective"],
                         real_objective=1000 * r["real_hard"] + r["real_weighted_soft"], real_hard=r["real_hard"],
                         best_heuristic=best_h, best_mean=means[best_h], best_single=sub.min().min(),
                         kempe_mean=means.get(REF, np.nan)))
    G = pd.DataFrame(rows)
    for c in ("best_mean", "best_single", "kempe_mean", "cpsat_objective"):
        G[f"gap_{c}"] = (G[c] - G.lower_bound) / G.lower_bound
    return G


def latex_vs_ref(tables):
    """One LaTeX table: rows = heuristics, columns = mean ratio [Holm p] per budget."""
    names = [h for h in GROUPS if h != REF and any(h in set(T.heuristic) for T in tables.values())]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(tables) + "@{}}", r"\toprule",
             "Heuristic & " + " & ".join(lab for _, lab in BUDGETS if _ in tables) + r" \\", r"\midrule"]
    group = None
    for h in names:
        g = HEADER[GROUPS[h]]
        if g != group:
            if group is not None:
                lines.append(r"\addlinespace")
            lines.append(r"\multicolumn{%d}{@{}l}{\emph{%s}} \\" % (len(tables) + 1, g.replace("best-of-k", "best-of-$k$")))
        group = g
        cells = []
        for tag, _ in BUDGETS:
            if tag not in tables:
                continue
            row = tables[tag].set_index("heuristic").loc[h] if h in set(tables[tag].heuristic) else None
            if row is None:
                cells.append("--")
                continue
            star = "$^{*}$" if row.p_holm < 0.05 else ""
            fail = f" ({int(row.failed)} f)" if row.failed else ""
            cells.append(f"{row.ratio:.3f}{star}{fail}")
        lines.append(r"\quad " + f"{LABEL.get(h, h)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def forest(tables, out):
    """Forest plot of every heuristic against Kempe SA, one panel per budget. Groups are separated by a
    gap, and each starts with its header in a row of its own; the reference ratio 1 is
    a dashed line, and panels have no left spine, so that the line is not read as an axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = [t for t, _ in BUDGETS if t in tables]
    names = [h for h in GROUPS if h not in (REF, "baseline_AA") and any(h in set(tables[t].heuristic) for t in tags)]
    rows, group = [], None
    for h in names:
        g = HEADER[GROUPS[h]]
        if g != group:
            rows.append(("header", g))
            group = g
        rows.append(("h", h))
    GAP = 0.9                                   # extra space between groups, in rows
    pos, cur = [], 0.0
    for n, (k, _) in enumerate(rows):
        if k == "header" and n > 0:
            cur += GAP
        pos.append(cur)
        cur += 1
    top = cur - 1
    y = top - np.array(pos)
    fig, axes = plt.subplots(1, len(tags), figsize=(7.2, 0.19 * (top + 1) + 0.9), sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tags):
        T = tables[t].set_index("heuristic")
        ax.axvline(1.0, color="#777777", lw=0.7, ls=(0, (3, 2)), zorder=1)
        for yi, (kind, h) in zip(y, rows):
            if kind != "h" or h not in T.index:
                continue
            r = T.loc[h]
            # colour and marker by the test against Kempe SA (Holm-adjusted p < 0.05)
            if r.p_holm < 0.05 and r.ratio < 1:
                c, m, fc = "#1f5fa8", "o", "#1f5fa8"        # significantly better: blue filled circle
            elif r.p_holm < 0.05:
                c, m, fc = "#c05a00", "s", "#c05a00"        # significantly worse: orange filled square
            else:
                c, m, fc = "#7a7a7a", "o", "white"          # not significant: grey open circle
            ax.errorbar(r.ratio, yi, xerr=[[r.ratio - r.lo], [r.hi - r.ratio]], fmt=m, ms=3.2, color=c,
                        mfc=fc, mec=c, mew=0.8, lw=0.8, zorder=3)
        ax.set_title(dict(BUDGETS)[t], fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("cost / Kempe SA", fontsize=7)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].set_xlim(0.95, 1.20)
    axes[0].set_ylim(-0.6, top + 0.6)
    axes[0].set_xticks([1.0, 1.1])
    axes[0].set_xticklabels(["1.0", "1.1"])
    axes[0].set_xticks([0.95, 1.05, 1.15], minor=True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL.get(v, v) if k == "h" else "" for k, v in rows], fontsize=7)
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], ls="none", marker="o", ms=4, color="#1f5fa8", label="better than Kempe SA"),
            Line2D([], [], ls="none", marker="s", ms=4, color="#c05a00", label="worse than Kempe SA"),
            Line2D([], [], ls="none", marker="o", ms=4, color="#7a7a7a", mfc="white", mew=0.8,
                   label="no significant difference")]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, fontsize=7, handletextpad=0.3,
               columnspacing=1.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.035, 1, 1))
    # headers: bold, left-aligned with the row labels, in their own row (it holds no data)
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    x0 = min(lab.get_window_extent().x0 for lab in axes[0].get_yticklabels() if lab.get_text())
    for yi, (k, v) in zip(y, rows):
        if k == "header":
            yf = inv.transform(axes[0].transData.transform((1.0, yi)))[1]
            band = "white"                                     # hide the dashed line behind the header text
            t = fig.text(inv.transform((x0, 0))[0], yf, v, fontsize=7, fontweight="bold", ha="left", va="center",
                         bbox=dict(facecolor=band, edgecolor="none", pad=0.8))
            t.set_in_layout(False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_forest.{ext}", dpi=300)
    return fig


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables, P240 = {}, None
    for tag, label in BUDGETS:
        R = load_runs(root, tag)
        if R is None:
            print(f"{tag}: no runs.csv")
            continue
        T, P = table_vs_ref(R)
        tables[tag] = T
        T.to_csv(out / f"vs_kempe_{tag}.csv", index=False)
        pools = table_pools(P)
        pools.to_csv(out / f"pooled_{tag}.csv", index=False)
        if tag == "test240":
            P240 = P
        print(f"\n== {label}: {P.shape[0]} pairs, {P.shape[1]} heuristics, failed runs {int(R.objective.isna().sum())}")
        print(T[["label", "n", "ratio", "lo", "hi", "wins", "losses", "p", "p_holm", "failed"]].round(4).to_string(index=False))
        if len(pools):
            print(pools.round(4).to_string(index=False))
    if tables:
        (out / "table_vs_kempe.tex").write_text(latex_vs_ref(tables), encoding="utf-8")
        import matplotlib.pyplot as plt
        plt.close(forest(tables, out))
    D = design_costs(root)
    D.to_csv(out / "design_runs.csv", index=False)
    print("\n== design runs\n", D.to_string(index=False))
    G = cpsat_gap(root, P240)
    if G is not None:
        G.to_csv(out / "cpsat_gap.csv", index=False)
        print("\n== gap to CP-SAT lower bound (240 s)\n", G.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
