"""Aggregation and statistical tests (conditional & unconditional Fisher exact + Mann-Whitney U + Wilcoxon)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon


def load_jsonl_acc(path: Path) -> dict[tuple[int, str, str, int], dict]:
    by_cell = defaultdict(list)
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        key = (r["passes"], r["task"], r["fmt"], r["n"])
        by_cell[key].append(r)
    out = {}
    for k, rows in by_cell.items():
        n = len(rows)
        out[k] = dict(
            acc=sum(r["correct"] for r in rows) / n,
            cacc=sum(r.get("ccorrect", r["correct"]) for r in rows) / n,
            leak=sum(r.get("leaked", False) for r in rows),
            mean_think=sum(r.get("n_think", 0) for r in rows) / n,
            n=n,
        )
    return out


def print_p1_table(path: Path):
    data = load_jsonl_acc(path)
    tasks_fmts = sorted({(t, f) for (_p, t, f, _d) in data})
    passes = sorted({p for (p, _t, _f, _d) in data})
    for t, f in tasks_fmts:
        depths = sorted({d for (_p, t2, f2, d) in data if t2 == t and f2 == f})
        print(f"\n### {t} ({f})")
        print("| passes | " + " | ".join(f"d={d}" for d in depths) + " |")
        print("|---|" + "---|" * len(depths))
        for p in passes:
            vals = [f"{data[(p, t, f, d)]['acc']:.2f}" if (p, t, f, d) in data else "—" for d in depths]
            print(f"| P={p} | " + " | ".join(vals) + " |")


def compare_arms(acc_a: list[float], acc_b: list[float], fit_a: list[bool], fit_b: list[bool], gen_thresh: float = 0.75):
    """Report BOTH unconditional and conditional statistics (fixes composite-p critique)."""
    gen_a = [f and x >= gen_thresh for f, x in zip(fit_a, acc_a)]
    gen_b = [f and x >= gen_thresh for f, x in zip(fit_b, acc_b)]
    _, p_uncond_1s = fisher_exact([[sum(gen_a), len(gen_a) - sum(gen_a)], [sum(gen_b), len(gen_b) - sum(gen_b)]], alternative="greater")
    _, p_uncond_2s = fisher_exact([[sum(gen_a), len(gen_a) - sum(gen_a)], [sum(gen_b), len(gen_b) - sum(gen_b)]], alternative="two-sided")

    fit_gen_a = [x >= gen_thresh for f, x in zip(fit_a, acc_a) if f]
    fit_gen_b = [x >= gen_thresh for f, x in zip(fit_b, acc_b) if f]
    if fit_gen_a and fit_gen_b:
        _, p_cond_2s = fisher_exact(
            [[sum(fit_gen_a), len(fit_gen_a) - sum(fit_gen_a)], [sum(fit_gen_b), len(fit_gen_b) - sum(fit_gen_b)]],
            alternative="two-sided",
        )
    else:
        p_cond_2s = None

    _, p_mwu = mannwhitneyu(acc_a, acc_b, alternative="two-sided")
    return dict(
        uncond_counts=f"{sum(gen_a)}/{len(gen_a)} vs {sum(gen_b)}/{len(gen_b)}",
        cond_counts=f"{sum(fit_gen_a)}/{len(fit_gen_a)} vs {sum(fit_gen_b)}/{len(fit_gen_b)}",
        fisher_uncond_1s=round(float(p_uncond_1s), 4),
        fisher_uncond_2s=round(float(p_uncond_2s), 4),
        fisher_cond_2s=round(float(p_cond_2s), 4) if p_cond_2s is not None else None,
        mwu_2s=round(float(p_mwu), 4),
    )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print_p1_table(Path(p))
