"""Print accuracy tables from behave.py output."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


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


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print_p1_table(Path(p))
