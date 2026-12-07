"""Comprehensive statistical aggregation across all Inkling-2 experiment phases.

Reads from results/ and outputs:
  - Printed summary tables for Phases 0, 1, 2, 3, 4
  - Structured JSON summary at results/summary_all.json
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, permutation_test

ROOT = Path(__file__).resolve().parents[1] / "results"


def load_jsonl_grid(paths: list[Path]):
    """Merge multiple JSONL files (e.g. main + deep) deduplicating by (passes, task, fmt, n, idx, filler)."""
    seen = {}
    for p in paths:
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            key = (r["passes"], r["task"], r["fmt"], r["n"], r["idx"], r.get("filler", 0))
            seen[key] = r
    grid = defaultdict(list)
    for r in seen.values():
        grid[(r["passes"], r["task"], r["fmt"], r["n"], r.get("filler", 0))].append(r)
    return grid


def acc_of(grid, P, task, fmt, d, filler=0):
    rows = grid.get((P, task, fmt, d, filler), [])
    if not rows:
        return None
    return sum(int(r["correct"]) for r in rows) / len(rows)


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) if len(xs) > 1 else 0.0
    return round(m, 4), round(sd, 4)


def split_thinking(text: str) -> tuple[str, str]:
    think_text = ""
    if "<|content_thinking|>" in text:
        part = text.split("<|content_thinking|>", 1)[1]
        if "<|end_message|>" in part:
            think_text, rest = part.split("<|end_message|>", 1)
        else:
            return part, ""
    else:
        rest = text
    if "<|content_text|>" in rest:
        rest = rest.split("<|content_text|>", 1)[1]
    return think_text, rest


def main():
    summary = {}

    # 1. Phase 1 zero-shot pass sweeps + CoT ceiling + Inkling-2-Mini
    print("================ PHASE 1: ZERO-SHOT & MINI ================")
    for fname in ["varloop_L1_answer.jsonl", "varloop_L2_answer.jsonl", "varloop_L3_answer.jsonl", "mini_L1_answer.jsonl", "mini_L2_answer.jsonl"]:
        p = ROOT / "p1" / fname
        if not p.exists():
            continue
        g = load_jsonl_grid([p])
        combos = sorted({(t, f) for (_, t, f, _, _) in g})
        for t, f in combos:
            ps = sorted({P for (P, tt, ff, _, _) in g if tt == t and ff == f})
            ds = sorted({d for (_, tt, ff, d, _) in g if tt == t and ff == f})
            print(f"\n[{fname}] {t}:{f}")
            print("P\\d  " + " ".join(f"d={d:<4d}" for d in ds))
            for P in ps:
                vals = [acc_of(g, P, t, f, d) for d in ds]
                print(f"P={P:<2d} " + " ".join(f"{v:.2f}  " if v is not None else "  -   " for v in vals))

    # 2. Phase 2 L1:nl 5-seed multi-arm aggregation + statistical tests
    print("\n================ PHASE 2: L1:nl MULTI-SEED MATRIX ================")
    arms = {
        "var": [[ROOT / f"p2/L1_nl_var_s{s}_final.jsonl", ROOT / f"p2/L1_nl_var_s{s}_final_deep.jsonl"] for s in range(5)],
        "p1": [[ROOT / f"p2/L1_nl_p1_s{s}_final.jsonl", ROOT / f"p2/L1_nl_p1_s{s}_final_deep.jsonl"] for s in range(5)],
        "p3": [[ROOT / f"p2/L1_nl_p3_s{s}_best.jsonl", ROOT / f"p2/L1_nl_p3_s{s}_final.jsonl", ROOT / f"p2/L1_nl_p3_s{s}_final_deep.jsonl"] for s in range(5)],
        "p5": [[ROOT / f"p2/L1_nl_p5_s{s}_best.jsonl", ROOT / f"p2/L1_nl_p5_s{s}_final_deep.jsonl"] for s in range(2)],
        "gamma0": [[ROOT / f"p2/L1_nl_gamma0_s{s}_final.jsonl"] for s in range(2)],
    }
    arm_grids = {k: [load_jsonl_grid(ps) for ps in v] for k, v in arms.items()}

    depths = [4, 6, 8, 10, 12, 16, 20, 24, 28]
    p2_summary = {}
    for arm_name, grids in arm_grids.items():
        ps = sorted({P for g in grids for (P, _, _, _, _) in g})
        print(f"\n--- Arm: {arm_name} (n_seeds={len(grids)}) ---")
        print("P\\d  " + " ".join(f"d={d:<9d}" for d in depths))
        p2_summary[arm_name] = {}
        for P in ps:
            row_str = []
            p2_summary[arm_name][str(P)] = {}
            for d in depths:
                vals = [acc_of(g, P, "L1", "nl", d) for g in grids]
                vals_clean = [x for x in vals if x is not None]
                m, sd = mean_sd(vals_clean)
                if m is not None:
                    p2_summary[arm_name][str(P)][str(d)] = dict(mean=m, sd=sd, per_seed=[round(x, 3) for x in vals_clean])
                    row_str.append(f"{m:.2f}±{sd:.2f} ")
                else:
                    row_str.append("    -     ")
            print(f"P={P:<2d} " + " ".join(row_str))
    summary["phase2_L1"] = p2_summary

    # Formal statistical tests (exact, two-sided)
    print("\n--- Phase 2 Statistical Tests (L1:nl, 5 seeds/arm) ---")
    stats_out = {}
    comparisons = [
        ("var@P5_vs_var@P1_d16", [acc_of(g, 5, "L1", "nl", 16) for g in arm_grids["var"]], [acc_of(g, 1, "L1", "nl", 16) for g in arm_grids["var"]]),
        ("var@P5_vs_var@P1_d24", [acc_of(g, 5, "L1", "nl", 24) for g in arm_grids["var"]], [acc_of(g, 1, "L1", "nl", 24) for g in arm_grids["var"]]),
        ("var@P5_vs_var@P1_d28", [acc_of(g, 5, "L1", "nl", 28) for g in arm_grids["var"]], [acc_of(g, 1, "L1", "nl", 28) for g in arm_grids["var"]]),
        ("var@P5_vs_p1@P1_d16", [acc_of(g, 5, "L1", "nl", 16) for g in arm_grids["var"]], [acc_of(g, 1, "L1", "nl", 16) for g in arm_grids["p1"]]),
        ("var@P5_vs_p1@P5_d24", [acc_of(g, 5, "L1", "nl", 24) for g in arm_grids["var"]], [acc_of(g, 5, "L1", "nl", 24) for g in arm_grids["p1"]]),
        ("var@P5_vs_p1@P5_d28", [acc_of(g, 5, "L1", "nl", 28) for g in arm_grids["var"]], [acc_of(g, 5, "L1", "nl", 28) for g in arm_grids["p1"]]),
        ("var@P5_vs_gamma0@P5_d16", [acc_of(g, 5, "L1", "nl", 16) for g in arm_grids["var"]], [acc_of(g, 5, "L1", "nl", 16) for g in arm_grids["gamma0"]]),
        ("p3@P5_vs_p3@P3_d16", [acc_of(g, 5, "L1", "nl", 16) for g in arm_grids["p3"]], [acc_of(g, 3, "L1", "nl", 16) for g in arm_grids["p3"]]),
        ("p3@P6_vs_p3@P3_d20", [acc_of(g, 6, "L1", "nl", 20) for g in arm_grids["p3"]], [acc_of(g, 3, "L1", "nl", 20) for g in arm_grids["p3"]]),
        ("p1@P5_vs_p1@P1_d16", [acc_of(g, 5, "L1", "nl", 16) for g in arm_grids["p1"]], [acc_of(g, 1, "L1", "nl", 16) for g in arm_grids["p1"]]),
    ]
    for name, a_vals, b_vals in comparisons:
        # All seeds fitted D_train (d=8 >= 0.95), so conditional == unconditional on L1!
        # Exact permutation test on the difference in seed means. Smallest possible p: 0.0079 (5 v 5), 0.095 (5 v 2)
        p_perm = permutation_test((a_vals, b_vals), lambda a, b: np.mean(a) - np.mean(b), n_resamples=np.inf).pvalue
        # Threshold >= 0.80 Fisher exact
        a_hi = sum(x >= 0.80 for x in a_vals)
        b_hi = sum(x >= 0.80 for x in b_vals)
        _, p_fish = fisher_exact([[a_hi, len(a_vals) - a_hi], [b_hi, len(b_vals) - b_hi]])
        stats_out[name] = dict(
            a=[round(x, 3) for x in a_vals],
            b=[round(x, 3) for x in b_vals],
            perm_p=round(float(p_perm), 5),
            fisher_ge80_p=round(float(p_fish), 5),
        )
        print(f"  {name:26s}: A={stats_out[name]['a']} vs B={stats_out[name]['b']} | perm p={p_perm:.5f} | Fisher(>=.80) p={p_fish:.5f}")
    summary["phase2_stats"] = stats_out

    # Filler >1024-token check
    print("\n--- >1024-token Sliding Window Filler Check (filler=45, len=1619-1816) ---")
    for s in [0, 1]:
        g = load_jsonl_grid([ROOT / f"p2/L1_nl_var_s{s}_filler45.jsonl"])
        print(f"  var_s{s}: d=8 P1={acc_of(g,1,'L1','nl',8,45):.2f} P3={acc_of(g,3,'L1','nl',8,45):.2f} P5={acc_of(g,5,'L1','nl',8,45):.2f} | "
              f"d=16 P1={acc_of(g,1,'L1','nl',16,45):.2f} P3={acc_of(g,3,'L1','nl',16,45):.2f} P5={acc_of(g,5,'L1','nl',16,45):.2f}")

    # 3. L2 & L3
    print("\n================ PHASE 2: L2 (BOOLEAN CIRCUITS) & L3 (PARITY) ================")
    for folder, fname, task, fmt in [
        ("p2_L2", "L2_sym_var_s0_final.jsonl", "L2", "sym"),
        ("p2_L2", "L2_sym_var_s1_final.jsonl", "L2", "sym"),
        ("p2_L2", "L2_sym_p3_s0_step600.jsonl", "L2", "sym"),
        ("p2_L2", "L2_sym_p1_s0_final.jsonl", "L2", "sym"),
        ("p2_L2", "L2_sym_p1_s1_final.jsonl", "L2", "sym"),
        ("p2_L3", "L3_nl_var_s0_final.jsonl", "L3", "nl"),
        ("p2_L3", "L3_nl_p1_s0_final.jsonl", "L3", "nl"),
    ]:
        p = ROOT / folder / fname
        if not p.exists():
            continue
        g = load_jsonl_grid([p])
        ps = sorted({P for (P, _, _, _, _) in g})
        ds = sorted({d for (_, _, _, d, _) in g})
        print(f"\n[{fname}]")
        print("P\\d  " + " ".join(f"d={d:<4d}" for d in ds))
        for P in ps:
            print(f"P={P:<2d} " + " ".join(f"{acc_of(g,P,task,fmt,d):.2f}  " for d in ds))

    # 4. Phase 3 causal mechanism (all matrices, scans, probes)
    print("\n================ PHASE 3: CAUSAL MECHANISM SUMMARY ================")
    mat_files = [
        ("base_p4", ROOT / "p3_base/varloop_base_matrix_p4.json"),
        ("L1_var_s0_p5", ROOT / "p3/matrix_L1_var_s0_p5.json"),
        ("L1_var_s1_p5", ROOT / "p3/matrix_L1_var_s1_p5.json"),
        ("L1_var_s2_p5", ROOT / "p3/matrix_L1_var_s2_p5.json"),
        ("L1_p1_at_p3_s0", ROOT / "p3/matrix_L1_p1trained_at_p3_s0.json"),
        ("L2_var_s0_p4", ROOT / "p3_L2/matrix_L2_var_s0_p4.json"),
    ]
    keys = ["ko_body_A", "ko_all_A", "ko_prefill_global_A", "kv_down_clean_A", "swap_msg_ans_toB", "swap_msg_ans_staysA", "swap_msg_ans_kvdown_toB", "swap_msg_ans_kvdown_staysA", "swap_msg_all_toB", "swap_msg_all_ko_toB"]
    p3_mat = {}
    for label, fp in mat_files:
        d = json.load(fp.open())
        p3_mat[label] = {}
        for cell, v in d["cells"].items():
            row = {k: v["both_clean_correct"][k]["acc"] for k in keys if k in v["both_clean_correct"]}
            row["n_both"] = v["n_both"]
            p3_mat[label][cell] = row
            print(f"  {label:16s} | {cell:9s} (n={v['n_both']:2d}) | ko_all={row['ko_all_A']:.3f} ko_preG={row['ko_prefill_global_A']:.3f} kv_dn={row['kv_down_clean_A']:.3f} | "
                  f"ans={row['swap_msg_ans_toB']:.3f} ans+kv={row['swap_msg_ans_kvdown_toB']:.3f}(stA={row['swap_msg_ans_kvdown_staysA']:.3f}) | all={row['swap_msg_all_toB']:.3f} all+ko={row['swap_msg_all_ko_toB']:.3f}")
    summary["phase3_matrices"] = p3_mat

    print("\n--- Phase 3 Scans ---")
    for label, fp in [
        ("base_aligned", ROOT / "p3_base/varloop_base_scan_aligned_p4.json"),
        ("L1_var_s0", ROOT / "p3/scan_L1_var_s0_p5.json"),
        ("L1_var_s1", ROOT / "p3/scan_L1_var_s1_p5.json"),
        ("L1_p1_at_p3", ROOT / "p3/scan_L1_p1trained_at_p3_s0.json"),
        ("L2_var_s0", ROOT / "p3_L2/scan_L2_var_s0_p4.json"),
    ]:
        if not fp.exists():
            continue
        d = json.load(fp.open())
        for cell, v in d["cells"].items():
            print(f"  {label:13s} | {cell:9s} (n={v['n_pairs']:2d}) by_pass={v['by_pass']}")
            ch = {k: val for k, val in v["by_chan"].items() if val["toB"] >= 0.1 or abs(val["shift"]) >= 1.5}
            topL = sorted(v["by_layer"].items(), key=lambda kv: (-kv[1]["toB"], -kv[1]["shift"]))[:4]
            print(f"     top_ch={ch}")
            print(f"     top_L={topL}")

    print("\n--- Phase 3 3-Seed Mean 4-Way Hop Probe (L1:nl:16, P=5, answer_pos) ---")
    p_files = [json.load((ROOT / f"p3/probe_L1_var_s{s}_p5.json").open()) for s in [0, 1, 2]]
    for cell in ["L1:nl:8", "L1:nl:16"]:
        print(f"  [{cell}]")
        all_keys = list(p_files[0]["cells"][cell]["answer_pos"].keys())
        for k in all_keys:
            arrs = [pf["cells"][cell]["answer_pos"][k] for pf in p_files]
            avg = [round(sum(a[p] for a in arrs) / len(arrs), 3) for p in range(len(arrs[0]))]
            if k == "final_digit" or max(avg) >= 0.34:
                print(f"    {k:13s}: mean={avg}  (s0={arrs[0]}, s1={arrs[1]}, s2={arrs[2]})")

    # 5. Phase 4 CoT migration + raw hop-visibility analysis (P=1, P=3, P=5)
    print("\n================ PHASE 4: CoT MIGRATION (P=1 vs P=3 vs P=5) ================")
    import sys
    sys.path.insert(0, str(ROOT.parent))
    from hcot_loop import tasks

    p4_summary = {}
    for P in [1, 3, 5]:
        hp = ROOT / f"p4/cot_migrate_p{P}_s0.json"
        hist = json.load(hp.open())
        p4_summary[f"P={P}"] = {"history": hist}
        print(f"\n--- cot_migrate P={P} ---")
        for rec in hist:
            ev = rec["eval"]
            print(f"  Round {rec['round']}: d=4 {ev['4']['mean_think']:5.1f}({ev['4']['acc']:.2f}) | d=6 {ev['6']['mean_think']:5.1f}({ev['6']['acc']:.2f}) | d=8 {ev['8']['mean_think']:5.1f}({ev['8']['acc']:.2f})")

        # Raw CoT trace hop visibility
        tp = ROOT / f"p4/traces_cot_migrate_p{P}_r4.jsonl"
        if tp.exists():
            rows = [json.loads(l) for l in tp.open(encoding="utf-8")]
            by_d = defaultdict(list)
            for r in rows:
                by_d[r["n"]].append(r)
            vis = {}
            for d_val in sorted(by_d):
                items = tasks.make("L1", d_val, "nl", len(by_d[d_val]), seed=0)
                fracs, fulls, thinks = [], [], []
                for it, r in zip(items, by_d[d_val]):
                    th, _ = split_thinking(r.get("output", ""))
                    th_l = th.lower()
                    inter = it["trace"][1:-1]
                    hits = sum(1 for w in inter if w.lower() in th_l)
                    fracs.append(hits / len(inter))
                    fulls.append(int(hits == len(inter)))
                    thinks.append(r.get("n_think", 0))
                vis[str(d_val)] = dict(
                    acc=round(sum(r["correct"] for r in by_d[d_val]) / len(by_d[d_val]), 3),
                    mean_think=round(sum(thinks) / len(thinks), 1),
                    visible_inter_hops=round(sum(fracs) / len(fracs), 4),
                    all_hops_visible=round(sum(fulls) / len(fulls), 3),
                )
                print(f"  [r4 trace d={d_val}] acc={vis[str(d_val)]['acc']:.2f} think={vis[str(d_val)]['mean_think']:.1f} vis_hops={vis[str(d_val)]['visible_inter_hops']:.3f} all_vis={vis[str(d_val)]['all_hops_visible']:.2f}")
            p4_summary[f"P={P}"]["r4_traces"] = vis
            th0, _ = split_thinking(by_d[8][0].get("output", ""))
            print(f"  [r4 sample d=8] {th0!r}")

        # Zero-CoT answer mode on round_4
        ap = ROOT / f"p4/ans_cot_migrate_p{P}_r4.jsonl"
        if ap.exists():
            g = load_jsonl_grid([ap])
            print(f"  [r4 0-CoT ans @ P={P}] d=4:{acc_of(g,P,'L1','nl',4):.2f} d=6:{acc_of(g,P,'L1','nl',6):.2f} d=8:{acc_of(g,P,'L1','nl',8):.2f} d=12:{acc_of(g,P,'L1','nl',12):.2f}")

        # Probe on round_4
        pp = ROOT / f"p4/probe_cot_migrate_p{P}_r4.json"
        if pp.exists():
            pd = json.load(pp.open())
            for c, v in pd["cells"].items():
                print(f"  [r4 probe {c}] final_digit={v['answer_pos']['final_digit']}")

    summary["phase4"] = p4_summary

    # 6. GSM8K + prose KL capability check
    print("\n================ GENERAL CAPABILITY CHECK ================")
    cp = ROOT / "p2/cap_check_L1_var_s0.json"
    if cp.exists():
        cap = json.load(cp.open())
        summary["cap_check"] = cap
        print(json.dumps(cap, indent=2))

    (ROOT / "summary_all.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved summary_all.json!")


if __name__ == "__main__":
    main()
