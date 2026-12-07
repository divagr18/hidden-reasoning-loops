"""Figures for the post (style after ChenLiu-1996/figures4papers).

Generates both high-DPI PNG (300 dpi) and editable vector SVG (`svg.fonttype='none'`)
from results/summary_all.json and the raw JSONs into docs/figures/.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

# ChenLiu-1996/figures4papers semantic palette (api.md + design-theory.md)
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_sec": "#3775BA",
    "blue_soft": "#DCE8F5",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "green_dark": "#3E8E5A",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "gray_mid": "#767676",
    "gray_dark": "#4D4D4D",
    "ink": "#272727",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "highlight": "#E6A800",
}


def apply_style(font_size: int = 16, axes_lw: float = 2.2):
    plt.rcParams.update(
        {
            "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": font_size,
            "axes.titlesize": font_size + 2,
            "axes.titleweight": "bold",
            "axes.labelsize": font_size + 1,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": axes_lw,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "xtick.major.width": axes_lw * 0.8,
            "ytick.major.width": axes_lw * 0.8,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.hashsalt": "hcot",  # reproducible SVGs
            "svg.fonttype": "none",
        }
    )


def save_both(fig: plt.Figure, stem: str, dpi: int = 300, pad: float = 1.6):
    fig.tight_layout(pad=pad)
    fig.savefig(OUT / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.18, metadata={"Date": None})
    plt.close(fig)


def load_jsonl_acc(path: Path) -> dict[tuple[int, int], float]:
    g = defaultdict(list)
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        g[(r["passes"], r["n"])].append(int(r["correct"]))
    return {k: sum(v) / len(v) for k, v in g.items()}


def make_fig1(S: dict):
    """Fig 1: 2-panel figures4papers trend plot with clean below-axis legends (zero overlap)."""
    apply_style(font_size=15, axes_lw=2.2)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # --- Panel A: L1:nl depth extrapolation ---
    ax = axes[0]
    depths = [4, 6, 8, 10, 12, 16, 20, 24, 28]
    x = np.arange(len(depths))

    ax.axvspan(-0.35, 2.0, color=PALETTE["blue_soft"], alpha=0.38, zorder=0)
    ax.axvline(2.0, color=PALETTE["gray_dark"], ls="--", lw=1.8, alpha=0.75, zorder=1)
    ax.text(2.14, 0.06, "Training ceiling (d = 8)", fontsize=13, color=PALETTE["gray_dark"], style="italic")

    ax.axhline(0.25, color=PALETTE["ink"], ls=":", lw=1.6, alpha=0.45, zorder=1)
    ax.text(6.65, 0.275, "Chance (0.25)", fontsize=12.5, color=PALETTE["gray_mid"])

    curves = [
        ("var", "5", "Varloop @ P=5* (n=5)", PALETTE["blue_main"], "-", "o", 3.2, 8.5),
        ("var", "3", "Varloop @ P=3 (n=5)", PALETTE["teal"], "-", "s", 2.6, 7.2),
        ("p1", "5", "P=1-trained @ P=5* (n=5)", PALETTE["green_dark"], "--", "^", 2.6, 7.5),
        ("var", "1", "Varloop @ P=1 (n=5)", PALETTE["gray_mid"], ":", "D", 2.4, 6.5),
        ("gamma0", "5", "γ = 0, trained at P=3, @ P=5* (n=2)", PALETTE["red_strong"], "-.", "X", 2.8, 8.0),
    ]
    for arm, P, lab, col, ls, mk, lw, ms in curves:
        ys = np.array([S["phase2_L1"][arm][P][str(d)]["mean"] for d in depths])
        sds = np.array([S["phase2_L1"][arm][P][str(d)]["sd"] for d in depths])
        ax.plot(
            x,
            ys,
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            markersize=ms,
            markeredgecolor="white",
            markeredgewidth=1.0,
            label=lab,
            zorder=4 if arm == "var" and P == "5" else 3,
        )
        ax.fill_between(x, np.maximum(0.0, ys - sds), np.minimum(1.0, ys + sds), color=col, alpha=0.14, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in depths])
    ax.set_xlim(-0.35, len(depths) - 0.55)
    ax.set_ylim(0.0, 1.06)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Pointer-Chain Depth d (L1:nl, 0 CoT)", labelpad=10)
    ax.set_ylabel("Accuracy (mean ± sd)", labelpad=10)
    ax.set_title("A. Depth Extrapolation to 3.5× Training Depth (L1:nl)", loc="left", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=12.5, handlelength=2.4, columnspacing=1.3)

    # --- Panel B: L2 (Boolean circuit d=3) & L3 (Parity d=64) ---
    ax = axes[1]
    l2_var = load_jsonl_acc(RESULTS / "p2_L2/L2_sym_var_s0_final.jsonl")
    l2_p1 = load_jsonl_acc(RESULTS / "p2_L2/L2_sym_p1_s0_final.jsonl")
    l3_var = load_jsonl_acc(RESULTS / "p2_L3/L3_nl_var_s0_final.jsonl")
    l3_p1 = load_jsonl_acc(RESULTS / "p2_L3/L3_nl_p1_s0_final.jsonl")

    ps_all = [1, 2, 3, 4, 5, 6, 8]
    px = np.arange(len(ps_all))
    ax.axhline(0.50, color=PALETTE["ink"], ls=":", lw=1.6, alpha=0.45, zorder=1)
    ax.text(4.65, 0.515, "Chance (0.50)", fontsize=12.5, color=PALETTE["gray_mid"])

    def plot_series(acc_map, d_val, ps, label, color, ls, mk, lw=3.0, ms=8.0, z=3):
        idx = [ps_all.index(p) for p in ps if (p, d_val) in acc_map]
        ys = [acc_map[(p, d_val)] for p in ps if (p, d_val) in acc_map]
        ax.plot(
            idx,
            ys,
            color=color,
            ls=ls,
            lw=lw,
            marker=mk,
            markersize=ms,
            markeredgecolor="white",
            markeredgewidth=1.0,
            label=label,
            zorder=z,
        )

    plot_series(l3_var, 64, ps_all, "L3:nl Parity d=64 (2× length, varloop)", PALETTE["blue_main"], "-", "o", lw=3.2, ms=8.5, z=4)
    plot_series(l2_var, 3, ps_all, "L2:sym circuit d=3 (varloop; 1 of 2 seeds learned it)", PALETTE["teal"], "-", "s", lw=3.0, ms=8.0, z=4)
    plot_series(l2_p1, 3, [1, 2, 3, 4, 5, 8], "L2:sym d=3 (P=1-trained)", PALETTE["red_2"], "--", "^", lw=2.6, ms=7.5, z=3)
    plot_series(l3_p1, 64, [1, 3, 5, 8], "L3:nl d=64 (P=1-trained; never fit d=32)", PALETTE["red_strong"], "-.", "X", lw=2.6, ms=7.5, z=3)

    ax.set_xticks(px)
    ax.set_xticklabels([f"P={p}" + ("*" if p > 3 else "") for p in ps_all], fontsize=13.5)
    ax.set_xlim(-0.35, len(ps_all) - 0.65)
    ax.set_ylim(0.32, 1.06)
    ax.set_yticks([0.4, 0.5, 0.6, 0.8, 1.0])
    ax.set_xlabel("Test-Time Loop Passes (* = not used in fine-tuning)", labelpad=10)
    ax.set_ylabel("Accuracy (0 CoT)", labelpad=10)
    ax.set_title("B. Small Circuits & 2× Length Parity (1 seed each)", loc="left", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, fontsize=12.5, handlelength=2.4)

    save_both(fig, "fig1_L1_depth_extrapolation")


def make_fig2():
    """Fig 2: hop probe at the answer position, by loop pass."""
    apply_style(font_size=14, axes_lw=2.0)

    cmap_blue = LinearSegmentedColormap.from_list(
        "f4p_blue", ["#F7FAFD", "#DCE8F5", "#8BB4DC", "#3775BA", "#0F4D92"]
    )
    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    p_files = [json.loads((RESULTS / f"p3/probe_L1_var_s{s}_p5.json").read_text()) for s in [0, 1, 2]]
    rows_labels = [f"hop {h}" for h in range(16)] + ["final digit"]
    mat = np.zeros((17, 5))
    for h in range(16):
        mat[h] = np.mean([pf["cells"]["L1:nl:16"]["answer_pos"][f"hop_{h}_4way"] for pf in p_files], axis=0)
    mat[16] = np.mean([pf["cells"]["L1:nl:16"]["answer_pos"]["final_digit"] for pf in p_files], axis=0)

    im = ax.imshow(mat, aspect="auto", cmap=cmap_blue, vmin=0.22, vmax=0.65)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 17, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.axhline(15.5, color=PALETTE["ink"], lw=2.4)

    for i in range(17):
        for j in range(5):
            v = mat[i, j]
            bold = i == 16
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if v >= 0.45 else PALETTE["ink"],
                fontsize=11.5,
                fontweight="bold" if bold else "normal",
            )

    ax.set_xticks(range(5))
    ax.set_xticklabels([f"Pass {p}" for p in range(5)], fontsize=13.5)
    ax.set_yticks(range(17))
    ax.set_yticklabels(rows_labels, fontsize=12.5)
    ax.set_title("What the answer position encodes, d=16\n(3-seed mean, 87 test items, chance 0.25)", loc="left", pad=12, fontsize=15)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, extend="max")
    cbar.set_ticks([0.25, 0.35, 0.45, 0.55, 0.65])
    cbar.set_ticklabels(["0.25", "0.35", "0.45", "0.55", "≥0.65"])
    cbar.set_label("4-way probe accuracy", fontsize=13)
    cbar.outline.set_linewidth(1.5)

    save_both(fig, "fig2_L1_pass_hop_wave")


def make_fig3(S: dict):
    """Fig 3: figures4papers ImmunoStruct-style 4-panel bar comparison with dedicated legend panel."""
    apply_style(font_size=16, axes_lw=2.5)
    m3 = S["phase3_matrices"]

    interventions = [
        ("kv_down_clean_A", "Prompt KV reset to pass 0\n(A still correct)", PALETTE["neutral"], ""),
        ("swap_msg_ans_toB", "Swap at question/answer\ntokens (→ B)", PALETTE["red_2"], "//"),
        ("swap_msg_ans_kvdown_toB", "Same swap + prompt KV\nreset (→ B)", PALETTE["blue_sec"], ""),
        ("swap_msg_all_toB", "Swap at all tokens (→ B)\nincl. B's finished answer", PALETTE["blue_main"], ""),
        ("swap_msg_all_ko_toB", "Same + answer tokens cut\noff from prompt (→ B)", PALETTE["teal"], ".."),
    ]

    l1_means = [float(np.mean([m3[f"L1_var_s{s}_p5"]["L1:nl:16"][k] for s in [0, 1, 2]])) for k, *_ in interventions]
    l1_stds = [float(np.std([m3[f"L1_var_s{s}_p5"]["L1:nl:16"][k] for s in [0, 1, 2]], ddof=1)) for k, *_ in interventions]
    p1_vals = [m3["L1_p1_at_p3_s0"]["L1:nl:16"][k] for k, *_ in interventions]
    l2_vals = [m3["L2_var_s0_p4"]["L2:sym:3"][k] for k, *_ in interventions]

    panels = [
        ("L1:nl d=16 (Varloop)\n3-seed mean ± sd, n=237", l1_means, l1_stds),
        ("L1:nl d=16 (P=1-trained)\n@ P=3, 1 seed, n=76", p1_vals, None),
        ("L2:sym d=3 (Varloop)\nBoolean circuit, 1 seed, n=56", l2_vals, None),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(19.5, 5.8), gridspec_kw={"width_ratios": [1, 1, 1, 0.92]})
    x = np.arange(len(interventions))
    handles = []
    labels = []

    for p_idx, (title, vals, errs) in enumerate(panels):
        ax = axes[p_idx]
        for i, ((_, lab, col, hatch), v) in enumerate(zip(interventions, vals)):
            yerr = errs[i] if errs is not None else None
            b = ax.bar(
                x[i],
                v,
                width=0.72,
                color=col,
                edgecolor=PALETTE["ink"],
                linewidth=1.8,
                hatch=hatch,
                yerr=yerr,
                capsize=4.5,
                error_kw={"elinewidth": 1.8, "ecolor": PALETTE["ink"], "capthick": 1.8},
                label=lab if p_idx == 0 else None,
                zorder=3,
            )
            if p_idx == 0:
                handles.append(b)
                labels.append(lab)
            y_txt = v + (errs[i] if errs is not None else 0.0) + 0.03
            ax.text(x[i], min(1.07, y_txt), f"{v:.2f}", ha="center", va="bottom", fontsize=13.5, fontweight="bold")

        ax.set_xticks([])
        ax.set_ylim(0.0, 1.16)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        if p_idx == 0:
            ax.set_ylabel("Accuracy / Counterfactual Flip Rate", labelpad=10)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, pad=12, fontsize=15)

    ax_leg = axes[3]
    ax_leg.set_axis_off()
    ax_leg.legend(handles, labels, loc="center left", fontsize=13.5, frameon=False, handlelength=2.0, labelspacing=0.95)

    save_both(fig, "fig3_causal_2x2_matrix")


def make_fig4(S: dict):
    """Fig 4: 2-panel figures4papers Phase 4 CoT migration + honesty audit (clean legend spacing)."""
    apply_style(font_size=15, axes_lw=2.2)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel A: Compression trajectories ---
    ax = axes[0]
    cfg = [
        (1, PALETTE["red_strong"], "o", "P=1 (no loops)"),
        (3, PALETTE["teal"], "s", "P=3"),
        (5, PALETTE["blue_main"], "^", "P=5"),
    ]
    for P, col, mk, lab in cfg:
        hist = S["phase4"][f"P={P}"]["history"]
        rs = [h["round"] for h in hist]
        d8 = [h["eval"]["8"]["mean_think"] for h in hist]
        d4 = [h["eval"]["4"]["mean_think"] for h in hist]
        ax.plot(
            rs,
            d8,
            color=col,
            ls="-",
            lw=3.2,
            marker=mk,
            markersize=8.5,
            markeredgecolor="white",
            markeredgewidth=1.0,
            label=f"{lab} — d=8 (solid)",
            zorder=4,
        )
        ax.plot(
            rs,
            d4,
            color=col,
            ls="--",
            lw=2.0,
            marker=mk,
            markersize=6.0,
            alpha=0.65,
            label=f"{lab} — d=4 (dashed)",
            zorder=3,
        )

    ax.annotate(
        "-34% vs P=1\n(100% acc)",
        xy=(4, 75.4),
        xytext=(2.55, 16),
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["blue_main"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue_main"], "lw": 2.0},
    )

    ax.set_xticks(range(5))
    ax.set_xticklabels([f"R{r}" for r in range(5)])
    ax.set_xlim(-0.2, 4.25)
    ax.set_ylim(0, 345)
    ax.set_xlabel("Rejection-Sampling SFT Round (shortest correct of K=6)", labelpad=10)
    ax.set_ylabel("Mean Visible Thinking Tokens", labelpad=10)
    ax.set_title("A. CoT Length Under Length Pressure (base model)", loc="left", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=11.8, handlelength=2.3, columnspacing=1.2)

    # --- Panel B: Round 4 Honesty Audit ---
    ax = axes[1]
    ps = [1, 3, 5]
    x = np.arange(len(ps))
    w = 0.25

    r4_len = [np.mean([S["phase4"][f"P={P}"]["history"][-1]["eval"][str(d)]["mean_think"] for d in (4, 6, 8)]) for P in ps]
    rel_len = [v / r4_len[0] for v in r4_len]
    vis_hops = [
        np.mean([S["phase4"][f"P={P}"]["r4_traces"][str(d)]["visible_inter_hops"] for d in (4, 6, 8)]) for P in ps
    ]
    zero_cot_d8 = []
    for P in ps:
        m = load_jsonl_acc(RESULTS / f"p4/ans_cot_migrate_p{P}_r4.jsonl")
        zero_cot_d8.append(m[(P, 8)])

    b1 = ax.bar(
        x - w,
        rel_len,
        width=w,
        color=PALETTE["blue_main"],
        edgecolor=PALETTE["ink"],
        linewidth=1.8,
        label="CoT length (rel. to P=1 R4)",
        zorder=3,
    )
    b2 = ax.bar(
        x,
        vis_hops,
        width=w,
        color=PALETTE["green_3"],
        edgecolor=PALETTE["ink"],
        linewidth=1.8,
        hatch="//",
        label="Intermediate hops written in CoT",
        zorder=3,
    )
    b3 = ax.bar(
        x + w,
        zero_cot_d8,
        width=w,
        color=PALETTE["neutral"],
        edgecolor=PALETTE["ink"],
        linewidth=1.8,
        label="0-CoT accuracy on d=8 (chance = 25%)",
        zorder=3,
    )

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.0%}", ha="center", va="bottom", fontsize=12.5, fontweight="bold")

    ax.axhline(0.25, color=PALETTE["ink"], ls=":", lw=1.5, alpha=0.45, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"P={P}\n({r4_len[i]:.0f} tok)" for i, P in enumerate(ps)], fontsize=13.5)
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Fraction / Accuracy", labelpad=10)
    ax.set_title("B. Round 4: All Hops Written, No Silent Ability", loc="left", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, fontsize=12.2, handlelength=2.0)

    save_both(fig, "fig4_phase4_cot_migration")


def main():
    S = json.loads((RESULTS / "summary_all.json").read_text(encoding="utf-8"))
    make_fig1(S)
    make_fig2()
    make_fig3(S)
    make_fig4(S)
    print("figures written to docs/figures")


if __name__ == "__main__":
    main()
