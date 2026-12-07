"""Where does the multi-pass computation live: prompt (link) tokens or question/answer tokens? (L1 nl / nlq)

Per twin pair (A, B):
  Knockouts on A (all 24 layers, each also restricted to passes >= 1):
    xlink    link tokens cannot attend to OTHER links (their own line + prefix stay visible, so
             "hat leads to gun" can still be read). Depth-4 ShortConvolutions still see ~3 tokens back.
    start    link/separator tokens cannot attend to the prefix, so they never see the start word
             (nl only; `nlq` enforces this by construction).
  Message swaps B -> A, at one pass or all passes, at: all | prompt (body0..q0) | ans (q0..end).
    Late-pass swaps carry B's finished answer; only EARLY single-pass swaps say anything about
    computation that continues afterwards.
Plus `mark`: linear probe at each link's last token for "is this link on the queried chain?", by hop and pass.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch

from hcot_loop import tasks
from hcot_loop.models import chat
from hcot_loop.mech_run import Runner, cell_arg, summarize


def link_spans(R: Runner, it: dict) -> list[tuple[str, int, int]]:
    """[(source word, first token, end token)] for every link line in the body."""
    user = tasks.user_text(it)
    text = chat(R.tok, user, think=False)
    b0 = text.index(user) + len(it["prefix"])
    off = R.tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    out = []
    for m in re.finditer(r"(\w+) leads to \w+\.", it["body"]):
        c0, c1 = b0 + m.start(), b0 + m.end()
        toks = [i for i, (x, y) in enumerate(off) if y > c0 and x < c1]
        out.append((m.group(1), toks[0], toks[-1] + 1))
    return out


def run_causal(R: Runner, t: str, f: str, d: int, n: int) -> dict:
    ex = R.ex
    pairs = tasks.make_pairs(t, d, f, n, seed=31)
    R.prepare([a for a, _ in pairs])
    later = set(range(1, ex.num_passes))
    rows, skipped = [], 0
    for a, b in pairs:
        sa, sb = R.spans(a), R.spans(b)
        if sa.T - sa.q0 != sb.T - sb.q0:
            skipped += 1  # only nlq, when the two start words tokenize to different lengths
            continue
        ia, ib = a["cands"].index(a["answer"]), b["cands"].index(b["answer"])
        row = dict(clean=ex.eval_logits(sa)[1] == ia and ex.eval_logits(sb)[1] == ib)
        if not row["clean"]:
            rows.append(row)
            continue
        # Rows run to the next link's start so newline tokens are covered; separator rows are blocked too.
        st = [s for _, s, _ in link_spans(R, a)]
        kos = {"xlink": [(s, e, sa.body0, s) for s, e in zip(st, st[1:] + [sa.body1])] + [(sa.body1, sa.q0, sa.body0, sa.body1)]}
        if f == "nl":
            kos["start"] = [(sa.body0, sa.q0, sa.user0, sa.body0)]
        for k, rect in kos.items():
            row[f"ko_{k}_A"] = ex.eval_logits(sa, ko_rects=rect)[1] == ia
            row[f"ko_{k}_later_A"] = ex.eval_logits(sa, ko_rects=rect, ko_passes=later)[1] == ia

        msgs, _ = ex.capture_messages(sb)
        where = {
            "all": (slice(sb.body0, None), slice(sa.body0, None)),
            "prompt": (slice(sb.body0, sb.q0), slice(sa.body0, sa.q0)),
            "ans": (slice(sb.q0, None), slice(sa.q0, None)),
        }
        for w, (src, dst) in where.items():
            for p in [0, *sorted(later)]:  # 0 = every pass
                patch = {k: (v[:, src], dst, None) for k, v in msgs.items() if p in (0, k[0])}
                c = ex.eval_logits(sa, patch_msgs=patch)[1]
                tag = f"swap_{w}_{'allp' if p == 0 else f'p{p}'}"
                row[tag + "_toB"], row[tag + "_staysA"] = c == ib, c == ia
        del msgs
        rows.append(row)
    good = [r for r in rows if r["clean"]]
    res = dict(n_pairs=len(rows), n_clean=len(good), skipped=skipped)
    if good:
        res.update({k: summarize(good, k) for k in good[0] if k != "clean"})
    return res


@torch.no_grad()
def run_mark(R: Runner, t: str, f: str, d: int, n: int) -> dict:
    """On-chain vs same-hop off-chain link tokens; chance 0.5. Split by item."""
    ex, rng = R.ex, random.Random(0)
    items = tasks.make(t, d, f, n, seed=37)
    R.prepare(items)
    X, y, hop = [], [], []
    for it in items:
        ends = {w: e - 1 for w, _, e in link_spans(R, it)}
        edges = dict(re.findall(r"(\w+) leads to (\w+)\.", it["body"]))
        starts = [u for u in edges if u not in set(edges.values()) and u != it["trace"][0]]
        off = [rng.choice(starts)]
        while len(off) < d:
            off.append(edges[off[-1]])
        _, pass_h = ex.capture_messages(R.spans(it))
        idx = [ends[w] for w in it["trace"][:d]] + [ends[w] for w in off]
        X.append(torch.stack([h[0, idx] for h in pass_h]).half().cpu())  # [P, 2d, D]
        y += [1.0] * d + [-1.0] * d
        hop += list(range(d)) * 2
    X = torch.cat(X, 1)
    y, hop = torch.tensor(y, device=ex.dev), torch.tensor(hop, device=ex.dev)
    ntr, nva = int(0.6 * n) * 2 * d, int(0.75 * n) * 2 * d
    out = {}
    for p in range(X.shape[0]):
        Z = X[p].float().to(ex.dev)
        Z = (Z - Z[:ntr].mean(0)) / (Z[:ntr].std(0) + 1e-6)
        G, b = Z[:ntr].T @ Z[:ntr] / ntr, Z[:ntr].T @ y[:ntr] / ntr
        I = torch.eye(G.shape[0], device=ex.dev)
        ws = [torch.linalg.solve(G + lam * I, b) for lam in (0.03, 0.3, 3.0, 30.0)]
        w = max(ws, key=lambda w: ((Z[ntr:nva] @ w > 0) == (y[ntr:nva] > 0)).float().mean().item())
        ok = ((Z[nva:] @ w > 0) == (y[nva:] > 0)).float()
        out[f"pass_{p}"] = dict(mean=round(ok.mean().item(), 3), by_hop=[round(ok[hop[nva:] == h].mean().item(), 3) for h in range(d)])
    return dict(n_test_items=n - int(0.75 * n), **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--cells", nargs="+", type=cell_arg, required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--n-mark", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Runner("varloop", a.adapter, a.passes)
    res = dict(adapter=a.adapter, passes=a.passes, cells={})
    for t, f, d in a.cells:
        t0 = time.time()
        res["cells"][f"{t}:{f}:{d}"] = c = dict(causal=run_causal(R, t, f, d, a.n), mark=run_mark(R, t, f, d, a.n_mark))
        print(f"{t}:{f}:{d} {time.time() - t0:.0f}s", {k: v["acc"] for k, v in c["causal"].items() if isinstance(v, dict)}, c["mark"], flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    R.ex.close()


if __name__ == "__main__":
    main()
