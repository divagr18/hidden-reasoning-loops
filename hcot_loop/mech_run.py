"""Phase 3 runner: 2x2 causal intervention matrix, per-(pass, layer, channel) scan,
and per-pass intermediate-hop linear probing.

Subcommands:
  matrix  Run the full 2x2 causal intervention matrix at both D_train and D_extrap.
  scan    Causal localization scan across single passes, (pass, layer), and message channels.
  probe   Per-pass (p = 0..P-1) intermediate-hop linear probes (Pass x Hop heatmap).
  steer   Stage-3 causal intermediate-hop steering verification.

Example:
    python -m hcot_loop.mech_run matrix --adapter adapters/L1_sym_var_s0 --passes 3 --cells L1:sym:8 L1:sym:12 --n 100 --out results/p3/matrix_L1_s0.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch

from hcot_loop import tasks
from hcot_loop.mech import LoopExp
from hcot_loop.models import load


def cell_arg(s: str):
    t, f, d = s.split(":")
    return t, f, int(d)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(c - h, 3), round(c + h, 3))


def summarize(rows: list[dict], key: str):
    k = sum(int(r[key]) for r in rows)
    return dict(acc=round(k / len(rows), 3), ci=wilson(k, len(rows)), n=len(rows))


class Runner:
    def __init__(self, model_name: str, adapter: str | None, num_passes: int):
        self.model, self.tok, _ = load(model_name, num_passes=num_passes, adapter=adapter, attn_implementation="eager")
        self.ex = LoopExp(self.model, self.tok, num_passes=num_passes)
        self.suffix: dict[tuple[str, str], list[int]] = {}

    def prepare(self, items: list[dict]) -> str:
        it0 = items[0]
        key = (it0["task"], it0["fmt"])
        cand_first = set().union(*map(set, self.ex.cand_ids(it0["cands"])))
        firsts = Counter(self.ex.eval_logits(self.ex.spans(it))[0] for it in items[:10])
        g, _ = firsts.most_common(1)[0]
        self.suffix[key] = [] if g in cand_first else [g]
        return repr(self.tok.decode(self.suffix[key]))

    def spans(self, it: dict):
        sp = self.ex.spans(it)
        sp.ids = sp.ids + self.suffix[(it["task"], it["fmt"])]
        return sp


# --- 1. 2x2 CAUSAL INTERVENTION MATRIX (fixing #2) ---------------------------------------------


def run_matrix(R: Runner, cells, n: int, out_path: str):
    ex = R.ex
    res = {"num_passes": ex.num_passes, "cells": {}}
    for t, f, d in cells:
        pairs = tasks.make_pairs(t, d, f, n, seed=11)
        sfx = R.prepare([a for a, _ in pairs])
        rows = []
        t0 = time.time()
        for a, b in pairs:
            sa, sb = R.spans(a), R.spans(b)
            ia = a["cands"].index(a["answer"])
            ib = b["cands"].index(b["answer"])
            _, ca, _ = ex.eval_logits(sa)
            _, cb, _ = ex.eval_logits(sb)

            # Capture twin B's cross-pass messages across all tokens
            msgsB, _ = ex.capture_messages(sb)

            # Attention knockout variants on A
            ko_body = [(sa.q0, sa.T, sa.body0, sa.body1)]
            ko_all = [(sa.q0, sa.T, sa.user0, sa.q0)]
            ko_prefill_global = [(sa.body0, sa.q0, sa.user0, sa.body1)]

            _, c_ko_body, _ = ex.eval_logits(sa, ko_rects=ko_body)
            _, c_ko_all, _ = ex.eval_logits(sa, ko_rects=ko_all)
            _, c_ko_prefill_g, _ = ex.eval_logits(sa, ko_rects=ko_prefill_global, ko_layers=set(ex.full_layers))

            # 1) Answer-only message swap (pass-p KV cache of A left intact -> tests KV backup trap)
            assert (sa.T - sa.q0) == (sb.T - sb.q0), (sa.T - sa.q0, sb.T - sb.q0)
            patch_ans = {k: (v[:, sb.q0 :, :, :], slice(sa.q0, None), None) for k, v in msgsB.items()}
            _, c_swap_ans, _ = ex.eval_logits(sa, patch_msgs=patch_ans)

            # 2) All-token pass-boundary message swap (no stale pass-p KV cache leak)
            if sa.T == sb.T:
                patch_all = {k: (v, slice(None), None) for k, v in msgsB.items()}
                _, c_swap_all, _ = ex.eval_logits(sa, patch_msgs=patch_all)
                _, c_swap_all_ko, _ = ex.eval_logits(sa, patch_msgs=patch_all, ko_rects=ko_all)
            else:
                # Align body + sep + question from body0 onward (bit-for-bit identical length)
                off_a, off_b = sa.body0, sb.body0
                assert (sa.T - off_a) == (sb.T - off_b), (sa.T - off_a, sb.T - off_b)
                patch_all = {k: (v[:, off_b:, :, :], slice(off_a, None), None) for k, v in msgsB.items()}
                _, c_swap_all, _ = ex.eval_logits(sa, patch_msgs=patch_all)
                _, c_swap_all_ko, _ = ex.eval_logits(sa, patch_msgs=patch_all, ko_rects=ko_all)

            # 3) Pass-p KV-cache downgrade to pass 0 (both clean and + swap_msg_ans)
            _, c_kv_down_clean, _ = ex.run_with_kv_downgrade(sa, msgsB_post=None)
            # Slice B's messages from sb.q0 (same length as sa[sa.q0:])
            msgsB_q = {k: v[:, sb.q0 :, :, :] for k, v in msgsB.items()}
            assert sa.T - sa.q0 == sb.T - sb.q0
            # Wrap so run_with_kv_downgrade sees aligned post tensors
            patch_post = {k: (v, slice(None), None) for k, v in msgsB_q.items()}
            from transformers import DynamicCache
            from hcot_loop.mech import downgrade_kv_to_pass0

            cache = DynamicCache(config=ex.cfg)
            o_pre, _, _ = ex.forward(sa.ids[: sa.q0], cache=cache, use_cache=True)
            cache = o_pre.past_key_values if getattr(o_pre, "past_key_values", None) is not None else cache
            downgrade_kv_to_pass0(cache, ex.num_passes, ex.loop_start, ex.loop_end, ex.n_phys)
            o_post, _, _ = ex.forward(sa.ids[sa.q0 :], cache=cache, patch_msgs=patch_post, use_cache=True)
            _, c_swap_ans_kvdown, _ = ex.answer(o_post.last_hidden_state[0, -1], sa.item["cands"])
            del cache

            rows.append(
                dict(
                    cleanA=(ca == ia),
                    cleanB=(cb == ib),
                    ko_body_A=(c_ko_body == ia),
                    ko_all_A=(c_ko_all == ia),
                    ko_prefill_global_A=(c_ko_prefill_g == ia),
                    kv_down_clean_A=(c_kv_down_clean == ia),
                    swap_msg_ans_toB=(c_swap_ans == ib),
                    swap_msg_ans_staysA=(c_swap_ans == ia),
                    swap_msg_all_toB=(c_swap_all == ib),
                    swap_msg_all_staysA=(c_swap_all == ia),
                    swap_msg_all_ko_toB=(c_swap_all_ko == ib),
                    swap_msg_ans_kvdown_toB=(c_swap_ans_kvdown == ib),
                    swap_msg_ans_kvdown_staysA=(c_swap_ans_kvdown == ia),
                )
            )
            del msgsB

        both = [r for r in rows if r["cleanA"] and r["cleanB"]]
        cell = f"{t}:{f}:{d}"
        res["cells"][cell] = dict(
            all={k: summarize(rows, k) for k in rows[0]},
            both_clean_correct={k: summarize(both, k) for k in rows[0]} if both else {},
            n_both=len(both),
            chance=tasks.CHANCE[t],
            suffix=sfx,
        )
        print(
            cell,
            f"n_both={len(both)}",
            {k: v["acc"] for k, v in res["cells"][cell]["both_clean_correct"].items() if k.endswith(("A", "toB"))},
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")


# --- 2. CAUSAL LOCALIZATION SCAN: PASS x LAYER x CHANNEL (fixing #1) ---------------------------


def run_scan(R: Runner, cells, n: int, out_path: str):
    """Per-pass, per-(pass, layer), and per-channel (q, k, v, mlp) causal message patching."""
    ex = R.ex
    res = {"num_passes": ex.num_passes, "cells": {}}
    chan_names = ["q_msg", "k_msg", "v_msg", "mlp_msg"]

    for t, f, d in cells:
        pairs = tasks.make_pairs(t, d, f, n, seed=17)
        R.prepare([a for a, _ in pairs])
        # Keep all pairs where both A and B are clean-correct (align from body0 if prefix len differs)
        good = []
        for a, b in pairs:
            sa, sb = R.spans(a), R.spans(b)
            ia, ib = a["cands"].index(a["answer"]), b["cands"].index(b["answer"])
            if (sa.T - sa.body0) != (sb.T - sb.body0):
                continue
            if ex.eval_logits(sa)[1] == ia and ex.eval_logits(sb)[1] == ib:
                good.append((sa, sb, ia, ib))
        print(f"scan {t}:{f}:{d}: {len(good)}/{len(pairs)} clean-correct pairs", flush=True)
        if not good:
            continue

        by_pass = {p: {"toB": 0, "shift": 0.0} for p in range(1, ex.num_passes)}
        by_layer = {(p, L): {"toB": 0, "shift": 0.0} for p in range(1, ex.num_passes) for L in range(ex.loop_start, ex.loop_end)}
        by_chan = {(p, c): {"toB": 0, "shift": 0.0} for p in range(1, ex.num_passes) for c in range(4)}

        t0 = time.time()
        for sa, sb, ia, ib in good:
            _, _, sc_clean = ex.eval_logits(sa)
            base_margin = float((sc_clean[ib] - sc_clean[ia]).item())
            msgsB, _ = ex.capture_messages(sb)

            def _spec(v, chan=None):
                if sa.T == sb.T:
                    return (v, slice(None), chan)
                return (v[:, sb.body0 :, :, :], slice(sa.body0, None), chan)

            # Single-pass swap (all 12 layers, all 4 channels)
            for p in range(1, ex.num_passes):
                patch = {(p, L): _spec(msgsB[(p, L)], None) for L in range(ex.loop_start, ex.loop_end)}
                _, c_out, sc = ex.eval_logits(sa, patch_msgs=patch)
                by_pass[p]["toB"] += int(c_out == ib)
                by_pass[p]["shift"] += float((sc[ib] - sc[ia]).item()) - base_margin

                # Per-channel within pass p
                for c in range(4):
                    patch_c = {(p, L): _spec(msgsB[(p, L)], c) for L in range(ex.loop_start, ex.loop_end)}
                    _, c_out, sc = ex.eval_logits(sa, patch_msgs=patch_c)
                    by_chan[(p, c)]["toB"] += int(c_out == ib)
                    by_chan[(p, c)]["shift"] += float((sc[ib] - sc[ia]).item()) - base_margin

                # Single-(pass, layer) swap
                for L in range(ex.loop_start, ex.loop_end):
                    patch_l = {(p, L): _spec(msgsB[(p, L)], None)}
                    _, c_out, sc = ex.eval_logits(sa, patch_msgs=patch_l)
                    by_layer[(p, L)]["toB"] += int(c_out == ib)
                    by_layer[(p, L)]["shift"] += float((sc[ib] - sc[ia]).item()) - base_margin

            del msgsB

        m = len(good)
        cell = f"{t}:{f}:{d}"
        res["cells"][cell] = dict(
            n_pairs=m,
            by_pass={str(p): dict(toB=round(v["toB"] / m, 3), shift=round(v["shift"] / m, 3)) for p, v in by_pass.items()},
            by_chan={
                f"p{p}_{chan_names[c]}": dict(toB=round(v["toB"] / m, 3), shift=round(v["shift"] / m, 3))
                for (p, c), v in by_chan.items()
            },
            by_layer={
                f"p{p}_L{L}": dict(toB=round(v["toB"] / m, 3), shift=round(v["shift"] / m, 3))
                for (p, L), v in by_layer.items()
            },
        )
        top_layers = sorted(res["cells"][cell]["by_layer"].items(), key=lambda kv: (-kv[1]["toB"], -kv[1]["shift"]))[:8]
        print(f"scan {cell} ({time.time()-t0:.0f}s) by_pass={res['cells'][cell]['by_pass']} top_layers={top_layers}", flush=True)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")


# --- 3. PER-PASS INTERMEDIATE-HOP LINEAR PROBES (Pass x Hop heatmap) ---------------------------


def ridge_probe(Xtr: torch.Tensor, Ytr: torch.Tensor, Xte: torch.Tensor, Yte: torch.Tensor, n_cls: int, lams=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Batched kernel-ridge linear probe: X is [P, N, D] float32 on GPU."""
    P, N, D = Xtr.shape
    mu = Xtr.mean(1, keepdim=True)
    sd = Xtr.std(1, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd / math.sqrt(D), (Xte - mu) / sd / math.sqrt(D)
    Y = torch.nn.functional.one_hot(Ytr, n_cls).float().to(Xtr) - 1.0 / n_cls
    nv = max(1, N // 5)
    Ktt = Xtr[:, nv:] @ Xtr[:, nv:].transpose(1, 2)
    Kvt = Xtr[:, :nv] @ Xtr[:, nv:].transpose(1, 2)
    I_sub = torch.eye(N - nv, device=Xtr.device)
    lam_best = torch.full((P,), lams[0], device=Xtr.device)
    acc_best = torch.full((P,), -1.0, device=Xtr.device)
    for lam in lams:
        a = torch.linalg.solve(Ktt + lam * I_sub, Y[nv:].expand(P, -1, -1))
        av = ((Kvt @ a).argmax(-1) == Ytr[:nv]).float().mean(1)
        better = av > acc_best
        lam_best = torch.where(better, torch.full_like(lam_best, lam), lam_best)
        acc_best = torch.maximum(acc_best, av)
    K = Xtr @ Xtr.transpose(1, 2)
    Kte = Xte @ Xtr.transpose(1, 2)
    I_full = torch.eye(N, device=Xtr.device)
    out = torch.zeros(P, device=Xtr.device)
    for lam in lams:
        mask = lam_best == lam
        if not mask.any():
            continue
        a = torch.linalg.solve(K[mask] + lam * I_full, Y.expand(int(mask.sum()), -1, -1))
        out[mask] = ((Kte[mask] @ a).argmax(-1) == Yte).float().mean(1)
    return out.cpu().tolist(), acc_best.cpu().tolist()


def probe_targets(it: dict) -> dict[str, tuple[int, int]]:
    """Return {target_name: (class_idx, n_classes)} for every intermediate hop."""
    t = it["task"]
    if t == "L1":
        # Intermediate hops x_0 .. x_{D-1} are words in tasks.NODES (120 classes); final hop x_D is digit 0..3
        # Note: predicting exact word ID (120 classes) tests whether the model represents the intermediate
        # node identity; we ALSO include the final digit answer (4 classes) at every pass!
        node_to_id = {w: i for i, w in enumerate(tasks.NODES)}
        tr = it["trace"]
        out = {"final_digit": (int(it["answer"]), 4)}
        for hop in range(len(tr) - 1):
            out[f"hop_{hop}"] = (node_to_id[tr[hop]], len(tasks.NODES))
        return out
    if t == "L2":
        # Every intermediate layer l=0..D has a 4-bit vector; probe the queried wire index & parity/bit 0..3
        tr = it["trace"]
        out = {"final_answer": (int(it["answer"]), 2)}
        for l, bits in enumerate(tr):
            for w, b in enumerate(bits):
                out[f"layer_{l}_w{w}"] = (int(b), 2)
        return out
    if t == "L3":
        tr = it["trace"]
        out = {"final_answer": (it["cands"].index(it["answer"]), 2)}
        for frac_i, pos in enumerate((len(tr) // 4, len(tr) // 2, (3 * len(tr)) // 4)):
            out[f"bit_q{frac_i + 1}"] = (int(tr[pos]), 2)
        return out
    raise ValueError(t)


def ridge_embed_probe(
    Xtr: torch.Tensor,
    Ytr_emb: torch.Tensor,
    Xte: torch.Tensor,
    cand_embs: torch.Tensor,
    gold_idx: torch.Tensor,
    lams=(1e-1, 1.0, 10.0, 100.0, 1000.0),
):
    """High-SNR embedding-regression ridge probe for L1 intermediate hops.

    Fits linear map `X -> unit_embed(hop_k)` (avoids 120-class sample starvation) and evaluates
    4-way cosine ranking against the 4 chains' hop-k candidate words (`cand_embs`: [Nte, 4, E],
    chance = 0.25).
    """
    P, N, D = Xtr.shape
    mu = Xtr.mean(1, keepdim=True)
    sd = Xtr.std(1, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd / math.sqrt(D), (Xte - mu) / sd / math.sqrt(D)
    nv = max(1, N // 5)
    Ktt = Xtr[:, nv:] @ Xtr[:, nv:].transpose(1, 2)
    Kvt = Xtr[:, :nv] @ Xtr[:, nv:].transpose(1, 2)
    I_sub = torch.eye(N - nv, device=Xtr.device)
    lam_best = torch.full((P,), lams[0], device=Xtr.device)
    cos_best = torch.full((P,), -1e9, device=Xtr.device)
    Y_sub = Ytr_emb[nv:].expand(P, -1, -1)
    Y_val = Ytr_emb[:nv].unsqueeze(0)
    for lam in lams:
        a = torch.linalg.solve(Ktt + lam * I_sub, Y_sub)
        pred_v = torch.nn.functional.normalize(Kvt @ a, dim=-1)
        sc = (pred_v * Y_val).sum(-1).mean(1)
        better = sc > cos_best
        lam_best = torch.where(better, torch.full_like(lam_best, lam), lam_best)
        cos_best = torch.maximum(cos_best, sc)

    K = Xtr @ Xtr.transpose(1, 2)
    Kte = Xte @ Xtr.transpose(1, 2)
    I_full = torch.eye(N, device=Xtr.device)
    out = torch.zeros(P, device=Xtr.device)
    for lam in lams:
        mask = lam_best == lam
        if not mask.any():
            continue
        a = torch.linalg.solve(K[mask] + lam * I_full, Ytr_emb.expand(int(mask.sum()), -1, -1))
        pred = torch.nn.functional.normalize(Kte[mask] @ a, dim=-1)  # [Pm, Nte, E]
        sims = torch.einsum("pne,nce->pnc", pred, cand_embs)  # [Pm, Nte, 4]
        out[mask] = (sims.argmax(-1) == gold_idx.unsqueeze(0)).float().mean(1)
    return out.cpu().tolist()


def _l1_chains_at_hops(it: dict) -> list[list[str]]:
    """Reconstruct the 4 chains' node lists [chain0, chain1, chain2, chain3] from L1 item text."""
    import re

    body = it["body"]
    if it["fmt"] == "sym":
        edges = dict(re.findall(r"(\w+)->(\w+)", body))
    else:
        edges = dict(re.findall(r"(\w+) leads to (\w+)\.", body))
    targets = set(edges.values())
    starts = sorted(u for u in edges if u not in targets)
    chains = []
    for s in starts:
        seq = [s]
        cur = s
        while cur in edges:
            cur = edges[cur]
            seq.append(cur)
        chains.append(seq)
    return chains


@torch.no_grad()
def run_probe(R: Runner, cells, n: int, out_path: str):
    ex = R.ex
    res = {"num_passes": ex.num_passes, "cells": {}}
    # Precompute unit embeddings for the 120 node words (mean of subword embeddings for " " + w)
    emb_w = ex.lm.embed_tokens.weight.detach().float()
    node_embs = {}
    for w in tasks.NODES:
        tids = R.tok(" " + w, add_special_tokens=False)["input_ids"]
        v = emb_w[tids].mean(0)
        node_embs[w] = torch.nn.functional.normalize(v, dim=-1)

    for t, f, d in cells:
        items = tasks.make(t, d, f, n, seed=23)
        R.prepare(items)
        t0 = time.time()
        H_prompt, H_ans = [], []
        ys: dict[str, list[int]] = {}
        ncls_map: dict[str, int] = {}
        l1_chains_all = []
        for it in items:
            sp = R.spans(it)
            _, pass_h = ex.capture_messages(sp)  # list of P tensors [1, T, D] at end of L17
            H_prompt.append(torch.stack([h[0, sp.q0 - 1] for h in pass_h]).half().cpu())
            H_ans.append(torch.stack([h[0, -1] for h in pass_h]).half().cpu())
            for k, (y, nc) in probe_targets(it).items():
                if t == "L1" and k.startswith("hop_"):
                    continue  # handled by high-SNR 4-way embedding regression below
                ys.setdefault(k, []).append(y)
                ncls_map[k] = nc
            if t == "L1":
                l1_chains_all.append(_l1_chains_at_hops(it))

        HP = torch.stack(H_prompt)  # [N, P, D]
        HA = torch.stack(H_ans)
        n_test = min(500, n // 4)
        ntr = n - n_test
        seen = {tasks.user_text(it) for it in items[:ntr]}
        keep = [ntr + i for i, it in enumerate(items[ntr:]) if tasks.user_text(it) not in seen]
        idx_te = torch.tensor(keep, dtype=torch.long)
        HP = torch.cat([HP[:ntr], HP[idx_te]]).transpose(0, 1).float().to(ex.dev)  # [P, N', D]
        HA = torch.cat([HA[:ntr], HA[idx_te]]).transpose(0, 1).float().to(ex.dev)

        cell_res = {"_n_train": ntr, "_n_test": len(keep), "prompt_end": {}, "answer_pos": {}}
        for name, vals in ys.items():
            y = torch.tensor(vals[:ntr] + [vals[i] for i in keep], device=ex.dev)
            nc = ncls_map[name]
            te_p, _ = ridge_probe(HP[:, :ntr], y[:ntr], HP[:, ntr:], y[ntr:], nc)
            te_a, _ = ridge_probe(HA[:, :ntr], y[:ntr], HA[:, ntr:], y[ntr:], nc)
            cell_res["prompt_end"][name] = [round(x, 3) for x in te_p]
            cell_res["answer_pos"][name] = [round(x, 3) for x in te_a]

        if t == "L1":
            # 4-way chain-hop embedding regression probe (chance = 0.25) for every hop 0..d-1
            for hop in range(d):
                Ytr_e = torch.stack([node_embs[items[i]["trace"][hop]] for i in range(ntr)]).to(ex.dev)
                cand_list, gold_list = [], []
                for i in keep:
                    ch_words = [ch[hop] for ch in l1_chains_all[i]]
                    cand_list.append(torch.stack([node_embs[w] for w in ch_words]))
                    gold_list.append(ch_words.index(items[i]["trace"][hop]))
                cand_embs = torch.stack(cand_list).to(ex.dev)  # [Nte, 4, E]
                gold_idx = torch.tensor(gold_list, device=ex.dev)
                te_p = ridge_embed_probe(HP[:, :ntr], Ytr_e, HP[:, ntr:], cand_embs, gold_idx)
                te_a = ridge_embed_probe(HA[:, :ntr], Ytr_e, HA[:, ntr:], cand_embs, gold_idx)
                cell_res["prompt_end"][f"hop_{hop}_4way"] = [round(x, 3) for x in te_p]
                cell_res["answer_pos"][f"hop_{hop}_4way"] = [round(x, 3) for x in te_a]

        cell = f"{t}:{f}:{d}"
        res["cells"][cell] = cell_res
        print(f"probe {cell} ({time.time()-t0:.0f}s) answer_pos summary:", flush=True)
        for k in list(cell_res["answer_pos"].keys())[:14]:
            print(f"  {k:14s}: ans={cell_res['answer_pos'][k]} | prompt_end={cell_res['prompt_end'][k]}", flush=True)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["matrix", "scan", "probe"])
    ap.add_argument("--model", default="varloop")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--cells", nargs="+", type=cell_arg, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    R = Runner(a.model, a.adapter, a.passes)
    try:
        if a.exp == "matrix":
            run_matrix(R, a.cells, a.n, a.out)
        elif a.exp == "scan":
            run_scan(R, a.cells, a.n, a.out)
        else:
            run_probe(R, a.cells, a.n, a.out)
    finally:
        R.ex.close()


if __name__ == "__main__":
    main()
