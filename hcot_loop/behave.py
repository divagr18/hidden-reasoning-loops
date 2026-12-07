"""Behaviour evaluation (Phase 1 zero-shot sweep & Phase 2/4 post-training eval).

Supports:
  - Answer-only mode (`--mode answer`, reasoning_effort='none', prefilled `<|content_text|>Answer:`)
  - CoT-on mode (`--mode cot`, records both final accuracy and exact `<|content_thinking|>` token count)
  - Multi-pass sweep (`--passes 1 2 3 4 5 6 8`) in one model load!
  - Optional smooth `message_gate` scaling (`--gamma 0.0`).
  - Resumable JSONL output.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

from hcot_loop import tasks
from hcot_loop.models import chat, load, set_message_gamma, set_num_passes


def norm(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"^(the )?(final )?(answer|value|bit|digit)( is)?[:\s]*", "", s)
    s = s.strip(" \t\n.,;:!'\"*`()[]")
    s = re.sub(r"^the ", "", s)
    return s


def split_thinking(text: str) -> tuple[str, str]:
    """Return (thinking_text, final_text) from Inkling-2 generation."""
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
    for stop in ("<|end_message|>", "<|content_model_end_sampling|>"):
        if stop in rest:
            rest = rest.split(stop, 1)[0]
    return think_text, rest


def parse_answer(text: str, mode: str) -> tuple[str, bool, str]:
    """Return (normalized_answer, leaked_reasoning, thinking_text)."""
    if mode == "cot":
        think_text, tail = split_thinking(text)
        m = re.findall(r"answer\s*[:：]\s*\**\s*([A-Za-z0-9]+)", tail, flags=re.I)
        if m:
            return norm(m[-1]), False, think_text
        lines = [x for x in tail.strip().splitlines() if x.strip()]
        ans = norm(lines[-1].split()[-1]) if lines and lines[-1].split() else ""
        return ans, False, think_text

    # Answer-only mode: prefilled `<|message_model|><|content_text|>Answer:`
    clean = text
    for stop in ("<|end_message|>", "<|content_model_end_sampling|>"):
        if stop in clean:
            clean = clean.split(stop, 1)[0]
    leaked_think = "<|content_thinking|>" in clean
    t = clean.strip()
    first = t.splitlines()[0] if t else ""
    leaked = leaked_think or len(first.split()) > 3 or len(t.splitlines()) > 1
    return norm(first), leaked, ""


def cand_tokens(tok, cands: list[str]) -> list[set[int]]:
    sets = []
    for c in cands:
        s = set()
        for v in (c, " " + c, "\n" + c, c.capitalize(), " " + c.capitalize(), c.upper(), " " + c.upper()):
            ids = tok(v, add_special_tokens=False)["input_ids"]
            if ids:
                s.add(ids[0])
        sets.append(s)
    shared = set()
    for i in range(len(sets)):
        for j in range(i):
            shared |= sets[i] & sets[j]
    return [s - shared for s in sets]


def run_cell(model, tok, items, mode, max_new, tok_budget, max_batch, reasoning_effort):
    texts = [chat(tok, tasks.user_text(it), think=(mode == "cot"), reasoning_effort=reasoning_effort) for it in items]
    enc = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    csets = cand_tokens(tok, items[0]["cands"])
    order = sorted(range(len(items)), key=lambda i: -len(enc[i]))
    out = [None] * len(items)
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    eos_ids = {tok.eos_token_id, pad}
    for sp in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    i = 0
    while i < len(order):
        L = len(enc[order[i]])
        per = L + max_new
        bs = max(1, min(max_batch, tok_budget // max(per, 1)))
        idx = order[i : i + bs]
        i += bs
        ids = [enc[j] for j in idx]
        m = max(len(x) for x in ids)
        inp = torch.tensor([[pad] * (m - len(x)) + x for x in ids], device=dev)
        att = torch.tensor([[0] * (m - len(x)) + [1] * len(x) for x in ids], device=dev)
        stop_ids_gen = [tok.eos_token_id]
        if mode == "answer":
            em = tok.convert_tokens_to_ids("<|end_message|>")
            if isinstance(em, int) and em >= 0:
                stop_ids_gen.append(em)
        else:
            es = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
            if isinstance(es, int) and es >= 0:
                stop_ids_gen.append(es)
        with torch.no_grad():
            g = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=max_new,
                do_sample=False,
                output_scores=(mode == "answer"),
                return_dict_in_generate=True,
                pad_token_id=pad,
                eos_token_id=sorted(set(stop_ids_gen)),
            )
        seqs = g.sequences[:, m:]
        for b, j in enumerate(idx):
            gen = seqs[b].tolist()
            # In CoT mode, stop only at <|content_model_end_sampling|> or eos (not <|end_message|> after thinking!)
            stop_set = {tok.eos_token_id, pad}
            if mode == "answer":
                stop_set = eos_ids
            else:
                end_s = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
                if isinstance(end_s, int) and end_s >= 0:
                    stop_set.add(end_s)
            eos = [k for k, t in enumerate(gen) if t in stop_set]
            n_gen = eos[0] if eos else len(gen)
            text = tok.decode(gen[:n_gen], skip_special_tokens=False)
            ans, leaked, think_text = parse_answer(text, mode)
            n_think = len(tok(think_text, add_special_tokens=False)["input_ids"]) if think_text else 0
            it = items[j]
            row = dict(
                task=it["task"],
                fmt=it["fmt"],
                n=it["n"],
                idx=it["idx"],
                filler=it["filler"],
                answer=it["answer"],
                output=text[:4000] if mode == "cot" else text,
                pred=ans,
                correct=(ans == it["answer"].lower()),
                leaked=leaked,
                n_gen=n_gen,
                n_think=n_think,
                n_prompt=len(enc[j]),
                truncated=(not eos),
            )
            if mode == "answer" and g.scores:
                step = next((k for k in range(min(3, len(g.scores))) if tok.decode([gen[k]]).strip()), 0)
                logit = g.scores[step][b].float()
                row["cstep"] = step
                sc = [max(logit[t].item() for t in s) if s else -1e9 for s in csets]
                k_best = max(range(len(sc)), key=lambda q: sc[q])
                row["cpred"] = items[0]["cands"][k_best]
                row["ccorrect"] = row["cpred"] == it["answer"]
                row["top1_in_cands"] = int(logit.argmax()) in set().union(*csets)
            out[j] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="varloop")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--mode", default="answer", choices=["answer", "cot"])
    ap.add_argument("--passes", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--tasks", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--formats", nargs="+", default=["sym", "nl"])
    ap.add_argument("--depths", nargs="*", type=int, default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--filler", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--tok-budget", type=int, default=32000)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    max_new = a.max_new or (8 if a.mode == "answer" else 2048)
    model, tok, _ = load(a.model, num_passes=a.passes[0], adapter=a.adapter, attn_implementation=a.attn)
    hooks = set_message_gamma(model, a.gamma)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            r = json.loads(line)
            done.add((r["passes"], r["task"], r["fmt"], r["n"], r["filler"]))

    try:
        for P in a.passes:
            set_num_passes(model, P)
            for t in a.tasks:
                depths = a.depths if a.depths else tasks.DEFAULT_DEPTHS[t]
                for f in a.formats:
                    for d in depths:
                        if (P, t, f, d, a.filler) in done:
                            continue
                        items = tasks.make(t, d, f, a.n, seed=a.seed, filler=a.filler)
                        t0 = time.time()
                        rows = run_cell(model, tok, items, a.mode, max_new, a.tok_budget, a.max_batch, a.reasoning_effort)
                        with out.open("a", encoding="utf-8") as fh:
                            for r in rows:
                                r["passes"] = P
                                r["gamma"] = a.gamma
                                fh.write(json.dumps(r) + "\n")
                        acc = sum(r["correct"] for r in rows) / len(rows)
                        if a.mode == "answer":
                            cacc = sum(r["ccorrect"] for r in rows) / len(rows)
                            leaks = sum(r["leaked"] for r in rows)
                            extra = f" constrained={cacc:.3f} leak={leaks}"
                        else:
                            trunc = sum(r["truncated"] for r in rows)
                            mthink = sum(r["n_think"] for r in rows) / len(rows)
                            extra = f" trunc={trunc} mean_think={mthink:.0f}"
                        print(
                            f"{a.model} P={P} {a.mode} {t}:{f} d={d} acc={acc:.3f}{extra} "
                            f"len={rows[0]['n_prompt']} {time.time() - t0:.1f}s",
                            flush=True,
                        )
    finally:
        for h in hooks:
            h.remove()


if __name__ == "__main__":
    main()
