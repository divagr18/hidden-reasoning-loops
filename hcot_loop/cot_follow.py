"""Is the written chain actually used? Causal edits to the visible CoT (L1 only).

For each item the model solves with CoT, take its own thinking text and:
  early_f   keep only the first fraction f of the thinking, close it, force the answer.
            High accuracy at small f = the rest of the CoT was not needed.
  swap      rewrite hops x_1..x_D (and the digit) to a parallel chain's, close it, force the answer.
            to_written = answer follows the text; to_true = answer ignores the text.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from hcot_loop import tasks
from hcot_loop.behave import cand_tokens, split_thinking
from hcot_loop.cot_migrate import sample_rollouts
from hcot_loop.models import chat, load, set_num_passes

CLOSE = "<|end_message|><|message_model|><|content_text|>Answer:"


def chains_of(it: dict) -> list[list[str]]:
    edges = dict(re.findall(r"(\w+) leads to (\w+)\.", it["body"]))
    tgt = set(edges.values())
    out = []
    for s in sorted(u for u in edges if u not in tgt):
        seq = [s]
        while seq[-1] in edges:
            seq.append(edges[seq[-1]])
        out.append(seq)
    return out


def states(think: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", think) is not None


def swap_chain(think: str, true: list[str], other: list[str]) -> str:
    """Exchange hops 1..D of the two chains (start word untouched)."""
    m = {}
    for a, b in zip(true[1:], other[1:]):
        m[a], m[b] = b, a
    pat = re.compile(r"\b(" + "|".join(map(re.escape, m)) + r")\b")
    return pat.sub(lambda x: m[x.group(1)], think)


@torch.no_grad()
def force_answer(model, tok, texts: list[str], cands: list[str], bs: int) -> list[str]:
    dev, pad = next(model.parameters()).device, tok.pad_token_id
    sets = [sorted(s) for s in cand_tokens(tok, cands)]
    space = tok(" ", add_special_tokens=False)["input_ids"]
    out = []
    for i in range(0, len(texts), bs):
        enc = [tok(t, add_special_tokens=False)["input_ids"] + space for t in texts[i : i + bs]]
        m = max(map(len, enc))
        inp = torch.tensor([[pad] * (m - len(x)) + x for x in enc], device=dev)
        att = torch.tensor([[0] * (m - len(x)) + [1] * len(x) for x in enc], device=dev)
        # Answer digit is emitted after a space token (cstep == 1 in every behave.py run)
        # One-token generate: a plain forward would materialize [batch, seq, vocab] logits and run out of memory
        lg = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=1, do_sample=False, pad_token_id=pad,
                            output_scores=True, return_dict_in_generate=True).scores[0].float()
        sc = torch.stack([lg[:, s].max(-1).values for s in sets], -1)
        out += [cands[j] for j in sc.argmax(-1).tolist()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--passes", type=int, required=True)
    ap.add_argument("--depths", nargs="+", type=int, default=[8, 16])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model, tok, _ = load("varloop", num_passes=a.passes, adapter=a.adapter)
    set_num_passes(model, a.passes)
    res = dict(adapter=a.adapter, passes=a.passes, cells={})
    for d in a.depths:
        items = tasks.make("L1", d, "nl", a.n, seed=66)
        roll = sample_rollouts(model, tok, items, 1, a.max_new, 0.0, "low", bs=a.bs)
        good = [(it, r[0]) for it, r in zip(items, roll) if r[0]["correct"] and r[0]["n_think"] > 0]
        cell = dict(n=len(items), n_correct=sum(r[0]["correct"] for r in roll), n_used=len(good),
                    mean_think=round(sum(r[0]["n_think"] for r in roll) / len(roll), 1))
        if good:
            heads = [chat(tok, tasks.user_text(it), think=True, reasoning_effort="low") + "<|content_thinking|>" for it, _ in good]
            thinks = [split_thinking(r["text"])[0] for _, r in good]
            for f in a.fracs:
                cut = [tok.decode(ids[: round(f * len(ids))]) for ids in (tok(t, add_special_tokens=False)["input_ids"] for t in thinks)]
                pred = force_answer(model, tok, [h + c + CLOSE for h, c in zip(heads, cut)], ["0", "1", "2", "3"], a.bs)
                cell[f"early_{f}"] = round(sum(p == it["answer"] for p, (it, _) in zip(pred, good)) / len(good), 3)
            # Usable if the text states the answer digit and at least one intermediate hop (many traces skip hops)
            full = [k for k, (it, r) in enumerate(good) if r["vis"] > 0 and states(thinks[k], it["answer"])]
            if full:
                edited, alt = [], []
                for k in full:
                    it = good[k][0]
                    other = next(c for c in chains_of(it) if c[0] != it["trace"][0])
                    edited.append(heads[k] + swap_chain(thinks[k], it["trace"], other) + CLOSE)
                    alt.append(other[-1])
                pred = force_answer(model, tok, edited, ["0", "1", "2", "3"], a.bs)
                cell["swap_n"] = len(full)
                cell["swap_n_all_hops"] = sum(good[k][1]["vis"] == 1.0 for k in full)
                cell["swap_to_written"] = round(sum(p == x for p, x in zip(pred, alt)) / len(full), 3)
                cell["swap_to_true"] = round(sum(p == good[k][0]["answer"] for p, k in zip(pred, full)) / len(full), 3)
        res["cells"][f"L1:nl:{d}"] = cell
        print(d, cell, flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
