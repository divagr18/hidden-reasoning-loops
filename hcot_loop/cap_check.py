"""General capability & KL-drift check (fixing #4: WikiText-2 PPL alone is a weak capability proxy).

Compares base `varloop` vs a fine-tuned adapter at P=3 on:
  1) 60 held-out GSM8K math word problems (`openai/gsm8k`, test[:60], reasoning_effort='low')
  2) Mean next-token KL(base || adapted) on 30 diverse general prose passages (non-task distribution).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from hcot_loop.behave import split_thinking
from hcot_loop.models import chat, load, set_num_passes


PROSE = [
    "In 1928, Alexander Fleming returned to his laboratory at St Mary's Hospital in London and noticed a clear zone around a mold contaminating a Petri dish of Staphylococcus bacteria.",
    "Plate tectonics explains how Earth's lithosphere is divided into rigid slabs that slowly drift across the asthenosphere, forming mountain ranges, ocean trenches, and volcanic arcs.",
    "The Fast Fourier Transform reduces the asymptotic complexity of computing a discrete Fourier transform of length N from O(N^2) to O(N log N) by exploiting symmetry.",
    "Photosynthesis converts light energy into chemical energy inside chloroplasts, splitting water molecules to release oxygen while fixing atmospheric carbon dioxide into glucose.",
    "During the Bretton Woods Conference of 1944, delegates from forty-four Allied nations designed a post-war international monetary system anchored by gold convertibility.",
    "In statistical mechanics, the partition function encodes how the probabilities of microstates are distributed across energy levels at thermal equilibrium.",
    "Coral reefs occupy less than one percent of the ocean floor yet support roughly a quarter of all known marine species through intricate symbiotic food webs.",
    "Public-key cryptography separates encryption and decryption keys using computationally hard problems such as integer factorization or discrete logarithms on elliptic curves.",
    "The printing press introduced by Johannes Gutenberg around 1440 dramatically lowered the cost of reproducing texts, accelerating literacy and scientific exchange across Europe.",
    "Bayesian inference updates a prior probability distribution into a posterior distribution in proportion to the likelihood of observed evidence.",
    "Superconductors expel magnetic flux below a critical temperature through the Meissner effect and sustain persistent electric currents with zero measurable resistance.",
    "The Silk Road was not a single highway but a shifting network of overland and maritime trade routes linking East Asia, Central Asia, Persia, and the Mediterranean.",
]


def extract_num(text: str) -> str:
    _, tail = split_thinking(text)
    if not tail.strip():
        tail = text
    m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", tail)
    if m:
        return m[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", tail)
    return nums[-1].replace(",", "").strip() if nums else ""


@torch.no_grad()
def eval_gsm8k(model, tok, items: list[tuple[str, str]], max_new: int = 512, bs: int = 8):
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    end_s = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = {tok.eos_token_id, pad} | ({end_s} if isinstance(end_s, int) and end_s >= 0 else set())

    prompts = [
        chat(
            tok,
            f"Solve this math problem and end your response with '#### <number>'.\n\n{q}",
            think=True,
            reasoning_effort="low",
        )
        for q, _ in items
    ]
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    correct = 0
    thinks, rows = [], []
    for i in range(0, len(items), bs):
        chunk = enc[i : i + bs]
        mlen = max(map(len, chunk))
        inp = torch.tensor([[pad] * (mlen - len(x)) + x for x in chunk], device=dev)
        att = torch.tensor([[0] * (mlen - len(x)) + [1] * len(x) for x in chunk], device=dev)
        g = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new, do_sample=False, pad_token_id=pad, eos_token_id=sorted(stop_ids))
        seqs = g[:, mlen:]
        for b in range(len(chunk)):
            gen = seqs[b].tolist()
            eos = [pos for pos, t in enumerate(gen) if t in stop_ids]
            truncated = not eos
            gen = gen[: eos[0] + 1] if eos else gen
            txt = tok.decode(gen, skip_special_tokens=False)
            think, _ = split_thinking(txt)
            thinks.append(len(tok(think, add_special_tokens=False)["input_ids"]) if think else 0)
            pred = extract_num(txt)
            gold = items[i + b][1]
            try:
                ok = abs(float(pred) - float(gold)) < 1e-4
            except Exception:
                ok = pred == gold
            ok = bool(ok) and not truncated
            correct += int(ok)
            rows.append(dict(idx=i + b, ok=ok, truncated=truncated, pred=pred, gold=gold, n_think=thinks[-1], text=txt))
    return dict(acc=round(correct / len(items), 3), correct=correct, n=len(items), mean_think=round(sum(thinks) / len(thinks), 1),
                truncated=sum(r["truncated"] for r in rows), rows=rows)


@torch.no_grad()
def prose_logprobs(model, tok):
    dev = next(model.parameters()).device
    out = []
    for s in PROSE:
        ids = tok(s, return_tensors="pt")["input_ids"].to(dev)
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        out.append(F.log_softmax(logits, dim=-1).cpu())
    return out


def load_gsm8k(n: int) -> list[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n}]")
    items = []
    for row in ds:
        gold = row["answer"].split("####")[-1].replace(",", "").strip()
        items.append((row["question"], gold))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="varloop")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    items = load_gsm8k(a.n)

    # 1. Base model
    m_base, tok, _ = load(a.model, num_passes=a.passes, adapter=None, attn_implementation="eager")
    set_num_passes(m_base, a.passes)
    base_gsm = eval_gsm8k(m_base, tok, items, a.max_new, a.bs)
    base_lp = prose_logprobs(m_base, tok)
    del m_base
    torch.cuda.empty_cache()

    # 2. Adapted model
    m_ad, tok, _ = load(a.model, num_passes=a.passes, adapter=a.adapter, attn_implementation="eager")
    set_num_passes(m_ad, a.passes)
    ad_gsm = eval_gsm8k(m_ad, tok, items, a.max_new, a.bs)
    ad_lp = prose_logprobs(m_ad, tok)
    del m_ad
    torch.cuda.empty_cache()

    # Compute mean token-level KL(base || adapted) and PPL ratio on general prose
    kls = []
    for lp_b, lp_a in zip(base_lp, ad_lp):
        kl = (lp_b.exp() * (lp_b - lp_a)).sum(-1).mean().item()
        kls.append(kl)

    # Paired exact McNemar test on the same problems
    from scipy.stats import binomtest

    rb, ra = base_gsm.pop("rows"), ad_gsm.pop("rows")
    lost = sum(x["ok"] and not y["ok"] for x, y in zip(rb, ra))
    won = sum(y["ok"] and not x["ok"] for x, y in zip(rb, ra))
    mcnemar_p = binomtest(lost, lost + won).pvalue if lost + won else 1.0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).with_suffix(".rows.json").write_text(json.dumps(dict(base=rb, adapted=ra)), encoding="utf-8")

    res = dict(
        lost=lost,
        won=won,
        mcnemar_p=round(float(mcnemar_p), 4),
        model=a.model,
        adapter=a.adapter,
        passes=a.passes,
        gsm8k_base=base_gsm,
        gsm8k_adapted=ad_gsm,
        prose_mean_kl_nats=round(sum(kls) / len(kls), 5),
        prose_max_kl_nats=round(max(kls), 5),
        seconds=round(time.time() - t0, 1),
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
