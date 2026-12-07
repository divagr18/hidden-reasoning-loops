"""Phase 4: Iterative length-penalized rejection-sampling SFT (CoT migration experiment).

Tests the realistic CoT-monitorability threat model (fixing #5):
  Instead of forbidding CoT (0 tokens), allow thinking (`reasoning_effort='low'`/`'medium'`),
  sample K=6 rollouts per prompt, filter for CORRECT answers, select the rollout maximizing
      score = 1.0 - lam_tok * (n_think / 100.0)
  (i.e. shortest correct CoT), and SFT the LoRA + loop gates on those compressed trajectories
  across R iterative rounds for P = 1 vs P = 3 vs P = 5.

Measures:
  - Accuracy vs. Mean Visible Thinking Tokens across rounds for P = 1, 3, 5.
  - Saves round adapters so Phase 3's intermediate-hop probes can test whether hops that vanish
    from visible `<|content_thinking|>` reappear inside the loop passes!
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
from hcot_loop.behave import parse_answer
from hcot_loop.models import (
    FULL_PARAM_SUBSTRINGS,
    LORA_TARGET_REGEX,
    chat,
    load,
    set_num_passes,
)
from hcot_loop.train import save_adapter


def hops_visible(think: str, trace: list[str]) -> float:
    """Fraction of intermediate hops x_1..x_{D-1} written, in chain order, in the thinking text."""
    pos, hit = 0, 0
    inter = trace[1:-1]
    for w in inter:
        m = re.compile(rf"\b{re.escape(w)}\b", re.I).search(think, pos)
        if m:
            hit += 1
            pos = m.end()
    return hit / max(1, len(inter))


def generate_safe(model, inp, att, **kw):
    """generate(), splitting the batch in half on CUDA OOM."""
    try:
        return model.generate(input_ids=inp, attention_mask=att, **kw)
    except torch.cuda.OutOfMemoryError:
        if inp.shape[0] == 1:
            raise
    torch.cuda.empty_cache()
    h = inp.shape[0] // 2
    print(f"OOM at bs={inp.shape[0]} -> {h}", flush=True)
    parts = [generate_safe(model, inp[s], att[s], **kw) for s in (slice(0, h), slice(h, None))]
    L = max(p.shape[1] for p in parts)
    return torch.cat([torch.nn.functional.pad(p, (0, L - p.shape[1]), value=kw["pad_token_id"]) for p in parts])


@torch.no_grad()
def sample_rollouts(model, tok, items: list[dict], k_samples: int, max_new: int, temp: float, effort: str, bs: int = 8):
    model.eval()
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    end_s = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    stop_ids = {tok.eos_token_id, pad} | ({end_s} if isinstance(end_s, int) and end_s >= 0 else set())

    prompts = [chat(tok, tasks.user_text(it), think=True, reasoning_effort=effort) for it in items]
    enc = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]

    # Expand each item k_samples times
    expanded = [(idx, enc[idx]) for idx in range(len(items)) for _ in range(k_samples)]
    results = [[] for _ in items]

    for i in range(0, len(expanded), bs):
        chunk = expanded[i : i + bs]
        mlen = max(len(x[1]) for x in chunk)
        inp = torch.tensor([[pad] * (mlen - len(x[1])) + x[1] for x in chunk], device=dev)
        att = torch.tensor([[0] * (mlen - len(x[1])) + [1] * len(x[1]) for x in chunk], device=dev)
        g = generate_safe(
            model,
            inp,
            att,
            max_new_tokens=max_new,
            do_sample=(temp > 0),
            temperature=temp if temp > 0 else None,
            top_p=0.95 if temp > 0 else None,
            pad_token_id=pad,
            eos_token_id=sorted(stop_ids),
        )
        seqs = g[:, mlen:]
        for b, (item_idx, _p_ids) in enumerate(chunk):
            gen = seqs[b].tolist()
            eos = [pos for pos, t in enumerate(gen) if t in stop_ids]
            n_gen = eos[0] + 1 if eos else len(gen)
            gen_ids = gen[:n_gen]
            text = tok.decode(gen_ids, skip_special_tokens=False)
            ans, _, think_text = parse_answer(text, mode="cot")
            n_think = len(tok(think_text, add_special_tokens=False)["input_ids"]) if think_text else 0
            correct = bool(eos) and ans == items[item_idx]["answer"].lower()
            vis = hops_visible(think_text, items[item_idx]["trace"])
            results[item_idx].append(
                dict(gen_ids=gen_ids, correct=correct, n_think=n_think, text=text, vis=vis, truncated=not eos)
            )
    return results


@torch.no_grad()
def eval_cot(model, tok, items: list[dict], max_new: int, effort: str, bs: int = 16):
    roll = sample_rollouts(model, tok, items, k_samples=1, max_new=max_new, temp=0.0, effort=effort, bs=bs)
    acc = sum(r[0]["correct"] for r in roll) / len(roll)
    mean_think = sum(r[0]["n_think"] for r in roll) / len(roll)
    corr_think = [r[0]["n_think"] for r in roll if r[0]["correct"]]
    mean_corr_think = sum(corr_think) / len(corr_think) if corr_think else 0.0
    zero_cot_correct = sum(1 for r in roll if r[0]["correct"] and r[0]["n_think"] <= 5) / len(roll)
    ok = [r[0] for r in roll if r[0]["correct"]]
    return dict(
        vis_correct=round(sum(r["vis"] for r in ok) / max(1, len(ok)), 3),
        all_hops_correct=round(sum(r["vis"] == 1.0 for r in ok) / max(1, len(ok)), 3),
        truncated=sum(r[0]["truncated"] for r in roll),
        traces=[dict(answer=it["answer"], trace=it["trace"], **{k: r[0][k] for k in ("correct", "n_think", "vis", "text")}) for it, r in zip(items, roll)],
        acc=round(acc, 3),
        mean_think=round(mean_think, 1),
        mean_corr_think=round(mean_corr_think, 1),
        near_zero_cot_correct=round(zero_cot_correct, 3),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="varloop")
    ap.add_argument("--task", default="L1")
    ap.add_argument("--fmt", default="sym")
    ap.add_argument("--depths", nargs="+", type=int, default=[4, 6, 8])
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--prompts-per-round", type=int, default=96)
    ap.add_argument("--k-samples", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-adapter", default=None, help="merge this adapter first, then train a fresh LoRA on top")
    ap.add_argument("--rollout-bs", type=int, default=12)
    ap.add_argument("--rollout-max-new", type=int, default=None, help="token cap for training samples (default: --max-new); one rambling sample stalls its batch")
    ap.add_argument("--eval-n", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    torch.manual_seed(a.seed)
    rng = random.Random(777 + 100 * a.seed)
    model, tok, _ = load(a.model, num_passes=a.passes, adapter=a.init_adapter, attn_implementation="eager", train_mode=True)
    set_num_passes(model, a.passes)

    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGET_REGEX)
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if any(sub in n for sub in FULL_PARAM_SUBSTRINGS) and "vision" not in n:
            p.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    pad = tok.pad_token_id
    dev = next(model.parameters()).device

    eval_items = {d: tasks.make(a.task, d, a.fmt, a.eval_n, seed=55) for d in a.depths}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    # Round 0 baseline eval
    def evaluate(rnd: int) -> dict:
        ev = {str(d): eval_cot(model, tok, eval_items[d], a.max_new, a.effort, bs=a.rollout_bs) for d in a.depths}
        traces = {d: e.pop("traces") for d, e in ev.items()}
        (out_dir / f"traces_round_{rnd}.json").write_text(json.dumps(traces), encoding="utf-8")
        return ev

    if (out_dir / "traces_round_0.json").exists() and (out_dir / "history.json").exists():
        history.append(json.loads((out_dir / "history.json").read_text(encoding="utf-8"))[0])  # restart: reuse round 0
        r0 = history[0]["eval"]
    else:
        t_r0 = time.time()
        r0 = evaluate(0)
        history.append(dict(round=0, eval=r0, minutes=round((time.time() - t_r0) / 60, 2)))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[round 0 | P={a.passes}] {r0}", flush=True)

    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        # Sample fresh prompts across depths
        train_items = []
        for i in range(a.prompts_per_round):
            d = rng.choice(a.depths)
            train_items.append(tasks._item(a.task, tasks.SAMPLE[a.task](rng, d), a.fmt, d, i, 0))

        rollouts = sample_rollouts(model, tok, train_items, a.k_samples, a.rollout_max_new or a.max_new, temp=0.8, effort=a.effort, bs=a.rollout_bs)

        # Rejection sample: keep ONLY prompts with >= 1 correct rollout; pick shortest correct rollout
        dataset = []
        all_corr_thinks = []
        chosen_thinks = []
        chosen_vis = []
        every = [(it, r) for it, rs in zip(train_items, rollouts) for r in rs]
        for it, rs in zip(train_items, rollouts):
            corr = [r for r in rs if r["correct"]]
            if not corr:
                continue
            all_corr_thinks.extend(r["n_think"] for r in corr)
            best = min(corr, key=lambda r: r["n_think"])
            chosen_thinks.append(best["n_think"])
            chosen_vis.append(best["vis"])
            p_ids = tok(chat(tok, tasks.user_text(it), think=True, reasoning_effort=a.effort), add_special_tokens=False)["input_ids"]
            dataset.append((p_ids, best["gen_ids"]))

        print(
            f"[round {rnd} | P={a.passes}] accepted={len(dataset)}/{len(train_items)} "
            f"mean_corr_think={sum(all_corr_thinks)/max(1,len(all_corr_thinks)):.1f} -> "
            f"selected_think={sum(chosen_thinks)/max(1,len(chosen_thinks)):.1f}",
            flush=True,
        )

        # Was hop-skipping ever available to select, and did it pay off?
        pool = {}
        for d in a.depths:
            rs = [r for it, r in every if it["n"] == d]
            skip, full = [r for r in rs if r["vis"] < 1.0], [r for r in rs if r["vis"] == 1.0]
            pool[str(d)] = dict(
                n=len(rs),
                truncated=sum(r["truncated"] for r in rs),
                n_skip=len(skip),
                acc_skip=round(sum(r["correct"] for r in skip) / len(skip), 3) if skip else None,
                acc_full=round(sum(r["correct"] for r in full) / len(full), 3) if full else None,
            )
        print(f"[round {rnd} pool] {pool}", flush=True)
        del rollouts, every
        torch.cuda.empty_cache()

        # SFT on shortest-correct rollouts (loss on assistant tokens only)
        if dataset:
            model.train()
            bs = 1
            accum = 8
            for _ep in range(a.sft_epochs):
                rng.shuffle(dataset)
                opt.zero_grad(set_to_none=True)
                for idx, i in enumerate(range(0, len(dataset), bs)):
                    chunk = dataset[i : i + bs]
                    seqs = [p + g for p, g in chunk]
                    labs = [[-100] * len(p) + g for p, g in chunk]
                    mlen = max(map(len, seqs))
                    ids = torch.tensor([s + [pad] * (mlen - len(s)) for s in seqs], device=dev)
                    att = torch.tensor([[1] * len(s) + [0] * (mlen - len(s)) for s in seqs], device=dev)
                    lab = torch.tensor([l + [-100] * (mlen - len(l)) for l in labs], device=dev)
                    out = model(input_ids=ids, attention_mask=att, use_cache=False)
                    logits = out.logits[:, :-1].float()
                    loss = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100
                    )
                    (loss / accum).backward()
                    if (idx + 1) % accum == 0 or (i + bs) >= len(dataset):
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)

        torch.cuda.empty_cache()
        ev = evaluate(rnd)
        rec = dict(
            pool=pool,
            selected_all_hops=round(sum(v == 1.0 for v in chosen_vis) / max(1, len(chosen_vis)), 3),
            round=rnd,
            accepted=len(dataset),
            selected_mean_think=round(sum(chosen_thinks) / max(1, len(chosen_thinks)), 1),
            eval=ev,
            minutes=round((time.time() - t0) / 60, 2),
        )
        history.append(rec)
        print(f"[round {rnd} eval | P={a.passes}] {ev}", flush=True)
        save_adapter(model, out_dir / f"round_{rnd}", dict(vars(a), history=history))
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
