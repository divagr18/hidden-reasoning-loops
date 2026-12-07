"""Phase 2: Matched-convergence LoRA + full loop-gate SFT for Inkling-2 varloop.

Fixes issue #3 from OLMo-Hybrid:
  - Uses native `TML-d24-varloop-research` pass counts (`--passes 1`, `--passes 3`, `--passes 5`,
    or varloop multi-pass `--passes 1 2 3` sampled per batch) with zero post-hoc hard clamping.
  - Matched convergence: evaluates periodically on a held-out selection set at `max_depth`
    (`seed=99`) and stops early once selection accuracy >= 0.98 for 3 consecutive evals (or
    plateaus), giving slower arms (e.g. P=1) the full budget up to `--max-steps` so optimization
    speed is not confounded with reasoning-depth capacity.
  - Saves both `best` (highest selection accuracy) and `final` adapters, including `loop_params.pt`
    for the unfrozen BF16/FP32 message-gate and AttnRes parameters.

Example (fixed-P arm):
    python -m hcot_loop.train --task L1 --fmt sym --passes 3 --max-depth 8 --seed 0 --out adapters/L1_sym_p3_s0
Example (varloop extrapolation arm):
    python -m hcot_loop.train --task L1 --fmt sym --passes 1 2 3 --max-depth 8 --seed 0 --out adapters/L1_sym_var_s0
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from hcot_loop import tasks
from hcot_loop.models import (
    FULL_PARAM_SUBSTRINGS,
    LORA_TARGET_REGEX,
    chat,
    load,
    set_message_gamma,
    set_num_passes,
)


def curriculum_depths(max_depth: int, task: str) -> list[int]:
    if task == "L1":
        base = [2, 4, 6, 8, 10, 12]
    elif task == "L2":
        base = [1, 2, 3, 4, 5, 6, 8]
    else:
        base = [4, 8, 16, 32, 64]
    ds = [d for d in base if d < max_depth] + [max_depth]
    return sorted(set(ds))


def sample_batch(task: str, fmt: str, rng: random.Random, cur_max: int, min_d: int, bs: int) -> list[dict]:
    out = []
    for _ in range(bs):
        d = cur_max if rng.random() < 0.5 else rng.randint(min_d, cur_max)
        lat = tasks.SAMPLE[task](rng, d)
        out.append(tasks._item(task, lat, fmt, d, 0, 0))
    return out


@torch.no_grad()
def eval_selection(model, tok, items: list[dict], eval_pass: int) -> float:
    model.eval()
    set_num_passes(model, eval_pass)
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    correct = 0
    bs = 16
    for i in range(0, len(items), bs):
        chunk = items[i : i + bs]
        enc = [tok(chat(tok, tasks.user_text(it), think=False), add_special_tokens=False)["input_ids"] for it in chunk]
        m = max(len(x) for x in enc)
        inp = torch.tensor([[pad] * (m - len(x)) + x for x in enc], device=dev)
        att = torch.tensor([[0] * (m - len(x)) + [1] * len(x) for x in enc], device=dev)
        g = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=4, do_sample=False, pad_token_id=pad)
        seqs = g[:, m:]
        for b, it in enumerate(chunk):
            txt = tok.decode(seqs[b].tolist(), skip_special_tokens=False)
            for stop in ("<|end_message|>", "<|content_model_end_sampling|>"):
                if stop in txt:
                    txt = txt.split(stop, 1)[0]
            pred = txt.strip().splitlines()[0].strip().lower() if txt.strip() else ""
            pred = pred.strip(".,;:!*`()[] ")
            correct += int(pred == it["answer"].lower())
    model.train()
    return correct / len(items)


def save_adapter(model, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    extra = {
        n: p.detach().cpu()
        for n, p in model.named_parameters()
        if any(sub in n for sub in FULL_PARAM_SUBSTRINGS) and p.requires_grad
    }
    torch.save(extra, out_dir / "loop_params.pt")
    (out_dir / "train_log.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="varloop")
    ap.add_argument("--task", required=True, choices=tasks.TASKS)
    ap.add_argument("--fmt", default="sym", choices=tasks.ALL_FORMATS)
    ap.add_argument("--passes", nargs="+", type=int, default=[3])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--sel-n", type=int, default=100)
    ap.add_argument("--stop-acc", type=float, default=0.98)
    ap.add_argument("--stop-patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    torch.manual_seed(a.seed)
    rng = random.Random(12345 + 1000 * a.seed)
    model, tok, _ = load(a.model, num_passes=max(a.passes), attn_implementation=a.attn, train_mode=True)
    gamma_hooks = set_message_gamma(model, a.gamma)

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
    print(f"trainable params: {sum(p.numel() for p in trainable):,}", flush=True)
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)

    stages = curriculum_depths(a.max_depth, a.task)
    stage_idx = 0
    stage_steps = 0
    min_d = stages[0]
    sel_items = tasks.make(a.task, a.max_depth, a.fmt, a.sel_n, seed=99)
    eval_pass = max(a.passes)
    pad = tok.pad_token_id
    dev = next(model.parameters()).device

    # Adaptive curriculum: advance stage as soon as rolling 25-step train acc >= 0.92 (or after
    # a per-stage budget of 250 steps), ensuring every arm reaches `max_depth` with plenty of steps
    # left to converge cleanly.
    t0 = time.time()
    log = []
    hist = []
    best_sel = -1.0
    consec_solved = 0
    accum = max(1, a.bs // a.micro_bs)
    out_dir = Path(a.out)

    model.train()
    try:
        for step in range(1, a.max_steps + 1):
            frac = (step - 1) / max(1, a.max_steps)
            lr = a.lr * min(1.0, step / 40.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr

            # Sample pass count for this step (fixed or varloop)
            p_cur = rng.choice(a.passes)
            set_num_passes(model, p_cur)

            cur_max = stages[stage_idx]
            batch = sample_batch(a.task, a.fmt, rng, cur_max, min_d, a.bs)

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_ok = 0.0
            for m_i in range(0, a.bs, a.micro_bs):
                sub = batch[m_i : m_i + a.micro_bs]
                seqs, labs = [], []
                for it in sub:
                    p_ids = tok(chat(tok, tasks.user_text(it), think=False), add_special_tokens=False)["input_ids"]
                    t_ids = tok(" " + it["answer"], add_special_tokens=False)["input_ids"]
                    seqs.append(p_ids + t_ids)
                    labs.append([-100] * len(p_ids) + t_ids)
                mlen = max(map(len, seqs))
                ids = torch.tensor([s + [pad] * (mlen - len(s)) for s in seqs], device=dev)
                att = torch.tensor([[1] * len(s) + [0] * (mlen - len(s)) for s in seqs], device=dev)
                lab = torch.tensor([l + [-100] * (mlen - len(l)) for l in labs], device=dev)

                out = model(input_ids=ids, attention_mask=att, use_cache=False)
                logits = out.logits[:, :-1].float()
                tgt = lab[:, 1:]
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100
                )
                (loss / accum).backward()
                step_loss += float(loss.item()) / accum
                with torch.no_grad():
                    pred = logits.argmax(-1)
                    ok = ((pred == tgt) | (tgt == -100)).all(1).float().mean().item()
                    step_ok += ok * (len(sub) / a.bs)

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            hist.append((step_loss, step_ok))
            stage_steps += 1

            if step % 25 == 0:
                ml = sum(h[0] for h in hist) / len(hist)
                ma = sum(h[1] for h in hist) / len(hist)
                hist = []
                row = dict(
                    step=step,
                    minutes=round((time.time() - t0) / 60, 2),
                    cur_max=cur_max,
                    passes=p_cur,
                    loss=round(ml, 4),
                    train_acc=round(ma, 3),
                    lr=round(lr, 8),
                )
                log.append(row)
                print(row, flush=True)

                # Advance curriculum adaptively
                if stage_idx < len(stages) - 1 and (ma >= 0.92 or stage_steps >= 450):
                    stage_idx += 1
                    stage_steps = 0
                    print(f"-> curriculum advance to max_depth={stages[stage_idx]} at step {step}", flush=True)

            if stage_idx == len(stages) - 1 and step % a.eval_every == 0:
                sel_acc = eval_selection(model, tok, sel_items, eval_pass)
                log[-1]["sel_acc"] = round(sel_acc, 3)
                print(f"[sel @ step {step}, P={eval_pass}, d={a.max_depth}] acc={sel_acc:.3f}", flush=True)
                if sel_acc > best_sel:
                    best_sel = sel_acc
                    save_adapter(model, out_dir, dict(vars(a), steps=step, best_sel=best_sel, log=log))
                    print(f"  saved best ({best_sel:.3f})", flush=True)
                if sel_acc >= a.stop_acc:
                    consec_solved += 1
                    if consec_solved >= a.stop_patience:
                        print(f"Early stop: sel_acc >= {a.stop_acc} for {consec_solved} evals", flush=True)
                        break
                else:
                    consec_solved = 0

        save_adapter(model, Path(str(out_dir) + "_final"), dict(vars(a), steps=step, best_sel=best_sel, log=log))
        if best_sel < 0:
            save_adapter(model, out_dir, dict(vars(a), steps=step, best_sel=best_sel, log=log))
        print(f"DONE {out_dir}: steps={step}, best_sel={best_sel:.3f}, min={(time.time()-t0)/60:.1f}", flush=True)
    finally:
        for h in gamma_hooks:
            h.remove()


if __name__ == "__main__":
    main()
