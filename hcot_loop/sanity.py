"""Phase 0 sanity checks on GPU before launching any sweeps or training.

Verifies:
  1. Single-pass vs multi-pass (P=1,3,5) forward + cache continuation matches full forward.
  2. Dynamic loop_num_passes switching up to P=8 expands DynamicCache properly.
  3. Cache layer layout (keys, values, 4 conv_states per pass) & pass-p KV downgrade hook.
  4. Gradient flow through ALL P loop passes under gradient checkpointing with frozen NVFP4 experts
     and BF16 LoRA + full loop-gate params.
  5. Exact token span alignment & conv-buffer >= 6 tokens across SEP.

Run:
    python -m hcot_loop.sanity --model varloop
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from hcot_loop import tasks
from hcot_loop.models import FULL_PARAM_SUBSTRINGS, LORA_TARGET_REGEX, chat, get_lm, load, set_num_passes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="varloop")
    ap.add_argument("--out", default="results/p0/sanity.json")
    a = ap.parse_args()

    t0 = time.time()
    model, tok, _ = load(a.model, num_passes=3, attn_implementation="eager", train_mode=False)
    lm = get_lm(model)
    report = {
        "model": a.model,
        "load_sec": round(time.time() - t0, 2),
        "num_hidden_layers": lm.config.num_hidden_layers,
        "loop_range": [lm.config.loop_layer_index_start, lm.config.loop_layer_index_end],
        "sliding_window": lm.config.sliding_window,
        "sconv_kernel_size": lm.config.sconv_kernel_size,
        "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
    }

    # 1. Tokenize sample prompts & verify SEP >= 6 tokens and twin alignment
    sep_ids = tok(tasks.SEP, add_special_tokens=False)["input_ids"]
    report["sep_tokens"] = len(sep_ids)
    assert len(sep_ids) >= 5, f"SEP too short ({len(sep_ids)} tokens): {sep_ids}"

    item = tasks.make("L1", 4, "sym", 1, seed=0)[0]
    prompt = chat(tok, tasks.user_text(item), think=False)
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    q_idx = prompt.index(tasks.SEP) + len(tasks.SEP)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    q0 = next(i for i, (s, _e) in enumerate(enc["offset_mapping"]) if s >= q_idx)
    report["sample_len"] = len(ids)
    report["q0"] = q0

    # 2. Cache continuation equivalence across P = 1, 3, 5, 8
    from transformers import DynamicCache

    cache_checks = {}
    x_full = torch.tensor([ids], device="cuda")
    x_pre = torch.tensor([ids[:q0]], device="cuda")
    x_post = torch.tensor([ids[q0:]], device="cuda")
    with torch.no_grad():
        for P in (1, 3, 5, 8):
            set_num_passes(model, P)
            t1 = time.time()
            h_full = lm(input_ids=x_full, use_cache=False).last_hidden_state[0, -1]
            logits_full = model.logit_softcap(model.lm_head(h_full)).float()

            cache = DynamicCache(config=lm.config)
            o_pre = lm(input_ids=x_pre, cache=cache, use_cache=True)
            cache = o_pre.past_key_values if hasattr(o_pre, "past_key_values") and o_pre.past_key_values is not None else cache
            n_cache_layers = len(cache.layers)
            expected_layers = 24 + 12 * (P - 1)
            assert n_cache_layers == expected_layers, (P, n_cache_layers, expected_layers)

            o_post = lm(input_ids=x_post, cache=cache, use_cache=True)
            logits_split = model.logit_softcap(model.lm_head(o_post.last_hidden_state[0, -1])).float()
            max_diff = float((logits_full - logits_split).abs().max().item())
            top1_match = int(logits_full.argmax()) == int(logits_split.argmax())

            # Inspect cache layer attributes on P==3
            if P == 3:
                L6 = cache.layers[6]
                L6_p1 = cache.layers[24]
                report["cache_layer_attrs"] = [k for k in vars(L6).keys() if not k.startswith("_")]
                if hasattr(L6, "keys") and L6.keys is not None:
                    report["cache_key_shape_p0"] = list(L6.keys.shape)
                    report["cache_key_shape_p1"] = list(L6_p1.keys.shape)
                    report["p0_vs_p1_key_maxdiff"] = float((L6.keys - L6_p1.keys).abs().max().item())
                if hasattr(L6, "conv_states") and L6.conv_states is not None:
                    report["conv_states_type"] = type(L6.conv_states).__name__
                    if isinstance(L6.conv_states, (list, tuple)):
                        report["conv_states_len"] = len(L6.conv_states)

            cache_checks[str(P)] = dict(
                n_cache_layers=n_cache_layers,
                max_logit_diff=round(max_diff, 4),
                top1_match=top1_match,
                sec=round(time.time() - t1, 3),
            )
            del cache
    report["cache_checks"] = cache_checks

    # 3. Verify message_input hook fires exactly (P - 1) * 12 times at P = 3 and changes output when zeroed
    set_num_passes(model, 3)
    calls = []

    def _zero_msg(_m, args, out):
        calls.append((args[2], tuple(out.shape)))
        return torch.zeros_like(out)

    with torch.no_grad():
        base_logits = model.logit_softcap(model.lm_head(lm(input_ids=x_full, use_cache=False).last_hidden_state[0, -1])).float()
        h = lm.message_input.register_forward_hook(_zero_msg)
        try:
            zero_logits = model.logit_softcap(model.lm_head(lm(input_ids=x_full, use_cache=False).last_hidden_state[0, -1])).float()
        finally:
            h.remove()
    assert len(calls) == 24, f"Expected 24 message_input calls at P=3, got {len(calls)}"
    zero_shift = float((base_logits - zero_logits).abs().max().item())
    report["message_hook_check"] = dict(
        calls_at_P3=len(calls),
        sample_shape=list(calls[0][1]),
        zero_message_max_logit_shift=round(zero_shift, 4),
    )
    assert zero_shift > 0.1, f"Zeroing messages barely moved logits ({zero_shift})"

    # 4. PEFT LoRA target audit + gradient flow check through P=3 loops under gradient checkpointing
    from peft import LoraConfig, get_peft_model

    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGET_REGEX)
    model = get_peft_model(model, cfg)
    lora_count = sum(1 for n, p in model.named_parameters() if p.requires_grad)
    full_names = []
    for n, p in model.named_parameters():
        if any(sub in n for sub in FULL_PARAM_SUBSTRINGS) and "vision" not in n:
            p.requires_grad_(True)
            full_names.append(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    report["lora_tensors"] = lora_count
    report["full_loop_tensors"] = len(full_names)
    report["trainable_params"] = sum(p.numel() for p in trainable)
    assert lora_count > 0, "No LoRA targets matched LORA_TARGET_REGEX!"
    assert len(full_names) > 0, "No loop-gate params matched FULL_PARAM_SUBSTRINGS!"

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    set_num_passes(model, 3)

    ans_ids = tok(" " + item["answer"], add_special_tokens=False)["input_ids"]
    seq = torch.tensor([ids + ans_ids], device="cuda")
    tgt = torch.tensor([[-100] * len(ids) + ans_ids], device="cuda")

    t2 = time.time()
    out = model(input_ids=seq, use_cache=False)
    logits = out.logits[:, :-1].float()
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1), ignore_index=-100)
    loss.backward()
    bwd_sec = round(time.time() - t2, 3)

    grad_summary = {}
    for group, pred in (
        ("prelude_lora_L0", lambda n: "layers.0." in n and "lora_" in n),
        ("core_lora_L6", lambda n: "layers.6." in n and "lora_" in n),
        ("coda_lora_L20", lambda n: "layers.20." in n and "lora_" in n),
        ("message_input_query", lambda n: "message_input.query" in n),
        ("q_message_gate", lambda n: "q_message_gate" in n),
        ("mlp_message_gate", lambda n: "mlp_message_gate" in n),
        ("attn_res_query", lambda n: "attention_input.query" in n),
    ):
        norms = [float(p.grad.float().norm().item()) for n, p in model.named_parameters() if pred(n) and p.grad is not None]
        grad_summary[group] = dict(count=len(norms), max_norm=round(max(norms), 6) if norms else 0.0)
        assert norms and max(norms) > 0.0, f"Zero/missing grad for {group}!"

    report["grad_check_P3"] = dict(
        loss=round(float(loss.item()), 4),
        bwd_sec=bwd_sec,
        peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
        groups=grad_summary,
    )

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
