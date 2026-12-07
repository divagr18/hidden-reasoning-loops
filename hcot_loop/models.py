"""Model loading, dynamic loop-pass switching, chat formatting, and adapter merging for Inkling-2."""

from __future__ import annotations

from pathlib import Path

import torch

MODELS = {
    "varloop": dict(id="thinkingmachines/TML-d24-varloop-research", varloop=True),
    "mini": dict(id="thinkingmachines/Inkling-2-Mini", varloop=False),
}

# Target modules for PEFT LoRA: in modeling_inkling2_loop.py, q_proj/k_proj/v_proj/o_proj are
# wrapper nn.Modules whose inner Linear layers are `.linear` (and `.gate_proj` in o_proj).
LORA_TARGET_REGEX = r".*\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(linear|gate_proj)$"

# Small BF16/FP32 loop-communication and AttnRes parameters trained in full (analogous to
# unfreezing b_proj/a_proj/A_log/dt_bias in OLMo-Hybrid). All 48 NVFP4/MXFP8 MoE expert tensors
# stay completely frozen.
FULL_PARAM_SUBSTRINGS = (
    "message_input.query",
    "q_message_gate.",
    "k_message_gate.",
    "v_message_gate.",
    "mlp_message_gate.",
    "attention_input.query",
    "mlp_input.query",
    "final_input.query",
)


def get_lm(model):
    """Unwrap PEFT / Inkling2LoopForConditionalGeneration -> Inkling2LoopTextModel."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model") and hasattr(m.model, "language_model"):
        return m.model.language_model
    if hasattr(m, "language_model"):
        return m.language_model
    return m


def set_num_passes(model, num_passes: int) -> None:
    """Dynamically set the number of loop passes through layers [6..17]."""
    lm = get_lm(model)
    lm.config.loop_num_passes = int(num_passes)
    if hasattr(model, "config") and hasattr(model.config, "text_config"):
        model.config.text_config.loop_num_passes = int(num_passes)


def set_message_gamma(model, gamma: float | None):
    """Install/remove a smooth scalar multiplier `gamma` on every Inkling2LoopMessageGate's
    message_gate contribution (`gamma = 0.0` smoothly disables cross-pass message injection
    without hard clamping or dead gradients). Returns list of hook handles."""
    if gamma is None or gamma == 1.0:
        return []
    lm = get_lm(model)
    handles = []
    for L in range(lm.config.loop_layer_index_start, lm.config.loop_layer_index_end):
        layer = lm.layers[L]
        for attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            mod = getattr(layer, attr, None)
            if mod is None:
                continue

            def _pre(_m, args, _g=float(gamma)):
                h, msg = args[0], args[1]
                return (h, msg * _g)

            handles.append(mod.register_forward_pre_hook(_pre))
    return handles


def load(
    name: str = "varloop",
    num_passes: int | None = None,
    device: str = "cuda",
    adapter: str | None = None,
    attn_implementation: str = "eager",
    train_mode: bool = False,
):
    """Load Inkling-2 model and processor/tokenizer on a single GPU.

    Note: `attn_implementation="eager"` is used for mechanism/hook work so arbitrary 4D bool/float
    attention masks (for prefill & post-prompt knockout) work identically across all layers.
    """
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    spec = MODELS[name]
    processor = AutoProcessor.from_pretrained(spec["id"])
    tok = getattr(processor, "tokenizer", processor)
    kw = dict(
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation=attn_implementation,
    )
    if num_passes is not None and spec["varloop"]:
        kw["text_config"] = {"loop_num_passes": int(num_passes)}

    model = AutoModelForMultimodalLM.from_pretrained(spec["id"], **kw)
    if num_passes is not None:
        set_num_passes(model, num_passes)

    # Comma-separated adapters are merged left to right (later ones were trained on top of earlier).
    for ad in [x for x in (adapter or "").split(",") if x]:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, ad).merge_and_unload()
        extra = Path(ad) / "loop_params.pt"
        if extra.exists():
            own = dict(model.named_parameters())
            loaded = torch.load(extra, map_location="cpu", weights_only=True)
            for k, t in loaded.items():
                key = k
                for prefix in ("base_model.model.", "base_model."):
                    if key.startswith(prefix):
                        key = key[len(prefix) :]
                if key in own:
                    own[key].data.copy_(t.to(device=own[key].device, dtype=own[key].dtype))
                else:
                    raise KeyError(f"Saved loop param {k} -> {key} not found in model")

    if not train_mode:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return model, tok, processor


ANSWER_PREFIX = "<|message_model|><|content_text|>Answer:"
COT_PREFIX = "<|message_model|>"
COT_SUFFIX = (
    "\nThink step by step inside your thoughts, then write your final answer in text as 'Answer: <answer>'."
)


def chat(tok, user: str, think: bool = False, reasoning_effort: str | float | None = None) -> str:
    """Render Inkling-2 prompt string.

    - think=False: reasoning_effort='none' (0.0) and prefill `<|message_model|><|content_text|>Answer:`
      so the model is structurally inside the final text block and cannot open `<|content_thinking|>`.
    - think=True: reasoning_effort='medium' (or custom float/level) and open `<|message_model|>`
      so the model emits `<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...`.
    """
    eff = reasoning_effort if reasoning_effort is not None else ("medium" if think else "none")
    content = user + (COT_SUFFIX if think else "")
    msgs = [{"role": "user", "content": content}]
    s = tok.apply_chat_template(msgs, tokenize=False, reasoning_effort=eff)
    return s + (COT_PREFIX if think else ANSWER_PREFIX)
