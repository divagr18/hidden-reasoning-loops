"""Phase 3 causal mechanism & localization primitives for Inkling-2 looped transformers.

Fixes issue #1 (true causal localization over pass x layer x message-channel) and issue #2
(2x2 causal intervention matrix separating vertical messages, pass-p KV-cache backup copies,
and prefill-time vs post-prompt attention knockout).

IMPORTANT (verified from modeling_inkling2_loop.py):
  - `eager_attention_forward` uses an ADDITIVE float mask (`0.0` allow, `-1e9` / `finfo.min` mask).
  - `self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)` returns
    shape `(B, T, 4, D)` where dim -2 is `[q_msg, k_msg, v_msg, mlp_msg]`.
  - Pass `p = 0` uses `cache.layers[0..23]`. Pass `p >= 1` uses
    `cache.layers[24 + (p - 1) * 12 + (L - 6)]` for `L in [6..17]`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from hcot_loop import tasks
from hcot_loop.models import chat, get_lm, set_num_passes


@dataclass
class Spans:
    ids: list[int]
    user0: int
    body0: int
    body1: int
    q0: int
    item: dict

    @property
    def T(self) -> int:
        return len(self.ids)


def _copy_cache_layer(src, dst) -> None:
    """Copy KV and ShortConvolution states from `src` DynamicLayer into `dst`."""
    if hasattr(src, "keys") and src.keys is not None:
        dst.keys = src.keys.clone()
    if hasattr(src, "values") and src.values is not None:
        dst.values = src.values.clone()
    if hasattr(src, "conv_states") and src.conv_states is not None:
        if isinstance(src.conv_states, dict):
            dst.conv_states = {
                k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in src.conv_states.items()
            }
        elif isinstance(src.conv_states, list):
            dst.conv_states = [c.clone() if c is not None else None for c in src.conv_states]
        elif isinstance(src.conv_states, tuple):
            dst.conv_states = tuple(c.clone() if c is not None else None for c in src.conv_states)
        elif torch.is_tensor(src.conv_states):
            dst.conv_states = src.conv_states.clone()


def downgrade_kv_to_pass0(cache, num_passes: int, loop_start: int = 6, loop_end: int = 18, n_phys: int = 24) -> None:
    """Overwrite pass p >= 1 prefill KV + conv states with pass 0's states.

    After this, tokens `t >= q0` running in passes `p >= 1` can still attend to the raw prompt
    tokens `t < q0` (via pass-0 keys/values), but CANNOT shortcut through loop-refined prompt
    KV representations written during prefill of passes `1..p`.
    """
    n_loop = loop_end - loop_start
    for p in range(1, num_passes):
        for offset_l in range(n_loop):
            L = loop_start + offset_l
            dst_idx = n_phys + (p - 1) * n_loop + offset_l
            _copy_cache_layer(cache.layers[L], cache.layers[dst_idx])


class LoopExp:
    def __init__(self, model, tok, num_passes: int = 3):
        self.model = model
        self.tok = tok
        self.lm = get_lm(model)
        self.head = model.lm_head
        self.softcap = getattr(model, "logit_softcap", lambda x: x)
        self.cfg = self.lm.config
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.loop_start = self.cfg.loop_layer_index_start
        self.loop_end = self.cfg.loop_layer_index_end
        self.n_loop = self.loop_end - self.loop_start
        self.n_phys = self.cfg.num_hidden_layers
        self.full_layers = [i for i, t in enumerate(self.cfg.layer_types) if t == "full_attention"]
        self.sliding_layers = [i for i, t in enumerate(self.cfg.layer_types) if t != "full_attention"]
        self.sliding_window = getattr(self.cfg, "sliding_window", 1024)
        self._cands = {}
        set_num_passes(model, num_passes)

        # Dynamic hook state
        self._msg_call_idx = 0
        self._record_msgs = False
        self._recorded_msgs: dict[tuple[int, int], torch.Tensor] = {}
        self._patch_msgs: dict[tuple[int, int], tuple[torch.Tensor, slice, int | None]] = {}

        self._record_pass_h = False
        self._pass_h_list: list[torch.Tensor] = []
        self._patch_pass_h: dict[int, tuple[torch.Tensor, slice]] = {}

        self._ko_full_mask: torch.Tensor | None = None
        self._ko_slide_mask: torch.Tensor | None = None
        self._ko_layers: set[int] | None = None
        self._ko_passes: set[int] | None = None
        self._layer_call_count: dict[int, int] = {}

        self._hooks = []
        self._hooks.append(self.lm.message_input.register_forward_hook(self._msg_hook))
        # Hook the last looped layer (L17) to capture/patch end-of-pass hidden states across passes 0..P-1
        self._hooks.append(self.lm.layers[self.loop_end - 1].register_forward_hook(self._end_of_loop_hook))
        # Hook every attention module for targeted layer/pass mask overrides
        for L in range(self.n_phys):
            self._hooks.append(
                self.lm.layers[L].self_attn.register_forward_pre_hook(
                    lambda m, args, kw, L=L: self._attn_pre_hook(L, args, kw), with_kwargs=True
                )
            )

    def close(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def set_passes(self, P: int):
        set_num_passes(self.model, P)

    @property
    def num_passes(self) -> int:
        return int(self.cfg.loop_num_passes)

    # --- spans & candidates --------------------------------------------------------------------

    def spans(self, it: dict) -> Spans:
        user = tasks.user_text(it)
        text = chat(self.tok, user, think=False)
        u = text.index(user)
        b0 = u + len(it["prefix"])
        b1 = b0 + len(it["body"])
        q_char = b1 + len(it["fill"]) + len(it["sep"])
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        off = enc["offset_mapping"]
        user0 = next(i for i, (_a, b) in enumerate(off) if b > u)
        body0 = next(i for i, (_a, b) in enumerate(off) if b > b0)
        body1 = next(i for i, (a, _b) in enumerate(off) if a >= b1)
        q0 = next(i for i, (a, _b) in enumerate(off) if a >= q_char)
        return Spans(enc["input_ids"], user0, body0, body1, q0, it)

    def cand_ids(self, cands: list[str]) -> list[list[int]]:
        key = tuple(cands)
        if key not in self._cands:
            from hcot_loop.behave import cand_tokens

            self._cands[key] = [sorted(s) for s in cand_tokens(self.tok, cands)]
        return self._cands[key]

    def answer(self, h_last: torch.Tensor, cands: list[str]):
        logit = self.softcap(self.head(h_last)).float()
        sets = self.cand_ids(cands)
        sc = torch.stack([logit[s].max() for s in sets])
        return int(logit.argmax()), int(sc.argmax()), sc

    # --- hooks ---------------------------------------------------------------------------------

    def _reset_hook_counters(self):
        self._msg_call_idx = 0
        self._recorded_msgs = {}
        self._pass_h_list = []
        self._layer_call_count = {}

    def _msg_hook(self, _mod, args, out):
        # `message_input` is invoked for loop_idx = 1..P-1, loop_layer_idx = 0..n_loop-1
        p = 1 + (self._msg_call_idx // self.n_loop)
        L = self.loop_start + int(args[2])
        self._msg_call_idx += 1
        if self._record_msgs:
            self._recorded_msgs[(p, L)] = out.detach().clone()
        spec = self._patch_msgs.get((p, L))
        if spec is not None:
            src, dst_slice, chan = spec
            out = out.clone()
            src_dev = src.to(device=out.device, dtype=out.dtype)
            if chan is None:
                out[:, dst_slice, :, :] = src_dev
            else:
                out[:, dst_slice, chan, :] = src_dev[:, :, chan, :] if src_dev.ndim == 4 else src_dev
        return out

    def _end_of_loop_hook(self, _mod, _args, out):
        p = len(self._pass_h_list)
        if self._record_pass_h:
            self._pass_h_list.append(out.detach().clone())
        else:
            self._pass_h_list.append(None)
        spec = self._patch_pass_h.get(p)
        if spec is not None:
            src, tok_slice = spec
            out = out.clone()
            out[:, tok_slice, :] = src.to(device=out.device, dtype=out.dtype)[:, tok_slice, :]
        return out

    def _attn_pre_hook(self, L: int, args, kwargs):
        p = self._layer_call_count.get(L, 0)
        self._layer_call_count[L] = p + 1
        if self._ko_full_mask is None and self._ko_slide_mask is None:
            return args, kwargs
        if self._ko_layers is not None and L not in self._ko_layers:
            return args, kwargs
        if self._ko_passes is not None and p not in self._ko_passes:
            return args, kwargs
        mask = self._ko_full_mask if L in self.full_layers else self._ko_slide_mask
        if mask is not None:
            if "attention_mask" in kwargs:
                kwargs["attention_mask"] = mask
            elif len(args) >= 4:
                args = list(args)
                args[3] = mask
                args = tuple(args)
        return args, kwargs

    # --- additive float attention masks --------------------------------------------------------

    def _additive_mask(
        self,
        T: int,
        past: int,
        sliding: bool,
        ko_rects: list[tuple[int, int, int, int]] | None = None,
    ) -> torch.Tensor:
        """Build [1, 1, T, past + T] additive float mask (0.0 allow, -1e9 block).

        Each rect in `ko_rects` is (row_start, row_end, col_start, col_end) in absolute token
        coordinates; self-diagonal (q == k) is always preserved to avoid NaN softmax rows.
        """
        q = torch.arange(past, past + T, device=self.dev)[:, None]
        k = torch.arange(past + T, device=self.dev)[None, :]
        allow = k <= q
        if sliding:
            allow &= (q - k) < self.sliding_window
        if ko_rects:
            for r0, r1, c0, c1 in ko_rects:
                block = (q >= r0) & (q < r1) & (k >= c0) & (k < c1) & (q != k)
                allow &= ~block
        min_val = torch.finfo(self.dtype).min
        m = torch.where(allow, torch.zeros((), device=self.dev, dtype=self.dtype), torch.full((), min_val, device=self.dev, dtype=self.dtype))
        return m[None, None]

    # --- forward & high-level causal operations ------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        ids,
        cache=None,
        ko_rects: list[tuple[int, int, int, int]] | None = None,
        ko_layers: set[int] | None = None,
        ko_passes: set[int] | None = None,
        record_msgs: bool = False,
        patch_msgs: dict | None = None,
        record_pass_h: bool = False,
        patch_pass_h: dict | None = None,
        use_cache: bool = True,
    ):
        x = torch.as_tensor(ids, device=self.dev)[None] if not torch.is_tensor(ids) else ids
        past = cache.get_seq_length() if cache is not None else 0
        T = x.shape[1]

        base_full = self._additive_mask(T, past, sliding=False, ko_rects=None)
        base_slide = self._additive_mask(T, past, sliding=True, ko_rects=None)
        mask_dict = {"full_attention": base_full, "sliding_attention": base_slide, "linear_attention": None}

        self._reset_hook_counters()
        self._record_msgs = record_msgs
        self._patch_msgs = patch_msgs or {}
        self._record_pass_h = record_pass_h
        self._patch_pass_h = patch_pass_h or {}
        self._ko_layers = ko_layers
        self._ko_passes = ko_passes
        if ko_rects:
            self._ko_full_mask = self._additive_mask(T, past, sliding=False, ko_rects=ko_rects)
            self._ko_slide_mask = self._additive_mask(T, past, sliding=True, ko_rects=ko_rects)
        else:
            self._ko_full_mask = None
            self._ko_slide_mask = None

        try:
            out = self.lm(
                input_ids=x,
                attention_mask=mask_dict,
                cache=cache,
                use_cache=use_cache,
            )
            rec_msgs = dict(self._recorded_msgs) if record_msgs else {}
            rec_h = list(self._pass_h_list) if record_pass_h else []
        finally:
            self._record_msgs = False
            self._patch_msgs = {}
            self._record_pass_h = False
            self._patch_pass_h = {}
            self._ko_full_mask = None
            self._ko_slide_mask = None
            self._ko_layers = None
            self._ko_passes = None
        return out, rec_msgs, rec_h

    @torch.no_grad()
    def eval_logits(
        self,
        sp: Spans,
        ko_rects: list[tuple[int, int, int, int]] | None = None,
        ko_layers: set[int] | None = None,
        ko_passes: set[int] | None = None,
        patch_msgs: dict | None = None,
        patch_pass_h: dict | None = None,
    ):
        out, _, _ = self.forward(
            sp.ids,
            ko_rects=ko_rects,
            ko_layers=ko_layers,
            ko_passes=ko_passes,
            patch_msgs=patch_msgs,
            patch_pass_h=patch_pass_h,
            use_cache=False,
        )
        return self.answer(out.last_hidden_state[0, -1], sp.item["cands"])

    @torch.no_grad()
    def capture_messages(self, sp: Spans) -> tuple[dict[tuple[int, int], torch.Tensor], list[torch.Tensor]]:
        _, msgs, pass_h = self.forward(sp.ids, record_msgs=True, record_pass_h=True, use_cache=False)
        return msgs, pass_h

    @torch.no_grad()
    def run_with_kv_downgrade(
        self,
        spA: Spans,
        msgsB_post: dict[tuple[int, int], torch.Tensor] | None = None,
        chan: int | None = None,
        ko_rects_post: list[tuple[int, int, int, int]] | None = None,
    ):
        """Prefill A[:q0], downgrade pass p >= 1 prefill KV cache to pass 0, then run A[q0:]
        with optional `msgsB_post` (sliced to `[q0:]` from twin B) injected into pass p >= 1."""
        from transformers import DynamicCache

        cache = DynamicCache(config=self.cfg)
        out_pre, _, _ = self.forward(spA.ids[: spA.q0], cache=cache, use_cache=True)
        cache = out_pre.past_key_values if getattr(out_pre, "past_key_values", None) is not None else cache
        downgrade_kv_to_pass0(cache, self.num_passes, self.loop_start, self.loop_end, self.n_phys)

        patch = None
        if msgsB_post is not None:
            patch = {k: (v[:, spA.q0 :, :, :], slice(None), chan) for k, v in msgsB_post.items()}

        out_post, _, _ = self.forward(
            spA.ids[spA.q0 :],
            cache=cache,
            ko_rects=ko_rects_post,
            patch_msgs=patch,
            use_cache=True,
        )
        del cache
        return self.answer(out_post.last_hidden_state[0, -1], spA.item["cands"])
