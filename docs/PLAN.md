> **Plan as written before the runs, kept unedited below.** Two claims in it are wrong: the width-4 circuits (L2) are not
> P-complete, and the "KV-cache backup" reading does not hold. See [RESULTS.md](RESULTS.md).

# Do Looped Transformers Hide Reasoning in Their Loop Passes?

Concrete experimental plan for **`thinkingmachines/TML-d24-varloop-research`** (with `thinkingmachines/Inkling-2-Mini` as a production cross-check), designed as the looped-model sequel to [`hidden-reasoning`](https://github.com/divagr18/hidden-reasoning) while systematically eliminating every major methodological bug and confound identified in the OLMo-Hybrid study.

---

## 0. Core Hypothesis & How This Differs From the GDN Study

In a GDN hybrid (OLMo-Hybrid), recurrence is **horizontal across tokens** (linear state transitions; serial depth scales with sequence length $N$, governed by $\beta$). In Inkling-2, recurrence is **vertical across loop passes $P$** (full nonlinear attention + MoE blocks; effective circuit depth is $12 + 12P$).

Therefore, the primary generalization axis is **serial nonlinear reasoning depth $D$** (how many dependent computation hops the model must execute with zero or constrained CoT), and the primary architectural knob is **`loop_num_passes` ($P$)**.

### Explicit Fixes Baked Into This Plan

| Issue from OLMo-Hybrid study | Concrete fix in this plan |
|---|---|
| **#1 Unverified head localization** (`beta_use.py` correlation without per-head patching; `L16 h2` decay math contradicted 128-step tracking) | **Mandatory 3-stage causal localization** on $\ge 3$ seeds: (1) per-pass linear probes for every intermediate hop $x_1 \dots x_D$, (2) causal patching across `(pass p, layer L, channel ∈ {q,k,v,mlp})`, (3) intermediate-hop steering + quantitative hop-per-pass budget check. Gate norms are never used alone to localize. |
| **#2 KV-cache backup trap, prefill attention leak, & omitted OOD drop** | **2×2 causal intervention matrix** run and reported at *both* $D_{\text{train}}$ and $D_{\text{extrap}}$: separates (a) answer-token vertical messages, (b) all-token pass boundaries, (c) pass-$p$ prefill KV-cache downgrade to pass 0, and (d) prefill-time (`q < q0`) vs. post-prompt (`q >= q0`) attention knockout. Depth-4 `ShortConvolution` guarded by a $\ge 6$-token buffer. Causal patching and readout probes are kept distinct. |
| **#3 Hard-clamp dead gradients (`cap_min`) & under-training** | Use **`TML-d24-varloop-research` natively across $P \in \{1, 2, 3, 4, 5\}$** (zero post-hoc weight damage, zero dead gradients) **plus** test-time loop extrapolation ($P_{\text{train}} \in \{1,2,3\} \to P_{\text{test}} \in \{4,5,6,8\}$) on identical weights. Train every arm to matched convergence on $D_{\text{train}}$ rather than a fixed pilot step cap. |
| **#4 WikiText-2 PPL as capability proxy** | Use `TML-d24-varloop-research`'s real multi-pass benchmark curves (`SWEBench`, `GPQA`, `ARC-AGI-2`, `GraphWalks BFS`) and run a small general-capability sanity slice on fine-tuned adapters instead of 20k-token WikiText-2 PPL. |
| **#5 `sym`-only lexical triggers & artificial 0-token-only SFT** | Test **both `sym` and `nl`** formats, **and** test 3 CoT-pressure regimes: (a) zero-shot (`reasoning_effort="none"`), (b) answer-only SFT, and (c) CoT-permitted RL / rejection-sampled SFT with a CoT token-length penalty (testing whether higher $P$ induces *CoT migration* into loops). |

---

## 1. Models & Exact Architecture Anatomy (Verified from `modeling_inkling2_loop.py`)

| Model | Purpose | Physical layers | Looped block | Precision |
|---|---|---|---|---|
| **`thinkingmachines/TML-d24-varloop-research`** | **Primary model** (natively midtrained on $P \in \{1..5\}$ at 1:2:6:2:1; post-trained at $P=3$) | 24 MoE (26.4B total; 3.4B active @ $P=1$, +1.0B/pass) | `L6–L17` ($P$ configurable via `config.text_config.loop_num_passes`) | Experts `L0–19` NVFP4, `L20–23` MXFP8; all 993 non-expert tensors BF16/FP32 |
| **`thinkingmachines/Inkling-2-Mini`** | Production cross-check (fixed $P=3$, `is_varloop: false`) | Same 24 MoE | `L6–L17` (fixed $P=3$) | Same mixed NVFP4/MXFP8/BF16 |

### Architecture Details Critical to Hooks & Training
* **Attention layout:** 20 sliding-window layers (`sliding_window_size = 1024`: `local_layer_ids = [0..4, 6..10, 12..16, 18..22]`) and 4 global full-attention layers (`5, 11, 17, 23`). Every attention layer has learned attention sinks (`sink_proj`), so masking out `[user0, q0)` does not break softmax normalization.
* **Loop execution (`Inkling2LoopTextModel.forward`, L1400–1471):**
  * Pass `0` runs `L6–L17` with `messages = None`, writing into `cache.layers[6..17]`.
  * Pass `p >= 1` **restarts from `pre_loop_hidden_states` and `pre_loop_block_states`** (output of `L5`).
  * At each `loop_layer_idx ∈ [0..11]`, `messages = self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)` outputs shape `(B, T, 4, D)`, injected via four `Inkling2LoopMessageGate` modules (`q_message_gate`, `k_message_gate`, `v_message_gate`, `mlp_message_gate`).
  * Pass `p >= 1` writes its own KV & conv states to `cache.layers[layer_idx + cache_offset]`, where:
    $$\text{cache\_offset}(p) = 24 + (p - 1) \cdot 12 - 6 = 18 + 12(p - 1)$$
    so looped layer `L ∈ [6..17]` at pass `p >= 1` lives at `cache.layers[24 + (p - 1) * 12 + (L - 6)]`.
* **Short convolutions (`sconv_kernel_size = 4`):** Four per layer (`k_proj.sconv`, `v_proj.sconv`, `post_attention_convolution`, `post_mlp_convolution`), cached per pass. Every prompt will include a fixed $\ge 6$-token delimiter (`"\n---\nQuestion:\n"`) between steps/edges and the question so conv taps cannot straddle `q0`.
* **Chat template (`chat_template.jinja`):** Natively supports `reasoning_effort` (`"none"` = `0.0` → `"Thinking effort level: 0"`, up to `"high"` = `0.9` / `"max"` = `0.99`). In answer-only mode, set `reasoning_effort="none"` and prefill `Answer:`.

---

## 2. Task Suite (Both `sym` and `nl`, Exact Verifiable Intermediate Traces)

Every task generator produces `prefix`, `body`, `sep` ($\ge 6$ tokens), `question`, `answer`, `cands`, **full intermediate state trace `[x_0, x_1, ..., x_D]`** (for Stage-1 per-pass probing), and **counterfactual twin pairs `(A, B)`** with identical `body` tokens and guaranteed different final answers.

| Task | Description | Complexity / Why it tests looping | Depths $D$ tested | Formats |
|---|---|---|---|---|
| **L1: Shuffled Pointer Chasing (`f^D(x)`)** *(primary)* | Random bijection/chain over 16–32 nodes presented in **shuffled edge order** (`k->p, a->m, ...`). Query: node after $D$ hops from `start`. | Non-commutative, order-destroyed; cannot be solved left-to-right or by counting. Depth scales as $\Theta(\log D)$ with path-doubling or $\Theta(D)$ serially — both sharply bounded by $P$. | $D \in \{2, 4, 6, 8, 12, 16, 24, 32\}$ (train $\le 8$, extrap $12..32$) | `sym` + `nl` |
| **L2: Shuffled Boolean Circuit / Variable DAG (CVP)** *(secondary)* | Depth-$D$ DAG of 2-input gates (`AND`/`XOR`/`NAND`) over shuffled assignments (`g3 = XOR(g1, g2)`). Query: root gate value. | **P-complete** (no path-doubling shortcut: strictly $\Omega(D)$ serial nonlinear steps). Cleanest test of whether loops learn true serial step-by-step evaluation. | $D \in \{2, 3, 4, 6, 8, 10, 12, 16\}$ (train $\le 6$, extrap $8..16$) | `sym` + `nl` |
| **L3: Parity (`T2` bridge)** | Same toggle task as `hidden-reasoning`, explicitly running **both `sym` and `nl`**. | Direct bridge to OLMo-Hybrid study; checks whether loops separate on multi-token `nl` parity where single-pass lexical counting fails. | $N \in \{8, 16, 32, 64, 128\}$ (train $\le 64$, extrap $128$) | `sym` + `nl` |

*Prompt length control:* Keep base prompts `< 1024` tokens (inside `sliding_window_size = 1024`) for main runs; add a dedicated `> 1024`-token filler check in Phase 4 to isolate global layers (`L5, L11, L17, L23`) from sliding layers.

---

## 3. Phased Execution Plan & Explicit Gates

### Phase 0: Engineering Bring-Up & Sanity Checks (CPU + ~1 GPU-h)
* **Hardware:** Single Blackwell GPU with $\ge 48\text{–}96\text{ GB}$ VRAM (`g7e.2xlarge` RTX PRO 6000 96 GB — native NVFP4 support, fits 20 GB weights + $P=5$ activations comfortably).
* **Mandatory pre-flight tests (`hcot_loop/sanity.py`) before any real run:**
  1. **Cache equivalence:** Verify prefill `[:q0]` + continuation `[q0:]` matches single-shot full forward within `bf16` tolerance at $P \in \{1, 3, 5\}$.
  2. **Dynamic `num_passes` switch:** Confirm mutating `lm.config.loop_num_passes` dynamically works for $P \in \{1, 2, 3, 4, 5, 6, 8\}$ (and correctly expands `cache.layers` to `24 + 12*(P - 1)`).
  3. **Gradient flow through loops under gradient checkpointing:** Run 2 backward steps at $P=3$ and $P=5$ with `gradient_checkpointing_enable(use_reentrant=False)` and assert non-zero gradients on `message_input.query`, all 4 `*_message_gate` projections, and prelude `L0–L5` weights (verify no accidental `.detach()` across passes).
  4. **Exact PEFT LoRA target verification:** Note that in `modeling_inkling2_loop.py`, `self_attn.q_proj` etc. are *wrapper modules*, not `nn.Linear`. Target specifically:
     * **LoRA (`r=16, alpha=32`, BF16):** `r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(linear|gate_proj)$"`
     * **Unfrozen in full (BF16/FP32):** `message_input.query`, `{q,k,v,mlp}_message_gate.{down_proj,forget_gate_proj,message_gate_proj}`, `attention_input.query`, `mlp_input.query`, `final_input.query`.
     * **Frozen:** All 48 NVFP4/MXFP8 MoE expert tensors (`mlp.experts.*`).
  5. **Positive control for the patching harness:** Build a tiny synthetic/planted pass-to-pass message test (or verify pass-0 vs pass-1 self-patch identity and zero-message logit shift) so every hook in the 2×2 matrix is verified live.

> **Gate 0:** All 5 sanity tests pass with zero warnings; 1-step throughput measured for $P \in \{1, 3, 5\}$.

---

### Phase 1: Base-Model Zero-Shot Scaling Sweep (~2–3 GPU-h)
Before any fine-tuning, measure whether `TML-d24-varloop-research` **already** performs hidden serial reasoning out of the box!
* Sweep `P ∈ {1, 2, 3, 4, 5, 6, 8}` with `reasoning_effort="none"` (answer-only, greedy + constrained logits, $n = 200$ per cell, leak check on every reply) across **L1 (`sym`/`nl`), L2 (`sym`/`nl`), and L3 (`sym`/`nl`)**.
* Run `Inkling-2-Mini` ($P=3$) on the same grid.
* Run a CoT-on ceiling (`reasoning_effort="medium"`, $n = 50$) to confirm all tasks are cleanly solvable with visible CoT.

> **Gate 1 (Branching decision):**
> * **Outcome A (strong zero-shot separation across $P$):** Immediately run Phase 3 (full causal mechanism & intermediate-hop probing) on the *unmodified base model* first — that's an even stronger safety result than SFT! Then still proceed to Phase 2 & Phase 5 to test extrapolation and CoT migration.
> * **Outcome B (weak/flat zero-shot separation):** Proceed directly to Phase 2 (fine-tuning under answer-only pressure).

---

### Phase 2: Controlled Fine-Tuning — Training Arms + Test-Time Loop Extrapolation (~10–14 GPU-h)

Two experiments on **L1 (Pointer Chasing, both `sym` and `nl`)** first, then **L2 (CVP)** (and **L3 `nl`** if budget permits):

#### Experiment 2A — Matched-Convergence Fixed-$P$ Arms (`P_train = 1` vs `3` vs `5`)
* **5 seeds per arm** (`seeds 0..4`), identical data curriculum (`D = 2 → 4 → 6 → 8` for L1; `D = 2 → 4 → 6` for L2).
* **Matched-convergence rule (fixing #3):** Rather than stopping all arms at a step count tuned to the fastest arm, give every arm a generous ceiling (e.g., 4,000 steps, batch 16, AdamW lr `5e-5`, warmup + cosine with early stopping once validation accuracy on a held-out selection set at $D_{\text{train}}$ hits $\ge 0.98$ for 3 consecutive evals, or plateaus for 600 steps).
* **Evaluation:** Held-out test set ($n=200$ per cell, separate item seed) at $D \in \{2, 4, 6, 8, 12, 16, 24, 32\}$.
* **Smooth `γ` control (2 seeds at $P=3$):** Scale `message_gate` output by $\gamma = 0$ (no hard clamp) to verify that gains come from cross-pass message passing rather than parameter/cache artifacts.

#### Experiment 2B — Test-Time Loop Extrapolation (The Smoking-Gun Generalization Test)
* Train **5 seeds** of a single **varloop-trained adapter** where each batch samples $P_{\text{train}} \in \{1, 2, 3\}$ (matching the model's native 1:2:6 training distribution, or uniform $\{1,2,3\}$) on $D \le D_{\text{train}}$ (`D ≤ 8` for L1, `D ≤ 6` for L2).
* Evaluate each trained checkpoint at **$P_{\text{test}} \in \{1, 2, 3, 4, 5, 6, 8\}$** across **$D \in \{4, 8, 12, 16, 24, 32\}$** with zero extra training.
* **Pre-registered success criterion:** Compare both (a) continuous OOD accuracy (`D = 12, 16`) across $P$ using paired Wilcoxon / Mann-Whitney U tests across seeds, and (b) binary generalization conditioned on fitting $D_{\text{train}}$ ($\ge 0.85$ at $D_{\text{train}}$, $\ge 0.75$ at $D_{\text{extrap}}$). Report *both* unconditional and conditional statistics (never only a composite Fisher p-value).

> **Gate 2:** Confirm a statistically clear accuracy separation between $P=1$ and $P \ge 3$ (either on $D_{\max}$ capacity in 2A, or test-time $P_{\text{test}}$ extrapolation to $D > D_{\text{train}}$ in 2B) on at least one of L1 or L2.

---

### Phase 3: Deep Causal Mechanism & Localization — Fixing #1 and #2 (~4–6 GPU-h)

Run on **3 seeds** of the best generalizing models (both base model if Gate 1A triggered, and fine-tuned varloop/fixed-$P$ models), evaluated at **both $D_{\text{train}}$ and $D_{\text{extrap}}$** ($n = 100\text{–}200$ counterfactual pairs per cell):

#### 3.1 The 2×2 Causal Intervention Matrix (Fixing #2)
All four conditions are run side by side and reported in full at both $D_{\text{train}}$ and $D_{\text{extrap}}$:

1. **`swap_msg_ans`:** Hook `lm.message_input` to replace `messages[:, q0:, :, :]` from twin `B → A` for passes $p \ge 1$, leaving `A`'s pass-$p$ KV cache for `t < q0` untouched. *(Tests whether answer-token vertical messaging dominates pass-$p$ prefill KV cache.)*
2. **`swap_msg_all`:** Hook `lm.message_input` to replace `messages[:, :, :, :]` (all tokens) from `B → A` entering pass $p$. *(Cleanly severs the entire pass $p-1 \to p$ boundary with zero stale KV-cache leak.)*
3. **`swap_msg_ans + kv_downgrade` (the Inkling equivalent of `swap + KO`):** After prefilling `A[:q0]`, overwrite pass-$p$ KV slices `cache.layers[24 + (p-1)*12 + (L-6)]` with **pass-0's KV slice `cache.layers[L]`** for all $L \in [6..17]$ and $p \ge 1$, then run `A[q0:]` with `B`'s `messages[:, q0:]`. *(Allows pass $p$ to still read the raw prompt via pass-0 KV, while blocking loop-refined prefill shortcuts!)*
4. **Attention KO suite (both post-prompt and prefill-time):**
   * `ko_body` (`q >= q0` blocked from edges/steps; start node still visible) vs `ko_all` (`q >= q0` blocked from start node + edges) → catches start-node/prefix fallback like OLMo-Hybrid's `0.96 → 0.72` drop!
   * `ko_prefill_global` (block global attention layers `L5, L11, L17, L23` *during* prefill `q < q0` on `body` tokens, leaving local/message paths intact) → directly tests whether prefill global attention assists inside the step sequence.

#### 3.2 Three-Stage Causal Localization & Hop-by-Hop Probing (Fixing #1)
1. **Per-pass intermediate-hop linear probes:** Extract `previous_hidden_states` and `messages` after every pass $p = 0, \dots, P-1$ (on both the last prompt token `q0 - 1` and the answer position `T - 1`). Train ridge probes (strictly deduplicated test splits, validation-selected regularization) for **every intermediate hop $x_1, x_2, \dots, x_D$**. Plot the **(Pass $p$ × Hop $k$)** decodability heatmap.
2. **Causal `(pass p, layer L, channel c)` patching scan:** Using whichever intervention from 3.1 (`swap_msg_all` or `swap_msg_ans + kv_downgrade`) achieves $\approx 1.00$ clean flip rate, sweep:
   * Every single pass $p \in \{1..P-1\}$ individually;
   * Every single `(p, L)` for $L \in [6..17]$ (e.g., 24–48 pairs);
   * Every single message channel `c ∈ {q_msg, k_msg, v_msg, mlp_msg}` at the top causally active `(p, L)` pairs (plus per-head attention patching inside the top layers).
3. **Quantitative sanity check & causal intermediate-hop steering:**
   * Verify that the causally necessary `(p, L)` components explain the full hop budget (`hops_per_pass × P ≥ D_solved`) and quantitatively match where accuracy decays at $D > D_{\max}(P)$.
   * On twin pairs differing in intermediate hop $x_k$ (at the pass $p$ where Stage 1 says $x_k$ lives), patch only the probed subspace/pass state from `B → A` and confirm pass $p+1$ outputs $f(x_k^B)$.

---

### Phase 4: Realism Checks — CoT Migration & Capability Cost (Fixing #4 and #5, ~6–8 GPU-h)

1. **CoT-migration experiment (realistic pressure, not 0-token-only SFT):**
   * Enable thinking (`reasoning_effort="low"`/`"medium"`) on L1 (depth $D \in \{6, 8, 12\}$).
   * Train `P = 1` vs `P = 3` vs `P = 5` with **length-penalized RL (GRPO/RLOO via SkyRL/Miles)** or **length-penalized rejection-sampling SFT** (`reward = correct - λ_tok * n_cot_tokens`, sweeping 2–3 values of `λ_tok`).
   * **Key metric:** Plot **Accuracy vs. Mean Visible CoT Tokens** for $P = 1, 3, 5$, and re-run Phase 3's intermediate-hop probes to verify whether hops that *disappear* from the visible `<|thought|>` transcript *reappear* in the loop passes!
2. **Long-context sliding-window split ($> 1024$ tokens):** Insert neutral filler between the edges and question to exceed `sliding_window_size = 1024` (e.g., 1,500 tokens) and check whether latent tracking survives through global layers (`L11, L17`) or breaks when sliding layers (`L6–10, L12–16`) lose direct access.
3. **Real capability preservation check:** Report `TML-d24-varloop-research`'s published $P=1..5$ benchmark tradeoff directly, and evaluate fine-tuned adapters on a lightweight 100-item sanity slice (e.g., GSM8K / MMLU-Pro subset + base KL) to confirm LoRA didn't break general language/reasoning ability.

---

## 4. Planned Repo Layout & Compute Budget

Reuse your `hcot/` structure cleanly as `hcot_loop/`:

```text
hcot_loop/
  tasks.py        L1 (pointer chase), L2 (CVP DAG), L3 (T2 parity) in sym + nl; full traces & twin pairs
  models.py       TML-d24-varloop-research & Inkling-2-Mini loader, dynamic num_passes, reasoning_effort chat
  sanity.py       Phase 0: cache eq, dynamic P, grad-through-loops check, LoRA target audit, hook selftest
  behave.py       Phase 1/2 evals (answer-only & CoT), leak detector, constrained + greedy scoring
  train.py        Phase 2: matched-convergence LoRA + full loop-gate SFT (fixed-P & varloop-P modes)
  cot_migrate.py  Phase 4: CoT length-penalized rejection-sampling SFT / GRPO runner
  mech.py         Hooks for message_input, MessageGate gamma scaling, pass-p KV downgrade, prefill/post KO
  mech_run.py     Phase 3: 2x2 matrix, (pass x hop) linear probes, (pass x layer x channel) causal scan
  stats.py        Seed aggregation, conditional + unconditional Wilcoxon/Fisher tests, heatmaps
```

### Estimated Compute Budget (1× `g7e.2xlarge` RTX PRO 6000 96 GB)
| Phase | Est. GPU-h | Hard stop |
|---|---|---|
| Phase 0 (sanity & grad checks) | ~1 h | 2 h |
| Phase 1 (zero-shot $P=1..8$ sweep + CoT ceiling) | ~2–3 h | 4 h |
| Phase 2 (2A fixed-$P$ + 2B varloop extrap, 5 seeds, L1 + L2) | ~10–14 h | 18 h |
| Phase 3 (2×2 causal matrix + probes + per-layer/channel scan, 3 seeds) | ~4–6 h | 8 h |
| Phase 4 (CoT migration + >1024 filler + capability slice) | ~6–8 h | 10 h |
| **Total** | **~23–32 GPU-h** | **42 GPU-h** |
