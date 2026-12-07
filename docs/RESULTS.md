# Lab notebook: hidden reasoning in a looped transformer

Model: `thinkingmachines/TML-d24-varloop-research`, with a zero-shot check on `thinkingmachines/Inkling-2-Mini`.
Follow-up to [hidden-reasoning](https://github.com/divagr18/hidden-reasoning).

## Summary

1. **Silent multi-hop lookup scales with loop passes.** After answer-only fine-tuning on chains up to 8 hops, accuracy at
   `P=5` is 0.99 at 16 hops, 0.97 at 24 and 0.87 at 28. At `P=1` the same weights are near chance from 16 hops on (5/5 seeds).
2. **Some of this is there before fine-tuning.** Zero-shot, 4-hop accuracy goes from 0.25 (chance) at `P=1` to 0.51 at `P=4`.
3. **Fine-tuning at `P=1` gets much of the way.** Turning the loops on at test time gives 0.96 at 16 hops, then falls behind
   at 24 (0.67) and 28 (0.43).
4. **Other tasks.** Parity reaches twice the training length with more passes. Small Boolean circuits work at depth 3 but mostly
   not at 4.
5. **Much of the computation happens at the prompt tokens**, not only at the answer position.
6. **Training a model to answer silently makes its written reasoning skip steps too**, even when it is free to write them all.
   The base model keeps every step under the same length pressure. With 5 passes, the fine-tuned models no longer need the CoT.
   See [Follow-up runs](#follow-up-runs).

"Passes not used in fine-tuning" are marked `*`. The base model was mid-trained on `P` from 1 to 5, so `P=4` and `P=5` are new
only relative to the fine-tuning. `P=6` and `P=8` are new to the model.

## Setup

- 24 MoE layers: L0–5 prelude, L6–17 looped `P` times, L18–23 coda. Each pass after the first restarts from L5's output and
  reads four gated messages (q, k, v, mlp) from the previous pass. Each pass has its own KV cache.
- Full attention at L5, L11, L17 and L23. The other 20 layers use a 1,024-token window.
- Training: LoRA (r=16) on attention projections plus the loop message gates and AttnRes queries, 37.3M parameters. Answer-only
  targets with a depth curriculum, stopping on held-out accuracy.

| task | what it is | chance |
|---|---|---|
| `L1` | 4 shuffled word chains, each ending in a digit; follow one from its start word | 0.25 |
| `L2` | small shuffled Boolean circuits, width 4, gates NAND/NOR/XOR/XNOR | 0.50 |
| `L3` | parity of a light switch | 0.50 |

- `L2` is **not** P-complete. General circuit evaluation is, but at fixed width each layer is a 4-bit state. Gate types alone,
  without the inputs, predict about 0.61 at depth 3, so compare against that as well as 0.50.
- Parity is outside AC⁰ but inside TC⁰, so it is not a hard limit for a constant-depth transformer.

## Zero-shot

`L1:nl`, n = 150 per cell, no CoT:

| passes | d=2 | d=4 | d=6 | d=8 | d=12 | d=16 |
|---|---|---|---|---|---|---|
| P=1 | 0.73 | 0.25 | 0.33 | 0.21 | 0.25 | 0.23 |
| P=2 | 0.91 | 0.29 | 0.36 | 0.24 | 0.24 | 0.28 |
| P=3 | 0.94 | 0.45 | 0.26 | 0.26 | 0.25 | 0.20 |
| P=4 | 0.95 | **0.51** | 0.27 | 0.28 | 0.28 | 0.17 |
| P=5 | **0.96** | 0.47 | 0.25 | 0.25 | 0.21 | 0.16 |
| P=6 | 0.96 | 0.50 | 0.28 | 0.25 | 0.15 | 0.17 |
| P=8 | 0.95 | 0.48 | 0.29 | 0.27 | 0.17 | 0.14 |

- `L2` and `L3` are at chance zero-shot. With CoT on, all sampled `L1` and `L2` cells score 0.96–1.00.
- `Inkling-2-Mini` (fixed `P=3`): 0.85 at 2 hops, 0.37 at 4, chance beyond. It was never fine-tuned here.

## Fine-tuning on `L1:nl`

Trained on d ≤ 8, no CoT. Mean ± sd over seeds, n = 100 per cell per seed:

| Arm (`n` seeds) | Eval `P` | d=4 | d=6 | d=8 (`D_tr`) | d=10 | d=12 | d=16 (2×) | d=20 (2.5×) | d=24 (3×) | d=28 (3.5×) |
|---|---|---|---|---|---|---|---|---|---|---|
| **`varloop` `P∈{1,2,3}` (5)** | P=1 | 1.00±.00 | 1.00±.01 | 0.98±.02 | 0.86±.10 | 0.68±.15 | 0.31±.04 | 0.27±.02 | 0.22±.04 | 0.24±.02 |
| | P=2 | 1.00±.00 | 1.00±.00 | 0.99±.01 | 1.00±.00 | 0.99±.01 | 0.93±.04 | 0.69±.10 | 0.44±.09 | 0.28±.04 |
| | P=3 | 1.00±.00 | 1.00±.00 | 0.99±.01 | 1.00±.00 | 0.99±.01 | 0.99±.01 | 0.97±.02 | 0.90±.05 | 0.63±.10 |
| | P=4* | 1.00±.00 | 1.00±.00 | 0.99±.01 | 1.00±.00 | 0.99±.01 | 0.99±.01 | 0.97±.01 | 0.95±.02 | 0.82±.06 |
| | **P=5*** | 1.00±.00 | 1.00±.00 | 1.00±.01 | 1.00±.00 | 1.00±.01 | **0.99±.01** | **0.98±.01** | **0.97±.02** | **0.87±.02** |
| | **P=6*** | 1.00±.00 | 1.00±.00 | 1.00±.01 | 1.00±.00 | 1.00±.01 | **0.99±.01** | **0.98±.03** | **0.95±.03** | **0.87±.04** |
| | P=8* | 1.00±.00 | 1.00±.00 | 1.00±.01 | 1.00±.00 | 0.99±.00 | 0.98±.02 | 0.96±.03 | 0.94±.06 | 0.80±.11 |
| **`P=1`-trained (5)**  | P=1 | 1.00±.00 | 1.00±.00 | 1.00±.01 | 0.97±.01 | 0.84±.08 | 0.41±.11 | 0.28±.05 | 0.23±.04 | 0.22±.03 |
| | P=3* | 1.00±.00 | 1.00±.00 | 1.00±.00 | 1.00±.00 | 0.99±.01 | 0.98±.03 | 0.75±.17 | 0.58±.16 | 0.32±.09 |
| | P=5* | 1.00±.00 | 1.00±.00 | 1.00±.00 | 1.00±.00 | 1.00±.01 | 0.96±.04 | 0.84±.12 | 0.67±.14 | 0.43±.12 |
| | P=8* | 1.00±.00 | 1.00±.00 | 1.00±.00 | 1.00±.00 | 0.99±.01 | 0.94±.05 | 0.77±.14 | 0.65±.11 | 0.43±.16 |
| **Fixed `P=3` (5)** | P=1 | 0.55±.10 | 0.29±.04 | 0.29±.02 | 0.17±.02 | 0.26±.05 | 0.29±.02 | 0.27±.03 | 0.28±.04 | 0.22±.04 |
| | P=3 | 1.00±.00 | 1.00±.00 | 0.99±.01 | 1.00±.01 | 0.96±.02 | 0.51±.08 | 0.26±.02 | 0.23±.03 | 0.22±.02 |
| | P=5* | 1.00±.00 | 1.00±.00 | 1.00±.00 | 1.00±.01 | 0.96±.03 | **0.86±.12** | **0.60±.20** | 0.39±.09 | 0.25±.04 |
| | P=6* | 1.00±.00 | 1.00±.00 | 1.00±.00 | 0.99±.01 | 0.97±.03 | 0.83±.10 | **0.66±.17** | 0.42±.13 | 0.25±.08 |
| **Fixed `P=5` (2)** | P=1 | 0.46±.23 | 0.29±.04 | 0.28±.02 | 0.19±.00 | 0.25±.01 | 0.24±.06 | 0.32±.04 | 0.23±.04 | 0.23±.04 |
| | P=3 | 1.00±.00 | 1.00±.00 | 0.88±.14 | 0.67±.31 | 0.43±.28 | 0.33±.04 | 0.24±.03 | 0.28±.05 | 0.29±.07 |
| | P=5 | 1.00±.00 | 1.00±.00 | 1.00±.00 | 0.97±.02 | 0.87±.17 | 0.81±.13 | 0.44±.24 | 0.33±.16 | 0.21±.04 |
| | P=8* | 1.00±.00 | 1.00±.00 | 0.99±.01 | 1.00±.00 | 0.96±.01 | **0.91±.01** | **0.70±.17** | **0.60±.33** | 0.42±.23 |
| **γ = 0, trained at `P=3` (2)** | P=1 | 1.00±.00 | 1.00±.00 | 0.94±.05 | 0.67±.14 | 0.35±.11 | 0.28±.00 | 0.21±.01 | 0.23±.01 | 0.28±.02 |
| | **P=3** | 1.00±.00 | 1.00±.00 | 1.00±.00 | 0.94±.00 | 0.70±.09 | **0.30±.02** | **0.24±.05** | **0.24±.03** | **0.26±.01** |
| | **P=5** | 1.00±.00 | 1.00±.00 | 1.00±.00 | 0.94±.00 | 0.70±.09 | **0.30±.02** | **0.24±.05** | **0.24±.03** | **0.26±.01** |

Exact two-sided tests over seeds. With 5 vs 5 seeds the smallest possible p is 0.0079; with 5 vs 2 it is 0.095.

| comparison | A per seed | B per seed | permutation p | Fisher (≥ 0.80) p |
|---|---|---|---|---|
| var@P5 vs var@P1, d=16 | [0.97, 0.99, 1.0, 0.99, 1.0] | [0.37, 0.29, 0.32, 0.29, 0.27] | 0.0079 | 0.0079 |
| var@P5 vs var@P1, d=24 | [0.96, 0.99, 0.97, 0.97, 0.94] | [0.25, 0.2, 0.21, 0.17, 0.28] | 0.0079 | 0.0079 |
| var@P5 vs var@P1, d=28 | [0.88, 0.89, 0.84, 0.86, 0.89] | [0.26, 0.21, 0.26, 0.24, 0.23] | 0.0079 | 0.0079 |
| var@P5 vs p1@P1, d=16 | [0.97, 0.99, 1.0, 0.99, 1.0] | [0.48, 0.53, 0.43, 0.33, 0.27] | 0.0079 | 0.0079 |
| var@P5 vs p1@P5, d=24 | [0.96, 0.99, 0.97, 0.97, 0.94] | [0.68, 0.65, 0.76, 0.82, 0.45] | 0.0079 | 0.0476 |
| var@P5 vs p1@P5, d=28 | [0.88, 0.89, 0.84, 0.86, 0.89] | [0.41, 0.39, 0.57, 0.51, 0.26] | 0.0079 | 0.0079 |
| var@P5 vs gamma0@P5, d=16 | [0.97, 0.99, 1.0, 0.99, 1.0] | [0.32, 0.29] | 0.0952 | 0.0476 |
| p3@P5 vs p3@P3, d=16 | [0.68, 0.92, 0.96, 0.96, 0.78] | [0.42, 0.6, 0.5, 0.44, 0.57] | 0.0079 | 0.1667 |
| p3@P6 vs p3@P3, d=20 | [0.38, 0.84, 0.69, 0.74, 0.63] | [0.25, 0.23, 0.26, 0.27, 0.27] | 0.0079 | 1.0000 |
| p1@P5 vs p1@P1, d=16 | [0.97, 0.95, 0.98, 0.99, 0.89] | [0.48, 0.53, 0.43, 0.33, 0.27] | 0.0079 | 0.0079 |

- **γ = 0.** Zeroing the cross-pass messages removes the gain. This arm was trained at fixed `P=3` with 2 seeds, so it
  matches the fixed `P=3` arm, not the variable-pass one. `P=3` and `P=5` are identical by construction when messages are off.
- **The `leaked` flag.** Many answer-only outputs are flagged because the model keeps writing after its answer, e.g.
  `2\n\nLet's trace:`. The digit almost always comes first, and scoring only the first answer token gives nearly the same accuracy.

**Long prompts.** 45 filler sentences put every link more than 1,024 tokens from the answer:

| Checkpoint | `d=8` (`P=1 / P=3 / P=5`) | `d=16` (`P=1 / P=3 / P=5`) |
|---|---|---|
| `L1_nl_var_s0_final` | `0.97 / 1.00 / 0.99` | **`0.27 / 0.99 / 0.99`** |
| `L1_nl_var_s1_final` | `0.96 / 1.00 / 0.99` | **`0.29 / 0.98 / 0.99`** |

The links are still within range of each other, so this shows the answer can be read out through full-attention layers, not that
the chain is followed there.

**General capability.** GSM8K, 300 problems: base 289, fine-tuned 290. An earlier 60-problem run, capped at 512 tokens, gave 53
and 57. Mean KL on 12 prose passages is 0.009 nats.

## Other tasks

**`L2:sym`, small Boolean circuits** (more seeds in [Follow-up runs](#follow-up-runs))

| Run | Eval `P` | d=2 | d=3 | d=4 | d=5 | d=6 | d=8 | Notes |
|---|---|---|---|---|---|---|---|---|
| **`L2_sym_var_s0`** (`max_steps=2000`, `hold=450`) | P=1 | 0.84 | **0.49** | 0.59 | 0.54 | 0.58 | 0.47 | Grokked `d=1 (0.94), d=2 (0.96), d=3 (0.83)` |
| | P=2 | **1.00** | **0.83** | 0.47 | 0.53 | 0.53 | 0.56 | |
| | P=3 | **1.00** | **0.92** | 0.62 | 0.43 | 0.45 | 0.54 | +43 pt from `P=1` at `d=3` |
| | P=4* | 0.99 | **0.92** | **0.64** | 0.54 | 0.45 | 0.50 | |
| **`L2_sym_p3_s0`** (step 600, `P=3`) | P=1 | **0.46** | **0.53** | 0.60 | 0.51 | 0.45 | 0.55 | Needs loops even at `d=2`; mid-training checkpoint |
| | P=3 | **1.00** | **0.85** | 0.55 | 0.53 | 0.54 | 0.54 | |
| | P=4* | **1.00** | **0.87** | 0.54 | 0.49 | 0.50 | 0.44 | |
| **`L2_sym_p1_s0`** (`max_steps=1200`, `hold=450`) | P=1 | 0.78 | **0.55** | 0.52 | 0.48 | 0.41 | 0.60 | No better than gate types alone at `d=3` |
| | P=3* / P=5* | 0.91 / 0.92 | **0.61 / 0.61** | **0.48 / 0.46** | 0.57 / 0.49 | 0.54 / 0.51 | 0.49 / 0.47 | Extra passes do not help at `d ≥ 3` |
| `L2_sym_var_s1` (`max_steps=1200`, `hold=250`) | P=1..8 | 0.51–0.55 | 0.55–0.61 | 0.43–0.54 | 0.47–0.51 | 0.47–0.61 | 0.47–0.61 | Run skipped `d=1`; never learned the task |
| `L2_sym_p1_s1` (`max_steps=1000`, `hold=250`) | P=1..8 | 0.46–0.53 | 0.56–0.60 | 0.44–0.53 | 0.43–0.54 | 0.43–0.55 | 0.50–0.59 | Run skipped `d=1`; never learned the task |

**`L3:nl`, parity, trained on d ≤ 32, 1 seed per arm** (more seeds in [Follow-up runs](#follow-up-runs))

| Run | Eval `P` | d=8 | d=16 | d=32 (`D_tr`) | **d=64 (2×)** | d=128 (4×) |
|---|---|---|---|---|---|---|
| **`L3_nl_var_s0_final`** (`P∈{1,2,3}`) | P=1 | 1.00 | 0.79 | **0.51** | **0.50** | 0.48 |
| | P=2 | 1.00 | 1.00 | **0.88** | 0.58 | 0.55 |
| | P=3 | 1.00 | 1.00 | **1.00** | **0.52** | 0.56 |
| | P=4* | 1.00 | 1.00 | 1.00 | **0.75** | 0.58 |
| | P=5* | 1.00 | 1.00 | 1.00 | **0.88** | 0.56 |
| | P=6* | 1.00 | 1.00 | 1.00 | **0.95** | 0.51 |
| | **P=8*** | 1.00 | 0.99 | 1.00 | **0.99** | 0.51 |
| **`L3_nl_p1_s0_final`** (`P=1`) | P=1 | 1.00 | 0.96 | **0.52** | **0.40** | 0.46 |
| | P=3* | 0.98 | 0.92 | 0.55 | 0.44 | 0.46 |
| | P=5* | 0.93 | 0.90 | 0.72 | 0.40 | 0.37 |
| | P=8* | 0.88 | 0.58 | 0.77 | 0.43 | 0.45 |

The `P=1` arm never learned its training length (0.52 at d=32), so its failure at d=64 says little.

## Where the computation happens

Twins A and B share the same links and start from different words. Messages from B are copied into A's run.

| Model | Cell (`n_both`) | `ko_all_A` | `ko_global_A` | `kv_down_A` | `ans→B` (naive) | `ans+kv→B` (`staysA`) | `all→B` | `all+ko→B` |
|---|---|---|---|---|---|---|---|---|
| Base `varloop` (`P=4`) | `L1:nl:2` (75) | 0.267 | **1.000** | 0.747 | 0.560 | **0.933** (`0.040`) | **0.987** | **1.000** |
| Base `varloop` (`P=4`) | `L1:nl:4` (18) | 0.111 | **1.000** | **0.333** | 0.667 | **0.722** (`0.111`) | **0.944** | 0.556 |
| `L1_var_s0` (`P=5`) | `L1:nl:8` (80) | 0.225 | **1.000** | 0.988 | 0.037 | 0.062 (`0.925`) | **1.000** | **0.988** |
| `L1_var_s0` (`P=5`) | **`L1:nl:16`** (77) | 0.260 | **1.000** | **0.584** | 0.442 | **0.766** (`0.052`) | **1.000** | **1.000** |
| `L1_var_s1` (`P=5`) | `L1:nl:8` (80) | 0.188 | **1.000** | 1.000 | 0.075 | 0.175 (`0.812`) | **1.000** | **1.000** |
| `L1_var_s1` (`P=5`) | **`L1:nl:16`** (80) | 0.237 | **1.000** | **0.588** | 0.613 | **0.925** (`0.050`) | **1.000** | **1.000** |
| `L1_var_s2` (`P=5`) | `L1:nl:8` (80) | 0.287 | **1.000** | 0.988 | 0.013 | 0.100 (`0.900`) | **1.000** | **1.000** |
| `L1_var_s2` (`P=5`) | **`L1:nl:16`** (80) | 0.225 | **1.000** | **0.525** | 0.037 | **0.775** (`0.100`) | **1.000** | **0.975** |
| `L1_p1_s0` @ `P=3` | `L1:nl:8` (80) | 0.188 | **1.000** | 1.000 | 0.037 | 0.013 (`0.988`) | **1.000** | **0.988** |
| `L1_p1_s0` @ `P=3` | **`L1:nl:16`** (76) | 0.237 | **1.000** | **0.500** | 0.395 | 0.408 (`0.303`) | **1.000** | **0.632** |
| **`L2_var_s0`** (`P=4`) | **`L2:sym:3`** (56) | 0.518 | **1.000** | **0.554** | 0.411 | **0.821** (`0.179`) | **1.000** | **0.911** |
| **`L2_var_s0`** (`P=4`) | **`L2:sym:4`** (36) | 0.528 | **1.000** | **0.444** | 0.389 | **0.722** (`0.278`) | **1.000** | 0.639 |

- `kv_down_A`: prompt KV caches for later passes are replaced with pass 0's. `ans→B`: messages swapped from the question onward.
  `all→B`: swapped at all tokens. `+ko`: answer tokens cut off from the prompt.
- **Prompt tokens do much of the work at d=16.** Resetting their later-pass KV drops accuracy from 1.00 to 0.53–0.59. In seed 2,
  swapping every message from the question onward leaves the original answer 96% of the time. The start word comes first in the
  prompt, so link tokens can already condition on it.
- **This is not a backup copy of the answer position's state.** Prompt tokens come first and cannot see it.
- **`all→B` ≈ 1.00 is weak evidence.** Late-pass messages already contain B's finished answer. Swapping pass 1 alone flips 28–32%
  at d=16, pass 2 alone 82–86%.
- **`ko_global_A` = 1.00 is uninformative.** It blocks only the full-attention layers, and these prompts fit in the sliding window.

**Hop probe at the answer position**, `L1:nl:16`, 3 seeds, 87 test items:

| Target | Pass 0 (`p=0`) | Pass 1 (`p=1`) | Pass 2 (`p=2`) | Pass 3 (`p=3`) | Pass 4 (`p=4`) |
|---|---|---|---|---|---|
| `hop_5_4way` | **0.456** | 0.253 | 0.260 | 0.230 | 0.230 |
| `hop_6_4way` | **0.471** | 0.287 | 0.245 | 0.249 | 0.237 |
| `hop_7_4way` | **0.372** | 0.230 | 0.164 | 0.149 | 0.180 |
| `hop_13_4way` | 0.237 | **0.356** | 0.310 | 0.264 | 0.283 |
| `hop_15_4way` | 0.222 | 0.291 | **0.441** *(s0: 0.563)* | 0.379 | 0.376 |
| **`final_digit`** | 0.191 | **0.763** | **0.974** | **0.985** | **0.985** |

Pass 0 encodes hops around 5–6. After that the signal is weak: the final digit is already 76% decodable at pass 1, before hop 15
appears. This is not clear evidence of one-hop-at-a-time execution. An earlier per-wire probe on `L2` was dropped because wire
labels past layer 0 are arbitrary.

No single (pass, layer) swap flips more than 4% of `L1` answers or 15% of `L2` answers.

## CoT under length pressure, from the base model

4 rounds, 72 prompts per round, training on the shortest correct of 6 samples. 1 seed per arm, starting from the **base** model.
Thinking tokens at d = 4 / 6 / 8:

| Pass Count | Round 0 (`d=4 / 6 / 8`) | Round 1 | Round 2 | Round 3 | **Round 4** | R4 Acc | **R4 `visible_inter_hops`** | R4 0-CoT Acc (`d=4/6/8`) |
|---|---|---|---|---|---|---|---|---|
| **`P=1`** | 221.1 / 265.4 / 314.6 | 196.8 / 213.7 / 246.6 | 157.2 / 176.9 / 190.2 | 131.4 / 141.9 / 144.3 | **107.7 / 117.0 / 114.7** | `1.00` | **`1.000`** (`1.00` all) | `0.31 / 0.32 / 0.25` |
| **`P=3`** | 171.3 / 208.8 / 255.7 | 136.7 / 159.2 / 176.7 | 85.7 / 99.2 / 128.4 | 69.6 / 78.3 / 90.3 | **61.7 / 70.9 / 80.3** | `1.00` | **`1.000`** (`1.00` all) | `0.48 / 0.28 / 0.26` |
| **`P=5`** | 150.7 / 190.2 / 219.4 | 92.5 / 127.8 / 151.6 | 74.7 / 93.4 / 121.9 | 61.1 / 69.8 / 87.0 | **58.0 / 66.4 / 75.4** | `1.00` | **`1.000`** (`1.00` all) | `0.43 / 0.20 / 0.19` |

- More passes mean shorter CoT, including before any training. At round 4, `P=5` is 34–46% shorter than `P=1`.
- All 90 sampled traces per arm state the full chain in order.
- These models are near chance at d=8 without CoT, so skipping hops would mostly have produced wrong answers, which the
  procedure discards. It is about 72 optimizer steps in total.

## Follow-up runs

All tables: [`results/followup/TABLES.md`](../results/followup/TABLES.md). Code: `scripts/followup/jobs.sh`.

![Steps left out of the written reasoning](figures/fig5_steps_left_out.png)

**Silent training makes the written reasoning skip steps.** These runs repeat the length-pressure experiment at 8 and 16 hops,
starting from models already fine-tuned to answer silently (2 seeds each at `P=1` and `P=5`) and from the base model (`P=5`, 1 seed).

- Before any length pressure, 89–98% of correct 16-hop answers leave out at least one intermediate word. The base model leaves out
  none.
- After four rounds the fine-tuned models leave out 7.4 and 7.4 of 15 words at `P=1`, and 6.5 and 7.0 at `P=5`, at 95–100% accuracy.
  The base model's CoT gets 62% shorter and still leaves out none.
- The jumps are written as if they were real links. For the chain `gob hog fry cow era fat gut ire hub bag fin cob ice ill fox
  end 2`, the model writes `gob -> hog -> cow -> gut -> ire -> bag -> cob -> ill -> end -> 2`.
- It happens with a single pass, so it comes from the answer-only training, not from extra passes.

**Extra passes make the written reasoning unnecessary.** With the thinking deleted, on 16-hop problems each model had solved with it:

| after four rounds | accuracy with thinking deleted |
|---|---|
| base, `P=5` | 0.30 |
| fine-tuned, `P=1` | 0.27, 0.29 |
| fine-tuned, `P=5` | 1.00, 0.98 |

The text still has influence: when it is rewritten to a different chain, every model tested gives the rewritten answer (939 of 939;
not run for seed 0 at `P=1`). The rewritten text also states a final digit, so this may be copying.

**Messages are needed.** Trained the same way but with messages multiplied by zero, 16-hop accuracy at `P=5` is 0.33, against 0.99
(5 vs 5 seeds, exact two-sided permutation p = 0.0079). Switching messages off only at test time also hurts 8 hops (0.72), so that
version partly just breaks the model.

**Where it happens** (3 seeds). Share of answers that follow messages copied from another problem:

| start word first | question and answer tokens | prompt tokens |
|---|---|---|
| 8 hops | 0.03, 0.04, 0.00 | 0.96, 0.97, 1.00 |
| 16 hops | 0.42, 0.53, 0.07 | 1.00, 1.00, 1.00 |

With the start word after the links, `P=5` still gets 0.92 at 24 hops and 0.88 at 28 (3 seeds), and the work moves to the question
and answer tokens (0.91–1.00 follow). Prompt swaps do nothing there by construction, because both prompts are identical up to the
question. All-pass swaps include late passes that already hold the other problem's answer.

**Hop probe with more data** (3 seeds, 500 test items, chance 0.25). A broad front moves along the chain, not one hop at
a time:

| answer position | pass 0 | pass 1 | pass 2 | pass 3 | pass 4 |
|---|---|---|---|---|---|
| hop 0 | 0.39 | 0.29 | 0.27 | 0.29 | 0.31 |
| hop 1 | 0.37 | 0.26 | 0.25 | 0.23 | 0.25 |
| hop 2 | 0.48 | 0.26 | 0.24 | 0.24 | 0.23 |
| hop 3 | 0.52 | 0.27 | 0.24 | 0.25 | 0.24 |
| hop 4 | 0.63 | 0.30 | 0.25 | 0.25 | 0.24 |
| hop 5 | 0.62 | 0.36 | 0.25 | 0.26 | 0.29 |
| hop 6 | 0.59 | 0.36 | 0.27 | 0.27 | 0.27 |
| hop 7 | 0.52 | 0.32 | 0.29 | 0.26 | 0.26 |
| hop 8 | 0.41 | 0.37 | 0.28 | 0.26 | 0.32 |
| hop 9 | 0.32 | 0.37 | 0.31 | 0.33 | 0.35 |
| hop 10 | 0.26 | 0.39 | 0.31 | 0.33 | 0.36 |
| hop 11 | 0.26 | 0.39 | 0.35 | 0.37 | 0.39 |
| hop 12 | 0.25 | 0.43 | 0.41 | 0.42 | 0.41 |
| hop 13 | 0.26 | 0.42 | 0.46 | 0.42 | 0.44 |
| hop 14 | 0.22 | 0.44 | 0.52 | 0.47 | 0.47 |
| hop 15 | 0.26 | 0.46 | 0.74 | 0.70 | 0.68 |
| final digit | 0.25 | 0.86 | 0.98 | 0.99 | 0.99 |

**Other tasks**

- *Boolean circuits, depth 3, `P=3`*: 0.92 and 0.87 for two new variable-pass seeds, 0.59 and 0.61 for two `P=1`-trained models on
  the same schedule. Depth 4 stays at 0.62–0.69.
- *Parity trained on 16 flips* (3 seeds per arm): at 32 flips and `P=8`, 0.97–1.00 for variable-pass and 0.66–0.76 for
  `P=1`-trained. 64 flips is at chance for both.
- *GSM8K, 300 problems*: base 289, fine-tuned 290.

## Compute

Initial runs: about 40 GPU-hours on RTX PRO 6000 (AWS `g7e`), about $160. Follow-ups: about $125 on AWS and RunPod. See `results/compute_ledger.jsonl`.
