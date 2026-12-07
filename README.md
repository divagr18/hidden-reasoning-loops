# Looped models and hidden reasoning

Can a looped transformer do multi-step reasoning in its loop passes instead of writing it down, where a CoT monitor can't see it?

Code, raw results and lab notes. Follow-up to
[Hybrid models can hide reasoning in their RNN state](https://divagr.com/blog/hybrid-models-can-hide-reasoning-in-their-rnn-state)
([repo](https://github.com/divagr18/hidden-reasoning)).

## Findings

The model is `thinkingmachines/TML-d24-varloop-research`, which runs its middle 12 layers `P` times per token. The main task is
following a shuffled chain of words ("hat leads to gun.") to a digit, with no reasoning tokens allowed. Chance is 0.25.

| trained on ≤ 8 hops, 5 seeds | 8 hops | 16 | 24 | 28 |
|---|---|---|---|---|
| 1 pass | 0.98 | 0.31 | 0.22 | 0.24 |
| 3 passes | 0.99 | 0.99 | 0.90 | 0.63 |
| 5 passes | 1.00 | **0.99** | **0.97** | **0.87** |

![Accuracy by chain depth](docs/figures/fig1_L1_depth_extrapolation.png)

- **More passes, deeper silent reasoning.** Same weights, only the pass count changes.
- **Partly there out of the box.** Without fine-tuning, 4-hop accuracy goes from 0.25 to 0.51 with more passes.
- **Much of the work happens at the prompt tokens**, so a monitor that only reads the answer position would miss it.
- **Silent training leaks into the written reasoning.** Models fine-tuned to answer silently also skip steps when they are free to
  think out loud, and write the jumps as if they were real links. The base model writes every step. It happens even with one
  pass, so extra loops aren't needed for it.
- **With five passes, the written reasoning becomes unnecessary.** Delete it, and 16-hop accuracy is 27–29% with one pass and
  98–100% with five.

![Steps left out of the written reasoning](docs/figures/fig5_steps_left_out.png)

## Limits

- This shows capability under answer-only training, not that models do it unprompted.
- One model family. The written-reasoning results have two seeds, and the base-model control has one.
- The base model had already been trained with 1–5 passes.

[`docs/RESULTS.md`](docs/RESULTS.md) has every table and caveat. [`docs/PLAN.md`](docs/PLAN.md) is the plan as written before the runs.

## Layout

```
hcot_loop/
  tasks.py         task generators and counterfactual pairs
  models.py        loading, pass count, message scaling
  sanity.py        architecture and cache checks
  behave.py        accuracy evals across pass counts
  train.py         answer-only fine-tuning
  mech.py          hooks: message swaps, attention knockouts, KV resets
  mech_run.py      causal matrix, localization scan, probes
  locate.py        where the computation happens, by token position and pass
  cot_migrate.py   CoT under length pressure
  cot_audit.py     does a written CoT state every step?
  cot_follow.py    is the written CoT actually used?
  cap_check.py     GSM8K and prose KL
scripts/
  aggregate_all.py     initial runs -> results/summary_all.json
  make_figures.py      figures 1-4
  analyze_followup.py  follow-up runs -> results/followup/TABLES.md and figure 5
  followup/            follow-up jobs, and launchers for AWS and RunPod
  initial_runs/        shell scripts for the initial runs, as run
tests/                 CPU-only checks
results/               raw outputs and logs
```

## Running it

Fine-tuning and evals need a 96 GB GPU. Tables, figures and tests don't need one:

```
pip install numpy scipy matplotlib torch pytest
python scripts/aggregate_all.py
python scripts/make_figures.py
python scripts/analyze_followup.py
python -m pytest tests
```

On a GPU box:

```
pip install -e .
python -m hcot_loop.train --task L1 --fmt nl --passes 1 2 3 --max-depth 8 --micro-bs 4 --eval-every 100 --stop-patience 2 --out adapters/L1_nl_var_s0
python -m hcot_loop.behave --adapter adapters/L1_nl_var_s0_final --passes 1 3 5 --tasks L1 --formats nl --depths 8 16 24 28 --out results/eval.jsonl
```

MIT license.
