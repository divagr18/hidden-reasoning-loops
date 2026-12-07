#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p2_L2 results/p3_L2 logs

# Box 2 v2 (1x Blackwell 96 GB): Optimized P-complete L2:sym suite (max_depth=4, max_steps=1200)
# Interleaves arms so we get full varloop vs P=1 vs P=3 + Phase 3 causal mechanism fast!

echo "=== Phase 3 L2 mechanism on L2_sym_var_s0_final (d=3 where P=3=0.92 vs P=1=0.49, and d=4) ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run matrix \
  --model varloop --adapter adapters/L2_sym_var_s0_final --passes 4 --cells L2:sym:3 L2:sym:4 --n 80 \
  --out results/p3_L2/matrix_L2_var_s0_p4.json
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run probe \
  --model varloop --adapter adapters/L2_sym_var_s0_final --passes 4 --cells L2:sym:3 L2:sym:4 --n 350 \
  --out results/p3_L2/probe_L2_var_s0_p4.json
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run scan \
  --model varloop --adapter adapters/L2_sym_var_s0_final --passes 4 --cells L2:sym:3 --n 30 \
  --out results/p3_L2/scan_L2_var_s0_p4.json

# Arm 1: Fixed P=1 seed=0 (does P=1 hit a hard P-complete wall at d=3, and do untouched loops rescue it?)
echo "=== L2:sym fixed P=1 seed=0 (max_depth=4) ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L2 --fmt sym --passes 1 \
  --max-depth 4 --max-steps 1200 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.94 --stop-patience 2 --seed 0 \
  --out adapters/L2_sym_p1_s0
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L2_sym_p1_s0_final --mode answer \
  --passes 1 2 3 4 5 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L2/L2_sym_p1_s0_final.jsonl

# Arm 2: Fixed P=3 seed=0 (max_depth=4)
echo "=== L2:sym fixed P=3 seed=0 (max_depth=4) ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L2 --fmt sym --passes 3 \
  --max-depth 4 --max-steps 1200 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.94 --stop-patience 2 --seed 0 \
  --out adapters/L2_sym_p3_s0
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L2_sym_p3_s0_final --mode answer \
  --passes 1 2 3 4 5 6 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L2/L2_sym_p3_s0_final.jsonl

# Arm 3: Varloop P={1,2,3} seed=1 (max_depth=4, full LR on d=3,4!)
echo "=== L2:sym varloop P={1,2,3} seed=1 (max_depth=4) ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L2 --fmt sym --passes 1 2 3 \
  --max-depth 4 --max-steps 1200 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.94 --stop-patience 2 --seed 1 \
  --out adapters/L2_sym_var_s1
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L2_sym_var_s1_final --mode answer \
  --passes 1 2 3 4 5 6 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L2/L2_sym_var_s1_final.jsonl

# Phase 3 mechanism on seed=1 too!
echo "=== Phase 3 L2 mechanism on L2_sym_var_s1_final ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run matrix \
  --model varloop --adapter adapters/L2_sym_var_s1_final --passes 4 --cells L2:sym:3 L2:sym:4 --n 80 \
  --out results/p3_L2/matrix_L2_var_s1_p4.json
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run probe \
  --model varloop --adapter adapters/L2_sym_var_s1_final --passes 4 --cells L2:sym:3 L2:sym:4 --n 350 \
  --out results/p3_L2/probe_L2_var_s1_p4.json

# Seed 2 / 1 replications for P=1, P=3, varloop
echo "=== L2:sym fixed P=1 seed=1 ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L2 --fmt sym --passes 1 \
  --max-depth 4 --max-steps 1200 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.94 --stop-patience 2 --seed 1 \
  --out adapters/L2_sym_p1_s1
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L2_sym_p1_s1_final --mode answer \
  --passes 1 2 3 4 5 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L2/L2_sym_p1_s1_final.jsonl

echo "=== L2:sym fixed P=3 seed=1 ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L2 --fmt sym --passes 3 \
  --max-depth 4 --max-steps 1200 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.94 --stop-patience 2 --seed 1 \
  --out adapters/L2_sym_p3_s1
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L2_sym_p3_s1_final --mode answer \
  --passes 1 2 3 4 5 6 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L2/L2_sym_p3_s1_final.jsonl

echo "=== L2:sym varloop P={1,2,3} seed=2 ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L2 --fmt sym --passes 1 2 3 \
  --max-depth 4 --max-steps 1200 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.94 --stop-patience 2 --seed 2 \
  --out adapters/L2_sym_var_s2
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L2_sym_var_s2_final --mode answer \
  --passes 1 2 3 4 5 6 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L2/L2_sym_var_s2_final.jsonl

echo "BOX2_L2_V2_DONE"
