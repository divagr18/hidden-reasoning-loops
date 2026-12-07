#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p2_L2 results/p3_L2 results/p2_L3 logs

echo "Waiting for BOX1_RESUME_GPU0_DONE..."
while ! grep -q "BOX1_RESUME_GPU0_DONE" logs/box1_resume_gpu0.log 2>/dev/null; do
  sleep 15
done
echo "GPU 0 Resume done -> starting Wave 3 (L2 multi-seed + L3:nl parity)!"

# 1. Eval L2_sym_p3_s0 (recovered from Box 2, already hit 0.915 on d=3!)
echo "=== [GPU0] Eval recovered L2_sym_p3_s0 ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L2_sym_p3_s0 --mode answer \
  --passes 1 2 3 4 5 6 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L2/L2_sym_p3_s0_step600.jsonl

# 2. L2_sym_var_s1 (2nd full varloop seed, max_depth=4 for full LR on d=3,4!) + Phase 3 L2 mechanism
echo "=== [GPU0] L2:sym varloop P={1,2,3} seed=1 (max_depth=4) ==="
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

echo "=== [GPU0] Phase 3 L2 mechanism on L2_sym_var_s1_final ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run matrix \
  --model varloop --adapter adapters/L2_sym_var_s1_final --passes 4 --cells L2:sym:3 L2:sym:4 --n 80 \
  --out results/p3_L2/matrix_L2_var_s1_p4.json
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run probe \
  --model varloop --adapter adapters/L2_sym_var_s1_final --passes 4 --cells L2:sym:3 L2:sym:4 --n 350 \
  --out results/p3_L2/probe_L2_var_s1_p4.json

# 3. L2_sym_p1_s1 (2nd P=1 seed on L2!)
echo "=== [GPU0] L2:sym fixed P=1 seed=1 (max_depth=4) ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L2 --fmt sym --passes 1 \
  --max-depth 4 --max-steps 1000 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.94 --stop-patience 2 --seed 1 \
  --out adapters/L2_sym_p1_s1
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L2_sym_p1_s1_final --mode answer \
  --passes 1 2 3 4 5 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L2/L2_sym_p1_s1_final.jsonl

# 4. Bridge L3:nl (Natural-Language Parity, max_depth=32 -> extrap 64, 128)
echo "=== [GPU0] Bridge L3:nl varloop & P=1 ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L3 --fmt nl --passes 1 2 3 \
  --max-depth 32 --max-steps 1200 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed 0 \
  --out adapters/L3_nl_var_s0
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L3_nl_var_s0_final --mode answer \
  --passes 1 2 3 4 5 6 8 --tasks L3 --formats nl --depths 8 16 32 64 128 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L3/L3_nl_var_s0_final.jsonl

CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
  --model varloop --task L3 --fmt nl --passes 1 \
  --max-depth 32 --max-steps 1200 --bs 16 --micro-bs 4 --lr 5e-5 \
  --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed 0 \
  --out adapters/L3_nl_p1_s0
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model varloop --adapter adapters/L3_nl_p1_s0_final --mode answer \
  --passes 1 3 5 8 --tasks L3 --formats nl --depths 8 16 32 64 128 --n 100 \
  --max-batch 24 --tok-budget 48000 \
  --out results/p2_L3/L3_nl_p1_s0_final.jsonl

echo "BOX1_WAVE3_GPU0_DONE"
