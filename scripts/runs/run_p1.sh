#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p results/p1 logs

# GPU 0: L1 (sym + nl) P = 1,2,3,4,5,6,8 + CoT ceiling on L1/L2/L3
(
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --mode answer --passes 1 2 3 4 5 6 8 \
    --tasks L1 --formats sym nl --depths 2 4 6 8 12 16 --n 150 \
    --max-batch 32 --tok-budget 48000 \
    --out results/p1/varloop_L1_answer.jsonl
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --mode cot --passes 3 --reasoning-effort medium \
    --tasks L1 --formats sym nl --depths 4 8 --n 25 --max-new 1536 --max-batch 16 \
    --out results/p1/varloop_cot_ceiling.jsonl
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --mode cot --passes 3 --reasoning-effort medium \
    --tasks L2 --formats sym nl --depths 4 6 --n 25 --max-new 1536 --max-batch 16 \
    --out results/p1/varloop_cot_ceiling.jsonl
) > logs/p1_gpu0.log 2>&1 &
PID0=$!

# GPU 1: L2 (sym + nl) + L3 (sym + nl) P = 1,2,3,4,5,6,8
(
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
    --model varloop --mode answer --passes 1 2 3 4 5 6 8 \
    --tasks L2 --formats sym nl --depths 2 3 4 6 8 10 12 --n 150 \
    --max-batch 32 --tok-budget 48000 \
    --out results/p1/varloop_L2_answer.jsonl
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
    --model varloop --mode answer --passes 1 2 3 4 5 6 8 \
    --tasks L3 --formats sym nl --depths 8 16 32 64 128 --n 150 \
    --max-batch 32 --tok-budget 48000 \
    --out results/p1/varloop_L3_answer.jsonl
) > logs/p1_gpu1.log 2>&1 &
PID1=$!

echo "Phase 1 started: GPU0=$PID0 GPU1=$PID1"
wait $PID0
wait $PID1
echo "Phase 1 finished!"
python -m hcot_loop.stats \
  results/p1/varloop_L1_answer.jsonl \
  results/p1/varloop_L2_answer.jsonl \
  results/p1/varloop_L3_answer.jsonl | tee results/p1/summary_varloop.md
