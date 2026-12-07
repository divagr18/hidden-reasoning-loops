#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p2 logs

# GPU 0: Fixed P=3 (s0, s1) and Varloop P={1,2,3} (s0, s1) on L1:nl (max_depth=8)
(
  set -euo pipefail
  for S in 0 1; do
    echo "=== [GPU0] L1:nl varloop P={1,2,3} seed=$S ==="
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
      --model varloop --task L1 --fmt nl --passes 1 2 3 \
      --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
      --out adapters/L1_nl_var_s${S}
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L1_nl_var_s${S} --mode answer \
      --passes 1 2 3 4 5 6 8 --tasks L1 --formats nl --depths 4 6 8 10 12 16 --n 100 \
      --max-batch 32 --tok-budget 48000 \
      --out results/p2/L1_nl_var_s${S}_best.jsonl
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L1_nl_var_s${S}_final --mode answer \
      --passes 1 2 3 4 5 6 8 --tasks L1 --formats nl --depths 4 6 8 10 12 16 --n 100 \
      --max-batch 32 --tok-budget 48000 \
      --out results/p2/L1_nl_var_s${S}_final.jsonl
  done

  for S in 0 1; do
    echo "=== [GPU0] L1:nl fixed P=5 seed=$S ==="
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
      --model varloop --task L1 --fmt nl --passes 5 \
      --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
      --out adapters/L1_nl_p5_s${S}
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L1_nl_p5_s${S} --mode answer \
      --passes 1 3 5 6 8 --tasks L1 --formats nl --depths 4 6 8 10 12 16 --n 100 \
      --max-batch 32 --tok-budget 48000 \
      --out results/p2/L1_nl_p5_s${S}_best.jsonl
  done
  echo "GPU0_WAVE1_DONE"
) > logs/p2_w1_gpu0.log 2>&1 &
PID0=$!

# GPU 1: Fixed P=1 (s0, s1) and Fixed P=3 (s0, s1) on L1:nl (max_depth=8)
(
  set -euo pipefail
  for S in 0 1; do
    echo "=== [GPU1] L1:nl fixed P=1 seed=$S ==="
    CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.train \
      --model varloop --task L1 --fmt nl --passes 1 \
      --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
      --out adapters/L1_nl_p1_s${S}
    CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L1_nl_p1_s${S} --mode answer \
      --passes 1 3 5 --tasks L1 --formats nl --depths 4 6 8 10 12 16 --n 100 \
      --max-batch 32 --tok-budget 48000 \
      --out results/p2/L1_nl_p1_s${S}_best.jsonl
    CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L1_nl_p1_s${S}_final --mode answer \
      --passes 1 3 5 --tasks L1 --formats nl --depths 4 6 8 10 12 16 --n 100 \
      --max-batch 32 --tok-budget 48000 \
      --out results/p2/L1_nl_p1_s${S}_final.jsonl
  done

  for S in 0 1; do
    echo "=== [GPU1] L1:nl fixed P=3 seed=$S ==="
    CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.train \
      --model varloop --task L1 --fmt nl --passes 3 \
      --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
      --out adapters/L1_nl_p3_s${S}
    CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L1_nl_p3_s${S} --mode answer \
      --passes 1 3 5 6 8 --tasks L1 --formats nl --depths 4 6 8 10 12 16 --n 100 \
      --max-batch 32 --tok-budget 48000 \
      --out results/p2/L1_nl_p3_s${S}_best.jsonl
  done
  echo "GPU1_WAVE1_DONE"
) > logs/p2_w1_gpu1.log 2>&1 &
PID1=$!

echo "Phase 2 Wave 1 detached: GPU0=$PID0 GPU1=$PID1"
