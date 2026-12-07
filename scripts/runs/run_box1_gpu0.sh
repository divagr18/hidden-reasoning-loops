#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p2 logs

# Wait for Wave 1 GPU 0 subshell (which is currently running L1_nl_p5_s0 -> s1) to finish cleanly!
echo "Waiting for Wave 1 GPU 0 to complete (watching for GPU0_WAVE1_DONE)..."
while ! grep -q "GPU0_WAVE1_DONE" logs/p2_w1_gpu0.log 2>/dev/null; do
  # Also break if no python process is using GPU 0 for 30s
  if ! nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
    sleep 20
    if ! nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
      echo "GPU 0 idle -> proceeding to GPU 0 Wave 2!"
      break
    fi
  fi
  sleep 20
done

# 1. Varloop seeds 2, 3, 4 (completes 5 seeds!) with full deep frontier d=4..28
for S in 2 3 4; do
  echo "=== [GPU0] L1:nl varloop P={1,2,3} seed=$S ==="
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
    --model varloop --task L1 --fmt nl --passes 1 2 3 \
    --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
    --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
    --out adapters/L1_nl_var_s${S}
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --adapter adapters/L1_nl_var_s${S}_final --mode answer \
    --passes 1 2 3 4 5 6 8 --tasks L1 --formats nl --depths 4 6 8 10 12 16 20 24 28 --n 100 \
    --max-batch 24 --tok-budget 48000 \
    --out results/p2/L1_nl_var_s${S}_final.jsonl
done

# 2. Smooth gamma=0 control at P=3 (2 seeds)
for S in 0 1; do
  echo "=== [GPU0] L1:nl gamma=0 control P=3 seed=$S ==="
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
    --model varloop --task L1 --fmt nl --passes 3 --gamma 0.0 \
    --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
    --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
    --out adapters/L1_nl_gamma0_s${S}
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --adapter adapters/L1_nl_gamma0_s${S}_final --mode answer \
    --passes 1 3 5 --gamma 0.0 --tasks L1 --formats nl --depths 4 6 8 10 12 16 20 24 28 --n 100 \
    --max-batch 24 --tok-budget 48000 \
    --out results/p2/L1_nl_gamma0_s${S}_final.jsonl
done

# 3. Deep d=16,20,24,28 frontier eval on Wave 1 checkpoints (s0, s1)
echo "=== [GPU0] Deep d=16,20,24,28 frontier eval ==="
for AD in L1_nl_var_s0_final L1_nl_var_s1_final; do
  [ -d "adapters/$AD" ] || continue
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --adapter adapters/$AD --mode answer \
    --passes 1 2 3 4 5 6 8 --tasks L1 --formats nl --depths 16 20 24 28 --n 100 \
    --max-batch 24 --tok-budget 48000 \
    --out results/p2/${AD}_deep.jsonl
done
for AD in L1_nl_p1_s0_final L1_nl_p1_s1_final L1_nl_p3_s0_final L1_nl_p3_s1_final L1_nl_p5_s0_final L1_nl_p5_s1_final; do
  [ -d "adapters/$AD" ] || continue
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --adapter adapters/$AD --mode answer \
    --passes 1 3 5 6 8 --tasks L1 --formats nl --depths 16 20 24 28 --n 100 \
    --max-batch 24 --tok-budget 48000 \
    --out results/p2/${AD}_deep.jsonl
done

# 4. Sliding-window >1024-token filler check on L1_nl_var_s0_final & s1_final
echo "=== [GPU0] >1024-token filler check ==="
for S in 0 1; do
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --adapter adapters/L1_nl_var_s${S}_final --mode answer \
    --passes 1 3 5 --tasks L1 --formats nl --depths 8 16 --filler 45 --n 100 \
    --max-batch 8 --tok-budget 32000 \
    --out results/p2/L1_nl_var_s${S}_filler45.jsonl
done

# 5. Also run Inkling-2-Mini (fixed P=3) production cross-check on L1:nl & L2:sym!
echo "=== [GPU0] Inkling-2-Mini (production fixed P=3) cross-check ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model mini --mode answer --passes 3 --tasks L1 --formats nl sym --depths 2 4 6 8 --n 150 \
  --max-batch 32 --tok-budget 48000 \
  --out results/p1/mini_L1_answer.jsonl

echo "BOX1_GPU0_ALL_DONE"
