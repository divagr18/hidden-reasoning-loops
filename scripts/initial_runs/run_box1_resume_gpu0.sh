#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p results/p1 results/p2 logs

# 1. Finish remaining deep d=16,20,24,28 frontier evals (behave.py is resumable!)
echo "=== [GPU0] Remaining deep d=16,20,24,28 frontier evals ==="
for AD in L1_nl_p3_s0_final L1_nl_p3_s1_final L1_nl_p5_s0_final L1_nl_p5_s1_final; do
  [ -d "adapters/$AD" ] || continue
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --adapter adapters/$AD --mode answer \
    --passes 1 3 5 6 8 --tasks L1 --formats nl --depths 16 20 24 28 --n 100 \
    --max-batch 24 --tok-budget 48000 \
    --out results/p2/${AD}_deep.jsonl
done

# 2. Sliding-window >1024-token filler check on L1_nl_var_s0_final & s1_final
echo "=== [GPU0] >1024-token filler check ==="
for S in 0 1; do
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --adapter adapters/L1_nl_var_s${S}_final --mode answer \
    --passes 1 3 5 --tasks L1 --formats nl --depths 8 16 --filler 45 --n 100 \
    --max-batch 8 --tok-budget 32000 \
    --out results/p2/L1_nl_var_s${S}_filler45.jsonl
done

# 3. Inkling-2-Mini (production fixed P=3) cross-check on L1 & L2
echo "=== [GPU0] Inkling-2-Mini (production fixed P=3) cross-check ==="
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model mini --mode answer --passes 3 --tasks L1 --formats nl sym --depths 2 4 6 8 --n 150 \
  --max-batch 32 --tok-budget 48000 \
  --out results/p1/mini_L1_answer.jsonl
CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
  --model mini --mode answer --passes 3 --tasks L2 --formats sym --depths 2 3 4 --n 150 \
  --max-batch 32 --tok-budget 48000 \
  --out results/p1/mini_L2_answer.jsonl

echo "BOX1_RESUME_GPU0_DONE"
