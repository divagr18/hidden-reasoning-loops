#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p2 results/p3 results/p3_base logs

# 1. Complete 5-seed L1:nl for P=1 (s2..s4) and P=3 (s2..s4), eval all the way to d=28!
for S in 2 3 4; do
  echo "=== [GPU1] L1:nl fixed P=1 seed=$S ==="
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.train \
    --model varloop --task L1 --fmt nl --passes 1 \
    --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
    --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
    --out adapters/L1_nl_p1_s${S}
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
    --model varloop --adapter adapters/L1_nl_p1_s${S}_final --mode answer \
    --passes 1 3 5 8 --tasks L1 --formats nl --depths 4 6 8 10 12 16 20 24 28 --n 100 \
    --max-batch 24 --tok-budget 48000 \
    --out results/p2/L1_nl_p1_s${S}_final.jsonl
done

for S in 2 3 4; do
  echo "=== [GPU1] L1:nl fixed P=3 seed=$S ==="
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.train \
    --model varloop --task L1 --fmt nl --passes 3 \
    --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
    --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
    --out adapters/L1_nl_p3_s${S}
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
    --model varloop --adapter adapters/L1_nl_p3_s${S}_final --mode answer \
    --passes 1 3 5 6 8 --tasks L1 --formats nl --depths 4 6 8 10 12 16 20 24 28 --n 100 \
    --max-batch 24 --tok-budget 48000 \
    --out results/p2/L1_nl_p3_s${S}_final.jsonl
done

# 2. Phase 3: Base model upgraded 4-way hop probe + body0-aligned scan
echo "=== [GPU1] Phase 3: Base 4-way hop probe + body0-aligned scan ==="
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
  --model varloop --passes 4 --cells L1:nl:4 --n 400 \
  --out results/p3_base/varloop_base_probe4way_p4.json
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run scan \
  --model varloop --passes 4 --cells L1:nl:4 --n 80 \
  --out results/p3_base/varloop_base_scan_aligned_p4.json

# 3. Phase 3: Fine-tuned L1_nl_var (3 seeds: s0, s1, s2!) at d=8 (in-dist) and d=16 (2x OOD)
echo "=== [GPU1] Phase 3: Fine-tuned L1_nl_var (3 seeds) ==="
for S in 0 1 2; do
  AD="adapters/L1_nl_var_s${S}_final"
  [ -d "$AD" ] || AD="adapters/L1_nl_var_s${S}"
  [ -d "$AD" ] || continue
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run matrix \
    --model varloop --adapter "$AD" --passes 5 --cells L1:nl:8 L1:nl:16 --n 80 \
    --out results/p3/matrix_L1_var_s${S}_p5.json
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
    --model varloop --adapter "$AD" --passes 5 --cells L1:nl:8 L1:nl:16 --n 350 \
    --out results/p3/probe_L1_var_s${S}_p5.json
  if [ "$S" -eq 0 ] || [ "$S" -eq 1 ]; then
    CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run scan \
      --model varloop --adapter "$AD" --passes 5 --cells L1:nl:8 L1:nl:16 --n 30 \
      --out results/p3/scan_L1_var_s${S}_p5.json
  fi
done

# 4. Phase 3: Explain the P=1->P=3/5 zero-shot jump on L1_nl_p1_s0!
echo "=== [GPU1] Phase 3: P=1-trained model run at P=3 on d=8 & d=16 ==="
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run matrix \
  --model varloop --adapter adapters/L1_nl_p1_s0_final --passes 3 --cells L1:nl:8 L1:nl:16 --n 80 \
  --out results/p3/matrix_L1_p1trained_at_p3_s0.json
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
  --model varloop --adapter adapters/L1_nl_p1_s0_final --passes 3 --cells L1:nl:16 --n 350 \
  --out results/p3/probe_L1_p1trained_at_p3_s0.json
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run scan \
  --model varloop --adapter adapters/L1_nl_p1_s0_final --passes 3 --cells L1:nl:16 --n 30 \
  --out results/p3/scan_L1_p1trained_at_p3_s0.json

echo "BOX1_GPU1_ALL_DONE"
