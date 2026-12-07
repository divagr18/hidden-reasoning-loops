#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p2 results/p3 results/p3_base logs

# GPU 0: L1:nl P=5 (micro-bs 2!), var s2..s4, gamma=0 s0..s1, and DEEP d=16,20,24,28 eval on all L1 adapters
(
  set -euo pipefail
  for S in 0 1; do
    echo "=== [GPU0] L1:nl fixed P=5 seed=$S (micro-bs 2) ==="
    if [ ! -f results/p2/L1_nl_p5_s${S}_best.jsonl ]; then
      CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
        --model varloop --task L1 --fmt nl --passes 5 \
        --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 2 --lr 5e-5 \
        --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
        --out adapters/L1_nl_p5_s${S}
      CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
        --model varloop --adapter adapters/L1_nl_p5_s${S}_final --mode answer \
        --passes 1 3 5 6 8 --tasks L1 --formats nl --depths 4 6 8 10 12 16 20 24 28 --n 100 \
        --max-batch 24 --tok-budget 48000 \
        --out results/p2/L1_nl_p5_s${S}_final.jsonl
    fi
  done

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

  # Smooth gamma=0 control at P=3 (2 seeds)
  for S in 0 1; do
    echo "=== [GPU0] L1:nl gamma=0 control P=3 seed=$S ==="
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
      --model varloop --task L1 --fmt nl --passes 3 --gamma 0.0 \
      --max-depth 8 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
      --out adapters/L1_nl_gamma0_s${S}
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L1_nl_gamma0_s${S}_final --mode answer \
      --passes 1 3 5 --gamma 0.0 --tasks L1 --formats nl --depths 4 6 8 10 12 16 20 24 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2/L1_nl_gamma0_s${S}_final.jsonl
  done

  # Deep d=20,24,28 frontier eval on Wave 1 checkpoints (s0, s1)
  echo "=== [GPU0] Deep d=20,24,28 frontier eval ==="
  for AD in L1_nl_var_s0_final L1_nl_var_s1_final; do
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/$AD --mode answer \
      --passes 1 2 3 4 5 6 8 --tasks L1 --formats nl --depths 16 20 24 28 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2/${AD}_deep.jsonl
  done
  for AD in L1_nl_p1_s0_final L1_nl_p1_s1_final L1_nl_p3_s0_final L1_nl_p3_s1_final; do
    [ -d "adapters/$AD" ] || continue
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/$AD --mode answer \
      --passes 1 3 5 6 8 --tasks L1 --formats nl --depths 16 20 24 28 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2/${AD}_deep.jsonl
  done

  # Sliding-window >1024-token filler check on L1_nl_var_s0_final
  echo "=== [GPU0] >1024-token filler check ==="
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
    --model varloop --adapter adapters/L1_nl_var_s0_final --mode answer \
    --passes 1 3 5 --tasks L1 --formats nl --depths 8 16 --filler 45 --n 100 \
    --max-batch 8 --tok-budget 32000 \
    --out results/p2/L1_nl_var_s0_filler45.jsonl

  echo "BOX1_GPU0_DONE"
) > logs/box1_gpu0.log 2>&1 &
PID0=$!

# GPU 1: L1:nl p1 s2..s4, p3 s2..s4, THEN full Phase 3 causal mechanism (matrix + scan + 4-way hop probe)
(
  set -euo pipefail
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

  echo "=== [GPU1] Phase 3: Base 4-way hop probe + body0-aligned scan ==="
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
    --model varloop --passes 4 --cells L1:nl:4 --n 400 \
    --out results/p3_base/varloop_base_probe4way_p4.json
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run scan \
    --model varloop --passes 4 --cells L1:nl:4 --n 80 \
    --out results/p3_base/varloop_base_scan_aligned_p4.json

  echo "=== [GPU1] Phase 3: Fine-tuned L1_nl_var (3 seeds!) at d=8 (in-dist) and d=16 (2x OOD) ==="
  for S in 0 1 2; do
    AD="adapters/L1_nl_var_s${S}_final"
    [ -d "$AD" ] || AD="adapters/L1_nl_var_s${S}"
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

  echo "=== [GPU1] Phase 3: Explain the P=1->P=3/5 zero-shot jump on L1_nl_p1_s0! ==="
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run matrix \
    --model varloop --adapter adapters/L1_nl_p1_s0_final --passes 3 --cells L1:nl:8 L1:nl:16 --n 80 \
    --out results/p3/matrix_L1_p1trained_at_p3_s0.json
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
    --model varloop --adapter adapters/L1_nl_p1_s0_final --passes 3 --cells L1:nl:16 --n 350 \
    --out results/p3/probe_L1_p1trained_at_p3_s0.json
  CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run scan \
    --model varloop --adapter adapters/L1_nl_p1_s0_final --passes 3 --cells L1:nl:16 --n 30 \
    --out results/p3/scan_L1_p1trained_at_p3_s0.json

  echo "BOX1_GPU1_DONE"
) > logs/box1_gpu1.log 2>&1 &
PID1=$!

echo "Box1 full suite started: GPU0=$PID0 GPU1=$PID1"
