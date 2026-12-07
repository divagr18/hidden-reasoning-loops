#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p4 results/p2_L3 logs

# Box 3 (1x Blackwell 96 GB): Phase 4 CoT migration (P=1 vs P=3 vs P=5) + Bridge L3:nl parity
(
  set -euo pipefail
  echo "=== Phase 4: CoT migration (length-penalized rejection-sampling SFT) ==="
  for P in 1 3 5; do
    echo "=== cot_migrate L1:nl P=$P ==="
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.cot_migrate \
      --model varloop --task L1 --fmt nl --depths 4 6 8 \
      --passes $P --rounds 4 --prompts-per-round 72 --k-samples 6 \
      --max-new 512 --effort low --sft-epochs 2 --lr 3e-5 --seed 0 \
      --out adapters/cot_migrate_L1_nl_p${P}_s0
    cp adapters/cot_migrate_L1_nl_p${P}_s0/history.json results/p4/cot_migrate_p${P}_s0.json
  done

  # Probe Round 4 checkpoints to check whether vanished CoT hops reappeared in the loop passes!
  for P in 3 5; do
    echo "=== Phase 4 probe on cot_migrate round_4 P=$P ==="
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run probe \
      --model varloop --adapter adapters/cot_migrate_L1_nl_p${P}_s0/round_4 \
      --passes $P --cells L1:nl:6 L1:nl:8 --n 300 \
      --out results/p4/probe_cot_migrate_p${P}_r4.json
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/cot_migrate_L1_nl_p${P}_s0/round_4 --mode answer \
      --passes 1 3 5 --tasks L1 --formats nl --depths 4 6 8 12 --n 100 \
      --out results/p4/ans_cot_migrate_p${P}_r4.jsonl
  done

  echo "=== Bridge L3:nl (Natural-Language Parity, max_depth=32 -> extrap 64, 128) ==="
  for S in 0 1; do
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
      --model varloop --task L3 --fmt nl --passes 1 2 3 \
      --max-depth 32 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
      --out adapters/L3_nl_var_s${S}
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L3_nl_var_s${S}_final --mode answer \
      --passes 1 2 3 4 5 6 8 --tasks L3 --formats nl --depths 8 16 32 64 128 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2_L3/L3_nl_var_s${S}_final.jsonl

    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
      --model varloop --task L3 --fmt nl --passes 1 \
      --max-depth 32 --max-steps 1600 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.98 --stop-patience 2 --seed $S \
      --out adapters/L3_nl_p1_s${S}
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L3_nl_p1_s${S}_final --mode answer \
      --passes 1 3 5 --tasks L3 --formats nl --depths 8 16 32 64 128 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2_L3/L3_nl_p1_s${S}_final.jsonl
  done

  echo "BOX3_P4_L3_DONE"
) > logs/box3_P4_L3.log 2>&1 &
echo "Box3 P4+L3 started: PID=$!"
