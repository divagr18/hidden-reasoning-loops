#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p4 results/p3 logs

echo "Waiting for BOX1_RESUME_GPU1_DONE..."
while ! grep -q "BOX1_RESUME_GPU1_DONE" logs/box1_resume_gpu1.log 2>/dev/null; do
  sleep 15
done
echo "GPU 1 Resume done -> starting Wave 3 (Phase 4 probes/traces + P=5 + GSM8K capability check)!"

# 1. Phase 4 Round 4 probes, answer-mode eval, and CoT trace dumps on recovered P=1 & P=3 Round 4 checkpoints
echo "=== [GPU1] Phase 4: Probe + answer-mode + CoT trace inspection on P=1 & P=3 round_4 ==="
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
  --model varloop --adapter adapters/cot_migrate_p3_r4 \
  --passes 3 --cells L1:nl:6 L1:nl:8 --n 300 \
  --out results/p4/probe_cot_migrate_p3_r4.json
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
  --model varloop --adapter adapters/cot_migrate_p1_r4 --mode answer \
  --passes 1 3 5 --tasks L1 --formats nl --depths 4 6 8 12 --n 100 \
  --out results/p4/ans_cot_migrate_p1_r4.jsonl
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
  --model varloop --adapter adapters/cot_migrate_p3_r4 --mode answer \
  --passes 1 3 5 --tasks L1 --formats nl --depths 4 6 8 12 --n 100 \
  --out results/p4/ans_cot_migrate_p3_r4.jsonl
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
  --model varloop --adapter adapters/cot_migrate_p1_r4 --mode cot --reasoning-effort low \
  --passes 1 --tasks L1 --formats nl --depths 4 6 8 --n 30 --max-new 512 \
  --out results/p4/traces_cot_migrate_p1_r4.jsonl
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
  --model varloop --adapter adapters/cot_migrate_p3_r4 --mode cot --reasoning-effort low \
  --passes 3 --tasks L1 --formats nl --depths 4 6 8 --n 30 --max-new 512 \
  --out results/p4/traces_cot_migrate_p3_r4.jsonl

# 2. General capability & KL-drift check (GSM8K + prose KL on base vs L1_nl_var_s0_final!)
echo "=== [GPU1] General capability sanity check (GSM8K + prose KL) ==="
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.cap_check \
  --model varloop --adapter adapters/L1_nl_var_s0_final --passes 3 --n 60 \
  --out results/p2/cap_check_L1_var_s0.json

# 3. Complete cot_migrate P=5 (4 rounds) + Round 4 probe, answer-mode, and trace dump!
echo "=== [GPU1] Phase 4: cot_migrate L1:nl P=5 (4 rounds) ==="
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.cot_migrate \
  --model varloop --task L1 --fmt nl --depths 4 6 8 \
  --passes 5 --rounds 4 --prompts-per-round 72 --k-samples 6 \
  --max-new 512 --effort low --sft-epochs 2 --lr 3e-5 --seed 0 \
  --out adapters/cot_migrate_L1_nl_p5_s0
cp adapters/cot_migrate_L1_nl_p5_s0/history.json results/p4/cot_migrate_p5_s0.json

CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
  --model varloop --adapter adapters/cot_migrate_L1_nl_p5_s0/round_4 \
  --passes 5 --cells L1:nl:6 L1:nl:8 --n 300 \
  --out results/p4/probe_cot_migrate_p5_r4.json
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
  --model varloop --adapter adapters/cot_migrate_L1_nl_p5_s0/round_4 --mode answer \
  --passes 1 3 5 --tasks L1 --formats nl --depths 4 6 8 12 --n 100 \
  --out results/p4/ans_cot_migrate_p5_r4.jsonl
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.behave \
  --model varloop --adapter adapters/cot_migrate_L1_nl_p5_s0/round_4 --mode cot --reasoning-effort low \
  --passes 5 --tasks L1 --formats nl --depths 4 6 8 --n 30 --max-new 512 \
  --out results/p4/traces_cot_migrate_p5_r4.jsonl

echo "BOX1_WAVE3_GPU1_DONE"
