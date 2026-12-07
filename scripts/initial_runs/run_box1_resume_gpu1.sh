#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p results/p3 logs

# 1. Finish scan on L1_nl_var_s1_final (matrix & probe already done!)
echo "=== [GPU1] Phase 3: scan L1_nl_var_s1_final ==="
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run scan \
  --model varloop --adapter adapters/L1_nl_var_s1_final --passes 5 --cells L1:nl:8 L1:nl:16 --n 30 \
  --out results/p3/scan_L1_var_s1_p5.json

# 2. Seed 2 Phase 3 (matrix + probe) -> completes 3-seed Phase 3 causal replication!
echo "=== [GPU1] Phase 3: L1_nl_var_s2_final (3rd seed!) ==="
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run matrix \
  --model varloop --adapter adapters/L1_nl_var_s2_final --passes 5 --cells L1:nl:8 L1:nl:16 --n 80 \
  --out results/p3/matrix_L1_var_s2_p5.json
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
  --model varloop --adapter adapters/L1_nl_var_s2_final --passes 5 --cells L1:nl:8 L1:nl:16 --n 350 \
  --out results/p3/probe_L1_var_s2_p5.json

# 3. Explain the P=1-trained -> P=3 untouched-loop jump on L1_nl_p1_s0!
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

echo "BOX1_RESUME_GPU1_DONE"
