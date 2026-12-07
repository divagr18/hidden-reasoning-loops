#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p results/p3_base logs

# 1. Base-model zero-shot 2x2 causal matrix on L1:nl d=2 and d=4 at P=4
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run matrix \
  --model varloop --passes 4 --cells L1:nl:2 L1:nl:4 --n 80 \
  --out results/p3_base/varloop_base_matrix_p4.json

# 2. Base-model zero-shot Pass x Hop linear probe on L1:nl d=4 at P=4
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run probe \
  --model varloop --passes 4 --cells L1:nl:4 --n 400 \
  --out results/p3_base/varloop_base_probe_p4.json

# 3. Base-model zero-shot causal (pass, layer, channel) scan on L1:nl d=4 at P=4
CUDA_VISIBLE_DEVICES=1 python -m hcot_loop.mech_run scan \
  --model varloop --passes 4 --cells L1:nl:4 --n 80 \
  --out results/p3_base/varloop_base_scan_p4.json

echo "BASE MECHANISM COMPLETE"
