#!/usr/bin/env bash
set -euo pipefail
cd ~/inkling-loop
source .venv/bin/activate
mkdir -p adapters results/p2_L2 results/p3_L2 logs

# Box 2 (1x Blackwell 96 GB): P-complete L2:sym (shuffled nonlinear Boolean DAG, {NAND,NOR,XOR,XNOR})
# max_depth=5 (curriculum 2->3->4->5), eval d=2,3,4,5,6,8,10,12
(
  set -euo pipefail
  for S in 0 1 2; do
    echo "=== L2:sym varloop P={1,2,3} seed=$S ==="
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
      --model varloop --task L2 --fmt sym --passes 1 2 3 \
      --max-depth 5 --max-steps 2000 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.96 --stop-patience 2 --seed $S \
      --out adapters/L2_sym_var_s${S}
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L2_sym_var_s${S}_final --mode answer \
      --passes 1 2 3 4 5 6 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 10 12 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2_L2/L2_sym_var_s${S}_final.jsonl
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L2_sym_var_s${S} --mode answer \
      --passes 1 2 3 4 5 6 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 10 12 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2_L2/L2_sym_var_s${S}_best.jsonl
  done

  for S in 0 1 2; do
    echo "=== L2:sym fixed P=1 seed=$S ==="
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
      --model varloop --task L2 --fmt sym --passes 1 \
      --max-depth 5 --max-steps 2000 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.96 --stop-patience 2 --seed $S \
      --out adapters/L2_sym_p1_s${S}
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L2_sym_p1_s${S}_final --mode answer \
      --passes 1 3 5 --tasks L2 --formats sym --depths 2 3 4 5 6 8 10 12 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2_L2/L2_sym_p1_s${S}_final.jsonl
  done

  for S in 0 1 2; do
    echo "=== L2:sym fixed P=3 seed=$S ==="
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.train \
      --model varloop --task L2 --fmt sym --passes 3 \
      --max-depth 5 --max-steps 2000 --bs 16 --micro-bs 4 --lr 5e-5 \
      --eval-every 100 --stop-acc 0.96 --stop-patience 2 --seed $S \
      --out adapters/L2_sym_p3_s${S}
    CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.behave \
      --model varloop --adapter adapters/L2_sym_p3_s${S}_final --mode answer \
      --passes 1 3 5 8 --tasks L2 --formats sym --depths 2 3 4 5 6 8 10 12 --n 100 \
      --max-batch 24 --tok-budget 48000 \
      --out results/p2_L2/L2_sym_p3_s${S}_final.jsonl
  done

  # Phase 3 mechanism on L2_sym_var_s0_final (matrix + layer-wise probe)
  echo "=== Phase 3 L2 mechanism ==="
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run matrix \
    --model varloop --adapter adapters/L2_sym_var_s0_final --passes 5 --cells L2:sym:5 L2:sym:8 --n 80 \
    --out results/p3_L2/matrix_L2_var_s0_p5.json
  CUDA_VISIBLE_DEVICES=0 python -m hcot_loop.mech_run probe \
    --model varloop --adapter adapters/L2_sym_var_s0_final --passes 5 --cells L2:sym:5 L2:sym:8 --n 350 \
    --out results/p3_L2/probe_L2_var_s0_p5.json

  echo "BOX2_L2_DONE"
) > logs/box2_L2.log 2>&1 &
echo "Box2 L2 started: PID=$!"
