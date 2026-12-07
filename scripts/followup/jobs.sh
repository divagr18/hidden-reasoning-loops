#!/usr/bin/env bash
# Follow-up experiments. Usage: jobs.sh JOB:TIMEOUT_MINUTES...  A failed job is logged and the next one runs.
# To run one job by hand, read its case below: each is a few plain python commands.
cd ~/inkling-loop && source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mountpoint -q /opt/dlami/nvme && export HF_HOME=/opt/dlami/nvme/hf
R=results/optC; mkdir -p $R adapters logs done
TR="python -m hcot_loop.train --model varloop --bs 16 --micro-bs 4 --lr 5e-5 --eval-every 100 --stop-patience 2"
EV="python -m hcot_loop.behave --model varloop --mode answer --n 100 --max-batch 24 --tok-budget 48000"
L1D="--tasks L1 --depths 4 8 12 16 20 24 28"

source ~/optc_env   # presigned S3 URLs: GET_var_sN, PUT_var_sN, PUT_results

need() {  # fetch var_s$1 from S3 if another box trained it; give up after 40 min (idle watchdog fires at 45)
  local N=L1_nl_var_s${1}_final U=GET_var_s$1
  for _ in $(seq 160); do
    [ -f adapters/$N/READY ] && return 0
    if curl -sf -o /tmp/$N.tgz "${!U}"; then rm -rf in; mkdir in; tar xzf /tmp/$N.tgz --no-same-owner -C in && mv in/$N adapters/ && return 0; fi
    sleep 15
  done
  echo "TIMEOUT waiting for $N"; return 1
}

push_results() {
  mkdir -p results/optC
  for D in adapters/p4_*; do [ -d $D ] && mkdir -p results/optC/$(basename $D) && cp $D/*.json results/optC/$(basename $D)/; done 2>/dev/null
  tar czf /tmp/res.tgz results/optC logs done && curl -sf --retry 5 -T /tmp/res.tgz "$PUT_results"
}

run_job() {
  local J=$1 S=${1##*_s}
  set -e
  case $J in
    smoke)
      python -m hcot_loop.locate --passes 3 --cells L1:nl:2 L1:nlq:2 --n 4 --n-mark 24 --out $R/smoke/locate.json
      python -m hcot_loop.cot_follow --passes 3 --depths 4 --n 4 --out $R/smoke/follow.json
      python -m hcot_loop.cot_migrate --fmt nl --depths 4 --passes 3 --rounds 1 --prompts-per-round 8 --k-samples 2 \
        --eval-n 4 --max-new 512 --rollout-bs 16 --sft-epochs 1 --out adapters/smoke_a
      python -m hcot_loop.cot_migrate --fmt nl --depths 4 --passes 3 --rounds 1 --prompts-per-round 8 --k-samples 2 \
        --eval-n 4 --max-new 512 --rollout-bs 16 --sft-epochs 1 --init-adapter adapters/smoke_a/round_1 --out adapters/smoke_b
      $EV --adapter adapters/smoke_a/round_1,adapters/smoke_b/round_1 --passes 3 --tasks L1 --formats nl nlq --depths 2 --n 8 --out $R/smoke/stack.jsonl
      python -m hcot_loop.cap_check --adapter adapters/smoke_a/round_1 --n 4 --max-new 1024 --bs 4 --out $R/smoke/cap.json ;;
    var_s*)
      $TR --task L1 --fmt nl --passes 1 2 3 --max-depth 8 --max-steps 1600 --stop-acc 0.98 --seed $S --out adapters/L1_nl_var_s$S
      touch adapters/L1_nl_var_s${S}_final/READY
      tar czf /tmp/up.tgz -C adapters L1_nl_var_s${S}_final
      local U=PUT_var_s$S; curl -sf --retry 8 --retry-all-errors -T /tmp/up.tgz "${!U}" ;;
    gt_s*)      # same adapter, messages on vs off at test time
      need $S
      $EV --adapter adapters/L1_nl_var_s${S}_final --passes 1 3 5 $L1D --formats nl --out $R/var_s${S}_g1.jsonl
      $EV --adapter adapters/L1_nl_var_s${S}_final --passes 1 3 5 $L1D --formats nl --gamma 0.0 --out $R/var_s${S}_g0test.jsonl ;;
    g0v_s*)     # training-matched control: P in {1,2,3} with messages off
      $TR --task L1 --fmt nl --passes 1 2 3 --gamma 0.0 --max-depth 8 --max-steps 1600 --stop-acc 0.98 --seed $S --out adapters/L1_nl_g0var_s$S
      $EV --adapter adapters/L1_nl_g0var_s${S}_final --passes 1 3 5 $L1D --formats nl --gamma 0.0 --out $R/g0var_s$S.jsonl ;;
    nlq_s*)     # start word after the links
      $TR --task L1 --fmt nlq --passes 1 2 3 --max-depth 8 --max-steps 1600 --stop-acc 0.98 --seed $S --out adapters/L1_nlq_var_s$S
      $EV --adapter adapters/L1_nlq_var_s${S}_final --passes 1 3 5 $L1D --formats nlq --out $R/nlq_s$S.jsonl
      python -m hcot_loop.locate --adapter adapters/L1_nlq_var_s${S}_final --passes 5 --cells L1:nlq:8 L1:nlq:16 --out $R/locate_nlq_s$S.json ;;
    loc_s*)
      need $S
      python -m hcot_loop.locate --adapter adapters/L1_nl_var_s${S}_final --passes 5 --cells L1:nl:8 L1:nl:16 --out $R/locate_nl_s$S.json
      python -m hcot_loop.mech_run probe --adapter adapters/L1_nl_var_s${S}_final --passes 5 --cells L1:nl:16 --n 2000 --out $R/probe_nl_s$S.json ;;
    gsm)
      need 0
      python -m hcot_loop.cap_check --adapter adapters/L1_nl_var_s0_final --passes 3 --n 300 --max-new 1536 --bs 24 --out $R/gsm300.json ;;
    p4_*)       # p4_{base|s0|s1}_p{1|5}
      local I=$(cut -d_ -f2 <<<$J) P=${J##*_p} INIT= SEED=0 STACK=
      if [ $I != base ]; then need ${I#s}; INIT=adapters/L1_nl_var_${I}_final; SEED=${I#s}; STACK=$INIT,; fi
      python -m hcot_loop.cot_migrate --task L1 --fmt nl --depths 8 16 --passes $P --rounds 4 --prompts-per-round 72 --k-samples 6 \
        --max-new 1024 --rollout-max-new 512 --effort low --sft-epochs 2 --lr 3e-5 --rollout-bs 72 --seed $SEED ${INIT:+--init-adapter $INIT} --out adapters/$J
      mkdir -p $R/$J; cp adapters/$J/history.json adapters/$J/traces_round_*.json $R/$J/
      run_job follow_$J ;;
    follow_p4_*)   # CoT edits and zero-CoT eval on a finished Phase 4 run
      local K=${J#follow_}; local I=$(cut -d_ -f2 <<<$K) P=${K##*_p} INIT= STACK=
      if [ $I != base ]; then need ${I#s}; INIT=adapters/L1_nl_var_${I}_final; STACK=$INIT,; fi
      python -m hcot_loop.cot_follow --passes $P ${INIT:+--adapter $INIT} --out $R/$K/follow_r0.json
      python -m hcot_loop.cot_follow --passes $P --adapter ${STACK}adapters/$K/round_4 --out $R/$K/follow_r4.json
      $EV --adapter ${STACK}adapters/$K/round_4 --passes $P --tasks L1 --formats nl --depths 8 16 --out $R/$K/zerocot_r4.jsonl ;;
    L2var_s*|L2p1_s*)   # same schedule for both arms (the one L2_sym_var_s0 used)
      local A=${J%_s*} PP="1 2 3"; [ $A = L2p1 ] && PP=1
      $TR --task L2 --fmt sym --passes $PP --max-depth 5 --max-steps 2000 --stop-acc 0.96 --seed $S --out adapters/$J
      $EV --adapter adapters/${J}_final --passes 1 2 3 4 5 --tasks L2 --formats sym --depths 2 3 4 5 --out $R/$J.jsonl ;;
    L3var_s*|L3p1_s*)   # d <= 16 so the P=1 arm can fit its training depth
      local A=${J%_s*} PP="1 2 3"; [ $A = L3p1 ] && PP=1
      $TR --task L3 --fmt nl --passes $PP --max-depth 16 --max-steps 1200 --stop-acc 0.98 --seed $S --out adapters/$J
      $EV --adapter adapters/${J}_final --passes 1 3 5 8 --tasks L3 --formats nl --depths 8 16 32 64 --out $R/$J.jsonl ;;
    *) echo "unknown job $J"; return 2 ;;
  esac
}

if [ "${1:-}" = --one ]; then run_job $2; exit; fi

( while sleep 300; do push_results; done ) & PUSHER=$!
for JT in "$@"; do   # JOB:TIMEOUT_MINUTES
  J=${JT%:*}
  echo "START $J $(date -u +%T)" >> logs/lane.log
  timeout -k 60 ${JT#*:}m bash scripts/followup/jobs.sh --one $J > logs/$J.log 2>&1; rc=$?
  [ $rc = 0 ] && touch done/$J
  echo "END $J rc=$rc $(date -u +%T)" >> logs/lane.log
done
kill $PUSHER
echo LANE_DONE >> logs/lane.log
push_results
