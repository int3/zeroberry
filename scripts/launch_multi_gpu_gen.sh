#!/usr/bin/env bash
# Launch N parallel zero-prior CRN distillation data-generation workers across N GPUs
# (e.g. 8xH100 node). Each worker uses a strictly disjoint seed via train_seed_for(gen, worker).
#
# Usage:
#   NUM_GPUS=8 GEN=20 STATES_PER_GPU=250000 CKPT=artifacts/checkpoints/.../ckpt_best.pt \
#     OUT_DIR=artifacts/selfplay_data/sim_distill_h100_gen1 ./scripts/launch_multi_gpu_gen.sh
set -euo pipefail

NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L | wc -l)}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-1}"
GEN="${GEN:?Set GEN (disjoint training generation index)}"
STATES_PER_GPU="${STATES_PER_GPU:-250000}"
CKPT="${CKPT:?Set CKPT (path to zero-prior checkpoint)}"
AS_CKPT="${AS_CKPT:-}"
AS_EXTRA_CKPTS="${AS_EXTRA_CKPTS:-}"
AS_PROP_K="${AS_PROP_K:-48}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR (output shard directory)}"
TOP_K="${TOP_K:-8}"
NUM_WORLDS="${NUM_WORLDS:-16}"
SIM_BATCH="${SIM_BATCH:-8192}"
PARENT_BATCH="${PARENT_BATCH:-512}"
ENDGAME_4PLY="${ENDGAME_4PLY:-7}"
MIDGAME_PLIES="${MIDGAME_PLIES:-2}"
LATE_TERMINAL_BAG="${LATE_TERMINAL_BAG:--1}"
LATE_NUM_WORLDS="${LATE_NUM_WORLDS:-0}"
LATE_EG_SOFT_MS="${LATE_EG_SOFT_MS:-10}"
LATE_EG_HARD_MS="${LATE_EG_HARD_MS:-25}"
PEG_DIVERSE_BAG="${PEG_DIVERSE_BAG:--1}"
ROLLOUT_AS_K="${ROLLOUT_AS_K:-0}"
ACTOR_FOLLOW_TEACHER_PROB="${ACTOR_FOLLOW_TEACHER_PROB:-0.0}"
ENDGAME_BAG_THRESH="${ENDGAME_BAG_THRESH:-10}"
P_MIDGAME="${P_MIDGAME:-0.25}"
P_ENDGAME="${P_ENDGAME:-0.75}"
P_BAG0="${P_BAG0:-}"
PRESERVE_OPP_LEAVE="${PRESERVE_OPP_LEAVE:-0}"
CANDIDATE_MODE="${CANDIDATE_MODE:-neural_plus_explore}"
RANK_MODE="${RANK_MODE:-hybrid}"
COMPILE="${COMPILE:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-262144}"
PYTHON="${PYTHON:-.venv/bin/python}"

TOTAL_WORKERS=$(( NUM_GPUS * WORKERS_PER_GPU ))
STATES_PER_WORKER=$(( (STATES_PER_GPU + WORKERS_PER_GPU - 1) / WORKERS_PER_GPU ))
TOTAL_CPUS="$(nproc)"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-$(( TOTAL_CPUS / TOTAL_WORKERS ))}"
if [ "$THREADS_PER_WORKER" -lt 2 ]; then
  THREADS_PER_WORKER=2
fi

mkdir -p "$OUT_DIR" "artifacts/tmp"
echo "[multi_gpu_gen] Launching ${TOTAL_WORKERS} workers (${WORKERS_PER_GPU}/GPU x ${NUM_GPUS} GPUs) x ${STATES_PER_WORKER} states (total $((TOTAL_WORKERS * STATES_PER_WORKER)))"
echo "[multi_gpu_gen] ckpt=${CKPT} gen=${GEN} K=${TOP_K} R=${NUM_WORLDS} cand=${CANDIDATE_MODE} mid_plies=${MIDGAME_PLIES} late_term<=bag${LATE_TERMINAL_BAG} peg_div<=bag${PEG_DIVERSE_BAG} rollout_as_k=${ROLLOUT_AS_K} 4ply<=bag${ENDGAME_4PLY} follow_teacher=${ACTOR_FOLLOW_TEACHER_PROB} preserve_opp_leave=${PRESERVE_OPP_LEAVE} threads/worker=${THREADS_PER_WORKER}"

EXTRA_FLAGS=()
if [ "$PRESERVE_OPP_LEAVE" = "1" ]; then
  EXTRA_FLAGS+=(--preserve-opp-leave)
fi
if [ "$COMPILE" = "1" ]; then
  EXTRA_FLAGS+=(--compile)
fi
if [ -n "$P_BAG0" ]; then
  EXTRA_FLAGS+=(--p-bag0 "$P_BAG0")
fi
if [ -n "$AS_CKPT" ]; then
  EXTRA_FLAGS+=(--as-checkpoint "$AS_CKPT" --as-prop-k "$AS_PROP_K")
  if [ -n "$AS_EXTRA_CKPTS" ]; then
    read -r -a _AS_EXT_ARR <<< "$AS_EXTRA_CKPTS"
    EXTRA_FLAGS+=(--as-extra-checkpoints "${_AS_EXT_ARR[@]}")
  fi
fi

PIDS=()
for ((w = 0; w < TOTAL_WORKERS; w++)); do
  GPU_ID=$(( w / WORKERS_PER_GPU ))
  LOG="artifacts/tmp/gen_g${GEN}_w${w}.log"
  CPU_LO=$(( w * THREADS_PER_WORKER ))
  CPU_HI=$(( CPU_LO + THREADS_PER_WORKER - 1 ))
  TASKSET_PREFIX=()
  if command -v taskset >/dev/null 2>&1 && [ "$CPU_HI" -lt "$TOTAL_CPUS" ]; then
    TASKSET_PREFIX=(taskset -c "${CPU_LO}-${CPU_HI}")
  fi
  CUDA_VISIBLE_DEVICES="$GPU_ID" \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "${TASKSET_PREFIX[@]}" "$PYTHON" scripts/generate_sim_distill.py \
    --checkpoint "$CKPT" \
    --out-dir "$OUT_DIR" \
    --gen "$GEN" --worker "$w" \
    --states "$STATES_PER_WORKER" \
    --top-k "$TOP_K" --num-worlds "$NUM_WORLDS" \
    --sim-batch-size "$SIM_BATCH" --parent-batch-size "$PARENT_BATCH" \
    --num-threads "$THREADS_PER_WORKER" \
    --chunk-size "$CHUNK_SIZE" \
    --shard-size 50000 \
    --rank-mode "$RANK_MODE" --hybrid-bag-threshold 21 \
    --p-midgame "$P_MIDGAME" \
    --p-endgame "$P_ENDGAME" \
    --endgame-bag-thresh "$ENDGAME_BAG_THRESH" \
    --endgame-4ply-bag-thresh "$ENDGAME_4PLY" \
    --midgame-plies "$MIDGAME_PLIES" \
    --late-terminal-bag-thresh "$LATE_TERMINAL_BAG" \
    --late-num-worlds "$LATE_NUM_WORLDS" \
    --late-eg-soft-ms "$LATE_EG_SOFT_MS" \
    --late-eg-hard-ms "$LATE_EG_HARD_MS" \
    --peg-diverse-bag-thresh "$PEG_DIVERSE_BAG" \
    --rollout-as-k "$ROLLOUT_AS_K" \
    --actor-follow-teacher-prob "$ACTOR_FOLLOW_TEACHER_PROB" \
    --candidate-mode "$CANDIDATE_MODE" \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
    --log-every "${LOG_EVERY:-10000}" \
    > "$LOG" 2>&1 &
  PIDS+=($!)
  echo "  worker $w (GPU ${GPU_ID}, CPUs ${CPU_LO}-${CPU_HI}) -> PID ${PIDS[-1]} (log: $LOG)"
done

FAIL=0
for ((w = 0; w < TOTAL_WORKERS; w++)); do
  if ! wait "${PIDS[$w]}"; then
    echo "[ERROR] worker $w (PID ${PIDS[$w]}) failed! Tail of artifacts/tmp/gen_g${GEN}_w${w}.log:"
    tail -n 20 "artifacts/tmp/gen_g${GEN}_w${w}.log" || true
    FAIL=1
  else
    echo "[OK] worker $w finished."
  fi
done
exit "$FAIL"
