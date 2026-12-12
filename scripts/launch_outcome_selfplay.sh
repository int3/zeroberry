#!/usr/bin/env bash
# Launch parallel 8-GPU x WPG real-outcome self-play with exact bag==0 endgame solving.
# Strictly disjoint seeds via train_seed_for(GEN, WORKER) (seed >= 1_000_000).
set -euo pipefail

CKPT="${CKPT:-artifacts/checkpoints/h100-r4-gen5-1.78M-asdistill/ckpt_best.pt}"
OUT_DIR="${OUT_DIR:-artifacts/selfplay_data/h100_r5_outcome_g5}"
GEN="${GEN:-30}"
NUM_GPUS="${NUM_GPUS:-8}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
GAMES_PER_WORKER="${GAMES_PER_WORKER:-62500}"
SAMPLES_PER_GAME="${SAMPLES_PER_GAME:-4}"
BATCH_SIZE="${BATCH_SIZE:-256}"
TOP_K="${TOP_K:-24}"
TOP_K_PROB="${TOP_K_PROB:-0.15}"
EPSILON="${EPSILON:-0.03}"
RANK_MODE="${RANK_MODE:-wp}"
EG_SOFT_MS="${EG_SOFT_MS:-12}"
EG_HARD_MS="${EG_HARD_MS:-30}"
EG_MARGIN="${EG_MARGIN:-120}"
LOG_DIR="${LOG_DIR:-artifacts/tmp/outcome_gen_${GEN}}"

mkdir -p "$OUT_DIR" "$LOG_DIR"

TOTAL_WORKERS=$(( NUM_GPUS * WORKERS_PER_GPU ))
TOTAL_CORES=$(nproc)
THREADS_PER_WORKER=$(( TOTAL_CORES / TOTAL_WORKERS ))
if (( THREADS_PER_WORKER < 2 )); then THREADS_PER_WORKER=2; fi
if (( THREADS_PER_WORKER > 14 )); then THREADS_PER_WORKER=14; fi

echo "Launching ${TOTAL_WORKERS} outcome self-play workers (${NUM_GPUS} GPUs x ${WORKERS_PER_GPU}, ${THREADS_PER_WORKER} threads/w)"
echo "  Target: ${TOTAL_WORKERS} x ${GAMES_PER_WORKER} games x ${SAMPLES_PER_GAME} samples = $(( TOTAL_WORKERS * GAMES_PER_WORKER * SAMPLES_PER_GAME )) real-outcome after-states"
echo "  Out:    ${OUT_DIR}"

PIDS=()
for ((g=0; g<NUM_GPUS; g++)); do
  # NUMA-aware pinning on 224-core 4-node 8xH100 (28 cores/GPU)
  GPU_BASE=$(( g * 28 ))
  for ((k=0; k<WORKERS_PER_GPU; k++)); do
    W=$(( g * WORKERS_PER_GPU + k ))
    LO=$(( GPU_BASE + k * THREADS_PER_WORKER ))
    HI=$(( LO + THREADS_PER_WORKER - 1 ))
    if (( HI >= TOTAL_CORES )); then HI=$(( TOTAL_CORES - 1 )); fi
    CUDA_VISIBLE_DEVICES="$g" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      taskset -c "${LO}-${HI}" .venv/bin/python scripts/generate_selfplay.py \
      --gen "$GEN" --worker "$W" --num-games "$GAMES_PER_WORKER" \
      --samples-per-game "$SAMPLES_PER_GAME" --out-dir "$OUT_DIR" \
      --checkpoint "$CKPT" --batch-size "$BATCH_SIZE" --num-threads "$THREADS_PER_WORKER" \
      --top-k "$TOP_K" --top-k-prob "$TOP_K_PROB" --epsilon "$EPSILON" \
      --exchange-boost 0.25 --random-opening-plies 1 --rank-mode "$RANK_MODE" \
      --endgame-solver --eg-exact-spread --eg-soft-ms "$EG_SOFT_MS" --eg-hard-ms "$EG_HARD_MS" --eg-margin "$EG_MARGIN" \
      --compile --log-every 25000 \
      > "${LOG_DIR}/w${W}.log" 2>&1 &
    PIDS+=($!)
  done
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then FAIL=1; fi
done
if (( FAIL != 0 )); then
  echo "ERROR: one or more workers failed! Check ${LOG_DIR}/"
  exit 1
fi
echo "All ${TOTAL_WORKERS} outcome self-play workers finished cleanly."
ls -lh "$OUT_DIR" | tail -n 10
