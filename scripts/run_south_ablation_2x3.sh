#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=src

PY="${PYTHON_BIN:-python}"
ENV_CFG="${ENV_CFG:-configs/env/south_7a.yaml}"
OUT_ROOT="${OUT_ROOT:-outputs/runs/south_av_cyc10_ablation}"

ARMS=(
  "mappo_egru"
  "mappo_shield"
  "mappo_lag"
  "mappo_egru_shield"
  "mappo_egru_lag"
  "mappo_shield_lag"
)

mkdir -p "$OUT_ROOT"

for arm in "${ARMS[@]}"; do
  ALGO_CFG="configs/algo/ablation_south_av_cyc/${arm}.yaml"
  RUN_DIR="${OUT_ROOT}/${arm}_s0"
  if [[ -f "${RUN_DIR}/eval_s2000_100ep.json" ]]; then
    echo "=== Skipping ${arm} (already evaluated) ==="
    continue
  fi
  echo "=========================================="
  echo "=== Training Ablation: ${arm} (614,400 steps, seed=0) ==="
  echo "=========================================="
  $PY scripts/train.py \
    --algo-config "$ALGO_CFG" \
    --env-config "$ENV_CFG" \
    --seed 0 --split confirm \
    --total-timesteps 614400 --rollout-steps 2048 --num-envs 8 \
    --eval-interval 30 --eval-episodes 100 --eval-workers 8 \
    --backend libsumo --run-dir "$RUN_DIR" --overwrite-run-dir --log-lines --no-progress \
    2>&1 | tee "${RUN_DIR}.tmp.log"
  mv "${RUN_DIR}.tmp.log" "${RUN_DIR}/train.log"

  echo "=== Final 100-ep Test Eval: ${arm} (seed=2000) ==="
  $PY scripts/run_baseline.py \
    --policy checkpoint --checkpoint "${RUN_DIR}/best_model.pt" \
    --env-config "$ENV_CFG" \
    --episodes 100 --seed 2000 --num-workers 8 --backend libsumo --no-progress \
    --output-json "${RUN_DIR}/eval_s2000_100ep.json"
done

echo "=== ALL 6 REMAINING 2^3 ABLATION ARMS COMPLETE ==="
