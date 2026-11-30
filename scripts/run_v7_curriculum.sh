#!/usr/bin/env bash
# Stage 3 v7 curriculum launcher (CPU-bound libsumo, --threads 2, Easy -> Medium -> Hard).
# Usage:
#   bash scripts/run_v7_curriculum.sh            # runs seeds 0 1 2 in parallel (recommended on 8-16 vCPU)
#   bash scripts/run_v7_curriculum.sh 0          # runs seed 0 only
#   DRY_RUN=1 bash scripts/run_v7_curriculum.sh  # prints commands without executing
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
ALGO_CFG="${ALGO_CFG:-configs/algo/mappo_belief_shield.yaml}"
THREADS="${THREADS:-2}"
EASY_STEPS="${EASY_STEPS:-245760}"     # 120 updates * 2048
MED_STEPS="${MED_STEPS:-368640}"       # 180 updates * 2048
HARD_STEPS="${HARD_STEPS:-1024000}"    # 500 updates * 2048 (1M+)
EVAL_EPISODES="${EVAL_EPISODES:-100}"
DRY_RUN="${DRY_RUN:-0}"

export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"

# Verify SUMO / libsumo is pinned to 1.28.0
if [[ "$DRY_RUN" != "1" ]]; then
  "$PYTHON_BIN" - <<'PY'
import libsumo
ver = getattr(libsumo, "__version__", "")
if not str(ver).startswith("1.28.0"):
    raise SystemExit(f"[FATAL] Expected libsumo 1.28.0, got {ver!r}")
print(f"[OK] libsumo version = {ver}")
PY
fi

pick_ckpt() {
  local dir="$1"
  if [[ -f "$dir/best_model.pt" ]]; then
    echo "$dir/best_model.pt"
  elif [[ -f "$dir/latest.pt" ]]; then
    echo "[WARN] $dir/best_model.pt missing; falling back to latest.pt" >&2
    echo "$dir/latest.pt"
  else
    echo "[FATAL] No checkpoint found in $dir" >&2
    return 1
  fi
}

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] $*"
  else
    "$@"
  fi
}

run_one_seed() {
  local seed="$1"
  local easy_dir="outputs/runs/ours_utbm_easy_v2_s${seed}_v7"
  local med_dir="outputs/runs/ours_utbm_medium_v2_s${seed}_v7"
  local hard_dir="outputs/runs/ours_utbm_hard_v2_s${seed}_v7"
  local log_dir="outputs/runs/v7_logs"
  mkdir -p "$log_dir"

  echo "=== [seed=${seed}] Stage 1/3: Easy (${EASY_STEPS} steps) -> ${easy_dir} ==="
  run_cmd "$PYTHON_BIN" scripts/train.py \
    --env-config configs/env/utbm_easy_v2.yaml \
    --algo-config "$ALGO_CFG" \
    --backend libsumo \
    --device cpu \
    --threads "$THREADS" \
    --seed "$seed" \
    --total-timesteps "$EASY_STEPS" \
    --run-dir "$easy_dir" \
    --log-lines --no-progress

  local easy_ckpt
  if [[ "$DRY_RUN" == "1" ]]; then
    easy_ckpt="${easy_dir}/best_model.pt"
  else
    easy_ckpt="$(pick_ckpt "$easy_dir")"
  fi

  echo "=== [seed=${seed}] Stage 2/3: Medium (${MED_STEPS} steps, init=${easy_ckpt}) -> ${med_dir} ==="
  run_cmd "$PYTHON_BIN" scripts/train.py \
    --env-config configs/env/utbm_medium_v2.yaml \
    --algo-config "$ALGO_CFG" \
    --backend libsumo \
    --device cpu \
    --threads "$THREADS" \
    --seed "$seed" \
    --total-timesteps "$MED_STEPS" \
    --init-weights "$easy_ckpt" \
    --run-dir "$med_dir" \
    --log-lines --no-progress

  local med_ckpt
  if [[ "$DRY_RUN" == "1" ]]; then
    med_ckpt="${med_dir}/best_model.pt"
  else
    med_ckpt="$(pick_ckpt "$med_dir")"
  fi

  echo "=== [seed=${seed}] Stage 3/3: Hard (${HARD_STEPS} steps, init=${med_ckpt}) -> ${hard_dir} ==="
  run_cmd "$PYTHON_BIN" scripts/train.py \
    --env-config configs/env/utbm_hard_v2.yaml \
    --algo-config "$ALGO_CFG" \
    --backend libsumo \
    --device cpu \
    --threads "$THREADS" \
    --seed "$seed" \
    --total-timesteps "$HARD_STEPS" \
    --init-weights "$med_ckpt" \
    --run-dir "$hard_dir" \
    --log-lines --no-progress

  for ckpt_tag in best_model latest; do
    local ckpt_path="${hard_dir}/${ckpt_tag}.pt"
    if [[ "$DRY_RUN" == "1" || -f "$ckpt_path" ]]; then
      echo "=== [seed=${seed}] Official ${EVAL_EPISODES}-ep Eval (${ckpt_tag}) ==="
      run_cmd "$PYTHON_BIN" scripts/run_baseline.py \
        --env-config configs/env/utbm_hard_v2.yaml \
        --backend libsumo \
        --policy checkpoint \
        --checkpoint "$ckpt_path" \
        --episodes "$EVAL_EPISODES" \
        --seed 0 \
        --no-progress \
        --output-json "outputs/runs/v7_s${seed}_${ckpt_tag}_hard_${EVAL_EPISODES}ep.json"
    fi
  done
}

if [[ "$#" -gt 0 ]]; then
  SEEDS=("$@")
else
  SEEDS=(0 1 2)
fi

if [[ "${#SEEDS[@]}" -eq 1 || "$DRY_RUN" == "1" ]]; then
  for s in "${SEEDS[@]}"; do
    run_one_seed "$s"
  done
else
  mkdir -p outputs/runs/v7_logs
  pids=()
  for s in "${SEEDS[@]}"; do
    run_one_seed "$s" > "outputs/runs/v7_logs/seed_${s}.log" 2>&1 &
    pids+=($!)
    echo "Started seed=${s} (pid=${pids[-1]}, log=outputs/runs/v7_logs/seed_${s}.log)"
  done
  fail=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done
  exit "$fail"
fi
