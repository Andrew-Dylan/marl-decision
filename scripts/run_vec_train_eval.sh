#!/usr/bin/env bash
# One-stop multi-process training, testing & evaluation runner (vec-env branch).
#
# Usage:
#   conda activate sumo
#   bash scripts/run_vec_train_eval.sh test      # Run full unittest suite (97 tests)
#   bash scripts/run_vec_train_eval.sh baseline  # Eval Occluded-IDM baseline (Hard + OOD, 100 ep)
#   bash scripts/run_vec_train_eval.sh train     # Train RL policy with --num-envs (auto-resumes)
#   bash scripts/run_vec_train_eval.sh eval      # Eval trained best_model.pt (Hard + OOD, 100 ep)
#   bash scripts/run_vec_train_eval.sh all       # Run test -> train -> eval in order (default)
#
# Common overrides (via env vars):
#   NUM_ENVS=8 EVAL_WORKERS=8 DEVICE=cuda THREADS=1   # 6-12 thread CPU + GPU (default)
#   NUM_ENVS=12 EVAL_WORKERS=12 DEVICE=cpu THREADS=4  # 16-core CPU-only server
#   SEED=1000 SPLIT=screening                         # Screening (seeds 1000..1002)
#   SEED=0 SPLIT=confirm                              # Confirmation (seeds 0..2)
#   TOTAL_TIMESTEPS=204800 EPISODES=100               # Training steps & eval episodes
#   DRY_RUN=1 bash scripts/run_vec_train_eval.sh all  # Preview commands without running

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

MODE="${1:-all}"
PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_ENVS="${NUM_ENVS:-8}"
EVAL_WORKERS="${EVAL_WORKERS:-${NUM_ENVS}}"
DEVICE="${DEVICE:-auto}"
THREADS="${THREADS:-1}"
SEED="${SEED:-1000}"
SPLIT="${SPLIT:-screening}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-204800}"
EPISODES="${EPISODES:-100}"
ALGO_CFG="${ALGO_CFG:-configs/algo/mappo_belief_shield.yaml}"
ENV_HARD="${ENV_HARD:-configs/env/utbm_hard_v2.yaml}"
ENV_OOD="${ENV_OOD:-configs/env/utbm_trimmed_v2.yaml}"
RUN_DIR="${RUN_DIR:-outputs/runs/vec_ours_s${SEED}}"
DRY_RUN="${DRY_RUN:-0}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${PYTHONPATH:-}"

usage() {
  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
}

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" != "1" ]]; then
    "$@"
  fi
}

check_env() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  if ! "${PYTHON_BIN}" -c "import libsumo, torch" >/dev/null 2>&1; then
    echo "[ERROR] Cannot import libsumo/torch from '${PYTHON_BIN}'. Please run: conda activate sumo" >&2
    exit 1
  fi
}

do_test() {
  echo "=== [1/3] Running full unit test suite ==="
  run_cmd "${PYTHON_BIN}" -m unittest discover -s tests -v
}

do_baseline() {
  local out_dir="outputs/runs/baselines_vec"
  mkdir -p "${out_dir}"
  echo "=== Evaluating Occluded-IDM baseline (Hard ${EPISODES}ep + OOD ${EPISODES}ep, x${EVAL_WORKERS}) ==="
  run_cmd "${PYTHON_BIN}" scripts/run_baseline.py \
    --env-config "${ENV_HARD}" \
    --policy occluded_idm \
    --backend libsumo \
    --episodes "${EPISODES}" \
    --seed 2000 \
    --num-workers "${EVAL_WORKERS}" \
    --output-json "${out_dir}/occluded_idm_hard_s2000_${EPISODES}ep.json"

  run_cmd "${PYTHON_BIN}" scripts/run_baseline.py \
    --env-config "${ENV_OOD}" \
    --policy occluded_idm \
    --backend libsumo \
    --episodes "${EPISODES}" \
    --seed 0 \
    --num-workers "${EVAL_WORKERS}" \
    --output-json "${out_dir}/occluded_idm_trimmed_s0_${EPISODES}ep.json"
}

do_train() {
  echo "=== [2/3] Training RL policy -> ${RUN_DIR} (num_envs=${NUM_ENVS}, eval_workers=${EVAL_WORKERS}, device=${DEVICE}, seed=${SEED}) ==="
  mkdir -p "${RUN_DIR}"
  local extra_args=()
  if [[ -n "${SPLIT}" ]]; then
    extra_args+=(--split "${SPLIT}")
  fi
  if [[ -f "${RUN_DIR}/latest.pt" ]]; then
    echo "[RESUME] Found ${RUN_DIR}/latest.pt; resuming training..."
    extra_args+=(--resume "${RUN_DIR}/latest.pt")
  fi

  run_cmd "${PYTHON_BIN}" -u scripts/train.py \
    --env-config "${ENV_HARD}" \
    --algo-config "${ALGO_CFG}" \
    --backend libsumo \
    --num-envs "${NUM_ENVS}" \
    --eval-workers "${EVAL_WORKERS}" \
    --device "${DEVICE}" \
    --threads "${THREADS}" \
    --seed "${SEED}" \
    --total-timesteps "${TOTAL_TIMESTEPS}" \
    --run-dir "${RUN_DIR}" \
    "${extra_args[@]}"
}

do_eval() {
  local ckpt="${RUN_DIR}/best_model.pt"
  if [[ "${DRY_RUN}" != "1" && ! -f "${ckpt}" ]]; then
    echo "[ERROR] Checkpoint not found: ${ckpt}" >&2
    echo "        Run training first: bash scripts/run_vec_train_eval.sh train" >&2
    exit 1
  fi

  echo "=== [3/3] Evaluating ${ckpt} (Hard ${EPISODES}ep + OOD ${EPISODES}ep, x${EVAL_WORKERS}) ==="
  run_cmd "${PYTHON_BIN}" scripts/run_baseline.py \
    --env-config "${ENV_HARD}" \
    --policy checkpoint \
    --checkpoint "${ckpt}" \
    --backend libsumo \
    --episodes "${EPISODES}" \
    --seed 2000 \
    --num-workers "${EVAL_WORKERS}" \
    --output-json "${RUN_DIR}/eval_hard_s2000_${EPISODES}ep.json"

  run_cmd "${PYTHON_BIN}" scripts/run_baseline.py \
    --env-config "${ENV_OOD}" \
    --policy checkpoint \
    --checkpoint "${ckpt}" \
    --backend libsumo \
    --episodes "${EPISODES}" \
    --seed 0 \
    --num-workers "${EVAL_WORKERS}" \
    --output-json "${RUN_DIR}/eval_trimmed_s0_${EPISODES}ep.json"
}

case "${MODE}" in
  -h|--help|help)
    usage
    ;;
  test)
    check_env
    do_test
    ;;
  baseline)
    check_env
    do_baseline
    ;;
  train)
    check_env
    do_train
    ;;
  eval)
    check_env
    do_eval
    ;;
  all)
    check_env
    do_test
    do_train
    do_eval
    ;;
  *)
    echo "[ERROR] Unknown mode: '${MODE}'" >&2
    usage
    exit 2
    ;;
esac
