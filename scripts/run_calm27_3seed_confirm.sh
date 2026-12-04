#!/usr/bin/env bash
# CALM-27 3-Seed Confirmation Batch Script (Colab-ready, resumable)
# Runs 6 x 100-update (204.8k steps) confirmation runs on utbm_hard_v2:
#   1) Ours (mappo_belief_shield.yaml)              : seed=0, seed=1
#   2) MAPPO-EntityAttn-GRU (mappo_entity_gru.yaml) : seed=0, seed=1
#   3) w/o Shield (mappo_wo_shield.yaml, lr=0.5)    : seed=0, seed=1
# Combined with archived s1000 runs -> 3-seed (s0, s1, s1000) mean +/- std.
# Each run auto-evaluates on utbm_hard_v2 (seed=2000, 100 ep) and
# zero-shot OOD utbm_trimmed_v2 (seed=0, 100 ep), persisting all artifacts
# directly to Google Drive (DRIVE_ROOT).

set -euo pipefail

DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/marl_runs/calm27_3seed_confirm}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-auto}"
THREADS="${THREADS:-2}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-204800}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-2048}"
EVAL_EPISODES="${EVAL_EPISODES:-100}"

ENV_HARD="configs/env/utbm_hard_v2.yaml"
ENV_OOD="configs/env/utbm_trimmed_v2.yaml"

mkdir -p "${DRIVE_ROOT}"

echo "======================================================================"
echo "[CALM-27 3-Seed Confirm] Start: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Git commit : $(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
echo "  DRIVE_ROOT : ${DRIVE_ROOT}"
echo "  Timesteps  : ${TOTAL_TIMESTEPS} (rollout=${ROLLOUT_STEPS}, 100 upd)"
echo "  Device     : ${DEVICE} | Threads: ${THREADS}"
echo "======================================================================"

run_one() {
  local run_name="$1"
  local algo_cfg="$2"
  local seed="$3"

  local run_dir="${DRIVE_ROOT}/${run_name}"
  local hard_json="${run_dir}/eval_hard_s2000_100ep.json"
  local ood_json="${run_dir}/eval_trimmed_s0_100ep.json"
  local best_ckpt="${run_dir}/best_model.pt"
  local latest_ckpt="${run_dir}/latest.pt"

  mkdir -p "${run_dir}"

  echo ""
  echo "----------------------------------------------------------------------"
  echo "[$(date '+%H:%M:%S')] Task: ${run_name} | algo=${algo_cfg} | seed=${seed}"
  echo "----------------------------------------------------------------------"

  # 1) Training (skip if Hard eval JSON already exists; auto-resume if latest.pt exists)
  if [[ -f "${hard_json}" ]]; then
    echo "[SKIP TRAIN] Found ${hard_json}; training already completed."
  else
    local resume_args=()
    if [[ -f "${latest_ckpt}" ]]; then
      echo "[RESUME] Found ${latest_ckpt}; resuming training from checkpoint..."
      resume_args=(--resume "${latest_ckpt}")
    fi

    "${PYTHON_BIN}" -u scripts/train.py \
      --env-config "${ENV_HARD}" \
      --algo-config "${algo_cfg}" \
      --seed "${seed}" \
      --split confirm \
      --total-timesteps "${TOTAL_TIMESTEPS}" \
      --rollout-steps "${ROLLOUT_STEPS}" \
      --eval-episodes "${EVAL_EPISODES}" \
      --backend libsumo \
      --device "${DEVICE}" \
      --threads "${THREADS}" \
      --run-dir "${run_dir}" \
      --log-lines \
      --no-progress \
      "${resume_args[@]}"
  fi

  if [[ ! -f "${best_ckpt}" ]]; then
    echo "[ERROR] Missing ${best_ckpt} after training ${run_name}!" >&2
    exit 1
  fi

  # 2) Held-out Hard evaluation (utbm_hard_v2, seed=2000, 100 ep)
  if [[ -f "${hard_json}" ]]; then
    echo "[SKIP HARD EVAL] Found ${hard_json}."
  else
    echo "[$(date '+%H:%M:%S')] Evaluating ${run_name} on utbm_hard_v2 (seed=2000, 100 ep)..."
    "${PYTHON_BIN}" -u scripts/run_baseline.py \
      --env-config "${ENV_HARD}" \
      --policy checkpoint \
      --checkpoint "${best_ckpt}" \
      --episodes 100 \
      --seed 2000 \
      --split confirm \
      --backend libsumo \
      --output-json "${hard_json}" \
      --no-progress
  fi

  # 3) Zero-shot OOD evaluation (utbm_trimmed_v2, seed=0, 100 ep)
  if [[ -f "${ood_json}" ]]; then
    echo "[SKIP OOD EVAL] Found ${ood_json}."
  else
    echo "[$(date '+%H:%M:%S')] Evaluating ${run_name} on zero-shot OOD utbm_trimmed_v2 (seed=0, 100 ep)..."
    "${PYTHON_BIN}" -u scripts/run_baseline.py \
      --env-config "${ENV_OOD}" \
      --policy checkpoint \
      --checkpoint "${best_ckpt}" \
      --episodes 100 \
      --seed 0 \
      --split confirm \
      --backend libsumo \
      --output-json "${ood_json}" \
      --no-progress
  fi

  echo "[DONE] ${run_name} -> ${run_dir}"
}

# === 6 Confirmation Runs (100 upd / 204.8k steps each) ===
run_one "ours_s0"                        "configs/algo/mappo_belief_shield.yaml" 0
run_one "ours_s1"                        "configs/algo/mappo_belief_shield.yaml" 1
run_one "baseline_mappo_entity_gru_s0"   "configs/algo/mappo_entity_gru.yaml"    0
run_one "baseline_mappo_entity_gru_s1"   "configs/algo/mappo_entity_gru.yaml"    1
run_one "ablation_mappo_wo_shield_s0"    "configs/algo/mappo_wo_shield.yaml"     0
run_one "ablation_mappo_wo_shield_s1"    "configs/algo/mappo_wo_shield.yaml"     1

echo ""
echo "======================================================================"
echo "[ALL 6 CALM-27 CONFIRMATION RUNS DONE] $(date '+%Y-%m-%d %H:%M:%S')"
echo "Artifacts archived in: ${DRIVE_ROOT}"
echo "======================================================================"
