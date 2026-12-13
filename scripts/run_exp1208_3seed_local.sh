#!/usr/bin/env bash
# Exp1208 Local 3-Seed Full Suite Runner (MacBook Pro multi-process libsumo, resumable)
#
# Runs unified 1206/v2 multi-seed experiments (6 RL methods x 3 seeds):
#   1) Ours (v2)              : configs/algo/mappo_belief_shield_v2.yaml (reuses local_1206_v2_s1000 -> 2 new runs)
#   2) w/o Belief (exp1208)   : configs/algo/exp1208_wo_belief.yaml      (3 runs)
#   3) w/o Shield (exp1208)   : configs/algo/exp1208_wo_shield.yaml      (3 runs, from-scratch)
#   4) Static Calib (exp1208) : configs/algo/exp1208_static_calib.yaml   (3 runs)
#   5) MAPPO-EntityAttn-GRU   : configs/algo/mappo_entity_gru.yaml       (3 runs)
#   6) IPPO                   : configs/algo/ippo.yaml                   (3 runs)
# Total: 17 new runs (~1.5 - 2.0 hours on 10-core Apple Silicon with NUM_ENVS=8)
#
# Usage:
#   bash scripts/run_exp1208_3seed_local.sh                # Run full 17-run suite (with caffeinate)
#   DRY_RUN=1 bash scripts/run_exp1208_3seed_local.sh      # Preview all commands without executing
#   SEEDS="0 1 2" bash scripts/run_exp1208_3seed_local.sh  # Run confirmation seeds (18 runs)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# Re-exec under caffeinate on macOS to prevent idle sleep during unattended 2-hour batch runs.
USE_CAFFEINATE="${USE_CAFFEINATE:-1}"
if [[ "${USE_CAFFEINATE}" == "1" && "${DRY_RUN:-0}" != "1" && -z "${IN_CAFFEINATE:-}" ]] && command -v caffeinate >/dev/null 2>&1; then
  export IN_CAFFEINATE=1
  exec caffeinate -i bash "$0" "$@"
fi

DEFAULT_PY="/opt/homebrew/Caskroom/miniforge/base/envs/sumo/bin/python"
if [[ -x "${DEFAULT_PY}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PY}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python}"
fi

EXP_TAG="${EXP_TAG:-exp1213_full_fix}"
OUT_ROOT="${OUT_ROOT:-outputs/runs/${EXP_TAG}}"
BASELINES_DIR="${BASELINES_DIR:-${OUT_ROOT}/baselines}"
SKIP_BASELINES="${SKIP_BASELINES:-0}"
REUSE_LOCAL_1206="${REUSE_LOCAL_1206:-0}"
ALLOW_STALE_REUSE="${ALLOW_STALE_REUSE:-0}"
LOCAL_1206_S1000="${LOCAL_1206_S1000:-outputs/runs/local_1206_v2_s1000}"

NUM_ENVS="${NUM_ENVS:-8}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"
DEVICE="${DEVICE:-cpu}"
THREADS="${THREADS:-1}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-204800}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-2048}"
EVAL_EPISODES="${EVAL_EPISODES:-100}"
SEEDS="${SEEDS:-1000 1001 1002}"
DRY_RUN="${DRY_RUN:-0}"

ENV_HARD="configs/env/utbm_hard_v2.yaml"
ENV_OOD="configs/env/utbm_trimmed_v2.yaml"

export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${PYTHONPATH:-}"

if [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${OUT_ROOT}"
fi

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" != "1" ]]; then
    "$@"
  fi
}

split_for_seed() {
  local s="$1"
  if [[ "${s}" == "0" || "${s}" == "1" || "${s}" == "2" ]]; then
    echo "confirm"
  elif [[ "${s}" == "1000" || "${s}" == "1001" || "${s}" == "1002" ]]; then
    echo "screening"
  else
    echo ""
  fi
}

maybe_reuse_ours_s1000() {
  local dst="${OUT_ROOT}/ours_s1000"
  if [[ "${REUSE_LOCAL_1206}" != "1" ]]; then
    return 0
  fi
  if [[ -f "${dst}/eval_hard_s2000_100ep.json" && -f "${dst}/eval_trimmed_s0_100ep.json" ]]; then
    return 0
  fi
  if [[ -f "${LOCAL_1206_S1000}/eval_hard_s2000_100ep.json" && -f "${LOCAL_1206_S1000}/eval_trimmed_s0_100ep.json" ]]; then
    echo "[REUSE] Linking completed ${LOCAL_1206_S1000} -> ${dst}"
    if [[ "${DRY_RUN}" != "1" ]]; then
      mkdir -p "${dst}"
      cp -n "${LOCAL_1206_S1000}/eval_hard_s2000_100ep.json" "${dst}/eval_hard_s2000_100ep.json"
      cp -n "${LOCAL_1206_S1000}/eval_trimmed_s0_100ep.json" "${dst}/eval_trimmed_s0_100ep.json"
      [[ -f "${LOCAL_1206_S1000}/best_model.pt" ]] && ln -sf "${REPO_ROOT}/${LOCAL_1206_S1000}/best_model.pt" "${dst}/best_model.pt"
      [[ -f "${LOCAL_1206_S1000}/resolved_config.json" ]] && cp -n "${LOCAL_1206_S1000}/resolved_config.json" "${dst}/resolved_config.json"
    fi
  fi
}

check_run_dir_version() {
  local run_dir="$1"
  local algo_cfg="$2"
  local seed="$3"
  "${PYTHON_BIN}" - "${run_dir}" "${ENV_HARD}" "${algo_cfg}" "${seed}" "${TOTAL_TIMESTEPS}" "${ROLLOUT_STEPS}" "${EVAL_EPISODES}" "${DEVICE}" "${ALLOW_STALE_REUSE}" <<'PY'
import sys
from pathlib import Path
from marl_decision.provenance import (
    get_git_provenance,
    resolve_train_experiment_configs,
    validate_run_dir_reuse,
)

run_dir, env_path, algo_path, seed_s, total_s, rollout_s, eval_ep_s, device_s, allow_s = sys.argv[1:10]
_, _, cfg_hash = resolve_train_experiment_configs(
    env_path,
    algo_path,
    total_timesteps=int(total_s),
    rollout_steps=int(rollout_s),
    eval_episodes=int(eval_ep_s),
    device=device_s,
)
git_info = get_git_provenance()
ok, reason = validate_run_dir_reuse(
    Path(run_dir),
    expected_git_commit=git_info["git_commit"],
    expected_config_hash=cfg_hash,
    expected_training_seed=int(seed_s),
    allow_stale_reuse=(allow_s == "1"),
)
if not ok:
    print(f"[ERROR] Refusing stale/unversioned reuse in {run_dir}: {reason}", file=sys.stderr)
    sys.exit(2)
PY
}

verify_eval_file() {
  local eval_json="$1"
  local best_ckpt="$2"
  local eval_seed="$3"
  local train_seed="$4"
  local env_cfg_path="$5"
  local policy_name="${6:-checkpoint}"
  "${PYTHON_BIN}" - "${eval_json}" "${best_ckpt}" "${eval_seed}" "${EVAL_EPISODES}" "${train_seed}" "${env_cfg_path}" "${policy_name}" "${ALLOW_STALE_REUSE}" <<'PY'
import sys
from marl_decision.provenance import (
    compute_config_hash,
    compute_eval_config_hash,
    get_git_provenance,
    validate_eval_json_artifact,
)
from marl_decision.utils.config import load_config

eval_json, best_ckpt, eval_seed_s, eval_ep_s, train_seed_s, env_cfg_path, policy_name, allow_s = sys.argv[1:9]
env_cfg = load_config(env_cfg_path)
scenario_name = str(env_cfg.get("scenario", {}).get("name", ""))
env_hash = compute_config_hash(env_cfg)
eval_cfg_hash = compute_eval_config_hash(
    env_cfg,
    policy=policy_name,
    drain_cyclists=True,
    stochastic=False,
    shield_motor_vehicle_gating=None,
    use_shield_override=None,
)
git_info = get_git_provenance()
ok, reason = validate_eval_json_artifact(
    eval_json,
    expected_checkpoint_path=(best_ckpt if best_ckpt else None),
    expected_git_commit=git_info["git_commit"],
    expected_eval_seed=int(eval_seed_s),
    expected_episodes=int(eval_ep_s),
    expected_training_seed=(int(train_seed_s) if train_seed_s else None),
    expected_scenario=scenario_name or None,
    expected_env_config_hash=env_hash,
    expected_config_hash=eval_cfg_hash,
    expected_policy=policy_name,
    allow_stale_reuse=(allow_s == "1"),
)
if not ok:
    print(f"[ERROR] Refusing to reuse invalid/tampered eval artifact {eval_json}: {reason}", file=sys.stderr)
    sys.exit(2)
PY
}

preflight_check_existing_runs() {
  local arm_spec prefix algo_cfg s run_dir best_ckpt hard_json ood_json
  local arm_specs=(
    "ours:configs/algo/mappo_belief_shield_v2.yaml"
    "wo_shield:configs/algo/exp1208_wo_shield.yaml"
    "wo_belief:configs/algo/exp1208_wo_belief.yaml"
    "static_calib:configs/algo/exp1208_static_calib.yaml"
    "mappo_entity_gru:configs/algo/mappo_entity_gru.yaml"
    "ippo:configs/algo/ippo.yaml"
  )
  for arm_spec in "${arm_specs[@]}"; do
    prefix="${arm_spec%%:*}"
    algo_cfg="${arm_spec#*:}"
    for s in ${SEEDS}; do
      run_dir="${OUT_ROOT}/${prefix}_s${s}"
      if [[ -d "${run_dir}" ]]; then
        check_run_dir_version "${run_dir}" "${algo_cfg}" "${s}"
        best_ckpt="${run_dir}/best_model.pt"
        hard_json="${run_dir}/eval_hard_s2000_${EVAL_EPISODES}ep.json"
        ood_json="${run_dir}/eval_trimmed_s0_${EVAL_EPISODES}ep.json"
        if [[ -f "${hard_json}" ]]; then
          verify_eval_file "${hard_json}" "${best_ckpt}" 2000 "${s}" "${ENV_HARD}" "checkpoint"
        fi
        if [[ -f "${ood_json}" ]]; then
          verify_eval_file "${ood_json}" "${best_ckpt}" 0 "${s}" "${ENV_OOD}" "checkpoint"
        fi
      fi
    done
  done
  return 0
}

ensure_idm_baselines() {
  if [[ "${SKIP_BASELINES}" == "1" ]]; then
    return 0
  fi
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${BASELINES_DIR}"
  fi
  local spec out_fn pol env_cfg_p eseed out_json
  local specs=(
    "oracle_idm_hard_s2000_${EVAL_EPISODES}ep.json:idm:${ENV_HARD}:2000"
    "occluded_idm_hard_s2000_${EVAL_EPISODES}ep.json:occluded_idm:${ENV_HARD}:2000"
    "oracle_idm_trimmed_s0_${EVAL_EPISODES}ep.json:idm:${ENV_OOD}:0"
    "occluded_idm_trimmed_s0_${EVAL_EPISODES}ep.json:occluded_idm:${ENV_OOD}:0"
  )
  echo ""
  echo "----------------------------------------------------------------------"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Checking / Generating IDM Baselines -> ${BASELINES_DIR}"
  echo "----------------------------------------------------------------------"
  for spec in "${specs[@]}"; do
    IFS=':' read -r out_fn pol env_cfg_p eseed <<< "${spec}"
    out_json="${BASELINES_DIR}/${out_fn}"
    if [[ -f "${out_json}" ]]; then
      if [[ "${DRY_RUN}" != "1" ]]; then
        verify_eval_file "${out_json}" "" "${eseed}" "" "${env_cfg_p}" "${pol}"
      fi
      echo "[SKIP BASELINE] Verified ${out_json}."
    else
      run_cmd "${PYTHON_BIN}" -u scripts/run_baseline.py \
        --env-config "${env_cfg_p}" \
        --policy "${pol}" \
        --episodes "${EVAL_EPISODES}" \
        --seed "${eseed}" \
        --split confirm \
        --backend libsumo \
        --num-workers "${EVAL_WORKERS}" \
        --output-json "${out_json}" \
        --no-progress
      if [[ "${DRY_RUN}" != "1" ]]; then
        verify_eval_file "${out_json}" "" "${eseed}" "" "${env_cfg_p}" "${pol}"
      fi
    fi
  done
}

run_one() {
  local prefix="$1"
  local algo_cfg="$2"
  local seed="$3"

  local run_name="${prefix}_s${seed}"
  local run_dir="${OUT_ROOT}/${run_name}"
  local hard_json="${run_dir}/eval_hard_s2000_${EVAL_EPISODES}ep.json"
  local ood_json="${run_dir}/eval_trimmed_s0_${EVAL_EPISODES}ep.json"
  local best_ckpt="${run_dir}/best_model.pt"
  local latest_ckpt="${run_dir}/latest.pt"
  local train_split
  train_split="$(split_for_seed "${seed}")"

  if [[ "${DRY_RUN}" != "1" ]]; then
    check_run_dir_version "${run_dir}" "${algo_cfg}" "${seed}"
    mkdir -p "${run_dir}"
  fi

  echo ""
  echo "----------------------------------------------------------------------"
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Task: ${run_name} | algo=${algo_cfg} | seed=${seed} | split=${train_split:-none}"
  echo "----------------------------------------------------------------------"

  if [[ -f "${hard_json}" && -f "${ood_json}" ]]; then
    if [[ "${DRY_RUN}" != "1" ]]; then
      verify_eval_file "${hard_json}" "${best_ckpt}" 2000 "${seed}" "${ENV_HARD}" "checkpoint"
      verify_eval_file "${ood_json}" "${best_ckpt}" 0 "${seed}" "${ENV_OOD}" "checkpoint"
    fi
    echo "[SKIP DONE] Verified Hard and OOD eval JSONs + checkpoint SHA-256 in ${run_dir}."
    return 0
  fi

  # 1) Training (skip if Hard eval JSON already exists and passes verification; auto-resume if latest.pt exists)
  # Note: scripts/train.py is the single authoritative writer of run_manifest.json.
  if [[ -f "${hard_json}" ]]; then
    if [[ "${DRY_RUN}" != "1" ]]; then
      verify_eval_file "${hard_json}" "${best_ckpt}" 2000 "${seed}" "${ENV_HARD}" "checkpoint"
    fi
    echo "[SKIP TRAIN] Verified ${hard_json}; training already finished."
  else
    local extra_args=()
    if [[ -n "${train_split}" ]]; then
      extra_args+=(--split "${train_split}")
    fi
    if [[ -f "${latest_ckpt}" ]]; then
      echo "[RESUME] Resuming from ${latest_ckpt}"
      extra_args+=(--resume "${latest_ckpt}")
    fi

    run_cmd "${PYTHON_BIN}" -u scripts/train.py \
      --env-config "${ENV_HARD}" \
      --algo-config "${algo_cfg}" \
      --seed "${seed}" \
      --total-timesteps "${TOTAL_TIMESTEPS}" \
      --rollout-steps "${ROLLOUT_STEPS}" \
      --eval-episodes "${EVAL_EPISODES}" \
      --backend libsumo \
      --num-envs "${NUM_ENVS}" \
      --eval-workers "${EVAL_WORKERS}" \
      --device "${DEVICE}" \
      --threads "${THREADS}" \
      --run-dir "${run_dir}" \
      --log-lines \
      --no-progress \
      "${extra_args[@]}"
  fi

  if [[ "${DRY_RUN}" != "1" && ! -f "${best_ckpt}" ]]; then
    echo "[ERROR] Missing ${best_ckpt} after training ${run_name}!" >&2
    exit 1
  fi

  # 2) Held-out Hard evaluation (utbm_hard_v2, seed=2000, 100 ep)
  if [[ -f "${hard_json}" ]]; then
    if [[ "${DRY_RUN}" != "1" ]]; then
      verify_eval_file "${hard_json}" "${best_ckpt}" 2000 "${seed}" "${ENV_HARD}" "checkpoint"
    fi
    echo "[SKIP HARD EVAL] Verified ${hard_json}."
  else
    run_cmd "${PYTHON_BIN}" -u scripts/run_baseline.py \
      --env-config "${ENV_HARD}" \
      --policy checkpoint \
      --checkpoint "${best_ckpt}" \
      --training-seed "${seed}" \
      --episodes "${EVAL_EPISODES}" \
      --seed 2000 \
      --split confirm \
      --backend libsumo \
      --num-workers "${EVAL_WORKERS}" \
      --output-json "${hard_json}" \
      --no-progress
    if [[ "${DRY_RUN}" != "1" ]]; then
      verify_eval_file "${hard_json}" "${best_ckpt}" 2000 "${seed}" "${ENV_HARD}" "checkpoint"
    fi
  fi

  # 3) Zero-shot OOD evaluation (utbm_trimmed_v2, seed=0, 100 ep)
  if [[ -f "${ood_json}" ]]; then
    if [[ "${DRY_RUN}" != "1" ]]; then
      verify_eval_file "${ood_json}" "${best_ckpt}" 0 "${seed}" "${ENV_OOD}" "checkpoint"
    fi
    echo "[SKIP OOD EVAL] Verified ${ood_json}."
  else
    run_cmd "${PYTHON_BIN}" -u scripts/run_baseline.py \
      --env-config "${ENV_OOD}" \
      --policy checkpoint \
      --checkpoint "${best_ckpt}" \
      --training-seed "${seed}" \
      --episodes "${EVAL_EPISODES}" \
      --seed 0 \
      --split confirm \
      --backend libsumo \
      --num-workers "${EVAL_WORKERS}" \
      --output-json "${ood_json}" \
      --no-progress
    if [[ "${DRY_RUN}" != "1" ]]; then
      verify_eval_file "${ood_json}" "${best_ckpt}" 0 "${seed}" "${ENV_OOD}" "checkpoint"
    fi
  fi

  echo "[DONE] ${run_name} -> ${run_dir}"
}

echo "======================================================================"
echo "[Exp1208 3-Seed Local Suite] Start: $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Git commit   : $(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
echo "  OUT_ROOT     : ${OUT_ROOT}"
echo "  BASELINES_DIR: ${BASELINES_DIR}"
echo "  SEEDS        : ${SEEDS}"
echo "  NUM_ENVS     : ${NUM_ENVS} | EVAL_WORKERS: ${EVAL_WORKERS} | DEVICE: ${DEVICE} | THREADS: ${THREADS}"
echo "  TIMESTEPS    : ${TOTAL_TIMESTEPS} (rollout=${ROLLOUT_STEPS}, eval_ep=${EVAL_EPISODES})"
echo "  DRY_RUN      : ${DRY_RUN}"
echo "======================================================================"

maybe_reuse_ours_s1000
if [[ "${DRY_RUN}" != "1" ]]; then
  preflight_check_existing_runs
fi
ensure_idm_baselines

# Priority order: Ours -> 3 v2 ablations -> MAPPO-EntityAttn-GRU -> IPPO
for s in ${SEEDS}; do
  run_one "ours" "configs/algo/mappo_belief_shield_v2.yaml" "${s}"
done
for s in ${SEEDS}; do
  run_one "wo_shield" "configs/algo/exp1208_wo_shield.yaml" "${s}"
done
for s in ${SEEDS}; do
  run_one "wo_belief" "configs/algo/exp1208_wo_belief.yaml" "${s}"
done
for s in ${SEEDS}; do
  run_one "static_calib" "configs/algo/exp1208_static_calib.yaml" "${s}"
done
for s in ${SEEDS}; do
  run_one "mappo_entity_gru" "configs/algo/mappo_entity_gru.yaml" "${s}"
done
for s in ${SEEDS}; do
  run_one "ippo" "configs/algo/ippo.yaml" "${s}"
done

echo ""
echo "======================================================================"
echo "[Exp1208] Aggregating 3-seed Markdown & LaTeX tables..."
echo "======================================================================"
run_cmd "${PYTHON_BIN}" scripts/exp1208_tables.py \
  --runs-dir "${OUT_ROOT}" \
  --baselines-dir "${BASELINES_DIR}" \
  --out-dir "${OUT_ROOT}/tables" \
  --mode paper \
  --expected-seeds "${SEEDS}" \
  --expected-episodes "${EVAL_EPISODES}" \
  --format markdown

echo ""
echo "[ALL DONE] $(date '+%Y-%m-%d %H:%M:%S') -> ${OUT_ROOT}/tables/exp1208_tables.{md,tex}"
