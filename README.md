# marl-decision

Multi-Agent Reinforcement Learning (MARL) framework for autonomous vehicle (AV) and cyclist interaction at an urban signalized intersection in SUMO, featuring Entity Attention, GRU recurrent policies, graduated pre-sampling safety shielding with ordered probability projection, and Lagrangian constrained optimization.

## Demo

![AV–Cyclist Urban Intersection Demo (2x speed)](docs/assets/demo.gif)

## Installation

Python 3.10+ is required.

```bash
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

Optional extras for testing or visualization:

```bash
pip install -e ".[dev]"   # pytest, ruff
pip install -e ".[viz]"   # matplotlib, Pillow, python-pptx
```

## Quickstart

### 1. Run Tests

```bash
# Fast headless unit tests (no SUMO simulation required)
python tests/run_tests.py --fast

# Full test suite (78 tests, including live multi-process libsumo integration tests)
python tests/run_tests.py --all
```

### 2. Train a Policy

`SubprocAVCyclistVecEnv` spawns isolated `libsumo` worker processes when `--num-envs > 1`.

```bash
# 9-action smooth control (recommended main preset, 614,400 steps)
python -u scripts/train.py \
  --env-config configs/env/south_9a.yaml \
  --algo-config configs/algo/mappo_south_av_cyc.yaml \
  --total-timesteps 614400 \
  --rollout-steps 2048 \
  --backend libsumo \
  --num-envs 8 \
  --eval-workers 8 \
  --threads 1 \
  --seed 0 \
  --run-dir outputs/runs/south_9a_ours_s0

# 7-action control preset
python -u scripts/train.py \
  --env-config configs/env/south_7a.yaml \
  --algo-config configs/algo/mappo_south_av_cyc.yaml \
  --total-timesteps 614400 \
  --rollout-steps 2048 \
  --backend libsumo \
  --num-envs 8 \
  --eval-workers 8 \
  --threads 1 \
  --seed 0 \
  --run-dir outputs/runs/south_7a_ours_s0
```

Baseline configs (`configs/algo/ippo.yaml`, `configs/algo/mappo.yaml`) and 2³ component ablation presets (`configs/algo/ablation_south_av_cyc/*.yaml`) use the same CLI (or batch runner `bash scripts/run_south_ablation_2x3.sh`).

### 3. Evaluate a Checkpoint or Baseline

```bash
# Evaluate a trained checkpoint across 100 episodes
python scripts/run_baseline.py \
  --env-config configs/env/south_9a.yaml \
  --policy checkpoint \
  --checkpoint outputs/runs/south_9a_ours_s0/best_model.pt \
  --backend libsumo \
  --episodes 100 \
  --seed 2000 \
  --num-workers 8

# Evaluate the IDM baseline
python scripts/run_baseline.py \
  --env-config configs/env/south_9a.yaml \
  --policy idm \
  --backend libsumo \
  --episodes 100 \
  --seed 2000 \
  --num-workers 8

# Visual replay in SUMO-GUI (requires traci backend)
python scripts/run_baseline.py \
  --env-config configs/env/south_9a.yaml \
  --policy checkpoint \
  --checkpoint outputs/runs/south_9a_ours_s0/best_model.pt \
  --backend traci \
  --gui --delay 80 \
  --episodes 1 --seed 2000
```

## Repository Structure

- `src/marl_decision/envs/` — PettingZoo parallel environment (`av_cyclist_env.py`), multiprocess vectorized wrapper (`vec_env.py`), SUMO/libsumo backend (`sumo_backend.py`), relative observations (`observation.py`), reward shaping (`reward.py`), dynamic route generation (`route_generator.py`), static right-of-way rules (`static_row.py`), visibility (`visibility.py`), and safety/mobility metrics (`metrics.py`).
- `src/marl_decision/algos/` — MAPPO/IPPO trainer (`ppo.py`), Entity-Attention + GRU policy/critic networks (`networks.py`), rollout buffer (`buffer.py`), pre-sampling safety shield (`shield.py`), auxiliary belief head (`belief.py`), and typed algorithm config (`config.py`).
- `src/marl_decision/baselines/` — Rule-based and random baselines (`idm_policy.py`, `occluded_idm_policy.py`, `random_policy.py`).
- `configs/env/` — 2-level environment presets (`south_base.yaml`, `south_7a.yaml`, `south_9a.yaml`).
- `configs/algo/` — Algorithm presets (`ippo.yaml`, `mappo.yaml`, `mappo_south_av_cyc.yaml`, and `ablation_south_av_cyc/*.yaml`).
- `maps/` — SUMO road network (`utbm_south.net.xml`) and GUI view settings (`gui_settings.xml`).
- `scripts/` — Training (`train.py`), evaluation (`run_baseline.py`), ablation runner (`run_south_ablation_2x3.sh`), analysis (`analysis/smooth9_summary.py`), map cropping (`crop_utbm_map.py`), and visualization utilities.
- `tests/` — Unit, regression, and live SUMO integration tests (`run_tests.py`).
