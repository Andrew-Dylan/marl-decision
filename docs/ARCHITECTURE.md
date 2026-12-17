# Architecture Overview

## 1. Scenario & Road Network
- **Road network**: `maps/utbm_south.net.xml` — isolated 4-way signalized urban intersection (UTBM South / Techn'Hom 1) with dedicated sidepath cycleways and coordinated traffic lights (`configs/utbm_south_tls_fix.tll.xml`).
- **Fleet & traffic generation**: 15 autonomous vehicles (AVs) and 10 cyclists scheduled dynamically over a 24 s departure window (`RouteGenerator`, `sidepath_aware` cyclist routing, 600 steps max at 5 Hz decision frequency / 0.1 s SUMO substeps).
- **Environment presets** (2-level inheritance in `configs/env/`):
  - `south_base.yaml` — shared simulation, observation, reward, and low-level vehicle controller parameters.
  - `south_7a.yaml` — 7 discrete actions (`keep`, `accel`, `strong_accel`, `decel`, `yield_stop`, `lane_left`, `lane_right`).
  - `south_9a.yaml` — 9 discrete actions adding `mild_accel` (+0.65 m/s²) and `mild_decel` (−0.65 m/s²) plus a brake-release jerk cap (`brake_release_jerk_mps3: 1.75`).

## 2. Two-Layer Safety Control
1. **Environment-layer kinematic controller** (`src/marl_decision/envs/av_cyclist_env.py`, `static_row.py`):
   - Enforces speed limits, red-light stopping (`smooth_red_light`), motorized right-of-way guards, longitudinal smoothing (`smooth_accel_alpha`, `max_jerk_mps3`, `brake_release_jerk_mps3`), and intersection-box deadlock breaking.
2. **Algorithm-layer Pre-Sampling Safety Shield** (`src/marl_decision/algos/shield.py`, `networks.py`):
   - Evaluates visible cyclist and conflict risk before sampling (`shield_early_smooth_yield: true`, `shield_hysteresis_steps: 1`).
   - Projects blocked probability mass along the ordered longitudinal cascade via `ordered_shield_project_logits`:
     - 7-action: `strong_accel → accel → keep → decel → yield_stop`
     - 9-action: `strong_accel → accel → mild_accel → keep → mild_decel → decel → yield_stop`
   - Trains shield internalization via an auxiliary imitation loss (`shield_imitation_coef`) alongside Lagrangian cost constraints (`use_lagrangian`).

## 3. Policy & Training Stack
- **Observation & Critic**: Ego-relative features + entity slots (nearest cyclists and motor vehicles within 60 m) encoded by multi-head Entity Attention and a 128-dim GRU (`src/marl_decision/algos/networks.py`). Centralized critic consumes the global simulator summary concatenated with local observations (CTDE).
- **Trainer & Provenance**: `MAPPOTrainer` (`src/marl_decision/algos/ppo.py`) with atomic non-finite cost/gradient guards, episode-boundary GRU hidden-state preservation, truncation-aware GAE (`buffer.py`), and checkpoint/config provenance hashing (`provenance.py`).
- **Multiprocess execution**: `SubprocAVCyclistVecEnv` (`vec_env.py`) and parallel `run_baseline.py --num-workers N` isolate `libsumo` in spawned worker processes.

## 4. Verification & Reproducibility
- Run `python tests/run_tests.py --fast` for headless unit/regression checks (< 1 s) or `python tests/run_tests.py --all` for the full suite including live multi-process `libsumo` smoke tests.
- Saved experiment runs under `outputs/runs/` record `resolved_config.json`, `run_manifest.json`, `metrics.jsonl`, `best_model.pt`, and per-episode evaluation JSONs (`episode_records` + `provenance`).
