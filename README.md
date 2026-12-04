# marl-decision

Ante-hoc explainable Multi-Agent Reinforcement Learning (MARL) for occluded AV–cyclist urban intersections on the UTBM Belfort SUMO digital twin (PettingZoo `ParallelEnv` + CTDE Entity-Attention GRU MAPPO + 18-sector Polar Occlusion Belief + Closed-Loop Region-Mondrian Conformal Pre-Sampling Shield).

## Active Documentation
- **[CLAUDE.md](CLAUDE.md)** — Agent contract, protocol guardrails, and CALM-27 writing red lines.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Map-split contracts, SUMO control bitmasks, OBB/LOS physics, and evaluation hygiene.
- **[docs/CALM27_PAPER_SKELETON.md](docs/CALM27_PAPER_SKELETON.md)** — 6-page CALM-27 paper outline, equations, and verified tables.
- **[docs/CALM27_TODOLIST.md](docs/CALM27_TODOLIST.md)** — Sprint checklist (12-23 finish line), ADRs, and stop-loss rules.
- *(Historical reports and thesis notes live in `docs/archive/`, excluded from agent context via `.claudeignore`.)*

## Setup
```bash
conda activate sumo
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

## Quickstart
```bash
# 1. Run full unit test suite (97 tests, including protocol, RewardConfig immutability & vec-env guards)
python -m unittest discover -s tests

# 2. Evaluate a frozen checkpoint (100 ep held-out Hard or zero-shot OOD)
python scripts/run_baseline.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --policy checkpoint --checkpoint outputs/runs/verify_s1000/best_model.pt \
  --episodes 100 --seed 2000 --split confirm --backend libsumo

# 3. Auto-generate CALM-27 Part IV tables & 8-gate audit directly from outputs/runs/*.json
python scripts/calm27_tables.py --format markdown
python scripts/calm27_tables.py --format latex --output outputs/calm27_tables.tex

# 4. Run resumable Colab 3-seed confirmation batch (6 x 100 upd)
bash scripts/run_calm27_3seed_confirm.sh
```

## Multi-Process Parallel Training & Evaluation (`SubprocAVCyclistVecEnv`)
Each worker process runs an isolated `spawn` `libsumo` instance (`--num-envs 1` / `--num-workers 1` remains the default single-process path).

**One-command runner (`scripts/run_vec_train_eval.sh`)**:
```bash
conda activate sumo
bash scripts/run_vec_train_eval.sh test      # 全量单测（97 tests）
bash scripts/run_vec_train_eval.sh baseline  # 8 进程跑 Occluded-IDM 基线（Hard + OOD 各 100 局）
bash scripts/run_vec_train_eval.sh train     # 8 进程训练（支持 latest.pt 自动断点续训）
bash scripts/run_vec_train_eval.sh eval      # 8 进程评估 best_model.pt（Hard + OOD 各 100 局）
bash scripts/run_vec_train_eval.sh all       # 一键串联：test -> train -> eval
# 纯 CPU 多核机示例：DEVICE=cpu THREADS=4 NUM_ENVS=12 EVAL_WORKERS=12 bash scripts/run_vec_train_eval.sh all
```

Or invoke the CLIs directly:
```bash
conda activate sumo

# 多进程训练（推荐本机用 --num-envs 8 --eval-workers 8 --device cuda --threads 1）
python -u scripts/train.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --algo-config configs/algo/mappo_belief_shield.yaml \
  --backend libsumo \
  --num-envs 8 \
  --eval-workers 8 \
  --device cuda \
  --threads 1 \
  --seed 0

# 多进程 100 局评估
python scripts/run_baseline.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --policy checkpoint \
  --checkpoint outputs/runs/mappo_utbm_hard_v2_s0/best_model.pt \
  --backend libsumo \
  --episodes 100 \
  --seed 2000 \
  --num-workers 8
```

## Key Layout
- `src/marl_decision/envs/` — `AVCyclistParallelEnv`, `vec_env.py` (`SubprocAVCyclistVecEnv`), `observation.py` (92d/228d, 2D OBB-TTC), `visibility.py` (5-ray LOS, 18d polar grid), `reward.py`, `route_generator.py` (`sidepath_aware`), `static_row.py`, `metrics.py`.
- `src/marl_decision/algos/` — `mappo.py`, `ppo.py`, `belief.py` (M3), `shield.py` (M4 closed-loop Region-Mondrian conformal shield).
- `src/marl_decision/protocol.py` — Typed `--split {screening,confirm}` guards & `check_stage3_gates()`.
- `configs/env/` & `configs/algo/` — Frozen YAML presets (all routine tuning goes through YAML only).
- `maps/utbm/` — `utbm_2int.net.xml` (2-intersection training corridor) and `utbm_trimmed.net.xml` (4-intersection zero-shot OOD loop).
