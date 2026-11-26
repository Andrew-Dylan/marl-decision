# marl-decision

Multi-Agent Reinforcement Learning (MARL) decision-making platform for **Autonomous Vehicle (AV) – Cyclist interaction** in urban traffic using **SUMO** (`traci` / `libsumo`) and **PettingZoo / Gymnasium**.

Built around the Belfort / UTBM urban road network (`Track_1`) to support:
- **Offline MARL training** with simulated proxy cyclists and progressive traffic density (`easy` / `medium` / `hard`).
- **Online Human-in-the-Loop VR evaluation** compatible with Unity VR (`player_bike` via `MoveToXY`).

## Roadmap

- **Phase 1 (Environment & Baselines)**:
  - Crop the UTBM sub-network (`Boulevard Anatole France` / `Rue Ernest Thierry-Mieg` / `Rue Suzanne Noël`) from `Track_1` while keeping `Track_1` intact for generalization tests.
  - Implement PettingZoo `ParallelEnv` with switchable `traci` / `libsumo` backend.
  - Implement discrete high-level AV actions, fixed-length masked Top-K conflict observations, TTC-based safety rewards, and evaluation metrics (collision rate, min-TTC, passing rate, mean speed).
  - Verify AV–cyclist interactions with Random and IDM/rule-based baselines.
- **Phase 2 (MARL Algorithms)**:
  - Clean PyTorch **IPPO** and **MAPPO** (CTDE with parameter sharing) for first converging baselines.
  - Extend to **QMIX** and thesis-specific interaction/safety innovations.

## Environment Setup

This project targets the existing local conda environment `sumo` (Python 3.12 with `traci`, `libsumo`, `gymnasium`, `pettingzoo`, `torch`, `pyyaml`, `tensorboard`):

```bash
conda activate sumo
pip install -e . --no-deps
```

## Project Layout

```text
marl-decision/
├── Track_1/                  # Original full Belfort OSM & SUMO files (read-only reference)
├── maps/utbm/                # Cropped UTBM sub-network & generated routes (Phase 1)
├── configs/
│   ├── env/                  # Base & easy/medium/hard scenario presets
│   └── algo/                 # IPPO / MAPPO hyperparameter configs (Phase 2)
├── src/marl_decision/
│   ├── envs/                 # SUMO backend, obs/reward/metrics, PettingZoo ParallelEnv
│   ├── baselines/            # Random & IDM rule-based baselines
│   ├── algos/                # PyTorch MARL algorithms (Phase 2)
│   └── utils/                # Config loading and helpers
├── scripts/                  # CLI entrypoints (map cropping, baseline eval, training)
├── tests/                    # Environment API & unit tests
├── docs/
│   ├── ARCHITECTURE.md       # Detailed design specification
│   ├── EXPERIMENT_GUIDE.md   # Setup, config reference, experiment design & CLI commands
│   └── research/             # Structured PhD research knowledge base (01-14)
```
