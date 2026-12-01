# CALM-27 Project Snapshot (`exp1128`)

> **Generated**: 2026-12-01 | **Branch**: `exp1128` (`HEAD=4b841bb`) | **Protocol**: [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)  
> **Stage 3 Exit Gate (`utbm_hard_v2`, 100 ep)**: `CycC=0%`, `AVMotor<=1/100`, `Gridlock=0%`, `AVPass>=90%`, `TO<=32%`, `InJStop<=5.0s`, `CycTTC<3s<=7%`, `CycDRAC mean/p95<8.0`

---

## 1. 核心模块结构

| 目录 / 文件 | 职责 |
| :--- | :--- |
| `src/marl_decision/envs/` | `av_cyclist_env.py`（PettingZoo ParallelEnv，5 射线视线遮挡、92d 观测、228d 全局状态、7 离散动作、回合级 CMDP 代价）、`visibility.py`（18d/24d 极坐标盲区目标）、`observation.py`、`reward.py`、`metrics.py`（2D OBB-TTC、DRAC、InJStop/SL、Gridlock）、`route_generator.py`、`static_row.py`、`sumo_backend.py` |
| `src/marl_decision/algos/` | `networks.py`（EntityAttn-GRU + 18d BeliefHead）、`belief.py`（在线极坐标盲区信念）、`shield.py`（M4 两层预采样护盾：Layer 1 可见 OBB-TTC + Layer 2 Region-Mondrian Conformal + 闭环重校准）、`ppo.py`（`MAPPOTrainer`、`CheckpointPolicy`、`LagrangianMultiplier`）、`buffer.py`、`config.py` |
| `src/marl_decision/baselines/` | `idm_policy.py`（`Oracle-IDM`）、`occluded_idm_policy.py`（`Occluded-IDM`）、`random_policy.py` |
| `configs/env/` | `utbm_easy_v2.yaml`、`utbm_medium_v2.yaml`、`utbm_hard_v2.yaml`、`utbm_hard_v2_b2.yaml`、`utbm_trimmed_v2.yaml`（4 路口 OOD 环路） |
| `configs/algo/` | `ippo.yaml`、`mappo.yaml`、`mappo_entity_gru.yaml`、`mappo_belief_shield.yaml`、`mappo_b2.yaml`、`mappo_wo_belief.yaml`、`mappo_wo_shield.yaml`、`mappo_static_calib.yaml` |
| `scripts/` & `docs/` | `train.py`、`run_baseline.py`、`bc_warmstart.py`；[`docs/CALM27_TODOLIST.md`](docs/CALM27_TODOLIST.md)、[`docs/CALM27_PAPER_SKELETON.md`](docs/CALM27_PAPER_SKELETON.md)、[`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)、[`docs/SESSION_HANDOFF_20261201.md`](docs/SESSION_HANDOFF_20261201.md) |

---

## 2. 关键实验结果总表（按评估集严格隔离）

### A. `utbm_hard_v2` Confirmation 集（`seed=0..99`, 100 ep）

| 方法 / 检查点 | 样本量 | AVPass (%) | TO (%) | AVMotor (%) | CycC (%) | Gridlock (%) | 备注 / 产物 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Oracle-IDM` (`idm`) | 1×100ep | 98.91 | 11.0 | 0.0 | 0.0 | 0.0 | [`outputs/runs/idm_hard_v7bench_100ep.json`](outputs/runs/idm_hard_v7bench_100ep.json) |
| `v6_latest` (`stage2b`) | 单 seed (`s0`) | 92.09 | 29.0 | 1.0 | 0.0 | 0.0 | [`outputs/runs/v6_latest_stage2b_hard_100ep.json`](outputs/runs/v6_latest_stage2b_hard_100ep.json) |
| `v6_latest` (`stage2a2c`) | 单 seed (`s0`) | 90.27 | 32.0 | 2.0 | 1.0 | 1.0 | [`outputs/runs/v6_latest_stage2a2c_hard_100ep.json`](outputs/runs/v6_latest_stage2a2c_hard_100ep.json) |
| `v6_latest` (`narrow4a`) | 单 seed (`s0`) | 92.82 | 24.0 | 15.0 | 0.0 | 0.0 | 窄化 4a 导致碰撞暴增（已止损） |

### B. `utbm_hard_v2` Screening 集（`seed=2000`, 100 ep）

| 方法 / 检查点 | 样本量 | AVPass (%) | TO (%) | InJStop (s) | SL (s) | AVMotor | CycC (%) | CycTTC<3s (%) | CycDRAC (mean/p95) | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Oracle-IDM` | 1×100ep | 99.27 | 7.0 | 2.32 | 3.81 | 0/100 | 0.0 | — | 4.34 / 9.63 | 物理上界参考 |
| `v6_latest` (`s0`) | 单 seed | 85.55 | 42.0 | 5.86 | 9.95 | 3/100 | 0.0 | — | — | 现有 RL 基线 |
| `ab_imit_0002` (`s0`) | 单 seed | 85.45 | 42.0 | 5.84 | 10.27 | 3/100 | 0.0 | 6.46 | 3.22 / 6.97 | 现有 RL 基线 |
| `ab_imit_0002 + no_block_box` | 单 seed | 81.36 | 56.0 | 5.81 | 14.02 | 1/100 | 0.0 | 6.12 | 3.03 / — | **止损**（TO +14pp） |
| `B2` (`s0/s1/s2`) | 3 seeds 分列 | 80.55–83.36 | 44–60 | 5.33–5.61 | 10.91 (`s1`) | 2–4/100 | 0.0 | 6.42 (`s1`) | — / 6.51 (`s1`) | **止损**（负消融） |
| `M1` (`s1 / s2`) | 2 seeds 分列 | 81.45 / 82.91 | 56 / 47 | 6.11 / 7.27 | 11.70 / 10.17 | 4/100 / 1/100 | 0.0 | 6.12 / 6.30 | — / 6.01–7.77 | **止损**（负消融） |
| `M2 BC-only`（无盾 / 有盾 / 平衡无盾） | 单 seed | 13.18 / 8.55 / 12.36 | 100.0 | — | — | 37% / 1% / 35% | 37% / 0% / 35% | — | — | **止损**（门禁拦截） |

### C. Zero-Shot OOD 集（`utbm_trimmed_v2`, 4 路口环路, `seed=0..99`, 100 ep）

| 方法 | 样本量 | AVPass (%) | TO (%) | AVMotor (%) | CycC (%) | InJStop (s) | CycDRAC (mean/p95) | 产物 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Occluded-IDM` | 1×100ep | 98.45 | 12.0 | 3.0 | 3.0 (`av=3, hdv=1`) | 1.80 | 9.49 / 20.00 | [`outputs/runs/occluded_idm_trimmed_v2_100ep.json`](outputs/runs/occluded_idm_trimmed_v2_100ep.json) |

---

## 3. 已确认结论 vs. 已证伪止损方向

### 已确认可写进论文（Confirmed）
1. **骑行者安全防线稳固**：所有启用 M3+M4 的主要 RL 变体（`v7 / B2 / M1`）在 `seed=0..99` 与 `seed=2000` 上均实现 **`CycC = 0.0%`**、`CycTTC<3s ≈ 5.9%–6.6% <= 7%`、`CycDRAC p95 < 8.0`，显著优于 `Occluded-IDM` OOD（`CycC=3.0%`, `DRAC p95=20.00`）和 `Oracle-IDM`（`DRAC p95=9.63`）。
2. **G1/G2 盲区信念可行性**：18d 极坐标盲区信念在离线评估达到 `haz3s_PR=0.5275`、Mondrian `y=1` 覆盖 `0.86 >= 0.85`。
3. **超时根因定位**：`ab_imit_0002` 超时局零动作抖动（`flip_rate=0.50%`），77% 阻塞来自 **`env_cap_accel`（43.1%）+ `leader<=4m`（33.9%）** 集中在 `:322634672` / `:9873830132` 引起的 4–7 车过饱和互卡。

### 已证伪 / 止损方向（Falsified & Stopped）
1. **B1 (`shield_imitation_coef=0.0`)**：去掉护盾蒸馏后策略依然在停线前卡死，未解决通行率。
2. **B2 (`w_idle_penalty=-0.6` 收紧免罚)**：3-seed `seed=2000` `AVPass=80.6–83.4%`、`AVMotor=2–4/100`，仅可作负消融。
3. **M1 (`from-scratch + 0.002`)**：买到局部效率（`s2 SL=10.17s`）但把停车挪进路口（`InJ=7.27s`），保留作“换初始化买不到安全”负消融。
4. **Plan X (`X1` static row 静止车放行 / `X2` `foe_yield_horizon_s`)**：本地 100-ep A/B 均输给 `BASE`（`X1` 无效，`X2` 使 `InJ +1.2s` 且 `AVMotor` 升至 `2/100`）。
5. **M2 (离散 7 动作 Open-Loop BC)**：`keep` 占 `63.6%` 引发 `v=0` 起步分布偏移，纯 BC 门禁 `8.55%–13.18%` 直接拦截。
6. **`no_block_box` 停线保持规则**：本地 `seed=2000` A/B 将 `AVMotor` 降至 `1/100`，但 `approaching` 触发率达 `18.34%`（77.4% 发生在已停车状态），导致 `SL +3.75s`、`TO +14.00pp`（`42% → 56%`）、`InJ` 几乎不变（`5.84s → 5.81s`），已 `git stash` 止损。

---

## 4. 论文目前仍缺的实验格子（TBD）

1. **Stage 3 Exit Gate 主算法收敛（最高优先级前置）**：在 `utbm_hard_v2` (`seed=2000` Screening → `seed=0/1/2` Confirmation) 拿下满足 `AVPass>=90% / TO<=32% / InJ<=5.0s / AVMotor<=1/100 / CycC=0%` 的 `Ours` 主配方。
2. **Table 1 主性能对比（`utbm_medium_v2` & `utbm_hard_v2`，`3–5 seeds × 100 ep`）**：缺 `Occluded-IDM`（v7 口径重刷）、`IPPO`、`MAPPO-EntityAttn-GRU`、`Ours`（多 seed `mean ± std`）。
3. **Table 2 消融实验（`utbm_hard_v2`，`≥3 seeds × 100 ep`）**：缺 `Ours`、`w/o Belief`、`w/o Shield`、`Static IDM Calib`。
4. **Table 3 Zero-Shot OOD（`utbm_trimmed_v2`, 100 ep）**：`Occluded-IDM` 已完成，缺 `Ours` 零样本迁移评测。
5. **Fig 4 XAI 因果案例大图**：基于 `--export-xai-json` 导出 4 帧（`t=0,1,2,3s`）因果链序列并出图。
