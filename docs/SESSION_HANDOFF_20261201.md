# Session Handoff — 2026-12-01

> **Branch**: `exp1128` (local tests: **77/77 passing**)  
> **Protocol**: [`docs/EXPERIMENT_PROTOCOL.md`](./EXPERIMENT_PROTOCOL.md) (YAML-only tuning, single-variable, Screening `seed 1000/1001/1002` & `2000`, Confirmation `seed 0/1/2`)

---

## 1. 今日新增本地资产与验真状态
1. **Todo 3.3 Zero-Shot OOD**: [`configs/env/utbm_trimmed_v2.yaml`](../configs/env/utbm_trimmed_v2.yaml)（`max_steps=1200` 4 路口环路，`92d/228d/7` 零样本直连），`Occluded-IDM` 100-ep OOD 基准已落盘 [`outputs/runs/occluded_idm_trimmed_v2_100ep.json`](../outputs/runs/occluded_idm_trimmed_v2_100ep.json)（`AVPass=98.45%`, `CycC=3.00%`, `CycDRAC=9.49/20.00`）。
2. **Todo 4.1 论文骨架**: [`docs/CALM27_PAPER_SKELETON.md`](./CALM27_PAPER_SKELETON.md)（6 页 Elsevier Procedia 结构、4 项逻辑自洽全 PASS、核心公式与 Table 1–3 槽位）。
3. **全局实验纪律**: [`docs/EXPERIMENT_PROTOCOL.md`](./EXPERIMENT_PROTOCOL.md)（已强绑定至 `CALM27_TODOLIST.md`）。
4. **M2 基础设施**: [`scripts/bc_warmstart.py`](../scripts/bc_warmstart.py)、`AlgoConfig.freeze_actor_updates`（[`ppo.py`](../src/marl_decision/algos/ppo.py) / [`train.py`](../scripts/train.py)）、`--no-shield`（[`run_baseline.py`](../scripts/run_baseline.py)）与 [`tests/test_m2_bc_warmstart.py`](../tests/test_m2_bc_warmstart.py)。

---

## 2. 今日已确认与已证伪结论汇总

### 已确认（Verified）
- **骑行者安全防线稳固**：所有主要 RL 变体（`v7 / B1 / B2 / M1`）在 `seed=0..99` 与 `seed=2000` 上均实现 **`CycC = 0.0%`**、`CycTTC3 ≈ 5.9%–6.6% <= 7%`、`CycDRAC p95 ≈ 4.3–7.8 < 8.0`（显著低于 `Oracle-IDM` 的 `9.63` 和 `Occluded-IDM` OOD 的 `20.00`）。
- **物理上限无误**：`Oracle-IDM` 在 `seed=2000` (100 ep) 跑出 `AVPass=99.27%, TO=7.0%, InJ=2.32s, SL=3.81s, AVMotor=0/100`。
- **所有现有 RL 检查点在 `seed=2000` 的真实天花板**：`v6_latest` (`85.55% / TO 42% / AVMotor 3/100`)、`ab_imit_0002` (`85.45% / TO 42% / AVMotor 3/100`)、`B2` (`80.6–83.4% / TO 44–60%`)、`M1` (`81.5–82.9% / TO 47–56%`)。

### 已证伪 / 止损（Falsified & Stopped）
- **B1 (`shield_imitation_coef: 0.002 -> 0.0`)**：`s1/s2` 到 `upd=150` 依然退化（`77.5%–84.2%`），未能解决停线排队。
- **B2 (`w_idle_penalty: -0.6`, 收紧免罚)**：`seed=2000` 3-seed `AVPass=80.6–83.4%, InJ=5.33–5.61s, AVMotor=2–4/100`，正式止损（保留作负消融）。
- **M1 (`from-scratch + 0.002`)**：`upd=50` 有早期优势，但 `seed=2000` 上 `s1/s2` 仍未过门（`81.45% / 82.91%`, `InJ=6.11–7.27s`）。
- **Plan X (`X1`, `X2`, `X1+X2`)**：在 `v6_latest` 和 `ab_imit_0002` × 100 ep 上均被 `BASE` 完胜（`X1` 无效 `-0.3pp`；`X2` 导致 `InJ +1.2s` 且 `AVMotor` 升至 `2/100`）。
- **M2 (Open-Loop Discrete BC)**：无盾 `13.18%` / 温和加权无盾 `12.36%`（`keep` 占 `63.6%` 导致 `v=0` 起步分布偏移，平均车速 `1.4 m/s`），被纯 BC 门禁直接拦下，未浪费 PPO 算力。

---

## 3. 刚跑完的 `ab_imit_0002` 超时定位（`seed=2000..2029`, 30 ep）
- **超时分布**：`TO_eps = 13/30 (43.3%)`，超时局内滞留 AV 数 `[6, 5, 2, 1, 1, 2, 7, 1, 4, 4, 4, 6, 7]`。
- **零动作抖动**：`flip_rate`（`accel <-> brake` 连续翻转）仅 **`0.50%`**；策略自选 `yield_stop` 仅 `365` 帧（`1.7%`）。
- **真正卡因（77% 为环境限速与跟驰排队）**：
  - `env_cap_accel`: **`9,374`** 帧（策略选了 `accel` 且 Shield 放行，但被底层限速压停）
  - `leader<=4m`: **`7,371`** 帧（前车堵在路口，后车排队）
  - 其余：`red_light=1,736`, `shield:visible_kinematic=1,702`, `shield:conformal_belief=1,180`。
- **热点路口**：集中在西北 **`:322634672` (`3,014`) + `:9873830132` (`2,567`)** 及其上游进线（`-30694533#3`, `711422949#2`, `-30765041#2`）。
- **机制含义**：`ab_imit_0002` 在各处过度激进选 `strong_accel`，反而让 4–7 辆 AV 同时挤进 `:322634672` 引发互卡排队（`env_cap + leader`），而 `Oracle-IDM` 通过平滑节奏控制避免了路口过饱和。

---

## 4. 明日建议起点
- 核心问题已聚焦为：**为何激进型策略（`ab_imit_0002`）会在 `:322634672` 引发 4–7 车过饱和互卡（`env_cap + leader` 占 77%）**，以及下一步是从 **连续/残差加速度或速度引导控制** 入手，还是针对 **多车进盒节奏 / 长训稳态** 做机制设计。
