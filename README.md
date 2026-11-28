# marl-decision

面向城市真实机非混行场景的**多智能体强化学习（MARL）自动驾驶车辆（AV）–骑行者交互决策平台**，基于 **SUMO**（`traci` / `libsumo`）与 **PettingZoo / Gymnasium** 构建。

本平台围绕法国贝尔福-蒙贝利亚尔技术大学（Belfort / UTBM）真实 OSM 路网（`Track_1`）搭建，支撑两条核心工作流：
- **离线 MARL 训练与评估**：使用多类型代理骑行者（`bike` / `bike_conservative` / `bike_aggressive`）与递进密度场景（`easy` / `medium` / `hard`），重点解决**右转横切（Right-Hook）**、**多车视线遮挡（LOS Occlusion）**、**无专用道混行博弈**与**窄连接段溢流死锁**问题。
- **在线 Unity VR 人机在环（HITL）验证**：局部观测采用 100% 自车坐标系（零全局坐标、$SE(2)$ 不变），并通过 `vClass="bicycle"` 统一感知离线代理骑行者与在线 VR 骑行者（`player_bike` via `MoveToXY`），实现策略无缝迁移。

## 当前进展与路线图

| 阶段 | 状态 | 内容与交付物 |
| :--- | :--- | :--- |
| **Phase 1：路网裁剪、环境与 v1 基线** | ✅ 已完成并冻结 | 完成 UTBM 子路网裁剪与路口几何修复（300 种子 IDM 零碰撞、零死锁）；实现 `AVCyclistParallelEnv`（53/228/7）、2D OBB-TTC、因果归因奖励、评估期骑行者排空与 Random / IDM 基线验证。 |
| **MDP v2：视线遮挡、信念与选路语义** | ✅ 代码与 37 项单测完成<br>⏳ CUDA M0 审计待重跑 | 冻结 92/228/7 观测契约，落地 5 射线 2D OBB 遮挡、`PreparedOccluder` 观测加速（约 2×）、24 维/18 维极坐标风险信念目标、`sidepath_aware` 骑行者选路、`Occluded-IDM` 基线与 G1/G2 审计脚本。 |
| **Phase 2A/2B：MARL 算法与训练管线** | ✅ 核心代码已实装<br>⏳ 多种子正式训练待运行 | 基于 PyTorch 实现参数共享 **IPPO**、**MAPPO-MLP**、**MAPPO-GRU**、**MAPPO-EntityAttn-GRU**，打通 `train.py` 训练/断点恢复/TensorBoard 与 `run_baseline.py --policy checkpoint` 统一评测。 |
| **Phase 2C：信念 / 护盾 / 约束扩展** | 🚧 接口桩就绪 | 在 `algos/stubs.py` 预留 `BeliefModuleStub`、`PreSamplingShieldStub`、`LagrangianMultiplierStub`（回合级 Mondrian Split Conformal 安全约束方向），待算法实现与消融实验。 |
| **Phase 3：Unity VR 在线人机在环联调** | 🚧 入口预留 | `scripts/eval_vr_bridge.py` 预留桥接入口；路网坐标偏移与 `vClass="bicycle"` 感知已预先兼容 `player_bike`。 |

## 核心架构与配置速览

### 路网资产与仿真底座
- **多层级 UTBM 路网**（100% 锁定 `Track_1` 坐标偏移与原始边 ID）：
  - `maps/utbm/utbm_2int.net.xml`（默认训练场）：西侧双信号控制路口（`sw_technhom` 与 `nw_thierry_mieg`，含 57.8 m 瓶颈连接段），已应用 `configs/utbm_2int_con_fix.con.xml` 消除路口等待区假碰撞。
  - `maps/utbm/utbm_trimmed.net.xml`：四路口洁净环路，用于跨路口零样本泛化与 Unity VR 联调。
  - `Track_1/`：原始完整 Belfort 路网（只读参考基准）。
- **物理与决策解耦**：10 Hz SUMO 物理仿真与精确 OBB-TTC / 物理接触碰撞检测（`sim_step_length = 0.1 s`、`--collision.mingap-factor 0.0`、`--time-to-teleport -1`）；5 Hz MARL 高层决策（`action_repeat = 2`，`decision_dt = 0.2 s`）。
- **双后端与无偏评估**：支持 `libsumo`（内置进程级单例保护，高速无头训练）与 `traci`（GUI 慢放调试与未来 VR 桥接）；评估默认开启 `--drain-cyclists`，在 AV 结束后继续推进仿真排空剩余骑行者并监测路网死锁（gridlock）。

### MDP v1 与 MDP v2 双轨对照

| 维度 | MDP v1（冻结基线：`configs/env/utbm_*.yaml`） | MDP v2（遮挡与信念扩展：`configs/env/utbm_*_v2.yaml`） |
| :--- | :--- | :--- |
| **局部观测 `obs_dim`** | **53 维**（自车 11 + Top-2 骑行者×6 + Top-5 车辆×6） | **92 维**（自车 11 + Top-4 骑行者×9 + Top-5 车辆×9，新增相对航向 `cos/sin` 与加速度） |
| **全局状态 `state_dim`** | **228 维**（CTDE 固定槽位：12 AV + 6 骑行者 + 20 HDV + 10 TLS） | **228 维**（与 v1 完全兼容） |
| **离散动作与安全掩码** | **7 动作**零漂移对称加速度集合 + `action_mask`（屏蔽非法变道与红灯闯行，保留黄灯两难区清空） | 同 v1（附带非空动作掩码保底 `yield_stop -> decel -> keep`） |
| **骑行者视线遮挡** | 关闭（全知可见） | 开启 5 射线 2D OBB 视线遮挡（`los_min_vis_ratio = 0.30`），隐藏目标不泄漏进 `obs` |
| **骑行者选路策略** | `balanced_legacy`（精确复现 Phase 1 基线） | `sidepath_aware`（优先专用非机动车道，避免主/次干道长距离纵向混行） |
| **辅助监督目标** | 无 | 24 维 / 18 维极坐标隐蔽骑行者信念目标与 3 s 高危标签（Gate G1/G2） |

### 场景密度预设与策略/算法清单
- **递进密度场景**（统一 `28.0 s` 防溢出错峰发车窗口、`600` 决策步 / `120 s`）：
  - **Easy**（`utbm_easy[_v2].yaml`）：4 AV / 2 骑行者 / 6 HDV（共 12，`normal` 骑行者）
  - **Medium**（`utbm_medium[_v2].yaml`）：7 AV / 4 骑行者 / 13 HDV（共 24，`mixed` 骑行者）
  - **Hard**（`utbm_hard[_v2].yaml`）：11 AV / 6 骑行者 / 19 HDV（共 36，`mixed` 骑行者）
- **非学习基线**（`--policy`）：`random`（合法动作均匀采样）、`idm`（SUMO 原生全知 IDM）、`occluded_idm`（仅对 LOS 遮挡骑行者抑制全知让行）。
- **MARL 算法预设**（`configs/algo/`，默认参数共享 + `action_mask`）：
  - `ippo.yaml`：去中心化 Critic（`obs_i`）+ MLP
  - `mappo.yaml`：集中式 CTDE Critic（`[state, obs_i]`）+ MLP
  - `mappo_gru.yaml`：CTDE + GRU 时序编码（`seq_len = 16`，`burn_in = 4`）
  - `mappo_entity_gru.yaml`：CTDE + 自车-实体交叉注意力（`EntityAttnEncoder`）+ GRU

## 环境安装

需要 **Python >= 3.10**（推荐 Python 3.12）与 **SUMO >= 1.20**（参考环境实测 Python 3.12 + SUMO 1.28.0）。

### 1. 本地 Conda 环境（推荐）

若已配置好含 `eclipse-sumo`、`libsumo`、`traci`、`gymnasium`、`pettingzoo`、`torch`、`pyyaml`、`tensorboard` 的本地环境（如 `sumo`）：

```bash
conda activate sumo
pip install -e . --no-deps
```

从空白 Python 环境直接安装全部运行时与开发依赖（含 `pytest`、`ruff`）：

```bash
pip install -e ".[dev]"
```

### 2. CUDA Linux / WSL2 训练机安装

先安装与驱动匹配的 CUDA 版 PyTorch，再安装其余依赖（完整部署与多进程挂机流程见 [docs/GITHUB_AND_CUDA_RUN_GUIDE.md](docs/GITHUB_AND_CUDA_RUN_GUIDE.md)）：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
```

## 快速开始

### 1. 运行单元测试（37 项）

```bash
pytest -q
# 或使用标准库 unittest
python -m unittest discover -s tests -v
```

### 2. 评估基线策略与 SUMO-GUI 可视化

```bash
# 无头高速评估 Occluded-IDM（MDP v2 Hard）并导出指标 JSON
python scripts/run_baseline.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --policy occluded_idm \
  --backend libsumo \
  --episodes 20 \
  --output-json outputs/v2/occluded_idm_hard.json

# 使用 SUMO-GUI 慢放观察单回合机非交互（GUI 模式必须使用 traci 后端）
python scripts/run_baseline.py \
  --env-config configs/env/utbm_medium_v2.yaml \
  --policy idm \
  --backend traci \
  --episodes 1 \
  --gui --delay 80 --wait-start
```

### 3. 启动 MARL 训练与 TensorBoard 监控

```bash
python scripts/train.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --algo-config configs/algo/mappo_entity_gru.yaml \
  --seed 42 \
  --backend libsumo \
  --device cpu
```

训练产物默认保存在 `outputs/runs/<algo>_<scenario>_s<seed>/`（包含 `resolved_config.json`、`latest.pt`、`best_model.pt`、`metrics.jsonl` 与 `tb/`），可通过 `--resume <ckpt.pt>` 断点续训，并用 TensorBoard 查看曲线：

```bash
tensorboard --logdir outputs/runs
```

### 4. 评估已训练检查点

```bash
python scripts/run_baseline.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --policy checkpoint \
  --checkpoint outputs/runs/mappo_utbm_hard_v2_s42/best_model.pt \
  --backend libsumo \
  --episodes 20
```

### 5. 路网裁剪与 MDP v2 审计脚本

- 裁剪 UTBM 子路网：`python scripts/crop_utbm_map.py --config configs/map_crop_2int.yaml`
- 生成独立路由文件：`python -m marl_decision.envs.route_generator --env-config configs/env/utbm_medium_v2.yaml --output maps/utbm/utbm_2int.rou.xml --seed 42`
- MDP v2 审计与基准：`scripts/audit_occlusion_exposure.py`（Gate G1 遮挡暴露率）、`scripts/spike_occluded_idm.py`（Oracle vs Occluded-IDM 对比）、`scripts/pilot_belief_g2.py`（Gate G2 极坐标信念预实验）、`scripts/bench_obs_latency.py`（观测构建延迟剖析）。

## 项目结构

```text
marl-decision/
├── Track_1/                      # 原始完整 Belfort OSM 与 SUMO 路网（只读参考）
├── maps/utbm/                    # 裁剪后的 UTBM 子路网（utbm_2int / utbm_trimmed / utbm）与 GUI 配置
├── configs/
│   ├── map_crop*.yaml            # 路网裁剪配置与路口连接修复（utbm_2int_con_fix.con.xml）
│   ├── env/                      # base[_v2].yaml 与 Easy / Medium / Hard（v1 & v2）环境预设
│   └── algo/                     # ippo / mappo / mappo_gru / mappo_entity_gru 超参数配置
├── src/marl_decision/
│   ├── envs/                     # PettingZoo ParallelEnv、SUMO 双后端、观测、LOS 遮挡、奖励、指标、路由生成
│   ├── baselines/                # Random、Oracle-IDM、Occluded-IDM 基线策略
│   ├── algos/                    # PyTorch IPPO/MAPPO 训练器、MLP/GRU/EntityAttn 网络、Buffer、M3/M4 接口桩
│   └── utils/                    # YAML 继承合并配置加载器与零依赖终端进度条
├── scripts/                      # 训练、基线/模型评估、路网裁剪、MDP v2 审计、延迟基准与绘图脚本
├── tests/                        # 5 个测试模块（37 项单测：环境 API、MDP v2 遮挡信念、RL 算法、选路、进度条）
└── docs/
    ├── ARCHITECTURE.md           # 系统架构与 MDP 冻结契约
    ├── EXPERIMENT_GUIDE.md       # 环境搭建、配置详解与全流程实验手册
    ├── GITHUB_AND_CUDA_RUN_GUIDE.md  # GitHub 同步与 CUDA 机批量训练指南
    ├── audits/                   # Phase 1 与 MDP v2 审计汇总 JSON
    ├── figures/                  # 场地、基线对比与框架示意图
    └── research/                 # 博士课题结构化研究知识库（01–17）
```

## 文档导航

### 工程与实验文档
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：研究场景定义、路网裁剪契约、MDP v1 物理与数学规格（OBB-TTC、动作掩码、因果奖励）及评估口径。
- [docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md)：环境校验、全量配置参数表、论文实验矩阵、GUI 可视化调试与常见问题排查。
- [docs/GITHUB_AND_CUDA_RUN_GUIDE.md](docs/GITHUB_AND_CUDA_RUN_GUIDE.md)：Linux / WSL2 CUDA 环境搭建、M0 审计与 M1/M2 长时间训练挂机命令。
- [maps/utbm/README.md](maps/utbm/README.md)：UTBM 三套裁剪路网参数说明与重建方法。

### 博士课题研究知识库
完整目录见 [docs/research/README.md](docs/research/README.md)（共 17 篇）：
- **背景、演化与理论（`01`–`05`）**：研究目标、思路演变、数学建模、文献空白与路网预处理。
- **实验记录与决策复盘（`06`–`12`）**：实验规划、已完成基线、结果分析、负面复盘、否决方案、ADR 决策日志与用户约束。
- **进度与待办（`13`–`14`）**：当前阶段状态、待解问题与下一步优先级。
- **MDP v2 专题规范（`15`–`17`）**：[MDP v2 冻结规格书](docs/research/15_mdp_v2_spec.md)（`15`）、[观测性能优化记录](docs/research/16_v2_obs_performance_notes.md)（`16`）与[自行车 `sidepath_aware` 选路语义](docs/research/17_cyclist_route_sidepath_policy.md)（`17`）。

