# 实验手册（运行需求、配置说明与全流程命令行指南）

本文档汇总 `marl-decision` 项目的运行环境要求、配置文件结构、论文实验设计框架，以及从地图裁剪到基线评估、MARL 训练、消融/泛化实验与 Unity VR 联调的全部命令行操作。

> **当前代码进度提示**
> - **✅ 阶段一已全部实装并完成 P0/P1/P2 加固，当前可直接运行**：环境激活与包导入检查、UTBM 三套子路网裁剪与几何修复（`utbm_2int` 主训练图含 `utbm_2int_con_fix.con.xml` 几何修复 + 外科手术式非信号 `<1.0 m` 极短边骑行转向过滤（保留双向主干机动车流，最终 **0/300 碰撞、0/300 gridlock**） / `utbm_trimmed` 四路口洁净环路 / `utbm` 参考图，含无信号消融版）、冻结的 Phase 2 MDP 契约（`obs_dim=53`、`state_dim=228`、零漂移对称 7 动作、IDM 物理模型、`--collision.mingap-factor 0`）、完整单元测试与 PettingZoo `parallel_api_test`（`python -m unittest discover -s tests -v`，无需额外安装 `pytest`）、基线评估脚本 `scripts/run_baseline.py`（支持 `random`/`idm`、`libsumo`/`traci`、SUMO-GUI 交互控制 `--delay`/`--wait-start`/`--keep-open`、有界骑行者排空 + gridlock 诊断 `--drain-cyclists`/`--no-drain-cyclists`、专项 `AVSpwn`/`CycMinTTC`/`CycTTC<3s` 指标汇报与 `--output-json`）。
> - **🚧 阶段二 / Online VR 待实装后运行**：`scripts/train.py`（IPPO/MAPPO 训练）、`--policy checkpoint`（已训练模型评估回放）、`scripts/eval_vr_bridge.py`（Unity VR 在线联调）目前仍为接口占位，下文对应章节已明确标注。

---

## 一、运行需求（Prerequisites）

### 1.1 系统与软件环境
- **操作系统**：macOS（arm64）或 Linux
- **仿真器**：Eclipse SUMO `>= 1.20.0`（本机实测 `1.28.0`，需确保 `sumo`、`sumo-gui`、`netconvert` 在 `PATH` 中）
- **Python 环境**：复用本地 conda 环境 `sumo`（Python 3.12）
- **核心 Python 依赖**（见 `pyproject.toml`，均已在 `conda sumo` 中预装）：
  - 仿真接口：`traci >= 1.20.0`、`libsumo >= 1.20.0`、`sumolib >= 1.20.0`
  - 强化学习环境：`gymnasium >= 1.0.0`、`pettingzoo >= 1.24.0`
  - 深度学习与日志：`torch >= 2.1.0`、`numpy >= 1.26.0`、`pyyaml >= 6.0`、`tensorboard >= 2.15.0`
  - 可选开发工具：`pytest >= 8.0`、`ruff >= 0.6.0`（核心测试已支持标准库 `unittest`，无需强制安装 `pytest`）

### 1.2 环境激活与首次安装命令

```bash
# 1. 进入项目根目录并激活 conda 环境
cd /Users/andrew/project/marl-decision
conda activate sumo

# 2. 检查 SUMO 与关键 Python 依赖是否就绪
sumo --version && netconvert --version
python -c "
for pkg in ['traci', 'libsumo', 'sumolib', 'gymnasium', 'pettingzoo', 'torch', 'yaml', 'tensorboard']:
    m = __import__(pkg)
    print(f'{pkg:12s}', getattr(m, '__version__', 'installed'))
"

# 3. 以可编辑模式注册本仓库（--no-deps 保护 conda 现有依赖，--no-build-isolation 离线秒装）
pip install -e . --no-deps --no-build-isolation

# 4. 运行完整阶段一验证套件（含 53/228/7 契约、OBB-TTC 与前向冲突过滤、黄灯两难区、转弯限速、libsumo 单例保护及 PettingZoo parallel_api_test）
python -m unittest discover -s tests -v
```

---

## 二、实验配置体系说明

仓库所有配置集中在 `configs/` 目录，采用 **`base.yaml` + 子配置 `inherits` 递归继承**机制（由 `src/marl_decision/utils/config.py` 加载）。

| 配置文件 | 作用 | 关键可调字段 |
|---|---|---|
| `configs/map_crop_2int.yaml` | **主训练地图裁剪**（UTBM 西侧 2 路口 -> `maps/utbm/utbm_2int.net.xml`，86 edges / 10 TLS） | `boundary_xy`、`disable_normalization: true`、`keep_vclasses`、`remove_edges`、`keep_components: 1`、`discard_tls`、`connection_files: [configs/utbm_2int_con_fix.con.xml]` |
| `configs/utbm_2int_con_fix.con.xml` | **路口内部待行区几何修复**（8 条左转连接设 `contPos="0"`，消除 5 处窄非机动车道交叉口假碰撞） | `<connection from=... to=... contPos="0"/>` |
| `configs/map_crop_trimmed.yaml` | **四路口洁净环路裁剪**（东侧零样本泛化 / `full_loop` / Unity VR -> `maps/utbm/utbm_trimmed.net.xml`，222 edges / 19 TLS） | 继承 `map_crop.yaml` + 显式剔除非进出支路 `remove_edges` |
| `configs/map_crop.yaml` | 初始四路口参考裁剪（`maps/utbm/utbm.net.xml`，297 edges / 19 TLS） | `source_net`、`boundary_xy`、`force_keep_edges`（保留 `Rue Suzanne Noël`） |
| `configs/env/base.yaml` | 仿真底层（默认指向 `maps/utbm/utbm_2int.*`）、观测、动作、奖励公共基线 | `sim.*`、`episode.*`、`observation.*`、`action.*`、`reward.*` |
| `configs/env/utbm_easy.yaml` | **Easy** 难度预设（`12/28 = 0.43 veh/s`，总流量 1x） | `num_avs: 4`, `num_cyclists: 2`, `num_hdvs: 6`, `depart_window_s: 28.0`, `max_steps: 600`, `cyclist_behavior: normal` |
| `configs/env/utbm_medium.yaml` | **Medium** 难度预设（`24/28 = 0.86 veh/s`，总流量 2x） | `num_avs: 7`, `num_cyclists: 4`, `num_hdvs: 13`, `depart_window_s: 28.0`, `max_steps: 600`, `cyclist_behavior: mixed` |
| `configs/env/utbm_hard.yaml` | **Hard** 难度预设（`36/28 = 1.29 veh/s`，总流量 3x） | `num_avs: 11`, `num_cyclists: 6`, `num_hdvs: 19`, `depart_window_s: 28.0`, `max_steps: 600`, `cyclist_behavior: mixed` |
| `configs/algo/ippo.yaml` | 阶段二 IPPO 超参数 | `parameter_sharing: true`, `use_action_mask: true`, `lr: 3e-4`, `total_timesteps: 500000` |
| `configs/algo/mappo.yaml` | 阶段二 MAPPO（CTDE）超参数 | `centralized_critic: true`, `use_action_mask: true`, `critic_hidden_dims: [256, 256]`, `total_timesteps: 1000000` |

> **MDP v2 路线语义（2026-11-27）**：`configs/env/utbm_*_v2.yaml` 默认 `cyclist_route_policy: sidepath_aware`，禁止自行车沿主/次干道机动车道纵向骑行，只允许路口短横穿与无平行专用道的 residential 共享街；v1 `configs/env/utbm_*.yaml` 显式设为 `balanced_legacy`，仅用于复现 Phase 1 v1 旧结果。细节见 [17 号文档](research/17_cyclist_route_sidepath_policy.md)。

### 关键实验参数速查（冻结的 Phase 2 MDP 契约，`configs/env/base.yaml`）
- **默认主训练路网**：`maps/utbm/utbm_2int.net.xml`（86 edges / 10 TLS，西侧 `sw_technhom` + `nw_thierry_mieg` 双信号路口，与 `Track_1` 坐标偏移 `[-336852.11, -5273565.19]` 100% 锁定，并通过 `configs/utbm_2int_con_fix.con.xml` 消除内部待行区重叠假碰撞）。
- **单调递增交通到达梯度与防溢出错峰发车**：针对两路口间 57.8m 单车道竖向连接段 `711422949#2`，`RouteGenerator` 在三档统一的 `depart_window_s=28.0s` 内错峰放车并限制连接段流量占比；总道路使用者数为 `12 / 24 / 36`，对应到达率 `0.43 / 0.86 / 1.29 veh/s`（严格 1:2:3），车队构成近似恒定（AV 29–33%、骑行者 17%、背景 HDV 50–54%）。三档统一 `max_steps=600`（120s，吸收发车窗口与 42s 信号红灯周期），消除不同时间预算导致的 AVPass 混淆。
- **步长解耦与物理模型**：`sim_step_length: 0.1`（10 Hz 物理与 OBB-TTC/碰撞检测，每子步实时刷新快照）× `action_repeat: 2`（5 Hz RL 决策，`decision_dt = 0.2s`）；`av_car`（`accel=2.5`）与 `car` 均显式采用 `carFollowModel="IDM"`。
- **SUMO 安全开关与防级联碰撞**：`collision_check_junctions: true`、`collision_mingap_factor: 0.0`（仅统计真实物理接触碰撞，消除 `minGap` 缓冲区误报）、`collision_action: warn`（环境在每子步即时移除碰撞双方的 AV/HDV/骑行者并按车 ID 去重计数）、`time_to_teleport: -1`、`randomize_tls_phase: true`。
- **底层接管与并发保护**：RL 控制时 `av_speed_mode: 6`（保留最大加/减速度约束，关闭自动防撞与路口自动礼让）、`av_lane_change_mode: 256`（仅响应 TraCI 变道）；IDM 基线时切为 `baseline_speed_mode: 31`。`SumoBackend` 内置 `libsumo` 进程级单例冲突守卫（并发创建第二个 `libsumo` 会抛出 `RuntimeError`，双环境评估请改用 `traci`），每次 `reset()` 自动清理上一回合临时 `.rou.xml`。
- **骑行者统一识别**：`cyclist_vclass: bicycle`（同时匹配离线 `bike` / `bike_conservative` / `bike_aggressive` 与 Unity 在线 `Playerbike`/`player_bike`）。
- **纯相对固定维度观测 + 2D Swept OBB/SAT 连续 TTC**（跨 Easy/Medium/Hard 维度恒定，天然支持平移与旋转不变的零样本跨路口迁移）：
  - 车辆坐标 `(x, y)` 在 `collect_snapshot()` 中由 SUMO 前保险杠回移至**真实几何中心**，加速度裁剪至 `[-6.0, 4.0] m/s²`（防 Unity `MoveToXY` 跳变尖峰）。
  - 局部观测 **`obs_dim = 53`**（**100% 自车坐标系相对量，无任何全局绝对坐标**）：自车基础特征 6 维（以 `clip(remaining_distance / 200.0, 0, 1)` 替代路径长度敏感的 `route_progress`）+ 下一路口转向意图 3 维 one-hot `[left, straight, right]`（`include_turn_intent: true`）+ 前方信号灯 2 维 + Top-2 骑行者（12 维，含 **2D Swept OBB/SAT 连续 TTC**）+ Top-5 冲突车辆（30 维）。
  - 全局状态 **`state_dim = 228`**（相对 `zone_center_xy` 编码，初始化时严格校验槽位容量上限防静默截断）：固定槽位 `max_global_avs=12`（72 维）+ `max_global_cyclists=6`（36 维）+ `max_global_hdvs=20`（100 维，按距路口中心距离排序）+ `max_global_tls=10`（20 维，`[green_ratio, norm_remaining_phase]`）。
- **零漂移对称 7 维离散动作 + 掩码 + 黄灯两难区 + 转弯限速**：
  - `[keep, accel (+2.0), strong_accel (+2.5), decel (-1.0), yield_stop (-3.5), lane_left, lane_right]`，纵向加速度严格对称零漂移（`+2.0 + 2.5 - 1.0 - 3.5 = 0.0`），彻底消除随机探索期的“原地冻结”。
  - `infos[agent]["action_mask"]`（`bool[7]`）结合 `sumolib` 车道权限与实时 `getBestLanes` 路线延续性检查，屏蔽向不存在车道/自行车道/不可延续车道的非法变道；`enforce_red_light_stop: true` 区分红灯与**黄灯两难区**（`tls_dist < d_min_stop` 时允许黄灯安全通过）；RL 速度指令受 SUMO `allowed_speed` 约束以遵守路口内部转弯限速。
- **因果归因奖励函数与前向冲突过滤**：`reward_scale: 0.1`，综合碰撞惩罚（`-100` / 撞骑行者 `-200`）、前向/交叉过滤（`is_forward_or_crossing_conflict`，剔除后方同向跟车与静止排队）后的指数 OBB-TTC 风险惩罚（`-10`，阈值 `3.0s`）、效率/前进进度/安全到达奖励（`+1.0` / `+0.5` / `+20.0`）、精细归因怠速惩罚（`-0.2`，仅对红灯、前车排队 `leader_gap <= 8m` 及前方冲突锥内骑行者免罚）和骑行者舒适度惩罚（`-3.0`，剔除骑行者因自身红灯急刹或 AV 不在其前向冲突锥内的误归因）。

---

## 三、如何做实验（论文实验设计矩阵）

建议围绕博士课题第三主线，按以下 4 组实验递增推进，每组训练与评估均使用 **3～5 个随机种子**（如 `seed ∈ {0, 1, 2, 3, 4}`）汇报 `mean ± std`：

### 3.1 主对比实验（Algorithm Comparison，Easy / Medium / Hard）
在 `maps/utbm/utbm_2int.net.xml`（`utbm_easy` / `utbm_medium` / `utbm_hard`）上对比：
1. **Random**（零漂移 7 动作随机合法动作，sanity check 下界 — 阶段一已可跑）
2. **IDM / SUMO Rule-Based**（`carFollowModel="IDM"`, `baseline_speed_mode: 31`，零碰撞规则基线 — 阶段一已可跑）
3. **IPPO**（分散式共享参数 PPO，验证无全局 Critic 的性能 — 阶段二）
4. **MAPPO（CTDE）**（集中式 Critic + 228 维固定槽位全局状态 + 参数共享，核心基线 — 阶段二）
5. **QMIX / 论文改进方法**（阶段二后续扩展对比与创新模块）

### 3.2 消融实验（Ablation Studies）
- **信号灯消融**：常规真实信号灯路网（`maps/utbm/utbm_2int.net.xml`）vs. 无信号灯对照路网（`maps/utbm/utbm_2int_unsignalized.net.xml`，类比 Feng et al. 2026 纯路权博弈设定）。
- **机制消融**：开启 vs. 关闭 `use_action_mask`；开启 vs. 关闭 `w_cyclist_comfort`（骑行者友好项）；开启 vs. 关闭 `centralized_critic`（MAPPO vs. IPPO）。

### 3.3 课程学习与零样本泛化（Curriculum & Zero-Shot Generalization）
- **跨密度迁移**：在 `utbm_easy` 收敛的权重直接加载到 `utbm_medium` / `utbm_hard` 微调或零样本测试（得益于 `obs_dim=53`、`state_dim=228`、`action_space=7` 维度恒定）。
- **东侧零样本泛化与四路口完整环路评估**：将在 `utbm_2int.net.xml`（西侧 2 路口）训练好的纯相对策略，直接零样本部署到 `maps/utbm/utbm_trimmed.net.xml`（包含东侧未见 2 路口与 1.3 km 四路口完整环路）及其他 Belfort 裁剪路口。

### 3.4 在线 Unity VR 人机交互评估（Human-in-the-Loop）
- 将离线训练最优的 `.pt` 策略接入 `scripts/eval_vr_bridge.py`（`mode: online_vr`，`backend: traci`，地图使用 `maps/utbm/utbm_trimmed.net.xml` 或完整 `Track_1`），由真人在 Unity VR 骑行台控制 `player_bike`（`MoveToXY`），对比 **IDM 背景车 vs. MARL 协同 AV** 下的安全与主观舒适度。

### 3.5 核心评价指标（与 `src/marl_decision/envs/metrics.py` 及 `scripts/run_baseline.py` 对齐）
| 指标 | 含义 | 目标方向 |
|---|---|---|
| `AVSpwn` (`av_spawned / num_avs`) | 回合内实际成功发车的 AV 数量与比例（监控入口是否拥堵卡死） | 100%（不丢车） |
| `Collision Rate (%)` | 发生任意真实物理接触碰撞（`mingap-factor=0`）的回合比例（按车 ID 去重） | 越低越好（趋近 0%） |
| `Cyclist Collision Rate (%)` | AV 与骑行者发生碰撞的回合比例 | 越低越好（硬指标 0%） |
| `Min TTC (s)` / `TTC < 3s Risk Rate (%)` | 经前向/交叉冲突过滤的 **2D Swept OBB/SAT** 全局最小碰撞时间 / 高风险子步占比 | Min TTC 越高越好，风险占比越低越好 |
| `CycMinTTC (s)` / `CycTTC < 3s (%)` | 专项 **AV–骑行者** 最小 OBB-TTC / 共存子步高风险占比（剔除车-车排队噪声） | CycMinTTC 越高越好，CycTTC<3s 越低越好 |
| `AV / Cyclist Passing Rate (%)` | 安全完成路线的比例（评估默认开启 `--drain-cyclists`，最多额外推进 3000 子步；主表统一使用 raw 全样本，`gridlock`/`valid` 仅作诊断） | 越高越好 |
| `AV / Cyclist Mean Speed (m/s)` | 回合平均行驶速度（兼顾效率与不逼停骑行者） | 在安全前提下越高越好 |
| `AV Mean Stop Time (s)` | 每辆已发车 AV 的平均停车时长（含排队与红灯等待） | 越低越好 |
| `AV Timeout Rate (%)` | 达到 `max_steps` 仍未完成路线的 AV 回合比例（fixed-horizon 指标；同时报告，避免与真实失败混淆） | 越低越好 |
| `Gridlock Rate (%)` / `Cyclist Drain Censored (%)` | 全部剩余车辆 `<0.1 m/s` 连续 `>=60s` 的回合比例；以及 3000 子步排空上限仍未能收尾骑行者的回合比例 | 越低越好（应为 0%） |
| `Valid Episodes` / `AVPass (valid)` / `CycPass (valid)` | 诊断性参考指标（仅作异常核查，主表一律汇报 raw 全样本，不得用来剔除 RL 失败回合） | `Gridlock` 应为 0 |
| `Max Connector Queue` | 单车道连接段 `711422949#2` 峰值排队车辆数（防溢出校验） | 越低越好（不发生顶死） |

---

## 四、分阶段实验步骤与命令行大全

### Step 1：裁剪并可视化验收 UTBM 子路网（✅ 当前可直接运行）

```bash
conda activate sumo

# 1.1 生成主训练地图 utbm_2int（西侧 2 路口，86 edges / 10 TLS，自动应用 utbm_2int_con_fix.con.xml 并锁定 Track_1 偏移）
python scripts/crop_utbm_map.py --config configs/map_crop_2int.yaml

# 1.2 生成四路口洁净环路 utbm_trimmed（222 edges / 19 TLS，用于东侧泛化、full_loop 与 Unity VR）
python scripts/crop_utbm_map.py --config configs/map_crop_trimmed.yaml

# 1.3 生成无信号灯消融对照版本（按需执行）
python scripts/crop_utbm_map.py \
  --config configs/map_crop_2int.yaml \
  --discard-tls \
  --output maps/utbm/utbm_2int_unsignalized.net.xml

# 1.4 使用 SUMO-GUI 可视化验收主训练地图与默认路网配置
sumo-gui -c maps/utbm/utbm_2int.sumocfg --gui-settings-file maps/utbm/gui_settings.xml

# （可选）单独查看四路口洁净环路：
# sumo-gui -n maps/utbm/utbm_trimmed.net.xml
```

> **提示**：仓库已预生成 `maps/utbm/utbm_2int.net.xml`、`utbm_trimmed.net.xml` 与参考图 `utbm.net.xml`（详见 `maps/utbm/README.md`）。如需裁剪 Belfort 其他未见路口，复制 `configs/map_crop_2int.yaml` 修改 `boundary_xy` 与 `output_net` 后运行即可。

---

### Step 2：阶段一环境校验与非学习基线评估（✅ 阶段一已实装，当前可直接运行）

```bash
conda activate sumo

# 2.1 运行完整阶段一验证套件（标准库 unittest，无需安装 pytest；含 37 项契约/可见性/RL/路线策略/进度条测试与 PettingZoo parallel_api_test）
python -m unittest discover -s tests -v
# 若环境已安装 pytest，也可运行：pytest -v tests/

# 2.2 跑 IDM / Random 基线（MDP v2 sidepath-aware 路线；开启 SUMO-GUI 慢放观察 AV 与骑行者交互）
python scripts/run_baseline.py \
  --env-config configs/env/utbm_easy_v2.yaml \
  --policy idm \
  --episodes 1 \
  --gui \
  --delay 80 \
  --wait-start \
  --keep-open

# 2.3 跑 Random 下界与 IDM 规则基线（libsumo 无头批量评估，默认开启 --drain-cyclists，输出 AVSpwn / CycMinTTC / CycTTC<3s / StopT / Timeout / Gridlock 与可选 JSON）
python scripts/run_baseline.py \
  --env-config configs/env/utbm_easy_v2.yaml \
  --policy random \
  --backend libsumo \
  --episodes 20 \
  --seed 0

python scripts/run_baseline.py \
  --env-config configs/env/utbm_easy_v2.yaml \
  --policy idm \
  --backend libsumo \
  --episodes 100 \
  --seed 0 \
  --output-json outputs/final3/idm_easy_100ep.json

python scripts/run_baseline.py \
  --env-config configs/env/utbm_medium_v2.yaml \
  --policy idm \
  --backend libsumo \
  --episodes 100 \
  --seed 0 \
  --output-json outputs/final3/idm_medium_100ep.json

python scripts/run_baseline.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --policy idm \
  --backend libsumo \
  --episodes 100 \
  --seed 0 \
  --output-json outputs/final3/idm_hard_100ep.json

# 2.4 若需关闭评估期骑行者排空（对齐 RL 训练时所有 AV 结束即截断的行为），添加 --no-drain-cyclists：
python scripts/run_baseline.py \
  --env-config configs/env/utbm_easy_v2.yaml \
  --policy idm \
  --backend libsumo \
  --episodes 5 \
  --seed 0 \
  --no-drain-cyclists
```

> **GUI 回放控制参数说明**（配合默认加载的 `maps/utbm/gui_settings.xml`）：
> - `--delay <ms>`：开启 `--gui` 时每仿真步（0.1 s）的延时毫秒数，默认 `80`（慢放便于观察 AV 与骑行者博弈）；设为 `0` 则以最高速度运行。
> - `--wait-start`：打开 SUMO-GUI 后先保持暂停状态，便于缩放/平移视角后再手动点击 Play（▶）开始仿真。
> - `--keep-open`：回合结束后不自动关闭 SUMO-GUI 窗口，终端提示 `Press Enter to close SUMO-GUI...` 后按回车再关闭。

> **骑行者排空参数说明（`--drain-cyclists` / `--no-drain-cyclists`）**：
> - 默认启用 `--drain-cyclists`：回合内所有 AV 到达或结束后，调用 `AVCyclistParallelEnv.drain_remaining_cyclists()` 在 **3000 子步（300 s）安全上限**内继续推进 SUMO，直到没有仍在路上/待发车的骑行者；一旦检测到全部剩余车辆 `<0.1 m/s` 连续 `>=60s`（真实 gridlock），立即提前退出并设置 `gridlock=True` / `cyclist_drain_censored=True`，不再空转。
> - 排空阶段碰撞会转发给 `MetricsTracker`，但不会修改 `av_active_substeps` / `av_cyclist_coactive_substeps` / `TTC<3s` / `CycTTC<3s` 等 AV 指标；主表统一汇报 **raw 全样本均值**，`run_baseline.py` 额外打印的 `Gridlock Rate (%)` 与 `valid` 仅作异常诊断（不得用 `valid` 剔除 RL 策略自身停滞造成的失败回合）。
> - 传入 `--no-drain-cyclists` 可关闭排空，直接统计所有 AV 结束瞬间的原始指标。

---

### Step 3：阶段二 MARL 离线训练与监控（🚧 阶段二待实装后运行）

训练阶段建议将后端切为 **`libsumo`**（无 socket 开销，速度比 `traci` 快数倍），若同一进程需并行挂评估环境或调试渲染回放时，请切回 **`traci`**（避免触发 `libsumo` 进程级单例冲突）。

```bash
conda activate sumo

# 3.1 训练 IPPO 基线（Easy 模式）
python scripts/train.py \
  --env-config configs/env/utbm_easy_v2.yaml \
  --algo-config configs/algo/ippo.yaml \
  --backend libsumo \
  --seed 0 \
  --run-dir runs/ippo_utbm_easy_s0

# 3.2 训练 MAPPO（CTDE）主方法（Easy 模式）
python scripts/train.py \
  --env-config configs/env/utbm_easy_v2.yaml \
  --algo-config configs/algo/mappo.yaml \
  --backend libsumo \
  --seed 0 \
  --run-dir runs/mappo_utbm_easy_s0

# 3.3 课程学习迁移：加载 Easy 权重继续在 Medium / Hard 上微调
python scripts/train.py \
  --env-config configs/env/utbm_medium_v2.yaml \
  --algo-config configs/algo/mappo.yaml \
  --backend libsumo \
  --resume runs/mappo_utbm_easy_s0/best_model.pt \
  --seed 0 \
  --run-dir runs/mappo_utbm_medium_s0

python scripts/train.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --algo-config configs/algo/mappo.yaml \
  --backend libsumo \
  --resume runs/mappo_utbm_medium_s0/best_model.pt \
  --seed 0 \
  --run-dir runs/mappo_utbm_hard_s0

# 3.4 启动 TensorBoard 实时查看奖励曲线、碰撞率、TTC / CycTTC 与通行率
tensorboard --logdir runs/ --port 6006
```

---

### Step 4：无信号消融对照、跨路口泛化与策略回放（🚧 阶段二待实装后运行）

> **注意**：当前阶段一的 `scripts/run_baseline.py` 仅支持 `--policy {random,idm}`；下方 `train.py` 与 `--policy checkpoint` 评估命令均为 **🚧 阶段二计划接口**（待 `train.py` 与 checkpoint 推理支持实装后执行）。

```bash
conda activate sumo

# 4.1 [Phase 2] 在无信号消融地图上训练（需在对应 YAML 中将 net_file 指向 maps/utbm/utbm_2int_unsignalized.net.xml）
python scripts/train.py \
  --env-config configs/env/utbm_easy_unsignalized.yaml \
  --algo-config configs/algo/mappo.yaml \
  --backend libsumo \
  --seed 0 \
  --run-dir runs/mappo_utbm_easy_unsig_s0

# 4.2 [Phase 2 计划接口] 加载阶段二训练好的模型，开启 SUMO-GUI 定性回放（或切到 utbm_trimmed.net.xml 做东侧零样本/四路口评估）
python scripts/run_baseline.py \
  --env-config configs/env/utbm_medium_v2.yaml \
  --policy checkpoint \
  --checkpoint runs/mappo_utbm_medium_s0/best_model.pt \
  --backend traci \
  --episodes 5 \
  --gui \
  --delay 80 \
  --wait-start \
  --keep-open
```

---

### Step 5：Unity VR 在线人机交互联调（🚧 Online VR 阶段待实装后运行）

```bash
conda activate sumo

# 使用 traci 后端加载训练好的分散式 AV 策略，与 Unity VR 的 player_bike (MoveToXY) 实时联调
python scripts/eval_vr_bridge.py \
  --env-config configs/env/utbm_medium_v2.yaml \
  --checkpoint runs/mappo_utbm_medium_s0/best_model.pt \
  --mode online_vr \
  --backend traci
```

---

## 五、常见问题排查（Troubleshooting）

1. **`ModuleNotFoundError: No module named 'marl_decision'`**
   - 确认已执行 `conda activate sumo`，并在项目根目录跑过 `pip install -e . --no-deps --no-build-isolation`。
2. **未安装 `pytest` 无法运行测试**
   - 直接运行 `python -m unittest discover -s tests -v`，无需安装额外测试框架即可执行完整阶段一测试套件（含 PettingZoo `parallel_api_test`）。
3. **使用 `libsumo` 时报 GUI 不支持或进程级单例冲突 `RuntimeError`**
   - `libsumo` 仅支持单进程单实例无头高速训练/评估；凡是加 `--gui`、同一进程内同时打开训练与评估两个环境，或需要 Unity `traci` 远程连接时，请使用 `--backend traci`（`run_baseline.py --gui` 默认自动切换为 `traci`），或先 `close()` 当前环境后再启动新 `libsumo` 实例。
4. **自定义场景初始化时报 `ValueError`（槽位容量超限）**
   - 检查 `configs/env/base.yaml` 中 `observation.max_global_avs`（默认 12）、`max_global_cyclists`（默认 6）、`max_global_hdvs`（默认 20）是否覆盖 `scenario.num_*`，避免全局 CTDE 状态槽位被静默截断。
5. **训练初期出现 AV“原地不动（Freezing Robot）”**
   - 确认 `configs/env/base.yaml` 中对称 7 动作加速度和为零（`+2.0 + 2.5 - 1.0 - 3.5 = 0.0`），且 `reward.*` 中 `w_progress`、`w_goal_bonus` 与 `w_idle_penalty` 生效，不要把 `w_cyclist_collision` 调到相对进度奖励高出数百倍。
6. **车辆在路口内撞到自行车却未触发碰撞统计，或出现安全车距假碰撞**
   - 检查 `configs/env/base.yaml` 中 `sim.collision_check_junctions` 必须为 `true`、`sim.collision_mingap_factor` 为 `0.0`，且 `sim_step_length` 保持 `0.1` 秒避免高速穿模。
