# 15. MDP v2 冻结规格书：部分可观遮挡环境、极坐标信念、Conformal 校准与阶段性门控

> **版本定位**：本文档定义 `marl-decision` 在 Phase 1 v1 基线（提交 `e703ef8`，`53/228/7` 全可见）之上冻结的 **MDP v2（`92/228/7`）** 契约与工程门控规范。Phase 1 v1 接口通过 `cyclist_los_occlusion=false` 与 `include_neighbor_heading_accel=false` 默认值 100% 保留；目前 Gate G1 / G2（选定 `18d`）及 `Occluded-IDM` spike 均已验收通过（见 `docs/audits/`）。

---

## 1. 冻结接口契约总览（92 / 228 / 7）

| 通道 | Phase 1 MDP v1 | MDP v2（`*_v2.yaml`） | 物理意义与对称性 |
|---|---|---|---|
| 局部观测 `obs` | `53` 维 (`K_c=2, K_v=5`, 6 维/槽) | **`92` 维** (`K_c=4, K_v=5`, 9 维/槽) | 100% 自车居中旋转参考系（严格 $SE(2)$ 不变） |
| 全局状态 `state` | `228` 维 | **`228` 维（保持不变）** | Full-info CTDE：12 AV×6 + 6 Cyclist×6 + 20 HDV×5 + 10 TLS×2 |
| 离散动作 `action` | `7` 动作 | **`7` 动作（保持不变）** | `keep(0) / accel(1) / strong_accel(2) / decel(3) / yield_stop(4) / lane_left(5) / lane_right(6)` |
| 环境标志开关 | 默认全关闭 | `cyclist_los_occlusion=true`<br>`include_neighbor_heading_accel=true`<br>`los_num_rays=5, los_min_vis_ratio=0.30` | 设 `cyclist_los_occlusion=false` 即为同维度 `Oracle` 上界（与 v1/v2 同构对比） |

---

## 2. `92` 维局部观测逐维精确索引表（`obs[0..91]`）

设自车状态为 $(x_e, y_e, \theta_e, v_e, a_e)$，其中 SUMO 航向角 $\theta_e$ 以正北 $+y$ 为 $0^\circ$ 顺时针递增，自车前向单位向量 $\mathbf{f} = (\sin\theta_e, \cos\theta_e)$，左向单位向量 $\mathbf{l} = (-\cos\theta_e, \sin\theta_e)$；感知半径 $R = 60.0\text{ m}$，限速 $v_{\max} = 13.89\text{ m/s}$，TTC 时域 $H_{\text{ttc}} = 5.0\text{ s}$。

### 2.1 Ego 自身特征块 `obs[0:11]`（`11` 维）

| 索引 | 字段名 | 公式与归一化 | 值域 / 裁剪 | 说明 |
|---|---|---|---|---|
| `0` | `ego_speed` | $v_e / v_{\max}$ | $[0.0, 1.5]$ | 自车纵向速率 |
| `1` | `ego_accel` | $a_e / 5.0$ | $[-1.0, 1.0]$ | 自车纵向加速度 |
| `2` | `ego_rem_dist` | $\text{rem\_dist} / 200.0$ | $[0.0, 1.0]$ | 距路线终点剩余里程 |
| `3` | `ego_norm_lane` | $\text{lane\_idx} / (\text{num\_lanes} - 1)$（单车道为 `0`） | $[0.0, 1.0]$ | 自车归一化车道索引 |
| `4` | `ego_dist_junc` | $\text{dist\_to\_junction} / 60.0$ | $[0.0, 1.0]$ | 距下游冲突路口停止线距离 |
| `5` | `ego_in_junc` | `1.0 if is_in_junction else 0.0` | $\{0, 1\}$ | 是否已进入路口内部边 |
| `6` | `turn_left` | `next_turn_intent[0]` | $\{0, 1\}$ | 下一转向意图：左转 one-hot |
| `7` | `turn_straight` | `next_turn_intent[1]` | $\{0, 1\}$ | 下一转向意图：直行 one-hot |
| `8` | `turn_right` | `next_turn_intent[2]` | $\{0, 1\}$ | 下一转向意图：右转 one-hot |
| `9` | `norm_tls_dist` | $\text{tls\_dist} / 60.0$ | $[0.0, 1.0]$ | 距前方信号灯距离 |
| `10` | `tls_green_or_none` | `1.0 if tls_is_green_or_none else 0.0` | $\{0, 1\}$ | 前方信号灯绿灯/无灯控标志 |

### 2.2 可见骑行者槽位块 `obs[11:47]`（`K_c = 4` 槽 × `9` 维/槽 = `36` 维，起止 `11 + 9*k .. 11 + 9*k + 8`，`k ∈ {0,1,2,3}`）

筛选条件：`vclass == "bicycle"`、`dist <= 60.0 m` 且在 `cyclist_los_occlusion=true` 下满足 `vis_ratio >= 0.30`，按欧氏距离升序取最近 4 名；空槽填 `0`。

| 槽内偏移 | 全局索引 (`k=0..3`) | 字段名 | 公式与归一化 | 说明 |
|---|---|---|---|---|
| `+0` | `11+9k` | `vis_or_exists` | Occluded: `vis_ratio` $\in [0.4, 1.0]$；Oracle: `1.0`；空槽 `0.0` | 兼作存在掩码（`>0.05`）与可见射线比例 |
| `+1` | `12+9k` | `rel_long` | $(\Delta\mathbf{p} \cdot \mathbf{f}) / 60.0$ | 自车前方为正的相对纵向位移 |
| `+2` | `13+9k` | `rel_lat` | $(\Delta\mathbf{p} \cdot \mathbf{l}) / 60.0$ | 自车左侧为正的相对横向位移 |
| `+3` | `14+9k` | `rel_vlong` | $(\Delta\mathbf{v} \cdot \mathbf{f}) / 15.0$ | 相对纵向速度 |
| `+4` | `15+9k` | `rel_vlat` | $(\Delta\mathbf{v} \cdot \mathbf{l}) / 15.0$ | 相对横向速度 |
| `+5` | `16+9k` | `norm_obb_ttc` | $\min(\text{OBB\_TTC} / 5.0, 1.0)$ | 精确 2D OBB 碰撞时间（含 `margin=0.30m`） |
| `+6` | `17+9k` | `cos_dtheta` | $\mathbf{f}_o \cdot \mathbf{f}$ | 相对航向余弦（$SE(2)$ 不变） |
| `+7` | `18+9k` | `sin_dtheta` | $\mathbf{f}_o \cdot \mathbf{l}$ | 相对航向正弦（$SE(2)$ 不变） |
| `+8` | `19+9k` | `cyc_accel` | $\text{clip}(a_o / 5.0, -1.0, 1.0)$ | 骑行者纵向加速度 |

### 2.3 邻近机动车槽位块 `obs[47:92]`（`K_v = 5` 槽 × `9` 维/槽 = `45` 维，起止 `47 + 9*m .. 47 + 9*m + 8`，`m ∈ {0,1,2,3,4}`）

筛选条件：`vclass != "bicycle"`、`vid != agent_id`、`dist <= 60.0 m`（机动车目标较大，保留全可见，按欧氏距离升序取最近 5 辆，直接充当交互与遮挡先验线索）；空槽填 `0`。

| 槽内偏移 | 全局索引 (`m=0..4`) | 字段名 | 公式与归一化 | 说明 |
|---|---|---|---|---|
| `+0` | `47+9m` | `exists` | `1.0`（空槽 `0.0`） | 存在掩码 |
| `+1` | `48+9m` | `rel_long` | $(\Delta\mathbf{p} \cdot \mathbf{f}) / 60.0$ | 相对纵向位移 |
| `+2` | `49+9m` | `rel_lat` | $(\Delta\mathbf{p} \cdot \mathbf{l}) / 60.0$ | 相对横向位移 |
| `+3` | `50+9m` | `rel_vlong` | $(\Delta\mathbf{v} \cdot \mathbf{f}) / 15.0$ | 相对纵向速度 |
| `+4` | `51+9m` | `rel_vlat` | $(\Delta\mathbf{v} \cdot \mathbf{l}) / 15.0$ | 相对横向速度 |
| `+5` | `52+9m` | `is_av` | `1.0 if is_av else 0.0` | 是否网联自动驾驶车辆（AV vs HDV） |
| `+6` | `53+9m` | `cos_dtheta` | $\mathbf{f}_o \cdot \mathbf{f}$ | 遮挡车/邻车相对航向余弦 |
| `+7` | `54+9m` | `sin_dtheta` | $\mathbf{f}_o \cdot \mathbf{l}$ | 遮挡车/邻车相对航向正弦 |
| `+8` | `55+9m` | `veh_accel` | $\text{clip}(a_o / 5.0, -1.0, 1.0)$ | 遮挡车急刹/缓行线索（核心因果信号） |

---

## 3. 确定性多射线 LOS 与可见比例规范（`visibility.py`）

- **唯一几何源**：环境观测、暴露度审计与 `Occluded-IDM` 基线强制共用 `src/marl_decision/envs/visibility.py` 中的无 RNG 确定性射线逻辑。
- **采样点集合（`los_num_rays = 5`）**：自车几何中心 $(x_e, y_e)$ 向目标骑行者的 **中心点 + 4 个精确 2D OBB 角点** $\{\text{center}, \text{FL}, \text{FR}, \text{RL}, \text{RR}\}$ 发射 5 条线段。
- **遮挡体集合与 Slab 相交**：$60.0\text{ m}$ 范围内所有非骑行者车辆（`vclass != "bicycle"`）的精确 2D OBB（采用 Kay-Kajiya / Liang-Barsky 局部坐标系 Slab 算法检测 $t \in [0, 1]$ 相交；其他自行车不充当遮挡体）。
- **可见比例与判定阈值（冻结）**：
  $$\text{vis\_ratio} = \frac{\text{clear\_rays}}{5} \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}, \qquad \text{visible} \iff \text{vis\_ratio} \ge \mathbf{0.30}$$
  - $\text{vis\_ratio} \in \{0.0, 0.2\}$（全遮挡或仅 1 个边缘角点擦边可见）严格判定为**被遮挡**，从 `obs` 中剔除；
  - $\text{vis\_ratio} \in \{0.4, 0.6, 0.8, 1.0\}$ 判定为**可见**，并将真实 `vis_ratio` 写入 `obs[11+9k]`。
  - **敏感性对照口径**：`0/5`（`vis_ratio < 0.20`）与 `1-ray`（仅中心射线 `los_num_rays=1`）一并在 Gate G1 审计中报告，以量化擦边射线敏感性。

---

## 4. 三类 MECE `never_visible` 分类规范（`NV-1 / NV-2 / NV-3`）

在事件审计与测试切片中，对一段连续遮挡（开始于 `t_start`，持续至 `t_end` 后至回合结束再未在 `ego` 视距内复现的事件）作严格互斥完备（MECE）三分类：

1. **`NV-1 (true_lifetime_blind)`**：在此次遮挡发生之前，该 `(av, cyclist)` 对在整局历史中**从未直接可见**（`ever_visible_prior == False`），且回合未在 `max_steps` 截断前因碰撞移除目标（车辆正常驶离 `perception_range` 或到达终点）。表征纯先验/遮挡车运动学推理极限。
2. **`NV-2 (seen_prior_no_reappear)`**：在此次遮挡发生之前，该 `(av, cyclist)` 对**曾直接可见**（`ever_visible_prior == True`，进一步细分 `seen_within_3s_prior` $\le 15$ 步与 `seen_gt_3s_prior` $> 15$ 步），被遮挡后直至自然离开均未再复现。表征时序工作记忆跨度检验集。
3. **`NV-3 (censored_or_collision)`**：遮挡在回合末因非自然退出而右截尾，细分为：
   - **`NV-3a (nv3a_horizon_truncated)`**：触发 `rl_steps >= max_steps` 截断；
   - **`NV-3b (nv3b_collision_terminated)`**：在遮挡态因碰撞事件从仿真中移除。

---

## 5. 双版本极坐标信念栅格（`24` 维 vs `18` 维）与分区定义

基于自车局部极坐标 $(\phi, d)$，其中 $\phi = \text{atan2}(\text{rel\_lat}, \text{rel\_long}) \in [-\pi, \pi]$（$0$ 为正前，逆时针为正），`3` 径向环为 Ring `0`: $[0, 15)\text{ m}$、Ring `1`: $[15, 35)\text{ m}$、Ring `2`: $[35, 60]\text{ m}$：

- **扇区划分（8 方位 $45^\circ$）**：`0`: 正前 $[-22.5^\circ,+22.5^\circ)$、`1`: 左前、`2`: 正左、`3`: 左后、`4`: 正后、`5`: 右后 $[-157.5^\circ,-112.5^\circ)$、`6`: 正右、`7`: 右前。
- **24 维全向网格（`8 × 3 = 24`）**：保留全部 8 个扇区，`bin = ring * 8 + sector8`。
- **18 维可行动作相关网格（`6 × 3 = 18`）**：覆盖 $[-157.5^\circ, +112.5^\circ)$ 共 $270^\circ$ 前向/侧向/右后弧区（`{0, 1, 2, 5, 6, 7}`，保留右后防右钩盲区，裁剪非冲突 `3: 左后` 与 `4: 正后`），`bin = ring * 6 + mapped_sector`。
- **用于区域 ECE（Regional ECE）与 Mondrian Conformal 的不重叠区域划分**：
  - `front_near`：Ring `0` × 扇区 `{7, 0, 1}`（前方近场 $[0,15)\text{ m}$）
  - `front_mid`：Ring `1` × 扇区 `{7, 0, 1}`（前方中距 $[15,35)\text{ m}$）
  - `right_hook_lateral`：Ring `{0, 1}` × 扇区 `{2, 5, 6}`（左右侧向与右后 $[0,35)\text{ m}$）
  - `far_ring`：Ring `2` × 全部有效扇区（远场 $[35,60]\text{ m}$）
  - `rear_nonconflict`（仅 24 维）：Ring `{0, 1}` × 扇区 `{3, 4}`
- **下游短时域隐蔽高危二元标签 `hazard_3s(t)`**：当前帧 $t$ **处于被遮挡状态**的骑行者中，至少有一名在未来 $[t, t+15]$（$3.0\text{ s}$）内于自车运动（$v_e > 1.0\text{ m/s}$）条件下进入冲突区（$d \le 25.0\text{ m}$ 且 $(\text{OBB-TTC} < 3.0\text{ s}$ 或前向/交叉冲突$)$），则 `hazard_3s(t) = 1.0`。

---

## 6. 回合级与 Mondrian Split Conformal 校准协议

为消除同一回合内 $0.2\text{ s}$ 连续决策步的时间自相关对有限样本交换性（exchangeability）的破坏，统一执行 **回合级（Episode-Level）+ 分层 Mondrian Split Conformal**（目标覆盖率 $1 - \alpha = 0.90$）：

1. **严格按 Episode Seed 互斥划分**：`Train` / `Cal` / `Test` 跨数据集与实验全阶段零种子重叠。
2. **区域级 Platt 概率校准**：在 `Cal` 集按上述 4/5 个空间区域独立无权重拟合 Platt 标定 $\hat{p}_{r} = \sigma(a_r z + b_r)$（同时独立拟合 `hazard_3s` Platt 标定），消除稀少正样本训练权重带来的对数几率偏置，并强制考核各区域的 **Regional ECE**。
3. **Class-Mondrian Conformal（面向 `hazard_3s` 决策预警）**：
   - 将 `Cal` 回合分别按是否含 `hazard_3s=1` 与 `hazard_3s=0` 步分层，每层在**每个 IID 回合内等概率固定抽样 1 步**，得到层内独立样本集 $\mathcal{S}_1$（规模 $M_1$）与 $\mathcal{S}_0$（规模 $M_0$）；
   - 各自计算 $\hat{q}_1 = \text{Quantile}_{1-\alpha}(\{1 - \hat{p}_{\text{haz}}(x)\}_{x \in \mathcal{S}_1})$（有限样本修正分位 $\lceil(M_1+1)(1-\alpha)\rceil / M_1$）与 $\hat{q}_0 = \text{Quantile}_{1-\alpha}(\{\hat{p}_{\text{haz}}(x)\}_{x \in \mathcal{S}_0})$；
   - 在互斥 `Test` 集报告 `y=1` 正类覆盖率（真高危不漏警率）、`y=0` 负类覆盖率、边际覆盖率与预测集均值大小。
4. **Region-Mondrian Conformal（面向极坐标空间栅格）**：
   - 对每个空间区域 $r$，在含至少 1 个区域 $r$ 隐蔽正格的 `Cal` 回合中每回合抽取 1 个 `(step, cell ∈ r)` 计算 $s = 1 - \hat{p}_{\text{cell}}$，标定阈值 $\tau_r = 1 - \hat{q}_r$，并在互斥 `Test` 集验收各区域正格召回率与误报率。

---

## 7. Gate G1 与 Gate G2 分档定量验收准则（进入 Stage S2 前必须全部通过）

### 7.1 Gate G1 分档准则（每档 `100` 种子 `0..99` × `Oracle-IDM / Occluded-IDM / Random`）

| 档位 | `Oracle-IDM` 风险加权遮挡 (`事件/ep`) | 含风险遮挡回合比例 | `K_c=4` 冲突溢出步比 | 主遮挡车 Top-5 覆盖 | `NV-1` & `NV-2` 非空性 | 基线零回归 |
|---|---|---|---|---|---|---|
| **`utbm_easy_v2`** | 均值 `>= 0.50/ep` | `>= 35%` | `<= 0.10%` | `>= 90%` | 至少其一非空 | `0/100` Oracle-IDM 碰撞 |
| **`utbm_medium_v2`** | 均值 `>= 3.00/ep`（严格高于 Easy） | `>= 85%` | `<= 0.50%` | `>= 85%` | `NV-1 > 0` 且 `NV-2 > 0` | `0/100` Oracle-IDM 碰撞 |
| **`utbm_hard_v2`** | 均值 `>= 10.0/ep`（严格单调递增） | `>= 95%` | `<= 1.00%` | `>= 85%` | `NV-1 > 0` 且 `NV-2 > 0` | `0/100` Oracle-IDM 碰撞 |

### 7.2 Gate G2 准则（互斥 `Train / Cal / Test`，`24` 维 & `18` 维双版本）

1. 最优 `GRU+Belief` 模型空间格 `cell_AUROC >= 0.80`；
2. 空间信念与下游 `hazard_3s` 均在 `PR-AUC` 与 `Brier` 上明确超越等参 `MLP+Belief` 与 `GRU-NoBelief`（含隐状态线性探针对照）；
3. 全部可行空间区域（`front_near`, `front_mid`, `right_hook_lateral`, `far_ring`）测试集 **Regional ECE `<= 0.05`**；
4. Episode-level Class-Mondrian `y=1` 覆盖率在标称 `0.90` 下实测 `>= 0.85`。

---

## 附录 A：自行车路线语义（2026-11-27 起）

MDP v2 的 `configs/env/utbm_*_v2.yaml` 默认设置：

```yaml
scenario:
  cyclist_route_policy: sidepath_aware
```

规则：主/次干道（`highway.primary/secondary/tertiary/trunk`）的 ≥5 m 混合边禁止自行车纵向骑行；任何存在平行 bike-only 侧道的 ≥5 m 混合边也禁止；仅允许 <5 m 的路口横穿 stub 与无平行专用道的 `highway.residential` 共享街。v1 `configs/env/utbm_*.yaml` 显式保留 `balanced_legacy`（旧 50:50 路线池），仅用于复现 Phase 1 v1 结果。

详见 [17_cyclist_route_sidepath_policy.md](17_cyclist_route_sidepath_policy.md)。

---

## 附录 B：MDP v2 奖励校准与版本隔离规范（2026-11-28 起）

针对 `curves_exp1128` 200k-step M1/M2 试跑诊断出的“高速冲撞期望收益漏洞”（原配置下不减速至撞车前累计速度奖励最高约 `+22`，超过 `-10.0` 单车碰撞惩罚），v1 与 v2 环境奖励与 checkpoint schema 按如下规则严格隔离：

| 配置范围 | `w_collision` | `w_cyclist_collision` | `w_efficiency` | `w_goal_bonus` | 定位说明 |
|---|---|---|---|---|---|
| **Phase 1 v1 冻结配置**<br>（`base.yaml`、`utbm_{easy,medium,hard}.yaml`） | `-100.0` | `-200.0` | `1.0` | `20.0` | 保持绝对冻结，确保 Phase 1 历史单测与 v1 基线完全可复现 |
| **MDP v2 校准配置**<br>（`base_v2.yaml`、`utbm_{easy,medium,hard}_v2.yaml`） | `-180.0` | `-300.0` | `0.45` | `30.0` | 令“高速直冲到撞毁”总回报严格为负，仅安全到达终点才能稳定拿到正高回报 |

1. **审计兼容性**：Gate G1、Gate G2 与 `Occluded-IDM` spike 均由规则策略（`IDM / Occluded-IDM / Random`）采样，不依赖 RL 奖励权重，因此既有 100 种子审计 JSON（`docs/audits/*.json`）继续有效。
2. **训练对照口径**：CALM-27 所有 RL 基线与消融配置（`IPPO`、`MAPPO-EntityAttn-GRU`、`Ours`、`w/o Belief`、`w/o Shield`、`Static IDM Calib`）统一在 MDP v2 校准奖励下训练和对比，严禁将旧 v2 奖励下的早先 RL 曲线混入同一对比表。
3. **Checkpoint Schema 升级（`mdp_v2_2.0`）**：M3/M4 启用后保存的权重写入 `schema_version = "mdp_v2_2.0"`，加载器支持后向读取无信念/无 CostCritic 的 `"mdp_v2_1.0"` 历史基线权重，并对不匹配的 M3/M4 `"mdp_v2_1.0"` 元数据抛出显式 `ValueError`。
