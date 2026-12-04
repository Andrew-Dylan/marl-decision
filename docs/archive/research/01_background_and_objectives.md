# 01. 研究背景、核心科学问题与研究目标

## 1.1 博士课题全局定位

本仓库 `marl-decision` 隶属于博士课题《**Design of Intelligent Cycling Ecosystems: Optimization of Infrastructure, Adaptive Navigation, and Immersive Simulation for Sustainable and Safe Urban Mobility**》（智能骑行生态系统设计：面向可持续与安全城市出行的基础设施优化、自适应导航与沉浸式仿真），研究依托法国贝尔福-蒙贝利亚尔技术大学（UTBM）真实城市路网展开。

整个博士课题包含三大支柱：
1. **骑行基础设施优化（Infrastructure Optimization）**：城市骑行道与停放设施的最优空间选址与设计；
2. **骑行者个性化导航优化（Adaptive Navigation）**：兼顾安全、时间与舒适度的实时路径规划；
3. **虚拟现实仿真与交互优化（Virtual Reality Simulation and Interaction Optimization）**：借助 SUMO 微观交通仿真与 Unity 沉浸式骑行台（VR 头显 + 固定自行车 `player_bike`），研究并优化**骑行者、自动驾驶车辆（AV）与常规机动车之间的微观交互决策**。

**`marl-decision` 正是支柱 3 的核心决策算法与仿真训练底座**：离线阶段在 Python + SUMO + PettingZoo 中通过多智能体深度强化学习（MARL）训练协同型自动驾驶策略，在线阶段通过 TraCI 将同一套分散式策略接入 Unity VR 平台与真人骑行者实时交互。

---

## 1.2 现实痛点与研究动机

城市慢行交通推广的最大障碍并非长距离通勤体能消耗，而是交叉口与混行路段的高风险机非冲突：
- **右转包饺子（Right-Hook）与交叉口横切冲突**：主干道（如 UTBM 南侧 `Boulevard Anatole France`）拥有双向多车道与外侧专用自行车道，机动车绿灯右转或左转时直接横切直行骑行者轨迹；
- **多车视线遮挡与二次威胁（Multiple-Threat Occlusion）**：单一 AV 主动减速礼让骑行者时，相邻车道 AV 或人类驾驶车辆（HDV）因未协同而维持高速通过，反而制造更危险的“遮挡后突现”陷阱；
- **单车道混行跟驰与瓶口溢流（Mixed-Traffic & Spillback）**：无独立自行车道路段（如 UTBM 北侧 `Rue Ernest Thierry-Mieg`）存在机非混行跟驰，且连续紧密路口间的短衔接段（如 `711422949#2`，仅 `57.8 m` 单车道）极易在高密度下排队倒灌锁死；
- **传统规则模型的局限**：以 SUMO 默认 IDM/Krauss 为代表的传统规则跟驰与让行模型只做局部反应式防撞，缺乏多 AV 显式协同与对骑行者舒适度（避免急刹逼停）的主动考量，在中等至高密度下仍会出现极低 TTC 的险肇事件（Near-Miss）。

---

## 1.3 核心科学问题（Research Questions）

1. **RQ1（多智能体机非协同决策）**：在同时包含信号灯多车道主干道与混行次干道的真实城市双路口场景中，如何构建基于集中训练分散执行（CTDE）的 MARL 决策框架，使多辆异质背景流中的 AV 在无中心硬调度下学会主动礼让骑行者并协同维持交叉口通行效率？
2. **RQ2（物理真实性与因果可归因奖励）**：如何在微观交通仿真中消除非接触误报、交叉口内部几何假碰撞、动作探索偏差与奖励归因混淆，使学到的策略既不发生碰撞，也不陷入“原地不动”的保守局部最优（Freezing Robot Problem）？
3. **RQ3（跨密度迁移与未见路口零样本泛化）**：如何设计严格以自车为中心的纯相对观测与固定容量全局状态表征，使在局部双路口训练收敛的策略能够直接课程迁移至更高交通密度，并零样本（Zero-Shot）泛化至未见过的城市交叉口拓扑（如 UTBM 东侧斜交汇入口与 4 路口闭环）？
4. **RQ4（Sim-to-VR 人机在环闭环验证）**：`[待 Phase 3 展开]` 离线通过多性格代理骑行者训练出的 MARL 策略，接入 Unity VR 固定自行车真人实验（`Playerbike` via `MoveToXY`）后，是否仍能稳定降低真实人类骑行者的危险冲突与主观压迫感？

---

## 1.4 研究目标与量化 KPI

| 维度 | 具体指标 | 目标方向与预期 |
|---|---|---|
| **绝对安全性** | `Collision Rate (%)` / `Cyclist Collision Rate (%)` | 趋近并达到 `0.00%`（尤其 AV–骑行者碰撞必须为 0） |
| **交互安全裕度** | `AV–Cyclist MinTTC (s)` / `AV–Cyclist TTC<3s Risk Rate (%)` | 在同等或更高车速下，显著高于规则基线（IDM）且风险步占比明显下降 |
| **通行效率** | `AV Passing Rate (%)` / `Cyclist Passing Rate (%)` / `Mean Speed (m/s)` | 保持高到达率与流畅车速，不出现为求安全而全员怠速停滞 |
| **路网稳定性** | `Max Connector Queue`（`57.8 m` 瓶颈排队） | 高密度（`utbm_hard`，36 车）下不发生溢流死锁 |
| **可迁移性** | 课程学习增益 & 未见东侧路口 Zero-Shot 指标 | 无需改网络维度即可迁移并显著优于 Random / IDM 基线 |
| **实时部署性** | 单步推理延迟（5 Hz 决策 / 10 Hz 仿真） | 分散式 Actor 可毫秒级运行并无缝对接 `traci` / Unity VR |
