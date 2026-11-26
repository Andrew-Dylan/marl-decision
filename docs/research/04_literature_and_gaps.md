# 04. 相关文献及研究空白

## 4.1 核心对标基准文献（已核验原文）

- **Feng, J., Yuan, X., Li, Z., Pan, X., & Liu, K. (2026).** *Right-of-way based multi-agent deep reinforcement learning for collaborative decision-making at unsignalized intersection.* **Expert Systems With Applications**, 299, 130051.（Zotero Item Key: `YTZYVRX5`）
  - **核心做法与直接借鉴之处**：
    1. **三档递进交通流测试基准**：Easy（3–4 CAV / 12 车，200 步）、Medium（6–8 CAV / 24 车，250 步）、Hard（10–12 CAV / 36 车，250 步）；
    2. **固定槽位冲突观测 + 参数共享**：自车子状态 + 固定 $K$ 个最相关冲突对象带 `observed` 掩码，配合网络参数共享解决不同车数与动态进出场的维度问题；
    3. **风险感知奖励架构**：碰撞惩罚 + 基于 $\text{TTC} < 3\text{ s}$ 的指数惩罚项 + 速度效率奖励；
    4. **核心实验发现（重要警示）**：单纯依靠奖励函数直接训练传统 MPPO / MAPPO 在无信号复杂冲突中仍可能出现碰撞与策略不稳，需结合结构化路权协作者（RWC）或安全护盾机制才能同时兼顾零碰撞与通行效率。

---

## 4.2 本项目方法所依赖的基础文献 `[待核验完整 BibTeX]`

以下基础模型已在 `marl-decision` 当前工程中实际采用，写入论文前需补齐标准引用格式与 Zotero 入库检查：
1. **IDM 智能驾驶员模型**：Treiber, M., Hennecke, A., & Helbing, D. (2000). *Congested traffic states in empirical observations and microscopic simulations.* Physical Review E.（SUMO `carFollowModel="IDM"` 基线与背景车物理依据）
2. **PPO**：Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms.*（Phase 2 IPPO / MAPPO 策略优化基础）
3. **MAPPO**：Yu, C., et al. (2022). *The surprising effectiveness of PPO in cooperative multi-agent games.* NeurIPS.（Phase 2 CTDE 集中式 Critic 与参数共享依据）
4. **QMIX**：Rashid, T., et al. (2018). *QMIX: Monotonic value function factorisation for deep multi-agent reinforcement learning.* ICML.（Phase 2 值分解对比算法）
5. **SUMO 微观交通仿真平台**：Lopez, P. A., et al. (2018). *Microscopic traffic simulation using SUMO.* IEEE ITSC.（底层仿真器与 TraCI / `libsumo`）

---

## 4.3 识别出的核心研究空白（Research Gaps）

将冯等（2026）及现有无信号路口 MARL 工作对照本研究博士课题（UTBM 真实都市骑行生态），存在 4 项清晰且可直接支撑论文贡献的研究空白：

| 研究空白 | 现有典型工作（如 Feng et al. 2026）现状 | 本研究的针对性填补 |
|---|---|---|
| **Gap 1：缺少弱势交通参与者（VRU / 骑行者）不对称博弈** | 仅研究车–车（CAV 与 HDV）均质动力学交互，未考虑骑行者低速度、弱防护、多样化激进程度及专用自行车道几何特征 | 引入统一 `vClass="bicycle"` 建模与多性格骑行者分布，显式优化 **AV–Cyclist MinTTC、舒适度免急刹**与零骑行者碰撞 |
| **Gap 2：过度简化为手绘对称无信号十字路口** | 多采用人工构造的对称单交叉口，缺少真实城市专用自行车道横切（Right-Hook）、混行窄路及多路口信号配时与瓶颈溢流约束 | 基于 **UTBM Belfort 真实 OSM 路网**（同时覆盖四车道信号口+自行车专用道、混行次路及 57.8m 瓶颈衔接段），兼顾真实信号灯与无信号消融对照 |
| **Gap 3：忽略相邻车道遮挡与物理接触精度，导致策略过保守或误训** | 常见圆形距离/TTC 易对邻道平行错车误报风险；多车分别决策时缺乏针对“一车让行、邻车遮挡加速”的多 AV 协同显式评估 | 采用 **几何中心 + 4 轴 SAT 2D OBB-TTC** 消除并行误报、分离前向/交叉冲突与后车干扰，并通过 CTDE 多 AV 协同化解二次威胁 |
| **Gap 4：缺乏纯相对空间泛化验证与 VR 真人在环闭环** | 模型训练与测试绑定同一手绘路口，且缺少与真实人类骑行者的交互验证 | 设计严格 $SE(2)$ 不变的纯相对观测实现 **西侧双路口 → 东侧斜交汇口 Zero-Shot 泛化**，并打通 Unity VR（`Playerbike`）在线实验闭环 |

---

## 4.4 `[待补充]` 面向投稿的扩展文献梳理清单
> 建议后续使用 `/deep-research` 或 `zotero-cli` 系统补齐以下三支文献矩阵并完善本文件：
- **分支 A**：AV–Cyclist / AV–VRU 微观交互建模与行为预测（如右钩碰撞、让行博弈、社会力/博弈论模型）；
- **分支 B**：Safe MARL / 约束强化学习（CBF、Action Shielding、Right-of-Way Priority、Attention/GNN 交通表征）；
- **分支 C**：VR-SUMO 人机在环（HITL）微出行仿真平台与骑行者主观安全/生理指标评估文献。
