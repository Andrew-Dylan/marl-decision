# 06. 待开展的实验及具体实验设计

围绕博士课题第三主线与核心科学问题（RQ1–RQ4），设计以下 4 组递进式实验。所有学习型方法均在 **`utbm_2int.net.xml` + 真实 `carFollowModel="IDM"` + `--collision.mingap-factor 0.0`** 冻结环境上训练，每组汇报 **5 个独立随机种子（`seed ∈ {0, 1, 2, 3, 4}`）的 `mean ± std`**。

---

## 6.1 实验一：主对比实验（Algorithm Comparison across Traffic Densities）

- **实验目的**：验证不同集中/分散式 MARL 算法在 Easy（`0.43 veh/s`，12/28）、Medium（`0.86 veh/s`，24/28）、Hard（`1.29 veh/s`，36/28）三档交通密度下的安全与通行表现（回答 **RQ1 & RQ2**）。
- **对比方法矩阵**：
  1. `Random`（均匀随机合法掩码动作，下界基准）
  2. `SUMO-IDM`（`baseline_speed_mode=31`，传统规则自动驾驶基线）
  3. `IPPO`（分散式共享参数 PPO，仅局部 53 维观测）
  4. `MAPPO`（CTDE 集中式 Critic 消费 228 维全局状态 + 参数共享 Actor）
  5. `QMIX`（基于单调价值分解的离散协同算法）
  6. `[待 Phase 2C 设计]` **论文提出的改进方法**（如骑行者风险感知注意力 + 协同安全机制）
- **核心评估指标**（评估模式统一开启 `--drain-cyclists`；主表一律使用 **raw 全样本**，`Gridlock Rate` 与 `valid` 仅作异常诊断列，不得用于剔除 RL 失败回合）：
  - `Collision Rate (%)` 与 `Cyclist Collision Rate (%)`
  - `MinTTC (s)`、`TTC<3s Risk Rate (%)` 与 **专用指标 `CycMinTTC (s)`、`CycTTC<3s (%)`**
  - `AV Passing Rate (%)`、`Cyclist Passing Rate (%)`、`AV Mean Speed (m/s)`、`Cyclist Mean Speed (m/s)`
  - `AVSpwn`（发车完整率）、`MaxConnQ`（57.8 m 瓶颈排队）、`AV Timeout Rate`、`Gridlock Rate`、`AV Mean Stop Time` 与 `Mean AV Return`

---

## 6.2 实验二：核心机制消融实验（Ablation Studies）

在 `utbm_medium` / `utbm_hard` 上通过逐项开关验证各模块必要性：
1. **信号灯环境消融（Signalized vs. Unsignalized）**：通过 `--discard-tls` 导出无信号版本 `utbm_2int_unsignalized.net.xml`，评估纯无信号路权博弈下（类似 Feng et al. 2026）各算法表现。
2. **动作掩码消融（`use_action_mask: true vs. false`）**：检验非法变道屏蔽与红绿灯护栏对收敛速度与碰撞率的贡献。
3. **集中式 Critic 消融（MAPPO vs. IPPO）**：定量对比 228 维全要素全局状态（含 HDV + TLS 相位）相对于纯局部 Critic 在多 AV 协同（尤其是遮挡/右转冲突）上的增益。
4. **局部转向意图消融（`include_turn_intent: true vs. false`）**：验证 3 维下路口转向意图对识别右转横切骑行者冲突的必要性。
5. **骑行者舒适度与因果归因消融（`w_cyclist_comfort` 开关）**：验证舒适度惩罚项是否在不损害 AV 通行效率的前提下降低骑行者急刹次数、提升骑行者均速。

---

## 6.3 实验三：课程学习与跨路口零样本泛化（Curriculum & Zero-Shot Generalization）

- **课程迁移（Curriculum Transfer）**：对比“在 `utbm_hard` 从头训练” vs. “`utbm_easy -> utbm_medium -> utbm_hard` 逐级加载权重微调”（得益于 53/228/7 维度完全恒定），比较样本效率与最终零碰撞稳定性。
- **跨路口空间零样本泛化（Zero-Shot Generalization，回答 RQ3）**：
  - 将 `utbm_2int` 上训练好的策略权重**不做任何微调（Zero-Shot）**，直接部署到 `utbm_trimmed.net.xml` 的两个全新测试环境：
    1. **未见拓扑测试区**：东侧 `Rue Suzanne Noël`（公交+自行车专用道）斜向汇入 `Boulevard Anatole France` / `Rue George Sand` Y 型路口（几何与训练区完全不同）；
    2. **整圈连续 1.3 km 评估**：完整 UTBM 4 路口闭环，验证策略在长时程跨多路口连续行驶中的稳定性（此时需接线 `episode.mode: full_loop` 与 `active_zones` 路由生成）。

---

## 6.4 实验四：Unity VR 真人在环交互实验（Human-in-the-Loop，Phase 3）

- **实验平台**：`configs/env/utbm_vr.yaml`（指向 `utbm_trimmed.net.xml`）+ `scripts/eval_vr_bridge.py`（`mode: online_vr`, `backend: traci`）+ Unity VR 固定自行车骑行台（`player_bike` 通过 `MoveToXY` 实时注入 SUMO）。
- **实验分组（拟采用受试者内对照设计 `[待与导师确认具体实验方案与伦理审批]`）**：
  - 对照组 A：周围 AV 由传统 `SUMO-IDM` 控制；
  - 实验组 B：周围 AV 由本文最优 **MARL 协同策略**实时驱动。
- **采集数据**：除 SUMO 侧 `CycMinTTC`、净距与骑行者速度剖面外，同步记录受试者踏频/刹车/转向操作波动及主观安全感/舒适度问卷评分（回答 **RQ4**）。
