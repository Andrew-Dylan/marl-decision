# 03. 数学建模、理论推导与证明

本文档严格对应当前代码实现（[observation.py](../../src/marl_decision/envs/observation.py)、[reward.py](../../src/marl_decision/envs/reward.py)、[av_cyclist_env.py](../../src/marl_decision/envs/av_cyclist_env.py)、[metrics.py](../../src/marl_decision/envs/metrics.py)）给出的冻结版 Phase 2 数学定义。

---

## 3.1 Dec-POMDP 形式化定义

将城市混合交通中 $N_{\text{av}}$ 辆自动驾驶车辆（AV）与骑行者、人类驾驶车辆（HDV）的协同决策建模为离散时间分散式部分可观测马尔可夫决策过程（Dec-POMDP）：

$$\mathcal{M} = \langle \mathcal{I}, \mathcal{S}, \{\mathcal{A}_i\}_{i \in \mathcal{I}}, \mathcal{P}, \{\Omega_i\}_{i \in \mathcal{I}}, \mathcal{O}, \{R_i\}_{i \in \mathcal{I}}, \gamma \rangle$$

- **智能体集合 $\mathcal{I} = \{\text{av}_0, \dots, \text{av}_{N_{\text{av}}-1}\}$**：同构且策略参数共享；骑行者（`vClass == "bicycle"`）与背景 HDV 构成环境动态的一部分。
- **决策与物理双时间尺度**：底层物理步长 $\Delta t_{\text{sim}} = 0.1\text{ s}$（10 Hz），用于运动学更新、碰撞检测与 OBB-TTC 计算；RL 决策步长 $\Delta t_{\text{rl}} = K_{\text{rep}} \cdot \Delta t_{\text{sim}} = 2 \times 0.1 = 0.2\text{ s}$（5 Hz）。
- **折扣因子**：$\gamma = 0.99$（见 `configs/algo/{ippo,mappo}.yaml`）。

---

## 3.2 运动学坐标系与纯相对观测空间（$53$ 维）

### 3.2.1 几何中心校正（SUMO 航向约定）
SUMO 航向角 $\theta_i$ 定义为正北（$+y$）为 $0^\circ$、顺时针递增，故单位航向向量与左向法向量分别为：

$$\mathbf{u}_i = (\sin \theta_i,\ \cos \theta_i)^\top, \qquad \mathbf{n}_i = (-\cos \theta_i,\ \sin \theta_i)^\top$$

由于 SUMO `traci.vehicle.getPosition()` 返回前保险杠中心 $\mathbf{p}_i^{\text{front}}$，在 `collect_snapshot()` 中回退半车长得到真实二维几何中心：

$$\mathbf{p}_i = \mathbf{p}_i^{\text{front}} - \frac{L_i}{2}\mathbf{u}_i$$

并对实测加速度做幅值截断 $a_i \in [-6.0, 4.0]\ \text{m/s}^2$，防止 Unity `MoveToXY` 位置更新引入瞬时加速度尖峰。

### 3.2.2 局部观测向量 $o_i \in \mathbb{R}^{53}$
每个活跃 AV 的局部观测由 5 部分拼接，**完全不含任何全局地图坐标 $(x,y)$ 与全局绝对航向角**：

1. **自车基本特征（6 维）**：
   $$\left[\frac{v_i}{v_{\max}},\ \text{clip}\!\left(\frac{a_i}{5.0}, -1, 1\right),\ \text{clip}\!\left(\frac{d_i^{\text{rem}}}{D_{\text{rem}}}, 0, 1\right),\ \hat{\ell}_i,\ \min\!\left(\frac{d_i^{\text{junc}}}{R}, 1\right),\ \mathbb{I}_{\text{junc}}(i)\right]$$
   其中 $v_{\max}=13.89\text{ m/s}$，$D_{\text{rem}}=200.0\text{ m}$（截断剩余路程替代依赖全长的进度比例），感知半径 $R=60.0\text{ m}$，$\hat{\ell}_i$ 为归一化车道序号。
2. **下个路口转向意图（3 维，One-Hot）**：来自 `getNextLinks()` 的 $[\mathbb{I}_{\text{left}}, \mathbb{I}_{\text{straight}}, \mathbb{I}_{\text{right}}]$。
3. **前方信号灯特征（2 维）**：$[\min(d_i^{\text{tls}}/R, 1),\ \mathbb{I}_{\text{green/none}}(i)]$。
4. **Top-$K_c$ 最近骑行者（$K_c=2$，共 $2 \times 6 = 12$ 维）**：按距离排序取感知范围 $R$ 内骑行者，并投影到自车航向坐标系：
   $$\Delta s_\parallel = (\mathbf{p}_j - \mathbf{p}_i)\cdot \mathbf{u}_i,\quad \Delta s_\perp = (\mathbf{p}_j - \mathbf{p}_i)\cdot \mathbf{n}_i,\quad \Delta v_\parallel = (\mathbf{v}_j - \mathbf{v}_i)\cdot \mathbf{u}_i,\quad \Delta v_\perp = (\mathbf{v}_j - \mathbf{v}_i)\cdot \mathbf{n}_i$$
   槽位编码为 $\left[1,\ \frac{\Delta s_\parallel}{R},\ \frac{\Delta s_\perp}{R},\ \frac{\Delta v_\parallel}{15},\ \frac{\Delta v_\perp}{15},\ \min\!\left(\frac{\text{TTC}_{ij}}{5.0}, 1\right)\right]$；不足 $K_c$ 个时零填充（掩码位为 $0$）。
5. **Top-$K_v$ 最近冲突车辆（$K_v=5$，共 $5 \times 6 = 30$ 维）**：同航向系投影，第 6 维为 $\mathbb{I}_{\text{av}}(j)$。

**命题 1（局部观测的刚体平移与旋转不变性）**：设全体车辆坐标与航向同时施加刚体变换 $\mathbf{p}' = \mathbf{R}(\alpha)\mathbf{p} + \mathbf{t}$，$\mathbf{v}' = \mathbf{R}(\alpha)\mathbf{v}$，$\mathbf{u}' = \mathbf{R}(\alpha)\mathbf{u}$，$\mathbf{n}' = \mathbf{R}(\alpha)\mathbf{n}$。因为内积满足 $(\mathbf{R}(\alpha)\mathbf{a}) \cdot (\mathbf{R}(\alpha)\mathbf{b}) = \mathbf{a}\cdot\mathbf{b}$ 且平移向量 $\mathbf{t}$ 在差值 $\mathbf{p}_j - \mathbf{p}_i$ 中消去，故 $\Delta s_\parallel, \Delta s_\perp, \Delta v_\parallel, \Delta v_\perp$ 与 $\text{TTC}_{ij}$ 均严格不变，从而 $o_i$ 严格满足二维欧几里得群 $SE(2)$ 不变性（已在 `tests/test_env_api.py` 通过 `(+500, +300)` 平移与 `+37°` 旋转数值验证，误差 $<10^{-5}$）。

---

## 3.3 固定容量区域相对全局状态 $s_t \in \mathbb{R}^{228}$

为支撑 MAPPO 集中式 Critic 跨难度迁移与在途车辆数动态变化，定义固定容量槽位（均以活跃区域中心 $\mathbf{c} = (c_x, c_y)$ 为原点、缩放尺度 $S = 200.0\text{ m}$）：
- **AV 槽位**：$12 \times 6 = 72$ 维，`[exists, (x-cx)/S, (y-cy)/S, vx/15, vy/15, speed/15]`；
- **Cyclist 槽位**：$6 \times 6 = 36$ 维，同上格式；
- **HDV 槽位**：$20 \times 5 = 100$ 维（按距 $\mathbf{c}$ 由近及远排序），`[exists, (x-cx)/S, (y-cy)/S, vx/15, vy/15]`；
- **TLS 相位槽位**：$10 \times 2 = 20$ 维（按信号灯 ID 排序），`[green_ratio, clip((t_next - t)/45.0, 0, 1)]`。

总计 $72 + 36 + 100 + 20 = 228$ 维（初始化阶段校验实际数量不超过槽位上限，防止静默截断）。

---

## 3.4 零漂移对称 7 动作空间、动作掩码与黄灯两难区

### 3.4.1 离散动作集与零漂移性质
$$\mathcal{A} = \{\text{keep}(0),\ \text{accel}(+2.0),\ \text{strong\_accel}(+2.5),\ \text{decel}(-1.0),\ \text{yield\_stop}(-3.5),\ \text{lane\_left}(0),\ \text{lane\_right}(0)\}$$

**命题 2（均匀探索零纵向漂移）**：纵向加速度和为 $0 + 2.0 + 2.5 - 1.0 - 3.5 + 0 + 0 = 0.0\ \text{m/s}^2$，故在均匀随机初始策略下期望纵向加速度 $\mathbb{E}[\Delta a] = 0$，从机制上避免了旧版不对称动作（期望为负）导致的“未训练即停死”现象。

### 3.4.2 动作掩码与黄灯两难区约束
每步返回 `action_mask` $\in \{\text{True}, \text{False}\}^7$（保证永不全假）：
- **变道合法性**：`lane_left` / `lane_right` 仅在非交叉口、目标相邻车道存在、允许 `passenger` 通行、且实况仿真中 `conn.vehicle.getBestLanes()` 判定 `allowsContinuation == True` 时放行；
- **红灯与黄灯两难区判定**：设紧急制动能力 $b_{\text{yield}} = 3.5\ \text{m/s}^2$，最小物理刹停距离与触发距离为：
  $$d_{\min\text{-stop}}(v) = \frac{v^2}{2 b_{\text{yield}}} + 1.5, \qquad d_{\text{trig}}(v) = \max\!\left(8.0,\ \frac{v^2}{6.0} + 4.0\right)$$
  - 当遇到红灯（`r`/`R`）且 $d_{\text{tls}} \le d_{\text{trig}}(v)$ 时触发停车护栏，掩码屏蔽 `{keep, accel, strong_accel}`；
  - 当遇到黄灯（`y`/`Y`）且处于不可刹停两难区 $d_{\text{tls}} < d_{\min\text{-stop}}(v)$ 时，**不触发停车护栏**，允许 AV 安全加速清尾通过路口；仅当 $d_{\min\text{-stop}}(v) \le d_{\text{tls}} \le d_{\text{trig}}(v)$ 时触发停车。
- **路口转弯限速**：目标车速受 `min(max_speed, allowed_speed)` 约束，保留 SUMO 内部交叉口真实转弯限速。

---

## 3.5 连续二维有向矩形（OBB / SAT）TTC 推导

为消除各向同性圆形包络对相邻平行车道的误报，将两车建模为以几何中心 $\mathbf{p}_1, \mathbf{p}_2$ 为中心、半长/半宽膨胀（总裕度 $m = 0.30\text{ m}$）的二维有向矩形：

$$h_{l,k} = \frac{L_k + m}{2}, \qquad h_{w,k} = \frac{W_k + m}{2}, \qquad k \in \{1,2\}$$

**平行车道零误报数值校验**：对小汽车（$W_1 = 1.8\text{ m}$）与邻道自行车（$W_2 = 0.65\text{ m}$），合并膨胀半宽为 $\frac{1.8 + 0.65}{2} + 0.30 = 1.525\text{ m} < 2.4\text{ m}$（UTBM 相邻自行车道中心距）；对相邻机动车道两辆小汽车，合并膨胀半宽为 $1.8 + 0.30 = 2.10\text{ m} < 3.2\text{ m}$。沿横向分离轴投影 $|(\mathbf{p}_2 - \mathbf{p}_1)\cdot \mathbf{n}_1| > R_{\mathbf{n}_1}$ 且相对横向速度为 $0$，因此**并行错车或同向邻道超车的 OBB-TTC 恒等于扫描上限 $H = 5.0\text{ s}$**。

在分离轴定理（SAT）的 4 个单位分离轴 $\mathbf{a} \in \{\mathbf{u}_1, \mathbf{n}_1, \mathbf{u}_2, \mathbf{n}_2\}$ 上，联合投影半径为：

$$R(\mathbf{a}) = \left(h_{l,1}|\mathbf{u}_1\cdot\mathbf{a}| + h_{w,1}|\mathbf{n}_1\cdot\mathbf{a}|\right) + \left(h_{l,2}|\mathbf{u}_2\cdot\mathbf{a}| + h_{w,2}|\mathbf{n}_2\cdot\mathbf{a}|\right)$$

令相对初位移 $d_0(\mathbf{a}) = (\mathbf{p}_2 - \mathbf{p}_1)\cdot\mathbf{a}$、相对速度 $d_v(\mathbf{a}) = (\mathbf{v}_2 - \mathbf{v}_1)\cdot\mathbf{a}$，在每个轴上求线性重叠时间区间 $[t_0(\mathbf{a}), t_1(\mathbf{a})]$ 并与 $[0, H]$ 求交：

$$t_{\text{enter}} = \max\!\left(0,\ \max_{\mathbf{a}} t_0(\mathbf{a})\right), \qquad t_{\text{exit}} = \min\!\left(H,\ \min_{\mathbf{a}} t_1(\mathbf{a})\right)$$

- 若 $t_{\text{enter}} > t_{\text{exit}}$，在 $[0, H]$ 内必存在至少一个分离轴分离，返回 $H$；
- 若 $t_{\text{enter}} \le 0$（$t=0$ 已重叠），仅当正在相互接近（$(\mathbf{p}_2 - \mathbf{p}_1)\cdot(\mathbf{v}_2 - \mathbf{v}_1) < 0$）或中心重合时返回 $0.0$，正在驶离则返回 $H$；
- 否则返回精确首次接触时间 $t_{\text{enter}} \in (0, H]$。

在风险指标与奖励中进一步通过 `is_forward_or_crossing_conflict(ego, other)` 过滤掉双方近静止排队（$v_1,v_2 < 0.25\text{ m/s}$）与正后方同向追随车（$\Delta s_\parallel < -0.5 L_1$ 且 $\mathbf{u}_1\cdot\mathbf{u}_2 > 0.7$）。

---

## 3.6 多目标因果归因奖励函数

单个决策步（聚合子步 $0.1\text{ s} \times 2$）的标量奖励为：

$$r_{i,t} = s \cdot \left(w_c r_c + w_T r_T + w_e r_e + w_p r_p + w_g r_g + w_{\text{idle}} r_{\text{idle}} + w_{\text{cyc}} r_{\text{cyc}}\right)$$

当前参数（`configs/env/base.yaml`）：缩放系数 $s = 0.1$，各分项定义为：
- **碰撞惩罚**：撞到机动车 $w_c = -100.0$；撞到骑行者 $w_{\text{cyc-coll}} = -200.0$；
- **指数 TTC 风险惩罚**（$w_T = -10.0$，阈值 $T=3.0\text{ s}$，衰减率 $\kappa = 1.5$）：
  $$r_T(\tau) = \begin{cases} \dfrac{\exp(\kappa(T - \tau)) - 1}{\exp(\kappa T) - 1}, & \tau < T \\ 0, & \tau \ge T \end{cases}$$
  满足 $r_T(T)=0$、$r_T(0)=1$ 且随 $\tau \to 0$ 严格单调凸增惩罚；
- **速度效率与纵向进度**：$w_e = 1.0$（正比于 $v_i / v_{\max}$）、$w_p = 0.5$（单位为前进距离增量 $\Delta d \ge 0$）、安全到达奖励 $w_g = 20.0$；
- **因果归因怠速惩罚**（$w_{\text{idle}} = -0.2$）：仅当 $v_i < 0.3\text{ m/s}$ 且**不满足**以下任一正当停车条件时扣除：
  1. 前方红灯停车（$\neg\text{green\_or\_none} \land d_i^{\text{tls}} \le 15\text{ m}$）；
  2. 前车排队跟随（$d_{\text{leader}} \le 8.0\text{ m}$）；
  3. 主动礼让位于自车前方冲突锥内（$\Delta s_\parallel > -1.0\text{ m},\ |\Delta s_\perp| \le 4.5\text{ m},\ d \le 15\text{ m}$）或存在 OBB-TTC 冲突（$< 3.0\text{ s}$）的骑行者；
- **因果归因骑行者舒适度惩罚**（$w_{\text{cyc}} = -3.0$）：包含两部分：(a) AV 与骑行者的 OBB 表面最小距离低于 `safe_clearance_m = 2.5 m` 时的侵入惩罚；(b) 骑行者发生急刹（$a_{\text{cyc}} < -2.0\text{ m/s}^2$）**且**骑行者并非因自身红灯制动（$\text{green\_or\_none} \lor d_{\text{cyc}}^{\text{tls}} > 15\text{ m}$）**且**该 AV 位于骑行者前方冲突锥或处于活跃 OBB-TTC 冲突中。

---

## 3.7 Phase 2 基线算法公式与待补理论

- **CTDE MAPPO / IPPO（`configs/algo/{ippo,mappo}.yaml`）**：采用带掩码的策略梯度（裁剪系数 $\epsilon = 0.2$）+ 广义优势估计（GAE，$\lambda = 0.95$）+ 熵正则（系数 $0.01$）。其中 MAPPO Critic 接收固定容量全局状态 $s_t \in \mathbb{R}^{228}$（或 $[s_t, o_i]$ 拼接），IPPO Critic 接收局部观测 $o_i \in \mathbb{R}^{53}$；Rollout 采样阶段须利用 `infos[agent]["active"]` 屏蔽未发车等待步，避免全零样本污染优势与价值估计。
- **`[待补充]` 论文创新模块的理论推导与安全性/收敛性证明**（将在 Phase 2C 设计创新模块时补充定理与证明过程）。
