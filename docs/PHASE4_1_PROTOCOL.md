# Phase 4.1 — SOLID 论文核心主张与最小必要实验协议（定稿）

**基线版本**：分支 `1222` · 方法冻结 Commit `ae61dc604103ad91160d01bf452b0548a7bd432d`

**上位文档** [SOLID_NEXT.md](SOLID_NEXT.md)

[21 次训练任务清单](PHASE4_2_TRAINING_PLAN.csv) 列出每组的配置哈希、独立输出目录和从仓库根目录执行的命令。清单仅供准备，未执行训练。

**协议状态**：**已按 Codex Review 修订并冻结**（进入 Phase 4.2 工程落地；不修改已冻结的 M1/M2/M3 方法、不启动正式训练、不访问确认留出集 `3000–3099`）

---

## 1. 方法冻结范围与研究边界

### 1.1 固定实验场景

沿用 [south_base.yaml](../configs/env/south_base.yaml) 与 [south_9a.yaml](../configs/env/south_9a.yaml) 定义的 UTBM South 有信号单交叉口：

- **交通构成**：15 辆 passenger AV、10 名骑行者、0 辆 HDV；9 动作平滑离散控制（`keep, accel, strong_accel, decel, yield_stop, lane_left, lane_right, mild_accel, mild_decel`）；决策周期 0.2 s，物理子步 0.1 s；回合上限 600 决策步，评估开启 `drain_cyclists=True`。
- **路权冲突结构**：覆盖路网 [utbm_south.net.xml](../maps/utbm_south.net.xml) 节点 `401529235`（9 对横穿）与 `401529236`（3 对横穿、3 对汇入），合计 15 对候选路线组合；每个 54 s 信号周期包含 22 s 的 `g/G` 共同放行及 3 s `g/y`。
- **公共安全底线**：所有新版本环境配置均显式声明 `action.occ_stationary_ttc_speed_mps: 2.5` 与 `action.use_action_mask: true`。

### 1.2 冻结模块与显式排除项

| 类别 | 包含内容 | 处理口径 |
|---|---|---|
| **论文核心模块（冻结）** | M1 路权感知交互表征（整体模块）；M2 执行器一致预测式有序安全盾（完整安全系统，含 Fix 1–3.1b.1）；M3 语义分离纯安全内化（Phase 4.0–4.0.1） | 围绕三条核心主张开展最小必要对比与消融（7 组 RL × 3 种子 = 21 次训练） |
| **内部实现（不拆独立消融）** | Fix 3.1a 只读证据校验、Fix 3.1b 红灯持续制动协调、执行器硬限速与缓存保护；M1 中路权特征与相关性排序的子拆分（`A1-row`）；M2 中 Mask-only vs 有序投影的子拆分 | 论文表述严格受限于整模块归因，不声称未消融子机制独立有效 |
| **移出论文主线** | `B1-IPPO`、`A2-noshield`、Stage A 系数筛选；Fix 3.2/3.3/4；遮挡 Belief（`use_belief: false`）；Lagrangian Cost Critic（`use_lagrangian: false`）；CBF-QP；无信号交叉口；跨地图 OOD 宣称 | 保留历史配置只读兼容；明确单交叉口可见交互边界 |

---

## 2. 统一研究问题、三大核心主张与预设主指标

**统一研究问题（RQ）**：在具有明确路权关系的信号交叉口车骑交互场景中，如何使多智能体强化学习策略在骑行者享有优先权时主动形成安全、平顺且高效的让行决策，并在冲突区清空后及时起步，同时降低对外部安全干预的依赖？

### 主张 C1（对应 M1：路权感知交互表征）

- **科学假设**：在保持策略网络架构（Entity Attention + GRU）、隐藏层宽度（Entity embedding 48、GRU hidden 128）、实体槽位数量（6 骑行者 / 5 机动车）及安全机制一致的条件下，将当前连接与下游冲突区路权/沿路几何距离显式编码进策略观测并按冲突相关性排序骑行者槽位（`row_features: true`, `cyclist_slot_order: relevance`，Actor 输入由 110 维扩展至 224 维，中心化 Critic 同步读取该局部观测，安全盾保持解耦 110 维输入），检验 M1 能否减少接近路口时对优先骑行者的漏选，并改善定向冲突区的交互风险指标。
- **主张边界**：不声称输入投影层与 Critic 输入层参数量完全不变；C1 验证的是路权特征与相关性排序组成的**整体 M1 模块**（未设 `A1-row`，不得分别宣称两项子机制独立有效）；不读取骑行者未来路线或未来相位；不推断人类主观可预测性或跨地图迁移。

### 主张 C2（对应 M2：执行器一致的预测式有序安全盾）

- **科学假设**：相比旧版静态规则安全盾与旧执行器，采用与两子步动力学一致的有界执行器（[actuator.py](../src/marl_decision/envs/actuator.py)）及预测式有序安全盾（时间窗预览、进区前让行保持、提前舒适减速、红灯持续制动协调与完备有序概率投影），研究完整 M2 安全机制在在线干预层面（同权重 `shadow` vs `enforce`）和端到端系统训练层面（`S0` vs `A2-legacy`）对交互平顺性、路口内停车连贯性及约束完整性的影响。
- **主张边界**：`A2-legacy` 同时切换执行器与安全盾，其与 `S0` 的差异严格归因于**完整 M2 安全系统**，不得进一步拆分归因到预测窗口、执行器或概率投影单一组件；不声称构成 CBF 前向不变性证明或形式化零碰撞保证；红灯制动协调限于已验证的双停车余量条件（`dual_stopping_margin_red_braking`）与显式预览依据（`m2_preview_basis`）。

### 主张 C3（对应 M3：语义分离的纯安全约束内化）

- **科学假设**：在固定同一安全判据（`M1 + M2 enforce`）与统一历史系数 `0.008`（[ours_south_nolag.yaml](../configs/algo/ours_south_nolag.yaml)）的条件下，对比无内化（`off`, `coef=0.0`）、基于最终执行集合 $F_{\text{eff}}$ 的旧式内化（`legacy`: $-\log p_\theta(F_{\text{eff}})$）与基于回退前纯安全集合 $F_{\text{safe}}=E\cap S$ 且排除空安全集应急样本的语义分离内化（`safety_only`: $-\log p_\theta(F_{\text{safe}})$），检验内化目标语义变化对原始不安全概率质量 $D_{\text{unsafe}}$、自主安全选择率 $A_{\text{safe}}$、影子态（`m2=shadow`）策略自主安全性及保守代价的影响。
- **目标分歧诊断与负结果预案**：当 $F_{\text{safe}} = F_{\text{eff}}$ 时，$\mathcal{L}_{\text{legacy}}$ 与 $\mathcal{L}_{\text{int}}$ 数学恒等。为如实解释差异成因（或差异甚微的成因），训练 rollout 与正式评估均直接基于既有掩码附带记录：
  - 内化目标分歧率：$\rho_{\mathrm{diff}} = \frac{1}{N_{\mathrm{ne}}} \sum_{i=1}^{N_{\mathrm{ne}}} \mathbf{1}[F_{\mathrm{safe}, i} \neq F_{\mathrm{eff}, i}]$（`m3_target_divergence_rate` 及分子计数 `m3_target_divergence_count`）；
  - Recovery 排除的原始概率质量：$M_R = \frac{1}{N_{\mathrm{ne}}} \sum_{i=1}^{N_{\mathrm{ne}}} \sum_{a \in F_{\mathrm{safe}, i} \setminus F_{\mathrm{eff}, i}} p_\theta(a \mid s_i)$（`recovery_excluded_prob_mass`，以及分歧步条件均值 `recovery_excluded_prob_mass_on_divergent`）；
  - 应急空集计数：`safety_empty_decision_count`（单独统计，不混入非空分母 $N_{\mathrm{ne}}$）。
- **主张边界**：`0.008` 为历史对齐固定系数而非宣称最优值；**若正式实验表明 Recovery 与安全集合的分歧频率偏低、导致 `safety_only` 与 `legacy` 性能接近，将如实接受并报告该科学发现**，不通过扩大系数搜索或修改场景刻意制造差距；`shadow` 评估仅用于量化策略内化程度，不宣称脱离运行期护盾。

### 预设主观察量与共同约束性指标（避免事后挑指标）

- **C1 主观察量的可操作定义**（严格基于既有只读旁路 `conflicts.py` 与 `events.py` 直接产出，不引入未实现的启发式判据）：
  - **有效 PET 交互集合**：`main` 阶段内，在由 [conflicts.py](../src/marl_decision/envs/conflicts.py) 从路网提取的 15 对有向 AV–骑行者横穿/汇入冲突区上发生、且非重叠交互间隔不超过 `DEFAULT_MAX_INTERACTION_GAP_S = 15.0 s` 的定向冲突区交互事件（[events.py](../src/marl_decision/envs/events.py) `PETSummary` 中的 `valid_encounter_count = non_overlap_count + overlap_count`，自动排除 `expired_gap`、`timeout_uncleared`、`unmatched_entry` 与 `no_encounter`）。
  - **解释边界**　`g/G` 和 35 m 条件用于筛选潜在冲突暴露。主回合 PET 汇总按占用时间和交互间隔筛选，覆盖多种信号状态与通行顺序。漏选率衡量 Actor 输入覆盖，PET 衡量占用间隔。两者均不能单独确定让行起始时刻、提前量或同时占用的责任方。
  - **C1 可直接计算主观察量**：
    - **(a) `g/G` 35 m 潜在冲突骑行者漏选率**：来自 `phase1_events.exposure`（`conflicts.py` `summarize_exposure_and_missed_selection`，分别报告 `approaching` 仅接近与 `approaching_or_inside` 接近/在区内两种口径下的 `instance_missed_rate` 与 `decision_missed_rate`，并严格复用 `ObservationBuilder.select_visible_cyclists()` 按 Actor 自身 `cyclist_slot_order` 与 `max_cyclists` 计算，绝不以安全盾的最近排序替代）；
    - **(b) 定向冲突区事件级短 PET / 重叠风险占比与最小 PET**：来自 `phase1_events.events` 中 `main` 阶段 `PETSummary`（`events.py` `build_pet_summary`），报告综合短 PET / 重叠事件占比 `combined_risk_rate`（非重叠短 PET `0 <= PET < 1.5 s` 的 `short_non_overlap_pet_count` 与同时占用重叠 `PET < 0 s` 的 `overlap_count` 之和除以 `valid_encounter_count`）、分项 `short_non_overlap_pet_rate` / `overlap_rate` 及最小 PET `min_pet_s`；
    - 辅以解耦 `AV-Cyclist TTC < 2.0 s / < 3.0 s`（`ttc_av_cyclist_main` 的配对实例与物理子步风险率）及冲突区清空后起步延迟（`smoothness_main` 中按 `global` / `near_junction` / `potential_interaction_35m` / `interaction` 统计的 `mean_restart_delay_s` 与 `mean_stopped_restart_delay_s`）。

| 主张 | 预设主要观察量 | 辅助解释指标 | 共同约束性指标（全部主张须同时报告） |
|---|---|---|---|
| **C1 (M1)** | (a) `g/G` 35 m 潜在冲突骑行者漏选率（`approaching` & `approaching_or_inside`，按 Actor 槽位排序计算）；(b) `main` 阶段 15 冲突区定向交互事件级综合短 PET（`< 1.5 s`）/ 重叠占比（`combined_risk_rate`、`overlap_count`）与最小 PET（`min_pet_s`） | 分项 `short_non_overlap_pet_rate` / `overlap_rate`、解耦 `AV-Cyclist TTC < 2.0 s / < 3.0 s`、冲突区清空后起步延迟（`mean_restart_delay_s` / `mean_stopped_restart_delay_s`） | 总碰撞 / 车骑碰撞 / 车车碰撞 / `drain` 交接碰撞；AV 与骑行者双方通过率；AV 平均停车时间；事件级短 PET 与解耦 `AV-Cyclist TTC < 2s / < 3s` |
| **C2 (M2)** | 交互窗口绝对 Jerk 的 P99、路口内停车时间 | 极端负 Jerk（`≤ -30 m/s³`）、急刹起始次数、执行器不可达命令与 M2 `emergency` 回退次数 | 同上 |
| **C3 (M3)** | $D_{\mathrm{unsafe}}$（`raw_unsafe_prob_mass`）、$A_{\mathrm{safe}}$（`autonomous_safe_selection_rate`） | `m2=shadow` 自主表现、$\rho_{\mathrm{diff}}$、$M_R$、`safety_empty_decision_count`、分离的 Safety 干预率 vs Recovery 覆写率 | 同上 |

---

## 3. 冻结的最小必要实验矩阵（7 组 RL · 21 次正式训练）

### 3.1 跨组统一训练与选模约定

所有 7 组 RL 严格共享同一训练、并行 rollout、奖励与验证选模预算：

- **训练与 rollout 预算**：`total_timesteps: 614400`、`rollout_steps: 2048`、**固定并行 worker 数 `--num-envs 8`**（`2048 / 8 = 256` 步/worker，有效 rollout 槽位严格为 `2048`，整除无余数，精确 `300` 次 PPO 更新）、`num_minibatches: 8`、`update_epochs: 8`、`lr: 3.0e-4`、`lr_anneal: true`、`target_kl: 0.025`、`gamma: 0.99`、`gae_lambda: 0.95`、`use_action_mask: true`、`use_lagrangian: false`、`use_belief: false`。
- **奖励函数**：全部 7 组 RL 共享 [south_base.yaml](../configs/env/south_base.yaml) 的同一奖励配置，不做组别差异化调权。
- **周期验证与选模规则**：统一 `eval_interval_updates: 30`、`eval_min_steps: 40000`、`eval_episodes: 20`、`eval_seed: 10000`（固定验证集 `10000–10019`，每组 10 次验证共 200 局，21 次训练合计 4,200 局验证）。选模采用 [protocol.py](../src/marl_decision/protocol.py) 的词典序评分 `(feasible, composite_score)`：
  - **显式披露**：`composite_score` 包含 `mean_av_return` 与安全/效率惩罚项，属于**统一奖励前提下的共享选模评分**，并非完全独立于奖励函数的纯外部指标；
  - 20 局中单次碰撞即对应 5% 碰撞率，因此验证期零碰撞仅作选模筛选门槛，不能解释为已证明低碰撞率；
  - 每次训练同时归档 `best_model.pt` 与 `latest.pt`，主表统一按 `best_model.pt` 报告，并对核心组复核 `latest.pt` 一致性。

### 3.2 Table 1 — 系统级性能对比（4 组）

| 编号 | 方法 | 环境预设 YAML | 算法预设 YAML | 训练种子 | 训练次数 | 研究用途 |
|---|---|---|---|---|---:|---|
| `B0` | **IDM** | [south_9a_legacy_explicit.yaml](../configs/env/south_9a_legacy_explicit.yaml) | 规则基线（`--policy idm`） | — | 0 | 传统交通规则行为参考（SUMO `speedMode=31` vs RL `6`，不称严格上/下界） |
| `B2` | **MAPPO** | [south_9a_legacy_explicit.yaml](../configs/env/south_9a_legacy_explicit.yaml) | [solid_mappo.yaml](../configs/algo/solid_mappo.yaml) | `{0, 1, 2}` | 3 | 标准 CTDE 多智能体强化学习基线（无盾） |
| `B3` | **Legacy-Shield EGRU** | [south_9a_legacy_explicit.yaml](../configs/env/south_9a_legacy_explicit.yaml) | [solid_egru_legacy_shield.yaml](../configs/algo/solid_egru_legacy_shield.yaml) | `{0, 1, 2}` | 3 | 既有带安全盾 MARL 系统基线（110 维 + 旧执行器/旧盾 + `legacy` 内化 `0.008`） |
| `S0` | **SOLID Full** | [south_9a_m1_m2_enforce.yaml](../configs/env/south_9a_m1_m2_enforce.yaml) | [solid_m3_safety_only.yaml](../configs/algo/solid_m3_safety_only.yaml) | `{0, 1, 2}` | 3 | **完整方法（M1 + M2 `enforce` + M3 `safety_only` `0.008`）** |
| | **Table 1 合计** | | | | **9** | |

### 3.3 Table 2 — 核心贡献单因素消融（5 组，新增 12 次训练）

| 编号 | 方法 | 环境预设 YAML | 算法预设 YAML | 相对 `S0` 的控制变量 | 对应贡献 | 新增训练 |
|---|---|---|---|---|---|---:|
| `S0` | **SOLID Full** | `south_9a_m1_m2_enforce.yaml` | `solid_m3_safety_only.yaml` | 参考组 | 全部 | 复用 |
| `A1-none` | **w/o M1** | [south_9a_m2_enforce.yaml](../configs/env/south_9a_m2_enforce.yaml) | [solid_m3_safety_only.yaml](../configs/algo/solid_m3_safety_only.yaml) | 移除 M1（改回 110 维最近排序） | **C1** | 3 |
| `A2-legacy` | **Legacy Safety System** | [south_9a_m1_legacy_explicit.yaml](../configs/env/south_9a_m1_legacy_explicit.yaml) | [solid_m3_safety_only.yaml](../configs/algo/solid_m3_safety_only.yaml) | 换回旧执行器 + 旧安全盾 | **C2** | 3 |
| `A3-off` | **w/o Internalization** | [south_9a_m1_m2_enforce.yaml](../configs/env/south_9a_m1_m2_enforce.yaml) | [solid_m3_off.yaml](../configs/algo/solid_m3_off.yaml) | `shield_imitation_mode: off`, `coef: 0.0` | **C3** | 3 |
| `A3-legacy` | **Effective-mask Imitation** | [south_9a_m1_m2_enforce.yaml](../configs/env/south_9a_m1_m2_enforce.yaml) | [solid_m3_legacy.yaml](../configs/algo/solid_m3_legacy.yaml) | `shield_imitation_mode: legacy`, `coef: 0.008` | **C3** | 3 |
| | **Table 2 合计** | | | | | **12** |

### 3.4 Table 3 — 安全内化与在线干预机制分析（0 新增训练，复用已训权重）

所有 3 组 M3 模型（共 9 份权重）均在留出确认集 `3000–3099` 上配对运行两种评估环境：

| 已有模型 | Enforce 评估（`south_9a_m1_m2_enforce.yaml`） | Shadow 评估（[south_9a_m1_m2_shadow.yaml](../configs/env/south_9a_m1_m2_shadow.yaml)） | 研究问题 |
|---|:---:|:---:|---|
| `S0` (`safety_only`, `0.008`) | ✓ | ✓ | 同时回答 **C2 在线干预净效应**（同权重同执行器 `shadow` vs `enforce`）与 **C3 自主安全内化** |
| `A3-off` (`off`, `0.0`) | ✓ | ✓ | 无内化基线的 `enforce` 依赖度与 `shadow` 自身安全性 |
| `A3-legacy` (`legacy`, `0.008`) | ✓ | ✓ | 执行集合内化的 `enforce` 表现、`shadow` 自身安全性及与 `safety_only` 的分歧对照 |

### 3.5 案例与配对场景轨迹分析（0 新增训练）

从确认集 `3000–3099` 中抽取 1–2 个代表性 `g/G` 交互场景做**配对场景闭环对比**（明确区分"配对初始场景与相位下的闭环轨迹对比"，不称"相同交互状态下的分布对比"；仅当使用同一记录状态与历史离线重放时才讨论固定状态分布差异）。标准 100 局 `run_baseline.py` 汇总仅输出整局与决策池化的 M3 指标（不做逐决策信号相位或交互事件窗口自动关联，不承诺 100 局自动相位分层 M3 统计表）；任何按信号相位或交互时段对 $D_{\text{unsafe}}, A_{\text{safe}}, \rho_{\text{diff}}, M_R$ 的逐帧检查仅限于对上述 1–2 个案例场景启用可选 `--export-xai-json` 导出的轨迹帧。

### 3.6 总预算汇总

- **独立 RL 方法组**：7 组（`B2, B3, S0, A1-none, A2-legacy, A3-off, A3-legacy`）
- **正式训练次数**：7 × 3 种子 = **21 次**（Stage A = 0，可选子消融 = 0）
- **正式训练总环境步数**：21 × 614,400 = **12,902,400 步**；训练期验证总计 21 × 200 = **4,200 局**
- **最终确认评估**：Table 1/2 共 8 组（IDM 1 + 7 RL × 3 种子 = 22 轮 × 100 局）+ Table 3 额外 `shadow`（3 RL × 3 种子 = 9 轮 × 100 局）= **31 轮 × 100 局**，每轮通过 `run_baseline.py --phase1-events --split confirm` 在单次闭环运行内同时产出基础指标、M3 指标与 Phase 1 事件级指标。

---

## 4. 种子隔离、防泄漏与统计协议

### 4.1 互不重叠的五段种子分区（已在 `protocol.py` 与 `ppo.py` 机械强制）

| 用途 | 种子范围 | 规模 | 隔离约束 |
|---|---|---|---|
| **筛选训练与评估（保留接口）** | 训练 `{1000, 1001, 1002}`；评估 `1000–1099` | 3 / ≤100 局 | 本轮正式实验取消 Stage A 系数筛选；`--split screening` 机械校验完整闭区间 `[seed, seed + episodes - 1] ⊆ [1000, 1099]` 且禁用 OOD 环境 |
| **正式确认训练** | **`{0, 1, 2}`** | 3 | `--split confirm` 校验 |
| **周期验证与选模** | **`10000–10019`** | 20 局 | 全部 7 组 RL 统一固定，不随 `args.seed` 漂移；`10000–10099` 整段保留 |
| **开发回归集（已污染）** | **`2000–2099`** | 3 / 100 局 | `--split regression` 专用（机械校验 `[seed, seed + episodes - 1] ⊆ [2000, 2099]`），**禁止进入论文确认主表与消融结论** |
| **论文最终确认留出集** | **`3000–3099`** | **100 局** | `--split confirm` 严格校验闭区间恰好等于 `[3000, 3099]`（`seed=3000, episodes=100`）；Phase 4.2 阶段严禁运行；在既有记录未见重叠前提下启用 |
| **训练期回合随机种子** | `[0, 2^31 - 1)` 排除保留段 | 动态 | `sample_isolated_training_seed()` 机械排除 `[0..99], [1000..1099], [2000..2099], [3000..3099], [10000..10099]` |

### 4.2 统计报告规范（严格区分训练随机性与场景随机性）

1. **禁止将 3 种子 × 100 场景视作 300 个独立训练样本**。
2. **跨训练种子汇总（$n=3$）**：主表对全部学习方法报告 3 个训练种子的 `mean ± std`，附录提供逐种子完整结果。
3. **配对效应量与场景 Bootstrap CI（$n=100$）**：对核心成对比较（`S0` vs `B3`, `S0` vs `A1-none`, `S0` vs `A2-legacy`, `S0` vs `A3-off`, `S0` vs `A3-legacy`, `S0 enforce` vs `S0 shadow`）：
   - 按相同训练种子 $k \in \{0,1,2\}$、相同确认场景 $s \in \{3000,\dots,3099\}$ 计算配对差值 $\Delta_{k,s}$；
   - 对每个场景先跨 3 个训练种子取均值得 $\bar{\Delta}_s = \frac{1}{3}\sum_{k=0}^{2} \Delta_{k,s}$，再对 $\{\bar{\Delta}_s\}_{s=3000}^{3099}$ 执行 10,000 次场景 Bootstrap 计算 95% 置信区间；
   - 论文须明确声明：该置信区间反映**给定已训模型下的场景抽样不确定性**，不替代训练随机性的不确定程度。不对全部指标机械执行多重 Wilcoxon 检验，以主指标效应量与配对区间为主。

---

## 5. 统一评测指标、TTC 口径与 Main/Drain 边界

1. **旧版 TTC 阈值命名修正**：环境配置 [south_base.yaml:76](../configs/env/south_base.yaml#L76) 中 `reward.ttc_threshold` 为 `2.0 s`，[av_cyclist_env.py:315](../src/marl_decision/envs/av_cyclist_env.py#L315) 将其传给旧版 `MetricsTracker`。因此 `av_cyclist_ttc_risk_rate_pct` 反映的是 `TTC < reward.ttc_threshold`（South 下为 `< 2.0 s`），而非 `< 3.0 s`。Phase 4.2 已修正 `protocol.py`、`train.py` 与 `run_baseline.py` 的展示命名；**严格解耦的 `AV-Cyclist TTC < 2.0 s` 与 `< 3.0 s` 均以只读旁路 `envs/events.py` 输出为准**。
2. **主回合（`main`）与清空阶段（`drain`）边界**：
   - `run_baseline.py` 在调用 `drain_remaining_cyclists()` 前保留 `main` 阶段快照，显式记录 `main_total_substeps`、`drain_substeps`、`main_total_collisions`、`main_cyclist_collisions`、`drain_only_collisions`、`main_gridlock`、`drain_gridlock`、`main_cyclist_passing_rate` 与 `drain_handed_over_av_cyclist` / `drain_handed_over_av_motor`；
   - `--phase1-events` 旁路采集同时按 `main` / `drain` / `cross_phase` 严格分桶输出事件级 PET、解耦 TTC、物理子步 Jerk（`global` / `near_junction` / `potential_interaction_35m` / `interaction`）、清空后起步延迟、暴露/漏选与完整性不变量。
3. **M3 指标、分层边界与缺失语义**：
   - 逐局与汇总同时导出 `safety_diag_available`、`raw_unsafe_prob_mass`（$D_{\text{unsafe}}$）、`autonomous_safe_selection_rate`（$A_{\text{safe}}$）、`safety_nonempty_decision_count`、`safety_empty_decision_count`、`m3_target_divergence_count`、`m3_target_divergence_rate`（$\rho_{\text{diff}}$）、`recovery_excluded_prob_mass`（$M_R$）、`recovery_excluded_prob_mass_on_divergent`；
   - **分层边界**：标准 100 局 `run_baseline.py` 汇总严格报告整局均值与跨局决策加权池化的 M3 指标，不与逐决策信号相位或 Phase 1 事件窗口自动关联；不生成自动化 100 局相位分层 M3 汇总表，按相位或交互时段检查 M3 行为仅限于对个别案例场景启用 `--export-xai-json` 导出的逐帧追踪；
   - 汇总时按 `safety_nonempty_decision_count`（条件 $M_R$ 按 `m3_target_divergence_count`）精确加权池化；不可用或历史旧 JSON 一律返回 `None`，混合/残缺/计数矛盾直接抛 `ValueError`，严禁静默填 `0.0`。

---

## 6. Phase 4.2 工程落地验收清单

- [x] 按 Codex Review 修订并冻结本协议（7 组 RL / 21 次正式训练 / 无 Stage A / 统一 `num_envs=8` / 20 局周期验证 / 100 局确认集 `3000–3099`）
- [x] `protocol.py` + `ppo.py`：更新 `CONFIRM_EVAL_SEEDS={3000}`、`DEV_REGRESSION_EVAL_SEEDS={2000}`、`RESERVED_EVAL_SEED_RANGES`、训练种子隔离采样、`CYC_TTC_RISK_GATE_PCT` 修正命名与选模评分透明化
- [x] `buffer.py` + `ppo.py`：利用既有掩码在 rollout 与 `CheckpointPolicy` 中记录 $\rho_{\text{diff}}$、`M_R` 与分歧计数（零改动 M1/M2/M3 损失与执行逻辑）
- [x] `run_baseline.py` + `train.py`：补齐 M3 + 分歧指标的单进程/并行导出与加权池化、main/drain 分离字段、真实 TTC 阈值标签、`--phase1-events` 单次闭环只读旁路采集，以及 `train.py` 的 `num_envs` / rollout 预算校验
- [x] 新建版本化 YAML 预设（`configs/env/south_9a_{legacy_explicit,m1_legacy_explicit,m2_enforce,m1_m2_enforce,m1_m2_shadow}.yaml` 与 `configs/algo/solid_{mappo,egru_legacy_shield,m3_safety_only,m3_off,m3_legacy}.yaml`），历史配置保持不变
- [x] 软件正确性、配置解析、统计聚合、只读旁路 OFF/ON 一致性与全量回归测试通过（Phase 4.2.2 修正 `CheckpointPolicy` 应急回退下 `raw_act == emergency_pick` 导致的 `safety_blocked` 计数越界，全量 `330/330` 通过，`git diff --check` 干净；未触碰确认集 `3000–3099`）
