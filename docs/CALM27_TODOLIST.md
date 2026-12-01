# CALM-27 会议论文推进 Todo List（纯仿真 6 页版）

> **目标会议**：The 4th International Workshop on Causality, Agents and Large Models ([CALM-27](https://www.ciad-lab.fr/calm-27/))，ANT 2027 联合工作坊（2027-04-13~15，荷兰代尔夫特）  
> **实际截稿日**：**2026-12-24**（内部延期后，距 11-28 共 26 天）  
> **出版与格式硬约束**：Elsevier *Procedia Computer Science*（EI / Scopus / DBLP 检索）；**严格 ≤ 6 页**（含全部图表与参考文献），**严禁修改官方模板字体与页边距**。  
> **范围边界**：本 Todo List 专注于**纯仿真闭环**完成论文，**不包含 Unity VR 真人骑行台联调**（VR 部分留作后续扩展期刊版）。  
> **核心评审标准**：*Causality（因果归因）+ Agents（多智能体决策）+ Ante-hoc XAI（决策前可解释性）*。  
> **全局实验纪律**：所有阶段三及后续调参、筛选、消融与确认实验均须严格遵守 [`docs/EXPERIMENT_PROTOCOL.md`](./EXPERIMENT_PROTOCOL.md)（YAML 隔离、单变量、Screening `1000/1001/1002` vs Confirmation `0/1/2` 种子隔离、串行并发上限与两轮止损规则）。

---

## 常用缩写与配置速查

- **`M0 / M1 / M2 / M3 / M4`**：项目里程碑 0~4（M0 基准体检、M1/M2 基础 RL、M3 在线盲区信念、M4 Conformal 安全护盾）。
- **`G1 / G2`**：门控实验 1（遮挡暴露度审计）/ 门控实验 2（离线监督盲区预测可行性）。
- **`utbm_easy_v2` / `utbm_medium_v2` / `utbm_hard_v2`**：MDP v2 三档交通密度配置（12 / 24 / 36 车，开启 5 射线真实视线遮挡、92 维观测、`sidepath_aware` 专用道与混行街路线）。
- **`Oracle-IDM`**：SUMO 全视野规则基线（可穿墙看到被挡自行车，作为理想上界参考）。
- **`Occluded-IDM`**：受同等视线遮挡限制的规则基线（主要被打败的传统对比对象）。
- **`IPPO` / `MAPPO-EntityAttn-GRU`**：独立 PPO 基线 / 集中训练分散执行 + 实体注意力 + GRU 记忆主力 RL 架构。
- **`24d / 18d`**：自车周围极坐标盲区网格维度（8 方位 × 3 距离环 = 24 格；去掉正后方 = 18 格）。
- **`Mondrian Conformal`**：按危险类别/区域分桶校准的不确定性阈值，用于预采样动作屏蔽。
- **`DRAC`**：避撞所需减速度（越小说明提前平顺礼让，越大说明急刹惊险）。
- **`3–5 seeds × 100 ep`**：用 3–5 个训练种子分别训练模型，每个模型在 100 个测试回合（`episodes`）上评估并汇报 `mean ± std`。
- **易混概念区分（训练 `timesteps / epochs` vs. 评估 `100 episodes`）**：
  - **训练阶段看 `total_timesteps`（或监督学习的 `epochs`）**：RL 训练需要几十万到一百万环境步（约 2,000～3,000 个回合），看的是奖励/碰撞曲线是否收敛；只有 `pilot_belief_g2.py` 离线监督预实验按 `10–12 epochs` 训练。
  - **测试/评估阶段才是 `100 episodes`（不是 100 epoch）**：模型训完、权重锁死后，用 `seed=0..99` 考 100 套不同车流考卷统计碰撞率与通行率（不更新参数、不涉及收敛），`100 ep` 是为了把稀有碰撞率的统计分辨率压到 `1%` 且兼顾 15–40 秒本地评估耗时。

---

## 第一阶段：M0 体检 + 基础 RL 试跑（11-28 ~ 12-01，4 天）

目标：跑出新 `sidepath_aware` 路线池口径的非 RL 基准数据，修好训练脚本断点续训问题，验证 M1/M2 基础 RL 能稳定收敛。

- [x] **1.1 运行 G1 遮挡暴露度审计（100 seeds × 3 档 × 3 策略）**
  - 命令：`python -u scripts/audit_occlusion_exposure.py`
  - 产出：覆盖更新 `docs/audits/mdp_v2_exposure_audit.json` 与 `outputs/v2/audit_occlusion_exposure.json`
  - 验收：G1 门控全绿，确认 92 维观测槽位不漏掉关键遮挡车。
- [x] **1.2 运行 Occluded-IDM 100 种子基线对比（Spike）**
  - 命令：`python -u scripts/spike_occluded_idm.py --episodes 100`
  - 产出：更新 `outputs/v2/spike_occluded_idm.json`（及同步 `docs/audits/`）
  - 验收：拿到 `Oracle-IDM` 与 `Occluded-IDM` 在 Easy/Medium/Hard 的碰撞率、通行率、盲区步数基准。
- [x] **1.3 运行 G2 盲区信念可行性实验（`24d` vs `18d`）**
  - 命令：`python -u scripts/pilot_belief_g2.py --epochs 10 --batch-size 1024 --lr 0.002 --threads 1`（i7/Colab GPU）或 `--threads 4`（Mac）
  - 产出：覆盖更新 `docs/audits/mdp_v2_belief_pilot_g2.json`
  - 验收：对比 `MLP` / `GRU` / `GRU-EntityAttn` / `GRU-NoBelief` 的 PR-AUC、Brier、区域 ECE 与 Mondrian 覆盖率，**最终拍板 M3 采用 `18d`（G2 通过，`GRU-EntityAttn+Belief` `haz3s_PR=0.5275`，离线 Mondrian y=1 覆盖 `0.86 >= 0.85` 门控；论文中同步列 `24d` `y=1=0.98` 对照，M4 在线闭环重校准实测覆盖另行报告，不把离线 `0.86` 宣称为 90% 覆盖）**。
- [x] **1.4 提交刷新的 M0 审计 JSON**
  - `git add docs/audits/ && git commit -m "chore: record calibrated 100-seed G1/G2/spike audits"`（已提交 `935d9b7`）
- [x] **1.5 修复 `scripts/train.py` 断点续训与迁移学习逻辑**
  - 拆开 `--resume`（断线续训，从已有 `best_model.pt` 恢复 `best_eval_score`，不覆盖更优权重）与 `--init-weights`（加载权重但重置 `total_env_steps = 0`，用于 Easy → Medium/Hard 课程微调），并加入 `lr_anneal`、`target_kl` 早停、安全加权 `best_model.pt` 选优及 MDP v2 奖励配比校准。
- [x] **1.6 跑通 1-seed RL Smoke 曲线**
  - 已在 Colab 跑通 `utbm_easy_v2` 和 `utbm_medium_v2` 200k-step `MAPPO-EntityAttn-GRU`（`curves_exp1128`），据此诊断出加速刷分漏洞、KL 尖峰与 `best_model.pt` 选优偏差并在 1.5 与 M3/M4 中修复。

---

## 第二阶段：实装 M3（盲区信念）+ M4（Conformal 安全护盾）+ XAI 导出（12-02 ~ 12-07，6 天）

目标：替换 `src/marl_decision/algos/stubs.py` 占位符，把“极坐标盲区预测 + Mondrian Conformal 预采样掩码 + 可解释性导出”真正接进 RL 训练与评估。

- [x] **2.1 实装 M3 在线极坐标盲区信念模块（替换 `BeliefModuleStub`）**
  - 在 `ActorCriticPolicy` 内接入 G2 选定的 `18d` 极坐标信念头（`src/marl_decision/algos/belief.py`），输出每个盲区扇区的占用概率。
  - 在 `RolloutBuffer` / `MAPPOTrainer` 中接入加权 BCE 损失，让网络边开车边学习预测视线死角。
- [x] **2.2 实装 M4 Mondrian Conformal 预采样安全护盾（替换 `PreSamplingShieldStub`）**
  - 实现两层预采样掩码（`src/marl_decision/algos/shield.py`）：可见运动学/OBB-TTC 护盾 + 极坐标 Region-Mondrian Conformal 盲区护盾，在采样前与 `env_mask` 求交；保留蠕行速度避免冻结。
  - 实现**闭环重校准**（每隔固定更新轮次，用当前策略 rollout 样本刷新 Mondrian 分位数，支持 `shield_static_calib: true` 消融对照）。
  - 同步接入 `CostCritic` 与 `LagrangianMultiplier` 对偶更新。
- [x] **2.3 补齐核心评测指标统计**
  - 在 `MetricsTracker` 与 `scripts/run_baseline.py` 中输出 **`Shield Intervention Rate (%)`**（护盾干预率）与 **`DRAC`**（`max_drac` / `av_cyclist_max_drac` / `drac_risk_rate_pct`）。
- [x] **2.4 实装 XAI 可解释性数据导出接口**
  - 评估回放时支持 `--export-xai-json` 与 `CheckpointPolicy.explain_step()`，按步导出：`belief_probs`（18d 盲区热力图）、`EntityAttn` 注意力权重、`primary_occluder_id`（主遮挡车）、`env_mask` / `visible_shield_mask` / `belief_shield_mask` / `shield_mask` 与 `trigger_reason`。
- [ ] **2.5 单元测试与单种子闭环验证**
  - M0–Stage 3 全套单元测试（**`71/71`**）已本机通过，Stage 2A.2+2B 护盾与回合级 CMDP 已锁定（`cost_limit=0.14`, `shield_imitation_coef=0.002`）；下一步在服务器跑通 `v7`（`Easy -> Medium -> Hard 1M+`）课程训练并经 `100` 局 Stage 3 Gate（`AVPass>=90%`, `TO<=32%`, `AVMotor<=1/100`, `CycC=0`, `CycTTC<3s<=7%`, `CycDRAC mean/p95<8`, `Gridlock=0`, `InJStop<=5s`）验收通过后勾选。

---

## 第三阶段：6 页论文核心实验矩阵（12-08 ~ 12-16，9 天）

目标：围绕 CALM-27 6 页容量聚焦最核心的 **3 组高质量纯仿真结果**，所有主表方法均按 `3–5 seeds × 100 episodes` 汇报 `mean ± std`。

- [ ] **3.1 主性能对比实验（`utbm_medium_v2` 与 `utbm_hard_v2`）**
  - 对比 5 个方法：
    1. `Oracle-IDM`（全知规则上界参考）
    2. `Occluded-IDM`（同观测公平规则基线）
    3. `IPPO`（独立强化学习基线）
    4. `MAPPO-EntityAttn-GRU`（无显式信念与护盾的 RL 基线）
    5. `Ours（Polar Belief + Mondrian Conformal Shield MAPPO）`
  - 核心汇报指标：Collision Rate / Cyclist Collision Rate、2D OBB-TTC（`CycMinTTC` / `CycTTC<3s`）、**DRAC**、**Shield Intervention Rate**、AV/Cyclist Passing Rate、AV Stop Time、Cyclist Comfort/Speed。
- [ ] **3.2 消融实验（`utbm_hard_v2`，至少 3 seeds）**
  - 对比 4 组配置证明每个组件缺一不可：
    1. `Ours（完整版）`
    2. `w/o Belief`（去掉 M3 盲区信念）
    3. `w/o Shield`（去掉 M4 Conformal 预采样护盾）
    4. `Static IDM Calib`（固定初始 IDM 校准阈值，不做闭环重校准）
- [ ] **3.3 零样本跨路口泛化测试（Zero-shot OOD）**
  - 将 `utbm_2int` 训好的策略**不经微调**直接部署到 `maps/utbm/utbm_trimmed.net.xml`（包含未见过的东侧路口），跑 100 回合对比 `Occluded-IDM` 与 `Ours`。
- [ ] **3.4 绘制 XAI 因果案例大图（Case Study，CALM-27 核心加分项）**
  - 选取 1 个典型“大车遮挡、自行车从右侧自行车道高速冲出”片段的 4 个时间切片（如 $t=0, 1, 2, 3\text{ s}$），同图展示：SUMO 俯视图 + `EntityAttn` 重点关注车辆 + 极坐标盲区高危扇区热力图 + 护盾屏蔽加速动作的完整因果链，并与 `Occluded-IDM` 对比。

---

## 第四阶段：论文撰写、Procedia 排版与提交（12-17 ~ 12-24，8 天）

- [ ] **4.1 确定 6 页论文结构（12-17）**
  - 紧扣 **Causality + MAS + Ante-hoc XAI** 组织章节：
    1. Introduction（遮挡右钩问题、现有冻结/混叠缺陷、XAI 动机与 3 条贡献）
    2. Related Work（精简紧凑，覆盖遮挡信念、Conformal 安全护盾与可解释 MARL）
    3. Methodology（92/228/7 相对观测 + 极坐标盲区信念 + Mondrian 闭环校准预采样掩码 + 因果归因分解）
    4. Experimental Setup（UTBM 数字孪生、`sidepath_aware` 路线、基准与指标）
    5. Results & Explainability Analysis（主对比表 + 消融表 + `utbm_trimmed` OOD + XAI 4 帧案例大图）
    6. Conclusion（总结局限与未来扩展方向）
- [ ] **4.2 撰写英文初稿并套用 CALM-27 Elsevier Procedia 官方模板（12-18 ~ 12-21）**
  - 从官网下载最新 **CALM-27 Template**，标题/脚注写明 `The 4th International Workshop on Causality, Agents and Large Models (CALM-27)`。
  - **严禁更改字体、行距与页边距**，把全文字数与图表精炼压进 **6 页**以内。
- [ ] **4.3 审稿视角自查与语言润色（12-22 ~ 12-23）**
  - 核对所有数据表格与代码/JSON 完全一致；检查每一条引用真实准确（无幻觉文献）；检查因果/可解释性叙事是否贴合 CALM-27 评审标准。
- [ ] **4.4 EasyChair 提交最终 PDF（12-24 截止前完成）**
  - 提前半天上传 PDF 并二次下载预览确认排版无乱码、无超页。
