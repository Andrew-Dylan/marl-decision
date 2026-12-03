# CALM-27 会议论文推进 Todo List（纯仿真 6 页版）

> **目标会议**：The 4th International Workshop on Causality, Agents and Large Models ([CALM-27](https://www.ciad-lab.fr/calm-27/))，ANT 2027 联合工作坊（2027-04-13~15，荷兰代尔夫特）  
> **实际截稿日**：官方延至 **2026-12-24**；**内部全流程完稿锁定 2026-12-23**（预留 12-24 为官方最终提交兜底）。  
> **出版与格式硬约束**：Elsevier *Procedia Computer Science*（EI / Scopus / DBLP 检索）；**严格 ≤ 6 页**（含全部图表与参考文献），**严禁修改官方模板字体与页边距**。  
> **范围边界**：本 Todo List 专注于**纯仿真闭环**完成论文，**不包含 Unity VR 真人骑行台联调**（VR 部分留作后续扩展期刊版）。  
> **核心评审标准**：*Causality（因果归因）+ Agents（多智能体决策）+ Ante-hoc XAI（决策前可解释性）*。  
> **全局实验纪律**：所有阶段三及后续调参、筛选、消融与确认实验均须严格遵守 [`docs/EXPERIMENT_PROTOCOL.md`](./EXPERIMENT_PROTOCOL.md)（YAML 隔离、单变量、Screening `1000/1001/1002` vs Confirmation `0/1/2` 种子隔离、串行并发上限与两轮止损规则）。

---

## 常用缩写与配置速查

- **`M0 / M1 / M2 / M3 / M4`**：项目里程碑 0~4（M0 基准体检、M1/M2 基础 RL、M3 在线盲区信念、M4 Conformal 安全护盾）。
- **`G1 / G2`**：门控实验 1（遮挡暴露度审计）/ 门控实验 2（离线监督盲区预测可行性）。
- **`utbm_easy_v2` / `utbm_medium_v2` / `utbm_hard_v2`**：MDP v2 三档交通密度配置（12 / 24 / 36 车，开启 5 射线真实视线遮挡、92 维观测、`sidepath_aware` 专用道与混行街路线）。
- **`Oracle-IDM`**：SUMO 全视野规则基线（可穿墙看到被挡自行车，作为理想上界参考；但在未见 4 路口 OOD `utbm_trimmed_v2` 上仍因反应式路口让行局限出现 `3.0%` 骑行者碰撞）。
- **`Occluded-IDM`**：受同等视线遮挡限制的规则基线（主要被打败的传统对比对象；在 `utbm_hard_v2` `seed=0` 为 `CycC=1.0%`，`seed=2000` 为 `0.0%`，OOD `utbm_trimmed_v2` 为 `3.0%`）。
- **`IPPO` / `MAPPO-EntityAttn-GRU`**：独立 PPO 基线 / 集中训练分散执行 + 实体注意力 + GRU 记忆主力 RL 架构。
- **`24d / 18d`**：自车周围极坐标盲区网格维度（8 方位 × 3 距离环 = 24 格；去掉正后方 = 18 格）。
- **`Mondrian Conformal`**：按危险类别/区域分桶校准的不确定性阈值，用于预采样动作屏蔽。
- **`DRAC`**：`av_cyclist_max_drac` 为 **AV–骑行者冲突避撞减速度需求（Conflict Severity）**，即 $\min(20, v_{\text{close}}^2/(2 d_{\text{clear}}))$（越小说明提前平顺化解冲突、紧迫度越低；**勿**误写为“骑行者自身减速度”）。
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
- [x] **2.5 单元测试、代码审计修复与单种子闭环验证（已同步至 `616bf11`）**
  - 全套单元测试 **`87/87`** 本机全绿；已完成 Commit 1 算法/评测性能优化（`a7cf32a`）、Blocker #1 主路口 vs 纯自行车微路口跨路口互锁修复（`822faec`）与排空期交权碰撞拆分审计（`616bf11`，`drain_handed_over_av_cyclist_total` / `drain_handed_over_av_motor_total`）。
  - **重要实证修正（已证伪“需 Easy→Medium→Hard 1M+ 长步数”的旧假设）**：在 `616bf11` 上从头直训 Hard（`verify_s1000`, `204.8k` 步 / 100 upd），**`upd 20`（41k 步）即达峰值**（`100ep s=1000`: `AVPass=90.7%`, `TO=32.0%`, `AVMotor=1/100`, `CycC=0.0%`, `CycDRAC=2.66/5.16`, `InJ=3.26s`, `Shd=15.4%`, `Score=+30.82`，仅 `CycTTC3=7.17%` 超门禁 `0.17pp`），而 `upd 40–100` 反因 `lam` 爬升出现过保守漂移（`TO` 升至 `40%–57%`）。后续 Screening 改用 `50 upd` + `eval_interval=10` 捕捉 `upd 20–40` 甜蜜点。
  - 待办跟进：将 `verify_s1000/best_model.pt` 拉回本地补跑 `seed=2000` 与 OOD `utbm_trimmed_v2` 100-ep 终验。

---

## 第三阶段：6 页论文精简冲刺实验矩阵（12-03 ~ 12-11）

目标：围绕 CALM-27 **严格 ≤ 6 页**版面聚焦最核心的 **`utbm_hard_v2` 主对比 + 4 组消融 + 4 路口零样本 OOD + 2 张高信息密度大图**（**明确砍掉 `utbm_medium_v2`**）。训练口径**严格保持 `100 upd`（`204.8k` steps, `rollout_steps=2048`）不变**，仅对最核心的 **3 组模型**（`Ours`、`MAPPO-EntityAttn-GRU`、`w/o Shield [lagrangian_lr=0.5]`）补跑 **`seed=0, 1`**（共 6 个 run），与已有的 `s1000` 合并计算 3-seed（`s0, s1, s1000`）的 `mean ± std`。

- [ ] **3.1 阶段 ①：核心 3 组模型 3-seed Confirmation（12-03 ~ 12-07，`utbm_hard_v2` + OOD）**
  - **已落地（`616bf11`, `s1000` Screening, 100 ep `seed=2000`）**：全部 5 个主对比方法（`Oracle-IDM`、`Occluded-IDM`、`IPPO`、`MAPPO-EntityAttn-GRU`、`Ours`）+ 4 组消融（`Ours`、`w/o Belief`、`w/o Shield`、`Static IDM Calib`）+ 4 路口 OOD 均已冻结归档并外部备份（`~/backups/calm27_s1000_freeze.tar.gz`）。
  - **本次 Colab 补跑（共 6 个 `100 upd` run，一键脚本 `scripts/run_calm27_3seed_confirm.sh`）**：
    1. `Ours`（`mappo_belief_shield.yaml`，`seed=0, 1`）+ Hard (`s=2000`, 100 ep) & OOD (`s=0`, 100 ep) 双评测；
    2. `MAPPO-EntityAttn-GRU`（`mappo_entity_gru.yaml`，`seed=0, 1`）+ Hard & OOD 双评测；
    3. `w/o Shield`（`mappo_wo_shield.yaml`，`lagrangian_lr=0.5` 已对齐，`seed=0, 1`）+ Hard & OOD 双评测。
  - **已砍除**：`utbm_medium_v2` 不再纳入 6 页版实验矩阵。
- [x] **3.2 零特权环境审计与单种子 4 组消融全量归档（已完成）**
  - `s1000` 4 组从头消融已全部验证归档（仅 **`Ours` 8/8 硬门禁全过**；`Static Calib` 护盾过度干预 `+92%`；`w/o Belief` 失守 `AVMotor`/`CycTTC<3s`；`w/o Shield` 碰撞 `12.0%` 且饱和冻结 `TO=60%`）。
  - **零特权环境审计（Sanity Check）**：`Ours (--no-shield at test)`（`v8_ours_noshield_hard_s0_100ep.json`：`CycC=73.0% / 112 起`, `CycDRAC=15.94/20.00`）仅用于证明底层控制器对骑行者零隐式保护，**不作为 Table 2 主消融替代从头训练的 `w/o Shield`**。
- [x] **3.3 零样本跨路口 OOD 基线与 `s1000` 验证（已完成，随 3.1 自动补齐 `s0/s1`）**
  - `utbm_trimmed_v2`（4 路口，`seed=0`, 100 ep）：`Ours (verify_s1000)` 保持 **`0.00%` AV 碰撞**、`CycDRAC=3.63`（`≥20` 仅 `6/100`，对比 `Oracle/Occluded-IDM` `3.0% / 32/100` 与 `MAPPO` `32.0% / 52/100`），客观汇报保守通行权衡（`AVPass=80.18%, Gridlock=4.0%`）。
- [ ] **3.4 阶段 ②：两张论文大图定稿（12-08 ~ 12-11）**
  - [x] **Figure 2（已锁定终版，不再重画）**：`fig2_causal_counterfactual.pdf`（`utbm_hard_v2, seed=2006`，聚焦南侧四车道信号主路口 + 北侧东西向红色专用自行车道，`av_4` vs `bike_0` 4 帧零遮挡反事实剖析 + 18 扇区极坐标盲区雷达正中真实星标 ★）。
  - [ ] **Figure 1（12-08 ~ 12-11 集中绘制）**：`fig1_arch.pdf` — 系统架构与决策前因果流图（92d LOS 遮挡观测 → EntityAttn-GRU → 18d 极坐标盲区信念 M3 + CTDE 监督 → Region-Mondrian 闭环保形预采样护盾 M4 → 可审计因果链 $\mathcal{E}_i^t$ 与精简 Causal DAG）。

---

## 第四阶段：论文撰写、Procedia 排版与提前提交（12-12 ~ 12-23，12-24 兜底）

- [x] **4.1 确定 6 页论文结构**
  - 已完成并冻结至 [`docs/CALM27_PAPER_SKELETON.md`](./CALM27_PAPER_SKELETON.md)（紧扣 **Causality + MAS + Ante-hoc XAI**，严格 6 页篇幅与 2 图预算）。
- [ ] **4.2 撰写英文初稿并套用 CALM-27 Elsevier Procedia 官方模板（12-12 ~ 12-18）**
  - 从官网下载最新 **CALM-27 Template**，标题/脚注写明 `The 4th International Workshop on Causality, Agents and Large Models (CALM-27)`，**严禁更改字体、行距与页边距**，全文字数与图表严格压进 **6 页**。
  - **已证伪/禁踩口径红线（写稿前必核）**：
    1. `CycDRAC` 一律表述为 **AV–骑行者冲突避撞减速度需求（Conflict Severity）**，不写“骑行者急刹强度”；
    2. OOD 结论严禁写“碾压全知上界”，客观写**零样本安全保持 + 效率折中**（并如实列 `TO / Gridlock`）；
    3. 推理期 `--no-shield` 仅写为**零特权环境审计**，Table 2 主消融一律使用**从头训练**权重；
    4. 排空期交权碰撞审计（`drain_handed_over = 0`）写入 **Experimental Setup（评测无泄漏校验）**，不列为论文主结论；
    5. 对比 `Occluded-IDM` 严禁跨 seed 混拼数据（`seed=0` vs `seed=2000` 必须同源对齐）。
- [ ] **4.3 审稿视角自查、语言润色与导师过目（12-19 ~ 12-22）**
  - 核对所有数据表格与磁盘 JSON 完全一致；检查每一条引用真实准确（无幻觉文献）；检查因果 DAG 与反事实案例是否扣紧 CALM-27 评审标准。
- [ ] **4.4 EasyChair 完成终版提交（锁定 12-23 完成，预留 12-24 兜底）**
  - 12-23 上传终版 PDF 并二次下载预览确认排版无乱码、无超页（≤ 6 页）。
