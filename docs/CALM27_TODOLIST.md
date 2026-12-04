# CALM-27 冲刺 Todo List（6 页纯仿真版）

> **截稿红线**：官方延至 **2026-12-24**；**内部完稿锁定 2026-12-23**（12-24 兜底）。  
> **出版硬约束**：Elsevier *Procedia Computer Science*，**严格 ≤ 6 页**（严禁改动模板字体、行距、页边距）；纯仿真闭环（不含 Unity VR）。  
> **机械化护栏**：`python -m unittest discover -s tests`（92/92 绿，含 `RewardConfig()` 默认值锁死与 `--split {screening,confirm}` 防泄露）；论文表格一律由 `python scripts/calm27_tables.py` 从 `outputs/runs/*.json` 自动生成。

---

## 已完成基线（阶段一 & 阶段二归档摘要）
- [x] **M0–M4 闭环与代码审计（`616bf11` → `1204`）**：完成 G1/G2 审计（`18d` 极坐标信念 + `sidepath_aware`）、在线 M3 极坐标信念头、M4 闭环 Region-Mondrian 保形预采样护盾、XAI 逐帧导出、Blocker #1 跨路口互锁修复与排空期交权碰撞拆分审计（`drain=0/0`）；**`92/92` 单元测试全绿**。
- [x] **`s1000` 全量基准与消融冻结**：全部 5 个主对比方法 + 4 组从头消融（仅 **`Ours` 8/8 门禁全过**）+ 4 路口零样本 OOD 已归档至 `outputs/runs/` 并外部备份至 `~/backups/calm27_s1000_freeze.tar.gz`；`mappo_wo_shield.yaml` 已对齐 `lagrangian_lr=0.5`。
- [x] **Figure 2 锁定终版（不再重画）**：`fig2_causal_counterfactual.pdf`（`utbm_hard_v2, seed=2006`，南侧四车道信号主路口 + 东西向红色专用道，`av_4` vs `bike_0` 4 帧零遮挡反事实剖析 + 18 扇区雷达正中真实星标 ★）。

---

## 阶段 ①：核心 3 组模型 3-seed Confirmation（12-03 ~ 12-07）

> 严格保持 **`100 upd` (`204.8k` steps)** 训练口径不变；**明确砍掉 `utbm_medium_v2`** 以守住 6 页版面；仅对 3 组核心模型补跑 `seed=0, 1`（共 6 run），与 `s1000` 合并由 `scripts/calm27_tables.py` 自动计算 3-seed `mean ± std`。

- [ ] **3.1 Colab / 本机运行 6 × `100 upd` 确认任务（`scripts/run_calm27_3seed_confirm.sh`）**
  - 本机可直接运行：`DRIVE_ROOT=outputs/runs/calm27_3seed_confirm DEVICE=cuda bash scripts/run_calm27_3seed_confirm.sh`
  1. `Ours`（`mappo_belief_shield.yaml`，`seed=0, 1`）+ Hard (`s=2000`, 100 ep) & OOD (`s=0`, 100 ep)
  2. `MAPPO-EntityAttn-GRU`（`mappo_entity_gru.yaml`，`seed=0, 1`）+ Hard & OOD
  3. `w/o Shield`（`mappo_wo_shield.yaml`, `lagrangian_lr=0.5`, `seed=0, 1`）+ Hard & OOD
- [ ] **3.2 拉回 Google Drive 产物至 `outputs/runs/` 并运行 `python scripts/calm27_tables.py --format latex`** 刷新终版表格。

---

## 阶段 ②：Figure 1 架构图定稿（12-08 ~ 12-11）
- [ ] **3.3 绘制 `fig1_arch.pdf`**：92d LOS 遮挡观测 → EntityAttn-GRU → M3 18 扇区极坐标盲区信念（CTDE 监督）→ M4 Region-Mondrian 闭环保形预采样护盾 → 决策前因果归因链 $\mathcal{E}_i^t$ 与精简 Causal DAG。

---

## 阶段 ③：6 页 Procedia 撰稿、审稿体检与提交（12-12 ~ 12-23，12-24 兜底）
- [x] **4.1 确定 6 页论文骨架**（[`docs/CALM27_PAPER_SKELETON.md`](./CALM27_PAPER_SKELETON.md)）。
- [ ] **4.2 撰写英文初稿并套用 CALM-27 Elsevier *Procedia* 官方模板（12-12 ~ 12-18）**。
- [ ] **4.3 审稿视角体检、语言润色与导师过目（12-19 ~ 12-22）**：核验所有数字与 `calm27_tables.py` 输出一致、全部参考文献真实无幻觉。
- [ ] **4.4 EasyChair 提交终版 PDF（锁定 12-23 完成，12-24 兜底）**：下载预览确认 ≤ 6 页且矢量图无乱码。

---

## 阶段 ④：Post-CALM-27 高性价比迭代路线（投稿后单开分支，不改动 CALM-27 冻结口径）

> 目标：在保持 `0%` 碰撞与低 `CycDRAC` 的前提下，让通行效率和平顺性全面追平并超越 IDM（适用于大论文 / 顶刊下一版，**严禁混入 CALM-27 冻结表格**）。

- [ ] **5.1 采样与评估并行提速（5–10×）**：实现多进程 `SubprocVecEnv`（`--num-envs`，每 worker 独立 `libsumo`）及评估多进程（`--num-workers`），保持 `--num-envs 1` 默认完全向后兼容。
- [ ] **5.2 修复已定位的底层超时瓶颈（非策略因素）**：
  1. 修复 `src/marl_decision/envs/av_cyclist_env.py`（L722–750）`motorized_row_guard` 路口框内车与框外静止车（`foe_speed=0, foe_dist<=6m`）双向死锁；
  2. 评估恢复战略变道（`av_lane_change_mode=1621`）解决 4 路口 OOD 错车道卡死（20 局内存验证：OOD `AVPass 77.3%→95.9%`、`TO 70.0%→20.0%`、`CycC=0%`）；
  3. 收紧 `src/marl_decision/algos/shield.py`（L451）Layer 1a 可视骑行者停止线包络的方向判定，避免对背向驶离骑行者无谓刹停。
- [ ] **5.3 第一步（最快见效，替代从零硬训 160 万步）**：用现成的 `scripts/bc_warmstart.py` 做 `Oracle-IDM` 行为克隆预热（严格避开保留测试种子），再接 `20万~40万步` RL 微调。
- [ ] **5.4 第二步（突破效率天花板，全面超越 IDM）**：升级为**连续 / 残差 IDM 动作空间** + **连续速度上限护盾（CBF / ACI 替代硬封死离散动作）** + **V2V 盲区信念协同**。

---

## 关键架构决策（ADRs）与写作红线

### 核心 ADRs（不可逆设计依据）
- **18d 极坐标栅格胜出（弃用 24d）**：去掉正后方非冲突扇区（3, 4），G2 离线验证 `GRU-EntityAttn+Belief` `haz3s_PR=0.5275`、Mondrian `y=1` 覆盖 `0.86 ≥ 0.85`（论文中不将离线 `0.86` 宣称为 90%）。
- **`sidepath_aware` 骑行路径（弃用 `balanced_legacy`）**：有平行自行车道时禁止骑行者长距离占用机动车道，贴合欧洲真实路权且无混行伪碰撞。
- **`utbm_2int` 训练 → `utbm_trimmed` 零样本 OOD**：双路口走廊保证高密度交互与快速收敛，4 路口环网严格隔离仅作零样本泛化测试。
- **调参止损规则**：若连续 2 轮单变量奖励调参无法同向改善 `StopLine`/`shd`，立即停止堆奖励权重，转向护盾/动作层/课程机制。

### 5 条论文写作红线（写稿前必核）
1. `CycDRAC` 一律表述为 **AV–骑行者冲突避撞减速度需求（Conflict Severity）**，严禁写“骑行者急刹强度”；
2. OOD 结论严禁写“碾压 Oracle-IDM”，客观写**零样本安全保持（0% AV 碰撞、`CycDRAC≥20` 由 32/52 降至 6）+ 适度保守通行折中（如实列 `AVPass/TO/Gridlock`）**；
3. 测试期 `--no-shield`（73% 碰撞）仅写为**零特权环境审计（sanity check）**，Table 2 主消融一律使用从头训练权重；
4. `drain_handed_over = 0` 仅写入 Experimental Setup（评测无泄漏校验），不作主结论；
5. 严禁跨 seed 混拼数据（`seed=0` 与 `seed=2000` 必须同源对齐）。
