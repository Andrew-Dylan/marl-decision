# 14. 下一步研究计划及任务优先级

为确保博士论文实验稳步推进且高效控制算力与交互成本，后续路线图按 **P0（立即执行）→ P1（核心论文产出）→ P2（VR 闭环与投稿收尾）** 排期如下：

---

## P0：Phase 1 归档与 Phase 2A 首批收敛基线（当前最高优先）

1. **审阅文档并提交 Git 里程碑**
   - 用户审阅并修订 `docs/research/01`–`14`；
   - 执行 `git add -A && git commit` 将冻结的 Phase 1（P0/P1/P2 加固版 + 文档）固化为可回滚基线节点。
2. **实现干净、透明的 PyTorch IPPO & MAPPO 训练系统（建议单 Agent 推进）**
   - `src/marl_decision/algos/`：实现共享 Actor-Critic（支持 `action_mask` logit 遮蔽、正交初始化）、Rollout Buffer（**严格接入 `infos["active"]` 有效步掩码**防止错峰等待零样本污染 GAE）、IPPO（局部 53 维 Critic）与 MAPPO（CTDE 228 维全局状态拼接 Critic）；
   - `scripts/train.py`：支持 `--backend libsumo` 训练、TensorBoard 曲线（Episode Return、Collision Rate、Cyclist Collision Rate、AV–Cyc MinTTC、AV/Cyclist Passing Rate、Mean Speed、Entropy）、周期性独立 `traci` / 子进程评估并保存 `best_model.pt`；
   - `scripts/run_baseline.py`：补全 `--policy checkpoint --checkpoint <path>` 分支，实现与 `Random` / `IDM` 完全同口径的定性 GUI 回放与定量评测。
3. **跑通 `utbm_easy` Smoke Test 与首个收敛基线**
   - 先用单种子在 `utbm_easy` 上跑通 IPPO 与 MAPPO（`500k` 步内），确认训练 FPS、无 NaN、策略能稳定完成穿越且超越 Random 并追平/优于 IDM。

---

## P1：Phase 2B/2C 完整实验矩阵、创新模块与泛化验证

4. **全难度主对比 + 课程学习 + QMIX 扩展**
   - 在 `utbm_easy` / `utbm_medium` / `utbm_hard` 上完成 `IPPO`、`MAPPO`、`QMIX` 及“Easy→Medium→Hard 课程迁移”的 5 随机种子完整实验；
   - 如 `libsumo` 百万步训练耗时偏高，在此阶段引入 TraCI 订阅优化（`subscribe`）。
5. **深度文献调研与论文核心创新点研发（Phase 2C）**
   - 围绕 `04_literature_and_gaps.md` 补全 AV–Cyclist / Safe MARL 文献对比表；
   - 针对主对比暴露出的高风险案例（如右转横切、遮挡协同、激进骑行者突现），设计并消融本文核心创新模块（例如骑行者风险交叉注意力 + 安全屏障），补齐 `03_mathematical_modeling.md` 中的定理推导。
6. **无信号消融 & 东侧未见路口 Zero-Shot 泛化实验**
   - 一键生成 `utbm_2int_unsignalized.net.xml` 跑通无信号消融对照；
   - 在 `RouteGenerator` 接线 `episode.mode` / `active_zones`，将 `utbm_2int` 模型**零样本迁移**至 `utbm_trimmed.net.xml` 的东侧 `Rue Suzanne Noël` 斜向汇入口及 1.3 km 四路口全环路完成评测。

---

## P2：Phase 3 Unity VR 人机在环验证与论文撰写

7. **Unity VR 联调落地**
   - 新增 `configs/env/utbm_vr.yaml`（指向 `utbm_trimmed.net.xml`，兼容 `player_bike` 出生边 `-83115585#5`）；
   - 实装 `scripts/eval_vr_bridge.py`（`traci`, `mode: online_vr`），验证固定自行车受试者在 `IDM` vs. `MARL` 背景 AV 下的安全裕度与舒适度提升。
8. **论文图表与全稿收尾**
   - 从 `outputs/` JSON 与 TensorBoard 导出训练收敛曲线、箱线图、轨迹时空图与 `sumo-gui` / VR 交互案例图，反哺博士论文章节与期刊投稿。
