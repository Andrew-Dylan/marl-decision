# 13. 当前研究进度及尚未解决的问题

## 13.1 当前总体进度一览

- **✅ Phase 1（环境工程、路网净化、物理校验与非学习基线）：工程完成，最终校准待审阅后提交**
  - 西侧双路口主训练图 `utbm_2int.net.xml` 与 4 路口泛化/VR 图 `utbm_trimmed.net.xml` 均已生成并锁定坐标；
  - P0/P1/P2 加固全部落地：三档各 100 种子 SUMO-IDM **0 碰撞 + 0 gridlock**、外科手术式非信号 `<1.0 m` 极短边环锁根治、真实 IDM 启用、53 维纯相对观测 + 228 维全要素全局状态 + 对称 7 动作冻结、因果奖励与拆分 AV–Cyclist TTC 完成；
  - 15/15 单元测试通过；统一 28s/600 的 100 回合三档基线完成，三档均 0/100 gridlock；`gridlock`/`valid` 仅保留为异常诊断，Phase 2 主表使用 raw 全样本；
  - VSCode `conda sumo` 开发环境、实验手册与 14 份研究文档初版已就绪。
- **🚧 Phase 2（MARL 算法实现、主实验、消融与创新模块）：待启动**
- **🚧 Phase 3（Unity VR 在线人机在环评估）：预留入口待联调**

---

## 13.2 尚未解决的工程与实验问题（Open Issues）

### 工程待办（必须在 Phase 2 起步时顺手解决）
1. **Git 提交状态**：`d3cbfc2` 已提交 P0/P1/P2 加固及 research 文档；本轮统一校准 + 外科手术式 `<1.0m` 短边环锁根治（28s/600 + `utbm_2int` 静态配置同步 + docs 数据更新）仍在工作区，需在用户审阅后 commit；`outputs/final3/*.json` 仍在 `.gitignore` 内，需另存 `reports/` 或 `docs/audits/`。
2. **Phase 2 指标口径**：`gridlock`/`valid` 仅作异常诊断，论文主表必须使用 raw 全样本；RL 策略若出现 Freezing Robot，不得用 valid 静默剔除。
3. **Phase 2 训练与推理骨架尚为空占位**：
   - `src/marl_decision/algos/__init__.py`、`scripts/train.py` 仍为 `NotImplementedError`；
   - `scripts/run_baseline.py` 尚未实现文档中规划的 `--policy checkpoint --checkpoint <path>` 评估分支。
4. **训练采样端尚未处理 `infos["active"]` 掩码**：
   - 在统一 28 s 错峰发车窗口内，晚发车的 AV 在进入路网前会占据约 100–140 个全零观测/零奖励决策步。Phase 2 实现 Rollout Buffer 与 GAE 时**必须按 `infos[agent]["active"]` 屏蔽未激活与已终止步**，否则会严重拉偏价值估计。
5. **`episode.mode` / `active_zones` 与多区域泛化接线未启用**：
   - 当前配置里的 `episode.mode` / `active_zones` 尚未在 `RouteGenerator` 中实际按区域过滤（隐式由 `sim.net_file` 控制）。当 Phase 2B/2C 需要在 `utbm_trimmed.net.xml` 上指定“仅东侧汇入口”或“4 路口 `full_loop`”时，需在 `RouteGenerator` 补齐按节点/边白名单过滤 OD 的逻辑。
6. **Phase 2 高速训练潜在瓶颈（按需优化）**：
   - `collect_snapshot` 当前每步每车约 20 次 TraCI/libsumo API 调用，且内部距离/信号灯等也对非 AV 背景车计算；若 Phase 2 百万步训练实测 FPS 偏低，可升级为 `traci/libsumo` 订阅批量取数（`subscribe`）并仅对 AV 计算复杂特征。
7. **Phase 3 Online VR 专属配置与桥接尚未实现**：
   - 需在后期新增指向 `utbm_trimmed.net.xml` 的 `configs/env/utbm_vr.yaml`（匹配 `Track_1/map.rou.xml` 中的 `player_bike` 出生边 `-83115585#5`）并实装 `scripts/eval_vr_bridge.py`。

### 科研与论文待确定问题 `[待进一步深入]`
8. **无信号消融对照数据尚未运行**：`utbm_2int` 上关闭红绿灯（`--discard-tls`）后 IDM 基线的真实碰撞率尚待实测，预计该场景下 IDM 缺陷会更显著，更能凸显 MARL 价值。
9. **论文核心创新模块尚未最终定稿**：在标准 IPPO / MAPPO / QMIX 基线收敛之后，需要结合训练曲线与失败案例（如右转横切、遮挡协同）敲定最终论文创新点并完成数学推导。
10. **文献综述深度不够**：除 Feng et al. (2026) 外，AV–Cyclist 交互、Safe MARL 与 VR-SUMO 人机交互三大分支的最新代表文献尚待系统检索与对比定位。
