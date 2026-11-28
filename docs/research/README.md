# 博士课题研究知识库（`marl-decision` / AV–Cyclist 交互决策）

> **状态**：已由 AI 根据现有代码库、博士课题说明书（飞书《研究主线》）、Zotero 参考文献（Feng et al., ESWA 2026）及 Phase 1 实测结果完成**初版初始化**，标注 `[待审核]` / `[待补充]` 处请您在审阅时核对或补充。

本目录将博士论文第三主线（*Virtual Reality Simulation and Interaction Optimization*）下 `marl-decision` 仓库的研究脉络、数学建模、文献空白、数据预处理、实验设计、正/反面结果与决策演进沉淀为 17 份结构化文档，方便后续持续推进 Phase 2（MARL 算法训练与论文创新）与 Phase 3（Unity VR 在线人机交互联调）。

## 文档总览

| 编号 | 文档 | 核心内容 | 状态 |
|---|---|---|---|
| `01` | [研究背景、核心科学问题与研究目标](01_background_and_objectives.md) | 博士课题三大主线定位、机非混行安全瓶颈、核心科学问题与量化 KPI | 已初填待审 |
| `02` | [Idea、研究思路及其演变过程](02_ideas_and_evolution.md) | 从 Belfort 全图到 4 路口环路、再到西侧双路口训练 + 东侧泛化 + VR 的演进脉络 | 已初填待审 |
| `03` | [数学建模、理论推导与证明](03_mathematical_modeling.md) | Dec-POMDP、53 维相对观测、228 维全局状态、对称 7 动作、SAT OBB-TTC、因果奖励、CTDE 公式 | 已初填待审 |
| `04` | [相关文献及研究空白](04_literature_and_gaps.md) | Feng et al. (ESWA 2026) 深度拆解、基础方法溯源与 4 项关键 Research Gaps | 已初填待审 |
| `05` | [数据集、数据来源及预处理方式](05_datasets_and_preprocessing.md) | Belfort OSM / `Track_1`、坐标锁裁剪、`contPos="0"` 几何修复、防溢流错峰发车 | 已初填待审 |
| `06` | [待开展的实验及具体实验设计](06_planned_experiments.md) | 主对比、消融实验、课程学习与跨路口零样本泛化、Unity VR 人机实验矩阵 | 已初填待审 |
| `07` | [已完成的实验、实验配置及结果路径](07_completed_experiments.md) | Phase 1 路网裁剪、50/100 种子 IDM 碰撞审计、100 回合三档 IDM + 20 回合/档 Random 基线与 15 项单测记录 | 已初填待审 |
| `08` | [初步实验结果、现象及结果分析](08_preliminary_results_and_analysis.md) | 假碰撞清零对比、Easy/Medium/Hard 单调难度梯度与 Random/IDM 数据剖析 | 已初填待审 |
| `09` | [失败的实验、负面结果及原因分析](09_failed_experiments_and_negative_results.md) | 圆形 TTC 误报、OSM 等待袋假碰撞、不对称动作躺平、早截断偏差等 6 项复盘 | 已初填待审 |
| `10` | [已被否定或放弃的 Idea 及其原因](10_rejected_ideas.md) | 被否决的 7 项设计选择（全城训练、不锁偏移重编译、1.3 km 训练回合、子车道等） | 已初填待审 |
| `11` | [重要研究决策、修改记录及其依据](11_decisions_and_changelog.md) | 架构决策记录表（ADR-01 ～ ADR-12）与阶段演进日志 | 已初填待审 |
| `12` | [用户明确提出的要求与约束](12_user_requirements_and_constraints.md) | 技术栈、地图保留、红绿灯设定、渐进工作流、绝对禁忌与算力/额度约束 | 已初填待审 |
| `13` | [当前研究进度及尚未解决的问题](13_current_progress_and_open_issues.md) | Phase 1 完成清单、未提交改动现状及待解决的 Phase 2/3 技术与理论问题 | 已初填待审 |
| `14` | [下一步研究计划及任务优先级](14_next_steps_and_priorities.md) | 按 P0/P1/P2 排序的 Phase 2A/2B/2C 与 Phase 3 VR 联调路线图 | 已初填待审 |
| `15` | [MDP v2 规范：遮挡感知、极坐标信念与 Stage S0–S4 门控](15_mdp_v2_spec.md) | `92/228/7` 冻结契约、5 射线 2D OBB 遮挡、24 维极坐标风险信念、回合级 Split Conformal 协议 | **新增（Stage S0）** |
| `16` | [MDP v2 观测性能修复记录：prepared OBB、标量 clamp 与 i7 复测](16_v2_obs_performance_notes.md) | prepared OBB 复用、`build_all_obs` 训练路径、`5/8 ms` 门限与 i7 复测步骤、可选环境变量放宽 | **新增（性能修复）** |
| `17` | [自行车路线语义修复：sidepath-aware 策略与 benchmark v2 变更](17_cyclist_route_sidepath_policy.md) | 禁止主/次干道纵向混行、平行专用道检测、短距离过街、v1 legacy/v2 sidepath 双策略与安全审计 | **新增（benchmark 修复）** |

## 关联工程文档

- CALM-27 会议 6 页论文推进 Todo List：[CALM27_TODOLIST.md](../CALM27_TODOLIST.md)
- 架构与冻结契约：[ARCHITECTURE.md](../ARCHITECTURE.md)
- 环境搭建与命令行实验手册：[EXPERIMENT_GUIDE.md](../EXPERIMENT_GUIDE.md)
- GitHub 同步与 `i7-9750H + GTX 1660 Ti`（CUDA）运行指南：[GITHUB_AND_CUDA_RUN_GUIDE.md](../GITHUB_AND_CUDA_RUN_GUIDE.md)
- UTBM 子路网资产说明：[maps/utbm/README.md](../../maps/utbm/README.md)
