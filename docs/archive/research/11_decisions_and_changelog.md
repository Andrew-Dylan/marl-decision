# 11. 重要研究决策、修改记录及其依据

## 11.1 关键架构决策记录（Architecture Decision Records）

| ADR 编号 | 决策内容 | 决策依据 |
|---|---|---|
| **ADR-01** | 采用 **PettingZoo `ParallelEnv` + 轻量自研 PyTorch 算法（IPPO/MAPPO/QMIX）** | 依赖极简且完全可控，便于 Phase 2 针对机非交互修改注意力/安全层网络结构并导出 `.pt` 给 Unity |
| **ADR-02** | **双地图分工**：西侧双路口 `utbm_2int.net.xml`（86 边）作主训练，东侧与 4 路口 `utbm_trimmed.net.xml`（222 边）作泛化与 VR | 兼具多车道右钩（SW）与混行窄路（NW），训练效率提升 3–4 倍，且与东侧斜交汇口形成天然 Zero-Shot 泛化验证 |
| **ADR-03** | **严格锁定 `Track_1` 投影偏移**（`--offset.disable-normalization true`） | 保证所有裁剪地图的 `(x, y)` 坐标与边 ID 与 Unity VR `MoveToXY` 100% 对齐 |
| **ADR-04** | **统一按 `vClass == "bicycle"` 识别骑行者**，离线代理混合 3 种性格，在线接 `Playerbike` | 消除离线 `bike` 与在线 Unity `player_bike` 之间的感知代码分叉 |
| **ADR-05** | **仿真与决策步长解耦**（`sim_step_length=0.1s`, `action_repeat=2`, `decision_dt=0.2s`） | 10 Hz 物理子步防止高速穿模漏检碰撞，同时保持 5 Hz 决策稳定性并易于对齐 Unity 帧步长 |
| **ADR-06** | **局部观测严格 $SE(2)$ 纯自车相对化（53 维）+ 全局状态区域中心相对化（228 维）** | 彻底剔除绝对地图坐标，补充 3 维下路口转向意图、截断剩余路程、20 HDV 与 10 TLS 槽位，支撑跨密度迁移与跨路口 Zero-Shot 泛化 |
| **ADR-07** | **零漂移对称 7 离散动作空间**（`+2.0, +2.5, -1.0, -3.5`）+ `action_mask` + **黄灯两难区保护** + 路口 `allowed_speed` 限速 | 解决均匀探索期原地躺平，屏蔽非法向自行车道或断头车道（`getBestLanes`）变道，防止黄灯急刹蹭进路口或高速甩尾过弯 |
| **ADR-08** | **几何中心 + 4 轴 SAT 连续 OBB-TTC（`margin=0.30m`）** + 拆分 `AV–Cyclist` 专属 TTC | 消除 3 m 圆形包络对相邻平行车道的 `TTC=0.00s` 误报，过滤后车/静止排队干扰，精准衡量机非冲突风险 |
| **ADR-09** | **5 个 OSM 狭窄路口设置 `contPos="0"`** + 外科手术式非信号 `<1.0m` 极短边骑行转向过滤 + `--collision.mingap-factor 0.0` + 碰撞全员移除与按车去重 | 同短边防护下修前旧网仍报 32/150 回合（36 次记录）；最终三档各 100 种子 **0/300 碰撞 + 0/300 gridlock** |
| **ADR-10** | **因果归因奖励缩放**（`reward_scale=0.1` + 前车排队/冲突锥豁免） | 阻止主干道 AV 借旁侧骑行者免费挂机，防止红灯急刹错罚 AV |
| **ADR-11** | **显式启用 `carFollowModel="IDM"`** 与统一 28s 窗口、600 步 horizon、总量 1:2:3 到达梯度（`0.43 / 0.86 / 1.29 veh/s`） | 纠正 SUMO 默认 Krauss 命名误差，消除固定 horizon 混淆与 57.8 m 瓶颈溢流风险 |
| **ADR-12** | **评估侧有界骑行者收尾（`drain_remaining_cyclists`，3000 子步上限）+ gridlock 异常熔断/诊断列** + `libsumo` 进程单例互斥锁 | 消除慢骑行者的右截尾低估；全网静止 >=60s 时提前退出并标记 `gridlock`；`valid` 仅作诊断，Phase 2 主表使用 raw 全样本，不能用它剔除 RL 失败回合 |
| **ADR-13** | **外科手术式非信号 `<1.0m` 极短边骑行转向过滤**（保留 `_detect_micro_median_pairs` 仅限 `passenger` `29278782`）+ 保留 `4/7/11` 近似车队构成 | 全部 5 例残留死锁均由骑行者在 `322634672 ↔ 9873830132/9873830134` 间 `0.20m` 短边等待转入自行车道所致；此前将 `_detect_micro_median_pairs` 扩至 mixed-vclass 5 对会误封 SW 信号主干道双向车流，导致路由砍掉 66% 且指标倒挂。改用 `_detect_unsignalized_micro_mixed_stubs()` 精准过滤后，完整保留双向干道交通并实现 **0/300 gridlock + 0/300 碰撞** |

---

## 11.2 里程碑演进日志（Changelog）

- **2026-11-26 AM — 项目初始化与骨架搭建**：读取飞书《研究主线》与 Zotero Feng et al. (2026)，创建包结构、`configs/` 递归继承、文档及可编辑安装（`pip install -e . --no-deps --no-build-isolation`）。
- **2026-11-26 Noon — UTBM 路网多轮裁剪与纯化**：生成初版 `utbm.net.xml`（629→297 边，清除停车场杂线）、精修版 `utbm_trimmed.net.xml`（222 边），最终确定西侧双路口 `utbm_2int.net.xml`（86 边）作主训练场并补全 `docs/EXPERIMENT_GUIDE.md`。
- **2026-11-26 14:35–15:18 — Phase 1 环境实现与 GUI 打磨**：落地 `SumoBackend`、`RouteGenerator`、`ObservationBuilder`、`RewardCalculator`、`MetricsTracker`、`AVCyclistParallelEnv`、`RandomPolicy`/`IDMPolicy`、`run_baseline.py`，以及 `gui_settings.xml` + TraCI 墙钟节流/暂停控制。
- **2026-11-26 16:00–16:15 — 第一轮评审修复**：升级几何中心与 OBB-TTC、新增 `drain_remaining_cyclists`、子步快照刷新与 `sumocfg` 分支修复，扩展单测至 12/12 通过。
- **2026-11-26 16:19–16:53 — Git 基线与 P0/P1/P2 终极加固**：完成 `git init` 基线提交（`a6e2f1b`）、50/100 种子假碰撞审计与 `contPos="0"` 修复、启用真实 IDM、冻结 `53 / 228 / 7` MDP 接口、拆分 AV–Cyclist TTC、15/15 单元测试与 20 回合三档基线验收通过（后续已升级为 100 回合统一校准，见文末）。
- **2026-11-26 17:00 — 研究知识库文档初始化**：整理并输出 `docs/research/01`–`14` 全套课题文档待审阅。
- **2026-11-26 18:00–18:15 — 统一校准 + gridlock 守卫**：三档统一 `depart_window_s=28s`、`max_steps=600`，总量 1:2:3、车队构成近似恒定；`drain_remaining_cyclists` 改为 3000 子步上限并加入 `gridlock`（静止 >=60s）检测与 early-exit；`run_baseline.py` 新增 StopT / Timeout / Gridlock / valid 诊断列。
- **2026-11-26 20:50 — 外科手术式根因修复：保留双向干道 + 精准过滤非信号 `<1.0m` 短边骑行转向**：废止会误封 SW 信号主干道的 5 对一刀切方案，将 `_detect_micro_median_pairs()` 恢复为纯机动车 `29278782`（完整保留 30/30 机动车双向路由），同时新增 `_detect_unsignalized_micro_mixed_stubs()` / `_uses_unsignalized_micro_bike_stub_turn()` 仅剔除跨越无信号 `<1.0m` 短边做机非互转的骑行路由（保留 56/80 骑行路由）。三档 100 种子 IDM 最终达到 **0/300 碰撞 + 0/300 gridlock**，且安全/效率/排队指标全面恢复单调；当前工作区改动尚未 commit。
