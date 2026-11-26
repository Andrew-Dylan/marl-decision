# 07. 已完成的实验、实验配置及结果路径

截至目前，**Phase 1（环境工程化、路网几何审计与非学习基线验证）已全部完成并冻结**。所有结果均在固定 conda 环境 `/opt/homebrew/Caskroom/miniforge/base/envs/sumo/bin/python`（SUMO `1.28.0`）下实测得到。

---

## 7.1 已落地的实验资产与配置路径

| 类别 | 文件路径 | 说明 |
|---|---|---|
| Git 基线快照 | `git commit a6e2f1b` | P0/P1/P2 加固前的 Phase 1 初始快照（47 files）；当前 P0/P1/P2 改动暂位于工作区待提交 |
| 路网裁剪配置 | [configs/map_crop.yaml](../../configs/map_crop.yaml)、[configs/map_crop_trimmed.yaml](../../configs/map_crop_trimmed.yaml)、[configs/map_crop_2int.yaml](../../configs/map_crop_2int.yaml) | UTBM 297/222/86 边三版本可复现裁剪配置 |
| 几何修复覆盖 | [configs/utbm_2int_con_fix.con.xml](../../configs/utbm_2int_con_fix.con.xml) | 修复 5 个路口 8 条左转等待袋重叠的 `contPos="0"` 配置 |
| 环境配置 | [configs/env/base.yaml](../../configs/env/base.yaml)、[utbm_easy.yaml](../../configs/env/utbm_easy.yaml)、[utbm_medium.yaml](../../configs/env/utbm_medium.yaml)、[utbm_hard.yaml](../../configs/env/utbm_hard.yaml) | 冻结 MDP 参数（53/228/7）及 Easy/Medium/Hard 三档密度预设 |
| 核心代码 | [src/marl_decision/envs/](../../src/marl_decision/envs/)、`baselines/`、[scripts/run_baseline.py](../../scripts/run_baseline.py) | 完整 PettingZoo 并行环境、动态路由、OBB-TTC、因果奖励、指标与基线评估脚本 |
| 生成路网与 GUI | `maps/utbm/utbm_2int.{net.xml,rou.xml,sumocfg}`、[maps/utbm/gui_settings.xml](../../maps/utbm/gui_settings.xml) | 主训练路网及真实感慢放视图预设 |
| 自动化测试 | [tests/test_env_api.py](../../tests/test_env_api.py) | 15 项单元测试 + 官方 `pettingzoo.test.parallel_api_test` |

---

## 7.2 已完成实验记录

### 实验 A：UTBM 子路网坐标锁定与拓扑清洗验证
- **执行命令**：
  ```bash
  python scripts/crop_utbm_map.py --config configs/map_crop.yaml
  python scripts/crop_utbm_map.py --config configs/map_crop_trimmed.yaml
  python scripts/crop_utbm_map.py --config configs/map_crop_2int.yaml
  ```
- **产物路径**：`maps/utbm/utbm.net.xml`、`maps/utbm/utbm_trimmed.net.xml`、`maps/utbm/utbm_2int.net.xml`（以及历史预览图留存于系统 scratch 目录 `utbm_clean_preview.png`、`utbm_trimmed_preview.png` 与 `utbm_2int_preview.png`）。
- **校验结果**：三张路网均严格保持 `netOffset = [-336852.11, -5273565.19]`（抽样边与 `Track_1` 误差 $<1\text{ cm}$），`utbm_2int` 保留 86 条边（59 机动 / 27 独立自行车道）与 10 个信号灯。

### 实验 B：50 种子 / 100 种子 SUMO-IDM 路网假碰撞专项审计（修前 vs. 修后）
- **配置与开关**：`libsumo` 后端、`carFollowModel="IDM"`、`--step-length 0.1`、`--collision.check-junctions true`、`--collision.mingap-factor 0`、`--collision.action remove`、`--time-to-teleport -1`、随机信号灯相位。
- **执行规模**：`utbm_easy`（seeds `0..49`）、`utbm_medium`（seeds `0..49`）、`utbm_hard`（seeds `0..49` 及 `0..99` 压力测试）。
- **结论**：修前 150 局中发现 29 起几何假碰撞，100% 集中于 5 个路口的 `cont="1"` 等待袋；应用 `utbm_2int_con_fix.con.xml` 后全三档 50 种子与 Hard 100 种子均达到 **0 次碰撞、0 死锁**（详见 `08_preliminary_results_and_analysis.md`）。

### 实验 C：20 回合三档 IDM 基线 & Random 基线 + `traci`/`libsumo` 一致性验收
- **复现命令**（均于 2026-11-26 在工作区终端实时执行并验证通过）：
  ```bash
  python scripts/run_baseline.py --env-config configs/env/utbm_easy.yaml --policy idm --backend libsumo --episodes 20 --seed 0
  python scripts/run_baseline.py --env-config configs/env/utbm_medium.yaml --policy idm --backend libsumo --episodes 20 --seed 0
  python scripts/run_baseline.py --env-config configs/env/utbm_hard.yaml --policy idm --backend libsumo --episodes 20 --seed 0
  python scripts/run_baseline.py --env-config configs/env/utbm_easy.yaml --policy random --backend libsumo --episodes 5 --seed 0
  python scripts/run_baseline.py --env-config configs/env/utbm_easy.yaml --policy random --backend traci --episodes 3 --seed 0
  ```
- **JSON 归档提示**：上述验收结果已汇总写入 `08_preliminary_results_and_analysis.md`；后续正式跑论文基线对比时，建议统一追加 `--output-json outputs/<exp_name>.json` 保存原始逐回合明细（`outputs/` 已在 `.gitignore` 中排除）。

### 实验 D：全量单元测试与 PettingZoo 官方 API 合规验证
- **复现命令**：
  ```bash
  python -m unittest discover -s tests -v
  ```
- **验证结果**：`Ran 15 tests in 1.25s ... OK`（覆盖配置梯度、MDP 维度、对称动作、OBB-TTC 并行零误报与冲突精度、$SE(2)$ 不变性、因果奖励归因、黄灯两难区、拐弯限速、`getBestLanes` 掩码、`libsumo` 单例保护、临时 `.rou.xml` 清理以及 `pettingzoo.test.parallel_api_test(env, num_cycles=20)`）。
