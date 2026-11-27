# 07. 已完成的实验、实验配置及结果路径

截至目前，**Phase 1（环境工程化、路网几何审计与非学习基线验证）已完成工程实现，最终统一校准（28s/600 + gridlock guard）待审阅后提交**。所有结果均在固定 conda 环境 `/opt/homebrew/Caskroom/miniforge/base/envs/sumo/bin/python`（SUMO `1.28.0`）下实测得到。

---

## 7.1 已落地的实验资产与配置路径

| 类别 | 文件路径 | 说明 |
|---|---|---|
| Git 基线快照 | `git commit a6e2f1b` / `git commit d3cbfc2` | `a6e2f1b` 为 P0/P1/P2 加固前初始快照；`d3cbfc2` 已提交 P0/P1/P2 加固与 research 文档；本轮 28s/600 + gridlock guard 校准改动暂在工作区待审阅（未提交） |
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

### 实验 B：修前 50 种子 vs. 修后 100 种子 SUMO-IDM 碰撞审计
- **配置与开关**：`libsumo` 后端、`carFollowModel="IDM"`、`--step-length 0.1`、`--collision.check-junctions true`、`--collision.mingap-factor 0`、`--collision.action warn`（环境侧即时移除碰撞双方）、`--time-to-teleport -1`、随机信号灯相位；统一 `depart_window_s=28.0`、`max_steps=600`。
- **执行规模**：修前旧网 `utbm_easy/medium/hard` 各 50 种子（`0..49`）；修后新网三档各 **100 种子**（`0..99`）。
- **结论**：在当前外科手术式短边防护下，修前旧网（`outputs/verify/utbm_2int_baseline.net.xml`）仍有 **32/150 回合（36 次碰撞记录、13 个骑行者碰撞回合、1 次 gridlock）**，充分复现 `cont="1"` 等待袋冲突；应用 `utbm_2int_con_fix.con.xml` 后，新网三档各 100 种子达到 **0/100 碰撞、0/100 骑行者碰撞、0/100 gridlock**（同时保留完整双向干道车流）；详细数据见 `08_preliminary_results_and_analysis.md`。

### 实验 C：100 回合三档 IDM 基线 & 20 回合/档 Random 基线
- **复现命令**（新校准）：
  ```bash
  python scripts/run_baseline.py --env-config configs/env/utbm_easy.yaml --policy idm --backend libsumo --episodes 100 --seed 0 --output-json outputs/final3/idm_easy_100ep.json
  python scripts/run_baseline.py --env-config configs/env/utbm_medium.yaml --policy idm --backend libsumo --episodes 100 --seed 0 --output-json outputs/final3/idm_medium_100ep.json
  python scripts/run_baseline.py --env-config configs/env/utbm_hard.yaml --policy idm --backend libsumo --episodes 100 --seed 0 --output-json outputs/final3/idm_hard_100ep.json
  for t in easy medium hard; do python scripts/run_baseline.py --env-config configs/env/utbm_${t}.yaml --policy random --backend libsumo --episodes 20 --seed 0 --output-json outputs/final3/random_${t}_20ep.json; done
  ```
- **结果**：三档 IDM 均 **0/100 碰撞、0/100 gridlock、CycPass=100%**；AVPass 为 **99.75% / 98.14% / 98.18%**，AV 均速 **8.68 / 7.37 / 6.82 m/s**，StopT **4.81 / 7.55 / 8.00 s**，Timeout **1% / 12% / 17%**，MaxConnQ **1.35 / 2.20 / 2.62**。Random 碰撞率为 **45% / 95% / 100%**，均速 **7.71 / 7.05 / 7.19 m/s**。详细表格见 `08_preliminary_results_and_analysis.md`。
- **traci/libsumo 一致性**：同 3 个种子（0..2）下两后端 `rl_steps`、碰撞、MinTTC、AVPass、CycPass、AV 均速、MaxConnQ、gridlock 逐字段全等（仅 `mean_inference_ms` 因墙钟测量不同），已验证排除后端语义差异。
- **JSON 归档提示**：`outputs/` 仍在 `.gitignore` 中；正式论文数据建议另存到 `reports/` 或 `docs/audits/` 后再 commit。

### 实验 D：全量单元测试与 PettingZoo 官方 API 合规验证
- **复现命令**：
  ```bash
  python -m unittest discover -s tests -v
  ```
- **验证结果**：`Ran 15 tests ... OK`（本次实测 ~1.1s；覆盖配置梯度、MDP 维度、对称动作、OBB-TTC 并行零误报与冲突精度、$SE(2)$ 不变性、因果奖励归因、黄灯两难区、拐弯限速、`getBestLanes` 掩码、外科手术式非信号 `<1.0 m` 极短边骑行转向过滤、drain/gridlock 早退与 collision forwarding、`libsumo` 单例保护、临时 `.rou.xml` 清理以及 `pettingzoo.test.parallel_api_test(env, num_cycles=20)`）。
