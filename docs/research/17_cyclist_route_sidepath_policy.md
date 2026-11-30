# 17. 自行车路线语义修复：sidepath-aware 策略与 benchmark v2 变更

> **日期**：2026-11-27  
> **状态**：MDP v2 benchmark 默认策略；Phase 1 v1 旧结果通过 `balanced_legacy` 保留可复现。  
> **一句话**：禁止自行车沿主/次干道机动车道纵向骑行；只允许路口短距离横穿、以及没有平行专用道的 residential 共享街。当前 v2 默认策略为 `sidepath_aware`。

---

## 1. 问题：为什么 GUI 里会看到自行车在机动车道骑行

原 `RouteGenerator._select_cyclist_routes` 对自行车路线做 **50%:50% 交替抽取**：

- `uses_dedicated_cycleway=True` 的路线：只要求“至少包含一段 bike-only 边”；
- `mixed_routes`：整条路线不含 bike-only 边，直接走 `passenger + bicycle` 共享边。

实测 `utbm_2int`：

- 旧路线池 **56** 条中，26 条 `ded=True`、30 条 mixed；
- **4 条 ded=True 路线仍包含 135–240 m 的 `highway.primary` 主干道**（Boulevard Anatole France）：
  - `30746961#4 → 93392008#3`
  - `30747223#12 → 929171240#1`
  - `929173018#6 → 30746961#11`
  - `93656334#3 → 30747223#16`
- 另有 12 条 ded 路线包含 ≥5 m 的 `highway.tertiary` 混合段（如 57.8 m 的 `711422949#2` 连接段）；
- 即使 `ded=True`，路线首尾仍可能有 **128–238 m 的混合 approach/exit**；旧 `_compute_depart_arrival_pos` 只按首/尾边长截断，没有按第一段/最后一段 bike-only 边截断；
- easy 档 2 名骑行者按 50:50 必然产生 **1 dedicated + 1 mixed**，所以默认 seed 0 就能看到一条主干道 mixed 路线。

这不是 SUMO/地图错误，而是**路线生成语义问题**。路口过街横穿机动车道是必要且允许的；不合理的是“沿主干道纵向骑行”。

---

## 2. 新策略：`cyclist_route_policy`

`RouteGeneratorConfig` 新增：

```yaml
scenario:
  cyclist_route_policy: sidepath_aware   # sidepath_aware | dedicated_only | balanced_legacy
```

- **`sidepath_aware`（v2 默认）**：
  - 主干道/次干道（primary/secondary/tertiary/trunk）的 ≥5 m 混合边：禁止；
  - 任何存在**平行 bike-only 侧道**的 ≥5 m 混合边：禁止；
  - <5 m 的混合 stub：允许（路口过街/短连接）；
  - 无平行专用道的 `highway.residential` 共享街：允许（保留 NW Thierry-Mieg / Ribot 混行场景）；
  - 禁止窄 1.0 m 专用道在无信号 priority 节点直行的已知冲突连接（map-agnostic 检测，不写死边 ID）。
- **`dedicated_only`**：只保留无纵向混合段的专用道路线（纯 cycleway + 短 stub）；用于“完全不走机动车道”的消融/压力测试。
- **`balanced_legacy`（v1 冻结）**：保留旧 56 条路线与 50:50 采样，复现 Phase 1 v1 结果。

### 2.1 自行车最短路：自定义加权 Dijkstra

不能直接用 `sumolib.net.getShortestPath`：

- 它默认 `fastest=False`，cost 是**几何长度**（不是按 50 km/h 限速）；
- 57.8 m 的混合连接 `711422949#2` 比 64.3 m/66.2 m 的平行红砖道更短，因此纯 length 搜索会优先选混合路，并把它作为“最短”返回；
- 旧代码随后把 connector route 过滤掉，导致 100% 红砖道 fringe-to-fringe 路线只剩 2 条（2int）、0 条（trimmed）。

新实现 `_discover_sidepath_bicycle_routes()` 使用自定义 edge cost：

1. bike-only 边：`length`；
2. <5 m 混合 stub：`length`；
3. 主干道/次干道 ≥5 m 混合边，或存在平行 bike-only 侧道的 ≥5 m 混合边：`length × 100`；
4. 无平行侧道的 residential 混合边：`length`（真实共享街）；
5. 禁止已知窄专用道冲突连接；
6. Dijkstra 后再做一次硬过滤，确保不会退回禁行混合边。

### 2.2 平行侧道检测（map-agnostic）

对每条 ≥5 m 混合边，比较边中点与 bike-only 边的中点/方向：

- 距离 ≤ `parallel_sidepath_max_dist_m`（默认 40 m）；
- 方向夹角 ≤ `parallel_sidepath_max_angle_deg`（默认 35°）；
- 命中则标记为“有平行专用道”，禁止其长混合段。

该规则不依赖 cluster ID（`utbm_2int` 上 `0=NW, 1=SW`；`utbm_trimmed` 上 `0=东侧主干道, 2=NW, 3=SW`），也不用写死 `highway.primary` 字符串；在两张图上均可用。

### 2.3 路线诊断字段

`CandidateRoute` / `EpisodeRoutePlan.cyclist_route_stats` 新增：

- `mixed_lane_m`：混合边总长度；
- `mixed_lane_ratio`：混合长度 / 路线总长；
- `longitudinal_mixed_m`：≥5 m 的纵向混合段；
- `crossing_mixed_m`：<5 m 的路口过街/连接段；
- `parallel_sidepath_mixed_m`：其中位于“有平行专用道”道路上的比例（v2 默认应为 0）。

论文/审计应报告这些字段；`mixed_lane_ratio` 高不代表一定错误（无专用道的共享街可以高），但 `parallel_sidepath_mixed_m > 0` 或 `highway.primary/tertiary` 的 `longitudinal_mixed_m > 0` 是不允许的。

---

## 3. 实测结果（2026-11-29 刷新，M5 + libsumo，协调 TLS + 收紧 `sidepath_aware`）

### 3.1 路线池

| 地图 | legacy 50:50 | `sidepath_aware` | `dedicated_only` |
|---|---:|---:|---:|
| `utbm_2int` | 56 | **11**（`2` 条纯专用道 + `7` 条专用道与共享支路接驳走廊 + `2` 条西北共享支路；自然均衡抽样，取消 50:50 强制混行与静默回退） | 2 |
| `utbm_trimmed` | 113 | **17**（`17` 条含专用道走廊 + `0` 条纯混行） | 2 |

- `utbm_2int` 11 条 `sidepath_aware` 走廊的 `longitudinal_mixed_m` 精确组成：
  - **2 条纯红砖专用道**（`uses_dedicated_cycleway=True`, `longitudinal_mixed_m == 0.0 m`）；
  - **7 条含专用道+无平行侧道共享支路接驳走廊**（`uses_dedicated_cycleway=True`, `longitudinal_mixed_m ∈ [122.9, 145.4] m`）；
  - **2 条西北共享支路**（`uses_dedicated_cycleway=False`, `longitudinal_mixed_m == 268.2 m`）；
  - 全部 11 条满足 `parallel_sidepath_mixed_m == 0.0 m`，100 种子自然均衡抽样下含专用道走廊占比约 `~83%`、纯共享支路约 `~17%`（保住 Medium/Hard `NV1` 真实盲区骑行者与 C2 单车道混行场景）；
- 禁止所有 `highway.primary/secondary/tertiary/trunk` 混合边（**无论长度是否 `<5 m`**，彻底堵死西南大路口 `0.20 m` 拆分短边斜穿）；
- 通用几何过滤无信号节点上 `passenger → 窄专用道 (<=1.2 m)` 左转切入连接，消除 `seed=95` 的无信号冲突。

### 3.2 安全与 G1 暴露度审计（100 seeds × 3 档）

- **100 种子 Spike（`docs/audits/mdp_v2_occluded_idm_spike.json`，`oracle_sanity_pass=True`）**：
  - `utbm_easy_v2`：`Oracle-IDM` `0/100` 碰撞、`AVPass=100.0%`；`Occluded-IDM` `0/100` 碰撞、`blind=4.75/ep`；
  - `utbm_medium_v2`：`Oracle-IDM` `0/100` 碰撞、`AVPass=99.43%`；`Occluded-IDM` `0/100` 碰撞、`blind=16.60/ep`；
  - `utbm_hard_v2`：`Oracle-IDM` `0/100` 碰撞、`AVPass=98.91%`；`Occluded-IDM` `3/100` 碰撞（`1/100` 骑行者碰撞）、`AVPass=98.45%`、`blind=24.88/ep`；
- **100 种子 G1 门控（`docs/audits/mdp_v2_exposure_audit.json`，`gate_g1_pass=True`）**：
  - `Easy`：`risk_occ=0.99/ep (55%)`, `NV1/NV2=0/1`, `Top5=100.0%`, `Kc4_conf_ov=0.0%`；
  - `Medium`：`risk_occ=7.57/ep (97%)`, `NV1/NV2=3/29`, `Top5=90.64%`, `Kc4_conf_ov=0.0%`；
  - `Hard`：`risk_occ=25.86/ep (100%)`, `NV1/NV2=18/145`, `Top5=88.84%`, `Kc4_conf_ov=0.0392%`。

---

## 4. 影响与迁移

- **v1 Phase 1 结果**：`configs/env/utbm_*.yaml` 显式设置 `balanced_legacy`，旧 53/228/7、IDM 0/300 结果仍可复现；
- **v2 MDP 基准**：`configs/env/utbm_*_v2.yaml` 显式设置 `sidepath_aware`，G1/G2/IDM/Random 审计与主实验必须用 v2 重新跑；
- **旧 `docs/audits/mdp_v2_exposure_audit.json`** 仍是旧路线池结果；M0 必须重跑 G1/Spike/G2 并覆盖；
- `maps/utbm/utbm_2int.rou.xml` 是静态参考文件，不参与 `AVCyclistParallelEnv` 的在线路线生成；如需 GUI 重放，用 `run_baseline.py` 或重新生成。

### 复现命令

```bash
# 路线池统计
python -c "
from marl_decision.envs.route_generator import RouteGenerator
from marl_decision.utils.config import load_config
for name in ('utbm_2int','utbm_trimmed'):
    rg=RouteGenerator(f'maps/utbm/{name}.net.xml', config=load_config('configs/env/utbm_hard_v2.yaml'))
    print(name, len(rg.legacy_bicycle_routes), len(rg.sidepath_bicycle_routes), len(rg.bicycle_routes))
"

# v2 IDM 30 seeds
python scripts/run_baseline.py \
  --env-config configs/env/utbm_hard_v2.yaml \
  --policy idm --episodes 30 --seed 0 --backend libsumo
```

---

## 5. 相关文件

- 路线实现：[route_generator.py](../../src/marl_decision/envs/route_generator.py)
- 单测：[test_route_sidepath_policy.py](../../tests/test_route_sidepath_policy.py)
- v2 规范：[15_mdp_v2_spec.md](15_mdp_v2_spec.md)
- 观测性能记录：[16_v2_obs_performance_notes.md](16_v2_obs_performance_notes.md)
- v1/v2 配置：[configs/env](../../configs/env)
