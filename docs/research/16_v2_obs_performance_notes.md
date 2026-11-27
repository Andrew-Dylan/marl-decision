# 16. MDP v2 观测性能修复记录：prepared OBB、标量 clamp 与 i7 复测

> **日期**：2026-11-27  
> **范围**：MDP v2（`92/228/7`）的 LOS 遮挡观测性能，不改变任何 MDP 维度或数值语义。  
> **结论**：`build_all_obs` 在 M5 上从约 `1.26 ms` 降到约 `0.63 ms`（约 2×）；`obs + 24d belief` 从约 `2.24 ms` 降到约 `1.13 ms`。i7-9750H 上按旧比例预计 `build_all_obs ≈ 1.8 ms`、`obs+belief ≈ 3.2 ms`，低于 `5.0 / 8.0 ms` 门限，但**必须在 i7 上以实测为准**。

---

## 1. 问题背景

`i7-9750H` 上运行 `test_hard_density_visibility_and_obs_latency` 时，hard 满编场景的观测耗时约 `6.4 ms`，超过旧测试的 `5.0 ms` 阈值。排查后确认这不是 MDP 语义错误，而是三处可直接优化的热点与一个硬件相关的测试阈值问题：

1. 每对 `(AV, cyclist)` 都重复扫描并构造机动车遮挡列表，且每条射线都重算遮挡车的 `radians/sin/cos/hl/hw`；
2. `build_obs` 大量标量值反复走 NumPy `np.clip(...)` 的 C 分发，单次开销很小但每步每车多次；
3. 旧测试把“观测构建 + 24 维信念真值构建”混在同一个 `5.0 ms` 断言里，没有拆分训练实际路径（M1/M2 只跑 `build_all_obs`，M3 才跑 belief）；
4. `build_all_obs` 虽然可以复用 prepared occluders，但 `AVCyclistParallelEnv.step()` 原来仍逐 agent 调 `build_obs`，实际训练路径没有吃到全部优化。

---

## 2. 已落地的修改

| 文件 | 修改 |
|---|---|
| `src/marl_decision/envs/visibility.py` | 新增 `PreparedOccluder`、`prepare_occluders()`、`_segment_hits_prepared_obb()`；每步只预计算一次机动车 OBB 朝向/半轴/外接圆，先平方距离剪枝再 5 射线 slab 相交 |
| `src/marl_decision/envs/observation.py` | `build_obs(..., _prepared_occluders=...)` 支持复用；`build_all_obs` 每步只 `prepare_occluders` 一次；标量 `np.clip` 替换为纯 Python `_clamp` |
| `src/marl_decision/envs/av_cyclist_env.py` | `step()` 改为 `observations = obs_builder.build_all_obs(final_snap, step_agents)`，让训练实际路径复用同一份 prepared occluders |
| `tests/test_mdp_v2_visibility_and_belief.py` | 拆分为 `build_all_obs < 5.0 ms`（M1/M2 训练路径）与 `obs + belief < 8.0 ms`（M3 路径）；增加 prepared 路径对独立慢速参考实现的差分测试；增加 `_clamp` 对 `np.clip` 的边界测试；性能上限支持环境变量覆盖 |
| `scripts/bench_obs_latency.py` | 新增可复现的实验硬件延迟 benchmark，输出 host/CPU/obs/belief 的 JSON，可选写入 `docs/audits/` |

### 数值语义

- `prepare_occluders` 只预计算几何，不改变可见性判定；`compute_cyclist_visibility_prepared` 内仍按原逻辑跳过 ego 与目标骑行者，并保持“可见射线数 / 5 ≥ 0.30”的判定。
- `_clamp` 对有限值与 `np.clip` 等价；新增测试覆盖 `±inf`、`NaN`、边界值与多组上下界。
- `prepared` 路径与独立慢速参考实现（直接逐射线调用 `segment_intersects_obb`）在随机满编场景上逐对比较 `visible / visible_rays`。

---

## 3. M5 实测

同一 hard 满编合成场景（11 AV × 6 骑行者 × 19 HDV，80 m 方框，`--repeats 300`）：

| 指标 | 优化前 | 优化后 | 说明 |
|---|---:|---:|---|
| `build_all_obs`（M1/M2 训练路径） | 1.264 ms | **0.630–0.647 ms** | 约 2.0× |
| `build_all_obs + belief24`（M3 路径） | 2.237 ms | **1.128–1.173 ms** | 约 2.0× |
| 逐 agent `build_obs` 循环（旧 env 路径） | — | 0.724–0.730 ms | 仅比 `build_all_obs` 多约 15%，但新 env 已复用 prepared |

> 优化前数字来自同一轮排查的 profiler 记录；优化后数字由 `scripts/bench_obs_latency.py` 在本机 M5 实测（多次运行存在约 3% 波动）。不同机器、Python 版本与后台负载会有差异，**只作为相对加速参考，不作为绝对性能承诺**。

复现命令：

```bash
python scripts/bench_obs_latency.py \
  --preset configs/env/utbm_hard_v2.yaml \
  --repeats 300 \
  --output docs/audits/obs_latency_$(hostname -s).json
```

---

## 4. i7-9750H 复测与门限

本机（M5）修复后测试结果：**`33/33 OK`，约 `5.8 s`**；新增两条测试分别校验 prepared 路径与独立参考实现的可见性一致、`_clamp` 与 `np.clip` 的边界一致。

i7 上先拉取最新代码，再跑：

```bash
git pull
python -m unittest discover -s tests -v
python scripts/bench_obs_latency.py --repeats 300 --output docs/audits/obs_latency_i7.json
```

预期（按旧 i7/M5 比例外推，**必须实测确认**）：

- `build_all_obs ≈ 1.8 ms`；
- `build_all_obs + belief24 ≈ 3.2 ms`；
- 均低于默认门限 `5.0 / 8.0 ms`。

若 i7 因后台负载或 CPU 波动擦边，可在不修改测试代码的情况下临时放宽门限：

```bash
MARL_OBS_LATENCY_LIMIT_MS=10 \
MARL_OBS_BELIEF_LATENCY_LIMIT_MS=12 \
python -m unittest discover -s tests -v
```

默认仍保持 `5.0 / 8.0 ms` 严格门限；i7 稳定通过后不需要设置该变量。

---

## 5. 未改变的内容

- `obs` 仍为 `92` 维，`state` 仍为 `228` 维，动作为 `7` 个离散动作；
- LOS 仍为 5 射线、`vis_ratio < 0.30` 判为遮挡；
- v1 `53/228/7` 接口与 IDM/Random 结果不受影响；
- 本记录不涉及 M0 的 G1/G2 正式重跑，也不改变 M3/M4 的 stub 边界。

---

## 6. 相关文档

- MDP v2 规范：[15_mdp_v2_spec.md](15_mdp_v2_spec.md)
- i7 CUDA 运行指南：[GITHUB_AND_CUDA_RUN_GUIDE.md](../GITHUB_AND_CUDA_RUN_GUIDE.md)
- 环境与实验手册：[EXPERIMENT_GUIDE.md](../EXPERIMENT_GUIDE.md)
- 自行车路线语义修复：[17_cyclist_route_sidepath_policy.md](17_cyclist_route_sidepath_policy.md)
