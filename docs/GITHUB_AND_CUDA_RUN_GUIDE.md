# GitHub 同步与 `i7-9750H + GTX 1660 Ti`（CUDA）实验运行指南

本文档记录将 `marl-decision` 从本机 Mac（Apple M5）推送到 GitHub，并在 **`i7-9750H（6 核 12 线程）+ GTX 1660 Ti（6GB CUDA）`** 机器上完成环境配置、CUDA / `libsumo` 校验、M0 门控审计与 M1/M2 RL 训练的完整操作步骤。

> **推送前提示**：
> - 超过 40MB 的参考文件 `Track_1/map.xml` 已被 `.gitignore` 忽略；`Track_1/map.net.xml` 仅 `29 MB`，可直接随常规 Git 推送（无需 LFS）。
> - 当前 `docs/audits/mdp_v2_exposure_audit.json` 与 `docs/audits/mdp_v2_belief_pilot_g2.json` 仍为早先旧口径样本；在新机器跑完 **第三步 A（M0 审计）** 后会自动覆盖为 100 种子 / `24d+18d` / `Mondrian` 正式口径，届时再随结果 commit 回 GitHub 即可。

---

## 第一步：在本机 Mac 提交并推送到 GitHub

当前远端已经配置完成，无需再次 `git remote add origin`：

- `origin = https://github.com/Andrew-Dylan/marl-decision.git`
- 仓库可见性：**private**
- 默认分支：`master`

```bash
cd /Users/andrew/project/marl-decision

# 1. 检查工作区改动，确认无多余大文件或临时文件
git status --short

# 2. 暂存并提交本轮修复/文档
git add -A
git commit -m "perf: prepared OBB visibility, build_all_obs step path and i7 latency docs"

# 3. 推送（首次已用 -u 绑定；之后直接 push）
git push
```

> 若在 i7 机器上首次拉取，使用 `git clone https://github.com/Andrew-Dylan/marl-decision.git`；之后只需 `git pull` 即可同步。

---

## 第二步：在 `i7-9750H + GTX 1660 Ti` 机器上配置环境

**强烈建议使用 Ubuntu 原生系统或 Windows 下的 WSL2（Ubuntu）**：可直接通过 `pip` 安装 `eclipse-sumo` 与 `libsumo` C++ 进程内接口；若退回 Windows 原生 Socket `traci`，SUMO 交互吞吐会再慢 `2.5～3` 倍。

```bash
# 1. 拉取仓库代码
git clone https://github.com/Andrew-Dylan/marl-decision.git marl-decision
cd marl-decision

# 2. 创建干净的 Python 3.12 环境（若未装 conda，可改用 python3.12 -m venv .venv）
conda create -n sumo python=3.12 -y
conda activate sumo

# 3. 先安装带 CUDA 支持的 PyTorch（以本机 NVIDIA 驱动支持的 CUDA 版本为准，如 cu124 或 cu121）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 4. 安装其余依赖与本仓库可编辑包
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
```

### 验证 CUDA、`libsumo` 与全量单元测试（务必全通过再开跑）

```bash
python -c "
import torch, libsumo
print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('libsumo:', libsumo.__name__)
"
python -m unittest discover -s tests -v
```

确认输出包含：
- `CUDA available: True NVIDIA GeForce GTX 1660 Ti`
- `Ran 33 tests ... OK`（其中 `test_hard_density_visibility_and_obs_latency` 经 prepared OBB 优化后，在 `i7-9750H` 上也应低于 `5.0 ms` / `8.0 ms` 门限；若 CPU 负载波动，可按 [16 号文档](../research/16_v2_obs_performance_notes.md) 用 `MARL_OBS_LATENCY_LIMIT_MS` / `MARL_OBS_BELIEF_LATENCY_LIMIT_MS` 临时放宽）

建议同时跑一次本机 benchmark，记录真实硬件数字：

```bash
python scripts/bench_obs_latency.py --repeats 300 --output docs/audits/obs_latency_i7.json
```

> **SUMO 路径故障兜底**：如果运行时提示找不到 SUMO 数据目录，执行以下任一方案：
> - 方案 A：`export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")`
> - 方案 B：`sudo apt install sumo sumo-tools` 并设 `export SUMO_HOME=/usr/share/sumo`

---

## 第三步：在 `i7-9750H + GTX 1660 Ti` 上运行实验

### A. 先把 M0 新口径非 RL 审计一次性闭环（合计约 `16～22` 分钟）

`audit_occlusion_exposure.py`（3 档 × 3 策略 × 100 种子）与 `spike_occluded_idm.py`（100 种子对比）各占 1 核 CPU，可分别在两个终端同时开跑；`pilot_belief_g2.py` 会自动调用 `GTX 1660 Ti` CUDA 完成 24 维/18 维 × 四对照训练与校准：

```bash
# 终端 1：100 种子 Gate G1 遮挡暴露度审计
python -u scripts/audit_occlusion_exposure.py

# 终端 2：100 种子 Occluded-IDM 并行 Spike
python -u scripts/spike_occluded_idm.py --episodes 100

# 待 CPU 空闲或直接接着运行：Gate G2 时序信念对比与校准实验（自动启用 CUDA）
python -u scripts/pilot_belief_g2.py --epochs 10 --batch-size 1024 --lr 0.002 --threads 1
```

跑完后建议把刷新的正式 JSON（[mdp_v2_exposure_audit.json](audits/mdp_v2_exposure_audit.json)、[mdp_v2_occluded_idm_spike.json](audits/mdp_v2_occluded_idm_spike.json)、[mdp_v2_belief_pilot_g2.json](audits/mdp_v2_belief_pilot_g2.json)）推回 GitHub：

```bash
git add docs/audits/
git commit -m "chore: record calibrated 100-seed G1, Occluded-IDM spike, and 24d/18d G2 audits"
git push
```

### B. 运行 M1 / M2 RL 训练与同口径评估（务必携带 `--device cuda --threads 1`）

```bash
# 1. 先跑一条 Easy Smoke 曲线，确认收尾评估、TensorBoard 与日志正常（约 7-8 分钟）
python -u scripts/train.py \
  --env-config configs/env/utbm_easy_v2.yaml \
  --algo-config configs/algo/mappo_entity_gru.yaml \
  --total-timesteps 200000 \
  --seed 0 \
  --device cuda \
  --threads 1

# 2. 训练完成后，按与 IDM / Occluded-IDM / Random 同一 100 种子口径评估最佳模型
python scripts/run_baseline.py \
  --env-config configs/env/utbm_easy_v2.yaml \
  --policy checkpoint \
  --checkpoint outputs/runs/mappo_utbm_easy_v2_s0/best_model.pt \
  --backend libsumo \
  --episodes 100 \
  --seed 0
```

### 多进程并发挂机与监控技巧

- **并发数量建议**：`i7-9750H` 为 6 核、GTX 1660 Ti 为 6GB 显存；每个训练进程务必显式传 `--device cuda --threads 1`（锁定单进程 PyTorch CPU 线程，防止抢占 SUMO 的 C++ 单核资源），最多同时并行 **3～4 个不同 `--seed` 或 `--algo-config` 的进程**，总显存占用仅约 `1.2 GB`。
- **查看实时训练曲线**：
  ```bash
  tensorboard --logdir outputs/runs --port 6006
  ```
- **不同算法预设配置**：
  - `configs/algo/ippo.yaml`（分散式 Critic）
  - `configs/algo/mappo.yaml`（集中式 `[state(228), obs_i(92)]` MLP）
  - `configs/algo/mappo_gru.yaml`（集中式 Critic + GRU `T_chunk=16, burn_in=4`）
  - `configs/algo/mappo_entity_gru.yaml`（集中式 Critic + EntityAttn-GRU）
