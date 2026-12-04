# Global Experiment Protocol & Tuning Constraints

> **Status**: Active global constraint for all Stage 3+ reward/hyperparameter screening, ablation, and paper-table experiments in `marl-decision`.  
> **Scope**: Applies to every human and AI session operating on this repository (local Mac & remote Colab/GPU runtimes).

---

## 1. Code & Configuration Isolation
- **YAML-only tuning**: Routine screening and hyperparameter sweeps MUST only modify YAML presets (`configs/env/*.yaml`, `configs/algo/*.yaml`); never alter `RewardConfig` dataclass defaults or hardcode weights directly in `src/marl_decision/envs/reward.py`.
- **New switch contract**: Whenever a new mechanism or config switch is genuinely required, it MUST land as an independent commit containing **code change + unit tests**, and its **default value MUST preserve 100% behavioral parity with the previous baseline** (zero regressions on existing unit tests or frozen presets).

---

## 2. Single-Variable Control & Attribution
- **One knob per round**: From the next screening round onward, each round may vary **strictly 1 variable (knob)** relative to its control baseline.
- **B2 handoff rule**:
  - **If B2 succeeds**: Lock B2 as the new baseline immediately, then run Leave-One-Out (LOO) ablations afterward to complete component attribution.
  - **If B2 fails**: Retain only unambiguous bug-fix switches (specifically `idle_red_light_exempt_in_junction: false`), freeze that as the clean baseline, and screen individual reward weights one variable at a time.

---

## 3. Seed Separation & Anti-Overfitting
> **Code verification (`scripts/train.py#L408-L418`, `src/marl_decision/algos/ppo.py#L579`)**: Training episode seeds are drawn randomly via `self.rng.integers(0, 2**31 - 1)` from `--seed`, whereas periodic training evaluation uses `algo.eval_seed` (default `1000`, episodes `1000..1049`). Thus `--seed 1000/1001/1002` does not collide with `eval_seed = 1000..1049`.

- **Screening split (tuning / selection)**:
  - Training RNG seeds: **`--seed 1000, 1001, 1002`**.
  - Evaluation episodes during screening: training-internal `eval_seed = 1000..1049` (50 ep) or held-out validation `run_baseline.py --seed 2000`.
  - When warm-starting Hard screening from existing Medium checkpoints, use a fixed deterministic pairing (`1000 <- s0`, `1001 <- s1`, `1002 <- s2`) and keep it constant across all compared arms.
- **Confirmation split (official paper tables)**:
  - Training RNG seeds: **`--seed 0, 1, 2`**.
  - Official held-out evaluation: **`run_baseline.py --seed 0 --episodes 100`** (episode seeds `0..99`) on `utbm_medium_v2`, `utbm_hard_v2`, and zero-shot OOD `configs/env/utbm_trimmed_v2.yaml`.
- **Strict non-leakage**: Never tune hyperparameters or select reward weights using Confirmation (`seed 0/1/2` official 100-ep) or OOD (`utbm_trimmed_v2`) results.

---

## 4. Compute Budget & Concurrency Cap
- **Screening budget**: Maximum **4–6 rounds** total; each screening round runs **`3 seeds × 102,400 steps`** (`upd=50`, ~20–30 min on 8 vCPU).
- **Promotion gate**: At most **1 finalist** per screening batch promotes to the **`300k steps` (`upd=150`)** stability check (explicitly guarding against late-training degradation seen in B1 between `upd=50` and `upd=150`) before full `1.024M` Confirmation.
- **Strict serial execution across branches**: Never launch multiple competing experiment branches in parallel on the same host (avoid CPU contention, noisy FPS, and entangled evidence chains).

---

## 5. Stop-Loss & Pivot Rule
- **Hard stop-loss**: If **2 consecutive reward-tuning rounds** fail to move **`StopLine`** or **`shd`** meaningfully toward target across the 3 seeds (same direction across seeds), **immediately terminate reward tuning**.
- **Mandatory pivot**: Stop stacking reward weights and pivot to structural/mechanism-level levers:
  1. Shield logic (e.g., Layer-1 / clear-box pulse handoff),
  2. Action space / execution dynamics,
  3. Curriculum / initialization schedule, or
  4. IDM behavior distillation / warm-start.

---

## 6. Frozen Three-Layer Decision Rubric (Reference)
1. **Hard Exit Gate (official 100-ep, `seed=0..99`)**:
   - `CycC == 0.0%`, `AVMotor (av_av + av_hdv) <= 1 / 100`, `Gridlock == 0.0%`
   - `AVPass >= 90.0%`, `Timeout <= 32.0%`, `InJStop <= 5.0 s`
   - `CycTTC<3s <= 7.0%`, `CycDRAC mean < 8.0 m/s²` AND `CycDRAC p95 < 8.0 m/s²`
2. **Mechanism Metrics**: `StopLine` (moving from `~11 s` toward IDM's `4.38 s`), `TotStop`, `raw_acc / shd` (`shd < 30%`, no reward-vs-shield fighting), `ep_cost / λ`, and collision `pairs`.
3. **Three Outcomes**:
   - **Success**: `StopLine ↓ ≥ 2 s`, `TO ↓ ≥ 8 pp`, `AVPass ↑ ≥ 2 pp`, safety flat -> continue to `200–300 upd` + 100-ep check.
   - **Partial**: `StopLine` drops but `TO` stalls -> inspect tail-lagging AV routes/red lights; do **not** keep raising reward weights.
   - **Backfire**: `shd ↑ > 30%`, `raw_acc` spikes, `AVMotor` rises, `CycTTC > 7%`, or `CycDRAC >= 8` -> abort reward branch immediately and pivot to shield/action layer.
