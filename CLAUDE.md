# marl-decision — Agent & Experiment Contract

> Ignore `docs/archive/` (historical notes/reports kept for thesis writing only).
> Active docs: `README.md`, `docs/ARCHITECTURE.md`, `docs/CALM27_PAPER_SKELETON.md`, `docs/CALM27_TODOLIST.md`.

## Essential Commands
- **Unit tests (92 tests, includes protocol guards)**: `python -m unittest discover -s tests`
- **Auto-generate CALM-27 tables + 8-gate audit**:
  - `python scripts/calm27_tables.py --format markdown`
  - `python scripts/calm27_tables.py --format latex --output outputs/calm27_tables.tex`
- **Colab 3-seed confirmation (6 × 100 upd, resumable)**: `bash scripts/run_calm27_3seed_confirm.sh`

## Mechanically Enforced Protocol Rules (`src/marl_decision/protocol.py`)
1. **YAML-only tuning**: Never edit `RewardConfig()` defaults in `src/marl_decision/envs/reward.py` (enforced by `tests/test_experiment_protocol_guards.py`); modify `configs/env/*.yaml` or `configs/algo/*.yaml` only.
2. **Strict seed & OOD separation (`--split {screening,confirm}`)**:
   - `--split screening`: train seeds `{1000,1001,1002}`, eval seeds `{1000,2000}`, OOD `utbm_trimmed_v2` forbidden.
   - `--split confirm`: train seeds `{0,1,2}`, eval requires `--episodes 100` and `--seed ∈ {0,2000}`.
   - Never tune hyperparameters or select weights using Confirmation (`seed=0`) or OOD (`utbm_trimmed_v2`) results.
3. **8 Stage-3 Hard Gates (`check_stage3_gates`)**: `CycC==0%`, `AVMotor<=1/100`, `Gridlock==0%`, `AVPass>=90%`, `TO<=32%`, `InJStop<=5.0s`, `CycTTC<3s<=7.0%`, `CycDRAC mean<8.0 & p95<8.0`.
4. **Stop-loss rule**: If 2 consecutive single-knob reward-tuning rounds fail to move `StopLine`/`shd` toward target, stop reward tuning and pivot to shield/action/curriculum mechanisms.

## CALM-27 Paper Writing Red Lines (Strict ≤ 6 Pages, Elsevier Procedia)
1. **`CycDRAC` definition**: Always state as **AV–cyclist conflict severity / required avoidance deceleration** (`min(20, v_close^2 / (2 d_clear))`), NEVER "cyclist's own braking deceleration".
2. **Honest OOD framing**: Frame `utbm_trimmed_v2` as **zero-shot safety preservation (`0.00%` AV collisions, severe-DRAC `32/100 → 6/100`) with conservative-efficiency trade-off** (`AVPass`, `TO`, `Gridlock` reported transparently); never claim it "crushes" Oracle-IDM.
3. **Table 2 ablations**: Use **from-scratch trained** ablations only (`w/o Belief`, `w/o Shield`, `Static Calib`). Frame test-time `--no-shield` (`73%` crash) strictly as a zero-privilege environment sanity check.
4. **Evaluation hygiene**: Keep `drain_handed_over_av_cyclist_total = 0` in Experimental Setup, not as a headline scientific contribution.
5. **No cross-seed mixing**: Never combine `seed=0` and `seed=2000` numbers in the same comparison claim; generate paper tables via `scripts/calm27_tables.py`.
