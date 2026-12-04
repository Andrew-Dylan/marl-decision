# Architecture & Design Contracts

> Exact tensor indices, field defaults, and YAML presets live in `src/marl_decision/` and `configs/`. This document records only the non-obvious **physical, SUMO, and map-split contracts** that must not be broken.

## 1. Execution Timing & Backend Contract
- **Physics vs. Decision Rate**: `sim_step_length = 0.1 s` (10 Hz SUMO physics, OBB-TTC, and collision detection) with `action_repeat = 2` (5 Hz RL policy rate, `decision_dt = 0.2 s`). Snapshots refresh every 0.1 s substep; temporary episode `.rou.xml` files are cleaned up on every `reset()`.
- **Backend Singleton Guard**: `SumoBackend` enforces a process-wide `_LIBSUMO_OWNER` guard raising `RuntimeError` if two `libsumo` sessions overlap (use `backend="traci"` for GUI or concurrent envs).

## 2. Road Network Split & Coordinate Lock
All UTBM networks are cropped from `Track_1/map.net.xml` via `scripts/crop_utbm_map.py` with `--offset.disable-normalization true` so `netOffset` (`-336852.11, -5273565.19`), world `(x, y)`, and edge IDs remain **100% identical** across training, OOD, and Unity VR `MoveToXY`:

- **Training Arena (`maps/utbm/utbm_2int.net.xml`, 86 edges, 55 nodes, 10 TLS)**: Covers the West 2 UTBM intersections (**SW `sw_technhom`** 4-lane signalized boulevard × **NW `nw_thierry_mieg`**) joined by a **57.8 m single-lane vertical connector** (`711422949#2` / `-711422949#2`), with `configs/utbm_2int_con_fix.con.xml` (`contPos="0"` on 8 tight left-turn connections across junctions `401529235`, `401529236`, `322634672`, `9873830132`, `9873830134`) so yielding left-turners wait behind the stop line rather than protruding into opposing lanes.
- **Zero-Shot OOD & Unity VR (`maps/utbm/utbm_trimmed.net.xml`, 222 edges, 126 nodes, 19 TLS)**: 4-intersection 1.3 km UTBM loop preserving 11 whitelisted `Rue Suzanne Noël` bus+bike edges. Strictly off-limits during training and `--split screening`.
- **Anti-Spillback & Sidepath Semantics (`route_generator.py`)**: Because the 57.8 m connector holds ~7 cars max, departures stagger across `depart_window_s = 28 s` (`min_lane_headway_s = 2.5 s`, `min_connector_headway_s = 5.0 s`, `max_steps = 600`), surgically excluding unsignalized `<1.0 m` bike-stub turns (`-572710286#3`, `-30694533#0`) while keeping two-way passenger traffic intact. MDP v2 uses `cyclist_route_policy = sidepath_aware` (forbids long carriageway riding when a parallel bike-only sidepath exists).

## 3. SUMO Control Overrides & Bitmask Rationales
- **AV RL Control**: `av_speed_mode = 6` (preserves physical accel/decel bounds while disabling SUMO auto-braking and junction auto-yield so RL + Shield own safety decisions); `av_lane_change_mode = 256` (TraCI lane changes only). Safe IDM baselines use `baseline_speed_mode = 31`.
- **Collision Semantics**: `--collision.check-junctions true`, `--collision.mingap-factor 0.0` (physical contact only, no `minGap` false positives), `--collision.action warn` (env immediately removes BOTH `collider` and `victim` to prevent frozen-car cascades), `--time-to-teleport -1`.
- **Uniform Cyclist Identification**: All cyclists (offline proxy `bike*` and online Unity `Playerbike`) are identified solely via `vClass == "bicycle"`.

## 4. Observation, 2D OBB/SAT TTC & Zero-Privilege Occlusion
- **Geometric Center Hygiene**: `collect_snapshot()` shifts SUMO's front-bumper `getPosition()` back by `0.5 * L` along heading to true geometric center `(x, y)` and clamps measured `accel` to `[-6.0, 4.0] m/s²` (prevents Unity `MoveToXY` spikes).
- **Zero-Privilege Ego-Centric Observation (`92d` local / `228d` CTDE-only global)**: Local observations contain zero global `(x, y)` or heading; cyclists with 5-ray 2D OBB line-of-sight visibility ratio `< 0.30` are zero-masked from local obs (`visibility.py`). CTDE global state (`228d`) and 18-sector polar belief targets (`belief.py`) are strictly unused at execution.
- **2D Swept OBB/SAT TTC**: Evaluates SAT over `(u1, n1, u2, n2)` with `0.30 m` total clearance margin over a `5.0 s` horizon, preventing false `TTC = 0` alarms on adjacent parallel cycleways (~2.4 m). `is_forward_or_crossing_conflict()` excludes stationary queues (`v < 0.25 m/s`) and rear parallel followers.

## 5. Action Space, Shielding & Causal Attribution Guards
- **Zero-Drift 7-Action Symmetry**: Longitudinal accelerations (`+2.0, +2.5, -1.0, -3.5 m/s²`) sum to `0.0` so uniform exploration neither stalls nor runs away; `_edge_speed_limit()` respects internal `:` junction turning speed limits (~5.5 m/s).
- **Action Masking & Yellow Dilemma-Zone Guard**: `env_mask` blocks invalid lane changes (`getBestLanes().allowsContinuation`), forbids red-light entry, and allows safe clearing on yellow when `tls_dist < v²/(2|yield_decel|) + 1.5 m`. Motorized right-of-way (`static_row.py`) is strictly disentangled from cyclist shielding (`shield.py`), and distinguishes motorized conflict junctions from pure bicycle-crossing micro-junctions (`9873830132`, `9873830134`, `401529235`, `401529236`).
- **Reward Attribution**: Idle penalty is exempted only for red-light stops, leader queues, or forward/conflict-cone cyclists (never rear cyclists); cyclist comfort penalty triggers only when the cyclist is not braking for its own red light and ego is in the cyclist's conflict cone.

## 6. Evaluation Hygiene: Cyclist Draining & Gridlock Guard
- **Cyclist Draining (`--drain-cyclists`, default True in eval)**: After all AVs exit, SUMO advances up to 3,000 substeps (300 s) until cyclists finish. Any handed-over AV collisions during drain are audited separately via `drain_handed_over_av_cyclist_total` and `drain_handed_over_av_motor_total` (verified `0/0` across all `616bf11` runs); AV TTC/speed accumulators are frozen during drain.
- **Gridlock Guard**: Flagged if remaining vehicles stay `< 0.1 m/s` for `>= 60 s` (exceeding max 42 s TLS red phase). Primary paper tables always report raw all-episode means (never dropping failed episodes via `valid`-only filtering).
