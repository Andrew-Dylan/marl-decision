# Architecture & Design Specification

## 1. Research Context

This codebase implements the MARL decision-making module for **AV–Cyclist urban interaction** (aligned with PhD Thesis Pillar 3: *Virtual Reality Simulation and Interaction Optimization*):

- **Offline Training & Baseline Evaluation**: Python + PettingZoo `ParallelEnv` (`AVCyclistParallelEnv`) + SUMO (`libsumo` for fast headless training/eval with process-wide singleton guard, `traci` for GUI debugging, concurrent envs, and Unity VR), where multiple `av_car` agents interact with proxy cyclists (`bike` with configurable behavioral diversity) and background HDVs. Simulation runs at `sim_step_length = 0.1s` (10 Hz physics, OBB-TTC, and collision detection) with `action_repeat = 2` (5 Hz RL decision rate, `decision_dt = 0.2s`), refreshing vehicle snapshots on every 0.1s substep and deleting temporary episode `.rou.xml` files on every `reset()`.
- **Online VR Evaluation (Future)**: Same trained decentralized AV policy deployed via `scripts/eval_vr_bridge.py` (`traci`, `mode: online_vr`) while a human participant rides `player_bike` (`vType="Playerbike"`, `vClass="bicycle"`) in Unity VR (`MoveToXY`).

## 2. Road Network Strategy & Cropping Contract

All UTBM sub-networks are cropped from `Track_1/map.net.xml` via `scripts/crop_utbm_map.py` (see `maps/utbm/README.md` for full asset details):

- **Primary Phase 1/2 Training Arena (`maps/utbm/utbm_2int.net.xml`)**: Cropped via `configs/map_crop_2int.yaml`:
  - **Scope (86 edges, 55 nodes, 10 TLS, ~400m × 400m)**: Covers the West 2 signalized UTBM intersections — **SW (`sw_technhom`)**: Boulevard Anatole France (D 83) × Avenue du Maréchal Juin (Techn'Hom 1), and **NW (`nw_thierry_mieg`)**: Rue Ernest Thierry-Mieg / Rue Ribot × Avenue du Maréchal Juin — connected by the 57.8m single-lane vertical connector (`711422949#2` / `-711422949#2`) and flanking cycleways, with clean ~125–230m approach/exit arms across all 6 external entrances (`zone_center_xy = (1052.27, 5068.55)`).
  - **Coordinate Lock**: Uses `--offset.disable-normalization true` so `netOffset` (`-336852.11, -5273565.19`), `(x, y)` geometry, and edge IDs remain **100% identical** to full `Track_1` and Unity VR `MoveToXY`.
  - **Cleaning, Signals & Junction Geometry Fix**: Keeps `passenger`, `bicycle`, and `bus` edges (`--keep-edges.by-vclass`), strips `highway.service`, `highway.path`, and non-approach side spurs, retains the largest weakly connected component (`keep_components: 1`), and preserves real traffic lights by default (`discard_tls: false`, with `--discard-tls` available for unsignalized ablation). Applies `configs/utbm_2int_con_fix.con.xml` (`contPos="0"` on 8 tight OSM left-turn connections across junctions `401529235`, `401529236`, `322634672`, `9873830132`, `9873830134`) to disable overlapping SUMO internal waiting pockets so yielding left-turners wait behind the stop line instead of protruding into opposing straight lanes (verified **0/300 collisions + 0/300 gridlock** under safe IDM across three 100-seed audits when paired with the surgical unsignalized `<1.0 m` bike-stub turn filter, see §4 note). Paired with `utbm_2int.sumocfg`, `utbm_2int.rou.xml`, and `gui_settings.xml`.
- **Generalization, Full-Loop & Unity VR Map (`maps/utbm/utbm_trimmed.net.xml`)**: Cropped via `configs/map_crop_trimmed.yaml` (**222 edges, 126 nodes, 19 TLS**, preserving the 11 whitelisted `Rue Suzanne Noël` bus+bike edges while trimming non-approach side spurs). Used for **East 2-intersection zero-shot generalization**, continuous **4-intersection `full_loop` evaluation** (1.3 km UTBM + Maison des Élèves lap), and **Online Unity VR** deployment.
- **Reference Maps**: `maps/utbm/utbm.net.xml` (**297 edges, 19 TLS**, initial clean 4-intersection crop via `configs/map_crop.yaml`) is kept intact as a reference; `Track_1/` (original full Belfort SUMO network) is kept untouched.
- **Episode Organization**: `multi_zone` training on `active_zones: [sw_technhom, nw_thierry_mieg]` (`utbm_2int.net.xml`) for dense AV–cyclist interaction and fast convergence, plus East zero-shot generalization and `full_loop` / Unity VR evaluation on `utbm_trimmed.net.xml` (and other cropped Belfort intersections).

## 3. MDP / Dec-POMDP Formulation (Frozen Phase 2 Contract)

### Agents & SUMO Control Overrides
- Controlled agents: `N_av` Autonomous Vehicles (`av_car`, `carFollowModel="IDM"`, `accel="2.5"`), homogeneous with **parameter sharing**. Background HDVs (`car`) also use `carFollowModel="IDM"`.
- SUMO RL settings: `--collision.check-junctions true`, `--collision.mingap-factor 0.0` (physical-contact collisions only, eliminating `minGap`-buffer false positives), `--collision.action warn` (with immediate env-side removal of BOTH `collider` and `victim` across AVs, HDVs, and cyclists to prevent frozen-vehicle cascades), `--time-to-teleport -1`, `av_speed_mode: 6` (keeps physical accel/decel constraints, disables SUMO auto-braking & intersection auto-yield; IDM baseline uses `baseline_speed_mode: 31`), `av_lane_change_mode: 256` (TraCI lane changes only).
- Non-RL road users: Cyclists (identified uniformly via `vClass == "bicycle"`, covering offline `bike` / `bike_conservative` / `bike_aggressive` and online Unity `Playerbike` / `player_bike`) and background HDVs.
- Backend concurrency guard: `SumoBackend` enforces a process-wide `_LIBSUMO_OWNER` guard raising `RuntimeError` if a second `SumoBackend` attempts `start()` with `backend="libsumo"` while another session is active (use `backend="traci"` for concurrent train/eval processes).

### Local Observation, Global CTDE State & 2D Swept OBB/SAT TTC
Inspired by Feng et al. (ESWA 2026), each AV receives a fixed-dimension, **100% ego-centric relative** observation vector independent of total traffic count, route length, and absolute map coordinates, enabling seamless curriculum transfer (`easy -> medium -> hard`) and zero-shot cross-intersection generalization:

- **Geometric Center Coordinates & Kinematics Hygiene**: `collect_snapshot()` shifts SUMO's front-bumper `getPosition()` back along each vehicle's heading to its true **geometric center** `(x, y)` (`x = front_x - 0.5·L·sin θ`, `y = front_y - 0.5·L·cos θ`), clamps measured `accel` to `[-6.0, 4.0] m/s²` (protecting against Unity `MoveToXY` teleport spikes), and queries `getNextLinks()`, `getLeader()`, `getAllowedSpeed()`, and all sorted TLS states.
- **Local `obs` per AV (`obs_dim = 53`, 100% ego-centric relative — zero global `(x, y)` or global heading)**:
  - **Base ego features (6 dims)**: `[speed/max_speed, clip(accel/5.0, -1, 1), clip(remaining_distance/max_remaining_dist_m, 0, 1), norm_lane_index, min(dist_to_junction/R, 1.0), is_in_junction]` where `max_remaining_dist_m = 200.0` m replaces length-dependent `route_progress` for zero-shot route-length invariance.
  - **Next-turn intent (3 dims, `include_turn_intent: true`)**: `[turn_left, turn_straight, turn_right]` one-hot from SUMO `getNextLinks()`.
  - **Upcoming TLS features (2 dims, `include_tls_features: true`)**: `[min(tls_dist/R, 1.0), tls_is_green_or_none]`.
  - **Top-$K_c$ nearest cyclists** ($K_c = 2$, 12 dims): `[observed, rel_long/R, rel_lat/R, rel_vlong/15, rel_vlat/15, min(ttc/5.0, 1.0)]` rotated into the ego heading frame, with `ttc` computed via **2D Swept OBB/SAT Continuous TTC**.
  - **Top-$K_v$ nearest conflict vehicles** ($K_v = 5$, 30 dims): `[observed, rel_long/R, rel_lat/R, rel_vlong/15, rel_vlat/15, is_av]` rotated into the ego heading frame.
- **Global `env.state()` for CTDE (`state_dim = 228`, zone-center-relative)**:
  - Fixed-capacity masked slots verified at `AVCyclistParallelEnv.__init__` (raising `ValueError` if scenario counts exceed slot capacity):
    - `max_global_avs = 12` × 6 dims = 72 dims: `[exists, (x - cx)/scale, (y - cy)/scale, vx/15, vy/15, speed/15]`
    - `max_global_cyclists = 6` × 6 dims = 36 dims: `[exists, (x - cx)/scale, (y - cy)/scale, vx/15, vy/15, speed/15]`
    - `max_global_hdvs = 20` × 5 dims = 100 dims (sorted by distance to `zone_center_xy`): `[exists, (x - cx)/scale, (y - cy)/scale, vx/15, vy/15]`
    - `max_global_tls = 10` × 2 dims = 20 dims (sorted by TLS ID): `[green_ratio, norm_remaining_phase]`
  - All spatial slots are normalized by `scale = 200.0` m relative to `zone_center_xy`, invariant across `utbm_easy -> utbm_medium -> utbm_hard` and translation-invariant across intersection zones.
- **2D Swept OBB/SAT Continuous TTC (`compute_obb_ttc`) & Forward/Crossing Conflict Filter**:
  - Applies the Separating Axis Theorem (SAT) over the 4 unit box axes (`u1, n1, u2, n2`) using geometric centers `(x, y)`, true `(length, width)` bounding boxes, and clearance inflation (`margin = 0.30` m total = `0.15` m per box side) over a `5.0` s horizon.
  - Prevents false-positive `TTC = 0.0` alarms for adjacent parallel bicycle (~2.4m) or car (~3.2m) lanes while computing exact finite contact time $t_{\text{hit}} \in [0, 5.0]$ s for same-lane rear-end, head-on, right-hook, and perpendicular conflicts.
  - In `RewardCalculator` and `MetricsTracker`, `is_forward_or_crossing_conflict(ego, other)` excludes nearly stationary queues (`speed < 0.25 m/s` for both vehicles) and rear parallel followers (`rel_long < -0.5·L` and `cos_hdg > 0.7`) so AV risk signals reflect genuine forward, oncoming, and crossing conflicts.

### Action Space (Zero-Drift Symmetric 7-Action Discrete Space + Masking & Dilemma-Zone Guard)
7 discrete actions per AV (compatible with IPPO, MAPPO, and QMIX), with exact zero-drift longitudinal acceleration symmetry (`+2.0 + 2.5 - 1.0 - 3.5 = 0.0 m/s²`) so uniform exploration neither stalls nor runs away:
- `0`: `KEEP` (maintain current speed, capped by SUMO `allowed_speed` including internal junction turning speed limits)
- `1`: `ACCEL` (moderate acceleration, `+2.0 m/s²`)
- `2`: `STRONG_ACCEL` (strong acceleration / decisive intersection clearing, `+2.5 m/s²`)
- `3`: `DECEL` (gentle deceleration, `-1.0 m/s²`)
- `4`: `YIELD_STOP` (strong deceleration / yield to cyclist, `-3.5 m/s²`)
- `5`: `LANE_LEFT` (request left lane change)
- `6`: `LANE_RIGHT` (request right lane change)

Accompanied by `infos[agent]["action_mask"]` (`bool[7]`, never all-False):
- Masks invalid lane changes into non-existent lanes, dedicated `bicycle` lanes, inside junctions, or adjacent lanes without route continuation (`conn.vehicle.getBestLanes()` `allowsContinuation` check in live RL mode).
- `enforce_red_light_stop: true` masks `keep`, `accel`, and `strong_accel` when approaching red signals within stopping distance, while handling the **yellow-light dilemma zone**: if `tls_state in ("y", "Y")` and `tls_dist < d_min_stop` (`v² / (2·|yield_decel|) + 1.5` m), the AV is allowed to clear the intersection safely instead of creeping into cross-traffic.
- `_edge_speed_limit()` caps RL speed commands by `min(max_speed, veh.allowed_speed)` so real SUMO junction turning speed limits (~5.5 m/s) are respected inside internal `:` junction edges.

### Reward Function & Causal Attribution
$$r_{i,t} = s \cdot \left(w_c r_c + w_T r_T + w_e r_e + w_p r_p + w_g r_g + w_{\text{idle}} r_{\text{idle}} + w_{\text{cyc}} r_{\text{cyc}}\right)$$
- Balanced scaling (`reward_scale: 0.1`) combining collision penalties (`w_collision: -100`, `w_cyclist_collision: -200`), forward/crossing exponential OBB-TTC risk penalty (`w_ttc: -10`, `ttc_threshold: 3.0s`), efficiency (`w_efficiency: 1.0`), longitudinal route progress (`w_progress: 0.5`), safe goal completion bonus (`w_goal_bonus: 20.0`), attributed idle penalty (`w_idle_penalty: -0.2`), and attributed cyclist comfort/clearance penalty (`w_cyclist_comfort: -3.0`, `safe_clearance_m: 2.5m`).
- **Causal Attribution Guards**:
  - Idle penalty is exempted **only** when stopped for a red light (`tls_dist <= 15m`), queued behind a leader (`leader_gap <= 8m`), or yielding to a cyclist inside ego's forward/conflict cone (`rel_long > -1.0m, |rel_lat| <= 4.5m, dist <= 15m`) or active OBB-TTC conflict (`< 3.0s`) — unrelated cyclists behind the AV do not mask idling.
  - Cyclist hard-braking comfort penalty (`accel < -2.0 m/s²`) triggers **only** when the cyclist is not braking for its own red light (`tls_is_green_or_none or tls_dist > 15m`) AND ego AV lies in the cyclist's forward/conflict cone (`rel_long > -1.0m, |rel_lat| <= 6.0m, dist <= 15m`) or active OBB-TTC conflict (`< 3.0s`), while close OBB surface clearance (`< 2.5m`) remains penalized symmetrically.

## 4. Progressive Traffic Difficulty Presets & Anti-Spillback Spawning

Adapted from Feng et al. (ESWA 2026) for AV–cyclist interaction on `utbm_2int.net.xml` (`configs/env/utbm_{easy,medium,hard}.yaml`). Total road-user volume scales strictly as **1:2:3 (12 / 24 / 36)** with an approximately constant mixed-fleet composition (AV share 29–33%, cyclists 17%, background HDVs 50–54%), a **unified 28 s departure window**, and a **unified 600-step (120 s) evaluation horizon**:

| Preset | AVs | Cyclists | Background HDVs | Total | `depart_window_s` | Arrival Rate | `max_steps` (5 Hz) | `cyclist_behavior` |
|---|---|---|---|---|---|---|---|---|
| `utbm_easy` | 4 | 2 | 6 | 12 | 28.0 s | 0.43 veh/s (12/28) | 600 (120 s) | `normal` |
| `utbm_medium` | 7 | 4 | 13 | 24 | 28.0 s | 0.86 veh/s (24/28) | 600 (120 s) | `mixed` |
| `utbm_hard` | 11 | 6 | 19 | 36 | 28.0 s | 1.29 veh/s (36/28) | 600 (120 s) | `mixed` |

> **Note**: the fleet split is *approximately* constant rather than exactly 4/2/6 → 8/4/12 → 12/6/18. Root-cause analysis traced the earlier rare residual locks (e.g. Easy seed 82 / Medium seed 90) to bicycles making car↔bike transitions across unsignalized `0.20 m` stubs (`-572710286#3`, `-30694533#0`) next to junction `322634672`. `RouteGenerator` keeps `_detect_micro_median_pairs()` passenger-only (`29278782`) so full two-way arterial traffic across SW and NW intersections is preserved (avoiding the route-pool collapse caused by blanket 5-pair one-way blocking), while `_detect_unsignalized_micro_mixed_stubs()` / `_uses_unsignalized_micro_bike_stub_turn()` surgically excludes only those unsignalized `<1.0 m` bike-stub turns (retaining 56/80 bike routes and 30/30 passenger routes), achieving **0/300 collisions + 0/300 gridlock**.

- **Staggered Anti-Spillback Spawning (`RouteGenerator`)**: Because the vertical inter-intersection connector `711422949#2` / `-711422949#2` between SW Techn'Hom and NW Thierry-Mieg is only **57.8m single-lane** (~7 cars max), `src/marl_decision/envs/route_generator.py` spreads departures across the unified `depart_window_s=28s` with minimum per-lane (`2.5s`) and per-connector (`5.0s`) headways, caps cross-connector route share, avoids simultaneous opposing micro-median deadlocks and unsignalized `<1.0 m` bike-stub ring locks, and balances route loads across external arms (`MaxConnQ <= 4` across the 100-seed audits). `max_steps=600` absorbs `depart_window_s` plus the 42s TLS red phase while episodes terminate early once all AVs finish.

- **MDP v2 cyclist sidepath semantics**: the default `cyclist_route_policy=sidepath_aware` replaces the legacy 50:50 dedicated/mixed draw. It forbids long-carriageway riding on primary/secondary/tertiary roads and on roads with a parallel bike-only sidepath, while allowing short (<5 m) junction crossings and genuinely shared residential streets without a sidepath. v1 `utbm_*.yaml` keeps `balanced_legacy` for exact Phase 1 reproduction; v2 `utbm_*_v2.yaml` uses the new policy. See `docs/research/17_cyclist_route_sidepath_policy.md`.

## 5. Evaluation Metrics, Cyclist Draining & Gridlock Guard

- **AV Spawned (`AVSpwn`)**: Spawned AV count and spawn rate (`av_spawned / num_avs`) confirming zero entrance-queue starvation.
- **Collision Rate (%)** (overall & AV–cyclist specific, with per-vehicle incident deduplication so one crash is never double-counted).
- **Overall Minimum TTC (s)** and **TTC < 3s Risk Rate (%)** (forward/crossing 2D Swept OBB/SAT TTC over `av_active_substeps`).
- **AV–Cyclist Minimum TTC (`CycMinTTC`, s)** and **AV–Cyclist TTC < 3s Risk Rate (`CycTTC<3s`, %)** (dedicated AV–cyclist forward/crossing OBB-TTC over `av_cyclist_coactive_substeps` where both an AV and a cyclist are active, isolating AV–cyclist interaction risk from car-car queuing).
- **Mean Passing Rate (%)** (AVs & cyclists safely completing routes within horizon); primary evaluation tables always report **raw all-episode means**, while `AVPass (valid)` / `CycPass (valid)` are strictly diagnostic metrics and must never be used to exclude RL failure episodes (e.g., Freezing Robot stalls).
- **AV Mean Stop Time (s)**, **AV Timeout Rate (%)**, **Cyclist Drain Censored (%)**, and **Gridlock Rate (%)** (a gridlock is flagged when remaining vehicles stay below `0.1 m/s` for `>= 60 s`; normal TLS red stops are <= 42 s).
- **Mean Episode Speed (m/s)** (AVs & cyclists) and **Mean Inference Time (ms)** (policy forward pass only, for RL policy comparison).
- **Max Connector Queue** (peak vehicles on `711422949#2` / `-711422949#2` to verify spillback bounds).
- **Evaluation-Mode Cyclist Draining (`drain_remaining_cyclists` / `--drain-cyclists`)**: During RL training, `AVCyclistParallelEnv.step()` terminates immediately once all AVs exit to stay PettingZoo-compliant and maximize training throughput. In evaluation (`scripts/run_baseline.py --drain-cyclists`, enabled by default), `env.drain_remaining_cyclists()` advances SUMO up to a **3000-substep (300 s) safety cap**, exiting as soon as no active/pending cyclists remain. If all remaining vehicles have been stationary for `>=60 s` (gridlock), the drain exits early and sets `gridlock=True` / `cyclist_drain_censored=True` instead of burning the full budget. Drain-phase collisions are forwarded to `MetricsTracker`; AV TTC/speed/queue accumulators are not mutated by drain substeps.
