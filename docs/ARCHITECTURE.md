# Architecture & Design Specification

## 1. Research Context

This codebase implements the MARL decision-making module for **AV–Cyclist urban interaction** (aligned with PhD Thesis Pillar 3: *Virtual Reality Simulation and Interaction Optimization*):

- **Offline Training & Baseline Evaluation**: Python + PettingZoo `ParallelEnv` (`AVCyclistParallelEnv`) + SUMO (`libsumo` for fast headless training/eval, `traci` for GUI debugging and Unity VR), where multiple `av_car` agents interact with proxy cyclists (`bike` with configurable behavioral diversity) and background HDVs. Simulation runs at `sim_step_length = 0.1s` (10 Hz physics, OBB-TTC, and collision detection) with `action_repeat = 2` (5 Hz RL decision rate, `decision_dt = 0.2s`), refreshing vehicle snapshots on every 0.1s substep.
- **Online VR Evaluation (Future)**: Same trained decentralized AV policy deployed via `scripts/eval_vr_bridge.py` (`traci`, `mode: online_vr`) while a human participant rides `player_bike` (`vType="Playerbike"`, `vClass="bicycle"`) in Unity VR (`MoveToXY`).

## 2. Road Network Strategy & Cropping Contract

All UTBM sub-networks are cropped from `Track_1/map.net.xml` via `scripts/crop_utbm_map.py` (see `maps/utbm/README.md` for full asset details):

- **Primary Phase 1/2 Training Arena (`maps/utbm/utbm_2int.net.xml`)**: Cropped via `configs/map_crop_2int.yaml`:
  - **Scope (86 edges, 55 nodes, 10 TLS, ~400m × 400m)**: Covers the West 2 signalized UTBM intersections — **SW (`sw_technhom`)**: Boulevard Anatole France (D 83) × Avenue du Maréchal Juin (Techn'Hom 1), and **NW (`nw_thierry_mieg`)**: Rue Ernest Thierry-Mieg / Rue Ribot × Avenue du Maréchal Juin — connected by the 57.8m single-lane vertical connector (`711422949#2` / `-711422949#2`) and flanking cycleways, with clean ~125–230m approach/exit arms across all 6 external entrances (`zone_center_xy = (1052.27, 5068.55)`).
  - **Coordinate Lock**: Uses `--offset.disable-normalization true` so `netOffset` (`-336852.11, -5273565.19`), `(x, y)` geometry, and edge IDs remain **100% identical** to full `Track_1` and Unity VR `MoveToXY`.
  - **Cleaning & Signals**: Keeps `passenger`, `bicycle`, and `bus` edges (`--keep-edges.by-vclass`), strips `highway.service`, `highway.path`, and non-approach side spurs, retains the largest weakly connected component (`keep_components: 1`), and preserves real traffic lights by default (`discard_tls: false`, with `--discard-tls` available for unsignalized ablation). Paired with `utbm_2int.sumocfg`, `utbm_2int.rou.xml`, and `gui_settings.xml`.
- **Generalization, Full-Loop & Unity VR Map (`maps/utbm/utbm_trimmed.net.xml`)**: Cropped via `configs/map_crop_trimmed.yaml` (**222 edges, 126 nodes, 19 TLS**, preserving the 11 whitelisted `Rue Suzanne Noël` bus+bike edges while trimming non-approach side spurs). Used for **East 2-intersection zero-shot generalization**, continuous **4-intersection `full_loop` evaluation** (1.3 km UTBM + Maison des Élèves lap), and **Online Unity VR** deployment.
- **Reference Maps**: `maps/utbm/utbm.net.xml` (**297 edges, 19 TLS**, initial clean 4-intersection crop via `configs/map_crop.yaml`) is kept intact as a reference; `Track_1/` (original full Belfort SUMO network) is kept untouched.
- **Episode Organization**: `multi_zone` training on `active_zones: [sw_technhom, nw_thierry_mieg]` (`utbm_2int.net.xml`) for dense AV–cyclist interaction and fast convergence, plus East zero-shot generalization and `full_loop` / Unity VR evaluation on `utbm_trimmed.net.xml` (and other cropped Belfort intersections).

## 3. MDP / Dec-POMDP Formulation

### Agents & SUMO Control Overrides
- Controlled agents: `N_av` Autonomous Vehicles (`av_car`), homogeneous with **parameter sharing**.
- SUMO RL settings: `--collision.check-junctions true`, `--collision.action warn`, `--time-to-teleport -1`, `av_speed_mode: 6` (keeps physical accel/decel constraints, disables SUMO Krauss auto-braking & intersection auto-yield; IDM baseline uses `baseline_speed_mode: 31`), `av_lane_change_mode: 256` (TraCI lane changes only).
- Non-RL road users: Cyclists (identified uniformly via `vClass == "bicycle"`, covering offline `bike` / `bike_conservative` / `bike_aggressive` and online Unity `Playerbike` / `player_bike`) and background HDVs.

### Local Observation, Global CTDE State & 2D Swept OBB/SAT TTC
Inspired by Feng et al. (ESWA 2026), each AV receives a fixed-dimension, **100% ego-centric relative** observation vector independent of total traffic count and absolute map coordinates, enabling seamless curriculum transfer (`easy -> medium -> hard`) and zero-shot cross-intersection generalization:

- **Geometric Center Coordinates**: `collect_snapshot()` shifts SUMO's front-bumper `getPosition()` back along each vehicle's heading to its true **geometric center** `(x, y)` (`x = front_x - 0.5·L·sin θ`, `y = front_y - 0.5·L·cos θ`) so relative kinematics, OBB-TTC, and cyclist clearance distances are spatially symmetric.
- **Local `obs` per AV (50 dims, 100% ego-centric relative — zero global `(x, y)` or global heading)**:
  - **Ego features (8 dims with `include_tls_features: true`)**: 6 base ego-relative/scalar features `[speed/max_speed, accel/5.0, route_progress, norm_lane_index, dist_to_junction/R, is_in_junction]` + 2 upcoming TLS features `[tls_dist/R, tls_is_green_or_none]`.
  - **Top-$K_c$ nearest cyclists** ($K_c = 2$, 12 dims): `[observed, rel_long/R, rel_lat/R, rel_vlong/15, rel_vlat/15, min(ttc/5.0, 1.0)]` rotated into the ego heading frame, with `ttc` computed via **2D Swept OBB/SAT Continuous TTC**.
  - **Top-$K_v$ nearest conflict vehicles** ($K_v = 5$, 30 dims): `[observed, rel_long/R, rel_lat/R, rel_vlong/15, rel_vlat/15, is_av]` rotated into the ego heading frame.
- **Global `env.state()` for CTDE (108 dims, zone-center-relative)**:
  - Fixed-capacity masked slots (`max_global_avs = 12` × 6 dims + `max_global_cyclists = 6` × 6 dims = 108 dims), each encoded strictly relative to `zone_center_xy`: `[exists, (x - cx)/scale, (y - cy)/scale, vx/15, vy/15, speed/15]` (`scale = 200.0` m), invariant across `utbm_easy -> utbm_medium -> utbm_hard` and translation-invariant across intersection zones.
- **2D Swept OBB/SAT Continuous TTC (`compute_obb_ttc`)**:
  - Replaces the earlier isotropic circle TTC (`radius_sum = 3.0` m) across `ObservationBuilder`, `RewardCalculator`, and `MetricsTracker`.
  - Applies the Separating Axis Theorem (SAT) over the 4 unit box axes (`u1, n1, u2, n2`) using geometric centers `(x, y)`, true `(length, width)` bounding boxes, and clearance inflation (`margin = 0.30` m total = `0.15` m per box side) over a `5.0` s horizon.
  - Prevents false-positive `TTC = 0.0` alarms when an AV drives safely past a cyclist in an adjacent parallel bicycle lane (~2.4m lateral gap) or a vehicle in an adjacent car lane (~3.2m lateral gap), while computing exact finite contact time $t_{\text{hit}} \in [0, 5.0]$ s for same-lane rear-end, head-on, right-hook, and perpendicular intersection conflicts (and remaining strictly translation- and rotation-invariant).

### Action Space (Discrete High-Level + Action Masking & Red-Light Guard)
6 discrete actions per AV (compatible with IPPO, MAPPO, and QMIX), accompanied by `infos[agent]["action_mask"]` (`bool[6]`, never all-False) masking invalid lane changes into non-existent or dedicated `bicycle` lanes, plus `enforce_red_light_stop: true` so RL focuses on AV–cyclist negotiation rather than re-learning red-light compliance:
- `0`: `KEEP` (maintain current speed)
- `1`: `ACCEL` (moderate acceleration, `+1.5 m/s²`)
- `2`: `DECEL` (moderate deceleration, `-2.5 m/s²`)
- `3`: `YIELD_STOP` (strong deceleration / yield to cyclist, `-4.5 m/s²`)
- `4`: `LANE_LEFT` (request left lane change)
- `5`: `LANE_RIGHT` (request right lane change)

### Reward Function
$$r_{i,t} = s \cdot \left(w_c r_c + w_T r_T + w_e r_e + w_p r_p + w_g r_g + w_{\text{idle}} r_{\text{idle}} + w_{\text{cyc}} r_{\text{cyc}}\right)$$
- Balanced scaling (`reward_scale: 0.1`) combining collision penalties (`w_collision: -100`, `w_cyclist_collision: -200`), exponential OBB-TTC risk penalty (`w_ttc: -10`, `ttc_threshold: 3.0s`), efficiency (`w_efficiency: 1.0`), longitudinal route progress (`w_progress: 0.5`), safe goal completion bonus (`w_goal_bonus: 20.0`), mild non-yielding/non-red-light idle penalty (`w_idle_penalty: -0.2`), and cyclist comfort/clearance penalty (`w_cyclist_comfort: -3.0`, `safe_clearance_m: 2.5m`) to prevent the Freezing Robot Problem during RL exploration.

## 4. Progressive Traffic Difficulty Presets & Anti-Spillback Spawning

Adapted from Feng et al. (ESWA 2026) for AV–cyclist interaction on `utbm_2int.net.xml` (`configs/env/utbm_{easy,medium,hard}.yaml`):

| Preset | AVs | Cyclists | Background HDVs | Total | `depart_window_s` | `max_steps` (5 Hz) | `cyclist_behavior` |
|---|---|---|---|---|---|---|---|
| `utbm_easy` | 4 | 2 | 6 | 12 | 12.0 s | 400 (80 s) | `normal` |
| `utbm_medium` | 7 | 4 | 13 | 24 | 24.0 s | 450 (90 s) | `mixed` |
| `utbm_hard` | 11 | 6 | 19 | 36 | 36.0 s | 500 (100 s) | `mixed` |

- **Staggered Anti-Spillback Spawning (`RouteGenerator`)**: Because the vertical inter-intersection connector `711422949#2` / `-711422949#2` between SW Techn'Hom and NW Thierry-Mieg is only **57.8m single-lane** (~7 cars max), `src/marl_decision/envs/route_generator.py` spreads vehicle departures across `depart_window_s` (12 / 24 / 36s) with minimum per-lane (`2.5s`) and per-connector (`5.0s`) headways, caps cross-connector route share, avoids simultaneous opposing micro-median deadlocks, and balances route loads across external arms so `utbm_hard` (36 vehicles) never gridlocks. `max_steps` (400 / 450 / 500) absorbs `depart_window_s` plus the 42s TLS red phase while episodes terminate early once all AVs finish.

## 5. Evaluation Metrics & Unbiased Cyclist Draining

- **Collision Rate (%)** (overall & AV–cyclist specific)
- **Minimum TTC (s)** and **TTC < 3s Risk Rate (%)** (computed via 2D Swept OBB/SAT TTC over active AV 0.1s physics substeps)
- **Mean Passing Rate (%)** (AVs & cyclists safely completing routes within horizon)
- **Mean Episode Speed (m/s)** (AVs & cyclists)
- **Max Connector Queue** (peak vehicles on `711422949#2` / `-711422949#2` to verify zero spillback)
- **Evaluation-Mode Cyclist Draining (`drain_remaining_cyclists` / `--drain-cyclists`)**: During RL training, `AVCyclistParallelEnv.step()` terminates immediately once all AVs exit to stay PettingZoo-compliant and maximize training throughput. Because slower cyclists may still be mid-route when the last AV finishes, evaluation runs (`scripts/run_baseline.py --drain-cyclists`, enabled by default) call `env.drain_remaining_cyclists()` after the AV loop ends to step SUMO until remaining cyclists finish (or reach the extra step budget). Since no AVs remain active during draining, `av_active_substeps` and `ttc_risk_rate` are never diluted, yielding unbiased `Cyclist Passing Rate (%)` and `Cyclist Mean Speed (m/s)`.
