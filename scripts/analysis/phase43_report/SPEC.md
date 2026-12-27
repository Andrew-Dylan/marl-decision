# Phase 4.3 Cross-Round Statistical & Paper Table Contract (`phase43_report`)

This package reads sealed Phase 4.3 evaluation artifacts (`*.official.json` and `*.mechanism.json`) without running SUMO, training, or mutating any file in `scripts/analysis/phase43/`, `src/`, `configs/`, or `docs/`. All rules follow [PHASE4_3_PROTOCOL.md](../../../docs/PHASE4_3_PROTOCOL.md) §§2–4.

---

## 1. Metric Catalog, Sources, Units & Numerator/Denominator Definitions

For each round, every primary metric is represented either as:
- `ratio`: per-scenario `(num_i, den_i)` arrays aggregated within-seed via exact ratio of sums $\text{scale} \cdot \frac{\sum_i \text{num}_i}{\sum_i \text{den}_i}$ (recomputed inside every paired Bootstrap resample);
- `count_sum`: per-scenario count array `num_i` summed across scenarios $\sum_i \text{num}_i$ (with denominator `n_episodes` stored for rate reporting);
- `round_only`: round-level pooled quantile (`abs_jerk_p95`/`p99`) or order-statistic extremum (`min_pet_s`, `max_actual_over_*_mps`) where scenario Bootstrap CIs are omitted (`no_ci_reason` disclosed explicitly).

Each `MetricSpec` also defines:
- `contrast_unit`: `"pp"` when `unit == "%"` else `unit` (so `%` rates report arm levels in `%` and cross-arm contrasts in percentage points `pp`, while `m1_cf_delta_*_pp` is already in `pp` for both arm levels and contrasts);
- `show_exposure`: `True` on Group A event rates & counts (`main_*collision*`, `av_timeout_rate_pct`, `main_gridlock_rate_pct`, `drain_only_collisions_total`, `drain_gridlock_rate_pct`, `drain_handed_over_*`), M1 missed/delta rates, PET rates, Group D actuator/signal compliance rates & event counts (`tls_red_*`, `m2_hard_infeasible_*`), `m3_admissible_empty_rate_pct`, and `shield_executed_emergency_rate_pct`. When `show_exposure=True` (or when an arm cell with `unit in ("%", "count")` has `point == 0.0`) and pooled `(total_num_across_seeds, total_den_across_seeds)` are integer-valued with `den > 0`, arm cells display pooled `(num/den)` alongside both zero and non-zero point estimates (distinct from the equal-weight cross-seed mean and Bootstrap CI).

Note that equal-weight per-episode means (`av_passing_rate`, `av_mean_stop_time`, `av_cyclist_max_drac`, collision episode rates) are special cases of `ratio` with `den_i = 1.0`.

### Group A — Common Outcomes & Drain Diagnostics (`episode_records[i]`)

| Key | Source Path (`official.episode_records[i]`) | Statistical Unit | Kind | Numerator | Denominator | Scale / Unit |
|---|---|---|---|---|---|---|
| `main_cyclist_collision_ep_rate_pct` | `main_cyclist_collisions > 0` | Episode (`main`) | `ratio` | `1[main_cyclist_collisions > 0]` | `1` | `%` (`100`) |
| `main_total_collision_ep_rate_pct` | `main_total_collisions > 0` | Episode (`main`) | `ratio` | `1[main_total_collisions > 0]` | `1` | `%` (`100`) |
| `main_total_collisions_total` | `main_total_collisions` | Collision event (`main`) | `count_sum` | `main_total_collisions` | `1` | count |
| `main_cyclist_collisions_total` | `main_cyclist_collisions` | AV–cyclist collision (`main`) | `count_sum` | `main_cyclist_collisions` | `1` | count |
| `main_non_cyclist_collisions_total` | `main_total_collisions - main_cyclist_collisions` | Non-cyclist collision (`main`) | `count_sum` | `main_total_collisions - main_cyclist_collisions` | `1` | count |
| `av_passing_rate_pct` | `av_passing_rate` | Episode (15 spawned AVs) | `ratio` | `av_passing_rate` | `1` | `%` (`100`) |
| `main_cyclist_passing_rate_pct` | `main_cyclist_passing_rate` | Episode (`main`) | `ratio` | `main_cyclist_passing_rate` | `1` | `%` (`100`) |
| `cyclist_passing_rate_pct` | `cyclist_passing_rate` | Episode (`main + drain`) | `ratio` | `cyclist_passing_rate` | `1` | `%` (`100`) |
| `av_mean_stop_time_s` | `av_mean_stop_time` | Episode (mean over AVs) | `ratio` | `av_mean_stop_time` | `1` | `s` (`1`) |
| `av_in_junction_stop_time_s` | `av_in_junction_stop_time` | Episode (mean over AVs) | `ratio` | `av_in_junction_stop_time` | `1` | `s` (`1`) |
| `av_timeout_rate_pct` | `av_timeout` | Episode | `ratio` | `1[av_timeout]` | `1` | `%` (`100`) |
| `main_gridlock_rate_pct` | `main_gridlock` | Episode (`main`) | `ratio` | `1[main_gridlock]` | `1` | `%` (`100`) |
| `drain_only_collisions_total` | `drain_only_collisions` | Collision event (`drain`) | `count_sum` | `drain_only_collisions` | `1` | count |
| `drain_gridlock_rate_pct` | `drain_gridlock` | Episode (`drain`) | `ratio` | `1[drain_gridlock]` | `1` | `%` (`100`) |
| `drain_handed_over_av_cyclist_total` | `drain_handed_over_av_cyclist` | Handed-over collision (`drain`) | `count_sum` | `drain_handed_over_av_cyclist` | `1` | count |
| `drain_handed_over_av_motor_total` | `drain_handed_over_av_motor` | Handed-over collision (`drain`) | `count_sum` | `drain_handed_over_av_motor` | `1` | count |

### Group B — M1 Priority Cyclist Coverage & Sorting (`mechanism.per_episode[i]`)

| Key | Source Path (`mechanism.per_episode[i]`) | Statistical Unit | Kind | Numerator | Denominator | Scale / Unit |
|---|---|---|---|---|---|---|
| `m1_missed_app_{all,crossing,merging}_pct` | `exposure_35m_gG.actual.approaching.{kind}` | Priority exposure instance (35 m, `g/G`) | `ratio` | `missed_instances` | `instances` | `%` (`100`) |
| `m1_missed_app_in_{all,crossing,merging}_pct` | `exposure_35m_gG.actual.approaching_or_inside.{kind}` | Priority exposure instance (35 m, `g/G`) | `ratio` | `missed_instances` | `instances` | `%` (`100`) |
| `m1_cf_nearest_missed_app_{all,crossing,merging}_pct` | `exposure_35m_gG.counterfactual_nearest.approaching.{kind}` | Same-snapshot priority instance | `ratio` | `missed_instances` | `instances` | `%` (`100`) |
| `m1_cf_nearest_missed_app_in_{all,crossing,merging}_pct` | `exposure_35m_gG.counterfactual_nearest.approaching_or_inside.{kind}` | Same-snapshot priority instance | `ratio` | `missed_instances` | `instances` | `%` (`100`) |
| `m1_cf_rel_missed_app_{all,crossing,merging}_pct` | `exposure_35m_gG.counterfactual_relevance.approaching.{kind}` | Same-snapshot priority instance | `ratio` | `missed_instances` | `instances` | `%` (`100`) |
| `m1_cf_rel_missed_app_in_{all,crossing,merging}_pct` | `exposure_35m_gG.counterfactual_relevance.approaching_or_inside.{kind}` | Same-snapshot priority instance | `ratio` | `missed_instances` | `instances` | `%` (`100`) |
| `m1_cf_delta_app_{all,crossing,merging}_pp` | `exposure_35m_gG.counterfactual_{relevance,nearest}.approaching.{kind}` | Same-snapshot priority instance (`inst_rel == inst_near` verified per episode) | `ratio` | `missed_rel - missed_near` | `instances` | `pp` (`100`) |
| `m1_cf_delta_app_in_{all,crossing,merging}_pp` | `exposure_35m_gG.counterfactual_{relevance,nearest}.approaching_or_inside.{kind}` | Same-snapshot priority instance (`inst_rel == inst_near` verified per episode) | `ratio` | `missed_rel - missed_near` | `instances` | `pp` (`100`) |
| `m1_mean_visible_60m` | `state.vis_count_sum / state.overall.decisions` | Active RL/AV decision | `ratio` | `vis_count_sum` | `state.overall.decisions` | cyclists (`1`) |
| `m1_overflow_ge7_share_pct` | `state.by_vis["ge_7"].decisions / state.overall.decisions` | Active decision | `ratio` | `by_vis["ge_7"].decisions` | `state.overall.decisions` | `%` (`100`) |
| `m1_order_diff_rate_pct` | `state.overall.order_diff / state.overall.decisions` | Active decision (when both `counterfactual_nearest` and `counterfactual_relevance` available) | `ratio` | `order_diff` | `decisions` | `%` (`100`) |
| `m1_set_diff_rate_pct` | `state.overall.set_diff / state.overall.decisions` | Active decision (when both `counterfactual_nearest` and `counterfactual_relevance` available) | `ratio` | `set_diff` | `decisions` | `%` (`100`) |

### Group C — Event PET, Sidechannel TTC, Smoothness & DRAC

| Key | Source Path | Statistical Unit | Kind | Numerator | Denominator | Scale / Unit |
|---|---|---|---|---|---|---|
| `pet_combined_risk_{all,crossing,merging}_pct` | `mechanism.per_episode[i].observed_pet_main.{kind}` | Main-phase valid AV–cyclist encounter | `ratio` | `short_non_overlap + overlap` | `valid_encounters` | `%` (`100`) |
| `pet_overlap_rate_all_pct` | `mechanism.per_episode[i].observed_pet_main.all` | Main-phase valid encounter | `ratio` | `overlap` | `valid_encounters` | `%` (`100`) |
| `pet_short_non_overlap_rate_all_pct` | `mechanism.per_episode[i].observed_pet_main.all` | Main-phase valid encounter | `ratio` | `short_non_overlap` | `valid_encounters` | `%` (`100`) |
| `pet_valid_encounters_total` | `observed_pet_main.all.valid_encounters` | Valid encounter (`main`) | `count_sum` | `valid_encounters` | `1` | count |
| `pet_overlap_total` | `observed_pet_main.all.overlap` | Overlap encounter (`main`) | `count_sum` | `overlap` | `1` | count |
| `pet_short_non_overlap_total` | `observed_pet_main.all.short_non_overlap` | Short PET `<1.5 s` encounter | `count_sum` | `short_non_overlap` | `1` | count |
| `pet_expired_gap_total` | `observed_pet_main.all.expired_gap` | Encounter exceeding 15 s max gap | `count_sum` | `expired_gap` | `1` | count |
| `pet_min_s_{all,crossing,merging}` | `mechanism.observed_pet_main.{kind}.min_pet_s` | Round extremum | `round_only` | — | — | `s` |
| `ttc_substep_lt{2,3}s_pct` | `episode_stats.ttc_av_cyclist_main.physical_substep` | Evaluated physical 0.1 s substep | `ratio` | `count_lt_2s` / `count_lt_3s` | `denominator` | `%` (`100`) |
| `ttc_pair_lt{2,3}s_pct` | `episode_stats.ttc_av_cyclist_main.pair_instance` | Evaluated AV–cyclist pair instance | `ratio` | `count_lt_2s` / `count_lt_3s` | `denominator` | `%` (`100`) |
| `jerk_mean_{global,potential_interaction_35m,interaction}_mps3` | `episode_stats.smoothness_main.by_scope.{scope}` | Valid 0.1 s physical substep (`main`) | `ratio` | `sample_count * abs_jerk_mean` (0 if `sample_count=0`) | `sample_count` | `m/s³` (`1`) |
| `jerk_p99_{global,potential_interaction_35m,interaction}_mps3` | `summary.phase1_events...smoothness_main.{scope}.pooled.abs_jerk_p99` | Round pooled substeps | `round_only` | — | — | `m/s³` |
| `av_cyclist_max_drac_mps2` | `episode_records[i].av_cyclist_max_drac` | Episode peak AV–cyclist DRAC | `ratio` | `av_cyclist_max_drac` | `1` | `m/s²` (`1`) |

### Group D — Actuator & Signal Compliance (`episode_records[i]`)

| Key | Source Path (`official.episode_records[i]`) | Statistical Unit | Kind | Numerator | Denominator | Scale / Unit |
|---|---|---|---|---|---|---|
| `act_cmd_infeasible_rate_pct` | `phase1_events.actuator_compliance.main` | Evaluated speed command | `ratio` | `command_kinematically_infeasible_count` | `evaluated_commands` | `%` (`100`) |
| `act_speed_exceeds_cmd_rate_pct` | `phase1_events.actuator_compliance.main` | Tracked speed command (`+0.01 m/s`) | `ratio` | `actual_speed_exceeds_command_count` | `actual_speed_tracked_commands` | `%` (`100`) |
| `act_max_over_cmd_mps` | `summary.phase1_events.actuator_compliance.main.max_actual_over_cmd_mps` (only if `sum(actual_speed_tracked_commands) > 0`; else `no_tracked_commands`) | Round extremum | `round_only` | — | — | `m/s` |
| `act_red_cap_exceeds_rate_pct` | `phase1_events.actuator_compliance.main` | Active red-light cap command | `ratio` | `actual_speed_exceeds_red_light_cap_count` | `red_light_cap_active_commands` | `%` (`100`) |
| `act_max_over_red_cap_mps` | `summary.phase1_events.actuator_compliance.main.max_actual_over_red_light_cap_mps` (only if `sum(red_light_cap_active_commands) > 0`; else `no_red_cap_commands`) | Round extremum | `round_only` | — | — | `m/s` |
| `tls_red_crossing_rate_pct` | `phase1_events.tls_stop_line_crossings.main` | Main stop-line crossing opportunity | `ratio` | `red_light_crossings` | `opportunities` | `%` (`100`) |
| `tls_red_crossings_total` | `phase1_events.tls_stop_line_crossings.main.red_light_crossings` | Red crossing event (`main`) | `count_sum` | `red_light_crossings` | `1` | count |
| `tls_red_{strict,yellow_boundary,other_transition,unknown_prev}_total` | `phase1_events.tls_stop_line_crossings.main.red_light_crossings_by_substep_class` | Substep class count (`main`) | `count_sum` | class count | `1` | count |
| `m2_hard_infeasible_rate_pct` | `m2.actuator` (M2 rounds only) | M2 actuator command | `ratio` | `infeasible` | `commands` | `%` (`100`) |
| `m2_hard_infeasible_{signal,motor,lane}_total` | `m2.actuator` (M2 rounds only) | Hard-limit residual substeps | `count_sum` | `infeasible_{signal,motor,lane}` | `1` | count |

### Group E — M3 Policy Consistency, Shield Actions & Conditioned Strata (`mechanism.per_episode[i].state` & `official.episode_records[i]`)

| Key | Source Path | Statistical Unit | Kind | Numerator | Denominator | Scale / Unit |
|---|---|---|---|---|---|---|
| `m3_D_global_pct` | `state.overall` (when `diag_avail_decisions > 0`) | Non-empty diagnostic decision | `ratio` | `D_sum` | `nonempty` | `%` (`100`) |
| `m3_A_global_pct` | `state.overall` | Non-empty diagnostic decision | `ratio` | `A_sum` | `nonempty` | `%` (`100`) |
| `m3_D_constrained_pct` | `state.overall` | Shield-constrained non-empty decision | `ratio` | `D_constrained_sum` | `constrained` | `%` (`100`) |
| `m3_A_constrained_pct` | `state.overall` | Shield-constrained non-empty decision | `ratio` | `A_constrained_sum` | `constrained` | `%` (`100`) |
| `m3_constrained_share_pct` | `state.overall` | Non-empty diagnostic decision | `ratio` | `constrained` | `nonempty` | `%` (`100`) |
| `m3_admissible_empty_rate_pct` | `state.overall` (diagnostic, including `S0_shadow`) | Diagnostic decision | `ratio` | `empty` | `diag_avail_decisions` | `%` (`100`) |
| `shield_executed_emergency_rate_pct` | `state.overall` (enforcing shield only; `S0_shadow` returns unavailable `shadow_no_executed_emergency`) | Enforced diagnostic decision | `ratio` | `empty` | `diag_avail_decisions` | `%` (`100`) |
| `shield_safety_blocked_rate_pct` | `state.overall` | Diagnostic decision | `ratio` | `safety_blocked` | `diag_avail_decisions` | `%` (`100`) |
| `shield_det_changed_rate_pct` | `state.overall` | Diagnostic decision | `ratio` | `det_changed` | `diag_avail_decisions` | `%` (`100`) |
| `m3_rho_diff_pct` | `state.overall` | Non-empty diagnostic decision | `ratio` | `m3_diverged` | `nonempty` | `%` (`100`) |
| `m3_M_R_pct` | `state.overall` | Non-empty diagnostic decision | `ratio` | `rec_excl_mass_sum` | `nonempty` | `%` (`100`) |
| `m3_M_R_on_divergent_pct` | `episode_records[i]` & `state.overall` | Divergent non-empty decision | `ratio` | `rec_excl_mass_sum` | `m3_diverged` | `%` (`100`) |
| `m2_beh_narrower_than_hard_pct` | `state.overall` (M2 rounds only) | Non-empty M2 decision | `ratio` | `beh_narrower_than_hard` | `nonempty` | `%` (`100`) |

**Stratified Buckets (`STRATA_GROUPS`)**:
For `by_vis` (`0_3`, `4_6`, `ge_7`), `m2_win_all` (`0`, `1`, `ge_2_disjoint`, `ge_2_finite_overlap`, `ge_2_unknown_exit_only_overlap`, M2 only), `m2_win_in_horizon` (same 5 keys, M2 only), and `m2_pred_conflict_union` (`0`, `1`, `ge_2`, M2 only), each bucket computes via the exact same Bootstrap kernel:
- `decisions` (`count_sum`), `share_of_active_pct` (`bucket.decisions / overall.decisions`), `constrained_share_pct` (`bucket.constrained / bucket.nonempty`), `D_global_pct` (`bucket.D_sum / bucket.nonempty`), `A_global_pct` (`bucket.A_sum / bucket.nonempty`), `D_constrained_pct` (`bucket.D_constrained_sum / bucket.constrained`), `A_constrained_pct` (`bucket.A_constrained_sum / bucket.constrained`).

---

## 2. Fixed Comparison Directions

| Contrast Key | Paper Table | Direction | Paired Checkpoint? | Scope |
|---|---|---|---|---|
| `C1_M1` | Table 2 | `S0 - A1_none` | No | Effect of M1 conditioned on M2 |
| `C2_end_to_end` | Table 2 | `S0 - A2_legacy` (`MM - LL`) | No | End-to-end M2 vs Legacy |
| `C2_switch_on_M2_trained` | Table 3 | `S0 - S0_on_legacy` (`MM - ML`) | Yes | Switch M2→Legacy on M2-trained weights |
| `C2_switch_on_Legacy_trained` | Table 3 | `A2_legacy_on_m2 - A2_legacy` (`LM - LL`) | Yes | Switch Legacy→M2 on Legacy-trained weights |
| `C2_interaction` | Table 3 | `(S0 - S0_on_legacy) - (A2_legacy_on_m2 - A2_legacy)` | No | 2×2 interaction `(MM - ML) - (LM - LL)` |
| `C3_H3a_S0_removal` | Table 3 | `S0_shadow - S0` | Yes | M2 online shield removal (unshielded − shielded) |
| `C3_H3b_B3_removal` | Table 3 | `B3_noshield - B3` | Yes | Legacy shield removal (unshielded − shielded) |
| `T1_S0_vs_B3` | Table 1 | `S0 - B3` | No | Full SOLID vs Legacy-shielded baseline |
| `T1_S0_vs_B2` | Table 1 | `S0 - B2` | No | Full SOLID vs unshielded MAPPO baseline |
| `T1_S0_vs_B0` | Table 1 | `S0 - B0_idm` | No | Full SOLID vs rule-based IDM (`B0` broadcast across seeds) |

---

## 3. Missing Values, Zero Denominators, Validation & Seed Aggregation

1. **Structural unavailability**: When an arm lacks a feature (e.g., `m2_*` on Legacy/IDM/no-shield, `m3_*` when `safety_diag_available=False`, `m1_cf_*` / `order_diff` / `set_diff` when either `counterfactual_nearest` or `counterfactual_relevance` is `None`, `act_max_over_cmd_mps` when `sum(actual_speed_tracked_commands) == 0`, `act_max_over_red_cap_mps` when `sum(red_light_cap_active_commands) == 0`, `shield_executed_emergency_rate_pct` on `S0_shadow` / shadow mode), every field returns `None` (`status="unavailable"`), never `0`.
2. **Paired scenario resampling**: For `n_scenarios` shared ordered seeds, `np.random.default_rng(bootstrap_seed=20260403)` draws `(B=10000, n_scenarios)` indices once and applies the **same index matrix** to all 28 rounds and all contrasts.
3. **Zero denominators inside Bootstrap**:
   - In resample `b`, if `den_b == 0` for any contributing seed, that seed's resample value is `NaN`; when averaging across seeds (`0, 1, 2`), resample `b` becomes `NaN` (`undefined`).
   - Report `valid_resamples` alongside `n_resamples`. Take `2.5` and `97.5` percentiles strictly over finite resamples; if `valid_resamples == 0`, set `ci95 = None`.
4. **Cross-seed variation**: Report equal-weight 3-seed mean (if ALL seeds in the arm are valid; `None` if any seed is `None`) and sample standard deviation (`ddof=1`, `None` when `valid_seeds < 2`, such as `B0_idm` or 1-seed `dev` runs).
5. **Event denominators & zero events**: Always retain `(total_num_across_seeds, total_den_across_seeds)` for arm summaries. Event/exposure metrics (`show_exposure=True`) show pooled `(num/den)` for both zero and non-zero values, and all zero `%` / `count` metrics (`point == 0.0` with `unit in ("%", "count")`) unconditionally show `(0/den)` in arm cells per Protocol §4.3 (when pooled numerator/denominator are integer-valued with `den > 0`), whereas continuous metrics (`s`, `m/s`, `m/s^2`, `m/s^3`, `cyclists`) at `0.0` do not append `(0/den)` and contrasts never show `(num/den)`.
6. **Strict schema & provenance validation**:
   - `extract_round` requires `mechanism["schema"]` in `{"phase4_3_2_mechanism_stratification_v3", "phase4_3_2_mechanism_stratification_v2"}`, unique scenario seeds (`len(set(seeds)) == len(seeds)`), and `inst_rel == inst_near` per episode for counterfactual deltas.
   - `mode="confirm"` requires all 28 complete rounds, seeds `3000..3099`, no `--rounds` filter, and `n_resamples == 10000`.
   - `mode="dev"` validates every round against `scripts/analysis/phase43/plan.yaml`: requires `round_spec` dict with matching `round_id`, `south_9a_<suffix>.yaml` env config match in both `official["env_config"]` and `round_spec["env_config"]`, matching `policy`, `training_seed`, `no_shield` / `provenance["use_shield_override"]`, and `m2_mode` (both `round_spec` and every `episode["m2"]["config"]["mode"]`).

---

## 4. Unrecoverable Metrics Disclosure (Protocol §4.2 items 4 & 6)

The following items cannot be reconstructed from per-episode `official.json` / `mechanism.json` without re-running step-level simulations and are explicitly emitted in `unrecoverable_metrics` (with explicit `category` in Table 5) without fabricating CIs:

### Category `omitted_ci_by_design`
1. **`pooled_abs_jerk_p99` / `pooled_abs_jerk_p95` scenario CI**: `smoothness_main` stores round-level pooled quantiles without raw 0.1 s step arrays; round-level point estimates and cross-seed `std` are reported, and per-episode `P99` values are never averaged.
2. **Order-statistic extrema (`min_pet_s`, `max_actual_over_cmd_mps`, `max_actual_over_red_cap_mps`) scenario CI**: extrema over scenarios are not asymptotically linear ratios and are reported as round-level extrema / cross-seed `min` or `max` without Bootstrap CIs.

### Category `not_recorded_in_source`
3. **Below-command speed shortfall counts (`< -0.01 / -0.10 / -0.50 m/s`, `max_below_cmd_mps`)**: not stored in standard `official.json` (tracked in dev sidechannel audits only).
4. **Substep-level hard-cap residual onset vs continuation by vehicle/substep & constraint source**: not stored in standard `official.json` (`m2.actuator` provides aggregate substep shortfall counts only on M2 rounds).
5. **Emergency fallback cross-tabulation (`reason × fallback_branch × inside_zone`)**: not stored in standard `official.json`.
6. **Behavior-constraint excluded probability mass $p_t(\mathcal{F}_{\rm hard,t} \setminus \mathcal{F}_{\rm adm,t})$**: not recorded in `official.json` or `mechanism.json` (only `beh_narrower_than_hard` frequency is recorded on M2 rounds).
7. **Main-phase `av_av` vs `other` pair-type collision split**: `collision_pair_counts` aggregates main + drain phases without a `phase` key; main-phase non-cyclist collisions are therefore reported strictly as `main_total_collisions - main_cyclist_collisions`.
