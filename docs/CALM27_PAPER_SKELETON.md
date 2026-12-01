# CALM-27 Paper Skeleton (6-Page Elsevier Procedia Computer Science)

> **Target Venue**: *The 4th International Workshop on Causality, Agents and Large Models (CALM-27)* — Procedia Computer Science (Elsevier), **strictly <= 6 pages** (do not alter template fonts, margins, or line spacing).  
> **Working Title**: *Ante-Hoc Explainable Multi-Agent Reinforcement Learning for Occluded AV–Cyclist Intersections via Polar Occlusion Belief and Closed-Loop Conformal Shielding*  
> **Status**: Skeleton frozen (Todo `4.1`); verified rule-based baselines pre-filled from disk JSONs, pending RL/ablation/OOD cells explicitly marked `TBD`.

---

## Part I. Logical Skeleton (`tech-paper-template` Audit)

### 1. Paper-Type Positioning
- **Type**: **Technique Paper**
- **Rationale**: The paper introduces an integrated, non-privileged decision-making and ante-hoc safety-shielding methodology (online polar occlusion belief + closed-loop Region-Mondrian Conformal pre-sampling shield) that resolves occluded AV–cyclist safety conflicts on a realistic urban digital twin while producing step-level causal explanations.

### 2. Thinking Template

| Stage | Content |
|---|---|
| **Research background** | In dense mixed-traffic urban intersections (e.g., sidepath cycleways adjacent to multi-lane motorized corridors in Belfort/UTBM), heavy vehicles and queued cars frequently occlude approaching cyclists along the line of sight (LOS) of autonomous vehicles (AVs), creating high-severity right-hook and left-hook collision risks at unsignalized and signalized junctions. |
| **Limitation 1 (Occlusion blindness)** | Reactive controllers and standard observation-limited policies (`Occluded-IDM`, vanilla MARL) only respond after a cyclist exits the occluder's shadow, causing late harsh braking (`CycDRAC p95` up to `20.0 m/s²`) and residual AV–cyclist collisions (`1%–3%`) under realistic 2D OBB LOS occlusion. |
| **Limitation 2 (Freezing vs. distribution shift)** | Conservative hand-tuned safety buffers or static offline uncertainty thresholds either induce the freezing-robot problem (excessive stop-line/in-junction idling) or lose finite-sample validity under closed-loop RL policy shift as state visitation drifts away from offline calibration data. |
| **Limitation 3 (Post-hoc opacity)** | Existing safe-MARL frameworks act as black boxes at runtime or rely on post-hoc saliency heuristics that cannot expose an auditable, zero-privilege causal link from *specific occluding vehicles* to *hidden-cyclist risk estimates* and *enforced action masks*. |
| **Key Idea** | By coupling an online 18-sector ego-centric polar occlusion belief head with a closed-loop Region-Mondrian Conformal pre-sampling action shield inside CTDE Entity-Attention GRU MAPPO, AVs proactively moderate speed before occluded cyclists emerge while emitting an auditable, zero-privilege ante-hoc causal trace at every decision step. |
| **Challenge 1 (Online zero-privilege belief)** | Learning calibrated hidden-cyclist occupancy probabilities online from 92-dim ego-centric LOS-occluded observations without leaking privileged ground-truth cyclist positions at test time. |
| **Challenge 2 (Shift-resilient shielding without freezing)** | Enforcing region-specific safety constraints across heterogeneous blind-spot sectors under RL distribution shift while maintaining smooth intersection throughput (`InJStop <= 5.0 s`, `Gridlock = 0%`). |
| **Challenge 3 (Disentangled ante-hoc explainability)** | Exposing a faithful, step-level causal attribution chain (`EntityAttn -> primary occluder -> polar belief sector -> Mondrian quantile -> masked action`) while cleanly separating non-privileged motorized right-of-way from cyclist occlusion shielding. |
| **Methodology topic sentence** | We formulate mixed-traffic AV–cyclist coordination as a constrained Dec-POMDP (CMDP) and solve it via three tightly coupled, zero-privilege modules trained under Centralized Training with Decentralized Execution (CTDE). |
| **Module A (addresses Challenge 1)** | **Online Polar Occlusion Belief Head (M3)** — an Entity-Attention GRU encoder coupled with an auxiliary 18-sector ego-centric polar occupancy predictor (`3 radial rings × 6 angular sectors`) trained online with class-weighted BCE using CTDE-only occlusion ground truth and queried purely from local 92-dim observations at test time. |
| **Module B (addresses Challenge 2)** | **Closed-Loop Region-Mondrian Conformal Pre-Sampling Shield (M4)** — a two-layer pre-sampling mask (`visible 2D OBB kinematic/hook envelope` $\cap$ `region-specific Mondrian conformal belief gate`) with graded safe-clearing creep, periodic closed-loop quantile recalibration on live rollout residuals, and episode-level Lagrangian CMDP updates. |
| **Module C (addresses Challenge 3)** | **Ante-Hoc Causal Attribution Interface & Disentangled Control** — deterministic separation between motorized-only kinematic right-of-way guards (`vclass != bicycle`) and cyclist safety shielding, paired with a structured runtime trace (`attn_weights`, `belief_probs`, `tau_r`, `visible/belief/effective_mask`, `trigger_reason`) that explains every intervention by construction. |
| **Contribution 1** | **Non-privileged Occlusion-Aware Belief-Shield MARL Architecture**: A zero-leakage CTDE MAPPO framework combining an 18-sector online polar occlusion belief head with a closed-loop Region-Mondrian Conformal pre-sampling shield (Section 3). |
| **Contribution 2** | **Empirical Safety & Smoothness Gains on UTBM Digital Twin + Zero-Shot OOD**: Comprehensive multi-seed (`3 seeds × 100 episodes`) evaluation across `utbm_medium_v2`, `utbm_hard_v2`, 4-arm component ablations, and zero-shot transfer to the unseen 4-intersection `utbm_trimmed_v2` loop demonstrating `0%` AV–cyclist collisions and substantially reduced cyclist harsh-braking severity (`CycDRAC`) compared to `Occluded-IDM` and unshielded MARL baselines (Sections 4–5). |
| **Contribution 3** | **Auditable Ante-Hoc Causal Explainability**: A structured causal decomposition and 4-frame intersection case study verifying how occluder attention, polar blind-spot belief, and conformal action masking causally prevent occluded right-hook collisions before the cyclist becomes visible (Sections 3.4 & 5.4). |

### 3. Self-Consistency Checks
- **Check 1 (Limitations -> Key Idea)**: **PASS** — Key Idea directly resolves occlusion blindness (polar belief), freezing/distribution shift (closed-loop Region-Mondrian conformal shield with graded creep), and post-hoc opacity (ante-hoc causal trace).
- **Check 2 (Key Idea -> Challenges)**: **PASS** — All three challenges arise directly from implementing the Key Idea under strict zero-privilege deployment and multi-intersection traffic density.
- **Check 3 (Challenges -> Methodology)**: **PASS** — Strict 1-to-1 mapping (`C1 -> Module A`, `C2 -> Module B`, `C3 -> Module C`).
- **Check 4 (Methodology -> Contributions)**: **PASS** — Every module and experimental claim maps to a dedicated section; claims intentionally avoid unsupported "30% lower TTC than IDM" framing and instead anchor on `CycC = 0%`, `CycDRAC` reduction, OOD robustness, and ante-hoc XAI.
- **Severity Summary**: `0 CRITICAL, 0 MAJOR, 0 MINOR` (subject to filling `TBD` experimental tables once Stage 3 runs complete).

---

## Part II. 6-Page Section-by-Section Outline & Page Budget

| Section | Target Length | Key Content & Visuals |
|---|---|---|
| **Title, Authors, Abstract, Keywords** | ~0.45 p | CALM-27 workshop footnote; 150–180 word abstract highlighting Causality + MAS + Ante-hoc XAI; 4–5 keywords (`Multi-Agent Reinforcement Learning`, `Occlusion Safety`, `Conformal Prediction`, `Ante-Hoc Explainability`, `Autonomous Driving`). |
| **1. Introduction** | ~0.80 p | Urban occluded AV–cyclist right-hook/left-hook motivation; concrete contrast with `Occluded-IDM` (`3%` cyclist collision & `9.49 / 20.0 m/s²` `CycDRAC` on unseen 4-intersection loop); 3 limitations; Key Idea; 3 concise bulleted contributions. |
| **2. Related Work** | ~0.55 p | Compact 3-paragraph synthesis: (i) Occlusion-aware planning & belief-space RL; (ii) Safe MARL & conformal action shielding under distribution shift; (iii) Ante-hoc vs. post-hoc explainable autonomous driving. |
| **3. Methodology** | ~1.75 p | **Fig. 1** (Full architecture + ante-hoc causal flow); **3.1** Constrained Dec-POMDP (`92d/228d/7`); **3.2** Entity-Attention GRU & Online 18-Sector Polar Belief (M3); **3.3** Closed-Loop Region-Mondrian Conformal Pre-Sampling Shield & Episode-Level CMDP (M4); **3.4** Ante-Hoc Causal Decomposition. |
| **4. Experimental Setup** | ~0.65 p | UTBM Belfort SUMO digital twin (`utbm_2int` training vs. `utbm_trimmed` zero-shot OOD); `sidepath_aware` cyclist routing; 5-ray 2D OBB LOS occlusion; baselines (`Oracle-IDM`, `Occluded-IDM`, `IPPO`, `MAPPO-EntityAttn-GRU`), 4-arm ablations, and safety/efficiency metrics. |
| **5. Results & Explainability Analysis** | ~1.40 p | **Table 1** (Main comparison on `utbm_medium_v2` & `utbm_hard_v2`); **Table 2** (Ablation on `utbm_hard_v2`); **Table 3** (Zero-shot OOD on `utbm_trimmed_v2`); **Fig. 2** (4-frame ante-hoc XAI case study comparing `Ours` vs. `Occluded-IDM`). |
| **6. Conclusion & Limitations** | ~0.25 p | Summary of findings; honest discussion of limitations (discrete longitudinal/lateral control, simulation-only validation, `CycTTC<3s` vs. `CycDRAC` trade-off) and future Unity VR HITL validation. |
| **References** | ~0.15–0.30 p | ~12–16 verified, high-relevance references (compact Procedia format). |

---

## Part III. Core Equations & Mathematical Contract (Section 3 Draft Reference)

1. **Constrained Dec-POMDP (CMDP)**:
   $$\mathcal{M} = \langle \mathcal{N}, \mathcal{S}, \{\mathcal{O}_i\}_{i \in \mathcal{N}}, \{\mathcal{A}_i\}_{i \in \mathcal{N}}, \mathcal{P}, R, C, \gamma \rangle$$
   - Local ego-centric observation $o_i^t \in \mathbb{R}^{92}$: ego kinematics + turn intent + TLS state (`11d`), top-4 LOS-visible cyclists (`4 × 9 = 36d`, zero-masked when occluded under 5-ray 2D OBB visibility ratio `< 0.30`), top-5 motorized conflict vehicles (`5 × 9 = 45d`).
   - Centralized CTDE critic state $s^t \in \mathbb{R}^{228}$ (training only; strictly unused at execution).
   - Discrete action set $\mathcal{A}$ (`7` actions): `keep`, `accel`, `strong_accel`, `decel`, `yield_stop`, `lane_left`, `lane_right`, executed at `5 Hz` (`0.1 s` SUMO physics substep, `action_repeat = 2`).

2. **Online 18-Sector Polar Occlusion Belief (M3)**:
   - Ego-centric polar grid $\mathcal{G} = \{1,\dots,18\}$ (`3` radial bins $\times$ `6` angular sectors around ego).
   - Given Entity-Attention GRU latent $h_i^t = f_{\text{enc}}(o_i^t, h_i^{t-1})$, the belief head predicts $\hat{b}_i^t = \sigma(W_b h_i^t + c_b) \in [0,1]^{18}$.
   - Supervised online during CTDE training via positive-weighted BCE against post-hoc oracle occluded-cyclist occupancy $y_i^t \in \{0,1\}^{18}$:
     $$\mathcal{L}_{\text{bel}} = -\frac{1}{|\mathcal{B}| \cdot 18} \sum_{(i,t)\in\mathcal{B}} \sum_{g=1}^{18} \Big[ w_+ y_{i,g}^t \log \hat{b}_{i,g}^t + (1 - y_{i,g}^t)\log(1 - \hat{b}_{i,g}^t) \Big]$$

3. **Two-Layer Closed-Loop Region-Mondrian Conformal Pre-Sampling Shield (M4)**:
   - Effective action mask applied *before* policy sampling (`logits` masked to $-\infty$):
     $$M_{\text{eff}}(o_i^t, \hat{b}_i^t) = M_{\text{env}}(o_i^t) \cap M_{\text{vis}}(o_i^t) \cap M_{\text{bel}}(o_i^t, \hat{b}_i^t; \{\tau_r\})$$
     where `ACT_YIELD_STOP` is unconditionally preserved (`M_{\text{eff}}[\text{yield\_stop}] = 1`).
   - Region-Mondrian nonconformity score on calibration rollout residuals for occupied blind-spot sectors in region $r \in \{\text{front\_near}, \text{front\_mid}, \text{right\_near}, \text{left\_near}\}$:
     $$s_{k,r} = 1 - \max_{g \in \mathcal{G}_r} \hat{b}_{k,g}, \qquad \tau_r = 1 - \text{Quantile}_{1-\alpha_r}\!\big(\{s_{k,r}\}_{k \in \mathcal{D}_r}\big)$$
   - Closed-loop recalibration refreshes $\{\tau_r\}$ every $K$ PPO updates from recent on-policy rollouts to retain validity under policy shift (ablated against `Static IDM Calib`).

4. **Episode-Level Lagrangian CMDP Objective**:
   - Per-step reward advantage $\hat{A}_{R,i}^t$ and cost advantage $\hat{A}_{C,i}^t$ combine as $\hat{A}_{\text{comb},i}^t = \hat{A}_{R,i}^t - \lambda \hat{A}_{C,i}^t$.
   - Dual multiplier updates on per-AV mean episode safety cost $\bar{J}_C$:
     $$\lambda \leftarrow \text{clip}\!\big(\lambda + \eta_\lambda (\bar{J}_C - d),\, 0,\, \lambda_{\max}\big)$$
     with $d = 0.14$, $\eta_\lambda = 0.5$.

5. **Ante-Hoc Causal Attribution Record**:
   $$\mathcal{E}_i^t = \big(\alpha_{\text{attn},i}^t,\; \hat{b}_i^t,\; \{\tau_r\},\; M_{\text{vis}},\; M_{\text{bel}},\; a_{\text{raw}},\; a_{\text{exec}},\; \text{trigger\_reason}\big)$$
   providing a direct, falsifiable causal explanation (`visible_kinematic` / `conformal_belief` / `both` / `none`) at zero post-hoc approximation error.

---

## Part IV. Structured Experiment Tables (Stage 3 Contract)

> **Reporting Contract**: All RL rows reported as `mean ± std` across `3 seeds × 100 episodes` (`seed=0..99`, `libsumo`); rule-based baselines across `100 episodes`. `AVMotor = av_av + av_hdv` (`hdv_hdv` reported in footnotes, never conflated with AV collisions). Total `MaxDRAC` is clipped at `20.0 m/s²`, so cyclist-specific `CycDRAC (mean / p95)` is the primary severity metric.

### Table 1. Main Performance Comparison on UTBM Digital Twin (`utbm_medium_v2` & `utbm_hard_v2`, 100 ep)

#### (a) `utbm_hard_v2` (11 AV / 6 Cyclist / 19 HDV, 28 s window, 600 steps)
| Method | `CycC` (%) ↓ | `AVMotor` (/100) ↓ | `CycDRAC` m / p95 (m/s²) ↓ | `CycTTC<3s` (%) ↓ | `AVPass` (%) ↑ | `TO` (%) ↓ | `InJStop` (s) ↓ | `Shield` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle-IDM` *(upper ref.)* | `0.00` | `0.0` | `4.34 / 9.03` | `4.38` | `98.91` | `11.0` | `2.03` | `0.0` |
| `Occluded-IDM` *(fair rule)* | `1.00` *(verify JSON)* | `TBD` | `TBD` | `4.37` *(verify)* | `98.45` *(verify)* | `TBD` | `TBD` | `0.0` |
| `IPPO` *(3 seeds)* | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| `MAPPO-EntityAttn-GRU` *(3 seeds)* | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| **`Ours` (Polar Belief + Conformal Shield)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

*(Source verified for `Oracle-IDM`: `outputs/runs/idm_hard_v7bench_100ep.json`; re-run `Occluded-IDM` 100-ep JSON save on `utbm_hard_v2` & `utbm_medium_v2` in Stage 3.2 so every column including `CycDRAC p95`, `InJStop`, `AVMotor` is machine-verified.)*

#### (b) `utbm_medium_v2` (7 AV / 4 Cyclist / 13 HDV, 28 s window, 600 steps)
| Method | `CycC` (%) ↓ | `AVMotor` (/100) ↓ | `CycDRAC` m / p95 (m/s²) ↓ | `CycTTC<3s` (%) ↓ | `AVPass` (%) ↑ | `TO` (%) ↓ | `InJStop` (s) ↓ | `Shield` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Oracle-IDM` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| `Occluded-IDM` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| `IPPO` *(3 seeds)* | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| `MAPPO-EntityAttn-GRU` *(3 seeds)* | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| **`Ours`** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

### Table 2. Component Ablation Study (`utbm_hard_v2`, 3 seeds × 100 ep)
| Variant | `CycC` (%) ↓ | `AVMotor` (/100) ↓ | `CycDRAC` m / p95 (m/s²) ↓ | `CycTTC<3s` (%) ↓ | `AVPass` (%) ↑ | `TO` (%) ↓ | `InJStop` (s) ↓ | `Shield` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Ours` (Full)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `w/o Belief` (`mappo_wo_belief.yaml`) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| `w/o Shield` (`mappo_wo_shield.yaml`) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `0.0` |
| `Static IDM Calib` (`mappo_static_calib.yaml`) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

### Table 3. Zero-Shot Cross-Intersection OOD Transfer (`utbm_2int -> utbm_trimmed_v2`, 4 Intersections, 100 ep)
| Method | `CycC` (%) ↓ | `AVMotor` (/100) ↓ | `CycDRAC` m / p95 (m/s²) ↓ | `CycTTC<3s` (%) ↓ | `AVPass` (%) ↑ | `TO` (%) ↓ | `InJStop` (s) ↓ | `Gridlock` (%) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Occluded-IDM` *(verified JSON)* | `3.00` (`av_cyc=3`) | `0.0` | `9.49 / 20.00` | `1.96` | `98.45` | `12.0` | `1.80` | `0.00` |
| **`Ours` (Zero-Shot, no fine-tuning)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

*(Verified `Occluded-IDM` source: `outputs/runs/occluded_idm_trimmed_v2_100ep.json`; note `hdv_cyclist=1` gives `4.00%` total collision rate and `3.00%` AV-involved / cyclist collision rate.)*

---

## Part V. Planned Figures (Strict 2-Figure Budget for 6 Pages)

1. **Figure 1 — System Architecture & Ante-Hoc Causal Pipeline (Section 3, ~0.45 page width/full-width)**:
   - Left: 92-dim LOS-occluded ego observation (`Top-4 visible cyclists + Top-5 vehicles`, 5-ray 2D OBB occlusion).
   - Middle: Entity-Attention GRU -> dual heads (Actor/Critic + M3 18-sector Polar Belief $\hat{b}_t$) + CTDE-only global state (`228d`) & weighted BCE / closed-loop Mondrian recalibration loop.
   - Right: M4 Two-Layer Pre-Sampling Shield ($M_{\text{env}} \cap M_{\text{vis}} \cap M_{\text{bel}}$) -> safe discrete action + auditable causal trace $\mathcal{E}_i^t$.
2. **Figure 2 — 4-Frame Ante-Hoc XAI Case Study (Section 5.4, ~0.55 page full-width, Todo `3.4`)**:
   - Four sequential time slices ($t_0, t_1, t_2, t_3$) of an occluded right-hook / sidepath emergence event exported via `--export-xai-json`:
     - Top row: UTBM SUMO bird's-eye view showing ego AV, heavy occluder highlighted by top `EntityAttn` weight, and hidden/emerging cyclist (post-hoc oracle dashed outline while occluded).
     - Bottom row: 18-sector polar belief heatmap with active Mondrian threshold $\tau_r$, showing `conformal_belief` masking `accel/strong_accel` **before** LOS emergence, then seamless handoff to `visible_kinematic` / clearance — juxtaposed with `Occluded-IDM`'s late-emergence emergency brake or collision on the same seed.
