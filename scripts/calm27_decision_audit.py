"""Frozen corridor replication and same-state action audit, separate from the archive.

From the repo root, run python scripts/calm27_decision_audit.py --workers 5
Repeat with --variants for closed-loop deployment interventions.
No model selection, training or changes to the factual control path. New evaluation
block for a diagnostic replication, outside the project's confirm protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_baseline import AVCyclistParallelEnv, _build_policy_for_env, load_config
from marl_decision.algos.belief import compute_batch_belief_targets
from marl_decision.algos.shield import PreSamplingShield

DEFAULT_RUNS_DIR = ROOT / 'outputs/runs/exp1213_confirm'
OUT = ROOT / 'output/exp1213_confirm_audit'
DEFAULT_SEEDS = (0, 1, 2)
ARMS = [(name, s) for name in ('ours', 'static_calib', 'wo_belief', 'wo_shield')
        for s in DEFAULT_SEEDS] + [('occluded_idm', -1)]
VARIANTS = ('no_gate', 'fixed_gate', 'proxy_gate', 'mask_only', 'conditional_proj')


def apply_conditional_projection_logits(
    projected: torch.Tensor,
    raw: torch.Tensor,
    effective: torch.Tensor,
    masked: torch.Tensor,
) -> torch.Tensor:
    """Preserve nominal argmax q(a) when admissible; apply ordered projection Pi(q) only when blocked.

    Implements:
        a* = argmax_a q(a)       if argmax_a q(a) in A_allow
        a* = argmax_a Pi(q)(a)   otherwise
    """
    idx = torch.arange(raw.shape[0], device=raw.device)
    nominal_allowed = effective[idx, raw]
    if not nominal_allowed.any():
        return projected
    simple_masked = masked.masked_fill(~effective, -1e9)
    return torch.where(nominal_allowed.unsqueeze(-1), simple_masked, projected)


def intervene(policy, variant):
    """Keep weights and actor input fixed. Branches here affect entire trajectories."""
    if variant == 'mask_only':
        policy.policy.config.shield_ordered_projection = False
    elif variant == 'conditional_proj':
        policy.policy.config.shield_ordered_projection = True
        orig_logits_fn = policy.policy.logits_from_features

        def conditional_logits(feat, belief_logits, *, env_mask, shield_mask):
            projected, raw, effective, masked = orig_logits_fn(
                feat, belief_logits, env_mask=env_mask, shield_mask=shield_mask
            )
            chosen_scores = apply_conditional_projection_logits(
                projected, raw, effective, masked
            )
            return chosen_scores, raw, effective, masked

        policy.policy.logits_from_features = conditional_logits
    elif variant == 'fixed_gate':
        defaults = PreSamplingShield(policy.algo_cfg)
        policy.shield.tau0_by_region = defaults.tau0_by_region.copy()
        policy.shield.tau1_by_region = defaults.tau1_by_region.copy()
    elif variant in ('proxy_gate', 'no_gate'):
        original = policy.shield.evaluate_masks

        def alternative(obs, env_mask, *, belief_probs, **kwargs):
            scores = None
            if variant == 'proxy_gate':
                # Trigger the near-front hard tier whenever location and traffic
                # permit the gate. Keep the same speed logic and hysteresis.
                scores = np.zeros_like(belief_probs)
                scores[..., 0] = 1.0
            return original(obs, env_mask, belief_probs=scores, **kwargs)

        policy.shield.evaluate_masks = alternative
    else:
        raise ValueError(f"Unsupported intervention variant: {variant!r}")


class Audit:
    """Observe the original batched policy and recompute two shadow decisions."""
    def __init__(self, policy, env):
        self.policy, self.env = policy, env
        self.defaults = PreSamplingShield(policy.algo_cfg)
        self.logits = policy.policy.logits_from_features
        self.count = Counter()
        policy.policy.logits_from_features = self.capture

    def before(self, obs, infos):
        self.ids = [a for a in obs if infos[a].get('active', True)]
        self.obs = np.stack([obs[a] for a in self.ids]) if self.ids else None
        self.prior = self.policy.shield._hyst_state.copy()

    def capture(self, feat, belief_logits, *, env_mask, shield_mask):
        factual = self.logits(feat, belief_logits, env_mask=env_mask, shield_mask=shield_mask)
        scores, raw, effective, _ = factual
        chosen = scores.argmax(-1).numpy()
        raw = raw.numpy()
        k = len(raw)
        assert k == len(self.ids)
        block = ~shield_mask.numpy()[np.arange(k), raw]
        flip = chosen != raw
        c = self.count
        c['active'] += k
        c['blocked'] += int(block.sum())
        c['changed'] += int(flip.sum())
        c['kept_but_changed'] += int((~block & flip).sum())
        c['yield_unavailable'] += int((~effective[:, 4]).sum())
        probs = torch.sigmoid(belief_logits).numpy()
        for key in ('gate_off', 'defaults'):
            shadow = copy.copy(self.policy.shield)
            shadow._hyst_state = self.prior.copy()
            if key == 'defaults':
                shadow.tau0_by_region = self.defaults.tau0_by_region.copy()
                shadow.tau1_by_region = self.defaults.tau1_by_region.copy()
            masks = shadow.get_shield_mask(self.obs, env_mask.numpy(), agent_ids=self.ids,
                                           belief_probs=None if key == 'gate_off' else probs)
            if np.array_equal(masks, shield_mask.numpy()):
                alt = chosen
            else:
                alt = self.logits(feat, belief_logits, env_mask=env_mask,
                                  shield_mask=torch.from_numpy(masks))[0].argmax(-1).numpy()
            delta = alt != chosen
            c[key] += int(delta.sum())
            if key == 'gate_off':
                c['brake_switch'] += int((np.isin(chosen, [3, 4]) & ~np.isin(alt, [3, 4])).sum())
                # Ground truth is read only after the actual and shadow commands are set.
                near = (self.obs[:, 5] > .5) | (self.obs[:, 4].astype(float)*60 <= 22)
                if near.any():
                    ids = [aid for aid, flag in zip(self.ids, near) if flag]
                    occ = compute_batch_belief_targets(self.env._last_snapshot, ids,
                                                       grid_dim=18)[:, :12].any(axis=1)
                    for tag, mask in [('hidden', occ), ('other', ~occ)]:
                        c[tag] += int(mask.sum())
                        c[tag+'_switch'] += int((delta[near] & mask).sum())
        return factual


def evaluate(job):
    if len(job) == 3:
        name, s, seeds = job
        runs_dir = DEFAULT_RUNS_DIR
    else:
        name, s, seeds, runs_dir = job
        runs_dir = Path(runs_dir)
    torch.set_num_threads(1)
    cfg = load_config(ROOT / 'configs/env/utbm_hard_v2.yaml')
    env = AVCyclistParallelEnv(cfg, backend='libsumo', control_mode='rl' if s >= 0 else name)
    rows = []
    try:
        prefix = 'ours' if name in VARIANTS else name
        path = runs_dir / f'{prefix}_s{s}' / 'best_model.pt' if s >= 0 else None
        digest = sha256(path.read_bytes()).hexdigest() if path else '-'
        p = _build_policy_for_env(env, policy_name='checkpoint' if path else name,
                                  seed=seeds[0], checkpoint_path=path)
        if name in VARIANTS:
            intervene(p, name)
        audit = Audit(p, env) if name == 'ours' else None
        for seed in seeds:
            p.reset(seed=seed)
            obs, infos = env.reset(seed=seed)
            if audit:
                audit.count.clear()
            while env.agents:
                if audit:
                    audit.before(obs, infos)
                actions = p.select_actions(obs, infos)
                obs, rewards, terms, truncs, infos = env.step(actions)
                if all(terms.get(a, False) or truncs.get(a, False) for a in rewards):
                    break
            ep = env.drain_remaining_cyclists().to_dict()
            row = dict(method=name, train=s, seed=seed, sha256=digest,
                       collision=int(ep['collision_pair_counts']['av_cyclist'] > 0),
                       motor=ep['collision_pair_counts']['av_av'] + ep['collision_pair_counts']['av_hdv'],
                       drac=ep['av_cyclist_max_drac'], arrived=ep['av_passing_rate'],
                       timeout=int(ep['av_timeout']), gridlock=int(ep['gridlock']),
                       pet=int(ep['av_cyclist_pet_risk_occurred']), jerk=ep['av_mean_abs_jerk'],
                       drain=ep['drain_handed_over_av_cyclist'])
            if audit:
                c = audit.count
                assert abs(c['blocked']/c['active'] - p.get_episode_shield_stats()['shield_intervention_rate']) < 1e-10
                assert c['changed'] == c['blocked'] + c['kept_but_changed']
                for key in ('active blocked changed kept_but_changed yield_unavailable gate_off defaults '
                            'brake_switch hidden hidden_switch other other_switch').split():
                    row[key] = c[key]
            rows.append(row)
    finally:
        env.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    parser.add_argument('--traffic-start', type=int, default=3000)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--chunk-size', type=int, default=10)
    parser.add_argument('--out-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--variants', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        print(evaluate(('ours', args.seeds[0], [args.traffic_start], str(args.runs_dir))))
    else:
        start = time.monotonic()
        if args.variants:
            arms = [(a, s) for a in VARIANTS for s in args.seeds]
        else:
            arms = [(name, s) for name in ('ours', 'static_calib', 'wo_belief', 'wo_shield')
                    for s in args.seeds] + [('occluded_idm', -1)]
        jobs = [
            (a, s, list(range(i, min(i + args.chunk_size, args.traffic_start + args.episodes))), str(args.runs_dir))
            for i in range(args.traffic_start, args.traffic_start + args.episodes, args.chunk_size)
            for a, s in arms
        ]
        results = []
        with mp.get_context('spawn').Pool(args.workers) as pool:
            for batch in pool.imap_unordered(evaluate, jobs):
                results.extend(batch)
                print(f'{len(results)} episodes in {time.monotonic()-start:.1f} s', flush=True)
        results.sort(key=lambda r: (r['method'], r['train'], r['seed']))
        assert len({(r['method'], r['train'], r['seed']) for r in results}) == len(arms) * args.episodes
        args.out_dir.mkdir(exist_ok=True, parents=True)
        filename = f'variants_{args.traffic_start}.csv' if args.variants else f'corridor_{args.traffic_start}.csv'
        with (args.out_dir / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=max(results, key=len).keys())
            writer.writeheader()
            writer.writerows(results)
