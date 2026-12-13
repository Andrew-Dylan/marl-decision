"""Recompute paired decisions for the independent Mac audit, leaving the rollout intact.
Run from the project root. Only the original command enters the environment.
Example selection: first in (network, model, traffic seed, time, AV) order with
a hidden label and a switch from acceleration to braking when scores are supplied.
"""
import argparse
from collections import Counter
import copy
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
for _p in (BASE, BASE / 'src', BASE / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_baseline import _build_policy_for_env, AVCyclistParallelEnv, load_config
from marl_decision.algos.belief import compute_batch_belief_targets

DEFAULT_RUNS_DIR = BASE / 'outputs/runs/exp1213_confirm'
OUT = BASE / 'output/exp1213_confirm_audit'
CONFIG = {'Corridor': 'utbm_hard_v2.yaml', 'Loop': 'utbm_trimmed_v2.yaml'}
DEFAULT_START = {'Corridor': 3000, 'Loop': 100}
COLS = ('active blocked changed kept_but_changed mask_only_diff gate_off brake_switch '
        'hidden hidden_switch other other_switch hidden_brake hidden_accel_brake replay_checks').split()

class Replay:
    def __init__(self, p, env):
        self.p, self.env = p, env
        self.net = p.policy.logits_from_features
        self.p.policy.logits_from_features = self.both

    def before(self, obs, infos):
        self.ids = [a for a in obs if infos[a].get('active', True)]
        self.x = np.stack([obs[a] for a in self.ids]) if self.ids else None
        self.mem = self.p.shield._hyst_state.copy()

    def both(self, feat, belief_logits, *, env_mask, shield_mask):
        out = self.net(feat, belief_logits, env_mask=env_mask, shield_mask=shield_mask)
        scores, raw, effective, masked = out
        full = scores.argmax(-1).numpy()
        nominal = raw.numpy()
        k = len(full)
        assert k == len(self.ids)
        h = self.p.shield
        after = h._hyst_state.copy()
        probs = torch.sigmoid(belief_logits).numpy()
        def shadow(s):
            obj = copy.copy(h)
            obj._hyst_state = self.mem.copy()
            return obj.get_shield_mask(self.x, env_mask.numpy(), agent_ids=self.ids, belief_probs=s)
        # Positive control at the first active, first shielded and first affected step.
        altmask = shadow(None)
        if np.array_equal(altmask, shield_mask.numpy()):
            alt = full
        else:
            altout = self.net(feat, belief_logits, env_mask=env_mask,
                              shield_mask=torch.from_numpy(altmask))
            assert torch.equal(altout[3], masked)
            alt = altout[0].argmax(-1).numpy()
        assert h._hyst_state == after
        c = self.c
        block = ~effective.numpy()[np.arange(k), nominal]
        change = full != nominal
        diff = full != alt
        if not c['active'] or (not c['blocked'] and block.any()) or (not c['gate_off'] and diff.any()):
            assert np.array_equal(shadow(probs), shield_mask.numpy())
            c['replay_checks'] += 1
        assert np.all(~block | change)
        brake = diff & (full >= 3) & (full <= 4) & ~((alt >= 3) & (alt <= 4))
        c['active'] += k
        c['blocked'] += int(block.sum())
        c['changed'] += int(change.sum())
        c['kept_but_changed'] += int((change & ~block).sum())
        c['mask_only_diff'] += int((full != masked.masked_fill(~effective,-1e9).argmax(-1).numpy()).sum())
        c['gate_off'] += int(diff.sum())
        c['brake_switch'] += int(brake.sum())
        # Simulator labels are obtained after both commands have been computed.
        near = (self.x[:,5] > .5) | (self.x[:,4].astype(float)*60 <= 22)
        if near.any():
            snap = self.env._last_snapshot
            ids = [aid for aid, flag in zip(self.ids, near) if flag]
            targets = compute_batch_belief_targets(snap, ids, grid_dim=18)
            hidden = targets[:, :12].any(axis=1)
            for tag, mask in [('hidden', hidden), ('other', ~hidden)]:
                c[tag] += int(mask.sum())
                c[tag+'_switch'] += int((diff[near] & mask).sum())
            c['hidden_brake'] += int((brake[near] & hidden).sum())
            event = hidden & brake[near] & np.isin(alt[near], [1,2])
            c['hidden_accel_brake'] += int(event.sum())
            if event.any() and self.example is None:
                j = min(np.flatnonzero(event), key=lambda j:ids[j])
                i = self.ids.index(ids[j])
                self.example = dict(agent=ids[j], t=float(snap.sim_time),
                    speed=float(snap.vehicles[ids[j]].speed),
                    occupied=np.flatnonzero(targets[j]).tolist(), probs=probs[i].tolist(),
                    nominal=int(nominal[i]), full=int(full[i]), without=int(alt[i]),
                    q=masked[i].softmax(-1).tolist(), q_full=scores[i].softmax(-1).tolist(),
                    q_without=altout[0][i].softmax(-1).tolist(),
                    mask=effective[i].tolist(), mask_without=altout[2][i].tolist(),
                    scores=h.region_max_probs(probs[i]), warning=h.tau1_by_region, upper=h.tau0_by_region)
        return out

def run(job):
    if len(job) == 4:
        network, train, start, stop = job
        runs_dir = DEFAULT_RUNS_DIR
    else:
        network, train, start, stop, runs_dir = job
        runs_dir = Path(runs_dir)
    torch.set_num_threads(1)
    cfg = load_config(BASE / 'configs/env' / CONFIG[network])
    path = runs_dir / f'ours_s{train}' / 'best_model.pt'
    digest = sha256(path.read_bytes()).hexdigest()
    env = AVCyclistParallelEnv(cfg, backend='libsumo', control_mode='rl')
    rows, examples = [], []
    try:
        p = _build_policy_for_env(env, policy_name='checkpoint',seed=start,checkpoint_path=path)
        assert not p.stochastic and p.shield.enabled and p.policy.config.shield_ordered_projection
        audit = Replay(p,env)
        for seed in range(start,stop):
            p.reset(seed=seed)
            audit.c, audit.example = Counter(), None
            obs, infos = env.reset(seed=seed)
            while env.agents:
                audit.before(obs,infos)
                actions = p.select_actions(obs,infos)
                obs, rewards, terms, truncs, infos = env.step(actions)
                if all(terms.get(a,False) or truncs.get(a,False) for a in rewards):
                    break
            ep = env.drain_remaining_cyclists().to_dict()
            c = audit.c
            assert c['changed'] == c['blocked'] + c['kept_but_changed']
            assert abs(c['blocked']/c['active'] - p.get_episode_shield_stats()['shield_intervention_rate']) < 1e-10
            key = dict(network=network,train=train,seed=seed,sha256=digest)
            rows.append(dict(**key,**{k:c[k] for k in COLS},
                             check_drac=ep['av_cyclist_max_drac'],check_arrived=ep['av_passing_rate']))
            if audit.example is not None:
                examples.append(dict(**key,**audit.example))
    finally:
        env.close()
    return rows,examples

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=DEFAULT_RUNS_DIR,
                        help='Directory containing trained ours_s<seed>/best_model.pt runs.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                        help='Training seeds to audit (default: 0 1 2).')
    parser.add_argument('--networks', nargs='+', choices=tuple(CONFIG.keys()),
                        default=list(CONFIG.keys()))
    parser.add_argument('--corridor-start', type=int, default=DEFAULT_START['Corridor'])
    parser.add_argument('--loop-start', type=int, default=DEFAULT_START['Loop'])
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--chunk-size', type=int, default=5)
    parser.add_argument('--out-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    starts = {'Corridor': args.corridor_start, 'Loop': args.loop_start}
    if args.smoke:
        for network in args.networks:
            s0 = starts[network]
            print(run((network, args.seeds[0], s0, s0 + 1, str(args.runs_dir))))
    else:
        args.out_dir.mkdir(exist_ok=True, parents=True)
        jobs = []
        for net in args.networks:
            s0 = starts[net]
            for s in range(s0, s0 + args.episodes, args.chunk_size):
                stop = min(s + args.chunk_size, s0 + args.episodes)
                for t in args.seeds:
                    jobs.append((net, t, s, stop, str(args.runs_dir)))
        total_expected = len(args.networks) * len(args.seeds) * args.episodes
        rows, ex = [], []
        start_t = time.monotonic()
        with get_context('spawn').Pool(args.workers) as pool:
            for a, b in pool.imap_unordered(run, jobs):
                rows.extend(a)
                ex.extend(b)
                print(f'{len(rows)}/{total_expected} episodes after {time.monotonic()-start_t:.1f} s', flush=True)
        order = lambda r: (r['network'], r['train'], r['seed'])
        rows.sort(key=order)
        assert len(set(map(order, rows))) == len(rows) == total_expected
        with (args.out_dir / 'mac_replay.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        if ex:
            (args.out_dir / 'mac_example.json').write_text(json.dumps(min(ex, key=order), indent=2) + '\n')
