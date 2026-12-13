"""Measure changes in the requested acceleration and extend closed-loop ablations.

Run from the repository root with the simulation environment active. Requires the
frozen checkpoints, configs, prior Corridor arms and the archived audit sample.
This program never trains. The new Full runs annotate the previous 600 runs and
do not add any independent traffic seeds.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import sys
import time
import numpy as np
import torch

_BASE = Path(__file__).resolve().parents[1]
for _p in (_BASE, _BASE / 'src', _BASE / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from calm27_decision_audit import intervene
from calm27_replay import (
    BASE,
    CONFIG,
    DEFAULT_RUNS_DIR,
    DEFAULT_START,
    OUT,
    AVCyclistParallelEnv,
    _build_policy_for_env,
    load_config,
)

ARMS = ('ours', 'mask_only', 'conditional_proj', 'no_gate', 'wo_belief')
DEFAULT_PAIRED_ARMS = ('ours', 'mask_only', 'conditional_proj')
ACCEL = np.array([0., 2., 2.5, -1., -3.5])  # lateral commands treated separately
KEYS = ['method','train','seed','sha256','collision','motor','drac','arrived',
        'timeout','gridlock','pet','jerk','drain']
DETAIL = ['active','blocked','changed','missed','higher','lower','lateral','brake_to_throttle',
          'keep_to_throttle','brake_to_keep','mask_only_diff','mask_missed','strict','tie','fallback']


def allocate(q, allowed):
    """Independent recipient-based implementation in double precision."""
    inflow = np.zeros_like(q)
    for source, destinations in enumerate(((3,4), (0,3,4), (1,0,3,4), (4,), (), (0,3,4), (0,3,4))):
        pending = ~allowed[:,source]
        for j in destinations:
            ok = pending & allowed[:,j]
            inflow[ok,j] += q[ok,source]
            pending &= ~allowed[:,j]
    return inflow


class Measure:
    def __init__(self, policy, *, expect_zero_missed: bool = False):
        self.counter = Counter()
        self.expect_zero_missed = bool(expect_zero_missed)
        self.original = policy.policy.logits_from_features
        policy.policy.logits_from_features = self.record

    def record(self, *args, **kwargs):
        out = self.original(*args, **kwargs)
        projected, first, feasible, before = out
        orig, mask = first.numpy(), feasible.numpy()
        action = projected.argmax(-1).numpy()
        idx = np.arange(len(orig))
        blocked = ~mask[idx,orig]
        changed = action != orig
        missed = ~blocked & changed
        simple = before.masked_fill(~feasible,-1e9).argmax(-1).numpy()
        assert mask[idx,action].all() and (changed | ~blocked).all()
        assert np.array_equal(simple != orig, blocked)
        if self.expect_zero_missed:
            assert not missed.any(), "Conditional projection must never flip an admissible nominal action!"
        c = self.counter
        c['active'] += len(idx)
        for key, cond in (('blocked',blocked),('changed',changed),('missed',missed),
                          ('mask_only_diff',action != simple),('mask_missed',~blocked & (simple != orig))):
            c[key] += int(cond.sum())
        if missed.any():
            a,b = orig[missed],action[missed]
            dest = mask[missed]
            q = before[missed].double().softmax(-1).numpy()
            r = allocate(q,dest)
            survivor = q*dest+r
            k = np.arange(len(a))
            total = survivor.sum(axis=1)
            valid = total>1.e-8
            c['fallback'] += int((~valid).sum())
            advantage = (r[k,b]-r[k,a])-(q[k,a]-q[k,b])
            assert (advantage[valid] >= -2.e-7).all()
            assert np.allclose((survivor[valid]/total[valid,None]),
                               projected[missed].softmax(-1).numpy()[valid],atol=6.e-7,rtol=3.e-6)
            c['strict'] += int((valid & (advantage>2.e-7)).sum())
            c['tie'] += int((valid & (advantage<=2.e-7)).sum())
            long = (a<5)&(b<5)
            c['lateral'] += int((~long).sum())
            diff = ACCEL[b[long]]-ACCEL[a[long]]
            c['higher'] += int((diff>0).sum())
            c['lower'] += int((diff<0).sum())
            c['brake_to_throttle'] += int(((a>=3)&(a<=4)&((b==1)|(b==2))).sum())
            c['brake_to_keep'] += int(((a>=3)&(a<=4)&(b==0)).sum())
            c['keep_to_throttle'] += int(((a==0)&((b==1)|(b==2))).sum())
            c.update('from_%s_to_%s' % (i,j) for i,j in zip(a,b))
        return out


def evaluate(job):
    if len(job) == 5:
        network, arm, train, start, stop = job
        runs_dir = DEFAULT_RUNS_DIR
    else:
        network, arm, train, start, stop, runs_dir = job
        runs_dir = Path(runs_dir)
    torch.set_num_threads(1)
    cfg = load_config(BASE / 'configs/env' / CONFIG[network])
    model = 'wo_belief' if arm == 'wo_belief' else 'ours'
    checkpoint = runs_dir / f'{model}_s{train}' / 'best_model.pt'
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    env = AVCyclistParallelEnv(cfg, backend='libsumo', control_mode='rl')
    rows = []
    try:
        pol = _build_policy_for_env(env, policy_name='checkpoint', seed=start, checkpoint_path=checkpoint)
        assert not pol.stochastic and pol.shield.enabled
        if arm in ('no_gate', 'mask_only', 'conditional_proj'):
            intervene(pol, arm)
        audit = None
        if arm == 'ours':
            assert pol.policy.config.shield_ordered_projection
            audit = Measure(pol, expect_zero_missed=False)
        elif arm == 'conditional_proj':
            audit = Measure(pol, expect_zero_missed=True)
        for seed in range(start, stop):
            pol.reset(seed=seed)
            if audit is not None:
                audit.counter.clear()
            obs, info = env.reset(seed=seed)
            while env.agents:
                actions = pol.select_actions(obs, info)
                obs, _, _, _, info = env.step(actions)
            ep = env.drain_remaining_cyclists().to_dict()
            collisions = ep['collision_pair_counts']
            r = dict(network=network, method=arm, train=train, seed=seed, sha256=digest,
                     collision=int(collisions['av_cyclist'] > 0), motor=collisions['av_av'] + collisions['av_hdv'],
                     drac=ep['av_cyclist_max_drac'], arrived=ep['av_passing_rate'], timeout=int(ep['av_timeout']),
                     gridlock=int(ep['gridlock']), pet=int(ep['av_cyclist_pet_risk_occurred']),
                     jerk=ep['av_mean_abs_jerk'], drain=ep['drain_handed_over_av_cyclist'])
            if audit is not None:
                c = audit.counter
                assert c['missed'] == c['higher'] + c['lower'] + c['lateral'] == c['changed'] - c['blocked']
                assert c['missed'] == c['strict'] + c['tie'] + c['fallback']
                assert abs(c['blocked'] / c['active'] - pol.get_episode_shield_stats()['shield_intervention_rate']) < 1e-10
                if arm == 'conditional_proj':
                    assert c['missed'] == 0
                r.update(c)
            rows.append(r)
    finally:
        env.close()
    return rows


def write_csv(out_dir: Path, name: str, fields, rows) -> None:
    with (out_dir / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, 0) for k in fields})


def format_paired_summary(rows) -> str:
    """Format a compact Markdown table summarizing paired closed-loop results by (network, method)."""
    lines = [
        "| Network | Method | Episodes | CycC (%) | Motor (ev) | CycDRAC | PET<1.5s (%) | Arrived (%) | TO (%) | GL (%) | Jerk | Blocked (%) | Changed (%) | Missed/Chg (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = sorted({(r['network'], r['method']) for r in rows})
    for net, meth in groups:
        sub = [r for r in rows if r['network'] == net and r['method'] == meth]
        n = len(sub)
        cycc = 100.0 * np.mean([r['collision'] for r in sub])
        motor = int(sum(r['motor'] for r in sub))
        drac = float(np.mean([r['drac'] for r in sub]))
        pet = 100.0 * np.mean([r['pet'] for r in sub])
        arr = 100.0 * np.mean([r['arrived'] for r in sub])
        to = 100.0 * np.mean([r['timeout'] for r in sub])
        gl = 100.0 * np.mean([r['gridlock'] for r in sub])
        jerk = float(np.mean([r['jerk'] for r in sub]))
        active = sum(int(r.get('active', 0)) for r in sub)
        blocked = sum(int(r.get('blocked', 0)) for r in sub)
        changed = sum(int(r.get('changed', 0)) for r in sub)
        missed = sum(int(r.get('missed', 0)) for r in sub)
        blk_s = f"{100.0 * blocked / active:.2f}" if active > 0 else "—"
        chg_s = f"{100.0 * changed / active:.2f}" if active > 0 else "—"
        mis_s = f"{100.0 * missed / changed:.2f}" if changed > 0 else ("0.00" if active > 0 else "—")
        lines.append(
            f"| {net} | {meth} | {n} | {cycc:.2f} | {motor} | {drac:.2f} | {pet:.2f} | "
            f"{arr:.2f} | {to:.2f} | {gl:.2f} | {jerk:.3f} | {blk_s} | {chg_s} | {mis_s} |"
        )
    return "\n".join(lines) + "\n"


def save(rows, *, out_dir: Path = OUT) -> None:
    out_dir.mkdir(exist_ok=True, parents=True)
    by_key = lambda r: (r['network'], int(r['train']), int(r['seed']))
    full = sorted([r for r in rows if r['method'] == 'ours'], key=by_key)
    replay_csv = out_dir / 'mac_replay.csv'
    if full and replay_csv.is_file():
        with replay_csv.open() as f:
            prior = {by_key(r): r for r in csv.DictReader(f)}
        if set(map(by_key, full)) == set(prior.keys()):
            for r in full:
                ref = prior[by_key(r)]
                assert ref['sha256'] == r['sha256']
                for k in ('active', 'changed', 'blocked', 'mask_only_diff'):
                    assert int(ref[k]) == r[k], (k, r, ref)
                for k in ('drac', 'arrived'):
                    assert abs(float(ref['check_' + k]) - r[k]) < 1e-9, (k, r, ref)

    assert len(rows) == len({(*by_key(r), r['method']) for r in rows})
    write_csv(out_dir, 'paired_episodes.csv', ['network', *KEYS], sorted(rows, key=lambda r: (r['method'], by_key(r))))
    measured = sorted([r for r in rows if r['method'] in ('ours', 'conditional_proj')], key=lambda r: (r['method'], by_key(r)))
    if measured:
        changes = sorted({k for r in measured for k in r if k.startswith('from_')})
        write_csv(out_dir, 'projection_changes.csv', ['network', 'method', 'train', 'seed', 'sha256', *DETAIL, *changes], measured)
    summary_md = format_paired_summary(rows)
    (out_dir / 'paired_summary.md').write_text(summary_md, encoding='utf-8')
    print("\n" + summary_md)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=DEFAULT_RUNS_DIR,
                        help='Directory containing trained ours_s<seed>/best_model.pt runs.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                        help='Training seeds to evaluate (default: 0 1 2).')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(DEFAULT_PAIRED_ARMS),
                        help='Paired projection arms (default: ours mask_only conditional_proj).')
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
    jobs = []
    for net in args.networks:
        s0 = starts[net]
        for s in range(s0, s0 + args.episodes, args.chunk_size):
            stop = min(s + args.chunk_size, s0 + args.episodes)
            for arm in args.arms:
                for t in args.seeds:
                    jobs.append((net, arm, t, s, stop, str(args.runs_dir)))
    if args.smoke:
        for net in args.networks:
            s0 = starts[net]
            for arm in args.arms:
                print(evaluate((net, arm, args.seeds[0], s0, s0 + 1, str(args.runs_dir))))
    else:
        total_expected = len(args.networks) * len(args.arms) * len(args.seeds) * args.episodes
        start_t = time.monotonic()
        rows = []
        with get_context('spawn').Pool(args.workers) as pool:
            for batch in pool.imap_unordered(evaluate, jobs):
                rows.extend(batch)
                print(f'{len(rows)}/{total_expected} in {time.monotonic()-start_t:.1f} s', flush=True)
        save(rows, out_dir=args.out_dir)
