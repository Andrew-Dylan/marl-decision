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
import time
import numpy as np
import torch

from calm27_decision_audit import intervene
from calm27_replay import BASE, CONFIG, OUT, AVCyclistParallelEnv, _build_policy_for_env, load_config

ARMS = ('ours', 'mask_only', 'no_gate', 'wo_belief')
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
    def __init__(self, policy):
        self.counter = Counter()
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
    network, arm, train, start, stop = job
    torch.set_num_threads(1)
    cfg = load_config(BASE/'configs/env'/CONFIG[network])
    model = 'wo_belief' if arm=='wo_belief' else 'ours'
    checkpoint = BASE/f'outputs/runs/exp1208_3seed/{model}_s{train}/best_model.pt'
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    env = AVCyclistParallelEnv(cfg,backend='libsumo',control_mode='rl')
    rows = []
    try:
        pol = _build_policy_for_env(env,policy_name='checkpoint',seed=start,checkpoint_path=checkpoint)
        assert not pol.stochastic and pol.shield.enabled
        if arm in ('no_gate','mask_only'):
            intervene(pol,arm)
        if arm=='ours':
            assert pol.policy.config.shield_ordered_projection
            audit = Measure(pol)
        for seed in range(start,stop):
            pol.reset(seed=seed)
            if arm=='ours':
                audit.counter.clear()
            obs,info = env.reset(seed=seed)
            while env.agents:
                actions = pol.select_actions(obs,info)
                obs,_,_,_,info = env.step(actions)
            ep = env.drain_remaining_cyclists().to_dict()
            collisions = ep['collision_pair_counts']
            r = dict(network=network,method=arm,train=train,seed=seed,sha256=digest,
                     collision=int(collisions['av_cyclist']>0),motor=collisions['av_av']+collisions['av_hdv'],
                     drac=ep['av_cyclist_max_drac'],arrived=ep['av_passing_rate'],timeout=int(ep['av_timeout']),
                     gridlock=int(ep['gridlock']),pet=int(ep['av_cyclist_pet_risk_occurred']),
                     jerk=ep['av_mean_abs_jerk'],drain=ep['drain_handed_over_av_cyclist'])
            if arm=='ours':
                c = audit.counter
                assert c['missed']==c['higher']+c['lower']+c['lateral']==c['changed']-c['blocked']
                assert c['missed']==c['strict']+c['tie']+c['fallback']
                assert c['blocked']/c['active']==pol.get_episode_shield_stats()['shield_intervention_rate']
                r.update(c)
            rows.append(r)
    finally:
        env.close()
    return rows


def write_csv(name, fields, rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:row.get(k,0) for k in fields})


def save(rows):
    by_key=lambda r:(r['network'],int(r['train']),int(r['seed']))
    full = sorted([r for r in rows if r['method']=='ours'],key=by_key)
    with (OUT/'mac_replay.csv').open() as f:
        prior={by_key(r):r for r in csv.DictReader(f)}
    assert len(full)==len(prior)==len(set(map(by_key,full)))==600
    for r in full:
        ref=prior[by_key(r)]
        assert ref['sha256']==r['sha256']
        for k in ('active','changed','blocked','mask_only_diff'):
            assert int(ref[k])==r[k], (k,r,ref)
        for k in ('drac','arrived'):
            assert float(ref['check_'+k])==r[k],(k,r,ref)
    for fn in ('corridor','variants'):
        with (BASE/f'output/mac_audit/{fn}_3000.csv').open() as f:
            for r in csv.DictReader(f):
                if r['method'] in ARMS[1:]:
                    rows.append(dict(r,network='Corridor'))
    assert len(rows)==len({(*by_key(r),r['method']) for r in rows})==2400
    write_csv('paired_episodes.csv',['network',*KEYS],sorted(rows,key=lambda r:(r['method'],by_key(r))))
    changes=sorted({k for r in full for k in r if k.startswith('from_')})
    write_csv('projection_changes.csv',['network','train','seed','sha256',*DETAIL,*changes],full)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    jobs=[(n,m,t,s,s+5) for s in range(3000,3100,5) for n,m in
          [('Corridor','ours')]+[('Loop',m) for m in ARMS] for t in (1000,1001,1002)]
    if args.smoke:
        for n,m,t,s,_ in jobs[:15:3]:
            print(evaluate((n,m,t,s,s+1)))
    else:
        start=time.monotonic()
        rows=[]
        with get_context('spawn').Pool(args.workers) as pool:
            for batch in pool.imap_unordered(evaluate,jobs):
                rows.extend(batch)
                print(f'{len(rows)}/1500 in {time.monotonic()-start:.1f} s',flush=True)
        save(rows)
