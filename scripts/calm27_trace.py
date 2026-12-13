"""Reproduce the example selected by calm27_replay.py. No extra sample is added."""
import copy
import csv
from hashlib import sha256
import json
import numpy as np
import torch

from calm27_replay import BASE, OUT, CONFIG, Replay, AVCyclistParallelEnv, _build_policy_for_env
from calm27_replay import load_config, compute_batch_belief_targets


class Trace(Replay):
    def both(self, feat, belief_logits, *, env_mask, shield_mask):
        out = self.net(feat, belief_logits, env_mask=env_mask, shield_mask=shield_mask)
        if self.key['agent'] not in self.ids:
            return out
        i = self.ids.index(self.key['agent'])
        snap = self.env._last_snapshot
        time = snap.sim_time
        if abs(time-self.key['t']) > 4.001:
            return out
        score = torch.sigmoid(belief_logits).numpy()
        h = copy.copy(self.p.shield)
        h._hyst_state = self.mem.copy()
        altmask = h.get_shield_mask(self.x, env_mask.numpy(), agent_ids=self.ids, belief_probs=None)
        alt = self.net(feat, belief_logits, env_mask=env_mask, shield_mask=torch.from_numpy(altmask))
        assert torch.equal(out[3],alt[3])
        # Trace-only check of the contribution of the pre-decision shield memory.
        h._hyst_state = {}
        clear = h.get_shield_mask(self.x, env_mask.numpy(), agent_ids=self.ids, belief_probs=None)
        independent = self.net(feat, belief_logits, env_mask=env_mask, shield_mask=torch.from_numpy(clear))
        assert torch.equal(out[3],independent[3])
        speed = float(snap.vehicles[self.ids[i]].speed)
        region = h.region_max_probs(score[i])
        hidden = compute_batch_belief_targets(snap,[self.ids[i]],grid_dim=18)[0]
        self.points.append(dict(t=round(time,1),speed=speed,visible=sum(self.x[i,j]>0 for j in [11,20,29,38]),
            hidden=int(hidden[:12].any()),front_mid=region['front_mid'],front_near=region['front_near'],
            lateral=region['right_hook_lateral'],upper=h.tau0_by_region['front_mid'],
            nominal=out[1][i].item(),full=out[0][i].argmax().item(),without=alt[0][i].argmax().item(),no_scores_no_memory=independent[0][i].argmax().item()))
        if abs(time-self.key['t']) < .01:
            assert np.allclose(out[0][i].softmax(-1).numpy(), self.key['q_full'])
            assert np.allclose(alt[0][i].softmax(-1).numpy(), self.key['q_without'])
        return out

if __name__ == '__main__':
    torch.set_num_threads(1)
    key=json.loads((OUT/'mac_example.json').read_text())
    path=BASE/f"outputs/runs/exp1208_3seed/ours_s{key['train']}/best_model.pt"
    assert sha256(path.read_bytes()).hexdigest()==key['sha256']
    cfg=load_config(BASE/'configs/env'/CONFIG[key['network']])
    env=AVCyclistParallelEnv(cfg,backend='libsumo',control_mode='rl')
    try:
        pol=_build_policy_for_env(env,policy_name='checkpoint',seed=key['seed'],checkpoint_path=path)
        replay=Trace(pol,env)
        replay.key=key
        replay.points=[]
        pol.reset(seed=key['seed'])
        obs, infos=env.reset(seed=key['seed'])
        while env.agents and env._last_snapshot.sim_time <= key['t']+4.01:
            replay.before(obs,infos)
            actions=pol.select_actions(obs,infos)
            obs,_,_,_,infos=env.step(actions)
        assert any(p['t']==key['t'] for p in replay.points)
        with (OUT/'mac_trace.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=replay.points[0])
            w.writeheader()
            w.writerows(replay.points)
    finally:
        env.close()
