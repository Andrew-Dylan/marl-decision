"""Reproduce the first-minibatch hidden state mismatch at an actual worker cut."""
from pathlib import Path
import numpy as np
import torch

from run_baseline import AVCyclistParallelEnv, CheckpointPolicy, load_config
from marl_decision.algos.buffer import RolloutBuffer

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def probe():
    torch.set_num_threads(1)
    cfg = load_config(ROOT / 'configs/env/utbm_hard_v2.yaml')
    env = AVCyclistParallelEnv(cfg, backend='libsumo', control_mode='rl')
    try:
        pol = CheckpointPolicy.from_path(
            ROOT / 'outputs/runs/exp1208_3seed/ours_s1000/best_model.pt')
        pol.configure_env(env)
        pol.reset(seed=2098)
        obs, infos = env.reset(seed=2098)
        for _ in range(256):
            obs, _, _, _, infos = env.step(pol.select_actions(obs, infos))
        ids = [aid for aid in obs if infos[aid]['active']]
        buf = RolloutBuffer(rollout_steps=1, num_agents=len(ids), obs_dim=92, state_dim=228,
                            num_actions=7, rnn_hidden_dim=128)
        buf.set_size(1)
        buf.episode_ids[0], buf.step_ids[0] = 1, 256
        buf.pre_step_active[0] = True
        buf.obs[0] = np.stack([obs[a] for a in ids])
        buf.rnn_states[0] = torch.stack([pol._rnn_states[a] for a in ids]).numpy()
        buf.env_action_mask[0] = np.stack([infos[a]['action_mask'] for a in ids])
        net = pol.policy
        x, h = torch.from_numpy(buf.obs[0]), torch.from_numpy(buf.rnn_states[0])
        f, _, b, _ = net.encode_actor_step(x, h)
        masks = pol.shield.get_shield_mask(buf.obs[0], buf.env_action_mask[0],
                                           belief_probs=torch.sigmoid(b).numpy(), agent_ids=ids)
        logits, _, eff, _ = net.logits_from_features(f, b, env_mask=torch.from_numpy(buf.env_action_mask[0]),
                                                     shield_mask=torch.from_numpy(masks))
        buf.effective_mask[0] = eff.numpy()
        buf.actions[0] = logits.argmax(-1).numpy()
        buf.logprobs[0] = logits.log_softmax(-1).max(-1).values.numpy()
        mb = next(buf.iter_sequence_minibatches(seq_len=16, burn_in=4, num_minibatches=1,
                                                 rng=np.random.default_rng(42)))
        # Match shuffled sequences to their original agent by unique observation.
        ix = [np.flatnonzero(np.all(buf.obs[0] == z.numpy(), axis=1)).item() for z in mb['obs'][:,0]]
        for name, state in [('as sampled', mb['init_rnn']), ('stored state', h[ix])]:
            seq = net.forward_actor_seq(mb['obs'], state, eff_mask_seq=mb['eff_masks'],
                                        env_mask_seq=mb['env_masks'], burn_in_obs=mb['burn_in_obs'],
                                        burn_in_valid=mb['burn_in_valid'])[0]
            lp = seq[:,0].log_softmax(-1).gather(1,mb['actions'][:, :1]).squeeze(1)
            ratio = (lp-mb['old_logprobs'][:,0]).exp()
            print(name, 'agents', len(ids), 'max |h|', float(state.abs().max()),
                  'min ratio', float(ratio.min()), 'max ratio', float(ratio.max()))
            if name == 'stored state':
                assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5)
    finally:
        env.close()


if __name__ == '__main__':
    probe()
