"""Fast building blocks for the unchanged upstream flow policy: data, EMA, schedule, sampler.

Nothing here changes the policy architecture, loss, normalizer or window
definition. It removes per-sample HDF5 reads, per-tensor Python loops and the
log-density calculation that action sampling does not need.
"""
import math

import h5py
import numpy as np
import torch

from sg_recover.training_data import DemonstrationWindows, LOWDIM_SHAPES, RGB_KEYS, encode_actions


class FrameCache:
    """All frames of one partition on one device; same windows as DemonstrationWindows.

    Images stay uint8 (about 0.8 GB for the 160 Can fit trajectories) and are
    converted per batch, so a batch needs no disk access or host copy.
    """
    def __init__(self, dataset, task, partition, device):
        view = DemonstrationWindows(dataset, task, partition)
        self.partition, self.trajectories, self.windows = partition, view.split[partition], view.indices
        self.device = torch.device(device)
        images = {key: [] for key in RGB_KEYS}; lowdim = {key: [] for key in LOWDIM_SHAPES}
        actions, first, total = [], {}, 0
        with h5py.File(view.path, 'r') as file:
            for demo in self.trajectories:
                trajectory = file['data'][demo]; length = len(trajectory['actions'])
                first[demo] = total; total += length
                actions.append(encode_actions(trajectory['actions'][:]))
                for key in RGB_KEYS:
                    frames = trajectory['obs'][key][:]
                    if frames.dtype != np.uint8 or frames.shape != (length, 84, 84, 3):
                        raise ValueError(f'Unexpected image dtype/shape: {demo}/{key}')
                    images[key].append(np.moveaxis(frames, -1, 1))
                for key, shape in LOWDIM_SHAPES.items():
                    value = trajectory['obs'][key][:].astype(np.float32)
                    if value.shape != (length, *shape) or not np.isfinite(value).all():
                        raise ValueError(f'Invalid observation: {demo}/{key}')
                    lowdim[key].append(value)
        rows = [first[demo]+np.clip(np.arange(start, start+16), 0, length-1) for demo, start, length in self.windows]
        self.rows = torch.from_numpy(np.stack(rows)).to(self.device)
        self.images = {key: torch.from_numpy(np.concatenate(value)).to(self.device) for key, value in images.items()}
        self.lowdim = {key: torch.from_numpy(np.concatenate(value)).to(self.device) for key, value in lowdim.items()}
        self.actions = torch.from_numpy(np.concatenate(actions)).to(self.device)

    def __len__(self):
        return len(self.windows)

    def batch(self, indices):
        rows = self.rows[torch.as_tensor(indices, device=self.device)]
        obs = {key: value[rows[:, :2]].float().div_(255) for key, value in self.images.items()}
        obs.update({key: value[rows[:, :2]] for key, value in self.lowdim.items()})
        return dict(obs=obs, action=self.actions[rows])


def build_policy(source, task, ema_state, device):
    """Pinned upstream policy with the given EMA weights and their stored normalizer."""
    from omegaconf import OmegaConf
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    from diffusion_policy.policy.flow_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
    path = source/f'diffusion_policy/configs_robomimic/image_{task}_ph_visual_flow_policy_cnn.yaml'
    specification = OmegaConf.to_container(OmegaConf.load(path), resolve=True)['policy']
    specification.pop('_target_')
    scheduler = specification.pop('noise_scheduler'); scheduler.pop('_target_')
    policy = DiffusionUnetHybridImagePolicy(noise_scheduler=DDPMScheduler(**scheduler), **specification)
    load_weights(policy, ema_state, device)
    policy.task = task
    return policy


def load_weights(policy, state, device):
    policy.load_state_dict(state)
    # The upstream normalizer loader creates new CPU parameters: move AFTER loading.
    policy.to(device)
    policy.normalizer.requires_grad_(False)
    device = torch.device(device)
    misplaced = [name for name, value in [*policy.named_parameters(), *policy.named_buffers()] if value.device != device]
    if misplaced:
        raise RuntimeError('Tensors left on the wrong device: '+str(misplaced[:8]))


class FastEMA:
    """Upstream EMAModel(power=.75, max_value=.9999) with one fused update per step."""
    def __init__(self, model, averaged_model, power=.75, max_value=.9999):
        self.averaged_model = averaged_model.eval().requires_grad_(False)
        pairs = [(p, a) for p, a in zip(model.parameters(), averaged_model.parameters()) if p.requires_grad]
        self.source, self.average = [p for p, _ in pairs], [a for _, a in pairs]
        self.power, self.max_value, self.optimization_step, self.decay = power, max_value, 0, 0.

    @torch.no_grad()
    def step(self):
        step = max(0, self.optimization_step-1)
        self.decay = 0. if step <= 0 else min(1-(1+step)**-self.power, self.max_value)
        torch._foreach_lerp_(self.average, self.source, 1-self.decay)
        self.optimization_step += 1


def stage_rate(step, base, warmup, progress):
    """Linear warmup, then cosine decay over the fraction of the stage already used."""
    return base*min(1., (step+1)/max(1, warmup))*.5*(1+math.cos(math.pi*min(1., max(0., progress))))


def flow_errors(policy, batch, noise, stamp):
    """Per-sample flow MSE for given noise/time; same objective as compute_loss."""
    obs = policy.normalizer.normalize(batch['obs'])
    action = policy.normalizer['action'].normalize(batch['action'])
    features = policy.obs_encoder({k: v.reshape(-1, *v.shape[2:]) for k, v in obs.items()}).reshape(len(action), -1)
    target = noise-action
    predicted = policy.model(action+stamp[:, None, None]*target, (stamp*100).long(), global_cond=features)
    return (predicted.float()-target.float()).square().mean((1, 2))


@torch.no_grad()
def sample_actions(policy, obs, steps):
    """predict_action()['action_pred'] without the unused log-density pass.

    With steps == policy.num_inference_steps the integration is the upstream
    one; upstream also evaluates the network a second time per step only to
    estimate a density. Fewer steps use a coarser Euler grid.
    """
    nobs = policy.normalizer.normalize(obs)
    count = len(next(iter(nobs.values())))
    features = policy.obs_encoder({k: v[:, :policy.n_obs_steps].reshape(-1, *v.shape[2:])
                                   for k, v in nobs.items()}).reshape(count, -1)
    trajectory = torch.randn((count, policy.horizon, policy.action_dim), device=features.device, dtype=torch.float32)
    trajectory = integrate(policy.model, trajectory, features, steps, policy.noise_scheduler.config.num_train_timesteps)
    return policy.normalizer['action'].unnormalize(trajectory.float())


def integrate(model, trajectory, features, steps, train_steps=100):
    if not isinstance(steps, int) or steps < 1:
        raise ValueError('Use a positive number of integration steps')
    times = (torch.linspace(1, 0, steps+1, device=trajectory.device)*train_steps).long()
    for time in times[:-1]:
        velocity = model(trajectory, time*torch.ones(len(trajectory), device=trajectory.device), global_cond=features)
        trajectory = trajectory-velocity/steps
    return trajectory
