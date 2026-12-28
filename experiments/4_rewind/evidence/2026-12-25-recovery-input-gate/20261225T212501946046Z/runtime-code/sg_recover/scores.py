"""Frozen-policy failure scores: logpZO (observation) and RND (observation + action).

Ported from FAIL-Detect commit b758e55f7c0c988188f2e4876ffc03ae8a3c30ed:
``UQ_baselines/logpZO/train.py``, ``UQ_baselines/RND/{net,train}.py``,
``UQ_baselines/CFM/net_CFM.py`` and ``UQ_test/eval_load_baseline.py``.

Inputs follow the upstream ``save_data.py`` workspace: ``features`` is the
policy's ``global_cond`` (obs_encoder output for both observation steps,
flattened; 274 values for Can/Square) and ``nactions`` are the full 16-step
chunks in the policy's NORMALIZED action space.

Two upstream details differ from the proposal text and are kept as upstream:
RND is the SUM over the 16 action steps of the per-step L2 distance (not a
squared norm), and logpZO zero-pads the features into rows of 10 values,
with a row count divisible by four, before the 1-D U-Net.

Requires torch and the pinned upstream ``diffusion_policy`` package on
``sys.path``. The simulator-independent core never imports this module.
"""

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from sg_recover.fast_policy import sample_actions

UPSTREAM_COMMIT = 'b758e55f7c0c988188f2e4876ffc03ae8a3c30ed'
ROW_WIDTH = 10          # upstream in_dim for can/square
TIME_SCALE = 100        # upstream CFM U-Net takes integer time steps
DOWN_DIMS = (256, 512, 1024)
BUNDLE_KIND = 'sg_recover_score_models'


def _unet(input_dim, global_cond_dim, cond_predict_scale, down_dims):
    from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
    return ConditionalUnet1D(input_dim=input_dim, local_cond_dim=None, global_cond_dim=global_cond_dim,
                             diffusion_step_embed_dim=128, down_dims=list(down_dims), kernel_size=5,
                             n_groups=8, cond_predict_scale=cond_predict_scale)


def observation_rows(features, width=ROW_WIDTH, multiple=4):
    """Upstream ``adjust_xshape``: zero-pad B x D features to B x L x width, L % multiple == 0."""
    if features.ndim != 2 or not features.shape[1]:
        raise ValueError('Expected B x D observation features')
    rows = multiple*math.ceil(math.ceil(features.shape[1]/width)/multiple)
    padded = F.pad(features, (0, rows*width-features.shape[1]))
    return padded.reshape(len(features), rows, width)


class LogpZO(nn.Module):
    """Flow from observation features to N(0, I); score = ||O + v(O, 0)||^2."""

    def __init__(self, feature_dim, down_dims=DOWN_DIMS):
        super().__init__()
        self.feature_dim = feature_dim
        self.net = _unet(ROW_WIDTH, None, False, down_dims)

    def _check(self, features):
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError(f'Expected B x {self.feature_dim} observation features')

    def loss(self, features):
        self._check(features)
        x0 = observation_rows(features)
        x1 = torch.randn_like(x0)
        t = torch.rand(len(x0), device=x0.device)
        target = x1-x0
        predicted = self.net(x0+t.view(-1, 1, 1)*target, (t*TIME_SCALE).long())
        return (predicted-target).pow(2).mean()

    def forward(self, features):
        self._check(features)
        x = observation_rows(features)
        z = x+self.net(x, torch.zeros(len(x), device=x.device))
        return z.reshape(len(z), -1).pow(2).sum(-1)


class RND(nn.Module):
    """Predictor distils a frozen random target U-Net on demonstration pairs."""

    def __init__(self, action_dim, feature_dim, down_dims=DOWN_DIMS):
        super().__init__()
        self.action_dim, self.feature_dim = action_dim, feature_dim
        self.predictor = _unet(action_dim, feature_dim, True, down_dims)
        self.target = _unet(action_dim, feature_dim, True, down_dims)
        self.target.requires_grad_(False)

    def distances(self, nactions, features):
        if (nactions.ndim != 3 or nactions.shape[2] != self.action_dim or features.ndim != 2
                or features.shape != (len(nactions), self.feature_dim)):
            raise ValueError(f'Expected B x H x {self.action_dim} actions and B x {self.feature_dim} features')
        t = torch.zeros(len(nactions), device=nactions.device)
        predicted = self.predictor(nactions, t, global_cond=features)
        target = self.target(nactions, t, global_cond=features)
        return F.pairwise_distance(predicted, target)  # B x H, same as nn.PairwiseDistance(p=2)

    def loss(self, nactions, features):
        return self.distances(nactions, features).mean()

    def forward(self, nactions, features):
        return self.distances(nactions, features).sum(1)


def build_scores(feature_dim, action_dim, down_dims=DOWN_DIMS, seed=1103):
    """Seeded construction: the random RND target is part of the fitted model."""
    torch.manual_seed(seed)
    return LogpZO(feature_dim, down_dims), RND(action_dim, feature_dim, down_dims)


@torch.no_grad()
def encode_observations(policy, obs):
    """Policy ``global_cond`` exactly as upstream training/prediction builds it (fp32)."""
    nobs = policy.normalizer.normalize(obs)
    steps = policy.n_obs_steps
    batch = len(next(iter(obs.values())))
    flat = {key: value[:, :steps].reshape(-1, *value.shape[2:]) for key, value in nobs.items()}
    return policy.obs_encoder(flat).reshape(batch, -1).float()


def save_bundle(path, logpzo, rnd, identity, config):
    torch.save(dict(kind=BUNDLE_KIND, identity=identity, config=config,
                    logpzo=logpzo.state_dict(), rnd=rnd.state_dict()), path)


def load_bundle(path, policy_checkpoint_sha256, device='cpu'):
    """Refuse score weights fitted on a different frozen policy."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('kind') != BUNDLE_KIND:
        raise ValueError('Not an SG-Recover score bundle')
    if state['identity']['policy_checkpoint_sha256'] != policy_checkpoint_sha256:
        raise ValueError('Score models were fitted on a different policy checkpoint')
    config = state['config']
    logpzo = LogpZO(config['feature_dim'], config['down_dims'])
    rnd = RND(config['action_dim'], config['feature_dim'], config['down_dims'])
    logpzo.load_state_dict(state['logpzo']); rnd.load_state_dict(state['rnd'])
    for model in (logpzo, rnd):
        model.to(device).eval().requires_grad_(False)
    return logpzo, rnd, state['identity']


def policy_settings(config):
    """The settings a policy was tested live with, from its checkpoint's training config.

    Policies trained before notebook 10 have no such entry; their rollouts used
    the upstream 100-step fp32 sampler and robosuite's own scene look.
    """
    if 'sampler_steps' not in config:
        return dict(sampler_steps=100, sample_autocast=False, demonstration_look=False)
    return dict(sampler_steps=int(config['sampler_steps']), sample_autocast=True,
                demonstration_look=bool(config.get('demonstration_look', False)))


class FrozenScoreModels:
    """``engine.Models`` over a frozen policy and its fitted scores.

    ``observation`` is the policy input dict (1 x To x ... tensors on the
    policy device) produced by the live environment adapter. Features are
    recomputed in fp32 so detection matches the fp32 features used for fitting,
    even when sampling runs under autocast. Results for the latest observation
    object are cached, because the engine queries detect/sample/score in turn.

    ``sampler_steps`` has no default: candidates must come from the sampler the
    policy was tested with. ``from_bundle`` takes it from the saved scores.
    """

    def __init__(self, policy, logpzo, rnd, *, sampler_steps, sample_autocast=False):
        if not isinstance(sampler_steps, int) or sampler_steps < 1:
            raise ValueError('sampler_steps must be a positive integer')
        self.policy, self.logpzo, self.rnd = policy, logpzo, rnd
        self.sampler_steps, self.sample_autocast = sampler_steps, sample_autocast
        self._observation = self._features = None

    @classmethod
    def from_bundle(cls, path, policy, policy_checkpoint_sha256):
        """Scores and sampler exactly as recorded; also returns the bundle identity."""
        logpzo, rnd, identity = load_bundle(path, policy_checkpoint_sha256, policy.device)
        settings = identity['policy_settings']
        return cls(policy, logpzo, rnd, sampler_steps=settings['sampler_steps'],
                   sample_autocast=settings['sample_autocast']), identity

    def features(self, observation):
        if observation is not self._observation:
            if len(next(iter(observation.values()))) != 1:
                raise ValueError('Expected a single observation history')
            self._observation, self._features = observation, encode_observations(self.policy, observation)
        return self._features

    @torch.no_grad()
    def sample(self, observation, count, rng):
        if not isinstance(count, int) or count < 1:
            raise ValueError('count must be a positive integer')
        seed = int(rng.integers(2**62))
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        batch = {key: value.expand(count, *value.shape[1:]).contiguous() for key, value in observation.items()}
        device_type = 'cuda' if self.policy.device.type == 'cuda' else 'cpu'
        with torch.autocast(device_type, dtype=torch.float16, enabled=self.sample_autocast and device_type == 'cuda'):
            action = sample_actions(self.policy, batch, self.sampler_steps).float()
        chunks = self.policy.normalizer['action'].normalize(action).float().cpu().numpy()
        if not np.isfinite(chunks).all():
            raise FloatingPointError('Policy produced non-finite actions')
        return chunks

    @torch.no_grad()
    def detect(self, observation):
        return float(self.logpzo(self.features(observation))[0])

    @torch.no_grad()
    def score(self, observation, chunks):
        chunks = np.asarray(chunks, dtype=np.float32)
        if chunks.ndim != 3 or not len(chunks) or not np.isfinite(chunks).all():
            raise ValueError('Expected finite K x H x D normalized chunks')
        features = self.features(observation)
        actions = torch.from_numpy(chunks).to(features.device)
        return self.rnd(actions, features.expand(len(chunks), -1)).cpu().numpy().astype(float)


def auroc(negatives, positives):
    """P(positive > negative) with ties counted half; positives should score higher."""
    negatives, positives = np.asarray(negatives, float), np.asarray(positives, float)
    if not len(negatives) or not len(positives):
        raise ValueError('Both groups must be non-empty')
    values = np.concatenate([negatives, positives])
    order = values.argsort(kind='mergesort'); ranks = np.empty(len(values)); ranks[order] = np.arange(1, len(values)+1)
    for value in np.unique(values):  # average ranks for ties
        tied = values == value
        if tied.sum() > 1: ranks[tied] = ranks[tied].mean()
    positive_ranks = ranks[len(negatives):].sum()
    return float((positive_ranks-len(positives)*(len(positives)+1)/2)/(len(positives)*len(negatives)))
