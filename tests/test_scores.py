"""logpZO/RND score models, their Models adapter and fitting script checks.

Needs torch + einops and the pinned upstream source archived with the
initial training report (or SG_RECOVER_UPSTREAM_SOURCE). Skipped otherwise,
so the dependency-light core CI is unaffected.
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get('SG_RECOVER_UPSTREAM_SOURCE',
                               ROOT/'experiments/2_can_policy/evidence/2026-12-16-kaggle-initial-training-complete/upstream-source'))
AVAILABLE = (importlib.util.find_spec('torch') is not None and importlib.util.find_spec('einops') is not None
             and (UPSTREAM/'diffusion_policy/model/diffusion/conditional_unet1d.py').is_file())
if AVAILABLE:
    sys.path.insert(0, str(UPSTREAM))
    import torch
    from sg_recover import scores
    from sg_recover.fast_policy import sample_actions
    SMALL = (16, 32, 64)  # upstream architecture, reduced widths for CPU tests


def upstream_adjust_xshape(x, in_dim):
    """Verbatim logic of FAIL-Detect UQ_baselines/data_loader.adjust_xshape."""
    total_dim = x.shape[1]
    remain_dim = total_dim % in_dim
    if remain_dim > 0:
        pad = in_dim - remain_dim
        total_dim += pad
        x = torch.cat([x, torch.zeros(x.shape[0], pad, device=x.device)], dim=1)
    reshaped_dim = total_dim // in_dim
    if reshaped_dim % 4 != 0:
        extra_pad = (4 - (reshaped_dim % 4)) * in_dim
        x = torch.cat([x, torch.zeros(x.shape[0], extra_pad, device=x.device)], dim=1)
    return x.reshape(x.shape[0], -1, in_dim)


class FakeNormalizer:
    """Affine normalizer with the LinearNormalizer call shapes the code uses."""
    class Field:
        def __init__(self, scale): self.scale = scale
        def normalize(self, x): return x*self.scale
        def unnormalize(self, x): return x/self.scale
    def __init__(self): self.fields = {'action': self.Field(.5), 'image': self.Field(2.), 'pos': self.Field(3.)}
    def __getitem__(self, key): return self.fields[key]
    def normalize(self, obs): return {k: self.fields[k].normalize(v) for k, v in obs.items()}


class FakePolicy:
    n_obs_steps, horizon, action_dim = 2, 16, 10
    device = torch.device('cpu') if AVAILABLE else None

    def __init__(self):
        self.normalizer = FakeNormalizer(); self.encoded = self.model_calls = 0
        self.noise_scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=100))

    def obs_encoder(self, flat):
        self.encoded += 1
        return torch.cat([flat['image'].flatten(1).mean(1, keepdim=True).repeat(1, 4), flat['pos']], 1)

    def model(self, trajectory, time, global_cond):
        self.model_calls += 1
        return .1*trajectory


def observation(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {'image': torch.rand(1, 2, 3, 4, 4, generator=generator), 'pos': torch.rand(1, 2, 3, generator=generator)}


@unittest.skipUnless(AVAILABLE, 'torch/einops or pinned upstream source unavailable')
class ScoreModelTests(unittest.TestCase):
    def test_rows_match_upstream_padding(self):
        for dim in (274, 7, 40, 41):
            x = torch.randn(3, dim)
            torch.testing.assert_close(scores.observation_rows(x), upstream_adjust_xshape(x, 10))
        self.assertEqual(scores.observation_rows(torch.randn(2, 274)).shape, (2, 28, 10))

    def test_logpzo_score_is_squared_norm_after_one_step(self):
        torch.manual_seed(0)
        model = scores.LogpZO(274, SMALL).eval()
        features = torch.randn(5, 274)
        with torch.no_grad():
            x = upstream_adjust_xshape(features, 10)
            expected = (x+model.net(x, torch.zeros(5))).reshape(5, -1).pow(2).sum(-1)
            torch.testing.assert_close(model(features), expected)
        with self.assertRaises(ValueError): model(torch.randn(5, 273))

    def test_rnd_matches_upstream_reduction_and_freezes_target(self):
        torch.manual_seed(0)
        model = scores.RND(10, 274, SMALL)
        actions, features = torch.randn(4, 16, 10), torch.randn(4, 274)
        with torch.no_grad():
            t = torch.zeros(4)
            per_step = torch.nn.PairwiseDistance(p=2)(model.predictor(actions, t, global_cond=features),
                                                      model.target(actions, t, global_cond=features))
            self.assertEqual(per_step.shape, (4, 16))
            torch.testing.assert_close(model(actions, features), per_step.sum(1))
        target = {k: v.clone() for k, v in model.target.state_dict().items()}
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        model.loss(actions, features).backward(); optimizer.step()
        self.assertTrue(all(torch.equal(v, model.target.state_dict()[k]) for k, v in target.items()))
        self.assertTrue(all(p.grad is None for p in model.target.parameters()))
        with self.assertRaises(ValueError): model(actions, torch.randn(3, 274))

    def test_short_fit_reduces_both_losses(self):
        logpzo, rnd = scores.build_scores(274, 10, SMALL, seed=3)
        # Structured data (offset + small noise) gives both objectives something to learn.
        generator = torch.Generator().manual_seed(2)
        features = 2+.1*torch.randn(64, 274, generator=generator)
        actions = torch.linspace(-1, 1, 16).view(1, 16, 1).repeat(64, 1, 10)+.05*torch.randn(64, 16, 10, generator=generator)
        for model, inputs in ((logpzo, (features,)), (rnd, (actions, features))):
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            torch.manual_seed(1); before = float(model.loss(*inputs).detach())
            for _ in range(40):
                optimizer.zero_grad(); model.loss(*inputs).backward(); optimizer.step()
            torch.manual_seed(1); after = float(model.loss(*inputs).detach())
            self.assertLess(after, before*.8, type(model).__name__)

    def test_seeded_build_and_bundle_roundtrip(self):
        a, b = scores.build_scores(274, 10, SMALL, seed=7), scores.build_scores(274, 10, SMALL, seed=7)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a[1].target.state_dict().values(), b[1].target.state_dict().values())))
        logpzo, rnd = a
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'score-models.pt'
            scores.save_bundle(path, logpzo, rnd, dict(policy_checkpoint_sha256='abc'),
                               dict(feature_dim=274, action_dim=10, down_dims=list(SMALL)))
            loaded_logpzo, loaded_rnd, identity = scores.load_bundle(path, 'abc')
            features, actions = torch.randn(3, 274), torch.randn(3, 16, 10)
            with torch.no_grad():
                torch.testing.assert_close(loaded_logpzo(features), logpzo.eval()(features))
                torch.testing.assert_close(loaded_rnd(actions, features), rnd.eval()(actions, features))
            self.assertFalse(any(p.requires_grad for p in loaded_rnd.parameters()))
            with self.assertRaisesRegex(ValueError, 'different policy'):
                scores.load_bundle(path, 'other')

    def test_models_adapter_contract(self):
        policy = FakePolicy()
        features = scores.encode_observations(policy, observation())
        logpzo, rnd = (m.eval() for m in scores.build_scores(features.shape[1], 10, SMALL, seed=0))
        policy.encoded = 0
        with self.assertRaises(TypeError): scores.FrozenScoreModels(policy, logpzo, rnd)  # never guess the sampler
        with self.assertRaises(ValueError): scores.FrozenScoreModels(policy, logpzo, rnd, sampler_steps=0)
        models = scores.FrozenScoreModels(policy, logpzo, rnd, sampler_steps=20)
        obs = observation()
        chunks = models.sample(obs, 8, np.random.default_rng(5))
        self.assertEqual(policy.model_calls, 20)
        # Same candidates as the live tests' sampler, in normalized coordinates.
        torch.manual_seed(int(np.random.default_rng(5).integers(2**62)))
        expected = sample_actions(policy, {k: v.expand(8, *v.shape[1:]) for k, v in obs.items()}, 20)
        np.testing.assert_allclose(chunks, policy.normalizer['action'].normalize(expected).numpy(), rtol=1e-6)
        policy.encoded = 0
        self.assertEqual(chunks.shape, (8, 16, 10)); self.assertEqual(chunks.dtype, np.float32)
        np.testing.assert_array_equal(chunks, models.sample(obs, 8, np.random.default_rng(5)))
        self.assertFalse(np.array_equal(chunks, models.sample(obs, 8, np.random.default_rng(6))))
        policy.encoded = 0  # sampling encodes separately, as in the live tests
        self.assertIsInstance(models.detect(obs), float)
        values = models.score(obs, chunks)
        self.assertEqual(values.shape, (8,)); self.assertTrue(np.isfinite(values).all())
        self.assertEqual(policy.encoded, 1)  # detect + score reuse one encoding
        models.detect(observation(1)); self.assertEqual(policy.encoded, 2)
        with self.assertRaises(ValueError): models.score(obs, chunks[0])
        with self.assertRaises(ValueError): models.sample(obs, 0, np.random.default_rng())
        # Candidate scores are independent of batch composition.
        np.testing.assert_allclose(models.score(obs, chunks[:3]), values[:3], rtol=1e-5, atol=1e-6)

    def test_policy_settings_travel_with_the_bundle(self):
        fast = scores.policy_settings(dict(sampler_steps=20, demonstration_look=True, batch_size=64))
        self.assertEqual(fast, dict(sampler_steps=20, sample_autocast=True, demonstration_look=True))
        self.assertEqual(scores.policy_settings(dict(batch_size=8)),
                         dict(sampler_steps=100, sample_autocast=False, demonstration_look=False))
        policy = FakePolicy(); features = scores.encode_observations(policy, observation())
        logpzo, rnd = scores.build_scores(features.shape[1], 10, SMALL, seed=0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'score-models.pt'
            scores.save_bundle(path, logpzo, rnd, dict(policy_checkpoint_sha256='abc', policy_settings=fast),
                               dict(feature_dim=features.shape[1], action_dim=10, down_dims=list(SMALL)))
            models, identity = scores.FrozenScoreModels.from_bundle(path, policy, 'abc')
            self.assertEqual((models.sampler_steps, models.sample_autocast), (20, True))
            self.assertTrue(identity['policy_settings']['demonstration_look'])
            with self.assertRaisesRegex(ValueError, 'different policy'):
                scores.FrozenScoreModels.from_bundle(path, policy, 'other')

    def test_auroc(self):
        self.assertEqual(scores.auroc([0, 1], [2, 3]), 1.0)
        self.assertEqual(scores.auroc([2, 3], [0, 1]), 0.0)
        self.assertEqual(scores.auroc([1, 1], [1, 1]), 0.5)
        self.assertAlmostEqual(scores.auroc([0, 2], [1, 3]), .75)

    def test_fitting_script_rejects_wrong_policy_identity(self):
        sys.path.insert(0, str(ROOT/'scripts'))
        from train_score_models import verify_policy
        from sg_recover.training_records import file_sha256
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = {'policy/best.pt': b'weights', 'data/can/ph/image_abs.hdf5': b'hdf5',
                     'data/splits/can.json': b'{}', 'source/source-manifest.json': b'{}'}
            for name, data in files.items():
                (root/name).parent.mkdir(parents=True, exist_ok=True); (root/name).write_bytes(data)
            identity = dict(task='can', source_data_sha256=file_sha256(root/'data/can/ph/image_abs.hdf5'),
                            split_sha256=file_sha256(root/'data/splits/can.json'),
                            source_manifest_sha256=file_sha256(root/'source/source-manifest.json'))
            record = dict(kind='ema_policy_weights', sha256=file_sha256(root/'policy/best.pt'), identity=identity)
            (root/'policy/checkpoints.json').write_text(json.dumps(dict(best=record)))
            args = (root/'data', root/'policy', root/'source')
            self.assertEqual(verify_policy(*args, 'can'), record)
            with self.assertRaises(ValueError): verify_policy(*args, 'square')
            (root/'policy/best.pt').write_bytes(b'other weights')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'): verify_policy(*args, 'can')


class ScoreNotebookTests(unittest.TestCase):
    def setUp(self):
        notebook = json.loads((ROOT/'experiments/3_scores/notebooks/09_fit_score_models.ipynb').read_text(encoding='utf-8'))
        self.sources = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']

    def test_notebook_embeds_current_code_and_parses(self):
        for source in self.sources: ast.parse(source)
        setup = next(s for s in self.sources if s.startswith('EXPECTED_SOURCE ='))
        embedded = next(ast.literal_eval(n.value) for n in ast.parse(setup).body
                        if isinstance(n, ast.Assign) and n.targets[0].id == 'EMBEDDED')
        self.assertIn('sg_recover/fast_policy.py', embedded)
        for name, text in embedded.items():
            if name.endswith('__init__.py'): continue
            path = ROOT/('src' if name.startswith('sg_recover/') else 'scripts')/name
            self.assertEqual(path.read_text(encoding='utf-8'), text, 'Rebuild notebook 09: '+name)

    def test_only_the_frozen_policy_is_selected(self):
        source = self.sources[0]
        frozen = next(ast.literal_eval(n.value.keywords[0].value) for n in ast.parse(source).body
                      if isinstance(n, ast.Assign) and n.targets[0].id == 'FROZEN_POLICIES')
        for attached, expected in (({'sg-08': 'a'*64, 'sg-10': frozen}, 'sg-10'), ({'sg-08': 'a'*64}, None)):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder); (root/'working').mkdir(); (root/'input/data').mkdir(parents=True)
                (root/'input/data/manifest.json').write_text(json.dumps(
                    dict(kind='selective_official_demonstration_preparation', status='prepared')))
                for name, digest in attached.items():
                    task = root/'input'/name/'artifacts/can'; task.mkdir(parents=True); (task/'best.pt').touch()
                    (task/'checkpoints.json').write_text(json.dumps(dict(best=dict(sha256=digest))))
                lines = [line for line in source.replace('/kaggle', root.as_posix()).splitlines()
                         if not line.startswith('print(command(')]
                scope = dict(print=lambda *a, **k: None)
                if expected is None:
                    with self.assertRaisesRegex(RuntimeError, 'not attached'): exec('\n'.join(lines), scope)
                else:
                    exec('\n'.join(lines), scope)
                    self.assertEqual(scope['policy_dirs'], {'can': root/'input'/expected/'artifacts/can'})


if __name__ == '__main__':
    unittest.main()
