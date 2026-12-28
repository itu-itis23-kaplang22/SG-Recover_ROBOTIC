"""Fast Can training: cached data, sampler, EMA, selection, live loop and replay mapping.

Tests against the real upstream policy need torch, robomimic and diffusers and
are skipped elsewhere (CI has none of them).
"""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get('SG_RECOVER_UPSTREAM_SOURCE', ROOT/'experiments/2_can_policy/evidence/2026-12-18-can-extension-complete/upstream-source'))
HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('h5py') is not None
HAS_POLICY = HAS_TORCH and all(importlib.util.find_spec(n) for n in ('robomimic', 'diffusers', 'zarr', 'omegaconf')) and UPSTREAM.is_dir()

from sg_recover.live_rollout import joint_layout, modern_joint_name, recorded_joint_positions, replay_actions, run_can_episode
from sg_recover.training_data import RGB_KEYS, encode_actions

if HAS_TORCH:
    import h5py
    import torch
    from sg_recover.fast_policy import FastEMA, FrameCache, integrate, sample_actions, flow_errors, stage_rate
    from sg_recover.training_data import DemonstrationWindows

MODEL = '''<mujoco><worldbody><geom name="floor"/>
<body name="base"><body name="l1"><joint name="robot0_joint1" type="hinge"/>
 <body name="hand"><body name="f1"><joint name="gripper0_finger_joint1" type="slide"/></body></body></body></body>
<body name="can"><joint name="Can_joint0" type="free"/></body><body name="b"><freejoint name="Milk_joint0"/></body>
</worldbody></mujoco>'''


class ReplayMappingTests(unittest.TestCase):
    def test_layout_follows_mujoco_depth_first_order(self):
        layout, positions, velocities = joint_layout(MODEL)
        self.assertEqual(list(layout), ['robot0_joint1', 'gripper0_finger_joint1', 'Can_joint0', 'Milk_joint0'])
        self.assertEqual((positions, velocities, layout['Can_joint0']), (16, 14, slice(2, 9)))

    def test_recorded_state_is_split_by_name_and_size_checked(self):
        state = np.arange(31.)
        self.assertEqual(recorded_joint_positions(MODEL, state)['Can_joint0'].tolist(), list(range(3, 10)))
        with self.assertRaises(ValueError): recorded_joint_positions(MODEL, state[:-1])

    def test_gripper_rename(self):
        self.assertEqual(modern_joint_name('gripper0_finger_joint1'), 'gripper0_right_finger_joint1')
        self.assertEqual(modern_joint_name('gripper0_right_finger_joint1'), 'gripper0_right_finger_joint1')
        self.assertEqual(modern_joint_name('robot0_joint1'), 'robot0_joint1')


class FakeScene:
    """Hand moves to the command; the can follows once the gripper closes."""
    def __init__(self, success_step=None):
        self.success_step, self.count, self.rendered, self.actions = success_step, 0, [], []
        self.hand, self.can, self.held = np.zeros(3), np.zeros(3), False
    def observe(self, images=True):
        value = dict(robot0_eef_pos=self.hand.copy(), robot0_eef_quat=np.array([0, 0, 0, 1.]), robot0_gripper_qpos=np.zeros(2))
        if images:
            self.rendered.append(self.count)
            value.update({k: np.full((84, 84, 3), self.count, np.uint8) for k in RGB_KEYS})
        return value
    def reset(self): return self.observe()
    def step(self, action):
        self.count += 1; self.actions.append(action); self.held = action[6] > 0
        self.hand = np.asarray(action[:3], float)
        if self.held: self.can = self.hand.copy()
        return 0., False
    def can_position(self): return self.can
    def grasped(self): return self.held
    def success(self): return self.success_step is not None and self.count >= self.success_step


def chunk_to(height, gripper):
    action = np.zeros((16, 7)); action[:, 2] = height; action[:, 6] = gripper
    return encode_actions(action)


class LiveLoopTests(unittest.TestCase):
    def test_policy_sees_the_last_two_frames_before_each_replan(self):
        scene, seen = FakeScene(), []
        def predict(batch): seen.append(batch); return chunk_to(0, -1)
        record, rows = run_can_episode(scene, predict, max_steps=20)
        self.assertEqual(scene.rendered, [0, 7, 8, 15, 16])
        frames = [np.round(b[RGB_KEYS[0]].reshape(2, -1)[:, 0]*255).tolist() for b in seen]
        self.assertEqual(frames, [[0, 0], [7, 8], [15, 16]])
        self.assertEqual((record['control_steps'], record['termination'], len(rows)), (20, 'step_budget', 20))
        self.assertFalse(record['grasped'] or record['lifted'] or record['success'])

    def test_grasp_lift_and_success_are_recorded_and_stop_the_episode(self):
        plans = iter([chunk_to(0, 1), chunk_to(.1, 1)])
        record, _ = run_can_episode(FakeScene(success_step=11), lambda batch: next(plans), max_steps=400)
        self.assertEqual((record['first_grasp_step'], record['first_lift_step'], record['control_steps'], record['termination']), (1, 9, 11, 'success'))

    def test_invalid_prediction_is_rejected(self):
        with self.assertRaises(ValueError): run_can_episode(FakeScene(), lambda batch: np.zeros((8, 10)), max_steps=8)

    def test_replay_reports_success_and_tracking(self):
        actions = np.zeros((6, 7)); actions[:, 2] = .1; actions[:, 6] = 1
        eef = np.zeros((6, 3)); eef[:, 2] = .1
        result = replay_actions(FakeScene(success_step=4), actions, eef)
        self.assertEqual((result['success'], result['lifted'], result['steps'], result['maximum_eef_error_m']), (True, True, 4, 0.))


@unittest.skipUnless(HAS_TORCH, 'needs torch and h5py')
class FastTrainingTests(unittest.TestCase):
    def dataset(self, root):
        rng = np.random.default_rng(0); path = root/'can/ph/image_abs.hdf5'; path.parent.mkdir(parents=True); (root/'splits').mkdir()
        (root/'splits/can.json').write_text(json.dumps(dict(fit=['demo_2', 'demo_0'], validation=['demo_1'])))
        with h5py.File(path, 'w') as file:
            for i, length in enumerate((20, 11, 17)):
                group = file.create_group(f'data/demo_{i}'); group['actions'] = rng.normal(size=(length, 7)).astype(np.float32)
                for key in RGB_KEYS: group['obs/'+key] = rng.integers(0, 256, (length, 84, 84, 3), np.uint8)
                for key, width in (('robot0_eef_pos', 3), ('robot0_eef_quat', 4), ('robot0_gripper_qpos', 2)):
                    group['obs/'+key] = rng.normal(size=(length, width))

    def test_cached_batches_equal_the_original_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            self.dataset(Path(folder))
            for partition in ('fit', 'validation'):
                original = DemonstrationWindows(folder, 'can', partition); cached = FrameCache(folder, 'can', partition, 'cpu')
                self.assertEqual(len(original), len(cached)); batch = cached.batch(torch.arange(len(cached)))
                for i in range(len(original)):
                    sample = original[i]
                    np.testing.assert_array_equal(np.asarray(sample['action']), batch['action'][i].numpy())
                    for key, value in sample['obs'].items():
                        np.testing.assert_allclose(np.asarray(value), batch['obs'][key][i].numpy(), rtol=0, atol=1e-7, err_msg=key)

    def test_schedule_warms_up_and_reaches_zero(self):
        self.assertAlmostEqual(stage_rate(0, 1., 10, 0), .1)
        self.assertAlmostEqual(stage_rate(10, 1., 10, 0), 1.)
        self.assertAlmostEqual(stage_rate(99, 1., 10, .5), .5)
        self.assertAlmostEqual(stage_rate(99, 1., 10, 1.7), 0.)

    def test_euler_grid_and_direction(self):
        times = []
        def model(x, t, global_cond): times.append(int(t[0])); return torch.ones_like(x)
        result = integrate(model, torch.zeros(2, 16, 10), None, 4)
        self.assertEqual(times, [100, 75, 50, 25]); self.assertTrue(torch.allclose(result, -torch.ones(2, 16, 10)))
        with self.assertRaises(ValueError): integrate(model, torch.zeros(1, 16, 10), None, 0)

    def test_ema_matches_upstream(self):
        path = UPSTREAM/'diffusion_policy/model/diffusion/ema_model.py'
        if not path.is_file(): self.skipTest('upstream source absent')
        spec = importlib.util.spec_from_file_location('upstream_ema', path); module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        torch.manual_seed(0); model = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.Linear(4, 3)); model[1].bias.requires_grad_(False)
        reference = module.EMAModel(copy.deepcopy(model), update_after_step=0, inv_gamma=1., power=.75, min_value=0., max_value=.9999)
        fast = FastEMA(model, copy.deepcopy(model))
        for _ in range(30):
            with torch.no_grad():
                for p in model.parameters():
                    if p.requires_grad: p.add_(torch.randn_like(p))
            reference.step(model); fast.step()
        for a, b in zip(reference.averaged_model.parameters(), fast.averaged_model.parameters()):
            self.assertTrue(torch.allclose(a, b, atol=1e-6))


@unittest.skipUnless(HAS_POLICY, 'needs torch, robomimic, diffusers and the archived upstream source')
class RealPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(UPSTREAM))
        from omegaconf import OmegaConf
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
        from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
        from diffusion_policy.policy.flow_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
        config = OmegaConf.load(UPSTREAM/'diffusion_policy/configs_robomimic/image_can_ph_visual_flow_policy_cnn.yaml')
        values = OmegaConf.to_container(config, resolve=True)['policy']; values.pop('_target_')
        scheduler = values.pop('noise_scheduler'); scheduler.pop('_target_'); values['down_dims'] = [16, 32, 64]
        torch.manual_seed(1); cls.policy = DiffusionUnetHybridImagePolicy(noise_scheduler=DDPMScheduler(**scheduler), **values)
        normalizer = LinearNormalizer()
        for key, width in ((RGB_KEYS[0], 1), (RGB_KEYS[1], 1), ('robot0_eef_pos', 3), ('robot0_eef_quat', 4), ('robot0_gripper_qpos', 2), ('action', 10)):
            scale = torch.full((width,), 2.)
            normalizer[key] = SingleFieldLinearNormalizer.create_manual(scale, torch.full((width,), -.5), {k: torch.zeros(width) for k in ('min', 'max', 'mean', 'std')})
        cls.policy.set_normalizer(normalizer); cls.policy.eval()
        cls.obs = {k: torch.rand(2, 2, 3, 84, 84) for k in RGB_KEYS}
        cls.obs.update(robot0_eef_pos=torch.rand(2, 2, 3), robot0_eef_quat=torch.rand(2, 2, 4), robot0_gripper_qpos=torch.rand(2, 2, 2))

    def test_sampler_equals_upstream_prediction(self):
        torch.manual_seed(5); expected = self.policy.predict_action(self.obs)['action_pred'].detach()
        torch.manual_seed(5); actual = sample_actions(self.policy, self.obs, self.policy.num_inference_steps)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-4), float((expected-actual).abs().max()))

    def test_validation_error_equals_upstream_loss(self):
        batch = dict(obs=self.obs, action=torch.rand(2, 16, 10))
        with torch.no_grad():
            torch.manual_seed(6); expected = self.policy.compute_loss(batch)
            torch.manual_seed(6); noise = torch.randn(2, 16, 10); stamp = torch.rand(2)
            self.assertAlmostEqual(float(expected), float(flow_errors(self.policy, batch, noise, stamp).mean()), places=5)


@unittest.skipUnless(HAS_TORCH, 'the trainer imports torch')
class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT/'scripts'))
        import train_can_fast
        cls.module = train_can_fast

    def test_errors_count_as_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            base = dict(status='completed', success=True, lifted=True, grasped=True, minimum_reach_m=.01)
            for seed, changes in ((1, {}), (2, dict(status='error', success=False, lifted=False, grasped=False, minimum_reach_m=None))):
                (Path(folder)/f'seed-{seed}.json').write_text(json.dumps(dict(base, **changes)))
            self.assertEqual(self.module.summarize_live(Path(folder), [1, 2]),
                             dict(episodes=2, errors=1, successes=1, lifted=1, grasped=1, median_reach_m=.01))

    def test_success_outranks_lifting(self):
        row = lambda s, l, g: dict(successes=s, lifted=l, grasped=g, median_reach_m=0.)
        self.assertGreater(self.module.live_rank(row(1, 1, 1)), self.module.live_rank(row(0, 9, 9)))
        self.assertGreater(self.module.live_rank(row(0, 1, 1)), self.module.live_rank(row(0, 0, 9)))

    def test_seed_groups_are_separate_from_the_protocol(self):
        config = self.module.DEFAULT_CONFIG; used = set(config['selection_seeds']) | set(config['confirmation_seeds'])
        self.assertFalse(set(config['selection_seeds']) & set(config['confirmation_seeds']))
        self.assertTrue(all(10000 <= seed < 20000 for seed in used))  # calibration 20000+, evaluation 50000+


@unittest.skipUnless(HAS_TORCH, 'the trainer imports torch')
class SkippedUpdateTests(unittest.TestCase):
    """fp16 overflow makes GradScaler skip an update; no counter may treat it as learning."""
    def trainer(self, scaler):
        sys.path.insert(0, str(ROOT/'scripts'))
        import train_can_fast
        self.module = train_can_fast; trainer = object.__new__(train_can_fast.FastTrainer)
        weight = torch.nn.Parameter(torch.ones(3)); trainer.weight = weight; trainer.bad = False
        class Policy(torch.nn.Module):
            def compute_loss(self, batch): return (weight*(float('inf') if trainer.bad else 1.)).sum()
        class Data:
            def __len__(self): return 64
            def batch(self, indices): return None
        model = torch.nn.Module(); model.weight = weight
        trainer.policy, trainer.fit, trainer.parameters, trainer.scaler = Policy(), Data(), [weight], scaler
        trainer.ema = FastEMA(model, copy.deepcopy(model)); trainer.optimizer = torch.optim.AdamW([weight], lr=.1)
        trainer.config = dict(learning_rate=.1, warmup_steps=1, gradient_clip=1., batch_size=8, train_hours=1., max_epochs=10)
        trainer.device = torch.device('cpu'); trainer.started = self.module.time.monotonic()
        trainer.parent_step, trainer.previous_epochs, trainer.stage_step, trainer.batches = 3500, 1.6, 0, 0
        trainer.skipped = trainer.consecutive_skips = 0
        return trainer

    def check(self, scaler):
        trainer = self.trainer(scaler); self.assertIsNotNone(trainer.update([0]))
        weights, average = trainer.weight.detach().clone(), trainer.ema.averaged_model.weight.clone()
        trainer.bad = True; self.assertIsNone(trainer.update([0]))
        self.assertEqual((trainer.step, trainer.stage_step, trainer.batches, trainer.skipped, trainer.ema.optimization_step), (3501, 1, 2, 1, 1))
        self.assertAlmostEqual(trainer.total_epochs(), 1.6+8/64)
        self.assertTrue(torch.equal(weights, trainer.weight) and torch.equal(average, trainer.ema.averaged_model.weight))
        trainer.bad = False; self.assertIsNotNone(trainer.update([0])); self.assertEqual((trainer.step, trainer.consecutive_skips), (3502, 0))
        trainer.bad = True
        with self.assertRaises(FloatingPointError):
            for _ in range(self.module.MAX_CONSECUTIVE_SKIPS): trainer.update([0])

    def test_with_gradient_scaling(self): self.check(torch.amp.GradScaler('cpu', init_scale=1024.))
    def test_without_gradient_scaling(self): self.check(torch.amp.GradScaler('cpu', enabled=False))


class GateTests(unittest.TestCase):
    def test_smoke_report_requires_every_check(self):
        sys.path.insert(0, str(ROOT/'scripts'))
        from smoke_report import assess
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            def put(name, value):
                path = root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))
            self.assertFalse(any(assess(root, 16, 8)['checks'].values()))  # nothing ran
            put('replay/summary.json', dict(verdict='simulator_usable', valid=10, successes=6, replays=10))
            put('first/summary.json', dict(status='completed_stage', applied_updates=50, skipped_updates=1, final_step=3550, fit_windows=17470))
            put('first/can/checkpoints.json', dict(last=dict(step=3550, sha256='abc', save_seconds=30)))
            (root/'first/can/training.csv').write_text('peak_gpu_gib,samples_per_second\n9.5,100\n')
            put('first/can/live/start/seed-1.json', dict(status='completed', wall_seconds=60))
            good = dict(status='completed_stage', parent_step=3550, resumed_optimizer=True, identity=dict(parent_checkpoint_sha256='abc'))
            put('resumed/summary.json', good); result = assess(root, 16, 8)
            self.assertTrue(result['passed'], result); self.assertAlmostEqual(result['passes_over_data_in_planned_run'], 100*3600*8/17470)
            self.assertFalse(assess(root, 10, 8)['checks']['memory'])
            put('resumed/summary.json', dict(good, resumed_optimizer=False)); self.assertFalse(assess(root, 16, 8)['checks']['checkpoint_reload'])
            put('resumed/summary.json', good); put('replay/summary.json', dict(verdict='inconclusive'))
            self.assertFalse(assess(root, 16, 8)['passed'])

    @unittest.skipUnless(HAS_TORCH, 'the replay script imports torch')
    def test_replay_verdicts(self):
        sys.path.insert(0, str(ROOT/'scripts'))
        from replay_demonstrations import summarize
        row = lambda valid, success, status='completed': dict(valid=valid, success=success, lifted=success, status=status)
        verdict = lambda rows: summarize(rows)['verdict']
        self.assertEqual(verdict([]), 'inconclusive')
        self.assertEqual(verdict([row(False, False, 'error')]*10), 'inconclusive')
        self.assertEqual(verdict([row(True, False)]*10), 'simulator_mismatch')
        self.assertEqual(verdict([row(True, True)]+[row(True, False)]*9), 'simulator_usable')

    def test_only_a_usable_simulator_starts_the_long_run_and_a_report_is_always_saved(self):
        notebook = json.loads((ROOT/'experiments/2_can_policy/notebooks/10_train_can_fast.ipynb').read_text(encoding='utf-8'))
        sources = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        replay, run = (next(s for s in sources if text in s) for text in ("'replay-gate.json'", 'def train('))
        for verdict, code, expected in (('simulator_usable', 0, ['training']), ('inconclusive', 0, []), ('simulator_mismatch', 0, []), ('simulator_usable', 1, [])):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder); (root/'replay').mkdir(); (root/'replay/summary.json').write_text(json.dumps(dict(verdict=verdict))); started = []
                def stream(arguments, log):
                    if log == 'replay.log': return code
                    started.append(log.removesuffix('.log')); self.assertEqual(arguments[arguments.index('--parent')+1], root/'weights'); return 0
                scope = dict(json=json, stream=stream, run_root=root, code_root=root, source_root=root, dataset=root, starting_weights=root/'weights', temporary=root,
                             python='python', gpus=2, SMOKE_TEST=False, REPLAY_DEMONSTRATIONS=10, CONFIG=dict(train_hours=8.), print=lambda *a, **k: None)
                exec(replay, scope); exec(run, scope)
                self.assertEqual(started, expected, (verdict, code)); self.assertTrue((root/'replay-gate.json').is_file())
        self.assertIn('ZipFile', sources[-1])


class NotebookTests(unittest.TestCase):
    def test_notebook_embeds_current_code_and_parses(self):
        notebook = json.loads((ROOT/'experiments/2_can_policy/notebooks/10_train_can_fast.ipynb').read_text(encoding='utf-8'))
        sources = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        for source in sources: ast.parse(source)
        setup = next(s for s in sources if s.startswith('UPSTREAM_MANIFEST ='))
        embedded = next(ast.literal_eval(n.value) for n in ast.parse(setup).body
                        if isinstance(n, ast.Assign) and n.targets[0].id == 'EMBEDDED')
        for name, text in embedded.items():
            if name.endswith('__init__.py'): continue
            path = ROOT/('src' if name.startswith('sg_recover/') else 'scripts')/name
            self.assertEqual(path.read_text(encoding='utf-8'), text, 'Rebuild notebook 10: '+name)
        self.assertIn('robosuite==1.5.1', setup)

    def test_no_cell_overwrites_a_value_set_by_an_earlier_cell(self):
        # The first Kaggle smoke test failed because the setup cell reused the name of the weights folder.
        def assigned(node):
            if isinstance(node, (ast.FunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)): return set()
            own = {node.id} if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) else set()
            return own.union(*(assigned(child) for child in ast.iter_child_nodes(node)))
        notebook = json.loads((ROOT/'experiments/2_can_policy/notebooks/10_train_can_fast.ipynb').read_text(encoding='utf-8'))
        seen = set()
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code': continue
            names = assigned(ast.parse(''.join(cell['source'])))
            self.assertLessEqual(names & seen, {'path', 'data'}, 'Only throwaway loop names may be reused')
            seen |= names
        self.assertIn('starting_weights', seen)


if __name__ == '__main__':
    unittest.main()
