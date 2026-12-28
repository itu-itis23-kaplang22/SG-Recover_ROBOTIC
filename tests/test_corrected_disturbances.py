import ast
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from sg_recover.calibration import Band
from sg_recover.corrected_disturbances import CorrectedCanScene, CorrectedDisturbances
from sg_recover.corrected_records import make_protocol
from sg_recover.engine import Config, Method, run_episode
from sg_recover.extended_records import jobs, summarize
from sg_recover.live_recovery import LiveRecoveryEnvironment
from sg_recover.training_data import encode_actions
from test_disturbances import FakeScene

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/notebook_builders'))
COMMAND = np.array([.1, 0, 1, 0, 0, 0, 1.])


class HoldingScene(FakeScene):
    """Reports the can as held from step ``held_from`` until the gripper has been told to open for six steps."""
    def __init__(self, held_from):
        super().__init__(); self.held_from = held_from; self.opened = 0
    def step(self, action):
        self.opened += action[6] < 0
        return super().step(action)
    def grasped(self): return self.n >= self.held_from and self.opened < 6


def run(condition, held_from, steps=90, config=None):
    raw = HoldingScene(held_from); scene = CorrectedCanScene(raw, condition, config); scene.reset()
    for _ in range(steps): scene.step(COMMAND)
    return raw, scene, [i for i, a in enumerate(raw.commands) if a[6] < 0]


class CorrectedDisturbanceTests(unittest.TestCase):
    def test_can_moves_once_before_the_grasp(self):
        raw, scene, _ = run('object_displacement', 36)
        self.assertEqual([(e['kind'], e['cumulative_step']) for e in scene.events], [('one_time_object_displacement', 24)])
        np.testing.assert_allclose(raw.qpos[:3], [.1, -.16, .86]); self.assertEqual(raw.mutations, 1)
        self.assertEqual(len(scene.applied_events()), 1)

    def test_held_can_is_never_moved_and_the_skip_is_not_counted_as_applied(self):
        raw, scene, _ = run('object_displacement', 20)
        self.assertEqual([e['kind'] for e in scene.events], ['object_displacement_skipped_can_held'])
        self.assertEqual(raw.mutations, 0); self.assertEqual(scene.applied_events(), [])

    def test_gripper_opens_for_eight_steps_once_and_only_with_the_can_held(self):
        for held_from, start in ((36, 48), (48, 48), (57, 57)):
            raw, scene, opened = run('gripper_open', held_from)
            self.assertEqual(opened, list(range(start, start+8)))
            self.assertEqual([(e['kind'], e['cumulative_step']) for e in scene.events], [('gripper_fault_begin', start), ('gripper_fault_end', start+8)])
            self.assertFalse(scene.events[1]['can_still_held'])
            for action in raw.commands: np.testing.assert_array_equal(action[:6], COMMAND[:6])
        _, scene, opened = run('gripper_open', 10**6)
        self.assertEqual((opened, scene.events), ([], []))

    def test_a_new_episode_starts_the_fault_again(self):
        raw, scene, _ = run('gripper_open', 36); raw.n = raw.opened = 0; raw.commands.clear(); scene.reset()
        for _ in range(60): scene.step(COMMAND)
        self.assertEqual([i for i, a in enumerate(raw.commands) if a[6] < 0], list(range(48, 56)))

    def test_gripper_fault_happens_once_on_the_physical_clock_across_a_rewind(self):
        raw = HoldingScene(0); scene = CorrectedCanScene(raw, 'gripper_open', CorrectedDisturbances(gripper_earliest=18))
        def factory(seed, condition): scene.reset(); return scene
        class Models:
            calls = 0
            def detect(self, observation): self.calls += 1; return 2. if self.calls == 3 else 0.
            def sample(self, observation, count, rng): return np.tile(encode_actions([.1, 0, 1., 0, 0, 0, 1.]), (count, 16, 1))
            def score(self, observation, chunks): return np.zeros(len(chunks))
        adapter = LiveRecoveryEnvironment(factory, lambda x: x, bounds=[[-1, -1, .5], [1, 1, 2]], budget=80)
        result = run_episode(adapter, Models(), Band(np.zeros(80), np.ones(80), 1., .05), Method.BLIND, 1, config=Config(budget=80))
        self.assertEqual((result.steps, result.rewind_steps), (80, 30))
        self.assertEqual([i for i, a in enumerate(raw.commands) if a[6] < 0], list(range(18, 26)))  # inside the rewind of steps 16-45

    def test_other_conditions_are_unchanged_and_bad_settings_are_rejected(self):
        raw, scene, opened = run('nominal', 36); self.assertEqual((scene.events, opened, raw.mutations), ([], [], 0))
        raw = FakeScene(); CorrectedCanScene(raw, 'camera_shift').reset(); np.testing.assert_allclose(raw.cam_pos[0], [1, 2, 1.6])
        raw = FakeScene(); CorrectedCanScene(raw, 'initial_pose_shift').reset(); np.testing.assert_allclose(raw.qpos[:3], [.14, -.2, .86])
        for bad in (dict(object_onset=-1), dict(gripper_earliest=-1), dict(gripper_duration=0), dict(camera_up=0.)):
            with self.assertRaises(ValueError): CorrectedDisturbances(**bad)


class CorrectedPlanTests(unittest.TestCase):
    def test_plans(self):
        repair, main = make_protocol(), make_protocol(mode='main', seeds_per_condition=50)
        self.assertEqual((repair['conditions'], repair['seeds']), (['object_displacement', 'gripper_open'], list(range(50000, 50005))))
        self.assertEqual(len(jobs(repair))*len(repair['methods']), 70); self.assertEqual(len(jobs(main))*len(main['methods']), 1750)
        self.assertFalse(set(main['seeds']) & (set(range(20000, 20320)) | set(range(50000, 50100)) | set(range(52000, 52050)) | set(range(60000, 60003))))
        self.assertEqual(json.loads(json.dumps(repair)), repair)
        analysis = summarize(repair, []); self.assertEqual(analysis['planned'], 70)
        self.assertEqual({r['family_size'] for r in analysis['contrasts'] if r['family'] == 'primary_perturbed'}, {6})
        ablations = make_protocol(mode='ablations')
        self.assertEqual((len(ablations['methods']), len(ablations['conditions']), ablations['seeds'][0]), (12, 5, 60000))
        self.assertEqual(ablations['disturbances'], repair['disturbances']); self.assertEqual(ablations['disturbances']['object_onset'], 24)
        parts = [make_protocol(mode='main', seeds_per_condition=10, first_start=k)['seeds'] for k in range(0, 50, 10)]
        self.assertEqual(sum(parts, []), main['seeds'])
        followup = make_protocol(mode='followup', seeds_per_condition=15, first_start=35)
        self.assertEqual(len(jobs(followup))*len(followup['methods']), 180); self.assertEqual(followup['seeds'], main['seeds'][35:])
        self.assertEqual({m: main['variants'][m] for m in followup['methods']}, followup['variants']); self.assertEqual(followup['disturbances'], main['disturbances'])
        self.assertTrue(followup['open_empty_gripper']); self.assertFalse(any('open_empty_gripper' in p for p in (repair, main, ablations)))
        self.assertEqual(summarize(followup, [])['planned'], 180)
        for bad in (dict(mode='other'), dict(workers=0), dict(workers=13), dict(first_start=-1)):
            with self.assertRaises(ValueError): make_protocol(**bad)

    def test_notebook_matches_the_sources_and_archives_missing_inputs(self):
        from build_corrected_notebook import build_runner
        runner = (ROOT/'scripts/run_can_corrected.py').read_text(encoding='utf-8')
        self.assertEqual(runner, build_runner()); ast.parse(runner)
        self.assertNotIn('DisturbedCanScene', runner)
        notebook = json.loads((ROOT/'experiments/5_comparison/notebooks/20_can_corrected_disturbances.ipynb').read_text(encoding='utf-8'))
        codes = [c['source'] for c in notebook['cells'] if c['cell_type'] == 'code']
        for code in codes: ast.parse(code); self.assertNotIn('extended-experiments', code); self.assertNotIn('run_can_extended', code)
        embedded = next(ast.literal_eval(n.value) for n in ast.parse(codes[2]).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'EMBEDDED')
        self.assertEqual(embedded['run_can_corrected.py'], runner)
        for name in ('corrected_disturbances', 'corrected_records', 'extended_records', 'comparison_records', 'disturbances', 'engine', 'live_recovery', 'gripper_release'):
            self.assertEqual(embedded[f'sg_recover/{name}.py'], (ROOT/f'src/sg_recover/{name}.py').read_text(encoding='utf-8'), name)
        display = types.ModuleType('IPython.display'); display.display = lambda *a, **k: None; display.FileLink = str
        ipython = types.ModuleType('IPython'); ipython.display = display; before = Path.cwd()
        for mode in ('repair', 'main', 'ablations', 'followup'):
            with tempfile.TemporaryDirectory() as temporary:
                try:
                    work, inputs, scope = Path(temporary)/'work', Path(temporary)/'inputs', {}; work.mkdir(); inputs.mkdir()
                    with patch.dict(sys.modules, {'IPython': ipython, 'IPython.display': display}), contextlib.redirect_stdout(io.StringIO()), \
                            patch('subprocess.run', side_effect=AssertionError('No setup without inputs')):
                        exec(codes[0], scope); self.assertEqual((scope['IN_COLAB'], scope['INPUT_ROOT']), (False, '/kaggle/input'))
                        scope['INPUT_ROOT'] = str(inputs)
                        code = codes[1].replace("MODE = 'main' if IN_COLAB else 'repair'", f"MODE = '{mode}'", 1)
                        exec(code.replace("'/kaggle/working'", repr(str(work))), scope)
                        plan = scope['protocol']
                        self.assertEqual(plan, make_protocol(mode=mode, seeds_per_condition=len(plan['seeds']), max_hours=plan['max_hours'], first_start=plan['first_start'],
                                                             workers=plan['workers'], source_hashes=plan['source_hashes']))
                        self.assertEqual(len(jobs(plan))*len(plan['methods']), dict(repair=70, main=1750, ablations=300, followup=180)[mode]); self.assertEqual(plan['workers'], 4)
                        for code in codes[2:-1]: exec(code, scope)
                    with ZipFile(work/'sg-recover-corrected-disturbances-report.zip') as archive:
                        self.assertIn('runtime-code/run_can_corrected.py', archive.namelist()); self.assertIn('setup-error.json', archive.namelist())
                finally: os.chdir(before)


    def test_colab_cell_waits_for_the_token_and_writes_outside_the_read_only_input_folder(self):
        notebook = json.loads((ROOT/'experiments/5_comparison/notebooks/20_can_corrected_disturbances.ipynb').read_text(encoding='utf-8'))
        codes = [c['source'] for c in notebook['cells'] if c['cell_type'] == 'code']
        self.assertEqual(sum(code.count("'/kaggle/input'") for code in codes), 1)  # only the Kaggle default of INPUT_ROOT
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); downloaded = root/'downloaded'; downloaded.mkdir(); (downloaded/'x.txt').write_text('x')
            drive_root, mesa = root/'drive', root/'mesa.json'; drive_root.mkdir(); mesa.write_text('{}')
            tokens, names = [], []
            def whoami():
                return {'username': 'busraas6' if tokens == ['token'] else 'someone-else'}  # first a saved login of another account
            def download(name):
                self.assertEqual(tokens, ['token']); names.append(name); return str(downloaded)
            module = lambda name, **values: types.ModuleType(name) if not values else vars(m := types.ModuleType(name)).update(values) or m
            drive = types.SimpleNamespace(mount=lambda path: None)
            modules = {'google': module('google'), 'google.colab': module('google.colab', drive=drive),
                       'kagglehub': module('kagglehub', whoami=whoami, dataset_download=download, notebook_output_download=download),
                       'kagglehub.config': module('kagglehub.config', set_kaggle_api_token=tokens.append)}
            code = codes[0].replace("'/content/sg-recover-inputs'", repr(str(root/'inputs'))).replace("'/kaggle/working'", repr(str(root/'working')))
            code = code.replace("'/content/drive/MyDrive/sg-recover'", repr(str(drive_root/'sg'))).replace("'/usr/share/glvnd/egl_vendor.d/50_mesa.json'", repr(str(mesa)))
            environment = {k: v for k, v in os.environ.items() if k != 'KAGGLE_KERNEL_RUN_TYPE'} | {'COLAB_RELEASE_TAG': 'test'}
            scope = {}
            with patch.dict(sys.modules, modules), patch.dict(os.environ, environment, clear=True), patch('getpass.getpass', return_value=' token '), \
                    patch('subprocess.run') as install, patch('threading.Thread') as copies, contextlib.redirect_stdout(io.StringIO()):
                exec(code, scope); exec(code, scope)  # running the cell twice is fine
                self.assertEqual(os.environ['__EGL_VENDOR_LIBRARY_FILENAMES'], str(mesa))
            self.assertTrue(scope['IN_COLAB']); self.assertEqual((tokens, len(names)), (['token'], 4)); self.assertTrue(install.called and copies.called)
            self.assertEqual(len(list((root/'inputs').glob('*/x.txt'))), 4)
            tokens.clear()
            with patch.dict(sys.modules, modules), patch.dict(os.environ, environment, clear=True), patch('getpass.getpass', return_value='wrong'), \
                    self.assertRaisesRegex(RuntimeError, 'someone-else'): exec(code, {})


if __name__ == '__main__': unittest.main()
