"""Meaningful CPU checks of matched-start rollout and paired-image controls."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from sg_recover.matched_policy import (stored_history, paired_inputs, action_metrics, matched_rollout,
    comparison_summary, write_comparison_report)
from sg_recover.training_data import encode_actions, RGB_KEYS


def observation(index=0):
    image = np.zeros((84, 84, 3), dtype=np.uint8); image[0] = 10+index
    return dict(agentview_image=image.copy(), robot0_eye_in_hand_image=image.copy(),
                robot0_eef_pos=np.array([.1, .2, .9])+index*.001,
                robot0_eef_quat=np.array([0., 0., 0., 1.]), robot0_gripper_qpos=np.array([.02, -.02]))


class MatchedPolicyTests(unittest.TestCase):
    def trajectory(self):
        frames = [observation(i) for i in range(4)]
        return dict(obs={k: np.stack([f[k] for f in frames]) for k in frames[0]})

    def test_stored_window_alignment_and_initial_padding(self):
        first = stored_history(self.trajectory(), 0)
        np.testing.assert_array_equal(first['agentview_image'][:, 0], first['agentview_image'][:, 1])
        later = stored_history(self.trajectory(), 2)
        self.assertAlmostEqual(float(later['agentview_image'][0, 0, 0, 0, 0]), 11/255)
        self.assertAlmostEqual(float(later['agentview_image'][0, 1, 0, 0, 0]), 12/255)

    def test_rgb_intervention_preserves_robot_inputs_and_flips_only_live_images(self):
        stored = stored_history(self.trajectory(), 1)
        pairs = paired_inputs(stored, [observation(10), observation(20)])
        np.testing.assert_array_equal(pairs['live_rgb']['robot0_eef_pos'], stored['robot0_eef_pos'])
        self.assertNotEqual(float(pairs['live_all']['robot0_eef_pos'][0, 1, 0]), float(stored['robot0_eef_pos'][0, 1, 0]))
        for key in RGB_KEYS:
            self.assertEqual(float(pairs['live_rgb'][key][0, 1, 0, 0, 0]), 0)
            self.assertAlmostEqual(float(pairs['live_rgb'][key][0, 1, 0, -1, 0]), 30/255)
            self.assertAlmostEqual(float(stored[key][0, 1, 0, 0, 0]), 11/255)

    def test_metrics_measure_rotation_geometry_gripper_and_execution_window(self):
        reference = np.zeros((16, 7)); reference[:, 6] = -1
        predicted = reference.copy(); predicted[:, 0] = .02; predicted[:, 5] = np.pi; predicted[:, 6] = 1
        rows = action_metrics(encode_actions(predicted), reference)
        self.assertEqual(sum(r['executed'] for r in rows), 8)
        self.assertEqual([r['horizon'] for r in rows if r['executed']], list(range(1, 9)))
        self.assertAlmostEqual(rows[0]['position_error_m'], .02)
        self.assertAlmostEqual(rows[0]['rotation_error_deg'], 180, places=4)
        self.assertFalse(rows[0]['gripper_sign_correct'])

    def test_rollout_never_resets_and_stops_on_success_with_latest_history(self):
        class Scene:
            step_index = 0
            def reset(self): raise AssertionError('Must preserve checked start')
            def can_position(self): return np.array([.2, .1, .86+self.step_index*.001])
            def observe(self): return observation(self.step_index)
            def success(self): return self.step_index == 10
            def step(self, action): self.step_index += 1; return 0., False
        predictions = []
        def predict(batch):
            predictions.append(batch)
            action = np.zeros((16, 7)); action[:, 0] = np.arange(16)*.01
            return encode_actions(action)
        seen, plans = [], []
        result = matched_rollout(Scene(), observation(), predict, on_step=lambda r, _: seen.append(r), on_plan=plans.append)
        self.assertTrue(result['success']); self.assertEqual(result['control_steps'], 10)
        self.assertEqual(len(predictions), 2)
        np.testing.assert_allclose(predictions[1]['robot0_eef_pos'][0, :, 0], [.107, .108])
        self.assertAlmostEqual(seen[0]['action'][0], .01, places=6)
        self.assertAlmostEqual(seen[7]['action'][0], .08, places=6)
        self.assertAlmostEqual(seen[8]['action'][0], .01, places=6)
        self.assertEqual(plans[1]['at_control_step'], 8)

    def test_error_or_unmatched_control_cannot_become_completed_diagnostic(self):
        good = dict(demo='demo_0', status='completed', success=True, start=dict(matched=True))
        self.assertEqual(comparison_summary([good], [good], [], 1)['status'], 'incomplete_or_unmatched_diagnostic')
        rows = [dict(demo='demo_0', frame=index, input=mode, sampler_steps=sampler, draw=0,
                     horizon=h, executed=1<=h<9, position_error_m=0., rotation_error_deg=0., gripper_sign_correct=True)
                for index in (0,40,80) for mode in ('stored','live_rgb','live_all') for sampler in (100,20) for h in range(16)]
        self.assertEqual(comparison_summary([good], [good], rows, 1)['status'], 'completed_diagnostic')
        self.assertFalse(comparison_summary([good], [good], rows[:-1], 1)['offline_complete'])
        for bad in (dict(good, status='error'), dict(good, success=False), dict(good, start=dict(matched=False))):
            summary = comparison_summary([bad], [good], [], 1)
            self.assertEqual(summary['status'], 'incomplete_or_unmatched_diagnostic')
            self.assertFalse(summary['training_started'] or summary['benchmark'])

    def test_report_survives_error_first_and_keeps_episode_statuses(self):
        policies = [dict(demo='demo_0', status='error', success=False, error='fixture'),
                    dict(demo='demo_1', status='completed', success=False, start=dict(matched=True), control_steps=400)]
        with tempfile.TemporaryDirectory() as temp:
            summary = comparison_summary([], policies, [], 2)
            write_comparison_report(Path(temp), summary, [])
            self.assertTrue((Path(temp)/'report.html').exists())
            self.assertIn('fixture', (Path(temp)/'policy-episodes.csv').read_text())
            self.assertEqual(summary['completed_policy_episodes'], 1)

    def test_notebook_embedded_sources_are_hashed_and_pinned(self):
        root = Path(__file__).resolve().parents[1]
        nb = json.loads((root/'experiments/2_can_policy/notebooks/12_can_matched_policy_comparison.ipynb').read_text(encoding='utf-8'))
        codes = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        assignment = next(code for code in codes if 'EMBEDDED =' in code)
        values = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(assignment).body
                  if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id in ('EMBEDDED', 'SOURCE_IDENTITY', 'REQUIREMENTS')}
        for name, text in values['EMBEDDED'].items():
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), values['SOURCE_IDENTITY']['files'][name])
            ast.parse(text)
        self.assertIn('3.12.3', assignment)
        self.assertIn('torch==2.6.0', values['REQUIREMENTS'])
        self.assertNotIn('--system-site-packages', assignment)
        runner = values['EMBEDDED']['compare_can_policy.py']
        self.assertNotIn('torch.optim', runner)
        self.assertIn("config['closed_loop_sampler_steps'] != 100", runner)
        for code in codes: ast.parse(code)

    def test_archive_exists_after_missing_input_without_gpu_or_network(self):
        root = Path(__file__).resolve().parents[1]
        nb = json.loads((root/'experiments/2_can_policy/notebooks/12_can_matched_policy_comparison.ipynb').read_text(encoding='utf-8'))
        codes = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        setup = next(c for c in codes if 'EMBEDDED =' in c)
        setup = setup[setup.index('code_root='):]
        archive = next(c for c in codes if 'from zipfile' in c)
        import os
        previous = os.getcwd()
        display = types.ModuleType('IPython.display'); display.display = lambda _: None; display.FileLink = str
        ipython = types.ModuleType('IPython'); ipython.display = display
        with tempfile.TemporaryDirectory() as temp:
            working = Path(temp); run_root = working/'run'; run_root.mkdir()
            scope = dict(Path=Path, json=json, os=os, sys=__import__('sys'), subprocess=__import__('subprocess'),
                traceback=__import__('traceback'), hashlib=hashlib, shutil=__import__('shutil'),
                EMBEDDED={'fixture.py': '# fixture\n'}, SOURCE_IDENTITY={}, REQUIREMENTS='',
                working=working, run_root=run_root, dataset=None, checkpoint=None)
            try:
                exec(setup, scope)
                self.assertFalse(scope['SETUP_OK'])
                with patch.dict('sys.modules', {'IPython': ipython, 'IPython.display': display}): exec(archive, scope)
                with ZipFile(working/'sg-recover-can-matched-policy-report.zip') as z:
                    self.assertIn('run/setup-error.json', z.namelist())
                    self.assertIn('run/output-inventory.json', z.namelist())
            finally: os.chdir(previous)


if __name__ == '__main__': unittest.main()
