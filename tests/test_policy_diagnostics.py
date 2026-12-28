"""Check physical units, trajectory sampling and partial diagnostic reporting."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from sg_recover.policy_diagnostics import action_errors, aggregate_errors, render_diagnostics, select_windows
from sg_recover.training_data import encode_actions


class PolicyDiagnosticTests(unittest.TestCase):
    def test_metrics_use_physical_units_and_deployment_offsets(self):
        target = np.zeros((16,7)); target[:,6] = -1
        actual = target.copy(); actual[:,0] = .03; actual[:,1] = .04
        actual[:,5] = np.pi/2; actual[:,6] = 1
        rows = action_errors(encode_actions(actual), encode_actions(target), {'scale':[1]*10,'offset':[0]*10})
        self.assertEqual([r['offset'] for r in rows if r['executed']], list(range(1,9)))
        self.assertAlmostEqual(rows[0]['position_error_m'], .05, places=6)
        self.assertAlmostEqual(rows[0]['rotation_error_deg'], 90, places=5)
        self.assertEqual(rows[0]['gripper_absolute_error'], 2)
        self.assertEqual(rows[0]['gripper_sign_correct'], 0)

    def test_rotation_wrap_and_neutral_sign(self):
        target = np.zeros((16,7)); target[:,5] = np.pi-.01
        actual = target.copy(); actual[:,5] = -np.pi+.01
        rows = action_errors(encode_actions(actual), encode_actions(target), {'scale':[1]*10,'offset':[0]*10})
        self.assertAlmostEqual(rows[0]['rotation_error_deg'], np.rad2deg(.02), places=4)
        self.assertIsNone(rows[0]['gripper_sign_correct'])
        with self.assertRaises(ValueError):
            action_errors(np.zeros((16,10)), encode_actions(target), {'scale':1,'offset':0})

    def test_selection_spans_distinct_trajectories_without_overlap(self):
        view = SimpleNamespace(indices=[(f'demo_{d}',start,30) for d in range(6) for start in range(-1,22)], partition='validation')
        selected = select_windows(view,4)
        self.assertEqual(len({r['demo'] for r in selected}),4)
        self.assertEqual(selected,select_windows(view,4))
        self.assertTrue(all(view.indices[r['window_index']][:2]==(r['demo'],r['start']) for r in selected))
        with self.assertRaises(ValueError): select_windows(view,7)

    def test_partial_report_retains_no_data_and_neutral_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            render_diagnostics(root,[],{'status':'failed'})
            self.assertEqual(json.loads((root/'summary.json').read_text())['status'],'failed')
            self.assertTrue((root/'report.html').is_file())
            raw=np.zeros((16,7)); encoded=encode_actions(raw)
            rows=[dict(task='can',partition='validation',method='policy',window_index=7,**r)
                  for r in action_errors(encoded,encoded,{'scale':1,'offset':0})]
            agg=next(r for r in aggregate_errors(rows) if r['offsets']=='executed')
            self.assertEqual(agg['action_samples'],8)
            self.assertIsNone(agg['gripper_sign_accuracy'])
            render_diagnostics(root,rows,{'status':'completed_diagnostic'})
            self.assertTrue((root/'figures/physical-errors.svg').exists())

    def test_notebook_archives_before_preview_and_preserves_sources(self):
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/2_can_policy/notebooks/07_recorded_policy_diagnostic.ipynb').read_text())
        sources=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
        self.assertLess(next(i for i,s in enumerate(sources) if 'with ZipFile(archive' in s),
                        next(i for i,s in enumerate(sources) if 'pd.read_csv' in s))
        self.assertIn('prediction_seeds=[31001, 31002]',sources[0])
        self.assertIn('validation_windows=4, fit_windows=2',sources[0])
        import ast
        tree=ast.parse(sources[1])
        embedded=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED'))
        self.assertEqual(embedded['diagnose_saved_policy.py'],(root/'scripts/diagnose_saved_policy.py').read_text())
        self.assertEqual(embedded['sg_recover/policy_diagnostics.py'],(root/'src/sg_recover/policy_diagnostics.py').read_text())
