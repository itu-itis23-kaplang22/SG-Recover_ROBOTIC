"""CPU checks for start gates, named velocities and archive-on-failure notebook flow."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from sg_recover.replay_diagnostics import (compare_start,named_velocities,quaternion_error_degrees,
    replay_summary,write_replay_report)


class ReplayDiagnosticTests(unittest.TestCase):
    def observation(self):
        return dict(robot0_eef_pos=np.array([.1,.2,.9]),robot0_eef_quat=np.array([0.,0.,0.,1.]),
                    robot0_gripper_qpos=np.array([.02,-.02]))

    def test_quaternion_sign_is_equivalent_and_rotation_is_physical(self):
        self.assertAlmostEqual(quaternion_error_degrees([0,0,0,1],[0,0,0,-1]),0)
        self.assertAlmostEqual(quaternion_error_degrees([0,0,0,1],[0,0,1,0]),180)
        with self.assertRaises(ValueError):quaternion_error_degrees([0,0,0,0],[0,0,0,1])

    def test_matching_eef_position_alone_does_not_approve_a_start(self):
        a=self.observation();b=copy.deepcopy(a);b['robot0_eef_quat']=np.array([0.,0.,1.,0.])
        can=np.array([.1,.2,.85,1.,0.,0.,0.])
        result=compare_start(a,b,can,can)
        self.assertEqual(result['errors']['eef_position_m'],0)
        self.assertFalse(result['matched'])
        self.assertFalse(result['passed']['eef_orientation_deg'])
        b=copy.deepcopy(a);b['robot0_gripper_qpos'][0]+=.01
        self.assertFalse(compare_start(a,b,can,can)['matched'])
        self.assertTrue(compare_start(a,a,can,can)['matched'])

    def test_shape_and_object_position_are_checked(self):
        a=self.observation();can=np.array([.1,.2,.85,1.,0.,0.,0.]);other=can.copy();other[0]+=.03
        self.assertFalse(compare_start(a,a,can,other)['matched'])
        b=copy.deepcopy(a);b['robot0_gripper_qpos']=np.array([.02])
        with self.assertRaises(ValueError):compare_start(a,b,can,can)

    def test_named_velocity_mapping_uses_dof_widths_not_qpos_widths(self):
        xml='<mujoco><worldbody><body name="robot"><joint name="robot0_joint1"/></body><body><freejoint name="Can_joint0"/></body><body><joint name="gripper0_finger_joint1" type="slide"/></body></worldbody></mujoco>'
        # 1 hinge + 1 free + 1 slide => nq=9, nv=8.
        state=np.r_[0.,np.arange(9),100+np.arange(8)]
        actual=named_velocities(xml,state)
        np.testing.assert_array_equal(actual['robot0_joint1'],[100])
        np.testing.assert_array_equal(actual['Can_joint0'],np.arange(101,107))
        np.testing.assert_array_equal(actual['gripper0_right_finger_joint1'],[107])
        with self.assertRaises(ValueError):named_velocities(xml,state[:-1])

    def test_every_verdict_keeps_training_disabled(self):
        good=dict(demo='demo_0',status='completed',recorded_success=True,start=dict(matched=True),success=True)
        result=replay_summary([good],1)
        self.assertEqual(result['verdict'],'replay_success_observed')
        self.assertFalse(result['automatic_training_authorized'] or result['training_started'] or result['policy_loaded'])
        self.assertEqual(replay_summary([dict(good,success=False)],1)['verdict'],'replay_failed_under_tested_mapping')
        self.assertEqual(replay_summary([good],3)['verdict'],'inconclusive_start_or_replay')
        self.assertEqual(replay_summary([dict(good,recorded_success=None)],1)['verdict'],'inconclusive_start_or_replay')
        self.assertEqual(replay_summary([dict(good,start=dict(matched=False))],1)['verdict'],'inconclusive_start_or_replay')

    def test_partial_error_first_does_not_break_csv_or_report(self):
        records=[dict(demo='demo_0',status='error',success=False,error='fixture missing state'),
            dict(demo='demo_1',status='completed',recorded_success=True,start=dict(matched=True,errors=dict(eef_position_m=.001)),
                 success=True,control_steps=12,grasped=True,maximum_can_rise_m=.05)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_replay_report(root,replay_summary(records,2))
            self.assertTrue((root/'replay-table.csv').is_file())
            self.assertTrue((root/'replay-dashboard.svg').is_file())
            self.assertIn('data:image/png;base64,',(root/'report.html').read_text())

    def notebook(self):
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/2_can_policy/notebooks/11_can_replay_diagnostic.ipynb').read_text(encoding='utf-8'))
        return root,[c['source'] for c in nb['cells'] if c['cell_type']=='code']

    def test_cpu_sources_and_controller_factory_match_current_interface(self):
        root,sources=self.notebook()
        embedded=next(ast.literal_eval(n.value) for n in ast.parse(sources[1]).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED')
        for text in embedded.values():self.assertNotIn('import torch',text)
        for name in ('diagnose_can_replay.py','sg_recover/replay_diagnostics.py'):
            path=root/('src' if name.startswith('sg_recover/') else 'scripts')/name
            self.assertEqual(embedded[name],path.read_text(encoding='utf-8'))
        def factory(text):
            return ast.dump(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='make_environment'))
        self.assertEqual(factory(embedded['diagnose_can_replay.py']),factory((root/'scripts/evaluate_policy_pilot.py').read_text(encoding='utf-8')))
        self.assertIn("'3.12.3'",sources[1])
        self.assertNotIn('torch.cuda',sources[0])

    def test_dataset_missing_still_produces_a_report_zip(self):
        _,sources=self.notebook()
        with tempfile.TemporaryDirectory() as tmp:
            working=Path(tmp);run=working/'run';run.mkdir()
            env=dict(Path=Path,json=json,hashlib=hashlib,SETUP_OK=False,dataset=None,run_root=run,working=working)
            # The process cell skips replay cleanly. The actual archive cell follows.
            exec(compile(sources[2],'fixture-process-cell','exec'),env)
            archive_source=sources[3].split('os.chdir(working)')[0]
            display_module=types.ModuleType('IPython.display')
            display_module.display=lambda *a,**k:None
            display_module.FileLink=lambda *a,**k:None
            # Jupyter provides IPython; this CPU fixture only exercises ZIP logic.
            with patch.dict('sys.modules',{'IPython':types.ModuleType('IPython'),'IPython.display':display_module}):
                exec(compile(archive_source,'fixture-archive-cell','exec'),env)
            with ZipFile(working/'sg-recover-can-replay-diagnostic-report.zip') as zipped:
                self.assertIn('run/pipeline-status.json',zipped.namelist())
                self.assertIn('run/output-inventory.json',zipped.namelist())
            status=json.loads((run/'pipeline-status.json').read_text())
            self.assertFalse(status['training_started'])

    def test_archive_precedes_optional_video_preview(self):
        _,sources=self.notebook()
        archive=next(i for i,s in enumerate(sources) if 'with ZipFile(archive' in s)
        preview=next(i for i,s in enumerate(sources) if 'display(HTML(' in s)
        self.assertLess(archive,preview)
        self.assertIn('except Exception as error:',sources[1])
        self.assertNotIn('raise RuntimeError',sources[2])
