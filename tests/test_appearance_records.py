import ast
import csv
import json
from pathlib import Path
import tempfile
import unittest

from sg_recover.appearance_records import audited_patch, nonvisual_signature, paired_replay_checks, summarize_appearance, explicit_render_device

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=ROOT/'experiments/2_can_policy/evidence/2026-12-23-can-replay-diagnostic/20261223T170248926159Z/artifacts/demo_176/modern-model.xml'


class AppearanceTests(unittest.TestCase):
    def test_cuda_worker_one_does_not_become_invalid_egl_device_one(self):
        import types,os
        from unittest.mock import patch
        calls=[]
        def original(**kwargs):calls.append(kwargs);return kwargs
        suite=types.SimpleNamespace(make=original)
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'1','MUJOCO_EGL_DEVICE_ID':'0'}):
            with explicit_render_device(suite,0):
                self.assertEqual(suite.make(env_name='PickPlaceCan')['render_gpu_device_id'],0)
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'1')
        self.assertIs(suite.make,original)
        with self.assertRaises(RuntimeError):
            with explicit_render_device(suite,0):raise RuntimeError('fixture')
        self.assertIs(suite.make,original)
    def test_real_archived_xml_changes_only_allowlisted_visual_fields(self):
        xml=FIXTURE.read_text(encoding='utf-8')
        changed,record=audited_patch(xml,True)
        self.assertIn('wood-tiles.png',changed);self.assertIn('cream-plaster.png',changed)
        self.assertEqual(nonvisual_signature(xml),nonvisual_signature(changed))
        self.assertTrue(record['only_allowlisted_visual_changes'])
        # Dynamics, cameras and object textures must remain in the signature.
        self.assertNotEqual(nonvisual_signature(xml.replace('soda.png','can.png')),nonvisual_signature(xml))
        self.assertNotEqual(nonvisual_signature(xml.replace('name="floor"','name="another_floor"')),nonvisual_signature(xml))

    def test_replay_difference_or_missing_records_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            current,recorded=Path(temp)/'current',Path(temp)/'recorded'
            for folder,value in ((current,.1),(recorded,.1)):
                path=folder/'artifacts/reference/demo_0/steps.csv';path.parent.mkdir(parents=True)
                path.write_text('step,eef_x,can_x,action_0\n1,'+str(value)+',.2,.3\n')
            self.assertTrue(paired_replay_checks(current,recorded,['demo_0'])[0]['passed'])
            (recorded/'artifacts/reference/demo_0/steps.csv').write_text('step,eef_x,can_x,action_0\n1,.11,.2,.3\n')
            self.assertFalse(paired_replay_checks(current,recorded,['demo_0'])[0]['passed'])
            self.assertFalse(paired_replay_checks(current,recorded,['missing'])[0]['passed'])

    def test_empty_worker_outputs_are_incomplete_not_zero_success_benchmark(self):
        with tempfile.TemporaryDirectory() as temp:
            result=summarize_appearance(Path(temp),{'current':1,'recorded':1})
            self.assertEqual(result['status'],'incomplete_or_control_mismatch')
            self.assertFalse(result['benchmark'] or result['training_started'])
            self.assertFalse(result['nonvisual_xml_matches'])

    def test_notebook_reuses_executed_runtime_and_separates_gpu_processes(self):
        nb=json.loads((ROOT/'experiments/2_can_policy/notebooks/13_can_appearance_comparison.ipynb').read_text(encoding='utf-8'))
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for code in codes:ast.parse(code)
        setup=next(c for c in codes if 'EMBEDDED =' in c)
        embedded=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED')
        for name in ('compare_can_policy.py','sg_recover/matched_policy.py','sg_recover/demo_look.py'):
            path=ROOT/('src' if name.startswith('sg_recover/') else 'scripts')/name
            self.assertEqual(embedded[name],path.read_text(encoding='utf-8'))
        run=next(c for c in codes if 'ThreadPoolExecutor' in c)
        self.assertIn('CUDA_VISIBLE_DEVICES=str(device)',run)
        self.assertIn('elif gpu_count==1:',run)
        self.assertIn('future.result()',run)
        self.assertLess(next(i for i,c in enumerate(codes) if 'from zipfile' in c),len(codes)-1)


if __name__=='__main__':unittest.main()
