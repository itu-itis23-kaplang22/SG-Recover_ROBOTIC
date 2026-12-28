import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace,ModuleType
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from sg_recover.square_scene import SquareScene,apply_square_start,verify_square_parent,confirmation_analysis


class SquarePipelineTests(unittest.TestCase):
    def test_square_scene_uses_square_object_and_contact_geometries(self):
        calls=[]
        env=SimpleNamespace(nuts=[SimpleNamespace(name='RoundNut',contact_geoms=['round']),SimpleNamespace(name='SquareNut',contact_geoms=['square'])],
            sim=SimpleNamespace(data=SimpleNamespace(body_xpos=np.array([[1.,2,3],[4.,5,6]]))),
            obj_body_id={'RoundNut':0,'SquareNut':1},robots=[SimpleNamespace(gripper='gripper')],
            _check_grasp=lambda **kw:calls.append(kw) or True)
        scene=SquareScene(env);np.testing.assert_array_equal(scene.can_position(),[4,5,6])
        self.assertTrue(scene.grasped());self.assertEqual(calls[0]['object_geoms'],['square'])

    def test_named_square_replay_never_copies_can_or_whole_state(self):
        joints=''.join(f'<joint name="robot0_joint{i}" type="hinge"/>' for i in range(1,8))
        joints+='<joint name="gripper0_finger_joint1" type="slide"/><joint name="gripper0_finger_joint2" type="slide"/>'
        xml='<mujoco><worldbody><body>'+joints+'</body><body><freejoint name="SquareNut_joint0"/></body></worldbody></mujoco>'
        positions={};velocities={}
        data=SimpleNamespace(set_joint_qpos=lambda k,v:positions.update({k:np.asarray(v)}),set_joint_qvel=lambda k,v:velocities.update({k:np.asarray(v)}))
        scene=SimpleNamespace(environment=SimpleNamespace(sim=SimpleNamespace(data=data,forward=lambda:None)))
        copied=apply_square_start(scene,xml,np.arange(32.))
        self.assertEqual(len(copied),10);self.assertIn('SquareNut_joint0',positions)
        self.assertFalse(any('Can' in name for name in positions))
        self.assertEqual(positions['SquareNut_joint0'].shape,(7,));self.assertEqual(velocities['SquareNut_joint0'].shape,(6,))
        with self.assertRaises(ValueError):apply_square_start(scene,xml.replace('SquareNut','Can'),np.arange(32.))

    def test_parent_requires_real_square_weight_data_split_and_source_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dataset=root/'data';parent=root/'parent';source=root/'source'
            files=[(parent/'best.pt',b'weights'),(dataset/'square/ph/image_abs.hdf5',b'data'),
                   (dataset/'splits/square.json',b'split'),(source/'source-manifest.json',b'source')]
            for path,value in files:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
            identity=dict(task='square',source_data_sha256=hashlib.sha256(b'data').hexdigest(),
                split_sha256=hashlib.sha256(b'split').hexdigest(),source_manifest_sha256=hashlib.sha256(b'source').hexdigest())
            record=dict(kind='ema_policy_weights',identity=identity,sha256=hashlib.sha256(b'weights').hexdigest(),step=1000)
            metadata=parent/'checkpoints.json';metadata.write_text(json.dumps(dict(best=record)))
            self.assertEqual(verify_square_parent(dataset,parent,source)[0]['step'],1000)
            (parent/'best.pt').write_bytes(b'bad')
            with self.assertRaises(ValueError):verify_square_parent(dataset,parent,source)
            identity['task']='can';metadata.write_text(json.dumps(dict(best=record)))
            with self.assertRaises(ValueError):verify_square_parent(dataset,parent,source)

    def test_notebook_preserves_task_separation_and_declared_gates(self):
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/6_square/notebooks/18_square_training_pipeline.ipynb').read_text(encoding='utf-8'))
        codes=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
        for code in codes:ast.parse(code)
        setup=next(c for c in codes if c.startswith('EXPECTED_SOURCE ='))
        embedded=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED')
        for name in ('sg_recover/square_scene.py','square_evaluator.py','train_square_fast.py','collect_square_calibration.py'):
            self.assertEqual(embedded[name],(root/('src' if name.startswith('sg_recover') else 'scripts')/name).read_text(encoding='utf-8'))
        score=next(c for c in codes if 'downstream=dict(' in c)
        self.assertIn("confirmation.get('successes',0)>=6",score)
        self.assertIn("'--task','square'",score)
        self.assertIn('collect_square_calibration.py',score)
        self.assertEqual(sum('count=snapshot_archive(run_root,archive)' in c for c in codes),2)

    def test_fresh_confirmation_analysis_keeps_error_and_missing_pairs_visible(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for stage,rows in [('baseline',[(44000,False,'completed'),(44001,True,'completed')]),
                               ('confirmation',[(44000,True,'completed'),(44001,False,'error')])]:
                (root/stage).mkdir()
                for seed,success,status in rows:(root/stage/f'seed-{seed}.json').write_text(json.dumps(dict(seed=seed,success=success,status=status)))
            result=confirmation_analysis(root,[44000,44001,44002])
            self.assertEqual((result['paired_n'],result['missing_or_error_pairs']),(1,2))
            self.assertEqual(result['after_minus_before']['difference'],1.)
            self.assertEqual(result['counts']['confirmation']['errors'],1)
            self.assertEqual(result['counts']['confirmation']['missing'],1)

    def test_missing_inputs_skip_training_scores_and_calibration_but_archive_all_code(self):
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/6_square/notebooks/18_square_training_pipeline.ipynb').read_text(encoding='utf-8'))
        codes=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
        display=ModuleType('IPython.display');display.display=lambda *a,**kw:None;display.FileLink=str
        ipython=ModuleType('IPython');ipython.display=display;before=Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            try:
                work=Path(temporary)/'work';work.mkdir();inputs=Path(temporary)/'input';inputs.mkdir();scope={}
                with patch.dict(sys.modules,{'IPython':ipython,'IPython.display':display}),contextlib.redirect_stdout(io.StringIO()), \
                        patch('subprocess.run',side_effect=AssertionError('No GPU setup without actual Square inputs')):
                    init=codes[0].replace("'/kaggle/working'",repr(str(work))).replace("'/kaggle/input'",repr(str(inputs)))
                    exec(init,scope)
                    for code in codes[1:-1]:exec(code,scope)
                self.assertFalse(scope['TRAIN_OK']);self.assertEqual(scope['downstream']['status'],'skipped')
                with ZipFile(work/'sg-recover-square-pipeline-report.zip') as archive:
                    self.assertIn('setup-error.json',archive.namelist())
                    self.assertIn('runtime-code/train_square_fast.py',archive.namelist())
            finally:os.chdir(before)


if __name__=='__main__':unittest.main()
