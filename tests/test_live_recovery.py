import ast
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from sg_recover.live_recovery import LiveRecoveryEnvironment
from sg_recover.training_data import encode_actions
from sg_recover.rewind import Pose
from sg_recover.calibration import Band
from sg_recover.engine import Config,Method,run_episode


class FakeScene:
    def __init__(self):self.environment=self;self.n=0;self.commands=[];self.closed=False
    def close(self):self.closed=True
    def observe(self):
        image=np.full((84,84,3),self.n,dtype=np.uint8)
        return dict(agentview_image=image,robot0_eye_in_hand_image=image.copy(),
            robot0_eef_pos=np.array([.1,.2,1.]),robot0_eef_quat=np.array([0.,0.,1.,0.]),
            robot0_eef_quat_site=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=np.array([.02,-.02]))
    def can_position(self):return np.array([.2,.2,.86+self.n*.0001])
    def grasped(self):return False
    def success(self):return False
    def step(self,action):self.commands.append(action.copy());self.n+=1;return 0.,False


class RecoveryAdapterTests(unittest.TestCase):
    def adapter(self,**kwargs):
        return LiveRecoveryEnvironment(lambda s,c:FakeScene(),kwargs.pop('unnormalize',lambda x:x),
            bounds=[[-1,-1,.5],[1,1,2]],**kwargs)

    def test_no_reset_during_motion_grip_site_frame_and_current_gripper(self):
        adapter=self.adapter();adapter.reset(1,'nominal');scene=adapter.scene
        adapter.before_step(0);adapter.step_pose(Pose([.1,.2,1.],[0,0,0,1],.7))
        self.assertIs(adapter.scene,scene);self.assertEqual(adapter.steps,1)
        np.testing.assert_array_equal(adapter.pose().quaternion,[0,0,0,1])
        self.assertEqual(adapter.pose().gripper,.7)
        np.testing.assert_array_equal(scene.commands[0][3:6],[0,0,0])
        self.assertGreater(scene.can_position()[2],.86)

    def test_policy_action_is_unnormalized_once_and_rewind_bypasses_normalizer(self):
        calls=[]
        def unnormalize(x):calls.append(x.copy());x=x.copy();x[0]+=.1;return x
        adapter=self.adapter(unnormalize=unnormalize);adapter.reset(1,'nominal')
        adapter.before_step(0);adapter.step(encode_actions([.1,.2,1.,0,0,0,-1]))
        self.assertEqual(len(calls),1);self.assertAlmostEqual(adapter.scene.commands[0][0],.2,places=6)
        adapter.before_step(1);adapter.step_pose(adapter.pose());self.assertEqual(len(calls),1)

    def test_cumulative_schedule_budget_workspace_and_history(self):
        schedule=[];adapter=self.adapter(budget=2,disturbance=lambda s,t:schedule.append(t));adapter.reset(1,'nominal')
        with self.assertRaises(ValueError):adapter.step_pose(adapter.pose())
        adapter.before_step(0)
        with self.assertRaises(ValueError):adapter.before_step(0)
        with self.assertRaises(ValueError):adapter.step_pose(Pose([5,0,1],[0,0,0,1],-1))
        adapter.step_pose(adapter.pose());adapter.before_step(1);adapter.step_pose(adapter.pose())
        before=adapter.observe()['agentview_image'].copy()
        adapter.reset_history();after=adapter.observe()['agentview_image']
        self.assertEqual(adapter.steps,2);self.assertEqual(schedule,[0,1])
        self.assertFalse(np.array_equal(before[:,0],before[:,1]));np.testing.assert_array_equal(after[:,0],after[:,1])
        adapter.before_step(2)
        with self.assertRaises(RuntimeError):adapter.step_pose(adapter.pose())

    def test_body_quaternion_cannot_substitute_for_controller_site(self):
        adapter=self.adapter();adapter.reset(1,'nominal');del adapter.last['robot0_eef_quat_site']
        with self.assertRaises(ValueError):adapter.pose()

    def test_real_engine_accounts_for_one_scripted_rewind_and_no_object_restore(self):
        adapter=self.adapter(budget=80)
        class Models:
            n=0
            def detect(self,o):self.n+=1;return 2. if self.n==3 else 0.
            def sample(self,o,count,rng):return np.tile(encode_actions([.1,.2,1,0,0,0,-1]),(count,16,1))
            def score(self,o,chunks):return np.zeros(len(chunks))
        result=run_episode(adapter,Models(),Band(np.zeros(80),np.ones(80),1.,.05),Method.BLIND,1,config=Config(budget=80))
        self.assertEqual((result.steps,result.rewinds,result.rewind_steps),(80,1,30))
        self.assertEqual(adapter.scene.n,80)
        self.assertAlmostEqual(adapter.scene.can_position()[2],.868)

    def test_cpu_notebook_no_inputs_and_archive_on_setup_failure(self):
        import os,hashlib,subprocess,sys,traceback
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/4_rewind/notebooks/14_physical_rewind_probe.ipynb').read_text(encoding='utf-8'))
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for code in codes:ast.parse(code)
        setup=next(c for c in codes if 'EMBEDDED =' in c)
        self.assertNotIn('if dataset is None',setup)
        self.assertNotIn('import torch',setup)
        body=setup[setup.index('code_root='):]
        display=types.ModuleType('IPython.display');display.display=lambda _:None;display.FileLink=str
        ipython=types.ModuleType('IPython');ipython.display=display
        cwd=os.getcwd()
        with tempfile.TemporaryDirectory() as temp:
            working=Path(temp);run=working/'run';run.mkdir()
            scope=dict(Path=Path,working=working,run_root=run,EMBEDDED={},SOURCE_IDENTITY={},REQUIREMENTS='',METADATA={},
                       os=os,json=json,subprocess=subprocess,sys=sys,traceback=traceback,hashlib=hashlib)
            try:
                exec(body,scope);self.assertFalse(scope['SETUP_OK'])
                with patch.dict('sys.modules',{'IPython':ipython,'IPython.display':display}):exec(next(c for c in codes if 'from zipfile' in c),scope)
                with ZipFile(working/'sg-recover-physical-rewind-report.zip') as z:self.assertIn('run/setup-error.json',z.namelist())
            finally:os.chdir(cwd)


if __name__=='__main__':unittest.main()
