import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from sg_recover.policy_pilot import (ObservationHistory, controller_configuration,
    run_policy_episode, validate_training_artifacts, summarize_pilot_episodes)
from sg_recover.training_data import encode_actions
from sg_recover.pilot_reports import write_reports
from sg_recover.statistics import wilson


def observation(step):
    return dict(agentview_image=np.full((84,84,3), step, np.uint8),
        robot0_eye_in_hand_image=np.zeros((84,84,3), np.uint8),
        robot0_eef_pos=np.array([step, 0, 0.]), robot0_eef_quat=np.array([0.,0.,0.,1.]),
        robot0_gripper_qpos=np.zeros(2))


class Environment:
    def __init__(self, success_at=10000): self.success_at=success_at; self.actions=[]
    def reset(self): self.count=0; return observation(0)
    def step(self, action):
        self.actions.append(action.copy());self.count+=1
        return observation(self.count), float(self._check_success()), False, {}
    def _check_success(self): return self.count>=self.success_at


class PolicyPilotTests(unittest.TestCase):
    def test_opengl_rows_match_robomimic_stored_images_exactly_once(self):
        obs=observation(0)
        obs['agentview_image'][0,:,:]=255
        history=ObservationHistory('opengl');history.append(obs)
        value=history.batch()['agentview_image'][0,0]
        self.assertEqual(float(value[:,0,:].max()),0.)
        self.assertEqual(float(value[:,-1,:].min()),1.)
        expected=np.moveaxis(obs['agentview_image'][::-1],-1,0).astype(np.float32)/255
        np.testing.assert_array_equal(value,expected)
        cvobs=observation(0);cvobs['agentview_image']=obs['agentview_image'][::-1].copy()
        cvhistory=ObservationHistory('opencv');cvhistory.append(cvobs)
        np.testing.assert_array_equal(cvhistory.batch()['agentview_image'],history.batch()['agentview_image'])

    def test_history_repeats_initial_and_uses_two_latest_observations(self):
        history=ObservationHistory(); history.append(observation(0))
        batch=history.batch()
        self.assertEqual(batch['agentview_image'].shape,(1,2,3,84,84))
        np.testing.assert_array_equal(batch['robot0_eef_pos'][0,:,0],[0,0])
        history.append(observation(1));history.append(observation(2))
        batch=history.batch()
        np.testing.assert_array_equal(batch['robot0_eef_pos'][0,:,0],[1,2])
        self.assertAlmostEqual(float(batch['agentview_image'][0,1,0,0,0]),2/255)

    def test_execution_alignment_budget_and_fresh_history(self):
        calls=[]
        def predict(batch):
            calls.append(batch['robot0_eef_pos'].copy())
            action=np.zeros((16,7)); action[:,0]=np.arange(16)
            return encode_actions(action)
        env=Environment()
        result, rows, plans, _, _=run_policy_episode(env,predict,max_steps=10)
        self.assertEqual(result['control_steps'],10);self.assertEqual(result['plans'],2)
        np.testing.assert_allclose(np.array(env.actions)[:,0],[1,2,3,4,5,6,7,8,1,2])
        np.testing.assert_array_equal(calls[1][0,:,0],[7,8])
        self.assertEqual(result['termination'],'step_budget')
        self.assertEqual(plans[0]['execution_indices'],[1,9])

    def test_success_stops_mid_chunk_and_callbacks_match_physical_steps(self):
        frames=[];steps=[]
        result,*_=run_policy_episode(Environment(success_at=3),lambda _:encode_actions(np.zeros((16,7))),
            max_steps=20,on_frame=lambda _,i:frames.append(i),on_step=lambda r:steps.append(r['step']))
        self.assertTrue(result['success']);self.assertEqual(result['control_steps'],3)
        self.assertEqual(frames,[0,1,2,3]);self.assertEqual(steps,[1,2,3])

    def test_invalid_prediction_and_observation_fail(self):
        with self.assertRaises(ValueError):run_policy_episode(Environment(),lambda _:np.zeros((8,10)))
        history=ObservationHistory();obs=observation(0);obs['robot0_eef_pos'][0]=np.nan
        with self.assertRaises(ValueError):history.append(obs)

    def test_controller_uses_absolute_world_and_preserves_legacy_gains(self):
        base={'body_parts':{'right':{'type':'OSC_POSE'},'unused':{}}}
        source={'env_kwargs':{'controller_configs':{'type':'OSC_POSE','kp':150,'damping':1,'control_delta':True}}}
        result=controller_configuration(source,base)
        self.assertEqual(result['body_parts']['right']['input_type'],'absolute')
        self.assertEqual(result['body_parts']['right']['input_ref_frame'],'world')
        self.assertEqual(result['body_parts']['right']['damping_ratio'],1)
        self.assertEqual(list(result['body_parts']),['right'])
        self.assertNotIn('input_type',base['body_parts']['right'])

    def test_report_only_input_is_rejected_when_weights_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'summary.json').write_text(json.dumps({'status':'completed_stage'}))
            for task in ('can','square'):
                (root/task).mkdir()
                record={'best':{'kind':'ema_policy_weights','file':'best.pt','bytes':4}}
                (root/task/'checkpoints.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):validate_training_artifacts(root)
            for task in ('can','square'): (root/task/'best.pt').write_bytes(b'test')
            self.assertEqual(set(validate_training_artifacts(root)),{'can','square'})

    def test_partial_run_reports_errors_and_incomplete_denominator(self):
        rows = [dict(task='can',status='completed',success=s,control_steps=10,wall_seconds=1.) for s in (True,False)]
        rows.append(dict(task='can',status='error',success=False))
        summary = summarize_pilot_episodes(rows,3)[0]
        self.assertEqual(summary['completed_episodes'],2)
        self.assertEqual(summary['error_episodes'],1)
        self.assertEqual(summary['success_rate'],.5)
        self.assertAlmostEqual(summary['completion_fraction'],2/3)

    def test_zero_of_three_report_exports_without_negative_error_bars(self):
        rows=[dict(task='can',seed=seed,status='completed',success=False,control_steps=400,
                   wall_seconds=1.,plans=50,termination='environment_done',reward_sum=0.,
                   inference_seconds=.5,peak_gpu_allocated_gib=3.) for seed in (21001,21002,21003)]
        self.assertEqual(wilson([False]*3)[0],0.)
        self.assertEqual(wilson([True]*3)[1],1.)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            write_reports(root,rows,3)
            self.assertTrue((root/'pilot-dashboard.png').stat().st_size>1000)
            self.assertTrue((root/'pilot-dashboard.svg').exists())
            self.assertIn('0 / 3',(root/'report.md').read_text(encoding='utf-8'))
