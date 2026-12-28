import unittest
import numpy as np
from sg_recover.disturbances import DisturbedCanScene,ProbeDisturbances
from sg_recover.live_recovery import LiveRecoveryEnvironment
from sg_recover.engine import run_episode,Method,Config
from sg_recover.calibration import Band
from sg_recover.training_data import encode_actions


class FakeScene:
    def __init__(self):
        self.environment=self;self.sim=self;self.data=self;self.model=self
        self.cam_pos=np.array([[1.,2.,1.5]]);self.cam_bodyid=np.array([0]);self.commands=[];self.resets=0;self.mutations=0
        self.qpos=np.array([.1,-.2,.86,1.,0,0,0]);self.velocity=np.arange(6.);self.n=0
    def reset(self):self.qpos=np.array([.1,-.2,.86,1.,0,0,0]);self.resets+=1;return self.observe()
    def camera_name2id(self,name):return 0
    def get_joint_qpos(self,name):return self.qpos.copy()
    def set_joint_qpos(self,name,value):self.qpos=value.copy();self.mutations+=1
    def forward(self):pass
    def close(self):pass
    def step(self,action):self.commands.append(action.copy());self.n+=1;return 0.,False
    def observe(self):
        image=np.zeros((84,84,3),dtype=np.uint8)
        return dict(agentview_image=image,robot0_eye_in_hand_image=image.copy(),robot0_eef_pos=np.array([.1,0,1.]),
            robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_eef_quat_site=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=np.zeros(2))
    def can_position(self):return self.qpos[:3].copy()
    def success(self):return False
    def grasped(self):return False


class DisturbanceTests(unittest.TestCase):
    def test_notebook_has_no_weight_inputs_and_embeds_the_tested_components(self):
        import ast,json
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/4_rewind/notebooks/16_disturbance_components.ipynb').read_text(encoding='utf-8'))
        codes=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
        for code in codes:ast.parse(code)
        setup=next(c for c in codes if 'EMBEDDED =' in c)
        values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('EMBEDDED','REQUIREMENTS')}
        for name in ('probe_disturbances.py','sg_recover/disturbances.py'):
            path=root/('src' if name.startswith('sg_recover/') else 'scripts')/name
            self.assertEqual(values['EMBEDDED'][name],path.read_text(encoding='utf-8'))
        self.assertNotIn('torch==',values['REQUIREMENTS'])
        run=next(c for c in codes if 'subprocess.Popen' in c)
        self.assertIn('probe_disturbances.py',run)
        self.assertNotIn('--dataset',run);self.assertNotIn('--checkpoint',run)
        self.assertLess(next(i for i,c in enumerate(codes) if 'from zipfile' in c),len(codes)-1)

    def test_object_event_fires_once_inside_actual_engine_rewind(self):
        raw=FakeScene();scene=DisturbedCanScene(raw,'object_displacement',ProbeDisturbances(onset=18))
        def factory(seed,condition):scene.reset();return scene
        adapter=LiveRecoveryEnvironment(factory,lambda x:x,bounds=[[-1,-1,.5],[1,1,2]],budget=80)
        class Models:
            n=0
            def detect(self,o):self.n+=1;return 2. if self.n==3 else 0.
            def sample(self,o,count,rng):return np.tile(encode_actions([.1,0,1.,0,0,0,1.]),(count,16,1))
            def score(self,o,actions):return np.zeros(len(actions))
        result=run_episode(adapter,Models(),Band(np.zeros(80),np.ones(80),1.,.05),Method.BLIND,1,config=Config(budget=80))
        self.assertEqual((result.steps,result.rewind_steps,scene.steps),(80,30,80))
        self.assertEqual(raw.resets,1);self.assertEqual(raw.mutations,1)
        self.assertEqual(len(scene.events),1);self.assertEqual(scene.events[0]['cumulative_step'],18)
        np.testing.assert_allclose(raw.qpos[:3],[.1,-.16,.86]);np.testing.assert_array_equal(raw.velocity,np.arange(6.))
        np.testing.assert_array_equal(raw.qpos[3:],[1,0,0,0])

    def test_gripper_fault_has_exact_physical_window_and_preserves_other_actions(self):
        raw=FakeScene();scene=DisturbedCanScene(raw,'gripper_open',ProbeDisturbances(onset=2,gripper_duration=4));scene.reset()
        command=np.array([.1,0,1,0,3.,0,1.])
        for _ in range(8):scene.step(command);scene.observe()
        self.assertEqual([i for i,a in enumerate(raw.commands) if a[6]==-1.],[2,3,4,5])
        for a in raw.commands:np.testing.assert_array_equal(a[:6],command[:6])
        self.assertEqual([e['cumulative_step'] for e in scene.events],[2,6])
        self.assertEqual(command[6],1.)

    def test_camera_is_persistent_and_repeated_episode_reset_does_not_accumulate(self):
        raw=FakeScene();scene=DisturbedCanScene(raw,'camera_shift');scene.reset()
        np.testing.assert_allclose(raw.cam_pos[0],[1,2,1.6])
        for _ in range(10):scene.observe();scene.step(np.array([.1,0,1,0,0,0,1.]))
        np.testing.assert_allclose(raw.cam_pos[0],[1,2,1.6]);scene.reset()
        np.testing.assert_allclose(raw.cam_pos[0],[1,2,1.6]);self.assertEqual(len(scene.events),1)
        raw.cam_bodyid[0]=1
        with self.assertRaises(ValueError):scene.reset()

    def test_initial_shift_is_not_silently_declared_ood_and_invalid_envelope_does_not_move_object(self):
        raw=FakeScene();scene=DisturbedCanScene(raw,'initial_pose_shift');scene.reset()
        np.testing.assert_allclose(raw.qpos[:3],[.14,-.2,.86])
        self.assertFalse(scene.specification()['initial_shift_outside_training_distribution_verified'])
        scene=DisturbedCanScene(raw,'object_displacement',ProbeDisturbances(onset=0,object_translation=(10,0,0)))
        scene.reset();before=raw.qpos.copy()
        with self.assertRaises(ValueError):scene.step(np.zeros(7))
        np.testing.assert_array_equal(raw.qpos,before)

    def test_nominal_changes_neither_scene_nor_policy_random_stream(self):
        raw=FakeScene();scene=DisturbedCanScene(raw,'nominal');scene.reset()
        np.random.seed(42);expected=np.random.random(3);np.random.seed(42)
        scene.step(np.array([.1,0,1,0,0,0,1.]));scene.observe()
        np.testing.assert_array_equal(np.random.random(3),expected)
        self.assertEqual(scene.events,[]);self.assertEqual(raw.mutations,0)
        with self.assertRaises(ValueError):ProbeDisturbances(onset=-1)


if __name__=='__main__':unittest.main()
