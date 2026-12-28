"""Limited real simulator API check; no dataset or learned policy is evaluated."""
import json,os,sys,types
from pathlib import Path
os.environ['MUJOCO_GL']='egl';os.environ['MUJOCO_EGL_DEVICE_ID']='0'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['XDG_CACHE_HOME']='/tmp/sg-recover-square-component-cache'
dependency_stub=False
try:import h5py
except ImportError:
    # No HDF5 operation is performed in this geometry/camera/grasp API check.
    sys.modules['h5py']=types.ModuleType('h5py');dependency_stub=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import numpy as np
import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from sg_recover.square_scene import SquareScene,square_demonstration_look

environment=None
try:
    with square_demonstration_look():
        environment=suite.make('NutAssemblySquare',robots='Panda',
            controller_configs=load_composite_controller_config(controller='BASIC'),
            has_renderer=False,has_offscreen_renderer=True,use_camera_obs=True,
            camera_names=['agentview','robot0_eye_in_hand'],camera_heights=84,camera_widths=84,
            horizon=10,hard_reset=False)
    scene=SquareScene(environment);observation=scene.reset()
    for _ in range(2):scene.step(np.zeros(7));observation=scene.observe()
    assert scene.nut.name=='SquareNut' and np.isfinite(scene.can_position()).all()
    assert observation['agentview_image'].shape==(84,84,3)
    assert isinstance(scene.grasped(),bool)
    value=dict(status='passed_limited_square_component',physical_steps=2,named_object=scene.nut.name,
        square_position=scene.can_position().tolist(),grasp_access=scene.grasped(),
        camera_shapes={k:list(observation[k].shape) for k in ('agentview_image','robot0_eye_in_hand_image')},
        h5py_import_stub_for_unused_data_dependency=dependency_stub,
        dataset_read=False,learned_policy_loaded=False,absolute_controller_validated=False)
    print(json.dumps(value,indent=2))
finally:
    if environment is not None:environment.close()
