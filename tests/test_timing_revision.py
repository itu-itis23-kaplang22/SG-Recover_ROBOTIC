import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import contextlib,io,os,sys,types
from unittest.mock import patch
import numpy as np
from sg_recover.comparison_records import make_protocol,jobs,summarize
from sg_recover.extended_records import make_protocol as extended
from sg_recover.disturbances import DisturbedCanScene,ProbeDisturbances

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('timing_fake',ROOT/'tests/test_disturbances.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)

class TimingRevisionTests(unittest.TestCase):
    def test_corrected_events_use_separate_clocks_without_extra_resets(self):
        config=ProbeDisturbances(**make_protocol()['disturbances'])
        raw=fixture.FakeScene();scene=DisturbedCanScene(raw,'object_displacement',config);scene.reset()
        for _ in range(60):scene.step(np.ones(7));scene.observe()
        self.assertEqual([(e['kind'],e['cumulative_step']) for e in scene.events],[('one_time_object_displacement',24)])
        self.assertEqual(raw.resets,1)
        raw=fixture.FakeScene();scene=DisturbedCanScene(raw,'gripper_open',config);scene.reset()
        for _ in range(60):scene.step(np.ones(7));scene.observe()
        self.assertEqual([i for i,a in enumerate(raw.commands) if a[6]==-1],list(range(48,56)))
        self.assertEqual([e['cumulative_step'] for e in scene.events],[48,56])
        for command in raw.commands:np.testing.assert_array_equal(command[:6],np.ones(6))

    def test_only_affected_conditions_and_original_seed_pairs_are_planned(self):
        plan=make_protocol(correction_only=True)
        self.assertEqual(plan['conditions'],['object_displacement','gripper_open'])
        self.assertEqual(len(jobs(plan))*7,70)
        self.assertEqual(summarize(plan,[])['planned'],70)
        other=extended(correction_only=True)
        self.assertEqual(len(other['seeds'])*len(other['methods'])*len(other['conditions']),72)
        self.assertEqual(plan['seeds'],make_protocol()['seeds'])
        self.assertNotEqual(plan,make_protocol())

    def test_generated_correction_cells_validate_against_runtime_protocol(self):
        for name,make in [('17_can_comparison_ablation',make_protocol),('19_can_parameter_ablations',extended)]:
            nb=json.loads((ROOT/'experiments/5_comparison/notebooks'/(name+'_timing_v2.ipynb')).read_text(encoding='utf-8'))
            for c in nb['cells']:
                if c['cell_type']=='code':ast.parse(c['source'])
            code=next(c['source'] for c in nb['cells'] if c['cell_type']=='code')
            self.assertIn("protocol['correction_only']=True",code)
            self.assertIn('RESUME_RUN = None',code)
            display=types.ModuleType('IPython.display');display.display=lambda *a,**k:None;display.FileLink=str
            ipython=types.ModuleType('IPython');ipython.display=display
            before=Path.cwd()
            with tempfile.TemporaryDirectory() as temporary:
                try:
                    work=Path(temporary)/'work';work.mkdir();inputs=Path(temporary)/'input';inputs.mkdir();scope={}
                    with patch.dict(sys.modules,{'IPython':ipython,'IPython.display':display}),contextlib.redirect_stdout(io.StringIO()):
                        exec(code.replace("'/kaggle/working'",repr(str(work))).replace("'/kaggle/input'",repr(str(inputs))),scope)
                    plan=scope['protocol']
                    self.assertEqual(plan,make(correction_only=True,seeds_per_condition=len(plan['seeds']),
                        max_hours=plan['max_hours'],workers=plan['workers'],source_hashes=plan['source_hashes']))
                finally:os.chdir(before)
            setup=next(c['source'] for c in nb['cells'] if c['cell_type']=='code' and c['source'].startswith('EXPECTED_SOURCE ='))
            values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED'}
            for mod in ('disturbances','comparison_records'):
                self.assertEqual(values['EMBEDDED']['sg_recover/'+mod+'.py'],(ROOT/'src/sg_recover'/(mod+'.py')).read_text(encoding='utf-8'))

    def test_demo_rejects_wrong_checkpoint_or_unfinished_episode(self):
        spec=importlib.util.spec_from_file_location('short_demo',ROOT/'scripts/export_short_demo.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);video=folder/'seed-1.mp4';video.write_bytes(b'video')
            weights=folder/'best.pt';weights.write_bytes(b'weights')
            episode=folder/'seed-1.json';episode.write_text(json.dumps(dict(status='completed',success=True,seed=1)))
            row,note=module.validate_episode(video,episode,weights,module.sha256(weights),'square')
            self.assertTrue(row['success']);self.assertIn('Confirm parent request',note)
            with self.assertRaises(ValueError):module.validate_episode(video,episode,weights,'0'*64,'square')
            episode.write_text(json.dumps(dict(status='error',success=False)))
            with self.assertRaises(ValueError):module.validate_episode(video,episode,weights,module.sha256(weights),'square')

if __name__=='__main__':unittest.main()
