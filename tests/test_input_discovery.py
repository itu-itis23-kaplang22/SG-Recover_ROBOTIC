import json,tempfile,unittest
from pathlib import Path
from sg_recover.input_discovery import discover_inputs


class InputDiscoveryTests(unittest.TestCase):
    def put(self,root,name,data):
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data));return p

    def test_missing_reports_individual_roles_and_rejected_old_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.put(root,'old/can/checkpoints.json',dict(best=dict(sha256='old',step=3500)))
            (root/'old/can/best.pt').write_bytes(b'fixture')
            self.put(root,'irrelevant/summary.json',[])
            (root/'calibration-report.zip').write_bytes(b'not read as code or a weight directory')
            result=discover_inputs(root,'new','scores')
            self.assertFalse(result['ready']);self.assertTrue(all(v=='missing' for v in result['states'].values()))
            self.assertEqual(result['observed'][0]['advertised_sha256'],'old')
            self.assertFalse(result['observed'][0]['accepted']);self.assertEqual(len(result['zip_files']),1)

    def test_all_four_actual_files_required_and_duplicate_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.put(root,'data/manifest.json',dict(kind='selective_official_demonstration_preparation',status='prepared'))
            self.put(root,'data/splits/can.json',{})
            p=root/'data/can/ph/image_abs.hdf5';p.parent.mkdir(parents=True);p.write_bytes(b'fixture')
            self.put(root,'train/can/checkpoints.json',dict(best=dict(sha256='p',step=10300)))
            (root/'train/can/best.pt').write_bytes(b'fixture')
            self.put(root,'scores/can/summary.json',dict(score_models_sha256='s'))
            self.put(root,'calibration/summary.json',dict(kind='can_calibration',status='completed_calibration',
                identity=dict(policy_checkpoint_sha256='p',score_models_sha256='s')))
            (root/'calibration/band.npz').write_bytes(b'fixture')
            result=discover_inputs(root,'p','s');self.assertEqual(result['states']['scores'],'missing')
            (root/'scores/can/score-models.pt').write_bytes(b'fixture')
            self.assertTrue(discover_inputs(root,'p','s')['ready'])
            self.put(root,'duplicate/can/checkpoints.json',dict(best=dict(sha256='p')))
            (root/'duplicate/can/best.pt').write_bytes(b'fixture')
            result=discover_inputs(root,'p','s');self.assertEqual(result['states']['policy'],'ambiguous')
            self.assertFalse(result['ready'])


if __name__=='__main__':unittest.main()
