import ast,json,tempfile,unittest
from pathlib import Path
from sg_recover.recovery_inputs import verify_calibration
from sg_recover.training_records import file_sha256


class RecoveryInputTests(unittest.TestCase):
    def test_calibration_identity_settings_hash_and_separation_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'band.npz').write_bytes(b'fixture band, not a real fitted artifact')
            settings=dict(sampler_steps=20,sample_autocast=True,demonstration_look=True)
            original=dict(status='completed_calibration',identity=dict(policy_checkpoint_sha256='policy',
                score_models_sha256='scores',policy_settings=settings),band_sha256=file_sha256(root/'band.npz'),
                shape_seeds=list(range(20000,20100)),quantile_seeds=list(range(20100,20200)),alpha=.05,band_quantile=2.)
            def put(record):(root/'summary.json').write_text(json.dumps(record))
            put(original);verify_calibration(root,'policy','scores',settings,[30000,30001])
            for changes in (dict(status='partial_calibration'),dict(band_sha256='wrong'),dict(band_quantile=None),
                            dict(quantile_seeds=list(range(20000,20100)))):
                put(dict(original,**changes))
                with self.assertRaises(ValueError):verify_calibration(root,'policy','scores',settings,[30000])
            put(original)
            with self.assertRaises(ValueError):verify_calibration(root,'other','scores',settings,[30000])
            with self.assertRaises(ValueError):verify_calibration(root,'policy','scores',dict(settings,sampler_steps=100),[30000])
            with self.assertRaises(ValueError):verify_calibration(root,'policy','scores',settings,[20001])

    def test_generated_notebook_is_parseable_and_uses_real_inputs(self):
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/4_rewind/notebooks/15_can_recovery_integration_pilot.ipynb').read_text(encoding='utf-8'))
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for code in codes:ast.parse(code)
        setup=next(c for c in codes if 'EXPECTED_SOURCE =' in c)
        embedded=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED')
        runner=embedded['run_can_recovery_pilot.py']
        self.assertIn('FrozenScoreModels.from_bundle',runner)
        self.assertIn('verify_calibration(',runner)
        self.assertNotIn('ScriptedModels',runner)
        self.assertNotIn('fit_band(',runner)
        self.assertIn('30000,30001',runner)
        self.assertIn('for method in Method:',runner)
        for name,text in embedded.items():
            ast.parse(text)
            if name.endswith('__init__.py'):continue
            target=root/('src' if name.startswith('sg_recover/') else 'scripts')/name
            self.assertEqual(target.read_text(encoding='utf-8'),text)
        self.assertIn('if not INPUTS_OK',setup)
        self.assertLess(next(i for i,c in enumerate(codes) if 'from zipfile' in c),len(codes)-1)


if __name__=='__main__':unittest.main()
