import ast,contextlib,io,json,os,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from sg_recover.extended_records import make_protocol,jobs,summarize


class ExtendedExperimentTests(unittest.TestCase):
    def test_prespecified_parameter_values_and_fresh_seed_separation(self):
        plan=make_protocol();variants=plan['variants']
        self.assertEqual(len(variants),12);self.assertEqual(len(jobs(plan))*12,180)
        self.assertEqual({variants[f'sg_k{k}']['config']['candidates'] for k in (1,4,8,16)},{1,4,8,16})
        self.assertEqual({v['config']['penalty'] for k,v in variants.items() if k.startswith('fa_')},{0.,.5,1.,2.})
        self.assertEqual({variants[k]['config']['checkpoint_age'] for k in ('sg_k8','age8','age32','age64')},{8,16,32,64})
        self.assertGreaterEqual(min(plan['seeds']),60000)
        main=make_protocol(mode='main',seeds_per_condition=50)
        self.assertEqual(len(jobs(main))*7,1750);self.assertEqual(main['seeds'][0],52000)
        self.assertFalse(set(plan['seeds'])&set(main['seeds']))
        self.assertFalse(set(main['seeds'])&set(range(50000,50100)))

    def test_variant_pairs_and_missing_outcomes_remain_explicit(self):
        plan=make_protocol(seeds_per_condition=2)
        def row(method,success,status='completed'):
            return dict(condition='object_displacement',method=method,seed=60000,status=status,success=success,
                initial_state_sha256='same',steps=100,rewinds=1)
        result=summarize(plan,[row('sg_k4',True),row('sg_k8',False),row('fa_l0',None,'error')])
        contrast=next(r for r in result['contrasts'] if r['condition']=='object_displacement' and r['a']=='sg_k4')
        self.assertEqual((contrast['paired_n'],contrast['missing_or_error_pairs'],contrast['difference']),(1,1,1.))
        self.assertEqual(contrast['family_size'],50);self.assertEqual(result['errors'],1)
        self.assertEqual(result['planned'],120)
        with self.assertRaises(ValueError):summarize(plan,[row('sg_k8',True),row('sg_k8',True)])

    def test_both_notebook_modes_match_the_validated_protocol_and_archive_missing_inputs(self):
        root=Path(__file__).resolve().parents[1]
        notebook=json.loads((root/'experiments/5_comparison/notebooks/19_can_parameter_ablations.ipynb').read_text(encoding='utf-8'))
        codes=[c['source'] for c in notebook['cells'] if c['cell_type']=='code']
        for code in codes:ast.parse(code)
        display=types.ModuleType('IPython.display');display.display=lambda *a,**kw:None;display.FileLink=str
        ipython=types.ModuleType('IPython');ipython.display=display;before=Path.cwd()
        for mode in ('ablations','main'):
            with tempfile.TemporaryDirectory() as temporary:
                try:
                    work=Path(temporary)/'work';work.mkdir();inputs=Path(temporary)/'inputs';inputs.mkdir();scope={}
                    with patch.dict(sys.modules,{'IPython':ipython,'IPython.display':display}),contextlib.redirect_stdout(io.StringIO()), \
                            patch('subprocess.run',side_effect=AssertionError('No setup without inputs')):
                        code=codes[0].replace("MODE = 'ablations'",f"MODE = '{mode}'",1)
                        exec(code.replace("'/kaggle/working'",repr(str(work))).replace("'/kaggle/input'",repr(str(inputs))),scope)
                        plan=scope['protocol']
                        self.assertEqual(plan,make_protocol(mode=mode,seeds_per_condition=len(plan['seeds']),
                            max_hours=plan['max_hours'],workers=plan['workers'],source_hashes=plan['source_hashes']))
                        for code in codes[1:-1]:exec(code,scope)
                    with ZipFile(work/'sg-recover-extended-experiments-report.zip') as archive:
                        self.assertIn('runtime-code/run_can_extended.py',archive.namelist())
                        self.assertIn('setup-error.json',archive.namelist())
                finally:os.chdir(before)

    def test_embedded_runtime_uses_variant_config_and_declares_actual_plan_size(self):
        root=Path(__file__).resolve().parents[1]
        runtime=(root/'scripts/run_can_extended.py').read_text(encoding='utf-8');ast.parse(runtime)
        self.assertIn("Config(**protocol['variants'][method]['config'])",runtime)
        self.assertIn("Method(protocol['variants'][method]['method'])",runtime)
        self.assertIn("len(jobs(protocol))*len(protocol['methods'])",runtime)
        self.assertIn("mode=protocol['mode']",runtime)
        self.assertNotIn('exec(',runtime)
        notebook=json.loads((root/'experiments/5_comparison/notebooks/19_can_parameter_ablations.ipynb').read_text(encoding='utf-8'))
        setup=next(c['source'] for c in notebook['cells'] if c['cell_type']=='code' and c['source'].startswith('EXPECTED_SOURCE ='))
        embedded=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED')
        self.assertEqual(embedded['run_can_extended.py'],runtime)
        self.assertEqual(embedded['sg_recover/extended_records.py'],(root/'src/sg_recover/extended_records.py').read_text(encoding='utf-8'))


if __name__=='__main__':unittest.main()
