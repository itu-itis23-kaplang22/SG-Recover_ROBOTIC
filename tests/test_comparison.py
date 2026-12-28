import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import contextlib
import io
import os
import sys
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from sg_recover.comparison_records import (METHODS,CONDITIONS,atomic_json,completed_record,
    digest,episode_key,jobs,make_protocol,snapshot_archive,summarize)


def row(condition,method,seed,success=True,status='completed',identity='same'):
    return dict(condition=condition,method=method,seed=seed,success=success,status=status,
        steps=120,rewinds=1,selection_seconds=[.1,.2],initial_state_sha256=identity,
        recovery_rank_selections=2,memory_penalty_selections=int(method=='failure_aware'))


class ComparisonTests(unittest.TestCase):
    def test_protocol_locks_all_methods_conditions_seed_pairs_and_source(self):
        protocol=make_protocol();blocks=jobs(protocol)
        self.assertEqual(len(blocks)*7,175)
        self.assertEqual(len({episode_key(j['seed'],j['condition'],m) for j in blocks for m in j['methods']}),175)
        self.assertTrue(all(set(j['methods'])==set(METHODS) for j in blocks))
        self.assertNotEqual(blocks[0]['methods'],blocks[1]['methods'])
        self.assertEqual(digest(protocol),digest(make_protocol()))
        self.assertNotEqual(digest(protocol),digest(make_protocol(source_hashes={'changed':'source'})))
        self.assertFalse(protocol['initial_shift_outside_training_distribution_verified'])
        with self.assertRaises(ValueError):make_protocol(seeds_per_condition=0)
        with self.assertRaises(ValueError):make_protocol(workers=3)

    def test_analysis_keeps_errors_and_missing_out_of_completed_rate_and_fixed_family(self):
        protocol=make_protocol(seeds_per_condition=2)
        records=[row(CONDITIONS[0],'sg_recover',50000),row(CONDITIONS[0],'random_k',50000,False),
                 row(CONDITIONS[0],'sg_recover',50001,None,'error')]
        result=summarize(protocol,records)
        group=next(g for g in result['groups'] if g['condition']==CONDITIONS[0] and g['method']=='sg_recover')
        self.assertEqual((group['planned'],group['completed'],group['errors']),(2,1,1))
        self.assertEqual(group['success_rate'],1.)
        self.assertEqual((group['planned_success_lower'],group['planned_success_upper']),(.5,1.))
        contrast=next(r for r in result['contrasts'] if r['condition']==CONDITIONS[0] and r['b']=='random_k')
        self.assertEqual((contrast['paired_n'],contrast['missing_or_error_pairs'],contrast['difference']),(1,1,1.))
        self.assertEqual(contrast['family_size'],12)
        self.assertEqual(result['errors'],1)
        self.assertTrue(all(g['success_rate'] is None for g in result['groups'] if not g['completed']))
        with self.assertRaises(ValueError):summarize(protocol,records+[records[0]])

    def test_mismatched_initial_states_exclude_pair_without_erasing_outcomes(self):
        protocol=make_protocol(seeds_per_condition=1)
        records=[row('nominal','sg_recover',50000,identity='a'),row('nominal','early_abort',50000,identity='b')]
        result=summarize(protocol,records)
        self.assertEqual(result['completed'],2);self.assertEqual(len(result['pairing_errors']),1)
        self.assertTrue(all(r['paired_n']==0 for r in result['contrasts']))

    def test_resume_checks_bytes_protocol_and_required_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            evidence={}
            for name in ('engine-result.json','physical-steps.jsonl','rollout.mp4'):
                data=b'fixture';(folder/name).write_bytes(data);evidence[name]=hashlib.sha256(data).hexdigest()
            value=dict(status='completed',success=False,protocol_sha256='locked',evidence_sha256=evidence)
            atomic_json(folder/'episode.json',value)
            self.assertFalse(completed_record(folder,'locked')['success'])
            with self.assertRaises(ValueError):completed_record(folder,'different')
            (folder/'rollout.mp4').write_bytes(b'changed')
            with self.assertRaises(ValueError):completed_record(folder,'locked')
            atomic_json(folder/'episode.json',dict(value,status='error'))
            self.assertIsNone(completed_record(folder,'locked'))

    def test_archive_snapshots_partial_telemetry_and_excludes_active_video_weights_and_zip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'run';root.mkdir();active=root/'active';active.mkdir()
            (active/'rollout.mp4').write_bytes(b'not closed yet')
            (active/'physical-steps.jsonl').write_text('{}\n')
            (root/'weights.pt').write_bytes(b'not report material');(root/'nested.zip').write_bytes(b'not nested')
            (root/'status.json').write_text('{}')
            destination=root/'partial-comparison-report.zip'
            snapshot_archive(root,destination)
            with ZipFile(destination) as archive:
                names=archive.namelist()
                self.assertIn('active/physical-steps.jsonl',names);self.assertNotIn('active/rollout.mp4',names)
                self.assertNotIn('weights.pt',names);self.assertNotIn('nested.zip',names)
                for record in json.loads(archive.read('archive-inventory.json')):
                    self.assertEqual(hashlib.sha256(archive.read(record['path'])).hexdigest(),record['sha256'])

    def test_notebook_embeds_tested_sources_limits_and_archive_before_preview(self):
        root=Path(__file__).resolve().parents[1]
        notebook=json.loads((root/'experiments/5_comparison/notebooks/17_can_comparison_ablation.ipynb').read_text(encoding='utf-8'))
        codes=[c['source'] for c in notebook['cells'] if c['cell_type']=='code']
        for code in codes:ast.parse(code)
        setup=next(c for c in codes if c.startswith('EXPECTED_SOURCE ='))
        embedded=next(ast.literal_eval(n.value) for n in ast.parse(setup).body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED')
        for name in ('run_can_comparison.py','sg_recover/engine.py','sg_recover/comparison_records.py','sg_recover/disturbances.py'):
            path=root/('src' if name.startswith('sg_recover/') else 'scripts')/name
            self.assertEqual(embedded[name],path.read_text(encoding='utf-8'))
        self.assertIn('timeout=900',codes[0]);self.assertIn('RESUME_RUN = None',codes[0])
        self.assertIn('--calibration',codes[2]);self.assertIn('snapshot_archive(run_root,archive)',codes[-2])
        self.assertIn('videos[:8]',codes[-1])

    def test_fixture_tables_and_figures_handle_zero_results_and_partial_pairs(self):
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('comparison_runner_fixture',root/'scripts/run_can_comparison.py')
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary);protocol=make_protocol(seeds_per_condition=1)
            runner.write_tables(output,protocol,[]);runner.figures(output,protocol,[])
            self.assertEqual(len(list((output/'figures').glob('*.png'))),4)
            values=[row('nominal','sg_recover',50000),row('nominal','early_abort',50000,False)]
            runner.write_tables(output,protocol,values);runner.figures(output,protocol,values)
            self.assertTrue((output/'ablation-comparisons.csv').is_file())
            self.assertEqual(json.loads((output/'analysis.json').read_text())['completed'],2)

    def test_missing_inputs_reach_a_real_archive_without_setup_or_gpu(self):
        root=Path(__file__).resolve().parents[1]
        notebook=json.loads((root/'experiments/5_comparison/notebooks/17_can_comparison_ablation.ipynb').read_text(encoding='utf-8'))
        codes=[c['source'] for c in notebook['cells'] if c['cell_type']=='code']
        ipython=types.ModuleType('IPython');display=types.ModuleType('IPython.display')
        display.display=lambda *a,**k:None;display.FileLink=str;ipython.display=display
        before=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                work=Path(directory)/'working';work.mkdir();inputs=Path(directory)/'input';inputs.mkdir()
                scope={}
                with patch.dict(sys.modules,{'IPython':ipython,'IPython.display':display}),contextlib.redirect_stdout(io.StringIO()), \
                        patch('subprocess.run',side_effect=AssertionError('No setup without inputs')):
                    exec(codes[0].replace("'/kaggle/working'",repr(str(work))).replace("'/kaggle/input'",repr(str(inputs))),scope)
                    self.assertFalse(scope['INPUTS_OK'])
                    for code in codes[1:-1]:exec(code,scope)
                archive=work/'sg-recover-comparison-ablation-report.zip'
                with ZipFile(archive) as zipped:
                    self.assertIn('setup-error.json',zipped.namelist())
                    self.assertIn('runtime-code/run_can_comparison.py',zipped.namelist())
                    self.assertIn('comparison-protocol.json',zipped.namelist())
                    self.assertFalse(any(name.endswith('.pt') for name in zipped.namelist()))
            finally:os.chdir(before)

    def test_real_engine_logs_rank_memory_and_candidate_evidence(self):
        import numpy as np
        from sg_recover.engine import Method,Config,run_episode
        from sg_recover.calibration import Band
        from sg_recover.live_recovery import LiveRecoveryEnvironment
        from sg_recover.training_data import encode_actions
        root=Path(__file__).resolve().parents[1]
        spec=importlib.util.spec_from_file_location('disturbance_test_fixture',root/'tests/test_disturbances.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        class Models:
            calls=0
            def detect(self,o):self.calls+=1;return 2. if self.calls==3 else 0.
            def sample(self,o,count,rng):return np.tile(encode_actions([.1,0,1.,0,0,0,1.]),(count,16,1))
            def score(self,o,chunks):return np.arange(len(chunks),dtype=float)
        for method,mode in [(Method.FAILURE,'failure_aware'),(Method.ABORT,'rank')]:
            scene=module.FakeScene()
            adapter=LiveRecoveryEnvironment(lambda s,c:scene,lambda x:x,bounds=[[-1,-1,.5],[1,1,2]],budget=80)
            result=run_episode(adapter,Models(),Band(np.zeros(80),np.ones(80),1.,.05),method,1,config=Config(budget=80))
            actions=[e for e in result.events if e['kind']=='action' and e['recovery']]
            self.assertTrue(actions)
            self.assertTrue(all(e['selection_mode']==mode for e in actions))
            self.assertTrue(any(e['failed_counterparts']>0 for e in actions))
            self.assertEqual(len(actions[0]['candidate_scores']),8)
            self.assertEqual(np.shape(actions[0]['selected_chunk_normalized']),(16,10))


if __name__=='__main__':unittest.main()
