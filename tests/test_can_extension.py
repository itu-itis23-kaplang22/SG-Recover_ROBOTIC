"""Guard continuation clocks, paired comparisons and durable evidence without CUDA."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

import numpy as np

from sg_recover.extension_records import (create_small_archive,extension_config,paired_action_rows,
    render_extension_report,select_comparison_panel,stage_learning_rate)
from sg_recover.policy_diagnostics import action_errors,aggregate_errors
from sg_recover.policy_pilot import validate_training_artifacts
from sg_recover.training_data import encode_actions
from sg_recover.training_records import write_csv,write_json


class CanExtensionTests(unittest.TestCase):
    def test_schedule_restarts_explicit_stage_clock_and_rejects_old_steps(self):
        self.assertAlmostEqual(stage_learning_rate(1001,1000,2500,100,3e-5),3e-7)
        self.assertEqual(stage_learning_rate(1100,1000,2500,100,3e-5),3e-5)
        self.assertEqual(stage_learning_rate(3500,1000,2500,100,3e-5),0)
        with self.assertRaises(ValueError):stage_learning_rate(1000,1000,2500,100,3e-5)
        with self.assertRaises(ValueError):stage_learning_rate(3501,1000,2500,100,3e-5)

    def test_extension_preserves_sampling_and_effective_batch(self):
        parent=dict(seed=1103,batch_size=1,accumulation_steps=8,max_steps=1000,tasks=['can','square'])
        stage=dict(additional_steps=2500,warmup_steps=100,learning_rate=3e-5,training_wall_seconds=7200,
            validate_every=500,checkpoint_every=250,flow_validation_windows=16)
        config=extension_config(parent,stage,1000)
        self.assertEqual(config['max_steps'],3500)
        self.assertEqual(config['tasks'],['can'])
        self.assertEqual((config['seed'],config['batch_size'],config['accumulation_steps']),(1103,1,8))
        self.assertEqual(parent['max_steps'],1000)
        with self.assertRaises(ValueError):extension_config(parent,dict(stage,additional_steps=1),1000)

    def test_panel_keeps_historic_windows_and_adds_without_duplicate_offsets(self):
        def view(n,partition):
            return SimpleNamespace(indices=[(f'demo_{d}',s,30) for d in range(n) for s in range(-1,22)],partition=partition)
        panel=select_comparison_panel(view(160,'fit'),view(40,'validation'))
        self.assertEqual(sum(r['cohort']=='historic' for r in panel),6)
        self.assertGreater(sum(r['cohort']=='additional' for r in panel),0)
        self.assertEqual(len(panel),len({(r['partition'],r['window_index']) for r in panel}))

    def test_can_only_paused_artifacts_need_explicit_permission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'can').mkdir()
            (root/'can/best.pt').write_bytes(b'weights')
            write_json(root/'summary.json',dict(status='paused'))
            write_json(root/'can/checkpoints.json',dict(best=dict(kind='ema_policy_weights',file='best.pt',bytes=7)))
            with self.assertRaises(ValueError):validate_training_artifacts(root,tasks=['can'])
            self.assertEqual(set(validate_training_artifacts(root,tasks=['can'],allow_paused=True)),{'can'})
            with self.assertRaises(FileNotFoundError):validate_training_artifacts(root,allow_paused=True)
            (root/'can/best.pt').write_bytes(b'bad')
            with self.assertRaises(ValueError):validate_training_artifacts(root,tasks=['can'],allow_paused=True)

    def action_row(self):
        return dict(partition='validation',cohort='historic',window_index=5,demo='demo_1',start=4,
            prediction_seed=31001,offset=1,executed=True,position_error_m=.04,rotation_error_deg=12.,
            gripper_absolute_error=.3,normalized_mse=.1)

    def test_pairing_uses_exact_windows_seeds_and_offsets(self):
        before=self.action_row();after=dict(before,position_error_m=.01)
        row=paired_action_rows([before],[after])[0]
        self.assertAlmostEqual(row['position_error_m_change'],-.03)
        with self.assertRaises(ValueError):paired_action_rows([before],[dict(after,prediction_seed=31002)])
        with self.assertRaises(ValueError):paired_action_rows([before,before],[after])

    def test_archive_retains_small_evidence_and_excludes_all_weight_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'run';root.mkdir()
            (root/'events.jsonl').write_bytes(b'{"step":1}\n')
            (root/'last.pt').write_bytes(b'state')
            (root/'best.pt.partial').write_bytes(b'partial')
            (root/'__pycache__').mkdir();(root/'__pycache__/cache.pyc').write_bytes(b'cache')
            path=Path(temporary)/'report.zip'
            result=create_small_archive(root,path)
            with ZipFile(path) as zipped:
                self.assertEqual(set(zipped.namelist()),{'run/events.jsonl','run/output-inventory.json'})
                self.assertEqual(zipped.read('run/events.jsonl'),b'{"step":1}\n')
            self.assertEqual(len(json.loads((root/'output-inventory.json').read_text())['weight_files']),2)
            self.assertGreater(result['bytes'],0)

    def test_report_handles_partial_then_paired_completed_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            write_json(root/'pipeline-status.json',dict(status='failed',phases=[]))
            render_extension_report(root)
            self.assertIn('failed',(root/'report.md').read_text())
            target=encode_actions(np.zeros((16,7)))
            for phase in ('before','after'):
                folder=root/'offline'/phase;folder.mkdir(parents=True)
                rows=[dict(task='can',partition='validation',cohort='historic',window_index=5,demo='demo_1',start=4,
                    prediction_seed=31001,method='policy',**r) for r in action_errors(target,target,{'scale':1,'offset':0})]
                write_csv(folder/'action-errors.csv',rows);write_csv(folder/'metrics.csv',aggregate_errors(rows))
                live=root/'live'/phase;live.mkdir(parents=True)
                write_csv(live/'episodes.csv',[dict(task='can',seed=21001,status='completed',success=False,control_steps=400)])
            render_extension_report(root)
            self.assertTrue((root/'paired-live-outcomes.csv').is_file())
            self.assertTrue((root/'comparison-figures/paired-offline-errors.svg').is_file())
            self.assertIn('data:image/png;base64,',(root/'report.html').read_text())

    def test_notebook_embeds_current_sources_and_archives_before_video_preview(self):
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/2_can_policy/notebooks/08_can_continue_compare.ipynb').read_text(encoding='utf-8'))
        sources=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
        self.assertIn("working/'sg-recover-can-extension'",sources[0])
        self.assertIn('additional_steps=2500',sources[0])
        archive=next(i for i,s in enumerate(sources) if 'with ZipFile(archive' in s)
        preview=next(i for i,s in enumerate(sources) if 'display(HTML(' in s)
        self.assertLess(archive,preview)
        tree=ast.parse(sources[1]);embedded=ast.literal_eval(next(n.value for n in tree.body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EMBEDDED'))
        for name,text in embedded.items():
            if name=='sg_recover/__init__.py':continue
            path=root/'src'/name if name.startswith('sg_recover/') else root/'scripts'/name
            self.assertEqual(text,path.read_text(encoding='utf-8'),name)
        pipeline=embedded['run_can_extension_pipeline.py']
        self.assertIn("offline('before',args.artifacts)",pipeline)
        self.assertIn("offline('after',root/'artifacts')",pipeline)
        self.assertIn('save_all_videos=True',pipeline)

    def test_real_orchestrator_preserves_reports_on_success_and_training_failure(self):
        # Only child GPU work is replaced by explicit fixtures. The actual
        # subprocess orchestration, phase records, failure handling and ZIP run.
        project=Path(__file__).resolve().parents[1]
        fixture=r'''
import json,os,sys
from pathlib import Path
args=dict(zip(sys.argv[1::2],sys.argv[2::2]))
out=Path(args['--output']);out.mkdir(parents=True)
name=Path(__file__).stem
if name=='continue_can_policy':
    failed=os.environ.get('TEST_FAIL_TRAINING')=='1'
    (out/'summary.json').write_text(json.dumps(dict(status='failed' if failed else 'completed_stage',
        training_started=not failed,completed_additional_steps=2,selected_best_step=1002)))
    if failed:sys.exit(9)
    (out/'can').mkdir();(out/'can/last.pt').write_bytes(b'fixture state')
else:
    (out/'summary.json').write_text(json.dumps(dict(status='fixture_completed')))
print('fixture phase',name)
'''
        for fail in (False,True):
            with tempfile.TemporaryDirectory() as temporary:
                base=Path(temporary);code=base/'code';code.mkdir();run=base/'run';run.mkdir()
                shutil.copyfile(project/'scripts/run_can_extension_pipeline.py',code/'run_can_extension_pipeline.py')
                for name in ('simulator_smoke','measure_can_checkpoint','continue_can_policy','evaluate_policy_pilot'):
                    (code/(name+'.py')).write_text(fixture,encoding='utf-8')
                config=base/'config.json';write_json(config,dict(live_seeds=[21001,21002,21003]))
                archive=base/'report.zip'
                env=dict(os.environ,PYTHONPATH=str(project/'src'),TEST_FAIL_TRAINING='1' if fail else '0')
                result=subprocess.run([sys.executable,str(code/'run_can_extension_pipeline.py'),
                    '--run-root',str(run),'--dataset',str(base/'dataset'),'--artifacts',str(base/'parent'),
                    '--source-root',str(base/'source'),'--config',str(config),'--archive',str(archive)],
                    env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                status=json.loads((run/'pipeline-status.json').read_text())
                self.assertEqual(status['status'],'failed' if fail else 'completed',result.stdout)
                self.assertEqual(len(status['phases']),3 if fail else 6,result.stdout)
                self.assertEqual(result.returncode!=0,fail,result.stdout)
                with ZipFile(archive) as zipped:
                    self.assertIn('run/pipeline-status.json',zipped.namelist())
                    self.assertIn('run/report.html',zipped.namelist())
                    self.assertFalse(any(name.endswith('.pt') for name in zipped.namelist()))
                if not fail:self.assertTrue((run/'artifacts/can/last.pt').is_file())
