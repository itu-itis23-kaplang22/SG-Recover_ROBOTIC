"""One entry point: preflight, old/new measurements, continued training and report ZIP."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from sg_recover.extension_records import create_small_archive, render_extension_report
from sg_recover.training_records import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run-root','dataset','artifacts','source-root','config','archive'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--resume-stage-root',type=Path)
    args=parser.parse_args()
    root=args.run_root;code=Path(__file__).parent;config=json.loads(args.config.read_text())
    logs=root/'process-logs';logs.mkdir(exist_ok=True)
    status=dict(kind='can_extension_pipeline',status='running',phases=[],training_started=False,
        original_weights_modified=False,task_success_claimed=False)
    started=time.perf_counter()
    def phase(name,arguments):
        row=dict(phase=name,status='running');status['phases'].append(row)
        write_json(root/'pipeline-status.json',status)
        tick=time.perf_counter()
        with (logs/(name+'.log')).open('w') as log:
            process=subprocess.Popen(list(map(str,[sys.executable,*arguments])),env=dict(os.environ),
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            row['returncode']=process.wait()
        row.update(status='completed' if row['returncode']==0 else 'failed',elapsed_seconds=time.perf_counter()-tick)
        write_json(root/'pipeline-status.json',status)
        # Durable small reports at phase boundaries, before any notebook preview.
        try:render_extension_report(root)
        except Exception as error:
            write_json(root/'report-rendering-error.json',dict(error=str(error),traceback=traceback.format_exc()))
        create_small_archive(root,args.archive)
        if row['returncode']:raise RuntimeError('Phase failed: '+name+'; inspect its process log')
    def offline(name,artifacts):
        phase('offline-'+name,[code/'measure_can_checkpoint.py','--dataset',args.dataset,
            '--artifacts',artifacts,'--source-root',args.source_root,'--stage-config',args.config,
            '--output',root/'offline'/name])
    try:
        phase('simulator-preflight',[code/'simulator_smoke.py','--output',root/'simulator-preflight','--steps','20'])
        offline('before',args.artifacts)
        status['training_requested']=True
        command=[code/'continue_can_policy.py','--dataset',args.dataset,'--artifacts',args.artifacts,
            '--source-root',args.source_root,'--config',args.config,'--output',root/'artifacts']
        if args.resume_stage_root:command.extend(['--resume-stage-root',args.resume_stage_root])
        phase('continue-training',command)
        offline('after',root/'artifacts')
        # Matching live policies are evaluated after training so optimization starts promptly.
        for name,artifacts in (('before',args.artifacts),('after',root/'artifacts')):
            path=root/(name+'-pilot-config.json')
            write_json(path,dict(tasks=['can'],seeds=config['live_seeds'],max_steps=400,mixed_precision=True,
                allow_paused_training=name=='after',save_all_videos=True))
            phase('live-'+name,[code/'evaluate_policy_pilot.py','--config',path,'--dataset',args.dataset,
                '--artifacts',artifacts,'--source-root',args.source_root,'--output',root/'live'/name])
        training=json.loads((root/'artifacts/summary.json').read_text())
        status.update(status='completed' if training['status']=='completed_stage' else 'completed_with_paused_training',
            training_status=training['status'],completed_additional_steps=training['completed_additional_steps'],
            selected_best_step=training['selected_best_step'])
    except Exception as error:
        status.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise
    finally:
        if (root/'artifacts/summary.json').exists():
            training=json.loads((root/'artifacts/summary.json').read_text())
            status['training_started']=training.get('training_started',False)
        status['elapsed_seconds']=time.perf_counter()-started
        write_json(root/'pipeline-status.json',status)
        # Reporting errors are isolated so ZIP creation still gets an attempt.
        try:render_extension_report(root)
        except Exception as error:
            write_json(root/'report-rendering-error.json',dict(error=str(error),traceback=traceback.format_exc()))
        archive=create_small_archive(root,args.archive)
        print('PIPELINE STATUS:',status['status'],'REPORT ZIP:',archive['path'],flush=True)


if __name__=='__main__':main()
