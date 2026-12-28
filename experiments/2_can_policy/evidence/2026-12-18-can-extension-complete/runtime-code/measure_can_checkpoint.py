"""Matched recorded-observation panel for the original and extended Can EMA weights."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLBACKEND', 'Agg')

import argparse
import gc
import json
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch
from evaluate_policy_pilot import load_policy
from diagnose_saved_policy import plot_cameras, plot_window
from sg_recover.extension_records import select_comparison_panel
from sg_recover.policy_diagnostics import action_errors, aggregate_errors, render_diagnostics
from sg_recover.policy_pilot import validate_training_artifacts
from sg_recover.training_data import DemonstrationWindows, normalize
from sg_recover.training_records import file_sha256, write_csv, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','artifacts','source-root','output','stage-config'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();sys.path.insert(0,str(args.source_root))
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    config=json.loads(args.stage_config.read_text())
    record=validate_training_artifacts(args.artifacts,tasks=['can'],allow_paused=True)['can']['record']
    checks={args.artifacts/'can/best.pt':record['sha256'],
        args.dataset/'can/ph/image_abs.hdf5':record['identity']['source_data_sha256'],
        args.dataset/'splits/can.json':record['identity']['split_sha256'],
        args.artifacts/'can/normalizer.json':record['identity']['normalizer_sha256'],
        args.source_root/'source-manifest.json':record['identity']['source_manifest_sha256']}
    summary=dict(kind='can_checkpoint_comparison_panel',status='running',checkpoint=record,
        completed_predictions=0,training_started=False,simulator_started=False)
    rows=[];started=time.perf_counter()
    write_json(output/'summary.json',summary)
    try:
        for path,digest in checks.items():
            if file_sha256(path)!=digest:raise ValueError('Checkpoint/data/source mismatch: '+str(path))
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
        policy,identity=load_policy(args.source_root,'can',args.artifacts/'can/best.pt')
        if identity!=record['identity']:raise ValueError('Loaded weight identity differs')
        normalizer=json.loads((args.artifacts/'can/normalizer.json').read_text())
        fit=DemonstrationWindows(args.dataset,'can','fit');val=DemonstrationWindows(args.dataset,'can','validation')
        if normalizer.get('fit_only') is not True or normalizer['fit_trajectories']!=fit.split['fit']:
            raise ValueError('Expected original fit-only normalizer')
        panel=select_comparison_panel(fit,val)
        write_json(output/'selected-windows.json',panel)
        summary['planned_predictions']=len(panel)*len(config['prediction_seeds'])
        figures=output/'figures';figures.mkdir();images=[]
        for selection in panel:
            view=fit if selection['partition']=='fit' else val
            sample=view[selection['window_index']]
            obs={k:torch.from_numpy(v[None]).to('cuda:0') for k,v in sample['obs'].items()}
            for key,value in dict(sample['obs'],action=sample['action']).items():
                tensor=torch.from_numpy(value[None]).to('cuda:0')
                actual=policy.normalizer[key].normalize(tensor).detach().cpu().numpy()[0]
                np.testing.assert_allclose(actual,normalize(value,normalizer['parameters'][key]),rtol=2e-5,atol=2e-5)
            common=dict(task='can',partition=selection['partition'],cohort=selection['cohort'],
                        window_index=selection['window_index'],demo=selection['demo'],start=selection['start'])
            images.append((selection['partition'],selection,sample))
            for seed in config['prediction_seeds']:
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                policy.reset();policy.global_eps=None
                torch.cuda.synchronize();tick=time.perf_counter()
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16,enabled=True):
                    prediction=policy.predict_action(obs)['action_pred'].float().cpu().numpy()[0]
                torch.cuda.synchronize();seconds=time.perf_counter()-tick
                with (output/'predictions.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(common,prediction_seed=seed,inference_seconds=seconds,
                        prediction=prediction.tolist(),reference=sample['action'].tolist()),allow_nan=False)+'\n')
                for r in action_errors(prediction,sample['action'],normalizer['parameters']['action']):
                    rows.append(dict(common,method='policy',prediction_seed=seed,inference_seconds=seconds,**r))
                summary['completed_predictions']+=1
                write_json(output/'summary.json',summary)
                print('Can recorded panel',summary['completed_predictions'],'/',summary['planned_predictions'],selection['demo'],seed,flush=True)
                if seed==config['prediction_seeds'][0]:plot_window(figures,'can',selection['partition'],selection,sample['action'],prediction)
        plot_cameras(figures,'can',images)
        write_csv(output/'cohort-metrics.csv',aggregate_errors([dict(r,partition=r['partition']+':'+r['cohort']) for r in rows]))
        summary['status']='completed_diagnostic'
        del policy;gc.collect();torch.cuda.empty_cache()
    except Exception as error:
        summary.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise
    finally:
        summary['elapsed_seconds']=time.perf_counter()-started
        render_diagnostics(output,rows,summary)


if __name__=='__main__':main()
