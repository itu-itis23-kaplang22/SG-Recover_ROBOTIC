"""Explicit second-stage Can training with preserved parent state and a new schedule."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLBACKEND', 'Agg')

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback

import numpy as np
import torch
import train_image_policy as original
from sg_recover.extension_records import extension_config, stage_learning_rate
from sg_recover.policy_diagnostics import select_windows
from sg_recover.training_records import file_sha256, render_report, write_csv, write_json


class ExtensionTrainer(original.Trainer):
    def state(self):
        result=super().state()
        result['extension']=self.extension
        return result

    def resume_test(self):
        super().resume_test()
        path=self.output/'resume-test.json'
        result=json.loads(path.read_text())
        result.update(extension_identity=self.identity,global_step_after_gate=self.step)
        write_json(path,result)


def verify_parent(dataset, artifacts, source, output):
    metadata=json.loads((artifacts/'can/checkpoints.json').read_text())
    parent=metadata['last'];identity=parent['identity']
    if parent['kind']!='training_continuation' or parent['step']!=1000:
        raise ValueError('This stage expects the verified 1,000-update Can continuation')
    if metadata['best']['step']!=1000 or metadata['best']['identity']!=identity:
        raise ValueError('Expected the recorded Can step-1000 best/last pair')
    checks={artifacts/'can/last.pt':parent['sha256'],artifacts/'can/best.pt':metadata['best']['sha256'],
        artifacts/'can/normalizer.json':identity['normalizer_sha256'],
        dataset/'can/ph/image_abs.hdf5':identity['source_data_sha256'],
        dataset/'splits/can.json':identity['split_sha256'],source/'source-manifest.json':identity['source_manifest_sha256'],
        Path(original.__file__):identity['trainer_sha256'],
        Path(__file__).parent/'sg_recover/training_data.py':identity['input_implementation_sha256'],
        Path(__file__).parent/'sg_recover/training_records.py':identity['records_implementation_sha256']}
    for path,digest in checks.items():
        if not path.is_file() or file_sha256(path)!=digest:raise ValueError('Parent/source identity mismatch: '+str(path))
    runtime=dict(python=platform.python_version(),packages={k:version(k) for k in identity['packages']},
        torch_cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),device_count=torch.cuda.device_count())
    for key,value in runtime.items():
        if value!=identity[key]:raise ValueError(f'Exact parent runtime required: {key}; expected {identity[key]}, found {value}')
    write_json(output/'parent-verification.json',dict(runtime=runtime,parent=parent,best=metadata['best'],full_hashes_passed=True))
    return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('dataset','artifacts','source-root','config','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--resume-stage-root',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.source_root))
    args.output.mkdir(parents=True,exist_ok=False)
    stage=json.loads(args.config.read_text())
    top=dict(kind='can_extension_training',status='initializing',training_started=False,tasks=['can'])
    write_json(args.output/'summary.json',top)
    started=time.perf_counter();trainer=None
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    try:
        metadata=verify_parent(args.dataset,args.artifacts,args.source_root,args.output)
        parent=metadata['last'];parent_identity=parent['identity'];parent_step=parent['step']
        parent_config=json.loads((args.artifacts/'can/config.json').read_text())
        if hashlib.sha256(json.dumps(parent_config,sort_keys=True).encode()).hexdigest()!=parent_identity['config_sha256']:
            raise ValueError('Parent config hash differs')
        if shutil.disk_usage(args.output).free < 12*1024**3:
            raise OSError('At least 12 GiB free is required for one-task best/last and atomic replacement')
        config=extension_config(parent_config,stage,parent_step)
        # Instantiate and strictly restore under the ORIGINAL identity before transitioning.
        trainer=ExtensionTrainer(args.dataset,'can',args.output/'can',args.source_root,parent_config,parent_identity)
        trainer.extension={}
        trainer.restore(args.artifacts/'can/last.pt')
        # The pinned original trainer's preview applies a display-only flip.
        # Replace this new stage's preview with actual stored policy inputs;
        # leave the verified data/training implementation unchanged.
        import matplotlib.pyplot as plt
        sample=trainer.fit[min(1,len(trainer.fit)-1)]
        fig,axes=plt.subplots(2,2,figsize=(7,7))
        for camera,key in enumerate(('agentview_image','robot0_eye_in_hand_image')):
            for index in range(2):
                axes[camera,index].imshow(np.moveaxis(sample['obs'][key][index],0,-1))
                axes[camera,index].set_title(f'{key}, frame {index}',fontsize=9);axes[camera,index].axis('off')
        fig.suptitle('Stored RGB supplied to training; no display row flip')
        fig.tight_layout();fig.savefig(trainer.output/'figures/camera-inputs.png',dpi=150);plt.close(fig)
        write_json(trainer.output/'parent-config.json',parent_config)
        write_json(trainer.output/'parent-validation.json',trainer.validation)
        trainer.config=config
        trainer.extension=dict(kind='explicit_schedule_extension',parent_step=parent_step,
            parent_checkpoint_sha256=parent['sha256'],additional_steps=stage['additional_steps'],
            stage_config=stage,optimizer_moments_preserved=True,scaler_preserved=True,rng_and_sampler_preserved=True,
            new_scheduler_clock='global_step minus parent_step',stage_runner_sha256=file_sha256(__file__))
        trainer.identity=dict(parent_identity,config_sha256=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            parent_checkpoint_sha256=parent['sha256'],extension_runner_sha256=file_sha256(__file__),
            stage_sha256=hashlib.sha256(json.dumps(stage,sort_keys=True).encode()).hexdigest())
        trainer.manifest.update(identity=trainer.identity,status='initializing_extension',parent_step=parent_step)
        selections=select_windows(trainer.val,stage['flow_validation_windows'])
        trainer.val_indices=[r['window_index'] for r in selections]
        trainer.validation=[]
        write_json(trainer.output/'validation-windows.json',selections)
        write_json(trainer.output/'stage-transition.json',dict(trainer.extension,parent_identity=parent_identity,new_identity=trainer.identity))
        write_json(trainer.output/'config.json',config);write_json(args.output/'stage-config.json',stage)
        original.learning_rate=lambda step,total,warmup,base:stage_learning_rate(step,parent_step,stage['additional_steps'],warmup,base)
        resumed=False
        if args.resume_stage_root:
            previous=args.resume_stage_root/'can'
            records=json.loads((previous/'checkpoints.json').read_text())
            for name in ('last','best'):
                if records[name]['identity']!=trainer.identity:raise ValueError('Previous extension metadata identity differs')
                if file_sha256(previous/(name+'.pt'))!=records[name]['sha256']:raise ValueError('Previous extension checkpoint hash mismatch')
            trainer.restore(previous/'last.pt')
            # Stage checkpoints can only resume under this exact identity/config/source.
            shutil.copyfile(previous/'best.pt',trainer.output/'best.pt')
            trainer.checkpoints['best']=records['best'];resumed=True
        else:
            trainer.best=trainer.validate()['ema_flow_mse']
            trainer.checkpoint('best')
        trainer.manifest.update(training_started=True,status='training')
        top.update(training_started=True,status='training')
        write_json(args.output/'summary.json',top)
        write_json(trainer.output/'manifest.json',trainer.manifest)
        # Start the optimization wall clock after source checks and strict parent restoration.
        optimization_started=time.perf_counter()
        if trainer.step+2<=config['max_steps']:
            trainer.resume_test()
        elif resumed:
            previous=args.resume_stage_root/'can/resume-test.json'
            certificate=json.loads(previous.read_text()) if previous.exists() else {}
            if not certificate.get('passed') or certificate.get('extension_identity')!=trainer.identity:
                raise ValueError('A passed extension serialization test is required')
            shutil.copyfile(previous,trainer.output/'resume-test.json')
        else:raise ValueError('Insufficient remaining budget for the serialized gate')
        trainer.checkpoint('last')
        while trainer.step<config['max_steps']:
            row=trainer.update()
            if trainer.step%config['log_every']==0:
                print('Can global step',trainer.step,'new stage step',trainer.step-parent_step,
                      'loss',round(row['loss'],6),'lr',row['learning_rate'],flush=True)
            final=trainer.step==config['max_steps']
            paused=time.perf_counter()-optimization_started>=stage['training_wall_seconds']
            if (trainer.step-parent_step)%stage['validate_every']==0 or final or paused:
                result=trainer.validate()
                if result['ema_flow_mse']<trainer.best:
                    trainer.best=result['ema_flow_mse'];trainer.checkpoint('best')
                trainer.rewrite_logs();render_report(trainer.output,trainer.manifest,trainer.training,trainer.validation)
            if (trainer.step-parent_step)%stage['checkpoint_every']==0 or final or paused:
                trainer.checkpoint('last')
                trainer.manifest.update(completed_steps=trainer.step,status='training')
                write_json(trainer.output/'manifest.json',trainer.manifest)
            if paused:break
        top.update(status='completed_stage' if trainer.step==config['max_steps'] else 'paused',
            completed_steps=trainer.step,completed_additional_steps=trainer.step-parent_step,
            requested_additional_steps=stage['additional_steps'],selected_best_step=trainer.checkpoints['best']['step'],
            selected_best_flow_mse=trainer.best)
        trainer.manifest.update(top,task='can')
    except Exception as error:
        top.update(status='failed',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        raise
    finally:
        top['elapsed_seconds']=time.perf_counter()-started
        write_json(args.output/'summary.json',top)
        if trainer is not None:
            trainer.manifest.update(status=top['status'],completed_steps=trainer.step,elapsed_seconds=top['elapsed_seconds'])
            write_json(trainer.output/'manifest.json',trainer.manifest)
            # Only canonical completed optimizer rows are written; no failure-time fake checkpoint.
            trainer.rewrite_logs();render_report(trainer.output,trainer.manifest,trainer.training,trainer.validation)
        print('TRAINING STAGE STATUS:',top['status'],flush=True)


if __name__=='__main__':main()
