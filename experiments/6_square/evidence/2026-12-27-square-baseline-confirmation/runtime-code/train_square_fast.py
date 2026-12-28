"""Square continuation with real live selection and disjoint before/after confirmation."""
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import argparse

import torch
from sg_recover import fast_policy
from sg_recover.fast_policy import FrameCache,FastEMA,build_policy,load_weights
from sg_recover.square_scene import verify_square_parent,confirmation_analysis
from sg_recover.training_records import file_sha256,write_json
from train_can_fast import FastTrainer,Evaluators,DEFAULT_CONFIG,live_rank


class SquareTrainer(FastTrainer):
    """Keep the tested update/EMA/scheduler logic; initialize Square lineage/data."""
    def __init__(self,args,config,output):
        self.args,self.config,self.output,self.device=args,config,output,torch.device(args.device)
        self.record,last=verify_square_parent(args.dataset,args.parent,args.source_root)
        self.fit=FrameCache(args.dataset,'square','fit',self.device)
        self.val=FrameCache(args.dataset,'square','validation',self.device)
        print('CACHED Square',len(self.fit),'fit',len(self.val),'validation windows',flush=True)
        parent=torch.load(args.parent/'best.pt',map_location='cpu',weights_only=True)
        if parent['identity']!=self.record['identity']:raise ValueError('Square tensor identity differs from metadata')
        self.normalizer_info=parent.get('normalizer_info')
        self.policy=build_policy(args.source_root,'square',parent['ema'],self.device);del parent
        self.ema=FastEMA(self.policy,copy.deepcopy(self.policy))
        self.parameters=[p for p in self.policy.parameters() if p.requires_grad]
        cuda=self.device.type=='cuda'
        self.optimizer=torch.optim.AdamW(self.parameters,lr=config['learning_rate'],betas=(.95,.999),eps=1e-8,weight_decay=1e-6,fused=cuda)
        self.scaler=torch.amp.GradScaler('cuda',enabled=cuda and config['mixed_precision'],init_scale=1024.)
        self.stage_step=self.epoch=self.batches=self.skipped=self.consecutive_skips=0
        self.parent_step=self.record['step']
        self.previous_epochs=self.record.get('total_epochs',self.parent_step*8/len(self.fit))
        self.previous_skipped,self.resumed_optimizer=0,bool(last)
        if last:
            state=torch.load(args.parent/'last.pt',map_location='cpu',weights_only=True)
            load_weights(self.policy,state['policy'],self.device);load_weights(self.ema.averaged_model,state['ema'],self.device)
            self.rebind();self.optimizer.load_state_dict(state['optimizer']);self.scaler.load_state_dict(state['scaler'])
            self.ema.optimization_step=state['ema_optimization_step']
            self.parent_step,self.previous_epochs=state['step'],state['total_epochs'];self.previous_skipped=state['skipped_updates'];del state
        self.generator=torch.Generator().manual_seed(config['seed']+self.parent_step);torch.manual_seed(config['seed']+self.parent_step)
        self.identity=dict(task='square',**{k:self.record['identity'][k] for k in ('source_data_sha256','split_sha256','source_manifest_sha256','normalizer_sha256')},
            parent_checkpoint_sha256=(last or self.record)['sha256'],trainer_sha256=file_sha256(__file__),
            building_blocks_sha256=file_sha256(fast_policy.__file__),
            config_sha256=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest())
        self.checkpoints,self.training,self.live,self.best={},[],[],None
        self.started=self.last_saved=time.monotonic();gc.collect()


class SquareEvaluators(Evaluators):
    def __init__(self,args,config,output,device):
        self.args=args;self.exchange=args.scratch/'exchange';self.output=output/'live';self.config=config
        self.exchange.mkdir(parents=True,exist_ok=False);self.output.mkdir();self.pending=None
        self.processes=[];self.logs=[];self.device=device;self.synchronous=device==args.device
        if not self.synchronous:
            for worker in range(config['workers']):
                log=(output/f'evaluator-{worker}.log').open('w');self.logs.append(log)
                self.processes.append(subprocess.Popen(self.command(worker,config['workers']),stdout=log,stderr=subprocess.STDOUT))

    def command(self,worker,workers):
        return [sys.executable,str(Path(__file__).with_name('square_evaluator.py')),'--exchange',str(self.exchange),
            '--output',str(self.output),'--dataset',str(self.args.dataset),'--source-root',str(self.args.source_root),
            '--device',self.device,'--worker',str(worker),'--workers',str(workers)]

    def alive(self):return True if self.synchronous else super().alive()

    def poll(self):
        if self.synchronous and self.pending:
            identifier=self.pending['id']
            with (self.output/(identifier+'-worker.log')).open('w') as log:
                result=subprocess.run(self.command(0,1)+['--once'],stdout=log,stderr=subprocess.STDOUT,
                    timeout=self.config['evaluation_timeout_minutes']*60)
            if result.returncode:raise RuntimeError('Square synchronous evaluator failed: '+identifier)
        return super().poll()


def plot(output,trainer):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    axes[0].plot([r['step'] for r in trainer.training],[r['loss'] for r in trainer.training]);axes[0].set_title('Square training loss')
    if trainer.live:
        axes[1].plot([r['step'] for r in trainer.live],[r['validation_flow_mse'] for r in trainer.live],'o-')
        for key in ('successes','grasped','lifted'):axes[2].plot([r['step'] for r in trainer.live],[r[key]/r['episodes'] for r in trainer.live],label=key)
        axes[2].legend()
    axes[1].set_title('Held-out fixed-window EMA error');axes[2].set_title('Selection starts; not confirmation accuracy')
    for ax in axes:ax.set_xlabel('Global updates');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'progress.png',dpi=150);fig.savefig(output/'progress.svg');plt.close(fig)
    path=output/'confirmation-analysis.json'
    if path.is_file():
        result=json.loads(path.read_text());fig,ax=plt.subplots(figsize=(7,4))
        for i,name in enumerate(('baseline','confirmation')):
            row=result['counts'][name]
            if row['success_rate'] is not None:
                p=row['success_rate'];low,high=row['wilson_95']
                ax.bar(i,p,yerr=[[max(0,p-low)],[max(0,high-p)]],capsize=5)
                ax.text(i,p,f"{row['successes']}/{row['completed']} completed; {row['errors']} errors",ha='center',fontsize=8)
        ax.set_xticks([0,1],['Starting Square weights','Selected Square weights']);ax.set_ylim(0,1.12)
        ax.set_title('Fresh paired starts: task success, Wilson 95% intervals');fig.tight_layout()
        fig.savefig(output/'before-after.png',dpi=150);fig.savefig(output/'before-after.svg');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','parent','source-root','output','config','scratch'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--evaluation-device',default='cuda:1')
    args=p.parse_args();sys.path.insert(0,str(args.source_root))
    config=dict(DEFAULT_CONFIG,**json.loads(args.config.read_text()))
    if set(config)!=set(DEFAULT_CONFIG):raise ValueError('Unknown Square training settings')
    if set(config['selection_seeds'])&set(config['confirmation_seeds']):raise ValueError('Square selection/confirmation overlap')
    if not torch.cuda.is_available():raise RuntimeError('Enable a GPU accelerator')
    torch.backends.cudnn.benchmark=True
    output=args.output/'square';output.mkdir(parents=True,exist_ok=False);args.scratch.mkdir(parents=True,exist_ok=True)
    write_json(output/'config.json',config)
    trainer=evaluators=None;summary=dict(kind='fast_square_training',task='square',status='preparing',confirmation=None,baseline=None)
    def record(**values):summary.update(values);write_json(args.output/'summary.json',summary)
    try:
        trainer=SquareTrainer(args,config,output);evaluators=SquareEvaluators(args,config,output,args.evaluation_device)
        record(status='training',parent_step=trainer.parent_step,resumed_optimizer=trainer.resumed_optimizer,
            identity=trainer.identity,selection_seeds=config['selection_seeds'],confirmation_seeds=config['confirmation_seeds'],
            evaluation_mode='synchronous_between_epochs' if evaluators.synchronous else 'separate_gpu_async')
        trainer.snapshot(evaluators,'start');running=True
        while running:
            running=trainer.run_epoch();trainer.write_records()
            print('SQUARE epoch',trainer.epoch,'step',trainer.step,'hours',round((time.monotonic()-trainer.started)/3600,3),flush=True)
            result=evaluators.poll()
            if result:
                trainer.accept(result)
                if trainer.live[-1]['successes']>=config['stop_success_rate']*trainer.live[-1]['episodes']:break
            if not evaluators.alive():raise RuntimeError('Square evaluator exited; checkpoints retained')
            if evaluators.pending is None and trainer.epoch>=config['first_snapshot_epoch'] and running:
                trainer.snapshot(evaluators,f'epoch-{trainer.epoch:04d}')
        trainer.save_last()
        result=evaluators.wait(config['evaluation_timeout_minutes'])
        if result:trainer.accept(result)
        trainer.snapshot(evaluators,'final');trainer.accept(evaluators.wait(config['evaluation_timeout_minutes']))
        if trainer.best is None:raise RuntimeError('No completed live selection result; no policy promotion')
        best=torch.load(output/'best.pt',map_location='cpu',weights_only=True)['ema']
        for label,state in [('confirmation',best),('baseline',torch.load(args.parent/'best.pt',map_location='cpu',weights_only=True)['ema'])]:
            evaluators.request(label,state,config['confirmation_seeds'],dict(step=trainer.checkpoints['best']['step'] if label=='confirmation' else trainer.record['step']))
            row,weights=evaluators.wait(config['evaluation_timeout_minutes']);weights.unlink();record(**{label:row})
            print('SQUARE',label,row['successes'],'/',row['episodes'],'errors',row['errors'],flush=True)
        analysis=confirmation_analysis(output/'live',config['confirmation_seeds'])
        write_json(output/'confirmation-analysis.json',analysis)
        load_weights(trainer.ema.averaged_model,best,trainer.device)
        record(status='completed_stage',selected=trainer.best,selected_step=trainer.checkpoints['best']['step'],
            final_step=trainer.step,applied_updates=trainer.stage_step,skipped_updates=trainer.skipped,
            sampler_check=trainer.sampler_check(trainer.ema.averaged_model))
    except Exception as error:
        record(status='failed',error=str(error),traceback=traceback.format_exc())
        if trainer is not None:
            try:trainer.save_last()
            except Exception as save_error:record(checkpoint_error=str(save_error))
        raise
    finally:
        if evaluators is not None:evaluators.close()
        if trainer is not None:
            trainer.write_records()
            try:plot(output,trainer)
            except Exception as error:record(plot_error=str(error))
        print('FINAL SQUARE STATUS',summary['status'],flush=True)


if __name__=='__main__':main()
