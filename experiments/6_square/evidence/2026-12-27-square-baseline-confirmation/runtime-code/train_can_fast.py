"""Continue Can policy training at the official batch size, selecting weights by live success.

GPU 0 trains from frames cached in its memory. Worker processes on the second
GPU run live episodes on the newest EMA snapshot; a new snapshot is taken only
when the previous one is fully evaluated. The learning rate decays with the
used share of the time/epoch budget, so the stage always finishes its schedule.
"""
import argparse
import copy
import gc
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from live_evaluator import atomic_json
from sg_recover import fast_policy
from sg_recover.fast_policy import FastEMA, FrameCache, build_policy, flow_errors, load_weights, sample_actions, stage_rate
from sg_recover.training_data import decode_actions
from sg_recover.training_records import file_sha256, write_csv, write_json

DEFAULT_CONFIG = dict(train_hours=8., max_epochs=400, batch_size=64, learning_rate=1e-4, warmup_steps=500,
    gradient_clip=1., mixed_precision=True, seed=1103, log_every=25, resume_checkpoint_minutes=15,
    first_snapshot_epoch=5, selection_seeds=list(range(10000, 10010)), confirmation_seeds=list(range(11000, 11020)),
    max_steps=400, sampler_steps=20, stop_success_rate=.9, workers=2, evaluation_timeout_minutes=60, demonstration_look=True,
    validation_windows=1024, offline_windows=256)
LAST_KIND = 'fast_training_continuation'
MAX_CONSECUTIVE_SKIPS = 20


def verify_parent(dataset, parent, source_root):
    """The parent weights must belong to this Dataset, split and upstream source."""
    records = json.loads((parent/'checkpoints.json').read_text()); record = records['best']; identity = record['identity']
    if record['kind'] != 'ema_policy_weights' or identity['task'] != 'can':
        raise ValueError('Expected Can EMA policy weights')
    required = {parent/'best.pt': record['sha256'], dataset/'can/ph/image_abs.hdf5': identity['source_data_sha256'],
                dataset/'splits/can.json': identity['split_sha256'],
                source_root/'source-manifest.json': identity['source_manifest_sha256']}
    last = records.get('last')
    if last and last.get('kind') == LAST_KIND and (parent/'last.pt').is_file(): required[parent/'last.pt'] = last['sha256']
    else: last = None
    for path, digest in required.items():
        if file_sha256(path) != digest: raise ValueError(f'Identity mismatch: {path}')
    return record, last


def summarize_live(folder, seeds):
    """Errors count as failures and are reported; they never shrink the denominator."""
    records = [json.loads((folder/f'seed-{seed}.json').read_text()) for seed in seeds]
    reach = [r['minimum_reach_m'] for r in records if r['minimum_reach_m'] is not None]
    return dict(episodes=len(records), errors=sum(r['status'] != 'completed' for r in records),
                successes=sum(r['success'] for r in records), lifted=sum(r['lifted'] for r in records),
                grasped=sum(r['grasped'] for r in records), median_reach_m=float(np.median(reach)) if reach else None)


def live_rank(row):
    """Task progress only; ties go to the later (longer-trained) snapshot."""
    return row['successes'], row['lifted'], row['grasped']


class Evaluators:
    def __init__(self, args, config, output, device):
        self.exchange, self.output, self.config = args.scratch/'exchange', output/'live', config
        self.exchange.mkdir(parents=True); self.output.mkdir(); self.pending = None; self.processes = []; self.logs = []
        for worker in range(config['workers']):
            log = (output/f'evaluator-{worker}.log').open('w'); self.logs.append(log)
            self.processes.append(subprocess.Popen([sys.executable, str(Path(__file__).with_name('live_evaluator.py')),
                '--exchange', str(self.exchange), '--output', str(self.output), '--dataset', str(args.dataset),
                '--source-root', str(args.source_root), '--device', device, '--worker', str(worker),
                '--workers', str(config['workers'])], stdout=log, stderr=subprocess.STDOUT))

    def alive(self):
        return all(process.poll() is None for process in self.processes)

    def request(self, identifier, state, seeds, info):
        weights = self.exchange/f'{identifier}.pt'; torch.save(dict(ema=state), weights)
        self.pending = dict(id=identifier, weights=str(weights), seeds=seeds, info=info)
        atomic_json(self.exchange/'request.json', dict(id=identifier, weights=str(weights), seeds=seeds,
            max_steps=self.config['max_steps'], sampler_steps=self.config['sampler_steps'], demonstration_look=self.config['demonstration_look']))

    def poll(self):
        """Result row when the pending snapshot is complete, else None."""
        if self.pending is None: return None
        folder = self.output/self.pending['id']
        if not all((folder/f'seed-{seed}.json').exists() for seed in self.pending['seeds']): return None
        done, self.pending = self.pending, None
        return dict(id=done['id'], **done['info'], **summarize_live(folder, done['seeds'])), Path(done['weights'])

    def wait(self, minutes):
        deadline = time.monotonic()+60*minutes
        while self.pending is not None:
            result = self.poll()
            if result is not None: return result
            if not self.alive(): raise RuntimeError('A live evaluator exited; see evaluator logs')
            if time.monotonic() > deadline: raise TimeoutError('Live evaluation did not finish in time')
            time.sleep(1)
        return None

    def close(self):
        (self.exchange/'stop').touch()
        for process in self.processes:
            try: process.wait(timeout=180)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
        for log in self.logs: log.close()


class FastTrainer:
    def __init__(self, args, config, output):
        self.args, self.config, self.output, self.device = args, config, output, torch.device(args.device)
        self.record, last = verify_parent(args.dataset, args.parent, args.source_root)
        tick = time.perf_counter()
        self.fit = FrameCache(args.dataset, 'can', 'fit', self.device)
        self.val = FrameCache(args.dataset, 'can', 'validation', self.device)
        print(f'Cached {len(self.fit)} fit / {len(self.val)} validation windows in {time.perf_counter()-tick:.0f}s', flush=True)
        parent = torch.load(args.parent/'best.pt', map_location='cpu', weights_only=True)
        if parent['identity'] != self.record['identity']: raise ValueError('Parent weight identity mismatch')
        self.normalizer_info = parent.get('normalizer_info')
        self.policy = build_policy(args.source_root, 'can', parent['ema'], self.device); del parent
        self.ema = FastEMA(self.policy, copy.deepcopy(self.policy))
        cuda = self.device.type == 'cuda'
        self.parameters = [p for p in self.policy.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=config['learning_rate'], betas=(.95, .999),
                                           eps=1e-8, weight_decay=1e-6, fused=cuda)
        self.scaler = torch.amp.GradScaler('cuda', enabled=cuda and config['mixed_precision'], init_scale=1024.)
        self.stage_step, self.epoch = 0, 0
        self.parent_step = self.record['step']
        # Notebooks 04/08 did not record passes over the data; each of their updates used 8 windows.
        self.previous_epochs = self.record.get('total_epochs', self.parent_step*8/len(self.fit))
        # batches = attempted; stage_step = updates the optimizer really applied.
        self.batches, self.skipped, self.consecutive_skips = 0, 0, 0
        self.previous_skipped, self.resumed_optimizer = 0, bool(last)
        if last:  # Continue this trainer's own optimizer/EMA state under a new schedule.
            state = torch.load(args.parent/'last.pt', map_location='cpu', weights_only=True)
            load_weights(self.policy, state['policy'], self.device); load_weights(self.ema.averaged_model, state['ema'], self.device)
            self.rebind()
            self.optimizer.load_state_dict(state['optimizer']); self.scaler.load_state_dict(state['scaler'])
            self.ema.optimization_step = state['ema_optimization_step']
            self.parent_step, self.previous_epochs = state['step'], state['total_epochs']
            self.previous_skipped = state['skipped_updates']; del state
        self.generator = torch.Generator().manual_seed(config['seed']+self.parent_step)
        torch.manual_seed(config['seed']+self.parent_step)
        self.identity = dict(task='can', **{k: self.record['identity'][k] for k in
            ('source_data_sha256', 'split_sha256', 'source_manifest_sha256', 'normalizer_sha256')},
            parent_checkpoint_sha256=(last or self.record)['sha256'],
            trainer_sha256=file_sha256(__file__), building_blocks_sha256=file_sha256(fast_policy.__file__),
            config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
        self.checkpoints, self.training, self.live, self.best = {}, [], [], None
        self.started = time.monotonic(); self.last_saved = self.started
        gc.collect()

    def rebind(self):
        """load_state_dict may replace normalizer parameters; optimized tensors must be the live ones."""
        live = [p for p in self.policy.parameters() if p.requires_grad]
        if len(live) != len(self.parameters) or any(a is not b for a, b in zip(live, self.parameters)):
            raise RuntimeError('Restoring weights replaced optimized parameters')

    @property
    def step(self):
        return self.parent_step+self.stage_step

    def total_epochs(self):
        return self.previous_epochs+self.stage_step*self.config['batch_size']/len(self.fit)

    def progress(self):
        hours = (time.monotonic()-self.started)/3600
        steps = self.config['max_epochs']*(len(self.fit)//self.config['batch_size'])
        return max(hours/self.config['train_hours'], self.batches/steps)

    def update(self, indices):
        rate = stage_rate(self.stage_step, self.config['learning_rate'], self.config['warmup_steps'], self.progress())
        for group in self.optimizer.param_groups: group['lr'] = rate
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.scaler.is_enabled()):
            loss = self.policy.compute_loss(self.fit.batch(indices))
        self.scaler.scale(loss).backward(); self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config['gradient_clip'])
        self.batches += 1
        if self.apply(norm):
            self.ema.step(); self.stage_step += 1; self.consecutive_skips = 0
            return loss.detach(), norm.detach(), rate
        # Nothing was learned: the step count, warmup and averaged weights must not advance.
        self.skipped += 1; self.consecutive_skips += 1
        if self.consecutive_skips >= MAX_CONSECUTIVE_SKIPS:
            raise FloatingPointError(f'{MAX_CONSECUTIVE_SKIPS} updates in a row had nonfinite gradients')
        return None

    def apply(self, norm):
        """Apply the update; False if nonfinite gradients made it a no-op."""
        if not self.scaler.is_enabled():
            if not math.isfinite(float(norm)): return False
            self.optimizer.step(); return True
        # GradScaler skips an overflowed update silently; a lowered scale is its only signal.
        before = self.scaler.get_scale()
        self.scaler.step(self.optimizer); self.scaler.update()
        return self.scaler.get_scale() >= before

    def run_epoch(self):
        self.policy.train(); size = self.config['batch_size']; losses, attempts = [], 0; tick = time.perf_counter()
        order = torch.randperm(len(self.fit), generator=self.generator)
        for start in range(0, len(order)-size+1, size):
            applied = self.update(order[start:start+size]); attempts += 1
            if applied: loss, norm, rate = applied; losses.append(loss)
            if self.batches % self.config['log_every'] == 0 and losses:
                mean = float(torch.stack(losses).mean())
                if not math.isfinite(mean): raise FloatingPointError('Nonfinite loss in an applied update')
                seconds = time.perf_counter()-tick
                self.training.append(dict(step=self.step, epochs=self.total_epochs(), loss=mean, gradient_norm=float(norm),
                    learning_rate=rate, samples_per_second=attempts*size/seconds,
                    applied_updates=self.stage_step, skipped_updates=self.skipped, amp_scale=float(self.scaler.get_scale()),
                    peak_gpu_gib=torch.cuda.max_memory_allocated(self.device)/2**30 if self.device.type == 'cuda' else 0.,
                    elapsed_hours=(time.monotonic()-self.started)/3600))
                if self.checkpoint_due(): self.save_last()
                losses, attempts = [], 0; tick = time.perf_counter()
                if self.progress() >= 1: return False
        self.epoch += 1
        return self.progress() < 1

    @torch.no_grad()
    def validate(self):
        """EMA flow error on fixed held-out windows, noise and times."""
        policy, count = self.ema.averaged_model, min(self.config['validation_windows'], len(self.val))
        generator = torch.Generator().manual_seed(self.config['seed']+7000)
        chosen = torch.randperm(len(self.val), generator=generator)[:count]
        noise = torch.randn((count, 16, 10), generator=generator).to(self.device); stamp = torch.rand(count, generator=generator).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.scaler.is_enabled()):
            errors = [flow_errors(policy, self.val.batch(chosen[i:i+64]), noise[i:i+64], stamp[i:i+64]) for i in range(0, count, 64)]
        return float(torch.cat(errors).mean())

    @torch.no_grad()
    def sampler_check(self, policy):
        """Executed-action error on held-out windows for coarser and the original integration grids."""
        count = min(self.config['offline_windows'], len(self.val)); rows = []
        chosen = torch.randperm(len(self.val), generator=torch.Generator().manual_seed(self.config['seed']+8000))[:count]
        for steps in sorted({10, self.config['sampler_steps'], 100}):
            torch.manual_seed(self.config['seed']+8000); position, gripper = [], []
            for i in range(0, count, 64):
                batch = self.val.batch(chosen[i:i+64])
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.scaler.is_enabled()):
                    predicted = sample_actions(policy, batch['obs'], steps)
                a, b = (decode_actions(v.float().cpu().numpy()[:, 1:9]) for v in (predicted, batch['action']))
                position.append(np.linalg.norm(a[..., :3]-b[..., :3], axis=-1)); gripper.append((a[..., 6] > 0) == (b[..., 6] > 0))
            position = np.concatenate(position)
            rows.append(dict(sampler_steps=steps, windows=count, mean_position_error_cm=float(100*position.mean()),
                             median_position_error_cm=float(100*np.median(position)), gripper_sign_agreement=float(np.concatenate(gripper).mean())))
        return rows

    def save(self, name, state):
        tick = time.perf_counter(); path = self.output/(name+'.pt'); temporary = path.with_suffix('.pt.partial')
        torch.save(state, temporary); os.replace(temporary, path)
        self.checkpoints[name] = dict(file=path.name, step=state['step'], total_epochs=state['total_epochs'], bytes=path.stat().st_size,
                                      sha256=file_sha256(path), identity=self.identity, kind=state['kind'],
                                      save_seconds=time.perf_counter()-tick)
        write_json(self.output/'checkpoints.json', self.checkpoints)

    def checkpoint_due(self):
        return time.monotonic()-self.last_saved > 60*self.config['resume_checkpoint_minutes']

    def save_last(self):
        needed = 17*sum(p.numel() for p in self.policy.parameters())+2*1024**3
        if shutil.disk_usage(self.output).free < needed:
            print('Skipping last.pt: not enough free disk space', flush=True); return
        self.save('last', dict(kind=LAST_KIND, identity=self.identity, step=self.step, total_epochs=self.total_epochs(),
            policy=self.policy.state_dict(), ema=self.ema.averaged_model.state_dict(), optimizer=self.optimizer.state_dict(),
            scaler=self.scaler.state_dict(), ema_optimization_step=self.ema.optimization_step,
            skipped_updates=self.previous_skipped+self.skipped))
        self.last_saved = time.monotonic()

    def accept(self, result):
        """Record a finished live evaluation and keep the best weights."""
        row, weights = result; self.live.append(row); write_csv(self.output/'live.csv', self.live)
        print(f"LIVE {row['id']}: success {row['successes']}/{row['episodes']}, lifted {row['lifted']}, grasped {row['grasped']}, errors {row['errors']}", flush=True)
        if row['errors'] < row['episodes'] and (self.best is None or live_rank(row) >= live_rank(self.best)):
            self.best = row
            self.save('best', dict(kind='ema_policy_weights', identity=self.identity, step=row['step'], total_epochs=row['total_epochs'],
                ema=torch.load(weights, map_location='cpu', weights_only=True)['ema'], config=self.config, normalizer_info=self.normalizer_info))
        weights.unlink()

    def snapshot(self, evaluators, identifier):
        info = dict(step=self.step, total_epochs=self.total_epochs(), validation_flow_mse=self.validate())
        evaluators.request(identifier, self.ema.averaged_model.state_dict(), self.config['selection_seeds'], info)

    def write_records(self):
        if self.training: write_csv(self.output/'training.csv', self.training)
        if self.live: write_csv(self.output/'live.csv', self.live)


def plot(output, training, live):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot([r['epochs'] for r in training], [r['loss'] for r in training]); axes[0].set(title='Training loss', xlabel='passes over the data', yscale='log')
    axes[1].plot([r['total_epochs'] for r in live], [r['validation_flow_mse'] for r in live], 'o-'); axes[1].set(title='Held-out flow error (EMA)', xlabel='passes over the data')
    for key in ('successes', 'lifted', 'grasped'): axes[2].plot([r['total_epochs'] for r in live], [r[key]/r['episodes'] for r in live], 'o-', label=key)
    axes[2].set(title='Live Can episodes (selection seeds)', xlabel='passes over the data', ylim=(-.03, 1.03)); axes[2].legend()
    fig.tight_layout(); fig.savefig(output/'progress.png', dpi=140); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'parent', 'source-root', 'output', 'config', 'scratch'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--evaluation-device', default='cuda:1')
    args = parser.parse_args(); sys.path.insert(0, str(args.source_root))
    config = dict(DEFAULT_CONFIG, **json.loads(args.config.read_text()))
    if set(config) != set(DEFAULT_CONFIG): raise ValueError('Unknown settings: '+str(set(config)-set(DEFAULT_CONFIG)))
    if set(config['selection_seeds']) & set(config['confirmation_seeds']): raise ValueError('Selection and confirmation seeds overlap')
    output = args.output/'can'; output.mkdir(parents=True, exist_ok=False); args.scratch.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    write_json(output/'config.json', config)
    summary = dict(kind='fast_can_training', status='preparing', tasks=['can'], confirmation=None, baseline=None)
    def record(**values):
        summary.update(values); write_json(args.output/'summary.json', summary)
    record(packages={k: version(k) for k in ('torch', 'numpy')})
    trainer = evaluators = None
    try:
        trainer = FastTrainer(args, config, output)
        evaluators = Evaluators(args, config, output, args.evaluation_device)
        record(status='training', parent_step=trainer.parent_step, parent_epochs=trainer.previous_epochs, resumed_optimizer=trainer.resumed_optimizer,
               fit_windows=len(trainer.fit), identity=trainer.identity)
        trainer.snapshot(evaluators, 'start'); healthy, running, reason = True, True, 'budget'
        while running:
            running = trainer.run_epoch(); trainer.write_records()
            row = trainer.training[-1] if trainer.training else {}
            print(f"epoch {trainer.epoch} step {trainer.step} loss {row.get('loss', float('nan')):.4f} "
                  f"{row.get('samples_per_second', 0):.0f} samples/s {row.get('elapsed_hours', 0):.2f} h", flush=True)
            result = evaluators.poll()
            if result:
                trainer.accept(result)
                if trainer.live[-1]['successes'] >= config['stop_success_rate']*trainer.live[-1]['episodes']: reason = 'live_success_target'; break
            if healthy and not evaluators.alive():
                healthy = False; record(evaluator_failure='A live evaluator exited; see evaluator logs')
                print('LIVE EVALUATION STOPPED; training continues on the time budget', flush=True)
            if healthy and evaluators.pending is None and trainer.epoch >= config['first_snapshot_epoch'] and running:
                trainer.snapshot(evaluators, f'epoch-{trainer.epoch:04d}')
        trainer.save_last(); record(status='evaluating', stop_reason=reason, final_step=trainer.step, total_epochs=trainer.total_epochs(),
               applied_updates=trainer.stage_step, skipped_updates=trainer.skipped)
        def finish(work):
            # A failed live test must not discard hours of completed training.
            try: work(); return True
            except (RuntimeError, TimeoutError) as error:
                record(evaluator_failure=f'{type(error).__name__}: {error}'); print('LIVE EVALUATION FAILED:', error, flush=True); return False
        def last_snapshots():
            result = evaluators.wait(config['evaluation_timeout_minutes'])
            if result: trainer.accept(result)
            if reason == 'budget':
                trainer.snapshot(evaluators, 'final'); trainer.accept(evaluators.wait(config['evaluation_timeout_minutes']))
        healthy = healthy and finish(last_snapshots)
        if trainer.best is None:  # No live evidence: keep the final EMA, clearly labelled.
            trainer.save('best', dict(kind='ema_policy_weights', identity=trainer.identity, step=trainer.step, total_epochs=trainer.total_epochs(),
                ema=trainer.ema.averaged_model.state_dict(), config=config, normalizer_info=trainer.normalizer_info))
        record(selected=trainer.best, selected_by='live selection seeds' if trainer.best else 'none: final EMA, live evaluation unavailable')
        best = torch.load(output/'best.pt', map_location='cpu', weights_only=True)['ema']
        load_weights(trainer.ema.averaged_model, best, trainer.device)
        record(sampler_check=trainer.sampler_check(trainer.ema.averaged_model))
        def confirm():  # Fresh seeds: the selection result is optimistic by construction.
            evaluators.request('confirmation', best, config['confirmation_seeds'], dict(step=trainer.checkpoints['best']['step']))
            row, weights = evaluators.wait(config['evaluation_timeout_minutes']); weights.unlink(); record(confirmation=row)
            print(f"CONFIRMATION on fresh seeds: {row['successes']}/{row['episodes']} successes", flush=True)
        def compare():  # The starting weights on the same fresh seeds: a matched before/after.
            parent = torch.load(args.parent/'best.pt', map_location='cpu', weights_only=True)
            evaluators.request('baseline', parent['ema'], config['confirmation_seeds'], dict(step=trainer.record['step']))
            row, weights = evaluators.wait(config['evaluation_timeout_minutes']); weights.unlink(); record(baseline=row)
            print(f"BASELINE step {row['step']} on the same seeds: {row['successes']}/{row['episodes']} successes", flush=True)
        if healthy and finish(confirm): finish(compare)
        record(status='completed_stage')
    except Exception as error:
        record(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise
    finally:
        if evaluators: evaluators.close()
        if trainer:
            trainer.write_records()
            try:
                if trainer.training and trainer.live: plot(output, trainer.training, trainer.live)
            except Exception as error: print('Plotting failed:', error)
        print('FINAL STATUS:', summary['status'], flush=True)


if __name__ == '__main__':
    main()
