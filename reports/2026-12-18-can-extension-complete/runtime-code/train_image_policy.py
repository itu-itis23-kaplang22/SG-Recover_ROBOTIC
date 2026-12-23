"""One-GPU image flow-policy training, measured pilot, resumable records and plots.

Uses the pinned upstream full policy, not a replacement miniature model.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLBACKEND', 'Agg')

import argparse
import copy
import gc
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import shutil
import sys
import time
import traceback

import h5py
import numpy as np
import torch
from sg_recover.training_data import DemonstrationWindows, RGB_KEYS, audit_training_inputs
from sg_recover.training_records import (ACTION_NAMES, file_sha256, learning_rate,
    render_report, write_csv, write_json)


def tree_digest(value):
    """Hash tensor contents and state structure, independently of pickle framing."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            digest.update(str((array.dtype, array.shape)).encode()); digest.update(array.tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype, item.shape)).encode()); digest.update(item.tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item, key=str):
                visit(key); visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode())
            for part in item:
                visit(part)
        else:
            digest.update(repr(item).encode()+b'\0')
    visit(value)
    return digest.hexdigest()


def dataset_figures(dataset, output):
    import matplotlib.pyplot as plt
    from sg_recover.training_data import decode_actions
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    with h5py.File(dataset.path, 'r') as file:
        for partition, color in (('fit', 'tab:blue'), ('validation', 'tab:orange')):
            lengths = [len(file['data'][name]['actions']) for name in dataset.split[partition]]
            rows.append(dict(partition=partition, trajectories=len(lengths), steps=sum(lengths),
                             minimum_length=min(lengths), mean_length=float(np.mean(lengths)), maximum_length=max(lengths)))
            axes[0].hist(lengths, bins=20, alpha=.5, label=partition, color=color)
            axes[1].bar(partition, sum(lengths), color=color)
    axes[0].set(title='Trajectory lengths', xlabel='Control steps', ylabel='Trajectories'); axes[0].legend()
    axes[1].set(title='Partition sizes', ylabel='Unpadded control steps')
    figures = output/'figures'; figures.mkdir(exist_ok=True)
    fig.tight_layout(); fig.savefig(figures/'dataset-partitions.png', dpi=160); plt.close(fig)
    sample = dataset[min(1, len(dataset)-1)]
    fig, axes = plt.subplots(2, 2, figsize=(7, 7))
    for camera, key in enumerate(RGB_KEYS):
        for step in range(2):
            # Display flip only; training samples are unchanged.
            axes[camera, step].imshow(np.flipud(np.moveaxis(sample['obs'][key][step], 0, -1)))
            label = 'Agent view' if camera == 0 else 'Wrist view'
            axes[camera, step].set_title(f'{label}, observation {step}', fontsize=10); axes[camera, step].axis('off')
    fig.tight_layout(); fig.savefig(figures/'camera-inputs.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    action = decode_actions(sample['action'])
    axes[0].plot(action[:, :3]); axes[0].set(title='Example absolute target positions', ylabel='Position (m)')
    axes[1].plot(action[:, 3:6]); axes[1].set(title='Example absolute axis-angle targets', xlabel='Window step', ylabel='Angle (rad)')
    for ax in axes:
        ax.axvspan(1, 8, alpha=.15, color='green', label='Executed indices 1–8'); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(figures/'example-action-window.png', dpi=160); plt.close(fig)
    write_csv(output/'dataset-statistics.csv', rows)
    names = ['x', 'y', 'z', 'axis_x', 'axis_y', 'axis_z', 'gripper']
    fig, axes = plt.subplots(2, 4, figsize=(15, 7)); statistics = []
    with h5py.File(dataset.path, 'r') as file:
        for partition in ('fit', 'validation'):
            actions = np.concatenate([file['data'][demo]['actions'][:] for demo in dataset.split[partition]])
            for dim, (name, ax) in enumerate(zip(names, axes.flat)):
                ax.hist(actions[:, dim], bins=40, density=True, alpha=.4, label=partition)
                ax.set(title=name, ylabel='Density'); ax.legend()
                statistics.append(dict(partition=partition, component=name, count=len(actions),
                    minimum=float(actions[:, dim].min()), maximum=float(actions[:, dim].max()),
                    mean=float(actions[:, dim].mean()), std=float(actions[:, dim].std())))
    axes.flat[-1].axis('off'); fig.suptitle('Raw absolute-action distributions; held-out data is not used for fitting')
    fig.tight_layout(); fig.savefig(figures/'action-distributions.png', dpi=160); plt.close(fig)
    write_csv(output/'action-distributions.csv', statistics)


class Trainer:
    def __init__(self, dataset, task, output, source, config, runtime_identity):
        from omegaconf import OmegaConf
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
        from diffusion_policy.policy.flow_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
        from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
        from diffusion_policy.model.diffusion.ema_model import EMAModel
        self.config, self.task, self.output = config, task, output
        output.mkdir(parents=True, exist_ok=False)
        self.fit = DemonstrationWindows(dataset, task, 'fit')
        self.val = DemonstrationWindows(dataset, task, 'validation')
        self.normalizer_info = self.fit.fit_normalizer()
        write_json(output/'normalizer.json', self.normalizer_info)
        self.rng = np.random.default_rng(config['seed'])
        self.val_indices = np.random.default_rng(config['seed']+9000).choice(len(self.val), size=min(len(self.val), config['validation_samples']), replace=False).tolist()
        write_json(output/'validation-windows.json', [dict(index=i, demo=self.val.indices[i][0], start=self.val.indices[i][1]) for i in self.val_indices])
        self.identity = dict(runtime_identity, task=task,
            source_data_sha256=json.loads((Path(dataset)/'manifest.json').read_text())['tasks'][task]['sha256'],
            split_sha256=self.normalizer_info['split_sha256'],
            config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            normalizer_sha256=file_sha256(output/'normalizer.json'))
        specification = OmegaConf.to_container(OmegaConf.load(source/f'diffusion_policy/configs_robomimic/image_{task}_ph_visual_flow_policy_cnn.yaml'), resolve=True)['policy']
        specification.pop('_target_')
        scheduler = specification.pop('noise_scheduler'); scheduler.pop('_target_')
        self.policy = DiffusionUnetHybridImagePolicy(noise_scheduler=DDPMScheduler(**scheduler), **specification)
        self.policy.task = task  # The upstream action-dimension task dictionary aliases all 10D tasks to Can.
        normalizer = LinearNormalizer()
        for key, parameters in self.normalizer_info['parameters'].items():
            scale = np.atleast_1d(parameters['scale']).astype(np.float32)
            offset = np.atleast_1d(parameters['offset']).astype(np.float32)
            stats = self.normalizer_info['input_statistics'].get(key)
            if stats is None:  # Theoretical image input domain, as upstream.
                stats = {'min': [0.], 'max': [1.], 'mean': [.5], 'std': [.5]}
            stats = {name: np.asarray(stats[name], np.float32) for name in ('min', 'max', 'mean', 'std')}
            normalizer[key] = SingleFieldLinearNormalizer.create_manual(scale, offset, stats)
        self.policy.set_normalizer(normalizer)
        self.policy.normalizer.requires_grad_(False)
        self.policy.to('cuda:0')
        self.ema = EMAModel(copy.deepcopy(self.policy), power=.75)
        self.optimizer = torch.optim.AdamW([p for p in self.policy.parameters() if p.requires_grad],
            lr=config['learning_rate'], betas=(.95, .999), eps=1e-8, weight_decay=1e-6, foreach=False)
        self.scaler = torch.amp.GradScaler('cuda', enabled=config['mixed_precision'], init_scale=config['amp_initial_scale'])
        self.step = 0; self.best = math.inf; self.training = []; self.validation = []; self.sample_history = []
        self.checkpoints = {}; self.manifest = dict(task=task, status='initializing', completed_steps=0,
            device=torch.cuda.get_device_name(0), parameter_count=sum(p.numel() for p in self.policy.parameters()),
            identity=self.identity, training_started=False, rollout_success_measured=False)
        write_json(output/'config.json', config)
        write_json(output/'manifest.json', self.manifest)
        dataset_figures(self.fit, output)

    def batch(self, view, indices):
        samples = [view[int(i)] for i in indices]
        obs = {key: torch.from_numpy(np.stack([s['obs'][key] for s in samples])).to('cuda:0') for key in samples[0]['obs']}
        return {'obs': obs, 'action': torch.from_numpy(np.stack([s['action'] for s in samples])).to('cuda:0')}, [s['provenance'] for s in samples]

    def update(self, _overflow_attempt=0, _previous_seconds=0.):
        if self.step >= self.config['max_steps']:
            raise ValueError('Configured optimizer-step budget exhausted')
        self.policy.train(); self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); started = time.perf_counter(); data_seconds = 0.; loss_sum = 0.
        torch.cuda.reset_peak_memory_stats()
        rate = learning_rate(self.step+1, self.config['max_steps'], self.config['warmup_steps'], self.config['learning_rate'])
        for group in self.optimizer.param_groups: group['lr'] = rate
        provenance = []
        for _ in range(self.config['accumulation_steps']):
            data_started = time.perf_counter()
            batch, selected = self.batch(self.fit, self.rng.integers(len(self.fit), size=self.config['batch_size']))
            provenance.extend(selected); data_seconds += time.perf_counter()-data_started
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.config['mixed_precision']):
                loss = self.policy.compute_loss(batch)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss_sum += float(loss.detach())
            self.scaler.scale(loss/self.config['accumulation_steps']).backward()
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config['gradient_clip'], error_if_nonfinite=False)
        if not torch.isfinite(norm):
            has_nonfinite_gradient = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.policy.parameters())
            if not self.config['mixed_precision'] or not has_nonfinite_gradient or _overflow_attempt >= 8:
                raise FloatingPointError('Nonfinite gradient after bounded AMP retries')
            # unscale_ recorded the overflow, so GradScaler skips Adam and lowers its scale.
            self.scaler.step(self.optimizer); self.scaler.update()
            torch.cuda.synchronize()
            print(self.task, 'AMP overflow: retrying the same optimizer step at scale', self.scaler.get_scale(), flush=True)
            return self.update(_overflow_attempt+1, _previous_seconds+time.perf_counter()-started)
        self.scaler.step(self.optimizer); self.scaler.update(); self.ema.step(self.policy)
        self.step += 1; torch.cuda.synchronize()
        seconds = time.perf_counter()-started+_previous_seconds
        row = dict(step=self.step, loss=loss_sum/self.config['accumulation_steps'], gradient_norm=float(norm),
            learning_rate=rate, step_seconds=seconds, data_seconds=data_seconds,
            samples_per_second=self.config['batch_size']*self.config['accumulation_steps']/seconds,
            peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30, amp_scale=float(self.scaler.get_scale()),
            amp_overflow_retries=_overflow_attempt, overflow_retry_seconds=_previous_seconds, ema_decay=float(self.ema.decay))
        self.training.append(row)
        self.sample_history.append(dict(step=self.step, windows=provenance))
        with (self.output/'training.jsonl').open('a') as file: file.write(json.dumps(row)+'\n')
        with (self.output/'sample-windows.jsonl').open('a') as file:
            file.write(json.dumps(dict(step=self.step, windows=provenance))+'\n')
        return row

    def validate(self):
        policy = self.ema.averaged_model; policy.eval()
        components = []; time_errors = []
        # Same held-out windows, crop mode, flow timestamps and noise at every check.
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            torch.manual_seed(self.config['seed']+7000); torch.cuda.manual_seed_all(self.config['seed']+7000)
            for index in self.val_indices:
                batch, _ = self.batch(self.val, [index])
                obs = policy.normalizer.normalize(batch['obs'])
                action = policy.normalizer['action'].normalize(batch['action'])
                with torch.autocast('cuda', dtype=torch.float16, enabled=self.config['mixed_precision']):
                    features = policy.obs_encoder({k: v.reshape(-1, *v.shape[2:]) for k,v in obs.items()}).reshape(1, -1)
                    noise = torch.randn_like(action); stamp = torch.rand((1,), device='cuda:0')
                    target = noise-action; noisy = action+stamp[:, None, None]*target
                    prediction = policy.model(noisy, (stamp*100).long(), global_cond=features)
                squared = (prediction.float()-target.float()).square()
                components.append(squared.mean((0, 1)).cpu().numpy())
                time_errors.append(squared.mean((0, 2)).cpu().numpy())
        values = np.mean(components, axis=0)
        if not np.isfinite(values).all(): raise FloatingPointError('Nonfinite held-out loss')
        row = dict(step=self.step, ema_flow_mse=float(values.mean()), validation_windows=len(components),
                   **{'mse_'+key: float(value) for key,value in zip(ACTION_NAMES, values)})
        self.validation.append(row)
        write_csv(self.output/'validation-horizon.csv', [dict(horizon_index=i, flow_mse=float(v)) for i,v in enumerate(np.mean(time_errors, axis=0))])
        return row

    def state(self):
        return dict(kind='training_continuation', identity=self.identity, step=self.step, best=self.best,
            policy=self.policy.state_dict(), optimizer=self.optimizer.state_dict(),
            ema=self.ema.averaged_model.state_dict(), ema_optimization_step=self.ema.optimization_step,
            scaler=self.scaler.state_dict(), training=self.training, validation=self.validation, sample_history=self.sample_history,
            rng=dict(python=random.getstate(), numpy=np.random.get_state(), sampler=self.rng.bit_generator.state,
                     torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))

    def checkpoint(self, name):
        # One temporary file is needed for atomic replacement of the previous checkpoint.
        estimate = max(1, self.manifest['parameter_count'])*(4 if name == 'best' else 16)
        if shutil.disk_usage(self.output).free < estimate+1024**3:
            raise OSError('Insufficient space for an atomic checkpoint plus 1 GiB reserve')
        path = self.output/(name+'.pt'); temporary = path.with_suffix('.pt.partial')
        state = (dict(kind='ema_policy_weights', identity=self.identity, step=self.step,
                      best_ema_flow_mse=self.best, ema=self.ema.averaged_model.state_dict(),
                      config=self.config, normalizer_info=self.normalizer_info)
                 if name == 'best' else self.state())
        torch.save(state, temporary); os.replace(temporary, path)
        self.checkpoints[name] = dict(file=path.name, step=self.step, bytes=path.stat().st_size,
                                      sha256=file_sha256(path), identity=self.identity, kind=state['kind'])
        write_json(self.output/'checkpoints.json', self.checkpoints)
        return path

    def restore(self, path):
        # Only load checkpoints produced by this project and supplied by the owner.
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state.get('kind') != 'training_continuation':
            raise ValueError('Resume requires last.pt, not evaluation-only best weights')
        if state['identity'] != self.identity:
            raise ValueError('Checkpoint source/config/runtime/data/split identity differs')
        self.policy.load_state_dict(state['policy']); self.ema.averaged_model.load_state_dict(state['ema'])
        # The upstream DictOfTensorMixin loader REPLACES its ParameterDict with
        # CPU clones from map_location, unlike the standard in-place loader.
        # Move the complete modules again, including rebuilt normalizers.
        self.policy.to('cuda:0'); self.ema.averaged_model.to('cuda:0')
        placement = {}
        for name, module in (('policy', self.policy), ('ema', self.ema.averaged_model)):
            misplaced = [key for key, value in list(module.named_parameters())+list(module.named_buffers())
                         if value.device != torch.device('cuda:0')]
            if misplaced:
                raise RuntimeError(f'{name}: checkpoint left tensors on the wrong device: {misplaced[:8]}')
            placement[name] = dict(device='cuda:0', normalizer_devices=sorted(
                {str(value.device) for value in module.normalizer.parameters()}))
        write_json(self.output/'restored-device-placement.json', placement)
        self.optimizer.load_state_dict(state['optimizer']); self.scaler.load_state_dict(state['scaler'])
        self.ema.optimization_step = state['ema_optimization_step']
        self.step, self.best = state['step'], state['best']
        self.training, self.validation = state['training'], state['validation']
        self.sample_history = state['sample_history']
        rng = state['rng']; random.setstate(rng['python']); np.random.set_state(rng['numpy'])
        self.rng.bit_generator.state = rng['sampler']; torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state_all(rng['cuda'])
        del state; gc.collect(); torch.cuda.empty_cache()

    def resume_test(self):
        if self.step+2 > self.config['max_steps']:
            raise ValueError('At least two remaining steps are required for the continuation test')
        self.update()  # Allocate and populate real Adam/EMA/scaler state.
        path = self.checkpoint('resume-pilot')
        # Timing, throughput and memory measurements are observational, not optimization state.
        def numerical_state():
            current = self.state()
            return {k: v for k,v in current.items() if k not in ('training', 'validation')}
        reference = self.update()
        reference_digest = tree_digest(numerical_state())
        self.restore(path)
        resumed = self.update()
        resumed_digest = tree_digest(numerical_state())
        passed = resumed_digest == reference_digest and resumed['loss'] == reference['loss']
        write_json(self.output/'resume-test.json', dict(passed=passed,
            method='serialized checkpoint, identical next update, exact tensor/state and RNG digest',
            resumed_loss=resumed['loss'], uninterrupted_loss=reference['loss'],
            resumed_numerical_sha256=resumed_digest, uninterrupted_numerical_sha256=reference_digest))
        if not passed: raise RuntimeError('Serialized training continuation test failed')
        path.unlink(); self.checkpoints.pop('resume-pilot', None)
        self.rewrite_logs()

    def rewrite_logs(self):
        # Remove replayed timing rows from the resume check; keep the canonical trajectory.
        (self.output/'training.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in self.training))
        (self.output/'sample-windows.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in self.sample_history))
        write_csv(self.output/'training.csv', self.training)

    def open_loop(self):
        import matplotlib.pyplot as plt
        policy = self.ema.averaged_model; policy.eval(); rows = []
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            torch.manual_seed(self.config['seed']+8000); torch.cuda.manual_seed_all(self.config['seed']+8000)
            batch, provenance = self.batch(self.val, [self.val_indices[0]])
            policy.global_eps = None
            prediction = policy.predict_action(batch['obs'])['action_pred'].float().cpu().numpy()[0]
            target = batch['action'].cpu().numpy()[0]
        fig, axes = plt.subplots(2, 5, figsize=(17, 6))
        for dim, (ax, name) in enumerate(zip(axes.flat, ACTION_NAMES)):
            ax.plot(target[:, dim], label='demonstration'); ax.plot(prediction[:, dim], label='generated')
            ax.axvspan(1, 8, alpha=.1, color='green'); ax.set_title(name)
            for step in range(16): rows.append(dict(demo=provenance[0]['demo'], window_start=provenance[0]['start'], horizon_index=step,
                component=name, target=float(target[step, dim]), prediction=float(prediction[step, dim]),
                squared_error=float((prediction[step, dim]-target[step, dim])**2)))
        axes[0,0].legend(); fig.suptitle('One held-out generated action window; not a robot rollout')
        fig.tight_layout(); fig.savefig(self.output/'figures/open-loop-example.png', dpi=160); plt.close(fig)
        write_csv(self.output/'open-loop.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('config', 'dataset', 'output', 'source_root'):
        parser.add_argument('--'+argument.replace('_', '-'), required=True)
    parser.add_argument('--resume-root')
    args = parser.parse_args()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path(args.config).read_text())
    if config['max_steps'] < 4 or config['batch_size'] < 1 or config['accumulation_steps'] < 1:
        raise ValueError('Invalid training configuration')
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU accelerator before running this notebook')
    sys.path.insert(0, args.source_root)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = dict(python=platform.python_version(), packages={key: version(key) for key in (
        'torch', 'torchvision', 'numpy', 'scipy', 'h5py', 'robomimic', 'diffusers', 'einops', 'zarr')},
        torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), device_count=torch.cuda.device_count())
    runtime['source_manifest_sha256'] = file_sha256(Path(args.source_root)/'source-manifest.json')
    runtime['trainer_sha256'] = file_sha256(__file__)
    runtime['input_implementation_sha256'] = file_sha256(Path(__file__).parent/'sg_recover/training_data.py')
    runtime['records_implementation_sha256'] = file_sha256(Path(__file__).parent/'sg_recover/training_records.py')
    write_json(output/'runtime.json', runtime); write_json(output/'config.json', config)
    subprocess_started = time.perf_counter()
    tasks = []; top = dict(status='running', tasks=tasks, training_started=False)
    write_json(output/'summary.json', top)
    try:
        audit_training_inputs(args.dataset, output/'input-audit')
        # Check complete file integrity once per training session before optimizer updates.
        source_manifest = json.loads((Path(args.dataset)/'manifest.json').read_text())
        verified_files = {}
        for task in config['tasks']:
            path = Path(args.dataset)/task/'ph/image_abs.hdf5'
            digest = file_sha256(path)
            if digest != source_manifest['tasks'][task]['sha256']:
                raise ValueError(f'Dataset hash mismatch: {task}')
            verified_files[task] = dict(sha256=digest, file_bytes=path.stat().st_size)
        write_json(output/'verified-dataset-files.json', verified_files)
        top['full_file_hashes_verified_before_training'] = True
        for task in config['tasks']:
            if time.perf_counter()-subprocess_started > config['wall_time_seconds']:
                top['status'] = 'paused'; break
            random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed']); torch.cuda.manual_seed_all(config['seed'])
            trainer = Trainer(args.dataset, task, output/task, Path(args.source_root), config, runtime)
            tasks.append(trainer.manifest)
            started = time.perf_counter()
            try:
                if args.resume_root and (Path(args.resume_root)/task/'last.pt').exists():
                    previous = Path(args.resume_root)/task
                    metadata = json.loads((previous/'checkpoints.json').read_text())
                    if file_sha256(previous/'last.pt') != metadata['last']['sha256']:
                        raise ValueError('Resume checkpoint hash mismatch')
                    trainer.restore(previous/'last.pt')
                    if (previous/'best.pt').exists():
                        if file_sha256(previous/'best.pt') != metadata['best']['sha256']:
                            raise ValueError('Best checkpoint hash mismatch')
                        shutil.copyfile(previous/'best.pt', trainer.output/'best.pt')
                        trainer.checkpoints['best'] = metadata['best']
                trainer.manifest['training_started'] = True; top['training_started'] = True
                if trainer.step < config['max_steps']-1:
                    trainer.resume_test()
                else:
                    previous = Path(args.resume_root)/task/'resume-test.json' if args.resume_root else None
                    if previous is None or not previous.exists() or not json.loads(previous.read_text()).get('passed'):
                        raise ValueError('A verified resume pilot is required')
                    shutil.copyfile(previous, trainer.output/'resume-test.json')
                result = trainer.validate()
                if result['ema_flow_mse'] < trainer.best:
                    trainer.best = result['ema_flow_mse']; trainer.checkpoint('best')
                trainer.checkpoint('last')
                trainer.manifest['status'] = 'training'
                while trainer.step < config['max_steps']:
                    row = trainer.update()
                    if trainer.step % config['log_every'] == 0:
                        print(task, 'step', trainer.step, 'loss', round(row['loss'], 6),
                              'peak GiB', round(row['peak_gpu_allocated_gib'], 2), flush=True)
                    final = trainer.step == config['max_steps']
                    paused = time.perf_counter()-subprocess_started > config['wall_time_seconds']
                    if trainer.step % config['validate_every'] == 0 or final or paused:
                        result = trainer.validate()
                        if result['ema_flow_mse'] < trainer.best:
                            trainer.best = result['ema_flow_mse']; trainer.checkpoint('best')
                        render_report(trainer.output, trainer.manifest, trainer.training, trainer.validation)
                    if trainer.step % config['checkpoint_every'] == 0 or final or paused:
                        trainer.checkpoint('last')
                    if paused: break
                trainer.manifest.update(status='completed_stage' if trainer.step == config['max_steps'] else 'paused',
                                        completed_steps=trainer.step, best_ema_flow_mse=trainer.best)
                trainer.open_loop()
            except Exception as error:
                trainer.manifest.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
                # Keep the last verified checkpoint; never save partially accumulated gradients as resumable state.
                raise
            finally:
                trainer.manifest.update(completed_steps=trainer.step, elapsed_seconds=time.perf_counter()-started)
                write_json(trainer.output/'manifest.json', trainer.manifest)
                render_report(trainer.output, trainer.manifest, trainer.training, trainer.validation)
                write_json(output/'summary.json', top)
            paused = trainer.manifest['status'] == 'paused'
            del trainer; gc.collect(); torch.cuda.empty_cache()
            if paused: top['status'] = 'paused'; break
        else:
            top['status'] = 'completed_stage'
    except Exception as error:
        top.update(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise
    finally:
        top['elapsed_seconds'] = time.perf_counter()-subprocess_started
        write_json(output/'summary.json', top)
        rows = [{key: t.get(key) for key in ('task', 'status', 'completed_steps', 'best_ema_flow_mse', 'elapsed_seconds', 'parameter_count')} for t in tasks]
        write_csv(output/'task-comparison.csv', rows)
        print('FINAL STATUS:', top['status'], flush=True)


if __name__ == '__main__':
    main()
