"""Streaming, trajectory-disjoint training inputs; no simulator or model imports."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

RGB_KEYS = ('agentview_image', 'robot0_eye_in_hand_image')
LOWDIM_SHAPES = {'robot0_eef_pos': (3,), 'robot0_eef_quat': (4,),
                 'robot0_gripper_qpos': (2,)}


def finite_array(value, width):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim < 1 or array.shape[-1] != width or not np.isfinite(array).all():
        raise ValueError(f'Expected finite array ending in {width}')
    return array


def encode_actions(actions):
    """7D absolute xyz/axis-angle/gripper -> 10D, using first two matrix ROWS.

    Row ordering matches PyTorch3D matrix_to_rotation_6d used upstream.
    """
    actions = finite_array(actions, 7)
    shape = actions.shape[:-1]
    matrix = Rotation.from_rotvec(actions[..., 3:6].reshape(-1, 3)).as_matrix()
    six = matrix[:, :2, :].reshape(*shape, 6)
    return np.concatenate((actions[..., :3], six, actions[..., 6:]), -1).astype(np.float32)


def decode_actions(actions):
    """Project nondegenerate 6D rotations onto SO(3), then return 7D absolute actions."""
    actions = finite_array(actions, 10)
    a, b = actions[..., 3:6], actions[..., 6:9]
    an = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(an < 1e-8):
        raise ValueError('Degenerate first rotation row')
    x = a / an
    y = b - np.sum(x*b, axis=-1, keepdims=True)*x
    yn = np.linalg.norm(y, axis=-1, keepdims=True)
    if np.any(yn < 1e-8):
        raise ValueError('Collinear rotation rows')
    y /= yn
    matrix = np.stack((x, y, np.cross(x, y)), axis=-2)
    vector = Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*actions.shape[:-1], 3)
    return np.concatenate((actions[..., :3], vector, actions[..., 9:]), -1).astype(np.float32)


def executed_chunk(prediction):
    prediction = finite_array(prediction, 10)
    if prediction.ndim < 2 or prediction.shape[-2] != 16:
        raise ValueError('Expected a complete 16-step prediction')
    return decode_actions(prediction[..., 1:9, :])


def range_parameters(low, high):
    low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    span = high-low
    constant = span < 1e-7
    scale = 2/np.where(constant, 2, span)
    offset = np.where(constant, -low, -1-scale*low)
    return {'scale': scale.tolist(), 'offset': offset.tolist()}


def normalize(value, parameters):
    return (np.asarray(value)*np.asarray(parameters['scale'])+
            np.asarray(parameters['offset'])).astype(np.float32)


class DemonstrationWindows:
    """Read only the requested window; repeat endpoint padding like upstream.

    Files are opened per access, avoiding inherited HDF5 handles in future workers.
    No whole-image replay buffer or writable Dataset cache is created.
    """
    def __init__(self, dataset, task, partition='fit'):
        if task not in ('can', 'square') or partition not in ('fit', 'validation'):
            raise ValueError('Unknown task or partition')
        self.root = Path(dataset)
        self.path = self.root/task/'ph/image_abs.hdf5'
        self.split_path = self.root/'splits'/f'{task}.json'
        self.split = json.loads(self.split_path.read_text())
        fit, validation = self.split['fit'], self.split['validation']
        if (not fit or not validation or len(set(fit)) != len(fit)
                or len(set(validation)) != len(validation) or set(fit) & set(validation)):
            raise ValueError('Empty, duplicate or overlapping trajectory split')
        self.partition = partition
        self.indices = []
        with h5py.File(self.path, 'r') as file:
            if set(fit+validation) != set(file['data']):
                raise ValueError('Split must cover exactly the source trajectories')
            for demo in self.split[partition]:
                length = len(file['data'][demo]['actions'])
                if length < 8:
                    raise ValueError('Trajectory too short for padded 16-step windows')
                self.indices.extend((demo, start, length) for start in range(-1, length-8))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        demo, start, length = self.indices[index]
        action_indices = np.clip(np.arange(start, start+16), 0, length-1)
        obs_indices = action_indices[:2]
        def take(source, indices):
            low, high = int(indices.min()), int(indices.max())+1
            return source[low:high][indices-low]
        with h5py.File(self.path, 'r') as file:
            trajectory = file['data'][demo]
            action = encode_actions(take(trajectory['actions'], action_indices))
            obs = {}
            for key in RGB_KEYS:
                images = take(trajectory['obs'][key], obs_indices)
                if images.dtype != np.uint8 or images.shape != (2, 84, 84, 3):
                    raise ValueError(f'Unexpected image dtype/shape: {key}')
                # Match the stored dataset convention: no display-only vertical flip.
                obs[key] = np.moveaxis(images, -1, 1).astype(np.float32)/255
            for key, shape in LOWDIM_SHAPES.items():
                value = take(trajectory['obs'][key], obs_indices).astype(np.float32)
                if value.shape != (2, *shape) or not np.isfinite(value).all():
                    raise ValueError(f'Invalid observation: {key}')
                obs[key] = value
        return {'obs': obs, 'action': action,
                'provenance': {'demo': demo, 'start': start, 'partition': self.partition}}

    def fit_normalizer(self):
        """Scan unpadded fit trajectories only, regardless of this view's partition."""
        bounds = {}
        moments = {}
        with h5py.File(self.path, 'r') as file:
            for demo in self.split['fit']:
                trajectory = file['data'][demo]
                arrays = {'action': encode_actions(trajectory['actions'][:])}
                arrays.update({key: trajectory['obs'][key][:] for key in LOWDIM_SHAPES})
                for key, value in arrays.items():
                    value = np.asarray(value, dtype=np.float64)
                    if not np.isfinite(value).all():
                        raise ValueError(f'Nonfinite fit values: {key}')
                    low, high = value.min(0), value.max(0)
                    if key in bounds:
                        low, high = np.minimum(low, bounds[key][0]), np.maximum(high, bounds[key][1])
                    bounds[key] = low, high
                    count, total, squared = moments.get(key, (0, np.zeros(value.shape[-1]), np.zeros(value.shape[-1])))
                    moments[key] = (count+len(value), total+value.sum(0), squared+(value*value).sum(0))
        parameters = {key: range_parameters(*bounds[key]) for key in LOWDIM_SHAPES}
        parameters['robot0_eef_quat'] = {'scale': [1.]*4, 'offset': [0.]*4}
        pos = range_parameters(bounds['action'][0][:3], bounds['action'][1][:3])
        parameters['action'] = {'scale': pos['scale']+[1.]*7, 'offset': pos['offset']+[0.]*7}
        for key in RGB_KEYS:
            parameters[key] = {'scale': 2., 'offset': -1.}
        statistics = {}
        for key, (count, total, squared) in moments.items():
            mean = total/count
            statistics[key] = {'min': bounds[key][0].tolist(), 'max': bounds[key][1].tolist(),
                               'mean': mean.tolist(), 'std': np.sqrt(np.maximum(0, squared/count-mean*mean)).tolist(),
                               'count': count}
        return {'parameters': parameters, 'input_statistics': statistics, 'fit_trajectories': self.split['fit'],
                'split_sha256': hashlib.sha256(self.split_path.read_bytes()).hexdigest(),
                'fit_only': True, 'padded_steps_included': False}


def audit_training_inputs(dataset, output, *, expected_counts=(160, 40)):
    """Audit real files without fitting a policy; keep only small JSON evidence."""
    from datetime import datetime, timezone
    from importlib.metadata import version
    import sys
    import time
    dataset, output = Path(dataset), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads((dataset/'manifest.json').read_text())
    if source.get('status') != 'prepared':
        raise ValueError('Dataset preparation must pass first')
    report = {'kind': 'training_input_audit', 'status': 'running',
              'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'python': sys.version, 'packages': {key: version(key) for key in ('numpy', 'scipy', 'h5py')},
              'training_started': False, 'legacy_scene_equivalence_verified': False,
              'full_file_hashes_rechecked': False, 'tasks': {}}
    report_path = output/'summary.json'
    def save():
        report_path.write_text(json.dumps(report, indent=2)+'\n')
    save()
    try:
        for task in ('can', 'square'):
            started = time.perf_counter()
            fit = DemonstrationWindows(dataset, task, 'fit')
            val = DemonstrationWindows(dataset, task, 'validation')
            if (len(fit.split['fit']), len(fit.split['validation'])) != expected_counts:
                raise ValueError('Expected the fixed 160/40 trajectory split')
            if fit.path.stat().st_size != source['tasks'][task]['file_bytes']:
                raise ValueError('Mounted file size differs from preparation manifest')
            normalizer = fit.fit_normalizer()
            (output/f'{task}-normalizer.json').write_text(json.dumps(normalizer, indent=2)+'\n')
            error = 0.
            with h5py.File(fit.path, 'r') as file:
                metadata = json.loads(file['data'].attrs['env_args'])
                # Validate transformation over every action, without image materialization.
                for demo in fit.split['fit']+fit.split['validation']:
                    raw = file['data'][demo]['actions'][:]
                    decoded = decode_actions(encode_actions(raw))
                    reference = Rotation.from_rotvec(raw[:, 3:6])
                    actual = Rotation.from_rotvec(decoded[:, 3:6])
                    error = max(error, float((actual*reference.inv()).magnitude().max()))
                    if not np.allclose(decoded[:, [0, 1, 2, 6]], raw[:, [0, 1, 2, 6]], atol=1e-6):
                        raise ValueError('Position or gripper roundtrip failed')
            if error > 2e-6:
                raise ValueError('Rotation roundtrip exceeded tolerance')
            samples = []
            for view in (fit, val):
                for index in sorted({0, len(view)//2, len(view)-1}):
                    sample = view[index]
                    params = normalizer['parameters']
                    action = normalize(sample['action'], params['action'])
                    if action.shape != (16, 10) or not np.isfinite(action).all():
                        raise ValueError('Invalid normalized action')
                    for key, value in sample['obs'].items():
                        if not np.isfinite(normalize(value, params[key])).all():
                            raise ValueError('Invalid normalized observation')
                    if executed_chunk(sample['action']).shape != (8, 7):
                        raise ValueError('Invalid execution chunk')
                    samples.append(dict(sample['provenance'], window_index=index,
                        action_shape=list(action.shape), obs_shapes={k: list(v.shape) for k,v in sample['obs'].items()}))
            report['tasks'][task] = dict(status='passed', fit_trajectories=len(fit.split['fit']),
                validation_trajectories=len(fit.split['validation']), fit_windows=len(fit), validation_windows=len(val),
                maximum_rotation_roundtrip_error_rad=error, samples=samples,
                source_sha256_record=source['tasks'][task]['sha256'],
                split_sha256=normalizer['split_sha256'],
                source_environment=metadata, elapsed_seconds=time.perf_counter()-started)
            report['tasks'][task]['action_representation_basis'] = 'Selected official image_abs member and upstream absolute-action conversion; metadata alone is not a representation check'
            if metadata.get('env_kwargs', {}).get('controller_configs', {}).get('control_delta') is True:
                report['tasks'][task]['metadata_warning'] = 'Original delta-controller metadata retained; no HDF5 metadata is rewritten'
            print(task, 'passed; windows:', len(fit), len(val), 'max rotation error:', error, flush=True)
            save()
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        save()
    return report
