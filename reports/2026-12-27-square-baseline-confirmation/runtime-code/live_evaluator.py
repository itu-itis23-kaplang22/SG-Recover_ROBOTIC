"""Worker: run live Can episodes for each policy snapshot the trainer requests.

Protocol (all writes are atomic renames): the trainer writes request.json with
an id, weights path, seeds and sampler steps. Worker i of n runs seeds[i::n]
and writes <output>/<id>/seed-<seed>.json. A ``stop`` file ends the worker.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('LP_NUM_THREADS', '2')

import argparse
import json
from pathlib import Path
import random
import sys
import time
import traceback

import h5py
import numpy as np
import torch

from evaluate_policy_pilot import frame_panel, make_environment
from sg_recover.fast_policy import build_policy, load_weights, sample_actions
from sg_recover.demo_look import demonstration_look
from sg_recover.live_rollout import CanScene, run_can_episode
from sg_recover.training_records import write_csv


def atomic_json(path, value):
    temporary = path.with_name(path.name+f'.{os.getpid()}.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n'); os.replace(temporary, path)


def seeded_scene(metadata, seed, max_steps, look=True):
    """Same construction and seeding order as evaluate_policy_pilot; ``look`` draws the demonstrations' scene."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    with demonstration_look(look): environment, _ = make_environment(metadata, max_steps)
    environment.rng = np.random.default_rng(seed)
    random.seed(seed); np.random.seed(seed)
    return CanScene(environment)


def episode(policy, metadata, seed, request, device, folder):
    import imageio.v2 as imageio
    record = dict(seed=seed, status='error', success=False, grasped=False, lifted=False, minimum_reach_m=None)
    scene = writer = None
    try:
        scene = seeded_scene(metadata, seed, request['max_steps'], request['demonstration_look'])
        # Rendered frames only: two per eight control steps (5 fps is about real time).
        writer = imageio.get_writer(str(folder/f'seed-{seed}.mp4'), fps=5, codec='libx264', macro_block_size=1)
        def predict(observations):
            values = {key: torch.from_numpy(value).to(device) for key, value in observations.items()}
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                return sample_actions(policy, values, request['sampler_steps']).float().cpu().numpy()[0]
        result, rows = run_can_episode(scene, predict, max_steps=request['max_steps'],
                                       on_frame=lambda observation, step: writer.append_data(frame_panel(observation)))
        write_csv(folder/f'seed-{seed}-steps.csv', rows)
        record.update(result, status='completed')
    except Exception as error:
        record.update(error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        print(record['traceback'], flush=True)
    finally:
        if writer is not None: writer.close()
        if scene is not None: scene.environment.close()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exchange', 'output', 'dataset', 'source-root'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--worker', type=int, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root))
    torch.set_num_threads(1)
    device = torch.device(args.device)
    with h5py.File(args.dataset/'can/ph/image_abs.hdf5', 'r') as file:
        metadata = json.loads(file['data'].attrs['env_args'])
    if metadata['env_name'] != 'PickPlaceCan': raise ValueError('Expected the Can dataset')
    policy, finished = None, None
    while not (args.exchange/'stop').exists():
        path = args.exchange/'request.json'
        request = json.loads(path.read_text()) if path.exists() else None
        if request is None or request['id'] == finished:
            time.sleep(1); continue
        state = torch.load(request['weights'], map_location='cpu', weights_only=True)['ema']
        if policy is None: policy = build_policy(args.source_root, 'can', state, device)
        else: load_weights(policy, state, device)
        policy.eval().requires_grad_(False); del state
        folder = args.output/request['id']; folder.mkdir(parents=True, exist_ok=True)
        for seed in request['seeds'][args.worker::args.workers]:
            if (args.exchange/'stop').exists(): break
            record = episode(policy, metadata, seed, request, device, folder)
            atomic_json(folder/f'seed-{seed}.json', record)
            print(request['id'], seed, record['status'], 'success', record['success'], 'lifted', record['lifted'],
                  f"{record.get('wall_seconds', 0):.0f}s", flush=True)
        finished = request['id']


if __name__ == '__main__':
    main()
