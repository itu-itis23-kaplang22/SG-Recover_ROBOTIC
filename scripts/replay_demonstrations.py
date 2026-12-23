"""Simulator check: replay recorded human Can demonstrations in the modern simulator.

Each recorded start (robot, gripper and can joints, by name) is applied to the
modern scene and the recorded absolute actions run open loop. If valid replays
never succeed, training more on these demonstrations cannot be trusted to help.
Validity is judged on the start: the end effector must match the recording.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
import json
from pathlib import Path
import traceback

import h5py
import numpy as np
from PIL import Image

from live_evaluator import seeded_scene
from sg_recover.demo_look import recording_has_this_look
from sg_recover.live_rollout import apply_recorded_start, replay_actions
from sg_recover.training_data import RGB_KEYS
from sg_recover.training_records import write_json

START_TOLERANCE_M = .01


def replay(file, metadata, demo, seed, output):
    record = dict(demo=demo, status='error', valid=False, success=False, lifted=False)
    trajectory = file['data'][demo]; scene = None
    try:
        if 'states' not in trajectory or 'model_file' not in trajectory.attrs:
            raise KeyError('Recorded simulator states/model are absent from this dataset')
        xml = trajectory.attrs['model_file']; xml = xml.decode() if isinstance(xml, bytes) else xml
        record['recording_has_live_test_look'] = recording_has_this_look(xml)
        scene = seeded_scene(metadata, seed, 400); scene.reset()
        apply_recorded_start(scene, xml, trajectory['states'][0])
        observation = scene.observe(); recorded = trajectory['obs']
        eef = recorded['robot0_eef_pos'][:]
        start_error = float(np.linalg.norm(np.asarray(observation['robot0_eef_pos'])-eef[0]))
        # Live frames are raw OpenGL rows; stored dataset frames are already flipped.
        live = [observation[key][::-1] for key in RGB_KEYS]; stored = [recorded[key][0] for key in RGB_KEYS]
        Image.fromarray(np.concatenate([np.concatenate(stored, 1), np.concatenate(live, 1)], 0)).save(output/f'{demo}-stored-over-live.png')
        record.update(start_eef_error_m=start_error, valid=start_error < START_TOLERANCE_M,
                      **{f'{key}_mean_absolute_difference': float(np.abs(a.astype(float)-b).mean()) for key, a, b in zip(RGB_KEYS, live, stored)})
        record.update(replay_actions(scene, trajectory['actions'][:], eef), status='completed')
    except Exception as error:
        record.update(error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
    finally:
        if scene is not None: scene.environment.close()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    demos = json.loads((args.dataset/'splits/can.json').read_text())['fit'][:args.count]
    records, failure = [], None
    try: records = run(args, demos)
    except Exception as error:  # Always leave a report; an unfinished check is inconclusive.
        failure = f'{type(error).__name__}: {error}'; print(traceback.format_exc(), flush=True)
    summary = summarize(records); write_json(args.output/'summary.json', dict(summary, failure=failure))
    print(f"REPLAY VERDICT: {summary['verdict']}; {summary['successes']}/{summary['valid']} valid replays succeeded", flush=True)


def run(args, demos):
    records = []
    with h5py.File(args.dataset/'can/ph/image_abs.hdf5', 'r') as file:
        metadata = json.loads(file['data'].attrs['env_args'])
        for index, demo in enumerate(demos):
            record = replay(file, metadata, demo, 12000+index, args.output); records.append(record)
            print(demo, {k: record.get(k) for k in ('status', 'valid', 'success', 'lifted', 'start_eef_error_m', 'median_eef_error_m', 'recording_has_live_test_look', 'agentview_image_mean_absolute_difference', 'robot0_eye_in_hand_image_mean_absolute_difference', 'error')}, flush=True)
    return records


def summarize(records):
    valid = [r for r in records if r['valid'] and r['status'] == 'completed']
    successes = sum(r['success'] for r in valid)
    verdict = ('inconclusive' if len(valid) < max(1, len(records)//2) else
               'simulator_mismatch' if successes == 0 else 'simulator_usable')
    return dict(kind='recorded_demonstration_replay', verdict=verdict, replays=len(records), valid=len(valid),
                successes=successes, lifted=sum(r['lifted'] for r in valid), open_loop=True, records=records)


if __name__ == '__main__':
    main()
