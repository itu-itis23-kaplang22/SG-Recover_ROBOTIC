"""Does RND prefer good actions for a FIXED observation? Offline check on demonstrations.

Uses the features and actions exported with the scores, so no image or
simulator is needed. Two questions, on windows the scores never trained on:

1. Does the demonstrated chunk score lower than a wrong chunk for the same observation?
2. Among eight policy samples, is the lowest-scoring one closer to the
   demonstrated chunk than a random one? This is the choice SG-Recover makes.

Fit windows are reported for contrast only: RND memorised part of them.
Closeness to one demonstration is a proxy. It is not recovery success.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from sg_recover.ranking import choose
from sg_recover.training_records import file_sha256, write_json

DEFAULT_CONFIG = dict(windows=1000, candidates=8, shifts_cm=[1, 2, 5], near_steps=16,
                      bootstrap=2000, batch_size=512, seed=1103)
EXECUTED = slice(1, 9)


def spread(count, limit):
    """Evenly spaced window indices covering all trajectories."""
    return np.unique(np.linspace(0, count-1, min(count, limit)).round().astype(int))


def alternatives(provenance, chosen, near_steps, rng):
    """For each chosen window: one from another trajectory, and one ``near_steps`` away in its own (or -1)."""
    demos = np.array([p['demo'] for p in provenance])
    where = {(p['demo'], p['start']): i for i, p in enumerate(provenance)}
    other = np.array([rng.choice(np.flatnonzero(demos != demos[i])) for i in chosen])
    near = []
    for i in chosen:
        demo, start = provenance[i]['demo'], provenance[i]['start']
        near.append(next((where[demo, start+s] for s in (near_steps, -near_steps) if (demo, start+s) in where), -1))
    return other, np.array(near)


def clustered_interval(values, clusters, rng, repeats):
    """Mean and 95% percentile bootstrap interval, resampling whole trajectories."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    names = np.unique(clusters)
    totals = np.array([[values[clusters == n].sum(), (clusters == n).sum()] for n in names])
    drawn = totals[rng.integers(len(names), size=(repeats, len(names)))].sum(1)
    low, high = np.quantile(drawn[:, 0]/drawn[:, 1], [.025, .975])
    return dict(mean=float(values.mean()), low=float(low), high=float(high), windows=len(values), trajectories=len(names))


def rank_correlation(a, b):
    """Spearman correlation within each row (continuous values, so ties are negligible)."""
    a, b = (np.argsort(np.argsort(x, axis=1), axis=1).astype(float) for x in (a, b))
    a -= a.mean(1, keepdims=True); b -= b.mean(1, keepdims=True)
    return (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))


@torch.no_grad()
def sample_candidates(policy, features, count, steps, autocast, batch_size):
    """Policy samples from stored features: ``fast_policy.sample_actions`` without re-encoding images."""
    from sg_recover.fast_policy import integrate
    repeated, chunks = features.repeat_interleave(count, 0), []
    for part in repeated.split(batch_size):
        noise = torch.randn((len(part), policy.horizon, policy.action_dim), device=part.device)
        with torch.autocast(part.device.type, dtype=torch.float16, enabled=autocast and part.device.type == 'cuda'):
            chunks.append(integrate(policy.model, noise, part, steps, policy.noise_scheduler.config.num_train_timesteps).float())
    return torch.cat(chunks).reshape(len(features), count, policy.horizon, policy.action_dim)


def check(policy, rnd, features, actions, provenance, settings, config, device):
    rng = np.random.default_rng(config['seed']); torch.manual_seed(config['seed'])
    chosen = spread(len(provenance), config['windows'])
    demos = np.array([provenance[i]['demo'] for i in chosen])
    observed, demonstrated = features[chosen].to(device), actions[chosen].to(device)
    field = policy.normalizer['action']
    def score(chunks, given=observed):
        with torch.no_grad():
            return torch.cat([rnd(c, o) for c, o in zip(chunks.split(config['batch_size']), given.split(config['batch_size']))]).float().cpu().numpy()
    reference = score(demonstrated)
    other, near = alternatives(provenance, chosen, config['near_steps'], rng)
    wrong = {'chunk from another demonstration': (actions[other].to(device), np.ones(len(chosen), bool)),
             f"same demonstration, {config['near_steps']} steps away": (actions[np.maximum(near, 0)].to(device), near >= 0)}
    physical = field.unnormalize(demonstrated)
    for shift in config['shifts_cm']:
        direction = rng.normal(size=(len(chosen), 3)); direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        moved = physical.clone()
        moved[..., :3] += torch.from_numpy(direction*shift/100).to(moved)[:, None]
        wrong[f'demonstrated chunk moved {shift} cm'] = (field.normalize(moved).float(), np.ones(len(chosen), bool))
    flipped = physical.clone(); flipped[..., 9] *= -1
    wrong['gripper command reversed'] = (field.normalize(flipped).float(), np.ones(len(chosen), bool))
    preference = {name: clustered_interval((reference < score(chunks))[valid], demos[valid], rng, config['bootstrap'])
                  for name, (chunks, valid) in wrong.items()}

    count = config['candidates']
    candidates = sample_candidates(policy, observed, count, settings['sampler_steps'], settings['sample_autocast'], config['batch_size'])
    scores = score(candidates.flatten(0, 1), observed.repeat_interleave(count, 0)).reshape(len(chosen), count)
    error = 100*(field.unnormalize(candidates)[:, :, EXECUTED, :3]-physical[:, None, EXECUTED, :3]).norm(dim=-1).mean(-1).cpu().numpy()
    picked = np.array([choose(c, s, 'rank', rng) for c, s in zip(candidates.cpu().numpy(), scores)])
    chosen_error = error[np.arange(len(chosen)), picked]
    interval = lambda values: clustered_interval(values, demos, rng, config['bootstrap'])
    return dict(demonstrated_chunk_preferred=preference, policy_candidates=dict(
        count=count, position_error_cm=dict(rnd_choice=interval(chosen_error), random_choice=interval(error.mean(1)),
                                            best_possible=interval(error.min(1)), spread_within_set=interval(error.std(1))),
        rnd_minus_random_cm=interval(chosen_error-error.mean(1)),
        score_error_rank_correlation=interval(rank_correlation(scores, error)),
        demonstrated_chunk_beats_candidates=interval((reference[:, None] < scores).mean(1)))), dict(scores=scores, error_cm=error, demonstrated=reference)


def verdict(result):
    """Fixed before the run (decision 0006)."""
    preferred, candidates = result['demonstrated_chunk_preferred'], result['policy_candidates']
    rejects = all(preferred[name]['mean'] >= .9 for name in ('chunk from another demonstration', 'demonstrated chunk moved 5 cm'))
    helps = candidates['rnd_minus_random_cm']['high'] < 0
    return dict(rejects_clearly_wrong_chunks=rejects, picks_closer_candidates_than_random=helps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('policy-dir', 'scores', 'source-root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--config', type=Path); parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(); sys.path.insert(0, str(args.source_root))
    from sg_recover.fast_policy import build_policy
    from sg_recover.scores import load_bundle
    config = dict(DEFAULT_CONFIG, **(json.loads(args.config.read_text()) if args.config else {}))
    if set(config) != set(DEFAULT_CONFIG): raise ValueError('Unknown ranking configuration keys')
    args.output.mkdir(parents=True, exist_ok=False); started = time.perf_counter(); device = torch.device(args.device)
    digest = file_sha256(args.policy_dir/'best.pt')
    _, rnd, identity = load_bundle(args.scores/'score-models.pt', digest, device)
    if file_sha256(args.scores/'features.pt') != identity['features_sha256']: raise ValueError('Features do not belong to these scores')
    policy = build_policy(args.source_root, 'can', torch.load(args.policy_dir/'best.pt', map_location='cpu', weights_only=True)['ema'], device)
    policy.eval().requires_grad_(False)
    data = torch.load(args.scores/'features.pt', map_location='cpu', weights_only=True)
    provenance = json.loads((args.scores/'feature-windows.json').read_text())
    summary = dict(kind='rnd_action_ranking_check', config=config, policy_checkpoint_sha256=digest,
                   score_models_sha256=file_sha256(args.scores/'score-models.pt'), policy_settings=identity['policy_settings'], recovery_measured=False)
    for partition in ('validation', 'fit'):
        summary[partition], arrays = check(policy, rnd, data[partition]['features'], data[partition]['actions'], provenance[partition],
                                           identity['policy_settings'], config, device)
        np.savez_compressed(args.output/f'{partition}.npz', **arrays)
    summary['verdict'] = verdict(summary['validation'])
    summary['elapsed_seconds'] = time.perf_counter()-started
    write_json(args.output/'summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('validation', 'fit', 'verdict', 'elapsed_seconds')}, indent=1), flush=True)


if __name__ == '__main__':
    main()
