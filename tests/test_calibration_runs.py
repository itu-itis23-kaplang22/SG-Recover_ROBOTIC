"""Variable-length alarm band, calibration collection bookkeeping and the action-ranking check."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import collect_calibration as collection
from sg_recover.calibration import fit_band, fit_running_band, first_alarm
HAS_TORCH = importlib.util.find_spec('torch') is not None


def rollouts(rng, count, replans=50):
    """Successful runs of different lengths; slow runs also score higher, as a hard case."""
    lengths = rng.integers(15, replans+1, count)
    return [10+np.sin(np.arange(n)/5)+n/25+rng.normal(size=n)*(1+np.arange(n)/50) for n in lengths]


class RunningBandTests(unittest.TestCase):
    def test_equal_lengths_match_the_fixed_grid_band(self):
        rng = np.random.default_rng(0); shape, cal = rng.normal(size=(30, 6)), rng.normal(size=(40, 6))
        fixed = fit_band(shape, cal); band, supported = fit_running_band(shape, cal, replans=6, execute=8)
        self.assertEqual((supported, len(band.mean)), (6, 48))
        np.testing.assert_allclose(band.mean[::8], fixed.mean); np.testing.assert_allclose(band.scale[::8], fixed.scale)
        self.assertAlmostEqual(band.quantile, fixed.quantile)

    def test_ended_rollouts_are_left_out_and_the_unsupported_tail_is_held(self):
        shape = [[1., 1.], [3., 3.], [2., 5., 7.], [2., 7., 9., 100.]]
        band, supported = fit_running_band(shape, [[2.]]*30, replans=5, execute=2, minimum_active=2)
        self.assertEqual(supported, 3)
        np.testing.assert_allclose(band.mean[::2], [2, 4, 8, 8, 8])  # the single 100 is not used
        self.assertEqual(band.at(9), band.at(4))

    def test_false_alarms_on_new_successes_stay_near_alpha(self):
        rng = np.random.default_rng(1); rates = []
        for _ in range(60):
            band, _ = fit_running_band(rollouts(rng, 100), rollouts(rng, 100), replans=50, execute=8)
            rates.append(np.mean([first_alarm(band, c, 8) is not None for c in rollouts(rng, 100)]))
        self.assertGreater(np.mean(rates), .02); self.assertLess(np.mean(rates), .06)

    def test_first_alarm(self):
        band, _ = fit_running_band([[0., 0.], [2., 2.]], [[1., 1.]]*30, replans=2, execute=8, minimum_active=2)
        self.assertIsNone(first_alarm(band, [1., 1.], 8)); self.assertEqual(first_alarm(band, [0., 50.], 8), 1)

    def test_invalid_curves_are_rejected(self):
        good = [[1., 2.]]*20
        for shape, cal in ((good, []), (good, [[]]), (good, [[1., np.nan]]), (good, [[1.]*4]), (good[:5], good)):
            with self.assertRaises(ValueError): fit_running_band(shape, cal, replans=3, execute=8)


class CollectionTests(unittest.TestCase):
    config = dict(collection.DEFAULT_CONFIG, first_seed=20000, successes=4, maximum_attempts=6, minimum_active=2, max_steps=32)

    def folder(self):
        holder = tempfile.TemporaryDirectory(); self.addCleanup(holder.cleanup); output = Path(holder.name)
        for name in ('claims', 'episodes'): (output/name).mkdir()
        return output

    def record(self, output, seed, success, scores=(1., 2.), status='completed'):
        value = dict(seed=seed, success=success, status=status, scores=list(scores), control_steps=8*len(scores), wall_seconds=1.)
        collection.atomic_json(output/'episodes'/f'seed-{seed}.json', value); return value

    def test_seeds_are_claimed_once_and_in_order(self):
        output = self.folder()
        self.assertEqual([collection.claim(output, self.config, w) for w in (0, 1, 0)], [20000, 20001, 20002])
        for _ in range(3): collection.claim(output, self.config, 0)
        self.assertIsNone(collection.claim(output, self.config, 0))
        (output/'claims/20005').unlink(); (output/'stop').touch(); self.assertIsNone(collection.claim(output, self.config, 0))

    def test_a_late_seed_blocks_later_successes_and_a_crash_does_not(self):
        output = self.folder(); collection.claim(output, self.config, 0); collection.claim(output, self.config, 1)
        self.record(output, 20001, True)
        self.assertEqual(collection.finished_prefix(output, self.config), [])
        collection.abandon(output, 1); self.assertEqual(collection.finished_prefix(output, self.config), [])
        collection.abandon(output, 0)
        self.assertEqual([r['status'] for r in collection.finished_prefix(output, self.config)], ['error', 'completed'])

    def test_calibration_uses_only_the_first_needed_successes(self):
        output = self.folder(); outcomes = [True, False, True, True, True, True]
        for i, ok in enumerate(outcomes): self.record(output, 20000+i, ok, (1.+.1*i, 2.) if ok else (1., 2., 900.))
        records = collection.finished_prefix(output, self.config)
        self.assertTrue(collection.enough(records, self.config))
        used = collection.used_records(records, self.config); self.assertEqual(len(used), 5)
        band, summary, alarms = collection.calibrate(used, dict(self.config, alpha=.4))
        self.assertEqual((summary['shape_seeds'], summary['quantile_seeds']), ([20000, 20002], [20003, 20004]))
        self.assertEqual((summary['status'], summary['successes'], summary['failures']), ('completed_calibration', 4, 1))
        self.assertEqual(len(band.mean), 32); self.assertEqual(alarms, {20001: 2})
        self.assertEqual(summary['failed_rollouts']['median_first_alarm_step'], 16.)
        self.assertEqual(collection.calibrate(used, dict(self.config, alpha=.4, successes=6))[1]['status'], 'partial_calibration')

    def test_default_seeds_follow_the_protocol(self):
        protocol = json.loads((ROOT/'configs/protocol.json').read_text()); config = collection.DEFAULT_CONFIG
        seeds, calibration = protocol['seeds']['calibration_collection'], protocol['calibration']
        self.assertEqual(config['first_seed'], seeds['start']); self.assertLessEqual(config['maximum_attempts'], seeds['count'])
        self.assertEqual(config['successes'], calibration['successful_shape_rollouts']+calibration['successful_quantile_rollouts'])
        self.assertEqual((config['alpha'], config['minimum_active']), (calibration['alpha'], calibration['minimum_active_shape_rollouts']))
        self.assertEqual((config['execute'], config['max_steps']), (protocol['policy']['execute'], protocol['task_budgets']['can']))


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class RankingCheckTests(unittest.TestCase):
    def setUp(self):
        import check_action_ranking
        self.ranking = check_action_ranking

    def test_alternatives_come_from_the_right_windows(self):
        provenance = [dict(demo=d, start=s) for d in 'ab' for s in range(-1, 24)]
        other, near = self.ranking.alternatives(provenance, [0, 10, 24, 30], 16, np.random.default_rng(0))
        self.assertTrue(all(provenance[o]['demo'] != provenance[i]['demo'] for o, i in zip(other, [0, 10, 24, 30])))
        self.assertEqual([provenance[n]['start'] if n >= 0 else None for n in near], [15, None, 7, 20])

    def test_interval_resamples_trajectories(self):
        rng = np.random.default_rng(0); clusters = np.repeat(np.arange(10), 50); values = np.repeat(rng.normal(size=10), 50)
        result = self.ranking.clustered_interval(values, clusters, rng, 2000)
        self.assertEqual(result['trajectories'], 10); self.assertGreater(result['high']-result['low'], .5)  # not 500 independent values

    def test_rank_correlation(self):
        a = np.array([[1., 2, 3, 4], [1, 2, 3, 4]]); b = np.array([[10., 20, 30, 40], [4, 3, 2, 1]])
        np.testing.assert_allclose(self.ranking.rank_correlation(a, b), [1, -1])

    def test_a_perfect_score_picks_the_best_candidate_and_a_constant_one_does_not(self):
        import torch
        from types import SimpleNamespace
        class Identity:
            normalize = unnormalize = staticmethod(lambda x: x)
        def model(trajectory, time, global_cond): return trajectory*.8
        policy = SimpleNamespace(normalizer=dict(action=Identity), horizon=16, action_dim=10, model=model,
                                 noise_scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=100)))
        generator = torch.Generator().manual_seed(0); actions = torch.randn(80, 16, 10, generator=generator)
        features = actions.reshape(80, -1)  # the observation reveals the demonstrated chunk
        provenance = [dict(demo=str(i//20), start=i % 20) for i in range(80)]
        config = dict(self.ranking.DEFAULT_CONFIG, windows=80, bootstrap=200)
        settings = dict(sampler_steps=2, sample_autocast=False)
        def perfect(chunk, given): return (chunk[:, 1:9, :3]-given.reshape(-1, 16, 10)[:, 1:9, :3]).norm(dim=-1).mean(-1)+(chunk-given.reshape(-1, 16, 10)).abs().mean((1, 2))*1e-4
        result, _ = self.ranking.check(policy, perfect, features, actions, provenance, settings, config, torch.device('cpu'))
        self.assertEqual(self.ranking.verdict(result), dict(rejects_clearly_wrong_chunks=True, picks_closer_candidates_than_random=True))
        chosen = result['policy_candidates']['position_error_cm']
        self.assertAlmostEqual(chosen['rnd_choice']['mean'], chosen['best_possible']['mean'], delta=.01*chosen['best_possible']['mean'])
        blind, _ = self.ranking.check(policy, lambda chunk, given: chunk[:, 0, 9], features, actions, provenance, settings, config, torch.device('cpu'))
        self.assertFalse(self.ranking.verdict(blind)['rejects_clearly_wrong_chunks'])


class NotebookTests(unittest.TestCase):
    def setUp(self):
        notebook = json.loads((ROOT/'experiments/3_scores/notebooks/13_calibrate_can_alarm.ipynb').read_text(encoding='utf-8'))
        self.sources = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']

    def test_notebook_embeds_current_code_and_parses(self):
        for source in self.sources: ast.parse(source)
        setup = next(s for s in self.sources if s.startswith('EXPECTED_SOURCE ='))
        embedded = next(ast.literal_eval(n.value) for n in ast.parse(setup).body
                        if isinstance(n, ast.Assign) and n.targets[0].id == 'EMBEDDED')
        for name in ('collect_calibration.py', 'check_action_ranking.py', 'sg_recover/calibration.py', 'sg_recover/demo_look.py'): self.assertIn(name, embedded)
        for name, text in embedded.items():
            if name.endswith('__init__.py'): continue
            path = ROOT/('src' if name.startswith('sg_recover/') else 'scripts')/name
            self.assertEqual(path.read_text(encoding='utf-8'), text, 'Rebuild notebook 13: '+name)

    def test_only_the_recorded_policy_and_scores_are_selected(self):
        source = self.sources[0]
        pins = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and n.targets[0].id in ('POLICY_SHA256', 'SCORES_SHA256')}
        self.assertIn(pins['SCORES_SHA256'], (ROOT/'experiments/3_scores/guides/SCORE_MODELS.md').read_text(encoding='utf-8'))
        for scores, works in ((pins['SCORES_SHA256'], True), ('0'*64, False)):
            with tempfile.TemporaryDirectory() as holder:
                root = Path(holder); (root/'working').mkdir()
                for name, value in {'data/manifest.json': dict(kind='selective_official_demonstration_preparation', status='prepared'),
                        'sg10/artifacts/can/checkpoints.json': dict(best=dict(sha256=pins['POLICY_SHA256'])),
                        'old/artifacts/can/checkpoints.json': dict(best=dict(sha256='1'*64)),
                        'sg09/artifacts/can/summary.json': dict(score_models_sha256=scores)}.items():
                    path = root/'input'/name; path.parent.mkdir(parents=True); path.write_text(json.dumps(value))
                for name in ('sg10/artifacts/can/best.pt', 'old/artifacts/can/best.pt', 'sg09/artifacts/can/score-models.pt'): (root/'input'/name).touch()
                code = '\n'.join(l for l in source.replace('/kaggle', root.as_posix()).splitlines() if 'torch.cuda' not in l)
                scope = dict(print=lambda *a, **k: None)
                if works:
                    exec(code, scope); self.assertEqual(scope['policy_dir'], root/'input/sg10/artifacts/can'); self.assertEqual(scope['scores_dir'], root/'input/sg09/artifacts/can')
                else:
                    with self.assertRaisesRegex(RuntimeError, 'scores'): exec(code, scope)


if __name__ == '__main__':
    unittest.main()
