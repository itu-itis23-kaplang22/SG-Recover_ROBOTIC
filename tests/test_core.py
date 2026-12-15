import tempfile
import io
from contextlib import redirect_stdout
import unittest
from pathlib import Path
import numpy as np
from sg_recover.calibration import Band, fit_band
from sg_recover.engine import Config, Method, run_episode
from sg_recover.ranking import choose
from sg_recover.rewind import Pose, rewind_path
from sg_recover.statistics import wilson, paired, holm
from sg_recover.synthetic import SyntheticEnvironment, SyntheticModels
from sg_recover.cli import smoke, analyze
import json


def constant_band(length=160):
    return Band(np.ones(length)*.1, np.ones(length), 1., .05)


class CalibrationTests(unittest.TestCase):
    def test_finite_sample_quantile(self):
        shape = np.array([[-1., -1.], [1., 1.]])
        cal = np.repeat(np.arange(1, 20)[:, None], 2, axis=1)
        band = fit_band(shape, cal)
        self.assertAlmostEqual(band.at(0)[1], 19.)

    def test_small_calibration_is_unbounded(self):
        band = fit_band([[0, 0], [1, 1]], [[1, 1]] * 18)
        self.assertTrue(np.isinf(band.quantile))

    def test_simultaneous_max_and_round_trip(self):
        shape = np.array([[-1., -1.], [1., 1.]])
        cal = np.array([[1., 4.]] * 19)
        band = fit_band(shape, cal)
        self.assertAlmostEqual(band.at(0)[1], 4.)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'band.npz'
            band.save(path)
            self.assertEqual(Band.load(path).at(1), band.at(1))
        with self.assertRaises(IndexError):
            band.at(2)

    def test_invalid_inputs(self):
        for cal in ([[float('nan'), 1]], [[1, 2, 3]]):
            with self.assertRaises(ValueError):
                fit_band([[0, 1], [1, 2]], cal)


class RankingTests(unittest.TestCase):
    def test_failure_penalty_changes_choice(self):
        chunks = np.array([[[0.]], [[10.]]])
        rng = np.random.default_rng(0)
        self.assertEqual(choose(chunks, [0, 1], 'rank', rng), 0)
        self.assertEqual(choose(chunks, [0, 1], 'failure_aware', rng, [chunks[0]], penalty=2), 1)
        self.assertEqual(choose(chunks, [0, 1], 'failure_aware', rng, penalty=2), 0)

    def test_ties_and_nonfinite(self):
        chunks = np.zeros((8, 16, 3))
        self.assertEqual(choose(chunks, np.ones(8), 'rank', np.random.default_rng(2)), 0)
        with self.assertRaises(ValueError):
            choose(chunks, np.full(8, np.nan), 'rank', np.random.default_rng(2))


class RewindTests(unittest.TestCase):
    def test_lift_quaternion_and_gripper(self):
        start = Pose(np.array([0., 0., .1]), np.array([0, 0, 0, 1]), -1.)
        target = Pose(np.array([.2, .1, .2]), np.array([0, 0, 1, 0]), 1.)
        path = list(rewind_path(start, target))
        self.assertEqual(len(path), 30)
        self.assertAlmostEqual(path[9].position[2], .25)
        np.testing.assert_allclose(path[-1].position, target.position)
        self.assertTrue(all(p.gripper == -1. for p in path))
        np.testing.assert_allclose([np.linalg.norm(p.quaternion) for p in path], 1)
        start_array = np.array([1., 2., 3.])
        pose = Pose(start_array, np.array([0, 0, 0, 1]), 1.)
        start_array[0] = 9
        self.assertEqual(pose.position[0], 1.)


class EngineTests(unittest.TestCase):
    def run_case(self, method, condition='synthetic_persistent', budget=160):
        env = SyntheticEnvironment()
        result = run_episode(env, SyntheticModels(), constant_band(), method, 42,
                             condition, Config(budget=budget))
        return env, result

    def test_policy_ignores_alarm_and_stop_stops(self):
        _, policy = self.run_case(Method.POLICY)
        _, stop = self.run_case(Method.STOP)
        self.assertTrue(policy.success)
        self.assertEqual(stop.steps, 24)
        self.assertEqual(stop.reason, 'detect_stop')

    def test_no_checkpoint_and_retry_limits(self):
        _, no = self.run_case(Method.RANK, 'synthetic_initial_shift')
        self.assertEqual(no.reason, 'no_checkpoint')
        _, repeated = self.run_case(Method.BLIND)
        self.assertEqual(repeated.reason, 'retry_limit')
        self.assertEqual(repeated.rewinds, 2)
        self.assertEqual(repeated.rewind_steps, 60)

    def test_budget_truncates_rewind(self):
        env, result = self.run_case(Method.RANK, budget=31)
        self.assertEqual(result.steps, 31)
        self.assertEqual(result.rewind_steps, 7)
        self.assertEqual(env.steps, result.steps)

    def test_rewind_never_resets_object_or_disturbance(self):
        env, result = self.run_case(Method.RANK, 'synthetic_object_shift', budget=80)
        self.assertTrue(env.applied)
        self.assertAlmostEqual(env.object_position[0], .4)
        self.assertGreater(result.rewinds, 0)
        self.assertEqual(env.steps, result.steps)

    def test_abort_requires_two_checks(self):
        env, result = self.run_case(Method.ABORT)
        self.assertEqual(result.reason, 'early_abort')
        self.assertEqual(result.rewinds, 1)
        self.assertEqual(result.steps, 24 + 30 + 8)
        self.assertEqual(env.history_resets, 1)

    def test_compute_matched_and_deterministic(self):
        class Recording(SyntheticModels):
            def __init__(self):
                self.calls = []
                self.scores = []
            def sample(self, obs, count, rng):
                chunks = super().sample(obs, count, rng)
                self.calls.append(chunks.copy())
                return chunks
            def score(self, obs, chunks):
                self.scores.append(len(chunks))
                return super().score(obs, chunks)
        runs = []
        for method in (Method.RANDOM, Method.RANK):
            models = Recording()
            result = run_episode(SyntheticEnvironment(), models, constant_band(), method,
                                 42, 'synthetic_persistent', Config(budget=80))
            runs.append((models, result))
        self.assertEqual(runs[0][0].scores, runs[1][0].scores)
        self.assertIn(8, runs[0][0].scores)
        for a, b in zip(runs[0][0].calls, runs[1][0].calls):
            np.testing.assert_array_equal(a, b)
        _, first = self.run_case(Method.FAILURE)
        _, second = self.run_case(Method.FAILURE)
        self.assertEqual(first.events, second.events)

    def test_history_cleared_after_every_completed_rewind(self):
        env, result = self.run_case(Method.BLIND)
        self.assertEqual(env.history_resets, result.rewinds)
        events = [event for event in result.events if event['kind'] == 'rewind']
        self.assertTrue(all(event['phase']-event['checkpoint_phase'] >= 16 for event in events))

    def test_execution_uses_policy_aligned_slice(self):
        class TimeIndexed(SyntheticModels):
            def sample(self, observation, count, rng):
                chunks = np.zeros((count, 16, 3))
                chunks[:, :, 0] = np.arange(16)/1000
                return chunks
        env = SyntheticEnvironment()
        result = run_episode(env, TimeIndexed(), constant_band(), Method.POLICY, 0,
                             'synthetic_nominal', Config(budget=8))
        self.assertEqual(result.steps, 8)
        self.assertAlmostEqual(env.robot[0], sum(range(1, 9))/1000)

    def test_single_high_post_rewind_check_does_not_abort(self):
        class Transient(SyntheticEnvironment):
            def observe(self):
                obs = super().observe()
                obs[-1] = 3. if 24 <= self.steps < 55 else .05
                return obs
        result = run_episode(Transient(), SyntheticModels(), constant_band(), Method.ABORT,
                             0, 'synthetic_nominal', Config(budget=100))
        self.assertNotEqual(result.reason, 'early_abort')
        self.assertEqual(result.rewinds, 1)

    def test_failure_memory_is_consumed_after_checkpoint_rewind(self):
        from unittest.mock import patch
        from sg_recover.ranking import choose as real_choose
        lengths = []
        def recording(chunks, scores, mode, rng, failed_chunks=(), penalty=1.):
            if mode == 'failure_aware':
                lengths.append(len(failed_chunks))
            return real_choose(chunks, scores, mode, rng, failed_chunks, penalty)
        with patch('sg_recover.engine.choose', recording):
            self.run_case(Method.FAILURE)
        self.assertTrue(any(length > 0 for length in lengths))


class StatisticsTests(unittest.TestCase):
    def test_known_values(self):
        low, high = wilson([0]*100)
        self.assertAlmostEqual(low, 0)
        self.assertLess(high, .04)
        result = paired([1]*10, [0]*10, bootstrap=100)
        self.assertEqual(result['ci95'], [1., 1.])
        self.assertAlmostEqual(result['mcnemar_exact_p'], 2/1024)
        self.assertEqual(holm([.01, .03, .2]), [.03, .06, .2])


class ArtifactTests(unittest.TestCase):
    def test_run_provenance_and_missing_pairs(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'run'
            with redirect_stdout(io.StringIO()):
                smoke(output, 1)
            manifest = json.loads((output/'manifest.json').read_text())
            self.assertIs(manifest['benchmark_results'], False)
            episodes = (output/'episodes.jsonl').read_text().splitlines()
            self.assertEqual(len(episodes), 35)
            with self.assertRaises(FileExistsError):
                smoke(output, 1)
            # Remove one whole method group; a partial result must not analyze.
            partial = [line for line in episodes if json.loads(line)['method'] != 'policy']
            (output/'episodes.jsonl').write_text('\n'.join(partial)+'\n')
            with self.assertRaises(ValueError):
                analyze(output)


if __name__ == '__main__':
    unittest.main()
