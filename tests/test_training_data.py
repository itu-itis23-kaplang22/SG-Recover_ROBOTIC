import json
from pathlib import Path
import tempfile
import unittest
import shutil

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from sg_recover.training_data import (DemonstrationWindows, encode_actions,
    decode_actions, executed_chunk, normalize, audit_training_inputs)


class TrainingDataTests(unittest.TestCase):
    def test_rotation_row_order_and_roundtrip(self):
        rng = np.random.default_rng(1103)
        actions = rng.normal(size=(256, 7))
        actions[:4, 3:6] = [[0, 0, 0], [np.pi, 0, 0], [0, -np.pi, 0], [0, 0, np.pi]]
        encoded = encode_actions(actions)
        reference = Rotation.from_rotvec(actions[:, 3:6]).as_matrix()
        np.testing.assert_allclose(encoded[:, 3:9], reference[:, :2].reshape(-1, 6), atol=1e-7)
        decoded = decode_actions(encoded)
        np.testing.assert_allclose(Rotation.from_rotvec(decoded[:, 3:6]).as_matrix(), reference, atol=3e-7)
        np.testing.assert_allclose(decoded[:, :3], actions[:, :3], atol=3e-7)
        np.testing.assert_allclose(decoded[:, 6], actions[:, 6], atol=3e-7)

    def test_execution_alignment(self):
        raw = np.zeros((2, 16, 7))
        raw[:, :, 0] = np.arange(16)
        result = executed_chunk(encode_actions(raw))
        self.assertEqual(result.shape, (2, 8, 7))
        np.testing.assert_array_equal(result[:, :, 0], np.tile(np.arange(1, 9), (2, 1)))

    def test_invalid_rotations_fail(self):
        with self.assertRaises(ValueError):
            decode_actions(np.zeros((1, 10)))
        value = np.zeros((1, 10)); value[:, 3] = value[:, 6] = 1
        with self.assertRaises(ValueError):
            decode_actions(value)
        with self.assertRaises(ValueError):
            encode_actions(np.full((1, 7), np.nan))

    def fixture(self, root):
        path = root/'can/ph/image_abs.hdf5'
        path.parent.mkdir(parents=True)
        (root/'splits').mkdir()
        split = {'fit': ['demo_0'], 'validation': ['demo_1']}
        (root/'splits/can.json').write_text(json.dumps(split))
        with h5py.File(path, 'w') as file:
            file.create_group('data').attrs['env_args'] = json.dumps({'env_name': 'fixture'})
            for i in range(2):
                group = file.create_group(f'data/demo_{i}')
                action = np.zeros((20, 7), np.float32)
                action[:, 0] = np.arange(20)+(10000 if i else 0)
                group['actions'] = action
                obs = group.create_group('obs')
                for key in ('agentview_image', 'robot0_eye_in_hand_image'):
                    image = np.zeros((20, 84, 84, 3), np.uint8)
                    image[:, 0, 0, 0] = np.arange(20)
                    image[:, -1, 0, 0] = 200
                    obs[key] = image
                for key, width in (('robot0_eef_pos', 3), ('robot0_eef_quat', 4), ('robot0_gripper_qpos', 2)):
                    obs[key] = np.full((20, width), i*10000+2, np.float32)

    def test_endpoint_padding_images_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            view = DemonstrationWindows(root, 'can')
            self.assertEqual(len(view), 13)
            first, last = view[0], view[-1]
            np.testing.assert_array_equal(first['action'][:, 0], np.r_[0, np.arange(15)])
            np.testing.assert_array_equal(last['action'][:, 0], np.r_[np.arange(11, 20), [19]*7])
            image = view[1]['obs']['agentview_image']
            self.assertEqual(image.shape, (2, 3, 84, 84))
            self.assertAlmostEqual(float(image[1, 0, 0, 0]), 1/255)
            self.assertAlmostEqual(float(image[1, 0, -1, 0]), 200/255)
            self.assertEqual(first['provenance']['demo'], 'demo_0')
            self.assertEqual(DemonstrationWindows(root, 'can', 'validation')[0]['provenance']['demo'], 'demo_1')

    def test_normalizer_excludes_validation_and_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            info = DemonstrationWindows(root, 'can', 'validation').fit_normalizer()
            self.assertEqual(info['fit_trajectories'], ['demo_0'])
            params = info['parameters']
            np.testing.assert_allclose(normalize(np.array([[0]*10, [19]+[0]*9]), params['action'])[:, 0], [-1, 1])
            np.testing.assert_allclose(normalize([2, 2, 2], params['robot0_eef_pos']), 0)
            self.assertEqual(params['action']['scale'][3:], [1.]*7)

    def test_split_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            (root/'splits/can.json').write_text(json.dumps({'fit': ['demo_0'], 'validation': ['demo_0']}))
            with self.assertRaises(ValueError):
                DemonstrationWindows(root, 'can')

    def test_complete_audit_and_saved_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            shutil.copytree(root/'can', root/'square')
            shutil.copyfile(root/'splits/can.json', root/'splits/square.json')
            tasks = {task: {'file_bytes': (root/task/'ph/image_abs.hdf5').stat().st_size,
                            'sha256': 'fixture-not-a-real-dataset'} for task in ('can', 'square')}
            (root/'manifest.json').write_text(json.dumps({'status': 'prepared', 'tasks': tasks}))
            result = audit_training_inputs(root, root/'audit', expected_counts=(1, 1))
            self.assertEqual(result['status'], 'passed')
            self.assertEqual(result['tasks']['can']['fit_windows'], 13)
            self.assertFalse(result['training_started'])
            self.assertTrue((root/'audit/square-normalizer.json').exists())
            with self.assertRaises(ValueError):
                audit_training_inputs(root, root/'failed-audit')
            self.assertEqual(json.loads((root/'failed-audit/summary.json').read_text())['status'], 'failed')
