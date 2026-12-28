"""The live tests must show the policy the scene its demonstrations were recorded in."""
import importlib.util
import json
from pathlib import Path
import random
import sys
import unittest
import xml.etree.ElementTree as ElementTree

import numpy as np

from sg_recover.demo_look import LIGHTS, apply_demonstration_look, demonstration_look, recording_has_this_look

ROOT = Path(__file__).resolve().parents[1]
HAS_SIMULATOR = all(importlib.util.find_spec(n) for n in ('robosuite', 'torch', 'h5py', 'imageio'))
MODERN = '''<mujoco><asset>
<texture name="texplane" type="2d" file="/site/textures/light-gray-floor-tile.png"/>
<texture name="tex-light-gray-plaster" type="2d" file="C:\\site\\textures\\light-gray-plaster.png"/>
<texture name="tex-light-wood" type="2d" file="/site/textures/light-wood.png"/></asset>
<worldbody><geom name="floor"/><light pos="1 1 1.5" dir="-.2 -.2 -1" directional="true"/>
<body name="b"><joint name="j"/><light name="lamp" pos="0 0 1"/></body></worldbody></mujoco>'''


class DemoLookTests(unittest.TestCase):
    def test_only_floor_walls_and_scene_lights_change(self):
        root = ElementTree.fromstring(apply_demonstration_look(MODERN))
        self.assertEqual([t.get('file') for t in root.iter('texture')],
            ['/site/textures/wood-tiles.png', 'C:\\site\\textures\\cream-plaster.png', '/site/textures/light-wood.png'])
        self.assertEqual([light.attrib for light in root.find('worldbody').findall('light')], list(LIGHTS))
        self.assertIsNotNone(root.find('.//body/light[@name="lamp"]')); self.assertIsNotNone(root.find('.//joint[@name="j"]'))

    def test_unknown_scene_is_refused(self):
        with self.assertRaises(ValueError): apply_demonstration_look(MODERN.replace('light-gray-floor-tile', 'other'))
        with self.assertRaises(ValueError): apply_demonstration_look(apply_demonstration_look(MODERN))

    def test_recording_is_recognised(self):
        self.assertFalse(recording_has_this_look(MODERN))
        changed = apply_demonstration_look(MODERN)
        self.assertTrue(recording_has_this_look(changed)); self.assertTrue(recording_has_this_look(changed.replace('pos="1 1 4"', 'pos="1.0 1.0 4.0"')))
        self.assertFalse(recording_has_this_look(changed.replace('pos="1 1 4"', 'pos="1 1 3"')))

    @unittest.skipUnless(HAS_SIMULATOR, 'needs robosuite and torch')
    def test_real_scene_keeps_its_physics_and_the_change_does_not_leak(self):
        sys.path.insert(0, str(ROOT/'scripts'))
        from live_evaluator import seeded_scene
        metadata = json.loads((ROOT/'experiments/2_can_policy/evidence/2026-12-18-can-extension-complete/live/after/can-21001/environment.json').read_text())['source_metadata']
        results = []
        for look in (False, True, False):
            scene = seeded_scene(metadata, 10000, 20, look); first = scene.reset()['agentview_image'].astype(float)
            for _ in range(5): scene.step(np.r_[np.asarray(scene.observe(False)['robot0_eef_pos']), 0, 3.1, 0, -1])
            results.append((first, np.array(scene.environment.sim.get_state().flatten()))); scene.environment.close()
        np.testing.assert_array_equal(results[0][1], results[1][1])
        self.assertGreater(np.abs(results[0][0]-results[1][0]).mean(), 10)
        self.assertLess(np.abs(results[0][0]-results[2][0]).mean(), 1)


if __name__ == '__main__': unittest.main()
