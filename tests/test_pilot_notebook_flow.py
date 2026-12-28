"""Guard costly notebook regressions: archive before preview; skip completed task."""
import ast
import json
from pathlib import Path
import unittest


class PilotNotebookFlowTests(unittest.TestCase):
    def notebooks(self):
        root=Path(__file__).resolve().parents[1]/'experiments'
        for name in ('05_policy_rollout_pilot.ipynb','05_square_only_pilot.ipynb','06_camera_alignment_pilot.ipynb'):
            yield name,json.loads(next(root.glob(f'*/notebooks/{name}')).read_text(encoding='utf-8'))

    def test_archive_exists_before_optional_video_preview(self):
        for name,notebook in self.notebooks():
            code=[cell['source'] for cell in notebook['cells'] if cell['cell_type']=='code']
            archive=next(i for i,source in enumerate(code) if 'with ZipFile(archive' in source)
            preview=next(i for i,source in enumerate(code) if 'display(HTML(' in source)
            self.assertLess(archive,preview,name)
            self.assertNotIn('display(Video(',code[preview])
            self.assertIn('except Exception as error:',code[preview])

    def test_square_followup_does_not_repeat_can_episodes(self):
        for name,notebook in self.notebooks():
            config=None
            for cell in notebook['cells']:
                if cell['cell_type']!='code':continue
                for node in ast.parse(cell['source']).body:
                    if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='CONFIG':
                        config={kw.arg:ast.literal_eval(kw.value) for kw in node.value.keywords}
            expected=['square'] if 'square_only' in name else ['can','square']
            self.assertEqual(config['tasks'],expected,name)
            self.assertEqual(config['seeds'],[21001] if 'camera_alignment' in name else [21001,21002,21003])
