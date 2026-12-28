import hashlib,json,tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
from sg_recover.square_archive import snapshot_archive


class SquareArchiveTests(unittest.TestCase):
    def test_training_and_calibration_seed_videos_are_included_but_active_video_is_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'run';live=root/'artifacts/square/live/confirmation';live.mkdir(parents=True)
            (live/'seed-44000.mp4').write_bytes(b'closed training movie')
            (live/'seed-44000.json').write_text(json.dumps(dict(seed=44000,status='completed')))
            (live/'seed-44001.mp4').write_bytes(b'active movie')
            video=root/'calibration/videos/seed-45000.mp4';video.parent.mkdir(parents=True);video.write_bytes(b'closed calibration movie')
            record=root/'calibration/episodes/seed-45000.json';record.parent.mkdir(parents=True)
            record.write_text(json.dumps(dict(seed=45000,status='completed')))
            archive=Path(temporary)/'report.zip';snapshot_archive(root,archive)
            with ZipFile(archive) as zipped:
                self.assertIn('artifacts/square/live/confirmation/seed-44000.mp4',zipped.namelist())
                self.assertIn('calibration/videos/seed-45000.mp4',zipped.namelist())
                self.assertNotIn('artifacts/square/live/confirmation/seed-44001.mp4',zipped.namelist())
                for item in json.loads(zipped.read('archive-inventory.json')):
                    self.assertEqual(hashlib.sha256(zipped.read(item['path'])).hexdigest(),item['sha256'])

    def test_weights_archives_and_stale_inventory_are_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'run';root.mkdir()
            for name in ('weights.pt','old.zip','old.partial','archive-inventory.json'):(root/name).write_bytes(b'not copied')
            (root/'summary.json').write_text('{}')
            archive=Path(temporary)/'report.zip';self.assertEqual(snapshot_archive(root,archive),1)
            with ZipFile(archive) as zipped:self.assertEqual(set(zipped.namelist()),{'summary.json','archive-inventory.json'})

    def test_canonical_notebook_uses_the_square_specific_archive_function(self):
        import ast
        root=Path(__file__).resolve().parents[1]
        nb=json.loads((root/'experiments/6_square/notebooks/18_square_training_pipeline.ipynb').read_text(encoding='utf-8'))
        cells=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
        archives=[code for code in cells if 'count=snapshot_archive(run_root,archive)' in code]
        self.assertEqual(len(archives),2)
        for code in archives:
            self.assertIn("path.with_suffix('.json')",code)
            self.assertIn("path.parent.parent/'episodes'",code)


if __name__=='__main__':unittest.main()
