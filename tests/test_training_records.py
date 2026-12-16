import csv
import json
from pathlib import Path
import tempfile
import unittest

from sg_recover.training_records import learning_rate, render_report, write_json


class TrainingRecordTests(unittest.TestCase):
    def test_schedule_is_determined_by_restored_optimizer_step(self):
        full = [learning_rate(step, 1000, 100, 1e-4) for step in range(1, 1001)]
        resumed = [learning_rate(step, 1000, 100, 1e-4) for step in range(251, 1001)]
        self.assertEqual(full[250:], resumed)
        self.assertAlmostEqual(full[99], 1e-4)
        self.assertAlmostEqual(full[-1], 0.)
        with self.assertRaises(ValueError): learning_rate(0, 1000, 100, 1e-4)

    def test_nonfinite_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError): write_json(Path(directory)/'bad.json', {'loss': float('nan')})

    def test_real_metric_tables_and_exportable_dashboard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rows = [dict(step=i, loss=1/i, gradient_norm=.5, learning_rate=.001,
                step_seconds=.25, samples_per_second=32., peak_gpu_allocated_gib=4.) for i in range(1, 4)]
            validation = [dict(step=3, ema_flow_mse=.2, **{'mse_'+key: .2 for key in
                ('x', 'y', 'z', 'r00', 'r01', 'r02', 'r10', 'r11', 'r12', 'gripper')})]
            render_report(path, {'task':'fixture', 'status':'fixture-only'}, rows, validation)
            with (path/'training.csv').open() as file:
                table = list(csv.DictReader(file))
            self.assertEqual(len(table), 3)
            self.assertAlmostEqual(float(table[-1]['loss']), 1/3)
            self.assertTrue((path/'figures/training-dashboard.png').stat().st_size > 1000)
            self.assertTrue((path/'figures/validation-components.svg').exists())
            self.assertIn('not manipulation success', (path/'report.md').read_text())
            self.assertIn('data:image/png;base64,', (path/'report.html').read_text())
