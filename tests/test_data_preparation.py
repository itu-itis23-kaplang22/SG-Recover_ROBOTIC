"""Small offline fixtures validate streaming, integrity and trajectory splits."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch, Mock
import zipfile
import sg_recover.data as data

try:
    import h5py
    import numpy as np
except ImportError:
    h5py = None


class Response:
    def __init__(self, status, headers, payload=b''):
        self.status, self.headers, self.payload = status, headers, payload
        self.consumed = False
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, size):
        self.consumed = True
        return self.payload[:size]


def fixture_zip():
    memory = io.BytesIO()
    payload = b'fixture demonstration bytes'*1000
    with zipfile.ZipFile(memory, 'w') as archive:
        archive.writestr('unused.bin', b'Z'*(512*1024), compress_type=zipfile.ZIP_STORED)
        for member in data.MEMBERS.values():
            archive.writestr(member, payload, compress_type=zipfile.ZIP_DEFLATED)
    return memory.getvalue(), payload


def serve(blob):
    def open_request(request, timeout=60):
        if request.get_method() == 'HEAD':
            return Response(200, {'Content-Length': str(len(blob)), 'ETag': 'fixture'})
        header = request.get_header('Range')
        start, end = map(int, header.removeprefix('bytes=').split('-'))
        return Response(206, {'Content-Range': f'bytes {start}-{end}/{len(blob)}'}, blob[start:end+1])
    return open_request


class ExtractionTests(unittest.TestCase):
    def test_stream_selected_member_without_other_large_member(self):
        blob, payload = fixture_zip()
        with tempfile.TemporaryDirectory() as folder, patch.object(data, 'urlopen', side_effect=serve(blob)):
            remote = data.HTTPRangeFile('https://example.test/data.zip')
            with zipfile.ZipFile(remote) as archive:
                result = data.extract_member(archive, archive.getinfo(data.MEMBERS['can']), Path(folder)/'can/ph/image_abs.hdf5')
            self.assertEqual((Path(folder)/'can/ph/image_abs.hdf5').read_bytes(), payload)
            self.assertEqual(result['sha256'], hashlib.sha256(payload).hexdigest())
            self.assertTrue(result['zip_crc_verified'])
            self.assertLess(remote.downloaded, len(blob)//2)
            self.assertFalse((Path(folder)/'square').exists())

    def test_ignored_range_body_is_not_consumed(self):
        full = Response(200, {}, b'not consumed')
        with patch.object(data, 'urlopen', side_effect=[Response(200, {'Content-Length': '100000000000'}), full]):
            remote = data.HTTPRangeFile('https://example.test/data.zip')
            with self.assertRaises(ValueError): remote.read(10)
            self.assertFalse(full.consumed)

    def test_bad_crc_does_not_publish_destination(self):
        blob, payload = fixture_zip()
        with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(io.BytesIO(blob)) as archive:
            info = archive.getinfo(data.MEMBERS['can'])
            info.CRC ^= 1
            target = Path(folder)/'image_abs.hdf5'
            with self.assertRaises((ValueError, zipfile.BadZipFile)):
                data.extract_member(archive, info, target)
            self.assertFalse(target.exists())

    def test_existing_invalid_file_is_preserved(self):
        blob, payload = fixture_zip()
        with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(io.BytesIO(blob)) as archive:
            target = Path(folder)/'image_abs.hdf5'
            target.write_bytes(b'existing user data')
            with self.assertRaises(ValueError):
                data.extract_member(archive, archive.getinfo(data.MEMBERS['can']), target)
            self.assertEqual(target.read_bytes(), b'existing user data')

    def test_valid_file_is_rechecked_and_reused(self):
        blob, payload = fixture_zip()
        with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(io.BytesIO(blob)) as archive:
            target = Path(folder)/'image_abs.hdf5'
            target.write_bytes(payload)
            info = archive.getinfo(data.MEMBERS['can'])
            result = data.extract_member(Mock(), info, target, hashlib.sha256(payload).hexdigest())
            self.assertTrue(result['reused_existing_verified_file'])
            with self.assertRaises(ValueError):
                data.extract_member(Mock(), info, target, 'wrong previous hash')

    def test_disk_guard_precedes_member_extraction(self):
        blob, payload = fixture_zip()
        with tempfile.TemporaryDirectory() as folder, patch.object(data, 'urlopen', side_effect=serve(blob)), \
                patch.object(data.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=0)), \
                patch.object(data, 'extract_member') as extract:
            with self.assertRaises(OSError): data.prepare_dataset(folder)
            extract.assert_not_called()
            self.assertEqual(json.loads((Path(folder)/'manifest.json').read_text())['status'], 'failed')


@unittest.skipIf(h5py is None, 'Install the data extra to run HDF5 checks')
class SchemaTests(unittest.TestCase):
    def make_file(self, path, success=True, task='can'):
        with h5py.File(path, 'w') as file:
            group = file.create_group('data')
            group.attrs['env_args'] = json.dumps({'env_name':{'can':'PickPlaceCan','square':'NutAssemblySquare'}[task], 'env_kwargs':{'controller_configs':{'control_delta':False}}})
            for i in range(4):
                demo = group.create_group(f'demo_{i}')
                demo.create_dataset('actions', data=np.zeros((2, 7)))
                demo.create_dataset('rewards', data=[0, int(success)])
                obs = demo.create_group('obs')
                for key, shape in {'agentview_image':(84,84,3),'robot0_eye_in_hand_image':(84,84,3),
                                   'robot0_eef_pos':(3,),'robot0_eef_quat':(4,),'robot0_gripper_qpos':(2,)}.items():
                    obs.create_dataset(key, shape=(2,*shape), dtype='uint8')

    def test_schema_and_disjoint_whole_trajectory_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'data.hdf5'
            self.make_file(path)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            audit, split = data.audit_hdf5(path, 'can', expected_demos=4, fit_count=3)
            self.assertTrue(audit['passed'])
            self.assertEqual(audit['successful_reward_evidence'], 4)
            self.assertEqual(len(split['fit']), 3)
            self.assertFalse(set(split['fit']) & set(split['validation']))
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_missing_success_evidence_blocks_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'data.hdf5'
            self.make_file(path, success=False)
            audit, split = data.audit_hdf5(path, 'can', expected_demos=4, fit_count=3)
            self.assertFalse(audit['passed'])
            self.assertIsNone(split)

    def test_task_metadata_mismatch_blocks_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'data.hdf5'
            self.make_file(path, task='can')
            audit, split = data.audit_hdf5(path, 'square', expected_demos=4, fit_count=3)
            self.assertFalse(audit['passed'])
            self.assertIsNone(split)

    def test_prepare_and_restart_with_verified_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            memory = io.BytesIO()
            with zipfile.ZipFile(memory, 'w', zipfile.ZIP_DEFLATED) as archive:
                for task in ('can', 'square'):
                    raw = root/f'{task}.hdf5'
                    self.make_file(raw, task=task)
                    archive.writestr(data.MEMBERS[task], raw.read_bytes())
            blob = memory.getvalue()
            real_audit = data.audit_hdf5
            with patch.object(data, 'urlopen', side_effect=serve(blob)), \
                    patch.object(data.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=10*data.GIB)), \
                    patch.object(data, 'audit_hdf5', side_effect=lambda p,t,**kw: real_audit(p,t,expected_demos=4,fit_count=3,**kw)):
                first = data.prepare_dataset(root/'prepared')
                second = data.prepare_dataset(root/'prepared')
            self.assertEqual(first['status'], 'prepared')
            self.assertEqual(second['status'], 'prepared')
            self.assertLess(second['http_payload_bytes_received'], first['http_payload_bytes_received'])
            self.assertTrue(all(item['reused_existing_verified_file'] for item in second['tasks'].values()))
            self.assertEqual(json.loads((root/'prepared/splits/can.json').read_text())['seed'], 1103)

    def test_retained_delta_metadata_requires_explicit_member_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'data.hdf5'
            self.make_file(path)
            with h5py.File(path, 'r+') as file:
                metadata = json.loads(file['data'].attrs['env_args'])
                metadata['env_kwargs']['controller_configs']['control_delta'] = True
                file['data'].attrs['env_args'] = json.dumps(metadata)
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            audit, split = data.audit_hdf5(path, 'can', expected_demos=4, fit_count=3)
            self.assertFalse(audit['passed']); self.assertIsNone(split)
            audit, split = data.audit_hdf5(path, 'can', expected_demos=4, fit_count=3, official_absolute_member=True)
            self.assertTrue(audit['passed']); self.assertTrue(audit['warnings'])
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())
