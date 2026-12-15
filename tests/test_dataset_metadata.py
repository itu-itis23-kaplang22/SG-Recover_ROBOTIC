"""Verify that archive inspection cannot silently fetch an enormous response."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('dataset_archive_inspector', Path(__file__).resolve().parents[1]/'scripts/inspect_dataset_archive.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Response:
    def __init__(self, status, headers, body=b''):
        self.status, self.headers, self.body = status, headers, body
        self.read_called = False
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def read(self, amount):
        self.read_called = True
        return self.body[:amount]


class RemoteMetadataTests(unittest.TestCase):
    def test_tail_read_is_exact_range(self):
        head = Response(200, {'Content-Length': '1000'})
        body = Response(206, {'Content-Range': 'bytes 997-999/1000'}, b'abc')
        with patch.object(module, 'urlopen', side_effect=[head, body]) as opener:
            remote = module.RemoteMetadataFile('https://example.test/archive.zip')
            remote.seek(-3, 2)
            self.assertEqual(remote.read(), b'abc')
            self.assertEqual(remote.downloaded, 3)
            self.assertEqual(opener.call_args.args[0].get_header('Range'), 'bytes=997-999')

    def test_whole_large_archive_read_is_blocked_before_request(self):
        with patch.object(module, 'urlopen', return_value=Response(200, {'Content-Length': '80000000000'})) as opener:
            remote = module.RemoteMetadataFile('https://example.test/archive.zip')
            with self.assertRaises(ValueError):
                remote.read()
            self.assertEqual(opener.call_count, 1)

    def test_server_ignoring_range_is_not_consumed(self):
        response = Response(200, {}, b'full archive must not be read')
        with patch.object(module, 'urlopen', side_effect=[Response(200, {'Content-Length': '1000'}), response]):
            remote = module.RemoteMetadataFile('https://example.test/archive.zip')
            with self.assertRaises(ValueError):
                remote.read(3)
            self.assertFalse(response.read_called)

    def test_cumulative_transfer_cap(self):
        with patch.object(module, 'urlopen', side_effect=[Response(200, {'Content-Length': '1000'}), Response(206, {'Content-Range': 'bytes 0-2/1000'}, b'abc')]) as opener:
            remote = module.RemoteMetadataFile('https://example.test/archive.zip', max_download=4)
            self.assertEqual(remote.read(3), b'abc')
            with self.assertRaises(ValueError):
                remote.read(2)
            self.assertEqual(opener.call_count, 2)
