"""Inspect official dataset ZIP metadata via bounded HTTP ranges only.

Never download the entire multi-gigabyte archive. File contents and SHA-256
are deliberately not claimed as verified by this metadata-only inspection.
"""

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile


class RemoteMetadataFile(io.RawIOBase):
    def __init__(self, url, max_download=8*1024*1024):
        self.url = url
        with urlopen(Request(url, method='HEAD'), timeout=30) as response:
            self.size = int(response.headers['Content-Length'])
        self.position = 0
        self.downloaded = 0
        self.max_download = max_download

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (0 if whence == io.SEEK_SET else self.position if whence == io.SEEK_CUR else self.size) + offset
        if not 0 <= self.position <= self.size:
            raise ValueError('Seek outside archive')
        return self.position

    def read(self, size=-1):
        amount = self.size-self.position if size < 0 else min(size, self.size-self.position)
        if amount == 0:
            return b''
        if amount > 4*1024*1024 or self.downloaded+amount > self.max_download:
            raise ValueError('Metadata-only transfer limit exceeded; full archive download forbidden')
        start, end = self.position, self.position+amount-1
        with urlopen(Request(self.url, headers={'Range': f'bytes={start}-{end}'}), timeout=30) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{self.size}':
                raise ValueError('Server must honor the exact requested byte range')
            result = response.read(amount+1)
        if len(result) != amount:
            raise ValueError('Unexpected HTTP range length')
        self.position += amount
        self.downloaded += amount
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='https://diffusion-policy.cs.columbia.edu/data/training/robomimic_image.zip')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output exists; preserve it and choose another path')
    remote = RemoteMetadataFile(args.url)
    selected = []
    with zipfile.ZipFile(remote) as archive:
        for entry in archive.infolist():
            parts = entry.filename.split('/')
            if any(task in parts for task in ('can', 'square')) and 'ph' in parts and entry.filename.endswith('.hdf5'):
                selected.append(dict(name=entry.filename, file_bytes=entry.file_size,
                                     compressed_bytes=entry.compress_size, zip_crc32=f'{entry.CRC:08x}',
                                     full_sha256_verified=False))
    payload = dict(inspected_at_utc=datetime.now(timezone.utc).isoformat(), source_url=args.url,
                   archive_bytes=remote.size, metadata_bytes_downloaded=remote.downloaded,
                   dataset_contents_downloaded=False, selected_entries=selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
