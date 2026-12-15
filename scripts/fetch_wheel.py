"""Fetch an official archive with parallel HTTP ranges and verify SHA-256.

Useful on slow per-connection package mirrors. No archive is trusted without its
PyPI hash. Interrupted pieces stay in the local cache for a later retry.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def fetch(url, size, digest, output, workers=12):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and hashlib.sha256(output.read_bytes()).hexdigest() == digest:
        return
    pieces = output.parent/(output.name+'.parts')
    pieces.mkdir(exist_ok=True)
    chunk_size = 2*1024*1024
    chunks = [(i, start, min(size-1, start+chunk_size-1)) for i, start in enumerate(range(0, size, chunk_size))]

    def download(spec):
        index, start, end = spec
        path = pieces/f'{index:05d}.part'
        if path.exists() and path.stat().st_size == end-start+1:
            return index
        for attempt in range(3):
            try:
                req = Request(url, headers={'Range': f'bytes={start}-{end}', 'User-Agent': 'SG-Recover-reproducibility/0.1'})
                with urlopen(req, timeout=30) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise ValueError('Server did not honor exact byte range')
                    with path.open('wb') as stream:
                        while block := response.read(65536):
                            stream.write(block)
                if path.stat().st_size != end-start+1:
                    raise ValueError('Truncated HTTP range')
                return index
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(attempt+1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download, chunk) for chunk in chunks]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f'{output.name}: {count}/{len(chunks)} verified-size parts', flush=True)
    digest_calculator = hashlib.sha256()
    assembled = output.with_suffix(output.suffix+'.assembling')
    with assembled.open('wb') as stream:
        for index, _, _ in chunks:
            with (pieces/f'{index:05d}.part').open('rb') as part:
                while block := part.read(1024*1024):
                    digest_calculator.update(block)
                    stream.write(block)
    if assembled.stat().st_size != size or digest_calculator.hexdigest() != digest:
        raise ValueError('Archive integrity check failed; original parts preserved')
    assembled.replace(output)
    print(f'SHA-256 verified: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', required=True, help='Saved PyPI wheel URL/size/digests JSON')
    parser.add_argument('--directory', required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error('Use 1 to 16 connections')
    meta = json.loads(Path(args.metadata).read_text(encoding='utf-8-sig'))
    for item in meta if isinstance(meta, list) else [meta]:
        fetch(item['url'], item['size'], item['digests']['sha256'], Path(args.directory)/item['filename'], args.workers)
