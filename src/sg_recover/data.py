"""Selectively prepare the two official PH datasets without downloading the ZIP.

Integrity checks compare ZIP CRC/length and compute a reusable SHA-256. The
computed digest is not an independent upstream authenticity reference.
"""

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen
import zipfile
import zlib


ARCHIVE_URL = 'https://diffusion-policy.cs.columbia.edu/data/training/robomimic_image.zip'
MEMBERS = {task: f'robomimic/datasets/{task}/ph/image_abs.hdf5' for task in ('can', 'square')}
MIB = 1024**2
GIB = 1024**3


class HTTPRangeFile(io.RawIOBase):
    """Seekable, bounded HTTP source that refuses a full-response fallback."""

    def __init__(self, url, max_transfer=2*GIB, max_read=8*MIB, retries=3):
        self.url, self.max_transfer, self.max_read, self.retries = url, max_transfer, max_read, retries
        if min(max_transfer, max_read, retries) < 1:
            raise ValueError('Positive transfer/read limits and retry count required')
        with urlopen(Request(url, method='HEAD'), timeout=60) as response:
            self.size = int(response.headers['Content-Length'])
            self.etag = response.headers.get('ETag')
            self.last_modified = response.headers.get('Last-Modified')
        self.position = self.downloaded = self.budget_charged = self.requests = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END):
            raise ValueError('Invalid seek mode')
        base = 0 if whence == io.SEEK_SET else self.position if whence == io.SEEK_CUR else self.size
        target = base+offset
        if not 0 <= target <= self.size:
            raise ValueError('Seek outside archive')
        self.position = target
        return target

    def read(self, size=-1):
        amount = self.size-self.position if size < 0 else min(size, self.size-self.position)
        if amount == 0:
            return b''
        if amount > self.max_read:
            raise ValueError('Read exceeds bounded chunk size; full archive reads are forbidden')
        start, end = self.position, self.position+amount-1
        for attempt in range(self.retries):
            if self.budget_charged+amount > self.max_transfer:
                raise ValueError('HTTP transfer budget exceeded')
            # Charge retries conservatively, including requests that fail midway.
            self.budget_charged += amount
            self.requests += 1
            headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
            if self.etag or self.last_modified:
                headers['If-Range'] = self.etag or self.last_modified
            try:
                with urlopen(Request(self.url, headers=headers), timeout=60) as response:
                    expected = f'bytes {start}-{end}/{self.size}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError('Server ignored/changed the exact Range request; body not consumed')
                    block = response.read(amount+1)
                if len(block) != amount:
                    raise OSError('Incomplete HTTP range')
                self.position += amount
                self.downloaded += amount
                return block
            except ValueError:
                raise
            except (OSError, EOFError):
                if attempt+1 == self.retries:
                    raise
                time.sleep(attempt+1)


def _digest_file(path):
    digest, crc, count = hashlib.sha256(), 0, 0
    with Path(path).open('rb') as stream:
        while block := stream.read(4*MIB):
            digest.update(block)
            crc = zlib.crc32(block, crc)
            count += len(block)
    return count, crc & 0xffffffff, digest.hexdigest()


def extract_member(archive, info, destination, previous_sha256=None):
    """Stream/decompress a selected member; resume at verified-file boundaries."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        count, crc, digest = _digest_file(destination)
        if count != info.file_size or crc != info.CRC or (previous_sha256 and digest != previous_sha256):
            raise ValueError(f'Existing file failed integrity checks; not overwritten: {destination.name}')
        reused = True
    else:
        partial = destination.with_name(destination.name+'.partial')
        digest_object, crc, count = hashlib.sha256(), 0, 0
        next_progress = 128*MIB
        # An interrupted, unverified member restarts; completed task files are reused.
        with archive.open(info, 'r') as source, partial.open('wb') as target:
            while block := source.read(4*MIB):
                target.write(block)
                digest_object.update(block)
                crc = zlib.crc32(block, crc)
                count += len(block)
                if count >= next_progress:
                    print(f'{destination.parent.parent.name}: {count/MIB:.0f}/{info.file_size/MIB:.0f} MiB written', flush=True)
                    next_progress += 128*MIB
        crc &= 0xffffffff
        if count != info.file_size or crc != info.CRC:
            raise ValueError('Extracted member failed ZIP length/CRC validation')
        digest = digest_object.hexdigest()
        if destination.exists():
            raise FileExistsError('Another process created the destination; not overwritten')
        partial.rename(destination)
        reused = False
    return dict(file_bytes=count, sha256=digest, zip_crc32=f'{crc:08x}',
                zip_crc_verified=True, upstream_sha256_reference_available=False,
                reused_existing_verified_file=reused)


def audit_hdf5(path, task, expected_demos=200, fit_count=160, seed=1103,
               official_absolute_member=False):
    """Audit every trajectory's schema/actions/reward evidence; do not modify HDF5."""
    import h5py
    import numpy as np
    if task not in MEMBERS or not 0 < fit_count < expected_demos:
        raise ValueError('Invalid task or trajectory split')
    issues, successes, warnings = [], 0, []
    camera_shapes = {}
    with h5py.File(path, 'r') as file:
        if 'data' not in file:
            return dict(passed=False, issues=['Missing data group']), None
        data = file['data']
        names = sorted(data.keys(), key=lambda name: int(name.rsplit('_', 1)[-1]))
        if len(names) != expected_demos:
            issues.append(f'Expected {expected_demos} demonstrations, found {len(names)}')
        raw_metadata = data.attrs.get('env_args')
        environment = None
        if raw_metadata is not None:
            try:
                environment = json.loads(raw_metadata.decode() if isinstance(raw_metadata, bytes) else raw_metadata)
            except (ValueError, TypeError):
                issues.append('Invalid environment metadata JSON')
        else:
            issues.append('Environment metadata is missing')
        expected_environment = {'can': 'PickPlaceCan', 'square': 'NutAssemblySquare'}[task]
        if (environment or {}).get('env_name') != expected_environment:
            issues.append(f'Environment name does not match task {task}')
        controller = (environment or {}).get('env_kwargs', {}).get('controller_configs', {})
        if not isinstance(controller, dict) or controller.get('control_delta') is not False:
            if official_absolute_member and isinstance(controller, dict) and controller.get('control_delta') is True:
                warnings.append('Original delta-controller metadata is retained in the official image_abs member; action semantics use selected-member provenance and upstream conversion code, not this flag')
            else:
                issues.append('Absolute-action metadata or official selected-member provenance is required')
        for name in names:
            demo = data[name]
            if 'actions' not in demo or 'obs' not in demo:
                issues.append(f'{name}: missing actions/observations')
                continue
            actions = demo['actions'][:]
            steps = len(actions)
            if actions.ndim != 2 or actions.shape[1] != 7 or not steps or not np.isfinite(actions).all():
                issues.append(f'{name}: expected finite T x 7 absolute xyz/axis-angle/gripper actions')
            obs = demo['obs']
            shapes = {'agentview_image': (84, 84, 3), 'robot0_eye_in_hand_image': (84, 84, 3),
                      'robot0_eef_pos': (3,), 'robot0_eef_quat': (4,), 'robot0_gripper_qpos': (2,)}
            for key, shape in shapes.items():
                if key not in obs or obs[key].shape != (steps, *shape):
                    issues.append(f'{name}: unexpected/missing observation shape for {key}')
                elif key.endswith('_image'):
                    camera_shapes[key] = list(obs[key].shape[1:])
            if 'rewards' in demo and np.isfinite(demo['rewards'][:]).all() and np.any(demo['rewards'][:] >= 1):
                successes += 1
            else:
                issues.append(f'{name}: positive task-success reward evidence is missing')
    passed = not issues
    split = None
    if passed:
        shuffled = np.random.default_rng(seed).permutation(names).tolist()
        split = dict(task=task, seed=seed, fit=shuffled[:fit_count], validation=shuffled[fit_count:],
                     split_unit='whole_trajectory', original_hdf5_masks_modified=False)
    return dict(passed=passed, demonstrations=len(names), successful_reward_evidence=successes,
                camera_shapes=camera_shapes, environment=environment, issues=issues, warnings=warnings,
                official_absolute_member=official_absolute_member,
                legacy_modern_scene_equivalence_verified=False), split


def prepare_dataset(output, tasks=('can', 'square'), source_url=ARCHIVE_URL,
                    reserve_bytes=2*GIB, implementation_sha256=None):
    """Prepare raw files, integrity records and fit/validation IDs on sufficient disk."""
    tasks = tuple(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or any(task not in MEMBERS for task in tasks):
        raise ValueError('Select distinct tasks from can and square')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output/'manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if previous and previous.get('source_url') != source_url:
        raise ValueError('Existing output belongs to another source; choose another directory')
    remote = HTTPRangeFile(source_url)
    manifest = dict(kind='selective_official_demonstration_preparation',
                    started_at_utc=datetime.now(timezone.utc).isoformat(),
                    source_url=source_url, archive_bytes=remote.size, archive_etag=remote.etag,
                    archive_last_modified=remote.last_modified,
                    implementation_sha256=implementation_sha256, status='preparing',
                    training_started=False, tasks={})
    def save():
        manifest['http_payload_bytes_received'] = remote.downloaded
        manifest['transfer_budget_charged'] = remote.budget_charged
        manifest['http_requests'] = remote.requests
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    try:
        with zipfile.ZipFile(remote) as archive:
            selected = {task: archive.getinfo(MEMBERS[task]) for task in tasks}
            total = sum(info.file_size for info in selected.values())
            compressed = sum(info.compress_size for info in selected.values())
            if total > 8*GIB or compressed > remote.max_transfer-16*MIB:
                raise ValueError('Unexpectedly large selected members; transfer refused')
            remaining = sum(info.file_size for task, info in selected.items() if not (output/task/'ph/image_abs.hdf5').exists())
            if shutil.disk_usage(output).free < remaining+reserve_bytes:
                raise OSError('Insufficient free space for selected files and the safety reserve')
            manifest['selected_uncompressed_bytes'] = total
            manifest['selected_compressed_bytes'] = compressed
            save()
            for task, info in selected.items():
                path = output/task/'ph/image_abs.hdf5'
                prior = previous.get('tasks', {}).get(task, {}).get('sha256')
                print(f'Preparing {task}: {info.file_size/1e9:.2f} GB uncompressed', flush=True)
                result = extract_member(archive, info, path, prior)
                result['relative_path'] = path.relative_to(output).as_posix()
                manifest['tasks'][task] = result
                save()
                audit, split = audit_hdf5(path, task, official_absolute_member=(
                    source_url == ARCHIVE_URL and info.filename == MEMBERS[task]
                    and result['zip_crc_verified']))
                result['schema_audit'] = audit
                if split is not None:
                    split_path = output/'splits'/f'{task}.json'
                    split_path.parent.mkdir(exist_ok=True)
                    if split_path.exists() and json.loads(split_path.read_text()) != split:
                        raise ValueError('Existing split differs; it was not overwritten')
                    split_path.write_text(json.dumps(split, indent=2)+'\n', encoding='utf-8')
                    result['split_path'] = split_path.relative_to(output).as_posix()
                save()
                print(f'{task}: file integrity verified; schema audit passed={audit["passed"]}', flush=True)
        manifest['status'] = 'prepared' if all(item['schema_audit']['passed'] for item in manifest['tasks'].values()) else 'needs_review'
    except Exception as error:
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(error).__name__}: {error}'
        save()
        raise
    save()
    return manifest
