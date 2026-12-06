"""Bounded streamed acquisition of fixed official Tiny endpoints; no training.

Archives are never stored. Selected members are saved exclusively to a new
owned run directory. A matching filename is not geometry qualification.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import resource
import shutil
import sys
import tarfile
import time
import urllib.request

GIB = 2**30
NETWORK_LIMIT = 450 * GIB
DISK_LIMIT = 15 * GIB
RESERVE = 20 * GIB
TIME_LIMIT = 24 * 3600
MANIFEST_SHA = '8cbb987577970e3a62d18f87cd5b51dee2b70d91a35c4048032b0372f0f930cc'
ROMA_PIN = '77f8d68803526dcddfd9b7a46bc76125bdc25f15'
ARCHIVE_SHA = '785ba5369970299e5c66c47f0e599ebd32c7b37a373c31e07487cbf4ac38e4e2'
SOURCES = [
    {'kind': 'image', 'marker': 'Undistorted_SfM', 'bytes': 251040099494,
     'url': 'https://cvg-data.inf.ethz.ch/megadepth/Undistorted_SfM.tar.gz'},
    {'kind': 'depth', 'marker': 'phoenix', 'bytes': 213461598257,
     'url': 'https://www.cs.cornell.edu/projects/megadepth/dataset/Megadepth_v1/MegaDepth_v1.tar.gz'},
]


def safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or not path.parts or '\\' in name:
        raise ValueError('Unsafe archive/manifest path')
    return path.as_posix()


def canonical_member(name, marker):
    parts = PurePosixPath(safe_relative(name)).parts
    if marker not in parts:
        return None
    return PurePosixPath(*parts[parts.index(marker):]).as_posix()


def validate_manifest(raw):
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError('Fixed sampling manifest digest mismatch')
    manifest = json.loads(raw)
    if (manifest.get('schema') != 'official-tiny-staged-pairs-v1'
            or manifest.get('official_source_commit') != ROMA_PIN
            or manifest.get('archive_sha256') != ARCHIVE_SHA
            or manifest.get('batch_size') != 8 or manifest.get('prepared_updates') != 100
            or len(manifest.get('rows', [])) != 800):
        raise ValueError('Official sampling manifest identity mismatch')
    required = {}
    for kind, field, marker in [('image', 'required_images', 'Undistorted_SfM'),
                                 ('depth', 'required_depths', 'phoenix')]:
        paths = [safe_relative(p) for p in manifest[field]]
        if len(paths) != 1562 or len(set(paths)) != len(paths):
            raise ValueError('Unexpected selected endpoint count')
        if any(not p.startswith(marker + '/') for p in paths):
            raise ValueError('Endpoint root mismatch')
        required[kind] = set(paths)
    endpoints = {kind: set() for kind in required}
    for position, row in enumerate(manifest['rows']):
        if row['position'] != position or len(row['endpoints']) != 2:
            raise ValueError('Invalid row position/endpoints')
        for endpoint in row['endpoints']:
            endpoints['image'].add(safe_relative(endpoint['image_path']))
            endpoints['depth'].add(safe_relative(endpoint['depth_path']))
    if endpoints != required:
        raise ValueError('Required files differ from fixed pair endpoints')
    return manifest, required


class Budget:
    def __init__(self, root, record, save, *, disk_usage=shutil.disk_usage,
                 clock=time.monotonic, started=None):
        self.root, self.record, self.save = root, record, save
        self.disk_usage, self.clock = disk_usage, clock
        self.started = clock() if started is None else started
        self.last_saved = self.started

    def check(self, pending=0):
        elapsed = self.clock() - self.started
        if elapsed >= TIME_LIMIT:
            raise RuntimeError('24-hour acquisition deadline reached')
        if self.record['network_body_bytes'] > NETWORK_LIMIT:
            raise RuntimeError('450-GiB network cap exceeded')
        if self.record['selected_bytes_written'] + pending > DISK_LIMIT:
            raise RuntimeError('15-GiB selected-data cap would be exceeded')
        if self.disk_usage(self.root).free < RESERVE + pending:
            raise RuntimeError('Shared reserve would fall below20GiB')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 7 * GIB:
            raise RuntimeError('Host RSS exceeded7GiB')
        if self.clock() - self.last_saved >= 10:
            self.record['wall_seconds'] = elapsed
            self.save()
            print('TINY_ACQUIRE_PROGRESS=' + json.dumps({
                'source': self.record.get('current_source'),
                'network_GiB': round(self.record['network_body_bytes']/GIB, 3),
                'selected_MiB': round(self.record['selected_bytes_written']/2**20, 3),
                'files': len(self.record['files']), 'wall_seconds': round(elapsed, 1),
                'last_member': self.record.get('last_member')}, ensure_ascii=False), flush=True)
            self.last_saved = self.clock()


class CountedReader:
    def __init__(self, response, budget, source):
        self.response, self.budget, self.source = response, budget, source
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        self.budget.check()
        record = self.budget.record
        remaining = NETWORK_LIMIT - record['network_body_bytes']
        if remaining <= 0:
            raise RuntimeError('450-GiB network cap reached; no extra read')
        amount = min(size if size >= 0 else 2**20, 2**20, remaining)
        data = self.response.read(amount)
        record['network_body_bytes'] += len(data)
        self.source['network_body_bytes'] += len(data)
        self.digest.update(data)
        self.budget.check()
        return data


def select_stream(reader, marker, required, root, budget, source):
    missing = set(required)
    with tarfile.open(fileobj=reader, mode='r|gz', bufsize=2**20) as archive:
        for member in archive:
            budget.check()
            # Archive symlinks, hardlinks and directories are never extracted.
            path = canonical_member(member.name, marker)
            budget.record['last_member'] = member.name
            source['members_seen'] += 1
            if path not in required:
                continue
            if not member.isfile() or path not in missing or member.size <= 0:
                raise ValueError('Selected member is duplicate, empty, or not a regular file')
            budget.check(pending=member.size)
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.partial')
            if target.exists() or temporary.exists():
                raise ValueError('Refusing to overwrite an acquired endpoint')
            digest, written = hashlib.sha256(), 0
            with archive.extractfile(member) as src, temporary.open('xb') as dst:
                while True:
                    budget.check()
                    chunk = src.read(2**20)
                    if not chunk:
                        break
                    budget.check(pending=len(chunk))
                    dst.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    budget.record['selected_bytes_written'] += len(chunk)
            if written != member.size:
                raise ValueError('Selected member truncated; partial file retained')
            # Same-owned-directory atomic rename; no existing file may be replaced.
            if target.exists():
                raise ValueError('Target appeared while acquiring endpoint')
            temporary.rename(target)
            budget.record['files'].append({'path': path, 'archive_member': member.name,
                'source_url': source['url'], 'bytes': written, 'sha256': digest.hexdigest(),
                'kind': source['kind']})
            missing.remove(path)
            if not missing:
                break  # Archive tail is deliberately not downloaded.
    source['missing_paths'] = sorted(missing)
    source['selected_files'] = len(required) - len(missing)
    source['compressed_prefix_sha256'] = reader.digest.hexdigest()
    source['whole_archive_integrity_verified'] = False
    if missing:
        raise RuntimeError('Archive exhausted before fixed endpoints were found')


def validate_content(root, manifest, record, budget):
    from PIL import Image
    import h5py
    import numpy as np
    dimensions = {}
    for item in record['files']:
        budget.check()
        path = root / item['path']
        with path.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != item['sha256']:
                raise ValueError('Acquired endpoint hash changed')
        if item['kind'] == 'image':
            with Image.open(path) as image:
                dimensions[item['path']] = list(image.size)
                image.verify()
            with Image.open(path) as image:
                image.load()  # Decode entire image, not only its header.
                item['image_mode'] = image.mode
        else:
            with h5py.File(path, 'r') as handle:
                depth = handle['depth']
                if depth.ndim != 2 or depth.size == 0 or depth.size > 32_000_000:
                    raise ValueError('Invalid or excessive native depth shape')
                data = np.asarray(depth)
                if not np.issubdtype(data.dtype, np.number) or not np.isfinite(data).all():
                    raise ValueError('Invalid depth numeric content')
                if not bool((data > 0).any()):
                    raise ValueError('Depth has no positive values')
                item['depth_hw'] = list(data.shape)
                item['positive_depth_fraction'] = float((data > 0).mean())
        item['content_read_check'] = 'passed'
    record['image_dimensions_wh'] = dimensions
    record['content_read_checks_passed'] = len(record['files'])
    record['geometry_qualified'] = False
    record['data_ready'] = False
    # Different image/depth dimensions are not automatically a failure: native
    # loader resizes each. Cross-view reprojection must qualify coordinates later.
    record['next_action'] = 'Audit native RGB/depth/camera reprojection and wire fixed staged manifest into trainer; no training authorized here.'


def run(commit, run_id, pack_path, pack_sha):
    # Ray workers do not inherit the driver's scripts/ import path.
    sys.path.insert(0, str(Path(pack_path).parent/'scripts'))
    from ray_cv_real_smoke import G2L, SHARED, RESULTS, sync_source
    started = time.monotonic()
    out = RESULTS / run_id
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    record = {'run_id': run_id, 'source_commit': commit, 'status': 'running',
        'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'budget': {'network_body_bytes': NETWORK_LIMIT, 'selected_disk_bytes': DISK_LIMIT,
                   'shared_reserve_bytes': RESERVE, 'wall_seconds': TIME_LIMIT},
        'network_body_bytes': 0, 'selected_bytes_written': 0, 'files': [], 'sources': [],
        'manifest_sha256': MANIFEST_SHA, 'updates': 0, 'pair_exposures': 0,
        'model_checkpoints': 0, 'AUC_measured': False, 'geometry_qualified': False,
        'data_ready': False, 'result_path': str(out / 'result.json')}

    def save():
        tmp = out / '.result.json.tmp'
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        tmp.replace(out / 'result.json')

    budget = Budget(SHARED, record, save, started=started)
    save()
    try:
        budget.check()
        record['source_sync'] = sync_source(G2L/'g2l-xfeat-research', commit, pack_path, pack_sha)
        manifest_path = RESULTS/'g2l-ray-official-tiny-sampler-20261007-v1/sample_manifest.json'
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError('Pinned previous sampler manifest unavailable')
        raw = manifest_path.read_bytes()
        manifest, required = validate_manifest(raw)
        (out/'sample_manifest.json').write_bytes(raw)
        root = out/'native_data'
        root.mkdir()
        record.update(native_data_root=str(root), prepared_pairs=800,
                      required_images=len(required['image']), required_depths=len(required['depth']))
        save()
        for spec in SOURCES:
            budget.check()
            source = dict(spec, network_body_bytes=0, members_seen=0, status='running')
            record['sources'].append(source)
            record['current_source'] = spec['kind']
            save()
            print('TINY_ACQUIRE_SOURCE=' + spec['kind'], flush=True)
            request = urllib.request.Request(spec['url'], headers={'User-Agent': 'G2L-official-Tiny-staging/1',
                                                                   'Accept-Encoding': 'identity'})
            with urllib.request.urlopen(request, timeout=30) as response:
                if response.status != 200 or int(response.headers.get('Content-Length', -1)) != spec['bytes']:
                    raise ValueError('Source response size/status changed; review before acquisition')
                source['etag'] = response.headers.get('ETag')
                source['last_modified'] = response.headers.get('Last-Modified')
                reader = CountedReader(response, budget, source)
                select_stream(reader, spec['marker'], required[spec['kind']], root, budget, source)
            source['status'] = 'selected_endpoints_acquired'
            save()
        record['status'] = 'validating_content'
        save()
        validate_content(root, manifest, record, budget)
        record['status'] = 'completed_endpoint_acquisition_content_read_checks'
    except BaseException as exc:
        record.update(status='failed_or_interrupted_acquisition', error_type=type(exc).__name__,
                      error=str(exc)[:800], partial_files_retained=True)
    record.update(wall_seconds=time.monotonic()-started,
                  ended_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  shared_free_bytes=shutil.disk_usage(SHARED).free,
                  peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    save()
    print('TINY_ACQUIRE_RESULT=' + json.dumps({k:v for k,v in record.items()
          if k not in ('files', 'image_dimensions_wh')}, ensure_ascii=False), flush=True)
    return {k:v for k,v in record.items() if k not in ('files', 'image_dimensions_wh')}


def main():
    parser = argparse.ArgumentParser()
    for name in ('commit', 'run-id', 'pack-sha256'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    import ray
    ray.init(address='auto')
    task = ray.remote(num_cpus=2, num_gpus=0, runtime_env={
        'pip': {'packages': ['numpy==1.26.4', 'Pillow==11.3.0', 'h5py==3.14.0'], 'pip_check': True},
        'config': {'setup_timeout_seconds': 900}})(run)
    result = ray.get(task.remote(args.commit, args.run_id, str(Path('source.pack').resolve()), args.pack_sha256),
                     timeout=TIME_LIMIT+900)
    print('TINY_ACQUIRE_DRIVER_RESULT=' + json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['status'] == 'completed_endpoint_acquisition_content_read_checks' else 2


if __name__ == '__main__':
    raise SystemExit(main())
