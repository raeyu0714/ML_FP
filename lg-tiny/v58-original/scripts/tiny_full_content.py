"""Bounded full-universe body checks. No budget grants, jobs, deletion or training."""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tarfile
import time

from ray_cv_acquire_tiny import canonical_member
from audit_tiny_depth_complete_archive import TrackingReader

MAX_BODY = 64 * 2**20
MAX_PIXELS = 32_000_000
BASELINE_CHARGED = 473117115485
COMBINED_CAP = 700 * 2**30
RESERVE = 10 * 2**30
ARTIFACT_CAP = 2 * 2**30


def body_evidence(kind, body):
    """Fully decode one body in memory; do not claim geometry or retention."""
    if not isinstance(body, bytes) or not 0 < len(body) <= MAX_BODY:
        raise ValueError('Body exceeds explicit bounded member size')
    if kind == 'image':
        from PIL import Image
        with Image.open(io.BytesIO(body)) as im:
            if im.width * im.height > MAX_PIXELS or im.width <= 0 or im.height <= 0:
                raise ValueError('Invalid or excessive RGB dimensions')
            im.verify()
        with Image.open(io.BytesIO(body)) as im:
            im.load()
            row = {'width': im.width, 'height': im.height, 'mode': im.mode}
    elif kind == 'depth':
        import h5py
        import numpy as np
        with h5py.File(io.BytesIO(body), 'r') as handle:
            if 'depth' not in handle:
                raise ValueError('Missing H5 depth dataset')
            if not isinstance(handle.get('depth', getlink=True), h5py.HardLink):
                raise ValueError('Foreign H5 link is forbidden')
            dataset = handle['depth']
            if (dataset.ndim != 2 or not 0 < dataset.size <= MAX_PIXELS
                    or not np.issubdtype(dataset.dtype, np.number)
                    or np.issubdtype(dataset.dtype, np.complexfloating)
                    or dataset.dtype.itemsize > 8 or dataset.is_virtual or dataset.external):
                raise ValueError('Invalid or excessive H5 numeric schema')
            data = dataset[:]
            if not np.isfinite(data).all() or np.any(data < 0) or not np.any(data > 0):
                raise ValueError('Invalid H5 numeric values')
            row = {'height': int(data.shape[0]), 'width': int(data.shape[1]),
                   'dtype': str(data.dtype), 'positive_pixels': int(np.count_nonzero(data > 0))}
    else:
        raise ValueError('Unknown source kind')
    return dict(row, bytes=len(body), sha256=hashlib.sha256(body).hexdigest(),
                content_read_check='passed', geometry_qualified=False)


def initialize_catalog(database):
    database.execute('CREATE TABLE content(path TEXT PRIMARY KEY,kind TEXT NOT NULL,'
                     'member TEXT NOT NULL,offset INTEGER NOT NULL,bytes INTEGER NOT NULL,'
                     'sha256 TEXT NOT NULL,detail TEXT NOT NULL)')
    database.execute('CREATE TABLE endpoints(image TEXT PRIMARY KEY,depth TEXT UNIQUE NOT NULL,'
                     'scene TEXT NOT NULL,image_index INTEGER NOT NULL,camera TEXT NOT NULL,'
                     'metadata_sha256 TEXT NOT NULL)')


def camera_rows(data, scene, metadata_sha, database, check):
    """Bind all uncapped official eligible endpoints, without changing pairs."""
    import numpy as np
    from ray_cv_official_tiny import relative_path
    from audit_tiny_depth_complete_archive import official_scene_paths
    official_scene_paths(data)  # Same pair/overlap/schema validation as inventory.
    pairs, overlaps = np.asarray(data['pairs']), np.asarray(data['overlaps'])
    indices = np.unique(pairs[(overlaps > .01) & (overlaps < 1)])
    for i in indices:
        check(); i = int(i)
        image, depth = relative_path(data['image_paths'][i]), relative_path(data['depth_paths'][i])
        if not image.startswith('Undistorted_SfM/') or not depth.startswith('phoenix/'):
            raise ValueError('Official endpoint root changed')
        K = np.asarray(data['intrinsics'][i], dtype=np.float64).reshape(3, 3)
        pose = np.asarray(data['poses'][i], dtype=np.float64).reshape(4, 4)
        if (not np.isfinite(K).all() or not np.isfinite(pose).all()
                or np.linalg.det(K) == 0 or np.linalg.det(pose) == 0
                or K[0, 0] <= 0 or K[1, 1] <= 0
                or not np.allclose(pose[-1], [0, 0, 0, 1], atol=1e-5)):
            raise ValueError('Invalid official camera numeric schema')
        camera = json.dumps({'intrinsics': K.tolist(), 'pose': pose.tolist()},
                            sort_keys=True, allow_nan=False)
        database.execute('INSERT INTO endpoints VALUES(?,?,?,?,?,?)',
                         (image, depth, scene, i, camera, metadata_sha))
    database.commit()
    return len(indices)


def read_catalog_body(database, path, decoder, check):
    """Bounded reusable supply primitive; source setup/traffic stays caller-owned."""
    row = database.execute('SELECT kind,offset,bytes,sha256 FROM content WHERE path=?',
                           (path,)).fetchone()
    if row is None or not 0 < row[2] <= MAX_BODY:
        raise ValueError('Unqualified body cannot be supplied')
    kind, offset, size, sha = row
    check(); decoder.seek(offset)
    remaining, pieces = size, []
    while remaining:
        check(); block = decoder.read(min(2**20, remaining))
        if not block:
            raise ValueError('Supply reader yielded truncated body')
        remaining -= len(block); pieces.append(block)
    body = b''.join(pieces)
    detail = body_evidence(kind, body)
    if detail['sha256'] != sha:
        raise ValueError('Supply body differs from qualified catalog')
    return body, detail


def scan_content(decoded, kind, expected, database, check, *, marker,
                 on_progress=lambda row: None, cap=MAX_BODY):
    """Drain true gzip EOF at caller; this method verifies exact tar/body set.

    expected maps each canonical path to its pinned member name/offset/bytes.
    All source members are scanned, including nonrequired ones. Bad paths or
    duplicate required members fail, never skip/substitute an official endpoint.
    Results commit periodically so interrupted work remains an explicit partial.
    """
    found = set()
    row = {'kind': kind, 'members_seen': 0, 'files_checked': 0,
           'payload_bytes_checked': 0, 'last_member': None, 'complete': False}
    started = time.monotonic()
    reader = TrackingReader(decoded, check)
    try:
        with tarfile.open(fileobj=reader, mode='r|', bufsize=2**20) as archive:
            for member in archive:
                check()
                if len(member.name.encode()) > 4096 or member.size < 0:
                    raise ValueError('Unbounded tar name or invalid member size')
                name = canonical_member(member.name, marker)
                row.update(members_seen=row['members_seen'] + 1, last_member=member.name)
                if name in expected:
                    spec = expected[name]
                    if (name in found or not member.isfile() or not 0 < member.size <= cap
                            or member.name != spec['member'] or member.offset_data != spec['offset']
                            or member.size != spec['bytes']):
                        raise ValueError('Required source member identity/extent/uniqueness differs')
                    handle = archive.extractfile(member)
                    with handle:
                        pieces = []
                        remaining = member.size
                        while remaining:
                            check()
                            block = handle.read(min(2**20, remaining))
                            if not block:
                                raise ValueError('Required member body truncated')
                            pieces.append(block)
                            remaining -= len(block)
                    body = b''.join(pieces)
                    detail = body_evidence(kind, body)
                    del body, pieces
                    database.execute('INSERT INTO content VALUES(?,?,?,?,?,?,?)',
                                     (name, kind, member.name, member.offset_data, member.size,
                                      detail['sha256'], json.dumps(detail, sort_keys=True)))
                    found.add(name)
                    row['files_checked'] += 1
                    row['payload_bytes_checked'] += member.size
                # Skip nonselected bodies using bounded reads rather than one
                # huge tarfile seek allocation. Do not buffer a whole archive.
                end = member.offset_data + ((member.size + 511) // 512) * 512
                while archive.fileobj.tell() < end:
                    check()
                    block = archive.fileobj.read(min(2**20, end - archive.fileobj.tell()))
                    if not block:
                        raise ValueError('Tar body/padding truncated')
                if row['members_seen'] % 128 == 0:
                    database.commit()
                on_progress(row)
        # Tarfile stops at zero headers, not the compressed trailer. A decoder
        # read to EOF is mandatory for full CRC; require valid final tar padding.
        while True:
            check()
            block = reader.read(4 * 2**20)
            if not block:
                break
        if reader.tail != b'\0' * 1024:
            raise ValueError('Complete tar padding not observed')
        if found != set(expected):
            raise ValueError('Missing required bodies; no alternate endpoints')
        row['complete'] = True
        row['full_stream_crc_and_tar_padding_verified'] = True
        row['decoded_bytes_read'] = reader.bytes_read
    finally:
        database.commit()
        row['seconds'] = time.monotonic() - started
        on_progress(row)
    return row


class ContentBudget:
    """Persist leases before receives; retain the original charged baseline."""
    def __init__(self, record, save, deadline, *, clock=time.time,
                 free=lambda: RESERVE, artifact_bytes=lambda: 0, rss=lambda: 0):
        if (type(deadline) not in (int, float) or not clock() < deadline <= clock() + 86400
                or record.get('prior_charged_bytes') != BASELINE_CHARGED):
            raise ValueError('Explicit 24h deadline and unchanged baseline required')
        self.record, self.save, self.deadline, self.clock = record, save, deadline, clock
        self.free, self.artifacts, self.rss = free, artifact_bytes, rss
        self.lease_remaining = 0
        self.last_resource_check = None
        self.highwater_charged = record.get('new_charged_bytes', 0)
        self.highwater_actual = record.get('new_actual_body_bytes', 0)

    def check(self):
        actual = self.record['new_actual_body_bytes']
        charged = self.record['new_charged_bytes']
        if (type(actual) is not int or type(charged) is not int
                or not 0 <= actual <= charged or BASELINE_CHARGED + charged > COMBINED_CAP):
            raise RuntimeError('Invalid or exhausted cumulative network ledger')
        if charged < self.highwater_charged or actual < self.highwater_actual:
            raise RuntimeError('Persisted network counters cannot reset or refund')
        self.highwater_charged, self.highwater_actual = charged, actual
        if self.record['prior_charged_bytes'] != BASELINE_CHARGED:
            raise RuntimeError('Network baseline changed')
        now = self.clock()
        if now >= self.deadline:
            raise TimeoutError('Fixed 24h deadline reached; no reset')
        if self.last_resource_check is None or now - self.last_resource_check >= 1:
            self.last_resource_check = now
            if self.free() < RESERVE + 2**20:
                raise RuntimeError('Authorized 10GiB reserve reached')
            if self.artifacts() > ARTIFACT_CAP:
                raise RuntimeError('Authorized 2GiB output cap reached')
            if self.rss() > 7*2**30:
                raise RuntimeError('Host 7GiB cap reached')

    def before_network(self, amount):
        self.check()
        if type(amount) is not int or not 0 < amount <= 2**20:
            raise ValueError('Physical reads must be bounded to 1MiB')
        if self.lease_remaining < amount:
            remaining = COMBINED_CAP - BASELINE_CHARGED - self.record['new_charged_bytes']
            lease = min(16*2**20, remaining)
            if lease < amount:
                raise RuntimeError('No bounded lease remains')
            self.record['new_charged_bytes'] += lease
            self.lease_remaining += lease
            self.save()  # Before any receive, never refunded on reconnect/failure.
            self.highwater_charged = self.record['new_charged_bytes']

    def on_body(self, count):
        if type(count) is not int or not 0 <= count <= self.lease_remaining:
            raise RuntimeError('Body receive exceeded persisted lease')
        self.lease_remaining -= count
        self.record['new_actual_body_bytes'] += count
        self.highwater_actual = self.record['new_actual_body_bytes']


def pinned_rows(database, kind, *, expected_count, marker, column='canonical'):
    """Read-only normalized exact member inventory; supports two DB schemas."""
    if column not in ('canonical', 'path'):
        raise ValueError('Unsupported source member schema')
    # required is copied into the caller-owned database from fixed metadata.
    rows = database.execute('SELECT r.path,m.name,m.offset,m.bytes FROM required r '
                            f'LEFT JOIN members m ON m.{column}=r.path WHERE r.kind=?', (kind,))
    result = {}
    for name, member, offset, size in rows:
        if (name in result or not isinstance(member, str)
                or canonical_member(member, marker) != name or type(offset) is not int
                or offset < 512 or offset % 512 or type(size) is not int
                or not 0 < size <= MAX_BODY):
            raise ValueError('Required member is missing, duplicate or unsafe')
        result[name] = {'member': member, 'offset': offset, 'bytes': size}
    if len(result) != expected_count:
        raise ValueError('Full required member universe changed')
    return result
