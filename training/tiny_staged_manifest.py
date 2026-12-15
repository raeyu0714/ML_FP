"""Fail-closed official Tiny staged windows. Does not invent data qualification."""
import bisect
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

ROMA_PIN = '77f8d68803526dcddfd9b7a46bc76125bdc25f15'
ARCHIVE_SHA = '785ba5369970299e5c66c47f0e599ebd32c7b37a373c31e07487cbf4ac38e4e2'
FULL_UPDATES = 250000
BLOCK_SIZE = 25000
ACQUISITION_STATUS = 'completed_endpoint_acquisition_content_read_checks'
SOURCES = {
    'image': ('Undistorted_SfM', 'https://cvg-data.inf.ethz.ch/megadepth/Undistorted_SfM.tar.gz'),
    'depth': ('phoenix', 'https://www.cs.cornell.edu/projects/megadepth/dataset/Megadepth_v1/MegaDepth_v1.tar.gz'),
}


def relative(value):
    if not isinstance(value, str) or not value or '\\' in value:
        raise ValueError('Unsafe staged relative path')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or path.as_posix() != value:
        raise ValueError('Noncanonical staged relative path')
    return value


def load_pinned_json(path, digest, owned_root):
    path, owned_root = Path(path), Path(owned_root).resolve()
    path.resolve().relative_to(owned_root)
    if path.is_symlink() or not path.is_file() or not re.fullmatch('[0-9a-f]{64}', digest or ''):
        raise ValueError('Staging requires an owned regular JSON artifact and SHA-256')
    raw = path.read_bytes()
    if len(raw) > 64*2**20 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Staged artifact size/hash mismatch')
    return json.loads(raw)


def blocks_for_manifest(manifest):
    if manifest['schema'] == 'official-tiny-staged-pairs-v1':
        return {0: manifest['full_first_block_concat_indices']}
    if manifest['schema'] == 'official-tiny-staged-pairs-v2':
        blocks = manifest['sampling_blocks']
        if any(not isinstance(k, str) or not k.isdecimal() or str(int(k)) != k for k in blocks):
            raise ValueError('Noncanonical block number')
        return {int(k): v for k, v in blocks.items()}
    raise ValueError('Unsupported staged manifest schema')


def window_rows(manifest, start_update, updates):
    """Allow any contiguous window; a stale first800 manifest cannot train later."""
    if (type(start_update) is not int or type(updates) is not int or not 0 <= start_update < FULL_UPDATES
            or not 1 <= updates <= 1000 or start_update+updates > FULL_UPDATES):
        raise ValueError('Invalid bounded window in full250000-update schedule')
    if (manifest.get('official_source_commit') != ROMA_PIN
            or manifest.get('archive_sha256') != ARCHIVE_SHA
            or manifest.get('batch_size') != 8 or manifest.get('sampling_seed') != 53):
        raise ValueError('Staged manifest official recipe changed')
    base = manifest.get('start_update', 0)
    prepared = manifest.get('prepared_updates')
    if (type(base) is not int or type(prepared) is not int or base < 0 or prepared < 1
            or base+prepared > FULL_UPDATES or len(manifest['rows']) != prepared*8
            or not base <= start_update or start_update+updates > base+prepared):
        raise ValueError('Requested updates lack fixed staged rows; do not resample')
    if manifest['schema'] == 'official-tiny-staged-pairs-v1' and base != 0:
        raise ValueError('Legacy manifest only covers its first window')
    blocks = blocks_for_manifest(manifest)
    maximum = manifest['total_capped_entries']
    for number, indices in blocks.items():
        if (number < 0 or len(indices) != BLOCK_SIZE or len(set(indices)) != BLOCK_SIZE
                or any(type(i) is not int or not 0 <= i < maximum for i in indices)):
            raise ValueError('Invalid official nonreplacement sampler block')
    required = {'image': set(), 'depth': set()}
    for offset, row in enumerate(manifest['rows']):
        position = base*8 + offset
        if (row.get('position') != position or row.get('batch_index') != position//8
                or len(row.get('endpoints', [])) != 2):
            raise ValueError('Rows are not a contiguous global pair sequence')
        block, cursor = divmod(position, BLOCK_SIZE)
        if block not in blocks or row['concat_index'] != blocks[block][cursor]:
            raise ValueError('Pair differs from fixed full sampler block')
        for endpoint in row['endpoints']:
            for kind, field in [('image', 'image_path'), ('depth', 'depth_path')]:
                value = relative(endpoint[field])
                if not value.startswith(SOURCES[kind][0]+'/'):
                    raise ValueError('Official endpoint root changed')
                required[kind].add(value)
    if (set(manifest['required_images']) != required['image']
            or len(manifest['required_images']) != len(required['image'])
            or set(manifest['required_depths']) != required['depth']
            or len(manifest['required_depths']) != len(required['depth'])):
        raise ValueError('Declared endpoint requirements disagree with rows')
    lo = (start_update-base)*8
    return manifest['rows'][lo:lo+updates*8], blocks


def validate_pool_metadata(manifest, dataset, metadata_hashes, budget):
    """Re-derive every selected row/camera from the fixed author's actual pools."""
    import numpy as np
    pools = dataset.datasets
    expected = manifest['pool_order_and_identity']
    if len(pools) != len(expected) or len(dataset) != manifest['total_capped_entries']:
        raise ValueError('Native pool universe differs from staged manifest')
    for pool, identity in zip(pools, expected):
        budget()
        actual = {'name': pool.scene_name, 'entries': len(pool),
                  'pair_array_sha256': hashlib.sha256(np.asarray(pool.pairs).tobytes()).hexdigest(),
                  'metadata_sha256': metadata_hashes[pool.scene_name.split('_')[0]+'.npy']}
        if identity != actual:
            raise ValueError('Native capped pool or metadata hash differs from fixed sampling')
    for row in manifest['rows']:
        budget()
        scene_index = bisect.bisect_right(dataset.cumulative_sizes, row['concat_index'])
        pool = pools[scene_index]
        offset = dataset.cumulative_sizes[scene_index-1] if scene_index else 0
        local = row['concat_index']-offset
        a, b = map(int, pool.pairs[local])
        if (row['pool'] != pool.scene_name or row['local_index'] != local
                or row['image_indices'] != [a, b] or row['scene'] != pool.scene_name.split('_')[0]
                or row['overlap'] != float(pool.overlaps[local])):
            raise ValueError('Fixed pair identity differs from official dataset')
        for index, endpoint in zip((a, b), row['endpoints']):
            actual = {'image_path': relative(str(pool.image_paths[index])),
                      'depth_path': relative(str(pool.depth_paths[index])),
                      'intrinsics': np.asarray(pool.intrinsics[index]).reshape(3, 3).tolist(),
                      'pose': np.asarray(pool.poses[index]).reshape(4, 4).tolist()}
            if endpoint != actual:
                raise ValueError('Fixed endpoint/camera differs from pinned official metadata')


def verify_acquired_files(record, manifest, manifest_digest, owned_root, budget):
    """Validate actual file bodies and source member bindings, not a boolean flag."""
    if record.get('status') != ACQUISITION_STATUS or record.get('manifest_sha256') != manifest_digest:
        raise ValueError('Incomplete acquisition or a different selected manifest')
    root = Path(record['native_data_root'])
    root.resolve().relative_to(Path(owned_root).resolve())
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Acquired root missing or is a symlink')
    expected = {'image': set(manifest['required_images']), 'depth': set(manifest['required_depths'])}
    seen = {'image': set(), 'depth': set()}
    for item in record['files']:
        budget()
        kind, name = item['kind'], relative(item['path'])
        if kind not in seen or name in seen[kind] or name not in expected[kind]:
            raise ValueError('Acquisition file inventory has duplicates or foreign files')
        marker, url = SOURCES[kind]
        member = PurePosixPath(relative(item['archive_member'].removeprefix('./')))
        if (marker not in member.parts or PurePosixPath(*member.parts[member.parts.index(marker):]).as_posix() != name
                or item['source_url'] != url or item.get('content_read_check') != 'passed'):
            raise ValueError('File is not bound to the approved source member/content check')
        path = root/name
        path.resolve().relative_to(root.resolve())
        if any(p.is_symlink() for p in [path, *path.parents] if p != root and root in p.parents):
            raise ValueError('Staged endpoint path contains symlink')
        if (not path.is_file() or path.stat().st_size != item['bytes']
                or not re.fullmatch('[0-9a-f]{64}', item.get('sha256', ''))):
            raise ValueError('Acquired endpoint missing or size/hash identity invalid')
        with path.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != item['sha256']:
                raise ValueError('Acquired endpoint content changed')
        seen[kind].add(name)
    if seen != expected:
        raise ValueError('Missing fixed files; alternative pairs are forbidden')
    return root


def verify_geometry(record, manifest_digest, acquisition_digest, rows):
    """Require reproducible per-pair native warp evidence; no quality threshold."""
    if (record.get('schema') != 'official-tiny-staged-geometry-v1'
            or record.get('status') != 'completed_native_geometry_qualification'
            or record.get('official_source_commit') != ROMA_PIN
            or record.get('manifest_sha256') != manifest_digest
            or record.get('acquisition_sha256') != acquisition_digest
            or record.get('input_hw') != [768, 1024]
            or record.get('geometry_function') != 'romatch.utils.utils.get_gt_warp'
            or record.get('augmentation') != 'disabled_for_diagnostic'
            or len(record.get('pairs', [])) != len(rows)):
        raise ValueError('Native geometry evidence absent or bound to different data')
    for evidence, row in zip(record['pairs'], rows):
        if evidence.get('position') != row['position'] or evidence.get('concat_index') != row['concat_index']:
            raise ValueError('Geometry qualification does not cover exact fixed pair order')
        for scale, total in [('8', 96*128), ('4', 192*256)]:
            item = evidence.get('scales', {}).get(scale, {})
            if (item.get('total_queries') != total or item.get('valid_queries_finite') is not True
                    or type(item.get('valid_queries')) is not int or not 0 <= item['valid_queries'] <= total):
                raise ValueError('Geometry evidence lacks native scale/finite valid-query checks')
    # Official low-overlap or zero-valid-query pairs are retained, never replaced.


def verify_batch_paths(batch_pairs, rows):
    if len(batch_pairs) != len(rows):
        raise ValueError('Unexpected batch size; no silent drop_last or pair replacement')
    for paths, row in zip(batch_pairs, rows):
        for path, endpoint in zip(paths, row['endpoints']):
            expected = endpoint['image_path']
            if not str(path).endswith('/'+expected):
                raise ValueError('Runtime loader batch differs from fixed pair order')


def sampling_window(draw_block, start_update, updates):
    """Reproduce a metadata window without narrowing the official data universe."""
    if type(start_update) is not int or type(updates) is not int or not 0 <= start_update < FULL_UPDATES or not 1 <= updates <= 1000:
        raise ValueError('Invalid sampling window')
    if start_update+updates > FULL_UPDATES:
        raise ValueError('Window beyond full training target')
    first, last = start_update*8, (start_update+updates)*8
    blocks, positions = {}, []
    for number in range((last-1)//BLOCK_SIZE+1):
        indices = list(draw_block())
        if (len(indices) != BLOCK_SIZE or len(set(indices)) != BLOCK_SIZE
                or any(type(i) is not int or not 0 <= i < 9903321 for i in indices)):
            raise ValueError('Sampling window must use full nonreplacement25000 blocks')
        if (number+1)*BLOCK_SIZE <= first:
            continue
        blocks[str(number)] = indices
        lo, hi = max(first, number*BLOCK_SIZE), min(last, (number+1)*BLOCK_SIZE)
        positions.extend((position, indices[position-number*BLOCK_SIZE]) for position in range(lo, hi))
    return positions, blocks
