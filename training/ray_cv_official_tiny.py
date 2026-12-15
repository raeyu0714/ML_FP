"""Direct Ray entry: official Tiny data gate, then bounded native training segments.

No alternate dataset, geometry_loss, pretrained Tiny heads, or automatic downloads.
Either the full universe or an exact hash-pinned, qualified staged window is used.
Staging never narrows the official sampling universe or replaces missing pairs.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import resource
import shutil
import sys
import tarfile
import time
import traceback

ROMA_PIN = '77f8d68803526dcddfd9b7a46bc76125bdc25f15'
XFEAT_PIN = 'e92685f57f8318b18725c5c8c0bd28c7fe188d9a'
ARCHIVE_SHA = '785ba5369970299e5c66c47f0e599ebd32c7b37a373c31e07487cbf4ac38e4e2'
XFEAT_SHA = '0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b'
EXCLUDE = set('0015 0022 0121 0133 0168 0178 0229 0349 0412 0430 0443 1001 5014 5015 5016 0008 0019 0021 0024 0025 0032 0063 1589'.split())
INVENTORY_RUNTIME = {
    'pip': {'packages': ['numpy==1.26.4'], 'pip_check': True},
    'config': {'setup_timeout_seconds': 180},
}
FULL_UPDATES = 250000


class ReplayableSampler:
    """Keep the entire native sampled block; commit only optimized batches.

    Lazy materialization keeps native DataLoader-before-sampler RNG ordering.
    num_workers=0 is required: issued entries are not treated as optimized ones.
    """
    def __init__(self, factory, block_size=25000, state=None):
        self.factory, self.block_size = factory, block_size
        self.indices, self.cursor, self.issued = None, 0, 0
        if state is not None:
            if state.get('block_size') != block_size:
                raise ValueError('Sampler block size changed')
            self.indices = list(state['indices'])
            self.cursor = state['cursor']
            self._validate()
            self.issued = self.cursor

    def _validate(self):
        if (len(self.indices) != self.block_size or len(set(self.indices)) != self.block_size
                or any(type(i) is not int or i < 0 for i in self.indices)
                or type(self.cursor) is not int or not 0 <= self.cursor <= self.block_size):
            raise ValueError('Invalid replayable native sampler state')

    def __iter__(self):
        if self.indices is None:
            self.indices = list(self.factory())
            self._validate()
        for position in range(self.cursor, self.block_size):
            self.issued = position + 1
            yield self.indices[position]

    def __len__(self):
        return self.block_size - self.cursor

    def commit_batch(self, count):
        if type(count) is not int or count < 1 or self.cursor + count > self.issued:
            raise ValueError('Cannot commit pairs not issued to the optimizer')
        self.cursor += count

    def state_dict(self):
        if self.indices is None:
            raise ValueError('No native block has been sampled')
        return {'block_size': self.block_size, 'indices': list(self.indices), 'cursor': self.cursor}


def validate_training_progress(updates, pair_exposures, sampler_state):
    if type(updates) is not int or not 0 <= updates <= FULL_UPDATES or pair_exposures != updates * 8:
        raise ValueError('Checkpoint progress does not match official batch8 schedule')
    expected = pair_exposures % 25000
    if expected == 0 and updates:
        expected = 25000
    if sampler_state['cursor'] != expected or sampler_state['block_size'] != 25000:
        raise ValueError('Sampler cursor and completed optimizer updates disagree')


def validate_optimizer_checkpoint(checkpoint):
    """Refuse a reset or changed long-run LR schedule on resume."""
    updates = checkpoint['completed_updates']
    scheduler = checkpoint['scheduler']
    groups = checkpoint['optimizer']['param_groups']
    if (scheduler.get('last_epoch') != updates or scheduler.get('milestones') != {225000:1}
            or scheduler.get('gamma') != .1 or scheduler.get('base_lrs') != [1e-4]
            or len(groups) != 1):
        raise ValueError('Checkpoint LR schedule differs from full official recipe')
    expected_lr = 1e-4 if updates < 225000 else 1e-5
    if abs(groups[0]['lr'] - expected_lr) > 1e-12 or groups[0]['weight_decay'] != .01:
        raise ValueError('Checkpoint optimizer LR/weight decay changed')


def capture_rng():
    import numpy as np
    import torch
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(), 'torch_cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    torch.cuda.set_rng_state_all(state['torch_cuda'])


def load_native_checkpoint(path, digest):
    import torch
    from ray_cv_real_smoke import RESULTS
    path = Path(path)
    path.resolve().relative_to(RESULTS.resolve())
    if path.is_symlink() or not path.is_file() or not digest:
        raise ValueError('Resume requires an owned regular checkpoint and exact SHA-256')
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != digest:
            raise ValueError('Resume checkpoint hash changed')
    # Full NumPy RNG requires pickle: never load unpinned foreign artifacts.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('schema') != 'official-tiny-native-segment-v1':
        raise ValueError('Legacy diagnostic checkpoint is not faithful resumable state')
    if checkpoint['identity'] != {'roma': ROMA_PIN, 'xfeat': XFEAT_PIN, 'archive': ARCHIVE_SHA,
                                 'initial_xfeat': XFEAT_SHA, 'torch_version': str(torch.__version__)}:
        raise ValueError('Official source/data/runtime identity changed on resume')
    validate_training_progress(checkpoint['completed_updates'], checkpoint['pair_exposures'], checkpoint['sampler'])
    validate_optimizer_checkpoint(checkpoint)
    if checkpoint['completed_updates'] == FULL_UPDATES:
        raise ValueError('Training already at target; evaluate instead of repeating')
    return checkpoint


def locate_sample(dataset, index):
    """Locate a concat entry without calling __getitem__ (which opens RGB/depth)."""
    if index < 0 or index >= len(dataset):
        raise IndexError('Sample outside official concat dataset')
    scene_index = bisect.bisect_right(dataset.cumulative_sizes, index)
    offset = dataset.cumulative_sizes[scene_index - 1] if scene_index else 0
    return dataset.datasets[scene_index], index - offset


def sample_manifest(archive, out, record, save, budget, start_update=0, prepared_updates=100,
                    prepared_metadata=None):
    """Official dataset and sampler, metadata only; no convenience scene subset."""
    import numpy as np
    import torch
    from romatch.datasets.megadepth import MegadepthBuilder
    torch.set_num_threads(2)
    np.random.seed(53)
    torch.manual_seed(53)
    if archive.stat().st_size != 899297280:
        raise ValueError('Pinned official archive size mismatch')
    with archive.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != ARCHIVE_SHA:
            raise ValueError('Pinned official archive SHA-256 mismatch')
    native_root = out / 'native_data'
    metadata = native_root / 'prep_scene_info'
    if prepared_metadata is not None:
        prepared_metadata = Path(prepared_metadata).resolve(strict=True)
        if not prepared_metadata.is_dir():
            raise FileNotFoundError('Previously prepared official metadata missing')
        native_root.mkdir(parents=True, exist_ok=True)
        metadata.symlink_to(prepared_metadata, target_is_directory=True)
    else:
        metadata.mkdir(parents=True)
    metadata_hashes = {}
    if prepared_metadata is not None:
        for target in metadata.iterdir():
            budget()
            if target.is_symlink() or not target.is_file() or target.suffix != '.npy':
                raise ValueError('Prepared metadata must contain regular scene files')
            with target.open('rb') as handle:
                metadata_hashes[target.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    else:
        with tarfile.open(archive, 'r:') as tar:
            for member in tar:
                budget()
                if not member.isfile() or not member.name.endswith('.npy'):
                    continue
                name = Path(member.name).name
                if name in metadata_hashes:
                    raise ValueError('Duplicate official scene metadata basename')
                target = metadata / name
                with tar.extractfile(member) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                with target.open('rb') as handle:
                    metadata_hashes[name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    budget()
    mega = MegadepthBuilder(str(native_root), loftr_ignore=True, imc21_ignore=True)
    common = dict(split='train_loftr', shake_t=32, use_horizontal_flip_aug=True,
                  rot_prob=0, ht=768, wt=1024, normalize=False)
    pools = mega.build_scenes(min_overlap=.01, **common) + mega.build_scenes(min_overlap=.35, **common)
    dataset = torch.utils.data.ConcatDataset(pools)
    names = {scene.scene_name.split('_')[0] for scene in pools}
    if len(names) != 169 or names & EXCLUDE:
        raise ValueError('Official train scene universe changed')
    if len(dataset) != 9903321:
        raise ValueError('Official capped entry count changed')
    weights = mega.weight_scenes(dataset, alpha=.75)
    if len(weights) != len(dataset) or not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
        raise ValueError('Invalid official scene weights')
    # Separate, saved sampling seed: preserves the official distribution, not
    # bit identity with unseeded author runs or the previous model-init RNG stream.
    generator = torch.Generator().manual_seed(53)
    from tiny_staged_manifest import sampling_window
    def draw_block():
        budget()
        return torch.utils.data.WeightedRandomSampler(
            weights, num_samples=25000, replacement=False, generator=generator)
    positions, blocks = sampling_window(draw_block, start_update, prepared_updates)
    budget()
    pool_rows = [{'name': scene.scene_name, 'entries': len(scene),
                  'pair_array_sha256': hashlib.sha256(np.asarray(scene.pairs).tobytes()).hexdigest(),
                  'metadata_sha256': metadata_hashes[scene.scene_name.split('_')[0] + '.npy']}
                 for scene in pools]
    rows, images, depths, unordered, histogram = [], set(), set(), set(), {}
    for position, index in positions:
        budget()
        scene, local = locate_sample(dataset, index)
        a, b = map(int, scene.pairs[local])
        scene_name = scene.scene_name.split('_')[0]
        endpoints = []
        for image_index in (a, b):
            image = relative_path(scene.image_paths[image_index])
            depth = relative_path(scene.depth_paths[image_index])
            if not image.startswith('Undistorted_SfM/') or not depth.startswith('phoenix/'):
                raise ValueError('Official endpoint path root mismatch')
            intrinsic = np.asarray(scene.intrinsics[image_index]).reshape(3,3)
            pose = np.asarray(scene.poses[image_index]).reshape(4,4)
            if not np.isfinite(intrinsic).all() or not np.isfinite(pose).all():
                raise ValueError('Nonfinite official camera metadata')
            endpoints.append({'image_path': image, 'depth_path': depth,
                              'intrinsics': intrinsic.tolist(), 'pose': pose.tolist()})
            images.add(image)
            depths.add(depth)
        unordered.add((scene_name, min(a,b), max(a,b)))
        histogram[scene_name] = histogram.get(scene_name, 0) + 1
        rows.append({'position': position, 'batch_index': position//8,
                     'concat_index': index, 'pool': scene.scene_name, 'local_index': local,
                     'scene': scene_name, 'image_indices': [a,b],
                     'overlap': float(scene.overlaps[local]), 'endpoints': endpoints})
    legacy_first = start_update == 0 and prepared_updates == 100
    manifest = {'schema': 'official-tiny-staged-pairs-v1' if legacy_first else 'official-tiny-staged-pairs-v2',
                'source_commit': record['source_commit'],
                'official_source_commit': ROMA_PIN, 'archive_sha256': ARCHIVE_SHA,
                'sampling_seed': 53, 'batch_size': 8, 'prepared_updates': prepared_updates,
                'training_scenes': sorted(names), 'pool_order_and_identity': pool_rows,
                'total_capped_entries': len(dataset),
                'rows': rows, 'required_images': sorted(images), 'required_depths': sorted(depths),
                'qualification': 'metadata_only_no_RGB_depth_content_or_geometry_validation',
                'engineering_deviations': ['dedicated saved sampler generator seed53',
                    'explicit PYTHONHASHSEED53 for official set-based scene iteration',
                    'bounded contiguous metadata window, not full250000 updates or author-run exact random order']}
    if legacy_first:
        manifest['full_first_block_concat_indices'] = blocks['0']
    else:
        manifest.update(start_update=start_update, sampling_blocks=blocks)
    path = out/'sample_manifest.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    torch.save({'generator_after_last_prepared_block': generator.get_state(),
                'numpy_after_pool_cap': np.random.get_state(), 'sampling_blocks': blocks,
                'start_update': start_update, 'prepared_updates': prepared_updates,
                'pool_order_and_identity': pool_rows}, out/'sampling_state.pt')
    budget()
    record.update(status='completed_official_sample_manifest', data_ready=False,
                  metadata_archive_sha256=ARCHIVE_SHA, training_scenes=len(names),
                  dataset_pool_count=len(pools), data_entries_after_native_cap=len(dataset),
                  sampler_block_entries=25000, sampler_block_unique_entries=25000,
                  prepared_sampler_blocks=len(blocks), window_start_update=start_update,
                  prepared_pairs=len(rows), prepared_batches=len(rows)//8,
                  unique_prepared_unordered_pairs=len(unordered), unique_required_images=len(images),
                  unique_required_depths=len(depths), selected_scene_count=len(histogram),
                  selected_scene_pair_histogram=histogram, pool_counts=pool_rows,
                  manifest_path=str(path), manifest_bytes=path.stat().st_size,
                  manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  sampling_state_path=str(out/'sampling_state.pt'),
                  shared_free_bytes=shutil.disk_usage(out).free,
                  first_pair=rows[0], torch_version=str(torch.__version__),
                  next_action='Acquire only manifest endpoints from verified official-compatible sources; validate RGB/depth/cameras before native training.')
    record['recipe']['engineering_deviations'] = manifest['engineering_deviations']
    record['recipe']['sampling_seed'] = 53
    record['recipe']['model_seed'] = None  # No model initialized or trained.
    save()


def relative_path(value):
    path = PurePosixPath(str(value))
    if path.is_absolute() or not path.parts or '..' in path.parts:
        raise ValueError('Unsafe official metadata path')
    return path.as_posix()


def canonical_suffix(value):
    parts = Path(value).parts
    for marker in ('Undistorted_SfM', 'phoenix'):
        if marker in parts:
            index = parts.index(marker)
            return str(Path(*parts[:index])), PurePosixPath(*parts[index:]).as_posix()
    return None


def metadata_member(handle):
    import numpy as np
    from convert_megadepthx_metadata import RestrictedNumpyUnpickler
    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
    else:
        raise ValueError('Unsupported official NPY format')
    if shape != () or not dtype.hasobject:
        raise ValueError('Expected scalar official scene dictionary')
    payload = RestrictedNumpyUnpickler(handle, []).load()
    if not isinstance(payload, np.ndarray) or payload.shape != ():
        raise ValueError('Official scene header/payload mismatch')
    scene = payload.item()
    if not isinstance(scene, dict):
        raise ValueError('Official scene payload is not a dictionary')
    return scene


def inventory(archive, roots, budget):
    import numpy as np
    if archive.stat().st_size != 899297280:
        raise ValueError('Official metadata archive size differs from pinned inventory')
    with archive.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != ARCHIVE_SHA:
            raise ValueError('Official metadata archive SHA-256 changed')
    images, depths, members = set(), set(), []
    with tarfile.open(archive, 'r:') as tar:
        for member in tar:
            budget()
            if not member.isfile() or not member.name.endswith('.npy'):
                continue
            scene = Path(member.name).stem
            if scene in EXCLUDE:
                continue
            with tar.extractfile(member) as handle:
                data = metadata_member(handle)
            overlaps = np.asarray(data['overlaps'])
            pairs = np.asarray(data['pairs'])
            indices = np.unique(pairs[(overlaps > .01) & (overlaps < 1)])
            images.update(relative_path(data['image_paths'][int(i)]) for i in indices)
            depths.update(relative_path(data['depth_paths'][int(i)]) for i in indices)
            members.append(member.name)
            if len(members) % 20 == 0:
                print(f'OFFICIAL_TINY_METADATA_SCENES={len(members)}', flush=True)
    if (len(members), len(images), len(depths)) != (169, 77659, 77659):
        raise ValueError('Official training universe differs from pinned inventory')
    # Enumerate only this user's existing data roots, never the shared mount root.
    by_root, scanned, errors = {}, 0, []
    needed = images | depths
    for root in roots:
        if not root.is_dir():
            continue
        def onerror(exc):
            errors.append({'path': str(exc.filename), 'error_type': type(exc).__name__})
        for folder, dirs, files in os.walk(root, followlinks=False, onerror=onerror):
            budget()
            dirs[:] = [name for name in dirs if name != '.git' and not (Path(folder)/name).is_symlink()]
            for name in files:
                scanned += 1
                if scanned > 200000:
                    raise RuntimeError('Data enumeration exceeds 200,000-file budget')
                path = Path(folder) / name
                suffix = canonical_suffix(path)
                if suffix and suffix[1] in needed and not path.is_symlink():
                    by_root.setdefault(suffix[0], set()).add(suffix[1])
            if scanned and scanned % 1000 < len(files):
                print(f'OFFICIAL_TINY_FILES_SCANNED={scanned}', flush=True)
    coverage = [{'root': root, 'images_found': len(paths & images),
                 'depths_found': len(paths & depths)} for root, paths in sorted(by_root.items())]
    complete = [row['root'] for row in coverage
                if row['images_found'] == len(images) and row['depths_found'] == len(depths)]
    found_images = set().union(*(paths & images for paths in by_root.values())) if by_root else set()
    found_depths = set().union(*(paths & depths for paths in by_root.values())) if by_root else set()
    return {'archive_sha256': ARCHIVE_SHA, 'training_scenes': len(members),
            'required_unique_images': len(images), 'required_unique_depths': len(depths),
            'enumerated_files': scanned, 'checked_roots': [str(root) for root in roots],
            'canonical_root_coverage': coverage, 'complete_roots': complete,
            'images_found_across_roots': len(found_images), 'depths_found_across_roots': len(found_depths),
            'missing_image_examples': sorted(images - found_images)[:5],
            'missing_depth_examples': sorted(depths - found_depths)[:5],
            'directory_read_errors': errors,
            'limitations': 'Only canonical full relative suffixes identify official files; renamed/reprocessed files are not assumed equivalent.'}


def reuse_pinned_metadata(archive, cache, destination, budget):
    """Bind existing official metadata bodies to the already SHA-pinned archive.

    Only the new owned directory link is written. Existing cache bytes and
    model checkpoints are never edited, copied or promoted as fresh weights.
    """
    cache,destination=Path(cache),Path(destination)
    if (any(p.is_symlink() for p in (cache,*cache.parents)) or not cache.is_dir()
            or destination.exists() or destination.is_symlink()):
        raise ValueError('Existing regular metadata cache and new owned destination required')
    hashes={}
    with tarfile.open(archive,'r:') as tar:
        for member in tar:
            budget()
            if not member.isfile() or not member.name.endswith('.npy'):continue
            name=Path(member.name).name
            if name in hashes:raise ValueError('Duplicate official metadata basename')
            path=cache/name
            if path.is_symlink() or not path.is_file() or path.stat().st_size!=member.size:
                raise ValueError('Official metadata cache body missing/size changed')
            identity=path.stat();expected=hashlib.sha256()
            with tar.extractfile(member) as source:
                while block:=source.read(2**20):budget();expected.update(block)
            with path.open('rb') as source:
                actual=hashlib.file_digest(source,'sha256').hexdigest()
            fields=('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns')
            if any(getattr(identity,k)!=getattr(path.stat(),k) for k in fields) or actual!=expected.hexdigest():
                raise ValueError('Official metadata cache SHA/identity changed')
            hashes[name]=actual
    if not hashes or {p.name for p in cache.glob('*.npy')}!=set(hashes):
        raise ValueError('Official metadata cache exact file set differs')
    budget();destination.symlink_to(cache,target_is_directory=True)
    return hashes


def native_batch_fingerprint(batch):
    """Hash actual augmented CPU tensors, not differently rooted image paths."""
    import numpy as np
    required={'im_A','im_B','im_A_depth','im_B_depth','K1','K2','T_1to2'}
    if not required.issubset(batch):raise ValueError('Complete augmented native inputs required')
    digest=hashlib.sha256()
    for key in sorted(required):
        tensor=batch[key]
        if hasattr(tensor,'detach'):
            if tensor.device.type!='cpu':raise ValueError('Fingerprint must precede CUDA transfer')
            value=tensor.detach().contiguous().numpy()
        else:value=np.asarray(tensor)
        if value.dtype.hasobject or not np.isfinite(value).all():raise ValueError('Finite numeric native input required')
        digest.update(json.dumps([key,str(value.dtype),list(value.shape)],separators=(',',':')).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def native_test(repo, g2l, archive, data_root, out, record, save, budget,
                segment_updates=100, resume_path=None, resume_sha256=None, staged=None):
    import numpy as np
    import torch
    import romatch
    import wandb
    from romatch.datasets.megadepth import MegadepthBuilder
    from romatch.losses.robust_loss_tiny_roma import RobustLosses
    from romatch.train.train import train_step
    from romatch.utils.utils import to_cuda
    from modules.model import XFeatModel as Backbone
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    record['numeric_runtime'] = {
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'native_grid_sample_backward': 'unchanged; may remain nondeterministic'}
    if record['numeric_runtime']['cublas_workspace_config'] != ':4096:8':
        raise ValueError('Reviewed cuBLAS workspace must be set before CUDA initialization')
    np.random.seed(53)
    random.seed(53)
    torch.manual_seed(53)
    torch.cuda.manual_seed_all(53)
    romatch.DEBUG_MODE = False
    romatch.LOCAL_RANK = romatch.RANK = 0
    romatch.STEP_SIZE, romatch.GLOBAL_STEP = 8, 0
    checkpoint = load_native_checkpoint(resume_path, resume_sha256) if resume_path is not None else None
    sampling_mode = 'dedicated_generator53' if staged is not None else 'native_global_rng'
    if checkpoint is not None and checkpoint.get('sampling_mode', 'native_global_rng') != sampling_mode:
        raise ValueError('Cannot switch sampling RNG protocol mid-training')
    # Metadata-only materialization, owned new folder; images/depth stay untouched.
    native_root = out / 'native_data'
    metadata = native_root / 'prep_scene_info'
    native_root.mkdir(parents=True)
    if checkpoint is not None:
        from ray_cv_real_smoke import RESULTS
        previous_metadata = Path(checkpoint['metadata_path'])
        previous_metadata.resolve().relative_to(RESULTS.resolve())
        if previous_metadata.is_symlink() or not previous_metadata.is_dir():
            raise ValueError('Original pinned metadata cache is missing')
        for name, digest in checkpoint['metadata_hashes'].items():
            budget()
            if Path(name).name != name:
                raise ValueError('Unsafe metadata cache basename')
            if (previous_metadata/name).is_symlink():
                raise ValueError('Pinned metadata file cannot become a symlink')
            with (previous_metadata/name).open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != digest:
                    raise ValueError('Pinned metadata cache changed')
        metadata.symlink_to(previous_metadata, target_is_directory=True)
        metadata_hashes = checkpoint['metadata_hashes']
    elif staged is not None:
        from ray_cv_real_smoke import RESULTS
        cache = RESULTS/'g2l-ray-official-tiny-sampler-20261007-v1/native_data/prep_scene_info'
        metadata_hashes = reuse_pinned_metadata(archive, cache, metadata, budget)
        record['metadata_cache_reused'] = str(cache)
    else:
        metadata.mkdir()
        metadata_hashes = {}
    for marker in ('Undistorted_SfM', 'phoenix'):
        (native_root / marker).symlink_to(data_root / marker, target_is_directory=True)
    if checkpoint is None and staged is None:
        with tarfile.open(archive, 'r:') as tar:
            for member in tar:
                budget()
                if not member.isfile() or not member.name.endswith('.npy'):
                    continue
                target = metadata / Path(member.name).name
                with tar.extractfile(member) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                with target.open('rb') as handle:
                    metadata_hashes[target.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    from tiny_official_model import training_model_class, TRAIN_SOURCE_SHA256
    author_class = training_model_class(
        g2l / 'third_party/RoMa/experiments/train_tiny_roma_v1_outdoor.py')
    record['author_training_definition_source_sha256'] = TRAIN_SOURCE_SHA256
    backbone = Backbone()
    weight = g2l / 'third_party/accelerated_features/weights/xfeat.pt'
    with weight.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != XFEAT_SHA:
            raise ValueError('Official XFeat initialization hash differs')
    backbone.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
    for name in ('heatmap_head', 'keypoint_head', 'fine_matcher'):
        delattr(backbone, name)
    model = author_class(xfeat=backbone, freeze_xfeat=False).cuda()
    if record.get('qualify_public_runtime_before_training'):
        from tiny_official_model import qualify_public_runtime
        state = capture_rng()
        try:
            # Template construction must not consume the training RNG stream.
            full_backbone = Backbone()
            record['public_runtime_qualification'] = qualify_public_runtime(model, full_backbone, budget)
        finally:
            restore_rng(state)
    wandb.init(project='g2l-native-tiny-test', mode='disabled')
    mega = MegadepthBuilder(str(native_root), loftr_ignore=True, imc21_ignore=True)
    common = dict(split='train_loftr', shake_t=32, use_horizontal_flip_aug=True,
                  rot_prob=0, ht=768, wt=1024, normalize=False)
    dataset = torch.utils.data.ConcatDataset(
        mega.build_scenes(min_overlap=.01, **common) + mega.build_scenes(min_overlap=.35, **common))
    weights = mega.weight_scenes(dataset, alpha=.75)
    pool_identity = [{'name': scene.scene_name, 'entries': len(scene),
                      'pair_sha256': hashlib.sha256(np.asarray(scene.pairs).tobytes()).hexdigest()}
                     for scene in dataset.datasets]
    generator = torch.Generator().manual_seed(53) if staged is not None else None
    if staged is not None:
        from tiny_staged_manifest import validate_pool_metadata, window_rows, verify_batch_paths
        validate_pool_metadata(staged['manifest'], dataset, metadata_hashes, budget)
        progress = checkpoint['completed_updates'] if checkpoint is not None else 0
        staged_rows, staged_blocks = window_rows(staged['manifest'], progress,
                                                min(segment_updates, FULL_UPDATES-progress))
        if checkpoint is not None:
            if checkpoint.get('sampler_generator_state') is None:
                raise ValueError('Staged resume lacks dedicated sampler RNG state')
            generator.set_state(checkpoint['sampler_generator_state'])
            if checkpoint['sampler']['cursor'] < 25000:
                block_number = checkpoint['pair_exposures']//25000
                if checkpoint['sampler']['indices'] != staged_blocks.get(block_number):
                    raise ValueError('Resume sampled block differs from new staged window')
        record['staged_manifest_sha256'] = staged['manifest_sha256']
        record['staged_geometry_sha256'] = staged['geometry_sha256']
        record['recipe']['engineering_deviations'].append('dedicated saved sampler generator53 matches staged metadata ordering')
        record['recipe']['engineering_deviations'].append('read-only SHA-bound official metadata cache reuse; no fresh model weights reused')
    sampler, loader = None, None
    objective = RobustLosses(ce_weight=.01, local_dist={4:4}, depth_interpolation_mode='bilinear',
                            alpha={4:.15, 8:.15}, c=1e-4, epe_mask_prob_th=.001)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[225000])
    scaler = torch.cuda.amp.GradScaler(growth_interval=1000000)
    completed_updates = 0
    if checkpoint is not None:
        from tiny_native_resume_qualification import immutable_native_recipe
        if immutable_native_recipe(checkpoint['recipe'])!=immutable_native_recipe(record['recipe']):
            raise ValueError('Scientific recipe changed on native resume')
        record['resume_recipe_migration'] = {'excluded_legacy_run_budget_field':
                                            'max_updates_this_run' in checkpoint['recipe'],
                                            'checkpoint_bytes_modified': False}
        if checkpoint['pool_identity'] != pool_identity:
            raise ValueError('Native capped pools or scene iteration changed on resume')
        completed_updates = checkpoint['completed_updates']
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        romatch.GLOBAL_STEP = checkpoint['pair_exposures']
        if checkpoint['sampler']['cursor'] < 25000:
            sampler = ReplayableSampler(None, state=checkpoint['sampler'])
            loader = iter(torch.utils.data.DataLoader(dataset, batch_size=8, sampler=sampler, num_workers=0))
        # Undo extra model/dataset/partial-loader initialization draws on resume.
        # At a completed block boundary the next loader's base seed is drawn later.
        restore_rng(checkpoint['rng'])
        if sampler is not None:
            from tiny_native_resume_qualification import compare_resume_states
            restored=dict(checkpoint, model=model.state_dict(), optimizer=optimizer.state_dict(),
                          scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), rng=capture_rng(),
                          sampler=sampler.state_dict(), recipe=record['recipe'], metadata_hashes=metadata_hashes,
                          pool_identity=pool_identity, sampling_mode=sampling_mode,
                          sampler_generator_state=generator.get_state() if generator is not None else None)
            record['resume_restore_comparison']=compare_resume_states(checkpoint,restored,rtol=0,atol=0)
            record['resume_initial_state_restored_exactly']=True
            del restored
        record['resume_checkpoint_sha256'] = resume_sha256
        del checkpoint
    groups = {'backbone': model.xfeat, 'coarse': model.coarse_matcher, 'fine': model.fine_matcher}
    snapshots = {name: [p.detach().cpu().clone() for p in module.parameters()]
                 for name, module in groups.items()}
    record['data_entries_after_native_cap'] = len(dataset)
    record['hardware'] = torch.cuda.get_device_name(0)
    record['torch_version'] = str(torch.__version__)
    record['unique_exposed_image_paths'] = []
    image_paths, unordered_pairs = set(), set()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    record['optimizer_updates_before_run'] = completed_updates
    record['optimizer_updates'] = completed_updates
    record['optimizer_updates_this_run'] = 0
    record['global_pair_exposures'] = completed_updates * 8
    for index in range(min(segment_updates, FULL_UPDATES - completed_updates)):
        budget()
        if sampler is None or sampler.cursor == 25000:
            sampler = ReplayableSampler(lambda: torch.utils.data.WeightedRandomSampler(
                weights, num_samples=25000, replacement=False, generator=generator))
            loader = iter(torch.utils.data.DataLoader(dataset, batch_size=8, sampler=sampler, num_workers=0))
        torch.cuda.synchronize()
        tick = time.monotonic()
        batch = next(loader)
        read_seconds = time.monotonic() - tick
        pairs = list(zip(batch['im_A_path'], batch['im_B_path']))
        if staged is not None:
            block_number = (completed_updates+index)*8//25000
            if sampler.indices != staged_blocks.get(block_number):
                raise ValueError('Drawn sampler block differs from fixed staged manifest; no resampling')
            verify_batch_paths(pairs, staged_rows[index*8:(index+1)*8])
        image_paths.update(path for pair in pairs for path in pair)
        unordered_pairs.update(tuple(sorted(pair)) for pair in pairs)
        input_sha256 = native_batch_fingerprint(batch)
        batch = to_cuda(batch)
        model.train(True)
        result = train_step(batch, model, objective, optimizer, scaler, grad_clip_norm=.01)
        loss = float(result['train_loss'])
        if not np.isfinite(loss):
            raise RuntimeError('Nonfinite official loss')
        for name, module in groups.items():
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            if not grads or any(not bool(torch.isfinite(g).all()) for g in grads):
                raise RuntimeError('Missing/nonfinite native gradients: ' + name)
            if not any(bool(torch.count_nonzero(g)) for g in grads):
                raise RuntimeError('All-zero native group gradients: ' + name)
            if any(not bool(torch.isfinite(p).all()) for p in module.parameters()):
                raise RuntimeError('Nonfinite native parameters: ' + name)
        scheduler.step()
        sampler.commit_batch(8)
        torch.cuda.synchronize()
        record['optimizer_updates'] = completed_updates + index + 1
        record['optimizer_updates_this_run'] = index + 1
        record['updates'].append({'step': record['optimizer_updates'], 'loss': loss,
                                  'input_sha256': input_sha256,
                                  'total_seconds': time.monotonic()-tick, 'cpu_read_seconds': read_seconds})
        record['pair_exposures'] = (index+1)*8
        record['global_pair_exposures'] = record['optimizer_updates'] * 8
        record['unique_unordered_exposed_pairs'] = len(unordered_pairs)
        record['unique_exposed_images'] = len(image_paths)
        del result, batch
        save()
        print('OFFICIAL_TINY_UPDATE=' + json.dumps(record['updates'][-1]), flush=True)
    for name, module in groups.items():
        if not any(not torch.equal(before, after.detach().cpu())
                   for before, after in zip(snapshots[name], module.parameters())):
            raise RuntimeError('Native group did not change: ' + name)
    budget()
    validate_training_progress(record['optimizer_updates'], romatch.GLOBAL_STEP, sampler.state_dict())
    checkpoint_path = out/'native_segment.pt'
    temporary_checkpoint = out/'.native_segment.pt.tmp'
    torch.save({'schema': 'official-tiny-native-segment-v1',
                'identity': {'roma': ROMA_PIN, 'xfeat': XFEAT_PIN, 'archive': ARCHIVE_SHA,
                             'initial_xfeat': XFEAT_SHA, 'torch_version': str(torch.__version__)},
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                'completed_updates': record['optimizer_updates'], 'pair_exposures': romatch.GLOBAL_STEP,
                'source_commit': record['source_commit'], 'recipe': record['recipe'],
                'rng': capture_rng(), 'sampler': sampler.state_dict(),
                'sampling_mode': sampling_mode,
                'sampler_generator_state': generator.get_state() if generator is not None else None,
                'pool_identity': pool_identity, 'metadata_path': str(metadata.resolve()),
                'metadata_hashes': metadata_hashes}, temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint_path)
    record['checkpoints_written'] = 1
    record['checkpoint_path'] = str(checkpoint_path)
    record['checkpoint_bytes'] = checkpoint_path.stat().st_size
    with checkpoint_path.open('rb') as handle:
        record['checkpoint_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
    budget()
    record['training_seconds'] = time.monotonic()-start
    record['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    record['training_target_reached'] = record['optimizer_updates'] == FULL_UPDATES
    record['status'] = 'completed_native_training_segment'
    record['accuracy_measured'] = False
    wandb.finish()


def run(commit, run_id, pack_path, pack_sha256, train, sample_only=False,
        segment_updates=100, resume_path=None, resume_sha256=None,
        start_update=0, prepared_updates=100, staged_options=None, qualify_resume=False):
    sys.path.insert(0, str(Path(pack_path).parent / 'scripts'))
    from ray_cv_real_smoke import G2L, SHARED, RESULTS
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    start = time.monotonic()
    out = RESULTS / run_id
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    record = {'run_id': run_id, 'source_commit': commit, 'status': 'running',
              'started_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'optimizer_updates': 0, 'pair_exposures': 0, 'updates': [],
              'checkpoints_written': 0, 'accuracy_measured': False,
              'official_auc_reproduced': False, 'train_requested': train,
              'native_resume_qualification_requested': qualify_resume,
              'recipe': {'architecture': 'official training-script XFeatModel complete Tiny',
                         'freeze_xfeat': False, 'initialization': 'official XFeat; fresh coarse/fine heads',
                         'seed': 53, 'batch_size': 8, 'input_hw': [768,1024],
                         'full_optimizer_update_target': FULL_UPDATES,
                         'loss': 'official RobustLosses', 'original_pair_exposure_target': 2000000,
                         'numeric_mode': 'fixed cuDNN deterministic kernels and cuBLAS4096; native grid_sample unchanged',
                         'sampler': 'official two pools; alpha=.75; 25000-entry block without replacement',
                         'optimizer': 'AdamW lr1e-4 wd.01', 'clip_norm': .01,
                         'augmentation': 'official translation32 + joint horizontal flip; no ImageNet normalization',
                         'engineering_deviations': ['num_workers=0 (official8)', 'bounded resumable segments, not monolithic250000',
                             'local pinned XFeat load instead of mutable torch.hub download',
                             'exact author model definitions loaded without unavailable optional CLI benchmark imports',
                             'one checkpoint per segment; official pose benchmark still separately required'],
                         'autocast': False, 'official_grad_scaler': True},
              'budget': {'max_updates_this_run': segment_updates,
                         'inventory_seconds': 600, 'total_worker_seconds': 2400,
                         'host_peak_gib': 7, 'gpu_allocated_peak_gib': 30,
                         'shared_reserve_gib': 10, 'max_new_output_gib': 2},
              'result_path': str(out/'result.json')}
    def save():
        temporary = out / '.result.json.tmp'
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        temporary.replace(out/'result.json')
    def budget():
        elapsed = time.monotonic()-start
        if elapsed > (2400 if record.get('data_ready') else 600):
            raise RuntimeError('Native Tiny bounded worker time exhausted')
        if shutil.disk_usage(SHARED).free < 10*2**30:
            raise RuntimeError('Shared reserve below10GiB; no cleanup authorized')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 7*2**30:
            raise RuntimeError('Host peak exceeds7GiB')
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized() and torch.cuda.max_memory_allocated() > 30*2**30:
            raise RuntimeError('GPU peak exceeds30GiB')
        if sum(path.stat().st_size for path in out.rglob('*')
               if path.is_file() and not path.is_symlink()) > 2*2**30:
            raise RuntimeError('New output exceeds2GiB')
    save()
    try:
        budget()
        from ray_cv_owned_source import deploy, TRAIN_MODULES
        repo = out/'source-modules'
        record['source_sync'] = deploy(repo, commit, pack_path, pack_sha256, TRAIN_MODULES, budget,
                                       reserve_gib=record['budget']['shared_reserve_gib'])
        import subprocess
        for name, pin in (('RoMa',ROMA_PIN), ('accelerated_features',XFEAT_PIN)):
            path = G2L/'third_party'/name
            command = ['git','-c','safe.directory='+str(path),'-C',str(path)]
            if subprocess.check_output(command+['rev-parse','HEAD'],text=True).strip() != pin:
                raise RuntimeError('Official source revision mismatch: '+name)
            if subprocess.check_output(command+['status','--porcelain']).strip():
                raise RuntimeError('Official source worktree dirty: '+name)
        sys.path[:0] = [str(repo/'scripts'), str(G2L/'third_party/RoMa'), str(G2L/'third_party/accelerated_features')]
        archive = SHARED/'datasets/tiny_official_metadata_v1/prep_scene_info.tar'
        roots = [SHARED/'datasets', G2L/'data']
        record['shared_free_bytes'] = shutil.disk_usage(SHARED).free
        if sample_only:
            sample_manifest(archive, out, record, save, budget, start_update, prepared_updates)
            return record
        staged = None
        if staged_options is not None:
            if archive.stat().st_size != 899297280:
                raise ValueError('Pinned official archive size mismatch')
            with archive.open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != ARCHIVE_SHA:
                    raise ValueError('Pinned official archive SHA-256 mismatch')
            from tiny_staged_manifest import load_pinned_json, window_rows, verify_acquired_files, verify_geometry
            manifest = load_pinned_json(staged_options['manifest'], staged_options['manifest_sha256'], RESULTS)
            window_rows(manifest, manifest.get('start_update', 0), 1)
            acquisition = load_pinned_json(staged_options['acquisition'], staged_options['acquisition_sha256'], RESULTS)
            data_root = verify_acquired_files(acquisition, manifest, staged_options['manifest_sha256'], RESULTS, budget)
            geometry = load_pinned_json(staged_options['geometry'], staged_options['geometry_sha256'], RESULTS)
            verify_geometry(geometry, staged_options['manifest_sha256'], staged_options['acquisition_sha256'], manifest['rows'])
            staged = dict(manifest=manifest, manifest_sha256=staged_options['manifest_sha256'],
                          geometry_sha256=staged_options['geometry_sha256'])
            record['data'] = {'kind': 'exact_staged_window', 'root': str(data_root),
                              'manifest_sha256': staged_options['manifest_sha256'],
                              'acquisition_sha256': staged_options['acquisition_sha256'],
                              'geometry_sha256': staged_options['geometry_sha256'],
                              'prepared_pairs': len(manifest['rows']),
                              'note': 'Only these rows are resident; full official universe remains sampled.'}
            record['data_ready'] = True
        else:
            record['data'] = inventory(archive, roots, budget)
            record['data_ready'] = bool(record['data']['complete_roots']) and not record['data']['directory_read_errors']
            data_root = Path(record['data']['complete_roots'][0]) if record['data_ready'] else None
        save()
        if not record['data_ready']:
            record['status'] = 'blocked_official_images_or_depth_not_qualified'
            record['next_action'] = 'Resolve exact official RGB/depth acquisition or mappings before training; no MegaDepthX fallback.'
        elif train:
            os.environ['WANDB_MODE'] = 'disabled'
            os.environ['WANDB_SILENT'] = 'true'
            os.environ['TORCH_CUDNN_V8_API_ENABLED'] = '1'
            if qualify_resume:
                from tiny_native_resume_qualification import qualify_native_resume
                qualify_native_resume(repo, G2L, archive, data_root, out, record,
                                      save, budget, native_test, staged)
            else:
                native_test(repo, G2L, archive, data_root,
                            out, record, save, budget, segment_updates, resume_path, resume_sha256, staged)
        else:
            record['status'] = 'completed_data_inventory_only'
    except BaseException as exc:
        record['status'] = 'failed'
        record['error_type'] = type(exc).__name__
        record['error'] = str(exc)
        record['traceback'] = traceback.format_exc()
    finally:
        record['elapsed_seconds'] = time.monotonic()-start
        record['host_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        record['shared_free_bytes_after'] = shutil.disk_usage(SHARED).free
        record['finished_at_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
        save()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('commit','source-sha256','helper-sha256','run-id','pack-sha256'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--qualify-resume', action='store_true')
    parser.add_argument('--sample-manifest', action='store_true')
    parser.add_argument('--segment-updates', type=int, default=100)
    parser.add_argument('--resume-checkpoint')
    parser.add_argument('--resume-sha256')
    parser.add_argument('--start-update', type=int, default=0)
    parser.add_argument('--prepared-updates', type=int, default=100)
    for name in ('staged-manifest', 'staged-manifest-sha256', 'acquisition-result', 'acquisition-result-sha256',
                 'geometry-result', 'geometry-result-sha256'):
        parser.add_argument('--'+name)
    args = parser.parse_args()
    if args.train and args.sample_manifest:
        raise ValueError('Sampling metadata does not authorize training')
    if not 1 <= args.segment_updates <= 1000:
        raise ValueError('Native segment budget must be1..1000 updates')
    if bool(args.resume_checkpoint) != bool(args.resume_sha256) or (args.resume_checkpoint and not args.train):
        raise ValueError('Resume requires training, checkpoint and reviewed SHA-256')
    staged_values = [args.staged_manifest, args.staged_manifest_sha256, args.acquisition_result,
                     args.acquisition_result_sha256, args.geometry_result, args.geometry_result_sha256]
    if any(staged_values) and (not all(staged_values) or args.sample_manifest):
        raise ValueError('Staging requires manifest, acquisition and native geometry evidence, each hash-pinned')
    if (not 0 <= args.start_update < FULL_UPDATES or not 1 <= args.prepared_updates <= 1000
            or args.start_update+args.prepared_updates > FULL_UPDATES
            or ((args.start_update != 0 or args.prepared_updates != 100) and not args.sample_manifest)):
        raise ValueError('Metadata window bounds/operation mismatch')
    staged_options = dict(zip(('manifest', 'manifest_sha256', 'acquisition', 'acquisition_sha256',
                              'geometry', 'geometry_sha256'), staged_values)) if all(staged_values) else None
    if args.qualify_resume and (not args.train or args.sample_manifest or args.resume_checkpoint
                                or args.segment_updates != 3 or staged_options is None):
        raise ValueError('Resume qualification requires train, segment3 and completed staged evidence; no prior checkpoint')
    for path, digest in ((Path(__file__),args.source_sha256),
                         (Path(__file__).with_name('ray_cv_real_smoke.py'),args.helper_sha256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Published entrypoint/helper SHA-256 mismatch')
    if not args.run_id.startswith('g2l-ray-official-tiny-') or any(
            c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_id):
        raise ValueError('Invalid isolated run identity')
    import ray
    from ray_cv_real_smoke import RUNTIME
    ray.init(address='auto')
    try:
        # No GPU reserved for the inventory-only stage.
        task = ray.remote(num_gpus=1 if args.train else 0,
                          runtime_env=RUNTIME if (args.train or args.sample_manifest) else INVENTORY_RUNTIME)(run)
        record = ray.get(task.remote(args.commit,args.run_id,str(Path('source.pack').resolve()),
                                     args.pack_sha256,args.train,args.sample_manifest,args.segment_updates,
                                     args.resume_checkpoint,args.resume_sha256,args.start_update,
                                     args.prepared_updates,staged_options,args.qualify_resume),
                         timeout=3500 if (args.train or args.sample_manifest) else 900)
        print('G2L_OFFICIAL_TINY_RESULT='+json.dumps(record,ensure_ascii=False,allow_nan=False),flush=True)
        return 0 if record['status'].startswith('completed_') else 2
    finally:
        ray.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
