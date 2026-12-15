"""Bounded real-data LG-pair1 engineering diagnostic, not official reproduction.

Source is pulled from the published commit; no source is authored remotely.
Only 8 train / 4 dev pairs and two disposable optimizer updates are allowed.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback

G2L = Path('/home/VLLab_Rae/G2L')
SHARED = Path('/mnt/shared/shared-storage/VLLab_Rae/G2L')
RESULTS = Path('/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results')
RUNTIME = {
    'pip': {'packages': [
        '--extra-index-url https://download.pytorch.org/whl/cu128',
        'torch==2.8.0+cu128', 'torchvision==0.23.0+cu128',
        'kornia==0.7.2', 'numpy==1.26.4',
        'opencv-python-headless==4.10.0.84', 'poselib==2.0.5',
        'timm==1.0.22', 'einops==0.8.1', 'Pillow==11.3.0',
        'h5py==3.14.0', 'tqdm==4.67.1',
        'loguru==0.7.3', 'matplotlib==3.10.3',
        'wandb==0.19.11', 'albumentations==1.4.3'], 'pip_check': True},
    'config': {'setup_timeout_seconds': 900},
}


def sync_source(repo, commit, pack_path=None, pack_sha256=None):
    command = ['git', '-c', 'safe.directory=' + str(repo), '-C', str(repo)]
    status = subprocess.check_output(command + ['status', '--porcelain'], timeout=10)
    if status.strip():
        raise RuntimeError('Remote worktree is dirty; no pull/reset/overwrite allowed')
    head = subprocess.check_output(command + ['rev-parse', 'HEAD'], timeout=10).decode().strip()
    if head != commit:
        if pack_path is None or pack_sha256 is None:
            raise RuntimeError('Verified source Git pack is required; no remote credentials')
        with Path(pack_path).open('rb') as handle:
            actual = hashlib.file_digest(handle, 'sha256').hexdigest()
        if actual != pack_sha256:
            raise RuntimeError('Source pack digest mismatch')
        with Path(pack_path).open('rb') as handle:
            subprocess.run(command + ['index-pack', '--stdin'], stdin=handle,
                           check=True, timeout=60)
        subprocess.run(command + ['merge-base', '--is-ancestor', head, commit],
                       check=True, timeout=10)
        subprocess.run(command + ['merge', '--ff-only', commit], check=True, timeout=30)
    final = subprocess.check_output(command + ['rev-parse', 'HEAD'], timeout=10).decode().strip()
    if final != commit:
        raise RuntimeError('Remote HEAD differs from the approved source')
    return {'before': head, 'after': final, 'fast_forward_only': True}


def select_rows(rows, per_scene=None, total=None):
    groups = {}
    for row in rows:
        groups.setdefault(row['scene'], []).append(row)
    if per_scene is not None:
        selected = [row for scene in sorted(groups) for row in groups[scene][:per_scene]]
        if any(len(group) < per_scene for group in groups.values()):
            raise ValueError('Insufficient fixed scene rows')
        return selected
    selected = []
    for index in range(max(map(len, groups.values()), default=0)):
        for scene in sorted(groups):
            if index < len(groups[scene]):
                selected.append(groups[scene][index])
                if len(selected) == total:
                    return selected
    raise ValueError('Insufficient fixed train rows')


def run_smoke(commit, run_id, pack_path, pack_sha256):
    start = time.monotonic()
    out = RESULTS / run_id
    record = {'run_id': run_id, 'source_commit': commit, 'status': 'running',
              'purpose': 'real-data gradient/throughput diagnostic, not accuracy or official reproduction',
              'cell_id': 'lg_pair1__frozen', 'seed': 53, 'input_hw': [768, 1024],
              'amp': False, 'optimizer_updates': 0, 'microbatches_per_update': 8,
              'maximum_updates': 2, 'train_pair_count': 8, 'dev_pair_count': 4,
              'official_protocol_qualified': False, 'formal_training_completed': False,
              'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'result_path': str(out / 'result.json'), 'checkpoints_written': 0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    torch = None

    def save():
        temporary = out / '.result.json.tmp'
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        temporary.replace(out / 'result.json')

    def budget():
        if time.monotonic() - start > 900:
            raise RuntimeError('Real smoke 900-second budget exhausted')
        if shutil.disk_usage(SHARED).free < 20 * 2**30:
            raise RuntimeError('Shared reserve below 20 GiB')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 7 * 2**30 / 1024:
            raise RuntimeError('Host peak RSS exceeded 7 GiB')
        if torch is not None and torch.cuda.max_memory_allocated() > 30 * 2**30:
            raise RuntimeError('GPU allocated peak exceeded 30 GiB')

    save()
    try:
        budget()
        # Optional logging dependency must not send experiment data externally.
        os.environ['WANDB_MODE'] = 'disabled'
        os.environ['WANDB_SILENT'] = 'true'
        repo = G2L / 'g2l-xfeat-research'
        record['source_sync'] = sync_source(repo, commit, pack_path, pack_sha256)
        record['source_pack_sha256'] = pack_sha256
        # Task-local trust for only the three previously verified own repos.
        base = int(os.environ.get('GIT_CONFIG_COUNT', '0'))
        for i, folder in enumerate((repo, G2L / 'third_party/accelerated_features', G2L / 'third_party/RoMa')):
            os.environ[f'GIT_CONFIG_KEY_{base+i}'] = 'safe.directory'
            os.environ[f'GIT_CONFIG_VALUE_{base+i}'] = str(folder)
        os.environ['GIT_CONFIG_COUNT'] = str(base + 3)
        sys.path.insert(0, str(repo / 'scripts'))
        from matcher_ladder_matrix_data import source_snapshot, formal_metadata_snapshot
        record['source_provenance'] = source_snapshot(repo)
        record['data_provenance'] = formal_metadata_snapshot(repo, SHARED)
        print('REAL_SMOKE_STAGE=metadata_verified', flush=True)
        import train_matcher_ladder_matrix as trainer
        trainer._load_runtime_dependencies()
        torch = trainer.torch
        torch.set_num_threads(2)
        trainer.cv2.setNumThreads(2)
        torch.set_float32_matmul_precision('highest')
        torch.manual_seed(53)
        torch.cuda.manual_seed_all(53)
        torch.cuda.reset_peak_memory_stats()
        # Run the exact published hash regressions in the real Torch runtime.
        import unittest
        suite = unittest.defaultTestLoader.discover(
            str(repo / 'tests'), pattern='test_matcher_ladder_tensor_hash.py')
        checked = unittest.TextTestRunner(verbosity=1).run(suite)
        if checked.testsRun != 3 or checked.skipped or not checked.wasSuccessful():
            raise RuntimeError('Published tensor-hash regression checks did not pass')
        record['tensor_hash_regression_tests_passed'] = checked.testsRun
        record['hardware'] = torch.cuda.get_device_name(0)
        record['torch_version'] = str(torch.__version__)
        from types import SimpleNamespace
        extractor, tiny, tiny_cls, *_ = trainer.load_runtime(SimpleNamespace(g2l_root=G2L), repo)
        frozen_before = trainer.frozen_hashes(extractor, tiny)
        print('REAL_SMOKE_STAGE=models_loaded_and_fingerprinted', flush=True)
        data = trainer.MatrixPairData(repo, SHARED, extractor, tiny,
                                      feature_cache_gib=4, image_cache_gib=0.25,
                                      input_hw=trainer.INPUT_HW, budget_check=budget)
        train = select_rows(data.train, total=8)
        dev = select_rows(data.dev, per_scene=2)
        if len(dev) != 4:
            raise RuntimeError('Expected the two fixed historical dev scenes')
        record['selected_train_pair_ids'] = [trainer.ops.pair_id(row) for row in train]
        record['selected_dev_pair_ids'] = [trainer.ops.pair_id(row) for row in dev]
        record['train_geometry'] = []
        items = []
        tick = time.monotonic()
        for index, pair in enumerate(train):
            budget()
            item = data.labels(pair)
            reasons = data.eligibility_reasons(item)
            record['train_geometry'].append({'pair_id': trainer.ops.pair_id(pair),
                                             'counts': item['counts'], 'exclusion_reasons': reasons})
            save()
            if reasons:
                raise RuntimeError('Preselected train pair lacks common geometry supervision; no replacement')
            items.append(item)
            print(f'REAL_SMOKE_GEOMETRY [{index+1}/8]', flush=True)
        for pair in dev:
            budget()
            data.read_images(pair)
            data.geometry(pair)
        record['data_and_feature_prepare_seconds'] = time.monotonic() - tick
        # All frozen training features are explicitly populated in bounded GPU cache.
        record['feature_cache_bytes'] = data.cache.used
        row = next(row for row in trainer.matrix_cells() if row['cell_id'] == record['cell_id'])
        cell = trainer.build_cell(row, extractor, tiny_cls)
        groups = trainer.verify_ownership(cell, row)
        optimizer = trainer.build_optimizer(cell, row)
        cell.train()
        record['updates'] = []
        for step in range(2):
            budget()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            tick = time.monotonic()
            losses = []
            for item in items:
                budget()
                result = trainer.cell_forward(cell, row, data, item, False)
                trainer.assert_finite_result(result)
                target_shape = data.shapes[item['row']['image_paths'][1]]
                loss = trainer.ops.geometry_loss(result, item['labels'], item['dense'][0],
                                                  target_shape, data.queries, True,
                                                  input_size=trainer.INPUT_HW)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('Nonfinite real-smoke loss')
                losses.append(float(loss.detach()))
                (loss / 8).backward()
                del result, loss
            group_norms = {}
            for name, parameters in groups.items():
                grads = [p.grad for p in parameters if p.grad is not None]
                if not grads or any(not bool(torch.isfinite(g).all()) for g in grads):
                    raise RuntimeError('Missing/nonfinite real-smoke gradients')
                norm = torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in grads]))
                if not bool(torch.isfinite(norm)) or float(norm) <= 0:
                    raise RuntimeError('Zero/nonfinite real-smoke group gradient')
                group_norms[name] = float(norm)
            torch.nn.utils.clip_grad_norm_(cell.optimizer_parameters(), trainer.GRAD_CLIP_NORM,
                                          error_if_nonfinite=True)
            before = {name: trainer.parameter_group_sha(parameters) for name, parameters in groups.items()}
            optimizer.step()
            trainer.finite_parameters(cell)
            if any(before[name] == trainer.parameter_group_sha(parameters) for name, parameters in groups.items()):
                raise RuntimeError('An owned optimizer group did not update')
            torch.cuda.synchronize()
            record['optimizer_updates'] = step + 1
            record['updates'].append({'step': step + 1, 'seconds': time.monotonic() - tick,
                                      'loss_mean': sum(losses)/8, 'gradient_norms': group_norms})
            save()
            print('REAL_SMOKE_UPDATE=' + json.dumps(record['updates'][-1]), flush=True)
        if trainer.frozen_hashes(extractor, tiny) != frozen_before:
            raise RuntimeError('Frozen XFeat reference changed')
        if any(p.grad is not None for p in extractor.net.parameters()):
            raise RuntimeError('Frozen XFeat acquired gradients')
        budget()
        record['status'] = 'completed'
        record['frozen_reference_unchanged'] = True
        record['next_action'] = 'diagnostic only; qualify native loss/data and executable references before formal reproduction'
    except BaseException as exc:
        record['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        record['error'] = type(exc).__name__ + ': ' + str(exc)
        record['error_traceback'] = traceback.format_exc()
        (out / 'traceback.txt').write_text(record['error_traceback'])
        print('REAL_SMOKE_ERROR=' + record['error'], flush=True)
    finally:
        record['elapsed_seconds'] = time.monotonic() - start
        record['host_peak_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        if torch is not None:
            record['gpu_peak_allocated_bytes'] = int(torch.cuda.max_memory_allocated())
        record['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--pack-sha256', required=True)
    args = parser.parse_args(argv)
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != args.source_sha256:
        raise RuntimeError('Uploaded entrypoint digest mismatch')
    if not args.run_id.startswith('g2l-ray-real-smoke-') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_id):
        raise ValueError('Invalid isolated run ID')
    import ray
    ray.init(address='auto')
    try:
        task = ray.remote(num_gpus=1, runtime_env=RUNTIME)(run_smoke)
        result = ray.get(task.remote(args.commit, args.run_id,
                                    str(Path('source.pack').resolve()), args.pack_sha256), timeout=1860)
        print('G2L_REAL_SMOKE_RESULT=' + json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        print('EXPERIMENT_COMPLETE' if result['status'] == 'completed' else 'EXPERIMENT_FAILED', flush=True)
        return 0 if result['status'] == 'completed' else 1
    finally:
        ray.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
