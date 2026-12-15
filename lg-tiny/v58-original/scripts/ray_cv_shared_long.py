"""Retained native16 training with official LG GT and overlapping window supply.

Resume the committed v6 step110 with offline RGB/depth. Historical data are read-only.
Only this run's obsolete generated checkpoints and temporary window bodies are
reclaimed AFTER a joint commit; retain latest two generations and active data.
"""
import argparse
from contextlib import ExitStack
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import sys
import time
import traceback

from ray_cv_shared_window import (RESULTS, G2L, MANIFEST_ROOT, MANIFEST_SHA,
                                  ACQUISITION_SHA, MODULES as WINDOW_MODULES)

MODULES = tuple(dict.fromkeys(WINDOW_MODULES + (
    'lg_training_method.py', 'shared_window_method_lg.py', 'shared_window_gluefactory_gt.py',
    'gf_geometry_gt.py', 'gf_geometry_depth.py', 'gf_geometry_wrappers.py',
    'gf_geometry_epipolar.py', 'gf_geometry_utils.py', 'gf_geometry_homography.py',
    'gf_geometry_license.py',
    'shared_window_supply.py', 'tiny_full_content.py', 'tiny_http_range_file.py',
    'ray_cv_acquire_tiny.py', 'audit_tiny_depth_complete_archive.py',
    'audit_tiny_depth_three_volumes.py', 'local_rgb_overlay.py',
    'completed_training_cache.py', 'shared_window_input_ab.py', 'ray_cv_shared_long.py')))
MAX_SECONDS = 82800
STARTUP_BATCHES = 1
SUPPLY_BATCHES = 8
RESERVE = 5*2**30
NETWORK_CAP = 1024*2**30
FULL_RESULT = RESULTS/'g2l-ray-tiny-perfile-preemption-20261011-v4/result.json'
FULL_SHA = 'b1f70e24284ede4a01ef672e4d70eee988f96db45aa889701e427930f206c653'
BASE_RESULT = RESULTS/'g2l-ray-tiny-full-content-20261010-v1/result.json'
BASE_SHA = '53578f3d0f27cd908f4e8520c7dee490a3004dcb8abd7b71a97bbd319663b691'
ORIGIN = RESULTS/'g2l-ray-shared-catchup-20261012-v1/result.json'
ORIGIN_SHA = '934ba79f960b773f119770f3d12cdb242ffa7f3f222dde0c02f302cdc9880fe7'
INTERRUPTED_SUPPLIES = tuple(RESULTS/f'g2l-ray-shared-long-20261012-v{i}/supply' for i in (1, 2, 3, 4, 5, 6)) + (
    RESULTS/'g2l-ray-cv-offline110-resourcefix-20261012-v2/supply',
    RESULTS/'g2l-ray-cv-offline215-overlay-20261012-v8/supply',)
# Continue from the last jointly committed native16 state.  The v6 result
# records the 110-step model/data journal; its checkpoint payloads remain on
# the persistent results mount and are imported below without reinitializing.
RESUME_RESULT = RESULTS/'g2l-ray-shared-long-20261012-v6/result.json'
RESUME_SHA = '223a4ac7bd4d112071b7141c329ded78f4fa9657e06c480af122ad398d4f44d1'
RGB_ARCHIVE = RESULTS/'official-rgb-complete-resumable-v1/Undistorted_SfM.tar.gz'
RGB_STATE = RGB_ARCHIVE.parent/'state.json'
RGB_REPAIR = RESULTS/'g2l-ray-cv-rgb-segment-repair-20261012-v7/patch-manifest.json'
RGB_REPAIR_SHA = '9787b426b94406e83df5369452186c0761e0bfc063e2664498b990f885bae824'
EXPANDED_CACHE = RESULTS/'official-tiny-extracted-training-v1'


def json_sha(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


class WindowSupplier:
    """One CPU supplier; exact catalog ranges, never rescan huge archives."""
    def __init__(self, root, commit, deadline_unix, metadata, first_pools):
        from tiny_staged_manifest import load_pinned_json
        from shared_window_journal import atomic_json
        self.root = Path(root); self.commit = commit; self.deadline = deadline_unix
        self.metadata = Path(metadata); self.first_pools = first_pools
        self.full = load_pinned_json(FULL_RESULT, FULL_SHA, RESULTS)
        from completed_training_cache import load_completed_training_cache
        self.expanded_data, self.expanded_receipt = load_completed_training_cache(
            RESULTS, self.full['catalog_sha256'])
        self.base = load_pinned_json(BASE_RESULT, BASE_SHA, RESULTS)
        self.rgb_state, self.rgb_state_sha = json_sha(RGB_STATE)
        rgb = self.base['rgb_source']
        if (self.rgb_state.get('status') != 'completed_download'
                or self.rgb_state.get('size') != rgb['bytes']
                or self.rgb_state.get('durable_bytes') != rgb['bytes']
                or self.rgb_state.get('url') != rgb['url']
                or self.rgb_state.get('etag') != rgb.get('etag')
                or len(self.rgb_state.get('archive_sha256', '')) != 64
                or RGB_ARCHIVE.stat().st_size != rgb['bytes']):
            raise ValueError('Completed offline RGB size/coverage/SHA record required')
        self.ledger = dict(prior_charged_bytes=self.full['prior_charged_bytes'],
            new_charged_bytes=self.full['new_charged_bytes'],
            new_actual_body_bytes=self.full['new_actual_body_bytes'],
            source_commit=commit, network_cap_bytes=NETWORK_CAP)
        # Preserve traffic already charged by the stopped resource-fragmented job.
        for previous in INTERRUPTED_SUPPLIES:
            prior_ledger = previous/'network-ledger.json'
            if prior_ledger.is_file():
                inherited, inherited_sha = json_sha(prior_ledger)
                if (inherited['prior_charged_bytes'] != self.ledger['prior_charged_bytes']
                        or inherited['new_charged_bytes'] < self.ledger['new_charged_bytes']
                        or inherited['network_cap_bytes'] != NETWORK_CAP):
                    raise ValueError('Interrupted supply ledger lineage changed')
                for key in ('new_charged_bytes', 'new_actual_body_bytes'):
                    self.ledger[key] = inherited[key]
                self.ledger['inherited_ledger'] = dict(path=str(prior_ledger), sha256=inherited_sha)
        diagnostic_ledger_path = RESULTS/'g2l-ray-cv-rgb-source-compare-20261012-v5/network-ledger.json'
        diagnostic_ledger, diagnostic_sha = json_sha(diagnostic_ledger_path)
        repair_report_path = RGB_REPAIR.parent/'report.json'
        repair_report, repair_report_sha = json_sha(repair_report_path)
        if (repair_report['status'] != 'completed_verified_local_overlay'
                or repair_report['manifest_sha256'] != RGB_REPAIR_SHA):
            raise ValueError('Verified local RGB repair report required')
        charged = (self.rgb_state['cumulative_charged_bytes']
                   + diagnostic_ledger['reserved_additional_bytes']
                   + repair_report['traffic']['reserved_additional_bytes'])
        if not self.ledger['prior_charged_bytes']+self.ledger['new_charged_bytes'] <= charged <= NETWORK_CAP:
            raise ValueError('Completed RGB download traffic lineage changed')
        self.ledger['new_charged_bytes'] = charged-self.ledger['prior_charged_bytes']
        self.ledger['rgb_download_state'] = dict(path=str(RGB_STATE), sha256=self.rgb_state_sha,
            cumulative_charged_bytes=self.rgb_state['cumulative_charged_bytes'],
            archive_sha256=self.rgb_state['archive_sha256'])
        self.ledger['source_comparison_traffic'] = dict(path=str(diagnostic_ledger_path),
            sha256=diagnostic_sha, reserved_bytes=diagnostic_ledger['reserved_additional_bytes'],
            actual_body_bytes=diagnostic_ledger['actual_source_body_bytes'])
        self.ledger['source_repair_traffic'] = dict(path=str(repair_report_path),
            sha256=repair_report_sha, reserved_bytes=repair_report['traffic']['reserved_additional_bytes'],
            actual_body_bytes=repair_report['traffic']['actual_source_body_bytes'])
        self.save = lambda: atomic_json(self.root/'network-ledger.json', self.ledger)
        self.save()
        for path, sha in ((self.full['catalog_path'], self.full['catalog_sha256']),
                (self.base['rgb_source_snapshot']['index_path'],
                 self.base['rgb_source_snapshot']['index_sha256'])):
            with Path(path).open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != sha:
                    raise ValueError('Qualified supply catalog/index changed')

    def acquire(self, start, updates=50):
        from shared_window_journal import atomic_json
        from ray_cv_official_tiny import sample_manifest
        from shared_window_supply import supply_window
        import audit_tiny_depth_complete_archive as depth
        import indexed_gzip
        out = self.root/f'window-{start:06d}'
        out.mkdir(exist_ok=False)
        record = dict(source_commit=self.commit, recipe={}, status='starting', start_update=start,
                      started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        acquisition = {}; began = time.monotonic(); last = [0.]

        def save():
            atomic_json(out/'supply-result.json', record)

        def check_read():
            if time.time() >= self.deadline:
                raise TimeoutError('Long-run data supply deadline reached')
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 7*2**30:
                raise MemoryError('Supplier host7GiB cap reached')

        def check(pending=0):
            check_read()
            if shutil.disk_usage(out).free < RESERVE+pending:
                raise MemoryError('Shared5GiB reserve reached')
            size = sum(p.stat().st_size for p in out.rglob('*')
                       if p.is_file() and not p.is_symlink())
            if size+pending > 2*2**30:
                raise MemoryError('Current generated window2GiB cap reached')

        def save_acquisition():
            acquisition['network_body_bytes'] = 0
            atomic_json(out/'acquisition.json', acquisition)
            record['files'] = len(acquisition.get('files', []))
            record['elapsed_seconds'] = time.monotonic()-began
            save()
            if time.monotonic()-last[0] > 30:
                last[0] = time.monotonic()
                print('SHARED_LONG_SUPPLY='+json.dumps(dict(start=start,
                    files=record['files'], seconds=record['elapsed_seconds'])), flush=True)

        try:
            sample_manifest(depth.METADATA, out, record, save, lambda: check(),
                            start_update=start, prepared_updates=updates,
                            prepared_metadata=self.metadata)
            manifest, manifest_sha = json_sha(out/'sample_manifest.json')
            if manifest['pool_order_and_identity'] != self.first_pools:
                raise ValueError('Official data pool changed; do not substitute pairs')
            rgb = self.base['rgb_source']
            with ExitStack() as stack:
                db = stack.enter_context(sqlite3.connect(
                    Path(self.full['catalog_path']).as_uri()+'?mode=ro&immutable=1', uri=True))
                # Keep the official row sequence; vary ONLY the storage-window boundary.
                # v3 proved50 batches can exceed2GiB. Fit by actual catalog bytes.
                overhead = sum(p.stat().st_size for p in out.rglob('*')
                               if p.is_file() and not p.is_symlink())
                capacity = min(2*2**30-overhead-20*2**20,
                               shutil.disk_usage(out).free-RESERVE-20*2**20)
                seen = set(); selected = 0; accepted = 0
                sizes = {}
                for batch_no in range(updates):
                    paths = {e[field] for row in manifest['rows'][batch_no*8:(batch_no+1)*8]
                             for e in row['endpoints'] for field in ('image_path', 'depth_path')}
                    fresh = paths-seen
                    for path in fresh:
                        item = db.execute('SELECT bytes FROM content WHERE path=?', (path,)).fetchone()
                        if item is None: raise FileNotFoundError('Catalog lacks fixed endpoint: '+path)
                        sizes[path] = item[0]
                    extra = sum(sizes[p] for p in fresh)
                    if selected+extra > capacity: break
                    seen.update(fresh); selected += extra; accepted += 1
                if accepted == 0:
                    raise MemoryError('One fixed8-pair batch cannot fit remaining disk/window budget')
                record.update(requested_batches=updates, fitted_batches=accepted,
                    fitted_selected_body_bytes=selected, body_capacity_bytes=capacity)
                if accepted < updates:
                    source_draw_sha = manifest_sha
                    (out/'sample_manifest.json').rename(out/'source_draw_manifest.json')
                    manifest['rows'] = manifest['rows'][:accepted*8]
                    manifest['prepared_updates'] = accepted
                    manifest['required_images'] = sorted({e['image_path'] for row in manifest['rows'] for e in row['endpoints']})
                    manifest['required_depths'] = sorted({e['depth_path'] for row in manifest['rows'] for e in row['endpoints']})
                    manifest['engineering_deviations'].append('Storage-fitted contiguous prefix; no dropped/reordered pairs; original draw and sampler state retained')
                    atomic_json(out/'sample_manifest.json', manifest)
                    manifest, manifest_sha = json_sha(out/'sample_manifest.json')
                    histogram = {}
                    for row in manifest['rows']: histogram[row['scene']] = histogram.get(row['scene'], 0)+1
                    record.update(source_draw_manifest_path=str(out/'source_draw_manifest.json'),
                        source_draw_manifest_sha256=source_draw_sha,
                        sampling_state_scope='original source draw; not model/data augmentation RNG',
                        prepared_pairs=accepted*8, prepared_batches=accepted,
                        unique_required_images=len(manifest['required_images']),
                        unique_required_depths=len(manifest['required_depths']),
                        unique_prepared_unordered_pairs=len({(r['scene'], *sorted(r['image_indices'])) for r in manifest['rows']}),
                        selected_scene_count=len(histogram), selected_scene_pair_histogram=histogram,
                        manifest_bytes=(out/'sample_manifest.json').stat().st_size,
                        manifest_sha256=manifest_sha)
                    record['recipe']['engineering_deviations'] = manifest['engineering_deviations']
                    save()
                check(selected+20*2**20)
                archive_path = RGB_ARCHIVE
                index_path = Path(self.base['rgb_source_snapshot']['index_path'])
                if (not archive_path.is_file() or archive_path.stat().st_size != rgb['bytes']
                        or not index_path.is_file()):
                    raise FileNotFoundError(
                        f'Offline RGB archive/index unavailable or size-mismatched: '
                        f'{archive_path} / {index_path}')
                # Data preparation has completed. Rehash and hardlink exact v20
                # bodies only; never decompress or download a missing endpoint.
                record['expanded_cache'] = self.expanded_receipt
                supply_window(manifest, manifest_sha, db, {}, out/'native_data',
                    acquisition, save_acquisition, check,
                    retained_roots=(self.expanded_data,), require_retained=True)
                record['offline_rgb'] = dict(archive_path=str(archive_path),
                    index_path=str(index_path), archive_bytes=archive_path.stat().st_size,
                    archive_sha256=self.rgb_state['archive_sha256'],
                    download_state_sha256=self.rgb_state_sha,
                    repair_manifest_path=str(RGB_REPAIR), repair_manifest_sha256=RGB_REPAIR_SHA,
                    integrity_scope='original archive SHA record plus verified local segment overlay and per-endpoint catalog SHA; no whole-archive source SHA claim',
                    network_requests=0, network_body_bytes=0)
            acquisition_sha = json_sha(out/'acquisition.json')[1]
            record.update(status='completed', elapsed_seconds=time.monotonic()-began)
            save()
            return dict(manifest_path=str(out/'sample_manifest.json'), manifest_sha256=manifest_sha,
                acquisition_path=str(out/'acquisition.json'), acquisition_sha256=acquisition_sha,
                root=str(out), seconds=record['elapsed_seconds'])
        except Exception as exc:
            record.update(status='failed', error_type=type(exc).__name__, error=str(exc),
                          traceback=traceback.format_exc())
            save(); raise


def prune_own_checkpoints(matrix, state):
    """Keep latest two per owner; current journal references always protected."""
    protected = {row['checkpoint']['path'] for row in state['cells'].values()}
    protected.add(state['data_checkpoint']['path'])
    removed = []
    for store in ('gpu0', 'gpu1', 'data'):
        grouped = {}
        for path in (matrix/store).iterdir():
            if path.is_symlink() or not path.is_file() or path.suffix != '.pt':
                continue
            key = path.name.split('-long-', 1)[0]
            grouped.setdefault(key, []).append(path)
        for paths in grouped.values():
            paths.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
            for path in paths[2:]:
                if str(path) not in protected:
                    removed.append(dict(path=str(path), bytes=path.stat().st_size))
                    path.unlink()
    return removed


def allocation_deadlines(ready_monotonic,ready_utc):
    """Twenty-three hours from READY, plus bounded final window/checkpoint reserve."""
    return (ready_monotonic+82800,ready_monotonic+83700,
            (ready_utc+dt.timedelta(seconds=82800)).isoformat())


def run(commit, run_id, pack_path, pack_sha, resume_result=str(RESUME_RESULT), resume_sha=RESUME_SHA,
        reserve_actor_placement=False, verify_failed_rgb=False, bounded_profile=None, gpu_groups=None,
        operator_profile_batches=0, input_prepare_ab=False, selected_input_variant="baseline", long_training_seconds=82800):
    import ray
    from ray_cv_owned_source import deploy
    if bounded_profile is not None:
        if (set(bounded_profile) not in ({'max_new_batches', 'wall_seconds'}, {'max_new_batches', 'wall_seconds', 'setup_wall_seconds'})
                or (bounded_profile['max_new_batches'], operator_profile_batches) not in ((17,0),(17,2),(3,1),(3,2)) or bounded_profile['wall_seconds'] != 1800):
            raise ValueError('Approved profile requires bounded reviewed batches/1800s')
    if (type(operator_profile_batches) is not int or operator_profile_batches not in (0,1,2)
            or operator_profile_batches and bounded_profile is None):
        raise ValueError('Operator tracing requires bounded operator diagnostics')
    if bounded_profile is not None or input_prepare_ab or operator_profile_batches or long_training_seconds!=82800 or selected_input_variant not in ('baseline','candidate'):
        raise ValueError('This source is scoped to one approved23h normal training allocation')
    setup_seconds = 3600
    if type(input_prepare_ab) is not bool or (input_prepare_ab and (not bounded_profile or bounded_profile['max_new_batches'] != 17 or operator_profile_batches != 0)):
        raise ValueError('Input A/B requires exactly17bounded all16 batches without operator profiler')
    if bounded_profile and setup_seconds and (setup_seconds != 3600 or (not input_prepare_ab and (bounded_profile['max_new_batches'] != 3 or operator_profile_batches != 2))):
        raise ValueError('Separate setup budget approved only for two-batch retry')
    measurement_seconds = bounded_profile['wall_seconds'] if bounded_profile else MAX_SECONDS
    run_seconds = setup_seconds+measurement_seconds+900
    began = time.monotonic(); deadline = began+(setup_seconds or run_seconds)
    cold_stages = {}; cold_tick = [began]
    def cold_stage(name):
        now = time.monotonic(); cold_stages[name] = now-cold_tick[0]; cold_tick[0] = now
    out = RESULTS/run_id; out.mkdir(exist_ok=False)
    (out/'training.jsonl').touch(exist_ok=False)
    actors = []; producer_actor = None; supplier_actor = None; journal = None; placement = None
    record = dict(schema='shared-native16-official-gt-long-v1', run_id=run_id,
        source_commit=commit, status='starting', seed=53, batch_pairs=8,
        input_hw=[768, 1024], started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        target_updates_per_trainable_cell=250000, target_exposures_per_cell=2000000,
        accuracy_measured=False, official_lg_training_reproduction=False,
        initialization='resume committed model/data state; historical checkpoints retained',
        data_access='completed verified v20 RGB/depth cache; retained archives for provenance',
        budget=dict(total_seconds=run_seconds, gpu_count=2, cpu_count=6,
            platform_cpu_count_including_head=9,
            startup_batches=STARTUP_BATCHES, supply_batches=SUPPLY_BATCHES,
            output_bytes=2*2**30, active_supply_window_bytes=2*2**30,
            cumulative_network_bytes=NETWORK_CAP, reserve_bytes=RESERVE),
        training_log_path=str(out/'training.jsonl'), completed_windows=[],
        setup_budget_seconds=setup_seconds,measurement_budget_seconds=measurement_seconds,
        latest_batch_receipts=[], cleanup_errors=[], generated_files_reclaimed=[])
    record['operator_profile_batches']=operator_profile_batches
    record['input_prepare_ab']=input_prepare_ab

    def save():
        from shared_window_journal import atomic_json
        record['elapsed_seconds'] = time.monotonic()-began
        atomic_json(out/'result.json', record)

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError('Training allocation wall budget reached')
        if shutil.disk_usage(out).free < RESERVE:
            raise MemoryError('Shared5GiB reserve reached')
        log = out/'training.jsonl'
        if log.exists() and log.stat().st_size > 2*2**30:
            raise MemoryError('Persistent training log2GiB allocation reached')

    def get(ref):
        check(); return ray.get(ref, timeout=max(1, deadline-time.monotonic()))

    try:
        check()
        if verify_failed_rgb:
            # This is the actual failing endpoint, checked as part of startup;
            # no new sampling, HTTP fallback or broad qualification run.
            from completed_training_cache import load_completed_training_cache
            from tiny_staged_manifest import load_pinned_json
            full = load_pinned_json(FULL_RESULT, FULL_SHA, RESULTS)
            name = 'Undistorted_SfM/0493/images/3966429870_49550872b6_o.jpg'
            cache, cache_receipt = load_completed_training_cache(RESULTS, full['catalog_sha256'])
            with sqlite3.connect(Path(full['catalog_path']).as_uri()+'?mode=ro&immutable=1', uri=True) as db:
                size, expected = db.execute(
                    'SELECT bytes,sha256 FROM content WHERE path=?', (name,)).fetchone()
            body = cache/name
            if body.is_symlink() or not body.is_file() or body.stat().st_size != size:
                raise FileNotFoundError('Completed cache startup endpoint unavailable: '+name)
            with body.open('rb') as handle:
                actual = hashlib.file_digest(handle, 'sha256').hexdigest()
            record['rgb_reader_check'] = dict(endpoint=name, reader='completed v20 cache body',
                expected_sha256=expected, actual_sha256=actual, network_body_bytes=0,
                completed_cache=cache_receipt, compressed_fallback_allowed=False)
            save()
            print('SHARED_LONG_RGB_READER='+json.dumps(record['rgb_reader_check']), flush=True)
            if actual != expected:
                raise ValueError('Verified local RGB overlay differs from catalog; retain common checkpoint')
        record['source_sync'] = deploy(out/'source-modules', commit, pack_path,
                                       pack_sha, MODULES, check, reserve_gib=5)
        snapshot = record['source_sync']['snapshot']; save()
        sys.path[:0] = [str(G2L/'third_party/RoMa'), str(G2L/'third_party/accelerated_features')]
        from tiny_staged_manifest import load_pinned_json, verify_acquired_files
        from shared_window_plan import matrix_specs, canonical_sha, validate_groups
        from shared_window_native_data import DATA_PROTOCOL
        from shared_window_gluefactory_gt import gf_lg_recipe, gf_actor_class, GT_POLICY
        from shared_window_native_tiny import native_tiny_recipe
        from shared_window_checkpoints import TorchCheckpointStore
        from shared_window_training_journal import TrainingWindowJournal
        from shared_window_data_worker import ray_data_actor_class, RayDataProxy
        from shared_window_controller import SharedTrainingController, RayWorkerProxy
        first = load_pinned_json(MANIFEST_ROOT/'sample_manifest.json', MANIFEST_SHA, RESULTS)
        acquisition = load_pinned_json(MANIFEST_ROOT/'acquisition.json', ACQUISITION_SHA, RESULTS)
        if bounded_profile or resume_result is not None:
            # Fixed startup JSON identity is already verified; real consumed bodies
            # are checked from v20 below. Do not rehash the obsolete first800 window.
            from completed_training_cache import load_completed_training_cache
            data_root, record['completed_cache'] = load_completed_training_cache(RESULTS,
                '835f0e59ce268044e49e92d9c7e0d33c785d77668ea6b62a601c3dc7dd64d586')
        else:
            data_root = verify_acquired_files(acquisition, first, MANIFEST_SHA, RESULTS, check)
        origin = load_pinned_json(ORIGIN, ORIGIN_SHA, RESULTS)
        metadata = (Path(origin['source_sync']['snapshot']).parent/'native_data/prep_scene_info').resolve()
        metadata_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in metadata.iterdir() if p.is_file()}
        native = out/'native_data'; native.mkdir()
        (native/'prep_scene_info').symlink_to(metadata, target_is_directory=True)
        for marker in ('Undistorted_SfM', 'phoenix'):
            (native/marker).symlink_to(data_root/marker, target_is_directory=True)
        specs = matrix_specs()
        recipe = dict(schema='shared-native16-gluefactory-gt-long-v3', seed=53,
            data=DATA_PROTOCOL, cells={s['cell_id']:(gf_lg_recipe if s['arm'].startswith('lg_')
                else native_tiny_recipe)(s['arm'], s['feature_state']) for s in specs},
            progress_scope='fresh16 shared step0; official public LG GT; Tiny native RobustLosses')
        recipe_sha = canonical_sha(recipe)
        resumed = None; start_batch = 0; data_state = None
        if resume_result is not None:
            resumed = load_pinned_json(Path(resume_result), resume_sha, RESULTS)
            # New allocations retain the last common generation separately
            # from a possibly interrupted window. Restore that settled state;
            # uncommitted computations may be repeated, committed progress is not.
            previous = resumed.get('last_common_journal', resumed['journal'])
            start_batch = previous['next_batch_index']
            active = previous['active_window']
            # v6 committed110 with no active window. An unconsumed supply plan
            # can also be regenerated from the jointly saved data RNG.
            unconsumed = active is not None and not (
                active.get('completed_cells') or active.get('input_identities')
                or active.get('data_endpoint_checkpoint'))
            if (resumed['recipe_sha256'] != recipe_sha or resumed['recipe'] != recipe
                    or (active is not None and not unconsumed)
                    or not 0 < start_batch < 250000
                    or set(previous['cells']) != {s['cell_id'] for s in specs}
                    or any(previous['cells'][s['cell_id']]['updates'] !=
                           (start_batch if s['trainable'] else 0) for s in specs)):
                raise ValueError('Resume requires settled same-GT all16 model/data progress')
            old_matrix = Path(resume_result).parent/'matrix'
            old_data = TorchCheckpointStore(old_matrix/'data', source_commit=resumed['source_commit'],
                recipe_sha256=recipe_sha, max_total_bytes=32*2**20,
                max_checkpoint_bytes=2**20, min_free_bytes=RESERVE)
            data_state = old_data.load(previous['data_checkpoint'], owner='data_stream',
                                      kind='data', progress=start_batch)
            record.update(initialization='resume exact retained same-GT model/optimizer/data RNG',
                resume_result=str(resume_result), resume_result_sha256=resume_sha,
                start_batch_index=start_batch)
        record.update(recipe=recipe, recipe_sha256=recipe_sha, lg_gt_policy=GT_POLICY,
                      native_metadata_path=str(metadata))
        cold_stage('source_required_inputs_and_resume_data_checkpoint')
        target_batch = min(250000, start_batch+bounded_profile['max_new_batches']) if bounded_profile else 250000
        record['bounded_profile'] = bounded_profile
        record['stop_at_batch_index'] = target_batch
        groups = [[s['cell_id'] for s in specs if s['arm'].startswith('lg_')],
                  [s['cell_id'] for s in specs if s['arm'].startswith('tiny_')]]
        if gpu_groups is not None:
            # User authorizes measured v29 groups for this23h continuation.
            groups = copy.deepcopy(gpu_groups)
        validate_groups(groups); record['groups'] = groups
        matrix = out/'matrix'; matrix.mkdir()
        for name in ('gpu0', 'gpu1', 'data'): (matrix/name).mkdir()
        data_store = TorchCheckpointStore(matrix/'data', source_commit=commit,
            recipe_sha256=recipe_sha, max_total_bytes=32*2**20,
            max_checkpoint_bytes=2**20, min_free_bytes=RESERVE)
        journal = TrainingWindowJournal(matrix, recipe_sha,
            protocol_sha256=canonical_sha(DATA_PROTOCOL),
            pool_sha256=canonical_sha(first['pool_order_and_identity']),
            data_loader=lambda ref, step: data_store.load(ref, owner='data_stream', kind='data', progress=step))
        env = dict(PYTHONHASHSEED='53', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2',
            WANDB_MODE='disabled', WANDB_SILENT='true', PYTHONPATH=str(Path(snapshot)/'scripts')+
            ':'+str(G2L/'third_party/RoMa')+':'+str(G2L/'third_party/accelerated_features'))
        options = dict(runtime_env={'env_vars':env})
        # The relay reserves one CPU for its driver. Place both data actors on
        # the other four-CPU GPU node, leaving two CPUs beside each GPU.
        # Keep the model actors' existing CPU/thread allocation and recipe.
        gpu_options = [options, options]
        data_options = options
        if reserve_actor_placement:
            from ray.util.placement_group import placement_group
            from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
            bundles = [{'CPU': 4, 'GPU': 1}, {'CPU': 2, 'GPU': 1}]
            placement = placement_group(bundles, strategy='STRICT_SPREAD')
            get(placement.ready())
            def placed(index):
                return dict(options, scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=placement, placement_group_bundle_index=index))
            data_options = placed(0)
            gpu_options = [placed(0), placed(1)]
            record['actor_placement'] = dict(strategy='STRICT_SPREAD', bundles=bundles,
                data_bundle_index=0, gpu_bundle_indices=[0, 1],
                cpus_per_gpu_actor=2, supplier_cpus=1, producer_cpus=1, driver_cpus=1)
            save()
        cold_stage('journal_setup_and_placement_wait')
        supplier_root = out/'supply'; supplier_root.mkdir()
        # Two CPU actors must not fill all4 CPUs of the first GPU worker node.
        # One logical CPU each leaves2 for its trainer; OMP still uses2 threads.
        supplier_cls = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0)(WindowSupplier)
        supplier_actor = supplier_cls.options(**data_options).remote(str(supplier_root), commit,
            time.time()+run_seconds, str(metadata), first['pool_order_and_identity'])
        # Start real retained training as soon as one official batch is ready;
        # larger all-file windows otherwise leave both trainers idle for hours.
        upcoming = supplier_actor.acquire.remote(start_batch if resumed is not None else 100,
            bounded_profile['max_new_batches'] if bounded_profile else STARTUP_BATCHES)
        current_sha = MANIFEST_SHA; active_supply = None; manifest_end = 100
        if resumed is not None:
            supplied = get(upcoming)
            first = load_pinned_json(supplied['manifest_path'], supplied['manifest_sha256'], RESULTS)
            acquired = load_pinned_json(supplied['acquisition_path'], supplied['acquisition_sha256'], RESULTS)
            data_root = verify_acquired_files(acquired, first, supplied['manifest_sha256'], RESULTS, check)
            for marker in ('Undistorted_SfM', 'phoenix'):
                (native/marker).unlink()
                (native/marker).symlink_to(data_root/marker, target_is_directory=True)
            current_sha = supplied['manifest_sha256']; active_supply = supplied['root']
            manifest_end = start_batch+first['prepared_updates']
            if bounded_profile:
                if manifest_end != target_batch:
                    raise MemoryError('Approved bounded cache window does not fit existing2GiB window cap')
                # Release sampler dataset/weights and runtime before GPU construction.
                record['prepared_cache_window'] = supplied
                ray.kill(supplier_actor, no_restart=True); supplier_actor = None
                upcoming = None
                record['memory_layout_change'] = 'All selected bounded cache batches prepared before models; supplier actor terminated, no decompressor or extraction co-resident with training'
            else:
                upcoming = (supplier_actor.acquire.remote(manifest_end,
                    min(SUPPLY_BATCHES, 250000-manifest_end)) if manifest_end < 250000 else None)
        cold_stage('completed_cache_supply_and_selected_body_verification')
        producer_actor = ray_data_actor_class().options(num_cpus=1, **data_options).remote(dict(repo=snapshot,
            source_commit=commit, recipe_sha256=recipe_sha, native_root=str(native), manifest=first,
            manifest_sha256=current_sha, metadata_hashes=metadata_hashes,
            checkpoint_root=str(matrix/'data'), start_batch_index=start_batch, saved_data_state=data_state,
            max_host_tensor_bytes=512*2**20, max_batch_tensor_bytes=256*2**20,
            max_host_rss_bytes=4*2**30, min_shared_free_bytes=RESERVE,
            max_wall_seconds=run_seconds, generation='long', expected_input_sha256={}))
        producer = RayDataProxy(producer_actor, deadline=deadline)
        initial_data = get(producer_actor.save_data.remote('initial'))
        cold_stage('native_decoder_init_and_initial_data_checkpoint')
        gpu_cls = gf_actor_class()
        for side, cells in enumerate(groups):
            actors.append(gpu_cls.options(**gpu_options[side]).remote(dict(cell_ids=cells, g2l_root=str(G2L),
                repo=snapshot, source_commit=commit, recipe_sha256=recipe_sha,
                checkpoint_root=str(matrix/f'gpu{side}'), max_checkpoint_bytes=64*2**20,
                max_store_bytes=768*2**20, min_shared_free_bytes=RESERVE,
                max_host_rss_bytes=10*2**30, max_gpu_allocated_bytes=30*2**30,
                min_gpu_free_bytes=2**30, cache_bytes=2**30, feature_bytes=512*2**20,
                max_wall_seconds=run_seconds, max_updates_this_run=bounded_profile['max_new_batches'] if bounded_profile else 250000,
                generation='long', telemetry=True,
                operator_profile_batches=operator_profile_batches, input_prepare_ab=input_prepare_ab, selected_input_variant=selected_input_variant)))
        refs = {}
        if resumed is None:
            for item in get([a.initial_checkpoints.remote() for a in actors]): refs.update(item)
        else:
            for side, (actor, cells) in enumerate(zip(actors, groups)):
                # A cell may move GPUs. Its retained checkpoint still belongs
                # to the ORIGINAL exact store, independent of new placement.
                for old_side in range(2):
                    old_root = old_matrix/f'gpu{old_side}'
                    rows = {c: previous['cells'][c] for c in cells
                            if Path(previous['cells'][c]['checkpoint']['path']).parent == old_root}
                    if rows:
                        refs.update(get(actor.import_progress.remote(
                            rows, resumed['source_commit'], str(old_root))))
                if not set(cells) <= set(refs):
                    raise ValueError('Checkpoint outside retained exact GPU stores')
        cold_stage('gpu_model_initialization_and_import17_checkpoints')
        journal.initialize(refs, initial_data, start_batch_index=start_batch)
        record['journal'] = journal.load()
        record['last_common_journal'] = copy.deepcopy(record['journal'])
        record.update(status='training', cold_start_seconds=time.monotonic()-began, cold_stage_wall_seconds=cold_stages)
        if setup_seconds:
            # Only after ready: grant the complete measurement/save allowance.
            check()
            ready_mono=time.monotonic();ready_utc=dt.datetime.now(dt.timezone.utc)
            training_end,deadline,planned_stop=allocation_deadlines(ready_mono,ready_utc)
            record.update(training_started_at_utc=ready_utc.isoformat(),
                planned_training_stop_at_utc=planned_stop,
                checkpoint_shutdown_reserve_seconds=900,selected_input_variant=selected_input_variant)
            producer.deadline = deadline
            record['measurement_started_elapsed_seconds'] = time.monotonic()-began
        save(); print('SHARED_LONG_READY='+json.dumps(dict(cells=16, trainable=15,
            cold_start_seconds=record['cold_start_seconds'], official_gt=True)), flush=True)

        class LoggedTraining(SharedTrainingController):
            def after_batch(self, row):
                row['input_prepare_variant']=selected_input_variant
                if input_prepare_ab:
                    offset=row['batch_index']-start_batch
                    row['input_prepare_variant']='warmup' if offset==0 else ('baseline' if offset%2 else 'candidate')
                if operator_profile_batches:
                    row['operator_instrumented']=start_batch+1<=row['batch_index']<=start_batch+operator_profile_batches
                with (out/'training.jsonl').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                    handle.flush()
                    os.fsync(handle.fileno())
                record['latest_batch_receipts'].append(row)
                record['latest_batch_receipts'] = record['latest_batch_receipts'][-50:]
                record['last_consumed_batch'] = row['batch_index']
                if (row['batch_index']+1)%10 == 0:
                    save(); print('SHARED_LONG_PROGRESS='+json.dumps(dict(
                        consumed_batches=row['batch_index']+1,
                        committed_batches=journal.load()['next_batch_index'],
                        elapsed_seconds=time.monotonic()-began,
                        losses={c:r.get('loss') for g in row['workers'] for c,r in g.items()})), flush=True)

        controller = LoggedTraining(journal, producer,
            [RayWorkerProxy(a, deadline=deadline) for a in actors], groups, prefetch_batches=1)
        while journal.load()['next_batch_index'] < target_batch:
            check()
            start = journal.load()['next_batch_index']
            if time.monotonic() >= training_end:
                record['stop_reason'] = 'Completed82800s training budget afterREADY; final joint checkpoint retained'
                break
            if start == manifest_end:
                wait = time.monotonic(); supplied = get(upcoming)
                supplied_manifest = load_pinned_json(supplied['manifest_path'], supplied['manifest_sha256'], RESULTS)
                supplied_acquisition = load_pinned_json(supplied['acquisition_path'], supplied['acquisition_sha256'], RESULTS)
                next_root = verify_acquired_files(supplied_acquisition, supplied_manifest,
                    supplied['manifest_sha256'], RESULTS, check)
                get(producer_actor.switch_window.remote(supplied_manifest, supplied['manifest_sha256'], str(next_root)))
                record['last_supply_wait_seconds'] = time.monotonic()-wait
                # No consumer retains old file bodies after this joint commit.
                if active_supply is not None:
                    obsolete = Path(active_supply)/'native_data'
                    if obsolete.parent.parent != supplier_root or obsolete.is_symlink():
                        raise ValueError('Cleanup target is not this run\'s generated window')
                    # Keep all manifests/acquisition/SHA evidence; reclaim only new temporary bodies.
                    metadata_link = obsolete/'prep_scene_info'
                    if metadata_link.is_symlink(): metadata_link.unlink()
                    shutil.rmtree(obsolete)
                    record['generated_files_reclaimed'].append(dict(path=str(obsolete), kind='consumed temporary window bodies'))
                active_supply = supplied['root']
                manifest_end = start+supplied_manifest['prepared_updates']
                upcoming = supplier_actor.acquire.remote(manifest_end, min(SUPPLY_BATCHES, 250000-manifest_end)) if manifest_end < 250000 else None
            if time.monotonic() >= training_end:
                record['stop_reason']='Completed82800s training budget afterREADY during supply wait; last joint checkpoint retained'
                break
            count = min(1 if bounded_profile and start == start_batch else 8 if bounded_profile else 50,
                        manifest_end-start, target_batch-start)
            outcome = controller.run_window(get(producer_actor.plan.remote(count)))
            state = journal.load()
            record['journal'] = state
            record['last_common_journal'] = copy.deepcopy(state)
            record['completed_windows'].append(dict(start=start, end=state['next_batch_index'],
                seconds=outcome['window_wall_seconds'], checkpoint_seconds=outcome['checkpoint_and_commit_wall_seconds']))
            record['generated_files_reclaimed'].extend(prune_own_checkpoints(matrix, state))
            save(); print('SHARED_LONG_COMMIT='+json.dumps(dict(
                committed_batches=state['next_batch_index'], checkpoints=16)), flush=True)
        record.update(status=('completed_bounded_training_profile' if bounded_profile
            and journal.load()['next_batch_index'] == target_batch else 'partial_bounded_training_profile'
            if bounded_profile else 'completed_long_training_allocation'), journal=journal.load(),
            full_training_target_reached=journal.load()['next_batch_index']==250000,
            profiles=get([a.profile.remote(stop_telemetry=True) for a in actors]),
            producer_profile=get(producer_actor.profile.remote()),
            training_period_elapsed_seconds=time.monotonic()-began-record.get('measurement_started_elapsed_seconds',0))
    except Exception as exc:
        record.update(status='failed_long_training_allocation', error_type=type(exc).__name__,
                      error=str(exc), traceback=traceback.format_exc())
        if journal is not None:
            try: record['journal'] = journal.load()
            except Exception: pass
        record['cold_stage_wall_seconds'] = cold_stages
        record['failure_profiles'] = []
        if producer_actor is not None:
            try: record['failure_producer_profile'] = ray.get(producer_actor.profile.remote(), timeout=10)
            except Exception as profile_error: record['failure_producer_profile_error'] = type(profile_error).__name__
        for a in actors:
            try: record['failure_profiles'].append(ray.get(a.profile.remote(stop_telemetry=True), timeout=10))
            except Exception: pass
    finally:
        for a in [*actors, producer_actor, supplier_actor]:
            if a is not None:
                try: ray.kill(a, no_restart=True)
                except Exception as exc: record['cleanup_errors'].append(type(exc).__name__)
        if placement is not None:
            try:
                from ray.util.placement_group import remove_placement_group
                remove_placement_group(placement)
            except Exception as exc: record['cleanup_errors'].append(type(exc).__name__)
        record.update(ended_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save()
    raw = (out/'result.json').read_bytes()
    return dict(record=record, artifact=dict(path=str(out/'result.json'), bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(), serialization='sorted-pretty-json-v1'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('commit', 'run-id', 'source-sha256', 'helper-sha256', 'pack-sha256'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--resume-result', default=str(RESUME_RESULT),
        help='Pinned prior result with the complete model/data journal; defaults to v6 step110')
    parser.add_argument('--resume-sha256', default=RESUME_SHA,
        help='Exact SHA256 of the prior result; pass with --resume-result for later allocations')
    args = parser.parse_args()
    for path, sha in ((Path(__file__), args.source_sha256),
                      (Path(__file__).with_name('ray_cv_owned_source.py'), args.helper_sha256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('Submitted bootstrap changed')
    import ray
    from ray_cv_real_smoke import RUNTIME
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    runtime = copy.deepcopy(RUNTIME)
    runtime['pip']['packages'].append('indexed_gzip==1.10.3')
    runtime['env_vars'] = dict(PYTHONHASHSEED='53', CUBLAS_WORKSPACE_CONFIG=':4096:8',
        OMP_NUM_THREADS='2', WANDB_MODE='disabled', WANDB_SILENT='true',
        PYTHONPATH='scripts:'+str(G2L/'third_party/RoMa')+':'+str(G2L/'third_party/accelerated_features'))
    ray.init(address='auto', ignore_reinit_error=True)
    heads = [n for n in ray.nodes() if n.get('Alive') and n['Resources'].get('GPU', 0)==0
             and n['Resources'].get('CPU', 0)==0]
    try:
        task = ray.remote(num_cpus=0, num_gpus=0, max_retries=0, runtime_env=runtime)(run)
        result = ray.get(task.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
            heads[0]['NodeID'], soft=False)).remote(args.commit, args.run_id,
            str(Path('source.pack').resolve()), args.pack_sha256,
            args.resume_result, args.resume_sha256), timeout=MAX_SECONDS+5400)
        print('SHARED_LONG_ARTIFACT='+json.dumps(result['artifact']), flush=True)
        print('SHARED_LONG_RESULT='+json.dumps(result['record'], ensure_ascii=False), flush=True)
        if result['record']['status'] != 'completed_long_training_allocation':
            raise SystemExit(1)
    finally:
        ray.shutdown()


if __name__ == '__main__':
    main()
