"""Persistent supplier compatible with the pinned original LG manifest and acquisition protocol.

No original source files are edited; all endpoint SHA checks remain in the
original shared_window_supply.supply_window implementation.
"""
import datetime as dt
import hashlib
import json
import resource
import shutil
import sqlite3
import time
import traceback
from pathlib import Path
from contextlib import ExitStack

def json_sha(path):
    raw=Path(path).read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()

class OrderedSamplerBlocks:
    """Keep exact original RNG sequence; cache only compact indices/state."""
    def __init__(self,draw,state,block_size,entry_count):
        self.draw=draw; self.state=state
        self.block_size=block_size; self.entry_count=entry_count
        self.blocks=[]; self.states=[]
    def window(self,start,updates,budget=lambda:None):
        if type(start) is not int or type(updates) is not int or not 0<=start<250000 or not 1<=updates<=1000 or start+updates>250000:
            raise ValueError('Invalid sampling window')
        first,last=start*8,(start+updates)*8
        first_block,end_block=first//self.block_size,(last-1)//self.block_size
        while len(self.blocks)<=end_block:
            budget()
            indices=self.draw()
            if (len(indices)!=self.block_size or len(set(indices))!=self.block_size
                    or any(type(i) is not int or not 0<=i<self.entry_count for i in indices)):
                raise ValueError('Original sampler block invariant changed')
            self.blocks.append(indices)
            self.states.append(self.state())
        blocks={}; positions=[]
        for number in range(first_block,end_block+1):
            indices=self.blocks[number]
            blocks[str(number)]=indices
            lo,hi=max(first,number*self.block_size),min(last,(number+1)*self.block_size)
            positions.extend((position,indices[position-number*self.block_size]) for position in range(lo,hi))
        return positions,blocks,self.states[end_block]

class PersistentManifestSampler:
    def __init__(self,expected_pools):
        self.expected_pools=expected_pools
        self.dataset=None

    def initialize(self, archive, prepared_metadata, budget):
        import numpy as np
        import torch
        from romatch.datasets.megadepth import MegadepthBuilder
        from ray_cv_official_tiny import ARCHIVE_SHA, EXCLUDE
        torch.set_num_threads(2)
        np.random.seed(53)
        torch.manual_seed(53)
        if archive.stat().st_size != 899297280:
            raise ValueError('Pinned official archive size mismatch')
        with archive.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != ARCHIVE_SHA:
                raise ValueError('Pinned official archive SHA-256 mismatch')
        metadata=Path(prepared_metadata).resolve(strict=True)
        metadata_hashes={}
        for target in metadata.iterdir():
            budget()
            if target.is_symlink() or not target.is_file() or target.suffix!='.npy':
                raise ValueError('Prepared metadata must contain regular scene files')
            with target.open('rb') as handle:
                metadata_hashes[target.name]=hashlib.file_digest(handle,'sha256').hexdigest()
        # Original MegadepthBuilder expects prep_scene_info under its native root.
        # Use the first run-owned window's native root, not any original data path.
        mega=MegadepthBuilder(str(self.native_root),loftr_ignore=True,imc21_ignore=True)
        common=dict(split='train_loftr',shake_t=32,use_horizontal_flip_aug=True,
                    rot_prob=0,ht=768,wt=1024,normalize=False)
        pools=mega.build_scenes(min_overlap=.01,**common)+mega.build_scenes(min_overlap=.35,**common)
        dataset=torch.utils.data.ConcatDataset(pools)
        names={scene.scene_name.split('_')[0] for scene in pools}
        if len(names)!=169 or names & EXCLUDE or len(dataset)!=9903321:
            raise ValueError('Official pool universe changed')
        weights=mega.weight_scenes(dataset,alpha=.75)
        if len(weights)!=len(dataset) or not bool(torch.isfinite(weights).all()) or not bool((weights>0).all()):
            raise ValueError('Invalid official scene weights')
        pool_rows=[{'name':scene.scene_name,'entries':len(scene),
            'pair_array_sha256':hashlib.sha256(np.asarray(scene.pairs).tobytes()).hexdigest(),
            'metadata_sha256':metadata_hashes[scene.scene_name.split('_')[0]+'.npy']} for scene in pools]
        if pool_rows!=self.expected_pools:raise ValueError('Official data pool changed')
        self.dataset=dataset
        self.names=names
        self.pool_rows=pool_rows
        self.weights=weights
        self.numpy_after_pool_cap=np.random.get_state()
        self.generator=torch.Generator().manual_seed(53)
        self.blocks=OrderedSamplerBlocks(lambda:list(torch.utils.data.WeightedRandomSampler(
            self.weights,num_samples=25000,replacement=False,generator=self.generator)),
            lambda:self.generator.get_state().clone(),25000,9903321)

    def sample(self, archive, out, record, save, budget, start_update=0, prepared_updates=100,
               prepared_metadata=None):
        import numpy as np
        import torch
        from ray_cv_official_tiny import ARCHIVE_SHA, ROMA_PIN, locate_sample, relative_path
        if prepared_metadata is None:raise ValueError('Persistent supplier requires qualified metadata')
        native_root=out/'native_data'
        native_root.mkdir(parents=True,exist_ok=True)
        (native_root/'prep_scene_info').symlink_to(Path(prepared_metadata).resolve(strict=True),target_is_directory=True)
        cold=self.dataset is None
        tick=time.monotonic()
        if cold:
            self.native_root=native_root
            self.initialize(archive,prepared_metadata,budget)
        record['supplier_v2_init_seconds']=time.monotonic()-tick
        record['supplier_v2_cold']=cold
        dataset,names,pool_rows=self.dataset,self.names,self.pool_rows
        tick=time.monotonic()
        before=len(self.blocks.blocks)
        positions,blocks,generator_after=self.blocks.window(start_update,prepared_updates,budget)
        record['supplier_v2_sampling_seconds']=time.monotonic()-tick
        record['supplier_v2_new_blocks']=len(self.blocks.blocks)-before
        budget()
        tick=time.monotonic()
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
        torch.save({'generator_after_last_prepared_block': generator_after,
                    'numpy_after_pool_cap': self.numpy_after_pool_cap, 'sampling_blocks': blocks,
                    'start_update': start_update, 'prepared_updates': prepared_updates,
                    'pool_order_and_identity': pool_rows}, out/'sampling_state.pt')
        budget()
        record.update(status='completed_official_sample_manifest', data_ready=False,
                      metadata_archive_sha256=ARCHIVE_SHA, training_scenes=len(names),
                      dataset_pool_count=len(pool_rows), data_entries_after_native_cap=len(dataset),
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
        record['supplier_v2_manifest_rows_seconds']=time.monotonic()-tick
        save()

def persistent_supplier_class(original_class):
    """Factory to preserve original actor configuration and constructor checks."""
    class PersistentWindowSupplier(original_class):
        def __init__(self,root,commit,deadline_unix,metadata,first_pools,overrides):
            import ray_cv_shared_long as original
            for name,value in overrides.items():
                if not hasattr(original,name):raise ValueError('Unknown original supplier constant '+name)
                setattr(original,name,value)
            super().__init__(root,commit,deadline_unix,metadata,first_pools)
            self.sampler=PersistentManifestSampler(first_pools)
            self.memory_windows=0

        def acquire(self, start, updates=50):
            from shared_window_journal import atomic_json
            import ray_cv_shared_long as original
            RESERVE=original.RESERVE
            RGB_ARCHIVE=original.RGB_ARCHIVE
            RGB_STATE=original.RGB_STATE
            RGB_REPAIR=original.RGB_REPAIR
            RGB_REPAIR_SHA=original.RGB_REPAIR_SHA
            from shared_window_supply import supply_window
            import audit_tiny_depth_complete_archive as depth
            out = self.root/f'window-{start:06d}'
            out.mkdir(exist_ok=False)
            record = dict(source_commit=self.commit, recipe={}, status='starting', start_update=start,
                          started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
            acquisition = {}; began = time.monotonic(); last = [0.]
            saved_count=[-1]
            record['supplier_version']='persistent-v2'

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
                count=len(acquisition.get('files',[]))
                complete=acquisition.get('status')=='completed_endpoint_acquisition_content_read_checks'
                if not complete and count!=0 and count-saved_count[0]<64:
                    return
                saved_count[0]=count
                atomic_json(out/'acquisition.json', acquisition)
                record['files'] = len(acquisition.get('files', []))
                record['elapsed_seconds'] = time.monotonic()-began
                save()
                if time.monotonic()-last[0] > 30:
                    last[0] = time.monotonic()
                    print('SHARED_LONG_SUPPLY='+json.dumps(dict(start=start,
                        files=record['files'], seconds=record['elapsed_seconds'])), flush=True)

            try:
                check()
                self.sampler.sample(depth.METADATA, out, record, save, check_read,
                                start_update=start, prepared_updates=updates,
                                prepared_metadata=self.metadata)
                check()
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
                    # Full scan before and after materialization; per-body accounting
                    # uses exact catalog bytes from the verified selected prefix.
                    overhead_now=sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())
                    checks=[0]
                    def fast_check(pending=0):
                        check_read()
                        used=acquisition.get('selected_body_bytes',0)
                        if used+pending>selected or overhead_now+used+pending+20*2**20>2*2**30:
                            raise MemoryError('Selected endpoint byte budget exceeded')
                        checks[0]+=1
                        if checks[0]%64==1 and shutil.disk_usage(out).free<RESERVE+20*2**20+pending:
                            raise MemoryError('Shared reserve reached during endpoint supply')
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
                    tick=time.monotonic()
                    supply_window(manifest, manifest_sha, db, {}, out/'native_data',
                        acquisition, save_acquisition, fast_check,
                        retained_roots=(self.expanded_data,), require_retained=True)
                    record['supplier_v2_endpoint_seconds']=time.monotonic()-tick
                    if acquisition['selected_body_bytes']!=selected:raise ValueError('Endpoint accounting mismatch')
                    check()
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
                print('SUPPLIER_V2='+json.dumps({k:v for k,v in record.items() if k.startswith('supplier_') or k in ('start_update','fitted_batches','elapsed_seconds','files')}),flush=True)
                from hybrid_memory_monitor import cgroup_snapshot,process_snapshot,trim_process_heap,settings,should_pause
                self.memory_windows+=1
                _,reserve,trim_every=settings()
                before=cgroup_snapshot()
                trimmed=trim_process_heap() if (should_pause(before,reserve) or
                    (trim_every and self.memory_windows%trim_every==0)) else None
                memory=dict(cgroup_before=before,cgroup_after=cgroup_snapshot(),
                    process=process_snapshot(),heap_trim=trimmed,
                    retained_sampler_blocks=len(self.sampler.blocks.blocks))
                return dict(manifest_path=str(out/'sample_manifest.json'), manifest_sha256=manifest_sha,
                    acquisition_path=str(out/'acquisition.json'), acquisition_sha256=acquisition_sha,
                    root=str(out), seconds=record['elapsed_seconds'],supplier_memory_profile=memory)
            except Exception as exc:
                record.update(status='failed', error_type=type(exc).__name__, error=str(exc),
                              traceback=traceback.format_exc())
                save(); raise

    return PersistentWindowSupplier
