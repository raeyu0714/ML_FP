"""Isolated local orchestration retaining acquire/switch/controller order.

Production uses the copied original WindowSupplier acquire method and producer
switch_window API. The fixture intentionally replaces only acquisition/producer
transport; it is not a Ray or official-pool execution claim.
"""
from __future__ import annotations

import copy
from pathlib import Path

from shared_window_controller import SharedTrainingController


def _bounded_timeout(timeout,deadline):
    if deadline is None: return timeout
    import time
    remaining=deadline-time.monotonic()
    if remaining<=0: raise TimeoutError('Hybrid allocation deadline reached')
    return remaining if timeout is None else min(timeout,remaining)


class RayWindowSupplierProxy:
    """Invoke the original WindowSupplier actor without owning its acquisition logic."""
    def __init__(self, actor, ray, *, timeout=None, supplier_root=None, retry_incomplete=False, deadline=None):
        self.actor=actor; self.ray=ray; self.timeout=timeout
        self.supplier_root=Path(supplier_root).resolve(strict=True) if supplier_root else None
        self.retry_incomplete=retry_incomplete
        self.deadline=deadline

    def _retry_unbound(self,root,start,updates):
        # Only a not-yet-bound supply may reach submit(). Preserve incomplete
        # staging as evidence; never move an active journal's exact supply.
        if not self.retry_incomplete:
            raise ValueError('Incomplete staged window; inspect it or explicitly set HYBRID_RETRY_INCOMPLETE_SUPPLY=1: '+str(root))
        import uuid
        quarantine=root.parent/('.incomplete-'+root.name+'-'+uuid.uuid4().hex)
        root.rename(quarantine)
        return ('remote',self.actor.acquire.remote(start,updates))

    def submit(self,start,updates):
        # A successfully staged lookahead survives a driver restart. Reuse only
        # the exact run-owned completed window; downstream verification checks
        # its manifest, acquisition receipt and all endpoint hashes.
        if self.supplier_root is not None:
            import json
            import hashlib
            root=self.supplier_root/f'window-{start:06d}'
            if root.exists() or root.is_symlink():
                if root.is_symlink() or not root.is_dir():
                    raise ValueError('Unsafe retained supplier window')
                receipt=root/'supply-result.json'
                manifest=root/'sample_manifest.json'
                acquisition=root/'acquisition.json'
                if any(q.is_symlink() or not q.is_file() for q in (receipt,manifest,acquisition)):
                    return self._retry_unbound(root,start,updates)
                row=json.loads(receipt.read_text())
                m=json.loads(manifest.read_text())
                a=json.loads(acquisition.read_text())
                digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
                count=m.get('prepared_updates')
                if row.get('status')!='completed':
                    return self._retry_unbound(root,start,updates)
                if (row.get('start_update')!=start or m.get('start_update')!=start
                        or type(count) is not int or not 1<=count<=updates
                        or a.get('native_data_root')!=str(root/'native_data')
                        or (row.get('manifest_sha256') is not None and row['manifest_sha256']!=digest)):
                    raise ValueError('Retained completed supplier window has a mismatched range or digest: '+str(root))
                return ('ready',dict(root=str(root),manifest_path=str(manifest),manifest_sha256=digest,
                    acquisition_path=str(acquisition),acquisition_sha256=hashlib.sha256(acquisition.read_bytes()).hexdigest()))
        return ('remote',self.actor.acquire.remote(start,updates))

    def wait(self,ticket):
        kind,value=ticket
        if kind=='ready': return value
        return self.ray.get(value,timeout=_bounded_timeout(self.timeout,self.deadline))

    def acquire(self,start,updates):
        return self.wait(self.submit(start,updates))


class RaySwitchableNativeProducer:
    """Controller producer adapter over the original Ray NativeDataWorker actor."""
    def __init__(self, actor, ray, *, timeout=None, initial_manifest_sha=None, initial_root=None, data_store=None, deadline=None):
        self.actor=actor; self.ray=ray; self.timeout=timeout; self.active_sha=None; self.deadline=deadline
        self.native_roots={initial_manifest_sha:str(initial_root)} if initial_manifest_sha and initial_root else {}
        self._data_store=data_store
        self.active_manifest=None
        self.fetch_profile={'actor_get_seconds':0.,'object_get_seconds':0.,'fetch_calls':0}
        self.profile_windows=0
    def _call(self,name,*args):
        return self.ray.get(getattr(self.actor,name).remote(*args),timeout=_bounded_timeout(self.timeout,self.deadline))
    def window_identity(self): return self.active_sha
    def bind_initial_window(self,manifest,manifest_sha256):
        if self._data_store is None:
            raise ValueError('Initial window binding requires the owned data checkpoint store')
        root=self.native_roots.get(manifest_sha256)
        if root is None:
            raise ValueError('Initial window native root is not verified')
        state=self._call('data_state')
        from shared_window_plan import canonical_sha
        if (not isinstance(state,dict)
                or state.get('schema')!='shared-author-decoder-state-v1'
                or state.get('next_batch_index')!=manifest.get('start_update')
                or state.get('pool_identity_sha256')!=canonical_sha(manifest['pool_order_and_identity'])):
            raise ValueError('Initial producer state does not match the verified manifest/cursor')
        for marker in ('Undistorted_SfM','phoenix'):
            path=Path(root).resolve(strict=True)/marker
            if path.is_symlink() or not path.is_dir():
                raise ValueError('Initial verified window marker must be a direct directory: '+str(path))
        # The actor was constructed with this manifest and saved-data endpoint.
        # Do not call switch_window here: its lease guard correctly rejects a
        # switch after the initial durable checkpoint has been published.
        self.active_sha=manifest_sha256
        self.active_manifest={'manifest_sha256':manifest_sha256,'manifest':manifest}
        return state
    def switch_window(self,manifest,manifest_sha256,data_root):
        root=Path(data_root).resolve(strict=True)
        for marker in ('Undistorted_SfM','phoenix'):
            path=root/marker
            if path.is_symlink() or not path.is_dir():
                raise ValueError('Verified window marker must be a direct directory: '+str(path))
        result=self._call('switch_window',manifest,manifest_sha256,str(root))
        self.active_sha=manifest_sha256
        self.active_manifest={'manifest_sha256':manifest_sha256,'manifest':manifest}
        self.native_roots.clear()
        self.native_roots[manifest_sha256]=str(root)
        return result
    def load_data_state(self,reference,progress):
        if self._data_store is None:raise ValueError('Original data checkpoint store required for restore')
        return self._data_store.load(reference,owner='data_stream',kind='data',progress=progress)
    def restore_data_state(self,state,window_sha256):
        result=self._call('restore_data_state',state,window_sha256)
        if result.get('next_batch_index')!=state.get('next_batch_index'):
            raise ValueError('Restored actor data cursor differs from requested journal cursor')
        return result
    def ack_both(self,identity):
        return self._call('ack_both',identity)
    def take_pipeline_profile(self):
        # Only called at settled window boundaries; no concurrent fetch.
        result=dict(self.fetch_profile)
        self.fetch_profile={'actor_get_seconds':0.,'object_get_seconds':0.,'fetch_calls':0}
        from hybrid_memory_monitor import settings
        _,_,trim_every=settings()
        self.profile_windows+=1
        result['actor']=self._call('pipeline_profile',bool(trim_every and self.profile_windows%trim_every==0))
        return result
    def __getattr__(self,name):
        if name=='get':
            def fetch(*args):
                import time
                tick=time.monotonic()
                identity,payload=self._call(name,*args)
                actor_seconds=time.monotonic()-tick
                tick=time.monotonic()
                batch=self.ray.get(payload,timeout=_bounded_timeout(self.timeout,self.deadline))
                self.fetch_profile['actor_get_seconds']+=actor_seconds
                self.fetch_profile['object_get_seconds']+=time.monotonic()-tick
                self.fetch_profile['fetch_calls']+=1
                return identity,batch
            return fetch
        if name in {'plan','ack','data_state','checkpoint_endpoint','prefetch_capacity','restore_data_state'}:
            return lambda *args:self._call(name,*args)
        raise AttributeError(name)


def run_original_ray_windows(*, supplier_actor, producer_actor, ray, journal,
                             worker_proxies, groups, manifest_loader,
                             acquisition_loader, verify_acquired, start,
                             window_updates, windows, initial_manifest_sha,
                             timeout=None,
                             controller_class=SharedTrainingController,
                             coordinator_callback=None, initial_native_root=None,
                             data_store=None, initial_window_updates=None,
                             initial_supply=None, total_updates=None, initial_cursor=None,
                             supplier_run_root=None, initial_owned_root=None, expected_total_updates=None,
                             original_initial_supply_root=None, prefetch_batches=0, prefetch_windows=False,
                             window_commit_callback=None,retry_incomplete_supply=False,
                             allocation_deadline=None,stop_admission=None):
    """Run the original Ray supplier/producer lifecycle with the joint controller.

    This is production orchestration glue, not a fixture sampler. Callers own the
    already-qualified actor configs and must provide the original verification
    functions and a Hybrid-only worker group/checkpoint journal.
    """
    supplier=RayWindowSupplierProxy(supplier_actor,ray,timeout=timeout,supplier_root=supplier_run_root,
        retry_incomplete=retry_incomplete_supply,deadline=allocation_deadline)
    producer=RaySwitchableNativeProducer(producer_actor,ray,timeout=timeout,
                                         initial_manifest_sha=initial_manifest_sha,
                                         initial_root=initial_native_root,data_store=data_store,deadline=allocation_deadline)
    def controller_factory(active_producer):
        return controller_class(journal,active_producer,worker_proxies,groups,prefetch_batches=prefetch_batches)
    coordinator=HybridWindowOrchestrator(supplier=supplier,producer=producer,
        controller_factory=controller_factory,manifest_loader=manifest_loader,
        acquisition_loader=acquisition_loader,verify_acquired=verify_acquired,
        start=start,window_updates=window_updates,
        next_window_updates=window_updates,
        initial_cursor=initial_cursor,supplier_run_root=supplier_run_root,
        initial_owned_root=initial_owned_root,expected_total_updates=expected_total_updates)
    coordinator.journal=journal
    coordinator.prefetch_windows=prefetch_windows
    coordinator.window_commit_callback=window_commit_callback
    coordinator.stop_admission=stop_admission or (lambda:False)
    if initial_supply is not None:
        coordinator.current=initial_supply
        coordinator.active_supply=initial_supply['root']
        coordinator.initial_supply_root=Path(original_initial_supply_root or initial_supply['root']).resolve(strict=True)
        if (coordinator.initial_owned_root is None
                or coordinator.initial_supply_root==coordinator.initial_owned_root
                or not coordinator.initial_supply_root.is_relative_to(coordinator.initial_owned_root)):
            raise ValueError('Initial supply is outside its exact read-only source root')
        manifest,native=coordinator._load_supply(initial_supply)
        if Path(initial_native_root).resolve(strict=True)!=native:
            raise ValueError('Initial producer native root differs from verified supply')
        coordinator.native_roots[initial_supply['manifest_sha256']]=str(initial_native_root)
        producer.bind_initial_window(manifest,initial_supply['manifest_sha256'])
        coordinator.reclaim_previous_bodies()
    if coordinator_callback is not None:coordinator_callback(coordinator)
    return coordinator.run(windows, total_updates=total_updates)


class HybridWindowOrchestrator:
    """Small bounded orchestration entry mirroring ray_cv_shared_long lifecycle."""
    def __init__(self, *, supplier, producer, controller_factory, manifest_loader,
                 acquisition_loader, verify_acquired, start, window_updates,
                 next_window_updates=None, initial_cursor=None, supplier_run_root=None,
                 initial_owned_root=None, expected_total_updates=None):
        if type(start) is not int or type(window_updates) is not int or window_updates<1:
            raise ValueError('Exact starting cursor and positive bounded window required')
        self.supplier=supplier; self.producer=producer
        self.journal=None
        self.controller_factory=controller_factory
        self.manifest_loader=manifest_loader; self.acquisition_loader=acquisition_loader
        self.verify_acquired=verify_acquired; self.cursor=start if initial_cursor is None else initial_cursor
        self.supplier_owned_root=Path(supplier_run_root).resolve(strict=True) if supplier_run_root else None
        self.initial_supply_root=None
        self.initial_owned_root=Path(initial_owned_root).resolve(strict=True) if initial_owned_root else None
        self.expected_total_updates=expected_total_updates
        self.window_updates=window_updates
        self.next_window_updates=next_window_updates or window_updates
        if type(self.next_window_updates) is not int or self.next_window_updates<1:
            raise ValueError('Positive bounded next-window size required')
        self.current=None; self.upcoming=None; self.active_supply=None
        self.window_hashes={}
        self.native_roots={}
        self.completed_updates=0
        self.prefetch_windows=False
        self.window_commit_callback=None
        self.stop_admission=lambda:False

    def acquire(self,start,updates):
        supply=self.supplier.acquire(start,updates)
        return self.validate_supply_locator(supply,start)

    def validate_supply_locator(self,supply,start):
        if self.supplier_owned_root is not None or Path(supply['root']).exists():
            root=Path(supply['root']).resolve(strict=True)
            if root.parent!=self.supplier_owned_root or root.name!='window-'+format(start,'06d'):
                raise ValueError('Supplier window must be a direct child of its exact per-run root')
            for key in ('manifest_path','acquisition_path'):
                path=Path(supply[key])
                if path.is_symlink() or not path.is_file():
                    raise ValueError('Supplier artifact must be a regular nonsymlink file')
                path.resolve(strict=True).relative_to(root)
        return supply

    def _load_supply(self,supply):
        # Full manifests contain sampling blocks and camera metadata. Historical
        # provenance lives on disk in the journal, not in an unbounded RAM cache.
        self.window_hashes.clear()
        self.native_roots.clear()
        if (self.supplier_owned_root is None and self.initial_owned_root is None
                and not Path(supply['root']).exists()):
            manifest=self.manifest_loader(supply['manifest_path'],supply['manifest_sha256'])
            acquisition=self.acquisition_loader(supply['acquisition_path'],supply['acquisition_sha256'])
            native_root=Path(self.verify_acquired(acquisition,manifest,supply['manifest_sha256'])).resolve()
            self.window_hashes[supply['manifest_sha256']]=manifest
            self.native_roots[supply['manifest_sha256']]=str(native_root)
            return manifest,native_root
        root=Path(supply['root']).resolve(strict=True)
        if self.supplier_owned_root is None:
            self.supplier_owned_root=root.parent
        if self.initial_owned_root is None:
            if self.initial_supply_root is None or root!=self.initial_supply_root:
                raise ValueError('Supplier window escaped its exact per-run output root')
        elif ((root!=self.initial_supply_root and root.parent!=self.supplier_owned_root)
                or (root!=self.initial_supply_root
                    and not root.is_relative_to(self.supplier_owned_root))):
            raise ValueError('Supplier window escaped its exact per-run output root')
        if self.initial_supply_root is not None and root==self.initial_supply_root:
            expected_root=self.initial_owned_root
            if (expected_root is None or root==expected_root
                    or not root.is_relative_to(expected_root)):
                raise ValueError('Initial supply escaped its exact read-only source root')
        else:
            expected_root=self.supplier_owned_root
            if root.name!='window-'+format(self.cursor,'06d'):
                raise ValueError('Supplier window name differs from committed data cursor')
        if root!=self.initial_supply_root and root.parent!=expected_root:
            raise ValueError('Supplier manifest/acquisition escaped its designated exact source root')
        manifest_candidate=Path(supply['manifest_path'])
        acquisition_candidate=Path(supply['acquisition_path'])
        if manifest_candidate.is_symlink() or acquisition_candidate.is_symlink():
            raise ValueError('Supplier manifest/acquisition cannot be symlinks')
        manifest_path=manifest_candidate.resolve(strict=True)
        acquisition_path=acquisition_candidate.resolve(strict=True)
        manifest_path.relative_to(root); acquisition_path.relative_to(root)
        if not manifest_path.is_file() or not acquisition_path.is_file():
            raise ValueError('Supplier manifest/acquisition must be regular nonsymlink artifacts in its window root')
        start=supply.get('start_update',supply.get('start'))
        if start is not None and start!=self.cursor:
            raise ValueError('Supplied window start differs from committed controller cursor')
        manifest=self.manifest_loader(str(manifest_path),supply['manifest_sha256'])
        if manifest.get('start_update')!=self.cursor:
            raise ValueError('Verified manifest start differs from controller cursor')
        updates=manifest.get('prepared_updates')
        if type(updates) is not int or updates<1 or updates>1000:
            raise ValueError('Manifest update range is outside original decoder bounds')
        self.window_hashes[supply['manifest_sha256']]=manifest
        acquisition=self.acquisition_loader(str(acquisition_path),supply['acquisition_sha256'])
        import inspect
        parameters=inspect.signature(self.verify_acquired).parameters
        if len(parameters)>=4 or any(p.kind==inspect.Parameter.VAR_POSITIONAL for p in parameters.values()):
            verified=self.verify_acquired(acquisition,manifest,supply['manifest_sha256'],root)
        else:
            verified=self.verify_acquired(acquisition,manifest,supply['manifest_sha256'])
        native_root=Path(verified).resolve(strict=True)
        native_root.relative_to(root)
        for marker in ('Undistorted_SfM','phoenix'):
            path=native_root/marker
            if path.is_symlink() or not path.is_dir():
                raise ValueError('Verified acquired native marker must be a direct directory within its supply')
        self.native_roots[supply['manifest_sha256']]=str(native_root)
        return manifest,native_root

    def _reclaim_candidate(self):
        # Original LG policy: release only the just-consumed generated window
        # AFTER switching the producer, never active/initial/source cache data.
        # Older legacy windows are intentionally not swept automatically.
        import os
        import shutil
        if self.journal is None or self.supplier_owned_root is None:
            return
        if os.environ.get('HYBRID_RECLAIM_SUPPLY','1')!='1':
            return
        state=self.journal.load()
        records=state.get('committed_supplies',[])
        if not records or records[-1]['end_batch_index']!=self.cursor:
            return
        previous=records[-1]
        supply=previous['supply']
        root=Path(supply['root'])
        if root==self.initial_supply_root:
            return
        if (root.is_symlink() or root.parent!=self.supplier_owned_root
                or root.name!=f"window-{previous['start_batch_index']:06d}"
                or root.resolve(strict=True)!=root):
            raise ValueError('Refusing cleanup outside exact run-owned consumed window')
        native=Path(supply['native_data_root'])
        if native!=root/'native_data' or native.is_symlink():
            raise ValueError('Refusing cleanup of non-owned native data')
        if not native.exists():
            return
        if self.producer.window_identity()==supply['manifest_sha256']:
            raise ValueError('Refusing cleanup while producer remains bound to consumed supply')
        if state.get('active_window') is not None:
            active=state['active_window'].get('supply')
            if active and active['root']==str(root):
                raise ValueError('Refusing cleanup of active journal supply')
        # Only hardlinked window bodies; manifests/acquisition/receipts remain.
        return native

    @staticmethod
    def _remove_reclaim_candidate(native):
        import shutil,time
        tick=time.monotonic()
        if native.is_symlink() or native.resolve(strict=True)!=native:
            raise ValueError('Consumed window path changed after reclaim admission')
        shutil.rmtree(native)
        return time.monotonic()-tick

    def _drain_reclaim(self):
        import time
        if getattr(self,'_reclaim_future',None) is None:return (0.,0.)
        tick=time.monotonic()
        elapsed=self._reclaim_future.result()
        self._reclaim_future=None
        return (elapsed,time.monotonic()-tick)

    def reclaim_previous_bodies(self):
        # Main thread admits a fully committed and no-longer-bound window;
        # background task never reads mutable journal state or touches current supply.
        duration,wait=self._drain_reclaim()
        native=self._reclaim_candidate()
        if native is None:return duration,wait,False
        pool=getattr(self,'_reclaim_pool',None)
        if pool is None:
            elapsed=self._remove_reclaim_candidate(native)
            return duration+elapsed,wait+elapsed,False
        self._reclaim_future=pool.submit(self._remove_reclaim_candidate,native)
        return duration,wait,True

    def recover_active_supply(self,record):
        required={'root','manifest_path','manifest_sha256','acquisition_path','acquisition_sha256','native_data_root'}
        if not isinstance(record,dict) or set(record)!=required:
            raise ValueError('Active journal lacks exact persisted supplier artifacts; refusing reacquisition')
        root=Path(record['root']).resolve(strict=True)
        if self.initial_owned_root is None or self.initial_supply_root is None:
            raise ValueError('Initial supply and caller-owned root are required for supply recovery')
        is_initial=root==self.initial_supply_root
        if is_initial:
            if (self.initial_owned_root is None or root==self.initial_owned_root
                    or not root.is_relative_to(self.initial_owned_root)):
                raise ValueError('Recovered initial window escaped its caller-owned root')
        else:
            if self.supplier_owned_root is None or root.parent!=self.supplier_owned_root:
                raise ValueError('Recovered generated window escaped exact per-run supplier root')
            if root.name!='window-'+format(self.cursor,'06d'):
                raise ValueError('Recovered generated window name differs from committed cursor')
        for name in ('manifest_path','acquisition_path'):
            candidate=Path(record[name])
            if candidate.is_symlink():raise ValueError('Recovered supplier artifact cannot be symlink')
            resolved=candidate.resolve(strict=True);resolved.relative_to(root)
            if not resolved.is_file():raise ValueError('Recovered supplier artifact is not a regular file')
        if Path(record['native_data_root']).is_symlink():
            raise ValueError('Recovered native data root cannot be a symlink')
        native=Path(record['native_data_root']).resolve(strict=True)
        if native.parent!=root or native.name!='native_data':
            raise ValueError('Recovered native data root must be the exact window native_data child')
        self.current=dict(record,start_update=self.cursor)
        self.active_supply=str(root)

    def run(self, windows=None, *, total_updates=None):
        import os
        from concurrent.futures import ThreadPoolExecutor
        mode=os.environ.get('HYBRID_ASYNC_RECLAIM','0')
        if mode not in ('0','1'):raise ValueError('HYBRID_ASYNC_RECLAIM must be 0 or 1')
        self._reclaim_pool=None;self._reclaim_future=None
        if mode=='1' and self.supplier_owned_root is not None:
            self._reclaim_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='hybrid-reclaim')
        try:
            return self._run_windows(windows,total_updates=total_updates)
        finally:
            try:self._drain_reclaim()
            finally:
                if self._reclaim_pool is not None:self._reclaim_pool.shutdown(wait=True)
                self._reclaim_pool=None

    def _run_windows(self, windows=None, *, total_updates=None):
        if windows is not None and (type(windows) is not int or windows<1):
            raise ValueError('Positive finite window count required')
        if total_updates is not None and (type(total_updates) is not int or total_updates<1):
            raise ValueError('Positive finite optimizer update target required')
        if windows is None and total_updates is None:
            raise ValueError('A finite window count or optimizer update target is required')
        outcomes=[]
        # Load durable progress without constructing the worker controller; a
        # controller factory may bind its worker to the currently selected plan.
        if self.journal is None:
            raise ValueError('Orchestrator requires its explicit joint journal')
        committed=self.journal.load()
        descriptor=committed.get('run_descriptor')
        if descriptor is not None and descriptor.get('optimizer_updates_target')!=total_updates:
            raise ValueError('Requested optimizer target differs from immutable run descriptor')
        if self.expected_total_updates is not None and total_updates!=self.expected_total_updates:
            raise ValueError('Invocation target differs from immutable configured optimizer target')
        self.completed_updates=committed['next_batch_index']-committed['model_cursor_origin']
        completed=self.completed_updates
        if completed<0 or (total_updates is not None and completed>total_updates):
            raise ValueError('Joint journal cursor is outside the requested optimizer lineage')
        if self.cursor!=committed['next_batch_index']:
            raise ValueError('Orchestrator cursor differs from committed joint journal')
        active=committed.get('active_window')
        recovered_plan=None
        if active is not None:
            if self.current is None:
                self.recover_active_supply(active.get('supply'))
            if self.current.get('manifest_sha256')!=active['identity']['window_sha256']:
                raise ValueError('Recovered supply manifest differs from active journal plan')
            recovered_plan=active['identity']
        import time
        previous_commit_finished=None
        supplier_wait_seconds=0.
        while (windows is None or len(outcomes)<windows) and (total_updates is None or completed<total_updates):
            if self.stop_admission(): break
            remaining=(total_updates-completed if total_updates is not None else self.next_window_updates)
            boundary_started=time.monotonic()
            if self.current is None:
                tick=time.monotonic()
                self.current=self.acquire(self.cursor,min(self.next_window_updates,remaining))
                supplier_wait_seconds+=time.monotonic()-tick
                self.active_supply=self.current['root']
            tick=time.monotonic()
            manifest,native_root=self._load_supply(self.current)
            supply_verify_seconds=time.monotonic()-tick
            if recovered_plan is not None:
                count=len(recovered_plan['batches'])
                if manifest.get('start_update')!=self.cursor or manifest.get('prepared_updates')!=count:
                    raise ValueError('Persisted active plan must cover its exact immutable manifest window')
            else:
                count=manifest['prepared_updates']
                if count>remaining:
                    raise ValueError('Supplier manifest exceeds remaining optimizer target; refusing to consume a partial manifest')
            if self.journal is not None:
                active=self.journal.load().get('active_window')
            else:
                active=self.controller_factory(self.producer).journal.load().get('active_window')
            if active is not None and active['identity']['window_sha256']!=self.current['manifest_sha256']:
                raise ValueError('Active joint plan belongs to another manifest')
            switch_seconds=0.; reclaim_seconds=0.
            reclaim_background_seconds=0.; reclaim_prior_wait_seconds=0.; reclaim_submitted=False
            if self.producer.window_identity()!=self.current['manifest_sha256']:
                if self.supplier_owned_root is not None or Path(native_root).exists():
                    tick=time.monotonic()
                    self.producer.switch_window(manifest,self.current['manifest_sha256'],str(native_root))
                    switch_seconds=time.monotonic()-tick
                    tick=time.monotonic()
                    reclaim_result=self.reclaim_previous_bodies()
                    if reclaim_result is not None:
                        reclaim_background_seconds,reclaim_prior_wait_seconds,reclaim_submitted=reclaim_result
                    reclaim_seconds=time.monotonic()-tick
                else:
                    self.producer.active_sha=self.current['manifest_sha256']
            tick=time.monotonic()
            plan=recovered_plan if recovered_plan is not None else self.producer.plan(count)
            if recovered_plan is not None and (plan['start_batch_index']!=self.cursor
                    or plan['window_sha256']!=self.current['manifest_sha256']
                    or len(plan['batches'])!=count):
                raise ValueError('Persisted active plan cursor/window/count mismatch')
            if self.producer.plan(len(plan['batches']))!=plan:
                raise ValueError('Restored decoder plan differs from persisted exact active plan')
            if len(plan.get('batches',()))!=count:
                raise ValueError('Original producer plan does not cover requested window prefix')
            plan_seconds=time.monotonic()-tick
            # Supplier verification/plan generation can consume the time budget.
            if self.stop_admission(): break
            tick=time.monotonic()
            journal=self.journal if self.journal is not None else self.controller_factory(self.producer).journal
            if active is not None:
                if plan!=active['identity']:
                    raise ValueError('Restored decoder plan differs from persisted active joint plan')
            else:
                journal.begin(plan)
            if self.supplier_owned_root is not None:
                journal.bind_active_supply(plan,dict(root=str(Path(self.current['root']).resolve(strict=True)),
                    manifest_path=str(Path(self.current['manifest_path']).resolve(strict=True)),
                    manifest_sha256=self.current['manifest_sha256'],
                    acquisition_path=str(Path(self.current['acquisition_path']).resolve(strict=True)),
                    acquisition_sha256=self.current['acquisition_sha256'],native_data_root=str(native_root)))
            boundary_journal_seconds=time.monotonic()-tick
            # The next immutable source range starts at the ACTUAL fitted
            # manifest end, not the requested window size.
            after=completed+count
            more=(windows is None or len(outcomes)+1<windows) and (total_updates is None or after<total_updates)
            next_count=min(self.next_window_updates,total_updates-after) if total_updates is not None else self.next_window_updates
            if self.prefetch_windows and more and not self.stop_admission():
                self.upcoming=self.supplier.submit(self.cursor+count,next_count)
            begin=time.monotonic()
            boundary={'supplier_wait_seconds':supplier_wait_seconds,
                'supply_verify_seconds':supply_verify_seconds,'switch_seconds':switch_seconds,
                'reclaim_seconds':reclaim_seconds,'plan_seconds':plan_seconds,
                'reclaim_previous_task_seconds':reclaim_background_seconds,
                'reclaim_previous_wait_seconds':reclaim_prior_wait_seconds,
                'reclaim_async_submitted':reclaim_submitted,
                'boundary_journal_seconds':boundary_journal_seconds,
                'boundary_prepare_seconds':begin-boundary_started,
                'since_previous_commit_seconds':None if previous_commit_finished is None else begin-previous_commit_finished}
            result=self.controller_factory(self.producer).run_window(plan)
            result['boundary_timing']=boundary
            if self.current.get('supplier_memory_profile') is not None:
                result['supplier_memory_profile']=self.current['supplier_memory_profile']
            import os
            if os.environ.get('HYBRID_DECODE_WORKERS','0')!='0' and hasattr(self.producer,'take_pipeline_profile'):
                result['decode_pipeline_profile']=self.producer.take_pipeline_profile()
            if result.get('next_batch_index')!=self.cursor+count:
                raise ValueError('Controller cursor differs from committed window length')
            self.cursor=result['next_batch_index']; completed+=count
            # Only a successful durable advance consumes the recovered plan.
            # On any pre-commit exception the persisted active identity remains.
            recovered_plan=None
            active=None
            committed=None
            result['retained_window_manifest_count']=len(self.window_hashes)
            result['retained_window_native_root_count']=len(self.native_roots)
            outcomes.append(self.window_commit_callback(result) if self.window_commit_callback is not None else result)
            # Do not retain full per-batch receipts across windows.
            del result,plan,manifest
            previous_commit_finished=time.monotonic()
            supplier_wait_seconds=0.
            if ((windows is not None and len(outcomes)>=windows)
                    or (total_updates is not None and completed>=total_updates)
                    or self.stop_admission()):
                break
            remaining=(total_updates-completed if total_updates is not None else self.next_window_updates)
            tick=time.monotonic()
            if self.upcoming is not None:
                self.current=self.validate_supply_locator(self.supplier.wait(self.upcoming),self.cursor)
                self.upcoming=None
            else:
                self.current=self.acquire(self.cursor,min(self.next_window_updates,remaining))
            supplier_wait_seconds=time.monotonic()-tick
            self.active_supply=self.current['root']
        return outcomes


class FixtureWindowSupplier:
    """Fixture-only acquire replacement that emits pinned local batches."""
    def __init__(self, windows):
        self.windows={w['start']:w for w in windows}; self.calls=[]
    def acquire(self,start,updates):
        self.calls.append((start,updates))
        if start not in self.windows: raise FileNotFoundError('No fixture supply for cursor '+str(start))
        result=copy.deepcopy(self.windows[start])
        if result['updates']!=updates: raise ValueError('Fixture supply length mismatch')
        return result


class FixtureSwitchableProducer:
    """Decoder-backed fixture preserving producer plan/get/ack/state semantics."""
    def __init__(self,decoders, *, initial_manifest_sha):
        self.decoders=decoders; self.decoder=None; self.active_sha=None
        self.switches=[]
        first=next(iter(decoders.values()))
        self.switch_window(first.manifest,initial_manifest_sha,first.native_root)
    def window_identity(self): return self.active_sha
    def switch_window(self,manifest,manifest_sha256,native_root):
        if manifest_sha256 not in self.decoders: raise ValueError('No decoder bound to supplied manifest')
        decoder=self.decoders[manifest_sha256]
        if decoder.manifest!=manifest or decoder.next_batch!=manifest['start_update']:
            raise ValueError('Decoder window does not match supplied manifest/cursor')
        self.decoder=decoder;self.active_sha=manifest_sha256
        self.switches.append(dict(manifest_sha256=manifest_sha256,native_root=native_root,
                                  cursor=decoder.next_batch))
    def data_state(self): return self.decoder.checkpoint()
    def restore_data_state(self,state):
        cursor=state.get('next_batch_index') if isinstance(state,dict) else None
        matches=[decoder for decoder in self.decoders.values()
                 if decoder.manifest['start_update']<=cursor<decoder.manifest['start_update']+decoder.manifest['prepared_updates']]
        if not matches:
            matches=[decoder for decoder in self.decoders.values()
                     if cursor==decoder.manifest['start_update']+decoder.manifest['prepared_updates']]
        if len(matches)!=1:
            raise ValueError('Committed fixture endpoint does not identify one decoder window')
        decoder=matches[0]
        if state.get('protocol_sha256')!=decoder.checkpoint().get('protocol_sha256'):
            raise ValueError('Committed fixture endpoint protocol mismatch')
        decoder.next_batch=cursor
        self.decoder=decoder
        self.active_sha=decoder.manifest_sha
        self.switches.append(dict(manifest_sha256=self.active_sha,native_root='restored-journal-endpoint',cursor=cursor))
    def plan(self,count): return self.decoder.plan(count)
    def get(self,window_sha256,batch_index,pair_ids,augmentation_sha256):
        request=self.plan(1)['batches'][0]
        if (window_sha256,batch_index,pair_ids,augmentation_sha256)!=(request['window_sha256'],request['batch_index'],request['pair_ids'],request['augmentation_sha256']):
            raise ValueError('Fixture switch producer request mismatch')
        from native_decoder_controller_adapter import batch_input_sha
        batch=self.decoder(batch_index)
        return dict(request,input_sha256=batch_input_sha(batch)),batch
    def ack(self,identity,consumer): pass
    def checkpoint_endpoint(self,plan):
        from native_decoder_controller_adapter import NativeDecoderControllerProducer
        # Adapter uses the same decoder's checkpoint; endpoint is placed under
        # the already configured journal root supplied as native_root parent.
        adapter=NativeDecoderControllerProducer(self.decoder,root=self.journal_root,
            protocol_sha256=self.protocol_sha,pool_sha256=self.pool_sha)
        return adapter.checkpoint_endpoint(plan)
