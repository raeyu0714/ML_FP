"""Hybrid-owned extension of the verified original native data actor."""
from __future__ import annotations

from shared_window_data_worker import NativeDataWorker
from shared_window_cache import SharedBatchProducer


class HybridNativeDataWorker(NativeDataWorker):
    """Retain the original two-consumer producer contract for Hybrid."""
    def __init__(self,config,*,data_store_bytes=None,run_wall_seconds=None,decode_workers=0,fast_shake=False,owned_batch_view=False):
        # Preserve the original LG allocation bound and widen only the
        # Hybrid-owned endpoint store budget.
        from hybrid_long_run_policy import (LongRunPolicy, DEFAULT_DATA_STORE_BYTES,
            DEFAULT_RPC_TIMEOUT_SECONDS, DATA_CHECKPOINT_BYTES)
        from shared_window_checkpoints import TorchCheckpointStore
        wall=config['max_wall_seconds'] if run_wall_seconds is None else run_wall_seconds
        budget=DEFAULT_DATA_STORE_BYTES if data_store_bytes is None else data_store_bytes
        policy=LongRunPolicy(budget,wall,DEFAULT_RPC_TIMEOUT_SECONDS)
        super().__init__(dict(config,max_wall_seconds=policy.wall_seconds))
        self.store=TorchCheckpointStore(self.config['checkpoint_root'],
            source_commit=self.config['source_commit'],
            recipe_sha256=self.config['recipe_sha256'],
            max_total_bytes=policy.data_store_bytes,
            max_checkpoint_bytes=DATA_CHECKPOINT_BYTES,
            min_free_bytes=self.config['min_shared_free_bytes'])
        self.decode_workers=decode_workers
        self.fast_shake=bool(fast_shake)
        self.fast_shake_disabled_reason=None
        self.owned_batch_view=bool(owned_batch_view)
        if (self.fast_shake or self.owned_batch_view) and not decode_workers:
            raise ValueError('Fast producer settings require parallel decode mode')
        self.parallel_decoder=None
        self.parallel_qualified=False
        self.parallel_source_error=None
        self.scene_class=None
        if decode_workers not in (0,2,4):raise ValueError('Invalid parallel decode worker count')
        if decode_workers:
            from hybrid_parallel_decode import source_guard
            import torch
            try:self.scene_class=source_guard()
            except ValueError as exc:self.parallel_source_error=str(exc)
            if self.scene_class is not None:torch.set_num_threads(1)
            self._install_decode_pipeline()

    def _install_decode_pipeline(self):
        if not self.decode_workers:return
        from hybrid_parallel_decode import ParallelDecoder,make_timed_producer
        if self.parallel_decoder is not None:
            self.parallel_qualified=self.parallel_decoder.qualified
            if self.parallel_decoder.fast_disabled_reason is not None:
                self.fast_shake_disabled_reason=self.parallel_decoder.fast_disabled_reason
            if self.parallel_decoder.disabled_reason is not None:
                self.parallel_source_error=self.parallel_decoder.disabled_reason
                self.scene_class=None
            self.parallel_decoder.close()
            self.parallel_decoder=None
        decoder=self.decoder
        if self.scene_class is not None:
            self.parallel_decoder=ParallelDecoder(decoder,self.decode_workers,self.scene_class,fast=self.fast_shake and self.fast_shake_disabled_reason is None)
            self.parallel_decoder.qualified=self.parallel_qualified
            decoder=self.parallel_decoder
        self.producer=make_timed_producer(decoder,self.config,owned_view=self.owned_batch_view and self.scene_class is not None)

    def switch_window(self,manifest,manifest_sha256,data_root):
        result=super().switch_window(manifest,manifest_sha256,data_root)
        self._install_decode_pipeline()
        return result

    def release_consumed_file_cache(self,cursor):
        from hybrid_memory_monitor import advise_consumed_manifest,maybe_reclaim_file_cache,cgroup_snapshot
        if self.producer.pending or self.references or self.decoder.next_batch!=cursor:
            raise ValueError('File-cache hint requires fully acknowledged committed cursor')
        if cursor!=self.decoder.base+self.decoder.prepared:
            raise ValueError('File-cache hint requires the complete consumed manifest')
        before=cgroup_snapshot()
        advised=advise_consumed_manifest(self.config['native_root'],self.decoder.manifest)
        reclaim=maybe_reclaim_file_cache(cgroup_snapshot())
        return dict(before=before,files=advised,reclaim=reclaim,after=cgroup_snapshot())

    def check(self):
        try:return super().check()
        except MemoryError as exc:
            # Only the exact original cgroup guard gets a reclaim/recheck.
            # RSS, disk reserve and all other errors are never bypassed.
            if str(exc).startswith('Node cgroup working set has less than1GiB reserve:'):
                from hybrid_memory_monitor import maybe_reclaim_file_cache
                reclaim=maybe_reclaim_file_cache()
                if reclaim['status'] in ('requested','partial_or_unavailable'):
                    try:return super().check()
                    except MemoryError:pass
            # Keep original admission failure. Capture memory breakdown on the
            # actor's own shared output before propagating, including mid-window.
            import json,os,time
            from pathlib import Path
            from hybrid_memory_monitor import cgroup_snapshot,process_snapshot
            try:
                row=dict(status='producer_memory_guard_failure',time_unix=time.time(),
                         error=str(exc),cgroup=cgroup_snapshot(),process=process_snapshot(),
                         pending_leases=len(self.producer.pending) if hasattr(self,'producer') else None,
                         object_refs=len(getattr(self,'references',{})))
                path=Path(self.config['checkpoint_root']).parent/f'memory-guard-{os.getpid()}.jsonl'
                with path.open('a',encoding='utf-8') as handle:
                    handle.write(json.dumps(row,allow_nan=False)+'\\n')
                print(json.dumps(row,allow_nan=False),flush=True)
            except Exception:pass  # Diagnostic failure must not mask the guard.
            raise

    def pipeline_profile(self,trim=False):
        import ray
        import resource
        from hybrid_memory_monitor import cgroup_snapshot,process_snapshot,trim_process_heap
        if self.producer.pending or self.references:
            raise ValueError('Memory profile requires fully acknowledged window')
        before=cgroup_snapshot()
        trimmed=trim_process_heap() if trim else None
        return dict(node_id=ray.get_runtime_context().get_node_id(),
            requested_decode_workers=self.decode_workers,
            fast_shake_requested=self.fast_shake,
            fast_shake_active=self.parallel_decoder is not None and self.parallel_decoder.fast and self.parallel_decoder.qualified and self.parallel_decoder.disabled_reason is None,
            fast_shake_disabled_reason=(self.parallel_decoder.fast_disabled_reason if self.parallel_decoder and self.parallel_decoder.fast_disabled_reason else self.fast_shake_disabled_reason),
            owned_batch_view_requested=self.owned_batch_view,
            owned_batch_view_active=self.owned_batch_view and self.scene_class is not None,
            parallel_decode_active=self.parallel_decoder is not None and self.parallel_decoder.disabled_reason is None,
            parallel_qualified=self.parallel_decoder.qualified if self.parallel_decoder else False,
            parallel_source_error=(self.parallel_decoder.disabled_reason if self.parallel_decoder and self.parallel_decoder.disabled_reason else self.parallel_source_error),
            producer_profile=getattr(self.producer,'profile',None),
            host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            host_peak_tensor_bytes=self.producer.peak_bytes,
            workflow_stage_timings=self.timings.snapshot(),
            memory_profile=dict(cgroup_before=before,cgroup_after=cgroup_snapshot(),
                process=process_snapshot(),heap_trim=trimmed,
                pending_leases=len(self.producer.pending),pending_host_bytes=self.producer.bytes,
                live_object_refs=len(self.references)))

    def ack_both(self,identity):
        """Single RPC, same two-consumer lease, only after all cells validated."""
        from shared_window_plan import validate_batch_identity
        validate_batch_identity(identity)
        key=(identity['window_sha256'],identity['batch_index'])
        with self.producer.lock:
            item=self.producer.pending.get(key)
            if (item is None or item['identity']!=identity or item['acks']
                    or self.producer.consumers!={'gpu0','gpu1'} or key not in self.references):
                raise ValueError('Wrong input, absent lease or partial/duplicate acknowledgement')
            # Keep the original release/accounting semantics; no GPU work is
            # acknowledged until the controller has checked all receipts.
            self.producer.ack(identity,'gpu0')
            self.producer.ack(identity,'gpu1')
            del self.references[key]
        self.check()

    def restore_data_state(self, state, window_sha256):
        import torch
        from shared_window_native_data import NativeWindowDecoder
        from shared_window_rng import IndependentRNG, RNGBackend, rng_digest
        from shared_window_plan import canonical_sha

        if self.producer.pending or self.references:
            raise ValueError('Cannot restore while GPU consumers still own inputs')
        if not isinstance(state, dict) or state.get('schema') != 'shared-author-decoder-state-v1':
            raise ValueError('Journal data endpoint schema mismatch')
        current = self.decoder.checkpoint()
        if state.get('protocol_sha256') != current['protocol_sha256']:
            raise ValueError('Journal data endpoint protocol differs from active decoder')
        if state.get('pool_identity_sha256') != canonical_sha(self.decoder.manifest['pool_order_and_identity']):
            raise ValueError('Journal data endpoint pool identity differs from active decoder')
        if state.get('rng_sha256') != rng_digest(state.get('rng')):
            raise ValueError('Journal data endpoint RNG digest mismatch')
        if type(state.get('next_batch_index')) is not int:
            raise ValueError('Journal data endpoint cursor is invalid')
        if window_sha256 != self.decoder.manifest_sha:
            raise ValueError('Journal data endpoint belongs to another manifest')

        stream = IndependentRNG(RNGBackend(torch=torch, cuda=False), state=state['rng'])
        restored = NativeWindowDecoder(
            self.decoder.dataset, self.decoder.manifest, self.decoder.manifest_sha,
            stream=stream, collate=self.decoder.collate, check=self.check,
            start_update=state['next_batch_index'], state=state)
        self.decoder = restored
        self.producer = SharedBatchProducer(
            restored,
            max_host_tensor_bytes=self.config['max_host_tensor_bytes'],
            max_batch_tensor_bytes=self.config['max_batch_tensor_bytes'])
        self.references.clear()
        self._install_decode_pipeline()
        return self.data_state()


def ray_hybrid_data_actor_class():
    import ray
    return ray.remote(num_cpus=2, num_gpus=0, max_restarts=0)(HybridNativeDataWorker)
