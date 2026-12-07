"""Hybrid-owned extension of the verified original native data actor."""
from __future__ import annotations

from shared_window_data_worker import NativeDataWorker
from shared_window_cache import SharedBatchProducer


class HybridNativeDataWorker(NativeDataWorker):
    """Retain the original two-consumer producer contract for Hybrid."""
    def __init__(self,config,*,data_store_bytes=None,run_wall_seconds=None):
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
        return self.data_state()


def ray_hybrid_data_actor_class():
    import ray
    return ray.remote(num_cpus=2, num_gpus=0, max_restarts=0)(HybridNativeDataWorker)
