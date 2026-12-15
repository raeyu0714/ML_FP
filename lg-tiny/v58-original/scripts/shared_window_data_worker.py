"""Bounded shared native data actor: decode/augment once, Ray put once.

Data acquisition/geometry/source must have been qualified by the enclosing
entry. No network, alternate pairs or edits to metadata/data are performed.
"""
import copy
from pathlib import Path
import resource
import shutil
import time

from shared_window_cache import SharedBatchProducer
from shared_window_checkpoints import TorchCheckpointStore
from shared_window_gpu_worker import transport_payload
from shared_window_native_data import build_native_decoder
from shared_window_telemetry import StageTimings


class NativeDataWorker:
    def __init__(self,config):
        import torch
        from shared_window_source import verify_owned_modules
        required={'repo','source_commit','recipe_sha256','native_root','manifest','manifest_sha256',
                  'metadata_hashes','checkpoint_root','start_batch_index','saved_data_state',
                  'max_host_tensor_bytes','max_batch_tensor_bytes','max_host_rss_bytes',
                  'min_shared_free_bytes','max_wall_seconds','generation','expected_input_sha256'}
        if not isinstance(config,dict) or set(config)!=required:
            raise ValueError('Explicit source/data qualification and bounded producer config required')
        for name in ('max_host_tensor_bytes','max_batch_tensor_bytes','max_host_rss_bytes',
                     'min_shared_free_bytes','max_wall_seconds'):
            if type(config[name]) is not int or config[name]<=0:
                raise ValueError('Explicit positive producer bound required: '+name)
        if (type(config['start_batch_index']) is not int or not 0<=config['start_batch_index']<250000
                or config['max_batch_tensor_bytes']>config['max_host_tensor_bytes']
                or config['max_host_rss_bytes']>4*2**30 or config['max_wall_seconds']>87300):
            raise ValueError('Producer qualification bounds exceed approved limits')
        import re
        if (not isinstance(config['expected_input_sha256'],dict)
                or any(type(k) is not int or k<0 or not re.fullmatch('[0-9a-f]{64}',v or '')
                       for k,v in config['expected_input_sha256'].items())):
            raise ValueError('Exact batch-index input hashes required before GPU admission')
        self.config=copy.deepcopy(config); self.started=time.monotonic(); torch.set_num_threads(2)
        self.timings=StageTimings()
        import romatch
        romatch.DEBUG_MODE=False; romatch.LOCAL_RANK=romatch.RANK=0
        verify_owned_modules(config['repo'],config['source_commit'],
            ('shared_window_data_worker.py','shared_window_native_data.py','shared_window_cache.py',
             'shared_window_rng.py','shared_window_source.py','tiny_staged_manifest.py','shared_window_telemetry.py'))
        self.check()
        self.store=TorchCheckpointStore(config['checkpoint_root'],source_commit=config['source_commit'],
            recipe_sha256=config['recipe_sha256'],max_total_bytes=32*2**20,
            max_checkpoint_bytes=2**20,min_free_bytes=config['min_shared_free_bytes'])
        with self.timings.measure('build_native_decoder_metadata_and_pools'):
            self.decoder=build_native_decoder(config['native_root'],config['manifest'],config['manifest_sha256'],
                config['metadata_hashes'],self.check,start_update=config['start_batch_index'],
                state=config['saved_data_state'])
        self.producer=SharedBatchProducer(self.decoder,max_host_tensor_bytes=config['max_host_tensor_bytes'],
                                         max_batch_tensor_bytes=config['max_batch_tensor_bytes'])
        self.references={}; self.put_calls=0

    def check(self):
        from shared_window_source import node_memory_guard
        node_memory_guard()
        cfg=self.config
        if time.monotonic()-self.started>cfg['max_wall_seconds']:
            raise TimeoutError('Data producer wall budget reached')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>cfg['max_host_rss_bytes']:
            raise MemoryError('Data producer total host RSS exceeded')
        if shutil.disk_usage(Path(cfg['checkpoint_root']).parent).free<cfg['min_shared_free_bytes']:
            raise MemoryError('Data producer shared reserve reached')

    def plan(self,updates): return self.decoder.plan(updates)
    def data_state(self): return self.decoder.checkpoint()

    def switch_window(self, manifest, manifest_sha256, data_root):
        """Switch only after a committed window, retaining dataset and RNG."""
        import torch
        from shared_window_native_data import NativeWindowDecoder
        from shared_window_rng import IndependentRNG, RNGBackend
        from shared_window_plan import canonical_sha
        if self.producer.pending or self.references:
            raise ValueError('Cannot switch while GPU consumers still own inputs')
        if canonical_sha(manifest['pool_order_and_identity']) != canonical_sha(
                self.decoder.manifest['pool_order_and_identity']):
            raise ValueError('Official sampler pools changed')
        state = self.data_state()
        if manifest.get('start_update', 0) != state['next_batch_index']:
            raise ValueError('New window must begin at committed data cursor')
        root = Path(self.config['native_root'])
        for marker in ('Undistorted_SfM', 'phoenix'):
            link = root/marker
            if not link.is_symlink():
                raise ValueError('Only this run\'s native marker symlinks may change')
            target = Path(data_root)/marker
            if not target.is_dir():
                raise FileNotFoundError('New verified window marker missing')
            link.unlink()
            link.symlink_to(target, target_is_directory=True)
        self.decoder = NativeWindowDecoder(self.decoder.dataset, manifest, manifest_sha256,
            stream=IndependentRNG(RNGBackend(torch=torch, cuda=False), state=state['rng']),
            collate=self.decoder.collate, check=self.check,
            start_update=state['next_batch_index'], state=state)
        self.producer = SharedBatchProducer(self.decoder,
            max_host_tensor_bytes=self.config['max_host_tensor_bytes'],
            max_batch_tensor_bytes=self.config['max_batch_tensor_bytes'])
        return self.data_state()

    def prefetch_capacity(self):
        # Admission reserves max_batch bytes; decoder transients remain subject
        # to host RSS/cgroup gates. This grants no extra GPU cache allowance.
        self.check()
        return min(2,self.config['max_host_tensor_bytes']//self.config['max_batch_tensor_bytes'])

    def get(self,window_sha,batch_index,pair_ids,augmentation_sha):
        import ray
        self.check()
        with self.timings.measure('read_decode_augment_collate_and_input_hash'):
            identity,batch=self.producer.get(window_sha,batch_index,pair_ids,augmentation_sha)
        expected=self.config['expected_input_sha256'].get(batch_index)
        if expected is not None and identity['input_sha256']!=expected:
            raise ValueError('Shared native input differs from qualified legacy batch'+str(batch_index))
        key=(window_sha,batch_index)
        if key not in self.references:
            with self.timings.measure('ray_put'):
                self.references[key]=ray.put(transport_payload(batch)); self.put_calls+=1
        return identity,self.references[key]

    def ack(self,identity,consumer):
        self.producer.ack(identity,consumer)
        key=(identity['window_sha256'],identity['batch_index'])
        if key not in self.producer.pending: del self.references[key]
        self.check()

    def save_data(self,label):
        if self.producer.pending or self.references:
            raise ValueError('Cannot checkpoint producer until both GPU groups acknowledged')
        self.check(); state=self.data_state()
        with self.timings.measure('data_checkpoint'):
            return self.store.save(state,owner='data_stream',kind='data',progress=state['next_batch_index'],
                                   generation=self.config['generation']+'-'+label)

    def checkpoint_endpoint(self,plan):
        from shared_window_plan import canonical_sha
        if self.decoder.next_batch!=plan['start_batch_index']+len(plan['batches']):
            raise ValueError('Data endpoint does not match checkpoint window')
        return self.save_data('end'+str(self.decoder.next_batch)+'-'+canonical_sha(plan)[:12])

    def profile(self):
        import ray
        from shared_window_source import node_memory_snapshot
        return dict(node_id=ray.get_runtime_context().get_node_id(),decode_calls=self.producer.decode_calls,
            put_calls=self.put_calls,peak_host_tensor_bytes=self.producer.peak_bytes,
            node_memory=node_memory_snapshot(),
            host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            workflow_stage_timings=self.timings.snapshot(),
            next_batch_index=self.decoder.next_batch,source_http_requests=0)

    def qualify_legacy_prefix(self,expected_inputs,legacy_rng):
        """Real author decode on a separate stream; main producer does not move."""
        from shared_window_native_data import NativeWindowDecoder
        from shared_window_rng import IndependentRNG,RNGBackend
        from shared_window_cache import input_fingerprint
        from shared_window_legacy import qualify_data_bridge
        import torch
        if self.decoder.next_batch!=0 or self.producer.pending:
            raise ValueError('Legacy prefix bridge only before actual matrix consumption')
        start=self.decoder.checkpoint()
        probe=NativeWindowDecoder(self.decoder.dataset,self.decoder.manifest,self.decoder.manifest_sha,
            stream=IndependentRNG(RNGBackend(torch=torch,cuda=False),state=start['rng']),
            collate=self.decoder.collate,check=self.check,start_update=0,state=start)
        actual=[]
        for index in range(100):
            value=probe(index); actual.append(input_fingerprint(value)); del value
        end=probe.checkpoint()
        receipt=qualify_data_bridge(expected_inputs,actual,legacy_rng,end)
        return dict(receipt=receipt,data_endpoint=end,augmented_inputs=actual,
                    main_producer_unchanged=self.decoder.checkpoint()['rng_sha256']==start['rng_sha256'])


class RayDataProxy:
    def __init__(self,actor,*,deadline=None):
        import math
        if deadline is not None and (type(deadline) not in (float,int)
                or not math.isfinite(deadline) or deadline<=time.monotonic()):
            raise ValueError('Finite future monotonic producer deadline required')
        self.actor=actor; self.deadline=deadline
    def _call(self,name,*args):
        import ray
        if self.deadline is None: return ray.get(getattr(self.actor,name).remote(*args))
        remaining=self.deadline-time.monotonic()
        if remaining<=0: raise TimeoutError('Owned producer operation deadline reached; no implicit retry')
        return ray.get(getattr(self.actor,name).remote(*args),timeout=remaining)
    def get(self,*args): return self._call('get',*args)
    def ack(self,*args): return self._call('ack',*args)
    def plan(self,*args): return self._call('plan',*args)
    def prefetch_capacity(self): return self._call('prefetch_capacity')
    def data_state(self): return self._call('data_state')
    def checkpoint_endpoint(self,plan): return self._call('checkpoint_endpoint',plan)


def ray_data_actor_class():
    import ray
    return ray.remote(num_cpus=2,num_gpus=0,max_restarts=0)(NativeDataWorker)
