"""Read-once host supply and bounded per-worker device input/feature caches.

Torch is imported only by the real CUDA backend. Offline NumPy tests do not
qualify CUDA memory, asynchronous H2D overlap or official augmentation.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import nullcontext
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import threading
from types import MappingProxyType

import numpy as np

from shared_window_plan import validate_batch_identity

INPUT_KEYS=('im_A','im_B','im_A_depth','im_B_depth','K1','K2','T_1to2')


def arrays(value):
    if isinstance(value,Mapping):
        for key in sorted(value): yield from arrays(value[key])
    elif isinstance(value,(list,tuple)):
        for item in value: yield from arrays(item)
    elif isinstance(value,np.ndarray) or hasattr(value,'numel'):
        yield value


def tensor_bytes(value):
    seen=set(); total=0
    for tensor in arrays(value):
        if id(tensor) in seen: continue
        seen.add(id(tensor))
        total += tensor.nbytes if isinstance(tensor,np.ndarray) else tensor.numel()*tensor.element_size()
    return int(total)


def input_fingerprint(batch):
    if not isinstance(batch,Mapping) or not set(INPUT_KEYS)<=set(batch):
        raise ValueError('Complete native augmented batch required')
    digest=hashlib.sha256()
    for key in sorted(INPUT_KEYS):
        value=batch[key]
        if hasattr(value,'detach'):
            if value.device.type!='cpu': raise ValueError('Hash CPU inputs before H2D')
            value=value.detach().contiguous().numpy()
        value=np.asarray(value)
        if value.dtype.hasobject or not np.isfinite(value).all():
            raise ValueError('Finite numeric input required: '+key)
        digest.update(json.dumps([key,str(value.dtype),list(value.shape)],separators=(',',':')).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def immutable_cpu_batch(batch):
    def freeze(value):
        if hasattr(value,'detach'):
            if value.device.type!='cpu' or value.requires_grad:
                raise ValueError('Detached CPU producer inputs required')
            value=value.detach().contiguous().numpy()
        if isinstance(value,np.ndarray):
            value=np.array(value,copy=True,order='C'); value.flags.writeable=False
            return value
        if isinstance(value,Mapping):
            return MappingProxyType({key:freeze(item) for key,item in value.items()})
        if isinstance(value,(list,tuple)):
            return tuple(freeze(item) for item in value)
        if value is None or type(value) in (str,int,float,bool):
            return value
        raise ValueError('Unsupported mutable producer metadata type')
    # The outer mapping is immutable too; consumers may copy it for model APIs.
    return freeze(batch)


class SharedBatchProducer:
    """One CPU decoder instance; serialize decode and share exact results.

The decoder owns official augmentation and its isolated saved RNG. This class
does not invent augmentation or resample pairs. Inputs are held until both
trainer groups acknowledge, within an explicit host tensor budget.
"""
    def __init__(self,decoder,*,max_host_tensor_bytes,max_batch_tensor_bytes,
                 consumer_ids=('gpu0','gpu1')):
        if type(max_host_tensor_bytes) is not int or max_host_tensor_bytes<=0:
            raise ValueError('Positive host tensor budget required')
        if len(consumer_ids)!=2 or len(set(consumer_ids))!=2:
            raise ValueError('Two distinct trainer consumers required')
        if (type(max_batch_tensor_bytes) is not int
                or not 0<max_batch_tensor_bytes<=max_host_tensor_bytes):
            raise ValueError('Pre-decode admission bound for one batch required')
        self.decoder=decoder; self.capacity=max_host_tensor_bytes
        self.batch_capacity=max_batch_tensor_bytes
        self.consumers=set(consumer_ids); self.pending={}; self.bytes=0
        self.decode_calls=0; self.peak_bytes=0; self.lock=threading.RLock()
        self.completed=set()
        self.failed=False

    def get(self,window_sha,batch_index,pair_ids,augmentation_sha):
        request=dict(window_sha256=window_sha,batch_index=batch_index,pair_ids=list(pair_ids),
                     augmentation_sha256=augmentation_sha,input_sha256='0'*64)
        validate_batch_identity(request)  # Validate before consuming decoder/RNG.
        key=(window_sha,batch_index)
        with self.lock:
            if self.failed: raise RuntimeError('Producer failed; restore committed data/RNG state')
            if key in self.completed: raise ValueError('Released batch cannot be blindly decoded again')
            if key in self.pending:
                item=self.pending[key]
                expected=(list(pair_ids),augmentation_sha)
                if expected!=(item['identity']['pair_ids'],item['identity']['augmentation_sha256']):
                    raise ValueError('Consumer changed pair order or augmentation')
                return copy.deepcopy(item['identity']),item['batch']
            if self.bytes+self.batch_capacity>self.capacity:
                raise BufferError('Backpressure: acknowledge pending inputs before decoding')
            # The actual decoder is called once, not once per matrix cell.
            self.decode_calls+=1
            try:
                batch=immutable_cpu_batch(self.decoder(batch_index))
                identity=dict(request,input_sha256=input_fingerprint(batch))
                size=tensor_bytes(batch)
                if size>self.batch_capacity:
                    raise MemoryError('Decoder exceeded declared batch bound')
            except Exception:
                # Never retry a failed RNG-consuming decode with advanced state.
                self.failed=True
                raise
            self.pending[key]=dict(identity=identity,batch=batch,bytes=size,acks=set())
            self.bytes+=size; self.peak_bytes=max(self.peak_bytes,self.bytes)
            return copy.deepcopy(identity),batch

    def ack(self,identity,consumer):
        validate_batch_identity(identity)
        with self.lock:
            key=(identity['window_sha256'],identity['batch_index'])
            if consumer not in self.consumers or key not in self.pending:
                raise ValueError('Unknown consumer or absent host batch')
            item=self.pending[key]
            if item['identity']!=identity or consumer in item['acks']:
                raise ValueError('Wrong input or duplicate consumer acknowledgement')
            item['acks'].add(consumer)
            if item['acks']==self.consumers:
                self.bytes-=item['bytes']; del self.pending[key]; self.completed.add(key)


@dataclass
class CacheEntry:
    identity: dict
    payload: dict
    bytes: int
    required_cells: set
    used_cells: set=field(default_factory=set)
    leased_cells: set=field(default_factory=set)
    frozen_features: object=None
    versions: object=None
    frozen_versions: object=None


class DeviceBatchCache:
    def __init__(self,backend,*,max_tensor_bytes,cell_ids,timings=None):
        if type(max_tensor_bytes) is not int or max_tensor_bytes<=0 or not cell_ids or len(set(cell_ids))!=len(cell_ids):
            raise ValueError('Positive cache budget and unique local cell ownership required')
        self.backend=backend; self.capacity=max_tensor_bytes; self.cells=set(cell_ids)
        self.entries=OrderedDict(); self.bytes=0; self.peak_bytes=0
        self.transfers=0; self.frozen_feature_computations=0
        self.completed=set()
        self.timings=timings

    def measure(self,name):
        return self.timings.measure(name) if self.timings is not None else nullcontext()

    def key(self,identity): return validate_batch_identity(identity)

    def _room(self,size,exclude=None):
        if size>self.capacity: raise MemoryError('A single input/feature batch exceeds cache budget')
        while self.bytes+size>self.capacity:
            candidates=[key for key,item in self.entries.items()
                        if key!=exclude and not item.leased_cells and item.used_cells==item.required_cells]
            if not candidates:
                raise MemoryError('Cannot evict data until all local models consume it')
            key=candidates[0]; item=self.entries.pop(key); self.bytes-=item.bytes
            self.completed.add(key)

    def stage(self,identity,cpu_batch):
        key=self.key(identity)
        if key in self.completed:
            raise ValueError('Completed input cannot be transferred for duplicate exposure')
        with self.measure('cache_input_hash'):
            fingerprint=getattr(self.backend,'fingerprint',input_fingerprint)
            if fingerprint(cpu_batch)!=identity['input_sha256']:
                raise ValueError('CPU input content differs from common augmented batch')
        if key in self.entries: return self.entries[key]
        size=tensor_bytes(cpu_batch); self._room(size)
        with self.measure('cache_pre_transfer_guard'):
            self.backend.check_budget(size)
        with self.measure('cache_h2d_enqueue_and_stream_wait'):
            payload=self.backend.transfer(cpu_batch)
        item=CacheEntry(identity=copy.deepcopy(identity),payload=payload,bytes=tensor_bytes(payload),
                        required_cells=set(self.cells),versions=self.backend.versions(payload))
        if item.bytes!=size: raise ValueError('H2D silently changed dtype/shape/size')
        with self.measure('cache_post_transfer_guard'):
            self.backend.check_budget(0)
        self.entries[key]=item; self.bytes+=item.bytes
        self.peak_bytes=max(self.peak_bytes,self.bytes); self.transfers+=1
        return item

    def acquire(self,identity,cell):
        item=self.entries[self.key(identity)]
        if cell not in self.cells or cell in item.used_cells or cell in item.leased_cells:
            raise ValueError('Wrong owner or duplicate model exposure')
        if self.backend.versions(item.payload)!=item.versions:
            raise ValueError('A model modified shared input tensors')
        if (item.frozen_features is not None
                and self.backend.versions(item.frozen_features)!=item.frozen_versions):
            raise ValueError('A model modified shared frozen features')
        item.leased_cells.add(cell)
        return item.payload

    def release(self,identity,cell):
        item=self.entries[self.key(identity)]
        if cell not in item.leased_cells: raise ValueError('No matching input lease')
        if self.backend.versions(item.payload)!=item.versions:
            raise ValueError('A model modified shared input tensors')
        if (item.frozen_features is not None
                and self.backend.versions(item.frozen_features)!=item.frozen_versions):
            raise ValueError('A model modified shared frozen features')
        item.leased_cells.remove(cell); item.used_cells.add(cell)

    def frozen(self,identity,factory,*,max_feature_bytes):
        key=self.key(identity); item=self.entries[key]
        if not item.leased_cells:
            raise ValueError('Frozen computation requires a live source input lease')
        if type(max_feature_bytes) is not int or max_feature_bytes<=0:
            raise ValueError('Pre-computation feature reservation required')
        if item.frozen_features is None:
            self._room(max_feature_bytes,exclude=key)
            self.backend.check_budget(max_feature_bytes)
            value=factory(item.payload)
            if any(getattr(t,'requires_grad',False) or getattr(t,'grad_fn',None) is not None for t in arrays(value)):
                raise ValueError('Shared frozen features must be detached; live features cannot be cached')
            size=tensor_bytes(value)
            if size>max_feature_bytes:
                raise MemoryError('Frozen features exceeded reservation')
            if self.backend.versions(item.payload)!=item.versions:
                raise ValueError('Feature factory mutated shared inputs')
            self.backend.check_budget(0)
            item.frozen_features=value; item.frozen_versions=self.backend.versions(value)
            item.bytes+=size; self.bytes+=size
            self.peak_bytes=max(self.peak_bytes,self.bytes); self.frozen_feature_computations+=1
        return item.frozen_features

    def finish(self,identity):
        key=self.key(identity); item=self.entries[key]
        if item.leased_cells or item.used_cells!=item.required_cells:
            raise ValueError('All local cells must finish before releasing GPU inputs')
        self.bytes-=item.bytes; del self.entries[key]; self.completed.add(key)


class TorchCudaBackend:
    """Actual CUDA path; cache caps supplement, not replace, total GPU guards."""
    def __init__(self,*,max_allocated_bytes,min_free_bytes=2*2**30):
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('Real CUDA backend required')
        self.torch=torch; self.max_allocated=max_allocated_bytes; self.min_free=min_free_bytes
        self.stream=torch.cuda.Stream()
        self.allocator_reclaims=0
        self.last_budget_snapshot=None

    def memory_snapshot(self,incoming_bytes=0):
        free,total=self.torch.cuda.mem_get_info()
        return dict(allocated_bytes=self.torch.cuda.memory_allocated(),
                    reserved_bytes=self.torch.cuda.memory_reserved(),
                    free_bytes=free,total_bytes=total,incoming_bytes=incoming_bytes,
                    max_allocated_bytes=self.max_allocated,min_free_bytes=self.min_free)

    def check_budget(self,incoming_bytes):
        if type(incoming_bytes) is not int or incoming_bytes<0:
            raise ValueError('Nonnegative integer byte reservation required')
        snapshot=self.memory_snapshot(incoming_bytes)
        self.last_budget_snapshot=snapshot
        # empty_cache cannot free a live tensor or make a live allocation cap
        # violation acceptable. Never relax the original caps or retry transfer.
        if snapshot['allocated_bytes']+incoming_bytes>self.max_allocated:
            raise MemoryError('Live CUDA allocation budget exceeded: '+str(snapshot))
        if snapshot['free_bytes']-incoming_bytes<self.min_free:
            before=snapshot
            # PyTorch's UNUSED cache is not live model/data. Reclaim only when
            # the free reserve actually blocks a boundary, not on every step.
            if snapshot['reserved_bytes']>snapshot['allocated_bytes']:
                self.torch.cuda.empty_cache()
                self.allocator_reclaims+=1
                snapshot=self.memory_snapshot(incoming_bytes)
                self.last_budget_snapshot=dict(snapshot,reclaim_before=before)
            if (snapshot['allocated_bytes']+incoming_bytes>self.max_allocated
                    or snapshot['free_bytes']-incoming_bytes<self.min_free):
                raise MemoryError('CUDA free reserve still insufficient: '+str(self.last_budget_snapshot))

    def transfer(self,batch):
        torch=self.torch; result={}
        with torch.cuda.stream(self.stream):
            for key,value in batch.items():
                if isinstance(value,np.ndarray):
                    host=torch.from_numpy(np.array(value,copy=True)).pin_memory()
                    result[key]=host.to('cuda',non_blocking=True)
                else: result[key]=value
        torch.cuda.current_stream().wait_stream(self.stream)
        for tensor in arrays(result): tensor.record_stream(torch.cuda.current_stream())
        return result

    def versions(self,batch):
        return tuple((id(t),t._version,tuple(t.shape),str(t.dtype),str(t.device)) for t in arrays(batch))
