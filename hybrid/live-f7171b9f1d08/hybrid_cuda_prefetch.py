"""Bounded pinned-host / CUDA-stream staging for the next shared batch.

No sampler, optimizer, numerical precision or journal recipe changes.
Only a current batch and one next batch may be held by the existing producer.
"""
from dataclasses import dataclass
import os
import threading
import time
import numpy as np
import torch
from shared_window_plan import canonical_sha

def prefetch_setting(env=None):
    env=os.environ if env is None else env
    mode=env.get('HYBRID_GPU_PREFETCH','1')
    if mode not in ('0','1'): raise ValueError('HYBRID_GPU_PREFETCH must be 0 or 1')
    limit=int(env.get('HYBRID_GPU_STAGE_MAX_BYTES',str(512*2**20)))
    if not 1<=limit<=2**30: raise ValueError('GPU staging bound must be within 1 byte..1 GiB per batch')
    return mode=='1',limit

@dataclass
class StagedBatch:
    identity_sha256: str
    payload: object
    pinned: list
    start_event: object
    ready_event: object
    enqueue_wall_seconds: float
    queued_at: float
    bytes: int
    reused_pinned_bytes: int = 0

class CudaBatchPrefetch:
    def __init__(self,device,max_bytes):
        self.device=torch.device(device)
        if self.device.type!='cuda':raise ValueError('CUDA prefetch requires CUDA')
        if self.device.index is None:
            self.device=torch.device('cuda',torch.cuda.current_device())
        self.max_bytes=max_bytes
        self.stream=torch.cuda.Stream(device=self.device)
        mode=os.environ.get('HYBRID_PINNED_REUSE','1')
        if mode not in ('0','1'):raise ValueError('HYBRID_PINNED_REUSE must be 0 or 1')
        self.reuse=mode=='1'
        self._free={}; self._free_bytes=0; self._lock=threading.Lock()

    @staticmethod
    def _key(tensor):return (tensor.dtype,tuple(tensor.shape))

    def _take(self,dtype,shape):
        key=(dtype,tuple(shape))
        if self.reuse:
            with self._lock:
                bucket=self._free.get(key)
                if bucket:
                    tensor=bucket.pop()
                    self._free_bytes-=tensor.numel()*tensor.element_size()
                    if not bucket:del self._free[key]
                    return tensor,True
        return torch.empty(tuple(shape),dtype=dtype,device='cpu',pin_memory=True),False

    def _release(self,tensors):
        if not self.reuse:return
        with self._lock:
            for tensor in tensors:
                size=tensor.numel()*tensor.element_size()
                if self._free_bytes+size>self.max_bytes:continue
                self._free.setdefault(self._key(tensor),[]).append(tensor)
                self._free_bytes+=size

    def stage(self,identity,batch):
        start=time.monotonic()
        pinned=[]
        total=0; reused_bytes=0
        # Copy read-only Ray numpy views directly into reusable pinned tensors.
        # No intermediate full pageable array and no mutation of shared inputs.
        def pin(v):
            nonlocal total,reused_bytes
            if isinstance(v,np.ndarray) or torch.is_tensor(v):
                if isinstance(v,np.ndarray):
                    size=int(v.nbytes)
                    dtype=torch.from_numpy(np.empty((),dtype=v.dtype)).dtype
                    shape=v.shape
                else:
                    if v.device.type!='cpu':raise ValueError('GPU prefetch expects CPU source tensors')
                    size=v.numel()*v.element_size(); dtype=v.dtype; shape=v.shape
                total+=size
                if total>self.max_bytes:raise MemoryError('GPU staging per-batch byte cap reached')
                h,reused=self._take(dtype,shape)
                if isinstance(v,np.ndarray):
                    np.copyto(h.numpy(),v,casting='no')
                else:
                    h.copy_(v.detach())
                reused_bytes+=size if reused else 0
                pinned.append(h)
                return h
            if isinstance(v,dict):return {k:pin(x) for k,x in v.items()}
            if isinstance(v,tuple):return tuple(pin(x) for x in v)
            if isinstance(v,list):return [pin(x) for x in v]
            return v
        host=pin(batch)
        def transfer(v):
            if torch.is_tensor(v):return v.to(self.device,non_blocking=True)
            if isinstance(v,dict):return {k:transfer(x) for k,x in v.items()}
            if isinstance(v,tuple):return tuple(transfer(x) for x in v)
            if isinstance(v,list):return [transfer(x) for x in v]
            return v
        with torch.cuda.device(self.device),torch.cuda.stream(self.stream):
            begin=torch.cuda.Event(enable_timing=True)
            ready=torch.cuda.Event(enable_timing=True)
            try:
                begin.record(self.stream)
                payload=transfer(host)
                ready.record(self.stream)
            except BaseException:
                # Do not release pinned source memory while a partial DMA is active.
                self.stream.synchronize()
                raise
        end=time.monotonic()
        return StagedBatch(canonical_sha(identity),payload,pinned,begin,ready,end-start,end,total,reused_bytes)

    def acquire(self,identity,ticket):
        if not isinstance(ticket,StagedBatch) or ticket.identity_sha256!=canonical_sha(identity):
            raise ValueError('Prefetched GPU batch identity mismatch')
        start=time.monotonic()
        # Wait only for the relevant copy event, not every device stream.
        ready_before=ticket.ready_event.query()
        ticket.ready_event.synchronize()
        exposed=time.monotonic()-start
        gpu_seconds=ticket.start_event.elapsed_time(ticket.ready_event)/1000
        with torch.cuda.device(self.device):
            stream=torch.cuda.current_stream(self.device)
            def mark(v):
                if torch.is_tensor(v):v.record_stream(stream)
                elif isinstance(v,dict):
                    for x in v.values():mark(x)
                elif isinstance(v,(tuple,list)):
                    for x in v:mark(x)
            mark(ticket.payload)
        # Keep pinned memory alive until DMA has completed; now safe to release.
        self._release(ticket.pinned)
        ticket.pinned.clear()
        return ticket.payload,dict(gpu_prefetch_enabled=True,
            shared_h2d_reused_pinned_bytes=ticket.reused_pinned_bytes,
            h2d_ready_before_consume=ready_before,
            shared_h2d_wall_seconds=ticket.enqueue_wall_seconds,
            shared_h2d_cuda_seconds=gpu_seconds,
            shared_h2d_exposed_wait_seconds=exposed,
            shared_h2d_prefetch_lead_seconds=max(0,start-ticket.queued_at),
            shared_h2d_bytes=ticket.bytes)
