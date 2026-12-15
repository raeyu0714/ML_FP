"""Opt-in, bounded parallel author decode; exact data/RNG parity required.

Only the audited RoMa source is accepted. No model recipe, pair schedule,
augmentation or effective batch changes. Original serial path is the fallback.
"""
from __future__ import annotations
import bisect
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import types
import numpy as np

# RoMa commit 77f8d68803526dcddfd9b7a46bc76125bdc25f15 (prior eval environment).
MEGA_BLOB='88f775ef412f7bd062cc9a1d67d95a030e7a15dd'
UTIL_BLOB='4b68f3248488fb1bafcb2793471a7b40687e64ef'

def settings(env=None):
    env=os.environ if env is None else env
    n=int(env.get('HYBRID_DECODE_WORKERS','0'))
    if n not in (0,2,4):raise ValueError('HYBRID_DECODE_WORKERS must be 0, 2 or 4')
    return n

def optimization_settings(env=None):
    env=os.environ if env is None else env
    flags={}
    for key in ('HYBRID_FAST_SHAKE','HYBRID_OWNED_BATCH_VIEW'):
        value=env.get(key,'0')
        if value not in ('0','1'):raise ValueError(key+' must be 0 or 1')
        flags[key]=value=='1'
    return flags

def integer_translate(tensor,dx,dy):
    """Exact integer nearest-neighbor translation, zero fill; no coordinate grid.

    Only used for finite CPU float32 author tensors after the unchanged resize.
    Unusual inputs use the original torchvision affine at the caller.
    """
    import torch
    if (not torch.is_tensor(tensor) or tensor.device.type!='cpu'
            or tensor.dtype!=torch.float32 or tensor.ndim not in (3,4)):
        from torchvision.transforms.functional import affine
        return affine(tensor,angle=0.0,translate=[dx,dy],scale=1.0,shear=[0.0,0.0])
    h,w=tensor.shape[-2:]
    out=torch.zeros_like(tensor,memory_format=torch.contiguous_format)
    if abs(dx)>=w or abs(dy)>=h:return out
    sx=max(0,-dx); sy=max(0,-dy)
    tx=max(0,dx); ty=max(0,dy)
    width=w-abs(dx); height=h-abs(dy)
    out[...,ty:ty+height,tx:tx+width].copy_(tensor[...,sy:sy+height,sx:sx+width])
    return out

def fast_shake(scene,rng,*things):
    t=rng.choice(range(-scene.shake_t,scene.shake_t+1),size=2)
    return [integer_translate(x,int(t[0]),int(t[1])) for x in things],t

def git_blob(path):
    raw=Path(path).read_bytes()
    return hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()

def source_guard():
    import romatch
    from romatch.datasets.megadepth import MegadepthScene
    from romatch.utils.utils import get_tuple_transform_ops
    if romatch.DEBUG_MODE:raise ValueError('Author debug mode is not parallel safe')
    for obj,want in ((MegadepthScene,MEGA_BLOB),(get_tuple_transform_ops,UTIL_BLOB)):
        path=inspect.getsourcefile(obj)
        if not path or git_blob(path)!=want:
            raise ValueError('Unaudited author source: '+str(path))
    return MegadepthScene

class LocalNumpy:
    """Only the cloned author methods see this local RandomState."""
    def __init__(self,rng):self.random=rng
    def __getattr__(self,name):return getattr(np,name)

def clone_function(fn,rng):
    scope=dict(fn.__globals__,np=LocalNumpy(rng))
    result=types.FunctionType(fn.__code__,scope,fn.__name__,fn.__defaults__,fn.__closure__)
    result.__kwdefaults__=fn.__kwdefaults__
    return result

def locate(dataset,index,scene_class):
    if not 0<=index<len(dataset):raise ValueError('Invalid concat index')
    j=bisect.bisect_right(dataset.cumulative_sizes,index)
    scene=dataset.datasets[j]
    local=index-(dataset.cumulative_sizes[j-1] if j else 0)
    if (type(scene) is not scene_class or scene.shake_t!=32 or
            not scene.use_horizontal_flip_aug or scene.use_single_horizontal_flip_aug or
            scene.use_randaug or scene.random_eraser is not None):
        raise ValueError('Unexpected author augmentation configuration')
    if ([type(t).__name__ for t in scene.im_transform_ops.transforms]!=['TupleResize','TupleToTensorScaled']
            or [type(t).__name__ for t in scene.depth_transform_ops.transforms]!=['TupleResize']):
        raise ValueError('Unexpected author deterministic transform composition')
    return scene,local

def plan_pair_rng(state,scenes):
    """Advance the exact audited NumPy sequence, not independently seeded pairs."""
    rng=np.random.RandomState(0); rng.set_state(state)
    jobs=[]
    for scene,local in scenes:
        before=rng.get_state()
        rng.choice(range(-scene.shake_t,scene.shake_t+1),size=2)
        rng.rand()
        jobs.append((scene,local,before,rng.get_state()))
    return jobs,rng.get_state()

def decode_pair(job,fast=False):
    from shared_window_rng import rng_digest
    scene,index,before,after=job
    rng=np.random.RandomState(0); rng.set_state(before)
    isolated=copy.copy(scene)
    if fast:
        isolated.rand_shake=lambda *things:fast_shake(isolated,rng,*things)
    else:
        isolated.rand_shake=types.MethodType(clone_function(type(scene).rand_shake,rng),isolated)
    getitem=clone_function(type(scene).__getitem__,rng)
    value=getitem(isolated,index)
    if rng_digest(rng.get_state())!=rng_digest(after):
        raise ValueError('Author per-pair RNG consumption differs from audited sequence')
    return value

def single_torch_thread():
    import torch
    torch.set_num_threads(1)

class ParallelDecoder:
    """Keep the original decoder as sole owner of cursor/RNG and source plan."""
    def __init__(self,decoder,workers,scene_class,*,fast=False):
        self.decoder=decoder; self.workers=workers; self.scene_class=scene_class
        self.fast=fast
        self.pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='hybrid-decode',
                                     initializer=single_torch_thread)
        self.qualified=False
        self.disabled_reason=None
        self.fast_disabled_reason=None
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
    def _parallel(self,decoder,index):
        from shared_window_rng import rng_digest
        from tiny_staged_manifest import verify_batch_paths
        import random
        import torch
        if decoder.failed or index!=decoder.next_batch:
            raise ValueError('Parallel decoder cursor or failure state mismatch')
        rows=decoder._rows(index,1)
        decoder.check()
        try:
            scenes=[locate(decoder.dataset,r['concat_index'],self.scene_class) for r in rows]
            with decoder.stream.scope():
                before=decoder.stream.backend.capture()
                jobs,end=plan_pair_rng(before['numpy'],scenes)
                futures=[self.pool.submit(decode_pair,j,self.fast) for j in jobs]
                try:
                    values=[f.result() for f in futures]
                finally:
                    # Drain all workers before releasing the global RNG scope,
                    # including failures; no outstanding read on window switch.
                    for f in futures:
                        try:f.result()
                        except Exception:pass
                result=decoder.collate(values)
                del values,futures
                verify_batch_paths(list(zip(result['im_A_path'],result['im_B_path'])),rows)
                current=decoder.stream.backend.capture()
                if rng_digest(current)!=rng_digest(before):
                    raise ValueError('Parallel author decode touched process-global RNG')
                np.random.set_state(end)
            decoder.next_batch+=1
            decoder.check()
            return result
        except Exception:
            decoder.failed=True
            raise
    def qualify(self,index):
        """One actual batch serial-vs-parallel from identical RNG, before use."""
        from shared_window_rng import IndependentRNG,rng_digest
        from shared_window_cache import input_fingerprint
        import torch
        d=self.decoder
        saved=d.stream.state_dict()
        def make_probe():
            p=copy.copy(d)
            p.next_batch=index;p.failed=False
            p.stream=IndependentRNG(d.stream.backend,state=saved)
            return p
        threads=torch.get_num_threads()
        torch.set_num_threads(2)
        try:reference=d(index)
        finally:torch.set_num_threads(threads)
        def verify():
            probe=make_probe()
            parallel=self._parallel(probe,index)
            if (input_fingerprint(reference)!=input_fingerprint(parallel)
                    or rng_digest(d.checkpoint())!=rng_digest(probe.checkpoint())
                    or tuple(reference['im_A_path'])!=tuple(parallel['im_A_path'])
                    or tuple(reference['im_B_path'])!=tuple(parallel['im_B_path'])):
                raise ValueError('Parallel decode input/RNG parity failed')
        try:
            try:verify()
            except Exception as exc:
                if not self.fast:raise
                # Preserve the proven previous parallel decoder if fast affine
                # is not bitwise identical in the actual environment.
                self.fast_disabled_reason=type(exc).__name__+': '+str(exc)
                self.fast=False
                verify()
        except Exception as exc:
            self.disabled_reason=type(exc).__name__+': '+str(exc)
            self.close();torch.set_num_threads(2)
            return reference
        self.qualified=True
        return reference
    def __call__(self,index):
        if self.disabled_reason is not None:return self.decoder(index)
        if not self.qualified:return self.qualify(index)
        return self._parallel(self.decoder,index)

def fast_fingerprint(batch):
    """Same canonical input SHA without allocating a bytes copy of every tensor."""
    from shared_window_cache import INPUT_KEYS
    from collections.abc import Mapping
    if not isinstance(batch,Mapping) or not set(INPUT_KEYS)<=set(batch):
        raise ValueError('Complete native augmented batch required')
    digest=hashlib.sha256()
    for key in sorted(INPUT_KEYS):
        value=batch[key]
        if hasattr(value,'detach'):
            if value.device.type!='cpu':raise ValueError('Hash CPU inputs before H2D')
            value=value.detach().contiguous().numpy()
        value=np.asarray(value)
        if value.dtype.hasobject or not np.isfinite(value).all():
            raise ValueError('Finite numeric input required: '+key)
        digest.update(json.dumps([key,str(value.dtype),list(value.shape)],separators=(',',':')).encode())
        digest.update(memoryview(np.ascontiguousarray(value)).cast('B'))
    return digest.hexdigest()

def owned_cpu_batch(batch):
    """Transfer ownership of freshly collated tensors to read-only NumPy views.

    default_collate allocates independent storage. No mutation or retained
    writable alias is allowed after transfer; Ray serialization remains unchanged.
    Non-tensor arrays follow the original defensive copy.
    """
    import torch
    from collections.abc import Mapping
    from types import MappingProxyType
    def freeze(v):
        if torch.is_tensor(v):
            if v.device.type!='cpu' or v.requires_grad:
                raise ValueError('Detached CPU producer inputs required')
            result=v.detach().contiguous().numpy()
            result.flags.writeable=False
            return result
        if isinstance(v,np.ndarray):
            result=np.array(v,copy=True,order='C');result.flags.writeable=False
            return result
        if isinstance(v,Mapping):return MappingProxyType({k:freeze(x) for k,x in v.items()})
        if isinstance(v,(list,tuple)):return tuple(freeze(x) for x in v)
        if v is None or type(v) in (str,int,float,bool):return v
        raise ValueError('Unsupported mutable producer metadata type')
    return freeze(batch)

def make_timed_producer(decoder,config,*,owned_view=False):
    """Original admission/ACK contract, separate decode/freeze/hash timings."""
    from shared_window_cache import SharedBatchProducer,immutable_cpu_batch,tensor_bytes,input_fingerprint
    from shared_window_plan import validate_batch_identity
    class TimedProducer(SharedBatchProducer):
        def __init__(self):
            super().__init__(decoder,max_host_tensor_bytes=config['max_host_tensor_bytes'],
                             max_batch_tensor_bytes=config['max_batch_tensor_bytes'])
            self.profile={'decode_seconds':0.,'freeze_seconds':0.,'hash_seconds':0.,'batches':0}
        def get(self,window_sha,batch_index,pair_ids,augmentation_sha):
            request=dict(window_sha256=window_sha,batch_index=batch_index,pair_ids=list(pair_ids),
                         augmentation_sha256=augmentation_sha,input_sha256='0'*64)
            validate_batch_identity(request)
            key=(window_sha,batch_index)
            with self.lock:
                if self.failed:raise RuntimeError('Producer failed; restore committed data/RNG state')
                if key in self.completed:raise ValueError('Released batch cannot be blindly decoded again')
                if key in self.pending:
                    item=self.pending[key]
                    if (list(pair_ids),augmentation_sha)!=(item['identity']['pair_ids'],item['identity']['augmentation_sha256']):
                        raise ValueError('Consumer changed pair order or augmentation')
                    return copy.deepcopy(item['identity']),item['batch']
                if self.bytes+self.batch_capacity>self.capacity:
                    raise BufferError('Backpressure: acknowledge pending inputs before decoding')
                self.decode_calls+=1
                try:
                    tick=time.monotonic(); raw=self.decoder(batch_index)
                    decode=time.monotonic()-tick
                    tick=time.monotonic()
                    if owned_view:
                        batch=owned_cpu_batch(raw)
                    else:batch=immutable_cpu_batch(raw)
                    freeze=time.monotonic()-tick
                    if owned_view and self.decode_calls==1:
                        if input_fingerprint(batch)!=input_fingerprint(immutable_cpu_batch(raw)):
                            raise ValueError('Owned-view input differs from defensive copy')
                    del raw
                    tick=time.monotonic(); fingerprint=fast_fingerprint(batch)
                    if self.decode_calls==1 and fingerprint!=input_fingerprint(batch):
                        raise ValueError('Optimized input SHA differs from original')
                    hashing=time.monotonic()-tick
                    identity=dict(request,input_sha256=fingerprint)
                    size=tensor_bytes(batch)
                    if size>self.batch_capacity:raise MemoryError('Decoder exceeded declared batch bound')
                except Exception:
                    self.failed=True
                    raise
                self.pending[key]=dict(identity=identity,batch=batch,bytes=size,acks=set())
                self.bytes+=size; self.peak_bytes=max(self.peak_bytes,self.bytes)
                self.profile['decode_seconds']+=decode
                self.profile['freeze_seconds']+=freeze
                self.profile['hash_seconds']+=hashing
                self.profile['batches']+=1
                return copy.deepcopy(identity),batch
    return TimedProducer()
