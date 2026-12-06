"""Independent saved RNG streams for one data producer and serial cell runtimes.

No reseeding per batch. A failed operation poisons its stream until explicit
checkpoint restore. This module does not promise deterministic CUDA kernels.
"""
import contextlib
import copy
import hashlib
import json
import random
import threading

import numpy as np

_GLOBAL_RNG_LOCK=threading.RLock()


def rng_digest(state):
    """Stable digest of exact typed RNG state, including binary tensor bytes."""
    digest=hashlib.sha256()
    def visit(value):
        if hasattr(value,'detach'):
            value=value.detach().cpu().contiguous().numpy()
        if isinstance(value,np.ndarray):
            digest.update(json.dumps(['array',str(value.dtype),list(value.shape)]).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value,dict):
            digest.update(b'dict')
            for key in sorted(value): visit(key); visit(value[key])
        elif isinstance(value,(tuple,list)):
            digest.update(type(value).__name__.encode())
            digest.update(str(len(value)).encode())
            for item in value: visit(item)
        elif value is None or type(value) in (str,int,float,bool):
            digest.update(json.dumps([type(value).__name__,value],allow_nan=False).encode())
        else:
            raise ValueError('Unsupported RNG state component')
    visit(state)
    return digest.hexdigest()


class RNGBackend:
    """Torch is optional only for offline fixtures, not a substitute at runtime."""
    def __init__(self,*,torch=None,cuda=False):
        if cuda and torch is None: raise ValueError('CUDA RNG requires Torch')
        self.torch=torch; self.cuda=cuda

    def capture(self):
        value=dict(python=random.getstate(),numpy=np.random.get_state())
        if self.torch is not None:
            value['torch_cpu']=self.torch.get_rng_state().clone()
            if self.cuda: value['torch_cuda']=[s.clone() for s in self.torch.cuda.get_rng_state_all()]
        return copy.deepcopy(value)

    def restore(self,state):
        wanted={'python','numpy'}
        if self.torch is not None: wanted.add('torch_cpu')
        if self.cuda: wanted.add('torch_cuda')
        if not isinstance(state,dict) or set(state)!=wanted:
            raise ValueError('RNG backend/state identity differs')
        random.setstate(state['python']); np.random.set_state(state['numpy'])
        if self.torch is not None:
            self.torch.set_rng_state(state['torch_cpu'])
            if self.cuda: self.torch.cuda.set_rng_state_all(state['torch_cuda'])

    def seed(self,seed):
        if type(seed) is not int or not 0<=seed<2**32:
            raise ValueError('Integer seed required')
        random.seed(seed); np.random.seed(seed)
        if self.torch is not None:
            # manual_seed also seeds CUDA; CPU producer must not touch model RNG.
            self.torch.random.default_generator.manual_seed(seed)
            if self.cuda: self.torch.cuda.manual_seed_all(seed)


class IndependentRNG:
    def __init__(self,backend,*,seed=53,state=None):
        self.backend=backend; self.failed=False; self.entered=False
        with _GLOBAL_RNG_LOCK:
            outer=backend.capture()
            try:
                if state is None: backend.seed(seed)
                else: backend.restore(copy.deepcopy(state))
                self.state=backend.capture()
            finally:
                backend.restore(outer)

    @contextlib.contextmanager
    def scope(self):
        with _GLOBAL_RNG_LOCK:
            if self.failed: raise RuntimeError('Failed RNG stream requires explicit checkpoint restore')
            if self.entered: raise RuntimeError('Nested scope on same RNG stream forbidden')
            outer=self.backend.capture(); self.entered=True
            try:
                self.backend.restore(self.state)
                yield
                self.state=self.backend.capture()
            except Exception:
                self.failed=True
                raise
            finally:
                self.backend.restore(outer); self.entered=False

    def state_dict(self):
        if self.failed or self.entered:
            raise RuntimeError('Only a successful settled RNG stream can be checkpointed')
        return copy.deepcopy(self.state)

    def digest(self): return rng_digest(self.state_dict())
