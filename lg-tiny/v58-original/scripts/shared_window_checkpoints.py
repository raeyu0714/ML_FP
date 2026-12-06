"""Durable immutable Torch state generations with owned-path SHA gates.

No automatic deletion/retention policy. A checkpoint is not committed progress
until the common window journal acknowledges its verified reference.
"""
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile

from shared_window_journal import reject_symlinks


def cpu_state(value):
    """Snapshot live tensors without retaining CUDA graphs or shared pointers."""
    import numpy as np
    if hasattr(value,'detach'):
        import torch
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError('Nonfinite checkpoint tensor')
        return value.detach().cpu().clone()
    if isinstance(value,np.ndarray):
        if value.dtype.hasobject or not np.isfinite(value).all():
            raise ValueError('Nonfinite/object checkpoint array')
        return value.copy()
    if isinstance(value,dict): return {key:cpu_state(item) for key,item in value.items()}
    if isinstance(value,tuple): return tuple(cpu_state(item) for item in value)
    if isinstance(value,list): return [cpu_state(item) for item in value]
    if value is None or type(value) in (str,int,float,bool):
        if type(value) is float and not __import__('math').isfinite(value):
            raise ValueError('Nonfinite checkpoint scalar')
        return value
    raise ValueError('Unsupported mutable/checkpoint object: '+type(value).__name__)


def validate_envelope(value,*,source_commit,recipe_sha256,owner,kind,progress):
    expected={'schema','source_commit','recipe_sha256','owner','kind','progress','state'}
    if (not isinstance(value,dict) or set(value)!=expected
            or value['schema']!='shared-window-training-state-v1'
            or value['source_commit']!=source_commit or value['recipe_sha256']!=recipe_sha256
            or value['owner']!=owner or value['kind']!=kind
            or type(value['progress']) is not int or value['progress']!=progress
            or not isinstance(value['state'],dict) or not value['state']):
        raise ValueError('Checkpoint source/recipe/ownership/progress changed')


class TorchCheckpointStore:
    def __init__(self,root,*,source_commit,recipe_sha256,max_total_bytes,
                 max_checkpoint_bytes,min_free_bytes,torch_module=None):
        if (not re.fullmatch('[0-9a-f]{40}',source_commit or '')
                or not re.fullmatch('[0-9a-f]{64}',recipe_sha256 or '')
                or any(type(v) is not int or v<=0 for v in
                       (max_total_bytes,max_checkpoint_bytes,min_free_bytes))
                or max_checkpoint_bytes>max_total_bytes):
            raise ValueError('Pinned source/recipe and positive explicit storage bounds required')
        self.root=Path(root).absolute(); reject_symlinks(self.root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.source=source_commit; self.recipe=recipe_sha256
        self.total_cap=max_total_bytes; self.checkpoint_cap=max_checkpoint_bytes; self.reserve=min_free_bytes
        self.torch=torch_module

    def _torch(self):
        if self.torch is None:
            import torch
            self.torch=torch
        return self.torch

    def _budget(self,incoming=0):
        size=0
        for path in self.root.iterdir():
            reject_symlinks(path)
            if not path.is_file(): raise ValueError('Unexpected nested checkpoint artifact')
            size+=path.stat().st_size
        if size+incoming>self.total_cap or shutil.disk_usage(self.root).free-incoming<self.reserve:
            raise MemoryError('Checkpoint cap/reserve reached; no implicit cleanup permitted')

    def save(self,state,*,owner,kind,progress,generation):
        if (kind not in ('cell','data') or not re.fullmatch('[a-z0-9_]+',owner or '')
                or not re.fullmatch('[a-z0-9_-]+',generation or '')
                or type(progress) is not int or not 0<=progress<=250000):
            raise ValueError('Canonical checkpoint owner/kind/generation/progress required')
        destination=self.root/f'{kind}-{owner}-{generation}.pt'
        reject_symlinks(destination)
        if destination.exists(): raise FileExistsError('Never overwrite a previous checkpoint generation')
        # Reserve the maximum *before* serialization, not after filling storage.
        self._budget(self.checkpoint_cap)
        snapshot=cpu_state(state)
        envelope=dict(schema='shared-window-training-state-v1',source_commit=self.source,
                      recipe_sha256=self.recipe,owner=owner,kind=kind,progress=progress,state=snapshot)
        validate_envelope(envelope,source_commit=self.source,recipe_sha256=self.recipe,
                          owner=owner,kind=kind,progress=progress)
        fd,name=tempfile.mkstemp(prefix='.staging-',dir=self.root)
        temporary=Path(name)
        try:
            with os.fdopen(fd,'wb') as handle:
                self._torch().save(envelope,handle); handle.flush(); os.fsync(handle.fileno())
            size=temporary.stat().st_size
            if not 0<size<=self.checkpoint_cap:
                raise MemoryError('Serialized checkpoint exceeds declared bound')
            self._budget()
            # Hard-link publication refuses an existing destination atomically;
            # never replace old state even if another writer races this one.
            os.link(temporary,destination)
            directory=os.open(self.root,os.O_DIRECTORY)
            try: os.fsync(directory)
            finally: os.close(directory)
            with destination.open('rb') as handle:
                digest=hashlib.file_digest(handle,'sha256').hexdigest()
            return dict(path=str(destination),sha256=digest,bytes=size)
        finally:
            # Only this function's newly created uncommitted staging file.
            if temporary.exists(): temporary.unlink()

    def load(self,reference,*,owner,kind,progress):
        if (not isinstance(reference,dict) or set(reference)!={'path','sha256','bytes'}
                or not re.fullmatch('[0-9a-f]{64}',reference.get('sha256',''))
                or type(reference.get('bytes')) is not int
                or not 0<reference['bytes']<=self.checkpoint_cap):
            raise ValueError('Complete bounded checkpoint reference required')
        path=Path(reference['path']); reject_symlinks(path); path.relative_to(self.root)
        if path.parent!=self.root or '..' in path.parts or not path.is_file():
            raise ValueError('Checkpoint outside exact owned store')
        # Verify and deserialize from the same opened handle, preventing a path
        # replacement between hash check and trusted full-state pickle load.
        with path.open('rb') as handle:
            before=os.fstat(handle.fileno())
            if before.st_size!=reference['bytes'] or hashlib.file_digest(handle,'sha256').hexdigest()!=reference['sha256']:
                raise ValueError('Checkpoint size/body changed')
            handle.seek(0)
            value=self._torch().load(handle,map_location='cpu',weights_only=False)
            after=os.fstat(handle.fileno())
            if (before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):
                raise ValueError('Checkpoint modified while loading')
        validate_envelope(value,source_commit=self.source,recipe_sha256=self.recipe,
                          owner=owner,kind=kind,progress=progress)
        return value['state']
