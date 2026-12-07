"""One GPU, independently optimized cells, one staged batch, independent RNG."""
import time
import shutil
from pathlib import Path
import torch
import numpy as np
from hybrid_native_runtime import capture_rng, restore_rng, load_checkpoint
from hybrid_long_run_policy import SHARED_RESERVE_BYTES
from hybrid_cuda_prefetch import CudaBatchPrefetch, StagedBatch, prefetch_setting

class ContextMatrixWorker:
    gpu_reservation=1
    def __init__(self,runtimes,journal,model_root,sha,device):
        self.runtimes=runtimes; self.journal=journal
        self.model_root=Path(model_root); self.sha=sha; self.device=device
        self.pending_identity=None; self.active=[]; self.rng={}
        enabled,limit=prefetch_setting()
        self.gpu_prefetch_enabled=enabled and torch.device(device).type=='cuda'
        self.prefetch=CudaBatchPrefetch(device,limit) if self.gpu_prefetch_enabled else None
        self.gpu_stage_max_bytes=limit

    def bind_window(self,identity):
        self.pending_identity=identity

    def restore(self,states):
        if not set(states)<=set(self.runtimes): raise ValueError('Unknown matrix cell')
        if states and self.pending_identity is None: raise ValueError('Window identity not bound')
        self.active=sorted(states)
        for cell in self.active:
            row=states[cell]
            self.journal.checkpoint(row['checkpoint'])
            state=load_checkpoint(row['checkpoint']['path'])
            runtime=self.runtimes[cell]
            runtime.restore_controller_state(state,data_identity=state['data_identity'])
            runtime.controller_bind_window(self.pending_identity)
            if runtime.updates!=row['updates']: raise ValueError('Restored cell progress mismatch')
            self.rng[cell]=capture_rng()
        self.pending_identity=None
        return self.active

    def _stage(self,v):
        if isinstance(v,np.ndarray): v=torch.from_numpy(np.array(v,copy=True,order='C'))
        if torch.is_tensor(v): return v.to(self.device)
        if isinstance(v,dict): return {k:self._stage(x) for k,x in v.items()}
        if isinstance(v,tuple): return tuple(self._stage(x) for x in v)
        if isinstance(v,list): return [self._stage(x) for x in v]
        return v

    def stage_for_prefetch(self,identity,batch):
        if not self.gpu_prefetch_enabled: return batch
        return self.prefetch.stage(identity,batch)

    def consume(self,identity,batch,cells):
        if sorted(cells)!=self.active: raise ValueError('Wrong pending cell ownership')
        if not cells:return {}
        start=time.monotonic()
        if self.gpu_prefetch_enabled:
            if not isinstance(batch,StagedBatch):
                raise ValueError('Async controller must provide a staged GPU batch')
            payload,transfer=self.prefetch.acquire(identity,batch)
        else:
            payload=self._stage(batch)
            if torch.device(self.device).type=='cuda': torch.cuda.current_stream(self.device).synchronize()
            seconds=time.monotonic()-start
            transfer=dict(gpu_prefetch_enabled=False,shared_h2d_wall_seconds=seconds,
                shared_h2d_exposed_wait_seconds=seconds,shared_h2d_cuda_seconds=None,
                h2d_ready_before_consume=None,shared_h2d_prefetch_lead_seconds=None,
                shared_h2d_bytes=None)
        result={}
        for cell in cells:
            restore_rng(self.rng[cell])
            begin=time.monotonic()
            row=self.runtimes[cell].controller_consume(identity,payload)
            # One effective-batch optimizer update, including forward/backward,
            # loss checks and optimizer work. Not pure GPU kernel time.
            if torch.device(self.device).type=='cuda': torch.cuda.current_stream(self.device).synchronize()
            row['cell_step_wall_seconds']=time.monotonic()-begin
            self.rng[cell]=capture_rng()
            row['cell_wall_seconds']=time.monotonic()-begin
            row.update(transfer)
            result[cell]=row
        return result

    def checkpoints(self,cells):
        if sorted(cells)!=self.active: raise ValueError('Wrong pending checkpoint ownership')
        result={}
        for cell in cells:
            runtime=self.runtimes[cell]
            restore_rng(self.rng[cell])
            if shutil.disk_usage(self.model_root).free<SHARED_RESERVE_BYTES+128*2**20:
                raise MemoryError('Hybrid model checkpoint shared reserve reached')
            path=self.model_root/f'{cell}-{runtime.next_batch}-{time.time_ns()}.pt'
            runtime.controller_checkpoint(path)
            result[cell]={'path':str(path),'sha256':self.sha(path),'bytes':path.stat().st_size}
        return result
