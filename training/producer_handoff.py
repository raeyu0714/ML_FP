"""Lightweight producer-facing plan/ack interface for local integration fixtures."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import torch


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def load_producer(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file(): raise FileNotFoundError(path)
    return torch.load(path,map_location='cpu',weights_only=False)


class ProducerBatchSource:
    """Minimal producer method shape; data source implementation stays producer-owned."""
    def __init__(self, decoder, *, manifest_sha256, augmentation_sha256):
        self.decoder=decoder; self.window_sha256=manifest_sha256
        self.augmentation_sha256=augmentation_sha256; self.next_batch=decoder.next_batch
        self.receipts=[]

    def plan(self,count):
        plan=self.decoder.plan(count)
        if plan['start_batch_index']!=self.next_batch: raise ValueError('producer cursor mismatch')
        return plan

    def get(self,window_sha256,batch_index,pair_ids,augmentation_sha256):
        if (window_sha256!=self.window_sha256 or batch_index!=self.next_batch
                or augmentation_sha256!=self.augmentation_sha256): raise ValueError('producer request identity mismatch')
        planned=self.plan(1)['batches'][0]
        if planned['pair_ids']!=pair_ids: raise ValueError('producer pair order mismatch')
        batch=self.decoder(batch_index)
        self.next_batch+=1
        return batch

    def ack(self,identity,worker_id):
        self.receipts.append(dict(identity=copy.deepcopy(identity),worker_id=worker_id))

    def checkpoint(self): return self.decoder.checkpoint()


class HybridBatchConsumer:
    """Synchronous consumer with producer-style restore/consume/checkpoint calls."""
    def __init__(self,runtime,*,worker_id): self.runtime=runtime; self.worker_id=worker_id
    def consume(self,identity,batch,cells=None):
        if cells is not None and self.worker_id not in cells: raise ValueError('consumer not assigned batch')
        result=self.runtime.step(batch,identity=identity)
        return {self.worker_id:result}
    def checkpoints(self,cells=None):
        if cells is not None and self.worker_id not in cells: raise ValueError('consumer not assigned checkpoint')
        return {self.worker_id:self.runtime.state_dict()}
    def restore(self,states):
        state=states[self.worker_id]
        self.runtime.load_state_dict(state,expected_data_identity=state['data_identity'])
