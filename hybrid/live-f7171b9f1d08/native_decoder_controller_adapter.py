"""Controller producer bridge for the retained NativeWindowDecoder."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from shared_window_plan import canonical_sha
from shared_window_rng import rng_digest


def batch_input_sha(batch):
    digest=hashlib.sha256()
    for key in ('im_A','im_B','im_A_depth','im_B_depth','K1','K2','T_1to2'):
        value=batch[key]
        if hasattr(value,'detach'):
            value=value.detach().cpu().contiguous().numpy()
        digest.update(key.encode()+b'\0')
        digest.update(str(value.dtype).encode()+b'\0')
        digest.update(str(value.shape).encode()+b'\0')
        digest.update(value.tobytes())
    return digest.hexdigest()


class NativeDecoderControllerProducer:
    """Thin plan/get/checkpoint bridge; decoder and dataset stay producer-owned."""
    def __init__(self, decoder, *, root, protocol_sha256, pool_sha256):
        self.decoder=decoder
        self.root=Path(root).absolute()
        self.protocol_sha256=protocol_sha256
        self.pool_sha256=pool_sha256
        self.pending=set()

    def data_state(self):
        return copy.deepcopy(self.decoder.checkpoint())

    def plan(self,count):
        return self.decoder.plan(count)

    def get(self,window_sha256,batch_index,pair_ids,augmentation_sha256):
        request=self.plan(1)['batches'][0]
        expected=(request['window_sha256'],request['batch_index'],request['pair_ids'],request['augmentation_sha256'])
        actual=(window_sha256,batch_index,pair_ids,augmentation_sha256)
        if actual!=expected:
            raise ValueError('Controller request differs from NativeWindowDecoder plan')
        batch=self.decoder(batch_index)
        identity=dict(request,input_sha256=batch_input_sha(batch))
        self.pending.add(batch_index)
        return identity,batch

    def ack(self,identity,consumer):
        index=identity['batch_index']
        if index not in self.pending:
            raise ValueError('Acknowledgement for unknown native decoder batch')

    def checkpoint_endpoint(self,plan):
        end=plan['start_batch_index']+len(plan['batches'])
        if self.decoder.next_batch!=end:
            raise ValueError('Native decoder did not consume exact controller window')
        state=self.decoder.checkpoint()
        raw=(json.dumps(_json_rng(state),sort_keys=True,separators=(',',':'))+'\n').encode()
        self.root.mkdir(parents=True,exist_ok=True)
        path=self.root/f'data-end-{end}-{hashlib.sha256(raw).hexdigest()}.json'
        if path.exists():
            if path.read_bytes()!=raw: raise FileExistsError('Data endpoint generation collision')
        else:
            path.write_bytes(raw)
        self.pending.clear()
        return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}


def _json_rng(value):
    """Encode Python/NumPy RNG values safely without pickle."""
    import numpy as np
    if isinstance(value,dict): return {str(k):_json_rng(v) for k,v in value.items()}
    if isinstance(value,tuple): return {'__tuple__':[_json_rng(v) for v in value]}
    if isinstance(value,list): return [_json_rng(v) for v in value]
    if isinstance(value,np.ndarray): return {'__ndarray__':value.tolist(),'dtype':str(value.dtype)}
    if hasattr(value,'detach'):
        arr=value.detach().cpu().contiguous().numpy()
        return {'__ndarray__':arr.tolist(),'dtype':str(arr.dtype)}
    return value


def _restore_rng(value):
    import numpy as np
    import torch
    if isinstance(value,dict) and set(value)=={'__tuple__'}:
        return tuple(_restore_rng(v) for v in value['__tuple__'])
    if isinstance(value,dict) and set(value)=={'__ndarray__','dtype'}:
        return np.asarray(value['__ndarray__'],dtype=value['dtype'])
    if isinstance(value,dict): return {k:_restore_rng(v) for k,v in value.items()}
    if isinstance(value,list): return [_restore_rng(v) for v in value]
    return value


def load_decoder_state(ref,progress):
    value=json.loads(Path(ref['path']).read_text())
    rng=_restore_rng(value['rng'])
    if value['next_batch_index']!=progress:
        raise ValueError('Saved native decoder cursor differs from journal progress')
    return {**value,'rng':rng,'rng_sha256':rng_digest(rng)}
