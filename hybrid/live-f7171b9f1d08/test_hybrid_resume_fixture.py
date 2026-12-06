#!/usr/bin/env python3
"""Deterministic cursor/RNG/checkpoint contract tests using tiny torch modules."""
import hashlib
import json
import random
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

from hybrid_native_runtime import (HybridNativeRuntime, atomic_save_checkpoint,
                                   load_checkpoint, WINDOW_START)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__(); self.linear=nn.Linear(2,2); self.xfeat=nn.ModuleList([nn.Linear(2,2)])


class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.tiny=Tiny(); self.context=nn.Linear(2,2)


def objective(output, batch):
    return output[8]['flow'].square().mean()


def recipe():
    return {'source_manifest_sha256':'a'*64,'dataset':'fixture-v1'}


def identity(index, window='b'*64):
    return {'window_sha256':window,'batch_index':index,'pair_ids':[str(i) for i in range(8)],
            'augmentation_sha256':'c'*64,'input_sha256':hashlib.sha256(str(index).encode()).hexdigest()}


def data_identity():
    return {'source_manifest_sha256':'a'*64,'data_files_sha256':{'fixture':'d'*64},
            'augmentation_sha256':'c'*64,'window_sha256':'b'*64,'window_end':90524}


def main():
    torch.manual_seed(123); np.random.seed(123); random.seed(123)
    runtime=HybridNativeRuntime(Model(),objective,run_id='hybrid-fixture-v1',recipe=recipe())
    did=data_identity(); runtime.bind_data_identity(did)
    # Cursor advancement is independently testable without allocating native images.
    runtime.next_batch=WINDOW_START
    runtime.updates=0
    class BatchRuntime(HybridNativeRuntime):
        def validate_batch(self,batch): pass
    runtime=BatchRuntime(runtime.model,objective,run_id='hybrid-fixture-v1',recipe=recipe())
    runtime.bind_data_identity(did)
    # Stub the model forward/objective boundary while exercising cursor and optimizer step.
    import hybrid_native_runtime as module
    original=module.torch.nn.utils.clip_grad_norm_
    def fake_forward(tiny,a,b,adapter=None):
        x=tiny.linear(a); y=adapter(x)
        return {8:{'flow':y}},None
    import tiny_joint_context
    old_forward=tiny_joint_context.native_pair_forward
    tiny_joint_context.native_pair_forward=fake_forward
    try:
        runtime.validate_batch=lambda batch: None
        batch={'im_A':torch.ones(8,2),'im_B':torch.ones(8,2)}
        r0=runtime.step(batch,identity=identity(WINDOW_START))
        assert r0['next_batch']==WINDOW_START+1
        state=runtime.state_dict()
        rng_expected=state['rng']
        with tempfile.TemporaryDirectory(prefix='hybrid-checkpoint-test-') as td:
            path=Path(td)/'checkpoint.pt'
            atomic_save_checkpoint(path,state)
            try: atomic_save_checkpoint(path,state)
            except FileExistsError: pass
            else: raise AssertionError('existing checkpoint overwritten')
            loaded=load_checkpoint(path)
            safe_loaded=torch.load(path,map_location='cpu',weights_only=True)
            assert safe_loaded['schema']==loaded['schema']
            fresh=BatchRuntime(Model(),objective,run_id='hybrid-fixture-v1',recipe=recipe())
            fresh.load_state_dict(loaded,expected_data_identity=did)
            rng_expected=loaded['rng']
            import random as pyrandom
            py_expected=pyrandom.random(); np_expected=np.random.random(); torch_expected=torch.rand(1)
            import hybrid_native_runtime as rtmod
            rtmod.restore_rng(loaded['rng'])
            assert pyrandom.random()==py_expected and np.random.random()==np_expected
            assert torch.equal(torch.rand(1),torch_expected)
            # Replaying the prior source batch is blocked; only the saved cursor may proceed.
            try: fresh.step(batch,identity=identity(WINDOW_START))
            except ValueError: pass
            else: raise AssertionError('repeated batch accepted')
            fresh.step(batch,identity=identity(WINDOW_START+1))
            assert fresh.next_batch==WINDOW_START+2
            for change in ('window','manifest','run','recipe','cursor','rng'):
                broken=dict(loaded)
                if change=='window': broken['data_identity']=dict(did,window_sha256='e'*64)
                elif change=='manifest': broken['data_identity']=dict(did,source_manifest_sha256='f'*64)
                elif change=='run': broken['run_id']='hybrid-other-v1'
                elif change=='recipe': broken['recipe_sha256']='0'*64
                elif change=='cursor': broken['next_batch']+=1
                else: broken['rng']={}
                probe=BatchRuntime(Model(),objective,run_id='hybrid-fixture-v1',recipe=recipe())
                try: probe.load_state_dict(broken,expected_data_identity=did)
                except ValueError: pass
                else: raise AssertionError(change+' mismatch accepted')
            assert rng_expected.keys()==loaded['rng'].keys()
    finally:
        tiny_joint_context.native_pair_forward=old_forward
    print(json.dumps({'fixture':'passed','cursor_start':WINDOW_START,
        'cursor_after_one':WINDOW_START+1,'cursor_after_resume_update':WINDOW_START+2,
        'mismatch_rejections':['window','manifest','run','recipe','cursor','rng'],
        'atomic_overwrite_rejected':True},indent=2))

if __name__=='__main__': main()
