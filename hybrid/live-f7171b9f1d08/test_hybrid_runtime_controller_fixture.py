#!/usr/bin/env python3
"""CPU integration fixture: original joint controller with one real Hybrid runtime cell."""
import hashlib
import json
import tempfile
from pathlib import Path
import sys

import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from hybrid_native_runtime import HybridNativeRuntime,load_checkpoint
from shared_window_controller import SharedTrainingController
from shared_window_plan import canonical_sha
from shared_window_training_journal import TrainingWindowJournal
from shared_window_rng import rng_digest

START=90523
WINDOW_SHA='a'*64
PROTOCOL_SHA=canonical_sha({'fixture':'producer-format-v1'})
POOL_SHA='b'*64

class Tiny(nn.Module):
    def __init__(self):
        super().__init__(); self.xfeat=nn.ModuleList([nn.Linear(1,1,bias=False)])
        self.head=nn.Linear(1,1)
    def parameters(self,recurse=True): return super().parameters(recurse)
class Context(nn.Module):
    def __init__(self): super().__init__(); self.linear=nn.Linear(1,1)
class Model(nn.Module):
    def __init__(self): super().__init__(); self.tiny=Tiny(); self.context=Context()

def forward(tiny,context,a,b):
    value=(a.mean((1,2,3),keepdim=False)+b.mean((1,2,3),keepdim=False)).view(-1,1)
    return {'prediction':context.linear(tiny.head(tiny.xfeat[0](value)))},None

def objective(output,pair):
    return ((output['prediction']-pair['target'])**2).mean()

def make_runtime():
    return HybridNativeRuntime(Model(),objective,run_id='hybrid-controller-fixture',
        recipe={'fixture':'actual-torch-optimizer-and-controller-contract'},
        lr_tiny=.02,lr_context=.02,fixture_forward=forward)

def data_state(cursor):
    rng={'fixture_rng_cursor':cursor}
    return {'schema':'shared-author-decoder-state-v1','protocol_sha256':PROTOCOL_SHA,
        'pool_identity_sha256':POOL_SHA,'next_batch_index':cursor,'rng':rng,'rng_sha256':rng_digest(rng)}
def write_json(root,name,value):
    path=root/name; path.parent.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode(); path.write_bytes(raw)
    return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
def load_data(ref,progress):
    state=json.loads(Path(ref['path']).read_text())
    if state['next_batch_index']!=progress: raise ValueError('fixture producer cursor mismatch')
    return state

class FixtureOriginalFormatProducer:
    """Small fixture implementing the original decoder plan/get/checkpoint shape."""
    def __init__(self,root,cursor): self.root=root; self.cursor=cursor; self.pending=set()
    def data_state(self): return data_state(self.cursor)
    def plan(self,n):
        requests=[]
        for i in range(n):
            index=self.cursor+i
            requests.append({'window_sha256':WINDOW_SHA,'batch_index':index,
                'pair_ids':[f'fixture-pair-{index}-{j}' for j in range(8)],
                'augmentation_sha256':canonical_sha({'fixture_rng_cursor':self.cursor,'batch':index})})
        return {'window_sha256':WINDOW_SHA,'start_batch_index':self.cursor,'batches':requests}
    def get(self,window_sha,batch_index,pair_ids,augmentation_sha):
        request=self.plan(1)['batches'][0]
        if (window_sha,batch_index,pair_ids,augmentation_sha)!=(request['window_sha256'],request['batch_index'],request['pair_ids'],request['augmentation_sha256']):
            raise ValueError('producer request differs from pinned plan')
        identity=dict(request,input_sha256=canonical_sha({'fixture_input':batch_index}))
        torch.manual_seed(100+batch_index)
        batch={'im_A':torch.randn(8,1,2,2),'im_B':torch.randn(8,1,2,2),
            'target':torch.randn(8,1)}
        self.cursor+=1; self.pending.add(batch_index)
        return identity,batch
    def ack(self,identity,consumer):
        if identity['batch_index'] not in self.pending: raise ValueError('unknown fixture batch')
    def checkpoint_endpoint(self,plan):
        if self.cursor!=plan['start_batch_index']+len(plan['batches']): raise ValueError('bad data endpoint')
        self.pending.clear(); return write_json(self.root,f'data-end-{self.cursor}.json',data_state(self.cursor))

class HybridControllerWorker:
    def __init__(self,root,data_identity,fail_checkpoint_once=False):
        self.root=root; self.data_identity=data_identity; self.runtime=make_runtime(); self.fail_checkpoint_once=fail_checkpoint_once
    def restore(self,states):
        for cell,row in states.items():
            state=load_checkpoint(row['checkpoint']['path'])
            self.runtime=make_runtime(); self.runtime.restore_controller_state(state,data_identity=state['data_identity'])
            self.data_identity=state['data_identity']
        return sorted(states)
    def consume(self,identity,batch,cells):
        if cells!=['hybrid_native']: raise ValueError('worker must own only Hybrid cell')
        result=self.runtime.controller_consume(identity,batch)
        return {'hybrid_native':result}
    def checkpoints(self,cells):
        if self.fail_checkpoint_once:
            self.fail_checkpoint_once=False
            raise RuntimeError('injected Hybrid checkpoint publication failure')
        result={}
        for cell in cells:
            path=self.root/f'hybrid-{self.runtime.next_batch}-{hashlib.sha256(str(torch.rand(())).encode()).hexdigest()[:8]}.pt'
            self.runtime.controller_checkpoint(path)
            raw=path.read_bytes(); result[cell]={'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
        return result

def tensor_hash(runtime):
    return canonical_sha({k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in runtime.model.state_dict().items()})

def main():
    root=Path(tempfile.mkdtemp(prefix='hybrid-runtime-controller-'))
    journal_root=root/'journal'; journal_root.mkdir()
    recipe=canonical_sha({'hybrid':'one-cell','start':START})
    data_identity={'source_manifest_sha256':WINDOW_SHA,'data_files_sha256':{},
        'augmentation_sha256':'c'*64,'window_sha256':WINDOW_SHA,'window_end':START+2}
    runtime=make_runtime(); init=runtime.controller_initial_state(data_identity)
    cp=root/'journal'/'initial.pt'; runtime.controller_checkpoint(cp)
    raw=cp.read_bytes(); initial_ref={'path':str(cp),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    initial_data=write_json(journal_root,'data-start.json',data_state(START))
    journal=TrainingWindowJournal(journal_root,recipe,protocol_sha256=PROTOCOL_SHA,
        pool_sha256=POOL_SHA,data_loader=load_data,cell_specs=[runtime.controller_cell_spec()])
    journal.initialize({'hybrid_native':initial_ref},initial_data,start_batch_index=START)
    groups=[['hybrid_native']]
    producer=FixtureOriginalFormatProducer(journal_root,START)
    worker=HybridControllerWorker(journal_root,data_identity)
    ctl=SharedTrainingController(journal,producer,[worker],groups)
    plan=producer.plan(1); first=ctl.run_window(plan)
    first_j=journal.load(); first_state=load_checkpoint(first_j['cells']['hybrid_native']['checkpoint']['path'])
    first_hash=canonical_sha({k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in first_state['model'].items()})
    if first_j['next_batch_index']!=START+1 or first_state['next_batch']!=START+1: raise AssertionError('first joint cursor mismatch')
    plan2=producer.plan(1); worker2=HybridControllerWorker(journal_root,data_identity,fail_checkpoint_once=True)
    ctl2=SharedTrainingController(journal,producer,[worker2],groups)
    try: ctl2.run_window(plan2)
    except RuntimeError as e:
        if 'injected Hybrid checkpoint' not in str(e): raise
    else: raise AssertionError('injected interruption not observed')
    mid=journal.load()
    if mid['next_batch_index']!=START+1 or mid['active_window'] is None or mid['active_window']['completed_cells']:
        raise AssertionError('failed Hybrid checkpoint should leave window active and model commit absent')
    if journal.committed_data_state()['next_batch_index']!=START+1: raise AssertionError('data cursor advanced on failed transaction')
    # Restart producer/RNG from the committed endpoint, then retry exact request.
    producer=FixtureOriginalFormatProducer(journal_root,journal.committed_data_state()['next_batch_index'])
    retry_worker=HybridControllerWorker(journal_root,data_identity)
    retry=SharedTrainingController(journal,producer,[retry_worker],groups).run_window(plan2)
    final=journal.load(); final_state=load_checkpoint(final['cells']['hybrid_native']['checkpoint']['path'])
    final_hash=canonical_sha({k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in final_state['model'].items()})
    if final['next_batch_index']!=START+2 or journal.committed_data_state()['next_batch_index']!=START+2 or final_state['next_batch']!=START+2:
        raise AssertionError('final data/model/journal cursors diverged')
    if final_state['updates']!=2 or first_hash==final_hash: raise AssertionError('Hybrid optimizer did not advance across both windows')
    if len(final_state['optimizer']['state'])==0: raise AssertionError('AdamW state did not persist')
    receipt={'status':'passed-hybrid-runtime-shared-controller-fixture','scope':'actual HybridNativeRuntime + torch model/AdamW, original copied SharedTrainingController + generalized TrainingWindowJournal; fixture producer/data and fixture objective/forward; no official decoder or Ray claim',
        'cell_contract':[runtime.controller_cell_spec()],'not_lg_cells':True,'cursors':[first['next_batch_index'],retry['next_batch_index']],
        'model_cursor':final_state['next_batch'],'data_cursor':journal.committed_data_state()['next_batch_index'],
        'optimizer_updates':final_state['updates'],'optimizer_state_entries':len(final_state['optimizer']['state']),
        'model_sha256_before_after':{'first':first_hash,'final':final_hash},'interruption':'failed before Hybrid checkpoint commit; retry restored preceding durable Hybrid checkpoint; no committed step was replayed',
        'final_data_rng_sha256':journal.committed_data_state()['rng_sha256'],'checkpoint':final['cells']['hybrid_native']['checkpoint'],
        'checkpoint_root':str(root)}
    out=ROOT/'results'/'hybrid-runtime-controller-fixture-20261205'; out.mkdir(parents=True,exist_ok=True)
    dest=out/'receipt.json'
    if dest.exists(): dest=out/f'receipt-{os.getpid()}.json'
    dest.write_text(json.dumps(receipt,indent=2)+'\n'); print(json.dumps(receipt,indent=2))
if __name__=='__main__':
    import os
    main()
