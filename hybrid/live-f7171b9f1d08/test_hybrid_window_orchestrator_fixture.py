#!/usr/bin/env python3
"""Two-window acquire/switch/recovery orchestration fixture for Hybrid worker."""
import copy
import hashlib
import json
import tempfile
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from hybrid_window_orchestrator import (HybridWindowOrchestrator,FixtureWindowSupplier,
    FixtureSwitchableProducer,run_original_ray_windows)
from shared_window_controller import SharedTrainingController
from shared_window_plan import canonical_sha
from shared_window_rng import rng_digest
from shared_window_training_journal import TrainingWindowJournal
from test_hybrid_runtime_controller_fixture import (START,WINDOW_SHA,make_runtime,FixtureOriginalFormatProducer,
    HybridControllerWorker,data_state,write_json,load_data)

class DecoderWindow:
    def __init__(self,start,end,manifest_sha,root):
        self.next_batch=start;self.manifest_sha=manifest_sha;self.native_root=str(root)
        self.manifest={'start_update':start,'prepared_updates':end-start,'pool_order_and_identity':['fixture-pool']}
        self.rows=list(range(start,end))
    def plan(self,n):
        return {'window_sha256':self.manifest_sha,'start_batch_index':self.next_batch,
          'batches':[{'window_sha256':self.manifest_sha,'batch_index':i,'pair_ids':[f'p{i}-{j}' for j in range(8)],
             'augmentation_sha256':canonical_sha({'cursor':self.next_batch,'index':i})} for i in range(self.next_batch,self.next_batch+n)]}
    def __call__(self,index):
        if index!=self.next_batch:raise ValueError('fixture decoder repeated/skipped cursor')
        self.next_batch+=1
        import torch
        torch.manual_seed(400+index)
        return {'im_A':torch.randn(8,1,2,2),'im_B':torch.randn(8,1,2,2),'im_A_depth':torch.ones(8,2,2),'im_B_depth':torch.ones(8,2,2),'K1':torch.eye(3).repeat(8,1,1),'K2':torch.eye(3).repeat(8,1,1),'T_1to2':torch.eye(4).repeat(8,1,1),'target':torch.randn(8,1)}
    def checkpoint(self):
        rng={'fixture_rng_cursor':self.next_batch}
        return {'schema':'shared-author-decoder-state-v1','protocol_sha256':PROTOCOL,
          'pool_identity_sha256':POOL,'next_batch_index':self.next_batch,'rng':rng,'rng_sha256':rng_digest(rng)}

PROTOCOL=canonical_sha({'fixture':'original-native-protocol-shape'})
POOL=canonical_sha(['fixture-pool'])

def main():
    root=Path(tempfile.mkdtemp(prefix='hybrid-window-orchestrator-'));jr=root/'journal';jr.mkdir()
    m1='a'*64;m2='b'*64
    windows=[{'start':START,'updates':1,'manifest_sha256':m1,'manifest_path':'m1','manifest_sha256_dup':m1,'acquisition_path':'a1','acquisition_sha256':'c'*64,'root':'s1'},
             {'start':START+1,'updates':1,'manifest_sha256':m2,'manifest_path':'m2','acquisition_path':'a2','acquisition_sha256':'d'*64,'root':'s2'}]
    supplier=FixtureWindowSupplier(windows)
    decoders={m1:DecoderWindow(START,START+1,m1,root),m2:DecoderWindow(START+1,START+2,m2,root)}
    producer=FixtureSwitchableProducer(decoders,initial_manifest_sha=m1)
    producer.journal_root=jr;producer.protocol_sha=PROTOCOL;producer.pool_sha=POOL
    # Match the toy objective's batch contract while retaining decoder plan/get/switch behavior.
    def manifest_loader(path,digest):
        w=next(w for w in windows if w['manifest_path']==path)
        return {'start_update':w['start'],'prepared_updates':w['updates'],'pool_order_and_identity':['fixture-pool']}
    def acquire_loader(path,digest):return {'fixture':path}
    def verify(acq,manifest,digest):return root/('native-'+str(manifest['start_update']))
    # Initial model/data durable state.
    identity={'source_manifest_sha256':m1,'data_files_sha256':{},'augmentation_sha256':'c'*64,'window_sha256':m1,'window_end':START+1}
    runtime=make_runtime();init=runtime.controller_initial_state(identity)
    cp=jr/'initial.pt';runtime.controller_checkpoint(cp)
    raw=cp.read_bytes();ref={'path':str(cp),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    ds=producer.data_state()
    dp=write_json(jr,'data-start.json',ds)
    recipe=canonical_sha({'fixture':'two-window-acquire-switch-recovery'})
    journal=TrainingWindowJournal(jr,recipe,protocol_sha256=PROTOCOL,pool_sha256=POOL,data_loader=load_data,
                                  cell_specs=[runtime.controller_cell_spec()])
    journal.initialize({'hybrid_native':ref},dp,start_batch_index=START)
    failures={'after_first':True}
    production_coordinator=None
    class Worker(HybridControllerWorker):
        def __init__(self,fail=False):super().__init__(jr,identity,fail_checkpoint_once=fail)
        def restore(self,states):
            for row in states.values():
                from hybrid_native_runtime import load_checkpoint
                state=load_checkpoint(row['checkpoint']['path'])
                self.runtime=make_runtime()
                # Bind the current manifest, but preserve source/data lineage across windows.
                next_identity=dict(identity,source_manifest_sha256=row_manifest_sha,
                    window_sha256=row_manifest_sha,window_end=row_end)
                self.runtime.restore_controller_state(state,data_identity=state['data_identity'])
                self.runtime.controller_bind_window(next_identity)
            return sorted(states)
    row_manifest_sha=m1;row_end=START+1
    class FakeRay:
        @staticmethod
        def get(value,timeout=None):return value
    class FakeMethod:
        def __init__(self,fn):self.fn=fn
        def remote(self,*args):return self.fn(*args)
    class FakeActor:
        def __init__(self,target,names):
            for name in names:setattr(self,name,FakeMethod(getattr(target,name)))
    supplier_actor=FakeActor(supplier,['acquire'])
    producer_actor=FakeActor(producer,['plan','get','ack','data_state','checkpoint_endpoint','switch_window'])
    def factory(prod):
        nonlocal row_manifest_sha,row_end
        row_manifest_sha=prod.active_sha
        row_end=next(w['start']+w['updates'] for w in windows if w['manifest_sha256']==prod.active_sha)
        return SharedTrainingController(journal,prod,[Worker(fail=(prod.active_sha==m2 and failures['after_first']))],[['hybrid_native']])
    orchestrator=HybridWindowOrchestrator(supplier=supplier,producer=producer,controller_factory=factory,
       manifest_loader=manifest_loader,acquisition_loader=acquire_loader,verify_acquired=verify,start=START,
       window_updates=1,next_window_updates=1)
    # First window commits; second window simulates checkpoint failure, then resume through same coordinator.
    class ControllerFactory:
        def __new__(cls,journal_arg,prod,worker_proxies,groups,prefetch_batches=0):
            return factory(prod)
    def controller_builder(journal_arg,prod,worker_proxies,groups,prefetch_batches=0):
        return factory(prod)
    holder=type('Holder',(),{})()
    interrupted=False
    try:
        outcomes=run_original_ray_windows(supplier_actor=supplier_actor,producer_actor=producer_actor,
           ray=FakeRay,journal=journal,worker_proxies=[Worker()],groups=[['hybrid_native']],
           manifest_loader=manifest_loader,acquisition_loader=acquire_loader,verify_acquired=verify,
           start=START,window_updates=1,windows=2,initial_manifest_sha=m1,timeout=None,
           controller_class=controller_builder,coordinator_callback=lambda c:setattr(holder,'coordinator',c))
    except RuntimeError as exc:
        if 'injected Hybrid checkpoint' not in str(exc):raise
        interrupted=True
    else:raise AssertionError('injected second-window checkpoint failure was not observed')
    if not interrupted:raise AssertionError('missing injected interruption')
    if holder.coordinator.cursor!=START+1:raise AssertionError('failed second window advanced coordinator cursor')
    failures['after_first']=False
    # Recreate producer, restore committed data endpoint, and replay pending window through same actor-adapter entry.
    recovered_decoders={m1:DecoderWindow(START,START+1,m1,root),m2:DecoderWindow(START+1,START+2,m2,root)}
    recovered_producer=FixtureSwitchableProducer(recovered_decoders,initial_manifest_sha=m1)
    recovered_producer.journal_root=jr;recovered_producer.protocol_sha=PROTOCOL;recovered_producer.pool_sha=POOL
    recovered_producer.restore_data_state(journal.committed_data_state())
    recovered_actor=FakeActor(recovered_producer,['plan','get','ack','data_state','checkpoint_endpoint','switch_window'])
    retry_supplier=FixtureWindowSupplier(windows[1:])
    retry_actor=FakeActor(retry_supplier,['acquire'])
    retry_holder=type('Holder',(),{})()
    retry=run_original_ray_windows(supplier_actor=retry_actor,producer_actor=recovered_actor,
       ray=FakeRay,journal=journal,worker_proxies=[Worker()],groups=[['hybrid_native']],
       manifest_loader=manifest_loader,acquisition_loader=acquire_loader,verify_acquired=verify,
       start=START+1,window_updates=1,windows=1,initial_manifest_sha=m1,
       controller_class=controller_builder,coordinator_callback=lambda c:setattr(retry_holder,'coordinator',c))
    if retry[0]['next_batch_index']!=START+2:raise AssertionError('recovered actor path failed commit')
    final=journal.load();data=journal.committed_data_state()
    if final['next_batch_index']!=START+2 or data['next_batch_index']!=START+2:
        raise AssertionError('joint cursor mismatch after recovered switch')
    if recovered_producer.decoder.next_batch!=START+2:raise AssertionError('producer cursor skipped/repeated')
    if final['cells']['hybrid_native']['updates']!=START+2:raise AssertionError('model updates not exact')
    receipt={'status':'passed-fixture-acquire-switch-hybrid-recovery','scope':'fixture supplier and switchable producer; real local acquire/switch coordinator; actual SharedTrainingController + joint journal + real HybridNativeRuntime toy optimizer; not Ray/official data',
       'acquire_calls':supplier.calls+retry_supplier.calls,'switches':producer.switches+recovered_producer.switches,
       'production_adapter_test':{'entry':'run_original_ray_windows','supplier_actor_method':'acquire','producer_actor_method':'switch_window',
           'ray_transport':'dependency-injected fake; fixture only','coordinator_cursor_after_failure':holder.coordinator.cursor},
       'committed_cursors':[START+1,START+2],
       'interruption':'second-window checkpoint publication failure; retried from journal start; no cursor advance before commit',
       'model_updates':final['cells']['hybrid_native']['updates'],'data_cursor':data['next_batch_index'],
       'producer_cursor':recovered_producer.decoder.next_batch,'final_data_rng_sha256':data['rng_sha256'],
       'journal':str(journal.path),'checkpoint':final['cells']['hybrid_native']['checkpoint'],
       'fixture_only':True}
    out=ROOT/'results'/'hybrid-window-orchestrator-fixture-20261205';out.mkdir(parents=True,exist_ok=True)
    dest=out/'receipt.json'
    if dest.exists():dest=out/f'receipt-{__import__("os").getpid()}.json'
    dest.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
