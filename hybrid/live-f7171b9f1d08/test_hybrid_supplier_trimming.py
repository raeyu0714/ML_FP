#!/usr/bin/env python3
"""Targeted storage-trim reacquisition test for HybridWindowOrchestrator."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from hybrid_window_orchestrator import HybridWindowOrchestrator
from hybrid_lg_training_window_journal import TrainingWindowJournal
from shared_window_plan import canonical_sha
from shared_window_rng import rng_digest

START=90523
PROTOCOL=canonical_sha({'fixture':'original-native-protocol-shape'})
POOL=canonical_sha(['fixture-pool'])


def save_data(root,cursor):
    value={'schema':'shared-author-decoder-state-v1','protocol_sha256':PROTOCOL,
           'pool_identity_sha256':POOL,'next_batch_index':cursor,
           'rng':{'cursor':cursor},'rng_sha256':rng_digest({'cursor':cursor})}
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode()
    path=root/f'data-{cursor}.json'
    path.write_bytes(raw)
    return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}


def load_data(reference,progress):
    raw=Path(reference['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=reference['sha256']:
        raise ValueError('data state hash mismatch')
    value=json.loads(raw)
    if value['next_batch_index']!=progress:raise ValueError('data state cursor mismatch')
    return value


class TrimSupplier:
    """Models WindowSupplier.acquire returning accepted contiguous prefixes."""
    def __init__(self,root):self.root=root;self.calls=[]
    def acquire(self,start,updates):
        self.calls.append((start,updates))
        accepted=min(updates,3 if start==START+8 else 4)
        window=self.root/f'window-{start:06d}';window.mkdir()
        native=window/'native_data';native.mkdir()
        (native/'Undistorted_SfM').mkdir();(native/'phoenix').mkdir()
        manifest={'start_update':start,'prepared_updates':accepted,
                  'pool_order_and_identity':['fixture-pool']}
        mp=window/'manifest.json';mp.write_text(json.dumps(manifest))
        acquisition={'native_data_root':str(native)}
        ap=window/'acquisition.json';ap.write_text(json.dumps(acquisition))
        return {'root':str(window),'manifest_path':str(mp),
                'manifest_sha256':hashlib.sha256(mp.read_bytes()).hexdigest(),
                'acquisition_path':str(ap),
                'acquisition_sha256':hashlib.sha256(ap.read_bytes()).hexdigest()}


class Producer:
    def __init__(self,initial_root,initial_manifest):
        self.cursor=START;self.manifest=initial_manifest;self.sha='initial';self.root=initial_root
        self.ids=[];self.switches=[]
    def window_identity(self):return self.sha
    def bind_initial_window(self,manifest,digest):
        if self.cursor!=manifest['start_update']:raise ValueError('initial cursor mismatch')
        self.manifest=manifest;self.sha=digest;return {'next_batch_index':self.cursor}
    def switch_window(self,manifest,digest,native):
        if manifest['start_update']!=self.cursor:raise ValueError('switch would skip/repeat cursor')
        self.manifest=manifest;self.sha=digest;self.root=native
        self.switches.append((self.cursor,digest))
    def plan(self,count):
        if self.cursor+count>self.manifest['start_update']+self.manifest['prepared_updates']:
            raise ValueError('plan exceeds acquired manifest')
        batches=[{'window_sha256':self.sha,'batch_index':i,'pair_ids':[f'{i}:{j}' for j in range(8)],
                  'augmentation_sha256':canonical_sha({'cursor':i})}
                 for i in range(self.cursor,self.cursor+count)]
        return {'window_sha256':self.sha,'start_batch_index':self.cursor,'batches':batches}
    def get(self,digest,index,pair_ids,augmentation_sha256):
        if digest!=self.sha or index!=self.cursor:raise ValueError('duplicate or skipped request')
        expected=[f'{index}:{j}' for j in range(8)]
        if pair_ids!=expected:raise ValueError('pair identity changed')
        self.ids.append((digest,index,tuple(pair_ids)));self.cursor+=1
        return {'identity':{'window_sha256':digest,'batch_index':index,
                'pair_ids':pair_ids,'augmentation_sha256':augmentation_sha256,
                'input_sha256':'a'*64},'batch':{'fixture':index}}
    def ack(self,*unused):return None
    def checkpoint_endpoint(self,plan):return save_data(DATA_ROOT,self.cursor)
    def data_state(self):return {'next_batch_index':self.cursor}


class FakeRay:
    @staticmethod
    def get(value,timeout=None):return value


class RemoteMethod:
    def __init__(self,fn):self.fn=fn
    def remote(self,*args):return self.fn(*args)


class Actor:
    def __init__(self,obj,names):
        for name in names:setattr(self,name,RemoteMethod(getattr(obj,name)))


class JournalProxy:
    def __init__(self,journal,producer):self.journal=journal;self.producer=producer
    def load(self):return self.journal.load()
    def begin(self,plan):return self.journal.begin(plan)
    def bind_batch(self,plan,identity):return self.journal.bind_batch(plan,identity)
    def commit_cell(self,*args,**kwargs):return self.journal.commit_cell(*args,**kwargs)
    def bind_active_supply(self,plan,supply):return self.journal.bind_active_supply(plan,supply)
    def commit_data_endpoint(self,plan,reference):return self.journal.commit_data_endpoint(plan,reference)
    def advance(self,plan):
        value=self.journal.commit_data_endpoint(plan,self.producer.checkpoint_endpoint(plan))
        return self.journal.advance(plan)


def main():
    global DATA_ROOT
    root=Path(tempfile.mkdtemp(prefix='hybrid-trim-reacquire-'))
    run_root=root/'run';(run_root/'models').mkdir(parents=True)
    DATA_ROOT=run_root/'data-state';DATA_ROOT.mkdir()
    source=root/'initial'/'nested'/'active-window';source.mkdir(parents=True)
    native=source/'native_data';native.mkdir()
    for marker in ('Undistorted_SfM','phoenix'): (native/marker).mkdir()
    initial={'start_update':START,'prepared_updates':8,'pool_order_and_identity':['fixture-pool']}
    manifest_path=source/'manifest.json';manifest_path.write_text(json.dumps(initial))
    acq={'native_data_root':str(native)};acq_path=source/'acquisition.json';acq_path.write_text(json.dumps(acq))
    initial_supply={'root':str(source),'manifest_path':str(manifest_path),
        'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'acquisition_path':str(acq_path),'acquisition_sha256':hashlib.sha256(acq_path.read_bytes()).hexdigest()}
    supplier_root=root/'supplier';supplier_root.mkdir()
    initial_owned=root.resolve()
    model_path=run_root/'models'/'initial.pt';model_path.write_bytes(b'fresh-zero-update-model')
    model_ref={'path':str(model_path),'sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
               'bytes':model_path.stat().st_size}
    dp=save_data(DATA_ROOT,START)
    journal=TrainingWindowJournal(run_root,canonical_sha({'fixture':'trim-boundary'}),
        protocol_sha256=PROTOCOL,pool_sha256=POOL,data_loader=load_data,
        cell_specs=[{'cell_id':'hybrid_native','trainable':True}])
    journal.initialize({'hybrid_native':model_ref},dp,start_batch_index=START)
    supplier=TrimSupplier(supplier_root)
    producer=Producer(native,initial);producer.bind_initial_window(initial,initial_supply['manifest_sha256'])
    proxy=JournalProxy(journal,producer)
    def manifest_loader(path,digest):
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('manifest hash mismatch')
        return json.loads(raw)
    def acquisition_loader(path,digest):
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('acquisition hash mismatch')
        return json.loads(raw)
    def verify(acquisition,manifest,digest,owned_root):
        result=Path(acquisition['native_data_root']).resolve(strict=True)
        if result.parent!=Path(owned_root).resolve(strict=True):raise ValueError('native root escaped acquired supply')
        return result
    class Controller:
        def __init__(self,journal,producer,workers,groups,prefetch_batches=0):self.journal=journal;self.producer=producer
        def run_window(self,plan):
            for request in plan['batches']:
                result=self.producer.get(request['window_sha256'],request['batch_index'],request['pair_ids'],request['augmentation_sha256'])
                identity,batch=result['identity'],result['batch']
                active=self.journal.load()['active_window']
                self.journal.bind_batch(active['identity'],identity)
            active=self.journal.load()['active_window']
            end=plan['start_batch_index']+len(plan['batches'])
            cp_path=run_root/'models'/f'model-{end}.pt'
            cp_path.write_bytes(f'model-{end}'.encode())
            cp={'path':str(cp_path),'sha256':hashlib.sha256(cp_path.read_bytes()).hexdigest(),
                'bytes':cp_path.stat().st_size}
            self.journal.commit_cell('hybrid_native',active['identity'],cp,
                optimizer_updates=len(plan['batches']))
            self.journal.commit_data_endpoint(plan,self.producer.checkpoint_endpoint(plan))
            state=self.journal.advance(plan)
            return {'next_batch_index':state['next_batch_index'],'updates':state['cells']['hybrid_native']['updates']}
    coord=HybridWindowOrchestrator(supplier=supplier,producer=producer,
        controller_factory=lambda p:Controller(proxy,p,[],[]),manifest_loader=manifest_loader,
        acquisition_loader=acquisition_loader,verify_acquired=verify,start=START,
        window_updates=50,next_window_updates=50,supplier_run_root=supplier_root,
        initial_owned_root=root.resolve(),expected_total_updates=16)
    coord.journal=proxy;coord.cursor=START
    coord.current=initial_supply;coord.initial_supply_root=source.resolve();coord.active_supply=str(source)
    coord.native_roots={initial_supply['manifest_sha256']:str(native)}
    # Initial 8 plus fitted 3, then bounded supplier continuations to 16.
    outcomes=coord.run(None,total_updates=16)
    state=journal.load();cursor=state['next_batch_index']
    assert cursor==START+16 and state['cells']['hybrid_native']['updates']==16
    assert [call[0] for call in supplier.calls]==[START+8,START+11,START+15]
    assert [call[1] for call in supplier.calls]==[8,5,1]
    assert [index for _,index,_ in producer.ids]==list(range(START,START+16))
    assert len(set((digest,index) for digest,index,_ in producer.ids))==16
    rows=state['committed_supplies']
    assert [(r['start_batch_index'],r['end_batch_index']) for r in rows]==[
        (START,START+8),(START+8,START+11),(START+11,START+15),(START+15,START+16)]
    assert journal.committed_data_state()['next_batch_index']==cursor
    assert cursor==START+16 and outcomes[-1]['updates']==16
    print(json.dumps({'status':'passed-storage-fit-reacquisition','optimizer_updates':16,
      'cursor':[START,cursor],'supplier_calls':supplier.calls,
      'committed_ranges':[(r['start_batch_index'],r['end_batch_index']) for r in rows],
      'unique_batch_indices':len(set(i for _,i,_ in producer.ids)),
      'journal_cursor':cursor,'data_cursor':journal.committed_data_state()['next_batch_index'],
      'fixture_scope':'source-derived supplier trimming semantics with actual joint journal/orchestrator; no Ray/official data'},indent=2))

if __name__=='__main__':main()
