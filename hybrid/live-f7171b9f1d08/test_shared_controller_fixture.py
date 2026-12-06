#!/usr/bin/env python3
"""CPU fixture for the original shared-window controller/journal with Hybrid-shaped workers.

The producer is intentionally a deterministic fixture; this validates controller
transactions and restore semantics, not the original Ray data service.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import uuid

ROOT=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(ROOT))
from shared_window_plan import canonical_sha, matrix_specs
from shared_window_training_journal import TrainingWindowJournal
from shared_window_controller import SharedTrainingController
from shared_window_rng import rng_digest

MANIFEST='a'*64
DATA_PROTOCOL={'schema':'fixture-native-data-v1'}
POOL_SHA='b'*64


def write_state(root, name, value):
    path=root/name
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'))+'\n').encode()
    path.write_bytes(raw)
    return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}


def read_data(ref, progress):
    value=json.loads(Path(ref['path']).read_text())
    if value['next_batch_index']!=progress: raise ValueError('fixture data cursor mismatch')
    return value


def data_state(cursor):
    rng={'python_state':['fixture',cursor]}
    return {'schema':'shared-author-decoder-state-v1','protocol_sha256':canonical_sha(DATA_PROTOCOL),
            'pool_identity_sha256':POOL_SHA,'next_batch_index':cursor,'rng':rng,'rng_sha256':rng_digest(rng)}


class FixtureProducer:
    def __init__(self,root,start):
        self.root=root; self.cursor=start; self.pending=set()
    def data_state(self): return data_state(self.cursor)
    def plan(self,n):
        batches=[]
        for i in range(n):
            idx=self.cursor+i
            batches.append({'window_sha256':MANIFEST,'batch_index':idx,'pair_ids':[f'fixture-{idx}-{j}' for j in range(8)],
                'augmentation_sha256':canonical_sha({'rng':data_state(self.cursor)['rng_sha256'],'batch':idx})})
        return {'window_sha256':MANIFEST,'start_batch_index':self.cursor,'batches':batches}
    def get(self,window_sha,batch_index,pair_ids,augmentation_sha):
        req=self.plan(1)['batches'][0]
        if (window_sha,batch_index,pair_ids,augmentation_sha)!=(req['window_sha256'],req['batch_index'],req['pair_ids'],req['augmentation_sha256']):
            raise ValueError('fixture producer plan mismatch')
        identity=dict(req,input_sha256=canonical_sha({'batch':batch_index,'payload':'fixture'}))
        self.cursor+=1; self.pending.add(batch_index)
        return identity,{'fixture_batch':batch_index}
    def ack(self,identity,consumer):
        if identity['batch_index'] not in self.pending: raise ValueError('unknown fixture batch ack')
        # Two controller consumers acknowledge same batch; cursor remains consumed.
    def checkpoint_endpoint(self,plan):
        if self.cursor!=plan['start_batch_index']+len(plan['batches']): raise ValueError('bad endpoint cursor')
        ref=write_state(self.root,f'data/end-{self.cursor}.json',self.data_state())
        self.pending.clear()
        return ref


class HybridFixtureWorker:
    """Worker adapter surface consumed by original SharedTrainingController."""
    def __init__(self,root,side,fail_checkpoint_once=False):
        self.root=root; self.side=side; self.states={}; self.fail_checkpoint_once=fail_checkpoint_once
        self.calls=0
    def restore(self,states):
        for cell,row in states.items():
            ref=row['checkpoint']
            self.states[cell]=json.loads(Path(ref['path']).read_text())
        return sorted(states)
    def consume(self,identity,batch,cells):
        self.calls+=1; receipt={}
        for cell in cells:
            trainable=next(s['trainable'] for s in matrix_specs() if s['cell_id']==cell)
            state=self.states[cell]
            if trainable: state['updates']+=1
            state['last_batch']=identity['batch_index']
            receipt[cell]={'input_identity_sha256':canonical_sha(identity),
                'optimizer_updates':int(trainable),'loss':0.25 if trainable else 0.0,
                'parameters_validated':True}
        return receipt
    def checkpoints(self,cells):
        if self.fail_checkpoint_once:
            self.fail_checkpoint_once=False
            raise RuntimeError('injected interruption after partial worker commit')
        refs={}
        for cell in cells:
            state=self.states[cell]
            token=canonical_sha({'cell':cell,'state':state})[:16]
            refs[cell]=write_state(self.root,f'cells/{cell}-{token}.json',state)
        return refs


def worker_states(root):
    specs=matrix_specs();groups=[[s['cell_id'] for s in specs[:8]],[s['cell_id'] for s in specs[8:]]]
    refs={}; states={}
    for spec in specs:
        state={'updates':90523 if spec['trainable'] else 0,'last_batch':None}
        states[spec['cell_id']]=state
        refs[spec['cell_id']]=write_state(root/'journal',f'initial/{spec["cell_id"]}.json',state)
    return groups,refs,states


def new_journal(root,recipe_sha):
    return TrainingWindowJournal(root/'journal',recipe_sha,protocol_sha256=canonical_sha(DATA_PROTOCOL),
        pool_sha256=POOL_SHA,data_loader=read_data,cell_specs=matrix_specs())


def main():
    base=Path(tempfile.mkdtemp(prefix='hybrid-shared-window-fixture-'))
    try:
        recipe=canonical_sha({'fixture':'hybrid-shared-window-adapter-v1','manifest':MANIFEST})
        groups,initial_refs,initial_states=worker_states(base)
        start=90523
        initial_data=write_state(base/'journal','data/initial.json',data_state(start))
        journal=new_journal(base,recipe);journal.initialize(initial_refs,initial_data,start_batch_index=start)
        windows=[]
        # First adjacent one-batch window commits normally.
        producer=FixtureProducer(base/'journal',start)
        workers=[HybridFixtureWorker(base/'journal',0),HybridFixtureWorker(base/'journal',1)]
        controller=SharedTrainingController(journal,producer,workers,groups)
        plan=producer.plan(1); outcome=controller.run_window(plan); windows.append(outcome['next_batch_index'])
        # Begin second adjacent window; one worker's immutable checkpoints are committed,
        # the other fails, leaving active journal/data cursor at the prior transaction.
        producer=FixtureProducer(base/'journal',start+1)
        workers=[HybridFixtureWorker(base/'journal',0),HybridFixtureWorker(base/'journal',1,fail_checkpoint_once=True)]
        controller=SharedTrainingController(journal,producer,workers,groups)
        plan=producer.plan(1)
        try: controller.run_window(plan)
        except RuntimeError as exc:
            if 'injected interruption' not in str(exc): raise
        else: raise AssertionError('interruption was not injected')
        mid=journal.load()
        if mid['next_batch_index']!=start+1 or mid['active_window'] is None or not mid['active_window']['completed_cells']:
            raise AssertionError('expected partial durable window state')
        if mid['data_checkpoint']!=journal.load()['data_checkpoint'] or journal.committed_data_state()['next_batch_index']!=start+1:
            raise AssertionError('interruption changed committed producer cursor/data RNG')
        completed_before=set(mid['active_window']['completed_cells'])
        updates_before={cell:mid['cells'][cell]['updates'] for cell in completed_before}
        # Restart from committed data start. Actual producer stream is reconstructed
        # from the journal checkpoint, as in SharedTrainingController contract.
        committed=journal.committed_data_state()
        producer=FixtureProducer(base/'journal',committed['next_batch_index'])
        workers=[HybridFixtureWorker(base/'journal',0),HybridFixtureWorker(base/'journal',1)]
        controller=SharedTrainingController(journal,producer,workers,groups)
        resumed=controller.run_window(plan)
        windows.append(resumed['next_batch_index'])
        final=journal.load()
        if final['next_batch_index']!=start+2 or final['active_window'] is not None:
            raise AssertionError('joint cursor/data state did not advance twice')
        if journal.committed_data_state()['next_batch_index']!=start+2:
            raise AssertionError('durable data RNG/cursor not committed with training cursor')
        if any(final['cells'][cell]['updates']!=updates_before[cell] for cell in completed_before):
            raise AssertionError('Committed cells were replayed instead of skipped during resumed window')
        out=ROOT/'results'/'shared-controller-fixture-20261205'
        out.mkdir(parents=True,exist_ok=True)
        receipt={'status':'passed-original-controller-journal-fixture','scope':'CPU fixture producer + Hybrid-shaped worker adapter; no Ray or original producer claim',
            'controller':'SharedTrainingController imported from copied original implementation',
            'journal':'TrainingWindowJournal v2 imported from copied original implementation',
            'window_next_batch_cursors':windows,'interruption':'partial cell checkpoints committed; data cursor/RNG remained at prior endpoint; restarted workers resumed without duplicate committed cell updates',
            'interrupted_completed_cells':sorted(completed_before),'interrupted_cell_updates':updates_before,
            'final_data_cursor':journal.committed_data_state()['next_batch_index'],
            'final_data_rng_sha256':journal.committed_data_state()['rng_sha256'],
            'committed_cells':len(final['cells']),'checkpoint_dir':str(base)}
        receipt_path=out/('receipt-'+uuid.uuid4().hex+'.json')
        receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
        (out/'latest-receipt.txt').write_text(receipt_path.name+'\n')
        print(json.dumps(receipt,indent=2))
    finally:
        # Preserve fixture checkpoint tree because its receipt references its files.
        pass

if __name__=='__main__': main()
