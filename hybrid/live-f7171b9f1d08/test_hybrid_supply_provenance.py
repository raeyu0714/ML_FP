import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from hybrid_lg_training_window_journal import TrainingWindowJournal
from shared_window_plan import canonical_sha
from shared_window_rng import rng_digest

class SupplyProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp())
        self.protocol=canonical_sha({'test':'protocol'})
        self.pool=canonical_sha({'test':'pool'})
        self.journal_root=self.root/'journal'; self.journal_root.mkdir()
        self.data=self.journal_root/'data.json'
        state={'schema':'shared-author-decoder-state-v1','protocol_sha256':self.protocol,
            'pool_identity_sha256':self.pool,'next_batch_index':0,'rng':{'cursor':0}}
        state['rng_sha256']=rng_digest(state['rng'])
        raw=json.dumps(state,sort_keys=True).encode(); self.data.write_bytes(raw)
        self.data_ref={'path':str(self.data),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
        self.checkpoint=self.journal_root/'model.bin'; self.checkpoint.write_bytes(b'model')
        self.updated_checkpoint=self.journal_root/'model-updated.bin'; self.updated_checkpoint.write_bytes(b'model-updated')
        self.checkpoint_ref={'path':str(self.checkpoint),'sha256':hashlib.sha256(b'model').hexdigest(),'bytes':5}
        self.updated_checkpoint_ref={'path':str(self.updated_checkpoint),
            'sha256':hashlib.sha256(b'model-updated').hexdigest(),'bytes':13}
        self.journal=TrainingWindowJournal(self.journal_root,canonical_sha({'recipe':1}),
            protocol_sha256=self.protocol,pool_sha256=self.pool,data_loader=self.load_data,
            cell_specs=[{'cell_id':'hybrid_native','trainable':True}])
        self.journal.initialize({'hybrid_native':self.checkpoint_ref},self.data_ref)
        manifest_sha=hashlib.sha256(b'manifest').hexdigest()
        self.plan={'window_sha256':manifest_sha,'start_batch_index':0,'batches':[{
            'window_sha256':manifest_sha,'batch_index':0,'pair_ids':['p'+str(i) for i in range(8)],
            'augmentation_sha256':'b'*64}]}
        self.supply_root=self.root/'supply'; self.supply_root.mkdir()
        manifest=self.supply_root/'manifest'; manifest.write_bytes(b'manifest')
        acquisition=self.supply_root/'acquisition'; acquisition.write_bytes(b'acquisition')
        native=self.supply_root/'native_data'; native.mkdir()
        self.supply={'root':str(self.supply_root),'manifest_path':str(manifest),
            'manifest_sha256':hashlib.sha256(b'manifest').hexdigest(),
            'acquisition_path':str(acquisition),'acquisition_sha256':hashlib.sha256(b'acquisition').hexdigest(),
            'native_data_root':str(native)}

    def load_data(self,ref,progress):
        return json.loads(Path(ref['path']).read_text())

    def activate(self):
        self.journal.begin(self.plan)
        self.journal.bind_active_supply(self.plan,self.supply)

    def test_run_descriptor_is_sha_bound_immutable_and_production_imported(self):
        import production_hybrid_ray
        from hybrid_lg_training_window_journal import TrainingWindowJournal as ProductionJournal
        self.assertIs(ProductionJournal,TrainingWindowJournal)
        self.assertIs(production_hybrid_ray._training_window_journal_class(),ProductionJournal)
        body={'schema':'hybrid-run-descriptor-v1','run_id':'hybrid-contract-test',
              'recipe_sha256':self.journal.recipe_sha,'model_cursor_origin':0,
              'optimizer_updates_target':1,'data_cursor_ceiling':1,
              'initial_manifest_sha256':'1'*64,'initial_acquisition_sha256':'2'*64,
              'initial_data_checkpoint_sha256':'3'*64,'pool_identity_sha256':'4'*64,
              'protocol_sha256':'5'*64,'source_commit':'a'*40,
              'source_snapshot':'/source','native_root':'/native','metadata_root':'/metadata',
              'metadata_inventory_sha256':'6'*64,'xfeat_sha256':'7'*64,
              'supplier_input_root':'/supplier-input','supplier_root':'/supplier-output/run',
              'window_updates':1}
        descriptor={**body,'descriptor_sha256':canonical_sha(body)}
        bound=self.journal.bind_run_descriptor(descriptor)
        self.assertEqual(bound['run_descriptor'],descriptor)
        self.assertEqual(self.journal.load()['run_descriptor'],descriptor)
        self.assertEqual(self.journal.bind_run_descriptor(descriptor)['run_descriptor'],descriptor)
        tampered=dict(descriptor,optimizer_updates_target=99999)
        with self.assertRaises(ValueError):self.journal.bind_run_descriptor(tampered)
        forged=dict(descriptor,descriptor_sha256='0'*64)
        with self.assertRaises(ValueError):self.journal.bind_run_descriptor(forged)

    def test_supply_sha_is_verified_and_immutable(self):
        self.activate()
        self.supply_root.joinpath('manifest').write_bytes(b'changed')
        with self.assertRaises(ValueError): self.journal.load()

    def test_active_supply_commits_atomically_with_cursor(self):
        self.activate()
        endpoint_state={'schema':'shared-author-decoder-state-v1','protocol_sha256':self.protocol,
            'pool_identity_sha256':self.pool,'next_batch_index':1,'rng':{'cursor':1}}
        endpoint_state['rng_sha256']=rng_digest(endpoint_state['rng'])
        endpoint_raw=json.dumps(endpoint_state,sort_keys=True).encode()
        endpoint=self.journal_root/'endpoint'; endpoint.write_bytes(endpoint_raw)
        endpoint_ref={'path':str(endpoint),'sha256':hashlib.sha256(endpoint_raw).hexdigest(),'bytes':len(endpoint_raw)}
        self.journal.bind_batch(self.plan,dict(self.plan['batches'][0],input_sha256='c'*64))
        self.journal.commit_cell('hybrid_native',self.plan,self.updated_checkpoint_ref,optimizer_updates=1)
        self.journal.commit_data_endpoint(self.plan,endpoint_ref)
        committed=self.journal.advance(self.plan)
        self.assertEqual(committed['next_batch_index'],1)
        self.assertEqual(committed['committed_supplies'][-1]['supply'],self.supply)
        self.assertEqual(committed['committed_supplies'][-1]['end_batch_index'],1)

    def test_old_v2_without_supply_still_loads_but_cannot_advance(self):
        self.journal.begin(self.plan)
        self.assertIsNone(self.journal.load()['active_window'].get('supply'))
        with self.assertRaises(ValueError): self.journal.advance(self.plan)

if __name__=='__main__': unittest.main()
