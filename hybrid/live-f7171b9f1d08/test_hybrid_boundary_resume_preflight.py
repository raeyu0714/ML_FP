import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from production_hybrid_ray import _committed_boundary, _verify_committed_supply

class BoundaryResumePreflightTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp())
        self.initial=self.root/'initial'; self.initial.mkdir()
        self.supplier=self.root/'supplier'; self.supplier.mkdir()
        self.window=self.supplier/'window-000001'; self.window.mkdir()
        self.native=self.window/'native_data'; self.native.mkdir()
        (self.native/'Undistorted_SfM').mkdir(); (self.native/'phoenix').mkdir()
        manifest={'start_update':1,'prepared_updates':1}
        acquisition={'native_data_root':str(self.native)}
        self.manifest=self.window/'manifest.json'; self.manifest.write_text(json.dumps(manifest))
        self.acquisition=self.window/'acquisition.json'; self.acquisition.write_text(json.dumps(acquisition))
        self.supply={'root':str(self.window),'manifest_path':str(self.manifest),
            'manifest_sha256':hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            'acquisition_path':str(self.acquisition),
            'acquisition_sha256':hashlib.sha256(self.acquisition.read_bytes()).hexdigest(),
            'native_data_root':str(self.native)}
        self.descriptor={'run_id':'hybrid-test'}
        self.record={'start_batch_index':1,'end_batch_index':2,'supply':self.supply}
        self.snapshot={'schema':'shared-training-window-journal-v2','active_window':None,
            'run_descriptor':self.descriptor,'next_batch_index':2,'model_cursor_origin':1,
            'cells':{'hybrid_native':{'updates':1,'checkpoint':{'path':'m'}}},
            'data_checkpoint':{'path':'d'},'committed_supplies':[self.record]}

    def test_initial_nested_source_and_per_run_output_roots_are_distinct(self):
        from hybrid_window_orchestrator import HybridWindowOrchestrator
        source=self.root/'source'; nested=source/'prepared'/'active'; nested.mkdir(parents=True)
        output=self.root/'output-run'; output.mkdir()
        class Supplier:
            def acquire(self,start,updates):raise AssertionError('unexpected acquisition')
        class Producer:
            def window_identity(self):return None
        coordinator=HybridWindowOrchestrator(supplier=Supplier(),producer=Producer(),
            controller_factory=lambda producer:None,manifest_loader=lambda path,digest:{},
            acquisition_loader=lambda path,digest:{},verify_acquired=lambda *args:None,
            start=90523,window_updates=8,supplier_run_root=output,
            initial_owned_root=source)
        coordinator.initial_supply_root=nested.resolve()
        self.assertNotEqual(coordinator.initial_supply_root.parent,source.resolve())
        self.assertTrue(coordinator.initial_supply_root.is_relative_to(source.resolve()))
        coordinator.initial_owned_root=output.resolve()
        with self.assertRaises(ValueError):
            coordinator.recover_active_supply({'root':str(nested),'manifest_path':'/bad',
                'manifest_sha256':'0'*64,'acquisition_path':'/bad','acquisition_sha256':'0'*64,
                'native_data_root':'/bad'})

    def test_selects_and_verifies_committed_window(self):
        cursor,record=_committed_boundary(self.snapshot,self.descriptor,start=1,cursor_cap=5,target=3)
        self.assertEqual(cursor,2)
        manifest,acquisition,native=_verify_committed_supply(record,
            supplier_root=self.supplier,initial_root=self.initial,initial_cursor=1)
        self.assertEqual(manifest['start_update'],1)
        self.assertEqual(native,self.native)

    def test_fails_closed_without_provenance_or_on_active_window(self):
        absent=dict(self.snapshot); absent.pop('committed_supplies')
        with self.assertRaises(ValueError):
            _committed_boundary(absent,self.descriptor,start=1,cursor_cap=5,target=3)
        active=dict(self.snapshot,active_window={'identity':{}})
        with self.assertRaises(ValueError):
            _committed_boundary(active,self.descriptor,start=1,cursor_cap=5,target=3)

    def test_artifact_hash_and_range_mismatch_rejected(self):
        self.manifest.write_text('{"start_update":1,"prepared_updates":2}')
        with self.assertRaises(ValueError):
            _verify_committed_supply(self.record,supplier_root=self.supplier,
                initial_root=self.initial,initial_cursor=1)

if __name__=='__main__': unittest.main()
