import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from production_hybrid_ray import _finalize_production_run


class ProductionCompletionPathTests(unittest.TestCase):
    def test_final_readback_gates_receipt_on_committed_joint_state(self):
        root=Path(tempfile.mkdtemp(prefix='hybrid-production-completion-'))
        out=root/'output';out.mkdir()
        journal_path=root/'journal.json'
        descriptor={'schema':'hybrid-run-descriptor-v1','run_id':'hybrid-completion-test',
                    'descriptor_sha256':'a'*64}
        data_path=root/'data.json';data_path.write_text('{}')
        checkpoint=root/'model.pt';checkpoint.write_bytes(b'model')
        cell={'trainable':True,'updates':16,'pair_exposures':128,
              'checkpoint':{'path':str(checkpoint),
                            'sha256':hashlib.sha256(b'model').hexdigest(),'bytes':5}}
        state={'next_batch_index':90539,'model_cursor_origin':90523,
               'active_window':None,'run_descriptor':descriptor,
               'data_checkpoint':{'path':str(data_path),
                                  'sha256':hashlib.sha256(b'{}').hexdigest(),'bytes':2},
               'cells':{'hybrid_native':cell}}
        class ActualJournalReadback:
            path=journal_path
            def load(self):return json.loads(json.dumps(state))
        args=SimpleNamespace(output_dir=out,start=90523,optimizer_updates=16,
                             window_updates=8,supplier_owned_root=root,ray_address='auto',run_id=descriptor['run_id'])
        receipt=_finalize_production_run(journal=ActualJournalReadback(),args=args,
            descriptor=descriptor,outcomes=[{},{}],initial_updates=8,
            recipe={'run_id':descriptor['run_id']},source_root=root,
            supplier_root=root/'supplier',started=0)
        persisted=json.loads((out/'receipt.json').read_text())
        self.assertEqual(receipt,persisted)
        self.assertEqual(persisted['next_batch_index'],90539)
        self.assertEqual(persisted['model_updates_this_run'],16)
        self.assertTrue(persisted['ray_actually_executed'])

    def test_no_receipt_for_short_or_descriptor_mismatched_run(self):
        root=Path(tempfile.mkdtemp(prefix='hybrid-production-incomplete-'))
        out=root/'output';out.mkdir()
        descriptor={'schema':'hybrid-run-descriptor-v1','run_id':'hybrid-completion-test',
                    'descriptor_sha256':'a'*64}
        data=root/'data';data.write_text('{}')
        state={'next_batch_index':90538,'model_cursor_origin':90523,'active_window':None,
               'run_descriptor':descriptor,'data_checkpoint':{'path':str(data)},
               'cells':{'hybrid_native':{'updates':15}}}
        class Journal:
            path=root/'journal.json'
            def load(self):return state
        args=SimpleNamespace(output_dir=out,start=90523,optimizer_updates=16,
                             window_updates=8,supplier_owned_root=root,ray_address='auto',run_id=descriptor['run_id'])
        with self.assertRaises(ValueError):
            _finalize_production_run(journal=Journal(),args=args,descriptor=descriptor,
                outcomes=[],initial_updates=8,recipe={'run_id':descriptor['run_id']},
                source_root=root,supplier_root=root/'supplier',started=0)
        self.assertFalse((out/'receipt.json').exists())


if __name__=='__main__':unittest.main()
