"""Run: python -m unittest discover -s evaluation -p test_checkpoint_repair.py."""
import copy
import unittest
from run_all import canonical_sha, unpack_legacy_checkpoint

def fixture(mid='lg_pair6__frozen', schema='shared-lg-method-checkpoint-v2', updates=100000):
    arm,feature=mid.split('__')
    recipe={'arm':arm,'feature_state':feature}
    state=dict(schema=schema,cell_id=mid,updates=updates,pair_exposures=updates*8,
               recipe=recipe,recipe_sha256=canonical_sha(recipe),
               model={} if mid=='tiny_corr__frozen' else {'parameter':1})
    if mid.startswith('tiny_') and feature=='frozen':
        state['reference_backbone']={'parameter':1}
    raw=dict(schema='shared-window-training-state-v1',source_commit='a'*40,
             recipe_sha256='b'*64,owner=mid,kind='cell',progress=updates,state=state)
    return raw,mid,{'updates':updates}

class CheckpointRepairTests(unittest.TestCase):
    def test_method_lg(self):
        raw,mid,meta=fixture()
        state,proof=unpack_legacy_checkpoint(raw,mid,meta)
        self.assertEqual(state['schema'],'shared-lg-method-checkpoint-v2')
        self.assertEqual(proof['progress'],100000)
    def test_native_lg(self):
        raw,mid,meta=fixture(schema='shared-lg-checkpoint-v1')
        self.assertEqual(unpack_legacy_checkpoint(raw,mid,meta)[0]['cell_id'],mid)
    def test_static_frozen_corr(self):
        raw,mid,meta=fixture('tiny_corr__frozen','shared-native-tiny-checkpoint-v2',0)
        self.assertEqual(unpack_legacy_checkpoint(raw,mid,meta)[0]['model'],{})
    def test_tiny_unfrozen(self):
        raw,mid,meta=fixture('tiny_full__unfrozen','shared-native-tiny-checkpoint-v2')
        self.assertEqual(unpack_legacy_checkpoint(raw,mid,meta)[1]['model_state_entries'],1)
    def test_reject_drift(self):
        raw,mid,meta=fixture()
        for key,value in [('owner','wrong'),('progress',99999),('kind','data')]:
            bad=copy.deepcopy(raw);bad[key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                unpack_legacy_checkpoint(bad,mid,meta)
        for key,value in [('updates',99999),('cell_id','wrong'),('recipe_sha256','x'),('schema','wrong')]:
            bad=copy.deepcopy(raw);bad['state'][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                unpack_legacy_checkpoint(bad,mid,meta)
    def test_reject_missing_frozen_reference(self):
        raw,mid,meta=fixture('tiny_full__frozen','shared-native-tiny-checkpoint-v2')
        del raw['state']['reference_backbone']
        with self.assertRaises(ValueError):
            unpack_legacy_checkpoint(raw,mid,meta)

if __name__=='__main__':
    unittest.main()
