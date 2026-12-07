import unittest
from types import SimpleNamespace
from hybrid_long_run_policy import (resolve_long_run_policy, LongRunPolicy,
    GIB, MIB, DAY, MAX_RUN_WALL_SECONDS, CHECKPOINT_RESERVE_SECONDS, training_cutoff)

class FullTargetPolicyTests(unittest.TestCase):
    def test_defaults_cover_issue_2_within_allocation(self):
        p=resolve_long_run_policy(SimpleNamespace(),{})
        self.assertGreater(p.data_store_bytes,32506838+MIB)
        self.assertEqual(p.data_store_bytes,8*GIB)
        self.assertEqual(p.wall_seconds,23*3600)
        self.assertEqual(training_cutoff(100,p),100+23*3600-900)
    def test_overrides_and_invalid_bounds(self):
        p=resolve_long_run_policy(SimpleNamespace(),{
            'HYBRID_DATA_STORE_BYTES':str(16*GIB),
            'HYBRID_RUN_WALL_SECONDS':str(22*3600)})
        self.assertEqual(p.data_store_bytes,16*GIB)
        self.assertEqual(p.wall_seconds,22*3600)
        for invalid in (30*DAY, MAX_RUN_WALL_SECONDS+1, CHECKPOINT_RESERVE_SECONDS):
            with self.assertRaises(ValueError):
                LongRunPolicy(8*GIB,invalid,3600)
        with self.assertRaises(ValueError):
            LongRunPolicy(32*MIB,23*3600,3600)

if __name__=='__main__':
    unittest.main()
