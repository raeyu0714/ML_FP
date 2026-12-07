import unittest
from types import SimpleNamespace
from hybrid_long_run_policy import resolve_long_run_policy, LongRunPolicy, GIB, MIB, DAY

class FullTargetPolicyTests(unittest.TestCase):
    def test_defaults_cover_issue_2_and_full_run(self):
        p=resolve_long_run_policy(SimpleNamespace(),{})
        self.assertGreater(p.data_store_bytes,32506838+MIB)
        self.assertEqual(p.data_store_bytes,8*GIB)
        self.assertGreater(p.wall_seconds,87300)
        self.assertEqual(p.wall_seconds,30*DAY)
    def test_overrides_and_invalid_bounds(self):
        p=resolve_long_run_policy(SimpleNamespace(),{
            'HYBRID_DATA_STORE_BYTES':str(16*GIB),
            'HYBRID_RUN_WALL_SECONDS':str(7*DAY)})
        self.assertEqual(p.data_store_bytes,16*GIB)
        self.assertEqual(p.wall_seconds,7*DAY)
        with self.assertRaises(ValueError):
            LongRunPolicy(32*MIB,DAY,3600)

if __name__=='__main__':
    unittest.main()
