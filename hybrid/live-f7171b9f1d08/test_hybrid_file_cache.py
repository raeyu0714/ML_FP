"""CPU-only smoke tests for cache hints; never touch a real cgroup."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import hybrid_memory_monitor as m


class CacheTests(unittest.TestCase):
    def test_consumed_only_and_no_content_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('Undistorted_SfM/a.jpg','phoenix/b.h5','phoenix/next.h5'):
                path=root/name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b'unchanged')
            manifest={'required_images':['Undistorted_SfM/a.jpg'],
                      'required_depths':['phoenix/b.h5']}
            with patch.dict(os.environ,{'HYBRID_FILE_CACHE_RECLAIM':'1'}), \
                    patch.object(os,'posix_fadvise') as advise:
                result=m.advise_consumed_manifest(root,manifest)
                self.assertEqual(result['advised'],2)
                self.assertEqual(advise.call_count,2)
            self.assertEqual((root/'phoenix/next.h5').read_bytes(),b'unchanged')
            self.assertEqual((root/'Undistorted_SfM/a.jpg').read_bytes(),b'unchanged')
            self.assertEqual((root/'phoenix/b.h5').read_bytes(),b'unchanged')
            with self.assertRaises(ValueError):
                m.advise_consumed_manifest(root,dict(manifest,required_images=['../outside']))

    def test_reclaim_is_scoped_and_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'cgroup.procs').write_text(str(os.getpid()))
            (root/'memory.reclaim').touch()
            low={'limit_bytes':24*m.GIB,'headroom_bytes':2*m.GIB}
            high=dict(low,headroom_bytes=8*m.GIB)
            with patch.dict(os.environ,{'HYBRID_FILE_CACHE_RECLAIM':'1','HYBRID_CGROUP_RECLAIM':'1'}), \
                    patch.object(m,'_last_reclaim',float('-inf')), \
                    patch.object(m,'_reclaim_unavailable',False):
                self.assertEqual(m.maybe_reclaim_file_cache(high,root)['status'],'not_needed')
                self.assertEqual(m.maybe_reclaim_file_cache(low,root)['status'],'requested')
                self.assertEqual((root/'memory.reclaim').read_text(),f'{m.GIB} swappiness=0')
                self.assertEqual(m.maybe_reclaim_file_cache(low,root)['status'],'cooldown')

    def test_disabled(self):
        with patch.dict(os.environ,{'HYBRID_FILE_CACHE_RECLAIM':'0'}):
            self.assertEqual(m.advise_cold_files([])['status'],'disabled_or_unsupported')
            self.assertEqual(m.maybe_reclaim_file_cache()['status'],'disabled')


if __name__=='__main__':
    unittest.main()
