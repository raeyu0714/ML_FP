import unittest
import numpy as np
import torch
from hybrid_cuda_prefetch import CudaBatchPrefetch,prefetch_setting

class PrefetchTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(prefetch_setting({}),(True,512*2**20))
        self.assertEqual(prefetch_setting({'HYBRID_GPU_PREFETCH':'0'}),(False,512*2**20))
        with self.assertRaises(ValueError):prefetch_setting({'HYBRID_GPU_PREFETCH':'2'})

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_nested_payload_and_identity(self):
        engine=CudaBatchPrefetch('cuda',2**20)
        source=np.arange(64,dtype=np.float32).reshape(8,8)
        source.flags.writeable=False
        batch={'image':source,'nested':[torch.arange(16),('a',2)]}
        identity={'batch_index':1}
        ticket=engine.stage(identity,batch)
        self.assertTrue(ticket.pinned)
        with self.assertRaises(ValueError):engine.acquire({'batch_index':2},ticket)
        actual,metrics=engine.acquire(identity,ticket)
        self.assertTrue(torch.equal(actual['image'].cpu(),torch.tensor(source.copy())))
        self.assertTrue(torch.equal(actual['nested'][0].cpu(),batch['nested'][0]))
        self.assertEqual(actual['nested'][1],('a',2))
        self.assertEqual(metrics['shared_h2d_bytes'],source.nbytes+16*8)
        self.assertEqual(ticket.pinned,[])
        self.assertFalse(source.flags.writeable)
        with self.assertRaises(MemoryError):
            CudaBatchPrefetch('cuda',1).stage(identity,batch)

if __name__=='__main__':unittest.main()
