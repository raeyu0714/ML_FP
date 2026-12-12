"""CPU-only regression for ordered parallel decode and exact hash semantics."""
import copy
import hashlib
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch.utils.data import ConcatDataset
from torch.utils.data._utils.collate import default_collate
from shared_window_rng import IndependentRNG,RNGBackend,rng_digest
from shared_window_cache import input_fingerprint
from hybrid_parallel_decode import ParallelDecoder,fast_fingerprint,plan_pair_rng,decode_pair,integer_translate,owned_cpu_batch

class TupleResize:pass
class TupleToTensorScaled:pass
class Compose:
    def __init__(self,*items):self.transforms=items

class Scene:
    shake_t=32
    use_horizontal_flip_aug=True
    use_single_horizontal_flip_aug=False
    use_randaug=False
    random_eraser=None
    im_transform_ops=Compose(TupleResize(),TupleToTensorScaled())
    depth_transform_ops=Compose(TupleResize())
    def __len__(self):return 24
    def rand_shake(self):
        return np.random.choice(range(-self.shake_t,self.shake_t+1),size=2)
    def __getitem__(self,index):
        t=self.rand_shake()
        flip=np.random.rand()>.5
        v=torch.arange(12,dtype=torch.float32).reshape(3,2,2)+index+int(t[0])+int(t[1])
        if flip:v=v.flip(-1)
        return {'im_A':v,'im_B':v+1,'im_A_depth':v[0],'im_B_depth':v[0]+1,
                'K1':torch.eye(3),'K2':torch.eye(3),'T_1to2':torch.eye(4),
                'im_A_path':str(index)+'a','im_B_path':str(index)+'b'}

class Decoder:
    def __init__(self):
        self.dataset=ConcatDataset([Scene(),Scene()])
        self.stream=IndependentRNG(RNGBackend(torch=torch,cuda=False),seed=53)
        self.next_batch=0;self.failed=False;self.collate=default_collate
    def _rows(self,index,count):return [{'concat_index':(index*8+i)%48} for i in range(8)]
    def check(self):pass
    def checkpoint(self):
        return {'next_batch_index':self.next_batch,'rng':self.stream.state_dict()}
    def __call__(self,index):
        if index!=self.next_batch:raise ValueError('bad cursor')
        with self.stream.scope():
            output=self.collate([self.dataset[r['concat_index']] for r in self._rows(index,1)])
        self.next_batch+=1
        return output

class ParallelTests(unittest.TestCase):
    def test_pair_rng_matches_sequential(self):
        s=Scene(); rng=np.random.RandomState(53)
        initial=rng.get_state()
        jobs,end=plan_pair_rng(initial,[(s,0),(s,1),(s,2)])
        reference=[]
        outer=np.random.get_state()
        try:
            np.random.set_state(initial)
            reference=[s[i] for i in range(3)]
            self.assertEqual(rng_digest(np.random.get_state()),rng_digest(end))
        finally:np.random.set_state(outer)
        for job,r in zip(jobs,reference):
            got=decode_pair(job)
            torch.testing.assert_close(got['im_A'],r['im_A'],rtol=0,atol=0)
    def test_ordered_resume_and_parity(self):
        reference=Decoder(); actual=Decoder()
        before=torch.get_num_threads()
        torch.set_num_threads(1)
        p=ParallelDecoder(actual,2,Scene)
        try:
            with patch('tiny_staged_manifest.verify_batch_paths',lambda *_:None):
                for i in range(4):
                    old=reference(i); new=p(i)
                    self.assertEqual(input_fingerprint(old),fast_fingerprint(new))
                    self.assertEqual(rng_digest(reference.checkpoint()),rng_digest(actual.checkpoint()))
                self.assertTrue(p.qualified)
                p.close()
                restored=Decoder()
                restored.next_batch=actual.next_batch
                restored.stream=IndependentRNG(restored.stream.backend,state=actual.stream.state_dict())
                p=ParallelDecoder(restored,4,Scene)
                for i in range(4,7):
                    self.assertEqual(input_fingerprint(reference(i)),fast_fingerprint(p(i)))
                self.assertEqual(rng_digest(reference.checkpoint()),rng_digest(restored.checkpoint()))
        finally:
            p.close();torch.set_num_threads(before)
    def test_integer_translation_matches_author_affine_bytes(self):
        from torchvision.transforms.functional import affine
        g=torch.Generator().manual_seed(53)
        for shape in ((3,768,1024),(1,1,768,1024),(3,19,31)):
            value=torch.rand(shape,generator=g)
            for dx,dy in ((0,0),(32,-32),(-32,32),(1,-1),(-1,1),(17,23),(0,32),(-15,-24)):
                with self.subTest(shape=shape,dx=dx,dy=dy):
                    expected=affine(value,angle=0.,translate=[dx,dy],scale=1.,shear=[0.,0.])
                    actual=integer_translate(value,dx,dy)
                    self.assertEqual(expected.contiguous().numpy().tobytes(),actual.numpy().tobytes())
    def test_owned_view_preserves_input_and_readonly_storage(self):
        from shared_window_cache import immutable_cpu_batch
        batch=Decoder()(0)
        expected=immutable_cpu_batch(batch)
        actual=owned_cpu_batch(batch)
        self.assertEqual(input_fingerprint(expected),fast_fingerprint(actual))
        self.assertFalse(actual['im_A'].flags.writeable)
        self.assertTrue(np.shares_memory(actual['im_A'],batch['im_A'].numpy()))
        with self.assertRaises(ValueError):actual['im_A'][0,0,0,0]=0.
        with self.assertRaises(TypeError):actual['other']=None

    def test_fingerprint_matches_original(self):
        d=Decoder()(0)
        self.assertEqual(input_fingerprint(d),fast_fingerprint(d))
        bad=dict(d,im_A=d['im_A'].clone());bad['im_A'][0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):fast_fingerprint(bad)

if __name__=='__main__':unittest.main()
