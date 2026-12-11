"""Synthetic CPU checks; real checkpoint qualification is evaluator smoke."""
import unittest
import numpy as np
import torch
from torch import nn
from hybrid_warp_ablation import identity_grid,attention_warp,mnn_warp,warp_forward


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64)
        self.attention=nn.MultiheadAttention(64,4,batch_first=True)
    def forward(self,a,b):
        return a,b


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse_matcher=nn.Conv2d(130,3,1)
        self.fine_matcher=nn.Conv2d(50,3,1)
        for p in self.parameters():nn.init.zeros_(p)
    def preprocess_tensor(self,x):return x,1,1
    def forward_single(self,x):
        b=x.shape[0]
        return x.new_zeros((b,24,8,12)),x.new_zeros((b,64,4,6))
    def corr_volume(self,*args):raise AssertionError('Dense correlation called')
    def pos_embed(self,*args):raise AssertionError('Original softmax called')


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.tiny=Tiny()
        self.context=Context()


class WarpTests(unittest.TestCase):
    def test_identity_pixel_centers(self):
        xy=identity_grid(4,6,device='cpu',dtype=torch.float32)
        self.assertEqual(tuple(xy.shape),(1,2,4,6))
        torch.testing.assert_close(xy[0,:,0,0],torch.tensor([-5/6,-3/4]))
    def test_uniform_attention_expected_center(self):
        c=Context().eval()
        with torch.no_grad():
            c.attention.in_proj_weight.zero_()
            c.attention.in_proj_bias.zero_()
            x=torch.rand(1,64,4,6)
            w=attention_warp(c,x,x)
        torch.testing.assert_close(w,torch.zeros_like(w),atol=1e-6,rtol=0)
    def test_mnn_translation(self):
        xy=identity_grid(4,6,device='cpu',dtype=torch.float32)
        stats={}
        w=mnn_warp([[4,4],[12,12]],[[8,6],[16,14]],4,6,(32,48),
                   device='cpu',dtype=torch.float32,stats=stats)
        torch.testing.assert_close(w,xy+torch.tensor([8/48,4/32])[None,:,None,None])
        self.assertEqual(stats['mnn_valid_seeds'],2)
    def test_mnn_empty(self):
        stats={}
        w=mnn_warp([],[],4,6,(32,48),device='cpu',dtype=torch.float32,stats=stats)
        torch.testing.assert_close(w,identity_grid(4,6,device='cpu',dtype=torch.float32))
        self.assertEqual(stats['mnn_identity_fallbacks'],1)
    def test_all_arms_bypass_correlation(self):
        model=Hybrid().eval()
        x=torch.zeros(1,3,32,48)
        with torch.inference_mode():
            for variant in ('identity','attention','mnn'):
                with self.subTest(variant=variant):
                    out=warp_forward(model,{'im_A':x,'im_B':x},variant,
                                     mnn_points=(np.empty((0,2)),np.empty((0,2))))
                    self.assertEqual(set(out),{4,8})
                    self.assertEqual(tuple(out[4]['flow'].shape),(1,2,8,12))
                    self.assertTrue(torch.isfinite(out[4]['flow']).all().item())
                    self.assertTrue((out[4]['certainty']==0).all().item())


if __name__=='__main__':
    unittest.main()
