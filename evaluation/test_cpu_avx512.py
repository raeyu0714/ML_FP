import unittest
import torch
from cpu_avx512 import blocked_warp,prepare,compare_outputs

class CPUOptTests(unittest.TestCase):
    def test_blocked_exact(self):
        torch.manual_seed(53)
        a=torch.randn(2,64,7,9)
        b=torch.randn(2,64,5,11)
        grid=torch.stack(torch.meshgrid(torch.linspace(-1+1/11,1-1/11,11),torch.linspace(-1+1/5,1-1/5,5),indexing='xy'),-1).reshape(-1,2)
        scores=torch.einsum('bci,bcj->bji',a.flatten(2),b.flatten(2)).reshape(2,55,7,9)/8
        expected=torch.einsum('bchw,cd->bdhw',scores.softmax(1),grid)
        torch.testing.assert_close(blocked_warp(a,b,block=13),expected,atol=1e-6,rtol=1e-5)
    def test_nonaffine_bn(self):
        m=torch.nn.Sequential(torch.nn.Conv2d(3,64,3,padding=1,bias=False),torch.nn.BatchNorm2d(64,affine=False),torch.nn.ReLU()).eval()
        x=torch.rand(2,3,32,48)
        with torch.inference_mode():
            a=m(x); info=prepare(m,torch);b=m(x)
            self.assertEqual(info['fused_conv_bn'],1)
            compare_outputs(a,b,torch)

if __name__=='__main__':unittest.main()
