import unittest
import torch
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from casp_cpu import projected_casp
from hybrid_context_variants import CasPContext
from hybrid_coordinate_matching import casp
from cpu_avx512 import blocked_warp,prepare,compare_outputs

class CPUOptTests(unittest.TestCase):
    def test_casp_projection(self):
        torch.manual_seed(53)
        ctx=CasPContext().eval()
        with torch.no_grad():
            ctx.residual.weight.normal_(0,.05);ctx.residual.bias.normal_(0,.05)
        for shape in ((2,64,8,12),(1,64,96,128)):
            a,b=(torch.randn(shape) for _ in range(2))
            with torch.inference_mode():
                expected=casp(ctx,a,b);actual=projected_casp(ctx,a,b)
            for x,y in zip(expected,actual):
                torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-5)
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
