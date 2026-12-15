import unittest
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from hybrid_context_variants import CasPContext
from hybrid_coordinate_matching import casp
from casp_native import native_context,native_topk

class NativeCasPTests(unittest.TestCase):
    def test_topk(self):
        torch.manual_seed(53)
        torch.set_num_threads(4)
        for n,r in [(2,19),(1,3072)]:
            sim=torch.randn(n,r,r)
            sim[:,0,:]=1.
            # Repeated values around the final cutoff after earlier evictions.
            sim[:,1:,:]=(sim[:,1:,:]*8).round()/8
            rev=sim.transpose(-2,-1).contiguous()
            for t in (1,4,8,16):
                ab,ba=native_topk(sim,rev,8,t)
                for matrix,idx in ((sim,ab),(rev,ba)):
                    want=matrix.topk(8,dim=-1)
                    torch.testing.assert_close(matrix.gather(-1,idx),want.values,rtol=0,atol=0)
                    torch.testing.assert_close(idx,want.indices,rtol=0,atol=0)
                torch.testing.assert_close(ab[:,0],sim.topk(8,dim=-1).indices[:,0],rtol=0,atol=0)
    def test_context(self):
        torch.manual_seed(53)
        torch.set_num_threads(4)
        ctx=CasPContext().eval()
        with torch.no_grad():
            ctx.residual.weight.normal_(0,.05);ctx.residual.bias.normal_(0,.05)
        with torch.inference_mode():
            for shape in [(2,64,8,12),(1,64,96,128)]:
                a,b=(torch.randn(shape) for _ in range(2))
                want=casp(ctx,a,b)
                for t in (1,4,8,16):
                    got=native_context(ctx,a,b,t)
                    for x,y in zip(want,got):torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-5)
if __name__=='__main__':unittest.main()
