"""Unit checks for final fused grid packing, exact sampling and CNN folding."""
import unittest
import torch
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from torch import nn
from casp_native import native_pack,stock_pack,compact_candidates
from casp_final import fused,verify_sampler
from casp_winograd import WinogradConv
from casp_stream import run_stream

class FinalCPU(unittest.TestCase):
    def test_pack(self):
        torch.manual_seed(53);torch.set_num_threads(4)
        for c,h,w in ((64,96,128),(24,192,256),(24,7,11)):
            a,b=(torch.randn(1,c,h,w) for _ in range(2))
            warp=torch.rand(1,2,h,w)*2.4-1.2
            warp[:,:,0,0]=1;warp[:,:,0,1]=-1
            ref=stock_pack(a,b,warp)
            for n in (1,4,8,16):
                torch.testing.assert_close(native_pack(a,b,warp,n),ref,atol=3e-6,rtol=1e-5)
    def test_compaction_and_sampling(self):
        torch.manual_seed(53)
        flow=torch.rand(2,7,19)*2.6-1.3;cert=torch.rand(7,19)
        flow[0,0,0]=float('nan');flow[1,0,1]=float('inf')
        cert[0,2]=float('nan');cert[0,3]=0
        valid=torch.isfinite(flow).all(0)&(flow.abs()<=1).all(0)&torch.isfinite(cert)&(cert>0)
        ids,weights=compact_candidates(flow,cert)
        torch.testing.assert_close(ids.long(),valid.flatten().nonzero().flatten(),atol=0,rtol=0)
        torch.testing.assert_close(weights,cert[valid],atol=0,rtol=0)
        stage={'flow':torch.rand(1,2,192,256)*2.5-1.25,'certainty':torch.randn(1,1,192,256)}
        for h,w in ((768,1024),(17,31)):
            self.assertTrue(verify_sampler(stage,h,w,4096,53)['exact'])
        stage['flow'].fill_(3)
        self.assertEqual(verify_sampler(stage,17,31,4096,53)['matches'],0)
    def test_winograd(self):
        torch.manual_seed(53);torch.set_num_threads(4)
        for c,o,h,w in ((130,256,96,128),(50,64,192,256),(19,21,7,11)):
            m=nn.Conv2d(c,o,3,padding=1).eval()
            x=torch.randn(1,c,h,w)
            with torch.inference_mode():
                torch.testing.assert_close(WinogradConv(m,True,4)(x),m(x).relu(),atol=2e-4,rtol=2e-4)
    def test_stream(self):
        import tempfile,json,time
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.jsonl'
            def load(i):return i*2
            def compute(i,value):return dict(index=i,value=value)
            r=run_stream(range(5),load,compute,p)
            rows=[json.loads(l) for l in p.read_text().splitlines()]
            self.assertEqual([x['value'] for x in rows],[0,2,4,6,8])
            self.assertEqual(r['pairs'],5)
    def test_fusion(self):
        m=nn.Sequential(nn.Conv2d(24,64,3,padding=1,bias=False),nn.BatchNorm2d(64,affine=False),nn.ReLU()).eval()
        x=torch.rand(1,24,96,128)
        with torch.inference_mode():
            for cl in (False,True):
                torch.testing.assert_close(fused(m,cl)(x),m(x),atol=5e-5,rtol=1e-4)
if __name__=='__main__':unittest.main()
