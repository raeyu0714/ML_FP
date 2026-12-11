"""Synthetic CPU tests for coordinate matching; no official data/GPU needed."""
import types
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from hybrid_context_variants import ARMS,make_context
from hybrid_model import HybridTiny
from hybrid_coordinate_matching import (native,casp,edm,eloftr,joint_read,forward,configure_step,JOINT,FULL_POLICY)

OPS=dict(zip(ARMS,(native,casp,edm,eloftr)))

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.xfeat=nn.ModuleList([nn.Conv2d(3,64,1)])
        self.coarse_matcher=nn.Conv2d(130,3,1)
        self.fine_matcher=nn.Conv2d(50,3,1)
    def preprocess_tensor(self,x):return x,1,1
    def forward_single(self,x):
        v=self.xfeat[0](x)
        return F.avg_pool2d(v[:,:24],4),F.avg_pool2d(v,8)
    def corr_volume(self,*a):raise AssertionError('Old dense correlation used')
    def pos_embed(self,*a):raise AssertionError('Old dense softmax used')

class CoordinateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        torch.set_num_threads(1)
    def test_one_read_matches_explicit_probability(self):
        q=torch.randn(2,4,6,16,requires_grad=True)
        k=torch.randn(2,4,7,16,requires_grad=True)
        v=torch.randn(2,4,7,16,requires_grad=True)
        xy=torch.randn(2,7,2)
        z,w=joint_read(q,k,v,xy)
        p=(q@k.transpose(-1,-2)/4).softmax(-1)
        torch.testing.assert_close(z,p@v,atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(w,(p@xy[:,None]).mean(1),atol=2e-6,rtol=1e-5)
        (z.square().mean()+w.square().mean()).backward()
        self.assertTrue(torch.isfinite(q.grad).all())
    def test_context_features_preserved_and_coordinate_gradients(self):
        a,b=torch.randn(2,64,8,12),torch.randn(2,64,8,12)
        for arm in ARMS:
            with self.subTest(arm=arm):
                ctx=make_context(arm)
                nn.init.normal_(ctx.residual.weight,std=.02)
                olda,oldb=ctx(a,b)
                newa,newb,warp=OPS[arm](ctx,a,b)
                torch.testing.assert_close(newa,olda,atol=3e-5,rtol=1e-4)
                torch.testing.assert_close(newb,oldb,atol=3e-5,rtol=1e-4)
                self.assertEqual(warp.shape,(2,2,8,12))
                self.assertTrue(torch.isfinite(warp).all())
                self.assertTrue((warp.abs()<=1.000001).all())
                warp.square().mean().backward()
                grad=(ctx.attention.in_proj_weight.grad if arm in ('hybrid_native','casp_context')
                      else ctx.cross_attn.in_proj_weight.grad if arm=='edm_context'
                      else ctx.cross_layer.q.weight.grad)
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.abs().sum()),0.)
    def test_all_models_bypass_dense_path(self):
        a,b=torch.rand(2,3,64,96),torch.rand(2,3,64,96)
        for arm in ARMS:
            with self.subTest(arm=arm):
                model=HybridTiny(Tiny(),make_context(arm))
                raw,stages=forward(model,a,b,arm,refine=False)
                self.assertEqual(raw['flow'].shape,(2,2,8,12))
                self.assertEqual(stages,{})
                raw,stages=forward(model,a,b,arm)
                self.assertEqual(stages[8]['flow'].shape,(2,2,8,12))
                self.assertEqual(stages[4]['flow'].shape,(2,2,16,24))
                loss=raw['flow'].square().mean()+sum(s['flow'].square().mean() for s in stages.values())
                loss.backward()
                self.assertTrue(torch.isfinite(model.tiny.coarse_matcher.weight.grad).all())
                self.assertTrue(torch.isfinite(model.tiny.fine_matcher.weight.grad).all())
    def test_full_training_all_parameters_from_step_zero(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model=HybridTiny(Tiny(),make_context(arm))
                model.requires_grad_(False)
                opt=torch.optim.AdamW([{'params':model.tiny.parameters()},{'params':model.context.parameters()}])
                runtime=types.SimpleNamespace(model=model,recipe={'context_cell':arm,'coordinate_policy':FULL_POLICY},optimizer=opt,updates=0)
                self.assertFalse(configure_step(runtime))
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                self.assertFalse(model.tiny.xfeat[0].training)
                self.assertTrue(model.tiny.coarse_matcher.training and model.tiny.fine_matcher.training)
                a,b=torch.rand(2,3,64,96),torch.rand(2,3,64,96)
                raw,stages=forward(model,a,b,arm)
                loss=raw['flow'].square().mean()+sum(v['flow'].square().mean() for v in stages.values())
                loss.backward()
                for p in (model.tiny.xfeat[0].weight,model.tiny.coarse_matcher.weight,model.tiny.fine_matcher.weight):
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(float(p.grad.abs().sum()),0.)
                for step in (1000,5000,99999):
                    runtime.updates=step
                    self.assertFalse(configure_step(runtime))
                    self.assertAlmostEqual(opt.param_groups[0]['lr'],1e-5)
                    self.assertAlmostEqual(opt.param_groups[1]['lr'],1e-4)

    def test_phases_and_resume_schedule(self):
        for cell in ('hybrid_native',JOINT):
            model=HybridTiny(Tiny(),make_context('hybrid_native'))
            opt=torch.optim.AdamW([{'params':model.tiny.parameters()},{'params':model.context.parameters()}])
            runtime=types.SimpleNamespace(model=model,recipe={'context_cell':cell},optimizer=opt,updates=999)
            self.assertTrue(configure_step(runtime))
            self.assertFalse(any(p.requires_grad for p in model.tiny.parameters()))
            runtime.updates=1000
            self.assertFalse(configure_step(runtime))
            self.assertTrue(all(p.requires_grad for p in model.tiny.coarse_matcher.parameters()))
            self.assertEqual(any(p.requires_grad for p in model.tiny.xfeat.parameters()),cell==JOINT)
            runtime.updates=5000
            configure_step(runtime)
            self.assertAlmostEqual(opt.param_groups[0]['lr'],3e-6)
            self.assertAlmostEqual(opt.param_groups[1]['lr'],1e-5)

if __name__=='__main__':
    unittest.main()
