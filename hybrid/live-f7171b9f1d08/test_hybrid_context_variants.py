import unittest
import torch
from hybrid_context_variants import ARMS,make_context,parse_arms

class ContextTests(unittest.TestCase):
    def test_zero_residual_then_gradient(self):
        torch.manual_seed(53)
        for arm in ARMS:
            with self.subTest(arm=arm):
                net=make_context(arm)
                a=torch.randn(1,64,8,12,requires_grad=True)
                b=torch.randn_like(a,requires_grad=True)
                x,y=net(a,b)
                self.assertTrue(torch.equal(x,a))
                self.assertTrue(torch.equal(y,b))
                # Zero-init output projection should get a finite gradient.
                (x.square().mean()+y.square().mean()).backward()
                self.assertTrue(torch.isfinite(net.residual.weight.grad).all())
                self.assertGreater(net.residual.weight.grad.abs().sum().item(),0)
                with torch.no_grad(): net.residual.weight.add_(net.residual.weight.grad,alpha=-0.01)
                net.zero_grad(set_to_none=True)
                x,y=net(a,b)
                (x.square().mean()+y.square().mean()).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
    def test_arms(self):
        self.assertEqual(parse_arms(None),['hybrid_native'])
        self.assertEqual(parse_arms(','.join(ARMS)),sorted(ARMS))
        with self.assertRaises(ValueError):parse_arms('hybrid_native,hybrid_native')

if __name__=='__main__':unittest.main()
