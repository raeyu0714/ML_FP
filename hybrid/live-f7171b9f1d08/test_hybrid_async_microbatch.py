"""Focused source-level regressions; no official-data/Ray/GPU claim."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from hybrid_window_orchestrator import RayWindowSupplierProxy

class FakeRay:
    calls=[]
    @classmethod
    def get(cls, value, timeout=None):
        cls.calls.append(value)
        return value

class Method:
    def __init__(self): self.calls=[]
    def remote(self,start,updates):
        self.calls.append((start,updates))
        return {'start':start,'updates':updates}

class Actor:
    def __init__(self): self.acquire=Method()

class LookaheadTests(unittest.TestCase):
    def test_submit_does_not_wait(self):
        actor=Actor(); FakeRay.calls=[]
        proxy=RayWindowSupplierProxy(actor,FakeRay)
        ticket=proxy.submit(90531,50)
        self.assertEqual(actor.acquire.calls,[(90531,50)])
        self.assertEqual(FakeRay.calls,[])
        self.assertEqual(proxy.wait(ticket),{'start':90531,'updates':50})
        self.assertEqual(len(FakeRay.calls),1)

    def test_reuse_completed_lookahead_and_reject_partial(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); w=root/'window-090531'; w.mkdir()
            actor=Actor(); proxy=RayWindowSupplierProxy(actor,FakeRay,supplier_root=root)
            with self.assertRaises(ValueError): proxy.submit(90531,50)
            m=w/'sample_manifest.json'
            m.write_text(json.dumps({'start_update':90531,'prepared_updates':8}))
            a=w/'acquisition.json'
            a.write_text(json.dumps({'native_data_root':str(w/'native_data')}))
            (w/'supply-result.json').write_text(json.dumps({'status':'completed','start_update':90531}))
            result=proxy.acquire(90531,50)
            self.assertEqual(result['manifest_sha256'],hashlib.sha256(m.read_bytes()).hexdigest())
            self.assertEqual(actor.acquire.calls,[])
            with self.assertRaises(ValueError): proxy.submit(90531,4)

    def test_explicit_retry_preserves_incomplete_window(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); w=root/'window-090531'; w.mkdir()
            (w/'partial').write_text('keep')
            actor=Actor()
            proxy=RayWindowSupplierProxy(actor,FakeRay,supplier_root=root,retry_incomplete=True)
            ticket=proxy.submit(90531,50)
            self.assertEqual(actor.acquire.calls,[(90531,50)])
            self.assertFalse(w.exists())
            quarantined=list(root.glob('.incomplete-window-090531-*'))
            self.assertEqual(len(quarantined),1)
            self.assertEqual((quarantined[0]/'partial').read_text(),'keep')
            self.assertEqual(proxy.wait(ticket),{'start':90531,'updates':50})

class MicrobatchTests(unittest.TestCase):
    def test_mean_objective_gradient_accumulation(self):
        import torch
        from test_hybrid_runtime_controller_fixture import Model,objective,forward
        from hybrid_native_runtime import HybridNativeRuntime,WINDOW_START
        torch.manual_seed(7)
        initial=Model().state_dict()
        batch={'im_A':torch.randn(8,1,2,2),'im_B':torch.randn(8,1,2,2),
               'target':torch.randn(8,1)}
        identity={'window_sha256':'a'*64,'batch_index':WINDOW_START,
                  'pair_ids':[str(i) for i in range(8)],'augmentation_sha256':'b'*64,
                  'input_sha256':'c'*64}
        binding={'source_manifest_sha256':'a'*64,'data_files_sha256':{},
                 'augmentation_sha256':'b'*64,'window_sha256':'a'*64,'window_end':WINDOW_START+1}
        states=[]
        for n in (1,2,4,8):
            model=Model();model.load_state_dict(initial)
            runtime=HybridNativeRuntime(model,objective,run_id='hybrid-test',
                  recipe={'pair_microbatch':n},fixture_forward=forward)
            runtime.validate_batch=lambda batch:None
            runtime.controller_initial_state(binding)
            result=runtime.step(batch,identity=identity)
            self.assertEqual(result['optimizer_updates'],1)
            self.assertEqual(result['physical_batch'],n)
            self.assertEqual(runtime.next_batch,WINDOW_START+1)
            states.append(model.state_dict())
        for state in states[1:]:
            for key in states[0]:
                torch.testing.assert_close(states[0][key],state[key],rtol=1e-5,atol=1e-6)

if __name__=='__main__': unittest.main()
