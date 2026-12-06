"""Mock producer-batch handoff through the production Hybrid runtime interface."""
import hashlib
import json
import tempfile
from pathlib import Path
import sys
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import tiny_joint_context
from hybrid_native_runtime import HybridNativeRuntime,atomic_save_checkpoint,load_checkpoint

class MockRuntime(HybridNativeRuntime):
    @staticmethod
    def validate_batch(batch):
        if not isinstance(batch,dict) or batch.get('source')!='mock-native-producer':
            raise ValueError('mock producer batch required')

class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.tiny=nn.Module();self.tiny.linear=nn.Linear(2,2);self.tiny.xfeat=nn.ModuleList([nn.Linear(2,2)]);self.context=nn.Linear(2,2)

def fake_forward(tiny,a,b,adapter=None):
    flow=adapter(tiny.linear(a)+tiny.linear(b))
    return {8:{'flow':flow}},None

def objective(output,batch): return output[8]['flow'].square().mean()

def main():
    original=tiny_joint_context.native_pair_forward;tiny_joint_context.native_pair_forward=fake_forward
    try:
        model=Tiny();runtime=MockRuntime(model,objective,run_id='hybrid-mock-producer-v1',recipe={'source':'explicit-mock'})
        did={'source_manifest_sha256':'a'*64,'data_files_sha256':{'mock':'b'*64},'augmentation_sha256':'c'*64,'window_sha256':'d'*64,'window_end':90524}
        runtime.bind_data_identity(did)
        batch={'source':'mock-native-producer','im_A':torch.ones(8,2),'im_B':torch.ones(8,2)}
        identity={'window_sha256':'d'*64,'batch_index':90523,'pair_ids':[f'pair-{i}' for i in range(8)],'augmentation_sha256':'c'*64,'input_sha256':hashlib.sha256(b'mock-input').hexdigest()}
        update=runtime.step(batch,identity=identity)
        with tempfile.TemporaryDirectory(prefix='hybrid-mock-checkpoint-') as td:
            cp=Path(td)/'hybrid-checkpoint.pt';atomic_save_checkpoint(cp,runtime.state_dict());saved=load_checkpoint(cp)
            fresh=MockRuntime(Tiny(),objective,run_id='hybrid-mock-producer-v1',recipe={'source':'explicit-mock'})
            fresh.load_state_dict(saved,expected_data_identity=did)
            assert fresh.next_batch==90524 and fresh.updates==1
            print(json.dumps({'status':'passed-mock-producer-batch-to-hybrid-runtime','claim':'mock batch/runtime interface only; not original decoder or run_original_producer_hybrid full CLI','optimizer_update':update,'checkpoint_schema':saved['schema'],'checkpoint_sha256':hashlib.sha256(cp.read_bytes()).hexdigest(),'checkpoint_readback':'strict load passed','checkpoint_temporary':True},indent=2))
    finally: tiny_joint_context.native_pair_forward=original

if __name__=='__main__':main()
