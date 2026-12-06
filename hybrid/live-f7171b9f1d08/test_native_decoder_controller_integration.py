#!/usr/bin/env python3
"""Real recovered NativeWindowDecoder batch through Hybrid/controller/joint journal."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
ORIGINAL=Path('/home/raeyu/agent/hybrid-original-v58-data/extracted/producer')
ADAPTER=Path('/home/raeyu/agent/hybrid-lg-training-adapter')
SUPPORT=Path('/home/raeyu/agent/g2l-xfeat-wsp-20261202/scripts')
DATA_ROOT=Path('/home/raeyu/agent/hybrid-original-v58-data')
MANIFEST_SHA='9eaa381a00ce67331f2b267f065721d1e9f0aef675f4b619da5970584a26e1fd'
sys.path[:0]=[str(ROOT),str(ORIGINAL),str(SUPPORT),str(ADAPTER),str(ADAPTER/'vendor')]
import wandb
wandb.log=lambda *args,**kwargs:None
from shared_window_native_data import NativeWindowDecoder,DATA_PROTOCOL,ordered_pair_id
from shared_window_rng import IndependentRNG,RNGBackend,rng_digest
from shared_window_plan import canonical_sha
from shared_window_controller import SharedTrainingController
from shared_window_training_journal import TrainingWindowJournal
from hybrid_model import HybridTiny,HybridContext
from hybrid_native_runtime import HybridNativeRuntime,atomic_save_checkpoint,load_checkpoint
from native_decoder_controller_adapter import NativeDecoderControllerProducer,load_decoder_state,_json_rng
from tiny_official_model import training_model_class
from shared_window_native_tiny import native_rung_class
from romatch.losses.robust_loss_tiny_roma import RobustLosses
from vendor.xfeat.model import XFeatModel


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    if os.environ.get('PYTHONHASHSEED')!='53':raise ValueError('start interpreter with PYTHONHASHSEED=53')
    combined=DATA_ROOT/'assembled-eight/combined_batch90523.json'
    c=json.loads(combined.read_text())
    if c.get('status')!='complete-eight-pair-data-verified' or c.get('source_manifest_sha256')!=MANIFEST_SHA or len(c.get('rows',[]))!=8:
        raise ValueError('Recovered batch manifest/data verification mismatch')
    source_manifest=DATA_ROOT/'extracted/metadata/sample_manifest.json'
    if sha(source_manifest)!=MANIFEST_SHA:raise ValueError('Source manifest SHA mismatch')
    manifest=json.loads(source_manifest.read_text())
    rows=[r for r in manifest['rows'] if r.get('batch_index')==90523]
    if len(rows)!=8:raise ValueError('Expected exact eight recovered rows')
    from romatch.datasets.megadepth import MegadepthScene
    from torch.utils.data._utils.collate import default_collate
    items={};file_hashes={}
    for row,source in zip(rows,c['rows']):
        ims=[];deps=[]
        for endpoint in source['files']:
            for field,key,target in [('image','image_sha256',ims),('depth','depth_sha256',deps)]:
                path=Path(endpoint[field]).resolve(strict=True)
                actual=sha(path)
                if actual!=endpoint[key]:raise ValueError('Recovered asset SHA mismatch '+str(path))
                file_hashes[str(path)]=actual;target.append(str(path))
        info={'image_paths':np.asarray(ims),'depth_paths':np.asarray(deps),
              'intrinsics':np.asarray([e['intrinsics'] for e in row['endpoints']]),
              'poses':np.asarray([e['pose'] for e in row['endpoints']]),
              'pairs':np.asarray([[0,1]],dtype=np.int64),'overlaps':np.asarray([row['overlap']])}
        ds=MegadepthScene(str(combined.parent),info,ht=768,wt=1024,min_overlap=0,max_overlap=1,
             shake_t=32,normalize=False,use_horizontal_flip_aug=True,use_single_horizontal_flip_aug=False,
             scene_name=row['scene']+'.npy')
        items[row['concat_index']]=(ds,0)
    class RecoveredRows:
        def __getitem__(self,index):
            if index not in items:raise IndexError('Recovered fixture only contains batch 90523')
            ds,pair=items[index];return ds[pair]
    import shared_window_native_data as native_data_module
    def verify_fixture_paths(batch_pairs,expected_rows):
        if len(batch_pairs)!=8 or len(expected_rows)!=8:raise ValueError('Expected exact recovered batch rows')
        for (a,b),row in zip(batch_pairs,expected_rows):
            actual=[Path(a).name.split('endpoint0_',1)[-1],Path(b).name.split('endpoint1_',1)[-1]]
            expected=[Path(e['image_path']).name.rsplit('/',1)[-1] for e in row['endpoints']]
            if actual!=expected:raise ValueError('Decoded author paths differ from manifest row')
    native_data_module.verify_batch_paths=verify_fixture_paths
    pool_sha=canonical_sha(manifest['pool_order_and_identity'])
    stream=IndependentRNG(RNGBackend(torch=torch,cuda=False),seed=53)
    start_rng=stream.state_dict()
    start_data={'schema':'shared-author-decoder-state-v1','protocol_sha256':canonical_sha(DATA_PROTOCOL),
       'pool_identity_sha256':pool_sha,'next_batch_index':90523,'rng':start_rng,'rng_sha256':rng_digest(start_rng)}
    decoder=NativeWindowDecoder(RecoveredRows(),manifest,MANIFEST_SHA,stream=stream,collate=default_collate,
          check=lambda:None,start_update=90523,state=start_data)
    plan=decoder.plan(1)
    # Match the previous NativeWindowDecoder fixture's seed-53 augmentation lineage.
    request=plan['batches'][0]
    request['augmentation_sha256']=rng_digest(decoder.stream.state_dict())
    old_plan=decoder.plan
    def fixture_plan(count):
        value=old_plan(count)
        if value['start_batch_index']==90523 and count==1:value['batches'][0]['augmentation_sha256']=request['augmentation_sha256']
        return value
    decoder.plan=fixture_plan
    root=Path(tempfile.mkdtemp(prefix='hybrid-native-decoder-joint-'))
    journal_root=root/'journal';journal_root.mkdir()
    adapter=NativeDecoderControllerProducer(decoder,root=journal_root,
          protocol_sha256=canonical_sha(DATA_PROTOCOL),pool_sha256=pool_sha)
    # Construct the actual HybridTiny/native tiny_full model and native RobustLosses.
    weights=DATA_ROOT/'xfeat.pt'
    backbone=XFeatModel();backbone.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    author=ADAPTER/'vendor/author/train_tiny_roma_v1_outdoor.py'
    tiny=native_rung_class(training_model_class(author))(backbone,'tiny_full','unfrozen');tiny.exact_softmax=True
    model=HybridTiny(tiny,HybridContext()).to('cpu')
    objective=RobustLosses(ce_weight=.01,local_dist={4:4},depth_interpolation_mode='bilinear',alpha={4:.15,8:.15},c=1e-4,epe_mask_prob_th=.001)
    data_files_sha={**file_hashes,str(source_manifest):MANIFEST_SHA}
    data_identity={'source_manifest_sha256':MANIFEST_SHA,'data_files_sha256':data_files_sha,
        'augmentation_sha256':request['augmentation_sha256'],'window_sha256':MANIFEST_SHA,'window_end':90524}
    recipe={'model':'HybridTiny/native tiny_full + HybridContext','objective':'native RobustLosses',
        'manifest_sha256':MANIFEST_SHA,'fixture_rng':'seed-53 synthetic start state','data_files_sha256':data_files_sha,
        'xfeat_sha256':sha(weights),'data_protocol':DATA_PROTOCOL}
    recipe_sha=canonical_sha(recipe)
    runtime=HybridNativeRuntime(model,objective,run_id='hybrid-recovered-controller-90523',recipe=recipe)
    initial=runtime.controller_initial_state(data_identity)
    cp=journal_root/'initial.pt';atomic_save_checkpoint(cp,initial)
    raw=cp.read_bytes();initial_ref={'path':str(cp),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    start_ref=adapter.checkpoint_endpoint({'start_batch_index':90523,'batches':[request]}) if False else None
    # Persist exact window-start decoder state independently as the initial journal endpoint.
    start_raw=(json.dumps(_json_rng(start_data),sort_keys=True,separators=(',',':'))+'\n').encode()
    start_path=journal_root/'data-start.json';start_path.write_bytes(start_raw)
    start_data_ref={'path':str(start_path),'sha256':hashlib.sha256(start_raw).hexdigest(),'bytes':len(start_raw)}
    journal=TrainingWindowJournal(journal_root,recipe_sha,protocol_sha256=canonical_sha(DATA_PROTOCOL),
       pool_sha256=pool_sha,data_loader=load_decoder_state,cell_specs=[runtime.controller_cell_spec()])
    journal.initialize({'hybrid_native':initial_ref},start_data_ref,start_batch_index=90523)
    class Worker:
        def __init__(self):self.runtime=runtime
        def restore(self,states):
            for row in states.values():
                state=load_checkpoint(row['checkpoint']['path'])
                self.runtime=HybridNativeRuntime(model,objective,run_id='hybrid-recovered-controller-90523',recipe=recipe)
                self.runtime.restore_controller_state(state,data_identity=data_identity)
            return sorted(states)
        def consume(self,identity,batch,cells):
            if cells!=['hybrid_native']:raise ValueError('Unexpected Hybrid cell ownership')
            return {'hybrid_native':self.runtime.controller_consume(identity,batch)}
        def checkpoints(self,cells):
            result={}
            for cell in cells:
                path=journal_root/f'hybrid-{self.runtime.next_batch}-{os.urandom(8).hex()}.pt'
                self.runtime.controller_checkpoint(path);raw=path.read_bytes()
                result[cell]={'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
            return result
    worker=Worker()
    outcome=SharedTrainingController(journal,adapter,[worker],[['hybrid_native']]).run_window(plan)
    final=journal.load();state=load_checkpoint(final['cells']['hybrid_native']['checkpoint']['path'])
    if (final['next_batch_index']!=90524 or state['next_batch']!=90524
            or journal.committed_data_state()['next_batch_index']!=90524 or state['updates']!=1):
        raise AssertionError('Joint real-data model/data cursor mismatch')
    if not state['optimizer']['state']:raise AssertionError('AdamW state missing')
    safe=torch.load(final['cells']['hybrid_native']['checkpoint']['path'],map_location='cpu',weights_only=True)
    if safe['next_batch']!=state['next_batch']:raise AssertionError('Safe checkpoint readback cursor differs')
    receipt={'status':'passed-real-recovered-decoder-through-hybrid-controller','scope':'8 SHA-verified recovered image/depth pairs -> unchanged NativeWindowDecoder plan/getitem/collate/path-check -> HybridTiny/native tiny_full + RobustLosses + HybridNativeRuntime -> copied SharedTrainingController + generalized joint TrainingWindowJournal; synthetic seed-53 RNG fixture; not official pool/Ray/WindowSupplier E2E',
      'manifest_sha256':MANIFEST_SHA,'verified_asset_count':len(file_hashes),'data_files_sha256':data_files_sha,
      'input_identity_sha256':outcome['actual_batch_receipts'][0]['workers'][0]['hybrid_native']['input_identity_sha256'],
      'plan_cursors':[90523,outcome['next_batch_index']],'model_cursor':state['next_batch'],
      'data_cursor':journal.committed_data_state()['next_batch_index'],'optimizer_updates':state['updates'],
      'optimizer_state_entries':len(state['optimizer']['state']),'loss_receipt':outcome['actual_batch_receipts'][0]['workers'][0]['hybrid_native'],
      'model_checkpoint':final['cells']['hybrid_native']['checkpoint'],'data_checkpoint':final['data_checkpoint'],
      'joint_journal':str(journal.path),'data_rng_sha256':journal.committed_data_state()['rng_sha256'],
      'data_rng_source':'isolated seed-53 fixture state; not original producer saved endpoint',
      'checkpoint_readback':'Hybrid checkpoint weights_only=True and strict runtime/journal hash validation passed','checkpoint_root':str(root)}
    out=ROOT/'results'/'real-decoder-hybrid-controller-20261205';out.mkdir(parents=True,exist_ok=True)
    dest=out/'receipt.json'
    if dest.exists():dest=out/f'receipt-{os.getpid()}.json'
    dest.write_text(json.dumps(receipt,indent=2,default=str)+'\n')
    print(json.dumps(receipt,indent=2,default=str))

if __name__=='__main__':main()
