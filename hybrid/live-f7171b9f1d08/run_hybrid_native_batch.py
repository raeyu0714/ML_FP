#!/usr/bin/env python3
"""Verify a recovered original producer batch through Hybrid optimizer/checkpoint."""
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
MANIFEST_SHA='9eaa381a00ce67331f2b267f065721d1e9f0aef675f4b619da5970584a26e1fd'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--combined',type=Path,required=True);p.add_argument('--source-root',type=Path,default=ROOT);p.add_argument('--xfeat',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');a=p.parse_args()
 if os.environ.get('PYTHONHASHSEED')!='53': raise ValueError('start with PYTHONHASHSEED=53')
 c=json.loads(a.combined.read_text())
 if c.get('status')!='complete-eight-pair-data-verified' or len(c.get('rows',[]))!=8 or c.get('source_manifest_sha256')!=MANIFEST_SHA: raise ValueError('expected verified original batch90523')
 src=a.source_root.resolve(strict=True);sys.path[:0]=[str(src),str(src/'vendor'),str(ROOT),'/home/raeyu/agent/g2l-xfeat-wsp-20261202/scripts']
 if a.output_dir.exists(): raise FileExistsError(a.output_dir)
 a.output_dir.mkdir(parents=True)
 import wandb;wandb.log=lambda *args,**kwargs:None
 from romatch.datasets.megadepth import MegadepthScene
 from romatch.losses.robust_loss_tiny_roma import RobustLosses
 from shared_window_native_tiny import native_rung_class
 from tiny_official_model import training_model_class
 from hybrid_model import HybridTiny,HybridContext
 from hybrid_native_runtime import HybridNativeRuntime,atomic_save_checkpoint,load_checkpoint
 from vendor.xfeat.model import XFeatModel
 pairs=[];files={}
 for row in c['rows']:
  ims=[];deps=[]
  for f in row['files']:
   for field,key,target in [('image','image_sha256',ims),('depth','depth_sha256',deps)]:
    path=Path(f[field]).resolve(strict=True)
    if sha(path)!=f[key]: raise ValueError('source file SHA mismatch '+str(path))
    files[str(path)]=f[key];target.append(str(path))
  info={'image_paths':np.asarray(ims),'depth_paths':np.asarray(deps),'intrinsics':np.asarray([e['intrinsics'] for e in row['endpoints']]),'poses':np.asarray([e['pose'] for e in row['endpoints']]),'pairs':np.asarray([[0,1]],dtype=np.int64),'overlaps':np.asarray([row['overlap']])}
  ds=MegadepthScene(str(a.combined.parent),info,ht=768,wt=1024,min_overlap=0,max_overlap=1,shake_t=0,normalize=False,use_horizontal_flip_aug=False,use_single_horizontal_flip_aug=False,scene_name=row['scene']+'.npy')
  if len(ds)!=1: raise ValueError('author loader rejected row')
  pairs.append(ds[0])
 from torch.utils.data._utils.collate import default_collate
 batch=default_collate(pairs)
 identity={'window_sha256':MANIFEST_SHA,'batch_index':90523,'pair_ids':[str(r['concat_index']) for r in c['rows']], 'augmentation_sha256':hashlib.sha256(b'local-recovered-shake0-flip0').hexdigest(),'input_sha256':hashlib.sha256(b''.join(batch[k].contiguous().numpy().tobytes() for k in ('im_A','im_B','im_A_depth','im_B_depth'))).hexdigest()}
 torch.manual_seed(53);torch.set_num_threads(2)
 backbone=XFeatModel();backbone.load_state_dict(torch.load(a.xfeat,map_location='cpu',weights_only=True),strict=True)
 author=src/'vendor/author/train_tiny_roma_v1_outdoor.py';tiny=native_rung_class(training_model_class(author))(backbone,'tiny_full','unfrozen');tiny.exact_softmax=True
 model=HybridTiny(tiny,HybridContext()).to(a.device)
 objective=RobustLosses(ce_weight=.01,local_dist={4:4},depth_interpolation_mode='bilinear',alpha={4:.15,8:.15},c=1e-4,epe_mask_prob_th=.001)
 runtime=HybridNativeRuntime(model,objective,run_id='hybrid-recovered-v1',recipe={'source_manifest_sha256':MANIFEST_SHA,'data_files_sha256':files,'xfeat_sha256':sha(a.xfeat),'data_protocol':'recovered exact producer input rows; shake=0 flip=0','model':'HybridTiny/native TinyRoMa','loss':'native RobustLosses'})
 did={'source_manifest_sha256':MANIFEST_SHA,'data_files_sha256':files,'augmentation_sha256':identity['augmentation_sha256'],'window_sha256':MANIFEST_SHA,'window_end':90530};runtime.bind_data_identity(did)
 result=runtime.step(batch,identity=identity);cp=a.output_dir/'hybrid-checkpoint-next-90524.pt';atomic_save_checkpoint(cp,runtime.state_dict());saved=load_checkpoint(cp)
 fresh_backbone=XFeatModel();fresh_backbone.load_state_dict(torch.load(a.xfeat,map_location='cpu',weights_only=True),strict=True);fresh_tiny=native_rung_class(training_model_class(author))(fresh_backbone,'tiny_full','unfrozen');fresh_tiny.exact_softmax=True
 fresh=HybridNativeRuntime(HybridTiny(fresh_tiny,HybridContext()).to(a.device),objective,run_id='hybrid-recovered-v1',recipe=runtime.recipe);fresh.load_state_dict(saved,expected_data_identity=did)
 receipt={'status':'real-recovered-batch-hybrid-runtime-update','claim':'recovered verified original source batch; not original decoder/Ray end-to-end','optimizer_updates':runtime.updates,'batch_index':identity['batch_index'],'next_batch':saved['next_batch'],'positions':[r['position'] for r in c['rows']],'input_files_verified':len(files),'loss':result['loss'],'grad_norm':result['grad_norm'],'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'checkpoint_readback':'strict model/optimizer/runtime load passed','limitations':['NativeWindowDecoder pool/sampler and persistent RNG stream not reconstructed; this is recovered batch verification only']}
 (a.output_dir/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
