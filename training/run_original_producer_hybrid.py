#!/usr/bin/env python3
"""Hybrid consumer for the retained native producer batch contract."""
from __future__ import annotations
import argparse,hashlib,json,os,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
ORIGINAL=Path('/home/raeyu/agent/hybrid-original-v58-data/extracted/producer')
ADAPTER=Path('/home/raeyu/agent/hybrid-lg-training-adapter')
MANIFEST_SHA='9eaa381a00ce67331f2b267f065721d1e9f0aef675f4b619da5970584a26e1fd'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def input_sha(batch):
 h=hashlib.sha256()
 for key in ('im_A','im_B','im_A_depth','im_B_depth'):h.update(batch[key].detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--mode',choices=('producer-batch','recovered-batch'),default='producer-batch')
 p.add_argument('--source-root',type=Path,default=ORIGINAL);p.add_argument('--adapter-root',type=Path,default=ADAPTER)
 p.add_argument('--manifest',type=Path);p.add_argument('--manifest-sha256',default=MANIFEST_SHA)
 p.add_argument('--metadata-hashes',type=Path);p.add_argument('--native-root',type=Path);p.add_argument('--data-state',type=Path)
 p.add_argument('--combined',type=Path);p.add_argument('--start-batch',type=int,default=90523);p.add_argument('--updates',type=int,default=1)
 p.add_argument('--fixture-decoder',action='store_true',help='Use unchanged NativeWindowDecoder with recovered author dataset rows and fixture RNG; not official pool qualification')
 p.add_argument('--xfeat',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
 p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');a=p.parse_args()
 if os.environ.get('PYTHONHASHSEED')!='53':raise ValueError('start interpreter with PYTHONHASHSEED=53')
 if a.output_dir.exists():raise FileExistsError('refusing existing Hybrid output '+str(a.output_dir))
 if not 1<=a.updates<=1000:raise ValueError('bounded update count required')
 mock=os.environ.get('HYBRID_MOCK_PRODUCER')=='1'
 support=ROOT if mock else Path('/home/raeyu/agent/g2l-xfeat-wsp-20261202/scripts')
 sys.path[:0]=[str(a.source_root.resolve()),str(ROOT),str(support),str(a.adapter_root.resolve()),str(a.adapter_root/'vendor')]
 import wandb;wandb.log=lambda *args,**kwargs:None
 from shared_window_native_data import build_native_decoder,NativeWindowDecoder,DATA_PROTOCOL,ordered_pair_id
 from shared_window_rng import IndependentRNG,RNGBackend
 from shared_window_plan import canonical_sha
 from tiny_official_model import training_model_class
 from shared_window_native_tiny import native_rung_class
 from hybrid_model import HybridTiny,HybridContext
 from hybrid_native_runtime import HybridNativeRuntime,atomic_save_checkpoint,load_checkpoint
 from romatch.losses.robust_loss_tiny_roma import RobustLosses
 from vendor.xfeat.model import XFeatModel

 recovered=a.mode=='recovered-batch';file_hashes={};batch=None;identity=None;decoder=None
 if recovered:
  if a.combined is None: p.error('--combined required for recovered-batch')
  c=json.loads(a.combined.read_text())
  if c.get('status')!='complete-eight-pair-data-verified' or c.get('source_manifest_sha256')!=a.manifest_sha256 or len(c.get('rows',[]))!=8:raise ValueError('expected verified recovered original batch')
  from romatch.datasets.megadepth import MegadepthScene
  pairs=[]
  for row in c['rows']:
   ims=[];deps=[]
   for entry in row['files']:
    for field,key,target in [('image','image_sha256',ims),('depth','depth_sha256',deps)]:
     path=Path(entry[field]).resolve(strict=True)
     if sha(path)!=entry[key]:raise ValueError('recovered source SHA mismatch '+str(path))
     file_hashes[str(path)]=entry[key];target.append(str(path))
   info={'image_paths':np.asarray(ims),'depth_paths':np.asarray(deps),'intrinsics':np.asarray([e['intrinsics'] for e in row['endpoints']]),'poses':np.asarray([e['pose'] for e in row['endpoints']]),'pairs':np.asarray([[0,1]],dtype=np.int64),'overlaps':np.asarray([row['overlap']])}
   ds=MegadepthScene(str(a.combined.parent),info,ht=768,wt=1024,min_overlap=0,max_overlap=1,shake_t=0,normalize=False,use_horizontal_flip_aug=False,use_single_horizontal_flip_aug=False,scene_name=row['scene']+'.npy');pairs.append(ds[0])
  from torch.utils.data._utils.collate import default_collate
  batch=default_collate(pairs)
  identity={'window_sha256':a.manifest_sha256,'batch_index':a.start_batch,'pair_ids':[str(r['concat_index']) for r in c['rows']],'augmentation_sha256':hashlib.sha256(b'local-recovered-shake0-flip0').hexdigest(),'input_sha256':input_sha(batch)}
 else:
  if mock:
   manifest={'rows':[],'prepared_updates':a.updates,'start_update':a.start_batch};metadata={}
  else:
   if a.fixture_decoder:
    if a.manifest is None or not a.manifest.is_file() or sha(a.manifest)!=a.manifest_sha256:raise FileNotFoundError('fixture requires exact manifest file and matching SHA')
    manifest=json.loads(a.manifest.read_text());metadata={}
   else:
    for path in (a.manifest,a.metadata_hashes,a.native_root,a.xfeat):
     if path is None or not path.exists():raise FileNotFoundError(path)
    if sha(a.manifest)!=a.manifest_sha256:raise ValueError('original manifest SHA mismatch')
    manifest=json.loads(a.manifest.read_text());metadata=json.loads(a.metadata_hashes.read_text())
  if a.fixture_decoder and mock:raise ValueError('--fixture-decoder cannot be combined with mock producer')
  if a.fixture_decoder:
   if a.combined is None: p.error('--fixture-decoder requires --combined recovered author data')
   c=json.loads(a.combined.read_text())
   if c.get('status')!='complete-eight-pair-data-verified' or c.get('source_manifest_sha256')!=a.manifest_sha256:raise ValueError('fixture recovered data/manifest binding mismatch')
   source_manifest=Path('/home/raeyu/agent/hybrid-original-v58-data/extracted/metadata/sample_manifest.json')
   if sha(source_manifest)!=a.manifest_sha256:raise ValueError('fixture source manifest SHA mismatch')
   manifest=json.loads(source_manifest.read_text()); rows=[r for r in manifest['rows'] if r.get('batch_index')==a.start_batch]
   if len(rows)!=8 or a.updates!=1:raise ValueError('fixture decoder supports exactly one recovered batch')
   from romatch.datasets.megadepth import MegadepthScene
   class RecoveredRows:
    def __init__(self,items):self.items=items
    def __getitem__(self,index):
     if index not in self.items:raise IndexError('fixture only contains recovered 90523 rows')
     dataset,pair_index=self.items[index]
     return dataset[pair_index]
   row_items={}
   for row,source in zip(rows,c['rows']):
    ims=[];deps=[]
    for endpoint in source['files']:
     for field,key,target in [('image','image_sha256',ims),('depth','depth_sha256',deps)]:
      path=Path(endpoint[field]).resolve(strict=True)
      if sha(path)!=endpoint[key]:raise ValueError('recovered source SHA mismatch '+str(path))
      file_hashes[str(path)]=endpoint[key];target.append(str(path))
    info={'image_paths':np.asarray(ims),'depth_paths':np.asarray(deps),'intrinsics':np.asarray([e['intrinsics'] for e in row['endpoints']]),'poses':np.asarray([e['pose'] for e in row['endpoints']]),'pairs':np.asarray([[0,1]],dtype=np.int64),'overlaps':np.asarray([row['overlap']])}
    ds=MegadepthScene(str(a.combined.parent),info,ht=768,wt=1024,min_overlap=0,max_overlap=1,shake_t=32,normalize=False,use_horizontal_flip_aug=True,use_single_horizontal_flip_aug=False,scene_name=row['scene']+'.npy')
    row_items[row['concat_index']]=(ds,0)
   dataset=RecoveredRows(row_items)
   pair_ids=[ordered_pair_id(r) for r in rows]
   from torch.utils.data._utils.collate import default_collate
   stream=IndependentRNG(RNGBackend(torch=torch,cuda=False),seed=53)
   fixture_rng=stream.state_dict()
   fixture_state={'schema':'shared-author-decoder-state-v1','protocol_sha256':canonical_sha(DATA_PROTOCOL),'pool_identity_sha256':canonical_sha(manifest['pool_order_and_identity']),'next_batch_index':a.start_batch,'rng':fixture_rng,'rng_sha256':__import__('shared_window_rng').rng_digest(fixture_rng)}
   import shared_window_native_data as native_data_module
   def verify_fixture_paths(batch_pairs,expected_rows):
    if len(batch_pairs)!=8 or len(expected_rows)!=8:raise ValueError('fixture must provide exact eight manifest rows')
    for (path_a,path_b),row in zip(batch_pairs,expected_rows):
     path_a=Path(path_a)
     path_b=Path(path_b)
     actual=[Path(path_a).name.split('endpoint0_',1)[-1],Path(path_b).name.split('endpoint1_',1)[-1]]
     expected=[Path(e['image_path']).name.rsplit('/',1)[-1] for e in row['endpoints']]
     if actual!=expected:raise ValueError('recovered author image order differs from original manifest row: '+repr((actual,expected)))
   native_data_module.verify_batch_paths=verify_fixture_paths
   decoder=NativeWindowDecoder(dataset,manifest,a.manifest_sha256,stream=stream,collate=default_collate,check=lambda:None,start_update=a.start_batch,state=fixture_state)
  if mock:
   class MockDecoder:
    def __init__(self):self.next_batch=a.start_batch
    def plan(self,n):return {'window_sha256':a.manifest_sha256,'start_batch_index':self.next_batch,'batches':[{'window_sha256':a.manifest_sha256,'batch_index':self.next_batch,'pair_ids':[f'mock-{i}' for i in range(8)],'augmentation_sha256':'b'*64}]}
    def __call__(self,index):
     if index!=self.next_batch:raise ValueError('mock cursor mismatch')
     self.next_batch+=1
     return {'im_A':torch.randn(8,3,768,1024),'im_B':torch.randn(8,3,768,1024),'im_A_depth':torch.ones(8,768,1024),'im_B_depth':torch.ones(8,768,1024),'K1':torch.eye(3).repeat(8,1,1),'K2':torch.eye(3).repeat(8,1,1),'T_1to2':torch.eye(4).repeat(8,1,1),'im_A_identifier':['mock-A']*8,'im_B_identifier':['mock-B']*8,'im_A_path':['mock-A']*8,'im_B_path':['mock-B']*8}
    def checkpoint(self):return {'schema':'mock-decoder','next_batch_index':self.next_batch}
   decoder=MockDecoder()
  else:
   if not a.fixture_decoder:
    data_state=torch.load(a.data_state,map_location='cpu',weights_only=False) if a.data_state else None
    decoder=build_native_decoder(a.native_root,manifest,a.manifest_sha256,metadata,lambda:None,start_update=a.start_batch,state=data_state)

 weights=Path(os.environ.get('HYBRID_TEST_WEIGHTS',a.xfeat))
 if not weights.is_file():raise FileNotFoundError(weights)
 backbone=XFeatModel();backbone.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
 author=Path(a.adapter_root)/'vendor/author/train_tiny_roma_v1_outdoor.py'
 tiny=native_rung_class(training_model_class(author))(backbone,'tiny_full','unfrozen');tiny.exact_softmax=True
 model=HybridTiny(tiny,HybridContext()).to(a.device)
 objective=RobustLosses(ce_weight=.01,local_dist={4:4},depth_interpolation_mode='bilinear',alpha={4:.15,8:.15},c=1e-4,epe_mask_prob_th=.001)
 if not recovered and not mock:
  for row in manifest['rows']:
   for pair in row.get('files',[]):
    for field in ('image','depth'):
     path=Path(pair[field]).resolve(strict=True);file_hashes[str(path)]=sha(path)
 if a.fixture_decoder:
  planned=decoder.plan(1)['batches'][0]
  planned['augmentation_sha256']=__import__('shared_window_rng').rng_digest(decoder.stream.state_dict())
 else:
  planned=identity if recovered else decoder.plan(1)['batches'][0]
 run_id=('hybrid-mock-'+a.manifest_sha256[:12]) if mock else 'hybrid-original-'+a.manifest_sha256[:12]+'-'+str(a.start_batch)
 data_id={'source_manifest_sha256':a.manifest_sha256,'data_files_sha256':file_hashes,'augmentation_sha256':planned['augmentation_sha256'],'window_sha256':planned['window_sha256'],'window_end':a.start_batch+a.updates}
 runtime=HybridNativeRuntime(model,objective,run_id=run_id,recipe={'data_protocol':DATA_PROTOCOL,'manifest_sha256':a.manifest_sha256,'data_files_sha256':file_hashes,'xfeat_sha256':sha(weights),'model':'HybridTiny/native tiny_full','loss':'native RobustLosses'});runtime.bind_data_identity(data_id)
 a.output_dir.mkdir(parents=True,exist_ok=False);updates=[]
 for offset in range(a.updates):
  if recovered:
   if offset: raise ValueError('recovered batch contains one update')
   current=batch;batch_id=identity
  else:
   planned=decoder.plan(1)['batches'][0];current=decoder(planned['batch_index']);batch_id=dict(planned,input_sha256=input_sha(current))
   if a.fixture_decoder:
    batch_id['pair_ids']=pair_ids
    batch_id['augmentation_sha256']=runtime.data_identity['augmentation_sha256']
  if a.fixture_decoder: batch_id['augmentation_sha256']=runtime.data_identity['augmentation_sha256']
  if tuple(current['im_A'].shape)!=(8,3,768,1024):raise ValueError('producer batch RGB shape contract mismatch')
  updates.append(runtime.step(current,identity=batch_id))
 cp=a.output_dir/'hybrid-checkpoint.pt';atomic_save_checkpoint(cp,runtime.state_dict());saved=load_checkpoint(cp);safe=torch.load(cp,map_location='cpu',weights_only=True)
 if safe['schema']!=saved['schema']:raise AssertionError('safe checkpoint schema mismatch')
 fresh=HybridNativeRuntime(model,objective,run_id=run_id,recipe=runtime.recipe);fresh.load_state_dict(saved,expected_data_identity=data_id)
 receipt={'status':'real-recovered-batch-through-entrypoint' if recovered else 'passed-mock-producer-batch-through-entrypoint' if mock else 'original-native-decoder-to-hybrid','claim':'recovered verified data; original NativeWindowDecoder/Ray not run' if recovered else 'mock producer source; not original decoder or Ray end-to-end' if mock else 'original decoder batch; Ray controller/journal not included','updates':updates,'next_batch':runtime.next_batch,'producer_batch_format':sorted(current),'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'checkpoint_readback':'strict load and torch.load(weights_only=True) passed','data_files_verified':len(file_hashes),'decoder_checkpoint':({'schema':'shared-author-decoder-state-v1','next_batch_index':decoder.next_batch,'rng_sha256':decoder.checkpoint()['rng_sha256'],'rng_state_source':'fixture seed-53; synthetic endpoint state, not official producer RNG'} if a.fixture_decoder else decoder.checkpoint() if decoder else None)}
 (a.output_dir/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
