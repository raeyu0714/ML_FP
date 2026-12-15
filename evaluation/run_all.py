#!/usr/bin/env python3
"""Unified 25-model inference benchmark; offline, read-only checkpoint inputs."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, subprocess, sys, time, traceback, shutil, tempfile, urllib.request
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DEFAULT_G2L=Path('/home/VLLab_Rae/G2L')
CACHE=Path('/mnt/shared/shared-storage/VLLab_Rae/G2L/model_cache')
MODES=('gpu','cpu1','cpu_multi')
WARP_VARIANTS={'hybrid_warp_identity':'identity','hybrid_warp_attention':'attention','hybrid_warp_mnn':'mnn'}
WARP_MODELS=('hybrid_native',*WARP_VARIANTS)
COORDINATE_MODELS={'coordinate_native':'hybrid_native','coordinate_casp':'casp_context',
                   'coordinate_edm':'edm_context','coordinate_eloftr':'eloftr_context'}
COORDINATE_CONTROLS=('xfeat_mnn','hybrid_native','casp_context','edm_context','eloftr_context','tiny_full__unfrozen','tiny_roma_official')
PUBLISHED_HYBRIDS=('hybrid_native','casp_context','edm_context','eloftr_context',*COORDINATE_MODELS)
PUBLISHED_MANIFEST=ROOT/'checkpoints/manifest.json'
SEED=53
H,W=768,1024
BUDGET=4096
PREVIOUS_EVAL='79e040a2893b39a4ae320de9cbc66a79c070523a'
FIRST_REPAIR='590c43b14eb2439aa29088833a8bc0bf7e4a9900'
ORIGINAL_INVENTORY_SHA='17f05e0009b72e6cb39179866453ec3bf3f7609d0d01636259046b851e190ae5'
DINO2_URL='https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth'
DINO3_COMMIT='adc254450203739c8149213a7a69d8d905b4fcfa'
DINO3_REPO='facebookresearch/dinov3:'+DINO3_COMMIT
REUSABLE={'xfeat_mnn','casp_context','edm_context','eloftr_context','hybrid_native'}
FIRST_REPAIR_MODELS={'roma_outdoor','roma_v2','tiny_roma_official','xfeat_lighterglue'}

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)
def shell(*args):
    try:return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT,timeout=15).strip()
    except Exception as e:return repr(e)
def args():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--inventory',type=Path,default=HERE/'ray_model_inventory.json')
    p.add_argument('--g2l',type=Path,default=DEFAULT_G2L)
    p.add_argument('--dataset-root',type=Path)
    p.add_argument('--metadata',type=Path)
    p.add_argument('--cpu-threads',type=int,default=0,help='0 = CPU affinity count limited by cgroup quota')
    p.add_argument('--latency-pairs',type=int,default=32)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--models',default='',help='optional comma-separated subset; default all 25')
    p.add_argument('--modes',default=','.join(MODES))
    p.add_argument('--cpu-opt',choices=('stock','avx512-cnn','avx512-blocked','avx2-control','avx2-casp','avx512-casp','avx512-casp-cnn','pthread-casp','pthread-casp-cnn','final-casp'),default='stock')
    p.add_argument('--native-threads',type=int,default=4,help='Native pthread count for CPU multi mode; CPU1 always uses one')
    p.add_argument('--stream-io',action='store_true',help='Separate bounded multi-pair I/O pipeline measurement for final CasP; CPU multi only')
    p.add_argument('--cpu-pose-check',action='store_true',help='Evaluate pose on the CPU latency subset (not full 1500-pair AUC)')
    p.add_argument('--published-hybrid',action='store_true',help='Use all eight repository-bundled 100k Hybrid checkpoints; no Ray completion receipt required')
    p.add_argument('--coordinate-latency',action='store_true',help='Fresh training initialization, four coordinate Hybrid architectures, latency only')
    p.add_argument('--coordinate-trained-receipt',type=Path,help='Completed coordinate-full 100k run receipt.json; evaluate four trained arms')
    p.add_argument('--warp-ablation',action='store_true',help='opt-in four-arm zero-shot Hybrid warp comparison; separate output directory')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--repair-resume',action='store_true',help='migrate the original failed evaluation and preserve its passed modes')
    p.add_argument('--prepare-deps',action='store_true',help='explicitly fetch missing DINOv2 weights and pinned DINOv3 source outside inference')
    p.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--child',nargs=2,metavar=('MODEL','MODE'),help=argparse.SUPPRESS)
    return p.parse_args()
def config(a):
    inv=json.loads(a.inventory.read_text())
    models={m['id']:m for m in inv['models']}
    if a.warp_ablation:
        if sha(a.inventory)!=ORIGINAL_INVENTORY_SHA:raise ValueError('Warp ablation requires original checkpoint inventory')
        for mid in WARP_VARIANTS:models[mid]=models['hybrid_native']
    if a.coordinate_latency:
        if sha(a.inventory)!=ORIGINAL_INVENTORY_SHA:raise ValueError('Pinned XFeat inventory required')
        for mid,arm in COORDINATE_MODELS.items():models[mid]=dict(models['xfeat_mnn'],id=mid,updates=0,context_cell=arm,initialization='pretrained XFeat only; seed-53 fresh context and refiners')
    if a.coordinate_trained_receipt:
        if a.coordinate_latency or a.warp_ablation or a.repair_resume or a.prepare_deps:
            raise ValueError('Trained coordinate evaluation is a separate protocol')
        if sha(a.inventory)!=ORIGINAL_INVENTORY_SHA:raise ValueError('Original reference inventory required')
        receipt=json.loads(a.coordinate_trained_receipt.read_text())
        from_expected='hybrid-coordinate-full-2cd6250fc351'
        cells=receipt.get('cells',{})
        if (receipt.get('status')!='completed' or receipt.get('run_id')!=from_expected
                or receipt.get('matching_mode')!='coordinate-read-v1'
                or receipt.get('initialization_updates_per_cell')!=0
                or receipt.get('model_final_updates')!=100000
                or receipt.get('next_batch_index')!=190523
                or set(cells)!=set(COORDINATE_MODELS.values())):
            raise ValueError('Expected completed fresh four-arm coordinate 100k receipt')
        journal=Path(receipt['journal']).resolve(strict=True)
        committed=json.loads(journal.read_text())
        if (committed.get('active_window') is not None or committed.get('next_batch_index')!=190523
                or committed.get('cells')!=cells):
            raise ValueError('Completion receipt differs from committed journal')
        for mid,arm in COORDINATE_MODELS.items():
            row=cells[arm]; ref=row['checkpoint']
            if row.get('updates')!=100000 or set(ref)!={'path','bytes','sha256'}:
                raise ValueError('Invalid final cell reference: '+arm)
            if not Path(ref['path']).resolve(strict=True).is_relative_to(journal.parent):
                raise ValueError('Checkpoint outside committed journal: '+arm)
            entry=dict(ref,id=mid,updates=100000,context_cell=arm,run_id=from_expected)
            checked(entry)
            models[mid]=entry
    if getattr(a,'published_hybrid',False):
        if a.coordinate_trained_receipt or a.coordinate_latency or a.warp_ablation or a.repair_resume:
            raise ValueError('Published checkpoints require a fresh, separate final evaluation')
        if sha(a.inventory)!=ORIGINAL_INVENTORY_SHA:raise ValueError('Original pinned inventory required')
        pinned=json.loads((HERE/'hpatches_final29_checkpoints.json').read_text())
        expected={x['id']:x for x in pinned['models']}
        manifest=json.loads(PUBLISHED_MANIFEST.read_text())
        rows=manifest['checkpoints']
        if manifest.get('schema')!='mlfp-published-hybrid-100k-v1' or len(rows)!=8 or set(x['id'] for x in rows)!=set(PUBLISHED_HYBRIDS):
            raise ValueError('Invalid published checkpoint manifest')
        for row in rows:
            mid=row['id']
            if any(row[k]!=expected[mid][k] for k in ('bytes','sha256','updates')):
                raise ValueError('Published checkpoint identity mismatch: '+mid)
            path=(PUBLISHED_MANIFEST.parent/row['filename']).resolve(strict=True)
            if path.parent!=PUBLISHED_MANIFEST.parent.resolve():raise ValueError('Unsafe checkpoint path')
            entry=dict(id=mid,path=str(path),bytes=row['bytes'],sha256=row['sha256'],updates=100000)
            if mid in COORDINATE_MODELS:entry.update(context_cell=COORDINATE_MODELS[mid],run_id='hybrid-coordinate-full-2cd6250fc351')
            checked(entry);models[mid]=entry
        # The shared constructor still uses the exact pretrained XFeat backbone.
        local=a.g2l/'third_party/accelerated_features/weights/xfeat.pt'
        if local.is_file():
            entry=dict(models['xfeat_mnn'],path=str(local.resolve()))
            checked(entry);models['xfeat_mnn']=entry
    return inv,models
def checked(entry):
    p=Path(entry['path'])
    if not p.is_file() or p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:
        raise ValueError('Missing or SHA/size mismatch: '+str(p))
    return p
def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()

def hex_id(value,length):
    return isinstance(value,str) and len(value)==length and all(c in '0123456789abcdef' for c in value)

def unpack_legacy_checkpoint(raw,mid,meta):
    """Decode the exact training store envelope, not the optimizer journal.
    
    The outer recipe is the whole shared-run recipe; the inner recipe is
    per-cell. They are distinct identities and must not be equated.
    The entire envelope is already SHA-pinned by the original inventory.
    """
    required={'schema','source_commit','recipe_sha256','owner','kind','progress','state'}
    if not isinstance(raw,dict) or set(raw)!=required or raw.get('schema')!='shared-window-training-state-v1':
        raise ValueError('Unexpected legacy envelope keys: '+str(sorted(raw) if isinstance(raw,dict) else type(raw)))
    if (raw['owner']!=mid or raw['kind']!='cell' or type(raw['progress']) is not int
            or raw['progress']!=meta['updates'] or not hex_id(raw['source_commit'],40)
            or not hex_id(raw['recipe_sha256'],64)):
        raise ValueError('Legacy envelope owner/progress/source mismatch: '+mid)
    ck=raw['state']
    allowed={'shared-lg-checkpoint-v1','shared-lg-method-checkpoint-v2'} if mid.startswith('lg_') else {'shared-native-tiny-checkpoint-v2'}
    if not isinstance(ck,dict) or ck.get('schema') not in allowed:
        raise ValueError('Unknown legacy inner schema: '+str(ck.get('schema') if isinstance(ck,dict) else type(ck)))
    if (ck.get('cell_id')!=mid or type(ck.get('updates')) is not int or ck['updates']!=meta['updates']
            or ck.get('pair_exposures')!=8*meta['updates'] or not isinstance(ck.get('model'),dict)):
        raise ValueError('Legacy inner identity/progress mismatch: '+mid)
    arm,feature=mid.split('__')
    recipe=ck.get('recipe')
    if (not isinstance(recipe,dict) or recipe.get('arm')!=arm or recipe.get('feature_state')!=feature
            or canonical_sha(recipe)!=ck.get('recipe_sha256')):
        raise ValueError('Legacy per-cell recipe mismatch: '+mid)
    # Frozen corr is a valid zero-update, empty-model-state control.
    if not ck['model'] and mid!='tiny_corr__frozen':
        raise ValueError('Unexpected empty model state: '+mid)
    if mid.startswith('tiny_') and feature=='frozen' and not ck.get('reference_backbone'):
        raise ValueError('Frozen Tiny reference state is missing: '+mid)
    proof={k:raw[k] for k in ('schema','source_commit','recipe_sha256','owner','kind','progress')}
    proof.update(inner_schema=ck['schema'],inner_recipe_sha256=ck['recipe_sha256'],
                 model_state_entries=len(ck['model']))
    return ck,proof

def cpu_threads():
    n=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
    try:
        q,p=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if q!='max':n=min(n,max(1,int(q)//int(p)))
    except (OSError,ValueError):pass
    return n

def environment(torch,cv2,threads,device,g2l):
    import importlib.metadata as md
    versions={}
    for name in ('torch','torchvision','numpy','opencv-python','opencv-python-headless','kornia','poselib','romatch','romav2','threadpoolctl'):
        try:versions[name]=md.version(name)
        except md.PackageNotFoundError:versions[name]=None
    pools=[]
    try:
        from threadpoolctl import threadpool_info
        pools=threadpool_info()
    except ImportError:pass
    return {'hostname':platform.node(),'platform':platform.platform(),'python':sys.version,
        'lscpu':shell('lscpu'),'cpu_affinity':sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        'cpu_max':Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None,
        'memory':shell('free','-b'),'nvidia_smi':shell('nvidia-smi'),
        'cuda_visible_devices':os.getenv('CUDA_VISIBLE_DEVICES'),'device':str(device),
        'gpu_name':torch.cuda.get_device_name(0) if device.type=='cuda' else None,
        'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory if device.type=='cuda' else None,
        'torch_cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
        'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),
        'opencv_threads':cv2.getNumThreads(),'requested_threads':threads,'threadpools':pools,
        'versions':versions,'torch_config':torch.__config__.show(),
        'git_ml_fp':shell('git','-C',str(ROOT),'rev-parse','HEAD'),
        'source_commits':{p:shell('git','-C',str(g2l/'third_party'/p),'rev-parse','HEAD')
            for p in ('accelerated_features','RoMa','RoMaV2')}}

def dino2_candidates(g2l):
    name=Path(DINO2_URL).name
    override=os.getenv('MLFP_DINOV2_WEIGHTS')
    return ([Path(override)] if override else [])+[r/name for r in (
        CACHE/'torch/hub/checkpoints',g2l/'model_cache/torch/hub/checkpoints',
        g2l/'model_cache/checkpoints',CACHE/'checkpoints',
        Path.home()/'.cache/torch/hub/checkpoints',g2l/'model_cache/dinov2',CACHE/'dinov2')]

def dino3_source(g2l):
    override=os.getenv('MLFP_DINOV3_SOURCE')
    roots=([Path(override)] if override else [])+[CACHE/'sources'/('dinov3-'+DINO3_COMMIT),
        g2l/'third_party/dinov3',g2l/'model_cache/dinov3']
    for p in roots:
        if (p/'hubconf.py').is_file() and shell('git','-C',str(p),'rev-parse','HEAD')==DINO3_COMMIT:
            if shell('git','-C',str(p),'status','--porcelain','--untracked-files=no'):
                raise RuntimeError('Modified pinned DINOv3 source: '+str(p))
            return p
    return None

def prepare_dependencies(a,selected):
    # Explicit opt-in network step outside inference and timing.
    if 'roma_outdoor' in selected and not any(p.is_file() for p in dino2_candidates(a.g2l)):
        try:
            dest=CACHE/'torch/hub/checkpoints'/Path(DINO2_URL).name
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as out:
                temp=Path(out.name)
                try:
                    with urllib.request.urlopen(DINO2_URL,timeout=60) as inp:shutil.copyfileobj(inp,out)
                    out.flush(); os.fsync(out.fileno())
                    if temp.stat().st_size<100_000_000:raise ValueError('Incomplete DINOv2 checkpoint')
                    os.replace(temp,dest)
                finally:temp.unlink(missing_ok=True)
            print('PREPARED DINOv2',dest,sha(dest),flush=True)
        except Exception as e:print('DEPENDENCY DINOv2 FAILED',repr(e),flush=True)
    if 'roma_v2' in selected:
        try:
            if dino3_source(a.g2l) is None:
                dest=CACHE/'sources'/('dinov3-'+DINO3_COMMIT)
                dest.parent.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                    for cmd in (['git','init',tmp],['git','-C',tmp,'fetch','--depth=1','https://github.com/facebookresearch/dinov3.git',DINO3_COMMIT],
                                ['git','-C',tmp,'checkout','--detach','FETCH_HEAD']):
                        subprocess.run(cmd,check=True,timeout=300)
                    if shell('git','-C',tmp,'rev-parse','HEAD')!=DINO3_COMMIT:raise ValueError('DINOv3 source SHA mismatch')
                    os.rename(tmp,dest)
                print('PREPARED DINOv3',dest,DINO3_COMMIT,flush=True)
        except Exception as e:print('DEPENDENCY DINOv3 FAILED',repr(e),flush=True)

def run_child(a,inv,models,mid,mode,*,qualitative=None):
    import numpy as np
    import torch
    import cv2
    import random
    import poselib
    import resource
    import torch.nn.functional as F
    from PIL import Image
    threads=1 if mode in ('gpu','cpu1') else (a.cpu_threads or cpu_threads())
    torch.set_num_threads(threads); torch.set_num_interop_threads(1); cv2.setNumThreads(threads)
    try:
        from threadpoolctl import threadpool_limits
        limiter=threadpool_limits(limits=threads)
    except ImportError:limiter=None
    from cpu_avx512 import cpu_report, prepare, compare_outputs, blocked_v1_forward
    opt=getattr(a,'cpu_opt','stock')
    cpu_info=cpu_report(torch,opt) if mode!='gpu' else None
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device=torch.device('cuda:0' if mode=='gpu' else 'cpu')
    if mode=='gpu' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if mode!='gpu' and torch.cuda.is_available():raise RuntimeError('CPU mode must hide CUDA before import')
    xfdir=a.g2l/'third_party/accelerated_features'
    hy=ROOT/'training'
    old=HERE/'support'
    sys.path[:0]=[str(hy),str(old),str(xfdir),str(a.g2l/'third_party/RoMa'),str(a.g2l/'third_party/RoMaV2/src')]
    metadata=a.metadata or Path(inv['metadata'])
    data_root=a.dataset_root or Path(inv['dataset_root'])
    if sha(metadata)!=inv['metadata_sha256']:raise ValueError('MegaDepth1500 metadata SHA mismatch')
    pairs=json.loads(metadata.read_text())
    if len(pairs)!=1500:raise ValueError('Expected exactly 1500 ordered pairs')
    # Fixed, deterministic, evenly spaced selection shared across devices.
    indices=np.linspace(0,len(pairs)-1,a.latency_pairs,dtype=int).tolist()
    if len(set(indices))!=len(indices):raise ValueError('Duplicate latency indices')
    directory=a.output/mid/mode; directory.mkdir(parents=True,exist_ok=True)
    save(directory/'environment.json',environment(torch,cv2,threads,device,a.g2l))
    meta=models[mid]; path=checked(meta)
    auxiliary={}
    # No implicit network. Allow only existing local hub cache or exact inventory
    # files, record the actual auxiliary bytes. Other dependencies fail visibly.
    original_hub_load=torch.hub.load
    def offline_hub(url,*pos,**kw):
        from urllib.parse import urlparse
        filename=kw.get('file_name') or Path(urlparse(url).path).name
        if filename==Path(models['roma_v2']['path']).name:
            candidate=checked(models['roma_v2'])
        else:
            roots=[Path(kw.get('model_dir') or torch.hub.get_dir())/'checkpoints',
                   Path(kw.get('model_dir') or torch.hub.get_dir()),
                   CACHE/'torch/hub/checkpoints',a.g2l/'model_cache/torch/hub/checkpoints',
                   a.g2l/'model_cache/checkpoints',CACHE/'checkpoints']
            candidates=(dino2_candidates(a.g2l) if url==DINO2_URL else [])+[p/filename for p in roots]
            candidate=next((p for p in candidates if p.is_file()),None)
            if candidate is None:raise FileNotFoundError('Missing offline dependency '+filename+' for '+url)
        auxiliary[str(candidate)]={'sha256':sha(candidate),'bytes':candidate.stat().st_size,'url':url}
        return torch.load(candidate,map_location=kw.get('map_location','cpu'),weights_only=True)
    torch.hub.load_state_dict_from_url=offline_hub
    def local_hub(repo_or_dir,model,*pos,**kw):
        # RoMaV2's full strict checkpoint supplies learned DINOv3 weights;
        # only the exact upstream architecture source is needed.
        if mid!='roma_v2' or repo_or_dir!=DINO3_REPO or model!='dinov3_vitl16' or pos or kw.get('pretrained') is not False or kw.get('weights') is not None:
            raise RuntimeError('Offline benchmark disallows unapproved torch.hub request: '+str((repo_or_dir,model)))
        source=dino3_source(a.g2l)
        if source is None:raise FileNotFoundError('Missing pinned DINOv3 source; run --prepare-deps or set MLFP_DINOV3_SOURCE')
        auxiliary['dinov3_source']={'path':str(source),'commit':DINO3_COMMIT,'pretrained':False}
        return original_hub_load(str(source),model,source='local',pretrained=False,weights=None)
    torch.hub.load=local_hub
    def state(p):return torch.load(p,map_location='cpu',weights_only=True)
    def legacy_state(p):
        # Full deserialization only for the original SHA-pinned, self-trained
        # v58 inventory (includes NumPy RNG metadata).
        if sha(a.inventory)!=ORIGINAL_INVENTORY_SHA or not mid.startswith(('lg_','tiny_')) or '__' not in mid or p!=checked(meta):
            raise ValueError('Refusing full deserialization of unverified legacy checkpoint')
        auxiliary['legacy_checkpoint_load']={'sha256':meta['sha256'],'weights_only':False,'source':'original verified v58 inventory'}
        raw=torch.load(p,map_location='cpu',weights_only=False)
        ck,proof=unpack_legacy_checkpoint(raw,mid,meta)
        auxiliary['legacy_checkpoint_envelope']=proof
        return ck
    def xfeat_state():return state(checked(models['xfeat_mnn']))
    def backbone(trim):
        from modules.model import XFeatModel
        model=XFeatModel(); model.load_state_dict(xfeat_state(),strict=True)
        if trim:
            for name in ('heatmap_head','keypoint_head','fine_matcher'):delattr(model,name)
        return model
    def ref():
        from modules.xfeat import XFeat
        return XFeat(weights=xfeat_state(),top_k=BUDGET,detection_threshold=.05).to(device).eval()
    def tensor(img):
        return torch.from_numpy(img.copy()).permute(2,0,1)[None].to(device,dtype=torch.float32)/255
    def arr(t):
        return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    def get_pair(i):
        row=pairs[i]; images=[]
        for name in row['pair_names']:
            p=(data_root/name).resolve()
            if not p.is_relative_to(data_root.resolve()):raise ValueError('Unsafe pair path')
            bgr=cv2.imread(str(p),cv2.IMREAD_COLOR)
            if bgr is None:raise FileNotFoundError(str(p))
            images.append(cv2.cvtColor(cv2.resize(bgr,(W,H),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB))
        return images,row
    def normalized_to_pixels(matches):
        return (matches[:,:2]+1)*np.array([W/2,H/2]),(matches[:,2:]+1)*np.array([W/2,H/2])
    def sample_dense(warp,certainty,i):
        # Identical confidence-weighted, nonreplacement cap for all dense
        # warp-output methods. This is NOT their official balanced sampler.
        m=warp.reshape(-1,4).float(); c=certainty.reshape(-1).float()
        mask=torch.isfinite(m).all(1)&torch.isfinite(c)&(m.abs()<=1).all(1)&(c>0)
        m=m[mask]; c=c[mask]
        if not len(c):return np.empty((0,2)),np.empty((0,2))
        g=torch.Generator(device=c.device).manual_seed(SEED+i)
        selected=torch.multinomial(c,min(BUDGET,len(c)),replacement=False,generator=g)
        return normalized_to_pixels(arr(m[selected]))
    def dense_forward(model,im0,im1,i):
        stages=model({'im_A':tensor(im0),'im_B':tensor(im1)})
        final=stages[min(stages)]
        flow=F.interpolate(final['flow'],size=(H,W),mode='bilinear',align_corners=False)[0].permute(1,2,0)
        cert=F.interpolate(final['certainty'],size=(H,W),mode='bilinear',align_corners=False)[0,0].sigmoid()
        yy,xx=torch.meshgrid((torch.arange(H,device=device,dtype=flow.dtype)+.5)*2/H-1,
                             (torch.arange(W,device=device,dtype=flow.dtype)+.5)*2/W-1,indexing='ij')
        return sample_dense(torch.cat((torch.stack((xx,yy),-1),flow),-1),cert,i)
    model=None; model_forward=None; method=''; resolution={'external_input_hw':[H,W]}
    if mid=='xfeat_mnn':
        model=ref(); method='official XFeat MNN'
        def match(a,b,i):return model.match_xfeat(a,b,top_k=BUDGET,min_cossim=-1)
    elif mid=='xfeat_lighterglue':
        from modules.lighterglue import LighterGlue
        model=ref()
        model.lighterglue=LighterGlue(weights=str(path)).to(device).eval()
        # Upstream constructor is non-strict; independently verify all keys and
        # exact tensors after upstream documented key renaming.
        weight=state(path)
        for i in range(model.lighterglue.net.conf.n_layers):
            weight={k.replace(f'self_attn.{i}',f'transformers.{i}.self_attn').replace(
                f'cross_attn.{i}',f'transformers.{i}.cross_attn').replace('matcher.',''):v for k,v in weight.items()}
        live=model.lighterglue.net.state_dict()
        # Require all inference-relevant destination tensors. Upstream
        # strict=False permits surplus source keys; record rather than hide them.
        missing=set(live)-set(weight); unexpected=set(weight)-set(live)
        optional={k for k in missing if k=='confidence_thresholds' and k not in dict(model.lighterglue.net.named_parameters())}
        if model.lighterglue.net.conf.depth_confidence<=0:
            optional|={k for k in missing if k.startswith('token_confidence.')}
        required_missing=missing-optional
        mismatched=[k for k in set(live)&set(weight) if live[k].shape!=weight[k].shape or not torch.equal(live[k].cpu(),weight[k].to(dtype=live[k].dtype,device='cpu'))]
        auxiliary['lighterglue_load']={'missing_keys':sorted(missing),'unused_or_derived_missing':sorted(optional),'unexpected_keys':sorted(unexpected),'mismatched_keys':sorted(mismatched)}
        if required_missing or mismatched:
            raise ValueError('Official LighterGlue incomplete destination load: missing='+str(sorted(required_missing))+' mismatched='+str(sorted(mismatched))+' extra='+str(sorted(unexpected)))
        method='official XFeat LighterGlue'
        def match(a,b,i):
            d0,d1=model.detectAndCompute(torch.cat((tensor(a),tensor(b))),top_k=BUDGET)
            for d in (d0,d1):d['image_size']=(W,H)
            return model.match_lighterglue(d0,d1,min_conf=.1)[:2]
    elif mid.startswith('lg_'):
        from matcher_ladder import lg_template,LGLadder,decode_lg
        from matcher_ladder_matrix import LadderMatrixCell
        arm,feature=mid.split('__')
        detector=ref(); ck=legacy_state(path)
        if ck['cell_id']!=mid or ck['updates']!=meta['updates']:raise ValueError('LG checkpoint identity mismatch')
        if ck['schema']=='shared-lg-method-checkpoint-v2':
            from lg_training_method import MethodAlignedLGLadder
            matcher_class=MethodAlignedLGLadder
        elif ck['schema']=='shared-lg-checkpoint-v1':
            matcher_class=LGLadder
        else:raise ValueError('Unknown LG checkpoint model class')
        model=LadderMatrixCell(arm,feature,matcher_class(lg_template(seed=53,flash=False),arm,detach_features=feature=='frozen'),
                               xfeat_net=detector.net if feature=='unfrozen' else None)
        auxiliary['legacy_checkpoint_envelope']['matcher_class']=matcher_class.__name__
        model.load_state_dict(ck['model'],strict=True); model.to(device).eval(); del ck
        method='native LG ladder; fixed original detector; final assignment threshold .1'
        def match(a,b,i):
            a,b=tensor(a),tensor(b)
            d0,d1=detector.detectAndCompute(torch.cat((a,b)),top_k=BUDGET,detection_threshold=.05)
            xy0,xy1=d0['keypoints'][None],d1['keypoints'][None]
            if not xy0.shape[1] or not xy1.shape[1]:return np.empty((0,2)),np.empty((0,2))
            scores=model.forward_lg([a,b],[xy0,xy1]) if feature=='unfrozen' else model.forward_cached(
                d0['descriptors'][None],d1['descriptors'][None],xy0,xy1,(H,W),(H,W))
            ids=decode_lg(scores,.1)
            return arr(xy0[0,ids[:,0]]),arr(xy1[0,ids[:,1]])
    elif mid in COORDINATE_MODELS:
        from tiny_official_model import training_model_class
        from shared_window_native_tiny import native_rung_class
        from hybrid_model import HybridTiny
        from hybrid_context_variants import make_context
        from hybrid_coordinate_matching import forward as coordinate_forward,VERSION
        from vendor.xfeat.model import XFeatModel
        author=training_model_class(hy/'vendor/author/train_tiny_roma_v1_outdoor.py')
        arm=COORDINATE_MODELS[mid]
        # Reset exactly at construction, as production build_runtime does.
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        bb=XFeatModel(); bb.load_state_dict(xfeat_state(),strict=True)
        tiny=native_rung_class(author)(bb,'tiny_full','unfrozen'); tiny.exact_softmax=True
        model=HybridTiny(tiny,make_context(arm))
        if a.coordinate_trained_receipt or getattr(a,'published_hybrid',False):
            from hybrid_coordinate_matching import FULL_POLICY
            ck=state(path)
            recipe=ck.get('recipe',{})
            if (ck.get('schema')!='hybrid-native-window-checkpoint-v2'
                    or ck.get('run_id')!=meta['run_id'] or ck.get('updates')!=100000
                    or ck.get('next_batch')!=190523 or recipe.get('context_cell')!=arm
                    or recipe.get('matching_mode')!=VERSION or recipe.get('coordinate_policy')!=FULL_POLICY):
                raise ValueError('Wrong trained coordinate checkpoint: '+mid)
            model.load_state_dict(ck['model'],strict=True)
            del ck
        model=model.to(device).eval()
        auxiliary['coordinate_initialization']={'seed':SEED,'updates':meta['updates'],'arm':arm,'matching_version':VERSION,
            'xfeat_checkpoint':models['xfeat_mnn'],'parameters':sum(p.numel() for p in model.parameters()),
            'no_tiny_dense_correlation':True,'untrained_accuracy_not_evaluated':not bool(a.coordinate_trained_receipt or getattr(a,'published_hybrid',False))}
        method=('trained 100k' if a.coordinate_trained_receipt or getattr(a,'published_hybrid',False) else 'fresh')+' coordinate-read Hybrid; raw warp + coarse/fine CNN; common dense sampling'
        def model_forward(a,b):return coordinate_forward(model,a,b,arm)[1]
        def match(a,b,i):return dense_forward(lambda batch:model_forward(batch['im_A'],batch['im_B']),a,b,i)
    elif (mid.startswith('tiny_') and '__' in mid) or mid in ('hybrid_native','casp_context','edm_context','eloftr_context') or mid in WARP_VARIANTS:
        from tiny_official_model import training_model_class
        from shared_window_native_tiny import native_rung_class
        author=training_model_class(hy/'vendor/author/train_tiny_roma_v1_outdoor.py')
        ck=legacy_state(path) if '__' in mid else state(path)
        if ck['updates']!=meta['updates']:raise ValueError('Checkpoint step mismatch')
        if '__' in mid:
            arm,feature=mid.split('__')
            if ck['cell_id']!=mid:raise ValueError('Tiny cell identity mismatch')
            bb=backbone(trim=True)
            if feature=='frozen':
                from shared_window_rng import rng_digest
                if rng_digest(ck['reference_backbone'])!=ck['reference_backbone_sha256']:
                    raise ValueError('Frozen Tiny reference digest mismatch')
                bb.load_state_dict(ck['reference_backbone'],strict=True)
                bb.to(device).eval()
            model=native_rung_class(author)(bb,arm,feature)
        else:
            from hybrid_model import HybridTiny
            from hybrid_context_variants import make_context
            from vendor.xfeat.model import XFeatModel
            base_mid='hybrid_native' if mid in WARP_VARIANTS else mid
            if ck['recipe'].get('context_cell')!=base_mid or ck['next_batch']!=190523:raise ValueError('Context identity mismatch')
            bb=XFeatModel(); bb.load_state_dict(xfeat_state(),strict=True)
            model=HybridTiny(native_rung_class(author)(bb,'tiny_full','unfrozen'),make_context(base_mid))
        model.load_state_dict(ck['model'],strict=True); model.to(device).eval(); del ck
        method='native exact-softmax Tiny stages; finest available stage; common dense sampling'
        if mid in WARP_VARIANTS:
            from hybrid_warp_ablation import warp_forward
            variant=WARP_VARIANTS[mid]
            model.requires_grad_(False)
            mnn_detector=ref() if variant=='mnn' else None
            if mnn_detector is not None:mnn_detector.requires_grad_(False)
            stats={}
            auxiliary['warp_ablation']={'variant':variant,'trained_checkpoint_id':meta['id'],
                'zero_training':True,'dense_tiny_correlation':False,'original_context_retained':True,
                'attention_read':'extra A->B trained Q/K SDPA with coordinate values' if variant=='attention' else None,
                'mnn_seed_checkpoint':models['xfeat_mnn'] if variant=='mnn' else None,
                'mnn_interpolation':'nearest displacement on stride-8 grid; empty seeds -> identity' if variant=='mnn' else None,
                'counts_include_warmup':True,'counts':stats}
            method='zero-shot Hybrid '+variant+' warp; unchanged coarse/fine CNNs and common dense sampling'
            def match(a,b,i):
                points=None
                if mnn_detector is not None:
                    p0,p1=mnn_detector.match_xfeat(a,b,top_k=BUDGET,min_cossim=-1)
                    points=(arr(p0),arr(p1))
                return dense_forward(lambda batch:warp_forward(model,batch,variant,mnn_points=points,stats=stats),a,b,i)
        else:
            def match(a,b,i):return dense_forward(model,a,b,i)
    elif mid=='tiny_roma_official':
        from romatch import tiny_roma_v1_outdoor
        # Official constructor removes the three XFeat heads itself.
        model=tiny_roma_v1_outdoor(device,weights=state(path),xfeat=backbone(trim=False)).eval()
        method='official TinyRoMa default approximate inference; common dense sampling'
        def match(a,b,i):
            warp,cert=model.match(tensor(a),tensor(b),batched=False)
            return sample_dense(warp,cert,i)
    elif mid=='roma_outdoor':
        from romatch import roma_outdoor
        # RoMa excludes DINOv2 from its main state; separately resolve/cache it.
        dino=offline_hub('https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth',map_location='cpu')
        model=roma_outdoor(device,weights=state(path),dinov2_weights=dino,
            coarse_res=560,upsample_res=864,use_custom_corr=False,
            amp_dtype=torch.float16 if mode=='gpu' else torch.float32).eval()
        del dino
        resolution.update(coarse=560,upsample=864)
        method='official RoMa outdoor; common dense sampling; CPU fp32'
        def match(a,b,i):
            warp,cert=model.match(Image.fromarray(a),Image.fromarray(b),device=device)
            return sample_dense(warp,cert,i)
    elif mid=='roma_v2':
        from romav2 import RoMaV2
        model=RoMaV2(RoMaV2.Cfg(setting='mega1500',compile=False)).to(device).eval()
        if str(path) not in auxiliary or 'dinov3_source' not in auxiliary:raise ValueError('RoMaV2 constructor did not use inventoried weight and pinned descriptor source')
        method='official RoMaV2 mega1500; official sample API; max 4096'
        resolution['internal_setting']='mega1500'
        def match(a,b,i):
            pred=model.match(a,b)
            torch.manual_seed(SEED+i)
            matches,*_=model.sample(pred,BUDGET)
            a,b=model.to_pixel_coordinates(matches,H,W,H,W)
            return arr(a),arr(b)
    else:raise ValueError('Unsupported model '+mid)
    if mode!='gpu' and opt!='stock':
        if mid not in (*PUBLISHED_HYBRIDS,'xfeat_mnn'):
            raise ValueError('CPU optimization supports the eight final Hybrid models and XFeat')
        if model_forward is not None:
            raw_forward=model_forward
        elif mid in PUBLISHED_HYBRIDS:
            def raw_forward(x,y):return model({'im_A':x,'im_B':y})
        else:
            def raw_forward(x,y):
                return model.net(torch.cat((x,y),0))
        # Compare real feature/flow/confidence outputs, before stochastic sampling.
        # Model setup, parity checks and oneDNN verbose smoke are outside timing.
        (im0,im1),_=get_pair(indices[0])
        x,y=tensor(im0),tensor(im1)
        with torch.inference_mode():
            before=raw_forward(x,y)
            if opt=='final-casp':
                if mid!='coordinate_casp':raise ValueError('Final CPU profile requires V2 CasP')
                from casp_final import FinalCasP, sample_final, verify_sampler
                final_cpu=FinalCasP(model,x,y,a.native_threads)
                optimized_forward=final_cpu
                def match(a,b,i):
                    stages=final_cpu(tensor(a),tensor(b))
                    tick=time.perf_counter()
                    matches=sample_final(stages[min(stages)],H,W,BUDGET,SEED+i)
                    p0,p1=normalized_to_pixels(arr(matches))
                    final_cpu.last_stage_ms['sampling']=(time.perf_counter()-tick)*1000
                    return p0,p1
                cpu_info.update(final_cpu.report)
                stages=optimized_forward(x,y)
                cpu_info['sampling_parity']=verify_sampler(stages[min(stages)],H,W,BUDGET,SEED+indices[0])
                del stages
            elif opt in ('pthread-casp','pthread-casp-cnn'):
                if mid!='coordinate_casp':raise ValueError('Native profile requires trained V2 CasP')
                from casp_native import native_context, build_info
                native_threads=1 if mode=='cpu1' else a.native_threads
                if not 1<=native_threads<=64:raise ValueError('Invalid native pthread count')
                if opt=='pthread-casp-cnn':cpu_info.update(prepare(model,torch))
                def context_read(ctx,x,y):return native_context(ctx,x,y,native_threads)
                def optimized_forward(x,y):
                    return coordinate_forward(model,x,y,arm,context_override=context_read)[1]
                def match(a,b,i):return dense_forward(lambda batch:optimized_forward(batch['im_A'],batch['im_B']),a,b,i)
                cpu_info.update(native_pthreads=native_threads, native_kernel=build_info(),
                    casp_preprojected=True,casp_attention='AVX512 fused QK softmax V+XY; pthread region parallelism; exact SIMD top-k with tie fallback')
            elif opt in ('avx2-casp','avx512-casp','avx512-casp-cnn'):
                if mid!='coordinate_casp':raise ValueError('CasP profile requires trained V2 CasP')
                from casp_cpu import projected_casp
                if opt=='avx512-casp-cnn':cpu_info.update(prepare(model,torch))
                def optimized_forward(x,y):
                    return coordinate_forward(model,x,y,arm,context_override=projected_casp)[1]
                def match(a,b,i):return dense_forward(lambda batch:optimized_forward(batch['im_A'],batch['im_B']),a,b,i)
                cpu_info.update(casp_preprojected=True,casp_chunk=128 if threads==1 else 512,
                    casp_attention='FP32 batched matmul, exact softmax, shared feature+coordinate read')
            else:
                cpu_info.update(prepare(model,torch))
                optimized_forward=raw_forward
            if opt=='avx512-blocked' and mid in PUBLISHED_HYBRIDS and mid not in COORDINATE_MODELS:
                def optimized_forward(x,y):return blocked_v1_forward(model,x,y)
                def match(a,b,i):return dense_forward(lambda batch:optimized_forward(batch['im_A'],batch['im_B']),a,b,i)
            after=optimized_forward(x,y)
            cpu_info['parity']=compare_outputs(before,after,torch)
            del before,after,x,y
        cpu_info['blocked_correlation']=opt=='avx512-blocked' and mid in PUBLISHED_HYBRIDS and mid not in COORDINATE_MODELS
        method+='; CPU '+opt
    env=environment(torch,cv2,threads,device,a.g2l)
    if cpu_info is not None:env['cpu_optimization']=cpu_info
    directory=a.output/mid/mode; directory.mkdir(parents=True,exist_ok=True)
    save(directory/'environment.json',env)
    # Optional separate qualitative consumer: reuse exact checkpoint loading and matcher.
    # The regular benchmark path and its timing protocol remain unchanged.
    if qualitative is not None:
        return qualitative(match,meta,auxiliary,method,resolution)
    def sync():
        if mode=='gpu':torch.cuda.synchronize()
    def pair_call(i,prepared=None):
        sync(); tick=time.perf_counter()
        (a0,b0),row=get_pair(i) if prepared is None else prepared
        data_ms=(time.perf_counter()-tick)*1000
        with torch.inference_mode():p0,p1=match(a0,b0,i)
        p0,p1=np.asarray(p0,dtype=np.float64).reshape(-1,2),np.asarray(p1,dtype=np.float64).reshape(-1,2)
        if p0.shape!=p1.shape or len(p0)>BUDGET:raise ValueError('Invalid matching output or exceeded match budget')
        valid=np.isfinite(p0).all(1)&np.isfinite(p1).all(1)
        valid&=(p0[:,0]>=0)&(p0[:,0]<W)&(p0[:,1]>=0)&(p0[:,1]<H)
        valid&=(p1[:,0]>=0)&(p1[:,0]<W)&(p1[:,1]>=0)&(p1[:,1]<H)
        p0,p1=p0[valid],p1[valid]
        # Inverse fixed input resize then original metadata scale: native pixels.
        p0*=np.array([row['size0_hw'][1]/W,row['size0_hw'][0]/H])*np.asarray(row['scale0'])
        p1*=np.array([row['size1_hw'][1]/W,row['size1_hw'][0]/H])*np.asarray(row['scale1'])
        sync(); elapsed=(time.perf_counter()-tick)*1000
        if opt=='final-casp' and mode!='gpu':
            final_cpu.last_stage_ms['load']=data_ms
            final_cpu.last_stage_ms['other']=max(0.,elapsed-sum(final_cpu.last_stage_ms.values()))
        return p0,p1,row,elapsed
    def cam(k):
        return {'model':'PINHOLE','width':int(round(2*k[0,2])),'height':int(round(2*k[1,2])),
                'params':[float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2])]}
    def pose(p0,p1,row,i):
        if len(p0)<5:return None,0,'insufficient_matches'
        try:
            result,info=poselib.estimate_relative_pose(p0,p1,cam(np.asarray(row['K0'])),cam(np.asarray(row['K1'])),
                {'max_epipolar_error':2.5,'success_prob':.99999,'min_iterations':20,'max_iterations':1000,'seed':SEED+i})
            if result is None:return None,0,'no_pose'
            gt=np.asarray(row['T_0to1']); t=np.asarray(result.t).reshape(3); g=gt[:3,3]
            denom=np.linalg.norm(t)*np.linalg.norm(g)
            te=180. if denom<=1e-12 else np.degrees(np.arccos(np.clip(t@g/denom,-1,1)))
            te=min(te,180-te) if denom>1e-12 else te
            re=np.degrees(np.arccos(np.clip((np.trace(np.asarray(result.R).T@gt[:3,:3])-1)/2,-1,1)))
            err=float(max(te,re))
            return (err if np.isfinite(err) else None),int(np.asarray(info.get('inliers',[])).sum()),None
        except Exception as e:return None,0,repr(e)
    def auc(errors,t):
        x=np.array([0.]+sorted(float('inf') if e is None else e for e in errors))
        y=np.linspace(0,1,len(x)); j=np.searchsorted(x,t)
        trap=getattr(np,'trapezoid',None) or np.trapz
        return 100*float(trap(np.r_[y[:j],y[j-1]],np.r_[x[:j],t])/t)
    if a.smoke:
        p0,p1,row,ms=pair_call(indices[0])
        result={'status':'passed','matches':len(p0),'latency_ms':ms,'auxiliary':auxiliary}
        if (mode=='gpu' and not a.coordinate_latency) or (mode!='gpu' and getattr(a,'cpu_pose_check',False)):
            err,n,failure=pose(p0,p1,row,indices[0])
            if failure not in (None,'insufficient_matches','no_pose'):raise RuntimeError('Smoke pose solver: '+str(failure))
            result.update(pose_error_deg=err,pose_failure=failure)
        save(directory/'smoke.json',result)
        return
    for i in indices[:a.warmup]:pair_call(i)
    if mode=='gpu':torch.cuda.reset_peak_memory_stats()
    # Time identical pair subset on every device. GPU accuracy uses all pairs.
    measured=range(1500) if mode=='gpu' and not a.coordinate_latency else indices
    rows=[]
    with (directory/'pairs.jsonl').open('w') as log:
        for i in measured:
            p0,p1,row,ms=pair_call(i)
            result={'index':i,'pair_names':row['pair_names'],'scene_id':row.get('scene_id'),
                    'matches':len(p0),'latency_ms':ms,'latency_subset':i in indices}
            if opt=='final-casp' and mode!='gpu':result['stage_ms']=dict(final_cpu.last_stage_ms)
            if (mode=='gpu' and not a.coordinate_latency) or (mode!='gpu' and getattr(a,'cpu_pose_check',False)):
                err,n,failure=pose(p0,p1,row,i);result.update(pose_error_deg=err,inliers=n,pose_failure=failure)
            rows.append(result); log.write(json.dumps(result,allow_nan=False)+'\n');log.flush()
            if len(rows)%50==0 or len(rows)==len(measured):
                print(mid,mode,len(rows),'/',len(measured),flush=True)
    times=np.asarray([r['latency_ms'] for r in rows if r['latency_subset']])
    result={'status':'passed','model':mid,'mode':mode,'checkpoint':meta,'method':method,'resolution':resolution,
        'latency_boundary':'disk image decode + resize + transfer + feature/match + sample/decode + CPU native coordinates; excludes model load and pose solver',
        'match_budget':BUDGET,'latency_indices':indices,'latency_count':len(times),'warmup':a.warmup,
        'latency_mean_ms':float(times.mean()),'latency_p50_ms':float(np.median(times)),
        'latency_p95_ms':float(np.percentile(times,95)),'cpu_threads':threads,'evaluated_pairs':len(rows),
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if mode=='gpu' else None,
        'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved() if mode=='gpu' else None,
        'peak_process_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'auxiliary':auxiliary,'metadata_sha256':inv['metadata_sha256'],
        'environment_file':str(directory/'environment.json')}
    if cpu_info is not None:result['cpu_optimization']=cpu_info
    if opt=='final-casp' and mode!='gpu':
        result['stage_mean_ms']={k:float(np.mean([r['stage_ms'][k] for r in rows])) for k in rows[0]['stage_ms']}
    if getattr(a,'stream_io',False) and mode=='cpu_multi':
        if opt!='final-casp':raise ValueError('Stream I/O requires final CasP')
        from casp_stream import run_stream
        def consume(i,data):
            p0,p1,row,ms=pair_call(i,prepared=data)
            return {'index':i,'pair_names':row['pair_names'],'matches':len(p0),'inference_ms':ms}
        # Avoid nested OpenCV parallel regions competing with the CPU model.
        # This is a distinct stream pass; original single-pair latency is unchanged.
        previous=cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:result['stream_io']=run_stream(indices,get_pair,consume,directory/'stream_pairs.jsonl')
        finally:cv2.setNumThreads(previous)
    if mode!='gpu' and getattr(a,'cpu_pose_check',False):
        errors=[r['pose_error_deg'] for r in rows]
        if any(r['pose_failure'] not in (None,'insufficient_matches','no_pose') for r in rows):raise RuntimeError('CPU pose solver error')
        result.update(cpu_subset_auc5=auc(errors,5),cpu_subset_auc10=auc(errors,10),cpu_subset_auc20=auc(errors,20),cpu_subset_pose_failures=sum(e is None for e in errors),mean_matches=float(np.mean([r['matches'] for r in rows])))
    if a.coordinate_latency:
        result.update(latency_only=True,mean_matches=float(np.mean([r['matches'] for r in rows])))
        if model_forward is not None:
            # Separate second pass: input tensors already on device; no disk,
            # transfer, output sampling or coordinate conversion. Sync each pair.
            forward_times=[]
            with torch.inference_mode():
                for i in indices:
                    (a0,b0),_=get_pair(i); a0,b0=tensor(a0),tensor(b0)
                    sync(); tick=time.perf_counter()
                    stages=model_forward(a0,b0); sync()
                    forward_times.append((time.perf_counter()-tick)*1000)
                    if not all(bool(torch.isfinite(v['flow']).all()) and bool(torch.isfinite(v['certainty']).all()) for v in stages.values()):
                        raise ValueError('Nonfinite coordinate forward output')
                    del stages,a0,b0
            save(directory/'forward_latency.json',{'indices':indices,'milliseconds':forward_times,
                'boundary':'device-resident RGB tensors to scale4/8 flow+certainty; excludes sampling and transfer'})
            result.update(forward_mean_ms=float(np.mean(forward_times)),forward_p50_ms=float(np.median(forward_times)),
                          forward_p95_ms=float(np.percentile(forward_times,95)))
    if mode=='gpu' and not a.coordinate_latency:
        errors=[r['pose_error_deg'] for r in rows]
        result.update(auc5=auc(errors,5),auc10=auc(errors,10),auc20=auc(errors,20),
                      pose_failures=sum(e is None for e in errors),mean_matches=float(np.mean([r['matches'] for r in rows])))
        # Systematic solver errors are not real model failures.
        if any(r['pose_failure'] not in (None,'insufficient_matches','no_pose') for r in rows):
            # An incompatible solver option or API must not become an apparent
            # model accuracy result. Raw per-pair logs preserve the exception.
            raise RuntimeError('Pose solver raised an exception; inspect per-pair logs')
    save(directory/'metrics.json',result)
    print(json.dumps(result,allow_nan=False),flush=True)

def parent(a,inv,models):
    selected=a.models.split(',') if a.models else (list(PUBLISHED_HYBRIDS) if getattr(a,'published_hybrid',False) else list(COORDINATE_MODELS) if (a.coordinate_latency or a.coordinate_trained_receipt) else list(WARP_MODELS) if a.warp_ablation else list(models))
    if a.coordinate_latency:
        if a.warp_ablation or a.repair_resume or a.prepare_deps or not set(selected)<=set(COORDINATE_MODELS)|set(COORDINATE_CONTROLS):
            raise ValueError('Coordinate latency permits only coordinate models and listed controls')
        if a.output.resolve().name in ('final-eval-25','hybrid-warp-ablation'):
            raise ValueError('Use a separate coordinate latency output')
    if a.coordinate_trained_receipt:
        if not set(selected)<=set(COORDINATE_MODELS):
            raise ValueError('Trained coordinate evaluation accepts only the four coordinate arms')
        if a.output.resolve().name in ('final-eval-25','hybrid-warp-ablation','coordinate-latency-init'):
            raise ValueError('Use a new trained coordinate output directory')
    if a.warp_ablation and (a.repair_resume or not set(selected)<=set(WARP_MODELS)):
        raise ValueError('Warp ablation requires separate output and only four Hybrid arms')
    if a.warp_ablation and a.output.resolve().name=='final-eval-25':
        raise ValueError('Do not write warp ablations into completed final-eval-25')
    modes=a.modes.split(',')
    opt=getattr(a,'cpu_opt','stock')
    if opt in ('avx2-casp','avx512-casp','avx512-casp-cnn','pthread-casp','pthread-casp-cnn','final-casp') and selected!=['coordinate_casp']:
        raise ValueError('Select only coordinate_casp for CasP optimization')
    if opt!='stock' and ('gpu' in modes or not set(selected)<=set(PUBLISHED_HYBRIDS)|{'xfeat_mnn'} or a.coordinate_latency or a.warp_ablation or a.repair_resume):
        raise ValueError('CPU optimization requires CPU-only final Hybrid/XFeat evaluation')
    if not set(selected)<=set(models) or not set(modes)<=set(MODES):raise ValueError('Unknown model/mode')
    if not 1<=a.latency_pairs<=1500 or not 1<=a.warmup<=a.latency_pairs or a.cpu_threads<0:raise ValueError('Invalid settings')
    if a.cpu_threads>cpu_threads():raise ValueError('CPU thread request exceeds visible allocation')
    if a.output.exists() and not a.resume:raise FileExistsError('New output directory required; use --resume explicitly')
    a.output.mkdir(parents=True,exist_ok=True)
    protocol={'inventory_sha256':sha(a.inventory),'source_commit':inv['source_commit'],'metadata_sha256':inv['metadata_sha256'],
        'dataset_root':str((a.dataset_root or Path(inv['dataset_root'])).resolve()),
        'metadata_path':str((a.metadata or Path(inv['metadata'])).resolve()),'g2l':str(a.g2l.resolve()),
        'input_hw':[H,W],'latency_pairs':a.latency_pairs,'warmup':a.warmup,'cpu_threads':a.cpu_threads or cpu_threads(),
        'seed':SEED,'budget':BUDGET,'models':selected,'modes':modes,'git':shell('git','-C',str(ROOT),'rev-parse','HEAD')}
    if a.coordinate_latency:protocol['coordinate_latency_only']=True
    if a.coordinate_trained_receipt:
        protocol['coordinate_trained_receipt_sha256']=sha(a.coordinate_trained_receipt)
        protocol['coordinate_checkpoint_refs']={mid:models[mid] for mid in selected}
    if getattr(a,'published_hybrid',False):
        protocol['published_manifest_sha256']=sha(PUBLISHED_MANIFEST)
        protocol['published_checkpoint_refs']={mid:models[mid] for mid in PUBLISHED_HYBRIDS}
    if opt!='stock' or a.cpu_pose_check:
        protocol.update(cpu_opt=opt,cpu_pose_check=a.cpu_pose_check)
    if getattr(a,'stream_io',False):
        if opt!='final-casp' or 'cpu_multi' not in modes:raise ValueError('Stream requires final CasP CPU multi mode')
        protocol['stream_io']=True
    if opt.startswith('pthread-') or opt=='final-casp':
        if not 1<=a.native_threads<=64:raise ValueError('Invalid pthread count')
        protocol['native_threads']=a.native_threads
    protocol_path=a.output/'protocol.json'
    if a.repair_resume and not a.resume:raise ValueError('--repair-resume requires --resume')
    if protocol_path.exists():
        prior=json.loads(protocol_path.read_text())
        if prior!=protocol:
            old_without_git={k:v for k,v in prior.items() if k!='git'}
            new_without_git={k:v for k,v in protocol.items() if k!='git'}
            if not a.repair_resume or prior.get('git') not in (PREVIOUS_EVAL,FIRST_REPAIR) or old_without_git!=new_without_git:
                raise ValueError('Resume protocol changed; cannot combine incomparable results')
            if protocol['inventory_sha256']!=ORIGINAL_INVENTORY_SHA:raise ValueError('Original inventory required')
            # Preserve results from the original and first repair evaluators only.
            import importlib.metadata as md
            cpu_name=next((x.split(':',1)[1].strip() for x in shell('lscpu').splitlines() if x.startswith('Model name:')),None)
            gpu_info=shell('nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader')
            for mid in selected:
                for mode in modes:
                    d=a.output/mid/mode; p=d/'metrics.json'
                    if not p.is_file():continue
                    m=json.loads(p.read_text())
                    if m.get('status')!='passed':continue
                    allowed_models=REUSABLE | (FIRST_REPAIR_MODELS if prior['git']==FIRST_REPAIR else set())
                    if mid not in allowed_models or m.get('checkpoint')!=models[mid] or m.get('metadata_sha256')!=inv['metadata_sha256'] or not (d/'pairs.jsonl').is_file():
                        raise ValueError('Unexpected reusable result: '+str(d))
                    e=json.loads((d/'environment.json').read_text())
                    previous_cpu=next((x.split(':',1)[1].strip() for x in e['lscpu'].splitlines() if x.startswith('Model name:')),None)
                    expected_git=PREVIOUS_EVAL if mid in REUSABLE else FIRST_REPAIR
                    if not cpu_name or cpu_name!=previous_cpu or e.get('git_ml_fp')!=expected_git or e.get('python')!=sys.version:
                        raise ValueError('Reusable CPU/Python/source environment differs: '+str(d))
                    for pkg,version in e['versions'].items():
                        try:actual=md.version(pkg)
                        except md.PackageNotFoundError:actual=None
                        if actual!=version:raise ValueError('Reusable package version differs: '+pkg)
                    for source,commit in e['source_commits'].items():
                        if shell('git','-C',str(a.g2l/'third_party'/source),'rev-parse','HEAD')!=commit:
                            raise ValueError('Reusable third party source differs: '+source)
                    if mode=='gpu' and (not e.get('gpu_name') or e['gpu_name'] not in gpu_info or '595.99.02' not in gpu_info):
                        raise ValueError('Reusable GPU/driver differs')
                    if m.get('cpu_threads')!=(protocol['cpu_threads'] if mode=='cpu_multi' else 1):
                        raise ValueError('Reusable thread count differs')
            archive=a.output/('protocol.before_repair.json' if prior['git']==PREVIOUS_EVAL else 'protocol.before_repair2.json')
            if archive.exists() and json.loads(archive.read_text())!=prior:raise ValueError('Original protocol archive conflict')
            save(archive,prior)
    elif a.repair_resume:
        raise ValueError('Original protocol.json required for repair resume')
    save(protocol_path,protocol)
    if a.prepare_deps:prepare_dependencies(a,selected)
    def aggregate():
        data=[]
        for mid in selected:
            for mode in modes:
                d=a.output/mid/mode
                p=d/'metrics.json'
                if p.is_file():data.append(json.loads(p.read_text()))
        save(a.output/'results.json',data)
        fields=['model','status','auc5','auc10','auc20','pose_failures','gpu_mean_ms','gpu_p50_ms','gpu_p95_ms',
                'cpu1_mean_ms','cpu1_p50_ms','cpu1_p95_ms','cpu_multi_mean_ms','cpu_multi_p50_ms','cpu_multi_p95_ms','cpu_multi_threads','gpu_peak_allocated_bytes','gpu_peak_reserved_bytes']
        if a.coordinate_latency:
            fields += [m+'_forward_'+k+'_ms' for m in modes for k in ('mean','p50','p95')]
        with (a.output/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for mid in selected:
                by={r['mode']:r for r in data if r['model']==mid}
                row={'model':mid,'status':';'.join(m+':'+by.get(m,{}).get('status','pending') for m in modes)}
                for m in modes:
                    v=by.get(m,{})
                    for k in ('mean','p50','p95'):row[m+'_'+k+'_ms']=v.get('latency_'+k+'_ms')
                    if a.coordinate_latency:
                        for k in ('mean','p50','p95'):row[m+'_forward_'+k+'_ms']=v.get('forward_'+k+'_ms')
                    if m=='gpu':
                        row.update({k:v.get(k) for k in ('auc5','auc10','auc20','pose_failures')})
                        row['gpu_peak_allocated_bytes']=v.get('peak_gpu_allocated_bytes')
                        row['gpu_peak_reserved_bytes']=v.get('peak_gpu_reserved_bytes')
                    if m=='cpu_multi':row['cpu_multi_threads']=v.get('cpu_threads')
                writer.writerow(row)
    for mid in selected:
        for mode in modes:
            directory=a.output/mid/mode;directory.mkdir(parents=True,exist_ok=True)
            metrics=directory/'metrics.json'
            if a.resume and metrics.is_file() and json.loads(metrics.read_text()).get('status')=='passed':continue
            n=protocol['cpu_threads'] if mode=='cpu_multi' else 1
            env=dict(os.environ,OMP_NUM_THREADS=str(n),MKL_NUM_THREADS=str(n),OPENBLAS_NUM_THREADS=str(n),
                NUMEXPR_NUM_THREADS=str(n),VECLIB_MAXIMUM_THREADS=str(n),PYTHONHASHSEED=str(SEED),
                TORCH_HOME=str(CACHE/'torch'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            if mode!='gpu':
                env['CUDA_VISIBLE_DEVICES']=''
                from cpu_avx512 import child_environment
                env.update(child_environment(opt))
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(a.output),'--inventory',str(a.inventory),
                 '--g2l',str(a.g2l),'--latency-pairs',str(a.latency_pairs),'--warmup',str(a.warmup),
                 '--cpu-threads',str(protocol['cpu_threads']),'--child',mid,mode]
            if getattr(a,'published_hybrid',False):cmd+=['--published-hybrid']
            if opt!='stock':cmd+=['--cpu-opt',opt]
            if opt.startswith('pthread-') or opt=='final-casp':cmd+=['--native-threads',str(a.native_threads)]
            if a.cpu_pose_check:cmd+=['--cpu-pose-check']
            if getattr(a,'stream_io',False):cmd+=['--stream-io']
            if a.warp_ablation:cmd+=['--warp-ablation']
            if a.coordinate_latency:cmd+=['--coordinate-latency']
            if a.coordinate_trained_receipt:cmd+=['--coordinate-trained-receipt',str(a.coordinate_trained_receipt.resolve())]
            if a.dataset_root:cmd+=['--dataset-root',str(a.dataset_root)]
            if a.metadata:cmd+=['--metadata',str(a.metadata)]
            print('SMOKE',mid,mode,flush=True)
            smoke=directory/'smoke.json'; smoke.unlink(missing_ok=True)
            with (directory/'smoke.log').open('a') as log:
                smoke_env=dict(env)
                if opt not in ('stock','final-casp'):smoke_env.update(ONEDNN_VERBOSE='1',DNNL_VERBOSE='1')
                probe=subprocess.run(cmd+['--smoke'],env=smoke_env,stdout=log,stderr=subprocess.STDOUT)
            if probe.returncode or not smoke.is_file():
                save(metrics,{'model':mid,'mode':mode,'status':'failed','stage':'smoke','exit_code':probe.returncode,'log':str(directory/'smoke.log')})
                aggregate()
                continue
            print('START',mid,mode,flush=True)
            metrics.unlink(missing_ok=True)
            with (directory/'driver.log').open('a') as log:
                proc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode or not metrics.is_file():
                save(metrics,{'model':mid,'mode':mode,'status':'failed','exit_code':proc.returncode,'log':str(directory/'driver.log')})
            aggregate()
    aggregate()
    print('FINISHED',a.output/'comparison.csv',flush=True)
    if any(json.loads((a.output/mid/mode/'metrics.json').read_text()).get('status')!='passed' for mid in selected for mode in modes):
        raise SystemExit(1)

if __name__=='__main__':
    a=args(); inv,models=config(a)
    if a.child:
        try:run_child(a,inv,models,*a.child)
        except Exception:
            traceback.print_exc();sys.exit(1)
    else:parent(a,inv,models)
