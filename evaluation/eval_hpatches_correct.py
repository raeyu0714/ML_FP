#!/usr/bin/env python3
"""HPatches Correct@1/3/5: all 116 sequences, five pairs per sequence.

Same SHA-verified models and 4096 match cap as the final MegaDepth evaluator.
One model process at a time; no training or downloads. All pairs retained,
including hard failures. This is a fixed-res protocol, not a claim of exact
comparability with published HPatches numbers.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import run_all as ev
from visualize_hpatches import BASE, DEFAULT_HP, DEFAULT_RECEIPT, pair_info, inside, project

PINNED=Path(__file__).with_name('hpatches_final29_checkpoints.json')
SPARSE_MODELS={'xfeat_mnn','xfeat_lighterglue'}

MODELS = {
    'xfeat_mnn':'XFeat', 'roma_outdoor':'RoMa Outdoor',
    'roma_v2':'RoMa V2', 'xfeat_lighterglue':'XFeat + official matcher', 'tiny_roma_official':'Official compact dense matcher',
    **{f'lg_{arm}__{state}':f'Interaction {arm} ({state})' for arm in ('head','self1','pair1','pair2','pair6') for state in ('frozen','unfrozen')},
    **{f'tiny_{arm}__{state}':f'Refinement {arm} ({state})' for arm in ('corr','coarse','full') for state in ('frozen','unfrozen')},
    'hybrid_native':'V1 Native', 'casp_context':'V1 CasP',
    'edm_context':'V1 EDM', 'eloftr_context':'V1 ELoFTR',
    'coordinate_native':'V2 Native', 'coordinate_casp':'V2 CasP',
    'coordinate_edm':'V2 EDM', 'coordinate_eloftr':'V2 ELoFTR',
}
THRESHOLDS=(1,3,5)
EXPECTED={'i':57,'v':59}

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hpatches',type=Path,default=DEFAULT_HP)
    p.add_argument('--coordinate-receipt',type=Path,default=DEFAULT_RECEIPT)
    p.add_argument('--g2l',type=Path,default=ev.DEFAULT_G2L)
    p.add_argument('--output',type=Path,default=BASE/'hpatches-correct3-all29-v1')
    p.add_argument('--published-hybrid',action='store_true',help='Evaluate the eight bundled 100k Hybrid checkpoints only')
    p.add_argument('--resume',action='store_true',help='Resume only under the exact same protocol and checkpoint inventory')
    p.add_argument('--child',choices=MODELS,help=argparse.SUPPRESS)
    return p.parse_args()

def native(p,size,mid):
    import numpy as np
    # XFeat sparse locations are pixel indices; dense outputs are generated
    # by align_corners=False normalized coordinates mapped to edge pixels
    # (x+1)*W/2 in run_all.sample_dense. Convert each to OpenCV pixel centers.
    offset=.5 if mid in SPARSE_MODELS or mid.startswith('lg_') else 0.
    return (p+offset)*np.asarray(size,dtype=np.float64)/np.array([ev.W,ev.H])-.5

def scores(p0,p1,row):
    import numpy as np
    gt=project(p0,np.asarray(row['homography']))
    err=np.linalg.norm(p1-gt,axis=1)
    visible=inside(gt,*row['native_size_b'])
    counts={f'correct{t}':int((visible & np.isfinite(err) & (err<=t)).sum()) for t in THRESHOLDS}
    return counts,int(visible.sum())

def sanity():
    import numpy as np
    row={'homography':[[1,0,10],[0,1,5],[0,0,1]],'native_size_b':[100,100]}
    p0=np.array([[10.,10.],[20.,20.],[30.,30.],[99.,99.]])
    p1=np.array([[20.,15.],[32.,25.],[44.,35.],[99.,99.]])
    assert scores(p0,p1,row)==({'correct1':1,'correct3':2,'correct5':3},3)
    assert np.allclose(native(np.array([[0.,0.]]),[ev.W,ev.H],'xfeat_mnn'),[[0,0]])
    assert np.allclose(native(np.array([[.5,.5]]),[ev.W,ev.H],'coordinate_eloftr'),[[0,0]])
    assert np.allclose(native(np.array([[0.,0.]]),[ev.W,ev.H],'lg_pair6__unfrozen'),[[0,0]])
    assert np.allclose(native(np.array([[0.,0.]]),[ev.W,ev.H],'xfeat_lighterglue'),[[0,0]])
    assert np.allclose(native(np.array([[.5,.5]]),[ev.W,ev.H],'roma_v2'),[[0,0]])

def manifest(root):
    rows=[]; counts={'i':0,'v':0}
    root=root.resolve(strict=True)
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name[:2] not in ('i_','v_'): continue
        counts[d.name[0]]+=1
        for target in range(2,7):
            row=pair_info(d,target)
            row.update(index=len(rows),category='illumination' if d.name.startswith('i_') else 'viewpoint')
            rows.append(row)
    if counts!=EXPECTED or len(rows)!=580:
        raise ValueError(f'Expected full 116-sequence HPatches (57 i,59 v;580 pairs), got {counts}, {len(rows)} pairs')
    return rows

def aggregate(rows):
    out={}
    for subset in ('all','illumination','viewpoint'):
        group=[r for r in rows if subset=='all' or r['category']==subset]
        total=sum(r['valid_matches'] for r in group)
        result={'pairs':len(group),'valid_matches':total,'raw_matches':sum(r['raw_matches'] for r in group),
                'gt_visible_matches':sum(r['gt_visible_matches'] for r in group),
                'empty_pairs':sum(r['valid_matches']==0 for r in group),
                'mean_matches_per_pair':total/len(group),
                'pairs_with_at_least_5_matches':sum(r['valid_matches']>=5 for r in group),
                'pairs_with_at_least_5_correct3':sum(r['correct3']>=5 for r in group)}
        for t in THRESHOLDS:
            key=f'correct{t}'
            n=sum(r[key] for r in group)
            result[key]=n
            result[f'correct_at_{t}_micro_pct']=100*n/total if total else 0.
            result[f'correct_at_{t}_macro_pct']=100*sum(r[key]/r['valid_matches'] if r['valid_matches'] else 0. for r in group)/len(group)
            result[f'correct_at_{t}_per_pair']=n/len(group)
        out[subset]=result
    return out

def evaluator_options(a):
    return SimpleNamespace(output=a.output,inventory=ev.HERE/'ray_model_inventory.json',
        g2l=a.g2l,dataset_root=None,metadata=None,cpu_threads=1,latency_pairs=1,warmup=1,
        coordinate_latency=False,coordinate_trained_receipt=None if a.published_hybrid else a.coordinate_receipt,
        published_hybrid=a.published_hybrid,
        warp_ablation=False,repair_resume=False,prepare_deps=False,smoke=False)

def preflight(a):
    opts=evaluator_options(a)
    fixed=json.loads(PINNED.read_text())
    if ev.sha(opts.inventory)!=fixed['original_inventory_sha256']: raise ValueError('Original evaluator inventory changed')
    inv,models=ev.config(opts)
    expected={x['id']:x for x in fixed['models']}
    if len(expected)!=29 or set(expected)!=set(MODELS) or set(models)!=set(expected): raise ValueError('29-model inventory mismatch')
    selected=list(ev.PUBLISHED_HYBRIDS) if a.published_hybrid else list(MODELS)
    validated=[]
    for mid in selected:
        live=models[mid]; reference=expected[mid]
        for key in ('id','bytes','sha256','updates'):
            if live.get(key)!=reference[key]: raise ValueError(f'Checkpoint identity mismatch: {mid}: {key}')
        # Paths may move only when the original SHA-pinned inventory and receipt still resolve to the exact same content.
        path=Path(live['path']).resolve(strict=True)
        if not a.published_hybrid and path!=Path(reference['path']).resolve(strict=True): raise ValueError(f'Checkpoint path mismatch: {mid}')
        ev.checked(live)
        validated.append(dict(reference,resolved_path=str(path),status='verified'))
        print('VERIFIED',mid,path,flush=True)
    if a.published_hybrid:
        ev.checked(models['xfeat_mnn'])
        return dict(models=validated,inventory_sha256=ev.sha(opts.inventory),pinned_manifest_sha256=ev.sha(PINNED),published_manifest_sha256=ev.sha(ev.PUBLISHED_MANIFEST),coordinate_receipt_sha256=None)
    dino=next((x for x in ev.dino2_candidates(a.g2l) if x.is_file()),None)
    if dino is None: raise FileNotFoundError('Offline DINOv2 dependency not present')
    source=ev.dino3_source(a.g2l)
    if source is None: raise FileNotFoundError('Pinned offline DINOv3 source not present')
    return dict(models=validated,inventory_sha256=ev.sha(opts.inventory),pinned_manifest_sha256=ev.sha(PINNED),
                coordinate_receipt_sha256=ev.sha(a.coordinate_receipt),dino2_path=str(dino.resolve()),dino2_sha256=ev.sha(dino),dino3_source=str(source.resolve()))

def child(a):
    import cv2
    import numpy as np
    import torch
    mid=a.child
    pairs=json.loads((a.output/'pairs_manifest.json').read_text())
    opts=evaluator_options(a)
    inv,models=ev.config(opts)
    verified={x['id']:x for x in json.loads((a.output/'checkpoint_preflight.json').read_text())['models']}[mid]
    if models[mid]['sha256']!=verified['sha256'] or models[mid]['bytes']!=verified['bytes'] or str(Path(models[mid]['path']).resolve())!=verified['resolved_path']: raise ValueError('Checkpoint changed after preflight')
    def consume(match,meta,auxiliary,method,resolution):
        directory=a.output/mid/'gpu'
        directory.mkdir(parents=True,exist_ok=True)
        rows=[]
        with (directory/'pairs.jsonl').open('w') as log:
            for row in pairs:
                images=[]
                for name,size in (('image_a','native_size_a'),('image_b','native_size_b')):
                    img=cv2.imread(row[name],cv2.IMREAD_COLOR)
                    if img is None: raise FileNotFoundError(row[name])
                    if list(img.shape[1::-1])!=row[size]: raise ValueError('Image dimensions changed')
                    images.append(cv2.cvtColor(cv2.resize(img,(ev.W,ev.H),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB))
                if ev.sha(row['homography_path'])!=row['homography_sha256']: raise ValueError('Homography changed')
                with torch.inference_mode():
                    p0,p1=match(images[0],images[1],row['index'])
                def arr(t):
                    return np.asarray(t.detach().cpu().numpy() if torch.is_tensor(t) else t,dtype=np.float64).reshape(-1,2)
                p0,p1=arr(p0),arr(p1)
                if p0.shape!=p1.shape or len(p0)>ev.BUDGET: raise ValueError('Invalid matcher output')
                raw=len(p0)
                valid=inside(p0,ev.W,ev.H)&inside(p1,ev.W,ev.H)
                p0,p1=native(p0[valid],row['native_size_a'],mid),native(p1[valid],row['native_size_b'],mid)
                counts,visible=scores(p0,p1,row)
                record=dict(index=row['index'],sequence=row['sequence'],target=row['target'],category=row['category'],
                    raw_matches=raw,valid_matches=len(p0),gt_visible_matches=visible,**counts)
                rows.append(record); log.write(json.dumps(record,allow_nan=False)+'\n')
                if len(rows)%50==0 or len(rows)==len(pairs):
                    log.flush(); print(mid,len(rows),'/',len(pairs),flush=True)
        ev.save(directory/'correct_metrics.json',dict(status='passed',model=mid,label=MODELS[mid],
            checkpoint=meta,auxiliary=auxiliary,method=method,resolution=resolution,
            manifest_sha256=ev.sha(a.output/'pairs_manifest.json'),metrics=aggregate(rows)))
    ev.run_child(opts,inv,models,mid,'gpu',qualitative=consume)

def parent(a):
    sanity()
    if not a.published_hybrid and not a.coordinate_receipt.is_file(): raise FileNotFoundError(a.coordinate_receipt)
    selected=list(ev.PUBLISHED_HYBRIDS) if a.published_hybrid else list(MODELS)
    verified=preflight(a)
    a.output.mkdir(parents=True,exist_ok=a.resume)
    pairs=manifest(a.hpatches)
    protocol=dict(git=ev.shell('git','-C',str(ev.ROOT),'rev-parse','HEAD'),
        checkpoint_inventory_sha256=ev.sha(PINNED),coordinate_receipt_sha256=verified['coordinate_receipt_sha256'],
        g2l=str(a.g2l.resolve()),hpatches_root=str(a.hpatches.resolve()),
        models={mid:MODELS[mid] for mid in selected},pair_count=len(pairs),sequences=EXPECTED,input_hw=[ev.H,ev.W],
        published_hybrid=a.published_hybrid,
        budget=ev.BUDGET,seed=ev.SEED,thresholds_px=list(THRESHOLDS),
        metric='forward transfer error in native target pixel centers; <= threshold; all valid predictions are denominator, out-of-frame GT counts incorrect',
        coordinate_conversion='XFeat and all sparse interaction methods pixel-index vs normalized dense edge-pixel coordinates (including RoMa V2), restored to native OpenCV centers',
        macro='mean of pair precisions, zero for empty pairs',micro='sum correct / sum valid matches',
        note=f'{len(selected)} models, 116 sequences, 580 reference-to-target pairs; no pose solver; no latency claims. Different from the earlier single-pair visualization by explicit dense pixel-center convention.')
    for filename,value in [('checkpoint_preflight.json',verified),('pairs_manifest.json',pairs),('protocol.json',protocol)]:
        path=a.output/filename
        if path.exists():
            if json.loads(path.read_text())!=value: raise ValueError('Resume protocol mismatch: '+filename)
        else: ev.save(path,value)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',TORCH_HOME=str(ev.CACHE/'torch'),HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',PYTHONHASHSEED=str(ev.SEED))
    results=[]
    for mid in selected:
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--child',mid,
            '--hpatches',str(a.hpatches),'--coordinate-receipt',str(a.coordinate_receipt),
            '--g2l',str(a.g2l),'--output',str(a.output)]
        if a.published_hybrid:cmd+=['--published-hybrid']
        metrics_path=a.output/mid/'gpu/correct_metrics.json'
        if a.resume and metrics_path.is_file():
            print('RESUME COMPLETED',mid,flush=True)
        else:
            print('START',mid,flush=True)
            with (a.output/f'{mid}.log').open('w') as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        r=json.loads(metrics_path.read_text())
        expected=next(x for x in verified['models'] if x['id']==mid)
        if r['status']!='passed' or r['model']!=mid or r['checkpoint']['sha256']!=expected['sha256'] or r['manifest_sha256']!=ev.sha(a.output/'pairs_manifest.json') or r['metrics']['all']['pairs']!=580:
            raise ValueError('Invalid result identity')
        results.append(r)
        ev.save(a.output/'results.json',results)
        flat=[dict(model=x['model'],label=x['label'],subset=k,**v) for x in results for k,v in x['metrics'].items()]
        with (a.output/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
        print('PASS',mid,r['metrics']['all']['correct_at_3_macro_pct'],flush=True)
    if len(results)!=len(selected): raise RuntimeError('Missing models')
    print(f'FINISHED {len(results)}/{len(selected)}',a.output/'comparison.csv',flush=True)

if __name__=='__main__':
    args=parse()
    if args.child: child(args)
    else: parent(args)
