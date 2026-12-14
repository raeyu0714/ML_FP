#!/usr/bin/env python3
"""Small, reproducible HPatches qualitative experiment (no training, no downloads).

Uses the same verified checkpoints, matchers, fixed resolution and 4096 cap
as run_all.py; native-pixel HPatches GT defines correctness, not RANSAC.
Selects one viewpoint pair using only GT geometry, before any model runs.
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

BASE = Path('/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results')
DEFAULT_HP = Path('/mnt/shared/shared-storage/VLLab_Rae/G2L/datasets/hpatches-sequences-release')
DEFAULT_RECEIPT = BASE/'hybrid-coordinate-full-2cd6250fc351/output/receipt.json'
MODELS = {
    'xfeat_mnn': 'XFeat',
    'roma_outdoor': 'RoMa Outdoor',
    'eloftr_context': 'V1 Full Correlation (ELoFTR)',
    'coordinate_eloftr': 'V2 Coordinate-read (ELoFTR)',
}

def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hpatches', type=Path, default=DEFAULT_HP)
    p.add_argument('--coordinate-receipt', type=Path, default=DEFAULT_RECEIPT)
    p.add_argument('--g2l', type=Path, default=ev.DEFAULT_G2L)
    p.add_argument('--output', type=Path, default=BASE/'qualitative-hpatches-four-models-median-v2')
    p.add_argument('--sequence', help='Optional fixed HPatches sequence, e.g. v_...')
    p.add_argument('--target', type=int, choices=range(2,7), default=6)
    p.add_argument('--selection', choices=('median','extreme'), default='median', help='GT geometry only; median is representative, extreme reproduces first experiment')
    p.add_argument('--draw', type=int, default=80)
    p.add_argument('--threshold', type=float, default=3.0, help='GT forward transfer error in native B-image pixels')
    p.add_argument('--child', choices=MODELS, help=argparse.SUPPRESS)
    a = p.parse_args()
    if not 1 <= a.draw <= ev.BUDGET or not 0 < a.threshold <= 100:
        p.error('Invalid draw count or threshold')
    return a

def project(points, matrix):
    import numpy as np
    points = np.asarray(points, dtype=np.float64).reshape(-1,2)
    v = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    good = np.isfinite(v).all(1) & (np.abs(v[:,2]) > 1e-12)
    xy = np.full((len(v),2), np.nan)
    xy[good] = v[good,:2]/v[good,2,None]
    return xy

def inside(xy, w, h):
    import numpy as np
    return np.isfinite(xy).all(1) & (xy[:,0]>=0) & (xy[:,0]<w) & (xy[:,1]>=0) & (xy[:,1]<h)

def pair_info(d, target):
    import numpy as np
    from PIL import Image
    a, b, hp = d/'1.ppm', d/f'{target}.ppm', d/f'H_1_{target}'
    with Image.open(a) as im: wa, ha = im.size
    with Image.open(b) as im: wb, hb = im.size
    matrix = np.loadtxt(hp, dtype=np.float64)
    if matrix.shape != (3,3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix)!=3:
        raise ValueError(f'Invalid homography: {hp}')
    x,y = np.meshgrid(np.linspace(.05,.95,20),np.linspace(.05,.95,20))
    uv = np.column_stack((x.ravel(),y.ravel()))
    xy = project(uv*np.array([wa-1,ha-1]),matrix)
    visible = inside(xy,wb,hb)
    movement = np.linalg.norm(xy[visible]/np.array([max(wb-1,1),max(hb-1,1)])-uv[visible],axis=1)
    return dict(sequence=d.name,target=target,image_a=str(a.resolve()),image_b=str(b.resolve()),
        homography_path=str(hp.resolve()),homography_sha256=ev.sha(hp),homography=matrix.tolist(),
        native_size_a=[wa,ha],native_size_b=[wb,hb],overlap_proxy=float(visible.mean()),
        displacement_proxy=float(np.median(movement)) if movement.size else 0.)

def choose_pair(a):
    root = a.hpatches.resolve(strict=True)
    if a.sequence:
        d=(root/a.sequence).resolve(strict=True)
        if not d.is_relative_to(root): raise ValueError('Sequence outside HPatches root')
        return pair_info(d,a.target)
    rows=[]
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not d.name.startswith('v_'): continue
        if not all((d/name).is_file() for name in ('1.ppm',f'{a.target}.ppm',f'H_1_{a.target}')): continue
        row=pair_info(d,a.target)
        if row['overlap_proxy']>=.5: rows.append(row)
    if not rows: raise RuntimeError('No valid viewpoint pair with >=50% grid overlap; specify --sequence')
    rows.sort(key=lambda row:(row['displacement_proxy'],row['sequence']))
    selected=dict(rows[-1] if a.selection=='extreme' else rows[(len(rows)-1)//2])
    selected.update(selection=a.selection,eligible_pairs=len(rows),selection_rank=rows.index(next(row for row in rows if row['sequence']==selected['sequence']))+1)
    return selected

def native_points(p, size):
    # OpenCV resize uses pixel-center coordinates.
    import numpy as np
    return (p+.5)*np.array(size,dtype=np.float64)/np.array([ev.W,ev.H])-.5

def classify(p0,p1,info,threshold):
    import numpy as np
    gt=project(p0,np.asarray(info['homography']))
    error=np.linalg.norm(p1-gt,axis=1)
    visible=inside(gt,*info['native_size_b'])
    return error,visible & np.isfinite(error) & (error<=threshold)

def gt_sanity(info, output):
    import cv2
    import numpy as np
    matrix=np.asarray(info['homography'],dtype=np.float64)
    im0=cv2.imread(info['image_a'],cv2.IMREAD_COLOR)
    im1=cv2.imread(info['image_b'],cv2.IMREAD_COLOR)
    if im0 is None or im1 is None: raise RuntimeError('Could not decode GT pair')
    if list(im0.shape[1::-1])!=info['native_size_a'] or list(im1.shape[1::-1])!=info['native_size_b']: raise ValueError('Native image size mismatch')
    w,h=info['native_size_b']
    x,y=np.meshgrid(np.linspace(0,im0.shape[1]-1,20),np.linspace(0,im0.shape[0]-1,20))
    p0=np.column_stack((x.ravel(),y.ravel())); p1=project(p0,matrix)
    good=inside(p1,w,h); p0,p1=p0[good],p1[good]
    if not len(p0): raise ValueError('No visible GT grid points')
    e,c=classify(p0,p1,info,3.)
    restored=project(p1,np.linalg.inv(matrix))
    roundtrip=float(np.max(np.linalg.norm(restored-p0,axis=1)))
    if not c.all() or roundtrip>1e-5: raise ValueError('Synthetic GT geometry check failed')
    warped=cv2.warpPerspective(im0,matrix,(w,h))
    mask=cv2.warpPerspective(np.full(im0.shape[:2],255,np.uint8),matrix,(w,h),flags=cv2.INTER_NEAREST)>0
    overlay=im1.copy(); overlay[mask]=cv2.addWeighted(warped,.5,im1,.5,0)[mask]
    panel=np.hstack([im1,warped,overlay])
    if not cv2.imwrite(str(output/'gt_alignment.png'),panel): raise RuntimeError('GT image write failed')
    ev.save(output/'gt_sanity.json',dict(synthetic_visible_points=int(len(p0)),synthetic_correct=int(c.sum()),roundtrip_max_px=roundtrip,warped_overlap_fraction=float(mask.mean()),panel_order=['target','source warped by H_1_target','50/50 overlay'],note='Algebraic check only; visually inspect GT image alignment.'))

def child(a):
    import cv2
    import numpy as np
    import torch
    info=json.loads((a.output/'pair.json').read_text())
    if ev.sha(info['homography_path'])!=info['homography_sha256']: raise ValueError('GT changed')
    # Reuse config and all SHA checks. No implicit downloads.
    opts=SimpleNamespace(output=a.output,inventory=ev.HERE/'ray_model_inventory.json',g2l=a.g2l,
        dataset_root=None,metadata=None,cpu_threads=1,latency_pairs=1,warmup=1,
        coordinate_latency=False,coordinate_trained_receipt=a.coordinate_receipt,
        warp_ablation=False,repair_resume=False,prepare_deps=False,smoke=False)
    inv,models=ev.config(opts)
    def consume(match,meta,auxiliary,method,resolution):
        images=[]
        for key in ('image_a','image_b'):
            im=cv2.imread(info[key],cv2.IMREAD_COLOR)
            if im is None: raise FileNotFoundError(info[key])
            images.append(cv2.resize(im,(ev.W,ev.H),interpolation=cv2.INTER_LINEAR))
        with torch.inference_mode():
            p0,p1=match(*(cv2.cvtColor(im,cv2.COLOR_BGR2RGB) for im in images),0)
        def arr(t):
            return np.asarray(t.detach().cpu().numpy() if torch.is_tensor(t) else t,dtype=np.float64).reshape(-1,2)
        p0,p1=arr(p0),arr(p1)
        if p0.shape!=p1.shape or len(p0)>ev.BUDGET: raise ValueError('Invalid matcher output')
        valid=inside(p0,ev.W,ev.H)&inside(p1,ev.W,ev.H)
        raw_count=len(p0)
        p0,p1=p0[valid],p1[valid]
        n0,n1=native_points(p0,info['native_size_a']),native_points(p1,info['native_size_b'])
        error,correct=classify(n0,n1,info,a.threshold)
        n=len(p0); nc=int(correct.sum())
        finite=error[np.isfinite(error)]
        gt=project(n0,np.asarray(info['homography']))
        visible=inside(gt,*info['native_size_b'])
        diagnostics=dict(gt_visible_matches=int(visible.sum()),error_p50_px=float(np.median(finite)) if finite.size else None,
            error_p90_px=float(np.percentile(finite,90)) if finite.size else None,
            precision_at_px={str(t):float(100*(visible & np.isfinite(error) & (error<=t)).sum()/n) if n else 0. for t in (1,3,5,10,20)})
        # Deterministic uniform draw, independent of GT labels; metrics use ALL matches.
        chosen=np.random.default_rng(ev.SEED).choice(n,min(n,a.draw),replace=False)
        canvas=np.concatenate(images,axis=1)
        overlay=canvas.copy()
        for k in chosen:
            start=tuple(np.rint(p0[k]).astype(int)); end=tuple(np.rint(p1[k]+[ev.W,0]).astype(int))
            color=(40,210,40) if correct[k] else (35,35,240)
            cv2.line(overlay,start,end,color,2,cv2.LINE_AA)
            cv2.circle(overlay,start,3,color,-1,cv2.LINE_AA)
            cv2.circle(overlay,end,3,color,-1,cv2.LINE_AA)
        canvas=cv2.addWeighted(overlay,.75,canvas,.25,0)
        panel=np.full((ev.H+90,2*ev.W,3),255,dtype=np.uint8)
        panel[90:]=canvas
        label=MODELS[a.child]
        precision=100*nc/n if n else 0.
        cv2.putText(panel,label,(18,36),cv2.FONT_HERSHEY_SIMPLEX,1.0,(20,20,20),2,cv2.LINE_AA)
        caption=f'Precision @ {a.threshold:g}px: {precision:.1f}% | Correct: {nc}/{n} | Shown: {len(chosen)}'
        cv2.putText(panel,caption,(18,72),cv2.FONT_HERSHEY_SIMPLEX,.75,(30,30,30),2,cv2.LINE_AA)
        d=a.output/a.child/'gpu'
        d.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(d/'matching.png'),panel): raise RuntimeError('Image write failed')
        with (d/'matches.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['x0_native','y0_native','x1_native','y1_native','gt_error_px','correct','shown'])
            drawn=set(chosen.tolist())
            for k in range(n):
                writer.writerow([*n0[k],*n1[k],float(error[k]) if np.isfinite(error[k]) else '',int(correct[k]),int(k in drawn)])
        ev.save(d/'qualitative.json',dict(model=a.child,label=label,checkpoint=meta,method=method,
            auxiliary=auxiliary,resolution=resolution,threshold_native_px=a.threshold,
            raw_matches=raw_count,valid_matches=n,discarded_invalid=raw_count-n,correct_matches=nc,
            precision_percent=precision,drawn_matches=len(chosen),drawn_correct=int(correct[chosen].sum()),
            diagnostics=diagnostics,pair_sha256=ev.sha(a.output/'pair.json'),status='passed'))
    ev.run_child(opts,inv,models,a.child,'gpu',qualitative=consume)

def parent(a):
    import cv2
    import numpy as np
    if not a.coordinate_receipt.is_file():
        raise FileNotFoundError(f'Completed coordinate receipt not found: {a.coordinate_receipt}; pass --coordinate-receipt')
    a.output.mkdir(parents=True,exist_ok=False)
    info=choose_pair(a)
    ev.save(a.output/'pair.json',info)
    gt_sanity(info,a.output)
    ev.save(a.output/'qualitative_protocol.json',dict(git=ev.shell('git','-C',str(ev.ROOT),'rev-parse','HEAD'),
        models=MODELS,threshold_native_px=a.threshold,draw_cap=a.draw,match_cap=ev.BUDGET,
        input_hw=[ev.H,ev.W],seed=ev.SEED,selection=f'GT-only {a.selection} rank of median normalized displacement, >=50% overlap proxy; override via --sequence',
        metric='forward homography transfer error in native target pixels; valid predictions only; out-of-frame GT = incorrect',
        note='One qualitative pair, not an aggregate HPatches benchmark.'))
    print('SELECTED',info['sequence'],info['target'],flush=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',TORCH_HOME=str(ev.CACHE/'torch'),HF_HUB_OFFLINE='1',
             TRANSFORMERS_OFFLINE='1',PYTHONHASHSEED=str(ev.SEED))
    rows=[]; panels=[]
    for mid in MODELS:
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--child',mid,
             '--hpatches',str(a.hpatches),'--coordinate-receipt',str(a.coordinate_receipt),
             '--g2l',str(a.g2l),'--output',str(a.output),'--draw',str(a.draw),'--threshold',str(a.threshold)]
        with (a.output/f'{mid}.log').open('w') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        d=a.output/mid/'gpu'
        row=json.loads((d/'qualitative.json').read_text())
        if row['status']!='passed' or row['pair_sha256']!=ev.sha(a.output/'pair.json'): raise RuntimeError('Result identity mismatch')
        rows.append(row)
        panel=cv2.imread(str(d/'matching.png'))
        if panel is None: raise RuntimeError('Missing panel')
        panels.append(panel)
        print(mid,row['precision_percent'],row['correct_matches'],row['valid_matches'],flush=True)
    combined=np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])])
    if not cv2.imwrite(str(a.output/'matching_comparison.png'),combined): raise RuntimeError('Comparison write failed')
    fields=['model','label','valid_matches','correct_matches','precision_percent','drawn_matches','drawn_correct','discarded_invalid']
    with (a.output/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    ev.save(a.output/'results.json',rows)
    print('FINISHED',a.output/'matching_comparison.png',flush=True)

if __name__=='__main__':
    args=parse()
    if args.child: child(args)
    else: parent(args)
