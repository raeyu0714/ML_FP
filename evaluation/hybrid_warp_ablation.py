"""Zero-training Hybrid warp replacements. Retain every checkpoint tensor.

All arms preserve the original feature/context path and coarse/fine CNNs.
Only the initial A->B normalized warp changes. No dense Tiny correlation or
its exact softmax is called for these three arms.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F


def identity_grid(h, w, *, device, dtype):
    y, x = torch.meshgrid(
        (torch.arange(h, device=device, dtype=dtype)+.5)*2/h-1,
        (torch.arange(w, device=device, dtype=dtype)+.5)*2/w-1,
        indexing='ij')
    return torch.stack((x,y),0)[None]


def attention_warp(context, first, second):
    """Use trained Q/K on original pooled descriptors, not random parameters.

    Original bidirectional feature context is retained independently.
    This adds one A->B coordinate read using the same Q/K projections;
    SDPA can avoid explicit materialization of the attention score matrix.
    Per-head coordinate expectations are averaged, then upsampled.
    """
    n,c,h,w=first.shape
    a,b=(context.norm(F.avg_pool2d(x,2).flatten(2).transpose(1,2))
         for x in (first,second))
    att=context.attention
    if att.in_proj_weight is None or att.embed_dim!=c:
        raise ValueError('Expected original packed Hybrid QKV')
    heads=att.num_heads; d=c//heads
    qw,kw,_=att.in_proj_weight.chunk(3)
    qb,kb,_=(att.in_proj_bias.chunk(3) if att.in_proj_bias is not None else (None,None,None))
    def split(x):
        return x.reshape(n,-1,heads,d).transpose(1,2).contiguous()
    q=split(F.linear(a,qw,qb)); k=split(F.linear(b,kw,kb))
    xy=identity_grid(h//2,w//2,device=q.device,dtype=q.dtype).flatten(2).transpose(1,2)
    # Same value/head width as original attention, for fused backend eligibility.
    v=F.pad(xy,(0,d-2))[:,None].expand(n,heads,-1,-1).contiguous()
    coords=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)[...,:2].mean(1)
    low=coords.transpose(1,2).reshape(n,2,h//2,w//2)
    return F.interpolate(low,size=(h,w),mode='bilinear',align_corners=False)


def mnn_warp(p0,p1,h,w,image_hw,*,device,dtype,stats=None):
    """Original XFeat MNN seeds; nearest-seed displacement interpolation.

    Rasterize matches onto the source coarse grid, average displacements
    when seeds collide, then propagate nearest displacement (OpenCV label
    distance transform). Empty MNN results fall back to identity, counted.
    No O(N_grid*N_matches) interpolation matrix is allocated.
    """
    import cv2
    import numpy as np
    ih,iw=image_hw
    p0=np.asarray(p0,dtype=np.float32).reshape(-1,2)
    p1=np.asarray(p1,dtype=np.float32).reshape(-1,2)
    if p0.shape!=p1.shape:raise ValueError('MNN point shape mismatch')
    good=np.isfinite(p0).all(1)&np.isfinite(p1).all(1)
    for p in (p0,p1):
        good&=(p[:,0]>=0)&(p[:,0]<iw)&(p[:,1]>=0)&(p[:,1]<ih)
    p0,p1=p0[good],p1[good]
    base=identity_grid(h,w,device=device,dtype=dtype)
    if stats is not None:
        stats['mnn_pairs']=stats.get('mnn_pairs',0)+1
        stats['mnn_valid_seeds']=stats.get('mnn_valid_seeds',0)+len(p0)
    if not len(p0):
        if stats is not None:stats['mnn_identity_fallbacks']=stats.get('mnn_identity_fallbacks',0)+1
        return base
    x=np.clip((p0[:,0]*w/iw).astype(np.int64),0,w-1)
    y=np.clip((p0[:,1]*h/ih).astype(np.int64),0,h-1)
    disp=(p1-p0)*np.array([2/iw,2/ih],dtype=np.float32)
    counts=np.zeros((h,w),dtype=np.int32)
    sums=np.zeros((h,w,2),dtype=np.float32)
    np.add.at(counts,(y,x),1); np.add.at(sums,(y,x),disp)
    seeds=counts>0
    mask=np.where(seeds,0,255).astype(np.uint8)
    _,labels=cv2.distanceTransformWithLabels(mask,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    if labels.min()<1:raise RuntimeError('Invalid nearest seed labels')
    table=np.zeros((int(labels.max())+1,2),dtype=np.float32)
    table[labels[seeds]]=sums[seeds]/counts[seeds,None]
    dense=table[labels]
    return base+torch.from_numpy(dense).permute(2,0,1)[None].to(device=device,dtype=dtype)


def warp_forward(model, batch, variant, *, mnn_points=None, stats=None):
    """Mirror pinned Tiny forward except corr_volume/pos_embed -> initial warp.

    Retain context, original CNN inputs, delta scaling, detach, confidence,
    coarse/fine resolution. Inference only; no checkpoint changes.
    """
    if model.training:raise ValueError('Warp ablation is inference only')
    tiny=model.tiny
    im0,_,_=tiny.preprocess_tensor(batch['im_A'])
    im1,_,_=tiny.preprocess_tensor(batch['im_B'])
    if im0.shape!=im1.shape or im0.shape[0]!=1:
        raise ValueError('Expected one equal-size pair')
    _,_,ih,iw=im1.shape
    fine,coarse=tiny.forward_single(torch.cat((im0,im1),dim=0))
    f0,f1=fine.chunk(2); raw0,raw1=coarse.chunk(2)
    c0,c1=model.context(raw0,raw1)
    h,w=c0.shape[-2:]
    if variant=='identity':
        warp=identity_grid(h,w,device=c0.device,dtype=c0.dtype)
    elif variant=='attention':
        warp=attention_warp(model.context,raw0,raw1)
    elif variant=='mnn':
        if mnn_points is None:raise ValueError('Missing MNN points')
        warp=mnn_warp(*mnn_points,h,w,(ih,iw),device=c0.device,dtype=c0.dtype,stats=stats)
    else:raise ValueError('Unknown warp replacement '+variant)
    if warp.shape!=(1,2,h,w):raise ValueError('Invalid initial warp shape')
    scale=im0.new_tensor((2/iw,2/ih,1))[None,:,None,None]
    coarse_matches=torch.cat((warp,torch.zeros_like(warp[:,:1])),dim=1)
    warped=F.grid_sample(c1,warp.permute(0,2,3,1),mode='bilinear',align_corners=False)
    coarse_matches=coarse_matches+tiny.coarse_matcher(torch.cat((c0,warped,warp),dim=1))*scale
    up=F.interpolate(coarse_matches,size=f0.shape[-2:],mode='bilinear',align_corners=False).detach()
    warped=F.grid_sample(f1,up[:,:2].permute(0,2,3,1),mode='bilinear',align_corners=False)
    fine_matches=up+tiny.fine_matcher(torch.cat((f0,warped,up[:,:2]),dim=1))*scale
    return {8:{'flow':coarse_matches[:,:2],'certainty':coarse_matches[:,2:]},
            4:{'flow':fine_matches[:,:2],'certainty':fine_matches[:,2:]}}
