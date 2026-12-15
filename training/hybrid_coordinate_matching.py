"""Coordinate-read Hybrid: reuse the four original contexts without Tiny dense correlation.

A->B feature and coordinate reads share one SDPA invocation and score distribution.
B->A retains its original feature read. All original state_dict keys are unchanged.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from hybrid_context_variants import ARMS,tokens,fmap,resize

VERSION='coordinate-read-v1'
JOINT='hybrid_native_joint'
CELLS=(*ARMS,JOINT)
INVENTORY_SHA='17f05e0009b72e6cb39179866453ec3bf3f7609d0d01636259046b851e190ae5'
POLICY={'warmup_updates':1000,'lr_decay_update':5000,'lr_decay':0.1,
        'lr_context':1e-4,'lr_tiny':3e-5,'raw_loss_weight':1.0,
        'full_loss_weight':1.0,'init_updates':100000,
        'backbone_policy':'frozen except native_joint after warmup; BN eval',
        'data_origin':90523,'optimizer':'fresh AdamW','version':VERSION}

def base_arm(cell):
    return 'hybrid_native' if cell==JOINT else cell

def parse_cells(value):
    cells=sorted(value.split(',') if isinstance(value,str) else (value or CELLS))
    if not cells or len(set(cells))!=len(cells) or not set(cells)<=set(CELLS):
        raise ValueError('Invalid coordinate cell selection')
    return cells

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load_inventory(path,cells):
    if digest(path)!=INVENTORY_SHA:raise ValueError('Original inventory required')
    rows={v['id']:v for v in json.loads(Path(path).read_text())['models']}
    selected={cell:rows[base_arm(cell)] for cell in cells}
    for cell,row in selected.items():
        p=Path(row['path'])
        if row['updates']!=100000 or not p.is_file() or p.stat().st_size!=row['bytes'] or digest(p)!=row['sha256']:
            raise ValueError('Invalid 100k initialization checkpoint: '+cell)
    return selected

def initialize(model,row):
    state=torch.load(row['path'],map_location='cpu',weights_only=True)
    if (state['updates']!=100000 or state['next_batch']!=190523
            or state['recipe'].get('context_cell')!=row['id']):
        raise ValueError('Wrong source checkpoint identity')
    model.load_state_dict(state['model'],strict=True)

def grid(b,h,w,like):
    y,x=torch.meshgrid((torch.arange(h,device=like.device,dtype=like.dtype)+.5)*2/h-1,
                       (torch.arange(w,device=like.device,dtype=like.dtype)+.5)*2/w-1,indexing='ij')
    return torch.stack((x,y),0)[None].expand(b,-1,-1,-1)

def joint_read(q,k,v,xy):
    """One score computation: feature V and target coordinates in the same read.

    Pad Q/K and V to a shared multiple of 8. Explicit scale preserves original
    per-head dot-product temperature. No explicit full attention weights.
    """
    d=q.shape[-1]
    padded=((d+2+7)//8)*8
    coords=xy[:,None].expand(-1,q.shape[1],-1,-1).to(v)
    values=F.pad(torch.cat((v,coords),-1),(0,padded-d-2)).contiguous()
    out=F.scaled_dot_product_attention(F.pad(q,(0,padded-d)).contiguous(),
        F.pad(k,(0,padded-d)).contiguous(),values,dropout_p=0.,scale=1/math.sqrt(d))
    return out[...,:d],out[...,d:d+2].mean(1)

def mha_read(att,q,k,xy):
    b,n,c=q.shape
    heads=att.num_heads; d=c//heads
    qw,kw,vw=att.in_proj_weight.chunk(3)
    qb,kb,vb=att.in_proj_bias.chunk(3) if att.in_proj_bias is not None else (None,None,None)
    def split(x):return x.reshape(b,-1,heads,d).transpose(1,2).contiguous()
    z,w=joint_read(split(F.linear(q,qw,qb)),split(F.linear(k,kw,kb)),
                   split(F.linear(k,vw,vb)),xy)
    return att.out_proj(z.transpose(1,2).reshape(b,n,c)),w

def native(ctx,a,b):
    n,c,h,w=a.shape
    x,y=(ctx.norm(tokens(F.avg_pool2d(t,2))) for t in (a,b))
    read,xy=mha_read(ctx.attention,x,y,tokens(grid(n,h//2,w//2,a)))
    rev=ctx.attention(y,x,x,need_weights=False)[0]
    def inject(z,r):return z+resize(ctx.residual(fmap(r,h//2,w//2)),(h,w))
    return inject(a,read),inject(b,rev),resize(fmap(xy,h//2,w//2),(h,w))

def casp(ctx,a,b):
    n,c,h,w=a.shape
    pa,pb=ctx.norm(ctx.patches(a)),ctx.norm(ctx.patches(b))
    coords=ctx.patches(grid(n,h,w,a))
    with torch.no_grad():
        ca,cb=(F.normalize(p.mean(2),dim=-1) for p in (pa,pb))
        sim=ca@cb.transpose(-2,-1)
        k=min(ctx.k,sim.shape[-1])
        ab=sim.topk(k,dim=-1).indices
        ba=sim.transpose(-2,-1).topk(k,dim=-1).indices
    r=pa.shape[1]; idx=torch.arange(n,device=a.device)[:,None,None]
    reads=[]; warps=[]
    for start in range(0,r,ctx.chunk):
        ids=ab[:,start:start+ctx.chunk]; width=ids.shape[1]
        kv=pb[idx,ids].reshape(n*width,-1,c)
        xy=coords[idx,ids].reshape(n*width,-1,2)
        q=pa[:,start:start+width].reshape(n*width,4,c)
        z,p=mha_read(ctx.attention,q,kv,xy)
        reads.append(z.reshape(n,width,4,c)); warps.append(p.reshape(n,width,4,2))
    def unpatch(x):return x.reshape(n,h//2,w//2,2,2,x.shape[-1]).permute(0,5,1,3,2,4).reshape(n,x.shape[-1],h,w)
    return (a+ctx.residual(unpatch(torch.cat(reads,1))),
            b+ctx.residual(unpatch(ctx.read(pb,pa,ba))),
            unpatch(torch.cat(warps,1)))

def edm(ctx,a,b):
    n,c,h,w=a.shape
    ma,mb=(ctx.mid(F.avg_pool2d(t,2)) for t in (a,b))
    da,db=(ctx.deep(F.avg_pool2d(t,2)) for t in (ma,mb))
    ta,tb=(ctx.deep_norm(tokens(t)) for t in (da,db))
    sa=ta+ctx.self_attn(ta,ta,ta,need_weights=False)[0]
    sb=tb+ctx.self_attn(tb,tb,tb,need_weights=False)[0]
    read,xy=mha_read(ctx.cross_attn,sa,sb,tokens(grid(n,*db.shape[-2:],a)))
    ca=sa+read
    cb=sb+ctx.cross_attn(sb,sa,sa,need_weights=False)[0]
    def inject(original,mid,deep,context):
        up=resize(fmap(context,*deep.shape[-2:]),mid.shape[-2:])
        mid=mid+torch.sigmoid(ctx.gate16(torch.cat((mid,up),1)))*up
        up=resize(mid,original.shape[-2:])
        return original+ctx.residual(torch.sigmoid(ctx.gate8(torch.cat((original,up),1)))*up)
    return inject(a,ma,da,ca),inject(b,mb,db,cb),resize(fmap(xy,*da.shape[-2:]),(h,w))

def eloftr(ctx,a,b):
    n,c,h,w=a.shape
    sa,sb=ctx.self_layer(a,a),ctx.self_layer(b,b)
    layer=ctx.cross_layer
    if layer.rotary:raise ValueError('Expected original nonrotary cross layer')
    qm=layer.aggregate(sa); src=F.max_pool2d(sb,2)
    q=layer.heads(layer.q(layer.norm(tokens(qm))))
    s=layer.norm(tokens(src))
    k=layer.heads(layer.k(s)); v=layer.heads(layer.v(s))
    z,xy=joint_read(q,k,v,tokens(grid(n,*src.shape[-2:],a)))
    z=layer.out(z.transpose(1,2).reshape(n,-1,c)); z=z+layer.ff(z)
    ca=sa+resize(fmap(z,*qm.shape[-2:]),(h,w))
    cb=layer(sb,sa)
    return a+ctx.residual(ca-a),b+ctx.residual(cb-b),resize(fmap(xy,*qm.shape[-2:]),(h,w))

def forward(model,a,b,cell,*,refine=True,context_override=None):
    """Return raw stride-8 warp and original Tiny coarse/fine stages."""
    tiny=model.tiny
    a,_,_=tiny.preprocess_tensor(a); b,_,_=tiny.preprocess_tensor(b)
    if a.shape!=b.shape:raise ValueError('Equal native pair shape required')
    ih,iw=b.shape[-2:]
    fine,coarse=tiny.forward_single(torch.cat((a,b),0))
    f0,f1=fine.chunk(2); c0,c1=coarse.chunk(2)
    context_read={'hybrid_native':native,'casp_context':casp,'edm_context':edm,'eloftr_context':eloftr}[base_arm(cell)]
    if context_override is not None:
        if model.training or c0.device.type!='cpu' or base_arm(cell)!='casp_context':
            raise ValueError('Context override is restricted to CPU CasP inference')
        context_read=context_override
    c0,c1,warp=context_read(model.context,c0,c1)
    raw={'flow':warp,'certainty':torch.zeros_like(warp[:,:1])}
    if not refine:return raw,{}
    scale=a.new_tensor((2/iw,2/ih,1))[None,:,None,None]
    m=torch.cat((warp,raw['certainty']),1)
    warped=F.grid_sample(c1,warp.permute(0,2,3,1),mode='bilinear',align_corners=False)
    m=m+tiny.coarse_matcher(torch.cat((c0,warped,warp),1))*scale
    up=resize(m,f0.shape[-2:]).detach()
    warped=F.grid_sample(f1,up[:,:2].permute(0,2,3,1),mode='bilinear',align_corners=False)
    final=up+tiny.fine_matcher(torch.cat((f0,warped,up[:,:2]),1))*scale
    return raw,{8:{'flow':m[:,:2],'certainty':m[:,2:]},4:{'flow':final[:,:2],'certainty':final[:,2:]}}

FULL_POLICY={'init_updates':0,'target_updates':100000,'lr_context':1e-4,
             'lr_tiny':1e-5,'weight_decay':1e-4,'warmup_updates':0,
             'backbone_policy':'all trainable from first update; backbone BN eval as original',
             'data_origin':90523,'optimizer':'fresh AdamW','version':'coordinate-full-v1',
             'initialization':'original pretrained XFeat; fresh context and coarse/fine CNN',
             'lr_schedule':'constant as original Hybrid runtime'}

def configure_step(runtime):
    if runtime.recipe.get('coordinate_policy')==FULL_POLICY:
        runtime.model.requires_grad_(True)
        runtime.model.tiny.xfeat[0].eval()
        runtime.model.tiny.coarse_matcher.train(True)
        runtime.model.tiny.fine_matcher.train(True)
        runtime.optimizer.param_groups[0]['lr']=FULL_POLICY['lr_tiny']
        runtime.optimizer.param_groups[1]['lr']=FULL_POLICY['lr_context']
        return False
    cell=runtime.recipe['context_cell']
    u=runtime.updates
    warm=u<POLICY['warmup_updates']
    tiny=runtime.model.tiny
    tiny.requires_grad_(not warm)
    tiny.xfeat[0].requires_grad_(cell==JOINT and not warm)
    tiny.xfeat[0].eval()
    tiny.coarse_matcher.train(not warm)
    tiny.fine_matcher.train(not warm)
    factor=POLICY['lr_decay'] if u>=POLICY['lr_decay_update'] else 1.
    runtime.optimizer.param_groups[0]['lr']=POLICY['lr_tiny']*factor
    runtime.optimizer.param_groups[1]['lr']=POLICY['lr_context']*factor
    return warm
