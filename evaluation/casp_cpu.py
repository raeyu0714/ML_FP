"""CPU-only V2 CasP: project unique tokens before routing gathers.

Preserves the original top-8 routing, 4 heads, temperature, all feature and
coordinate values, and both residual updates. No weight or training changes.
"""
import torch
from torch.nn import functional as F

def projected_casp(ctx,a,b):
    if a.device.type!='cpu' or a.dtype!=torch.float32 or b.dtype!=torch.float32 or a.shape!=b.shape or ctx.training:
        raise ValueError('Expected equal FP32 CPU eval CasP maps')
    n,c,h,w=a.shape
    if c!=64 or h%2 or w%2 or ctx.k!=8 or ctx.attention.num_heads!=4:
        raise ValueError('Expected original 64D four-head Top-8 CasP')
    chunk=128 if torch.get_num_threads()==1 else 512
    pa,pb=ctx.norm(ctx.patches(a)),ctx.norm(ctx.patches(b))
    ca,cb=(F.normalize(p.mean(2),dim=-1) for p in (pa,pb))
    sim=ca@cb.transpose(-2,-1)
    k=min(ctx.k,sim.shape[-1])
    ab=sim.topk(k,dim=-1).indices
    ba=sim.transpose(-2,-1).contiguous().topk(k,dim=-1).indices
    del sim
    att=ctx.attention; heads=att.num_heads; d=c//heads
    qa,ka,va=F.linear(pa,att.in_proj_weight,att.in_proj_bias).chunk(3,-1)
    qb,kb,vb=F.linear(pb,att.in_proj_weight,att.in_proj_bias).chunk(3,-1)
    ka,va,kb,vb=(t.contiguous() for t in (ka,va,kb,vb))
    yy,xx=torch.meshgrid((torch.arange(h,device=a.device,dtype=a.dtype)+.5)*2/h-1,
        (torch.arange(w,device=a.device,dtype=a.dtype)+.5)*2/w-1,indexing='ij')
    xy=ctx.patches(torch.stack((xx,yy),0)[None].expand(n,-1,-1,-1))
    idx=torch.arange(n,device=a.device)[:,None,None]
    def read(q,keys,values,routes,coordinate):
        result=[];warps=[]
        for start in range(0,pa.shape[1],chunk):
            ids=routes[:,start:start+chunk];width=ids.shape[1];bs=n*width
            def split(x):return x.reshape(bs,-1,heads,d).transpose(1,2).contiguous()
            qh=split(q[:,start:start+width]);kh=split(keys[idx,ids]);vh=split(values[idx,ids])
            p=(qh@kh.transpose(-2,-1)*d**-.5).softmax(-1)
            if coordinate:
                coords=xy[idx,ids].reshape(bs,1,-1,2).expand(-1,heads,-1,-1)
                z=p@torch.cat((vh,coords),-1)
                warps.append(z[...,d:d+2].mean(1).reshape(n,width,4,2));z=z[...,:d]
            else:z=p@vh
            result.append(att.out_proj(z.transpose(1,2).reshape(bs,4,c)).reshape(n,width,4,c))
        return torch.cat(result,1),torch.cat(warps,1) if coordinate else None
    ab_read,warp=read(qa,kb,vb,ab,True);ba_read,_=read(qb,ka,va,ba,False)
    def unpatch(x):return x.reshape(n,h//2,w//2,2,2,x.shape[-1]).permute(0,5,1,3,2,4).reshape(n,x.shape[-1],h,w)
    return a+ctx.residual(unpatch(ab_read)),b+ctx.residual(unpatch(ba_read)),unpatch(warp)
