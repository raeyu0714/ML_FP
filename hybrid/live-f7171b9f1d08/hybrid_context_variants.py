"""Paper-inspired context adapters for a controlled XFeat/TinyRoMa comparison.

These are native 64D adaptations, not official pretrained model reproductions.
Every arm leaves the native TinyRoMa matcher and its loss unchanged.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from hybrid_model import HybridContext

CONTEXT_VERSION='context-matrix-v1'
ARMS=('hybrid_native','casp_context','edm_context','eloftr_context')

def _check(a,b,divisor):
    if a.shape!=b.shape or a.ndim!=4 or a.shape[1]!=64 or any(n%divisor for n in a.shape[-2:]):
        raise ValueError('Expected equal 64D coarse maps with compatible spatial dimensions')

def tokens(x):
    return x.flatten(2).transpose(1,2)

def fmap(x,h,w):
    return x.transpose(1,2).reshape(x.shape[0],x.shape[2],h,w)

def resize(x,shape):
    return F.interpolate(x,size=shape,mode='bilinear',align_corners=False)

def zero_conv():
    layer=nn.Conv2d(64,64,1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer

class CasPContext(nn.Module):
    """Coarse top-k correspondence priors + region-selective cross-attention.

    A stride-16 region has four stride-8 tokens. Top-8 target regions
    provide 32 K/V tokens per query region. Final Tiny correlation remains dense.
    """
    def __init__(self,k=8,chunk=128):
        super().__init__()
        self.k=k; self.chunk=chunk
        self.norm=nn.LayerNorm(64)
        self.attention=nn.MultiheadAttention(64,4,dropout=0,batch_first=True)
        self.residual=zero_conv()

    def patches(self,x):
        b,c,h,w=x.shape
        return x.reshape(b,c,h//2,2,w//2,2).permute(0,2,4,3,5,1).reshape(b,-1,4,c)

    def read(self,q,kv,idx):
        b,r,_,c=q.shape
        result=[]
        batch=torch.arange(b,device=q.device)[:,None,None]
        for begin in range(0,r,self.chunk):
            ids=idx[:,begin:begin+self.chunk]
            width=ids.shape[1]
            selected=kv[batch,ids].reshape(b*width,-1,c)
            query=q[:,begin:begin+width].reshape(b*width,4,c)
            result.append(self.attention(query,selected,selected,need_weights=False)[0].reshape(b,width,4,c))
        return torch.cat(result,dim=1)

    def forward(self,a,b):
        _check(a,b,2)
        n,c,h,w=a.shape
        pa,pb=self.norm(self.patches(a)),self.norm(self.patches(b))
        # Hard routing only; no gradient through top-k indices.
        with torch.no_grad():
            ca=F.normalize(pa.mean(2),dim=-1)
            cb=F.normalize(pb.mean(2),dim=-1)
            sim=ca@cb.transpose(-2,-1)
            k=min(self.k,sim.shape[-1])
            ab=sim.topk(k,dim=-1).indices
            ba=sim.transpose(-2,-1).topk(k,dim=-1).indices
        def inject(original,read):
            read=read.reshape(n,h//2,w//2,2,2,c).permute(0,5,1,3,2,4).reshape(n,c,h,w)
            return original+self.residual(read)
        return inject(a,self.read(pa,pb,ab)),inject(b,self.read(pb,pa,ba))

class EDMContext(nn.Module):
    """CIM-inspired deep correlations with gated progressive 32->16->8 injection.

    Because native Tiny exposes only coarse/fine maps, the additional pyramid
    is derived from its stride-8 coarse map, not EDM's official deep backbone.
    """
    def __init__(self):
        super().__init__()
        self.deep_norm=nn.LayerNorm(64)
        self.self_attn=nn.MultiheadAttention(64,4,dropout=0,batch_first=True)
        self.cross_attn=nn.MultiheadAttention(64,4,dropout=0,batch_first=True)
        self.mid=nn.Conv2d(64,64,1)
        self.deep=nn.Conv2d(64,64,1)
        self.gate16=nn.Conv2d(128,64,1)
        self.gate8=nn.Conv2d(128,64,1)
        self.residual=zero_conv()

    def forward(self,a,b):
        _check(a,b,4)
        ma,mb=(self.mid(F.avg_pool2d(x,2)) for x in (a,b))
        da,db=(self.deep(F.avg_pool2d(x,2)) for x in (ma,mb))
        ta,tb=(self.deep_norm(tokens(x)) for x in (da,db))
        sa=ta+self.self_attn(ta,ta,ta,need_weights=False)[0]
        sb=tb+self.self_attn(tb,tb,tb,need_weights=False)[0]
        ca=sa+self.cross_attn(sa,sb,sb,need_weights=False)[0]
        cb=sb+self.cross_attn(sb,sa,sa,need_weights=False)[0]
        def inject(original,mid,deep,context):
            up=resize(fmap(context,*deep.shape[-2:]),mid.shape[-2:])
            mid=mid+torch.sigmoid(self.gate16(torch.cat((mid,up),1)))*up
            up=resize(mid,original.shape[-2:])
            return original+self.residual(torch.sigmoid(self.gate8(torch.cat((original,up),1)))*up)
        return inject(a,ma,da,ca),inject(b,mb,db,cb)

def rope2d(t,h,w):
    """2D rotary embedding on Q/K, half of each head per spatial axis."""
    d=t.shape[-1]
    if d%4: raise ValueError('RoPE head dimension must be divisible by four')
    y,x=torch.meshgrid(torch.arange(h,device=t.device,dtype=torch.float32),
                       torch.arange(w,device=t.device,dtype=torch.float32),indexing='ij')
    freq=10000.0**(-torch.arange(0,d//2,2,device=t.device,dtype=torch.float32)/(d//2))
    def rotate(v,pos):
        angle=pos.flatten()[:,None]*freq[None,:]
        co=angle.cos().to(v.dtype); si=angle.sin().to(v.dtype)
        u,z=v[...,0::2],v[...,1::2]
        return torch.stack((u*co-z*si,u*si+z*co),dim=-1).flatten(-2)
    return torch.cat((rotate(t[...,:d//2],y),rotate(t[...,d//2:],x)),dim=-1)

class AggregatedLayer(nn.Module):
    """Efficient LoFTR-inspired depthwise query aggregation + pooled K/V."""
    def __init__(self,rotary):
        super().__init__()
        self.rotary=rotary
        self.aggregate=nn.Conv2d(64,64,2,stride=2,groups=64,bias=False)
        self.norm=nn.LayerNorm(64)
        self.q=nn.Linear(64,64); self.k=nn.Linear(64,64); self.v=nn.Linear(64,64)
        self.out=nn.Linear(64,64)
        self.ff=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))

    def heads(self,t):
        return t.reshape(t.shape[0],t.shape[1],4,16).transpose(1,2)

    def forward(self,target,source):
        qmap=self.aggregate(target)
        src=F.max_pool2d(source,2)
        q=self.heads(self.q(self.norm(tokens(qmap))))
        s=self.norm(tokens(src))
        k=self.heads(self.k(s)); v=self.heads(self.v(s))
        if self.rotary:
            q=rope2d(q,*qmap.shape[-2:]); k=rope2d(k,*src.shape[-2:])
        z=F.scaled_dot_product_attention(q,k,v,dropout_p=0)
        z=self.out(z.transpose(1,2).reshape(target.shape[0],-1,64))
        z=z+self.ff(z)
        return target+resize(fmap(z,*qmap.shape[-2:]),target.shape[-2:])

class ELoFTRContext(nn.Module):
    """One aggregated self layer and one bidirectional cross layer."""
    def __init__(self):
        super().__init__()
        self.self_layer=AggregatedLayer(rotary=True)
        self.cross_layer=AggregatedLayer(rotary=False)
        self.residual=zero_conv()

    def forward(self,a,b):
        _check(a,b,2)
        sa,sb=self.self_layer(a,a),self.self_layer(b,b)
        ca,cb=self.cross_layer(sa,sb),self.cross_layer(sb,sa)
        return a+self.residual(ca-a),b+self.residual(cb-b)

def make_context(arm):
    cls={'hybrid_native':HybridContext,'casp_context':CasPContext,
         'edm_context':EDMContext,'eloftr_context':ELoFTRContext}
    if arm not in cls: raise ValueError('Unknown context arm: '+str(arm))
    return cls[arm]()

def parse_arms(value):
    if value is None: return ['hybrid_native']
    result=value.split(',') if isinstance(value,str) else list(value)
    if not result or len(set(result))!=len(result) or any(a not in ARMS for a in result):
        raise ValueError('Invalid or duplicate context arms')
    return sorted(result)
