"""Opt-in FP32 CPU inference transformations; no checkpoint/training edits."""
from __future__ import annotations
import math
import os
from pathlib import Path

def child_environment(mode):
    # oneDNN ISA is a ceiling, not proof that every operator uses this ISA.
    # Set before importing torch in the isolated benchmark child.
    if mode=='stock':return {}
    isa='AVX2' if mode.startswith('avx2-') else 'AVX512_CORE'
    return {'ONEDNN_MAX_CPU_ISA':isa,'DNNL_MAX_CPU_ISA':isa,
            'ATEN_CPU_CAPABILITY':'avx2' if mode.startswith('avx2-') else 'avx512',
            'ONEDNN_VERBOSE':'0','DNNL_VERBOSE':'0'}

def cpu_report(torch,mode):
    raw=Path('/proc/cpuinfo').read_text()
    first=raw.split('\n\n',1)[0]
    fields=dict(line.split(':',1) for line in first.splitlines() if ':' in line)
    fields={k.strip():v.strip() for k,v in fields.items()}
    flags=set(fields.get('flags','').split())
    cap=torch.backends.cpu.get_cpu_capability()
    report=dict(profile=mode,cpu=fields.get('model name'),vendor=fields.get('vendor_id'),
        torch_cpu_capability=cap,mkldnn_available=torch.backends.mkldnn.is_available(),
        mkldnn_enabled=torch.backends.mkldnn.enabled,
        avx512_flags=sorted(f for f in flags if f.startswith('avx512')),
        isa_env={k:os.getenv(k) for k in ('ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA','ATEN_CPU_CAPABILITY','MKL_ENABLE_INSTRUCTIONS')})
    if mode!='stock':
        required={'avx512f','avx512bw','avx512dq','avx512vl'}
        if fields.get('vendor_id')!='AuthenticAMD' or not required<=flags:
            raise RuntimeError('Expected AMD CPU with usable AVX-512 core extensions')
        expected='AVX2' if mode.startswith('avx2-') else 'AVX512'
        if cap!=expected:raise RuntimeError(f'Torch CPU dispatch {cap}, expected {expected}')
        if not (report['mkldnn_available'] and report['mkldnn_enabled']):
            raise RuntimeError('oneDNN unavailable/disabled')
    return report

def prepare(model,torch):
    """Fold only adjacent eval Conv2d+BN2d in Sequential, pack Conv weights NHWC."""
    nn=torch.nn
    roots=[model]
    # XFeat wrapper and frozen Tiny backbone may not be registered modules.
    if hasattr(model,'net') and isinstance(model.net,nn.Module):roots.append(model.net)
    if hasattr(model,'tiny'):
        roots.append(model.tiny.xfeat[0])
    seen=set();folded=0;convs=0
    for root in roots:
        if not isinstance(root,nn.Module):continue
        for m in list(root.modules()):
            if id(m) in seen:continue
            seen.add(id(m))
            if isinstance(m,nn.Sequential):
                keys=list(m._modules)
                for left,right in zip(keys,keys[1:]):
                    c,b=m._modules[left],m._modules[right]
                    if isinstance(c,nn.Conv2d) and isinstance(b,nn.BatchNorm2d) and not c.training and not b.training and b.track_running_stats:
                        m._modules[left]=nn.utils.fuse_conv_bn_eval(c,b)
                        m._modules[right]=nn.Identity()
                        folded+=1
        # Convert weights once, outside latency. No dtype or shape changes.
        nn.utils.convert_conv2d_weight_memory_format(root,torch.channels_last)
        convs+=sum(isinstance(m,nn.Conv2d) for m in root.modules())
    return dict(fused_conv_bn=folded,conv_modules_seen=convs,conv_weight_format='channels_last',dtype='float32')

def compare_outputs(before,after,torch):
    stats={}
    def visit(x,y,key):
        if isinstance(x,dict):
            if set(x)!=set(y):raise ValueError('CPU parity keys changed')
            for k in x:visit(x[k],y[k],f'{key}/{k}')
        elif isinstance(x,(tuple,list)):
            if len(x)!=len(y):raise ValueError('CPU parity list changed')
            for i,(a,b) in enumerate(zip(x,y)):visit(a,b,f'{key}/{i}')
        else:
            if not torch.is_tensor(x) or not torch.is_tensor(y) or x.shape!=y.shape or x.dtype!=y.dtype:
                raise ValueError('CPU parity shape/dtype changed: '+key)
            if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
                raise ValueError('Nonfinite CPU parity: '+key)
            err=(x-y).abs()
            atol=5e-4 if key.endswith('/flow') else 5e-3
            torch.testing.assert_close(y,x,atol=atol,rtol=1e-4)
            stats[key]={'max_abs':float(err.max()),'mean_abs':float(err.mean()),'atol':atol}
    visit(before,after,'output')
    return stats

def blocked_warp(c0,c1,block=128):
    """Exact full-key softmax expectation, tiled by query (FP32).

    No approximation, pruning, or change to temperature/grid. At 12288 tokens
    a 128-query tile has 6 MiB scores instead of a 576 MiB full volume.
    """
    import torch
    b,c,h0,w0=c0.shape
    _,_,h1,w1=c1.shape
    if c0.dtype!=torch.float32 or c1.dtype!=torch.float32:raise ValueError('FP32 only')
    q=c0.flatten(2).transpose(1,2).contiguous()
    k=c1.flatten(2).contiguous()
    xy=torch.stack(torch.meshgrid(torch.linspace(-1+1/w1,1-1/w1,w1),
        torch.linspace(-1+1/h1,1-1/h1,h1),indexing='xy'),dim=-1).to(c0).reshape(-1,2)
    out=[]
    for i in range(0,h0*w0,block):
        scores=torch.bmm(q[:,i:i+block],k).mul_(1/math.sqrt(c))
        out.append(torch.softmax(scores,dim=-1)@xy)
    return torch.cat(out,1).transpose(1,2).reshape(b,2,h0,w0)

def blocked_v1_forward(model,a,b):
    import torch
    from torch.nn import functional as F
    tiny=model.tiny
    if tiny.training or not tiny.exact_softmax:raise ValueError('Expected exact eval Full Correlation')
    a,_,_=tiny.preprocess_tensor(a);b,_,_=tiny.preprocess_tensor(b)
    if a.shape!=b.shape:raise ValueError('Equal input shapes required')
    ih,iw=b.shape[-2:]
    fine,coarse=tiny.forward_single(torch.cat((a,b),0))
    f0,f1=fine.chunk(2);c0,c1=coarse.chunk(2)
    c0,c1=model.context(c0,c1)
    warp=blocked_warp(c0,c1)
    scale=a.new_tensor((2/iw,2/ih,1))[None,:,None,None]
    m=torch.cat((warp,torch.zeros_like(warp[:,-1:])),1)
    warped=F.grid_sample(c1,warp.permute(0,2,3,1),mode='bilinear',align_corners=False)
    m=m+tiny.coarse_matcher(torch.cat((c0,warped,warp),1))*scale
    up=F.interpolate(m,size=f0.shape[-2:],mode='bilinear',align_corners=False).detach()
    warped=F.grid_sample(f1,up[:,:2].permute(0,2,3,1),mode='bilinear',align_corners=False)
    final=up+tiny.fine_matcher(torch.cat((f0,warped,up[:,:2]),1))*scale
    return {8:{'flow':m[:,:2],'certainty':m[:,2:]},4:{'flow':final[:,:2],'certainty':final[:,2:]}}
