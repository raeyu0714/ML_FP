"""Build and invoke native FP32 CasP kernels on AVX-512 CPU.
PyTorch/BLAS phases and native pthread phases run sequentially.
"""
import ctypes as C
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import torch
from torch.nn import functional as F

@lru_cache(maxsize=1)
def library():
    source=Path(__file__).resolve().parent/'native'/'casp_kernels.cpp'
    flags=set()
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('flags'):
            flags=set(line.split(':',1)[1].split());break
    if not {'avx512f','avx512dq','avx512bw','avx512vl','fma'}<=flags:
        raise RuntimeError('Required AVX-512/FMA CPU flags not available')
    compiler=shlex.split(os.environ.get('CXX','g++'))
    version=subprocess.check_output(compiler+['--version'],text=True).splitlines()[0]
    digest=hashlib.sha256(source.read_bytes()+version.encode()).hexdigest()
    directory=Path(tempfile.gettempdir())/f'mlfp-casp-{os.getuid()}-{digest[:20]}'
    directory.mkdir(mode=0o700,exist_ok=True)
    libpath=directory/'casp_kernels.so'
    if not libpath.is_file():
        common=['-std=c++17','-O3','-mavx512f','-mavx512dq','-mavx512bw','-mavx512vl','-mfma','-fPIC','-shared','-pthread']
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            target=Path(tmp)/'kernel.so'
            for tuning,vec in (('znver4',True),('znver4',False),('generic',True),('generic',False)):
                options=['-DCASP_LIBMVEC'] if vec else []
                libs=['-lmvec','-lm'] if vec else []
                cmd=compiler+common+options+['-mtune='+tuning,str(source),'-o',str(target)]+libs
                result=subprocess.run(cmd,capture_output=True,text=True)
                if result.returncode==0:break
            else:raise RuntimeError('Native kernel compilation failed:\n'+result.stderr)
            os.replace(target,libpath)
            print('Compiled native CasP:',version,tuning,'vector_exp',vec,flush=True)
    lib=C.CDLL(str(libpath))
    lib.casp_has_vector_exp.argtypes=[]
    lib.casp_has_vector_exp.restype=C.c_int
    lib.casp_attention.argtypes=[C.c_void_p]*8+[C.c_int]*4
    lib.casp_topk.argtypes=[C.c_void_p]*5+[C.c_int]*4
    lib.casp_attention.restype=lib.casp_topk.restype=C.c_int
    lib.casp_refine_pack_nhwc.argtypes=[C.c_void_p]*4+[C.c_int]*5
    lib.casp_refine_pack_nhwc.restype=C.c_int
    lib.casp_compact.argtypes=[C.c_void_p]*5+[C.c_int]
    lib.casp_compact.restype=C.c_int
    lib.casp_win_in.argtypes=[C.c_void_p]*2+[C.c_int]*4
    lib.casp_win_out.argtypes=[C.c_void_p]*3+[C.c_int]*5
    lib.casp_win_in.restype=lib.casp_win_out.restype=C.c_int
    return lib,dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    compiler=version,library_sha256=hashlib.sha256(libpath.read_bytes()).hexdigest(),
                    isa='AVX512F/DQ/BW/VL + FMA',flags='-O3, no fast-math, pthread',vector_exp=bool(lib.casp_has_vector_exp()))

def build_info():return library()[1]
def ptrs(*ts):return [x.data_ptr() for x in ts]

def native_topk(sim,rev,k,threads):
    n,r,r2=sim.shape
    if r!=r2 or sim.dtype!=torch.float32 or not sim.is_contiguous() or not rev.is_contiguous():
        raise ValueError('Expected contiguous FP32 square routing scores')
    lib,_=library()
    ab=torch.empty(n,r,k,dtype=torch.long);ba=torch.empty_like(ab);ties=torch.empty(2,n,r,dtype=torch.uint8)
    if lib.casp_topk(*ptrs(sim,rev,ab,ba,ties),n,r,k,threads):raise RuntimeError('Native top-k failed')
    for scores,ids,mask in ((sim,ab,ties[0]),(rev,ba,ties[1])):
        mask=mask.bool()
        if mask.any():
            if int(mask.sum())>mask.numel()//4:ids[mask]=scores.topk(k,dim=-1).indices[mask]
            else:ids[mask]=scores[mask].topk(k,dim=-1).indices
    return ab,ba

def native_context(ctx,a,b,threads,route=True):
    if a.device.type!='cpu' or b.device.type!='cpu' or a.dtype!=torch.float32 or b.dtype!=torch.float32 or a.shape!=b.shape or ctx.training or not 1<=threads<=64:
        raise ValueError('Expected equal FP32 CPU eval CasP maps')
    n,c,h,w=a.shape
    if c!=64 or h%2 or w%2 or ctx.k!=8 or ctx.attention.num_heads!=4:
        raise ValueError('Expected original 64D four-head Top-8 CasP')
    norm,att,res,patches=ctx.norm,ctx.attention,ctx.residual,ctx.patches
    lib,_=library()
    pa,pb=norm(patches(a)),norm(patches(b));r=pa.shape[1];k=min(8,r)
    ca,cb=(F.normalize(p.mean(2),dim=-1) for p in (pa,pb))
    if not bool(torch.isfinite(ca).all() and torch.isfinite(cb).all()):raise ValueError('Nonfinite routing input')
    sim=(ca@cb.transpose(-2,-1)).contiguous()
    if route:ab,ba=native_topk(sim,sim.transpose(-2,-1).contiguous(),k,threads)
    else:ab=sim.topk(k,dim=-1).indices;ba=sim.transpose(-2,-1).topk(k,dim=-1).indices
    del sim
    qa=F.linear(pa,att.in_proj_weight,att.in_proj_bias).contiguous()
    qb=F.linear(pb,att.in_proj_weight,att.in_proj_bias).contiguous()
    yy,xx=torch.meshgrid((torch.arange(h,dtype=a.dtype)+.5)*2/h-1,(torch.arange(w,dtype=a.dtype)+.5)*2/w-1,indexing='ij')
    xy=patches(torch.stack((xx,yy),0)[None].expand(n,-1,-1,-1)).contiguous()
    ar=torch.empty(n,r,4,c);br=torch.empty_like(ar);warp=torch.empty(n,r,4,2)
    if lib.casp_attention(*ptrs(qa,qb,ab,ba,xy,ar,br,warp),n,r,k,threads):raise RuntimeError('Native attention failed')
    def unpatch(x):return x.reshape(n,h//2,w//2,2,2,x.shape[-1]).permute(0,5,1,3,2,4).reshape(n,x.shape[-1],h,w)
    return a+res(unpatch(att.out_proj(ar))),b+res(unpatch(att.out_proj(br))),unpatch(warp)


def stock_pack(left,right,warp):
    return torch.cat((left,F.grid_sample(right,warp.permute(0,2,3,1),mode='bilinear',align_corners=False),warp),1)

def native_pack(left,right,warp,threads):
    n,c,h,w=left.shape
    if left.shape!=right.shape or warp.shape!=(n,2,h,w) or not 1<=c<=64 or not 1<=threads<=64:
        raise ValueError('Unexpected refinement tensor shapes')
    if any(x.device.type!='cpu' or x.dtype!=torch.float32 for x in (left,right,warp)):
        raise ValueError('FP32 CPU refinement only')
    # Nonfinite coordinate behavior belongs to the original implementation.
    if not bool(torch.isfinite(warp).all()):
        return stock_pack(left,right,warp)
    l=left.permute(0,2,3,1).contiguous()
    r=right.permute(0,2,3,1).contiguous()
    g=warp.contiguous()
    out=torch.empty((n,h,w,2*c+2),dtype=torch.float32)
    lib,_=library()
    if lib.casp_refine_pack_nhwc(*ptrs(l,r,g,out),n,c,h,w,threads):
        raise RuntimeError('Native refinement packing failed')
    return out.permute(0,3,1,2)

def compact_candidates(flow,certainty):
    # All source grid points in the standard pixel-center convention are valid.
    if flow.ndim!=3 or flow.shape[0]!=2 or tuple(flow.shape[1:])!=tuple(certainty.shape):
        raise ValueError('Expected 2xHxW flow and HxW confidence')
    if any(x.device.type!='cpu' or x.dtype!=torch.float32 for x in (flow,certainty)):
        raise ValueError('FP32 CPU candidate compaction only')
    x,y=flow.contiguous().unbind(0)
    c=certainty.contiguous()
    ids=torch.empty(c.numel(),dtype=torch.int32)
    weights=torch.empty_like(c).flatten()
    lib,_=library()
    n=lib.casp_compact(*ptrs(x,y,c,ids,weights),c.numel())
    if n<0 or n>c.numel():raise RuntimeError('Invalid native compaction count')
    return ids[:n],weights[:n]
