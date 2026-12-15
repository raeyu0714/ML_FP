"""Final V2 CasP CPU inference path.

All optimization decisions are made once, before latency timing. No training,
quantization, resolution changes, approximate routing or altered sampling.
"""
from __future__ import annotations
import copy
import statistics
import time
import torch
from torch import nn
from torch.nn import functional as F
from casp_native import native_context, native_pack, stock_pack, compact_candidates, build_info
from hybrid_coordinate_matching import casp as original_context
from casp_winograd import WinogradStack

def fused(module,nhwc=False):
    module=copy.deepcopy(module).eval()
    for m in list(module.modules()):
        if not isinstance(m,nn.Sequential):continue
        keys=list(m._modules)
        for a,b in zip(keys,keys[1:]):
            x,y=m._modules[a],m._modules[b]
            if isinstance(x,nn.Conv2d) and isinstance(y,nn.BatchNorm2d) and y.track_running_stats:
                m._modules[a]=nn.utils.fuse_conv_bn_eval(x,y)
                m._modules[b]=nn.Identity()
    if nhwc:nn.utils.convert_conv2d_weight_memory_format(module,torch.channels_last)
    return module

def backbone(net,x):
    # Exact author forward_single; no unused detector/MLP computation.
    x=net.norm(x.mean(1,keepdim=True))
    x1=net.block1(x);x2=net.block2(x1+net.skip1(x));x3=net.block3(x2)
    x4=net.block4(x3);x5=net.block5(x4)
    x4=F.interpolate(x4,x3.shape[-2:],mode='bilinear',align_corners=False)
    x5=F.interpolate(x5,x3.shape[-2:],mode='bilinear',align_corners=False)
    return x2,net.block_fusion(x3+x4+x5)

def parity(ref,out,atol=5e-4,rtol=1e-4):
    if isinstance(ref,(tuple,list)):
        if len(ref)!=len(out):raise ValueError('Output structure changed')
        return max(parity(a,b,atol,rtol) for a,b in zip(ref,out))
    if not bool(torch.isfinite(ref).all() and torch.isfinite(out).all()):raise ValueError('Nonfinite output')
    torch.testing.assert_close(out,ref,atol=atol,rtol=rtol)
    return float((ref-out).abs().max())

def choose(candidates,reference,label,report,atol=5e-4):
    """Tune only individual stages on one real pair, not benchmark profiles."""
    eligible={};errors={};rejected={}
    for name,fn in candidates.items():
        try:
            out=fn();errors[name]=parity(reference,out,atol=atol)
            eligible[name]=fn
        except (AssertionError,ValueError) as exc:
            rejected[name]=str(exc)[:600]
    if not eligible:raise RuntimeError('No valid implementation: '+label)
    keys=list(eligible);times={k:[] for k in keys}
    # Warmup above; rotate order to reduce allocation/clock bias.
    for cycle in range(3):
        for k in keys[cycle%len(keys):]+keys[:cycle%len(keys)]:
            tick=time.perf_counter();eligible[k]();times[k].append((time.perf_counter()-tick)*1000)
    med={k:statistics.median(v) for k,v in times.items()}
    best=min(med,key=med.get)
    report[label]=dict(selected=best,median_ms=med,samples_ms=times,max_abs_error=errors,rejected=rejected)
    print('FINAL CPU TUNE',label,best,med,flush=True)
    return best

def prepare_input(tiny,a,b):
    # Preserve the exact input layout and operations before hard Top-K routing.
    if a.shape!=b.shape or a.ndim!=4:raise ValueError('Equal NCHW pairs required')
    a,_,_=tiny.preprocess_tensor(a);b,_,_=tiny.preprocess_tensor(b)
    return a,b

class FinalCasP:
    def __init__(self,model,a,b,requested_threads=8):
        if model.training or a.device.type!='cpu' or a.dtype!=torch.float32:
            raise ValueError('Final CasP requires FP32 CPU evaluation')
        self.tiny=model.tiny;self.context=model.context
        self.report={'profile':'final-casp','native_kernel':build_info(),'tuning':{},
            'precision':'FP32','sampling':'stable SIMD mask compaction; unchanged seeded torch.multinomial',
            'torch_threads':torch.get_num_threads()}
        tune=self.report['tuning']
        with torch.inference_mode():
            a,b=prepare_input(self.tiny,a,b)
            images=torch.cat((a,b),0)
            # Hard routing is discontinuous. Folding or repacking this CNN can
            # change Top-K even when descriptors are almost identical.
            tick=time.perf_counter()
            fine,coarse=self.tiny.forward_single(images)
            tune['backbone']=dict(selected='original_avx512',initial_ms=(time.perf_counter()-tick)*1000,
                reason='Preserve exact pre-routing feature arithmetic; original oneDNN/ATen FP32 kernels')
            f0,f1=fine.chunk(2);c0,c1=coarse.chunk(2)
            want=original_context(self.context,c0,c1)
            threads=torch.get_num_threads()
            counts=[1] if threads==1 else sorted({threads,2*threads,4*threads,requested_threads}&set(range(1,65)))
            # Native candidates preserve exact Top-8 and coordinate-read.
            choices={f'{t}-{route}':lambda t=t,route=route:native_context(self.context,c0,c1,t,route=route=='simd')
                     for t in counts for route in ('simd','torch')}
            key=choose(choices,want,'routing_attention',tune,atol=5e-4)
            selected_threads,selected_route=key.split('-')
            self.native_threads=int(selected_threads)
            self.simd_route=selected_route=='simd'
            self.report['routing_kernel']=selected_route
            self.report['native_pthreads']=self.native_threads
            self.report['requested_pthreads']=counts
            c0,c1,warp=native_context(self.context,c0,c1,self.native_threads,route=self.simd_route)
            self.coarse=self._choose_refinement(self.tiny.coarse_matcher,c0,c1,warp,'coarse',tune)
            scale=a.new_tensor((2/b.shape[-1],2/b.shape[-2],1))[None,:,None,None]
            raw=torch.cat((warp,torch.zeros_like(warp[:,:1])),1)
            m=raw+self._refine(self.coarse,c0,c1,warp)*scale
            up=F.interpolate(m,f0.shape[-2:],mode='bilinear',align_corners=False).detach()
            self.fine=self._choose_refinement(self.tiny.fine_matcher,f0,f1,up[:,:2],'fine',tune)
            # Drop tuning-only activations and candidates before formal timing.
            del images,fine,coarse,f0,f1,c0,c1,want,warp,raw,m,up

    def _choose_refinement(self,original,left,right,warp,label,tune):
        nchw=fused(original);nhwc=fused(original,True)
        variants={'stock':(original,False,False),
                  'fused_nchw':(nchw,False,False),
                  'fused_nhwc':(nhwc,False,True),
                  'native_pack_nhwc':(nhwc,True,True),
                  'winograd_f4':(WinogradStack(nhwc,self.native_threads),True,True)}
        ref=original(stock_pack(left,right,warp))
        key=choose({k:lambda v=v:self._refine(v,left,right,warp) for k,v in variants.items()},
                   ref,label,tune,atol=5e-3)
        return variants[key]

    def _refine(self,variant,left,right,warp):
        conv,native,nhwc=variant
        x=native_pack(left,right,warp,self.native_threads) if native else stock_pack(left,right,warp)
        if nhwc:x=x.contiguous(memory_format=torch.channels_last)
        return conv(x)

    def __call__(self,a,b):
        start=time.perf_counter()
        a,b=prepare_input(self.tiny,a,b)
        ih,iw=b.shape[-2:]
        fine,coarse=self.tiny.forward_single(torch.cat((a,b),0))
        f0,f1=fine.chunk(2);c0,c1=coarse.chunk(2)
        t1=time.perf_counter()
        c0,c1,warp=native_context(self.context,c0,c1,self.native_threads,route=self.simd_route)
        t2=time.perf_counter()
        scale=a.new_tensor((2/iw,2/ih,1))[None,:,None,None]
        m=torch.cat((warp,torch.zeros_like(warp[:,:1])),1)
        m=m+self._refine(self.coarse,c0,c1,warp)*scale
        t3=time.perf_counter()
        up=F.interpolate(m,f0.shape[-2:],mode='bilinear',align_corners=False).detach()
        final=up+self._refine(self.fine,f0,f1,up[:,:2])*scale
        t4=time.perf_counter()
        self.last_stage_ms=dict(backbone=(t1-start)*1000,routing_attention=(t2-t1)*1000,
                                coarse=(t3-t2)*1000,fine=(t4-t3)*1000)
        return {8:{'flow':m[:,:2],'certainty':m[:,2:]},4:{'flow':final[:,:2],'certainty':final[:,2:]}}

def upsample(stage,h,w):
    flow=F.interpolate(stage['flow'],size=(h,w),mode='bilinear',align_corners=False)[0]
    cert=F.interpolate(stage['certainty'],size=(h,w),mode='bilinear',align_corners=False)[0,0].sigmoid()
    return flow,cert

def sample_final(stage,h,w,budget,seed):
    flow,cert=upsample(stage,h,w)
    ids,weights=compact_candidates(flow,cert)
    if not ids.numel():return torch.empty((0,4),dtype=torch.float32)
    g=torch.Generator(device='cpu').manual_seed(seed)
    take=torch.multinomial(weights,min(budget,len(weights)),replacement=False,generator=g)
    ids=ids[take].long()
    yy=(torch.arange(h,dtype=flow.dtype)+.5)*2/h-1
    xx=(torch.arange(w,dtype=flow.dtype)+.5)*2/w-1
    source=torch.stack((xx[ids%w],yy[ids//w]),-1)
    target=flow.reshape(2,-1).index_select(1,ids).T
    return torch.cat((source,target),-1)

def sample_reference(stage,h,w,budget,seed):
    flow,cert=upsample(stage,h,w)
    yy,xx=torch.meshgrid((torch.arange(h,dtype=flow.dtype)+.5)*2/h-1,
                        (torch.arange(w,dtype=flow.dtype)+.5)*2/w-1,indexing='ij')
    m=torch.cat((torch.stack((xx,yy),-1),flow.permute(1,2,0)),-1).reshape(-1,4).float()
    c=cert.reshape(-1).float()
    mask=torch.isfinite(m).all(1)&torch.isfinite(c)&(m.abs()<=1).all(1)&(c>0)
    m,c=m[mask],c[mask]
    if not len(c):return m
    g=torch.Generator(device='cpu').manual_seed(seed)
    return m[torch.multinomial(c,min(budget,len(c)),replacement=False,generator=g)]

def verify_sampler(stage,h,w,budget,seed):
    ref=sample_reference(stage,h,w,budget,seed)
    got=sample_final(stage,h,w,budget,seed)
    torch.testing.assert_close(got,ref,rtol=0,atol=0)
    return {'exact':True,'matches':len(got)}
