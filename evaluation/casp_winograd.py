"""FP32 Winograd F(4,3) for the CasP post-routing refinement CNNs.
The transform is mathematically equivalent to zero-padded 3x3 cross-correlation;
FP32 roundoff is checked against the original trained network before selection.
"""
import torch
from torch import nn
from casp_native import library

class WinogradConv:
    def __init__(self,conv,relu,threads):
        if (not isinstance(conv,nn.Conv2d) or conv.kernel_size!=(3,3)
            or conv.stride!=(1,1) or conv.padding!=(1,1) or conv.dilation!=(1,1)
            or conv.groups!=1 or conv.padding_mode!='zeros'
            or conv.weight.dtype!=torch.float32 or conv.weight.device.type!='cpu'
            or not 1<=threads<=64):
            raise ValueError('Unsupported Winograd convolution')
        self.c=conv.in_channels;self.o=conv.out_channels
        self.relu=relu;self.threads=threads
        g=torch.tensor([[1/4,0,0],[-1/6,-1/6,-1/6],[-1/6,1/6,-1/6],
                        [1/24,1/12,1/6],[1/24,-1/12,1/6],[0,0,1.]],dtype=torch.float32)
        self.u=torch.einsum('ai,ocij,bj->abco',g,conv.weight,g).reshape(36,self.c,self.o).contiguous()
        self.bias=conv.bias.contiguous() if conv.bias is not None else torch.zeros(self.o,dtype=torch.float32)
        self.lib=library()[0]
    def __call__(self,x):
        if x.ndim!=4 or x.shape[0]!=1 or x.shape[1]!=self.c or x.dtype!=torch.float32 or x.device.type!='cpu':
            raise ValueError('Winograd expects single-image FP32 CPU NCHW input')
        _,c,h,w=x.shape
        x=x.permute(0,2,3,1).contiguous()
        tiles=((h+3)//4)*((w+3)//4)
        v=torch.empty((36,tiles,c),dtype=torch.float32)
        if self.lib.casp_win_in(x.data_ptr(),v.data_ptr(),h,w,c,self.threads):
            raise RuntimeError('Winograd input transform failed')
        y=torch.bmm(v,self.u)
        out=torch.empty((1,h,w,self.o),dtype=torch.float32)
        if self.lib.casp_win_out(y.data_ptr(),self.bias.data_ptr(),out.data_ptr(),h,w,self.o,int(self.relu),self.threads):
            raise RuntimeError('Winograd output transform failed')
        return out.permute(0,3,1,2)

class WinogradStack:
    def __init__(self,m,threads):
        # Exact CasP refiner: four Conv-BN-ReLU blocks (BN already folded),
        # then the original final 1x1 projection.
        if len(m)!=5:raise ValueError('Expected four refinement blocks and output projection')
        self.layers=[]
        for b in m[:-1]:
            l=b.layer
            if len(l)!=3 or not isinstance(l[1],nn.Identity) or not isinstance(l[2],nn.ReLU):
                raise ValueError('Expected fused Conv/Identity/ReLU block')
            self.layers.append(WinogradConv(l[0],True,threads))
        self.last=m[-1]
        if not isinstance(self.last,nn.Conv2d) or self.last.kernel_size!=(1,1):
            raise ValueError('Expected original 1x1 projection')
    def __call__(self,x):
        for layer in self.layers:x=layer(x)
        return self.last(x)
