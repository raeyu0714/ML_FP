#include <immintrin.h>
#include <pthread.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
#include <cstddef>
#ifdef CASP_LIBMVEC
extern "C" __m512 _ZGVeN16v_expf(__m512);
#endif

// Caller participates; no OpenMP, no nested Torch/BLAS work inside pthreads.
template<class Fn> static int parallel_for(int count,int threads,Fn fn) {
    if(count<=0 || threads<=0 || threads>64) return -1;
    threads=std::min(count,threads);
    struct Work { Fn* fn; int begin,end; };
    auto entry=[](void* ptr)->void* {auto* w=static_cast<Work*>(ptr); for(int i=w->begin;i<w->end;++i)(*w->fn)(i);return nullptr;};
    std::vector<Work> work(threads);
    std::vector<pthread_t> ids(threads-1);
    std::vector<unsigned char> launched(threads-1,0);
    for(int t=0;t<threads;++t) work[t]={&fn,count*t/threads,count*(t+1)/threads};
    for(int t=1;t<threads;++t) {
        if(pthread_create(&ids[t-1],nullptr,entry,&work[t])==0) launched[t-1]=1;
        else entry(&work[t]);
    }
    entry(&work[0]);
    for(int t=1;t<threads;++t) if(launched[t-1]) pthread_join(ids[t-1],nullptr);
    return 0;
}

extern "C" int casp_has_vector_exp(){
#ifdef CASP_LIBMVEC
    return 1;
#else
    return 0;
#endif
}

// Packed [B,R,4,192] (Q,K,V contiguous), 4 heads x 16 channels.
// One task = region+direction; K/V loaded directly, no gathered tensors.
extern "C" int casp_attention(const float* a,const float* b,const int64_t* ab,const int64_t* ba,
    const float* xy,float* outa,float* outb,float* warp,int batch,int regions,int k,int threads) {
    if(!a||!b||!ab||!ba||!xy||!outa||!outb||!warp||batch<1||regions<1||k<1||k>8) return -1;
    const int keys=4*k;
    return parallel_for(batch*regions*2,threads,[&](int task){
        const bool reverse=task>=batch*regions;
        int row=task%(batch*regions), bi=row/regions;
        const float* src=(reverse?b:a)+size_t(row)*4*192;
        const float* target=(reverse?a:b)+size_t(bi)*regions*4*192;
        const int64_t* routes=(reverse?ba:ab)+size_t(row)*k;
        float* dst=(reverse?outb:outa)+size_t(row)*4*64;
        float* wp=warp+size_t(row)*4*2;
        if(!reverse) std::fill(wp,wp+8,0.f);
        const float* ks[32]; const float* vs[32];const float* coords[32];
        for(int j=0;j<keys;++j){
            size_t tok=size_t(routes[j/4])*4+j%4;
            ks[j]=target+tok*192+64;vs[j]=target+tok*192+128;
            coords[j]=xy+(size_t(bi)*regions*4+tok)*2;
        }
        for(int head=0;head<4;++head){
            const int off=head*16;
            __m512 q[4], acc[4];float scores[4][32],mx[4],den[4]={},wx[4]={},wy[4]={};
            for(int i=0;i<4;++i){q[i]=_mm512_loadu_ps(src+i*192+off);mx[i]=-std::numeric_limits<float>::infinity();acc[i]=_mm512_setzero_ps();}
            for(int j=0;j<keys;++j){
                __m512 key=_mm512_loadu_ps(ks[j]+off);
                for(int i=0;i<4;++i){float s=_mm512_reduce_add_ps(_mm512_mul_ps(q[i],key))*.25f;scores[i][j]=s;mx[i]=std::max(mx[i],s);}
            }
            // Most real regions have 32 keys: two 16-lane FP32 exponentials.
#ifdef CASP_LIBMVEC
            if(keys==32){
                for(int i=0;i<4;++i){
                    auto m=_mm512_set1_ps(mx[i]);
                    _mm512_storeu_ps(scores[i],_ZGVeN16v_expf(_mm512_sub_ps(_mm512_loadu_ps(scores[i]),m)));
                    _mm512_storeu_ps(scores[i]+16,_ZGVeN16v_expf(_mm512_sub_ps(_mm512_loadu_ps(scores[i]+16),m)));
                }
            }else
#endif
            {for(int i=0;i<4;++i)for(int j=0;j<keys;++j)scores[i][j]=std::exp(scores[i][j]-mx[i]);}
            for(int j=0;j<keys;++j){
                __m512 value=_mm512_loadu_ps(vs[j]+off);
                for(int i=0;i<4;++i){float e=scores[i][j];den[i]+=e;acc[i]=_mm512_fmadd_ps(_mm512_set1_ps(e),value,acc[i]);
                    if(!reverse){wx[i]+=e*coords[j][0];wy[i]+=e*coords[j][1];}}
            }
            for(int i=0;i<4;++i){float inv=1.f/den[i];_mm512_storeu_ps(dst+i*64+off,_mm512_mul_ps(acc[i],_mm512_set1_ps(inv)));
                if(!reverse){wp[i*2]+=wx[i]*inv*.25f;wp[i*2+1]+=wy[i]*inv*.25f;}}
        }
    });
}

// Exact top-k over existing FP32 GEMM scores. Vector threshold prefilter.
// Tied boundary rows are flagged and must use the original torch.topk.
extern "C" int casp_topk(const float* ab,const float* ba,int64_t* outa,int64_t* outb,
    uint8_t* ties,int batch,int regions,int k,int threads){
    if(!ab||!ba||!outa||!outb||!ties||batch<1||regions<1||k<1||k>8||k>regions)return -1;
    return parallel_for(batch*regions*2,threads,[&](int task){
        bool reverse=task>=batch*regions;int row=task%(batch*regions);
        const float* src=(reverse?ba:ab)+size_t(row)*regions;
        int64_t* out=(reverse?outb:outa)+size_t(row)*k;
        float vals[8];int ids[8];for(int i=0;i<k;++i){vals[i]=-std::numeric_limits<float>::infinity();ids[i]=-1;}
        bool tie=false;
        auto insert=[&](int j){float v=src[j];if(v<=vals[k-1])return;
            int p=k-1;while(p>0&&v>vals[p-1]){vals[p]=vals[p-1];ids[p]=ids[p-1];--p;}vals[p]=v;ids[p]=j;};
        int j=0;for(;j+16<=regions;j+=16){
            __m512 x=_mm512_loadu_ps(src+j);unsigned mask=_mm512_cmp_ps_mask(x,_mm512_set1_ps(vals[k-1]),_CMP_GE_OQ);
            while(mask){int lane=__builtin_ctz(mask);mask&=mask-1;insert(j+lane);}
        }
        for(;j<regions;++j)insert(j);
        // Ties must be checked against the FINAL cutoff, not the moving
        // insertion threshold. A previously evicted equal key can otherwise
        // be missed. Also preserve Torch ordering of equal selected scores.
        for(int i=0;i<k;++i){out[i]=ids[i];if(ids[i]<0||(i&&vals[i]==vals[i-1]))tie=true;}
        if(!tie){
            int eq=0;j=0;__m512 cutoff=_mm512_set1_ps(vals[k-1]);
            for(;j+16<=regions&&eq<2;j+=16)eq+=__builtin_popcount((unsigned)_mm512_cmp_ps_mask(_mm512_loadu_ps(src+j),cutoff,_CMP_EQ_OQ));
            for(;j<regions&&eq<2;++j)eq+=src[j]==vals[k-1];
            tie=eq>1;
        }
        ties[task]=tie;
    });
}


// Fused zero-padded bilinear warp and concat in NHWC; caller may use any
// Conv2d memory format. Per-pixel channels fit one or four AVX512 vectors.
// Inputs are contiguous NHWC, warp is contiguous NCHW, output NHWC.
extern "C" int casp_refine_pack_nhwc(const float* left,const float* right,const float* warp,float* out,int b,int c,int h,int w,int threads) {
 if(!left||!right||!warp||!out||b<1||c<1||w<1||h<1||c>64)return -1;
 int pixels=h*w,oc=2*c+2;
 return parallel_for(b*h,threads,[&](int row){int bi=row/h,y=row%h;const float* l=left+size_t(bi)*pixels*c;const float* r=right+size_t(bi)*pixels*c;const float* g=warp+size_t(bi)*pixels*2;
 for(int x=0;x<w;++x){int p=y*w+x;float gx=g[p],gy=g[p+pixels];float* dst=out+(size_t(bi)*pixels+p)*oc;
 float sx=((gx+1.f)*w-1.f)*.5f,sy=((gy+1.f)*h-1.f)*.5f;bool ok=std::isfinite(sx)&&std::isfinite(sy)&&sx>-1.f&&sx<w&&sy>-1.f&&sy<h;
 int ix=ok?int(std::floor(sx)):0,iy=ok?int(std::floor(sy)):0;float dx=sx-ix,dy=sy-iy;
 float ww[4]={(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy};int pos[4]={iy*w+ix,iy*w+ix+1,(iy+1)*w+ix,(iy+1)*w+ix+1};bool valid[4]={ok&&ix>=0&&iy>=0&&ix<w&&iy<h,ok&&ix+1>=0&&iy>=0&&ix+1<w&&iy<h,ok&&ix>=0&&iy+1>=0&&ix<w&&iy+1<h,ok&&ix+1>=0&&iy+1>=0&&ix+1<w&&iy+1<h};
 for(int ch=0;ch<c;ch+=16){int len=std::min(16,c-ch);__mmask16 m=(1u<<len)-1;_mm512_mask_storeu_ps(dst+ch,m,_mm512_maskz_loadu_ps(m,l+size_t(p)*c+ch));__m512 v=_mm512_setzero_ps();for(int j=0;j<4;++j)if(valid[j])v=_mm512_add_ps(v,_mm512_mul_ps(_mm512_maskz_loadu_ps(m,r+size_t(pos[j])*c+ch),_mm512_set1_ps(ww[j])));_mm512_mask_storeu_ps(dst+c+ch,m,v);}dst[2*c]=gx;dst[2*c+1]=gy;
 }
 });
}

// Stable SIMD compaction: preserve exact original row-major order and weights.
extern "C" int casp_compact(const float* x,const float* y,const float* cert,int* ids,float* weights,int n) {
 int out=0,i=0;const auto lo=_mm512_set1_ps(-1),hi=_mm512_set1_ps(1),zero=_mm512_setzero_ps(),inf=_mm512_set1_ps(std::numeric_limits<float>::infinity());const auto seq=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
 for(;i+16<=n;i+=16){auto a=_mm512_loadu_ps(x+i),b=_mm512_loadu_ps(y+i),c=_mm512_loadu_ps(cert+i);__mmask16 m=_mm512_cmp_ps_mask(a,lo,_CMP_GE_OQ)&_mm512_cmp_ps_mask(a,hi,_CMP_LE_OQ)&_mm512_cmp_ps_mask(b,lo,_CMP_GE_OQ)&_mm512_cmp_ps_mask(b,hi,_CMP_LE_OQ)&_mm512_cmp_ps_mask(c,zero,_CMP_GT_OQ)&_mm512_cmp_ps_mask(c,inf,_CMP_LT_OQ);_mm512_mask_compressstoreu_epi32(ids+out,m,_mm512_add_epi32(seq,_mm512_set1_epi32(i)));_mm512_mask_compressstoreu_ps(weights+out,m,c);out+=__builtin_popcount((unsigned)m);}
 for(;i<n;++i)if(x[i]>=-1&&x[i]<=1&&y[i]>=-1&&y[i]<=1&&cert[i]>0&&std::isfinite(cert[i])){ids[out]=i;weights[out++]=cert[i];}return out;
}


// Winograd F(4x4,3x3), FP32: 36 transformed products instead of 144
// per input/output channel pair and tile. SIMD lanes are channels.
using WinV=__m512;
static inline WinV wmul(WinV x,float k){return _mm512_mul_ps(x,_mm512_set1_ps(k));}
static inline WinV wadd(WinV a,WinV b){return _mm512_add_ps(a,b);}
static inline WinV wsub(WinV a,WinV b){return _mm512_sub_ps(a,b);}
static inline void win_in6(const WinV* x,WinV* y){
    WinV a=wsub(x[4],wmul(x[2],4)),b=wsub(x[3],wmul(x[1],4));
    WinV c=wsub(x[4],x[2]),d=wmul(wsub(x[3],x[1]),2);
    y[0]=wadd(wsub(wmul(x[0],4),wmul(x[2],5)),x[4]);
    y[1]=wadd(a,b);y[2]=wsub(a,b);y[3]=wadd(c,d);y[4]=wsub(c,d);
    y[5]=wadd(wsub(wmul(x[1],4),wmul(x[3],5)),x[5]);
}
static inline void win_out6(const WinV* x,WinV* y){
    WinV a=wadd(x[1],x[2]),b=wsub(x[1],x[2]),c=wadd(x[3],x[4]),d=wsub(x[3],x[4]);
    y[0]=wadd(wadd(x[0],a),c);y[1]=wadd(b,wmul(d,2));
    y[2]=wadd(a,wmul(c,4));y[3]=wadd(wadd(b,wmul(d,8)),x[5]);
}
// x: NHWC (one image); v: [36, tiles, channels]. Zero padding, stride 1.
extern "C" int casp_win_in(const float* x,float* v,int h,int w,int c,int nt){
    if(!x||!v||h<1||w<1||c<1||nt<1||nt>64)return -1;
    int th=(h+3)/4,tw=(w+3)/4,t=th*tw;
    return parallel_for(t,nt,[&](int tile){
        int y=tile/tw*4-1,z=tile%tw*4-1;
        for(int ch=0;ch<c;ch+=16){
            __mmask16 m=(1u<<std::min(16,c-ch))-1;WinV tmp[6][6];
            for(int i=0;i<6;++i){
                WinV d[6],r[6];
                for(int j=0;j<6;++j)
                    d[j]=(y+i>=0&&y+i<h&&z+j>=0&&z+j<w)?
                        _mm512_maskz_loadu_ps(m,x+((size_t)(y+i)*w+z+j)*c+ch):_mm512_setzero_ps();
                win_in6(d,r);for(int j=0;j<6;++j)tmp[i][j]=r[j];
            }
            for(int j=0;j<6;++j){
                WinV d[6],r[6];for(int i=0;i<6;++i)d[i]=tmp[i][j];
                win_in6(d,r);
                for(int i=0;i<6;++i)_mm512_mask_storeu_ps(v+((size_t)(i*6+j)*t+tile)*c+ch,m,r[i]);
            }
        }
    });
}
// Inverse transform, fused bias and ReLU, write NHWC directly.
extern "C" int casp_win_out(const float* v,const float* bias,float* y,int h,int w,int c,int relu,int nt){
    if(!v||!bias||!y||h<1||w<1||c<1||nt<1||nt>64)return -1;
    int th=(h+3)/4,tw=(w+3)/4,t=th*tw;
    return parallel_for(t,nt,[&](int tile){
        int a=tile/tw*4,b=tile%tw*4;
        for(int ch=0;ch<c;ch+=16){
            __mmask16 m=(1u<<std::min(16,c-ch))-1;WinV tmp[6][4];
            for(int i=0;i<6;++i){
                WinV d[6],r[4];
                for(int j=0;j<6;++j)d[j]=_mm512_maskz_loadu_ps(m,v+((size_t)(i*6+j)*t+tile)*c+ch);
                win_out6(d,r);for(int j=0;j<4;++j)tmp[i][j]=r[j];
            }
            WinV bv=_mm512_maskz_loadu_ps(m,bias+ch);
            for(int j=0;j<4;++j){
                WinV d[6],r[4];for(int i=0;i<6;++i)d[i]=tmp[i][j];
                win_out6(d,r);
                for(int i=0;i<4;++i)if(a+i<h&&b+j<w){
                    WinV value=wadd(r[i],bv);if(relu)value=_mm512_max_ps(value,_mm512_setzero_ps());
                    _mm512_mask_storeu_ps(y+((size_t)(a+i)*w+b+j)*c+ch,m,value);
                }
            }
        }
    });
}
