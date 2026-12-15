#include <immintrin.h>
#include <pthread.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
#include <cstddef>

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
            for(int j=0;j<keys;++j){
                __m512 value=_mm512_loadu_ps(vs[j]+off);
                for(int i=0;i<4;++i){float e=std::exp(scores[i][j]-mx[i]);den[i]+=e;acc[i]=_mm512_fmadd_ps(_mm512_set1_ps(e),value,acc[i]);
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
        auto insert=[&](int j){float v=src[j];if(v==vals[k-1]){tie=true;return;}if(v<vals[k-1])return;
            int p=k-1;while(p>0&&v>vals[p-1]){vals[p]=vals[p-1];ids[p]=ids[p-1];--p;}vals[p]=v;ids[p]=j;};
        int j=0;for(;j+16<=regions;j+=16){
            __m512 x=_mm512_loadu_ps(src+j);unsigned mask=_mm512_cmp_ps_mask(x,_mm512_set1_ps(vals[k-1]),_CMP_GE_OQ);
            while(mask){int lane=__builtin_ctz(mask);mask&=mask-1;insert(j+lane);}
        }
        for(;j<regions;++j)insert(j);
        for(int i=0;i<k;++i){out[i]=ids[i];if(ids[i]<0)tie=true;}
        ties[task]=tie;
    });
}
