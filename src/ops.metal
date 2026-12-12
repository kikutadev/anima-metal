// All persistent tensors are 16-bit words. BF16 residual stream, FP16 attention/MLP.
// Matrix fragment layout follows our P-Image-OSS implementation (MIT, Apple MLX
// fragment mapping; see copied license). No external inference code is linked.
inline float bf(ushort x){return as_type<float>(uint(x)<<16);}
inline ushort to_bf(float x){uint u=as_type<uint>(x);if((u&0x7fffffffU)>0x7f800000U)return ushort((u>>16)|0x40U);return ushort((u+0x7fffU+((u>>16)&1U))>>16);}
inline float br(float x){return bf(to_bf(x));}
struct GemmShape{uint m,n,k;};
template<typename T,bool B>
inline T decode(ushort x){if constexpr(B)return T(bf(x));else return T(as_type<half>(x));}
template<bool B>
inline ushort encode(float x){if constexpr(B)return to_bf(x);else return as_type<ushort>(half(x));}

template<typename T,bool B,bool Q=false,uint BK=32,bool Wide=false,bool Ping=false,bool Gelu=false,bool Q4=false,bool Residual=false,bool HeadMajor=false,uint SM=2,uint SN=2,uint RM=4,uint RN=4,bool MatrixLoad=false,bool HalfUnpack=false>
inline void gemm_impl(device const ushort* a,device const ushort* b,device ushort* out,constant GemmShape& s,
 uint2 g,uint tid,uint sg,uint lane,threadgroup T* astorage,threadgroup T* bstorage,device const half* scales=nullptr,device const ushort* lut=nullptr,device const half* offsets=nullptr,device const ushort* mod=nullptr,device const uint* row_map=nullptr,device const uchar* reduction_mask=nullptr){
    constexpr uint BM=SM*RM*8,BN=SN*RN*8,LD=BK+8,THREADS=SM*SN*32;
    uint gx=(s.n+BN-1)/BN,gy=(s.m+BM-1)/BM;
    uint stripe=g.y/4*4,height=min(4u,gy-stripe),idx=(g.y-stripe)*gx+g.x;
    g=uint2(idx/height,stripe+idx%height);
    uint r0=g.y*BM,c0=g.x*BN;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    uint rm=(sg/SN)*8+fm,cn=(sg%SN)*8+fn;
    simdgroup_matrix<float,8,8> acc[RM][RN];
    #pragma clang loop unroll(full)
    for(uint i=0;i<RM;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<RN;j++){acc[i][j].thread_elements()[0]=0.f;acc[i][j].thread_elements()[1]=0.f;}
    }
    for(uint kk=0;kk<s.k;kk+=BK){
        if(reduction_mask&&!reduction_mask[g.y*(s.k/BK)+kk/BK])continue;
        uint bank=Ping?(kk/BK)&1:0;
        threadgroup T* av=astorage+bank*BM*LD;
        threadgroup T* bv=bstorage+bank*BN*LD;
        if constexpr(!Ping) threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(Wide){
            for(uint i=tid;i<(BM+BN)*BK/8;i+=THREADS){
                if(i<BM*BK/8){
                    uint r=i/(BK/8),c=(i%(BK/8))*8;
                    uint4 z=r0+r<s.m?*reinterpret_cast<device const uint4*>(a+(r0+r)*s.k+kk+c):uint4(0);
                    *reinterpret_cast<threadgroup uint4*>(av+r*LD+c)=z;
                }else{
                    uint j=i-BM*BK/8,r=j/(BK/8),c=(j%(BK/8))*8;
                    if constexpr(Q4 || Q) {
                        half4 lo=0,hi=0;
                        if(c0+r<s.n){
                            uint row=c0+r,col=kk+c,group=row*(s.k/64)+col/64;
                            float sc=float(scales[group]);
                            if constexpr(Q4){
                                uint code=*reinterpret_cast<device const uint*>(reinterpret_cast<device const uchar*>(b)+(row*s.k+col)/2);
                                float off=float(offsets[group]);
                                if constexpr(HalfUnpack){
                                    lo=fma(half4(uint4(code,code>>4,code>>8,code>>12)&15u),half4(sc),half4(off));
                                    hi=fma(half4(uint4(code>>16,code>>20,code>>24,code>>28)&15u),half4(sc),half4(off));
                                }else{
                                    lo=half4(float4(uint4(code,code>>4,code>>8,code>>12)&15u)*sc+off);
                                    hi=half4(float4(uint4(code>>16,code>>20,code>>24,code>>28)&15u)*sc+off);
                                }
                            } else {
                                device const char4* ptr=reinterpret_cast<device const char4*>(reinterpret_cast<device const char*>(b)+row*s.k+col);
                                if constexpr(HalfUnpack){lo=half4(ptr[0])*half(sc);hi=half4(ptr[1])*half(sc);}
                                else {lo=half4(float4(ptr[0])*sc);hi=half4(float4(ptr[1])*sc);}
                            }
                        }
                        *reinterpret_cast<threadgroup half4*>(bv+r*LD+c)=lo;
                        *reinterpret_cast<threadgroup half4*>(bv+r*LD+c+4)=hi;
                    }else{
                        uint4 z=c0+r<s.n?*reinterpret_cast<device const uint4*>(b+(c0+r)*s.k+kk+c):uint4(0);
                        *reinterpret_cast<threadgroup uint4*>(bv+r*LD+c)=z;
                    }
                }
            }
        }else{
        for(uint i=tid;i<BM*BK/4;i+=THREADS){
            uint r=i/(BK/4),c=(i%(BK/4))*4;
            ushort4 z=0;
            if(r0+r<s.m){
                if(kk+c+3<s.k)z=*reinterpret_cast<device const ushort4*>(a+(r0+r)*s.k+kk+c);
                else for(uint j=0;j<4;j++)if(kk+c+j<s.k)z[j]=a[(r0+r)*s.k+kk+c+j];
            }
            if constexpr(B)*reinterpret_cast<threadgroup float4*>(av+r*LD+c)=as_type<float4>(uint4(z)<<16);
            else *reinterpret_cast<threadgroup half4*>(av+r*LD+c)=as_type<half4>(z);
        }
        for(uint i=tid;i<BN*BK/4;i+=THREADS){
            uint r=i/(BK/4),c=(i%(BK/4))*4;
            if constexpr(Q4) {
                half4 z=0;
                if(c0+r<s.n) {
                    uint row=c0+r,col=kk+c;
                    ushort code=*reinterpret_cast<device const ushort*>(reinterpret_cast<device const uchar*>(b)+(row*s.k+col)/2);
                    float4 q=float4(uint4(code,code>>4,code>>8,code>>12)&15u);
                    uint group=row*(s.k/64)+col/64;
                    z=half4(q*float(scales[group])+float(offsets[group]));
                }
                *reinterpret_cast<threadgroup half4*>(bv+r*LD+c)=z;
            } else if constexpr(Q) {
                half4 z=0;
                if(c0+r<s.n) {
                    uint row=c0+r,col=kk+c;
                    char4 q=*reinterpret_cast<device const char4*>(reinterpret_cast<device const char*>(b)+row*s.k+col);
                    z=half4(float4(q)*float(scales[row*(s.k/64)+col/64]));
                }
                *reinterpret_cast<threadgroup half4*>(bv+r*LD+c)=z;
            } else {
            ushort4 z=0;
            if(c0+r<s.n){
                if(kk+c+3<s.k)z=*reinterpret_cast<device const ushort4*>(b+(c0+r)*s.k+kk+c);
                else for(uint j=0;j<4;j++)if(kk+c+j<s.k)z[j]=b[(c0+r)*s.k+kk+c+j];
            }
            if constexpr(B)*reinterpret_cast<threadgroup float4*>(bv+r*LD+c)=as_type<float4>(uint4(z)<<16);
            else *reinterpret_cast<threadgroup half4*>(bv+r*LD+c)=as_type<half4>(z);
            }
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint k=0;k<BK;k+=8){
            simdgroup_matrix<T,8,8> aa[RM],bb[RN];
            #pragma clang loop unroll(full)
            for(uint i=0;i<RM;i++){if constexpr(MatrixLoad){simdgroup_load(aa[i],av+(sg/SN+i*SM)*8*LD+k,LD);}else{aa[i].thread_elements()[0]=av[(rm+i*SM*8)*LD+k+fn];aa[i].thread_elements()[1]=av[(rm+i*SM*8)*LD+k+fn+1];}}
            #pragma clang loop unroll(full)
            for(uint j=0;j<RN;j++){if constexpr(MatrixLoad){simdgroup_load(bb[j],bv+(sg%SN+j*SN)*8*LD+k,LD,ulong2(0),true);}else{bb[j].thread_elements()[0]=bv[(cn+j*SN*8)*LD+k+fm];bb[j].thread_elements()[1]=bv[(cn+j*SN*8+1)*LD+k+fm];}}
            #pragma clang loop unroll(full)
            for(uint i=0;i<RM;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<RN;j++)simdgroup_multiply_accumulate(acc[i][j],aa[i],bb[j],acc[i][j]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<RM;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<RN;j++){
            uint r=r0+rm+i*SM*8,c=c0+cn+j*SN*8;
            if(r<s.m&&c<s.n){ushort z=encode<B>(acc[i][j].thread_elements()[0]);if constexpr(Residual)out[r*s.n+c]=to_bf(bf(out[r*s.n+c])+br(bf(mod[2*s.n+c])*br(clamp(float(as_type<half>(z)),-65504.f,65504.f))));else out[HeadMajor?((c/128)*s.m+(row_map?row_map[r]:r))*128+c%128:r*s.n+c]=Gelu?lut[z]:z;}
            if(r<s.m&&c+1<s.n){ushort z=encode<B>(acc[i][j].thread_elements()[1]);if constexpr(Residual)out[r*s.n+c+1]=to_bf(bf(out[r*s.n+c+1])+br(bf(mod[2*s.n+c+1])*br(clamp(float(as_type<half>(z)),-65504.f,65504.f))));else out[HeadMajor?(((c+1)/128)*s.m+(row_map?row_map[r]:r))*128+(c+1)%128:r*s.n+c+1]=Gelu?lut[z]:z;}
        }
    }
}
#define GEMM(NAME,T,B) \
kernel void NAME(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],constant GemmShape& s [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
threadgroup T av[64*40],bv[64*40];gemm_impl<T,B>(a,b,out,s,g,tid,sg,lane,av,bv);}
GEMM(gemm_half,half,false)
GEMM(gemm_bf,float,true)
// Same FP32 reduction order, different tile loading and synchronization.
#define TUNED(NAME,BK,WIDE,PING) \
kernel void NAME(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],constant GemmShape& s [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
threadgroup half av[(PING?2:1)*64*(BK+8)],bv[(PING?2:1)*64*(BK+8)];gemm_impl<half,false,false,BK,WIDE,PING>(a,b,out,s,g,tid,sg,lane,av,bv);}
TUNED(gemm_half_wide32,32,true,false)
TUNED(gemm_half_ping32,32,true,true)
TUNED(gemm_half_ping16,16,true,true)
TUNED(gemm_half_wide64,64,true,false)
// Shape experiments: same 8-wide reduction and fragment mapping, different
// threadgroup tile geometry. Each SIMD group retains a 32x32 output tile.
#define TILE(NAME,SM,SN) \
kernel void NAME(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],constant GemmShape& s [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
threadgroup half av[SM*32*40],bv[SN*32*40];gemm_impl<half,false,false,32,true,false,false,false,false,false,SM,SN>(a,b,out,s,g,tid,sg,lane,av,bv);}
TILE(gemm_tile_32x64,1,2)
TILE(gemm_tile_64x32,2,1)
TILE(gemm_tile_64x128,2,4)
TILE(gemm_tile_128x64,4,2)
kernel void gemm_half_gelu(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[64*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,true>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}
kernel void gemm_half_residual(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[64*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,false,false,true>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}
kernel void gemm_half_head_major(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],constant GemmShape& s [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[64*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,false,false,false,true>(a,b,out,s,g,tid,sg,lane,av,bv);
}
kernel void gemm_half_head_spatial(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const uint* row_map [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[64*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,false,false,false,true>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,nullptr,row_map);
}
kernel void gemm_half_head_large(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const uint* map [[buffer(3)]],constant GemmShape& s [[buffer(4)]],constant uint& spatial [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[128*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,false,false,false,true,4,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,nullptr,spatial?map:nullptr);
}
// Three projections share one input tile. Each SIMD group retains
// the reference 32x32 accumulator and 8-wide FP32 reduction order.
template<uint SN>
inline void qkv_impl(device const ushort* a,device const ushort* wq,device const ushort* wk,device const ushort* wv,device ushort* q,device ushort* k,device ushort* v,device const uint* map,constant uint2& shape,uint2 g,uint tid,uint sg,uint lane,threadgroup half* av,threadgroup half* bv){
    constexpr uint BM=64,BN=SN*32,BK=32,LD=40,SG=2*SN,THREADS=3*SG*32;
    uint m=shape.x, gx=2048/BN,gy=(m+BM-1)/BM;
    uint stripe=g.y/4*4,height=min(4u,gy-stripe),idx=(g.y-stripe)*gx+g.x;
    g=uint2(idx/height,stripe+idx%height);
    uint r0=g.y*BM,c0=g.x*BN;
    uint branch=sg/SG,local=sg%SG;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    uint rm=(local/SN)*8+fm,cn=(local%SN)*8+fn;
    simdgroup_matrix<float,8,8> acc[4][4];
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++)for(uint j=0;j<4;j++){acc[i][j].thread_elements()[0]=0.f;acc[i][j].thread_elements()[1]=0.f;}
    for(uint kk=0;kk<2048;kk+=BK){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<BM*BK/8;i+=THREADS){
            uint r=i/4,c=i%4*8;
            uint4 z=r0+r<m?*reinterpret_cast<device const uint4*>(a+(r0+r)*2048+kk+c):uint4(0);
            *reinterpret_cast<threadgroup uint4*>(av+r*LD+c)=z;
        }
        for(uint i=tid;i<3*BN*BK/8;i+=THREADS){
            uint p=i/(BN*4),r=(i/4)%BN,c=i%4*8;
            device const ushort* w=p==0?wq:(p==1?wk:wv);
            *reinterpret_cast<threadgroup uint4*>(bv+(p*BN+r)*LD+c)=*reinterpret_cast<device const uint4*>(w+(c0+r)*2048+kk+c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half* b=bv+branch*BN*LD;
        #pragma clang loop unroll(full)
        for(uint z=0;z<BK;z+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){aa[i].thread_elements()[0]=av[(rm+i*16)*LD+z+fn];aa[i].thread_elements()[1]=av[(rm+i*16)*LD+z+fn+1];}
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){bb[j].thread_elements()[0]=b[(cn+j*SN*8)*LD+z+fm];bb[j].thread_elements()[1]=b[(cn+j*SN*8+1)*LD+z+fm];}
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++)for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(acc[i][j],aa[i],bb[j],acc[i][j]);
        }
    }
    device ushort* out=branch==0?q:(branch==1?k:v);
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++)for(uint j=0;j<4;j++){
        uint r=r0+rm+i*16,c=c0+cn+j*SN*8;
        if(r<m){
            uint t=shape.y?map[r]:r;
            uint ix=((c/128)*m+t)*128+c%128;
            out[ix]=as_type<ushort>(half(acc[i][j].thread_elements()[0]));
            out[ix+1]=as_type<ushort>(half(acc[i][j].thread_elements()[1]));
        }
    }
}
#define QKV(NAME,SN) \
kernel void NAME(device const ushort* a [[buffer(0)]],device const ushort* wq [[buffer(1)]],device const ushort* wk [[buffer(2)]],device const ushort* wv [[buffer(3)]],device ushort* q [[buffer(4)]],device ushort* k [[buffer(5)]],device ushort* v [[buffer(6)]],device const uint* map [[buffer(7)]],constant uint2& shape [[buffer(8)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
    threadgroup half av[64*40],bv[3*SN*32*40];qkv_impl<SN>(a,wq,wk,wv,q,k,v,map,shape,g,tid,sg,lane,av,bv);}
QKV(gemm_qkv_64,2)
QKV(gemm_qkv_32,1)
// Large-token MLP tiles, preserving the exact epilogue rounding.
kernel void gemm_half_gelu_large(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[128*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,true,false,false,false,4,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}
kernel void gemm_half_residual_large(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half av[128*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,false,false,true,false,4,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}
kernel void gemm_half_gelu_wide(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[64*40],bv[128*40];
    gemm_impl<half,false,false,32,true,false,true,false,false,false,2,4>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}
kernel void gemm_half_residual_wide(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half av[64*40],bv[128*40];
    gemm_impl<half,false,false,32,true,false,false,false,true,false,2,4>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}
// Sample the preceding step's GELU output, without changing its computation.
// Threads read contiguous channels; each channel accumulates independently.
kernel void mlp_channel_energy(device const half* a [[buffer(0)]],device float* scores [[buffer(1)]],constant uint& rows [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(i>=8192)return;
    float sum=0.f;
    for(uint r=0;r<rows;r+=16){float v=float(a[r*8192+i]);sum=fma(v,v,sum);}
    scores[i]+=sum;
}
// Compact corresponding axes together; no unneeded first-projection
// neurons are calculated. count is a multiple of 64.
kernel void mlp_compact_up(device const ushort* src [[buffer(0)]],device ushort* dst [[buffer(1)]],device const uint* order [[buffer(2)]],constant uint& count [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i>=count*2048/8)return;
    uint r=i/(2048/8),c=i%(2048/8);
    reinterpret_cast<device uint4*>(dst)[i]=reinterpret_cast<device const uint4*>(src)[order[r]*(2048/8)+c];
}
kernel void mlp_compact_down(device const ushort* src [[buffer(0)]],device ushort* dst [[buffer(1)]],device const uint* order [[buffer(2)]],constant uint& count [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i>=2048*count)return;
    dst[i]=src[(i/count)*8192+order[i%count]];
}
// Each workgroup sums the squared GELU activations of one 32-channel
// tile across the same rows used by the downstream matrix multiply.
kernel void mlp_tile_energy(device const half* a [[buffer(0)]],device float* energy [[buffer(1)]],constant uint2& shape [[buffer(2)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    uint rows=shape.x,tile=shape.y;
    float v=0;
    for(uint i=tid;i<tile*8;i+=128){
        uint r=g.y*tile+i/8,c=g.x*32+(i%8)*4;
        if(r<rows){
            float4 x=float4(*reinterpret_cast<device const half4*>(a+r*8192+c));
            v+=dot(x,x);
        }
    }
    threadgroup float part[4];
    v=simd_sum(v);if(lane==0)part[sg]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0)energy[g.y*256+g.x]=part[0]+part[1]+part[2]+part[3];
}
// A fixed energy budget per row tile, not an image-error bound.
// Each lane owns one 32-channel group; threshold selection is GPU-only.
kernel void mlp_tile_select(device const float* energy [[buffer(0)]],device uchar* mask [[buffer(1)]],device atomic_uint* stats [[buffer(2)]],constant float& budget [[buffer(3)]],constant uint& block [[buffer(4)]],uint g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float part[8],total,hi,lo;
    float v=energy[g*256+tid];
    float sum=simd_sum(v);
    if(lane==0)part[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){total=0;for(uint i=0;i<8;i++)total+=part[i];lo=0;hi=total;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint it=0;it<16;it++){
        float cut=(lo+hi)*0.5f;
        float s=simd_sum(v<cut?v:0.f);
        if(lane==0)part[sg]=s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid==0){float drop=0;for(uint i=0;i<8;i++)drop+=part[i];if(drop<=budget*total)lo=cut;else hi=cut;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool drop=(v==0.f||v<lo)&&isfinite(total);
    mask[g*256+tid]=uchar(!drop);
    uint count=simd_sum(uint(drop));
    float omitted=simd_sum(drop?v:0.f);
    if(lane==0){part[sg]=omitted;atomic_fetch_add_explicit(stats+block*3,count,memory_order_relaxed);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){
        float z=0;for(uint i=0;i<8;i++)z+=part[i];
        atomic_fetch_add_explicit(stats+block*3+1,256,memory_order_relaxed);
        atomic_fetch_max_explicit(stats+block*3+2,as_type<uint>(z/max(total,1e-30f)),memory_order_relaxed);
    }
}
kernel void gemm_half_residual_sparse128(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],device const uchar* mask [[buffer(4)]],constant GemmShape& s [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[128*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,false,false,true,false,4,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod,nullptr,mask);
}
kernel void gemm_half_residual_sparse64(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],device const uchar* mask [[buffer(4)]],constant GemmShape& s [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[64*40],bv[128*40];
    gemm_impl<half,false,false,32,true,false,false,false,true,false,2,4>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod,nullptr,mask);
}
// Symmetric group-64 W8A16: compress once, expand only the current tile.
kernel void quantize_i8(device const ushort* w [[buffer(0)]],device char* q [[buffer(1)]],
    device half* scales [[buffer(2)]],uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint i=g*64+lane*2;
    float a=float(half(bf(w[i]))),b=float(half(bf(w[i+1])));
    float maxv=simd_max(max(abs(a),abs(b)));
    half hs=half(maxv/127.f);
    float scale=float(hs);
    if(lane==0)scales[g]=hs;
    if(scale==0.f){q[i]=0;q[i+1]=0;}
    else {q[i]=char(clamp(rint(a/scale),-127.f,127.f));q[i+1]=char(clamp(rint(b/scale),-127.f,127.f));}
}
kernel void gemm_i8(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],
    device ushort* out [[buffer(2)]],device const half* scales [[buffer(3)]],constant GemmShape& s [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half av[64*40],bv[64*40];
    gemm_impl<half,false,true>(a,b,out,s,g,tid,sg,lane,av,bv,scales);
}
// Group-64 affine INT4. Two unsigned codes per byte; two FP16 parameters per group.
kernel void quantize_i4(device const ushort* w [[buffer(0)]],device uchar* q [[buffer(1)]],
    device half* scales [[buffer(2)]],device half* offsets [[buffer(3)]],
    uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint i=g*64+lane*2;
    float a=float(half(bf(w[i]))),b=float(half(bf(w[i+1])));
    float lo=simd_min(min(a,b)),hi=simd_max(max(a,b));
    half hs=half((hi-lo)/15.f),ho=half(lo);
    float scale=float(hs),offset=float(ho);
    if(lane==0){scales[g]=hs;offsets[g]=ho;}
    uint qa=0,qb=0;
    if(scale>0.f){qa=uint(clamp(rint((a-offset)/scale),0.f,15.f));qb=uint(clamp(rint((b-offset)/scale),0.f,15.f));}
    q[i/2]=uchar(qa|(qb<<4));
}
kernel void gemm_i4(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],
    device ushort* out [[buffer(2)]],device const half* scales [[buffer(3)]],device const half* offsets [[buffer(4)]],constant GemmShape& s [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half av[64*40],bv[64*40];
    gemm_impl<half,false,false,32,false,false,false,true>(a,b,out,s,g,tid,sg,lane,av,bv,scales,nullptr,offsets);
}
kernel void gemm_i4_wide(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],
    device ushort* out [[buffer(2)]],device const half* scales [[buffer(3)]],device const half* offsets [[buffer(4)]],constant GemmShape& s [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half av[64*40],bv[64*40];
    gemm_impl<half,false,false,32,true,false,false,true>(a,b,out,s,g,tid,sg,lane,av,bv,scales,nullptr,offsets);
}
kernel void gemm_i8_wide(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],
    device ushort* out [[buffer(2)]],device const half* scales [[buffer(3)]],constant GemmShape& s [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half av[64*40],bv[64*40];
    gemm_impl<half,false,true,32,true,false>(a,b,out,s,g,tid,sg,lane,av,bv,scales);
}
// Fused W4/W8A16 MLP. Same FP32 accumulation and rounded FP16 epilogues
// as dense GEMM; unpack into the current shared-memory tile only.
#define QUANT_EPILOGUE(NAME,Q,Q4,GELU,RES,SM) \
kernel void NAME(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const half* scales [[buffer(3)]],device const half* offsets [[buffer(4)]],device const ushort* epilogue [[buffer(5)]],constant GemmShape& s [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half av[SM*32*40],bv[64*40]; \
    gemm_impl<half,false,Q,32,true,false,GELU,Q4,RES,false,SM,2>(a,b,out,s,g,tid,sg,lane,av,bv,scales,GELU?epilogue:nullptr,offsets,RES?epilogue:nullptr); \
}
QUANT_EPILOGUE(gemm_i8_gelu,true,false,true,false,2)
QUANT_EPILOGUE(gemm_i8_gelu_large,true,false,true,false,4)
QUANT_EPILOGUE(gemm_i8_residual,true,false,false,true,2)
QUANT_EPILOGUE(gemm_i8_residual_large,true,false,false,true,4)
QUANT_EPILOGUE(gemm_i4_gelu,false,true,true,false,2)
QUANT_EPILOGUE(gemm_i4_gelu_large,false,true,true,false,4)
QUANT_EPILOGUE(gemm_i4_residual,false,true,false,true,2)
QUANT_EPILOGUE(gemm_i4_residual_large,false,true,false,true,4)
#undef QUANT_EPILOGUE
// Group-aligned K=64 and wide N tile variants; identical reduction order.
#define QUANT_TILE(NAME,Q,Q4,GELU,RES,BK,SM,SN) \
kernel void NAME(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const half* scales [[buffer(3)]],device const half* offsets [[buffer(4)]],device const ushort* epilogue [[buffer(5)]],constant GemmShape& s [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half av[SM*32*(BK+8)],bv[SN*32*(BK+8)]; \
    gemm_impl<half,false,Q,BK,true,false,GELU,Q4,RES,false,SM,SN>(a,b,out,s,g,tid,sg,lane,av,bv,scales,GELU?epilogue:nullptr,offsets,RES?epilogue:nullptr); \
}
QUANT_TILE(gemm_i8_gelu_k64,true,false,true,false,64,4,2)
QUANT_TILE(gemm_i8_gelu_wide,true,false,true,false,32,2,4)
QUANT_TILE(gemm_i8_residual_k64,true,false,false,true,64,4,2)
QUANT_TILE(gemm_i8_residual_wide,true,false,false,true,32,2,4)
QUANT_TILE(gemm_i4_gelu_k64,false,true,true,false,64,4,2)
QUANT_TILE(gemm_i4_gelu_wide,false,true,true,false,32,2,4)
QUANT_TILE(gemm_i4_residual_k64,false,true,false,true,64,4,2)
QUANT_TILE(gemm_i4_residual_wide,false,true,false,true,32,2,4)
#undef QUANT_TILE
#if defined(ANIMA_QUANT_PROJECTION_BENCH)
// Avoid converting integer codes and FP16 scale to FP32 before multiplying.
#define QUANT_HALF(NAME,Q,Q4,GELU,RES,SM) \
kernel void NAME(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const half* scales [[buffer(3)]],device const half* offsets [[buffer(4)]],device const ushort* epilogue [[buffer(5)]],constant GemmShape& s [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half av[SM*32*40],bv[64*40]; \
    gemm_impl<half,false,Q,32,true,false,GELU,Q4,RES,false,SM,2,4,4,false,true>(a,b,out,s,g,tid,sg,lane,av,bv,scales,GELU?epilogue:nullptr,offsets,RES?epilogue:nullptr); \
}
QUANT_HALF(gemm_i8_gelu_half,true,false,true,false,2)
QUANT_HALF(gemm_i8_gelu_half_large,true,false,true,false,4)
QUANT_HALF(gemm_i8_residual_half,true,false,false,true,2)
QUANT_HALF(gemm_i8_residual_half_large,true,false,false,true,4)
QUANT_HALF(gemm_i4_gelu_half,false,true,true,false,2)
QUANT_HALF(gemm_i4_gelu_half_large,false,true,true,false,4)
QUANT_HALF(gemm_i4_residual_half,false,true,false,true,2)
QUANT_HALF(gemm_i4_residual_half_large,false,true,false,true,4)
#undef QUANT_HALF
// Alternate shared-memory banks to remove one barrier per reduction tile.
// Matrix-load variant uses the hardware fragment loader instead of scalar loads.
#define QUANT_PIPE(NAME,Q,Q4,GELU,RES,SM,BK,PING,LOAD) \
kernel void NAME(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const half* scales [[buffer(3)]],device const half* offsets [[buffer(4)]],device const ushort* epilogue [[buffer(5)]],constant GemmShape& s [[buffer(6)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup half av[(PING?2:1)*SM*32*(BK+8)],bv[(PING?2:1)*64*(BK+8)]; \
    gemm_impl<half,false,Q,BK,true,PING,GELU,Q4,RES,false,SM,2,4,4,LOAD,false>(a,b,out,s,g,tid,sg,lane,av,bv,scales,GELU?epilogue:nullptr,offsets,RES?epilogue:nullptr); \
}
QUANT_PIPE(gemm_i8_gelu_ping16,true,false,true,false,2,16,true,false)
QUANT_PIPE(gemm_i8_gelu_ping32,true,false,true,false,2,32,true,false)
QUANT_PIPE(gemm_i8_gelu_matrix,true,false,true,false,2,32,false,true)
QUANT_PIPE(gemm_i8_gelu_ping16_large,true,false,true,false,4,16,true,false)
QUANT_PIPE(gemm_i8_gelu_ping32_large,true,false,true,false,4,32,true,false)
QUANT_PIPE(gemm_i8_gelu_matrix_large,true,false,true,false,4,32,false,true)
QUANT_PIPE(gemm_i8_residual_ping16,true,false,false,true,2,16,true,false)
QUANT_PIPE(gemm_i8_residual_ping32,true,false,false,true,2,32,true,false)
QUANT_PIPE(gemm_i8_residual_matrix,true,false,false,true,2,32,false,true)
QUANT_PIPE(gemm_i8_residual_ping16_large,true,false,false,true,4,16,true,false)
QUANT_PIPE(gemm_i8_residual_ping32_large,true,false,false,true,4,32,true,false)
QUANT_PIPE(gemm_i8_residual_matrix_large,true,false,false,true,4,32,false,true)
QUANT_PIPE(gemm_i4_gelu_ping16,false,true,true,false,2,16,true,false)
QUANT_PIPE(gemm_i4_gelu_ping32,false,true,true,false,2,32,true,false)
QUANT_PIPE(gemm_i4_gelu_matrix,false,true,true,false,2,32,false,true)
QUANT_PIPE(gemm_i4_gelu_ping16_large,false,true,true,false,4,16,true,false)
QUANT_PIPE(gemm_i4_gelu_ping32_large,false,true,true,false,4,32,true,false)
QUANT_PIPE(gemm_i4_gelu_matrix_large,false,true,true,false,4,32,false,true)
QUANT_PIPE(gemm_i4_residual_ping16,false,true,false,true,2,16,true,false)
QUANT_PIPE(gemm_i4_residual_ping32,false,true,false,true,2,32,true,false)
QUANT_PIPE(gemm_i4_residual_matrix,false,true,false,true,2,32,false,true)
QUANT_PIPE(gemm_i4_residual_ping16_large,false,true,false,true,4,16,true,false)
QUANT_PIPE(gemm_i4_residual_ping32_large,false,true,false,true,4,32,true,false)
QUANT_PIPE(gemm_i4_residual_matrix_large,false,true,false,true,4,32,false,true)
#undef QUANT_PIPE
#endif
// Expand one projection into a reusable FP16 buffer. Each group of eight
// consecutive weights shares one group-64 scale. Match fused unpack rounding.
kernel void unpack_i8(device const char* q [[buffer(0)]],device const half* scales [[buffer(1)]],device half* out [[buffer(2)]],constant uint& count [[buffer(3)]],uint i [[thread_position_in_grid]]) {
    if(i>=count/8)return;
    float sc=float(scales[i/8]);
    device const char4* p=reinterpret_cast<device const char4*>(q)+i*2;
    device half4* dst=reinterpret_cast<device half4*>(out)+i*2;
    dst[0]=half4(float4(p[0])*sc);dst[1]=half4(float4(p[1])*sc);
}
kernel void unpack_i4(device const uint* q [[buffer(0)]],device const half* scales [[buffer(1)]],device const half* offsets [[buffer(2)]],device half* out [[buffer(3)]],constant uint& count [[buffer(4)]],uint i [[thread_position_in_grid]]) {
    if(i>=count/8)return;
    uint code=q[i];float sc=float(scales[i/8]),off=float(offsets[i/8]);
    device half4* dst=reinterpret_cast<device half4*>(out)+i*2;
    dst[0]=half4(float4(uint4(code,code>>4,code>>8,code>>12)&15u)*sc+off);
    dst[1]=half4(float4(uint4(code>>16,code>>20,code>>24,code>>28)&15u)*sc+off);
}
// Small vector projection for AdaLN/time embedding. FP32 dot product, BF16 output.
kernel void gemv_bf(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],constant GemmShape& s [[buffer(3)]],uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    float z=0;for(uint i=lane;i<s.k;i+=32)z+=bf(a[i])*bf(b[row*s.k+i]);z=simd_sum(z);if(lane==0)out[row]=to_bf(z);
}
struct NormShape{uint rows,cols;};
kernel void layer_mod(device const ushort* x [[buffer(0)]],device const ushort* mod [[buffer(1)]],device ushort* y [[buffer(2)]],constant NormShape& s [[buffer(3)]],constant uint& half_out [[buffer(4)]],uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float sums[8],sq[8],mu,inv;
    float a=0,b=0;for(uint i=tid;i<s.cols;i+=256){float v=bf(x[row*s.cols+i]);a+=v;b+=v*v;}
    a=simd_sum(a);b=simd_sum(b);if(lane==0){sums[sg]=a;sq[sg]=b;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float m=0,v=0;for(uint i=0;i<8;i++){m+=sums[i];v+=sq[i];}mu=m/float(s.cols);inv=rsqrt(max(0.f,v/float(s.cols)-mu*mu)+1e-6f);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<s.cols;i+=256){
        float v=br((bf(x[row*s.cols+i])-mu)*inv);
        v=br(br(v*br(1.f+bf(mod[s.cols+i])))+bf(mod[i]));
        y[row*s.cols+i]=half_out?as_type<ushort>(half(v)):to_bf(v);
    }
}
kernel void residual(device ushort* x [[buffer(0)]],device const half* y [[buffer(1)]],device const ushort* mod [[buffer(2)]],constant NormShape& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i<s.rows*s.cols)x[i]=to_bf(bf(x[i])+br(bf(mod[2*s.cols+i%s.cols])*br(clamp(float(y[i]),-65504.f,65504.f))));
}
kernel void add_bf(device ushort* x [[buffer(0)]],device const ushort* y [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n)x[i]=to_bf(bf(x[i])+bf(y[i]));}
kernel void silu_bf(device ushort* x [[buffer(0)]],constant uint& n [[buffer(1)]],uint i [[thread_position_in_grid]]){if(i<n){float z=bf(x[i]);x[i]=to_bf(z*br(1.f/(1.f+exp(-z))));}}
kernel void gelu_half(device half* x [[buffer(0)]],device const half* table [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n)x[i]=table[as_type<ushort>(x[i])];}
kernel void rms_bf(device const ushort* x [[buffer(0)]],device const ushort* w [[buffer(1)]],device ushort* y [[buffer(2)]],constant uint& n [[buffer(3)]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float sums[8],inv;float s=0;for(uint i=tid;i<n;i+=256){float z=bf(x[i]);s+=z*z;}s=simd_sum(s);if(lane==0)sums[sg]=s;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float z=0;for(uint i=0;i<8;i++)z+=sums[i];inv=rsqrt(z/float(n)+1e-6f);}
    threadgroup_barrier(mem_flags::mem_threadgroup);for(uint i=tid;i<n;i+=256)y[i]=to_bf(bf(x[i])*inv*bf(w[i]));
}
kernel void cast_bf_half(device const ushort* x [[buffer(0)]],device half* y [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n)y[i]=half(bf(x[i]));}
kernel void norm_heads(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device const float* cs [[buffer(2)]],device const float* sn [[buffer(3)]],device half* y [[buffer(4)]],constant AttnShape& s [[buffer(5)]],constant uint& rotate [[buffer(6)]],uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint t=g/s.heads,h=g%s.heads,base=g*128,dst=(h*s.tokens+t)*128;
    float sum=0;for(uint i=lane;i<128;i+=32){float z=float(x[base+i]);sum+=z*z;}float inv=rsqrt(simd_sum(sum)/128.f+1e-6f);
    for(uint i=lane;i<64;i+=32){
      float a=float(half(float(x[base+i])*inv*float(w[i]))),b=float(half(float(x[base+i+64])*inv*float(w[i+64])));
      if(rotate){float c=cs[t*64+i],s0=sn[t*64+i];volatile float ac=a*c,bs=b*s0,as0=a*s0,bc=b*c;y[dst+i]=half(ac-bs);y[dst+i+64]=half(as0+bc);}
      else{y[dst+i]=half(a);y[dst+i+64]=half(b);}
    }
}
kernel void norm_heads_spatial(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device const float* cs [[buffer(2)]],device const float* sn [[buffer(3)]],device half* y [[buffer(4)]],device const uint* row_map [[buffer(5)]],constant AttnShape& s [[buffer(6)]],constant uint& rotate [[buffer(7)]],uint g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint t=g/s.heads,h=g%s.heads,base=g*128,dst=(h*s.tokens+row_map[t])*128;
    float sum=0;for(uint i=lane;i<128;i+=32){float z=float(x[base+i]);sum+=z*z;}float inv=rsqrt(simd_sum(sum)/128.f+1e-6f);
    for(uint i=lane;i<64;i+=32){
      float a=float(half(float(x[base+i])*inv*float(w[i]))),b=float(half(float(x[base+i+64])*inv*float(w[i+64])));
      if(rotate){float c=cs[t*64+i],s0=sn[t*64+i];volatile float ac=a*c,bs=b*s0,as0=a*s0,bc=b*c;y[dst+i]=half(ac-bs);y[dst+i+64]=half(as0+bc);}
      else{y[dst+i]=half(a);y[dst+i+64]=half(b);}
    }
}
// Each SIMD group owns the complete head, so read/reduce then write
// the same four lane-owned elements. No cross-group aliasing.
kernel void qk_norm_inplace(device half* q [[buffer(0)]],device half* k [[buffer(1)]],device const half* nq [[buffer(2)]],device const half* nk [[buffer(3)]],device const float* cs [[buffer(4)]],device const float* sn [[buffer(5)]],device const uint* inverse [[buffer(6)]],constant uint2& shape [[buffer(7)]],uint2 g [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint m=shape.x,t=g.x%m,h=g.x/m,base=(h*m+t)*128;
    uint pos=shape.y?inverse[t]:t;
    device half* x=g.y==0?q:k;
    device const half* w=g.y==0?nq:nk;
    float sum=0;for(uint i=lane;i<128;i+=32){float z=float(x[base+i]);sum+=z*z;}
    float inv=rsqrt(simd_sum(sum)/128.f+1e-6f);
    for(uint i=lane;i<64;i+=32){
        float a=float(half(float(x[base+i])*inv*float(w[i]))),b=float(half(float(x[base+i+64])*inv*float(w[i+64])));
        float c=cs[pos*64+i],s0=sn[pos*64+i];volatile float ac=a*c,bs=b*s0,as0=a*s0,bc=b*c;
        x[base+i]=half(ac-bs);x[base+i+64]=half(as0+bc);
    }
}
kernel void heads_layout(device const half* x [[buffer(0)]],device half* y [[buffer(1)]],constant AttnShape& s [[buffer(2)]],constant uint& reverse [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i>=s.tokens*s.heads*128)return;uint d=i%128,h=(i/128)%s.heads,t=i/(128*s.heads),j=(h*s.tokens+t)*128+d;if(reverse)y[i]=x[j];else y[j]=x[i];
}

// Latents are NCHW FP32; patch projection expects BF16 (c,py,px), 68 columns.
struct ImageShape{uint h,w;};
kernel void patchify(device const float* x [[buffer(0)]],device ushort* y [[buffer(1)]],constant ImageShape& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint m=s.h*s.w/4;if(i>=m*68)return;uint t=i/68,k=i%68,c=k/4;
    if(c>=16){y[i]=0;return;}uint yy=(t/(s.w/2))*2+(k%4)/2,xx=(t%(s.w/2))*2+k%2;
    y[i]=to_bf(x[(c*s.h+yy)*s.w+xx]);
}
// Output patches are (py,px,c); preserve FP32 Euler latent state.
kernel void euler_update(device float* x [[buffer(0)]],device const ushort* v [[buffer(1)]],constant ImageShape& s [[buffer(2)]],constant float& dt [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i>=16*s.h*s.w)return;uint c=i/(s.h*s.w),yy=(i/s.w)%s.h,xx=i%s.w;
    uint t=(yy/2)*(s.w/2)+xx/2,k=((yy%2)*2+xx%2)*16+c;
    volatile float dv=dt*bf(v[t*64+k]);x[i]=x[i]+dv;
}
kernel void compact_heads(device const half* x [[buffer(0)]],device half* y [[buffer(1)]],constant AttnShape& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(i>=s.heads*s.keys*128)return;
    uint head=i/(s.heads*128),j=i%(s.heads*128);
    y[i]=x[head*s.tokens*128+j];
}

// Native NAG: reuse the positive query, then cap the extrapolated vector's
// L1 norm before blending. FP32 reduction, one FP16 output rounding.
kernel void nag_blend(device half* pos [[buffer(0)]],device const half* neg [[buffer(1)]],constant uint* params [[buffer(2)]],uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
    float scale=as_type<float>(params[0]),tau=as_type<float>(params[1]),alpha=as_type<float>(params[2]);
    threadgroup float ps[256],ts[256];
    float a[8],b[8],sp=0,st=0;
    for(uint j=0;j<8;j++){uint i=row*2048+j*256+lane;a[j]=float(pos[i]);b[j]=a[j]+scale*(a[j]-float(neg[i]));sp+=abs(a[j]);st+=abs(b[j]);}
    ps[lane]=sp;ts[lane]=st;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint stride=128;stride>0;stride/=2){if(lane<stride){ps[lane]+=ps[lane+stride];ts[lane]+=ts[lane+stride];}threadgroup_barrier(mem_flags::mem_threadgroup);}
    float cap=min(1.f,tau*max(ps[0],1e-6f)/max(ts[0],1e-6f));
    for(uint j=0;j<8;j++)pos[row*2048+j*256+lane]=half((1.f-alpha)*a[j]+alpha*b[j]*cap);
}

// Each group folds a 16x16 weight tile; rank slices are shared between
// output columns/rows. No full-size delta matrix or second model copy.
inline void lora_store_checked(device ushort* w,uint ix,float value,bool fp16,device atomic_uint* bad){
    ushort z=to_bf(value);
    ushort result=fp16?as_type<ushort>(half(bf(z))):z;
    w[ix]=result;
    uint exponent=fp16?0x7c00u:0x7f80u;
    if((result&exponent)==exponent)atomic_fetch_or_explicit(bad,1u,memory_order_relaxed);
}
kernel void lora_fold(device ushort* w [[buffer(0)]],device const float* down [[buffer(1)]],device const float* up [[buffer(2)]],device atomic_uint* bad [[buffer(3)]],constant uint* p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    uint r=g.y*16+tid/16,c=g.x*16+tid%16;
    uint n=p[0],k=p[1],rank=p[2];float sum=0.f;
    threadgroup float a[16][16],b[16][16];
    for(uint t=0;t<rank;t+=16){
        uint u=t+tid/16,v=t+tid%16;
        a[tid/16][tid%16]=(u<rank&&c<k)?down[u*k+c]:0.f;
        b[tid/16][tid%16]=(r<n&&v<rank)?up[r*rank+v]:0.f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<16;j++)sum=fma(b[tid/16][j],a[j][tid%16],sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(r<n&&c<k){
        uint ix=r*k+c;lora_store_checked(w,ix,bf(w[ix])+as_type<float>(p[3])*sum,p[4],bad);
    }
}

// Independent ER-SDE latent update. History is unpatchified FP32.
kernel void er_sde_update(device float* x [[buffer(0)]],device const ushort* v [[buffer(1)]],device float* old [[buffer(2)]],device float* old_d [[buffer(3)]],device const float* noise [[buffer(4)]],constant ImageShape& s [[buffer(5)]],constant float* p [[buffer(6)]],constant uint& stage [[buffer(7)]],uint i [[thread_position_in_grid]]){
    if(i>=16*s.h*s.w)return;
    uint c=i/(s.h*s.w),yy=(i/s.w)%s.h,xx=i%s.w;
    uint t=(yy/2)*(s.w/2)+xx/2,k=((yy%2)*2+xx%2)*16+c;
    float den=x[i]-p[0]*bf(v[t*64+k]);
    float result=p[1]*x[i]+p[2]*den;
    if(stage>=2&&p[3]!=0.f){
        float d=(den-old[i])*p[3];
        result+=p[4]*d;
        if(stage>=3)result+=p[6]*(d-old_d[i])*p[5];
        old_d[i]=d;
    }
    old[i]=den;
    x[i]=result+p[7]*noise[i];
}

kernel void euler_cfg_update(device float* x [[buffer(0)]],device const ushort* v [[buffer(1)]],device const ushort* neg [[buffer(2)]],constant ImageShape& s [[buffer(3)]],constant float* p [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(i>=16*s.h*s.w)return;uint c=i/(s.h*s.w),yy=(i/s.w)%s.h,xx=i%s.w;
    uint t=(yy/2)*(s.w/2)+xx/2,k=((yy%2)*2+xx%2)*16+c;
    float u=bf(neg[t*64+k]);
    float velocity=u+p[1]*(bf(v[t*64+k])-u);
    volatile float dv=p[0]*velocity;x[i]=x[i]+dv;
}
kernel void er_sde_cfg_update(device float* x [[buffer(0)]],device const ushort* v [[buffer(1)]],device const ushort* neg [[buffer(2)]],device float* old [[buffer(3)]],device float* old_d [[buffer(4)]],device const float* noise [[buffer(5)]],constant ImageShape& s [[buffer(6)]],constant float* p [[buffer(7)]],constant uint& stage [[buffer(8)]],constant float& guidance [[buffer(9)]],uint i [[thread_position_in_grid]]){
    if(i>=16*s.h*s.w)return;
    uint c=i/(s.h*s.w),yy=(i/s.w)%s.h,xx=i%s.w;
    uint t=(yy/2)*(s.w/2)+xx/2,k=((yy%2)*2+xx%2)*16+c;
    float u=bf(neg[t*64+k]);
    float velocity=u+guidance*(bf(v[t*64+k])-u);
    float den=x[i]-p[0]*velocity;
    float result=p[1]*x[i]+p[2]*den;
    if(stage>=2&&p[3]!=0.f){
        float d=(den-old[i])*p[3];
        result+=p[4]*d;
        if(stage>=3)result+=p[6]*(d-old_d[i])*p[5];
        old_d[i]=d;
    }
    old[i]=den;
    x[i]=result+p[7]*noise[i];
}

// 32x32 output tile, four SIMD groups. Float fragments retain FP32
// adapter inputs; weight rounding is performed only in the epilogue.
template<typename T>
inline void lora_fold_matrix(device ushort* w,device const float* down,device const float* up,device atomic_uint* bad,constant uint* p,uint2 g,uint tid,uint sg,uint lane,threadgroup T (*a)[16],threadgroup T (*b)[32]){
    uint n=p[0],k=p[1],rank=p[2];
    uint r0=g.y*32,c0=g.x*32;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    uint rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    simdgroup_matrix<float,8,8> acc[2][2];
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++){acc[i][j].thread_elements()[0]=0;acc[i][j].thread_elements()[1]=0;}
    for(uint t=0;t<rank;t+=16){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=tid;i<512;i+=128){
            uint r=i/16,u=i%16,c=i%32,v=i/32;
            a[r][u]=(r0+r<n&&t+u<rank)?up[(r0+r)*rank+t+u]:0.f;
            b[v][c]=(c0+c<k&&t+v<rank)?down[(t+v)*k+c0+c]:0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint z=0;z<16;z+=8){
            simdgroup_matrix<T,8,8> aa[2],bb[2];
            for(uint i=0;i<2;i++){aa[i].thread_elements()[0]=a[rm+i*16][z+fn];aa[i].thread_elements()[1]=a[rm+i*16][z+fn+1];}
            for(uint j=0;j<2;j++){bb[j].thread_elements()[0]=b[z+fm][cn+j*16];bb[j].thread_elements()[1]=b[z+fm][cn+j*16+1];}
            for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(acc[i][j],aa[i],bb[j],acc[i][j]);
        }
    }
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)for(uint v=0;v<2;v++){
        uint r=r0+rm+i*16,c=c0+cn+j*16+v;
        if(r<n&&c<k){uint ix=r*k+c;lora_store_checked(w,ix,bf(w[ix])+as_type<float>(p[3])*acc[i][j].thread_elements()[v],p[4],bad);}
    }
}

#define LORA_MATRIX(NAME,T) \
kernel void NAME(device ushort* w [[buffer(0)]],device const float* down [[buffer(1)]],device const float* up [[buffer(2)]],device atomic_uint* bad [[buffer(3)]],constant uint* p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
    threadgroup T a[32][16],b[16][32];lora_fold_matrix<T>(w,down,up,bad,p,g,tid,sg,lane,a,b);}
LORA_MATRIX(lora_fold_simd,float)
LORA_MATRIX(lora_fold_simd_half,half)

// Nearest 2x lift with zero-mean independent detail noise within each 2x2.
// With unit low-resolution noise and Z=2, the corrected noise is unit iid.
// Pixel-centre bilinear latent interpolation followed by rectified-flow
// noise mixing. Channel-major latent layout is preserved.
kernel void refine_latent(device const float* src [[buffer(0)]],device const float* noise [[buffer(1)]],device float* dst [[buffer(2)]],constant uint4& shape [[buffer(3)]],constant float& sigma [[buffer(4)]],uint i [[thread_position_in_grid]]){
    uint sw=shape.x,sh=shape.y,w=shape.z,h=shape.w,n=w*h;
    if(i>=16*n)return;
    uint c=i/n,t=i%n,x=t%w,y=t/w;
    float fx=clamp((float(x)+.5f)*float(sw)/float(w)-.5f,0.f,float(sw-1));
    float fy=clamp((float(y)+.5f)*float(sh)/float(h)-.5f,0.f,float(sh-1));
    uint x0=uint(fx),y0=uint(fy),x1=min(x0+1,sw-1),y1=min(y0+1,sh-1);
    uint base=c*sw*sh;
    float a=mix(src[base+y0*sw+x0],src[base+y0*sw+x1],fx-float(x0));
    float b=mix(src[base+y1*sw+x0],src[base+y1*sw+x1],fx-float(x0));
    dst[i]=mix(a,b,fy-float(y0))*(1.f-sigma)+noise[i]*sigma;
}
kernel void progressive_lift(device const float* low [[buffer(0)]],device const float* noise [[buffer(1)]],device float* high [[buffer(2)]],constant ImageShape& s [[buffer(3)]],constant float2& ab [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(i>=16*s.h*s.w)return;
    uint c=i/(s.h*s.w),y=(i/s.w)%s.h,x=i%s.w;
    uint b=(c*s.h+(y&~1u))*s.w+(x&~1u);
    float mean=(noise[b]+noise[b+1]+noise[b+s.w]+noise[b+s.w+1])*.25f;
    high[i]=ab.x*low[(c*(s.h/2)+y/2)*(s.w/2)+x/2]+ab.y*(noise[i]-mean);
}

// Orthogonal low-frequency embedding E and complementary noise projector P.
// Each small tile keeps its DC signal; independent new noise fills only the
// subspace absent at the previous resolution. FP32, no model weight changes.
kernel void progressive_dct_lift(device const float* low [[buffer(0)]],device const float* noise [[buffer(1)]],device float* high [[buffer(2)]],constant uint4& s [[buffer(3)]],constant float* p [[buffer(4)]],uint i [[thread_position_in_grid]]){
    uint h=s.x,w=s.y,a=s.z,b=s.w;
    if(i>=16*h*w)return;
    uint c=i/(h*w),y=(i/w)%h,x=i%w;
    uint ty=y/b,tx=x/b,dy=y%b,dx=x%b,lh=h/b*a,lw=w/b*a;
    float signal=0,detail=0;
    for(uint u=0;u<a;u++)for(uint v=0;v<a;v++)
        signal+=p[dy*8+u]*p[dx*8+v]*low[(c*lh+ty*a+u)*lw+tx*a+v];
    for(uint u=0;u<b;u++)for(uint v=0;v<b;v++)
        detail+=p[64+dy*8+u]*p[64+dx*8+v]*noise[(c*h+ty*b+u)*w+tx*b+v];
    high[i]=p[128]*signal+p[129]*(noise[i]-detail);
}

// map entries: four original indices (repeated for singleton).
kernel void region_merge_bf(device const ushort* x [[buffer(0)]],device const uint4* map [[buffer(1)]],device ushort* merged [[buffer(2)]],device ushort* initial [[buffer(3)]],constant uint& count [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(i>=count*2048)return;
    uint4 ids=map[i/2048];uint d=i%2048;
    ushort z=ids.x==ids.y?x[ids.x*2048+d]:to_bf((bf(x[ids.x*2048+d])+bf(x[ids.y*2048+d])+bf(x[ids.z*2048+d])+bf(x[ids.w*2048+d]))*.25f);
    merged[i]=z;initial[i]=z;
}
kernel void region_restore_bf(device ushort* x [[buffer(0)]],device const uint* reverse [[buffer(1)]],device const ushort* merged [[buffer(2)]],device const ushort* initial [[buffer(3)]],device const float* mass [[buffer(4)]],constant uint& count [[buffer(5)]],uint i [[thread_position_in_grid]]){
    if(i>=count*2048)return;
    uint r=reverse[i/2048],j=r*2048+i%2048;
    x[i]=mass[r]==0.f?merged[j]:to_bf(bf(x[i])+(bf(merged[j])-bf(initial[j])));
}

// Similarity of four normalized MLP inputs. Include magnitude differences,
// not merely cosine direction. One SIMD group per 2x2 cell.
kernel void region_mlp_similarity(device const half* h [[buffer(0)]],device float* score [[buffer(1)]],constant uint2& shape [[buffer(2)]],uint cell [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint w=shape.x,x=2*(cell%(w/2)),y=2*(cell/(w/2)),t=y*w+x;
    uint ids[3]={t+1,t+w,t+w+1};
    float worst=0;
    for(uint j=0;j<3;j++){
        float diff=0,norm=0;
        for(uint d=lane;d<2048;d+=32){
            float a=float(h[t*2048+d]),b=float(h[ids[j]*2048+d]);
            diff=fma(a-b,a-b,diff);norm=fma(a,a,fma(b,b,norm));
        }
        diff=simd_sum(diff);norm=simd_sum(norm);
        worst=max(worst,diff/max(norm,1e-12f));
    }
    if(lane==0)score[cell]=1.f-worst;
}
kernel void region_merge_half(device const half* h [[buffer(0)]],device const uint4* map [[buffer(1)]],device half* merged [[buffer(2)]],constant uint& count [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i>=count*2048)return;
    uint4 ids=map[i/2048];uint d=i%2048;
    merged[i]=ids.x==ids.y?h[ids.x*2048+d]:half((float(h[ids.x*2048+d])+float(h[ids.y*2048+d])+float(h[ids.z*2048+d])+float(h[ids.w*2048+d]))*.25f);
}

#if defined(ANIMA_TILE_BENCH_ONLY)
kernel void gemm_half_gelu_k16_22(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[1536],bv[1536];
 gemm_impl<half,false,false,16,true,false,true,false,false,false,2,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_k16_42(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[3072],bv[1536];
 gemm_impl<half,false,false,16,true,false,true,false,false,false,4,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_k16_24(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[1536],bv[3072];
 gemm_impl<half,false,false,16,true,false,true,false,false,false,2,4>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_k64_22(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[4608],bv[4608];
 gemm_impl<half,false,false,64,true,false,true,false,false,false,2,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_k64_42(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[9216],bv[4608];
 gemm_impl<half,false,false,64,true,false,true,false,false,false,4,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_k64_24(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[4608],bv[9216];
 gemm_impl<half,false,false,64,true,false,true,false,false,false,2,4>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_residual_k16_22(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[1536],bv[1536];
 gemm_impl<half,false,false,16,true,false,false,false,true,false,2,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_k16_42(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[3072],bv[1536];
 gemm_impl<half,false,false,16,true,false,false,false,true,false,4,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_k16_24(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[1536],bv[3072];
 gemm_impl<half,false,false,16,true,false,false,false,true,false,2,4>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_k64_22(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[4608],bv[4608];
 gemm_impl<half,false,false,64,true,false,false,false,true,false,2,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_k64_42(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[9216],bv[4608];
 gemm_impl<half,false,false,64,true,false,false,false,true,false,4,2>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_k64_24(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[4608],bv[9216];
 gemm_impl<half,false,false,64,true,false,false,false,true,false,2,4>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_gelu_reg24(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[2560],bv[2560];
 gemm_impl<half,false,false,32,true,false,true,false,false,false,4,2,2,4,false>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_reg42(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[2560],bv[2560];
 gemm_impl<half,false,false,32,true,false,true,false,false,false,2,4,4,2,false>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_reg22(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[2560],bv[2560];
 gemm_impl<half,false,false,32,true,false,true,false,false,false,4,4,2,2,false>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_reg24_small(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[1280],bv[2560];
 gemm_impl<half,false,false,32,true,false,true,false,false,false,2,2,2,4,false>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_load(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[2560],bv[2560];
 gemm_impl<half,false,false,32,true,false,true,false,false,false,2,2,4,4,true>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_gelu_load_large(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* lut [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[5120],bv[2560];
 gemm_impl<half,false,false,32,true,false,true,false,false,false,4,2,4,4,true>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,lut);
}

kernel void gemm_half_residual_reg24(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[2560],bv[2560];
 gemm_impl<half,false,false,32,true,false,false,false,true,false,4,2,2,4,false>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_reg42(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[2560],bv[2560];
 gemm_impl<half,false,false,32,true,false,false,false,true,false,2,4,4,2,false>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_reg22(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[2560],bv[2560];
 gemm_impl<half,false,false,32,true,false,false,false,true,false,4,4,2,2,false>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_reg24_small(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[1280],bv[2560];
 gemm_impl<half,false,false,32,true,false,false,false,true,false,2,2,2,4,false>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_load(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[2560],bv[2560];
 gemm_impl<half,false,false,32,true,false,false,false,true,false,2,2,4,4,true>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}

kernel void gemm_half_residual_load_large(device const ushort* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device ushort* out [[buffer(2)]],device const ushort* mod [[buffer(3)]],constant GemmShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 threadgroup half av[5120],bv[2560];
 gemm_impl<half,false,false,32,true,false,false,false,true,false,4,2,4,4,true>(a,b,out,s,g,tid,sg,lane,av,bv,nullptr,nullptr,nullptr,mod);
}
#endif
// Whole-frame low-frequency residual. No spatial masks or region-dependent weights.
kernel void anchor_residual(device const float* src [[buffer(0)]],device const float* hi [[buffer(1)]],device float* delta [[buffer(2)]],constant uint2& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
    uint w=s.x,h=s.y,n=w*h;if(i>=16*n)return;
    uint c=i/n,t=i%n,x=t%w,y=t/w,b=c*4*n+2*y*2*w+2*x;
    delta[i]=src[i]-.25f*(hi[b]+hi[b+1]+hi[b+2*w]+hi[b+2*w+1]);
}
kernel void anchor_apply(device const float* delta [[buffer(0)]],device float* hi [[buffer(1)]],constant uint2& s [[buffer(2)]],constant float& strength [[buffer(3)]],uint i [[thread_position_in_grid]]){
    uint w=s.x,h=s.y,n=4*w*h;if(i>=16*n)return;
    uint c=i/n,t=i%n,x=t%(2*w),y=t/(2*w),b=c*w*h;
    float fx=clamp((float(x)+.5f)*.5f-.5f,0.f,float(w-1)),fy=clamp((float(y)+.5f)*.5f-.5f,0.f,float(h-1));
    uint x0=uint(fx),y0=uint(fy),x1=min(x0+1,w-1),y1=min(y0+1,h-1);
    float a=mix(delta[b+y0*w+x0],delta[b+y0*w+x1],fx-float(x0)),d=mix(delta[b+y1*w+x0],delta[b+y1*w+x1],fx-float(x0));
    hi[i]+=strength*mix(a,d,fy-float(y0));
}
