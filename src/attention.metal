#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct AttnShape { uint tokens,heads,keys; };
// Adapted from our prior native/attention.metal. See provenance in README.
template<bool HalfPV,bool TokenMajor=false,uint G=4,bool Wide=false,bool Hybrid=false,bool Direct=false,bool SkipScale=false,bool FloatV=false,bool Weighted=false,bool TransposeK=false,uint BatchTiles=1,bool Swizzle=false,bool BudgetPV=false,bool Sparse=false,bool MatrixLoad=false,bool PairPV=false,bool Local4=false>
inline void attention_impl(device const half* q,device const half* k,device const half* v,
    device half* out,constant AttnShape& s,constant uint& stored,uint2 group,uint lane,uint sg,uint tid,
    threadgroup half4* ks,threadgroup half4* vs,device const half* fk,device const half* fv,uint width,uint radius,threadgroup float* vf=nullptr,device const float* mass=nullptr,float budget=0.f,device atomic_uint* stats=nullptr,device const uchar* mask=nullptr,device const uint* order=nullptr) {
    constexpr uint D=128,BK=32,P=Swizzle?128:136;
    constexpr uint LOAD=BK*BatchTiles;
    uint t0=group.x*(G*8)+sg*8,base=group.y*s.tokens*D,kbase=group.y*stored*D;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    simdgroup_matrix<half,8,8> qf[16];
    simdgroup_matrix<float,8,8> acc[16];
    #pragma clang loop unroll(full)
    for(uint d=0;d<16;d++){
        uint ix=base+(t0+fm)*D+d*8+fn;
        qf[d].thread_elements()[0]=t0+fm<s.tokens?q[ix]:half(0);
        qf[d].thread_elements()[1]=t0+fm<s.tokens?q[ix+1]:half(0);
        acc[d].thread_elements()[0]=0.f;acc[d].thread_elements()[1]=0.f;
    }
    uint pw=0,lx=0,ly=0,lw=0,lh=0,far_count=s.keys,key_count=s.keys;
    if constexpr(Local4){
        pw=width/4;
        uint x=(group.x*G*8%width)/4,y=(group.x*G*8/width)/4;
        lx=x>radius?x-radius:0;ly=y>radius?y-radius:0;
        lw=min(pw,x+G*8/4+radius)-lx;
        lh=min(s.tokens/width/4,y+1+radius)-ly;
        far_count=s.keys-lw*lh;key_count=far_count+lw*lh*16;
    }
    float rowmax=-INFINITY,rowsum=0.f,omitted=0.f;
    uint skipped=0;
    for(uint start=0;start<key_count;start+=BK){
        bool local=false;
        if constexpr(Hybrid){
            uint row0=(group.x*(G*8))/width,row1=min(s.tokens-1,(group.x+1)*(G*8)-1)/width;
            uint key0=2*(start/(width/2)),key1=2*(min(s.keys-1,start+BK-1)/(width/2))+1;
            local=key0<=row1+radius && key1+radius>=row0;
        }
        for(uint part=0;part<(local?4u:1u);part++){

        uchar sparse_bits=255;
        uint load_bits=~0u;
        if constexpr(Sparse){
            uint original=group.x/(8/G),shift=(group.x%(8/G))*G;
            uint nk=(s.keys+31)/32;
            device const uchar* row=mask+(group.y*((s.tokens+63)/64)+original)*nk;
            uint subset=(1u<<G)-1;
            sparse_bits=(row[start/32]>>shift)&subset;
            if constexpr(BatchTiles==2){
                uint first=(start/32)&~1u;
                uint first_bits=(row[first]>>shift)&subset;
                uint second_bits=first+1<nk?(row[first+1]>>shift)&subset:0;
                load_bits=(first_bits?1u:0u)|(second_bits?2u:0u);
                if(!load_bits||(start%LOAD!=0&&sparse_bits==0))continue;
            }else if(sparse_bits==0)continue;
        }
        // Fully zero-padded K/V tile: every score is zero and its value
        // contribution is zero. Keep the original tile's softmax mass.
        // This branch is uniform across the threadgroup.
        if(!Local4 && start>=stored && start+BK<=s.keys){
            float next=max(rowmax,0.f),scale=fast::exp2(rowmax-next);
            float e=fast::exp2(-next),sum=0.f;
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){float z=e+e;z+=z;z+=z;sum+=z;}
            rowsum=fma(rowsum,scale,sum);rowmax=next;
            #pragma clang loop unroll(full)
            for(uint d=0;d<16;d++){acc[d].thread_elements()[0]*=scale;acc[d].thread_elements()[1]*=scale;}
            continue;
        }
        if constexpr(!Direct){
        if(start%LOAD==0){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(Wide){
            for(uint i=tid;i<LOAD*D/8;i+=G*32){
                uint key=i/(D/8),d=(i%(D/8))*8,ix=kbase+(start+key)*D+d;
                uint4 kk=0,vv=0;
                if constexpr(Local4){
                    uint idx=start+key;
                    if(idx<far_count){
                        uint row_start=ly*pw,middle=lh*(pw-lw),cell=idx;
                        if(idx>=row_start+middle)cell+=lw*lh;
                        else if(idx>=row_start){uint r=idx-row_start,col=r%(pw-lw);cell=(ly+r/(pw-lw))*pw+col+(col>=lx?lw:0);}
                        uint at=kbase+cell*D+d;
                        kk=*reinterpret_cast<device const uint4*>(k+at);vv=*reinterpret_cast<device const uint4*>(v+at);
                    }else if(idx<key_count){
                        uint r=idx-far_count,x=lx*4+r%(lw*4),y=ly*4+r/(lw*4);
                        uint at=base+(y*width+x)*D+d;
                        kk=*reinterpret_cast<device const uint4*>(fk+at);vv=*reinterpret_cast<device const uint4*>(fv+at);
                    }
                }else if(start+key<stored&&(!Sparse||BatchTiles==1||(load_bits&(1u<<(key/BK))))){
                    if constexpr(Hybrid){
                        if(local){
                            uint cell=start+key;
                            uint token=(2*(cell/(width/2))+part/2)*width+2*(cell%(width/2))+part%2;
                            uint at=(group.y*s.tokens+token)*D+d;
                            kk=*reinterpret_cast<device const uint4*>(fk+at);
                            vv=*reinterpret_cast<device const uint4*>(fv+at);
                        }else{
                            kk=*reinterpret_cast<device const uint4*>(k+ix);
                            vv=*reinterpret_cast<device const uint4*>(v+ix);
                        }
                    }else{
                    kk=*reinterpret_cast<device const uint4*>(k+ix);
                    vv=*reinterpret_cast<device const uint4*>(v+ix);
                    }
                }
                uint dst=key*(P/4)+(Swizzle?(d^((key%8)*8)):d)/4;
                if constexpr(TransposeK){
                    half4 lo=as_type<half4>(kk.xy),hi=as_type<half4>(kk.zw);
                    threadgroup half* trans=reinterpret_cast<threadgroup half*>(ks);
                    for(uint j=0;j<4;j++){trans[(d+j)*BK+key]=lo[j];trans[(d+j+4)*BK+key]=hi[j];}
                }else{ks[dst]=as_type<half4>(kk.xy);ks[dst+1]=as_type<half4>(kk.zw);}
                if constexpr(FloatV){
                    *reinterpret_cast<threadgroup float4*>(vf+dst*4)=float4(as_type<half4>(vv.xy));
                    *reinterpret_cast<threadgroup float4*>(vf+dst*4+4)=float4(as_type<half4>(vv.zw));
                }else{vs[dst]=as_type<half4>(vv.xy);vs[dst+1]=as_type<half4>(vv.zw);}
            }
        }else{
        for(uint i=tid;i<BK*D/4;i+=G*32){
            uint key=i/(D/4),d=(i%(D/4))*4,ix=kbase+(start+key)*D+d;
            ks[key*(P/4)+d/4]=start+key<stored?*reinterpret_cast<device const half4*>(k+ix):half4(0);
            vs[key*(P/4)+d/4]=start+key<stored?*reinterpret_cast<device const half4*>(v+ix):half4(0);
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        }
        if constexpr(Sparse){
            // All SIMD groups still execute the shared-memory barriers above.
            if(!(sparse_bits&(1u<<sg)))continue;
        }
        threadgroup half* kt=reinterpret_cast<threadgroup half*>(ks);
        threadgroup half* vt=reinterpret_cast<threadgroup half*>(vs);
        simdgroup_matrix<float,8,8> score[4];
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){score[j].thread_elements()[0]=0.f;score[j].thread_elements()[1]=0.f;}
        #pragma clang loop unroll(full)
        for(uint d=0;d<16;d++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                uint kr=start%LOAD+j*8+fn;
                uint ix=kr*P+(Swizzle?((d*8)^((kr%8)*8)):d*8)+fm;
                if constexpr(Direct){
                    simdgroup_load(kk,k+kbase+(start+j*8)*D+d*8,D,ulong2(0),true);
                }else if constexpr(MatrixLoad){
                    simdgroup_load(kk,kt+(start%LOAD+j*8)*P+d*8,P,ulong2(0),true);
                }else if constexpr(TransposeK){
                    uint at=(d*8+fm)*BK+j*8+fn;
                    half2 pair=*reinterpret_cast<threadgroup half2*>(kt+at);
                    kk.thread_elements()[0]=pair.x;kk.thread_elements()[1]=pair.y;
                }else if constexpr(Swizzle){
                    kk.thread_elements()[0]=kt[ix];
                    kk.thread_elements()[1]=kt[(kr+1)*P+((d*8)^(((kr+1)%8)*8))+fm];
                }else{kk.thread_elements()[0]=kt[ix];kk.thread_elements()[1]=kt[ix+P];}
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float next=rowmax;
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint col=start+j*8+fn;
            float bias=Hybrid&&!local?2.f:0.f;
            float a=col<key_count?score[j].thread_elements()[0]*0.127517430824599f+bias+(Local4&&col<far_count?4.f:0.f)+(Weighted?mass[col]:0.f):-INFINITY;
            float b=col+1<key_count?score[j].thread_elements()[1]*0.127517430824599f+bias+(Local4&&col+1<far_count?4.f:0.f)+(Weighted?mass[col+1]:0.f):-INFINITY;
            score[j].thread_elements()[0]=a;score[j].thread_elements()[1]=b;
            float z=max(a,b);z=max(z,simd_shuffle_xor(z,1));z=max(z,simd_shuffle_xor(z,8));next=max(next,z);
        }
        float scale=fast::exp2(rowmax-next),sum=0.f;
        float tile_mass[4];
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            float a=fast::exp2(score[j].thread_elements()[0]-next),b=fast::exp2(score[j].thread_elements()[1]-next);
            score[j].thread_elements()[0]=a;score[j].thread_elements()[1]=b;
            float z=a+b;z+=simd_shuffle_xor(z,1);z+=simd_shuffle_xor(z,8);sum+=z;
            if constexpr(BudgetPV)tile_mass[j]=z;
        }
        rowsum=fma(rowsum,scale,sum);rowmax=next;
        if constexpr(BudgetPV)omitted*=scale;
        if(!SkipScale||simd_any(scale!=1.f)){
            #pragma clang loop unroll(full)
            for(uint d=0;d<16;d++){acc[d].thread_elements()[0]*=scale;acc[d].thread_elements()[1]*=scale;}
        }
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            // Denominator stays exact; only omit numerator contributions.
            // A cumulative per-row budget remains valid after each max shift.
            if constexpr(BudgetPV){
                if(simd_all(omitted+tile_mass[j]<=budget*rowsum)){
                    omitted+=tile_mass[j];skipped++;continue;
                }
            }
            #pragma clang loop unroll(full)
            for(uint d=0;d<16;d++){
                uint vr=start%LOAD+j*8+fm;
                uint ix=vr*P+(Swizzle?((d*8)^((vr%8)*8)):d*8)+fn;
                if constexpr(HalfPV){
                    simdgroup_matrix<half,8,8> pp,vv;
                    pp.thread_elements()[0]=half(score[j].thread_elements()[0]);
                    pp.thread_elements()[1]=half(score[j].thread_elements()[1]);
                    vv.thread_elements()[0]=vt[ix];vv.thread_elements()[1]=vt[ix+1];
                    simdgroup_multiply_accumulate(acc[d],pp,vv,acc[d]);
                }else{
                    simdgroup_matrix<float,8,8> vv;
                    if constexpr(Direct){
                        simdgroup_matrix<half,8,8> hv;
                        simdgroup_load(hv,v+kbase+(start+j*8)*D+d*8,D);
                        vv.thread_elements()[0]=float(hv.thread_elements()[0]);vv.thread_elements()[1]=float(hv.thread_elements()[1]);
                    }else if constexpr(MatrixLoad){
                        simdgroup_matrix<half,8,8> hv;
                        simdgroup_load(hv,vt+(start%LOAD+j*8)*P+d*8,P);
                        vv.thread_elements()[0]=float(hv.thread_elements()[0]);vv.thread_elements()[1]=float(hv.thread_elements()[1]);
                    }else if constexpr(FloatV){
                        simdgroup_load(vv,vf+j*8*P+d*8,P);
                    }else if constexpr(PairPV){half2 pair=*reinterpret_cast<threadgroup half2*>(vt+ix);vv.thread_elements()[0]=float(pair.x);vv.thread_elements()[1]=float(pair.y);
                    }else{vv.thread_elements()[0]=float(vt[ix]);vv.thread_elements()[1]=float(vt[ix+1]);}
                    simdgroup_multiply_accumulate(acc[d],score[j],vv,acc[d]);
                }
            }
        }
    }
    }
    if constexpr(BudgetPV){
        float worst=simd_max(omitted/max(rowsum,1e-30f));
        if(lane==0){
            atomic_fetch_add_explicit(stats+group.y*2,skipped,memory_order_relaxed);
            atomic_fetch_max_explicit(stats+group.y*2+1,as_type<uint>(worst),memory_order_relaxed);
        }
    }
    if(t0+fm<s.tokens){
        #pragma clang loop unroll(full)
        for(uint d=0;d<16;d++){
            uint token=order?order[t0+fm]:t0+fm;
            uint ix=TokenMajor?(token*s.heads+group.y)*D+d*8+fn:base+token*D+d*8+fn;
            out[ix]=half(acc[d].thread_elements()[0]/rowsum);
            out[ix+1]=half(acc[d].thread_elements()[1]/rowsum);
        }
    }
}

#define ATTN(NAME,HALF,TM,G,WIDE) \
kernel void NAME(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],constant uint& stored [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){ \
threadgroup half4 ks[32*136/4],vs[32*136/4];attention_impl<HALF,TM,G,WIDE>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0);}
ATTN(attention_shared,false,false,4,false)
ATTN(attention_half_pv,true,false,4,false)
ATTN(attention_token_major,false,true,4,false)
ATTN(attention_half_pv_token_major,true,true,4,false)
ATTN(attention_group2,false,true,2,false)
ATTN(attention_group8,false,true,8,false)
ATTN(attention_group8_wide,false,true,8,true)
ATTN(attention_group8_wide_half,true,true,8,true)
ATTN(attention_group16,false,true,16,false)
ATTN(attention_group16_wide,false,true,16,true)

// Preserve global head addressing and full query/key context when dispatching
// a subset of independent attention heads.
kernel void attention_group8_head_slice(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],constant uint& stored [[buffer(5)]],constant uint& head_start [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    group.y+=head_start;
    attention_impl<false,true,8,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0);
}

// 2x2 spatial K/V compression after head normalization and RoPE.
// Only used for explicitly approximate middle-block attention. Queries
// remain full resolution; all cells contain the same number of source tokens.
kernel void pool_kv_2x2(device const half* k [[buffer(0)]],device const half* v [[buffer(1)]],device half* pk [[buffer(2)]],device half* pv [[buffer(3)]],constant uint2& shape [[buffer(4)]],uint i [[thread_position_in_grid]]){
    uint w=shape.x,h=shape.y,m=w*h,pm=m/4;
    if(i>=16*pm*128)return;
    uint head=i/(pm*128),t=i/128%pm,d=i%128;
    uint x=(t%(w/2))*2,y=(t/(w/2))*2;
    uint a=(head*m+y*w+x)*128+d,b=a+128,c=a+w*128,e=c+128;
    pk[i]=half((float(k[a])+float(k[b])+float(k[c])+float(k[e]))*.25f);
    pv[i]=half((float(v[a])+float(v[b])+float(v[c])+float(v[e]))*.25f);
}

// Full local tiles replace their pooled representatives. Far cells
// contribute log2(4) to score to preserve multiplicity in one softmax.
kernel void attention_hybrid(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const half* fk [[buffer(4)]],device const half* fv [[buffer(5)]],constant AttnShape& s [[buffer(6)]],constant uint& stored [[buffer(7)]],constant uint2& spatial [[buffer(8)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    attention_impl<false,true,8,true,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,fk,fv,spatial.x,spatial.y);
}

// Full self-attention only: key count divisible by 32, no padded suffix.
// Direct matrix loads avoid K/V shared copies and barriers.
kernel void attention_direct_load(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],constant uint& stored [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 dummy[1];
    attention_impl<false,true,8,true,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,dummy,dummy,k,v,0,0);
}

kernel void attention_skip_scale(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],constant uint& stored [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    attention_impl<false,true,8,true,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0);
}
kernel void attention_float_v(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],constant uint& stored [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],dummy[1];
    threadgroup float4 vf[32*136/4];
    attention_impl<false,true,8,true,false,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,dummy,k,v,0,0,reinterpret_cast<threadgroup float*>(vf));
}

// Per-token log2 multiplicity maintains mass of the four merged keys.
kernel void attention_region_weighted(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const float* mass [[buffer(4)]],constant AttnShape& s [[buffer(5)]],constant uint& stored [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    attention_impl<false,true,8,true,false,false,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,mass);
}


// All QK, FP32 softmax and denominator retained; bounded omission of PV.
kernel void attention_budget_pv(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device atomic_uint* stats [[buffer(4)]],constant AttnShape& s [[buffer(5)]],constant uint& stored [[buffer(6)]],constant float& budget [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    attention_impl<false,true,8,true,false,false,false,false,false,false,1,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,nullptr,budget,stats);
}

// GPU-only coarse screening. The norm of the mean relative to the mean
// squared norm is a cohesion proxy. Low-cohesion blocks remain dense.
kernel void sparse_summary(device const half* x [[buffer(0)]],device half* mean [[buffer(1)]],device float* cohesion [[buffer(2)]],constant uint2& shape [[buffer(3)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    uint n=shape.x,b=shape.y,groups=n/b;
    float sum=0.f,sq=0.f;
    for(uint j=0;j<b;j++){float z=float(x[(group.y*n+group.x*b+j)*128+tid]);sum+=z;sq=fma(z,z,sq);}
    float mu=sum/float(b);
    mean[(group.y*groups+group.x)*128+tid]=half(mu);
    float a=simd_sum(mu*mu),c=simd_sum(sq/float(b));
    threadgroup float2 partial[4];
    if(lane==0)partial[sg]=float2(a,c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){float2 v=partial[0]+partial[1]+partial[2]+partial[3];cohesion[group.y*groups+group.x]=v.x/max(v.y,1e-20f);}
}

// Each workgroup scores eight 8-query summaries against 32-key summaries.
// Exclude only low-score cohesive blocks, preserve local neighborhood.
// The mass budget is on the approximate scores, not a true error bound.
inline bool sparse_far(uint row,uint k,uint tw){
    if(tw==0)return abs(int(k)-int(row/4))>1;
    uint q=row/4;
    int dx=int((q/2)%tw)-int((k/2)%tw);
    int dy=int((q/2)/tw*2+q%2)-int((k/2)/tw*2+k%2);
    return abs(dx)>1||abs(dy)>1;
}
kernel void sparse_screen(device const half* qm [[buffer(0)]],device const half* km [[buffer(1)]],device const float* qc [[buffer(2)]],device const float* kc [[buffer(3)]],device uchar* mask [[buffer(4)]],device atomic_uint* stats [[buffer(5)]],constant uint2& shape [[buffer(6)]],constant float2& settings [[buffer(7)]],constant uint& tile_width [[buffer(8)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    uint nq=shape.x,nk=shape.y,q0=group.x*8;
    threadgroup float score[8*512];
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    simdgroup_matrix<half,8,8> qf[16];
    #pragma clang loop unroll(full)
    for(uint d=0;d<16;d++)simdgroup_load(qf[d],qm+(group.y*nq+q0)*128+d*8,128);
    for(uint k0=sg*8;k0<nk;k0+=64){
        simdgroup_matrix<float,8,8> a;
        a.thread_elements()[0]=0.f;a.thread_elements()[1]=0.f;
        #pragma clang loop unroll(full)
        for(uint d=0;d<16;d++){
            simdgroup_matrix<half,8,8> kf;
            simdgroup_load(kf,km+(group.y*nk+k0)*128+d*8,128,ulong2(0),true);
            simdgroup_multiply_accumulate(a,qf[d],kf,a);
        }
        score[fm*512+k0+fn]=a.thread_elements()[0]*0.127517430824599f;
        score[fm*512+k0+fn+1]=a.thread_elements()[1]*0.127517430824599f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row=q0+sg;
    float maxv=-INFINITY;
    for(uint k=lane;k<nk;k+=32)maxv=max(maxv,score[sg*512+k]);
    maxv=simd_max(maxv);
    float sum=0;
    bool is_cohesive=qc[group.y*nq+row]>=settings.y;
    // Protected entries are marked once. Keep eligible probabilities in
    // lane-local registers across the ten bisection iterations, avoiding
    // repeated shared-memory reads, geometry division and cohesion loads.
    float candidate[16];
    #pragma clang loop unroll(full)
    for(uint j=0;j<16;j++){
        uint k=lane+32*j;
        float e=k<nk?fast::exp2(score[sg*512+k]-maxv):0.f;
        sum+=e;
        candidate[j]=k<nk&&is_cohesive&&sparse_far(row,k,tile_width)&&kc[group.y*nk+k]>=settings.y?e:-1.f;
    }
    sum=simd_sum(sum);
    float lo=0.f,hi=1.f;
    if(is_cohesive)for(uint it=0;it<10;it++){
        float cut=(lo+hi)*.5f,drop=0.f;
        #pragma clang loop unroll(full)
        for(uint j=0;j<16;j++){
            float v=candidate[j];
            if(v>=0.f&&v<cut)drop+=v;
        }
        drop=simd_sum(drop);
        if(drop<=settings.x*sum)lo=cut;else hi=cut;
    }
    uint skipped=0;
    #pragma clang loop unroll(full)
    for(uint j=0;j<16;j++){
        uint k=lane+32*j;
        if(k<nk){
            float v=candidate[j];
            bool drop=v>=0.f&&v<lo;
            score[sg*512+k]=drop?0.f:1.f;skipped+=uint(drop);
        }
    }
    skipped=simd_sum(skipped);
    if(lane==0)atomic_fetch_add_explicit(stats+group.y,skipped,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint empty=0;
    for(uint k=sg*32+lane;k<nk;k+=256){
        uchar bits=0;
        for(uint q=0;q<8;q++)bits|=uchar(uint(score[q*512+k])<<q);
        mask[(group.y*(nq/8)+group.x)*nk+k]=bits;
        empty+=uint(bits==0);
    }
    empty=simd_sum(empty);
    if(lane==0)atomic_fetch_add_explicit(stats+group.y+16,empty,memory_order_relaxed);
}

// Large-grid coarse logits use FP16 storage; exact kept QK/PV unchanged.
template<uint MaxKeys>
inline void sparse_screen_large_impl(device const half* qm,device const half* km,device const float* qc,device const float* kc,device uchar* mask,device atomic_uint* stats,constant uint2& shape,constant float2& settings,constant uint& tile_width,uint2 group,uint lane,uint sg,threadgroup half* score){
    uint nq=shape.x,nk=shape.y,q0=group.x*8;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    simdgroup_matrix<half,8,8> qf[16];
    #pragma clang loop unroll(full)
    for(uint d=0;d<16;d++)simdgroup_load(qf[d],qm+(group.y*nq+q0)*128+d*8,128);
    for(uint k0=sg*8;k0<nk;k0+=64){
        simdgroup_matrix<float,8,8> a;
        a.thread_elements()[0]=0.f;a.thread_elements()[1]=0.f;
        #pragma clang loop unroll(full)
        for(uint d=0;d<16;d++){
            simdgroup_matrix<half,8,8> kf;
            simdgroup_load(kf,km+(group.y*nk+k0)*128+d*8,128,ulong2(0),true);
            simdgroup_multiply_accumulate(a,qf[d],kf,a);
        }
        score[fm*MaxKeys+k0+fn]=half(a.thread_elements()[0]*0.127517430824599f);
        score[fm*MaxKeys+k0+fn+1]=half(a.thread_elements()[1]*0.127517430824599f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row=q0+sg;
    float maxv=-INFINITY;
    for(uint k=lane;k<nk;k+=32)maxv=max(maxv,float(score[sg*MaxKeys+k]));
    maxv=simd_max(maxv);
    float sum=0;
    bool is_cohesive=qc[group.y*nq+row]>=settings.y;
    // Protected entries are marked once. Keep eligible probabilities in
    // lane-local registers across the ten bisection iterations, avoiding
    // repeated shared-memory reads, geometry division and cohesion loads.
    float candidate[MaxKeys/32];
    #pragma clang loop unroll(full)
    for(uint j=0;j<MaxKeys/32;j++){
        uint k=lane+32*j;
        float e=k<nk?fast::exp2(float(score[sg*MaxKeys+k])-maxv):0.f;
        sum+=e;
        candidate[j]=k<nk&&is_cohesive&&sparse_far(row,k,tile_width)&&kc[group.y*nk+k]>=settings.y?e:-1.f;
    }
    sum=simd_sum(sum);
    float lo=0.f,hi=1.f;
    if(is_cohesive)for(uint it=0;it<10;it++){
        float cut=(lo+hi)*.5f,drop=0.f;
        #pragma clang loop unroll(full)
        for(uint j=0;j<MaxKeys/32;j++){
            float v=candidate[j];
            if(v>=0.f&&v<cut)drop+=v;
        }
        drop=simd_sum(drop);
        if(drop<=settings.x*sum)lo=cut;else hi=cut;
    }
    uint skipped=0;
    #pragma clang loop unroll(full)
    for(uint j=0;j<MaxKeys/32;j++){
        uint k=lane+32*j;
        if(k<nk){
            float v=candidate[j];
            bool drop=v>=0.f&&v<lo;
            score[sg*MaxKeys+k]=drop?0.f:1.f;skipped+=uint(drop);
        }
    }
    skipped=simd_sum(skipped);
    if(lane==0)atomic_fetch_add_explicit(stats+group.y,skipped,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint empty=0;
    for(uint k=sg*32+lane;k<nk;k+=256){
        uchar bits=0;
        for(uint q=0;q<8;q++)bits|=uchar(uint(score[q*MaxKeys+k])<<q);
        mask[(group.y*(nq/8)+group.x)*nk+k]=bits;
        empty+=uint(bits==0);
    }
    empty=simd_sum(empty);
    if(lane==0)atomic_fetch_add_explicit(stats+group.y+16,empty,memory_order_relaxed);
}

kernel void sparse_screen_3k(device const half* qm [[buffer(0)]],device const half* km [[buffer(1)]],device const float* qc [[buffer(2)]],device const float* kc [[buffer(3)]],device uchar* mask [[buffer(4)]],device atomic_uint* stats [[buffer(5)]],constant uint2& shape [[buffer(6)]],constant float2& settings [[buffer(7)]],constant uint& tile_width [[buffer(8)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup half score[8*1152];
    sparse_screen_large_impl<1152>(qm,km,qc,kc,mask,stats,shape,settings,tile_width,group,lane,sg,score);
}

kernel void sparse_screen_4k(device const half* qm [[buffer(0)]],device const half* km [[buffer(1)]],device const float* qc [[buffer(2)]],device const float* kc [[buffer(3)]],device uchar* mask [[buffer(4)]],device atomic_uint* stats [[buffer(5)]],constant uint2& shape [[buffer(6)]],constant float2& settings [[buffer(7)]],constant uint& tile_width [[buffer(8)]],constant uint& head_start [[buffer(9)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup half score[8*2048];
    group.y+=head_start;
    sparse_screen_large_impl<2048>(qm,km,qc,kc,mask,stats,shape,settings,tile_width,group,lane,sg,score);
}

kernel void attention_sparse_screened(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const uchar* mask [[buffer(4)]],constant AttnShape& s [[buffer(5)]],constant uint& stored [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    attention_impl<false,true,8,true,false,false,false,false,false,false,1,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,nullptr,0.f,nullptr,mask);
}
kernel void attention_sparse_spatial(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const uchar* mask [[buffer(4)]],device const uint* order [[buffer(5)]],constant AttnShape& s [[buffer(6)]],constant uint& stored [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    attention_impl<false,true,8,true,false,false,false,false,false,false,1,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,nullptr,0.f,nullptr,mask,order);
}

kernel void attention_sparse_screened_slice(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const uchar* mask [[buffer(4)]],constant AttnShape& s [[buffer(5)]],constant uint& stored [[buffer(6)]],constant uint& head_start [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    group.y+=head_start;
    attention_impl<false,true,8,true,false,false,false,false,false,false,1,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,nullptr,0.f,nullptr,mask);
}
kernel void attention_sparse_spatial_slice(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const uchar* mask [[buffer(4)]],device const uint* order [[buffer(5)]],constant AttnShape& s [[buffer(6)]],constant uint& stored [[buffer(7)]],constant uint& head_start [[buffer(8)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    group.y+=head_start;
    attention_impl<false,true,8,true,false,false,false,false,false,false,1,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,nullptr,0.f,nullptr,mask,order);
}
#if defined(ANIMA_SPARSE_EXEC_BENCH)
// Reuse exactly the original packed mask and reduction order.
#define SPARSE_EXEC(NAME,G,SKIP,DIRECT,TRANSPOSE) \
kernel void NAME(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const uchar* mask [[buffer(4)]],device const uint* order [[buffer(5)]],constant AttnShape& s [[buffer(6)]],constant uint& stored [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){ \
    threadgroup half4 ks[DIRECT?1:32*136/4],vs[DIRECT?1:32*136/4]; \
    attention_impl<false,true,G,true,false,DIRECT,SKIP,false,false,TRANSPOSE,1,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,nullptr,0.f,nullptr,mask,order);}
SPARSE_EXEC(attention_sparse_g4,4,false,false,false)
SPARSE_EXEC(attention_sparse_skip,8,true,false,false)
SPARSE_EXEC(attention_sparse_g4_skip,4,true,false,false)
SPARSE_EXEC(attention_sparse_direct,4,true,true,false)
SPARSE_EXEC(attention_sparse_transpose,8,true,false,true)
#define SPARSE_PAIR(NAME,SKIP) \
kernel void NAME(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const uchar* mask [[buffer(4)]],device const uint* order [[buffer(5)]],constant AttnShape& s [[buffer(6)]],constant uint& stored [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){ \
    threadgroup half4 ks[64*128/4],vs[64*128/4]; \
    attention_impl<false,true,8,true,false,false,SKIP,false,false,false,2,true,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,nullptr,0.f,nullptr,mask,order);}
SPARSE_PAIR(attention_sparse_pair,false)
SPARSE_PAIR(attention_sparse_pair_skip,true)
#define SPARSE_LOAD(NAME,MATRIX,PAIR) \
kernel void NAME(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const uchar* mask [[buffer(4)]],device const uint* order [[buffer(5)]],constant AttnShape& s [[buffer(6)]],constant uint& stored [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){ \
    threadgroup half4 ks[32*136/4],vs[32*136/4]; \
    attention_impl<false,true,8,true,false,false,false,false,false,false,1,false,false,true,MATRIX,PAIR>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0,nullptr,nullptr,0.f,nullptr,mask,order);}
SPARSE_LOAD(attention_sparse_matrix,true,false)
SPARSE_LOAD(attention_sparse_vector,false,true)
#endif
#if defined(ANIMA_TILE_BENCH_ONLY)
kernel void attention_transpose_k(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],constant uint& stored [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];
    attention_impl<false,true,8,true,false,false,false,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0);
}

kernel void attention_swizzle32(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],constant uint& stored [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
 threadgroup half4 ks[1*32*128/4],vs[1*32*128/4];
 attention_impl<false,true,8,true,false,false,false,false,false,false,1,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0);
}

kernel void attention_swizzle64(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],constant uint& stored [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
 threadgroup half4 ks[2*32*128/4],vs[2*32*128/4];
 attention_impl<false,true,8,true,false,false,false,false,false,false,2,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,k,v,0,0);
}
#endif

// Compact far-cell list and exact 2D neighborhood; one multiplicity-corrected softmax.
kernel void pool_kv_4x4(device const half* k [[buffer(0)]],device const half* v [[buffer(1)]],device half* pk [[buffer(2)]],device half* pv [[buffer(3)]],constant uint2& shape [[buffer(4)]],uint i [[thread_position_in_grid]]){
    uint w=shape.x,h=shape.y,m=w*h,pm=m/16;
    if(i>=16*pm*128)return;
    uint head=i/(pm*128),t=i/128%pm,d=i%128,x=(t%(w/4))*4,y=(t/(w/4))*4;
    uint base=(head*m+y*w+x)*128+d;float a=0.f,b=0.f;
    for(uint dy=0;dy<4;dy++)for(uint dx=0;dx<4;dx++){uint j=base+(dy*w+dx)*128;a+=float(k[j]);b+=float(v[j]);}
    pk[i]=half(a/16.f);pv[i]=half(b/16.f);
}
kernel void attention_local4_slice(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const half* fk [[buffer(4)]],device const half* fv [[buffer(5)]],constant AttnShape& s [[buffer(6)]],constant uint& stored [[buffer(7)]],constant uint3& spatial [[buffer(8)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[32*136/4],vs[32*136/4];group.y+=spatial.z;
    attention_impl<false,true,8,true,false,false,false,false,false,false,1,false,false,false,false,false,true>(q,k,v,out,s,stored,group,lane,sg,tid,ks,vs,fk,fv,spatial.x,spatial.y);
}
