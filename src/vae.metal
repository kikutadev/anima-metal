// Still-image Qwen VAE: collapse causal temporal convolutions to their last tap.
// NHWC half activations, FP32 sums. Implicit im2col in the shared GPU tile.
struct ConvShape{uint h,w,ci,co,k,up;};
template<bool Wide,bool Residual,bool Stripe=false>
inline void vae_conv_impl(device const half* x,device const half* weight,device const half* bias,device half* y,
    constant ConvShape& s,uint2 g,uint tid,uint sg,uint lane,threadgroup half* av,threadgroup half* bv,
    device const half* residual=nullptr,uint core_start=0,uint core_rows=0){
    constexpr uint BM=64,BN=64,BK=32,LD=40;
    uint ow=s.w*s.up,oh=s.h*s.up,m=ow*(Stripe?core_rows:oh),klen=s.k*s.k*s.ci;
    uint r0=g.y*BM,c0=g.x*BN;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    simdgroup_matrix<float,8,8> acc[4][4];
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
      #pragma clang loop unroll(full)
      for(uint j=0;j<4;j++){acc[i][j].thread_elements()[0]=0;acc[i][j].thread_elements()[1]=0;}
    }
    for(uint kk=0;kk<klen;kk+=BK){
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if constexpr(Wide){
        for(uint i=tid;i<BM*BK/8;i+=128){
          uint r=i/(BK/8),c=(i%(BK/8))*8,ix=kk+c,patch=ix/s.ci,ch=ix%s.ci;
          uint4 z=0;
          if(r0+r<m&&ix<klen){
            int yy=int((r0+r)/ow)+int(Stripe?core_start:0)+int(patch/s.k)-int(s.k/2),xx=int((r0+r)%ow)+int(patch%s.k)-int(s.k/2);
            if(yy>=0&&xx>=0&&yy<int(oh)&&xx<int(ow)){
              uint src=(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci+ch;
              z=*reinterpret_cast<device const uint4*>(x+src);
            }
          }
          *reinterpret_cast<threadgroup uint4*>(av+r*LD+c)=z;
        }
        for(uint i=tid;i<BN*BK/8;i+=128){
          uint r=i/(BK/8),c=(i%(BK/8))*8;uint4 z=0;
          if(c0+r<s.co&&kk+c<klen)z=*reinterpret_cast<device const uint4*>(weight+(c0+r)*klen+kk+c);
          *reinterpret_cast<threadgroup uint4*>(bv+r*LD+c)=z;
        }
      }else{
      for(uint i=tid;i<BM*BK/4;i+=128){
        uint r=i/(BK/4),c=(i%(BK/4))*4,ix=kk+c,patch=ix/s.ci,ch=ix%s.ci;
        half4 z=0;
        if(r0+r<m&&ix<klen){
          int yy=int((r0+r)/ow)+int(Stripe?core_start:0)+int(patch/s.k)-int(s.k/2);
          int xx=int((r0+r)%ow)+int(patch%s.k)-int(s.k/2);
          if(yy>=0&&xx>=0&&yy<int(oh)&&xx<int(ow)){
            uint src=(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci+ch;
            z=*reinterpret_cast<device const half4*>(x+src);
          }
        }
        *reinterpret_cast<threadgroup half4*>(av+r*LD+c)=z;
      }
      for(uint i=tid;i<BN*BK/4;i+=128){
        uint r=i/(BK/4),c=(i%(BK/4))*4;half4 z=0;
        if(c0+r<s.co&&kk+c<klen)z=*reinterpret_cast<device const half4*>(weight+(c0+r)*klen+kk+c);
        *reinterpret_cast<threadgroup half4*>(bv+r*LD+c)=z;
      }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for(uint k=0;k<BK;k+=8){
        simdgroup_matrix<half,8,8> aa[4],bb[4];
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++){aa[i].thread_elements()[0]=av[(rm+i*16)*LD+k+fn];aa[i].thread_elements()[1]=av[(rm+i*16)*LD+k+fn+1];}
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){bb[j].thread_elements()[0]=bv[(cn+j*16)*LD+k+fm];bb[j].thread_elements()[1]=bv[(cn+j*16+1)*LD+k+fm];}
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++){
          #pragma clang loop unroll(full)
          for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(acc[i][j],aa[i],bb[j],acc[i][j]);
        }
      }
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
      #pragma clang loop unroll(full)
      for(uint j=0;j<4;j++){
        uint r=r0+rm+i*16,c=c0+cn+j*16;
        if(r<m&&c<s.co){half z=half(acc[i][j].thread_elements()[0]+float(bias[c]));y[r*s.co+c]=Residual?half(float(z)+float(residual[r*s.co+c])):z;}
        if(r<m&&c+1<s.co){half z=half(acc[i][j].thread_elements()[1]+float(bias[c+1]));y[r*s.co+c+1]=Residual?half(float(z)+float(residual[r*s.co+c+1])):z;}
      }
    }
}
#define VAE_CONV(NAME,WIDE) \
kernel void NAME(device const half* x [[buffer(0)]],device const half* weight [[buffer(1)]],device const half* bias [[buffer(2)]],device half* y [[buffer(3)]],constant ConvShape& s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){ \
threadgroup half av[64*40],bv[64*40];vae_conv_impl<WIDE,false>(x,weight,bias,y,s,g,tid,sg,lane,av,bv);}
VAE_CONV(vae_conv,false)
VAE_CONV(vae_conv_wide,true)
kernel void vae_conv_residual(device const half* x [[buffer(0)]],device const half* weight [[buffer(1)]],device const half* bias [[buffer(2)]],device half* y [[buffer(3)]],device const half* residual [[buffer(4)]],constant ConvShape& s [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
threadgroup half av[64*40],bv[64*40];vae_conv_impl<true,true>(x,weight,bias,y,s,g,tid,sg,lane,av,bv,residual);}
// Input contains one halo row on each available side. Output is
// bound at the first core row of the full destination.
kernel void vae_conv_stripe(device const half* x [[buffer(0)]],device const half* weight [[buffer(1)]],device const half* bias [[buffer(2)]],device half* y [[buffer(3)]],constant ConvShape& s [[buffer(4)]],constant uint2& core [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup half av[64*40],bv[64*40];vae_conv_impl<true,false,true>(x,weight,bias,y,s,g,tid,sg,lane,av,bv,nullptr,core.x,core.y);
}
kernel void vae_norm(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],device half* y [[buffer(2)]],constant NormShape& s [[buffer(3)]],constant uint& silu [[buffer(4)]],uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    float a=0;for(uint i=lane;i<s.cols;i+=32){float z=float(x[row*s.cols+i]);a+=z*z;}
    float inv=sqrt(float(s.cols))/max(sqrt(simd_sum(a)),1e-12f);
    for(uint i=lane;i<s.cols;i+=32){float z=float(x[row*s.cols+i])*inv*float(w[i]);y[row*s.cols+i]=half(silu?z/(1.f+exp(-z)):z);}
}
kernel void vae_add(device half* x [[buffer(0)]],device const half* y [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n)x[i]=half(float(x[i])+float(y[i]));}
kernel void vae_split(device const half* x [[buffer(0)]],device half* q [[buffer(1)]],device half* k [[buffer(2)]],device half* v [[buffer(3)]],constant uint& n [[buffer(4)]],uint i [[thread_position_in_grid]]){if(i<n*384){uint r=i/384,c=i%384,src=r*1152+c;q[i]=x[src];k[i]=x[src+384];v[i]=x[src+768];}}

// One 384-channel global VAE attention head, online softmax.
template<uint G,bool Wide,bool Packed=false,bool Shared=false,bool HalfPV=false,bool Local=false>
inline void vae_attention_impl(device const half* q,device const half* k,device const half* v,
    device half* out,constant AttnShape& s,uint2 group,uint lane,uint sg,uint tid,
    threadgroup half4* ks,threadgroup half4* vs,device const half* full=nullptr,uint4 geom=uint4(0)) {
    constexpr uint D=384,BK=16,P=392;
    uint t0=group.x*(G*8)+sg*8,base=group.y*s.tokens*D,kbase=group.y*s.keys*D;
    uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
    simdgroup_matrix<half,8,8> qf[48];
    simdgroup_matrix<float,8,8> acc[48];
    #pragma clang loop unroll(full)
    for(uint d=0;d<48;d++){
        uint ix=base+(t0+fm)*(Packed?3*D:D)+d*8+fn;
        qf[d].thread_elements()[0]=t0+fm<s.tokens?q[ix]:half(0);
        qf[d].thread_elements()[1]=t0+fm<s.tokens?q[ix+1]:half(0);
        acc[d].thread_elements()[0]=0.f;acc[d].thread_elements()[1]=0.f;
    }
    uint pw=0,lx=0,ly=0,lw=0,lh=0,global_count=s.keys,key_count=s.keys;
    if constexpr(Local){
        pw=geom.x/8;
        uint first=geom.z+group.x*(G*8), x=(first%geom.x)/8,y=(first/geom.x)/8;
        lx=x>geom.w?x-geom.w:0; ly=y>geom.w?y-geom.w:0;
        lw=min(pw,x+(G*8)/8+geom.w)-lx;
        lh=min(geom.y/8,y+1+geom.w)-ly;
        global_count=s.keys-lw*lh;
        key_count=global_count+lw*lh*64;
    }
    float rowmax=-INFINITY,rowsum=0.f;
    for(uint start=0;start<key_count;start+=BK){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(Wide){
            for(uint i=tid;i<BK*D/8;i+=G*32){
                uint key=i/(D/8),d=(i%(D/8))*8,ix=kbase+(start+key)*(Packed?3*D:D)+d;
                uint4 kk=0,vv=0;
                if constexpr(Local){
                    uint idx=start+key;
                    if(idx<global_count){
                        uint row_start=ly*pw, middle=lh*(pw-lw), cell=idx;
                        if(idx>=row_start+middle)cell+=lw*lh;
                        else if(idx>=row_start){
                            uint r=idx-row_start, col=r%(pw-lw);
                            cell=(ly+r/(pw-lw))*pw+col+(col>=lx?lw:0);
                        }
                        uint at=cell*1152+d;
                        kk=*reinterpret_cast<device const uint4*>(k+at);
                        vv=*reinterpret_cast<device const uint4*>(v+at);
                    }else if(idx<key_count){
                        uint r=idx-global_count, x=lx*8+r%(lw*8), y=ly*8+r/(lw*8);
                        uint at=(y*geom.x+x)*1152+d;
                        kk=*reinterpret_cast<device const uint4*>(full+at+384);
                        vv=*reinterpret_cast<device const uint4*>(full+at+768);
                    }
                }else if(start+key<s.keys){kk=*reinterpret_cast<device const uint4*>(k+ix);if constexpr(!Shared)vv=*reinterpret_cast<device const uint4*>(v+ix);}
                uint dst=key*(P/4)+d/4;
                ks[dst]=as_type<half4>(kk.xy);ks[dst+1]=as_type<half4>(kk.zw);
                if constexpr(!Shared){vs[dst]=as_type<half4>(vv.xy);vs[dst+1]=as_type<half4>(vv.zw);}
            }
        }else{
        for(uint i=tid;i<BK*D/4;i+=G*32){
            uint key=i/(D/4),d=(i%(D/4))*4,ix=kbase+(start+key)*(Packed?3*D:D)+d;
            ks[key*(P/4)+d/4]=start+key<s.keys?*reinterpret_cast<device const half4*>(k+ix):half4(0);
            vs[key*(P/4)+d/4]=start+key<s.keys?*reinterpret_cast<device const half4*>(v+ix):half4(0);
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half* kt=reinterpret_cast<threadgroup half*>(ks);
        threadgroup half* vt=reinterpret_cast<threadgroup half*>(vs);
        simdgroup_matrix<float,8,8> score[2];
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){score[j].thread_elements()[0]=0.f;score[j].thread_elements()[1]=0.f;}
        #pragma clang loop unroll(full)
        for(uint d=0;d<48;d++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                simdgroup_matrix<half,8,8> kk;
                uint ix=(j*8+fn)*P+d*8+fm;
                kk.thread_elements()[0]=kt[ix];kk.thread_elements()[1]=kt[ix+P];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        // All K readers must finish before the shared tile is overwritten by V.
        if constexpr(Shared){
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint i=tid;i<BK*D/8;i+=G*32){
                uint key=i/(D/8),d=(i%(D/8))*8,ix=kbase+(start+key)*(Packed?3*D:D)+d;
                uint4 vv=0;
                if(start+key<s.keys)vv=*reinterpret_cast<device const uint4*>(v+ix);
                uint dst=key*(P/4)+d/4;
                vs[dst]=as_type<half4>(vv.xy);vs[dst+1]=as_type<half4>(vv.zw);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float next=rowmax;
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint col=start+j*8+fn;
            float a=col<key_count?score[j].thread_elements()[0]*0.073622223f+(Local&&col<global_count?6.f:0.f):-INFINITY;
            float b=col+1<key_count?score[j].thread_elements()[1]*0.073622223f+(Local&&col+1<global_count?6.f:0.f):-INFINITY;
            score[j].thread_elements()[0]=a;score[j].thread_elements()[1]=b;
            float z=max(a,b);z=max(z,simd_shuffle_xor(z,1));z=max(z,simd_shuffle_xor(z,8));next=max(next,z);
        }
        float scale=fast::exp2(rowmax-next),sum=0.f;
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            float a=fast::exp2(score[j].thread_elements()[0]-next),b=fast::exp2(score[j].thread_elements()[1]-next);
            score[j].thread_elements()[0]=a;score[j].thread_elements()[1]=b;
            float z=a+b;z+=simd_shuffle_xor(z,1);z+=simd_shuffle_xor(z,8);sum+=z;
        }
        rowsum=fma(rowsum,scale,sum);rowmax=next;
        #pragma clang loop unroll(full)
        for(uint d=0;d<48;d++){acc[d].thread_elements()[0]*=scale;acc[d].thread_elements()[1]*=scale;}
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            if constexpr(HalfPV){
                simdgroup_matrix<half,8,8> pp;
                pp.thread_elements()[0]=half(score[j].thread_elements()[0]);
                pp.thread_elements()[1]=half(score[j].thread_elements()[1]);
                #pragma clang loop unroll(full)
                for(uint d=0;d<48;d++){
                    simdgroup_matrix<half,8,8> vv;
                    uint ix=(j*8+fm)*P+d*8+fn;
                    vv.thread_elements()[0]=vt[ix];vv.thread_elements()[1]=vt[ix+1];
                    simdgroup_multiply_accumulate(acc[d],pp,vv,acc[d]);
                }
            }else{
            #pragma clang loop unroll(full)
            for(uint d=0;d<48;d++){
                simdgroup_matrix<float,8,8> vv;
                uint ix=(j*8+fm)*P+d*8+fn;
                vv.thread_elements()[0]=float(vt[ix]);vv.thread_elements()[1]=float(vt[ix+1]);
                simdgroup_multiply_accumulate(acc[d],score[j],vv,acc[d]);
            }
            }
        }
    }
    if(t0+fm<s.tokens){
        #pragma clang loop unroll(full)
        for(uint d=0;d<48;d++){
            uint ix=base+(t0+fm)*D+d*8+fn;
            out[ix]=half(acc[d].thread_elements()[0]/rowsum);
            out[ix+1]=half(acc[d].thread_elements()[1]/rowsum);
        }
    }
}

#define VAE_ATTN(NAME,G,WIDE,PACKED) \
kernel void NAME(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]) { \
threadgroup half4 ks[16*392/4],vs[16*392/4];vae_attention_impl<G,WIDE,PACKED>(q,k,v,out,s,group,lane,sg,tid,ks,vs);}
VAE_ATTN(vae_attention,2,false,false)
VAE_ATTN(vae_attention_wide,2,true,false)
VAE_ATTN(vae_attention_group4,4,true,false)
VAE_ATTN(vae_attention_group8,8,true,false)

VAE_ATTN(vae_attention_packed,4,true,true)

VAE_ATTN(vae_attention_packed24,3,true,true)
VAE_ATTN(vae_attention_packed48,6,true,true)

// Same reduction order; reuse one on-chip tile instead of two.
kernel void vae_attention_packed_shared(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 tile[16*392/4];
    vae_attention_impl<4,true,true,true>(q,k,v,out,s,group,lane,sg,tid,tile,tile);
}

kernel void vae_attention_packed_mixed(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],constant AttnShape& s [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[16*392/4],vs[16*392/4];
    vae_attention_impl<4,true,true,false,true>(q,k,v,out,s,group,lane,sg,tid,ks,vs);
}

// Every query remains full resolution. Uniform 2x2 multiplicity cancels
// in softmax, so only mean K/V need to be stored in the packed layout.
kernel void vae_pool_kv(device const half* src [[buffer(0)]],device half* dst [[buffer(1)]],constant uint3& shape [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint w=shape.x,h=shape.y,f=shape.z,n=w*h/(f*f);if(i>=n*768)return;
    uint t=i/768,c=i%768+384,x=(t%(w/f))*f,y=(t/(w/f))*f;
    uint base=(y*w+x)*1152+c;
    float v=0.f;
    for(uint dy=0;dy<f;dy++)for(uint dx=0;dx<f;dx++)v+=float(src[base+(dy*w+dx)*1152]);
    dst[t*1152+c]=half(v/float(f*f));
}

// Far cells retain their 64-token softmax multiplicity; nearby cells are replaced, not duplicated.
kernel void vae_attention_local8(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],device const half* v [[buffer(2)]],device half* out [[buffer(3)]],device const half* full [[buffer(4)]],constant AttnShape& s [[buffer(5)]],constant uint4& geom [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup half4 ks[16*392/4],vs[16*392/4];
    vae_attention_impl<4,true,true,false,false,true>(q,k,v,out,s,group,lane,sg,tid,ks,vs,full,geom);
}
