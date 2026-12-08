// FP32 text conditioning preserves the original precision policy.
kernel void text_gemm(device const float* a [[buffer(0)]],device const ushort* b [[buffer(1)]],device float* out [[buffer(2)]],constant GemmShape& s [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    constexpr uint BM=32,BN=64,BK=32,LD=40;
    uint r0=g.y*BM,c0=g.x*BN,fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    threadgroup float av[BM*LD],bv[BN*LD];
    simdgroup_matrix<float,8,8> acc[2][4];
    #pragma clang loop unroll(full)
    for(uint i=0;i<2;i++){
      #pragma clang loop unroll(full)
      for(uint j=0;j<4;j++){acc[i][j].thread_elements()[0]=0;acc[i][j].thread_elements()[1]=0;}
    }
    for(uint kk=0;kk<s.k;kk+=BK){
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for(uint i=tid;i<BM*BK/4;i+=128){
       uint r=i/(BK/4),c=(i%(BK/4))*4;
       float4 z=r0+r<s.m?*reinterpret_cast<device const float4*>(a+(r0+r)*s.k+kk+c):float4(0);
       *reinterpret_cast<threadgroup float4*>(av+r*LD+c)=z;
      }
      for(uint i=tid;i<BN*BK/4;i+=128){
       uint r=i/(BK/4),c=(i%(BK/4))*4;
       ushort4 z=c0+r<s.n?*reinterpret_cast<device const ushort4*>(b+(c0+r)*s.k+kk+c):ushort4(0);
       *reinterpret_cast<threadgroup float4*>(bv+r*LD+c)=as_type<float4>(uint4(z)<<16);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for(uint k=0;k<BK;k+=8){
       simdgroup_matrix<float,8,8> aa[2],bb[4];
       #pragma clang loop unroll(full)
       for(uint i=0;i<2;i++){aa[i].thread_elements()[0]=av[(rm+i*16)*LD+k+fn];aa[i].thread_elements()[1]=av[(rm+i*16)*LD+k+fn+1];}
       #pragma clang loop unroll(full)
       for(uint j=0;j<4;j++){bb[j].thread_elements()[0]=bv[(cn+j*16)*LD+k+fm];bb[j].thread_elements()[1]=bv[(cn+j*16+1)*LD+k+fm];}
       #pragma clang loop unroll(full)
       for(uint i=0;i<2;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(acc[i][j],aa[i],bb[j],acc[i][j]);
       }
      }
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<2;i++){
      #pragma clang loop unroll(full)
      for(uint j=0;j<4;j++){
       uint r=r0+rm+i*16,c=c0+cn+j*16;
       if(r<s.m&&c<s.n)out[r*s.n+c]=acc[i][j].thread_elements()[0];
       if(r<s.m&&c+1<s.n)out[r*s.n+c+1]=acc[i][j].thread_elements()[1];
      }
    }
}
kernel void text_norm(device const float* x [[buffer(0)]],device const ushort* w [[buffer(1)]],device float* y [[buffer(2)]],constant NormShape& s [[buffer(3)]],uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
 float a=0;for(uint i=lane;i<s.cols;i+=32){float z=x[row*s.cols+i];a+=z*z;}float inv=rsqrt(simd_sum(a)/float(s.cols)+1e-6f);
 for(uint i=lane;i<s.cols;i+=32)y[row*s.cols+i]=x[row*s.cols+i]*inv*bf(w[i]);
}
struct TextShape{uint nq,nk,qh,kh,d,causal;};
kernel void text_rope(device float* x [[buffer(0)]],device const ushort* w [[buffer(1)]],device const float* cos [[buffer(2)]],device const float* sin [[buffer(3)]],constant TextShape& s [[buffer(4)]],uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
 uint pos=group/s.qh,base=group*s.d;
 float a=0;for(uint i=lane;i<s.d;i+=32){float z=x[base+i];a+=z*z;}float inv=rsqrt(simd_sum(a)/float(s.d)+1e-6f);
 for(uint i=lane;i<s.d/2;i+=32){
  float u=x[base+i]*inv*bf(w[i]),v=x[base+i+s.d/2]*inv*bf(w[i+s.d/2]),c=cos[pos*s.d/2+i],sn=sin[pos*s.d/2+i];
  volatile float ac=u*c,bs=v*sn,as0=u*sn,bc=v*c;x[base+i]=ac-bs;x[base+i+s.d/2]=as0+bc;
 }
}
// Short text sequences: one SIMD group per query/head, no attention matrix.
// Supports causal GQA (Qwen) and bidirectional rectangular attention (adapter).
kernel void text_attention(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],device const float* v [[buffer(2)]],device float* y [[buffer(3)]],constant TextShape& s [[buffer(4)]],uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
 uint pos=group/s.qh,h=group%s.qh,kh=h/(s.qh/s.kh),qb=group*s.d;
 float query[4]={0,0,0,0},acc[4]={0,0,0,0};
 for(uint j=0;j<s.d/32;j++)query[j]=q[qb+j*32+lane];
 float mx=-INFINITY,sum=0,scale=rsqrt(float(s.d));
 uint limit=s.causal?min(s.nk,pos+1):s.nk;
 for(uint t=0;t<limit;t++){
  uint kb=(t*s.kh+kh)*s.d;float dot=0;
  for(uint j=0;j<s.d/32;j++)dot+=query[j]*k[kb+j*32+lane];
  float score=simd_sum(dot)*scale,next=max(mx,score),a=exp(mx-next),b=exp(score-next);
  sum=sum*a+b;mx=next;
  for(uint j=0;j<s.d/32;j++)acc[j]=acc[j]*a+b*v[kb+j*32+lane];
 }
 for(uint j=0;j<s.d/32;j++)y[qb+j*32+lane]=acc[j]/sum;
}
kernel void text_add(device float* x [[buffer(0)]],device const float* y [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n)x[i]+=y[i];}
kernel void text_bias(device float* x [[buffer(0)]],device const ushort* b [[buffer(1)]],constant NormShape& s [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<s.rows*s.cols)x[i]+=bf(b[i%s.cols]);}
kernel void text_swiglu(device float* a [[buffer(0)]],device const float* b [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){if(i<n){float z=a[i];a[i]=(z/(1.f+exp(-z)))*b[i];}}
kernel void text_gelu(device float* a [[buffer(0)]],constant uint& n [[buffer(1)]],uint i [[thread_position_in_grid]]){
 if(i<n){float x=a[i],z=abs(x*0.7071067811865475f),t=1.f/(1.f+0.3275911f*z);
 float e=1.f-(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t*exp(-z*z);
 a[i]=0.5f*x*(1.f+copysign(e,x));}
}
