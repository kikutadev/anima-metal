#include <metal_stdlib>
using namespace metal;
float3 fx_linear(float3 x){return select(x/12.92f,pow((x+.055f)/1.055f,float3(2.4f)),x>.04045f);}
float3 fx_srgb(float3 x){return select(x*12.92f,1.055f*pow(max(x,0.f),float3(1.f/2.4f))-.055f,x>.0031308f);}
float fx_region(float2 uv,device const float4* r,uint n){
    float v=0.f;
    for(uint j=0;j<n;j++){float4 a=r[j];float2 p=(uv-a.xy)/a.zw;v=max(v,1.f-smoothstep(.65f,1.f,length(p)));}
    return v;
}
kernel void fx_extract(device const uchar4* src [[buffer(0)]],device float4* low [[buffer(1)]],device const float4* regions [[buffer(2)]],constant uint4& s [[buffer(3)]],constant float& threshold [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(i>=s.z*s.w)return;
    uint2 pos=uint2(i%s.z,i/s.z)*4;float3 result=0.f;uint count=0;
    for(uint y=0;y<4;y++)for(uint x=0;x<4;x++){
        uint2 p=pos+uint2(x,y);if(p.x>=s.x||p.y>=s.y)continue;
        float2 uv=(float2(p)+.5f)/float2(s.xy);
        float3 c=fx_linear(float3(src[p.y*s.x+p.x].rgb)/255.f);
        float l=max(c.r,max(c.g,c.b));
        result+=c*smoothstep(threshold,min(1.f,threshold+.2f),l)*fx_region(uv,regions,16);
        count++;
    }
    low[i]=float4(result/max(float(count),1.f),0.f);
}
kernel void fx_blur(device const float4* src [[buffer(0)]],device float4* dst [[buffer(1)]],device const float* weights [[buffer(2)]],constant uint4& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i>=s.x*s.y)return;
    int2 pos=int2(i%s.x,i/s.x);
    float4 c=0.f;
    for(int j=-int(s.z);j<=int(s.z);j++){
        int2 p=pos+(s.w==0?int2(j,0):int2(0,j));
        p=clamp(p,int2(0),int2(s.xy)-1);
        c+=src[p.y*s.x+p.x]*weights[abs(j)];
    }
    dst[i]=c;
}
float3 fx_sample(device const float4* a,float2 uv,uint2 s){
    float2 p=clamp(uv*float2(s)-.5f,0.f,float2(s)-1.f);
    uint2 lo=uint2(p),hi=min(lo+1,s-1);float2 t=fract(p);
    return mix(mix(a[lo.y*s.x+lo.x].rgb,a[lo.y*s.x+hi.x].rgb,t.x),mix(a[hi.y*s.x+lo.x].rgb,a[hi.y*s.x+hi.x].rgb,t.x),t.y);
}
kernel void fx_composite(device const uchar4* src [[buffer(0)]],device uchar4* dst [[buffer(1)]],device const float4* near [[buffer(2)]],device const float4* far [[buffer(3)]],device const float4* protect [[buffer(4)]],constant uint4& s [[buffer(5)]],constant float& strength [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(i>=s.x*s.y)return;
    float2 uv=(float2(i%s.x,i/s.x)+.5f)/float2(s.xy);
    float visibility=1.f-fx_region(uv,protect,16);
    if(visibility<=0.f||strength==0.f){dst[i]=src[i];return;}
    float3 base=fx_linear(float3(src[i].rgb)/255.f);
    float3 light=(.65f*fx_sample(near,uv,s.zw)+.35f*fx_sample(far,uv,s.zw))*strength*visibility;
    float3 room=max(1.f-base,1e-5f);
    float3 c=base+room*(1.f-exp(-light/room));
    dst[i]=uchar4(uchar3(round(clamp(fx_srgb(c),0.f,1.f)*255.f)),src[i].a);
}
