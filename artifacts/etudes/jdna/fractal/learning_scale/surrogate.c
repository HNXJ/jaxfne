// Step loop of surrogate.py: AdEx cells, delay ring, one byte per plastic synapse, two E->E rules. dt 0.1 ms.
// Additive rule (h = 0), as in the kernel: presynaptic spike  dW = -am*255*x_post;  postsynaptic spike  dW = ap*255*x_pre.
// Gated rule (h > 0): only at a postsynaptic spike whose own trace is >= gate:  dW = ap*255*min(x_pre, 1) - h*W.
// Traces are read before the spikes of the current step are added. A step below one byte is a step of one byte with that probability.
#include <math.h>
#include <stdint.h>
#include <string.h>
static inline uint32_t mix(uint32_t x){x^=x>>16;x*=0x7FEB352Du;x^=x>>15;x*=0x846CA68Bu;x^=x>>16;return x;}
static inline uint8_t bstep(uint8_t c,float d,uint32_t syn,uint32_t salt){
 float u=(float)(mix(syn^salt)>>8)*0x1p-24f, v=(float)c+floorf(d+u); return v<0?0:v>255?255:(uint8_t)v;}
// gated[0..1]: spikes of E cells outside cues, and those of them that pass the gate
void run(int N,int L,int ticks,const int*code,int plastic,const float*par,const float*base,const int*grp,const int*bin,
 const int*o0,const int*opost,const int*orec,const int*odelay,const int*oval,const int*oplas,const uint32_t*osyn,const uint32_t*owkey,
 const int*i0,const int*ie,const int*ipre,float de,float dx,float ap,float am,float h,float gate,
 float*V,float*w,int*ref,float*ge,float*gi,float*x,int*ring,int*t0,uint8_t*W,int*counts,double*gated){
 const float*D=par,*a=par+N,*b=par+2*N; int spk[N]; float I0[N]; uint8_t s[N]; int t=*t0; const float S=0x1p-16f;
 for(int k=0;k<ticks;k++){
  for(int i=0;i<N;i++) I0[i]=base[i]+((grp[i]>=0&&((code[k]>>grp[i])&1))?200.f:0.f);
  for(int q=0;q<50;q++,t++){
   int*re=ring+(size_t)(t%L)*2*N,*ri=re+N;
   for(int i=0;i<N;i++){ge[i]=ge[i]*de+(float)re[i]*S; gi[i]=gi[i]*de+(float)ri[i]*S;}
   memset(re,0,2*N*sizeof(int));
   for(int i=0;i<N;i++){
    float I=ge[i]*(0.f-V[i])+gi[i]*(-80.f-V[i])+I0[i];
    float ar=(V[i]+50.f)/D[i]; ar=ar>20.f?20.f:ar;
    float vc=V[i]+(10.f*(-65.f-V[i])+10.f*D[i]*expf(ar)-w[i]+I)/200.f*0.1f;
    float wa=w[i]+(a[i]*(V[i]+65.f)-w[i])/500.f*0.1f, wr=w[i]-w[i]/500.f*0.1f;
    int act=ref[i]<=0, sp=act&(vc>=-50.f+5.f*D[i]);
    V[i]=(act&&!sp)?vc:-65.f; w[i]=act?(sp?wa+b[i]:wa):wr; ref[i]=sp?50:(ref[i]>0?ref[i]-1:0); s[i]=sp;
   }
   int n=0; for(int i=0;i<N;i++) if(s[i]) spk[n++]=i;
   for(int i=0;i<N;i++) x[i]*=dx;
   for(int j=0;j<n;j++){int p=spk[j]; counts[k*8+bin[p]]++;
    if(grp[p]>=0&&code[k]==0){gated[0]++; gated[1]+=x[p]>=gate;}
    for(int e=o0[p];e<o0[p+1];e++){int f=oplas[e]; int u=f>=0?W[f]*oval[e]:oval[e];
     ring[(size_t)((t+odelay[e])%L)*2*N+orec[e]*N+opost[e]]+=u;
     if(plastic&&f>=0&&h<=0) W[f]=bstep(W[f],-am*255.f*x[opost[e]],osyn[e],mix((uint32_t)t*2u+owkey[e]));}}
   if(plastic) for(int j=0;j<n;j++){int p=spk[j]; if(h>0&&x[p]<gate) continue;
    for(int e=i0[p];e<i0[p+1];e++){int g=ie[e],f=oplas[g]; float r=x[ipre[e]]; if(h>0&&r>1.f) r=1.f;
     float d=ap*255.f*r; if(h>0) d-=h*W[f];
     W[f]=bstep(W[f],d,osyn[g],mix((uint32_t)t*2u+1u+owkey[g]));}}
   for(int j=0;j<n;j++) x[spk[j]]+=1.f;
  }}
 *t0=t;}
