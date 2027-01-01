/* Terry-Ding MIT. N512 coupled P6(V3) and P7(V3) fixture with rank-one fillers inspired by our N1024 weight28 pulse
 * and the independent review team's balanced disjoint background.
 * cc -std=c11 -O2 -fno-fast-math -ffp-contract=off twins.c -ldl -lm -o twins
 * ./twins ./candidate.so [0=natural,1=permuted]
 * This fixture is a diagnostic, never part of the submitted kernel. */
#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <assert.h>
enum {N=512,W=4,H=128,R=17,J=17,T=J+128,L=N*N,PAD=32};
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
_Alignas(64) static float a[L],b[L],a0[L],b0[L],storage[L+2*PAD];
static uint32_t rng=0xcee42351u;
static float draw(void){
 rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
 return ((int)(rng>>8)-0x800000)*0x1p-23f;
}
static int perm(int k,int mode){
 return !mode?k:(k&15)+4*(k&16)+8*(k&32)+((k&192)>>2)+((k&256)>>1);
}
static float seed_sign(int i,int j,int b){
 const float o[4]={-1,.5f,1,1},p[4]={1,1,-1,-.75f};
 const float l[4]={1,.5f,-1,.5f},r[4]={-1,1,.5f,1};
 return (b?p:o)[2*(i>>1)+(j>>1)]*(b?r:l)[2*(i&1)+(j&1)];
}
/* Direct seeds create two opposite magnitude-272 prefixes.
 * Both then lose 47 negative increments of 2^-16. Their errors add
 * at the intersection of outer C21 and inner C12. */
static void plant(int mode){
 const float u[]={1,1,1,1},v[]={1,.75f,-1,.75f};
 const float w[]={1,-1,1,-1},z[]={1,1,1,1};
 for(int q=0;q<W;q++)for(int k=0;k<N;k++){
  int l=k&127,h=k>>7,r=perm(k,mode);
  float x=0,y=0;
  if(l<64){
   float s=(k&256)&&(k&4)?-1.f:1.f;
   if((l&1)==((l>>1)&1))x=.625f*s;else y=.5f*s;
  }else if(l<81){x=seed_sign(q,h,0);y=seed_sign(h,q,1);}
  else {
   x=.625f*u[q]*v[h];y=.625f*w[h]*z[q];
   if(h>=2&&l>=96&&(l&2))y=-y;
   if(q==0&&h==0)x+=0x1p-8f;
   if(q==1&&(h==0||h==2))y+=0x1p-8f;
  }
  a[(R+q*H)*N+r]=x;b[r*N+J+q*H]=y;
 }
}
static void survey(const float *p,int col){
 double lo=1e9,hi=0,peak=0;
 for(int x=0;x<N;x++)for(int k=0;k<N;k+=256){
  double u=0,v=0;
  for(int j=k;j<k+128;j++){
   double a=p[col?j*N+x:x*N+j],b=p[col?(j+128)*N+x:x*N+j+128];
   u+=(a+b)*(a+b);v+=(a-b)*(a-b);
   peak=fmax(peak,fmax(fabs(a),fabs(b)));
  }
  lo=fmin(lo,fmin(u,v));hi=fmax(hi,fmax(u,v));
 }
 printf("%c peak %.9g, min panel %.9g, max panel %.9g\n",col?'B':'A',peak,lo,hi);
 assert(peak==1);
}
int main(int argc,char **argv){
 assert(argc==2||argc==3);
 int mode=argc==2?1:atoi(argv[2]);
 assert(mode==0||mode==1);
 void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
 if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
 gemm f=(gemm)dlsym(lib,"challenge_gemm");assert(f);
 for(int i=0;i<L;i++){a[i]=draw();b[i]=draw();}
 plant(mode);survey(a,0);survey(b,1);
 memcpy(a0,a,sizeof a);memcpy(b0,b,sizeof b);memset(storage,255,sizeof storage);
 float *c=storage+PAD;
 unsigned env=_mm_getcsr();f(a,b,c,N,N,N);unsigned after=_mm_getcsr();
 assert(!((env^after)&~63u));assert(!memcmp(a,a0,sizeof a)&&!memcmp(b,b0,sizeof b));
 for(int i=0;i<L+2*PAD;i++){
  if(i>=PAD&&i<L+PAD)assert(isfinite(storage[i]));
  else{uint32_t w;memcpy(&w,storage+i,4);assert(w==0xffffffffu);}
 }
 int misses=0;double worst=0;
 for(int u=0;u<W;u++)for(int v=0;v<W;v++){
  int i=R+u*128,j=J+v*128;double exact=0;
  for(int h=0;h<N;h++)exact+=(double)a[i*N+h]*b[h*N+j];
  if(i==R+2*H&&j==T){
   assert(exact==-5.6640625);
   printf("mode %d, target (%d,%d) FP64 %.12g, observed %.12g, delta %+.12g\n",
          mode,i,j,exact,c[i*N+j],c[i*N+j]-exact);
  }
  double d=fabs(c[i*N+j]-exact);if(d>.001)misses++;worst=fmax(worst,d);
 }
 printf("checked 16 marked outputs, peak %.12g, failures %d\n",worst,misses);
 dlclose(lib);
 return misses>0;
}
