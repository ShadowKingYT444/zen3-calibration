/* Terry-Ding MIT. N512 numerical fixture inspired by our N1024 weight28 pulse
 * and the independent review team's balanced disjoint background.
 * cc -std=c11 -O2 -fno-fast-math -ffp-contract=off pulse_fold.c -ldl -lm -o pulse_fold
 * ./pulse_fold ./candidate.so [0=natural,1=permuted]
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
enum {N=512,W=4,H=128,R=17,J=17,T=J+384,L=N*N,PAD=32};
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
 const int l[4]={-1,0,1,1},r[4]={1,-1,0,1};
 int s=1;
 for(int t=0;t<2;t++)s*=(b?r:l)[2*((i>>t)&1)+((j>>t)&1)];
 return (float)s;
}
static int tap(int l){return l>=68||(l<64&&(l&15)>=12&&!(l&1));}
static void plant(int mode){
 for(int w=0;w<W;w++)for(int k=0;k<N;k++){
  int l=k&127,r=perm(k,mode);
  float x=0,y=0;
  if(l<64&&(l&15)<12){
   float s=(((k>>4)^(k>>7)^(k>>8))&1)&&(k&2)?-1.f:1.f;
   if(l&1)y=s;else x=s;
  }
  if(l>=64&&l<68){x=seed_sign(w,k/H,0);y=seed_sign(k/H,w,1);}
  a[(R+w*H)*N+r]=x;b[r*N+J+w*H]=y;
 }
 int nt=0;
 for(int l=0;l<H;l++)if(tap(l)){
  int r=perm(l,mode);a[R*N+r]=b[r*N+T]=0x1p-8f;nt++;
 }
 assert(nt==68);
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
 assert(peak==1&&lo>32&&hi<158);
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
  if(i==R&&j==T){
   assert(exact==4.+68*0x1p-16);
   printf("mode %d, target (%d,%d) FP64 %.12g, observed %.12g, delta %+.12g\n",
          mode,i,j,exact,c[i*N+j],c[i*N+j]-exact);
  }
  double d=fabs(c[i*N+j]-exact);if(d>.001)misses++;worst=fmax(worst,d);
 }
 printf("checked 16 marked outputs, peak %.12g, failures %d\n",worst,misses);
 dlclose(lib);
 return misses>0;
}
