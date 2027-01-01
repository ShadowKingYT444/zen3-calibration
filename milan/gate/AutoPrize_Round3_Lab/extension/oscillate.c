/* Rank-one inputs with full cancellation and independently rescaled upper
   and lower row groups. Include small coherent subsets spanning all quadrants.
   The reference value is zero because the two K halves cancel exactly. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <stdint.h>
#include <dlfcn.h>
#include <string.h>
static uint64_t state;
static unsigned bits(void){
 state^=state<<13;state^=state>>7;state^=state<<17;return state>>30;
}
static float low(void){return (bits()>>8)*0x1p-24f;}
static float high(void){return .91f+.09f*low();}
static float sign(void){return bits()&1?1.0f:-1.0f;}
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
int main(int argc,char **argv){
 assert(argc>3);
 int n=atoi(argv[2]),samples=atoi(argv[3]),h=n/2;
 state=argc>4?strtoull(argv[4],0,0):78147292111439ULL;
 void *lib=dlopen(argv[1],RTLD_LOCAL|RTLD_NOW);assert(lib);
 gemm f=dlsym(lib,"challenge_gemm");assert(f);
 float *a=aligned_alloc(64,4*n*n),*b=aligned_alloc(64,4*n*n),*c=aligned_alloc(64,4*n*n);
 for(int mode=0;mode<16;mode++){
  int fails=0,which=0,el=0;double worst=0.;
  int active=h>>(mode%4);
  for(int t=0;t<samples;t++){
   float x[n],y[n],p[n];
   float scale=t%2?1000.f:1.f;
   for(int i=0;i<n;i++){
    x[i]=scale*high();y[i]=scale*high();
    if(i%h>=active){x[i]*=low()-.5f;y[i]*=low()-.5f;}
    if(mode<4&&i<h)x[i]*=.67f;
    if(mode>=4&&mode<8&&i>=h)x[i]*=.67f;
    if(mode<12){if(i>=h)x[i]*=-1.f;if(i<h)y[i]*=-1.f;}
    else{x[i]*=sign();y[i]*=sign();}
   }
   for(int q=0;q<h;q++){
    p[q]=(t%8<4?1.f:sign())*(0.5f+0.5f*low());
    p[q+h]=p[q]*(t%4<2?1.f:-1.f);
   }
   for(int q=0;q<n;q++)for(int i=0;i<n;i++){
    a[i*n+q]=x[i]*p[q];
    b[q*n+i]=y[i]*p[q]*(q<h?1.f:-1.f);
   }
   memset(c,255,4*n*n);f(a,b,c,n,n,n);
   for(int i=0;i<n*n;i++){
    double e=fabs(c[i])/(scale*scale);
    if(!isfinite(e))e=INFINITY;
    if(e>worst){worst=e;which=t;el=i;}
    if(e>(n<256?1e-4:n<1024?1e-3:2e-3))fails++;
   }
  }
  printf("%d,%d,%d,%d,%.11g,%d,%d\n",n,mode,samples,fails,worst,which,el);fflush(stdout);
 }
}
