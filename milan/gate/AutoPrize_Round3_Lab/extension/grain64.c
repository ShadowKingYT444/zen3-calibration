/* Inhomogeneous scales across dense 64x64 arrays, including near-zero sections.
   All products are recomputed with strict FP64 before comparison. */
#define DEFAULT_BLAS ""
#define main bench_main
#include "../harness/bench.c"
#undef main
int main(int ac,char**av){
 state=1197131234;const int count=ac-1;gemm f[count];
 for(int j=0;j<count;j++){
  void*h=dlopen(av[1+j],RTLD_NOW|RTLD_LOCAL);if(!h)return 2;
  f[j]=dlsym(h,"challenge_gemm");if(!f[j])return 3;
 }
 float a[4096] __attribute__((aligned(64))),b[4096] __attribute__((aligned(64))),c[4096] __attribute__((aligned(64)));
 double d[4096];int positions[]={7,1515,2741,3944};
 int fail[count];double worst[count];memset(fail,0,sizeof fail);memset(worst,0,sizeof worst);
 for(int t=0;t<256;t++){
  for(int i=0;i<4096;i++){
   a[i]=val()*(t%2?1000.f:.001f);b[i]=val()*(t%2?.001f:1000.f);
  }
  for(int i=0;i<4;i++)for(int j=0;j<8;j++)(t%2?a:b)[positions[i]+j]*=1.e-6f;
  reference(a,b,d,64,64,64);
  for(int j=0;j<count;j++){
   memset(c,255,sizeof c);f[j](a,b,c,64,64,64);
   int bad=0;
   for(int i=0;i<4096;i++){double y=fabs(d[i]-c[i]);if(!(y<=1.e-4))bad++;if(y>worst[j])worst[j]=y;}
   fail[j]+=bad>0;
  }
 }
 for(int j=0;j<count;j++)printf("%s,%d,%.9g\n",av[j+1],fail[j],worst[j]);
}
