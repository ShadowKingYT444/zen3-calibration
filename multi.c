/* Interleaved whole-call timing of many challenge_gemm libraries in one process.
   usage: multi board rounds seed block_ms lib... ; prints one row per block. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
static const int shapes[12][3]={{7,7,7},{13,13,13},{15,15,15},{23,23,23},{31,31,31},{45,45,45},
 {50,50,50},{63,63,63},{100,100,100},{48,48,100},{16,128,128},{128,16,128}};
static uint64_t st;
static uint64_t rnd(void){st^=st<<13;st^=st>>7;st^=st<<17;return st;}
static float val(void){return (float)(int32_t)(rnd()>>32)*0x1p-31f;}
static double clk(clockid_t c){struct timespec t;clock_gettime(c,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static void *mem(size_t n){void *p;if(posix_memalign(&p,64,n))abort();return p;}
/* one-cycle dependent adds: estimates the core clock in GHz */
static double ghz(void){
 uint64_t x=1,y=3,n=200000;double t=clk(CLOCK_MONOTONIC);
 for(uint64_t i=n;i;i--)__asm__ volatile("add %1,%0\n\tadd %1,%0\n\tadd %1,%0\n\tadd %1,%0\n\tadd %1,%0\n\tadd %1,%0\n\tadd %1,%0\n\tadd %1,%0":"+r"(x):"r"(y));
 return 8.0*n/(clk(CLOCK_MONOTONIC)-t)/1e9;
}
int main(int argc,char**argv){
 if(argc<6)return 2;
 int board=atoi(argv[1]),rounds=atoi(argv[2]),nl=argc-5;st=strtoull(argv[3],0,10)*0x9E3779B97F4A7C15ull|1;
 double block=atof(argv[4])*1e-3;gemm *f=malloc(nl*sizeof*f);int *ord=malloc(nl*sizeof*ord);double sink=0;
 for(int i=0;i<nl;i++){void*h=dlopen(argv[5+i],RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"%s\n",dlerror());return 2;}
  f[i]=(gemm)dlsym(h,"challenge_gemm");if(!f[i])return 2;ord[i]=i;}
 printf("lib,m,n,k,round,calls,cpu_ns,wall_ns,ghz\n");
 for(int q=0;q<(board?1:12);q++){
  int m=board?board:shapes[q][0],n=board?board:shapes[q][1],k=board?board:shapes[q][2];
  size_t sa=(size_t)m*k,sb=(size_t)k*n,sc=(size_t)m*n;
  /* large boards: private buffers per library, so page advice by one cannot help another */
  int own=board>=512?nl:1;float **A=malloc(own*sizeof*A),**Bb=malloc(own*sizeof*Bb),**C=malloc(own*sizeof*C);
  for(int i=0;i<own;i++){A[i]=mem(sa*4+64);Bb[i]=mem(sb*4+64);C[i]=mem(sc*4+64);}
  float*a=A[0],*b=Bb[0],*c=C[0];
  double est=2.0*m*n*k/110e9;int calls=(int)(block/est);if(calls<1)calls=1;
  for(int r=0;r<rounds;r++){
   for(size_t i=0;i<sa;i++)a[i]=val();
   for(size_t i=0;i<sb;i++)b[i]=val();
   for(int i=1;i<own;i++){memcpy(A[i],A[0],sa*4);memcpy(Bb[i],Bb[0],sb*4);}
   for(int i=nl-1;i>0;i--){int j=rnd()%(i+1),t=ord[i];ord[i]=ord[j];ord[j]=t;}
   double g=ghz();
   for(int o=0;o<nl;o++){
    int l=ord[o],warm=calls/8+1;if(own>1){a=A[l];b=Bb[l];c=C[l];}memset(c,255,sc*4);
    for(int h=0;h<warm;h++)f[l](a,b,c,m,n,k);
    double w=clk(CLOCK_MONOTONIC),u=clk(CLOCK_PROCESS_CPUTIME_ID);
    for(int h=0;h<calls;h++)f[l](a,b,c,m,n,k);
    u=clk(CLOCK_PROCESS_CPUTIME_ID)-u;w=clk(CLOCK_MONOTONIC)-w;
    sink+=c[(r*101)%sc];
    printf("%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.4f\n",l,m,n,k,r,calls,u/calls*1e9,w/calls*1e9,g);
   }
  }
  /* accuracy: one untimed call per library against FP64, inputs still the last round's */
  if(!getenv("ACC"))goto next;
  a=A[0];b=Bb[0];c=C[0];double *d=calloc(sc,sizeof*d);
  for(int i=0;i<m;i++)for(int h=0;h<k;h++){double x=a[(size_t)i*k+h];for(int j=0;j<n;j++)d[(size_t)i*n+j]+=x*(double)b[(size_t)h*n+j];}
  for(int l=0;l<nl;l++){memset(c,255,sc*4);f[l](a,b,c,m,n,k);double e=0;
   for(size_t i=0;i<sc;i++){double x=fabs((double)c[i]-d[i]);if(!(x<=e))e=x;}
   fprintf(stderr,"ACC,%d,%d,%d,%d,%.4g\n",l,m,n,k,e);}
  free(d);
  next:fflush(stdout);for(int i=0;i<own;i++){free(A[i]);free(Bb[i]);free(C[i]);}free(A);free(Bb);free(C);
 }
 return isfinite(sink)?0:12;
}
