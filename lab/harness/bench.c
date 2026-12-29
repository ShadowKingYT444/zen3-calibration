// Compile separately, WITHOUT -ffast-math. All matrices row-major.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>
#include <unistd.h>
#include <assert.h>
typedef const float *src;
typedef void (*gemm)(src,src,float*,int,int,int);
static void (*blas)(int,int,int,int,int,int,float,src,int,src,int,float,float*,int);
static void base(src a,src b,float*c,int m,int n,int k){blas(101,111,111,m,n,k,1,a,k,b,n,0,c,n);}
static void initblas(const char *arg){
 const char *path=getenv("BLAS_LIB"); if(!path) path=arg;
 void *h=dlopen(path,RTLD_NOW|RTLD_LOCAL);
 if(!h){fprintf(stderr,"%s\n",dlerror());exit(2);}
 blas=dlsym(h,"scipy_cblas_sgemm");
 if(!blas)blas=dlsym(h,"cblas_sgemm");
 assert(blas);
 int (*nt)(void)=dlsym(h,"scipy_openblas_get_num_threads");
 if(!nt)nt=dlsym(h,"openblas_get_num_threads");
 if(nt)assert(nt()==1);
}
static uint64_t state;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float val(void){
 state ^= state<<13;state ^= state>>7;state ^= state<<17;
 return (float)(int32_t)(state>>32)*0x1p-31f;
}
static void *alloc64(size_t sz){void *p=NULL;if(posix_memalign(&p,64,sz))abort();return p;}
typedef struct {float *raw,*p;size_t count,pre;} buf;
static buf buffer(size_t count,int offset){
 size_t pre=32+offset;
 float *raw=alloc64((pre+count+32)*4);
 memset(raw,0x65,(pre+count+32)*4);
 return (buf){raw,raw+pre,count,pre};
}
static void guards(buf x){
 unsigned char *p=(void*)x.raw;
 for(size_t i=0;i<(x.pre+32)*4;i++)if(p[i+(i>=4*x.pre?4*x.count:0)]!=0x65){fprintf(stderr,"guard damaged\n");exit(1);}
}
// Products of two FP32 values are exactly representable in FP64.
#ifdef EXTERNAL_FP64
extern void strict_reference(src,src,double*,int,int,int);
#define reference strict_reference
#else
static void reference(src a,src b,double*d,int m,int n,int k){
 memset(d,0,(size_t)m*n*sizeof(*d));
 for(int i0=0;i0<m;i0+=32)for(int j0=0;j0<n;j0+=128)
  for(int l=0;l<k;l++)for(int i=i0;i<m&&i<i0+32;i++){
   double x=a[(size_t)i*k+l];
   int end=j0+128<n?j0+128:n;
   for(int j=j0;j<end;j++)d[(size_t)i*n+j]+=x*(double)b[(size_t)l*n+j];
  }
}
#endif
static double check(gemm f,int m,int n,int k,int kind,int off,int sample){
 size_t la=(size_t)m*k,lb=(size_t)k*n,lc=(size_t)m*n;
 buf u=buffer(la,off),v=buffer(lb,off?off+2:0),w=buffer(lc,off?off+4:0);
 float *a=u.p,*b=v.p,*c=w.p;
 float sa=kind==1||kind==5?1000:kind==6?0.001f:1,sb=kind==1||kind==6?1000:kind==5?0.001f:1;
 for(size_t i=0;i<la;i++)a[i]=val()*sa;
 for(size_t i=0;i<lb;i++)b[i]=val()*sb;
 if(kind==2)memset(a,0,la*4);
 if(kind==3)for(int i=0;i<m;i++)for(int j=0;j<k;j++)a[(size_t)i*k+j]=(i==j);
 if(kind==4){
  for(int i=0;i<m;i++)for(int l=1;l<k;l+=2)a[(size_t)i*k+l]=-a[(size_t)i*k+l-1];
  for(int l=1;l<k;l+=2)memcpy(b+(size_t)l*n,b+(size_t)(l-1)*n,n*4);
 }
 if(kind==7){ // sparse inputs with nonuniform magnitudes
  for(size_t i=0;i<la;i++)if(i%11)a[i]*=0.00001f;
  for(size_t i=0;i<lb;i++)if(i%13)b[i]*=0.00001f;
 }
 memset(c,0xff,lc*4);
 float *ac=alloc64(la*4+1),*bc=alloc64(lb*4+1);
 memcpy(ac,a,la*4);memcpy(bc,b,lb*4);
 f(a,b,c,m,n,k);
 guards(u);guards(v);guards(w);
 if(memcmp(ac,a,la*4)||memcmp(bc,b,lb*4)){fprintf(stderr,"input modified\n");exit(1);}
 free(ac);free(bc);
 double *d=NULL;
 if(!sample){d=alloc64(lc*8);reference(a,b,d,m,n,k);}
 double worst=0,limit=n>=1024?2e-3:n>=256?1e-3:1e-4;
 for(size_t t=0;t<(sample?16:lc);t++){
  size_t r=sample?t*(lc-1)/15:t;
  double z=0;
  if(sample){for(int l=0;l<k;l++)z+=(double)a[(r/n)*k+l]*b[(size_t)l*n+r%n];}
  else z=d[r];
  double err=fabs(z-c[r])/(kind==1?1e6:1.);
  if(!isfinite(c[r])||err>limit){
   fprintf(stderr,"FAIL %dx%dx%d kind=%d off=%d idx=%zu got=%.10g ref=%.10g norm_err=%.8g\n",m,n,k,kind,off,r,c[r],z,err);exit(1);
  }
  if(err>worst)worst=err;
 }
 free(d);free(u.raw);free(v.raw);free(w.raw);
 return worst;
}
static volatile double sink;
static double run(gemm f,float*a,float*b,float*c,int m,int n,int k,int batch){
 memset(c,0xff,(size_t)m*n*4);
 double t0=now();
 for(int h=0;h<batch;h++)f(a,b,c,m,n,k);
 double t=now()-t0;
 sink+=c[(m*n)/2];
 return t>0?t:1e-9;
}
static int cmp(const void *x,const void *y){double a=*(const double*)x,b=*(const double*)y;return (a>b)-(a<b);}
static void timed(gemm f,int m,int n,int k,int nt,double sec,int withblas,double err){
 float*a=alloc64((size_t)m*k*4),*b=alloc64((size_t)n*k*4),*c=alloc64((size_t)m*n*4);
 for(int i=0;i<m*k;i++)a[i]=val();
 for(int i=0;i<n*k;i++)b[i]=val();
 double gops=2e-9*m*n*k;
 double x[2][nt];memset(x,0,sizeof(x));int counts[2]={1,1};
 gemm funcs[]={f,base};
 for(int s=0;s<=withblas;s++){
  int t=1; double d;
  run(funcs[s],a,b,c,m,n,k,t);
  while((d=run(funcs[s],a,b,c,m,n,k,t))<sec*.12&&t<1048576)t*=4;
  counts[s]=(int)fmax(fmin(1000.,sec*4./gops),fmax(1.,fmin(10000000.,round(t*sec/d))));
 }
 for(int h=0;h<nt;h++)for(int j=0;j<=withblas;j++){
  int s=withblas?(j^(h&1)):0;
  x[s][h]=gops*counts[s]/run(funcs[s],a,b,c,m,n,k,counts[s]);
 }
 for(int s=0;s<=withblas;s++)qsort(x[s],nt,sizeof(double),cmp);
 double cand=x[0][nt/2],ref=x[1][nt/2];
 printf("%d,%d,%d,%.6f,%.6f,%.7f,%.10g,%.6f,%.6f,%d\n",m,n,k,cand,ref,withblas?cand/ref:0,err,x[0][nt/10],x[0][nt-1-nt/10],counts[0]);fflush(stdout);
 free(a);free(b);free(c);
}
static const int shapes[][3]={{7,7,7},{13,13,13},{15,15,15},{23,23,23},{31,31,31},{45,45,45},{50,50,50},{63,63,63},{100,100,100},{48,48,100},{16,128,128},{128,16,128}};
int main(int argc,char**argv){
 if(argc<3){fprintf(stderr,"bench ./file.so SIZE [quick|full|test|bench|fast] [trials] [milliseconds] [seed]\n");return 2;}
 setenv("OPENBLAS_NUM_THREADS","1",1);setenv("OMP_NUM_THREADS","1",1);
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
 if(!h){fprintf(stderr,"%s\n",dlerror());return 2;}
 gemm f=dlsym(h,"challenge_gemm");assert(f);
 const char*mode=argc>3?argv[3]:"quick";
 int size=atoi(argv[2]),nt=argc>4?atoi(argv[4]):9;
 double sec=argc>5?atof(argv[5])*1e-3:.006;
 state=argc>6?strtoull(argv[6],0,0):((uint64_t)time(NULL)<<16)^getpid();
 if(!state)state=1;
 for(int warm=0;warm<16;warm++)val();
 int full=!strcmp(mode,"full")||!strcmp(mode,"test"),fast=!strcmp(mode,"fast"),test=!strcmp(mode,"test"),bench=!strcmp(mode,"bench");
 assert(nt>0&&nt<=1001&&sec>0&&size>=0&&size<=4096&&(full||fast||bench||!strcmp(mode,"quick")));
 if(!test&&!fast)initblas(DEFAULT_BLAS);
 if(full){
  int tail[][3]={{1,1,1},{9,3,0},{3,5,7},{31,19,13},{17,67,35},{4,9,1},{19,33,23},{64,48,67},{129,127,131}};
  for(int q=0;q<9;q++)check(f,tail[q][0],tail[q][1],tail[q][2],q%8,1,0);
 }
 for(int q=0;q<(size?1:12);q++){
  int m=size?size:shapes[q][0],n=size?size:shapes[q][1],k=size?size:shapes[q][2];
  double err=-1;
  if(!bench)for(int r=0;r<(full?8:1);r++)err=fmax(err,check(f,m,n,k,r,r%2?1+(r%4):0,fast));
  if(!test)timed(f,m,n,k,nt,sec,!fast,err);
  else printf("%d,%d,%d,0,0,0,%.10g,0,0,0\n",m,n,k,err);
 }
 dlclose(h); return 0;
}
