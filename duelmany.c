/* usage: duelmany board pairs seed ref.so cand.so...  Bit-identity check in a child, then paired timing against ref.
   Prints: index ok median_gain_pct wins pairs */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
static uint64_t st;static float val(void){st^=st<<13;st^=st>>7;st^=st<<17;return (float)(int32_t)(st>>32)*0x1p-31f;}
static double cpu(void){struct timespec t;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec*1e9+t.tv_nsec;}
static gemm get(const char*p){void*h=dlopen(p,RTLD_NOW|RTLD_LOCAL);gemm f=h?(gemm)dlsym(h,"challenge_gemm"):0;if(!f)_exit(9);return f;}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
int main(int c,char**v){
 int n=atoi(v[1]),pairs=atoi(v[2]),nc=c-5;size_t z=(size_t)n*n;st=strtoull(v[3],0,10)*0x9E3779B97F4A7C15ull|1;
 float *a,*b,*o,*r;const char*oe=getenv("OFF");size_t off=oe?strtoul(oe,0,10):0;char*mm[4]; /* OFF: byte offset of A, B and C from a page start */
 for(int i=0;i<4;i++){if(posix_memalign((void**)&mm[i],4096,z*4+8192+4096))return 3;mm[i]+=off;}
 a=(float*)mm[0];b=(float*)mm[1];o=(float*)mm[2];r=(float*)mm[3];

 if(getenv("NOHUGE"))for(int i=0;i<4;i++)madvise((void*)((uintptr_t)mm[i]&~4095ul),z*4+4096,MADV_NOHUGEPAGE); /* 4 KB pages for A, B and C unless a kernel asks */
 for(size_t i=0;i<z;i++){a[i]=val();b[i]=val();}
 int any=getenv("ANY")!=0; /* ANY: also time kernels that differ only by rounding, reported as 2 */
 int *ok=calloc(nc,sizeof(int));gemm*f=calloc(nc,sizeof(gemm)),ref=0;
 for(int i=0;i<nc;i++){fflush(stdout);pid_t p=fork();
  if(!p){alarm(20);gemm R=get(v[4]),F=get(v[5+i]);int bad=0;
   for(int k=0;k<3;k++){float s=k==2?1000.f:1.f;if(k)for(size_t j=0;j<z;j++){a[j]=val()*s;b[j]=val()*s;}
    memset(o,255,z*4);memset(r,255,z*4);R(a,b,r,n,n,n);F(a,b,o,n,n,n);if(memcmp(o,r,z*4)){double e=0;for(size_t j=0;j<z;j++){double d=fabs((double)o[j]-r[j])/((double)s*s);if(!(d<=e))e=d;}bad|=(any&&e<(getenv("LOOSE")?6e-3:2e-3))?2:1;}}
   _exit((bad&1)?1:bad);}
  int s;waitpid(p,&s,0);ok[i]=WIFEXITED(s)?(WEXITSTATUS(s)==0?1:WEXITSTATUS(s)==2?2:0):0;}
 ref=get(v[4]);for(int i=0;i<nc;i++)if(ok[i])f[i]=get(v[5+i]);
 int calls=(int)((n<=128?5e5:1.5e6)/(2.0*n*n*n/110));if(calls<1)calls=1;double *g=malloc(sizeof(double)*pairs*nc);
 ref(a,b,o,n,n,n);for(int i=0;i<nc;i++)if(ok[i])f[i](a,b,o,n,n,n);
 for(int p=0;p<pairs;p++){for(size_t j=0;j<z;j+=1+(n>256)*7)a[j]=val();
  for(int q=0;q<nc;q++){int i=(q*7+p)%nc;if(nc%7==0)i=(q+p)%nc;if(!ok[i])continue;double t[2]={0,0};
   for(int h=0;h<4;h++){int w=(h==1||h==2)^(p&1);gemm F=w?f[i]:ref;F(a,b,o,n,n,n);double u=cpu();for(int k=0;k<calls;k++)F(a,b,o,n,n,n);t[w]+=cpu()-u;}
   g[i*pairs+p]=100*(t[0]/t[1]-1);}}
 for(int i=0;i<nc;i++){if(!ok[i]){printf("%d 0 0 0 0\n",i);continue;}int w=0;for(int p=0;p<pairs;p++)w+=g[i*pairs+p]>0;
  qsort(g+i*pairs,pairs,8,cmp);printf("%d %d %.4f %d %d\n",i,ok[i],(g[i*pairs+pairs/2]+g[i*pairs+(pairs-1)/2])/2,w,pairs);}
 return 0;}
