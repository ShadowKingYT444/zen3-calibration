/* prof board seconds lib.so : sample the program counter with a 200 us real-time timer; prints raw offsets into lib.so */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include <ucontext.h>
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
#define CAP 400000
static uintptr_t pc[CAP];static volatile long np;static volatile int on;
static void h(int s,siginfo_t*i,void*u){(void)s;(void)i;if(on&&np<CAP)pc[np++]=((ucontext_t*)u)->uc_mcontext.gregs[REG_RIP];}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int c,char**v){(void)c;int n=atoi(v[1]);double sec=atof(v[2]);size_t z=(size_t)n*n;void*l=dlopen(v[3],RTLD_NOW);gemm f=l?(gemm)dlsym(l,"challenge_gemm"):0;if(!f)return 9;
 struct link_map*m;dlinfo(l,RTLD_DI_LINKMAP,&m);float*a,*b,*o;if(posix_memalign((void**)&a,64,z*4)||posix_memalign((void**)&b,64,z*4)||posix_memalign((void**)&o,64,z*4))return 3;
 uint64_t s=88172645463325252ull;for(size_t i=0;i<z;i++){s^=s<<13;s^=s>>7;s^=s<<17;a[i]=(int32_t)s*0x1p-31f;b[i]=(int32_t)(s>>32)*0x1p-31f;}
 for(int i=0;i<5;i++)f(a,b,o,n,n,n);
 struct sigaction x={0};x.sa_sigaction=h;x.sa_flags=SA_SIGINFO|SA_RESTART;sigaction(SIGALRM,&x,0);
 double t=now();long k=0;while(now()-t<sec/3){f(a,b,o,n,n,n);k++;}double base=(now()-t)/k;     /* unprofiled call time */
 struct itimerval q={{0,200},{0,200}};setitimer(ITIMER_REAL,&q,0);on=1;t=now();k=0;while(now()-t<sec){f(a,b,o,n,n,n);k++;}on=0;double pt=(now()-t)/k;
 memset(&q,0,sizeof q);setitimer(ITIMER_REAL,&q,0);printf("# %.9f %.9f %ld\n",base,pt,np);for(long i=0;i<np;i++)printf("%lx\n",(unsigned long)(pc[i]-m->l_addr));return 0;}
