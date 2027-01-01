/* MIT, Terry-Ding. Arithmetic balance experiment based on the tile2 packed-panel comparison, no contest kernel.
 * Corrections, all full-reference checks and input preparation are untimed.
 * Uses a three-cycle dependent imul chain as an approximate clock, following
 * the earlier work/zen3ci/repo/leaf.py. Raw nanosecond timings are primary. */
#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <limits.h>
#include <sched.h>
enum { R=126, K=128, W=32, P=256 };
typedef void (*kernel)(const float *,const float *,float *);
#define T(n) extern void tile_##n(const float *,const float *,float *)
T(real); T(pack42); T(space36); T(space38); T(space39); T(space40); T(space41); T(cross39); T(center40); T(stripe38); T(stripe42); T(cross42);
enum { BASE, A_DELTA, REAL, RAW, INTERLEAVED };
typedef struct {const char *name; kernel run; int n, pairs, mode;} test;
static const test tests[]={
 {"real",tile_real,32,32,REAL}, {"twin",tile_real,32,32,REAL},
 {"pack42",tile_pack42,24,42,INTERLEAVED},
 {"space36",tile_space36,24,36,INTERLEAVED},
 {"space38",tile_space38,24,38,INTERLEAVED},
 {"space39",tile_space39,24,39,INTERLEAVED},
 {"space40",tile_space40,24,40,INTERLEAVED},
 {"space41",tile_space41,24,41,INTERLEAVED},
 {"cross39",tile_cross39,24,39,INTERLEAVED},
 {"center40",tile_center40,24,40,INTERLEAVED},
 {"stripe38",tile_stripe38,24,38,INTERLEAVED},
 {"stripe42",tile_stripe42,24,42,INTERLEAVED},
 {"cross42",tile_cross42,24,42,INTERLEAVED}
};
enum { NT=sizeof tests/sizeof tests[0] };
/* The same page offsets are used for all functions on a given launch. */
typedef struct {
 _Alignas(4096) float a[R*K+R+P];
 _Alignas(4096) float b[K*W+W+P];
 _Alignas(4096) float c[R*W+P];
} bank;
static bank pack[NT],mirror;
static float x[R][K],y[K][W];
static double truth[R][W],worst[NT];
static uint32_t rng;
static int oa,ob,oc;
static uint32_t draw(void){
 rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;
}
static float sample(int dyadic,float s){
 if(dyadic)return ((int)(draw()%17)-8)*.125f*s;
 return ((int)(draw()>>8)-8388608)*0x1p-23f*s;
}
static void make_truth(int which,float scale){
 for(int i=0;i<R;i++)for(int k=0;k<K;k++)x[i][k]=sample(which,scale);
 for(int k=0;k<K;k++)for(int j=0;j<W;j++)y[k][j]=sample(which,scale);
 for(int i=0;i<R;i++)for(int j=0;j<W;j++){
  double s=0;for(int k=0;k<K;k++)s+=(double)x[i][k]*y[k][j];
  truth[i][j]=s;
 }
}
static void prep(int id){
 const test q=tests[id];bank *m=pack+id;
 memset(m,0xff,sizeof *m);
 float *a=m->a+oa,*b=m->b+ob;
 int n=q.n,h[K]={0},count=0;
 for(int k=0;k<K;k++){
  static const unsigned char paired[NT][K]={
  [2]={[0]=1,[3]=1,[6]=1,[9]=1,[12]=1,[15]=1,[18]=1,[21]=1,[24]=1,[27]=1,[30]=1,[33]=1,[36]=1,[39]=1,[42]=1,[45]=1,[48]=1,[51]=1,[54]=1,[57]=1,[60]=1,[63]=1,[66]=1,[69]=1,[72]=1,[75]=1,[78]=1,[81]=1,[84]=1,[87]=1,[90]=1,[93]=1,[96]=1,[99]=1,[102]=1,[105]=1,[108]=1,[111]=1,[114]=1,[117]=1,[120]=1,[123]=1},
  [3]={[0]=1,[3]=1,[7]=1,[10]=1,[14]=1,[17]=1,[21]=1,[24]=1,[28]=1,[31]=1,[35]=1,[38]=1,[42]=1,[45]=1,[49]=1,[52]=1,[56]=1,[59]=1,[63]=1,[66]=1,[70]=1,[73]=1,[77]=1,[80]=1,[84]=1,[87]=1,[91]=1,[94]=1,[98]=1,[101]=1,[105]=1,[108]=1,[112]=1,[115]=1,[119]=1,[122]=1},
  [4]={[0]=1,[3]=1,[6]=1,[10]=1,[13]=1,[16]=1,[20]=1,[23]=1,[26]=1,[30]=1,[33]=1,[36]=1,[40]=1,[43]=1,[46]=1,[50]=1,[53]=1,[56]=1,[60]=1,[63]=1,[66]=1,[70]=1,[73]=1,[76]=1,[80]=1,[83]=1,[86]=1,[90]=1,[93]=1,[96]=1,[100]=1,[103]=1,[106]=1,[110]=1,[113]=1,[116]=1,[120]=1,[123]=1},
  [5]={[0]=1,[3]=1,[6]=1,[9]=1,[13]=1,[16]=1,[19]=1,[22]=1,[26]=1,[29]=1,[32]=1,[35]=1,[39]=1,[42]=1,[45]=1,[48]=1,[52]=1,[55]=1,[58]=1,[61]=1,[65]=1,[68]=1,[71]=1,[74]=1,[78]=1,[81]=1,[84]=1,[87]=1,[91]=1,[94]=1,[97]=1,[100]=1,[104]=1,[107]=1,[110]=1,[113]=1,[117]=1,[120]=1,[123]=1},
  [6]={[0]=1,[3]=1,[6]=1,[9]=1,[12]=1,[16]=1,[19]=1,[22]=1,[25]=1,[28]=1,[32]=1,[35]=1,[38]=1,[41]=1,[44]=1,[48]=1,[51]=1,[54]=1,[57]=1,[60]=1,[64]=1,[67]=1,[70]=1,[73]=1,[76]=1,[80]=1,[83]=1,[86]=1,[89]=1,[92]=1,[96]=1,[99]=1,[102]=1,[105]=1,[108]=1,[112]=1,[115]=1,[118]=1,[121]=1,[124]=1},
  [7]={[0]=1,[3]=1,[6]=1,[9]=1,[12]=1,[15]=1,[18]=1,[21]=1,[24]=1,[28]=1,[31]=1,[34]=1,[37]=1,[40]=1,[43]=1,[46]=1,[49]=1,[52]=1,[56]=1,[59]=1,[62]=1,[65]=1,[68]=1,[71]=1,[74]=1,[77]=1,[80]=1,[84]=1,[87]=1,[90]=1,[93]=1,[96]=1,[99]=1,[102]=1,[105]=1,[108]=1,[112]=1,[115]=1,[118]=1,[121]=1,[124]=1},
  [8]={[0]=1,[3]=1,[6]=1,[9]=1,[13]=1,[16]=1,[19]=1,[22]=1,[26]=1,[29]=1,[32]=1,[35]=1,[39]=1,[42]=1,[45]=1,[48]=1,[52]=1,[55]=1,[58]=1,[61]=1,[65]=1,[68]=1,[71]=1,[74]=1,[78]=1,[81]=1,[84]=1,[87]=1,[91]=1,[94]=1,[97]=1,[100]=1,[104]=1,[107]=1,[110]=1,[113]=1,[117]=1,[120]=1,[123]=1},
  [9]={[0]=1,[3]=1,[7]=1,[10]=1,[13]=1,[16]=1,[19]=1,[23]=1,[26]=1,[29]=1,[32]=1,[35]=1,[39]=1,[42]=1,[45]=1,[48]=1,[51]=1,[55]=1,[58]=1,[61]=1,[64]=1,[67]=1,[71]=1,[74]=1,[77]=1,[80]=1,[83]=1,[87]=1,[90]=1,[93]=1,[96]=1,[99]=1,[103]=1,[106]=1,[109]=1,[112]=1,[115]=1,[118]=1,[121]=1,[124]=1},
  [10]={[0]=1,[3]=1,[6]=1,[10]=1,[13]=1,[16]=1,[20]=1,[23]=1,[26]=1,[30]=1,[33]=1,[36]=1,[40]=1,[43]=1,[46]=1,[50]=1,[53]=1,[56]=1,[60]=1,[63]=1,[66]=1,[70]=1,[73]=1,[76]=1,[80]=1,[83]=1,[86]=1,[90]=1,[93]=1,[96]=1,[100]=1,[103]=1,[106]=1,[110]=1,[113]=1,[116]=1,[120]=1,[123]=1},
  [11]={[0]=1,[3]=1,[6]=1,[9]=1,[12]=1,[15]=1,[18]=1,[21]=1,[24]=1,[27]=1,[30]=1,[33]=1,[36]=1,[39]=1,[42]=1,[45]=1,[48]=1,[51]=1,[54]=1,[57]=1,[60]=1,[63]=1,[66]=1,[69]=1,[72]=1,[75]=1,[78]=1,[81]=1,[84]=1,[87]=1,[90]=1,[93]=1,[96]=1,[99]=1,[102]=1,[105]=1,[108]=1,[111]=1,[114]=1,[117]=1,[120]=1,[123]=1},
  [12]={[0]=1,[3]=1,[6]=1,[9]=1,[12]=1,[15]=1,[18]=1,[21]=1,[24]=1,[27]=1,[30]=1,[33]=1,[36]=1,[39]=1,[42]=1,[45]=1,[48]=1,[51]=1,[54]=1,[57]=1,[60]=1,[63]=1,[66]=1,[69]=1,[72]=1,[75]=1,[78]=1,[81]=1,[84]=1,[87]=1,[90]=1,[93]=1,[96]=1,[99]=1,[102]=1,[105]=1,[108]=1,[111]=1,[114]=1,[117]=1,[120]=1,[123]=1}
  };
  int w=q.mode==REAL?(k<64&&!(k&1)):paired[id][k];
  if(w){
   if(k+1>=K||h[k])abort();
   h[k]=1;h[k+1]=-1;count++;
  }
 }
 if(count!=q.pairs)abort();
 for(int i=0;i<R;i++){
  double sum=0;
  for(int k=0;k<K;k++){
   float v=x[i][k];
   if(h[k]>0)sum+=(double)v*x[i][k+1];
   if(h[k]&&q.n==24&&i%3)v-=x[i-1][k];
   int pos=i*K+k;
   if(q.mode==REAL)pos=(i&~1)*128+8*(i&1)+4*(k&56)+(k<64?16:0)+(k&7);
   if(q.mode==INTERLEAVED)pos=(i/3)*384+3*k+(i%3);
   a[pos]=v;
  }
  a[R*K+i]=(float)-sum;
 }
 for(int j=0;j<n;j++){
  double sum=0;
  for(int k=0;k<K;k++){
   if(h[k]>0)sum+=(double)y[k][j]*y[k+1][j];
   int pos=k*n+j;
   if(q.mode==REAL)pos=(k&62)*64+(k>=64?j+(k&1)*64:32+4*(j&16)+2*(j&8)+8*(k&1)+(j&7));
   b[pos]=y[k][j];
  }
  b[K*n+j]=(float)-sum;
 }
}
static int unchanged(float v){
 uint32_t u;memcpy(&u,&v,sizeof u);return u==UINT32_MAX;
}
static int verify(int id,float scale,int exact){
 const test q=tests[id];bank *m=pack+id;prep(id);memcpy(&mirror,m,sizeof *m);
 q.run(m->a+oa,m->b+ob,m->c+oc);
 if(memcmp(mirror.a,m->a,sizeof m->a)||memcmp(mirror.b,m->b,sizeof m->b)){
  fprintf(stderr,"%s changed an input\n",q.name);return 0;
 }
 double peak=0;
 for(int t=0;t<R*W+P;t++){
  int i=(t-oc)/W,j=(t-oc)%W;
  if(t>=oc&&t<oc+R*W&&j<q.n){
   double v=m->c[t];
   /* Raw store kernels defer the two corrections. Check them explicitly. */
   if(q.mode>=REAL)v+=(double)m->a[oa+R*K+i]+m->b[ob+K*q.n+j];
   double e=fabs(v-truth[i][j])/((double)scale*scale);
   if(!isfinite(v)||e>(exact?0.:1.e-4)){
    fprintf(stderr,"%s i=%d j=%d got=%.12g ref=%.12g norm=%.9g\n",q.name,i,j,v,truth[i][j],e);return 0;
   }
   if(e>peak)peak=e;
  }else if(!unchanged(m->c[t])){
   fprintf(stderr,"%s changed padding at %d\n",q.name,t);return 0;
  }
 }
 if(peak>worst[id])worst[id]=peak;
 return 1;
}
static uint64_t clock_ns(clockid_t clk){
 struct timespec t;if(clock_gettime(clk,&t)){perror("clock_gettime");exit(2);}
 return (uint64_t)t.tv_sec*1000000000ull+(uint64_t)t.tv_nsec;
}
#define WALL CLOCK_MONOTONIC_RAW
#define THREAD CLOCK_THREAD_CPUTIME_ID
static double ghz(void){
 uint64_t x=0x123456789abcdef1ull,t=clock_ns(THREAD);
 for(int i=0;i<2048;i++)__asm__ volatile(".rept 64\n imulq %0,%0\n .endr":"+r"(x));
 uint64_t d=clock_ns(THREAD)-t;
 return 3.*64*2048/d;
}
typedef struct {uint64_t wall,cpu;int core0,core1;} timing;
static __attribute__((noinline)) timing measure(int id,int calls){
 const test q=tests[id];bank *m=pack+id;
 const float *a=m->a+oa,*b=m->b+ob;float *c=m->c+oc;
 for(int r=0;r<4;r++)q.run(a,b,c);
 int core0=sched_getcpu();
 uint64_t w=clock_ns(WALL),p=clock_ns(THREAD);
 for(int r=0;r<calls;r++)q.run(a,b,c);
 uint64_t cpu=clock_ns(THREAD)-p,wall=clock_ns(WALL)-w;
 timing result={wall,cpu,core0,sched_getcpu()};return result;
}
static double equiv(uint64_t ns,int id,int calls){return ns*(128.*128)/(calls*(double)R*tests[id].n);}
static long argument(const char *s,long max){
 errno=0;char *end;long z=strtol(s,&end,0);
 if(errno||*end||z<1||z>max){fprintf(stderr,"bad positive integer: %s\n",s);exit(2);}
 return z;
}
int main(int argc,char **argv){
 if(argc>4){fprintf(stderr,"usage: %s [seed [rounds [calls]]]\n",argv[0]);return 2;}
 uint32_t seed=argc>1?(uint32_t)argument(argv[1],UINT32_MAX):340723799u;rng=seed;
 int rounds=argc>2?(int)argument(argv[2],10000):24;
 int calls=argc>3?(int)argument(argv[3],1000000):96;
 oa=16*(1+(draw()%12));ob=16*(1+(draw()%12));oc=16*(1+(draw()%12));
 for(int c=0;c<3;c++){
  float scale=c==1?1000.f:1.f;
  make_truth(c==0,scale);
  for(int id=0;id<NT;id++)if(!verify(id,scale,c==0))return 1;
 }
 for(int id=0;id<NT;id++)fprintf(stderr,"verified %s exact dyadic + uniform 1 and 1000, %d cells, peak %.12g\n",tests[id].name,3*R*tests[id].n,worst[id]);
 printf("seed,round,pair,variant,position,role,kernel,calls,rows,cols,k,tiles_per_call,output_area_per_call,wall_ns,cpu_ns,ghz_est,cycles_per_tile_est,wall_ns_eq128,cpu_ns_eq128,cycles_eq128_est,cpu_gflops,wall_gain_pct,cpu_gain_pct,core_before,core_after,a_offset,b_offset,c_offset,verified_peak\n");
 const int flip=(int)(seed&1);
 for(int t=0;t<rounds;t++){
  int ord[NT];for(int i=0;i<NT;i++)ord[i]=i;
  for(int i=NT-1;i>1;i--){int j=1+draw()%i,k=ord[i];ord[i]=ord[j];ord[j]=k;}
  for(int u=1;u<NT;u++){
   int id=ord[u],first=(t+id+flip)&1,which[2]={0,id};timing q[2];
   double hz=ghz();
   q[first]=measure(which[first],calls);
   q[1-first]=measure(which[1-first],calls);
   hz=(hz+ghz())*.5;
   double wr=100*(equiv(q[0].wall,0,calls)/equiv(q[1].wall,id,calls)-1);
   double cr=100*(equiv(q[0].cpu,0,calls)/equiv(q[1].cpu,id,calls)-1);
   for(int pos=0;pos<2;pos++){
    int side=pos^first,k=which[side],n=tests[k].n,tiles=R/(n==32?2:3);timing a=q[side];
    double wall=equiv(a.wall,k,calls),cpu=equiv(a.cpu,k,calls);
    printf("%"PRIu32",%d,%d,%s,%d,%s,%s,%d,%d,%d,%d,%d,%d,%"PRIu64",%"PRIu64",%.6f,%.5f,%.5f,%.5f,%.5f,%.5f,%.6f,%.6f,%d,%d,%d,%d,%d,%.12g\n",
     seed,t,u,tests[id].name,pos,side?"candidate":"control",tests[k].name,calls,R,n,K,tiles,R*n,a.wall,a.cpu,hz,
     hz*a.cpu/calls/tiles,wall,cpu,hz*cpu,4194304./cpu,wr,cr,a.core0,a.core1,oa*4,ob*4,oc*4,worst[k]);
   }
  }
  fflush(stdout);
 }
 return 0;
}
