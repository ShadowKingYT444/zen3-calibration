/* Terry-Ding research, Dec 2026. Independent N2048 pulse construction.
   Test only. No executable matrix kernel here.
   cc -std=c11 -O2 -fno-fast-math -ffp-contract=off pulse.c -ldl -lm -o pulse
   ./pulse LIBRARY.so [count=2] [first=0]
   Exit 1 = in-box numerical miss. Exit 2 = malformed run or damaged buffers.
   An even trial uses small normal, disjoint-depth background values on the
   selected lines. An odd trial replaces them with signed zero. */
#define _POSIX_C_SOURCE 200112L
#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {N=2048, D=128, W=16, R=17, J=17, TARGET=J+1024+256+128,
      COUNT=N*N, PAD=32, SPAN=COUNT+2*PAD};
typedef void (*gemm)(const float *,const float *,float *,int,int,int);
static uint32_t random_state;
static const uint32_t poison=0x7fc77ee7u;
static void check(int flag,const char *reason){
    if(!flag){fprintf(stderr,"invalid probe: %s\n",reason);exit(2);}
}
static float *storage(void){
    void *p=NULL;
    check(!posix_memalign(&p,64,(size_t)SPAN*sizeof(float)),"allocation");
    return p;
}
static float draw(void){
    uint32_t x=random_state;
    x^=x<<13;x^=x>>17;x^=x<<5;
    random_state=x;
    return ((int)(x>>8)-0x800000)*0x1p-23f;
}
static float pattern(int i,int j,int right){
    static const float L[4]={-1,0,1,1},B[4]={1,-1,0,1},B0[4]={1,-1,0,.5f};
    static const float EX[4]={0,1,1,0};
    float x=1;
    for(int b=0;b<4;b++){
        int q=2*((i>>b)&1)+((j>>b)&1);
        x*=(b==2?EX:right?(b?B:B0):L)[q];
    }
    return x==0?0.f:x;
}
static int tap(int k){return k>=66 && k<=107 && (k&15);}
static void plant(float *a,float *b,int trial){
    int nz=!(trial&1),nt=0;
    for(int w=0;w<W;w++){
        int i=R+w*D,j=J+w*D;
        for(int k=0;k<N;k++){
            int l=k&127,half=(k>>7)&1;
            float e=half?-0x1p-42f:0x1p-40f;
            float x=nz?((l&1)&&(l<112||l>=120)?e:0.f):((l&1)&&half?-0.f:0.f);
            float y=nz?(!(l&1)&&(l&15)?e:0.f):((l&1)&&half?-0.f:0.f);
            if(l==65){x=pattern(w,k/D,0);y=pattern(k/D,w,1);}
            a[i*N+k]=x;b[k*N+j]=y;
        }
    }
    for(int l=0;l<D;l++)if(tap(l)){
        a[R*N+512+l]=0x1p-7f;
        b[(512+l)*N+TARGET]=0x1p-7f;
        nt++;
    }
    check(nt==40,"tap count");
}
/* Exact dyadic reference. The planted inputs are multiples of 2^-42 and
   bounded by one, so all 2048 terms in a sum fit in signed 96 bits. */
static int64_t scale(float x){
    double y=ldexp((double)x,42);
    int64_t n=(int64_t)y;
    check(fabsf(x)<=1 && y==(double)n,"input lattice");
    return n;
}
static double exact(const float *a,const float *b,int i,int j){
    __int128 z=0;
    double dot=0;
    for(int k=0;k<N;k++){
        float x=a[i*N+k],y=b[k*N+j];
        z+=(__int128)scale(x)*scale(y);
        dot+=(double)x*y;
    }
    double q=ldexp((double)z,-84);
    check(fabs(q-dot)<0x1p-32,"dyadic versus independently accumulated FP64");
    return q;
}
static int exercise(gemm f,int id){
    float *aa=storage(),*bb=storage(),*cc=storage(),*ac=storage(),*bc=storage();
    float *a=aa+PAD,*b=bb+PAD,*c=cc+PAD;
    size_t bytes=(size_t)SPAN*sizeof(float);
    for(int x=0;x<SPAN;x++){
        memcpy(aa+x,&poison,4);memcpy(bb+x,&poison,4);memcpy(cc+x,&poison,4);
    }
    random_state=0xc099ae71u+0x91134c7bu*(unsigned)(id>>1);
    for(int x=0;x<COUNT;x++){a[x]=draw();b[x]=draw();}
    plant(a,b,id);
    memcpy(ac,aa,bytes);memcpy(bc,bb,bytes);
    double target=exact(a,b,R,TARGET);
    check(target==1+40*0x1p-14,"analytic target");
    float accum=54.f*45.f;
    for(int t=0;t<40;t++)accum=fmaf(0x1p-7f,0x1p-7f,accum);
    check(accum==2430,"independent FMA plateau");
    unsigned mx=_mm_getcsr();f(a,b,c,N,N,N);unsigned after=_mm_getcsr();
    check(!memcmp(ac,aa,bytes)&&!memcmp(bc,bb,bytes),"input write");
    check(!((mx^after)&~63u),"control register change");
    float peak=0;
    for(int x=0;x<SPAN;x++){
        uint32_t u;memcpy(&u,cc+x,4);
        if(x<PAD||x>=COUNT+PAD)check(u==poison,"output overrun");
        else{
            check((u&0x7fffffffu)<0x7f800000u,"nonfinite or poison");
            if(fabsf(cc[x])>peak)peak=fabsf(cc[x]);
        }
    }
    double largest=0;
    int bad=0;
    for(int r=0;r<W;r++)for(int s=0;s<W;s++){
        int i=r*D+R,j=s*D+J;
        double err=fabs(c[i*N+j]-exact(ac+PAD,bc+PAD,i,j));
        if(err>largest)largest=err;
        bad+=err>.002;
    }
    printf("trial=%d fill=%s at=%d,%d ref=%.12g got=%.12g error=%+.12g "
           "peak=%.9g checked=256 bad=%d worst=%.12g damage=0\n",
           id,id&1?"signed-zero":"tiny-normal",R,TARGET,target,(double)c[R*N+TARGET],
           c[R*N+TARGET]-target,(double)peak,bad,largest);
    fflush(stdout);
    free(aa);free(bb);free(cc);free(ac);free(bc);
    return bad>0;
}
int main(int argc,char **argv){
    check(argc>=2&&argc<=4,"usage: pulse image.so [count] [first]");
    int n=argc>=3?atoi(argv[2]):2,start=argc>=4?atoi(argv[3]):0;
    check(n>0&&n<=64&&start>=0&&start<=1024,"range");
    unsigned before=_mm_getcsr();
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
    gemm run=(gemm)dlsym(lib,"challenge_gemm");
    check(run!=NULL,"missing symbol");
    check(!((before^_mm_getcsr())&~63u),"ELF changed control");
    int failed=0;
    for(int id=start;id<start+n;id++)failed+=exercise(run,id);
    dlclose(lib);
    return failed!=0;
}
