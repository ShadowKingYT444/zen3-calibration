/* Terry-Ding, MIT. Distributed P6 pulse for Q and V changes of K basis. Tensor rank-one filler from work/512/final31/nullpulse.c.
   Mixed orthogonal pairs from work/2048/final31/pulse4.c. Test only.
   cc -std=c11 -O2 -fno-fast-math -ffp-contract=off diagonal.c -ldl -lm -o diagonal
   ./diagonal ./IMAGE.so 2 0
*/
#define _POSIX_C_SOURCE 200112L
#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {N=1024, D=128, W=8, R=17, J=17, TARGET=J+512+256+128,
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
    static const float v[3][2][4]={
        {{-1,0,1,1},{1,-1,0,1}},
        {{-1,1,1,0},{1,0,0,1}},
        {{-1,0,0,1},{1,-1,1,0}}
    };
    float x=59.f/64;
    for(int b=0;b<3;b++)x*=v[b][right][2*((i>>b)&1)+((j>>b)&1)];
    return x==0?0.f:x;
}
static void plant(float *a,float *b,int trial){
    for(int q=0;q<W;q++)for(int k=0;k<N;k++){
        int l=k&127,h=k>>7;
        float s=(h>=4 && (l&4))?-1.f:1.f;
        float x,y;
        if(l<64){
            float t=(((l>>1)^trial)&1)?-1.f:1.f;
            x=.625f*s*((l&1)?t:1);y=.625f*s*((l&1)?1:-t);
        }else if(l<=88&&!(l&7)){
            x=pattern(q,h,0);y=pattern(h,q,1);
        }else{
            x=.625f*(h&1);
            y=.625f*((q&4)?1.f:.5f)*(h&1)*((h&2)?-1.f:1.f);
            if(l>=89&&h==2){
                if(!q)x=0x1.fffffep-8f;
                if(q==7)y=0x1p-7f;
            }
        }
        a[(R+q*D)*N+k]=x;b[k*N+J+q*D]=y;
    }
}
/* Exact dyadic reference. The planted inputs are multiples of 2^-42 and
   bounded by one, so all 1024 terms in a sum fit in signed 96 bits. */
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
    check(target==4*(59./64)*(59./64)+39*0x1.fffffep-15,"analytic target");
    float accum=(4*16.59375f*16.59375f);
    for(int t=0;t<39;t++)accum=fmaf(0x1.fffffep-8f,0x1p-7f,accum);
    check(accum==(4*16.59375f*16.59375f),"independent FMA plateau");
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
           "peak=%.9g checked=64 bad=%d worst=%.12g damage=0\n",
           id,id&1?"odd":"even",R,TARGET,target,(double)c[R*N+TARGET],
           c[R*N+TARGET]-target,(double)peak,bad,largest);
    fflush(stdout);
    free(aa);free(bb);free(cc);free(ac);free(bc);
    return bad>0;
}
int main(int argc,char **argv){
    check(argc>=2&&argc<=4,"usage: diagonal image.so [count] [first]");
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
