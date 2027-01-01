/* Terry-Ding, MIT. Test the post-store warning path in isolation.
 * Compile this caller with -O2 -mavx2 -fno-fast-math -ffp-contract=off -ldl. */
#include <dlfcn.h>
#include <math.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#if defined(__FAST_MATH__) || defined(NDEBUG)
#error Build the test with strict floating point, with assertions enabled.
#endif

typedef void (*kernel)(const float *,const float *,float *,int,int,int);
static _Alignas(64) float a[4096],b[4096],aa[4096],bb[4096],out[4160],clean[4096],oracle[4096];
static uint32_t state=0xb2b476c7u;
static float getval(void) {
    state ^= state<<13; state ^= state>>17; state ^= state<<5;
    return (float)(state >> 8)*0x1p-23f-1.0f;
}
static void reset(int overflow) {
    for(int n=0;n<4096;n++) { a[n]=getval();b[n]=getval(); }
    if(overflow) {
        /* First two direct updates in the retained loop are at 49 and 33.
         * They overflow with opposite signs. The exact result is zero. */
        for(int k=0;k<64;k++) {a[k]=0;b[64*k]=0;}
        a[49]=0x1p100f;a[33]=-0x1p100f;
        b[49*64]=b[33*64]=0x1p50f;
    }
    memcpy(aa,a,sizeof a);memcpy(bb,b,sizeof b);
    for(int i=0;i<64;i++)for(int j=0;j<64;j++){
        double z=0;
        for(int k=0;k<64;k++)z+=(double)a[i*64+k]*b[k*64+j];
        oracle[i*64+j]=(float)z;
    }
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    void *so=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!so){fprintf(stderr,"%s\n",dlerror());return 2;}
    kernel f=(kernel)dlsym(so,"challenge_gemm");assert(f);
    unsigned old=_mm_getcsr();
    int calls=0;
    for(int kind=0;kind<2;kind++){
        reset(kind);
        for(int i=0;i<3;i++)for(int ftz=0;ftz<2;ftz++)for(int warn=0;warn<4;warn++){
            const unsigned flags[]={0,1,8,9};
            unsigned env=(ftz?0x9fc0u:0x1f80u)|flags[warn];
            int off=16+(i==1?8:i==2?1:0);
            float *c=out+off;
            memset(out,0xa5,sizeof out);
            for(int r=0;r<4096;r++)c[r]=NAN;
            _mm_setcsr(env);
            f(a,b,c,64,64,64);
            unsigned after=_mm_getcsr();
            _mm_setcsr(old);
            assert(((env^after)&~63u)==0);
            assert(!memcmp(aa,a,sizeof a)&&!memcmp(bb,b,sizeof b));
            for(int t=0;t<4160;t++)if(t<off||t>=off+4096){
                uint32_t w;memcpy(&w,out+t,4);assert(w==0xa5a5a5a5u);
            }
            int nonref=0;
            for(int t=0;t<4096;t++){
                assert(isfinite(c[t]));
                nonref+=c[t]!=oracle[t];
                if(!kind)assert(fabs((double)c[t]-oracle[t])<1.0e-4);
            }
            if(kind) {
                assert(!nonref && c[0]==0.0f && (after&8));
            } else {
                assert(nonref>1000);
                if(!warn)memcpy(clean,c,sizeof clean);
                else assert(!memcmp(clean,c,sizeof clean));
            }
            calls++;
        }
    }
    printf("%d calls passed, three store paths, gradual and flush, all four stale invalid/overflow combinations\n",calls);
    return 0;
}
