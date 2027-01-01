/* Terry-Ding, MIT. Independent test of overflow and pre-existing sticky flags.
   cc -O2 -march=native -ffp-contract=off -fno-fast-math sticky.c -ldl -lm -o sticky
   ./sticky 32 IMAGE.so [IMAGE.so ...]
   Allows any n=16, 32 or 64. No timing or settings persist. */
#include <assert.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__FAST_MATH__) || defined(NDEBUG)
#error Requires strict arithmetic and assertions
#endif
enum {MAX=64*64};
static _Alignas(64) float aa[MAX+64],bb[MAX+64],cc[MAX+64],base[MAX],a0[MAX],b0[MAX];
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
static uint32_t rng;
static float sample(void){
    rng=rng*1664525u+1013904223u;
    return ((int)(rng>>8)-8388608)*0x1p-23f;
}
static int check(int n,gemm f,unsigned flags,float *a,float *b,float *c){
    int nn=n*n;
    memcpy(a0,a,4*nn);memcpy(b0,b,4*nn);
    for(int p=-1;p<=nn;p++)c[p]=p<0||p==nn?-56.5f:NAN;
    _mm_setcsr(flags);
    f(a,b,c,n,n,n);
    unsigned after=_mm_getcsr();
    _mm_setcsr(0x1f80);
    assert(!(flags&~after)&&!((flags^after)&~63u));
    assert(c[-1]==-56.5f&&c[nn]==-56.5f);
    assert(!memcmp(a0,a,4*nn)&&!memcmp(b0,b,4*nn));
    for(int p=0;p<nn;p++)assert(isfinite(c[p]));
    return after;
}
int main(int argc,char**argv){
    assert(argc>=3);
    int n=atoi(argv[1]);assert(n==16||n==32||n==64);
    unsigned original=_mm_getcsr();
    _mm_setcsr(0x1f80);
    for(int q=2;q<argc;q++){
        void *lib=dlopen(argv[q],RTLD_NOW|RTLD_LOCAL);assert(lib);
        gemm f=(gemm)dlsym(lib,"challenge_gemm");assert(f);
        int total=0,raised=0,marked=0,overflowcalls=0;
        rng=0x3c09aa12;
        for(int mode=0;mode<2;mode++)for(int off=0;off<2;off++){
            unsigned csr=mode?0x9fc0:0x1f80;
            float*a=aa+off,*b=bb+5*off,*c=cc+16+9*off;
            for(int p=0;p<n*n;p++){a[p]=sample();b[p]=sample();}
            for(int flags=0;flags<64;flags++){
                check(n,f,csr|flags,a,b,c);
                if(!flags)memcpy(base,c,n*n*4);
                else assert(!memcmp(c,base,n*n*4));
                total++;
            }
            int different=0;
            for(int i=0;i<n;i++)for(int j=0;j<n;j++){
                double s=0;
                for(int k=0;k<n;k++)s+=(double)a[n*i+k]*b[n*k+j];
                assert(fabs(c[n*i+j]-s)<=1.e-4);
                different+=c[n*i+j]!=(float)s;
            }
            marked+=different!=0;
            for(int k=0;k<n-1;k++){
                int i=(17*k+5)%n,j=(13*k+7)%n;
                for(int p=0;p<n*n;p++){a[p]=sample();b[p]=sample();}
                for(int d=0;d<n;d++){a[n*i+d]=0;b[n*d+j]=0;}
                a[n*i+k]=a[n*i+k+1]=b[n*k+j]=0x1p100f;
                b[n*(k+1)+j]=-0x1p100f;
                unsigned after=check(n,f,csr,a,b,c);
                raised+=!!(after&8);
                assert(c[i*n+j]==0.f);
                memcpy(base,c,n*n*4);
                check(n,f,csr|9,a,b,c);
                assert(!memcmp(base,c,n*n*4));
                overflowcalls+=2;
            }
        }
        printf("%s n=%d sticky_equal=%d unequal_to_double=%d/4 cancellation=%d overflow_flag=%d\n",
            argv[q],n,total,marked,overflowcalls,raised);
        assert(raised>0&&marked>0);
        dlclose(lib);
    }
    _mm_setcsr(original);
    return 0;
}
