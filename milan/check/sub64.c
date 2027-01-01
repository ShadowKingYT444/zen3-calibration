/* Terry-Ding, MIT. Focused N64 stress for independently scaled depths,
 * informed by our General board's work/0/pivots28/axes.c. Compile with
 * -O2 -mavx2 -fno-fast-math -ffp-contract=off -ldl and assertions enabled. */
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
typedef void (*kernel)(const float*,const float*,float*,int,int,int);
static _Alignas(64) float a[4096],b[4096],c[4096];
int main(int argc,char **argv) {
    int fail=0;
    assert(argc>=2);
    for(int arg=1;arg<argc;arg++) {
        void *so=dlopen(argv[arg],RTLD_NOW|RTLD_LOCAL);
        if(!so){fprintf(stderr,"%s\n",dlerror());return 2;}
        kernel f=(kernel)dlsym(so,"challenge_gemm");
        assert(f);
        unsigned old=_mm_getcsr();
        for(int ftz=0;ftz<2;ftz++) {
            int bad=0;
            float sample=0;
            for(int side=0;side<2;side++) {
                memset(a,0,sizeof a);memset(b,0,sizeof b);memset(c,0xff,sizeof c);
                uint32_t sub=0x00400000u;
                for(int i=0;i<64;i++) {
                    a[64*i]=b[i]=0.5f;
                    float *x=a+64*i+49,*y=b+64*49+i;
                    if(side){*y=0x1p126f;memcpy(x,&sub,sizeof sub);}
                    else {*x=0x1p126f;memcpy(y,&sub,sizeof sub);}
                }
                unsigned env=ftz?0x9fc0u:0x1f80u;
                _mm_setcsr(env);
                f(a,b,c,64,64,64);
                unsigned after=_mm_getcsr();
                _mm_setcsr(old);
                assert(((env^after)&~63u)==0u);
                for(int i=0;i<4096;i++)if(c[i]!=0.75f){bad++;sample=c[i];}
            }
            printf("%s DAZ=%d mismatches=%d/8192 expected=0.75 first_failure=%g\n",argv[arg],ftz,bad,(double)sample);
            fail+=(bad!=0);
        }
        dlclose(so);
    }
    return fail!=0;
}
