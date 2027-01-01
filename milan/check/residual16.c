/* Terry-Ding, MIT. N16 nonzero projection counterexample after the N32 lane.
   Build with -O2 -fno-fast-math -ffp-contract=off -ldl -lm.
   Use a single N16 .so argument. Returns 1 on any error above the challenge bound. */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if defined(__FAST_MATH__)
#error Strict IEEE compilation required
#endif
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
int main(int argc,char **argv){
    if(argc!=2)return 2;
    void *image=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!image)return 2;
    gemm f=(gemm)dlsym(image,"challenge_gemm");
    if(!f)return 2;
    static _Alignas(64) float A[256],B[264],C[256];
    const float data[]={0x1p25f,1,0x1p25f,1,-0x1p25f,0,0x1p25f,0};
    int failed=0;
    for(int h=0;h<=8;h+=8){
        float *b=B+h;
        memset(A,0,sizeof A);memset(B,0,sizeof B);memset(C,0xff,sizeof C);
        for(int i=0;i<16;i++)for(int k=0;k<8;k++)A[16*i+(k^h)]=data[k];
        for(int j=0;j<16;j++)for(int k=0;k<4;k++)b[16*(k^h)+j]=!(k&1)||j<8;
        f(A,b,C,16,16,16);
        double peak=0;
        int bad=0;
        for(int i=0;i<16;i++)for(int j=0;j<16;j++){
            double expected=0x1p26+(j<8?2:0);
            double e=fabs(C[16*i+j]-expected)*0x1p-25;
            if(!isfinite(e))e=INFINITY;
            if(e>1e-4)bad++;
            peak=fmax(e,peak);
        }
        printf("phase=%d peak=%.15g failed=%d row4=(%.9g,%.9g) row12=(%.9g,%.9g)\n",
               h/8,peak,bad,C[64],C[72],C[192],C[200]);
        failed+=bad;
    }
    dlclose(image);
    return failed!=0;
}
