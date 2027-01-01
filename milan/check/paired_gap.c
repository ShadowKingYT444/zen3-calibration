/* Terry-Ding, MIT. Regression for a gate using the largest signed
   projections. Related opposing-pair examples in work/qa/final31.
   Link against a standalone challenge_gemm and compile this file
   with strict FP. Test buffers include one mutable output offset. */
#include <stdio.h>
#include <string.h>
#include <math.h>
#if defined(__FAST_MATH__)
#error Compile the test translation unit with strict FP.
#endif
extern void challenge_gemm(const float*,const float*,float*,int,int,int);
enum { N=128, NN=N*N };
_Alignas(64) static float A[NN],B[NN],C[NN+17],copyA[NN],copyB[NN];
int main(void){
    A[118*N]=A[118*N+1]=A[118*N+8]=0x1p14f;
    A[118*N+9]=-0x1p14f;
    B[8*N+120]=0x1p-14f;
    A[80*N]=A[80*N+8]=B[72]=B[8*N+72]=0x1p-14f;
    memcpy(copyA,A,sizeof A);memcpy(copyB,B,sizeof B);
    int failed=0;
    for(int off=0;off<2;off++){
        for(int x=0;x<NN+17;x++)C[x]=-123.f;
        float *c=C+off;
        challenge_gemm(A,B,c,N,N,N);
        int bad=0,damage=memcmp(copyA,A,sizeof A)!=0||memcmp(copyB,B,sizeof B)!=0;
        for(int k=0;k<NN+17;k++)if((k<off||k>=off+NN)&&C[k]!=-123.f)damage++;
        for(int i=0;i<NN;i++){
            double want=i==118*N+120?1:i==118*N+72?2:
                        i==80*N+120?0x1p-28:i==80*N+72?0x1p-27:0;
            bad+=!(fabs((double)c[i]-want)<=1.e-4);
        }
        printf("offset %d, C[118,120] %.9g vs 1, C[118,72] %.9g vs 2, bad %d damage %d\n",
               off,c[118*N+120],c[118*N+72],bad,damage);
        failed|=bad||damage;
    }
    return failed;
}
