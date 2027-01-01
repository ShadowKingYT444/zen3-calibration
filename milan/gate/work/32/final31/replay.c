/* Terry-Ding, MIT. Oracle for the packed-difference kernels.
   cc -O3 -fno-fast-math -ffp-contract=off -march=native replay.c -o replay -ldl -lm
   ./replay image.so [image.so ...]
   The optional "projection" argument reports only the cancellation counterexample. */
#include <assert.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__FAST_MATH__) || defined(NDEBUG)
#error Use strict arithmetic and assertions for the oracle
#endif
enum { N=32, L=N*N, PACK=0, PLAIN=1, WIDE=2 };
typedef void (*gemm)(const float *,const float *,float *,int,int,int);
static _Alignas(64) float aa[L+64],bb[L+64],cc[L+64],a0[L],b0[L];
static uint32_t rng;
static uint32_t bits(float f){uint32_t v; memcpy(&v,&f,4); return v;}
static float rnd(void){
    rng=rng*1664525u+1013904223u;
    return ((int)(rng>>8)-8388608)*0x1p-23f;
}
static void cancellation(float *a,float *b){
    memset(a,0,4*L); memset(b,0,4*L);
    a[15*N]=a[15*N+1]=a[15*N+9]=1.f;
    a[15*N+8]=-1.f;
    for(int j=0;j<N;j++) b[j]=b[N+j]=0x1p-25f;
}
static int route(const float *a,const float *b,int dir,double *x,double *y){
    float ax[N]={0},ma=0,mb=0;
    for(int p=0;p<L;p++){
        ax[p%N]=fmaxf(ax[p%N],fabsf(a[p]));
        ma=fmaxf(ma,fabsf(a[p])); mb=fmaxf(mb,fabsf(b[p]));
    }
    *x=ma; *y=mb;
    if(dir||ma<0x1p-44f||mb<0x1p-44f||ma>=0x1p48f||mb>=0x1p48f)return WIDE;
    if(abs((int)bits(ma)-(int)bits(mb))>4194304)return PLAIN;
    for(int k=0;k<N;k++)if(ax[k]*2.f<ma)return PLAIN;
    return PACK;
}
static float replay(const float *a,const float *b,int i,int j,int pass,double ref){
    const float *row=a+N*i,*prev=a+N*(i&~1);
    b+=j;
    if(pass==WIDE)return (float)ref;
    if(pass==PLAIN){
        float z=row[0]*b[0];
        for(int k=1;k<N;k++)z=fmaf(row[k],b[k*N],z);
        return z;
    }
    float q[8],sy=0.f;
    for(int k=0;k<8;k++){
        q[k]=row[k]*row[k+8];
        sy=fmaf(b[k*N],b[(k+8)*N],sy);
    }
    for(int step=1;step<8;step*=2)
        for(int k=0;k<8;k+=2*step)q[k]+=q[k+step];
    float z=q[0]+sy;
    for(int k=0;k<8;k++){
        float r=prev[k]-b[(k+8)*N],s=prev[k+8]-b[k*N];
        if(i&1){r+=row[k]-prev[k]; s+=row[k+8]-prev[k+8];}
        z=fmaf(-r,s,z);
        int d=16+2*k;
        z=fmaf(row[d],b[d*N],z); z=fmaf(row[d+1],b[(d+1)*N],z);
    }
    return z;
}
static void populate(float *a,float *b,int t){
    for(int p=0;p<L;p++){a[p]=rnd();b[p]=rnd();}
    if(t<24){
        const float scale[3]={1.f,.001f,1000.f};
        for(int p=0;p<L;p++){a[p]*=scale[t/8];b[p]*=scale[t/8];}
    } else if(t<88){
        int k=(t-24)/2;
        for(int i=0;i<N;i++)a[i*N+k]=0.f;
        a[k]=(t&1)?.5f:0x1.fffffep-2f;
        a[(k+1)%N]=1.f;
        b[7]=1.f;
    } else if(t<96){
        int z=t-88;float x=(z&1)?0x1.800002p0f:1.5f;
        if(z&2){a[39]=1.f;b[323]=(z&4)?-x:x;}
        else {b[623]=1.f;a[624]=(z&4)?-x:x;}
    } else if(t==96)cancellation(a,b);
    else if(t<105){
        const float sa[8]={1,1000,.001f,0,1,0x1p-90f,0x1p103f,1};
        const float sb[8]={.001f,.001f,1000,1,0,0x1p90f,0x1p-103f,1};
        for(int p=0;p<L;p++){a[p]*=sa[t-97];b[p]*=sb[t-97];}
        if(t==104)for(int p=0;p<L;p++){
            a[p]*=(p%N<16)?0x1p20f:0x1p-20f;
            b[p]*=(p/N<16)?0x1p-20f:0x1p20f;
        }
    } else if(t<137){
        for(int p=0;p<L;p++){
            a[p]=copysignf(1.49999f-.00001f*fabsf(a[p]),(t&1)?a[p]:1.f);
            b[p]=copysignf(.99999f+.00001f*fabsf(b[p]),(t&2)?b[p]:1.f);
        }
        a[(37*t)%L]=1.5f; b[(101*t)%L]=1.f;
    } else {
        int p=t-137;
        (p<L?a:b)[p%L]=(p&1)?-1000.f:1000.f;
    }
}
static void check(gemm f,unsigned csr,int t,int *calls,double *peak){
    _mm_setcsr(csr);
    float *a=aa+t%16,*b=bb+((t*13+3)%16),*c=cc+16+((t*17+5)%16);
    populate(a,b,t);
    double x,y;
    int path=route(a,b,csr&0x6000u,&x,&y);
    calls[path]++;
    if(t<24)assert(path==((csr&0x6000u)?WIDE:PACK));
    if(t>=137)assert(path==PLAIN);
    memcpy(a0,a,4*L);memcpy(b0,b,4*L);
    for(int p=-1;p<=L;p++)c[p]=(p<0||p==L)?-101.f:NAN;
    f(a,b,c,N,N,N);
    assert(c[-1]==-101.f&&c[L]==-101.f);
    assert(!memcmp(a,a0,4*L)&&!memcmp(b,b0,4*L));
    assert(!((_mm_getcsr()^csr)&~0x3fu));
    int total=t>=137?16:L;
    int markers=0;
    for(int s=0;s<total;s++){
        int p=t>=137?(s*187+t*613)%L:s;
        int i=p/N,j=p%N;
        double ref=0;
        for(int k=0;k<N;k++)ref+=(double)a[i*N+k]*b[k*N+j];
        float want=replay(a,b,i,j,path,ref);
        float got=c[p];
        double er=fabs((double)got-ref);
        if(!isfinite(got)||want!=got||!(er<=1.e-4*x*y)){
            fprintf(stderr,"csr=%x t=%d i=%d j=%d path=%d X=%a Y=%a got=%a want=%a ref=%a err=%g\n",
                    csr,t,i,j,path,x,y,got,want,ref,er); exit(3);
        }
        if(x*y&&er/(x*y)>*peak)*peak=er/(x*y);
        if(t>=137&&want!=replay(a,b,i,j,PACK,ref))markers++;
    }
    if(t>=137&&!markers){
        for(int p=0;p<L;p++){
            int i=p/N,j=p%N;
            float plain=replay(a,b,i,j,PLAIN,0);
            if(plain!=replay(a,b,i,j,PACK,0)){assert(c[p]==plain);markers++;break;}
        }
        assert(markers);
    }
}
int main(int argc,char **argv){
    assert(argc>=2);
    unsigned saved=_mm_getcsr();
    int diagnostic=!strcmp(argv[1],"projection");
    for(int p=1+diagnostic;p<argc;p++){
        void *image=dlopen(argv[p],RTLD_NOW|RTLD_LOCAL); assert(image);
        gemm f=(gemm)dlsym(image,"challenge_gemm"); assert(f);
        _mm_setcsr(0x1f80);
        if(diagnostic){
            cancellation(aa,bb);f(aa,bb,cc,N,N,N);
            printf("%s row15col0=%a reference=0x1p-24 normalized_error=%.9g\n",
                  argv[p],cc[15*N],fabs((double)cc[15*N]-0x1p-24)*0x1p25);
        } else {
            rng=0x832f19a7;
            for(int mode=0;mode<8;mode++){
                int calls[3]={0};double peak=0;
                unsigned csr=(mode&1?0x9fc0:0x1f80)|((mode>>1)<<13);
                for(int t=0;t<137+(mode==0?2*L:0);t++)check(f,csr,t,calls,&peak);
                printf("%s csr=%x packed=%d direct=%d wide=%d peak=%.10g\n",argv[p],csr,calls[0],calls[1],calls[2],peak);
            }
        }
        dlclose(image);
    }
    _mm_setcsr(saved);
    return 0;
}
