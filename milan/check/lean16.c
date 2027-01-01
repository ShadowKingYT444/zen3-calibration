/* Terry-Ding MIT. N16 product/prefix and nonfinite routing oracle.
   Original marker construction after work/qa/final31/pair16.c.
   Build separately with -O2 -fno-fast-math -ffp-contract=off -ldl -lm.
   Check the 415-product opening in lean/candidate.c. */
#include <assert.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if defined(__FAST_MATH__) || defined(NDEBUG)
#error Strict IEEE compilation with active checks is required
#endif
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
static _Alignas(64) float A[320],B[320],C[320],aa[320],bb[320];
enum {OK,ABEF,ATIE,BTIE,BAFT,ACAN,BCAN,DINF,MINF,ZERO_A,ZERO_B,NUM};
static const char *const name[]={"balanced","A_below_16","A_at_16","B_at_16",
    "B_above_16","A_opposed","B_opposed","direct_overflow","mixed_overflow","zero_A","zero_B"};
static unsigned calls,failed,wrong_mode,changed,hot,wide;
static double peak;
static void one(gemm f,int which,int target,int p,int layout,unsigned env){
    const int off[4][3]={{0,0,0},{0,8,4},{13,11,7},{7,15,2}};
    const int P[4]={0,4,1,5};
    int oa=16+off[layout][0],ob=16+off[layout][1],oc=16+off[layout][2];
    float *a=A+oa,*b=B+ob,*c=C+oc;
    int ph=(((uintptr_t)a^(uintptr_t)b)&32)?8:0;
    int k=P[p]^ph,l=k+2,t=P[p^1]^ph;
    int r=p<2 ? target : 4+(target%12),j=target;
    int mr=4+((target+1)%12),mj=(target+1)%16;
    int expect_wide=(which==ATIE||which==BAFT||which>=ACAN||(env&0x6000));
    memset(A,0xa5,sizeof A);memset(B,0xa5,sizeof B);memset(C,0xa5,sizeof C);
    memset(a,0,1024);memset(b,0,1024);memset(c,0xff,1024);
    /* All eight U lanes and all eight Q lanes are precisely one.
       A distinct column in the other half backs each missing marker. */
    for(int h=0;h<4;h++){
        int d=P[h]^ph;
        for(int i=h<2?0:4;i<16;i++)if(i!=mr) a[16*i+d]=a[16*i+d+2]=1;
        for(int q=0;q<16;q++)if(q!=mj){
            b[16*d+q]=1;b[16*(d+2)+q]=(h&1)?-1:1;
        }
    }
    a[16*mr+k]=a[16*mr+l]=1;
    b[16*k+mj]=0x1p-25f;
    switch(which){
    case ABEF: a[16*r+k]=0x1.fffffep3f;break;
    case ATIE: a[16*r+k]=16;break;
    case BTIE: case BAFT:
        for(int h=0;h<16;h++)b[16*h+j]=0;
        b[16*k+j]=which==BTIE?16:0x1.000002p4f;b[16*l+j]=1;break;
    case ACAN:
        a[16*r+k]=0x1p10f; a[16*r+t]=-0x1p10f;break;
    case BCAN:
        for(int h=0;h<16;h++)b[16*h+j]=0;
        b[16*k+j]=0x1p10f;b[16*l+j]=1;
        b[16*t+j]=-0x1p10f;b[16*(t+2)+j]=1;break;
    case DINF: {
        /* Only two natural products exceed FLT_MAX. They cancel exactly. */
        int d=ph^8;
        int row=target==mr ? ((target+1)&15) : target;
        memset(a+16*row,0,64);
        for(int h=0;h<16;h++) b[16*h+j]=0;
        a[16*row+d]=a[16*row+d+1]=0x1p120f;
        b[16*d+j]=0x1p20f;b[16*(d+1)+j]=-0x1p20f;break;
    }
    case MINF:
        a[16*r+k]=0x1p127f; a[16*r+l]=0;
        b[16*k+j]=0;b[16*l+j]=-0x1p127f;break;
    case ZERO_A:memset(a,0,1024);break;
    case ZERO_B:memset(b,0,1024);break;
    }
    memcpy(aa,A,sizeof A);memcpy(bb,B,sizeof B);
    _mm_setcsr(env);
    f(a,b,c,16,16,16);
    unsigned after=_mm_getcsr();_mm_setcsr(0x1f80);
    int damage=memcmp(A,aa,sizeof A)||memcmp(B,bb,sizeof B)||((after^env)&~63u);
    for(int i=0;i<320;i++)if(i<oc||i>=oc+256){
        uint32_t q;memcpy(&q,C+i,4);damage|=q!=0xa5a5a5a5u;
    }
    double x=0,y=0,e=0;
    for(int i=0;i<256;i++){x=fmax(x,fabs(a[i]));y=fmax(y,fabs(b[i]));}
    for(int i=0;i<16;i++)for(int z=0;z<16;z++){
        double d=0;
        for(int h=0;h<16;h++)d+=(double)a[16*i+h]*b[16*h+z];
        double err=fabs(d-c[16*i+z]);
        e=!isfinite(err)?INFINITY:fmax(e,err);
    }
    double norm=x*y?e/(x*y):e;
    peak=fmax(peak,norm);
    /* 1−2^-25 rounds to 1. A mixed update therefore returns zero
       at this cell, whereas binary64 returns exactly 2^-25. */
    float witness=c[16*mr+mj];
    int mismatch=which<ZERO_A && witness!=(expect_wide?0x1p-25f:0.f);
    if(which<ZERO_A){hot+=witness==0;wide+=witness==0x1p-25f;}
    calls++;changed+=!!damage;wrong_mode+=mismatch;
    if(damage||mismatch||norm>1e-4){
        if(failed++<10)printf("case=%s phase=%d slot=%d p=%d mxcsr=%04x marker=%a wide=%d norm=%.9g damage=%d\n",
            name[which],ph,target,p,env,(double)witness,expect_wide,norm,damage);
    }
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    void *h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)return 2;
    gemm f=(gemm)dlsym(h,"challenge_gemm");if(!f)return 2;
    const unsigned envs[]={0x1f80,0x9fc0,0x1f89,0x9fc9,0x3f80};
    unsigned old=_mm_getcsr();
    for(int t=0;t<NUM;t++)for(int i=0;i<16;i++)for(int q=0;q<4;q++)
        for(int v=0;v<4;v++)for(unsigned e=0;e<sizeof(envs)/sizeof(*envs);e++)
            one(f,t,i,q,v,envs[e]);
    _mm_setcsr(old);
    printf("calls=%u cells=%u mixed=%u wide=%u wrong_route=%u damage=%u failed=%u norm=%.12g\n",
           calls,calls*256,hot,wide,wrong_mode,changed,failed,peak);
    dlclose(h);
    return failed!=0;
}
