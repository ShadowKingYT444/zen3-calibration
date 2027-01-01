/* Terry-Ding, MIT. Independent guard oracle for work/16/final31/candidate.c
   and half.c, also checking all outputs against FP64 and all input bytes.
   cc -std=c11 -O3 -ffp-contract=off -fno-fast-math pair16.c -lm -ldl -o pair16
   ./pair16 ./candidate.so
   This is a local diagnostic specific to the two documented algorithms. */
#include <assert.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if defined(__FAST_MATH__) || defined(NDEBUG)
#error Compile strictly with assertions
#endif
typedef void (*gemm)(const float*,const float*,float*,int,int,int);
static _Alignas(64) float aa[320],bb[320],cc[320],ca[320],cb[320];
enum kind { EQUAL,A16,B16,APLUS,BPLUS,LOW,HIGH,BELOW,ABOVE,POISON,OFFAXIS,KINDS };
static const char *const names[]={
    "equal","A16","B16","Aabove16","Babove16","qA=2^-60","qA=2^60",
    "qA=2^-62","qA=2^62","nonfinite","offaxis"
};
static int calls,failed,wide_seen,fast_seen,wrong_route,corrupt;
static double worst;
static void test(gemm f,int t,int row,int pair,int layout,unsigned env){
    const int offsets[4][3]={{0,0,0},{0,8,4},{3,9,11},{15,10,7}};
    int col=(7*row+3)&15;
    int oa=16+offsets[layout][0],ob=16+offsets[layout][1],oc=16+offsets[layout][2];
    float *a=aa+oa,*b=bb+ob,*c=cc+oc;
    unsigned phase=(((uintptr_t)a^(uintptr_t)b)&32)?8:0;
    int k=(int[]){0,1,4,5}[pair]+(int)phase,l=k+2;
    int markrow=4;
    while(markrow==row||markrow==((row+1)&15)||markrow==((row+2)&15))markrow++;
    int markcol=(col+3)&15;
    float s=t==LOW?0x1p-30f:t==HIGH?0x1p30f:t==BELOW?0x1p-31f:t==ABOVE?0x1p31f:1.f;
    int wide=(t==APLUS||t==BPLUS||t==BELOW||t==ABOVE||t==POISON);
    memset(aa,0xa5,sizeof aa);memset(bb,0xa5,sizeof bb);memset(cc,0xa5,sizeof cc);
    memset(a,0,256*4);memset(b,0,256*4);memset(c,0xff,256*4);
    /* Two consecutive anchors give each A row and B column parity its own
       unit self-product. The selected row, column and marker are disjoint. */
    for(int h=(int)phase;h<(int)phase+8;h++)for(int z=1;z<=2;z++){
        a[((row+z)&15)*16+h]=s;
        b[h*16+((col+z)&15)]=s;
    }
    float v=(t==APLUS||t==BPLUS)?0x1.000002p4f:16.f;
    a[row*16+k]=(t==APLUS||t==A16)?-v:s;
    a[row*16+l]=s;
    b[k*16+col]=(t==BPLUS||t==B16)?-v:s;
    b[l*16+col]=s;
    if(t==POISON){
        /* Exact dot zero but (a-y)(b-x) overflows in the first factor. */
        a[row*16+k]=0x1p127f; a[row*16+l]=0;
        b[k*16+col]=0; b[l*16+col]=-0x1p127f;
    }
    if(t==OFFAXIS){
        /* Both self-products remain one. Raw peaks sit at opposite depths. */
        a[row*16+k]=b[l*16+col]=0x1p23f;
        a[row*16+l]=b[k*16+col]=0x1p-23f;
    }
    /* At the marker, exact is s^2 * 2^-25. The mixed factor s-s*2^-25
       rounds to s under ties-to-even and the mixed output is exactly zero. */
    a[markrow*16+k]=a[markrow*16+l]=s;
    b[k*16+markcol]=s*0x1p-25f;
    memcpy(ca,aa,sizeof aa);memcpy(cb,bb,sizeof bb);
    _mm_setcsr(env);
    f(a,b,c,16,16,16);
    unsigned after=_mm_getcsr();
    _mm_setcsr(0x1f80);
    int damage=memcmp(ca,aa,sizeof aa)||memcmp(cb,bb,sizeof bb)||((after^env)&~63u);
    for(int i=0;i<320;i++)if(i<oc||i>=oc+256){
        uint32_t w;memcpy(&w,cc+i,4);damage|=w!=0xa5a5a5a5u;
    }
    const float *x=ca+oa,*y=cb+ob;
    double ma=0,mb=0,wm=0,w=0;
    for(int i=0;i<256;i++){ma=fmax(ma,fabs(x[i]));mb=fmax(mb,fabs(y[i]));}
    for(int i=0;i<16;i++)for(int j=0;j<16;j++){
        double d=0;
        for(int h=0;h<16;h++){
            double z=(double)x[16*i+h]*y[16*h+j];d+=z;wm=fmax(wm,fabs(z));
        }
        double e=fabs(c[16*i+j]-d);
        if(!isfinite(e))e=INFINITY;
        w=fmax(w,e);
    }
    assert(wm>0&&ma*mb>=wm);
    double norm=w/(ma*mb),local=w/wm;
    worst=fmax(worst,norm);
    float witness=c[markrow*16+markcol];
    float expect=wide?s*s*0x1p-25f:0.f;
    int mismatch=witness!=expect;
    if(witness==0)fast_seen++;else if(witness==s*s*0x1p-25f)wide_seen++;
    calls++;wrong_route+=mismatch;corrupt+=!!damage;
    if(damage||mismatch||norm>1e-4||local>1e-4){
        if(failed++<12)printf("case=%s row=%d col=%d p=%d phase=%u layout=%d env=%04x marker=%.9g expect=%.9g norm=%.12g same_depth=%.12g damage=%d\n",
            names[t],row,col,pair,phase,layout,env,witness,expect,norm,local,damage);
    }
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
    gemm f=(gemm)dlsym(lib,"challenge_gemm");if(!f)return 2;
    unsigned old=_mm_getcsr();_mm_setcsr(0x1f80);
    for(int t=0;t<KINDS;t++)for(int p=0;p<4;p++)for(int r=0;r<16;r++)
        for(int layout=0;layout<4;layout++)for(int ftz=0;ftz<2;ftz++){
            if(t==POISON&&r<4)continue;
            test(f,t,r,p,layout,ftz?0x9fc0:0x1f80);
        }
    _mm_setcsr(old);
    printf("calls=%d cells=%d mixed=%d wide=%d route_error=%d corrupt=%d failed=%d worst_norm=%.12g\n",
           calls,256*calls,fast_seen,wide_seen,wrong_route,corrupt,failed,worst);
    dlclose(lib);
    return failed!=0;
}
