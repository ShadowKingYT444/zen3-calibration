/* MIT, Terry-Ding. Local independent tests only. No writes to the FP control word.
   Compile strictly, then link normally or with GCC's startup FTZ+DAZ initializer.
   The reference decodes subnormals by integer bits even in an FTZ+DAZ process. */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#if defined(__FAST_MATH__) || defined(NDEBUG)
#error This translation unit requires strict FP and active checks.
#endif
typedef void (*gemm_t)(const float *,const float *,float *,int,int,int);
static uint32_t rng;
static float draw(void){
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return (float)(rng>>8)*0x1p-23f-1.f;
}
static double fp64(const float *p){
    uint32_t u; memcpy(&u,p,4);
    unsigned m=u&0x7fffffffu;
    if(m>=0x800000u) return (double)*p;
    return ((u>>31)?-(double)m:(double)m)*0x1p-149;
}
static void put(float *p,uint32_t x){memcpy(p,&x,4);}
static void *space(size_t n){
    void *p=NULL;
    if(posix_memalign(&p,64,n)) exit(3);
    memset(p,0xa5,n);
    return p;
}
static const int general[][3]={{7,7,7},{13,13,13},{15,15,15},{23,23,23},
    {31,31,31},{45,45,45},{50,50,50},{63,63,63},{100,100,100},{48,48,100},
    {16,128,128},{128,16,128}};
static const char *names[]={
    "independent_ab","independent_ba","large_ab","large_ba","blind_B","blind_A",
    "zero_A","zero_B","spike_A","spike_B","pulse","cancel","plateau",
    "subnormal_A","subnormal_B","tiny_partials","old_axis_A","old_axis_B",
    "small_normal_A","small_normal_B","normal_floor_A","normal_floor_B",
    "mixed_ab","mixed_ba","checker_ab","checker_ba","sparse_sub_A","sparse_sub_B",
    "near_max_A","near_max_B","low_projection","high_projection"};
static const int count=(int)(sizeof(names)/sizeof(names[0]));
/* Equal size specialization is deliberately absent from the reference. */
static void fill(float *a,float *b,int m,int n,int k,int test){
    int na=m*k,nb=k*n;
    float sa=1.f,sb=1.f;
    switch(test){
    case 0:sa=0.984375f;sb=0.000109375f;break;
    case 1:sb=0.984375f;sa=0.000109375f;break;
    case 2:sa=0x1.98p23f;sb=0x1.a2p-24f;break;
    case 3:sb=0x1.98p23f;sa=0x1.a2p-24f;break;
    case 4:sb=65536.f;break;
    case 5:sa=65536.f;break;
    case 6:sa=0;break;
    case 7:sb=0;break;
    case 8:sb=0x1p-10f;break;
    case 9:sa=0x1p-10f;break;
    case 22:sa=0x1.22p-31f;sb=0x1.66p28f;break;
    case 23:sb=0x1.22p-31f;sa=0x1.66p28f;break;
    case 24:sa=0.021484375f;sb=1.515625f;break;
    case 25:sb=0.021484375f;sa=1.515625f;break;
    case 28:sa=0x1.4p119f;sb=0x1.4p-119f;break;
    case 29:sb=0x1.4p119f;sa=0x1.4p-119f;break;
    default:break;
    }
    for(int i=0;i<na;i++)a[i]=draw()*sa;
    for(int j=0;j<nb;j++)b[j]=draw()*sb;
    if(test==4||test==5){
        /* #29915 samples these four vectors from each entire input. Make the
           32 samples agree exactly. All other positions retain their own scale. */
        const int pos[]={7,6105,8647,15713};
        for(int g=0;g<4;g++)for(int v=0;v<8;v++){
            int x=pos[g]+v;
            if(x<na)a[x]=(v&1)?-1.f:1.f;
            if(x<nb)b[x]=(v&1)?-1.f:1.f;
        }
    }
    if(test==8)a[na-1]=-8191.75f;
    if(test==9)b[nb-1]=8191.75f;
    if(test==10||test==11||test==12||test==30||test==31){
        for(int h=0;h<k;h++){
            float x=(h%3==1)?0x1.fffffep-1f:0x1.fffff8p-1f;
            float y=(h%3==1)?0x1.fffdfep-1f:0x1.fffe14p-1f;
            if(test==10) y=(h==k/2||h==k-1)?1.f:0x1.000002p-24f;
            if(test==11) y=(h&1)?-y:y;
            if(test==30||test==31){
                x=(h&8)?-0x1.abcde4p-1f:0x1.fedcbap-1f;
                y=(h&1)?0x1.123456p-1f:-0x1.ace13ep-1f;
                if(test==30&&h%16<8)x=-x;
            }
            for(int i=0;i<m;i++)a[i*k+h]=(i&1)?-x:x;
            for(int j=0;j<n;j++)b[h*n+j]=(j&2)?-y:y;
        }
    }
    if((test>=13&&test<=21)||test==26||test==27){
        const int rev=(test==14||test==17||test==19||test==21||test==27);
        int single=(test==16||test==17||test==26||test==27);
        float background=(test==16||test==17)?0.5f:0.f;
        for(int i=0;i<na;i++)a[i]=background;
        for(int j=0;j<nb;j++)b[j]=background;
        for(int h=0;h<k;h++){
            if(single&&h!=k-2)continue;
            unsigned x=0x00400000u,y=0x4e800000u; /* 2^-127 times 2^30 */
            if(test==15)x=y=0x1f800000u;           /* 2^-64 times 2^-64 */
            if(test==16||test==17)y=0x7e800000u;  /* B1114 denominator check */
            if(test==18||test==19){x=0x08800000u;y=0x36800000u;} /* 2^-110 times 2^-18 */
            if(test==20||test==21){x=0x00800000u;y=0x3f800000u;} /* min-normal times one */
            for(int i=0;i<m;i++)put(a+i*k+h,rev?y:x);
            for(int j=0;j<n;j++)put(b+h*n+j,rev?x:y);
        }
    }
    if(test==22||test==23||test==24||test==25){
        for(int i=0;i<na;i++)if((i%k)&1)a[i]*=0x1p-17f;
        for(int j=0;j<nb;j++)if(!((j/n)&1))b[j]*=0x1p-17f;
    }
}
static int run(gemm_t f,int board,int m,int n,int k,unsigned seed,int extra){
    assert(m>0&&m<=512&&n>0&&n<=512&&k>0&&k<=512);
    const int na=m*k,nb=k*n,nc=m*n;
    float *aa=space((na+64)*4),*bb=space((nb+64)*4),*cc=space((nc+64)*4);
    float *a0=space((na+64)*4),*b0=space((nb+64)*4),*c0=space((nc+64)*4);
    double *ref=space(nc*8),*db=space(nb*8);
    double base=(board>=1024?.002:board>=256?.001:.0001);
    int failed=0,envbad=0,total=0,broken=0;
    double maxordinary=0,maxall=0;
    for(int t=0;t<count;t++){
        if(extra&&!(t==0||t==4||t==6||t==7||t==13||t==15||t==17||t==25||t==26||t==29))continue;
        ++total;
        int oa=16+((t*5)&15),ob=16+((t*7)&15),oc=16+((t*11)&15);
        float *a=aa+oa,*b=bb+ob,*c=cc+oc;
        rng=seed^(uint32_t)(m*131+n*113+k*71+t*17);
        if(!rng)rng=1;
        fill(a,b,m,n,k,t);
        for(int x=0;x<nc;x++)put(c+x,0x7fc00001u);
        memcpy(a0,aa,(na+64)*4);memcpy(b0,bb,(nb+64)*4);memcpy(c0,cc,(nc+64)*4);
        double ma=0,mb=0;
        for(int i=0;i<na;i++)ma=fmax(ma,fabs(fp64(a+i)));
        for(int i=0;i<nb;i++){db[i]=fp64(b+i);mb=fmax(mb,fabs(db[i]));}
        memset(ref,0,(size_t)(unsigned)nc*sizeof(*ref));
        for(int i=0;i<m;i++)for(int h=0;h<k;h++){
            double x=fp64(a+i*k+h);
            for(int j=0;j<n;j++)ref[i*n+j]+=x*db[h*n+j];
        }
        unsigned control=_mm_getcsr()&~63u;
        f(a,b,c,m,n,k);
        int damage=!!(memcmp(a0,aa,(na+64)*4)||memcmp(b0,bb,(nb+64)*4)||
            memcmp(c0,cc,oc*4)||memcmp(c0+oc+nc,c+nc,(64-oc)*4)||
            ((_mm_getcsr()&~63u)!=control));
        double scale=ma*mb,worst=0;
        int idx=0,bad=0;
        for(int i=0;i<nc;i++){
            double e=fabs(fp64(c+i)-ref[i]);
            if(!isfinite(e))e=INFINITY;
            if(e>base*scale)bad++;
            if(e>worst){worst=e;idx=i;}
        }
        double norm=scale?worst/scale:worst?INFINITY:0;
        int extreme=(t>=13&&t<=21)||t==26||t==27;
        if(!extreme&&norm>maxordinary)maxordinary=norm;
        if(norm>maxall)maxall=norm;
        if(bad||damage){
            failed++;
            envbad+=extreme;
            broken+=damage;
            printf("fail mode=%x %dx%dx%d case=%s seed=0x%x off=%d/%d/%d bad=%d damage=%d ma=%.9g mb=%.9g norm=%.12g at=%d got=%.12g ref=%.12g\n",
                control,m,n,k,names[t],seed,oa-16,ob-16,oc-16,bad,damage,ma,mb,norm,idx,fp64(c+idx),ref[idx]);
        }
    }
    printf("summary mode=%x %dx%dx%d seed=0x%x trials=%d failed=%d extreme_failures=%d damage=%d max_ordinary=%.10g max_all=%.10g\n",
        _mm_getcsr()&~63u,m,n,k,seed,total,failed,envbad,broken,maxordinary,maxall);
    free(aa);free(bb);free(cc);free(a0);free(b0);free(c0);free(ref);free(db);
    return failed;
}
int main(int argc,char **argv){
    if(argc!=4)return 2;
    int board=atoi(argv[2]);unsigned seed=strtoul(argv[3],NULL,0);
    if(board<0||board>512||(!seed))return 2;
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
    gemm_t f=(gemm_t)dlsym(lib,"challenge_gemm");assert(f);
    setvbuf(stdout,NULL,_IOLBF,0);
    int bad=0;
    if(board)bad+=run(f,board,board,board,board,seed,0);
    else for(size_t i=0;i<sizeof(general)/sizeof(general[0]);i++)
        bad+=run(f,board,general[i][0],general[i][1],general[i][2],seed,0);
    bad+=run(f,board,19,17,29,seed,1);
    dlclose(lib);
    return !!bad;
}
