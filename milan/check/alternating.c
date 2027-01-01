/* Terry-Ding MIT. C22 direct pulses followed by reciprocal terms across the two halves.
   Terry-Ding. Direct pulse suggestion by the numerical reviewer. Adapted from c22_checked.c and work/qa/final31 (MIT).
   cc -std=c11 -O3 -fno-fast-math -ffp-contract=off alternating.c -ldl -lm -o alternating
   ./alternating ./image.so [families=1] */
#define main replay_main
#if __has_include("replay.c")
#include "replay.c"
#else
#include "../../qa/final31/replay.c"
#endif
#undef main
/* In quadrant order, P1=ae, P5=(c+d)(f-e), P7=(a-c)(h-f),
   P6=(c+d-a)(h-f+e). Solve these four equations separately at each
   depth. Unused b and g set S4=T4=0. */
static quad tap(int countA,int countB){
    if(!countA&&!countB)return (quad){0};
    float w1=radius(4*countA,0),w5=radius(16*countA,0);
    float w6=radius(36*countB,0),w7=w5;
    float t=(w1==w6&&w1!=0)?3:2;
    float t1=w5/t,t2=w6/(t-1),t3=t2-w1;
    float c=w7?1-w7/t3:1,d=t-c;
    return (quad){1,t-1,c,d,w1,w1+t1,t2,t1+t2};
}
static void plant(float *x,float *y,int family,int rev){
    int count=17+family,groups=(count+1)/2;
    float t=(1.f-0x1p-10f)*0x1p-10f;
    quad pulse={-1,1,1,1,1,-1,1,1};
    /* Four exact plateaux after 17 pulses are -17,-68,-68,+153.
       The four pulse sums cancel at C22. Add products just under
       the corresponding half-ULPs (1,4,4,8) * 2^-20. */
    /* Paired tails have energetic A and tiny B, with the live parity
       alternating between 8-depth groups. Direct tails reverse the
       imbalance. Both designs realize P1,P5,P6,P7 = 1,4,8,4 times t^2. */
    quad v=tap(5,4);
    v.a*=512;v.b*=512;v.c*=512;v.d*=512;
    v.e/=512;v.f/=512;v.g/=512;v.h/=512;
    quad w={.25f/80,1.f/80,-.75f/80,2.f/80,4*80,7.2f*80,8*80,11.2f*80};
    for(int k=0;k<count;k++)put(x,y,64+k,pulse,1);
    for(int g=groups;g<32;g++){
        int odd=(g/4)&1;
        put(x,y,2*g+odd,v,t);put(x,y,2*g+1-odd,v,0);
        put(x,y,2*g+64,w,t);put(x,y,2*g+65,w,t);
    }
}
static double sq(double x){return x*x;}
static void forms(const float *x,const float *y,int h,int rev,float *p,float *q){
    float a=x[h],b=x[h+128],c=x[h+256],d=x[h+384];
    float e=y[h],f=y[h+256],g=y[h+128],j=y[h+384];
    p[0]=a; q[0]=e; p[1]=d-(a-c); q[1]=j-(f-e);
    p[2]=c+d; q[2]=f-e;
    p[3]=a-c; q[3]=j-f;
}
static double model(const float *x,const float *y,int rev,int order){
    float sum[4]={0},ca[4]={0},cb[4]={0};
    for(int g=0;g<32;g++){
        float p[4][4],q[4][4];
        for(int d=0;d<4;d++)forms(x,y,2*g+(d&1)+(d>1?64:0),rev,p[d],q[d]);
        for(int l=0;l<4;l++){
            ca[l]=fmaf(p[0][l],p[1][l],ca[l]);
            cb[l]=fmaf(q[0][l],q[1][l],cb[l]);
            for(int z=0;z<3;z++){
                int h=(order+z)%3;
                float u=h?p[h+1][l]:p[0][l]+q[1][l];
                float v=h?q[h+1][l]:p[1][l]+q[0][l];
                sum[l]=fmaf(u,v,sum[l]);
            }
        }
    }
    for(int l=0;l<4;l++)assert(ca[l]==0 && cb[l]==0);
    return (double)sum[0]+sum[1]+sum[2]+sum[3];
}
enum { N=256,L=N*N };
static _Alignas(64) float aa[L+PAD],bb[L+PAD],cc[L+PAD],ca[L+PAD],cb[L+PAD];
static double gold[L];
static int run(gemm_t fn,int family,int rev){
    const int r=17,s=5;
    float *a=aa+16,*b=bb+16,*c=cc+16;
    float x[512]={0},y[512]={0};
    memset(aa,0xa5,sizeof aa);memset(bb,0xa5,sizeof bb);memset(cc,0xa5,sizeof cc);
    rng=0x4e178281u+family*409331u;
    for(int i=0;i<L;i++){a[i]=draw();b[i]=draw();c[i]=NAN;}
    plant(x,y,family,rev);
    for(int z=0;z<2;z++)for(int h=0;h<N;h++){
        a[(r+128*z)*N+h]=x[N*z+h];b[h*N+s+128*z]=y[N*z+h];
    }
    double ea=0,eb=0,sa=0,sb=0;
    for(int h=0;h<128;h++){
        double s2=x[h+256]+(double)x[h+384]-x[h];
        double t2=y[h]+(double)y[h+384]-y[h+256];
        ea+=sq(x[h+128]-s2);eb+=sq(y[h+128]-t2);
        sa+=sq(s2);sb+=sq(t2);
    }
    assert(amplitude(a,L)==1 && amplitude(b,L)==1);
    memcpy(ca,aa,sizeof aa);memcpy(cb,bb,sizeof bb);
    memset(gold,0,sizeof gold);
    for(int i=0;i<N;i++)for(int h=0;h<N;h++){
        double v=a[i*N+h];
        for(int j=0;j<N;j++)gold[i*N+j]+=v*b[h*N+j];
    }
    int row=r+128,col=s+128,idx=row*N+col;
    assert(gold[idx]>.001 && sa<224 && sb<224 && ea<81 && eb<81);
    for(int p=0;p<2;p++)for(int u=0;u<2;u++)for(int i=0;i<8;i++){
        double top=0;
        for(int k=0;k<64;k+=8)top=fmax(top,fabs(x[p*384+64*u+i+k]));
        assert(top>=.125);
    }
    for(int p=0;p<2;p++)for(int k=0;k<64;k+=8){
        double top=0;
        for(int t=0;t<2;t++)for(int j=0;j<8;j++)top=fmax(top,fabs(y[p*128+64*t+k+j]));
        assert(top>=.25);
    }
    double m0=model(x,y,rev,0),m1=model(x,y,rev,1),m2=model(x,y,rev,2);
    assert(m0==0&&m1==0&&m2==0);
    printf("family=%d C22 S4=%.7g T4=%.7g S2=%.7g T2=%.7g model=%.9g/%.9g/%.9g target=%.15g ",
        family,ea,eb,sa,sb,m0,m1,m2,gold[idx]);
    fflush(stdout);
    _mm_setcsr(0x9fc0);
    fn(a,b,c,N,N,N);
    unsigned post=_mm_getcsr();_mm_setcsr(0x1f80);
    int damage=memcmp(ca,aa,sizeof aa)||memcmp(cb,bb,sizeof bb)||((post&~63u)!=0x9fc0);
    for(int i=0;i<L+PAD;i++)if(i<16||i>=L+16){
        uint32_t v;memcpy(&v,cc+i,4);damage|=v!=0xa5a5a5a5u;
    }
    int bad=0;double maxi=0;
    for(int i=0;i<L;i++){
        double e=fabs(c[i]-gold[i]);
        if(!isfinite(e))e=INFINITY;
        maxi=fmax(maxi,e);bad+=e>.001;
    }
    printf("got=%.15g at=%d,%d worst=%.12g bad=%d damage=%d\n",c[idx],row,col,maxi,bad,damage);
    return bad||damage;
}
int main(int argc,char **argv){
    if(argc<2||argc>3)return 2;
    int limit=argc>2?atoi(argv[2]):1;
    if(limit<1||limit>4)return 2;
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
    gemm_t fn=(gemm_t)dlsym(lib,"challenge_gemm");if(!fn)return 2;
    unsigned old=_mm_getcsr();_mm_setcsr(0x1f80);
    int bad=0;
    for(int n=0;n<limit;n++)bad+=run(fn,n,0);
    _mm_setcsr(old);
    dlclose(lib);return bad!=0;
}
