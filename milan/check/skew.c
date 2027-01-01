/* Terry-Ding, MIT. Change signed P5/P7 projections at the end of a plateau.
   Test infrastructure from work/qa/final31/replay.c, MIT.
   cc -std=c11 -O3 -fno-fast-math -ffp-contract=off skew.c -ldl -lm -o skew
   ./skew ./image.so [families=1] */
#define main replay_main
#if __has_include("replay.c")
#include "replay.c"
#else
#include "../../qa/final31/replay.c"
#endif
#undef main
enum { N=256,L=N*N };
static _Alignas(64) float aa[L+PAD],bb[L+PAD],cc[L+PAD],ca[L+PAD],cb[L+PAD];
static double gold[L];
static int count,pulses;
static const float step=(1.f-0x1p-10f)*0x1p-10f;
static void plant(float *x,float *y,float scale){
    /* Eight openings from .75-scaled A reach P5=98. Direct
       pulses add another 32 while P6 reaches -146.5. The late
       mixed zeroes have Q1/Q5/Q6 deltas 1/0/2 and -1/-2/0. */
    const quad opening={.75f,.75f,.75f,.75f,-1,1,-1,1},pulse={-1,1,1,1,-1,1,-1,-1};
    const quad even={-1,1,-1,1,1,0,0,-1},odd={-1,1,0,1,-1,1,-1,1};
    float w1=.5f;
    float c=1-2/(8-w1);
    const quad tiny={1,1,c,2-c,w1,4+w1,8,12};
    quad direct=tiny;
    direct.a*=256;direct.b*=256;direct.c*=256;direct.d*=256;
    direct.e/=256;direct.f/=256;direct.g/=256;direct.h/=256;
    for(int k=0;k<16;k++)put(x,y,k,opening,scale);
    for(int k=0;k<8;k++)put(x,y,k+76,pulse,scale);
    for(int g=10;g<32;g++){
        if(g>=16&&g<21){
            put(x,y,2*g,even,scale);put(x,y,2*g+1,odd,scale);
        }else{
            put(x,y,2*g,tiny,scale*step);put(x,y,2*g+1,tiny,0);
        }
        put(x,y,2*g+64,direct,scale*step);put(x,y,2*g+65,direct,scale*step);
    }
}
static double model(const float *x,const float *y,float scale){
    float p[128][4],q[128][4],ca[4]={0},cb[4]={0},u[4]={0};
    double a2=0,b2=0;
    for(int k=0;k<128;k++){
        float a=x[k],b=x[k+128],c=x[k+256],d=x[k+384];
        float e=y[k],f=y[k+256],g=y[k+128],h=y[k+384];
        p[k][0]=a;q[k][0]=e;
        p[k][1]=d-(a-c);q[k][1]=h-(f-e);
        p[k][2]=c+d;q[k][2]=f-e;
        p[k][3]=a-c;q[k][3]=h-f;
        assert(fabsf(b-p[k][1])<=2*scale && fabsf(g-q[k][1])<=2*scale);
        int w=(k%64<16)?4:(k%64<32)?2:1;
        a2+=w*(double)p[k][1]*p[k][1];b2+=w*(double)q[k][1]*q[k][1];
    }
    float ss=scale*scale;
    assert(a2>=280*ss && a2<281*ss && b2>=285*ss && b2<286*ss);
    for(int i=0;i<4;i++){
        for(int k=0;k<64;k+=2){
            ca[i]=fmaf(p[k][i],p[k+1][i],ca[i]);
            cb[i]=fmaf(-q[k][i],q[k+1][i],cb[i]);
        }
        assert(ca[i]==((float[]){9.5f,14.5f,18,0})[i]*ss&&cb[i]==-((int[]){3,8,22,0})[i]*ss);
        u[1]+=cb[i]-ca[i];
    }
    assert(u[1]==-75*ss);
    for(int k=0;k<64;k+=2)for(int i=0;i<4;i++){
        u[i]=fmaf(p[k][i]+q[k+1][i],p[k+1][i]+q[k][i],u[i]);
        u[i]=fmaf(p[k+64][i],q[k+64][i],u[i]);
        u[i]=fmaf(p[k+65][i],q[k+65][i],u[i]);
    }
    assert(u[0]==8.5f*ss&&u[1]==-146.5f*ss);
    assert(u[2]==130*ss&&u[3]==32*ss);
    return (double)u[0]+u[1]+u[2]+u[3];
}
static int run(gemm_t fn,int layout){
    const int r=17,s=5,off=(int[]){16,24,1,7}[layout];
    const float scale=(float[]){1,1,0x1p-4f,0x1p4f}[layout];
    const double ss=(double)scale*scale;
    float *a=aa+16+layout,*b=bb+16-layout,*c=cc+off;
    float x[512]={0},y[512]={0};
    memset(aa,0xa5,sizeof aa);memset(bb,0xa5,sizeof bb);memset(cc,0xa5,sizeof cc);
    rng=0x4e178281u+layout*409331u;
    for(int i=0;i<L;i++){a[i]=draw()*scale;b[i]=draw()*scale;c[i]=NAN;}
    count=8;pulses=8;
    plant(x,y,scale);
    for(int z=0;z<2;z++)for(int h=0;h<N;h++){
        a[(r+128*z)*N+h]=x[N*z+h];b[h*N+s+128*z]=y[N*z+h];
    }
    assert(amplitude(a,L)==scale&&amplitude(b,L)==scale);
    memcpy(ca,aa,sizeof aa);memcpy(cb,bb,sizeof bb);
    memset(gold,0,sizeof gold);
    for(int i=0;i<N;i++)for(int h=0;h<N;h++){
        double v=a[i*N+h];
        for(int j=0;j<N;j++)gold[i*N+j]+=v*b[h*N+j];
    }
    int row=r+128,col=s+128,idx=row*N+col;
    double fast=model(x,y,scale);
    assert(fast==24*ss&&gold[idx]-fast>.001*ss);
    printf("layout=%d scale=%g C22 weightedE<286 deferred=55 seed=%d model=%.12g target=%.15g ",
        layout,scale,-75,fast/ss,gold[idx]/ss);
    fflush(stdout);
    _mm_setcsr(0x9fc0);
    fn(a,b,c,N,N,N);
    unsigned post=_mm_getcsr();_mm_setcsr(0x1f80);
    int damage=memcmp(ca,aa,sizeof aa)||memcmp(cb,bb,sizeof bb)||((post&~63u)!=0x9fc0);
    for(int i=0;i<L+PAD;i++)if(i<off||i>=L+off){
        uint32_t v;memcpy(&v,cc+i,4);damage|=v!=0xa5a5a5a5u;
    }
    int bad=0;double maxi=0;
    for(int i=0;i<L;i++){
        double e=fabs(c[i]-gold[i])/ss;
        if(!isfinite(e))e=INFINITY;
        maxi=fmax(maxi,e);bad+=e>.001;
    }
    printf("got=%.15g at=%d,%d worst=%.12g bad=%d damage=%d\n",c[idx]/ss,row,col,maxi,bad,damage);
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
    for(int n=0;n<limit;n++)bad+=run(fn,n);
    _mm_setcsr(old);
    dlclose(lib);return bad!=0;
}
