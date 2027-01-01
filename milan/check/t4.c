/* Terry-Ding MIT. N256 signed-transpose pulse. New test for full-chain
   Winograd P6 and an S4-only energy observer. No kernel source included.
   Compile -std=c11 -O3 -fno-fast-math -ffp-contract=off t4.c -lm -ldl.
   Run ./t4 ./image.so [number_of_families=1]. Needs replay.c at build. */
#define main replay_main
#include "replay.c"
#undef main
static quad transpose(quad p){
    /* A' = transpose(B)D, B' = D transpose(A), D=diag(1,-1).
       The true C12 dot moves to C21. S4'=-T4 and T4'=-S4. */
    return (quad){p.e,-p.g,p.f,-p.h,p.a,p.c,-p.b,-p.d};
}
static quad tap(int a,int b){
    if(!a&&!b)return (quad){0};
    float w1=radius(4*a,0),w3=radius(25*a+9*b,0);
    float w5=radius(16*a,0),w6=radius(36*b,0),h=w5*.5f+w6;
    return (quad){1.f,1.f+w3/h,1.f,1.f,w1,w1+w5*.5f,0.f,h};
}
static void plant(float *x,float *y,int family,int rev){
    const char *sequence=(const char*[]){"BABABBAA","BABAAAA","BAAAAAAAAAA","BABABBAAAAAAA"}[family];
    int n=(int)strlen(sequence),a=0,b=0;
    float t=(1.f-0x1p-10f)*0x1p-10f;
    for(int g=0;g<32;g++){
        int rising=g<n,closing=g>=32-n,j=rising?g:31-g;
        quad v;
        if(rising||closing){
            int pos=sequence[j]=='A';
            int r=(pos?1:-1)*(closing?-1:1);
            v=(quad){1,1,-1,-1,r,-r,r,r};
            if(closing){a-=pos;b-=!pos;}
            quad low=tap(a,b);
            if(rev){low=transpose(low);v=transpose(v);}
            put(x,y,2*g,v,1);put(x,y,2*g+1,v,closing?-1:1);
            put(x,y,2*g+64,low,t);put(x,y,2*g+65,low,t);
            if(rising){a+=pos;b+=!pos;}
        }else{
            v=tap(a,b);if(rev)v=transpose(v);
            put(x,y,2*g,v,t);put(x,y,2*g+1,v,0);
            put(x,y,2*g+64,v,t);put(x,y,2*g+65,v,t);
        }
    }
    assert(!a&&!b);
}
static double sq(double x){return x*x;}
static void forms(const float *x,const float *y,int h,int rev,float *p,float *q){
    float a=x[h],b=x[h+128],c=x[h+256],d=x[h+384];
    float e=y[h],f=y[h+128],g=y[h+256],j=y[h+384];
    p[0]=a; q[0]=e; p[1]=d-(a-c); q[1]=j-(f-e);
    p[2]=rev?a-c:c+d; q[2]=rev?j-f:f-e;
    p[3]=rev?d:b-p[1];q[3]=rev?g-q[1]:j;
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
        double t2=y[h]+(double)y[h+384]-y[h+128];
        ea+=sq(x[h+128]-s2);eb+=sq(y[h+256]-t2);
        sa+=sq(s2);sb+=sq(t2);
    }
    assert(amplitude(a,L)==1 && amplitude(b,L)==1);
    memcpy(ca,aa,sizeof aa);memcpy(cb,bb,sizeof bb);
    memset(gold,0,sizeof gold);
    for(int i=0;i<N;i++)for(int h=0;h<N;h++){
        double v=a[i*N+h];
        for(int j=0;j<N;j++)gold[i*N+j]+=v*b[h*N+j];
    }
    int row=r+128*rev,col=s+128*(1-rev),idx=row*N+col;
    assert(gold[idx]>.001);
    double m0=model(x,y,rev,0),m1=model(x,y,rev,1),m2=model(x,y,rev,2);
    printf("family=%d C%d%d S4=%.7g T4=%.7g S2=%.7g T2=%.7g model=%.9g/%.9g/%.9g target=%.15g ",
        family,rev+1,2-rev,ea,eb,sa,sb,m0,m1,m2,gold[idx]);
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
    for(int n=0;n<limit;n++)for(int rev=1;rev>=0;rev--)bad+=run(fn,n,rev);
    _mm_setcsr(old);
    dlclose(lib);return bad!=0;
}
