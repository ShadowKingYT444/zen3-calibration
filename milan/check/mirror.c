/* Terry-Ding, MIT. Change signed P5/P7 projections at the end of a plateau.
   Test infrastructure from work/qa/final31/replay.c, MIT.
   cc -std=c11 -O3 -fno-fast-math -ffp-contract=off mirror.c -ldl -lm -o mirror
   ./mirror ./image.so [families=1] */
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
    /* Each leading pair contributes +16 to raw P5 and -12 to the P6
       seed. The direct pulses have exactly cancelling contributions
       P1=1, P5=4, P6=-9, P7=4. Subsequent products fall just short of a
       half-ULP in all four partial sums simultaneously. */
    const quad opening={1,1,1,1,-1,1,-1,1},pulse={-1,1,1,1,-1,1,-1,-1};
    /* Three extra pairs have mixed products all zero. Per side
       they move Q1 by -1, Q6 by +1, leaving Q5 and Q7 unchanged. */
    const quad even={-1,-1,-1,-1,-1,-1,1,1},odd={1,-1,-1,1,1,-1,1,-1};
    /* Closing pair adds Q1=+1 or -1, Q5=-2, Q6=0, Q7=+2
       on A and B, with all four mixed products zero. */
    const quad end0={-1,0,0,-1,1,-1,1,1},end1={-1,1,1,1,-1,0,0,1};
    float w1=.5f;
    float c=1-2/(8-w1);
    const quad tiny={1,1,c,2-c,w1,4+w1,8,12};
    quad direct=tiny;
    direct.a*=256;direct.b*=256;direct.c*=256;direct.d*=256;
    direct.e/=256;direct.f/=256;direct.g/=256;direct.h/=256;
    for(int k=0;k<2*count;k++)put(x,y,k,opening,scale);
    for(int k=0;k<pulses;k++)put(x,y,64+k,pulse,scale);
    for(int g=count;g<32;g++){
        if(g<count+3){
            put(x,y,2*g,even,scale);put(x,y,2*g+1,odd,scale);
        }else if(g==31){
            put(x,y,2*g,end0,scale);put(x,y,2*g+1,end1,scale);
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
    assert(a2>=368*ss && a2<371*ss && b2>=365*ss && b2<366*ss);
    for(int i=0;i<4;i++){
        for(int k=0;k<64;k+=2){
            ca[i]=fmaf(p[k][i],p[k+1][i],ca[i]);
            cb[i]=fmaf(-q[k][i],q[k+1][i],cb[i]);
        }
        assert(ca[i]==((int[]){4,9,22,2})[i]*ss&&cb[i]==-((int[]){2,9,22,2})[i]*ss);
        u[1]+=cb[i]-ca[i];
    }
    assert(u[1]==-12*count*ss);
    for(int k=0;k<64;k+=2)for(int i=0;i<4;i++){
        u[i]=fmaf(p[k][i]+q[k+1][i],p[k+1][i]+q[k][i],u[i]);
        u[i]=fmaf(p[k+64][i],q[k+64][i],u[i]);
        u[i]=fmaf(p[k+65][i],q[k+65][i],u[i]);
    }
    assert(u[0]==pulses*ss&&u[1]==(-12*count-9*pulses)*ss);
    assert(u[2]==(16*count+4*pulses)*ss&&u[3]==4*pulses*ss);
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
    count=6;pulses=8;
    plant(x,y,scale);
    /* Transfer C22 from P5 to P7 under A'=B^T diag(1,-1),
       B'=diag(1,-1) A^T. Eight direct zero-products cover all
       A11 tail residues without changing any paired correction. */
    for(int k=96;k<104;k++)put(x,y,k,(quad){0,0,0,0,.25f,.25f,.25f,.25f},scale);
    float u[512],v[512];
    for(int k=0;k<128;k++){
        u[k]=y[k];u[k+128]=-y[k+128];u[k+256]=y[k+256];u[k+384]=-y[k+384];
        v[k]=x[k];v[k+128]=-x[k+128];v[k+256]=x[k+256];v[k+384]=-x[k+384];
    }
    for(int z=0;z<2;z++)for(int h=0;h<N;h++){
        a[(r+128*z)*N+h]=u[N*z+h];b[h*N+s+128*z]=v[N*z+h];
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
    assert(fast==4*count*ss&&gold[idx]-fast>.001*ss);
    printf("layout=%d scale=%g C22 mirrored weightedE<371 deferred=55.5 seed=%d model=%.12g target=%.15g ",
        layout,scale,-12*count,fast/ss,gold[idx]/ss);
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
