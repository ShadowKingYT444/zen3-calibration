/* Terry-Ding, MIT. Supplemental all-cell numerical replay. Compile with strict FP.
   Utilities and shape order from work/qa/sprint29/directed.c. */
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
static void *space(size_t n){
    void *p=NULL;
    if(posix_memalign(&p,64,n)) exit(3);
    memset(p,0xa5,n);
    return p;
}
static const int general[][3]={{7,7,7},{13,13,13},{15,15,15},{23,23,23},
    {31,31,31},{45,45,45},{50,50,50},{63,63,63},{100,100,100},{48,48,100},
    {16,128,128},{128,16,128}};
enum testcase {
    RAW_A,RAW_B,HIDDEN_A,HIDDEN_B,SPIKE_A,SPIKE_B,
    DOT_TIES,SQUARED,STRIPE_A,STRIPE_B,SPLIT,PLATEAU64,TWO_LOBES,PULSE,
    UNIT,BOTH_BIG,BOTH_SMALL,LOW_A,LOW_B,BOTH_SPIKE,ZERO_A,ZERO_B,
    CANCEL,LONG_TIE,FULL_ROW,FULL_COL,RECIP_A,RECIP_B,EXTREME_A,EXTREME_B,
    TINY_PRODUCTS,SUB_A,SUB_B,CASES
};
static const char *const label[]={
    "asymA","asymB","hiddenA","hiddenB","spikeA","spikeB",
    "ties","zeroProjection","stripeA","stripeB","split","plateau64","twoLobes","pulse",
    "unit","both1000","both001","lowA","lowB","spikeBoth","zeroA","zeroB",
    "cancel","longTie","row1000","col1000","wideA","wideB","hugeA","hugeB",
    "tinyProduct","subnormalA","subnormalB"
};
_Static_assert(sizeof(label)/sizeof(label[0])==CASES,"test name mismatch");
enum { PAD=64,TEMPLATES=64,MAXN=2048 };
struct index_map {int id[MAXN],count; float sign[MAXN];};
/* Small matrices are independent at every entry. For large boards use
   64 dense row and column prototypes. Reserve one unique row and column
   per 128 block, with all other signs and prototype assignments varied. */
static void assign(struct index_map *map,int length,int local){
    if(length<=128){
        map->count=length;
        for(int i=0;i<length;i++){map->id[i]=i;map->sign[i]=1;}
        return;
    }
    int reserved=length/128, serial=0;
    map->count=TEMPLATES;
    for(int i=0;i<length;i++){
        if((i&127)==local){map->id[i]=i/128;map->sign[i]=1;}
        else {
            int span=TEMPLATES-reserved;
            draw();
            map->id[i]=reserved+(serial<span?serial:(int)(rng%(unsigned)span));
            map->sign[i]=draw()<0?-1.f:1.f;
            serial++;
        }
    }
}
static void opposing_pair(float *x,float *y,int k,int gap,int reverse){
    /* The signed projection cancels exactly. A true 2^-24 dot can be lost
       when both terms round away in 1+2^-25. Normalized reference is 2. */
    memset(x,0,k*sizeof(float));memset(y,0,k*sizeof(float));
    if(reverse){float *t=x;x=y;y=t;}
    assert(gap>=2 && gap+1<k);
    x[0]=1;x[gap]=-1;x[1]=x[gap+1]=1;
    y[0]=y[1]=0x1p-25f;
}

/* Adapted from work/64/zenpath/plateau.c, Terry-Ding, MIT. */
static uint32_t seed;
static uint32_t next(void) {
    seed=seed*1664525u+1013904223u;
    return seed;
}
static float aproj(const float *a) {
    float z[8];
    for (int i=0;i<8;i++) z[i]=fmaf(a[i+8],a[i+24],a[i]*a[i+16]);
    return ((z[0]+z[2])+(z[1]+z[3]))+((z[4]+z[6])+(z[5]+z[7]));
}
static void left(float *a,float s,float step,int bias,int family) {
    /* Vary one balanced projection near opposite signs with directed error. */
    double best=-1e10;
    for (int t=0;t<(family?128:1);t++) {
        float trial[32];
        double exact=0.;
        for (int i=0;i<16;i++) {
            float x=s-step*(family?(next()>>20):0);
            float w=-s+step*(family?(next()>>20):0);
            trial[i]=x; trial[i+16]=w; exact+=(double)x*w;
        }
        double err=bias*(exact-aproj(trial));
        if(err>best){best=err;memcpy(a,trial,sizeof trial);}
    }
}
static float right(const float *a,float *b,float s,float step,int bias,int col) {
    float y=0.f;
    /* Two direct products lift the running sum into the high exponent bin.
       Tune the raw pair to minus half an ulp there and the column correction
       to nearly half an ulp with the same rounding direction. */
    float u=s==1.f?0x1p-19f:2.f;
    for(int t=0;t<16;t++){
        int q=t^((col%32)>=24);
        float x=a[q],w=a[q+16],bestp=0,bestq=0,besty=0;
        double best=-1e10;
        for(int j=-1600;j<=1600;j+=8) {
            float q1=-x+sqrtf(u)+(float)j*step;
            if(fabsf(q1)>s||x+q1<=0)continue;
            float pivot=-w-u/(x+q1);
            for(int h=-2;h<=2;h++) {
                float p=pivot+(float)h*step;
                if(fabsf(p)>s)continue;
                float y2=fmaf(-p,q1,y);
                double re=(double)(x+q1)*(w+p);
                /* At the high exponent, re rounds to zero or -2u. */
                double er=(re>-u?0.0:-2.0*u)-re;
                if(re==-u)continue;
                double merit=bias*(er+((double)y2-y+(double)p*q1));
                if (merit>best) {best=merit;bestp=p;bestq=q1;besty=y2;}
            }
        }
        b[q]=bestp; b[q+16]=bestq; y=besty;
    }
    return y;
}
static float direct_term(float *a,float *b,float z,float s,float step,int bias) {
    double best=-1e10;float zz=0;
    /* Choose a term close to s squared. A wider range lets the two
       scale-1000 mantissas populate both sides of the tie. */
    for(int i=0;i<32;i++){
        float x=s-step*(float)(i*83);
        double ulp=(double)nextafterf(z+x*s,INFINITY)-(z+x*s);
        double t=((double)z+(double)x*s)/ulp;
        float y=(float)(((floor(t)-0.5)*ulp-z)/x);
        for(int j=-3;j<=3;j++){
            float w=y+j*step;
            if(fabsf(w)>s)continue;
            float z2=fmaf(x,w,z);
            double score=bias*((double)z2-z-(double)x*w);
            if(score>best){best=score; *a=x;*b=w;zz=z2;}
        }
    }
    return zz;
}
static void plateau64(float *ar,float *bc){
    const int family=0,bias=1,col=57;const float s=1000.f;
    float step=s-nextafterf(s,0.f);
    left(ar,s,step,bias,family);
    float y=right(ar,bc,s,step,bias,col);
    float z=y-aproj(ar);
    const int pair[]={3,1,5,4,7,6,9,8,11,10,13,12,15,14,2,0};
    for(int t=0;t<16;t++){
        int k=32+(t^1);
        z=direct_term(ar+k,bc+k,z,s,step,bias);
        z=direct_term(ar+k+16,bc+k+16,z,s,step,bias);
        int q=pair[t];
        z=fmaf(ar[q]+bc[q+16],ar[q+16]+bc[q],z);
    }
}

/* Two cancelling lobes from work/qa/structured/double.c. */
static void lobes(float *a,float *b,int m,int n,int k){
    const int mode=0,z=4,scale=1;
    const float eps=0x1p-24f;
    int p=k/4;
    int span=p/2;
    int halfseed=2*z+p%2;
    double nominal=-halfseed*((mode%4==1 || mode%4==3)?1.:2.);
    if(mode>=4)nominal=-halfseed*(mode%4==1?1.:2.);
    for(int t=0;t<p;t++){
        int q=t+(t/8)*8,w=q+8,s=q+64,v=s+8;
        if((m==128&&n==16) || m==48){
            q=t+(t/8)*24;w=q+8;s=q+16;v=s+8;
        }
        if(m==100) {
            int base=(t/4)*16,g=t%4;
            q=base+g+2*(g/2);w=q+2;s=base+8+2*g;v=s+1;
        }
        if(k==100 && t==24){q=96;w=97;s=98;v=99;}
        if(t==span){
            if(mode%4==2)nominal=0;
            if(mode%4==3)nominal=-halfseed;
        }
        const int h=t%span;
        const int sign=h<span/2?-1:1;
        const int zero=(h>=(span-z)/2 && h<(span+z)/2) || t==2*span;
        if(t==2*span){
            a[q]=a[w]=a[s]=a[v]=scale;
            b[q]=b[w]=b[s]=-scale;
            b[v]=scale;
        }else{
            double v0=nominal;
            double v1=nominal+sign*(1+(zero?0:4));
            double vd[2]={v0+sign,v1+sign};
            double pairabs=fabs(v1);
            if(mode>=4)pairabs=48.;
            int half=pairabs>=1.?1<<ilogb(pairabs):1;
            int wp=2*(sign<0 ? (int)floor((half-.25)*.25) :
                                (int)ceil((half+.25)*.25));
            float delta=sqrtf((half-.25f)*eps);
            a[q]=scale;
            a[w]=zero?scale:scale*sign;
            b[q]=zero?scale*(-1.f+delta):scale*sign*(1.f-wp*eps);
            b[w]=zero?scale*(-1.f+delta):scale;
            a[s]=a[v]=scale;
            for(int k0=0;k0<2;k0++){
                double mag=fabs(vd[k0]);
                if(mode>=4)mag=48.;
                int ah=mag>=1.?1<<ilogb(mag):1;
                b[(k0?v:s)]=scale*sign*(1.f-(ah+sign)*eps);
            }
            nominal=v1+sign;
        }
    }
}

/* work/256/plateaus29/split.c. True dot at (17,133) is 8610*2^-23. */
enum{H=128};
typedef struct {float a,b,c,d,e,f,g,h;} quad;
static void put(float *A,float *B,int k,quad z,float f){
 A[k]=f*z.a;A[k+H]=f*z.b;
 A[256+k]=f*z.c;A[256+k+H]=f*z.d;
 B[k]=f*z.e;B[256+k]=f*z.f;
 B[k+H]=f*z.g;B[256+k+H]=f*z.h;
}
static float radius(int value,int neg){
 if(!value)return 0;
 return ldexpf(1,31-__builtin_clz((unsigned)(value-neg))-4);
}
static void split256(float *A,float *B){
 const int variant=0;
 for(int s=0;s<2;s++)for(int g=0;g<16;g++){
  int k=2*g+32*s,u=g<5?g+1:5,v=g>=5;
  float w1=radius(u*4,s),w3=radius(25*u+9*v,s),w5=radius(16*u,s),w6=radius(v*36,s);
  float h=w5*.5f+w6;
  quad t={1,1+w3/h,1,1,w1,w1+w5*.5f,0,h};
  float scale=0x1p-10f*(float[]){1,1-0x1p-12f,1-0x1p-8f,1+0x1p-12f}[variant];
  if(g<6){
   int r=(s?-1:1)*(g<5?1:-1);
   quad z={1,1,-1,-1,r,-r,-r,r};
   put(A,B,k,z,1);put(A,B,k+1,z,s?-1:1);
  }else{
   put(A,B,k,t,scale);put(A,B,k+1,t,0);
  }
  put(A,B,k+64,t,scale);put(A,B,k+65,t,scale);
 }
}
/* Pulses from work/{1024/weight28,2048/live28}/pulse.c by Terry-Ding. */
static float pattern(int i,int j,int right,int k){
    static const float L[]={-1,0,1,1},B[]={1,-1,0,1},B0[]={1,-1,0,.5f},EX[]={0,1,1,0};
    float x=1;
    for(int b=0;b<(k==1024?3:4);b++){
        int q=2*((i>>b)&1)+((j>>b)&1);
        x*=(k==1024?(right?B:L):b==2?EX:right?(b?B:B0):L)[q];
    }
    return x==0?0.f:x;
}
static void pulse(float *a,float *b,int k){
    for(int w=0;w<k/128;w++)for(int h=0;h<k;h++){
        int l=h&127;
        float e=(h&128)?-0x1p-42f:0x1p-40f;
        float x=(l&1)&&(l<112||l>=120)?e:0.f;
        float y=!(l&1)&&(l&15)?e:0.f;
        if(l==65){x=pattern(w,h/128,0,k);y=pattern(h/128,w,1,k);}
        a[w*k+h]=x;b[w*k+h]=y;
    }
    for(int l=0;l<128;l++){
        if(k==1024&&((l>=66)||(l>=4&&l<64&&!(l&1)))){
            a[l]=0x1p-7f;b[7*k+l]=0x1.fffffep-9f;
        }
        if(k==2048&&l>=66&&l<=107&&(l&15)){
            a[512+l]=0x1p-7f;b[11*k+512+l]=0x1p-7f;
        }
    }
}
static void fill(float *a,float *b,int m,int n,int k,int p,int q,int row,int col,int test){
    float sa=1,sb=1;
    switch(test){
    case RAW_A:sa=1e3f;sb=1e-3f;break;
    case RAW_B:sa=1e-3f;sb=1e3f;break;
    case HIDDEN_A:case HIDDEN_B:sa=sb=0x1p-25f;break;
    case SQUARED:sa=sb=0;break;
    case PLATEAU64:case BOTH_BIG:sa=sb=1e3f;break;
    case BOTH_SMALL:sa=sb=1e-3f;break;
    case LOW_A:sa=1e-3f;break;
    case LOW_B:sb=1e-3f;break;
    case ZERO_A:sa=0;break;
    case ZERO_B:sb=0;break;
    case FULL_ROW:case FULL_COL:sa=sb=.001f;break;
    case RECIP_A:sa=0x1p100f;sb=0x1p-100f;break;
    case RECIP_B:sa=0x1p-100f;sb=0x1p100f;break;
    case EXTREME_A:sa=0x1p125f;sb=0x1p-125f;break;
    case EXTREME_B:sa=0x1p-125f;sb=0x1p125f;break;
    case TINY_PRODUCTS:sa=sb=0x1p-64f;break;
    case SUB_A:sa=0x1p-127f;sb=0x1p30f;break;
    case SUB_B:sa=0x1p30f;sb=0x1p-127f;break;
    default:break;
    }
    for(int i=0;i<p*k;i++)a[i]=draw()*sa;
    for(int j=0;j<q*k;j++)b[j]=draw()*sb;
    float *x=a+k*row,*y=b+k*col;
    if(test==SPIKE_A||test==BOTH_SPIKE)x[k*3/4]=-1000.f;
    if(test==SPIKE_B||test==BOTH_SPIKE)y[k*3/4]=1000.f;
    if(test==HIDDEN_A||test==HIDDEN_B||test==SQUARED)
        opposing_pair(x,y,k,k==64?16:k>10?8:2,test==HIDDEN_B);
    if(test==FULL_ROW||test==FULL_COL)
        for(int h=0;h<k;h++)(test==FULL_ROW?x:y)[h]=draw()<0?-.99997f:.99997f;
    if(test==DOT_TIES||test==LONG_TIE||test==CANCEL){
        for(int h=0;h<k;h++){
            int pos=test==LONG_TIE?h:h%(k<128?k:128);
            int v=!pos?0:1<<(31-__builtin_clz((unsigned)pos));
            x[h]=1.f;y[h]=1.f-v*0x1p-24f;
            if(test==CANCEL&&h>=k/2)y[h]=-y[h];
        }
    }
    if(test==STRIPE_A||test==STRIPE_B){
        /* Coherence restricted to one row/column per 128 block. */
        for(int z=0;z<k/128;z++)for(int h=0;h<k;h++){
            int t=z^(h/128);
            float c=(t==1||t==2)?-1.f:1.f;
            float strong=c*(1-.325f*fabsf(draw())),weak=.001f*draw();
            a[z*k+h]=test==STRIPE_A?strong:weak;
            b[z*k+h]=test==STRIPE_B?strong:weak;
        }
    }
    if(test==SPLIT)split256(a,b);
    if(test==PULSE)pulse(a,b,k);
    if(test==PLATEAU64)plateau64(x,y);
    if(test==TWO_LOBES)lobes(x,y,m,n,k);
}
static int calls,failures;
static uint64_t cells=0;
static double largest_norm=0;
static int fits(int t,int m,int n,int k){
    if(t==STRIPE_A||t==STRIPE_B)return m==n&&n>=256;
    if(t==SPLIT)return n==256;
    if(t==PLATEAU64)return n==64;
    if(t==PULSE)return n==1024||n==2048;
    if(t==TWO_LOBES)return k==100||k==128;
    return 1;
}
static double amplitude(const float *a,int len){
    float r=0;
    for(int i=0;i<len;i++)if(fabsf(a[i])>r)r=fabsf(a[i]);
    return r;
}
static void trial(gemm_t f,int board,int m,int n,int k,unsigned base,int t,int off,int ftz){
    unsigned old=_mm_getcsr();
    _mm_setcsr(0x1f80);
    rng=base^((uint32_t)m*97u+(uint32_t)n*129u+(uint32_t)k*501u+t*65537u);
    if(!rng)rng=1;
    struct index_map leftmap,rightmap;
    assign(&leftmap,m,17);assign(&rightmap,n,n==256?5:17);
    int p=leftmap.count,q=rightmap.count,na=m*k,nb=n*k,nc=m*n;
    int r=m>128?0:t==PLATEAU64?63:t==TWO_LOBES?m-9:m/2-1;
    int s=n>128?0:t==PLATEAU64?57:t==TWO_LOBES?n-5:n-2;
    float *at=space(4*p*k),*bt=space(4*q*k);
    float *aa=space(4*(na+PAD)),*bb=space(4*(nb+PAD)),*cc=space(4*(nc+PAD));
    float *sa=space(4*(na+PAD)),*sb=space(4*(nb+PAD));
    double *ref=space(8*p*q),*y=space(8*q*k);
    int oa=16+off,ob=16+3*off,oc=16+5*off;
    float *a=aa+oa,*b=bb+ob,*c=cc+oc;
    fill(at,bt,m,n,k,p,q,r,s,t);
    for(int i=0;i<m;i++){
        const float *src=at+k*leftmap.id[i];
        for(int h=0;h<k;h++)a[i*k+h]=leftmap.sign[i]*src[h];
    }
    for(int j=0;j<n;j++){
        const float *src=bt+k*rightmap.id[j];
        for(int h=0;h<k;h++)b[h*n+j]=rightmap.sign[j]*src[h];
    }
    memcpy(sa,aa,4*(na+PAD));memcpy(sb,bb,4*(nb+PAD));
    double ma=amplitude(at,p*k),mb=amplitude(bt,q*k),scale=ma*mb;
    assert(ma==amplitude(a,na)&&mb==amplitude(b,nb));
    /* Each FP32 input is widened exactly. Vectorization across columns is
       harmless; each scalar dot retains increasing depth order. */
    for(int h=0;h<k;h++)for(int j=0;j<q;j++)y[h*q+j]=bt[j*k+h];
    memset(ref,0,8*p*q);
    for(int i=0;i<p;i++)for(int h=0;h<k;h++){
        double v=at[i*k+h];
        for(int j=0;j<q;j++)ref[i*q+j]+=v*y[h*q+j];
    }
    if(t==SPLIT)assert(ref[1]==8610.*0x1p-23);
    if(t==PULSE){
        double target=k==1024?1.+92.*0x1.fffffep-16:1.+40.*0x1p-14;
        assert(fabs(ref[k==1024?7:11]-target)<0x1p-32);
    }
    if(t==SQUARED||t==HIDDEN_A||t==HIDDEN_B)
        assert(ref[r*q+s]==0x1p-24 && scale==0x1p-25);
    for(int j=0;j<nc;j++)c[j]=off?0x1.6734p104f:NAN;
    unsigned env=ftz?0x9fc0:0x1f80;
    _mm_setcsr(env);
    f(a,b,c,m,n,k);
    unsigned post=_mm_getcsr();
    _mm_setcsr(0x1f80);
    int damage=((env^post)&~63u)!=0;
    if(memcmp(sa,aa,4*(na+PAD))||memcmp(sb,bb,4*(nb+PAD)))damage|=2;
    for(int i=0;i<nc+PAD;i++)if(i<oc||i>=oc+nc){
        uint32_t word;memcpy(&word,cc+i,sizeof word);
        if(word!=0xa5a5a5a5u)damage|=4;
    }
    double tol=board<=128?1e-4:board<=512?1e-3:2e-3;
    double peak=-1,gold=0;int at_cell=0,bad=0;
    for(int i=0;i<m;i++){
        const double *rr=ref+q*leftmap.id[i];
        for(int j=0;j<n;j++){
            int ix=i*n+j;
            double d=rr[rightmap.id[j]]*leftmap.sign[i]*rightmap.sign[j];
            double delta=fabs((double)c[ix]-d);
            if(!isfinite(delta)||(off&&c[ix]==0x1.6734p104f))delta=INFINITY;
            if(delta>tol*scale)bad++;
            if(delta>peak){peak=delta;at_cell=ix;gold=d;}
        }
    }
    double norm=scale?peak/scale:peak?INFINITY:0.;
    if(norm>largest_norm)largest_norm=norm;
    int fail=damage||bad;
    failures+=fail;calls++;cells+=nc;
    printf("%d,%d,%d,%d,%08x,%s,%d,%d,%d,%04x,%.9g,%.9g,%.12g,%.12g,%d,%d,%.15g,%.15g,%d,%d\n",
        board,m,n,k,base,label[t],4*(oa-16),4*(ob-16),4*(oc-16),env,
        ma,mb,norm,tol,at_cell/n,at_cell%n,(double)c[at_cell],gold,bad,damage);
    free(at);free(bt);free(aa);free(bb);free(cc);free(sa);free(sb);free(ref);free(y);
    _mm_setcsr(old);
}
static int which(const char *arg,const char *x,const char *y){
    return !strcmp(arg,x)?1:!strcmp(arg,y)?2:!strcmp(arg,"both")?3:0;
}
int main(int argc,char **argv){
    if(argc<3||argc>7){
        fprintf(stderr,"usage: replay IMAGE.so BOARD [seed [quick|full|wide|CASE [aligned|offset|both [ftz|gradual|both]]]]\n");
        return 2;
    }
    char *end=NULL;
    long val=strtol(argv[2],&end,10);
    if(*end||end==argv[2]||(val&&(val<8||val>2048||(val&(val-1)))))return 2;
    int board=(int)val;
    unsigned base=argc>3?(unsigned)strtoul(argv[3],&end,0):0x38d19837u;
    if(!base||*end)return 2;
    const char *suite=argc>4?argv[4]:"quick";
    int layout=argc>5?which(argv[5],"aligned","offset"):1;
    int modes=argc>6?which(argv[6],"ftz","gradual"):1;
    if(!layout||!modes)return 2;
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
    gemm_t f=(gemm_t)dlsym(lib,"challenge_gemm");
    if(!f){fprintf(stderr,"%s\n",dlerror());return 2;}
    setvbuf(stdout,NULL,_IOLBF,0);
    puts("board,m,n,k,seed,case,aoff,boff,coff,mxcsr,maxA,maxB,norm,tol,row,col,got,ref,bad,damage");
    for(int i=0;i<(board?1:12);i++){
        int m=board?board:general[i][0];
        int n=board?board:general[i][1];
        int k=board?board:general[i][2];
        for(int t=0;t<CASES;t++){
            if(!fits(t,m,n,k))continue;
            int use=!strcmp(suite,label[t])||(!strcmp(suite,"quick")&&t<=PULSE)
                ||(!strcmp(suite,"full")&&t<RECIP_A)||(!strcmp(suite,"wide")&&t>=RECIP_A);
            if(!use)continue;
            for(int off=0;off<2;off++)if(layout&(1<<off))
                for(int z=0;z<2;z++)if(modes&(1<<z))
                    trial(f,board,m,n,k,base,t,off?3:0,!z);
        }
    }
    if(!calls){fprintf(stderr,"No cases match '%s' on board %d\n",suite,board);return 2;}
    fprintf(stderr,"board=%d seed=%08x suite=%s calls=%d cells=%llu failed=%d maxnorm=%.12g\n",
        board,base,suite,calls,(unsigned long long)cells,failures,largest_norm);
    dlclose(lib);
    return failures!=0;
}
