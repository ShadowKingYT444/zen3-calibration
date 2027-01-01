/* Terry-Ding MIT, adapted from work/256/halfsum28/bridge.c.
 * A paired second-half seed and small taps test simultaneous first-half
 * P3, P5, P6 and second-half P6 loss. Independent of the GEMM source.
 * cc -std=c11 -O2 -ffp-contract=off -fno-fast-math bias256.c -ldl -lm -o bias256
 * ./bias256 ./image.so [./more.so ...] */
#include <assert.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if defined(__FAST_MATH__) || defined(NDEBUG)
#error Strict arithmetic and assertions required
#endif
enum {N=256,H=128,L=N*N,PAD=64};
typedef void (*kernel)(const float *,const float *,float *,int,int,int);
static _Alignas(64) float aa[L+PAD],bb[L+PAD],cc[L+PAD];
static float acopy[L+PAD],bcopy[L+PAD];
static uint32_t random_state;
static float draw(void){
 random_state^=random_state<<13;random_state^=random_state>>17;random_state^=random_state<<5;
 return ((int)(random_state>>8)-8388608)*0x1p-23f;
}
typedef struct {float a,b,c,d,e,f,g,h;} quad;
static void put(float *A,float *B,int i,int j,int k,quad z,float f){
 A[i*N+k]=f*z.a;A[i*N+k+H]=f*z.b;
 A[(i+H)*N+k]=f*z.c;A[(i+H)*N+k+H]=f*z.d;
 B[k*N+j]=f*z.e;B[k*N+j+H]=f*z.f;
 B[(k+H)*N+j]=f*z.g;B[(k+H)*N+j+H]=f*z.h;
}
static double sq(double x){return x*x;}
static int run(kernel fn,int mode,int phase,int upper){
 int count=(int[]){1,8,16}[mode];
 int i=(int[]){17,0}[phase],j=(int[]){14,29}[phase],off=upper?3:0;
 float *A=aa+16+off,*B=bb+16+2*off,*C=cc+16+3*off;
 const float poison=-0x1.5964p19f;
 for(int k=0;k<L+PAD;k++)aa[k]=bb[k]=cc[k]=poison;
 random_state=0xd2efa11du+177u*phase+831u*upper+35639u*mode;
 for(int k=0;k<L;k++){A[k]=draw();B[k]=draw();}
 const float t=(upper?1+0x1p-10f:1-0x1p-10f)*0x1p-9f;
 const quad z={-1,-1,1,1,-1,1,1,-1};
 const quad before={0,1+(upper?342.f:341.f)/512,1,0,0,1,0,3};
 const quad after={0,1.25f,1,0,0,0,0,4};
 /* Change the number of parallel copies, to expose fallback or packing
    effects. All affected C12 intersections have the same exact value. */
 for(int r=0;r<count;r++)for(int g=0;g<32;g++){
  int k=2*g;
  if(g>=16&&g<24){
   put(A,B,i+r,j+r,k,z,1);put(A,B,i+r,j+r,k+1,z,-1);
   put(A,B,i+r,j+r,k+64,z,0);put(A,B,i+r,j+r,k+65,z,0);
  }else{
   quad v=g<16?before:after;
   put(A,B,i+r,j+r,k,v,t);put(A,B,i+r,j+r,k+1,v,0);
   put(A,B,i+r,j+r,k+64,v,t);put(A,B,i+r,j+r,k+65,v,t);
  }
 }
 double sa=0,sb=0,ua=0,ub=0,seed3=0,seed5=0,seed6=0,large=0;
 for(int k=0;k<H;k++){
  double a=A[i*N+k],b=A[i*N+k+H],c=A[(i+H)*N+k],d=A[(i+H)*N+k+H];
  double e=B[k*N+j],f=B[k*N+j+H],h=B[(k+H)*N+j+H];
  sa+=sq(c+d-a);sb+=sq(h-f+e);ua+=sq(a-c);ub+=sq(h-f);
  if(k<64&&!(k&1)){
   double A0=A[i*N+k+1],B0=A[i*N+k+1+H],C0=A[(i+H)*N+k+1],D0=A[(i+H)*N+k+1+H];
   double E0=B[(k+1)*N+j],F0=B[(k+1)*N+j+H],H0=B[(k+1+H)*N+j+H];
   seed3-=(a+b-c-d)*(A0+B0-C0-D0)+h*H0;
   seed5-=(c+d)*(C0+D0)+(f-e)*(F0-E0);
   seed6-=(c+d-a)*(C0+D0-A0)+(h-f+e)*(H0-F0+E0);
   if(k>=32&&k<48)large+=(c+d-a+H0-F0+E0)*(C0+D0-A0+h-f+e);
  }
 }
 assert(sa<145&&sb<145&&ua<65&&ub<65);
 assert(seed3==136&&seed5==64&&seed6==144&&large==-288);
 memcpy(acopy,aa,sizeof aa);memcpy(bcopy,bb,sizeof bb);
 fn(A,B,C,N,N,N);
 assert(!memcmp(acopy,aa,sizeof aa)&&!memcmp(bcopy,bb,sizeof bb));
 for(int k=0;k<L+PAD;k++)if(cc+k<C||cc+k>=C+L)assert(cc[k]==poison);
 double peak=0,worst=0;
 for(int k=0;k<L;k++){assert(C[k]!=poison&&isfinite(C[k]));peak=fmax(peak,fabs(C[k]));}
 int bad=0,zero=0;
 double ex=(48.*3*before.b+24.*4*after.b)*sq(t);
 double predicted=(upper?(48.*10+24.*10)*sq(0x1p-9):0)-ex;
 assert(fabs(predicted)>1e-3);
 for(int r=i;r<i+count;r++)for(int s=j;s<j+count;s++){
  double dot=0;
  for(int k=0;k<N;k++)dot+=(double)A[r*N+k]*B[k*N+s+H];
  /* The dyadic dot lives on a 2^-47 grid or coarser. The large pairs
     cancel in each selected C12 and all partial sums fit in FP64. */
  assert(dot==ex);
  double e=fabs(C[r*N+s+H]-ex);
  worst=fmax(worst,e);bad+=e>1e-3;zero+=C[r*N+s+H]==0;
 }
 printf("copies=%d i=%d j=%d high=%d S2=%.7g T2=%.7g peak=%.7g "
        "want=%.12g got=%.12g predicted=%+.10g worst=%.12g zero=%d bad=%d/%d\n",
        count,i,j,upper,sa,sb,peak,ex,C[i*N+j+H],predicted,worst,zero,bad,count*count);
 fflush(stdout);return bad!=0;
}
int main(int argc,char **argv){
 if(argc<2){fprintf(stderr,"usage: %s ./candidate.so ...\n",argv[0]);return 2;}
 int failed=0;
 for(int i=1;i<argc;i++){
  void *lib=dlopen(argv[i],RTLD_NOW|RTLD_LOCAL);
  if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
  kernel fn=(kernel)dlsym(lib,"challenge_gemm");
  if(!fn){fprintf(stderr,"missing challenge_gemm\n");return 2;}
  int n=0;
  printf("DSO %s\n",argv[i]);
  for(int m=0;m<3;m++)for(int p=0;p<2;p++)for(int h=0;h<2;h++)n+=run(fn,m,p,h);
  printf("%s failures %d/12\n",argv[i],n);failed|=!!n;dlclose(lib);
 }
 return failed;
}
