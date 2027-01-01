/* Terry-Ding MIT. Accumulate P3 in one chain across two separated
 * P5/P6 plateaux. Dyadic near-midpoints on the quiet groups. */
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
static double ref[L];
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
static int run(kernel fn,int mode,int phase,int upper,int at){
 int i=(int[]){0,1,22,23}[phase],j=(int[]){8,29,4,27}[phase],off=upper?3:0;
 float *A=aa+16+off,*B=bb+16+2*off,*C=cc+16+3*off;
 const float poison=-0x1.5964p19f;
 for(int k=0;k<L+PAD;k++)aa[k]=bb[k]=cc[k]=poison;
 random_state=0xd2efa11du+177u*phase+831u*upper+16871u*at+31051u*mode;
 for(int k=0;k<L;k++){A[k]=draw();B[k]=draw();}
 int count=(int[]){4,6,8,9,10}[mode],power=(int[]){186,174,144,135,122}[mode];
 float t=(upper?1+0x1p-13f:1-0x1p-13f)*0x1p-9f;
 float u=2-power*0x1p-6f;
 quad z={u,-1,1,1,1,u,-1,1};
 quad taps[3]={{0,3,1,1,0,1,0,2},{0,1.5f,1,0,0,1,0,2},{0,2,1,0,0,1,0,2}};
 int lead=at? (count+1)/2 : count;
 int factor=at==1?1:at==2?2:0;
 for(int g=0;g<32;g++){
  int k=2*g;
  if(g<lead || (g>=16 && g<16+count-lead)){
   put(A,B,i,j,k,z,1);put(A,B,i,j,k+1,z,(g&1)?-1:1);
   put(A,B,i,j,k+64,z,1);put(A,B,i,j,k+65,z,1);
  }else{
   quad tap=taps[factor];
   put(A,B,i,j,k,tap,t);put(A,B,i,j,k+1,tap,0);
   put(A,B,i,j,k+64,tap,t);put(A,B,i,j,k+65,tap,t);
  }
 }
 double energy=0,es3=0;
 for(int k=0;k<H;k++){
  double a=A[i*N+k],c=A[(i+H)*N+k],d=A[(i+H)*N+k+H];
  energy+=sq(c+d-a);es3+=sq(a-c);
 }
 assert(energy<=225.28&&es3<=153.6);
 memcpy(acopy,aa,sizeof aa);memcpy(bcopy,bb,sizeof bb);
 memset(ref,0,sizeof ref);
 for(int r=0;r<N;r++)for(int k=0;k<N;k++){
  double a=A[r*N+k];
  for(int y=0;y<N;y++)ref[r*N+y]+=a*B[k*N+y];
 }
 int c12=i*N+j+H,c22=c12+H*N;
 double ex=4*count*(sq(u)-1)+3*(32-count)*sq(t)*2*taps[factor].b;
 double ey=4*count*(1+u)+3*(32-count)*sq(t)*(taps[factor].c+2*taps[factor].d);
 assert(ref[c12]==ex&&ref[c22]==ey);
 fn(A,B,C,N,N,N);
 assert(!memcmp(acopy,aa,sizeof aa)&&!memcmp(bcopy,bb,sizeof bb));
 for(int k=0;k<L+PAD;k++)if(cc+k<C||cc+k>=C+L)assert(cc[k]==poison);
 int bad=0;double worst=0,peak=0;
 for(int k=0;k<L;k++){
  assert(C[k]!=poison);
  double e=isfinite(C[k])?fabs(C[k]-ref[k]):INFINITY;
  bad+=e>1e-3;worst=fmax(worst,e);peak=fmax(peak,fabs(C[k]));
 }
 printf("mode=%d phase=%d high=%d at=%d S2=%.7g peak=%.7g C12err=%g C22err=%g worst=%.12g bad=%d\n",
        mode,phase,upper,at,energy,peak,C[c12]-ex,C[c22]-ey,worst,bad);
 return bad!=0;
}
int main(int argc,char **argv){
 int report=argc>1&&!strcmp(argv[1],"--report"),first=1+report,failed=0;
 if(argc<=first){fprintf(stderr,"usage: %s [--report] ./candidate.so ...\n",argv[0]);return 2;}
 for(int i=first;i<argc;i++){
  void *lib=dlopen(argv[i],RTLD_NOW|RTLD_LOCAL);
  if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
  kernel fn=(kernel)dlsym(lib,"challenge_gemm");
  if(!fn){fprintf(stderr,"%s\n",dlerror());return 2;}
  int n=0;
  printf("DSO %s\n",argv[i]);
  for(int m=0;m<5;m++)for(int p=0;p<4;p++)for(int h=0;h<2;h++)for(int at=0;at<3;at++)n+=run(fn,m,p,h,at);
  printf("%s failures %d/120\n",argv[i],n);
  failed|=!!n;dlclose(lib);
 }
 return failed&&!report;
}
