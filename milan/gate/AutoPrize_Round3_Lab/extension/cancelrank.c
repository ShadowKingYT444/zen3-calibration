/* Offline rank-one stress with a known double-precision result.
   Vary the reduction signs, row/column signs, rank-one scales, coherence,
   concentration, input offsets and the aligned streaming-store address. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
typedef void (*kernel)(const float*,const float*,float*,int,int,int);
static uint32_t state=9351917u;
static uint32_t bits(void){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
static float unit(void){return (float)(bits()>>8)*0x1p-24f;}
static int signbitv(void){return 2*(int)(bits()>>31)-1;}
int main(int argc,char**argv){
  assert(argc>=4);
  int n=atoi(argv[1]),trials=atoi(argv[2]),count=argc-3;
  assert(n==32||n==64||n==128);
  kernel f[count];
  int fail[count],cases[count],bad[count];
  double peak[count];
  for(int z=0;z<count;z++){
    void*h=dlopen(argv[z+3],RTLD_NOW|RTLD_LOCAL);assert(h);
    f[z]=(kernel)dlsym(h,"challenge_gemm");assert(f[z]);
    fail[z]=cases[z]=bad[z]=0;peak[z]=0;
  }
  _Alignas(64) float left[16400],right[16400],output[16400],u[128],v[128];
  int p[128],q[128];
  for(int t=0;t<trials;t++){
    float *a=left+(bits()&15),*b=right+(bits()&15),*c=output+((bits()&1)*8);
    int w=t%12,e=((t/12)%5)*(((t/60)&1)?-1:1);
    float scale=(t/120)%2?1000.f:1.f;
    if(t%240<48)e=0;
    double norm=(double)scale*scale;
    for(int i=0;i<n;i++){
      float x=1.f-unit()*.25f,y=1.f-unit()*.25f;
      if(i>n/8&&(t/240)%4==1)x=y=0;
      if(i>0&&(t/240)%4==2){x*=unit();y*=unit();}
      if(i>n/2&&(t/240)%4==3)x*=unit();
      u[i]=ldexpf((float)signbitv()*scale*x,e);
      v[i]=ldexpf((float)signbitv()*scale*y,-e);
    }
    int s=0;
    for(int k=0;k<n;k++){
      int g=1;
      if(w==1)g=-1;
      if(w==2)g=k%2?1:-1;
      if(w==3)g=k<n/2?1:-1;
      if(w==4)g=k%16<8?1:-1;
      if(w==5)g=(k%16<8)^(k>=n/2)?1:-1;
      if(w==6)g=(k%4==0)?1:-1;
      if(w==7)g=k<n*5/8?1:-1;
      if(w==8)g=(k%16<9)?1:-1;
      if(w==9)g=(k%16<10)?1:-1;
      if(w>9)g=signbitv();
      p[k]=signbitv();q[k]=p[k]*g;s+=g;
      for(int i=0;i<n;i++){
        a[i*n+k]=u[i]*p[k];
        b[k*n+i]=v[i]*q[k];
      }
    }
    for(int z=0;z<count;z++){
      memset(c,255,n*n*sizeof(float));
      f[z](a,b,c,n,n,n);
      int hits=0;
      for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        double d=fabs((double)c[i*n+j]-s*(double)u[i]*v[j])/norm;
        if(!isfinite(d))d=INFINITY;
        if(d>peak[z]){peak[z]=d;bad[z]=t;}
        if(d>1e-4)hits++;
      }
      fail[z]+=hits;cases[z]+=hits!=0;
    }
  }
  for(int z=0;z<count;z++)printf("%s,%d,%d,%d,%d,%.10g,%d\n",argv[z+3],n,trials,cases[z],fail[z],peak[z],bad[z]);
}
