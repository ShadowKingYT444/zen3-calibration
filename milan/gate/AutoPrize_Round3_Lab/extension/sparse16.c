/* Dense plus sparse-row and sparse-column imbalance checks. */
#define DEFAULT_BLAS ""
#define main bench_main
#include "../harness/bench.c"
#undef main
int main(int ac,char**av){
 state=408511771;const int count=ac-1;gemm f[count];
 for(int j=0;j<count;j++){
  void*h=dlopen(av[1+j],RTLD_NOW|RTLD_LOCAL);if(!h)return 2;
  f[j]=dlsym(h,"challenge_gemm");if(!f[j])return 3;
 }
 for(int mode=0;mode<8;mode++){
  int fail[count];double worst[count];memset(fail,0,sizeof fail);memset(worst,0,sizeof worst);
  for(int k=0;k<2048;k++){
   float A[272],B[272],C[272];float *a=A+k%16,*b=B+(k*3)%16,*c=C+(k*9)%16;
   double sa=k%2?1000:.001,sb=1/sa;
   if(mode==3)sa=sb=1000;
   if(mode==4)sa=sb=1;
   for(int i=0;i<256;i++){a[i]=val()*sa;b[i]=val()*sb;}
   if(mode==1){for(int i=0;i<32;i++)a[i]=0;for(int i=0;i<256;i+=16)b[i]=0;}
   if(mode==2){for(int i=4;i<8;i++){a[16+i]=0;b[16*i]=0;}}
   if(mode==5){for(int i=0;i<16;i++)for(int j=0;j<16;j++){if(i!=k%16)a[16*i+j]=0;if(j!=k/16%16)b[16*i+j]=0;}}
   if(mode==6){for(int i=0;i<16;i++){if(i%4!=3)for(int j=0;j<16;j++)a[16*i+j]=0;if(i%4!=3)for(int j=0;j<16;j++)b[i+16*j]=0;}}
   if(mode==7){for(int i=0;i<16;i++)for(int j=0;j<16;j++){if(i%4!=3)a[16*i+j]*=1e-6f;if(j%4!=3)b[i+16*j]*=1e-6f;}}
   double ref[256];reference(a,b,ref,16,16,16);
   for(int j=0;j<count;j++){
    memset(c,255,1024);f[j](a,b,c,16,16,16);
    double e=0;
    for(int h=0;h<256;h++){
     double d=fabs(ref[h]-c[h])/(sa*sb);
     if(!isfinite(d))d=INFINITY;
     if(d>e)e=d;
    }
    if(e>1.e-4)fail[j]++;
    if(e>worst[j])worst[j]=e;
   }
  }

  for(int j=0;j<count;j++)printf("%s,%d,%d,%g\n",av[j+1],mode,fail[j],worst[j]);
 }
}
