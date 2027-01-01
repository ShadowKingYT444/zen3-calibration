/* Paired whole-function cost. All timing is outside the submitted sources. */
#define DEFAULT_BLAS ""
#define main hidden_benchmark
#include "bench.c"
#undef main
static double cpu(void){struct timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return t.tv_sec+1.e-9*t.tv_nsec;}
int main(int argc,char **argv){
 assert(argc>=6&&argc<=14);
 int size=atoi(argv[1]),rounds=atoi(argv[2]),count=argc-4;state=strtoull(argv[3],NULL,10);
 gemm f[10];
 for(int i=0;i<count;i++){
  void *h=dlopen(argv[4+i],RTLD_LOCAL|RTLD_NOW);
  if(!h){fprintf(stderr,"%s\n",dlerror());return 2;}
  f[i]=dlsym(h,"challenge_gemm");assert(f[i]);
 }
 printf("M,N,K,round,id,gflops,cpu_gflops,batch\n");
 for(int q=0;q<(size?1:12);q++){
  int m=size?size:shapes[q][0],n=size?size:shapes[q][1],k=size?size:shapes[q][2];
  double flops=2.*m*n*k; int batch=(int)((size?25000000.:8000000.)/flops);
  if(batch<1)batch=1;
  float *a0=alloc64((m*k+1088)*4),*b0=alloc64((k*n+1088)*4),*c0=alloc64((m*n+1088)*4);
  for(int t=0;t<rounds;t++){
   float *a=a0+16*((t*13)%64),*b=b0+16*((t*27)%64),*c=c0+16*((t*35)%64);
   for(int j=0;j<m*k;j++)a[j]=val();
   for(int j=0;j<k*n;j++)b[j]=val();
   double real[10]={0},cores[10]={0};
   int start=(t+q)%count;
   for(int j=0;j<count;j++){memset(c,255,4*m*n);f[(j+start)%count](a,b,c,m,n,k);sink+=c[0];}
   for(int r=0;r<2*count;r++){
     int j=(start+(r<count?r:2*count-1-r))%count;
     memset(c,255,4*m*n);double u=cpu(),v=now();
     for(int h=0;h<batch;h++)f[j](a,b,c,m,n,k);
     real[j]+=now()-v;cores[j]+=cpu()-u;sink+=c[(r*101+t)%(m*n)];
     if(!isfinite(sink))return 12;
   }
   for(int j=0;j<count;j++) printf("%d,%d,%d,%d,%d,%.8g,%.8g,%d\n",m,n,k,t,j,2*batch*flops/real[j]/1e9,2*batch*flops/cores[j]/1e9,batch);
   fflush(stdout);
  }
  free(a0);free(b0);free(c0);
 }
 return 0;
}
