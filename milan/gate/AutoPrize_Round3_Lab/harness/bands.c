/* Partial coherence test, full FP64 reference. Random independent
   magnitudes, a fraction of rows and columns with common signs. */
#define DEFAULT_BLAS ""
#define EXTERNAL_FP64
#define main hidden_benchmark
#include "bench.c"
#undef main
int main(int argc,char **argv){
 assert(argc>=4);
 int n=atoi(argv[1]),trials=atoi(argv[2]); size_t NN=(size_t)n*n;
 double lim=n<=128?.0001:n<1024?.001:.002;
 gemm fs[16];assert(argc-3<=16);
 for(int k=3;k<argc;k++){
  void *h=dlopen(argv[k],RTLD_LOCAL|RTLD_NOW);assert(h);fs[k-3]=dlsym(h,"challenge_gemm");assert(fs[k-3]);
 }
 float *a=alloc64(4*NN),*b=alloc64(4*NN),*c=alloc64(4*NN);
 double *ref=alloc64(8*NN);
 printf("n,trial,build,maximum,failures\n");
 for(int t=0;t<trials;t++){
  state=49381593819UL+t*953;
  int size=1<<((t/4)%6),pitch=n<128?n/4:128;
  int off=(t*13+5)%pitch;
  double scale=(t%4<2?1.0:1000.);
  for(size_t j=0;j<NN;j++){a[j]=val()*scale;b[j]=val()*scale;}
  for(int h=0;h<n;h++){
   float shared=val();
   for(int i=0;i<n;i++) if((i+off)%pitch<size){
    int g=(h/pitch)^(i/pitch),turn=(g^(g>>1))&1;
    float u=1.f-fabsf(val())*(t%4<2?.35f:.94f);
    float v=1.f-fabsf(val())*(t%4<2?.5f:.99f);
    float sign=turn?-1.f:1.f,sgn=(t&1)?-1.f:1.f;
    if(t&8)sign=copysignf(1.f,shared);
    if(!(t&16)||t&1)a[i*n+h]=scale*u*sign;
    if(!(t&16)||!(t&1))b[h*n+i]=scale*v*sign*sgn;
   }
  }
  reference(a,b,ref,n,n,n);
  for(int k=0;k<argc-3;k++){
   memset(c,255,4*NN);
   fs[k](a,b,c,n,n,n);
   double max=0;int count=0;
   for(size_t j=0;j<NN;j++){double e=fabs(ref[j]-c[j])/(scale*scale);if(!(e<=lim))count++;if(e>max)max=e;}
   printf("%d,%d,%d,%.12g,%d\n",n,t,k,max,count);fflush(stdout);
  }
 }
 free(a);free(b);free(c);free(ref);
}

