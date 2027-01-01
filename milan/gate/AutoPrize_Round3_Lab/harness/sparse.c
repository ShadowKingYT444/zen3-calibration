/* Independent test suite on mixed-scale sparse inputs. True products O(K).
   Named control and structured cases use the identical full FP64 reference. */
#define DEFAULT_BLAS ""
#define EXTERNAL_FP64
#define main hidden_benchmark
#include "bench.c"
#undef main
int main(int argc,char **argv){
 assert(argc>=4&&argc<19);
 int size=atoi(argv[1]),trials=atoi(argv[2]); state=1006587781;
 double lim=size<=128?.0001:size<1024?.001:.002;
 gemm fs[16];
 for(int k=3;k<argc;k++){
  void *h=dlopen(argv[k],RTLD_LOCAL|RTLD_NOW);assert(h);fs[k-3]=dlsym(h,"challenge_gemm");assert(fs[k-3]);
 }
 printf("m,n,k,mode,build,maximum,failures,first,nonfinite\n");
 for(int q=0;q<(size?1:12);q++){
  int m=size?size:shapes[q][0],n=size?size:shapes[q][1],k=size?size:shapes[q][2];
  float *a=alloc64(4*m*k),*b=alloc64(4*k*n),*c=alloc64(4*m*n);
  double *ref=alloc64(8*m*n);
  for(int mode=0;mode<8;mode++){
   double worst[16]={0};int bad[16]={0},first[16]={0},nf[16]={0};
   for(int t=0;t<trials;t++){
    double sa=t%2?.001:1000.,sb=1./sa;
    for(int i=0;i<m;i++)for(int h=0;h<k;h++){
     int keep=mode==0?i==t%m:mode==1?i%4==3:mode==2?h%4==0:mode==3?i>=m/2:mode==4?i%8==7:mode==5?h%4==1:mode==6?i>1:i%3==0;
     a[i*k+h]=val()*sa*(keep?1.:mode==4?1.e-6:0.);
    }
    for(int j=0;j<n;j++)for(int h=0;h<k;h++){
     int keep=mode==0?j==(t*11+5)%n:mode==1?j%4==3:mode==2?h%4==0:mode==3?j>=n/2:mode==4?j%8==7:mode==5?h%4==0:mode==6?j>0:j%3==0;
     b[h*n+j]=val()*sb*(keep?1.:mode==4?1.e-6:0.);
    }
    reference(a,b,ref,m,n,k);
    for(int j=0;j<argc-3;j++){
     memset(c,255,4*m*n);
     fs[j](a,b,c,m,n,k);
     for(int z=0;z<m*n;z++){
      double e=fabs(c[z]-ref[z]);
      if(!(e<=lim)){if(!bad[j])first[j]=t;bad[j]++;}
      if(!isfinite(e))nf[j]++;else if(e>worst[j])worst[j]=e;
     }
    }
   }
   for(int j=0;j<argc-3;j++)printf("%d,%d,%d,%d,%d,%.12g,%d,%d,%d\n",m,n,k,mode,j,worst[j],bad[j],first[j],nf[j]);
   fflush(stdout);
  }
  free(a);free(b);free(c);free(ref);
 }
}
