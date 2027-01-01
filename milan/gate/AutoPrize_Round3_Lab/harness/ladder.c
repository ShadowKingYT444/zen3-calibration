/* Power-of-two rescaling and structured product equivalence.
   Each A row is multiplied by a scale and B by its reciprocal.
   Both matrices remain finite FP32, the true product is unchanged.
   Also test mixed sparse support and a second, alternating, set of rows. */
#define EXTERNAL_FP64
#define DEFAULT_BLAS ""
#define main prior_main
#include "bench.c"
#undef main
static int ladder(gemm *fs,int count,int board,int m,int n,int k,int idx){
 size_t na=(size_t)m*k, nb=(size_t)n*k, nc=(size_t)m*n;
 buf a=buffer(na,idx*3%11),b=buffer(nb,idx*7%15),c=buffer(nc,idx*9%11);
 float *x=alloc64(na*4),*y=alloc64(nb*4);
 double *ref=alloc64(nc*8);
 double limit=board>=1024?.002:board>=256?.001:.0001;
 int failed=0;
 int levels[]={-100,-64,-26,-9,-4,0,1,3,8,24,64,100};
 for(int i=0;i<na;i++)x[i]=val();
 for(int i=0;i<nb;i++)y[i]=val();
 if(idx==1){
   for(int i=0;i<m;i++)for(int j=0;j<k;j++)if((j+i/4)%2)x[i*k+j]=0;
   for(int i=0;i<k;i++)for(int j=0;j<n;j++)if((i+j/4)%2==0)y[i*n+j]=0;
 }
 if(idx==2){
   for(int i=0;i<m;i+=2)for(int j=1;j<k;j+=2)x[i*k+j]=-x[i*k+j-1];
   for(int i=1;i<k;i+=2)for(int j=0;j<n;j+=2)y[i*n+j]=y[(i-1)*n+j];
 }
 reference(x,y,ref,m,n,k);
 for(int l=0;l<12;l++){
  int p=levels[l];
  float sa=ldexpf(1,p),sb=ldexpf(1,-p);
  for(int i=0;i<na;i++)a.p[i]=x[i]*sa;
  for(int i=0;i<nb;i++)b.p[i]=y[i]*sb;
  for(int j=0;j<count;j++){
    memset(c.p,0xff,nc*4);
    fs[j](a.p,b.p,c.p,m,n,k);
    guards(a);guards(b);guards(c);
    double peak=0;int errors=0;
    for(int i=0;i<nc;i++){
      double d=fabs(c.p[i]-ref[i]);
      if(!(d<=limit))errors++;
      if(d>peak)peak=d;
    }
    for(int i=0;i<na;i++)assert(a.p[i]==x[i]*sa);
    for(int i=0;i<nb;i++)assert(b.p[i]==y[i]*sb);
    printf("%d,%d,%d,%d,%d,%d,%.12g,%d,%zu\n",m,n,k,idx,p,j,peak,errors,nc);fflush(stdout);
    failed|=errors>0;
  }
 }
 free(a.raw);free(b.raw);free(c.raw);free(x);free(y);free(ref);return failed;
}
int main(int argc,char **argv){
 assert(argc>=4);int board=atoi(argv[1]),count=argc-3;
 state=strtoull(argv[2],NULL,0);for(int h=0;h<21;h++)val();
 gemm fs[count];int failed=0;
 for(int j=0;j<count;j++){
  void*h=dlopen(argv[j+3],RTLD_NOW|RTLD_LOCAL);assert(h);fs[j]=dlsym(h,"challenge_gemm");assert(fs[j]);
 }
 puts("m,n,k,pattern,exponent,build,maxerr,failures,outputs");
 for(int p=0;p<(board?1:12);p++)for(int idx=0;idx<3;idx++){
  failed|=ladder(fs,count,board,board?board:shapes[p][0],board?board:shapes[p][1],board?board:shapes[p][2],idx);
 }
 return failed;
}
