/* Expanded fresh-seed verification, with one FP64 reference shared by two builds. */
#define main basic_main
#include "bench.c"
#undef main
static void sample_case(gemm f[2],int m,int n,int k,int idx,uint64_t seed){
 state=seed;
 for(int j=0;j<19;j++)val();
 double scale=idx%2?1000:1;
 double limit=m<=128?1e-4:m<=512?1e-3:2e-3;
 size_t na=m*k,nb=n*k,nc=m*n;
 buf left=buffer(na,(idx*3)%16),right=buffer(nb,(idx*7)%16),out=buffer(nc,(idx*13)%16);
 for(size_t i=0;i<na;i++)left.p[i]=val()*scale;
 for(size_t i=0;i<nb;i++)right.p[i]=val()*scale;
 float *a0=alloc64(4*na),*b0=alloc64(4*nb);
 memcpy(a0,left.p,4*na);memcpy(b0,right.p,4*nb);
 double *gold=alloc64(nc*8);
 reference(a0,b0,gold,m,n,k);
 for(int c=0;c<2;c++){
  memset(out.p,0xff,4*nc);
  f[c](left.p,right.p,out.p,m,n,k);
  guards(left);guards(right);guards(out);
  assert(!memcmp(left.p,a0,4*na)&&!memcmp(right.p,b0,4*nb));
  double maximum=0;
  size_t pos=0,above=0;
  for(size_t i=0;i<nc;i++){
   double err=fabs(gold[i]-(double)out.p[i])/(scale*scale);
   if(!(err<=limit)){
    fprintf(stderr,"failure for %d,%d,%d arch=%d seed=%llu scale=%.0f cell=%zu error=%.12g\n",m,n,k,c,(unsigned long long)seed,scale,i,err);
    exit(1);
   }
   if(err>maximum){maximum=err;pos=i;}
   if(err>limit*.75)above++;
  }
  printf("%d,%d,%d,%s,%d,%llu,%.0f,%.12g,%zu,%zu,%zu\n",m,n,k,c?"znver3":"native",idx,(unsigned long long)seed,scale,maximum,pos,above,nc);
  fflush(stdout);
 }
 free(left.raw);free(right.raw);free(out.raw);free(a0);free(b0);free(gold);
}
int main(int argc,char**argv){
 assert(argc==6);
 int q=atoi(argv[1]),num=atoi(argv[2]);uint64_t seed=strtoull(argv[3],NULL,0);
 gemm cand[2];
 for(int j=0;j<2;j++){
  void*h=dlopen(argv[j+4],RTLD_NOW|RTLD_LOCAL);assert(h);
  cand[j]=dlsym(h,"challenge_gemm");assert(cand[j]);
 }
 puts("m,n,k,arch,trial,seed,scale,maxerr,worst_cell,above_three_quarters,outputs");
 for(int i=0;i<num;i++){
  for(int j=0;j<(q?1:12);j++){
   seed+=UINT64_C(0x9e3779b97f4a7c15);
   sample_case(cand,q?q:shapes[j][0],q?q:shapes[j][1],q?q:shapes[j][2],i,seed);
  }
 }
 return 0;
}
