// Page boundaries catch vector overreads that sanitizer instrumentation misses in assembly.
#define main regular_main
#include "bench.c"
#undef main
#include <sys/mman.h>
typedef struct {void *ptr;size_t len;float*data;} area;
static area alloc_bound(size_t count,int end){
 size_t p=sysconf(_SC_PAGESIZE),len=(count*4+p-1)/p*p+2*p;
 char*s=mmap(NULL,len,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
 assert(s!=MAP_FAILED);
 assert(!mprotect(s+p,len-2*p,PROT_READ|PROT_WRITE));
 return (area){s,len,(float*)(end ? s+len-p-count*4 : s+p)};
}
static void protect(area a){
 size_t p=sysconf(_SC_PAGESIZE);
 assert(!mprotect((char*)a.ptr+p,a.len-2*p,PROT_READ));
}
static void once(gemm f,int m,int n,int k,int end){
 area x=alloc_bound(m*k,end),y=alloc_bound(n*k,end),z=alloc_bound(m*n,end);
 for(int i=0;i<m*k;i++)x.data[i]=val();
 for(int i=0;i<n*k;i++)y.data[i]=val();
 protect(x);protect(y);memset(z.data,0xff,m*n*4);
 f(x.data,y.data,z.data,m,n,k);
 for(int i=0;i<m*n;i++)assert(isfinite(z.data[i]));
 munmap(x.ptr,x.len);munmap(y.ptr,y.len);munmap(z.ptr,z.len);
}
int main(int argc,char**argv){
 assert(argc>=3);int size=atoi(argv[2]);state=argc>3?strtoull(argv[3],NULL,0):(uint64_t)time(NULL);
 for(int i=0;i<19;i++)val();
 void*h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h){fprintf(stderr,"%s\n",dlerror());return 2;}
 gemm f=dlsym(h,"challenge_gemm");assert(f);
 for(int end=0;end<=1;end++){
  if(size)once(f,size,size,size,end);
  else for(int i=0;i<12;i++)once(f,shapes[i][0],shapes[i][1],shapes[i][2],end);
  once(f,35,17,13,end);once(f,1,1,1,end);once(f,127,65,79,end);
 }
 dlclose(h);printf("bounded reads/writes and read-only input pages OK %d\n",size);
}
