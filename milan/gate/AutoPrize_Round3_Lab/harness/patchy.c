/* Check only a correlated upper-left corner in otherwise independent data. */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <assert.h>
#include <string.h>
#include <immintrin.h>
typedef void (*kernel)(const float*,const float*,float*,int,int,int);
static uint32_t state=56789123;
static float sample(void){state^=state<<13;state^=state>>17;state^=state<<5;return (float)(state>>8)*0x1p-24f;}
int main(int argc,char**argv){
    assert(argc>=3);
    unsigned before=_mm_getcsr();
    void *h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); if(!h){fprintf(stderr,"%s\n",dlerror());return 2;}
    kernel f=dlsym(h,"challenge_gemm");assert(f);
    unsigned after=_mm_getcsr();
    int size=atoi(argv[2]),m=size?size:16,n=size?size:128,k=size?size:128;
    if(argc==6){m=atoi(argv[3]);n=atoi(argv[4]);k=atoi(argv[5]);}
    float*a=aligned_alloc(64,((size_t)m*k*4+63)/64*64),*b=aligned_alloc(64,((size_t)k*n*4+63)/64*64),*c=aligned_alloc(64,((size_t)m*n*4+63)/64*64);
    double limit=size>=1024?2e-3:size>=256?1e-3:1e-4;
    for(int t=0;t<100;t++){
        float x[m],y[n];
        for(int i=0;i<m;i++)x[i]=.75f+.25f*sample();
        for(int j=0;j<n;j++)y[j]=.75f+.25f*sample();
        float sign[k];
        for(int q=0;q<k;q++) sign[q]=sample()>.5f?1:-1;
        int w=t/4;
        if(w==0) for(int q=0;q<k;q++)sign[q]=1;
        if(w==1) for(int q=0;q<k;q++)sign[q]=q%2?-1:1;
        if(w==2) for(int q=0;q<k;q++)sign[q]=q%64<32?-1:1;
        if(w==3) for(int q=0;q<k;q++)sign[q]=q%32<16?-1:1;
        if(w==4) for(int q=0;q<k;q++)sign[q]=q%256<128?-1:1;
        if(w==5) for(int q=0;q<k;q++)sign[q]=q%3?-1:1;
        if(t%4==1) for(int j=0;j<n;j++) if(j>=n/4)y[j]=0;
        if(t%4==1) for(int i=0;i<m;i++) if(i>=m/4)x[i]=0;
        if(t%4==2) for(int j=0;j<n;j++) y[j]=sample()<.5?-y[j]:y[j];
        if(t%4==2) for(int i=0;i<m;i++) x[i]=sample()<.5?-x[i]:x[i];
        if(t%4==3) for(int j=0;j<n;j++) y[j]=2*sample()-1;
        if(t%4==3) for(int i=0;i<m;i++) x[i]=2*sample()-1;
        for(int i=0;i<m;i++)for(int q=0;q<k;q++)a[i*k+q]=x[i]*sign[q];
        for(int j=0;j<n;j++)for(int q=0;q<k;q++)b[q*n+j]=y[j]*sign[q];
        int rows=1<<((t/4)%5);
        if(rows>m)rows=m;
        if(rows>n)rows=n;
        for(int i=rows;i<m;i++)for(int q=0;q<k;q++)a[i*k+q]=2.f*sample()-1.f;
        for(int j=rows;j<n;j++)for(int q=0;q<k;q++)b[q*n+j]=2.f*sample()-1.f;
        memset(c,255,(size_t)m*n*4);f(a,b,c,m,n,k);
        int fail=0,wi=0,wj=0;double maxerr=0.;
        for(int i=0;i<rows;i++)for(int j=0;j<rows;j++){
            double gold=(double)k*(double)x[i]*y[j];
            double delta=fabs(gold-c[i*n+j]);
            if(!isfinite(c[i*n+j]))delta=INFINITY;
            if(delta>maxerr){wi=i;wj=j;maxerr=delta;}
            fail+=(delta>limit);
        }
        printf("%s,%d,%d,%d,%d,%d,%d,%.11g,%a,%a,%.12g,%.12g,%x,%x\n",argv[1],size,m,n,k,t,fail,maxerr,x[wi],y[wj],(double)k*x[wi]*y[wj],(double)c[wi*n+wj],before,after);fflush(stdout);
    }
}
