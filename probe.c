/* Independent numerical regression probe. Never linked into a submission.
   Compile the reference separately from candidate code, without fast-math. */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*gemm_t)(const float*,const float*,float*,int,int,int);
static const int general[][3]={{7,7,7},{13,13,13},{15,15,15},{23,23,23},
  {31,31,31},{45,45,45},{50,50,50},{63,63,63},{100,100,100},
  {48,48,100},{16,128,128},{128,16,128}};
static const struct {const char *name; float a,b; int vary,spike;} cases[]={
  {"unit",1,1,0,0},{"constant_AB",1,.001f,0,0},{"constant_BA",.001f,1,0,0},
  {"small_AB",1,0x1p-24f,0,0},{"small_BA",0x1p-24f,1,0,0},
  {"random_AB",1,.001f,1,0},{"random_BA",.001f,1,1,0},
  {"outlier_A",1,.001f,1,1},{"outlier_B",.001f,1,1,2}
};
static uint32_t state, seed=0x61229u;
static float draw(void){
    state^=state<<13; state^=state>>17; state^=state<<5;
    return (float)(state>>8)*0x1p-23f-1.0f;
}
static void *pool(size_t n){
    void *p=NULL;
    if(posix_memalign(&p,64,n+256)) exit(2);
    return p;
}
static void run(gemm_t gemm,int board,int m,int n,int k,int off){
    size_t na=(size_t)m*k,nb=(size_t)k*n,nc=(size_t)m*n;
    float *a0=pool(na*4),*b0=pool(nb*4),*c0=pool(nc*4);
    float *a=a0+off,*b=b0+3*off,*c=c0+5*off;
    float *ac=pool(na*4),*bc=pool(nb*4);
    double *d=pool(nc*sizeof(double));
    double base=board>=1024?.002:board>=256?.001:.0001;
    for(size_t t=0;t<sizeof(cases)/sizeof(cases[0]);t++){
        state=seed+31*m+7*n+k;
        /* Above 256 use eight distinct A rows and repeat them to keep the
           independent FP64 oracle cheap. All B columns are independently drawn. */
        int nr=cases[t].vary?(m>256?8:m):1;
        for(int i=0;i<nr*k;i++) a[i]=cases[t].a*(cases[t].vary?draw():1);
        for(size_t i=0;i<nb;i++) b[i]=cases[t].b*(cases[t].vary?draw():1);
        if(cases[t].spike==1) a[nr*k-3]=1000;
        if(cases[t].spike==2) b[nb-5]=-1000;
        for(int i=nr;i<m;i++) memcpy(a+i*k,a+(i%nr)*k,k*4);
        memcpy(ac,a,na*4); memcpy(bc,b,nb*4);
        double ma=0,mb=0;
        for(size_t i=0;i<na;i++) if(fabs(a[i])>ma)ma=fabs(a[i]);
        for(size_t i=0;i<nb;i++) if(fabs(b[i])>mb)mb=fabs(b[i]);
        double tol=base*ma*mb;
        for(int i=0;i<nr;i++){
            for(int j=0;j<n;j++)d[i*n+j]=0;
            for(int l=0;l<k;l++)for(int j=0;j<n;j++)
                d[i*n+j]+=(double)a[i*k+l]*(double)b[l*n+j];
        }
        for(size_t u=0;u<nc;u++) c[u]=NAN;
        gemm(a,b,c,m,n,k);
        int changed=memcmp(a,ac,na*4)!=0||memcmp(b,bc,nb*4)!=0;
        size_t bad=0,worst=0;
        double peak=0;
        for(size_t u=0;u<nc;u++){
            double err=isfinite(c[u])?fabs((double)c[u]-d[u%(nr*n)]):INFINITY;
            if(err>tol)bad++;
            if(err>peak){peak=err;worst=u;}
        }
        printf("%d,%d,%d,%d,%s,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%zu,%zu,%.12g,%.12g,%d\n",
          board,m,n,k,cases[t].name,off,ma,mb,tol,peak,peak/tol,bad,worst,d[worst%(nr*n)],(double)c[worst],changed);
    }
    free(a0);free(b0);free(c0);free(ac);free(bc);free(d);
}
int main(int argc,char **argv){
    if(argc!=3 && argc!=4)return 2;
    if(argc==4)seed=(uint32_t)strtoul(argv[3],NULL,0);
    int b=atoi(argv[2]);
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
    gemm_t gemm=(gemm_t)dlsym(lib,"challenge_gemm");
    if(!gemm)return 2;
    for(int off=0;off<2;off++){
        if(b)run(gemm,b,b,b,b,off);
        else for(size_t i=0;i<sizeof(general)/sizeof(general[0]);i++)
            run(gemm,0,general[i][0],general[i][1],general[i][2],off);
    }
    dlclose(lib);
    return 0;
}
