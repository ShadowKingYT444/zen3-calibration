/* Test highly coherent stripes within otherwise independent operands.
   The rank-seven difference terms magnify a sign grid even where the
   final product column is small. Inputs alternate between unit and 1000 scales. */
#define EXTERNAL_FP64
#define DEFAULT_BLAS ""
#define main basic_main
#include "../harness/bench.c"
#undef main
int main(int argc,char**argv){
    assert(argc>=4);
    int n=atoi(argv[1]),num=atoi(argv[2]),nc=argc-3;
    gemm cand[nc];
    for(int j=0;j<nc;j++){
        void*h=dlopen(argv[j+3],RTLD_NOW|RTLD_LOCAL);assert(h);
        cand[j]=dlsym(h,"challenge_gemm");assert(cand[j]);
    }
    printf("n,target,trial,scale,maximum,failures,cell\n");
    state=8275321510137;
    int bad=0; size_t size=n*n;
    for(int t=0;t<num;t++){
        double scale=t%2?1000:1;
        buf left=buffer(size,(t*3)%16),right=buffer(size,(t*7)%16),out=buffer(size,(t*13)%16);
        for(int z=0;z<size;z++){
            left.p[z]=val()*scale;right.p[z]=val()*scale;
        }
        const int kind=t/2,nelem=1+((kind>>4)&3);
        for(int j=0;j<nelem;j++){
            int r=(33*j+t*11)%128;
            for(int q=0;q<128;q++){
                float a=(kind&8)?1.f-.125f*fabsf(val()):1.f;
                if((kind&4)&&val()<0)a=-a;
                if((kind&32)&&q>=32&&q<96)a=-a;
                for(int i=0;i<n/128;i++)for(int h=0;h<n/128;h++){
                    int z=i^h;
                    /* Use independently randomized magnitudes to separate
                       sign coherence from absolute value correlation. */
                    float magnitude=1.0f-(.325f+.075f*((t/8)%10))*fabsf(val());
                    if(t&128)magnitude=(h&1)?magnitude:1.0f;
                    float sign=(z==1 || z==2)?-1.f:1.f;
                    float y=(kind&2)?(val()*0.001f):val();
                    int x=(128*i+r)*n+128*h+q,b=(128*h+q)*n+128*i+r;
                    left.p[x]=(kind&1?y:a*sign*magnitude)*scale;
                    right.p[b]=(kind&1?a*sign*magnitude:y)*scale;
                }
            }
        }
        double *gold=alloc64(size*8);reference(left.p,right.p,gold,n,n,n);
        for(int j=0;j<nc;j++){
            memset(out.p,255,4*size);
            cand[j](left.p,right.p,out.p,n,n,n);
            guards(left);guards(right);guards(out);
            double worst=0;int failures=0,cell=0;
            for(int p=0;p<size;p++){
                double e=fabs(gold[p]-out.p[p])/(scale*scale);
                if(!(e<=(n>=1024?2e-3:n>=256?1e-3:1e-4)))failures++;
                if(e>worst){worst=e;cell=p;}
            }
            if(failures)bad=1;
            printf("%d,%d,%d,%.0f,%.12g,%d,%d\n",n,j,t,scale,worst,failures,cell);
        }
        free(left.raw);free(right.raw);free(out.raw);free(gold);
    }
    return bad;
}
