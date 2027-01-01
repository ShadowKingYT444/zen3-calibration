/* Terry-Ding MIT. Ordinary-scale diagnostic, no clocks or kernel modification.
   Compare dense scaled copies of exactly the same random coefficients.
   A fully rounded match suggests FP64 recovery. Confirm the branch in source.
   cc -std=c11 -O3 -fno-fast-math -ffp-contract=off uniform.c -ldl -lm -o uniform
   ./uniform ./candidate.so BOARD [trials [seed [extended]]]
   Includes the frozen standalone replay.c for utilities only. */
#define main unused_replay_main
#include "replay.c"
#undef main
static const float levels[]={1.f,.001f,1000.f,.625f,1.02f,1.125f,1.75f,2.f,31.f};
static int sweep(gemm_t f,int board,int m,int n,int k,unsigned base,int times,int levels_count){
    int na=m*k,nb=k*n,nc=m*n;
    float *aa=space(4*(na+PAD)),*bb=space(4*(nb+PAD)),*cc=space(4*(nc+PAD));
    float *sa=space(4*(na+PAD)),*sb=space(4*(nb+PAD));
    float *a=aa+16,*b=bb+16,*c=cc+16;
    double tol=board<=128?1e-4:board<=512?1e-3:2e-3;
    int bad=0;
    for(int z=0;z<levels_count;z++) {
        double worst=0;
        int damage=0,matched=0,full=0,misses=0;
        int checks=nc<256?nc:256;
        for(int trial_id=0;trial_id<times;trial_id++) {
            rng=base+trial_id*131071u+k*511u+m*1231u+n*65537u;
            if(!rng)rng=1;
            float s=levels[z];
            for(int i=0;i<na;i++)a[i]=draw()*s;
            for(int i=0;i<nb;i++)b[i]=draw()*s;
            memset(c,0xff,4*nc);
            memcpy(sa,aa,4*(na+PAD));memcpy(sb,bb,4*(nb+PAD));
            _mm_setcsr(0x9fc0);
            f(a,b,c,m,n,k);
            unsigned env=_mm_getcsr();_mm_setcsr(0x1f80);
            if((env&~63u)!=0x9fc0||memcmp(aa,sa,4*(na+PAD))||memcmp(bb,sb,4*(nb+PAD)))damage++;
            for(int j=0;j<nc+PAD;j++)if(j<16||j>=nc+16){
                uint32_t v;memcpy(&v,cc+j,4);if(v!=0xa5a5a5a5u)damage++;
            }
            for(int j=0;j<nc;j++)if(!isfinite(c[j]))damage++;
            int exact=0;
            for(int j=0;j<checks;j++){
                /* 8171 is coprime to every element count in this suite. */
                int idx=(base%nc+trial_id*7919u+j*8171u)%nc;
                int row=idx/n,col=idx%n;
                double ref=0;
                for(int h=0;h<k;h++)ref+=(double)sa[16+row*k+h]*sb[16+h*n+col];
                if(c[idx]==(float)ref)exact++;
                double err=fabs(c[idx]-ref)/((double)s*s);
                if(!isfinite(err))err=INFINITY;
                if(err>tol)misses++;
                worst=fmax(worst,err);
            }
            full+=exact==checks;matched+=exact;
        }
        printf("%d,%d,%d,%d,%08x,%.9g,%d,%d,%d,%d,%.12g,%d,%d\n",
            board,m,n,k,base,levels[z],times,full,matched,checks*times,worst,misses,damage);
        bad+=!!(misses||damage);
    }
    free(aa);free(bb);free(cc);free(sa);free(sb);
    return bad;
}
int main(int argc,char **argv){
    if(argc<3||argc>6){fprintf(stderr,"usage: uniform IMAGE.so BOARD [trials [seed [extended]]]\n");return 2;}
    char *end=NULL;long b=strtol(argv[2],&end,10);
    if(*end||end==argv[2]||(b&&(b<8||b>2048||(b&(b-1)))))return 2;
    int board=(int)b;
    int times=argc>3?atoi(argv[3]):1;
    unsigned base=argc>4?(unsigned)strtoul(argv[4],&end,0):0xb17b7c31;
    int levels_count=argc>5?9:3;
    if(!base||*end||times<1||times>1024||(argc>5&&strcmp(argv[5],"extended")))return 2;
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
    gemm_t f=(gemm_t)dlsym(lib,"challenge_gemm");if(!f)return 2;
    unsigned old=_mm_getcsr();_mm_setcsr(0x1f80);
    setvbuf(stdout,NULL,_IOLBF,0);
    puts("board,m,n,k,seed,scale,calls,all_reference_calls,exact_cells,checked_cells,peak,misses,damage");
    int bad=0;
    if(board)bad+=sweep(f,board,board,board,board,base,times,levels_count);
    else for(int i=0;i<12;i++)bad+=sweep(f,board,general[i][0],general[i][1],general[i][2],base,times,levels_count);
    _mm_setcsr(old);
    dlclose(lib);return bad!=0;
}
