/* Terry-Ding, MIT. Directed overflow, subnormal inputs and outputs,
   plus poison and integrity checks for all N=8 coordinate positions. */
#define main directed_main
#include "../../qa/sprint29/directed.c"
#undef main
static _Alignas(4096) float a[128],b[128],c[128],ak[128],bk[128],ck[128];
static int check(gemm_t f,int t,int offset,int pos,double *worst){
 float *x=a+16+offset,*y=b+16+(7*offset)%16,*z=c+16+(5*offset)%16;
 for(int i=0;i<128;i++){a[i]=b[i]=0.0f;put(c+i,0x7fc00001u);}
 for(int i=0;i<64;i++){
  switch(t){
  case 0:x[i]=0x1p100f;y[i]=(i&8)?-0x1p100f:0x1p100f;break;
  case 1:x[i]=1;y[i]=1;break;
  case 2:x[i]=0x1p-64f;y[i]=0x1p-64f;break;
  case 3:put(x+i,0x400000);y[i]=1;break;
  case 4:if(i%8==0)put(x+i,0x400000);y[i]=1;break;
  case 5:x[i]=draw();y[i]=draw();break;
  case 6:x[i]=draw();y[i]=draw();break;
  case 7:x[i]=draw();y[i]=draw();break;
  case 8:x[i]=draw();y[i]=draw();break;
  case 9:x[i]=0x1p-30f;y[i]=0x1p-30f;break;
  }
 }
 if(t==1){
  int r=pos/8,k=pos%8;
  x[8*r+k]=x[8*r+(k^1)]=0x1p100f;
  for(int i=0;i<8;i++){y[8*k+i]=0x1p100f;y[8*(k^1)+i]=-0x1p100f;}
 }
 if(t==5)x[pos]=1.99999988f;
 if(t==6)y[pos]=2.f;
 if(t==7)x[pos]=0x1p60f;
 if(t==8)y[pos]=0x1p60f;
 memcpy(ak,a,sizeof a);memcpy(bk,b,sizeof b);memcpy(ck,c,sizeof c);
 double ma=0,mb=0,ref[64]={0};
 for(int i=0;i<64;i++){
  ma=fmax(ma,fabs(fp64(x+i)));mb=fmax(mb,fabs(fp64(y+i)));
  for(int k=0;k<8;k++)ref[i]+=fp64(x+(i/8)*8+k)*fp64(y+8*k+i%8);
 }
 unsigned control=_mm_getcsr()&~63u;
 f(x,y,z,8,8,8);
 int damage=!!(memcmp(ak,a,sizeof a)||memcmp(bk,b,sizeof b)||((_mm_getcsr()&~63u)!=control));
 for(int i=0;i<128;i++)if(c+i<z||c+i>=z+64)damage|=memcmp(c+i,ck+i,4)!=0;
 int bad=0;
 for(int i=0;i<64;i++){
  double e=fabs(fp64(z+i)-ref[i]);
  if(!isfinite(e))e=INFINITY;
  if(e>1e-4*ma*mb)bad++;
  *worst=fmax(*worst,e/(ma*mb));
 }
 if(damage){fprintf(stderr,"damage case %d off %d pos %d\n",t,offset,pos);exit(3);}
 return bad;
}
int main(int argc,char**argv){
 if(argc<2)return 2;
 int res=0;
 for(int l=1;l<argc;l++){
  void*h=dlopen(argv[l],RTLD_NOW|RTLD_LOCAL);assert(h);
  gemm_t f=(gemm_t)dlsym(h,"challenge_gemm");assert(f);
  rng=0x7ac3e131;
  for(int t=0;t<10;t++){
   double worst=0;int n=0,fail=0,bc=0;
   for(int off=0;off<16;off++)for(int pos=0;pos<((t==1||(t>=5&&t<=8))?64:1);pos++){
    int b0=check(f,t,off,pos,&worst);n++;fail+=!!b0;bc+=b0;
   }
   printf("%s mode=%x t=%d count=%d fail=%d cells=%d peak=%.12g\n",argv[l],_mm_getcsr()&~63u,t,n,fail,bc,worst);
   res|=!!fail;
  }
  dlclose(h);
 }
 return res;
}
