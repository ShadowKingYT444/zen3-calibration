/* Terry-Ding MIT. N512. Two exact simultaneous products by Victor Pan,
 * with signed corrections. Every M uses the Winograd scalar pair identity.
 * Two ordinary updates follow each pair, inspired by the 2x32 layout in
 * #38717 (saatvik-viniak, SohaibAli9 et al., MIT) and earlier credited
 * work. New pack and reduction code. Both outer trees use the same XOR
 * matching. Each input is checked during conversion, and a weighted
 * energy test diverts sensitive entries to ordered binary64 arithmetic.
 * Each two-row update also requests 24 complete cache lines for the next
 * packed operands. All addresses are inside our owned workspace. The final
 * call requests the region containing the first correction's A and V.
 * Platform support, transpose, fallback and notices from #41550 follow.
 */
/* Terry-Ding MIT. Pan N256 with 8x8 products. A single packed copy
 * of each operand, persistent partial sums and exact first-writer
 * initialization. The dual updates keep the original reduction order.
 * Historical notices from my previous study follow.
 */
/* Terry-Ding MIT. N256. Exact two-product aggregation by Victor Pan,
 * as reviewed in Solomonik and Blaeser, arXiv:2610.26563, section 1.
 * Upper/lower 128x256 slabs, eight-row blocks, cyclic lane order, dual
 * updates and bounded rounding trees. The only retained implementation
 * is the FP64 recovery and platform support from #40852. Preserved
 * historical notices below describe the previous family.
 */
/* Terry-Ding MIT. N256 based on #40817. In each repeated leaf
 * start the first 48 operations with the row term and the
 * next 48 with the remaining term. No lookahead for the bias.
 * All direct pairs retain their two depth-64 chains. */
/* Terry-Ding, MIT. Derived from my #40495. Enforce a separate
 * absolute cap of 32 on each row and column correction in addition to
 * the relative tests. The biased leaf then starts strictly inside
 * (-64,64), including when many rows share large signed corrections. */
/* Terry-Ding MIT N256. Start a new reduction from zero at
 * depth 64 for P1, P5, P6, P7 and during direct B packing.
 * Join the two sums using 64 spare panel words. */
/* Terry-Ding MIT, N256. Protect P6 against long cancellation
 * by tracking the squared norm of every packed T2 column.
 * Observe each word before its storage is reused for T4.
 * This complements the S2 row bound and the S3/T3 tests. */
/* Terry-Ding MIT. N256 recovery for product overflow and subnormals.
 * The 32-deep direct path requires a weighted bound on all 256 depths.
 * Otherwise widen before multiplication. Prior notices follow. */
/* Terry-Ding MIT. All software hints inside live panels.
 * Skip lookahead during the final two FK steps. */
/* Terry-Ding MIT. T31 keeps the exact B peak in YMM11.
 * Accumulate the fourth group through an FMA213 with an addend
 * in the already allocated correction vector. */
/* Terry-Ding MIT. B11, B21 and B22 share the first-copy bound.
 * B12 has a separate check. The T2 projection is excluded from
 * this raw maximum and retains its own numerical tests. */
/* Terry-Ding MIT. AP1 covers A11 and A21, AP2 covers A22 and
 * S4 covers A12. Track the unsigned maximum of twice each encoding.
 * Shifting away the low bit recovers the exact absolute peak. */
/* Terry-Ding, MIT. 2x32 AVX2 four-depth groups.
 * Restore the original three leaf schedules of #34380.
 * Operand-age experiments inspired by Violet Turner #34540 (MIT), N64.
 * Keep each chain of rounded terms and all input and output guards. */
/* Terry-Ding, MIT. Monitor A and B throughout packing.
 * Reject every modulus above one. Retain a direct, balanced fallback. */
/* Terry-Ding MIT. Accumulate and check every column norm
 * of B22-B12 using four independent registers during its production.
 * All meters are reset for every call. */
/* Terry-Ding MIT. Track the squared row norms of A11-A21
 * during packing. Large values can cancel again in A22-(A11-A21)
 * and leave C21 at risk even for modest final results. */
/* Terry-Ding 2026 MIT. Check S2 energy during packing to catch
 * large, cancelling intermediate values in seven-product multiplication.
 * Return to the existing shorter chains for a high-energy projection. */
/* Terry-Ding, MIT. In-register reduction of full output magnitudes.
 * Keep one live maximum in YMM12 across all eight output vectors.
 * Reorder accumulator initialization so peak storage follows the last product. */
/* Terry-Ding 256. Adapted from quietkernel-v91 #32437 (MIT).
 * Packed schedule with a full-result in-register magnitude check.
 * Input scale, correlation checks and balanced FP32 fallback are from #33932.
 * Historical upstream notices follow. */
/* v9.1: v9 + leaf kl_col/kl_row/kl_fin helpers placed after wino256 -> wino256 matches #29843 layout (0 vzeroupper, sub $0x48,%rsp, 0 realign, 0 spills, ~0x750B); keeps exact V5/V9 safety, wa, wf, dynamic GuardBuf, lazy THP, static SCR256. */
/* kamenlevi, 26 Dec 2026: guard against mixed magnitudes over all rows and columns, no large-page request. */
/* kamenlevi: the store and P6 tile loops in new instruction orders, found by a search of our own and confirmed inside this kernel. */
/* kamenlevi, December 2026, on #28429 by saatvik-viniak (MIT); credits and license follow. Same products, new order of work: P1 with P7, P5 with P6 and P2 with P4 run
 * panel by panel, so each packed B panel is turned into the next operand while it is still in L1; the A operands of a pair are formed in one pass, four passes
 * over A instead of six (S2 = A22 - S3, S1 = S2 + A11). */
/* Derived from autoprize entry #25744 by SohaibAli9 and #27957 by tcb_dna; changes by saatvik-viniak: Opus-1 g2 rolling 2x32 tiles with tuned byte positions and contiguous 256B scratch layout. */
/*
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize contributor (work_g4_sree)
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
/*
 * Changes by SohaibAli9 (2026), starting from autoprize entry #24269 by karnati_praveen (work_g4_sree):
 * - The K positions are renumbered so that the products, pairings, xi/eta sums and the order of additions are those of
 *   tcb_dna #13343. The output is bit-identical to #13343 except in rows 0 and 1 of the first 32 columns of C12, which
 *   are summed with plain FMA here.
 * - In the three leaf kernels (store, accumulate, P6) instruction order, register use, loop alignment and the scratch
 *   prefetches were searched by timing each leaf inside the full 256x256 call on a Zen 3 (Milan) core.
 * - Each leaf enters its loop directly, so the row-pair transition code and its padding are not executed on entry.
 *
 * The one-level Winograd structure with 2x32 mixed direct/inner-product tiles is shared with these MIT-licensed
 * autoprize entries, credited here: tcb_dna #13343 #13254 #9638 #7829 #7421 #6991 #5892 #5726 #5635 #5528 #3515;
 * apullin #8952 #7676 #7652 #5937 #5908 #5893 #5825 #5771 #5717 #5647 #5577; tugay #12269 #5739 #5631 #5630;
 * Lexovian #16910 #6455; saatvik-viniak #8347 #7572 #7550 #5700 #3673; antoine-olivier #6314; CubeJerry #2311.
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
 */
/*
 * N=256 for Zen 3, one level of Winograd's variant (7 products) over a 2x32 tile that mixes direct and inner-product terms.
 * - A is packed in natural order with the rows walked upwards, so the hardware prefetchers can follow.
 * - B is packed four K positions at a time. The Winograd half pairs (0,1),(2,3).
 * - Every first row pair is computed while its B panel is packed, including all four B22 panels of P3.
 * - The order of the instructions in the leaves was tuned by timing on the target.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
/* Subnormal conversion follows our earlier N8 readpair code. */
static inline unsigned g4_bits(const float *p){
 unsigned u;__builtin_memcpy(&u,p,4);return u;
}
static inline double g4_read(const float *p){
 unsigned u=g4_bits(p),v=u&0x7fffffffu;
 if(v>=0x800000u)return *p;
 return ((u>>31)?-(double)v:(double)v)*0x1p-149;
}
static __attribute__((noinline,cold,optimize("no-associative-math"))) void g4_fallback(
 const float *A,const float *B,float *C,int M,int N,int K){
 if(M<=0||N<=0)return;
 if(K<=0){memset(C,0,(size_t)M*N*4);return;}
 if(M==512&&N==512&&K==512){
  _Alignas(64) double panel[512][8];
  for(int j=0;j<512;j+=8){
   for(int k=0;k<512;k++)for(int t=0;t<8;t++)panel[k][t]=g4_read(B+k*512+j+t);
   for(int i=0;i<512;i+=4){
    double q[4][8]={{0}};
    for(int k=0;k<512;k++)for(int r=0;r<4;r++){
     double a=g4_read(A+(i+r)*512+k);
     for(int t=0;t<8;t++)q[r][t]+=a*panel[k][t];
    }
    for(int r=0;r<4;r++)for(int t=0;t<8;t++)C[(i+r)*512+j+t]=(float)q[r][t];
   }
  }
  return;
 }
 for(int i=0;i<M;i++)for(int j=0;j<N;j++){
  double x=0;
  for(int k=0;k<K;k++)x+=g4_read(A+(size_t)i*K+k)*g4_read(B+(size_t)k*N+j);
  C[(size_t)i*N+j]=(float)x;
 }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("no-associative-math","fp-contract=off")
#endif
typedef __m256 Y;
typedef __m256i I;
typedef struct {Y v[2][32],pad[2];} AX;
typedef struct {Y v[4][32],pad[2];} BY;
typedef struct {Y x[6];} Axis;
typedef struct {Y v[64],pad[2];} Tile;
typedef struct {Tile common,c[3],d[3];} Slots;
typedef struct {Y v[6][33];} Mixed;
typedef struct {
 const Tile *c,*d;
 float *tc,*td;
 Y *low;
 int level;
} Target;
typedef struct {
 AX a[256],u[256];
 BY b[256];
 AX s[16],t[16];
 BY r[16],w[16];
 Axis pr[16],nr[16],co[16],ro[16],hcol[16],hrow[16];
 Axis pcost[256];
 Y es[16][2],et[16][2],er[16][4],ew[16][4];
 Tile ch[16],dh[16],cm[16],dm[16];
 Slots slots[16];
 Mixed buf;
 AX tx;
 BY ty;
 Y low[16];
} AP;
static union {AP work; char hp[4194304];} pool __attribute__((aligned(2097152)));
_Static_assert(sizeof(AP)<=4194304 && sizeof(Tile)==2112 && sizeof(Slots)==14784 && offsetof(Target,level)==40,"scratch");
#define W pool.work
#define AFN static __attribute__((noinline,noclone,aligned(32)))
#define AIN static inline __attribute__((always_inline))
#define HIDDEN __attribute__((visibility("hidden")))
HIDDEN void ds_main(const Y*,const Tile*,const Tile*,float*,float*,int,const AX*,const AX*,const BY*,const BY*);
HIDDEN void ds_direct(const AX*,const BY*,const Target*);
HIDDEN void ds_pack(const Y*,const Y*,Y*,Y*,Y*,int);
#define ADD _mm256_add_ps
#define SUB _mm256_sub_ps
#define MUL _mm256_mul_ps
#define FM _mm256_fmadd_ps
#define BROAD _mm256_set1_ps
#define ZER _mm256_setzero_ps()
AIN I observe(I h,Y a){
 I v=_mm256_castps_si256(a);
 return _mm256_max_epu32(h,_mm256_add_epi32(v,v));
}
AIN int too_large(I x){
 I q=_mm256_cmpgt_epi32(_mm256_srli_epi32(x,1),_mm256_set1_epi32(0x3f800000));
 return _mm256_movemask_ps(_mm256_castsi256_ps(q))!=0;
}
AIN void transpose(Y *p,Y x0,Y x1,Y x2,Y x3,Y x4,Y x5,Y x6,Y x7){
 #define U(a,b) _mm256_unpacklo_ps(x##a,x##b)
 #define V(a,b) _mm256_unpackhi_ps(x##a,x##b)
 Y a=U(0,1),b=U(2,3),c=U(4,5),d=U(6,7);
 Y e=V(0,1),f=V(2,3),g=V(4,5),h=V(6,7);
 #undef U
 #undef V
 #define PA(t,l,r,s) do {Y q=_mm256_shuffle_ps(l,r,s); Y y=_mm256_shuffle_ps(l##2,r##2,s); p[t]=_mm256_permute2f128_ps(q,y,0x20);p[t+4]=_mm256_permute2f128_ps(q,y,0x31);}while(0)
 Y a2=c,b2=d,e2=g,f2=h;
 PA(0,a,b,0x44);PA(1,a,b,0xee);PA(2,e,f,0x44);PA(3,e,f,0xee);
 #undef PA
}

AFN int rawx(const float *a){
 I h=_mm256_setzero_si256(),p=h,r=h,s=h;
 for(int i=0;i<32;i++)for(int j=0;j<16;j++){
  AX *q=i<16?W.a+16*i+j:W.u+16*(i-16)+j;
  for(int g=0;g<2;g++){
   #pragma GCC unroll 1
   for(int t=0;t<32;t+=8){
    const float *v=a+8192*i+4096*g+32*j+t;
    #define ROW(z) _mm256_loadu_ps(v+512*(z))
    Y a0=ROW(0),a1=ROW(1),a2=ROW(2),a3=ROW(3);
    Y a4=ROW(4),a5=ROW(5),a6=ROW(6),a7=ROW(7);
    #undef ROW
    h=observe(observe(h,a0),a4);p=observe(observe(p,a1),a5);
    r=observe(observe(r,a2),a6);s=observe(observe(s,a3),a7);
    transpose(q->v[g]+t,a0,a1,a2,a3,a4,a5,a6,a7);
   }
  }
 }
 return !too_large(_mm256_max_epu32(_mm256_max_epu32(h,p),_mm256_max_epu32(r,s)));
}
AFN int rawy(const float *b){
 I h=_mm256_setzero_si256(),p=h,r=h,s=h;
 for(int j=0;j<16;j++)for(int k=0;k<16;k++){
  BY *q=W.b+16*j+k;
  #pragma GCC unroll 2
  for(int t=0;t<32;t++){
   const float *v=b+16384*j+512*t+32*k;
   Y x0=_mm256_loadu_ps(v),x1=_mm256_loadu_ps(v+8);
   Y x2=_mm256_loadu_ps(v+16),x3=_mm256_loadu_ps(v+24);
   h=observe(h,x0);p=observe(p,x1);r=observe(r,x2);s=observe(s,x3);
   q->v[0][t]=x0;q->v[1][t]=x1;q->v[2][t]=x2;q->v[3][t]=x3;
  }
 }
 return !too_large(_mm256_max_epu32(_mm256_max_epu32(h,p),_mm256_max_epu32(r,s)));
}
#define TREE(NAME,TYPE,GROUPS,STEP) \
AFN void NAME(const TYPE *x,TYPE *dst,Y *err){ \
 for(int f=0;f<GROUPS;f++){ \
  Y e0=ZER,e1=ZER,e2=ZER,e3=ZER; \
  _Pragma("GCC unroll 1") \
  for(int t=0;t<32;t++){ \
   Y a[8]; \
   _Pragma("GCC unroll 8") \
   for(int j=0;j<8;j++){a[j]=ADD(x[STEP*j].v[f][t],x[STEP*(j+8)].v[f][t]);e0=FM(a[j],a[j],e0);} \
   _Pragma("GCC unroll 4") \
   for(int j=0;j<4;j++){a[j]=ADD(a[j],a[j+4]);e1=FM(a[j],a[j],e1);} \
   _Pragma("GCC unroll 2") \
   for(int j=0;j<2;j++){a[j]=ADD(a[j],a[j+2]);e2=FM(a[j],a[j],e2);} \
   Y a0=ADD(a[0],a[1]);e3=FM(a0,a0,e3);dst->v[f][t]=a0; \
  } \
  err[f]=FM(e0,BROAD(.375f),FM(e1,BROAD(.25f),FM(e2,BROAD(.1875f),MUL(e3,BROAD(.125f))))); \
 } \
}
TREE(asum,AX,2,1)
TREE(usum,AX,2,16)
TREE(bsum,BY,4,1)
TREE(vsum,BY,4,16)
#undef TREE
AIN void weights(const Y *x,Y *raw,Y *high,Y *high2,Y *partner){
 Y n=ZER,d=ZER;
 #pragma GCC unroll 1
 for(int t=0;t<32;t+=8){
  #define WTO(j) do{Y v=x[t+j],q=MUL(v,v);n=ADD(n,q);d=FM(q,BROAD(.5f*(15-j)),d);}while(0)
  WTO(0);WTO(1);WTO(2);WTO(3);WTO(4);WTO(5);WTO(6);WTO(7);
  #undef WTO
 }
 *raw=ADD(*raw,n);
 if(high){*high=ADD(*high,d);*high2=ADD(*high2,d);}
 if(partner)*partner=FM(d,BROAD(4),MUL(n,BROAD(21)));
}
AFN void terms(void){
 memset(W.pr,0,sizeof W.pr);memset(W.nr,0,sizeof W.nr);
 memset(W.hcol,0,sizeof W.hcol);memset(W.hrow,0,sizeof W.hrow);
 for(int i=0;i<16;i++){
  asum(W.a+16*i,W.s+i,W.es[i]);usum(W.u+i,W.t+i,W.et[i]);
  bsum(W.b+16*i,W.r+i,W.er[i]);vsum(W.b+i,W.w+i,W.ew[i]);
 }
 for(int j=0;j<16;j++)for(int k=0;k<16;k++){
  int z=16*j+k;
  for(int f=0;f<2;f++){
   weights(W.a[z].v[f],W.pr[j].x+f,NULL,NULL,W.pcost[z].x+f);
   weights(W.u[z].v[f],W.nr[j].x+f,W.hcol[k].x+f,W.hrow[j].x+f,NULL);
  }
  for(int f=0;f<4;f++)weights(W.b[z].v[f],W.pr[k].x+2+f,W.hcol[k].x+2+f,W.hrow[j].x+2+f,W.pcost[z].x+2+f);
 }
}
AIN Target select_slot(int j,int k,int l,Tile *c,Tile *d){
 Target t={&W.slots[j^1].common,&W.slots[j].common,NULL,NULL,W.low,l};
 if(l==0)t.tc=t.td=(float*)&W.slots[j].common;
 else if(l==4){t.tc=(float*)&c[k];t.td=(float*)&d[j];}
 else{
  t.tc=(float*)&W.slots[j^(1<<l)^1].c[l-1];
  t.td=(float*)&W.slots[j].d[l-1];
 }
 return t;
}
AFN void cross(void){
 for(int g=0;g<16;g++){
  int l=__builtin_ctz((unsigned)g+1);
  #pragma GCC unroll 1
  for(int j=0;j<16;j++){
   int k=j^g,z=16*j+k;
   Target d=select_slot(j,k,l,W.ch,W.dh);
   ds_direct(W.u+z,W.b+z,&d);
  }
 }
}
AFN void sweep(int i){
 memset(W.co,0,sizeof W.co);memset(W.ro,0,sizeof W.ro);
 for(int g=0;g<16;g++){
  int l=__builtin_ctz((unsigned)g+1);
  #pragma GCC unroll 1
  for(int j=0;j<16;j++){
   int k=j^g,z=16*j+k;
   Target d=select_slot(j,k,l,W.cm,W.dm);
   ds_pack(W.a[16*i+j].v[0],W.u[z].v[0],W.buf.v[0],W.co[k].x,W.ro[j].x,2);
   ds_pack(W.b[z].v[0],W.b[16*k+i].v[0],W.buf.v[2],W.co[k].x+2,W.ro[j].x+2,4);
   unsigned p=16*g+j+1;
   int nj=p&15,nk=nj^((p>>4)&15),ni=(p==256&&i<15)?i+1:i;
   ds_main(W.buf.v[0],d.c,d.d,d.tc,d.td,l,W.a+16*ni+nj,W.u+16*nj+nk,
           W.b+16*nj+nk,W.b+16*nk+ni);
  }
 }
}
AFN void subtract(const Y s[][32],const Y t[][32],Y x[][32],Y *energy,const Y *es,const Y *et,int groups){
 for(int f=0;f<groups;f++){
  Y e0=ZER,e1=ZER;
  #pragma GCC unroll 1
  for(int z=0;z<32;z+=8){
   #define CT(j,e) do {Y v=SUB(s[f][z+j],t[f][z+j]);x[f][z+j]=v;e=FM(MUL(v,v),BROAD(.125f*(10-j)+.09375f),e);}while(0)
   CT(0,e0);CT(1,e1);CT(2,e0);CT(3,e1);CT(4,e0);CT(5,e1);CT(6,e0);CT(7,e1);
   #undef CT
  }
  energy[f]=ADD(energy[f],ADD(ADD(es[f],et[f]),ADD(e0,e1)));
 }
}
AFN float repair(const float *a,const float *b,int row,int col){
 double sum=0;
 #pragma GCC unroll 1
 for(int t=0;t<512;t++)sum+=g4_read(a+row*512+t)*g4_read(b+t*512+col);
 return (float)sum;
}
AIN int validate(const float *a,const float *b,float *c,int i,int j,Axis *e,const Axis *h,int lower,const Axis *raw,int *count){
 Axis s;
 for(int r=0;r<2;r++){
  Y u=ADD(e->x[r],ADD(h->x[r],lower?W.nr[i].x[r]:W.pr[i].x[r]));
  if(lower)u=ADD(u,raw->x[r]);
  s.x[r]=u;
 }
 for(int t=2;t<6;t++){
  Y v=ADD(e->x[t],ADD(h->x[t],W.pr[j].x[t]));
  if(!lower)v=ADD(v,raw->x[t]);
  s.x[t]=v;
 }
 Y u=_mm256_max_ps(s.x[0],s.x[1]),v=_mm256_max_ps(_mm256_max_ps(s.x[2],s.x[3]),_mm256_max_ps(s.x[4],s.x[5]));
 u=_mm256_max_ps(u,_mm256_permute2f128_ps(u,u,1));
 u=_mm256_max_ps(u,_mm256_permute_ps(u,0x4e));
 u=_mm256_max_ps(u,_mm256_permute_ps(u,0xb1));
 if(__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(ADD(u,v),BROAD(16720.f),_CMP_GT_OQ))!=0,0)){
  float q[48];memcpy(q,s.x,sizeof q);
  for(int r=0;r<16;r++)for(int t=0;t<32;t++)if(q[r]+q[16+t]>16720.f){
   if(++*count>256)return 0;
   int row=256*lower+16*i+r,col=32*j+t;
   c[row*512+col]=repair(a,b,row,col);
  }
 }
 return 1;
}
AFN int finish(const float *a,const float *b,float *c,int i,int *count){
 for(int j=0;j<16;j++){
  Target p={W.cm+j,W.ch+j,c+8192*i+32*j,NULL,W.low,5};
  Target q={W.dm+j,W.dh+j,c+131072+8192*j+32*i,NULL,W.low,6};
  subtract(W.s[i].v,W.t[j].v,W.tx.v,W.co[j].x,W.es[i],W.et[j],2);
  ds_direct(&W.tx,W.b+16*j+i,&p);
  if(!validate(a,b,c,i,j,W.co+j,W.hcol+j,0,W.pcost+16*j+i,count))return 0;
  subtract(W.r[j].v,W.w[i].v,W.ty.v,W.ro[j].x+2,W.er[j],W.ew[i],4);
  ds_direct(W.a+16*i+j,&W.ty,&q);
  if(!validate(a,b,c,j,i,W.ro+j,W.hrow+j,1,W.pcost+16*i+j,count))return 0;
 }
 return 1;
}
#undef ADD
#undef SUB
#undef FM
#undef MUL
#undef BROAD
#undef ZER
#define X(A,D) "vbroadcastss " #A "(%rdi),%ymm" #D "\n"
#define LD(R,A,D) "vmovaps " #A "(%" #R "),%ymm" #D "\n"
#define ST(R,A,D) "vmovaps %ymm" #D "," #A "(%" #R ")\n"
#define OUT(A,D) "vmovups %ymm" #D "," #A "(%rcx)\n"
#define LM(R,A,X,D) "vaddps " #A "(%" #R "),%ymm" #X ",%ymm" #D "\n"
#define SM(R,A,X,D) "vsubps " #A "(%" #R "),%ymm" #X ",%ymm" #D "\n"
#define PA(B,A,D) "vaddps %ymm" #B ",%ymm" #A ",%ymm" #D "\n"
#define PS(B,A,D) "vsubps %ymm" #B ",%ymm" #A ",%ymm" #D "\n"
#define FA(B,A,D) "vfmadd231ps %ymm" #B ",%ymm" #A ",%ymm" #D "\n"
#define FS(B,A,D) "vfmsub231ps %ymm" #B ",%ymm" #A ",%ymm" #D "\n"
#define VM(B,A,D) "vmulps %ymm" #B ",%ymm" #A ",%ymm" #D "\n"
#define DX(U,I,F,R,S) LD(r10,U,I) F(I,0,R) F(I,1,S)
#define DIRECT(A,B,C,D,E,F) X(A,0) X(A+4,1) DX(B,4,F,8,12) DX(C,5,F,9,13) DX(D,6,F,10,14) DX(E,7,F,11,15)
#define PM(B,F,R,S) LD(r10,B,4) LD(r10,B+32,5) PA(0,5,6) PA(2,4,7) PA(1,5,5) PA(3,4,4) F(6,7,R) F(5,4,S)
#define PAIR(A,B,C,D,E,F) X(A,0) X(A+4,1) X(A+32,2) X(A+36,3) PM(B,F,8,12) PM(C,F,9,13) PM(D,F,10,14) PM(E,F,11,15)
#define PACK(A,B,F,D) LD(rdi,A,B) SM(rsi,A,B,B) ST(rdx,A,B) F(B,B,D)

__asm__(".text\n.p2align 7\nds_pack:\n"
".pushsection .rodata\n.p2align 5\n.LDualWeights:\n.rept 8\n.float 19.5\n.endr\n.rept 8\n.float 14.5\n.endr\n.rept 8\n.float 11.5\n.endr\n.rept 8\n.float 8.5\n.endr\n.rept 8\n.float 5.5\n.endr\n.popsection\n.p2align 5\n.LDualPack:\n"
PACK(0,0,VM,2)
PACK(32,1,VM,3)
VM(0,1,8)
PACK(64,0,VM,4)
PACK(96,1,FA,4)
PACK(128,0,FA,2)
PACK(160,1,FA,3)
FA(0,1,8)
PACK(192,0,FA,4)
PACK(224,1,FA,4)
PACK(256,0,FA,2)
PACK(288,1,FA,3)
VM(0,1,9)
PACK(320,0,VM,5)
PACK(352,1,FA,5)
PACK(384,0,FA,2)
PACK(416,1,FA,3)
FA(0,1,9)
PACK(448,0,FA,5)
PACK(480,1,FA,5)
PACK(512,0,FA,2)
PACK(544,1,FA,3)
VM(0,1,10)
PACK(576,0,VM,6)
PACK(608,1,FA,6)
PACK(640,0,FA,2)
PACK(672,1,FA,3)
FA(0,1,10)
PACK(704,0,FA,6)
PACK(736,1,FA,6)
PACK(768,0,FA,2)
PACK(800,1,FA,3)
VM(0,1,11)
PACK(832,0,VM,7)
PACK(864,1,FA,7)
PACK(896,0,FA,2)
PACK(928,1,FA,3)
FA(0,1,11)
PACK(960,0,FA,7)
PACK(992,1,FA,7)
PA(2,3,2) PA(8,9,8) PA(10,11,10)
"vmulps .LDualWeights(%rip),%ymm2,%ymm0\n"
PA(8,10,8)
"vmulps .LDualWeights+32(%rip),%ymm4,%ymm1\nvfmadd231ps .LDualWeights+64(%rip),%ymm5,%ymm0\nvfmadd231ps .LDualWeights+96(%rip),%ymm6,%ymm1\n"
ST(rdx,1024,8)
"vfmadd231ps .LDualWeights+128(%rip),%ymm7,%ymm0\n"
PA(0,1,2) LM(rcx,0,2,3) LM(r8,0,2,4) ST(rcx,0,3) ST(r8,0,4)
"add $1024,%rdi\nadd $1024,%rsi\nadd $1056,%rdx\nadd $32,%rcx\nadd $32,%r8\ndec %r9d\njnz .LDualPack\n"
"ret\n");
__asm__(".text\n.p2align 7\nds_main:\npush %r12\npush %r13\npush %r14\npush %r15\nmov 40(%rsp),%r12\nmov 48(%rsp),%r13\nmov 56(%rsp),%r14\nmov 64(%rsp),%r15\n"
"lea 2112(%rdi),%r10\nmov $8,%r11d\n.p2align 5\n.LDualMloop:\n"
X(1024,0) X(1028,1)
LD(r10,1024,4) PA(4,0,8) PA(4,1,12)
LD(r10,2080,4) PA(4,0,9) PA(4,1,13)
LD(r10,3136,4) PA(4,0,10) PA(4,1,14)
LD(r10,4192,4) PA(4,0,11) PA(4,1,15)
PAIR(0,0,1056,2112,3168,FS) "prefetcht0 0(%r14)\n"
DIRECT(64,64,1120,2176,3232,FA) "prefetcht0 0(%r13)\n"
DIRECT(96,96,1152,2208,3264,FA) "prefetcht0 0(%r15)\n"
PAIR(128,128,1184,2240,3296,FA) "prefetcht0 64(%r14)\n"
DIRECT(192,192,1248,2304,3360,FA) "prefetcht0 0(%r12)\n"
DIRECT(224,224,1280,2336,3392,FA) "prefetcht0 64(%r15)\n"
PAIR(256,256,1312,2368,3424,FA) "prefetcht0 128(%r14)\n"
DIRECT(320,320,1376,2432,3488,FA) "prefetcht0 64(%r13)\n"
DIRECT(352,352,1408,2464,3520,FA) "prefetcht0 128(%r15)\n"
PAIR(384,384,1440,2496,3552,FA) "prefetcht0 192(%r14)\n"
DIRECT(448,448,1504,2560,3616,FA) "prefetcht0 64(%r12)\n"
DIRECT(480,480,1536,2592,3648,FA) "prefetcht0 192(%r15)\n"
PAIR(512,512,1568,2624,3680,FA) "prefetcht0 256(%r14)\n"
DIRECT(576,576,1632,2688,3744,FA) "prefetcht0 128(%r13)\n"
DIRECT(608,608,1664,2720,3776,FA) "prefetcht0 256(%r15)\n"
PAIR(640,640,1696,2752,3808,FA) "prefetcht0 320(%r14)\n"
DIRECT(704,704,1760,2816,3872,FA) "prefetcht0 128(%r12)\n"
DIRECT(736,736,1792,2848,3904,FA) "prefetcht0 320(%r15)\n"
PAIR(768,768,1824,2880,3936,FA) "prefetcht0 384(%r14)\n"
DIRECT(832,832,1888,2944,4000,FA) "prefetcht0 192(%r13)\n"
DIRECT(864,864,1920,2976,4032,FA) "prefetcht0 384(%r15)\n"
PAIR(896,896,1952,3008,4064,FA) "prefetcht0 448(%r14)\n"
DIRECT(960,960,2016,3072,4128,FA) "prefetcht0 192(%r12)\n"
DIRECT(992,992,2048,3104,4160,FA) "prefetcht0 448(%r15)\n"
"test %r9d,%r9d\njz .LDualMshare\n"
LM(rsi,0,8,0) LM(rdx,0,8,8)
LM(rsi,32,9,1) LM(rdx,32,9,9)
LM(rsi,64,10,2) LM(rdx,64,10,10)
LM(rsi,96,11,3) LM(rdx,96,11,11)
LM(rsi,128,12,4) LM(rdx,128,12,12)
LM(rsi,160,13,5) LM(rdx,160,13,13)
LM(rsi,192,14,6) LM(rdx,192,14,14)
LM(rsi,224,15,7) LM(rdx,224,15,15)
"cmp $1,%r9d\nje .LDualMwrite\n"
LM(rsi,2112,0,0) LM(rdx,8448,8,8)
LM(rsi,2144,1,1) LM(rdx,8480,9,9)
LM(rsi,2176,2,2) LM(rdx,8512,10,10)
LM(rsi,2208,3,3) LM(rdx,8544,11,11)
LM(rsi,2240,4,4) LM(rdx,8576,12,12)
LM(rsi,2272,5,5) LM(rdx,8608,13,13)
LM(rsi,2304,6,6) LM(rdx,8640,14,14)
LM(rsi,2336,7,7) LM(rdx,8672,15,15)
"cmp $2,%r9d\nje .LDualMwrite\n"
LM(rsi,4224,0,0) LM(rdx,10560,8,8)
LM(rsi,4256,1,1) LM(rdx,10592,9,9)
LM(rsi,4288,2,2) LM(rdx,10624,10,10)
LM(rsi,4320,3,3) LM(rdx,10656,11,11)
LM(rsi,4352,4,4) LM(rdx,10688,12,12)
LM(rsi,4384,5,5) LM(rdx,10720,13,13)
LM(rsi,4416,6,6) LM(rdx,10752,14,14)
LM(rsi,4448,7,7) LM(rdx,10784,15,15)
"cmp $3,%r9d\nje .LDualMwrite\n"
LM(rsi,6336,0,0) LM(rdx,12672,8,8)
LM(rsi,6368,1,1) LM(rdx,12704,9,9)
LM(rsi,6400,2,2) LM(rdx,12736,10,10)
LM(rsi,6432,3,3) LM(rdx,12768,11,11)
LM(rsi,6464,4,4) LM(rdx,12800,12,12)
LM(rsi,6496,5,5) LM(rdx,12832,13,13)
LM(rsi,6528,6,6) LM(rdx,12864,14,14)
LM(rsi,6560,7,7) LM(rdx,12896,15,15)
".LDualMwrite:\n"
ST(rcx,0,0) ST(r8,0,8)
ST(rcx,32,1) ST(r8,32,9)
ST(rcx,64,2) ST(r8,64,10)
ST(rcx,96,3) ST(r8,96,11)
ST(rcx,128,4) ST(r8,128,12)
ST(rcx,160,5) ST(r8,160,13)
ST(rcx,192,6) ST(r8,192,14)
ST(rcx,224,7) ST(r8,224,15)
"jmp .LDualMadvance\n.LDualMshare:\n"
ST(rcx,0,8)ST(rcx,32,9)ST(rcx,64,10)ST(rcx,96,11)ST(rcx,128,12)ST(rcx,160,13)ST(rcx,192,14)ST(rcx,224,15)
".LDualMadvance:\nadd $256,%r12\nadd $256,%r13\nadd $512,%r14\nadd $512,%r15\nadd $256,%rcx\nadd $256,%r8\nadd $256,%rsi\nadd $256,%rdx\nadd $8,%rdi\ndec %r11d\njz .LDualMstop\ncmp $4,%r11d\njne .LDualMloop\nadd $1024,%rdi\njmp .LDualMloop\n.LDualMstop:\npop %r15\npop %r14\npop %r13\npop %r12\n"
"ret\n");
__asm__(".text\n.p2align 7\nds_direct:\n"
"mov %rsi,%r10\nmov (%rdx),%rsi\nmov 16(%rdx),%rcx\nmov 24(%rdx),%r8\nmov 32(%rdx),%rax\nmov 40(%rdx),%r9d\nmov 8(%rdx),%rdx\nmov $8,%r11d\n.p2align 5\n.LDualDloop:\n"
DIRECT(0,0,1024,2048,3072,VM)
DIRECT(32,32,1056,2080,3104,FA)
DIRECT(64,64,1088,2112,3136,FA)
DIRECT(96,96,1120,2144,3168,FA)
DIRECT(128,128,1152,2176,3200,FA)
DIRECT(160,160,1184,2208,3232,FA)
DIRECT(192,192,1216,2240,3264,FA)
DIRECT(224,224,1248,2272,3296,FA)
ST(rax,0,8)ST(rax,32,9)ST(rax,64,10)ST(rax,96,11)ST(rax,128,12)ST(rax,160,13)ST(rax,192,14)ST(rax,224,15)
DIRECT(256,256,1280,2304,3328,VM)
DIRECT(288,288,1312,2336,3360,FA)
DIRECT(320,320,1344,2368,3392,FA)
DIRECT(352,352,1376,2400,3424,FA)
DIRECT(384,384,1408,2432,3456,FA)
DIRECT(416,416,1440,2464,3488,FA)
DIRECT(448,448,1472,2496,3520,FA)
DIRECT(480,480,1504,2528,3552,FA)
LM(rax,0,8,8)LM(rax,32,9,9)LM(rax,64,10,10)LM(rax,96,11,11)LM(rax,128,12,12)LM(rax,160,13,13)LM(rax,192,14,14)LM(rax,224,15,15)
ST(rax,0,8)ST(rax,32,9)ST(rax,64,10)ST(rax,96,11)ST(rax,128,12)ST(rax,160,13)ST(rax,192,14)ST(rax,224,15)
DIRECT(512,512,1536,2560,3584,VM)
DIRECT(544,544,1568,2592,3616,FA)
DIRECT(576,576,1600,2624,3648,FA)
DIRECT(608,608,1632,2656,3680,FA)
DIRECT(640,640,1664,2688,3712,FA)
DIRECT(672,672,1696,2720,3744,FA)
DIRECT(704,704,1728,2752,3776,FA)
DIRECT(736,736,1760,2784,3808,FA)
ST(rax,256,8)ST(rax,288,9)ST(rax,320,10)ST(rax,352,11)ST(rax,384,12)ST(rax,416,13)ST(rax,448,14)ST(rax,480,15)
DIRECT(768,768,1792,2816,3840,VM)
DIRECT(800,800,1824,2848,3872,FA)
DIRECT(832,832,1856,2880,3904,FA)
DIRECT(864,864,1888,2912,3936,FA)
DIRECT(896,896,1920,2944,3968,FA)
DIRECT(928,928,1952,2976,4000,FA)
DIRECT(960,960,1984,3008,4032,FA)
DIRECT(992,992,2016,3040,4064,FA)
LM(rax,256,8,8)LM(rax,288,9,9)LM(rax,320,10,10)LM(rax,352,11,11)LM(rax,384,12,12)LM(rax,416,13,13)LM(rax,448,14,14)LM(rax,480,15,15)
LM(rax,0,8,8)LM(rax,32,9,9)LM(rax,64,10,10)LM(rax,96,11,11)LM(rax,128,12,12)LM(rax,160,13,13)LM(rax,192,14,14)LM(rax,224,15,15)
"cmp $5,%r9d\njae .LDualDfinish\n"
"test %r9d,%r9d\njz .LDualDshare\n"
LM(rsi,0,8,0) LM(rdx,0,8,8)
LM(rsi,32,9,1) LM(rdx,32,9,9)
LM(rsi,64,10,2) LM(rdx,64,10,10)
LM(rsi,96,11,3) LM(rdx,96,11,11)
LM(rsi,128,12,4) LM(rdx,128,12,12)
LM(rsi,160,13,5) LM(rdx,160,13,13)
LM(rsi,192,14,6) LM(rdx,192,14,14)
LM(rsi,224,15,7) LM(rdx,224,15,15)
"cmp $1,%r9d\nje .LDualDwrite\n"
LM(rsi,2112,0,0) LM(rdx,8448,8,8)
LM(rsi,2144,1,1) LM(rdx,8480,9,9)
LM(rsi,2176,2,2) LM(rdx,8512,10,10)
LM(rsi,2208,3,3) LM(rdx,8544,11,11)
LM(rsi,2240,4,4) LM(rdx,8576,12,12)
LM(rsi,2272,5,5) LM(rdx,8608,13,13)
LM(rsi,2304,6,6) LM(rdx,8640,14,14)
LM(rsi,2336,7,7) LM(rdx,8672,15,15)
"cmp $2,%r9d\nje .LDualDwrite\n"
LM(rsi,4224,0,0) LM(rdx,10560,8,8)
LM(rsi,4256,1,1) LM(rdx,10592,9,9)
LM(rsi,4288,2,2) LM(rdx,10624,10,10)
LM(rsi,4320,3,3) LM(rdx,10656,11,11)
LM(rsi,4352,4,4) LM(rdx,10688,12,12)
LM(rsi,4384,5,5) LM(rdx,10720,13,13)
LM(rsi,4416,6,6) LM(rdx,10752,14,14)
LM(rsi,4448,7,7) LM(rdx,10784,15,15)
"cmp $3,%r9d\nje .LDualDwrite\n"
LM(rsi,6336,0,0) LM(rdx,12672,8,8)
LM(rsi,6368,1,1) LM(rdx,12704,9,9)
LM(rsi,6400,2,2) LM(rdx,12736,10,10)
LM(rsi,6432,3,3) LM(rdx,12768,11,11)
LM(rsi,6464,4,4) LM(rdx,12800,12,12)
LM(rsi,6496,5,5) LM(rdx,12832,13,13)
LM(rsi,6528,6,6) LM(rdx,12864,14,14)
LM(rsi,6560,7,7) LM(rdx,12896,15,15)
".LDualDwrite:\n"
ST(rcx,0,0) ST(r8,0,8)
ST(rcx,32,1) ST(r8,32,9)
ST(rcx,64,2) ST(r8,64,10)
ST(rcx,96,3) ST(r8,96,11)
ST(rcx,128,4) ST(r8,128,12)
ST(rcx,160,5) ST(r8,160,13)
ST(rcx,192,6) ST(r8,192,14)
ST(rcx,224,7) ST(r8,224,15)
"jmp .LDualDadvance\n.LDualDshare:\n"
ST(rcx,0,8)ST(rcx,32,9)ST(rcx,64,10)ST(rcx,96,11)ST(rcx,128,12)ST(rcx,160,13)ST(rcx,192,14)ST(rcx,224,15)
"jmp .LDualDadvance\n.LDualDfinish:\ncmp $5,%r9d\njne .LDualDlow\n"
LM(rsi,0,8,8)LM(rsi,32,9,9)LM(rsi,64,10,10)LM(rsi,96,11,11)LM(rsi,128,12,12)LM(rsi,160,13,13)LM(rsi,192,14,14)LM(rsi,224,15,15)
"jmp .LDualDlast\n.LDualDlow:\n"
LD(rsi,0,0) PS(8,0,8)
LD(rsi,32,1) PS(9,1,9)
LD(rsi,64,2) PS(10,2,10)
LD(rsi,96,3) PS(11,3,11)
LD(rsi,128,4) PS(12,4,12)
LD(rsi,160,5) PS(13,5,13)
LD(rsi,192,6) PS(14,6,14)
LD(rsi,224,7) PS(15,7,15)
".LDualDlast:\n"
LM(rdx,0,8,8) OUT(0,8)
LM(rdx,32,9,9) OUT(32,9)
LM(rdx,64,10,10) OUT(64,10)
LM(rdx,96,11,11) OUT(96,11)
LM(rdx,128,12,12) OUT(2048,12)
LM(rdx,160,13,13) OUT(2080,13)
LM(rdx,192,14,14) OUT(2112,14)
LM(rdx,224,15,15) OUT(2144,15)
"add $3840,%rcx\n"
".LDualDadvance:\nadd $256,%rcx\nadd $256,%r8\nadd $256,%rsi\nadd $256,%rdx\nadd $8,%rdi\ndec %r11d\njz .LDualDstop\ncmp $4,%r11d\njne .LDualDloop\nadd $992,%rdi\njmp .LDualDloop\n.LDualDstop:\n"
"ret\n");
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
 if(m==512&&n==512&&k==512&&(_mm_getcsr()&0x7f80u)==0x1f80u){
  #if defined(__linux__) && defined(MADV_HUGEPAGE)
  static int hp_done;
  if(__builtin_expect(!hp_done,0)){hp_done=1;madvise(&pool,sizeof(pool),MADV_HUGEPAGE);}
  #endif
  if(rawx(a)&&rawy(b)){
   terms();cross();
   int repairs=0;
   for(int i=0;i<16;i++){sweep(i);if(!finish(a,b,c,i,&repairs))goto widened;}
   return;
  }
 }
widened:
#endif
 g4_fallback(a,b,c,m,n,k);
}
