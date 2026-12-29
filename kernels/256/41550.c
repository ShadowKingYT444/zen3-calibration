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
/* kl: fixed place of the code inside its page */
__asm__(".section .text.hot,\"ax\",@progbits\n.p2align 12\n.skip 640,0xcc\n.text\n.p2align 12\n.skip 3840,0xcc\n");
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
 if(M==256&&N==256&&K==256){
  _Alignas(64) double panel[256][8];
  for(int j=0;j<256;j+=8){
   for(int k=0;k<256;k++)for(int t=0;t<8;t++)panel[k][t]=g4_read(B+k*256+j+t);
   for(int i=0;i<256;i+=4){
    double q[4][8]={{0}};
    for(int k=0;k<256;k++)for(int r=0;r<4;r++){
     double a=g4_read(A+(i+r)*256+k);
     for(int t=0;t<8;t++)q[r][t]+=a*panel[k][t];
    }
    for(int r=0;r<4;r++)for(int t=0;t<8;t++)C[(i+r)*256+j+t]=(float)q[r][t];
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
typedef struct {Y d[16*16+16];} Left;
typedef struct {Y d[16*32+32];} Right;
typedef struct {Y d[16*16+2];} Acc;
typedef struct {
 Left a[16],u[16];
 Right b[16];
 Y xs[16][16],xt[16][16],br[16][32],bw[16][32];
 Acc hr,hc,m[4][2][2];
 Y low[8];
} AP;
static union {AP work; char hp[2097152];} pool __attribute__((aligned(2097152)));
_Static_assert(sizeof(AP)<=2097152&&sizeof(Right)==17408,"workspace");
#define W pool.work
#define AFN static __attribute__((noinline,noclone,aligned(32)))
#define AIN static inline __attribute__((always_inline))
#define HIDDEN __attribute__((visibility("hidden")))
HIDDEN void ag_main(const Y*,const Y*,const Y*,const Y*,Y*,Y*);
HIDDEN void ag_first(const Y*,const Y*,const Y*,const Y*,Y*,Y*);
HIDDEN void ag_h(const Y*,const Y*,Y*,Y*);
HIDDEN void ag_p(const Y*,const Y*,const Y*,const Y*,const Y*,const Y*,float*,Y*);
HIDDEN void ag_q(const Y*,const Y*,const Y*,const Y*,const Y*,const Y*,float*,Y*);
AIN I observe(I h,Y a){
 I v=_mm256_castps_si256(a);
 return _mm256_max_epu32(h,_mm256_add_epi32(v,v));
}
AIN int too_large(I x){
 I q=_mm256_cmpgt_epi32(_mm256_srli_epi32(x,1),_mm256_set1_epi32(0x3f800000));
 return _mm256_movemask_ps(_mm256_castsi256_ps(q))!=0;
}
#define PLUS _mm256_add_ps
#define FOUR(u,v,w,z) PLUS(PLUS(u,w),PLUS(v,z))
#define REDUCE(X) PLUS(FOUR(PLUS(X(0),X(8)),PLUS(X(2),X(10)),PLUS(X(4),X(12)),PLUS(X(6),X(14))),FOUR(PLUS(X(1),X(9)),PLUS(X(3),X(11)),PLUS(X(5),X(13)),PLUS(X(7),X(15))))
AFN void sumrow(const Left *x,Y *p){
 #define SR(j) x->d[t+16*(j)]
 #pragma GCC unroll 2
 for(int t=0;t<16;t++)p[t]=REDUCE(SR);
 #undef SR
}
AFN void sumcol(int k,Y *p){
 #define SC(j) W.u[j].d[16*k+t]
 #pragma GCC unroll 2
 for(int t=0;t<16;t++)p[t]=REDUCE(SC);
 #undef SC
}
AFN void sumbr(const Right *x,Y *p){
 #define SR(j) x->d[t+32*(j)]
 #pragma GCC unroll 2
 for(int t=0;t<32;t++)p[t]=REDUCE(SR);
 #undef SR
}
AFN void sumbc(int k,Y *p){
 #define SC(j) W.b[j].d[32*k+t]
 #pragma GCC unroll 2
 for(int t=0;t<32;t++)p[t]=REDUCE(SC);
 #undef SC
}
#undef REDUCE
#undef FOUR
#undef PLUS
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
AFN int packx(const float *a){
 I h=_mm256_setzero_si256(),p=h,r=h,s=h;
 for(int i=0;i<32;i++){
  Left *x=i<16?W.a+i:W.u+(i-16);
  #pragma GCC unroll 1
  for(int t=0;t<256;t+=8){
   const float *base=a+i*2048+t;
   #define ROW(z) _mm256_loadu_ps(base+256*(z))
   Y a0=ROW(0),a1=ROW(1),a2=ROW(2),a3=ROW(3);
   Y a4=ROW(4),a5=ROW(5),a6=ROW(6),a7=ROW(7);
   #undef ROW
   h=observe(observe(h,a0),a4);p=observe(observe(p,a1),a5);
   r=observe(observe(r,a2),a6);s=observe(observe(s,a3),a7);
   transpose(x->d+t,a0,a1,a2,a3,a4,a5,a6,a7);
  }
  if(i<16)sumrow(x,W.xs[i]);
 }
 if(too_large(_mm256_max_epu32(_mm256_max_epu32(h,p),_mm256_max_epu32(r,s))))return 0;
 for(int i=0;i<16;i++)sumcol(i,W.xt[i]);
 return 1;
}
AFN int packy(const float *b){
 I h=_mm256_setzero_si256(),p=h;
 for(int j=0;j<16;j++){
  for(int k=0;k<16;k++){
   Y *d=W.b[j].d+32*k;
   const float *s=b+4096*j+16*k;
   #pragma GCC unroll 4
   for(int t=0;t<16;t++){
    Y a=_mm256_loadu_ps(s+256*t),c=_mm256_loadu_ps(s+256*t+8);
    h=observe(h,a);p=observe(p,c);
    d[2*t]=a;d[2*t+1]=c;
   }
  }
  sumbr(W.b+j,W.br[j]);
 }
 if(too_large(_mm256_max_epu32(h,p)))return 0;
 for(int k=0;k<16;k++)sumbc(k,W.bw[k]);
 return 1;
}
AFN void aggregate(float *c){
 memset(&W.hr,0,sizeof(W.hr));memset(&W.hc,0,sizeof(W.hc));
 for(int j=0;j<16;j++)ag_h(W.u[j].d,W.b[j].d,W.hc.d,W.hr.d+16*j);
 #pragma GCC unroll 1
 for(int base=0;base<16;base+=4){
  for(int g=0;g<2;g++)for(int f=0;f<2;f++)for(int h=0;h<4;h++){
   int i=base+h,k=f*8,s=g*8;
   #define DO(fn,j) fn(W.a[i].d+16*(j),W.u[j].d+16*k,W.b[j].d+32*k,W.b[k].d+32*i,W.m[h][0][g].d+16*k,W.m[h][1][f].d+16*(j))
   DO(ag_first,s);
   #pragma GCC unroll 1
   for(int j=s+1;j<s+8;j++)DO(ag_main,j);
   #undef DO
  }
  #pragma GCC unroll 1
  for(int h=0;h<4;h++)for(int j=0;j<16;j++){
   int i=base+h;
   ag_p(W.xs[i],W.xt[j],W.b[j].d+32*i,W.hc.d+16*j,
        W.m[h][0][0].d+16*j,W.m[h][0][1].d+16*j,c+2048*i+16*j,W.low);
   ag_q(W.a[i].d+16*j,W.bw[i],W.br[j],W.hr.d+16*j,
        W.m[h][1][0].d+16*j,W.m[h][1][1].d+16*j,c+32768+2048*j+16*i,W.low);
  }
 }
}
#undef W
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#define LD(R,O,X) "vmovaps " #O "(%" #R "),%ymm" #X "\n"
#define PLUSMEM(R,O,X,D) "vaddps " #O "(%" #R "),%ymm" #X ",%ymm" #D "\n"
#define MINUSMEM(R,O,X,D) "vsubps " #O "(%" #R "),%ymm" #X ",%ymm" #D "\n"
#define STORE(R,O,X) "vmovaps %ymm" #X "," #O "(%" #R ")\n"
#define DIRECT(D,X,T) "vmulps %ymm" #T ",%ymm" #X ",%ymm" #D "\n"
#define FUSED(D,X,T) "vfmadd231ps %ymm" #T ",%ymm" #X ",%ymm" #D "\n"
#define ROT(K,X) "vshufps $" #K ",%ymm0,%ymm0,%ymm" #X "\n"
#define PAIRM(A,B) LD(rdx,B,1) PLUSMEM(rcx,B,1,1) LD(rdi,A,0) PLUSMEM(rsi,A,0,0)
#define PAIRH(A,B) LD(rsi,B,1) LD(rdi,A,0)
#define PAIRP(A,B) LD(rdx,B,1) LD(rdi,A,0) PLUSMEM(rsi,A,0,0)
#define PAIRQ(A,B) LD(rdx,B,1) PLUSMEM(rsi,B,1,1) LD(rdi,A,0)
#define CROSS(K,X,T,D) "vperm2i128 $" #K ",%ymm" #T ",%ymm" #X ",%ymm" #D "\n"
#define STEP(L,X,T,F) L(X,T) CROSS(0x01,1,1,2) F(8,0,1) ROT(0x39,3) F(10,3,1) F(9,0,2) F(11,3,2) ROT(0x4e,3) F(12,3,1) F(13,3,2) ROT(0x93,3) F(14,3,1) F(15,3,2)
#define DREG(X,Y) "vaddps %ymm" #X ",%ymm" #Y ",%ymm" #Y "\n"
#define COPY(X,Y) "vmovaps %ymm" #X ",%ymm" #Y "\n"
#define BOTH(A,B,D,X,T) PLUSMEM(A,D,X,T) PLUSMEM(B,D,X,X) STORE(A,D,T) STORE(B,D,X)
#define FIN(D,X,T) PLUSMEM(r11,T,X,X) LD(r8,D,0) PLUSMEM(r9,D,0,0) "vsubps %ymm" #X ",%ymm0,%ymm" #X "\n" MINUSMEM(rcx,D,X,X)
#define SWP(K,X,T,D) "vblendps $" #K ",%ymm" #T ",%ymm" #X ",%ymm" #D "\n"
#define OUT(X,D) "vmovups %ymm" #X "," #D "(%r10)\n"

__asm__(".text\n.p2align 7\nag_main:\n"
"mov $2,%r11d\n.p2align 5\n2:\nmov $7,%eax\n"
STEP(PAIRM,0,0,DIRECT)
STEP(PAIRM,32,64,FUSED)
STEP(PAIRM,64,128,FUSED)
STEP(PAIRM,96,192,FUSED)
STEP(PAIRM,128,256,FUSED)
STEP(PAIRM,160,320,FUSED)
STEP(PAIRM,192,384,FUSED)
STEP(PAIRM,224,448,FUSED)
STEP(PAIRM,256,512,FUSED)
STEP(PAIRM,288,576,FUSED)
STEP(PAIRM,320,640,FUSED)
STEP(PAIRM,352,704,FUSED)
STEP(PAIRM,384,768,FUSED)
STEP(PAIRM,416,832,FUSED)
STEP(PAIRM,448,896,FUSED)
STEP(PAIRM,480,960,FUSED)
PLUSMEM(r8,0,8,0) COPY(8,4) STORE(r8,0,0)
PLUSMEM(r8,32,9,1) COPY(9,5) STORE(r8,32,1)
PLUSMEM(r8,64,10,2) COPY(10,6) STORE(r8,64,2)
PLUSMEM(r8,96,11,3) COPY(11,7) STORE(r8,96,3)
PLUSMEM(r8,128,12,0) STORE(r8,128,0) STORE(r9,128,12)
PLUSMEM(r8,160,13,1) STORE(r8,160,1) STORE(r9,160,13)
PLUSMEM(r8,192,14,2) STORE(r8,192,2) STORE(r9,192,14)
PLUSMEM(r8,224,15,3) STORE(r8,224,3) STORE(r9,224,15)
"add $512,%rsi\nadd $1024,%rdx\nadd $17408,%rcx\nadd $512,%r8\n"
".p2align 5\n1:\n"
STEP(PAIRM,0,0,DIRECT)
STEP(PAIRM,32,64,FUSED)
STEP(PAIRM,64,128,FUSED)
STEP(PAIRM,96,192,FUSED)
STEP(PAIRM,128,256,FUSED)
STEP(PAIRM,160,320,FUSED)
STEP(PAIRM,192,384,FUSED)
STEP(PAIRM,224,448,FUSED)
STEP(PAIRM,256,512,FUSED)
STEP(PAIRM,288,576,FUSED)
STEP(PAIRM,320,640,FUSED)
STEP(PAIRM,352,704,FUSED)
STEP(PAIRM,384,768,FUSED)
STEP(PAIRM,416,832,FUSED)
STEP(PAIRM,448,896,FUSED)
STEP(PAIRM,480,960,FUSED)
PLUSMEM(r8,0,8,0) DREG(8,4) STORE(r8,0,0)
PLUSMEM(r8,32,9,1) DREG(9,5) STORE(r8,32,1)
PLUSMEM(r8,64,10,2) DREG(10,6) STORE(r8,64,2)
PLUSMEM(r8,96,11,3) DREG(11,7) STORE(r8,96,3)
PLUSMEM(r8,128,12,0) PLUSMEM(r9,128,12,12) STORE(r8,128,0) STORE(r9,128,12)
PLUSMEM(r8,160,13,1) PLUSMEM(r9,160,13,13) STORE(r8,160,1) STORE(r9,160,13)
PLUSMEM(r8,192,14,2) PLUSMEM(r9,192,14,14) STORE(r8,192,2) STORE(r9,192,14)
PLUSMEM(r8,224,15,3) PLUSMEM(r9,224,15,15) STORE(r8,224,3) STORE(r9,224,15)
"add $512,%rsi\nadd $1024,%rdx\nadd $17408,%rcx\nadd $512,%r8\n"
"dec %eax\njnz 1b\n"
STORE(r9,0,4)STORE(r9,32,5)STORE(r9,64,6)STORE(r9,96,7)
"sub $4096,%rsi\nsub $8160,%rdx\nsub $139232,%rcx\nsub $3840,%r8\nadd $256,%r9\ndec %r11d\njnz 2b\n"
"ret\n");
__asm__(".text\n.p2align 7\nag_first:\n"
"mov $2,%r11d\n.p2align 5\n2:\nmov $7,%eax\n"
STEP(PAIRM,0,0,DIRECT)
STEP(PAIRM,32,64,FUSED)
STEP(PAIRM,64,128,FUSED)
STEP(PAIRM,96,192,FUSED)
STEP(PAIRM,128,256,FUSED)
STEP(PAIRM,160,320,FUSED)
STEP(PAIRM,192,384,FUSED)
STEP(PAIRM,224,448,FUSED)
STEP(PAIRM,256,512,FUSED)
STEP(PAIRM,288,576,FUSED)
STEP(PAIRM,320,640,FUSED)
STEP(PAIRM,352,704,FUSED)
STEP(PAIRM,384,768,FUSED)
STEP(PAIRM,416,832,FUSED)
STEP(PAIRM,448,896,FUSED)
STEP(PAIRM,480,960,FUSED)
COPY(8,4) STORE(r8,0,8)
COPY(9,5) STORE(r8,32,9)
COPY(10,6) STORE(r8,64,10)
COPY(11,7) STORE(r8,96,11)
STORE(r8,128,12) STORE(r9,128,12)
STORE(r8,160,13) STORE(r9,160,13)
STORE(r8,192,14) STORE(r9,192,14)
STORE(r8,224,15) STORE(r9,224,15)
"add $512,%rsi\nadd $1024,%rdx\nadd $17408,%rcx\nadd $512,%r8\n"
".p2align 5\n1:\n"
STEP(PAIRM,0,0,DIRECT)
STEP(PAIRM,32,64,FUSED)
STEP(PAIRM,64,128,FUSED)
STEP(PAIRM,96,192,FUSED)
STEP(PAIRM,128,256,FUSED)
STEP(PAIRM,160,320,FUSED)
STEP(PAIRM,192,384,FUSED)
STEP(PAIRM,224,448,FUSED)
STEP(PAIRM,256,512,FUSED)
STEP(PAIRM,288,576,FUSED)
STEP(PAIRM,320,640,FUSED)
STEP(PAIRM,352,704,FUSED)
STEP(PAIRM,384,768,FUSED)
STEP(PAIRM,416,832,FUSED)
STEP(PAIRM,448,896,FUSED)
STEP(PAIRM,480,960,FUSED)
DREG(8,4) STORE(r8,0,8)
DREG(9,5) STORE(r8,32,9)
DREG(10,6) STORE(r8,64,10)
DREG(11,7) STORE(r8,96,11)
PLUSMEM(r9,128,12,0) STORE(r8,128,12) STORE(r9,128,0)
PLUSMEM(r9,160,13,1) STORE(r8,160,13) STORE(r9,160,1)
PLUSMEM(r9,192,14,2) STORE(r8,192,14) STORE(r9,192,2)
PLUSMEM(r9,224,15,3) STORE(r8,224,15) STORE(r9,224,3)
"add $512,%rsi\nadd $1024,%rdx\nadd $17408,%rcx\nadd $512,%r8\n"
"dec %eax\njnz 1b\n"
STORE(r9,0,4)STORE(r9,32,5)STORE(r9,64,6)STORE(r9,96,7)
"sub $4096,%rsi\nsub $8160,%rdx\nsub $139232,%rcx\nsub $3840,%r8\nadd $256,%r9\ndec %r11d\njnz 2b\n"
"ret\n");
__asm__(".text\n.p2align 7\nag_h:\n"
"mov $16,%eax\n.p2align 5\n1:\n"
STEP(PAIRH,0,0,DIRECT)
STEP(PAIRH,32,64,FUSED)
STEP(PAIRH,64,128,FUSED)
STEP(PAIRH,96,192,FUSED)
STEP(PAIRH,128,256,FUSED)
STEP(PAIRH,160,320,FUSED)
STEP(PAIRH,192,384,FUSED)
STEP(PAIRH,224,448,FUSED)
STEP(PAIRH,256,512,FUSED)
STEP(PAIRH,288,576,FUSED)
STEP(PAIRH,320,640,FUSED)
STEP(PAIRH,352,704,FUSED)
STEP(PAIRH,384,768,FUSED)
STEP(PAIRH,416,832,FUSED)
STEP(PAIRH,448,896,FUSED)
STEP(PAIRH,480,960,FUSED)
BOTH(rdx,rcx,0,8,0)BOTH(rdx,rcx,32,9,1)BOTH(rdx,rcx,64,10,2)BOTH(rdx,rcx,96,11,3)BOTH(rdx,rcx,128,12,4)BOTH(rdx,rcx,160,13,5)BOTH(rdx,rcx,192,14,6)BOTH(rdx,rcx,224,15,7)
STEP(PAIRH,0,32,DIRECT)
STEP(PAIRH,32,96,FUSED)
STEP(PAIRH,64,160,FUSED)
STEP(PAIRH,96,224,FUSED)
STEP(PAIRH,128,288,FUSED)
STEP(PAIRH,160,352,FUSED)
STEP(PAIRH,192,416,FUSED)
STEP(PAIRH,224,480,FUSED)
STEP(PAIRH,256,544,FUSED)
STEP(PAIRH,288,608,FUSED)
STEP(PAIRH,320,672,FUSED)
STEP(PAIRH,352,736,FUSED)
STEP(PAIRH,384,800,FUSED)
STEP(PAIRH,416,864,FUSED)
STEP(PAIRH,448,928,FUSED)
STEP(PAIRH,480,992,FUSED)
BOTH(rdx,rcx,256,8,0)BOTH(rdx,rcx,288,9,1)BOTH(rdx,rcx,320,10,2)BOTH(rdx,rcx,352,11,3)BOTH(rdx,rcx,384,12,4)BOTH(rdx,rcx,416,13,5)BOTH(rdx,rcx,448,14,6)BOTH(rdx,rcx,480,15,7)
"add $512,%rdi\nadd $1024,%rsi\nadd $512,%rdx\ndec %eax\njnz 1b\n"
"ret\n");
__asm__(".text\n.p2align 7\nag_p:\n"
"mov 8(%rsp),%r10\nmov 16(%rsp),%r11\n"
STEP(PAIRP,0,0,DIRECT)
STEP(PAIRP,32,64,FUSED)
STEP(PAIRP,64,128,FUSED)
STEP(PAIRP,96,192,FUSED)
STEP(PAIRP,128,256,FUSED)
STEP(PAIRP,160,320,FUSED)
STEP(PAIRP,192,384,FUSED)
STEP(PAIRP,224,448,FUSED)
STORE(r11,0,8)STORE(r11,32,9)STORE(r11,64,10)STORE(r11,96,11)STORE(r11,128,12)STORE(r11,160,13)STORE(r11,192,14)STORE(r11,224,15)
STEP(PAIRP,256,512,DIRECT)
STEP(PAIRP,288,576,FUSED)
STEP(PAIRP,320,640,FUSED)
STEP(PAIRP,352,704,FUSED)
STEP(PAIRP,384,768,FUSED)
STEP(PAIRP,416,832,FUSED)
STEP(PAIRP,448,896,FUSED)
STEP(PAIRP,480,960,FUSED)
FIN(0,8,0)FIN(32,9,32)FIN(64,10,64)FIN(96,11,96)FIN(128,12,128)FIN(160,13,160)FIN(192,14,192)FIN(224,15,224)
CROSS(0x20,8,9,0) CROSS(0x31,9,8,4)
CROSS(0x20,10,11,1) CROSS(0x31,11,10,5)
CROSS(0x20,12,13,2) CROSS(0x31,13,12,6)
CROSS(0x20,14,15,3) CROSS(0x31,15,14,7)
SWP(0xcc,0,2,8)SWP(0xcc,1,3,9)SWP(0xcc,2,0,10)SWP(0xcc,3,1,11)SWP(0xcc,4,6,12)SWP(0xcc,5,7,13)SWP(0xcc,6,4,14)SWP(0xcc,7,5,15)
SWP(0xaa,8,11,0)SWP(0xaa,9,8,1)SWP(0xaa,10,9,2)SWP(0xaa,11,10,3)SWP(0xaa,12,15,4)SWP(0xaa,13,12,5)SWP(0xaa,14,13,6)SWP(0xaa,15,14,7)
OUT(0,0)OUT(1,1024)OUT(2,2048)OUT(3,3072)OUT(4,4096)OUT(5,5120)OUT(6,6144)OUT(7,7168)
STEP(PAIRP,0,32,DIRECT)
STEP(PAIRP,32,96,FUSED)
STEP(PAIRP,64,160,FUSED)
STEP(PAIRP,96,224,FUSED)
STEP(PAIRP,128,288,FUSED)
STEP(PAIRP,160,352,FUSED)
STEP(PAIRP,192,416,FUSED)
STEP(PAIRP,224,480,FUSED)
STORE(r11,0,8)STORE(r11,32,9)STORE(r11,64,10)STORE(r11,96,11)STORE(r11,128,12)STORE(r11,160,13)STORE(r11,192,14)STORE(r11,224,15)
STEP(PAIRP,256,544,DIRECT)
STEP(PAIRP,288,608,FUSED)
STEP(PAIRP,320,672,FUSED)
STEP(PAIRP,352,736,FUSED)
STEP(PAIRP,384,800,FUSED)
STEP(PAIRP,416,864,FUSED)
STEP(PAIRP,448,928,FUSED)
STEP(PAIRP,480,992,FUSED)
FIN(256,8,0)FIN(288,9,32)FIN(320,10,64)FIN(352,11,96)FIN(384,12,128)FIN(416,13,160)FIN(448,14,192)FIN(480,15,224)
CROSS(0x20,8,9,0) CROSS(0x31,9,8,4)
CROSS(0x20,10,11,1) CROSS(0x31,11,10,5)
CROSS(0x20,12,13,2) CROSS(0x31,13,12,6)
CROSS(0x20,14,15,3) CROSS(0x31,15,14,7)
SWP(0xcc,0,2,8)SWP(0xcc,1,3,9)SWP(0xcc,2,0,10)SWP(0xcc,3,1,11)SWP(0xcc,4,6,12)SWP(0xcc,5,7,13)SWP(0xcc,6,4,14)SWP(0xcc,7,5,15)
SWP(0xaa,8,11,0)SWP(0xaa,9,8,1)SWP(0xaa,10,9,2)SWP(0xaa,11,10,3)SWP(0xaa,12,15,4)SWP(0xaa,13,12,5)SWP(0xaa,14,13,6)SWP(0xaa,15,14,7)
OUT(0,32)OUT(1,1056)OUT(2,2080)OUT(3,3104)OUT(4,4128)OUT(5,5152)OUT(6,6176)OUT(7,7200)
"ret\n");
__asm__(".text\n.p2align 7\nag_q:\n"
"mov 8(%rsp),%r10\nmov 16(%rsp),%r11\n"
STEP(PAIRQ,0,0,DIRECT)
STEP(PAIRQ,32,64,FUSED)
STEP(PAIRQ,64,128,FUSED)
STEP(PAIRQ,96,192,FUSED)
STEP(PAIRQ,128,256,FUSED)
STEP(PAIRQ,160,320,FUSED)
STEP(PAIRQ,192,384,FUSED)
STEP(PAIRQ,224,448,FUSED)
STORE(r11,0,8)STORE(r11,32,9)STORE(r11,64,10)STORE(r11,96,11)STORE(r11,128,12)STORE(r11,160,13)STORE(r11,192,14)STORE(r11,224,15)
STEP(PAIRQ,256,512,DIRECT)
STEP(PAIRQ,288,576,FUSED)
STEP(PAIRQ,320,640,FUSED)
STEP(PAIRQ,352,704,FUSED)
STEP(PAIRQ,384,768,FUSED)
STEP(PAIRQ,416,832,FUSED)
STEP(PAIRQ,448,896,FUSED)
STEP(PAIRQ,480,960,FUSED)
FIN(0,8,0)FIN(32,9,32)FIN(64,10,64)FIN(96,11,96)FIN(128,12,128)FIN(160,13,160)FIN(192,14,192)FIN(224,15,224)
CROSS(0x20,8,9,0) CROSS(0x31,9,8,4)
CROSS(0x20,10,11,1) CROSS(0x31,11,10,5)
CROSS(0x20,12,13,2) CROSS(0x31,13,12,6)
CROSS(0x20,14,15,3) CROSS(0x31,15,14,7)
SWP(0xcc,0,2,8)SWP(0xcc,1,3,9)SWP(0xcc,2,0,10)SWP(0xcc,3,1,11)SWP(0xcc,4,6,12)SWP(0xcc,5,7,13)SWP(0xcc,6,4,14)SWP(0xcc,7,5,15)
SWP(0xaa,8,11,0)SWP(0xaa,9,8,1)SWP(0xaa,10,9,2)SWP(0xaa,11,10,3)SWP(0xaa,12,15,4)SWP(0xaa,13,12,5)SWP(0xaa,14,13,6)SWP(0xaa,15,14,7)
OUT(0,0)OUT(1,1024)OUT(2,2048)OUT(3,3072)OUT(4,4096)OUT(5,5120)OUT(6,6144)OUT(7,7168)
STEP(PAIRQ,0,32,DIRECT)
STEP(PAIRQ,32,96,FUSED)
STEP(PAIRQ,64,160,FUSED)
STEP(PAIRQ,96,224,FUSED)
STEP(PAIRQ,128,288,FUSED)
STEP(PAIRQ,160,352,FUSED)
STEP(PAIRQ,192,416,FUSED)
STEP(PAIRQ,224,480,FUSED)
STORE(r11,0,8)STORE(r11,32,9)STORE(r11,64,10)STORE(r11,96,11)STORE(r11,128,12)STORE(r11,160,13)STORE(r11,192,14)STORE(r11,224,15)
STEP(PAIRQ,256,544,DIRECT)
STEP(PAIRQ,288,608,FUSED)
STEP(PAIRQ,320,672,FUSED)
STEP(PAIRQ,352,736,FUSED)
STEP(PAIRQ,384,800,FUSED)
STEP(PAIRQ,416,864,FUSED)
STEP(PAIRQ,448,928,FUSED)
STEP(PAIRQ,480,992,FUSED)
FIN(256,8,0)FIN(288,9,32)FIN(320,10,64)FIN(352,11,96)FIN(384,12,128)FIN(416,13,160)FIN(448,14,192)FIN(480,15,224)
CROSS(0x20,8,9,0) CROSS(0x31,9,8,4)
CROSS(0x20,10,11,1) CROSS(0x31,11,10,5)
CROSS(0x20,12,13,2) CROSS(0x31,13,12,6)
CROSS(0x20,14,15,3) CROSS(0x31,15,14,7)
SWP(0xcc,0,2,8)SWP(0xcc,1,3,9)SWP(0xcc,2,0,10)SWP(0xcc,3,1,11)SWP(0xcc,4,6,12)SWP(0xcc,5,7,13)SWP(0xcc,6,4,14)SWP(0xcc,7,5,15)
SWP(0xaa,8,11,0)SWP(0xaa,9,8,1)SWP(0xaa,10,9,2)SWP(0xaa,11,10,3)SWP(0xaa,12,15,4)SWP(0xaa,13,12,5)SWP(0xaa,14,13,6)SWP(0xaa,15,14,7)
OUT(0,32)OUT(1,1056)OUT(2,2080)OUT(3,3104)OUT(4,4128)OUT(5,5152)OUT(6,6176)OUT(7,7200)
"ret\n");
#endif
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
 if(m==256&&n==256&&k==256&&(_mm_getcsr()&0x7f80u)==0x1f80u){
  #if defined(__linux__) && defined(MADV_HUGEPAGE)
  static int hp_done;
  if(__builtin_expect(!hp_done,0)){hp_done=1;madvise(&pool,sizeof(pool),MADV_HUGEPAGE);}
  #endif
  if(packx(a)&&packy(b)){aggregate(c);return;}
 }
#endif
 g4_fallback(a,b,c,m,n,k);
}
