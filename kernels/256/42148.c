/* Terry-Ding MIT, #41918. P2 alone has raw bounded factors and a
 * single consumer. Use one corrected chain on its 126 regular rows. */
/* Terry-Ding MIT. Based on our #40852. The final store fringe feeds
 * two distinct 128-by-32 raw panels to the following operand packers.
 * Issue both lines per row and cover the A22 copy during the P3 sweep.
 * Retain the split reductions, recovery, and all upstream credits. */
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
#define H 128
#define CP(k) ((k) * 4272)
#define RT 68352
#define PAN_STRIDE 4240
#define BUF __attribute__((aligned(64)))
typedef __m256 V;
static V t3_energy,t2_energy;
static V s3_energy;
static __m256i ap_limit,bp_limit;
static V s2_energy;
static union {
struct {
float Y[4][PAN_STRIDE] BUF;
float Bp[H * 32 + 176] BUF;
float xi[H + 8] BUF;
float ne_buf[32] BUF;
float ny[4][32] BUF;
float A_str2[H * H + 64] BUF;
float tmp[3 * RT / 4 + 64] BUF;
float a12pack[H * H + 64] BUF;
float x12[H + 8] BUF;
float kl_acc[32] BUF;
} s;
char _hp[2097152];
} SCR256 __attribute__((aligned(2097152)));
_Static_assert(sizeof(SCR256.s) <= sizeof(SCR256._hp), "SCR256 fits in 2MB");
#define Y      (SCR256.s.Y)
#define Bp     (SCR256.s.Bp)
#define A_str2 (SCR256.s.A_str2)
#define xi     (SCR256.s.xi)
#define ne_buf (SCR256.s.ne_buf)
#define ny     (SCR256.s.ny)
/* ---- Compact op-cache-friendly A preparation into A_str2 ---- */
#define XI_REDUCE(OUT)  "vaddps %%ymm1, %%ymm0, %%ymm0\n\t"  "vextractf128 $1, %%ymm0, %%xmm1\n\t"  "vaddps %%xmm1, %%xmm0, %%xmm0\n\t"  "vpermilps $0x88, %%xmm0, %%xmm1\n\t"  "vpermilps $0xdd, %%xmm0, %%xmm0\n\t"  "vaddps %%xmm1, %%xmm0, %%xmm0\n\t"  "vmovlps %%xmm0, (%[" #OUT "])\n\t"
#define XI_REDUCE4(OUT)  "vaddps %%ymm2, %%ymm0, %%ymm0\n\t"  "vaddps %%ymm3, %%ymm1, %%ymm1\n\t"  XI_REDUCE(OUT)
#define PA_CP_PAIR(XI_OP, SOFF, DOFF, XREG, R0, R1, R2, R3, R4)  "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t"  "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t"  "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t"  "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t"  "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n\t"  "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t"  "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n\t"  XI_OP " %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"
static __attribute__((noinline, aligned(32))) void prep_a_copy(const float * restrict x) {
const float *px2 = x;
const float *px0 = px2 + 64;
float *d = A_str2;
float *pxi = xi;
unsigned long rcnt = H / 2, bcnt = 0;
__asm__ __volatile__(
".p2align 4\n\t"
"1:\n\t"
PA_CP_PAIR("vmulps", 0, 0, 0, 8, 9, 10, 11, 12)
PA_CP_PAIR("vmulps", 32, 128, 1, 4, 5,  6,  7, 13)
PA_CP_PAIR("vmulps", 64, 256, 2, 8, 9, 10, 11, 12)
PA_CP_PAIR("vmulps", 96, 384, 3, 4, 5,  6,  7, 13)
PA_CP_PAIR("vfmadd231ps", 128, 512, 0, 8, 9, 10, 11, 12)
PA_CP_PAIR("vfmadd231ps", 160, 640, 1, 4, 5,  6,  7, 13)
PA_CP_PAIR("vfmadd231ps", 192, 768, 2, 8, 9, 10, 11, 12)
PA_CP_PAIR("vfmadd231ps", 224, 896, 3, 4, 5,  6,  7, 13)
XI_REDUCE4(pxi)
"addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t"
"addq $1024, %[d]\n\t"
"addq $8, %[pxi]\n\t"
"decq %[rcnt]\n\t" "jnz 1b\n\t"
: [px0]"+&r"(px0), [px2]"+&r"(px2), [d]"+&r"(d),
[pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt), [bcnt]"+&r"(bcnt)
:
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory"
);
}
#define AP_GUARD "vpslld $1,%%ymm8,%%ymm12\n\t" "vpslld $1,%%ymm9,%%ymm13\n\t" "vpmaxud %%ymm13,%%ymm12,%%ymm12\n\t" "vpmaxud %%ymm12,%%ymm15,%%ymm15\n\t" "vpslld $1,%%ymm10,%%ymm12\n\t" "vpslld $1,%%ymm11,%%ymm13\n\t" "vpmaxud %%ymm13,%%ymm12,%%ymm12\n\t" "vpmaxud %%ymm12,%%ymm15,%%ymm15\n\t" 
#define S4_PAIR(SOFF, DOFF, XR12, XRS4, R0, R1, R2, R3, R4)  "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t"  "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t"  "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t"  "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t"  AP_GUARD "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n\t"  "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n\t"  "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t"  "vsubps " #DOFF "(%[s]), %%ymm" #R0 ", %%ymm" #R0 "\n\t"  "vsubps 32+" #DOFF "(%[s]), %%ymm" #R2 ", %%ymm" #R2 "\n\t"  "vmovaps %%ymm" #R0 ", " #DOFF "(%[s])\n\t"  "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[s])\n\t"  "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R0 "\n\t"  "vfmadd231ps %%ymm" #R0 ", %%ymm" #R4 ", %%ymm" #XR12 "\n\t"  "vsubps 64+" #DOFF "(%[s]), %%ymm" #R1 ", %%ymm" #R1 "\n\t"  "vsubps 96+" #DOFF "(%[s]), %%ymm" #R3 ", %%ymm" #R3 "\n\t"  "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[s])\n\t"  "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[s])\n\t"  "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n\t"  "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n\t"  "vfmadd231ps %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XRS4 "\n\t"
static __attribute__((noinline, aligned(32))) void pack_s4_a12(const float * restrict a12) {
const float *px2 = a12, *px0 = px2 + 64;
float *s = A_str2;
float *d = SCR256.s.a12pack;
float *pxi = xi, *px12 = SCR256.s.x12;
unsigned long rcnt = H / 2, bcnt = 0;
__asm__ __volatile__("vmovdqa %[ap],%%ymm15\n\t" 
".p2align 4\n\t"
"1:\n\t"
"vxorps %%xmm0, %%xmm0, %%xmm0\n\t"
"vxorps %%xmm1, %%xmm1, %%xmm1\n\t"
"vxorps %%xmm2, %%xmm2, %%xmm2\n\t"
"vxorps %%xmm3, %%xmm3, %%xmm3\n\t"
"vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
"vxorps %%xmm5, %%xmm5, %%xmm5\n\t"
"vxorps %%xmm6, %%xmm6, %%xmm6\n\t"
"vxorps %%xmm7, %%xmm7, %%xmm7\n\t"
S4_PAIR(0, 0, 0, 4, 8, 9, 10, 11, 12)
S4_PAIR(32, 128, 1, 5, 8, 9, 10, 11, 12)
S4_PAIR(64, 256, 2, 6, 8, 9, 10, 11, 12)
S4_PAIR(96, 384, 3, 7, 8, 9, 10, 11, 12)
S4_PAIR(128, 512, 0, 4, 8, 9, 10, 11, 12)
S4_PAIR(160, 640, 1, 5, 8, 9, 10, 11, 12)
S4_PAIR(192, 768, 2, 6, 8, 9, 10, 11, 12)
S4_PAIR(224, 896, 3, 7, 8, 9, 10, 11, 12)
"vaddps %%ymm1, %%ymm0, %%ymm0\n\t" "vaddps %%ymm3, %%ymm2, %%ymm1\n\t"
XI_REDUCE(px12)
"vaddps %%ymm5, %%ymm4, %%ymm0\n\t"
"vaddps %%ymm7, %%ymm6, %%ymm1\n\t"
"vaddps %%ymm1, %%ymm0, %%ymm0\n\t"
"vextractf128 $1, %%ymm0, %%xmm1\n\t"
"vaddps %%xmm1, %%xmm0, %%xmm0\n\t"
"vpermilps $0x88, %%xmm0, %%xmm1\n\t"
"vpermilps $0xdd, %%xmm0, %%xmm0\n\t"
"vaddps %%xmm1, %%xmm0, %%xmm0\n\t"
"vmovlps %%xmm0, (%[pxi])\n\t"
"addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t"
"addq $1024, %[s]\n\t" "addq $1024, %[d]\n\t"
"addq $8, %[pxi]\n\t" "addq $8, %[px12]\n\t"
"decq %[rcnt]\n\t" "jnz 1b\n\t" "vmovdqa %%ymm15,%[ap]\n\t"
: [ap]"+m"(ap_limit), [px0]"+&r"(px0), [px2]"+&r"(px2), [s]"+&r"(s), [d]"+&r"(d),
[pxi]"+&r"(pxi), [px12]"+&r"(px12), [rcnt]"+&r"(rcnt), [bcnt]"+&r"(bcnt)
:
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
);
}
/* two A operands in one pass. AP1: Aa = X, Ab = X - Y (X, Y rows of A).  AP2: Aa = X + Y, Ab = (X + Y) - old Aa */
#define XI_RED2(OUT, P, Q)  "vaddps %%ymm" #Q ", %%ymm" #P ", %%ymm" #P "\n\t" "vextractf128 $1, %%ymm" #P ", %%xmm" #Q "\n\t"  "vaddps %%xmm" #Q ", %%xmm" #P ", %%xmm" #P "\n\t" "vpermilps $0x88, %%xmm" #P ", %%xmm" #Q "\n\t" "vpermilps $0xdd, %%xmm" #P ", %%xmm" #P "\n\t"  "vaddps %%xmm" #Q ", %%xmm" #P ", %%xmm" #P "\n\t" "vmovlps %%xmm" #P ", (%[" #OUT "])\n\t"
#define AP_LD(SOFF)  "vmovups " #SOFF "(%[px0]), %%ymm8\n\t" "vmovups " #SOFF "(%[px2]), %%ymm9\n\t"  "vmovups 1024+" #SOFF "(%[px0]), %%ymm10\n\t" "vmovups 1024+" #SOFF "(%[px2]), %%ymm11\n\t"
#define AP_STA(DOFF, XA)  "vmovaps %%ymm8, " #DOFF "(%[d])\n\t" "vmovaps %%ymm10, 32+" #DOFF "(%[d])\n\t" "vmovaps %%ymm9, 64+" #DOFF "(%[d])\n\t" "vmovaps %%ymm11, 96+" #DOFF "(%[d])\n\t"  "vshufps $0x88, %%ymm11, %%ymm9, %%ymm12\n\t" "vshufps $0xdd, %%ymm11, %%ymm9, %%ymm13\n\t" "vfmadd231ps %%ymm13, %%ymm12, %%ymm" #XA "\n\t"
#define AP_STB(DOFF, XB)  "vmovaps %%ymm8, " #DOFF "(%[s])\n\t" "vmovaps %%ymm10, 32+" #DOFF "(%[s])\n\t" "vmovaps %%ymm9, 64+" #DOFF "(%[s])\n\t" "vmovaps %%ymm11, 96+" #DOFF "(%[s])\n\t"  "vshufps $0x88, %%ymm11, %%ymm9, %%ymm12\n\t" "vshufps $0xdd, %%ymm11, %%ymm9, %%ymm13\n\t" "vfmadd231ps %%ymm13, %%ymm12, %%ymm" #XB "\n\t"
#define AP1_STEP(SOFF, DOFF, XA, XB) AP_LD(SOFF) AP_GUARD AP_STA(DOFF, XA)  "vmovups " #SOFF "(%[py0]),%%ymm13\n\t" "vsubps %%ymm13,%%ymm8,%%ymm8\n\t" "vpslld $1,%%ymm13,%%ymm13\n\t" "vpmaxud %%ymm13,%%ymm15,%%ymm15\n\t"  "vmovups " #SOFF "(%[py2]),%%ymm13\n\t" "vsubps %%ymm13,%%ymm9,%%ymm9\n\t" "vpslld $1,%%ymm13,%%ymm13\n\t" "vpmaxud %%ymm13,%%ymm15,%%ymm15\n\t"   "vmovups 1024+" #SOFF "(%[py0]),%%ymm13\n\t" "vsubps %%ymm13,%%ymm10,%%ymm10\n\t" "vpslld $1,%%ymm13,%%ymm13\n\t" "vpmaxud %%ymm13,%%ymm15,%%ymm15\n\t"  "vmovups 1024+" #SOFF "(%[py2]),%%ymm13\n\t" "vsubps %%ymm13,%%ymm11,%%ymm11\n\t" "vpslld $1,%%ymm13,%%ymm13\n\t" "vpmaxud %%ymm13,%%ymm15,%%ymm15\n\t"  AP_STB(DOFF, XB) "vfmadd231ps %%ymm8, %%ymm8, %%ymm4\n\t" "vfmadd231ps %%ymm9, %%ymm9, %%ymm5\n\t" "vfmadd231ps %%ymm10, %%ymm10, %%ymm6\n\t" "vfmadd231ps %%ymm11, %%ymm11, %%ymm7\n\t"
#define AP2_STEP(SOFF, DOFF, XA, XB) AP_LD(SOFF) AP_GUARD  "vsubps " #DOFF "(%[s]), %%ymm8, %%ymm8\n\t" "vsubps 32+" #DOFF "(%[s]), %%ymm10, %%ymm10\n\t" "vsubps 64+" #DOFF "(%[s]), %%ymm9, %%ymm9\n\t" "vsubps 96+" #DOFF "(%[s]), %%ymm11, %%ymm11\n\t" AP_STB(DOFF, XB) "vfmadd231ps %%ymm8, %%ymm8, %%ymm4\n\t" "vfmadd231ps %%ymm9, %%ymm9, %%ymm5\n\t" "vfmadd231ps %%ymm10, %%ymm10, %%ymm6\n\t" "vfmadd231ps %%ymm11, %%ymm11, %%ymm7\n\t"   "vaddps " #DOFF "(%[d]), %%ymm8, %%ymm8\n\t" "vaddps 32+" #DOFF "(%[d]), %%ymm10, %%ymm10\n\t" "vaddps 64+" #DOFF "(%[d]), %%ymm9, %%ymm9\n\t" "vaddps 96+" #DOFF "(%[d]), %%ymm11, %%ymm11\n\t" AP_STA(DOFF, XA)
static __attribute__((noinline, aligned(32))) void prep_ap1(const float * restrict x, const float * restrict y) {  const float *px2 = x, *px0 = px2 + 64, *py2 = y, *py0 = py2 + 64;  float *d = SCR256.s.a12pack, *s = A_str2, *pxi = xi, *px12 = SCR256.s.x12; unsigned long rcnt = H / 2;  __asm__ __volatile__("vxorps %%xmm15,%%xmm15,%%xmm15\n\t" "vxorps %%xmm14,%%xmm14,%%xmm14\n\t" ".p2align 4\n\t" "1:\n\t" "vxorps %%xmm4,%%xmm4,%%xmm4\n\t" "vxorps %%xmm5,%%xmm5,%%xmm5\n\t" "vxorps %%xmm6,%%xmm6,%%xmm6\n\t" "vxorps %%xmm7,%%xmm7,%%xmm7\n\t"   "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"  AP1_STEP(0, 0, 0, 2) AP1_STEP(32, 128, 1, 3) AP1_STEP(64, 256, 0, 2) AP1_STEP(96, 384, 1, 3)  AP1_STEP(128, 512, 0, 2) AP1_STEP(160, 640, 1, 3) AP1_STEP(192, 768, 0, 2) AP1_STEP(224, 896, 1, 3)  "vaddps %%ymm5,%%ymm4,%%ymm4\n\t" "vaddps %%ymm7,%%ymm6,%%ymm6\n\t" "vshufps $0x44,%%ymm6,%%ymm4,%%ymm5\n\t" "vshufps $0xee,%%ymm6,%%ymm4,%%ymm7\n\t" "vaddps %%ymm7,%%ymm5,%%ymm4\n\t" "vpermilps $0xb1,%%ymm4,%%ymm5\n\t" "vaddps %%ymm5,%%ymm4,%%ymm4\n\t" "vperm2f128 $1,%%ymm4,%%ymm4,%%ymm5\n\t" "vaddps %%ymm5,%%ymm4,%%ymm4\n\t" "vmaxps %%ymm4,%%ymm14,%%ymm14\n\t" XI_RED2(px12, 0, 1) XI_RED2(pxi, 2, 3)  "addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t" "addq $2048, %[py0]\n\t" "addq $2048, %[py2]\n\t"  "addq $1024, %[s]\n\t" "addq $1024, %[d]\n\t" "addq $8, %[pxi]\n\t" "addq $8, %[px12]\n\t" "decq %[rcnt]\n\t" "jnz 1b\n\t" "vmovdqa %%ymm15,%[ap]\n\t" "vmovaps %%ymm14,%[energy]\n\t"  : [ap]"=m"(ap_limit), [energy]"=m"(s3_energy), [px0]"+&r"(px0), [px2]"+&r"(px2), [py0]"+&r"(py0), [py2]"+&r"(py2), [s]"+&r"(s), [d]"+&r"(d), [pxi]"+&r"(pxi), [px12]"+&r"(px12), [rcnt]"+&r"(rcnt)  : : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");  }
static __attribute__((noinline, aligned(32))) void prep_ap2(const float * restrict x, const float * restrict y) {  const float *px2 = x, *px0 = px2 + 64, *py2 = y, *py0 = py2 + 64;  float *d = SCR256.s.a12pack, *s = A_str2, *pxi = xi, *px12 = SCR256.s.x12; unsigned long rcnt = H / 2;  __asm__ __volatile__("vmovdqa %[ap],%%ymm15\n\t" "vxorps %%xmm14,%%xmm14,%%xmm14\n\t" ".p2align 4\n\t" "1:\n\t" "vxorps %%xmm4,%%xmm4,%%xmm4\n\t" "vxorps %%xmm5,%%xmm5,%%xmm5\n\t" "vxorps %%xmm6,%%xmm6,%%xmm6\n\t" "vxorps %%xmm7,%%xmm7,%%xmm7\n\t"   "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"  AP2_STEP(0, 0, 0, 2) AP2_STEP(32, 128, 1, 3) AP2_STEP(64, 256, 0, 2) AP2_STEP(96, 384, 1, 3)  AP2_STEP(128, 512, 0, 2) AP2_STEP(160, 640, 1, 3) AP2_STEP(192, 768, 0, 2) AP2_STEP(224, 896, 1, 3)  "vaddps %%ymm5,%%ymm4,%%ymm4\n\t" "vaddps %%ymm7,%%ymm6,%%ymm6\n\t" "vshufps $0x44,%%ymm6,%%ymm4,%%ymm5\n\t" "vshufps $0xee,%%ymm6,%%ymm4,%%ymm7\n\t" "vaddps %%ymm7,%%ymm5,%%ymm4\n\t" "vpermilps $0xb1,%%ymm4,%%ymm5\n\t" "vaddps %%ymm5,%%ymm4,%%ymm4\n\t" "vperm2f128 $1,%%ymm4,%%ymm4,%%ymm5\n\t" "vaddps %%ymm5,%%ymm4,%%ymm4\n\t" "vmaxps %%ymm4,%%ymm14,%%ymm14\n\t" XI_RED2(px12, 0, 1) XI_RED2(pxi, 2, 3)  "addq $2048, %[px0]\n\t" "addq $2048, %[px2]\n\t" "addq $2048, %[py0]\n\t" "addq $2048, %[py2]\n\t"  "addq $1024, %[s]\n\t" "addq $1024, %[d]\n\t" "addq $8, %[pxi]\n\t" "addq $8, %[px12]\n\t" "decq %[rcnt]\n\t" "jnz 1b\n\t" "vmovdqa %%ymm15,%[ap]\n\t" "vmovaps %%ymm14,%[energy]\n\t"  : [ap]"+m"(ap_limit), [energy]"=m"(s2_energy), [px0]"+&r"(px0), [px2]"+&r"(px2), [py0]"+&r"(py0), [py2]"+&r"(py2), [s]"+&r"(s), [d]"+&r"(d), [pxi]"+&r"(pxi), [px12]"+&r"(px12), [rcnt]"+&r"(rcnt)  : : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");  }
/* T4 = B21 - T2 while the packed B21 is still in L1 */
static __attribute__((noinline, aligned(32))) void prep_t4(const float * restrict b, float * restrict y, float * restrict bias) {
V e0=_mm256_setzero_ps(),e1=e0,e2=e0,e3=e0,h[4]={e0,e0,e0,e0};
#pragma GCC unroll 1
for(int k=0;k<H*32;k+=128){
#define T4R(C,O) V t=_mm256_load_ps(y+k+O),r=_mm256_load_ps(y+k+O+8); \
 h[C]=_mm256_fmadd_ps(t,t,h[C]); h[C]=_mm256_fmadd_ps(r,r,h[C]); \
 V u=_mm256_sub_ps(_mm256_load_ps(b+k+O),t),w=_mm256_sub_ps(_mm256_load_ps(b+k+O+8),r); \
 _mm256_store_ps(y+k+O,u); _mm256_store_ps(y+k+O+8,w);
#define T4D(C,O) {V t=_mm256_load_ps(y+k+O),u=_mm256_sub_ps(_mm256_load_ps(b+k+O),t); h[C]=_mm256_fmadd_ps(t,t,h[C]);_mm256_store_ps(y+k+O,u);}
#define T4P(C,O,E) {T4R(C,O) E=_mm256_fnmadd_ps(u,w,E);}
 T4D(0,0) T4D(1,8) T4D(2,16) T4D(3,24)
 T4P(0,32,e0) T4P(1,48,e1)
 T4D(0,64) T4D(1,72) T4D(2,80) T4D(3,88)
 T4P(2,96,e2) T4P(3,112,e3)
#undef T4D
#undef T4P
#undef T4R
}
for(int c=0;c<4;c++)t2_energy=_mm256_max_ps(t2_energy,h[c]);
_mm256_store_ps(bias, e0); _mm256_store_ps(bias + 8, e1); _mm256_store_ps(bias + 16, e2); _mm256_store_ps(bias + 24, e3);
}
/* ---- Fused row-pair 0 B packing + computation + direct register epilogue ---- */
#define FK_LD_RAW(O, X, D, R) "vmovups " #O "(%[" #X "]), %%ymm" #R "\n\t"
#define FK_LD_ODD(O, X, D, R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n\t"
#define FK_ST(D, R) "vmovaps %%ymm" #R ", " #D "(%[d])\n\t"
#define FK_COPY(O, X, D, R) FK_LD_RAW(O, X, D, R) FK_ST(D, R)
#define FK_COPY1(O, X, D, R) FK_LD_ODD(O, X, D, R) FK_ST(D, R)
#define FK_XMO(O, X, D, R) FK_LD_RAW(O, X, D, R) "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t" FK_ST(D, R)
#define FK_XMO1(O, X, D, R) FK_LD_ODD(O, X, D, R) "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n\t" FK_ST(D, R)
#define FK_EPI_STC(R, O)  "vmovups %%ymm" #R ", " #O "(%[c])\n\t"
#define FK_EPI_ADDC(R, O) "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t"
#define FK_EPI_STD(R, O)  "vmovups %%ymm" #R ", " #O "(%[cout])\n\t"
#define FK_EPI_NTD(R, O)  "vmovntps %%ymm" #R ", " #O "(%[cout])\n\t"
#define FK_SCR(E) E(0,0) E(1,32) E(2,64) E(3,96) E(4,128) E(5,160) E(6,192) E(7,224)
#define FK_DST(E) E(0,0) E(1,32) E(2,64) E(3,96) E(4,1024) E(5,1056) E(6,1088) E(7,1120)
/* Two lanes at a time: U2 from memory, then U3, U4 and C22 = U3 + P5. */
#define FK_P6_DUO(R, O, D, S, P, F, ST)  "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t"  "vmovaps " #O "+136704(%[c]), %%ymm15\n\t"  "vaddps " #P "(%[c]), %%ymm" #S ", %%ymm" #S "\n\t"  "vmovaps " #P "+136704(%[c]), %%ymm13\n\t"  "vaddps " #O "+68352(%[c]), %%ymm" #R ", %%ymm14\n\t"  "vaddps " #P "+68352(%[c]), %%ymm" #S ", %%ymm12\n\t"  "vaddps %%ymm" #R ", %%ymm15, %%ymm" #R "\n\t"  "vaddps %%ymm" #S ", %%ymm13, %%ymm" #S "\n\t"  "vaddps %%ymm14, %%ymm15, %%ymm15\n\t"  "vaddps %%ymm12, %%ymm13, %%ymm13\n\t"  "vmovaps %%ymm14, " #O "+68352(%[c])\n\t"  "vmovaps %%ymm12, " #P "+68352(%[c])\n\t"  ST " %%ymm15, " #D "(%[cout])\n\t"  ST " %%ymm13, " #F "(%[cout])\n\t"  "vmovaps %%ymm" #R ", " #O "+136704(%[c])\n\t"  "vmovaps %%ymm" #S ", " #P "+136704(%[c])\n\t"
#define FK_EPI_P6(ST) FK_P6_DUO(0, 0, 0, 1, 32, 32, ST) FK_P6_DUO(4, 128, 1024, 5, 160, 1056, ST) FK_P6_DUO(2, 64, 64, 3, 96, 96, ST) FK_P6_DUO(6, 192, 1088, 7, 224, 1120, ST)
#define FB_MAG "vpslld $1,%%ymm14,%%ymm14\n\t" "vpmaxud %%ymm14,%%ymm15,%%ymm15\n\t"
#define FB_NONE
#define FK_STEP(SHIFT, EV, OD, MON)  "cmpl $1,%k[gc]\n\tje 9f\n\t" "prefetcht0 3072(%[xs])\n\t" "prefetcht0 3136(%[xs])\n\t" "prefetcht0 4096(%[xs])\n\t" "prefetcht0 4160(%[xs])\n\t" "prefetcht0 3072(%[xp])\n\t" "prefetcht0 3136(%[xp])\n\t" "prefetcht0 4096(%[xp])\n\t" "prefetcht0 4160(%[xp])\n\t"  "9:\n\t" "vbroadcastss " #SHIFT "+64(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+96(%[ap]), %%ymm13\n\t"  EV(0, xs, 128, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"   MON EV(32, xs, 192, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm5\n\t"   MON EV(64, xs, 384, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"   MON EV(96, xs, 448, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm7\n\t"   MON "vbroadcastss " #SHIFT "+68(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+100(%[ap]), %%ymm13\n\t"  OD(0, xs, 160, 14) "vfnmadd231ps 128(%[d]), %%ymm14, %%ymm8\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"   MON OD(32, xs, 224, 14) "vfnmadd231ps 192(%[d]), %%ymm14, %%ymm9\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm5\n\t"   MON OD(64, xs, 416, 14) "vfnmadd231ps 384(%[d]), %%ymm14, %%ymm10\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"   MON OD(96, xs, 480, 14) "vfnmadd231ps 448(%[d]), %%ymm14, %%ymm11\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm7\n\t"   MON "vbroadcastss 0(%[ap]), %%ymm12\n\t" "vbroadcastss 32(%[ap]), %%ymm13\n\t"  EV(0, xp, 0, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"   MON EV(32, xp, 32, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm5\n\t"   MON EV(64, xp, 64, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"   MON EV(96, xp, 96, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm7\n\t"   MON "vbroadcastss 4(%[ap]), %%ymm12\n\t" "vbroadcastss 36(%[ap]), %%ymm13\n\t"  OD(0, xp, 256, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"   MON OD(32, xp, 288, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm5\n\t"   MON OD(64, xp, 320, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"   MON OD(96, xp, 352, 14) "vfmadd231ps %%ymm14, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm7\n\t"   MON "addq $512, %[d]\n\t"
#define FK_KEEP(R,O) "vmovaps %%ymm" #R "," #O "+8192(%[d])\n\t" "vxorps %%xmm" #R ",%%xmm" #R ",%%xmm" #R "\n\t"
#define FK_JOIN(R,O) "vaddps " #O "(%[d]),%%ymm" #R ",%%ymm" #R "\n\t"
#define DEF_FK_FIRST(NAME, MON, EV, OD, EPI)  static __attribute__((noinline, aligned(32))) void NAME(  const float *src, float *dst, float *bias, float *c_scr, float *c_out, const float *ap) {  const float *xs = src, *xp = src + 64 * 256;  float *d = dst;  unsigned long gc = 16;  __asm__ __volatile__("vmovdqa %[bp],%%ymm15\n\t"   "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t"  "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"  "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t"  "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" "vxorps %%xmm7, %%xmm7, %%xmm7\n\t"  "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t"  "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"  ".p2align 5\n\t" "1:\n\t"  FK_STEP(0, EV, OD, MON)  "addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t" "addq $8, %[ap]\n\t"  FK_STEP(0, EV, OD, MON)  "addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t"  "addq $8, %[ap]\n\t" "decl %k[gc]\n\t" "jz 3f\n\t"  "testb $1, %b[gc]\n\t" "jnz 1b\n\t"  "addq $96, %[ap]\n\t" "cmpl $8,%k[gc]\n\tjne 1b\n\t" FK_SCR(FK_KEEP) "jmp 1b\n\t"  "3:\n\t"  "vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t"  "vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t"  "vmovdqa %%ymm15,%[bp]\n\t" FK_SCR(FK_JOIN) EPI : [bp]"+m"(bp_limit), [xp]"+&r"(xp), [xs]"+&r"(xs), [ap]"+&r"(ap), [d]"+&r"(d), [gc]"+&r"(gc)  : [c]"r"(c_scr), [cout]"r"(c_out), [bias]"r"(bias), [step]"r"((ptrdiff_t)1024)  : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory");  }
DEF_FK_FIRST(first_copy_store, FB_MAG,  FK_COPY, FK_COPY1, FK_SCR(FK_EPI_STC))
DEF_FK_FIRST(first_copy_acc, FB_MAG,    FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_STD))
DEF_FK_FIRST(first_copy_acc_nt, FB_MAG, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_NTD))
DEF_FK_FIRST(first_xmo_p6, FB_NONE,      FK_XMO,  FK_XMO1,  FK_EPI_P6("vmovups"))
DEF_FK_FIRST(first_xmo_p6_nt, FB_NONE,   FK_XMO,  FK_XMO1,  FK_EPI_P6("vmovntps"))
/* T3 = B22 - B12 -> Bp (ne_buf), T1 = B12 - B11(Y) -> Y (ny) */
#define T31_OLD(E) "vfnmadd231ps %%ymm3, %%ymm2, %%ymm" #E "\n\t"
#define T31_END(E) "vfnmadd213ps 96(%[ne]),%%ymm2,%%ymm3\n\t" "vmovaps %%ymm3,96(%[ne])\n\t"
#define T31_STEP(C, E, F, W, CARRY)  "vmovups " #C "*32(%[xp]), %%ymm0\n\t"  "vmovups 1024+" #C "*32(%[xp]), %%ymm1\n\t"  "vpslld $1,%%ymm0,%%ymm2\n\t"  "vpslld $1,%%ymm1,%%ymm3\n\t"  "vpmaxud %%ymm2,%%ymm3,%%ymm2\n\t"  "vpmaxud %%ymm2,%%ymm11,%%ymm11\n\t" "vmovups " #C "*32(%[xb22]), %%ymm2\n\t"  "vmovups 1024+" #C "*32(%[xb22]), %%ymm3\n\t"  "vsubps %%ymm0, %%ymm2, %%ymm2\n\t"  "vsubps %%ymm1, %%ymm3, %%ymm3\n\t" "vfmadd231ps %%ymm2,%%ymm2,%%ymm" #W "\n\t" "vfmadd231ps %%ymm3,%%ymm3,%%ymm" #W "\n\t"  "vsubps " #C "*32(%[y]), %%ymm0, %%ymm0\n\t"  "vsubps 256+" #C "*32(%[y]), %%ymm1, %%ymm1\n\t"  "vmovaps %%ymm2, " #C "*32(%[d])\n\t"  "vmovaps %%ymm3, 256+" #C "*32(%[d])\n\t"  "vmovaps %%ymm0, " #C "*32(%[y])\n\t"  "vmovaps %%ymm1, 256+" #C "*32(%[y])\n\t"  "vmovups " #C "*32(%[xs]), %%ymm0\n\t"  "vmovups 1024+" #C "*32(%[xs]), %%ymm1\n\t"  "vpslld $1,%%ymm0,%%ymm2\n\t"  "vpslld $1,%%ymm1,%%ymm3\n\t"  "vpmaxud %%ymm2,%%ymm3,%%ymm2\n\t"  "vpmaxud %%ymm2,%%ymm11,%%ymm11\n\t" "vmovups " #C "*32(%[xs22]), %%ymm2\n\t"  "vmovups 1024+" #C "*32(%[xs22]), %%ymm3\n\t"  "vsubps %%ymm0, %%ymm2, %%ymm2\n\t"  "vsubps %%ymm1, %%ymm3, %%ymm3\n\t" "vfmadd231ps %%ymm2,%%ymm2,%%ymm" #W "\n\t" "vfmadd231ps %%ymm3,%%ymm3,%%ymm" #W "\n\t"  "vsubps 128+" #C "*64+" #C "/2*128(%[y]), %%ymm0, %%ymm0\n\t"  "vsubps 160+" #C "*64+" #C "/2*128(%[y]), %%ymm1, %%ymm1\n\t"  "vmovaps %%ymm2, 128+" #C "*64+" #C "/2*128(%[d])\n\t"  "vmovaps %%ymm3, 160+" #C "*64+" #C "/2*128(%[d])\n\t"  "vmovaps %%ymm0, 128+" #C "*64+" #C "/2*128(%[y])\n\t"  "vmovaps %%ymm1, 160+" #C "*64+" #C "/2*128(%[y])\n\t"  CARRY(E)  "vfnmadd231ps %%ymm1, %%ymm0, %%ymm" #F "\n\t"
static __attribute__((noinline, aligned(32))) void prep_b_t31(
const float * restrict x, float * restrict y, float * restrict bias) {
const float *xs = x, *xs22 = xs + H * 256;
const float *xp = x + 64 * 256, *xb22 = xp + H * 256;
float *d = Bp;
unsigned long gc = 16;
__asm__ __volatile__(
"vxorps %%xmm4,%%xmm4,%%xmm4\n\t" "vxorps %%xmm5,%%xmm5,%%xmm5\n\t" "vxorps %%xmm6,%%xmm6,%%xmm6\n\t" "vxorps %%xmm7,%%xmm7,%%xmm7\n\t" 
"vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t"
"vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t" "vmovaps %%ymm11,96(%[ne])\n\t" "vmovdqa %[bp],%%ymm11\n\t"
"vxorps %%xmm12, %%xmm12, %%xmm12\n\t" "vxorps %%xmm13, %%xmm13, %%xmm13\n\t"
"vxorps %%xmm14, %%xmm14, %%xmm14\n\t" "vxorps %%xmm15, %%xmm15, %%xmm15\n\t"
".p2align 4\n\t"
"1:\n\t"
T31_STEP(0,  8, 12, 4, T31_OLD)
T31_STEP(1,  9, 13, 5, T31_OLD)
T31_STEP(2, 10, 14, 6, T31_OLD)
T31_STEP(3, 11, 15, 7, T31_END)
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t"
"addq $2048, %[xp]\n\t" "addq $2048, %[xb22]\n\t"
"addq $2048, %[xs]\n\t" "addq $2048, %[xs22]\n\t"
T31_STEP(0,  8, 12, 4, T31_OLD)
T31_STEP(1,  9, 13, 5, T31_OLD)
T31_STEP(2, 10, 14, 6, T31_OLD)
T31_STEP(3, 11, 15, 7, T31_END)
"addq $512, %[d]\n\t" "addq $512, %[y]\n\t"
"addq $2048, %[xp]\n\t" "addq $2048, %[xb22]\n\t"
"addq $2048, %[xs]\n\t" "addq $2048, %[xs22]\n\t"
"decl %k[gc]\n\t" "jnz 1b\n\t"
"vmovaps %%ymm8, 0(%[ne])\n\t" "vmovaps %%ymm9, 32(%[ne])\n\t"
"vmovaps %%ymm10, 64(%[ne])\n\t" "vmovdqa %%ymm11,%[bp]\n\t"
"vmovaps %%ymm12, 0(%[yb])\n\t" "vmovaps %%ymm13, 32(%[yb])\n\t"
"vmovaps %%ymm14, 64(%[yb])\n\t" "vmovaps %%ymm15, 96(%[yb])\n\t"
"vmaxps %%ymm5,%%ymm4,%%ymm4\n\t" "vmaxps %%ymm7,%%ymm6,%%ymm6\n\t" "vmaxps %%ymm4,%%ymm6,%%ymm4\n\t"  "vmaxps %[meter],%%ymm4,%%ymm4\n\t" "vmovaps %%ymm4,%[meter]\n\t"
: [bp]"+m"(bp_limit), [meter]"+m"(t3_energy), [xp]"+&r"(xp), [xb22]"+&r"(xb22), [xs]"+&r"(xs), [xs22]"+&r"(xs22),
[d]"+&r"(d), [y]"+&r"(y), [gc]"+&r"(gc)
: [ne]"r"(ne_buf), [yb]"r"(bias)
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11",
"ymm12","ymm13","ymm14","ymm15","cc","memory"
);
}
/* 2x32 tiles of tcb_dna #27957 (MIT): the last group of a tile is merged with the change to the next tile.
 * Here the accumulating loops write to the caller's C. */
static volatile __m256i tile_peaks[8] __asm__("tile_peaks")
    __attribute__((aligned(64),used));
#define W(d,o) MV " %ymm" #d "," #o "(%r10)\n"
#define V(d,o) MV " %ymm" #d "," #o "(%r11)\n"
#define L(d,o) "vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N(d,o) "vmovaps " #o "(%rsi),%ymm" #d "\n"
#define G(d,o) "vmovaps " #o "(%r10),%ymm" #d "\n"
#define K(d,o) "vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define X(d,o) "vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define A(d,a,b) "vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define U(d,a,b) "vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define F(d,a,b) "vfmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define P(d,o) "vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Q(d,o) "vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define S(d,o) "vmovaps %ymm" #d "," #o "(%rdx)\n"
#define T(d,o) "vmovaps %ymm" #d "," #o "(%r10)\n"
#define A3(d,a,b) "{vex3} vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Kd(d,o) "{disp32} vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define L3(d,o) "{vex3} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Lb(d,o) "{vex3} {disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Ld(d,o) "{disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Nb(d,o) "{vex3} {disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Nd(d,o) "{disp32} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define P3(d,o) "{vex3} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pb(d,o) "{vex3} {disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Pd(d,o) "{disp32} vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define S3(d,o) "{vex3} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sb(d,o) "{vex3} {disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Sd(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%rdx)\n"
#define Td(d,o) "{disp32} vmovaps %ymm" #d "," #o "(%r10)\n"
#define U3(d,a,b) "{vex3} vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Xd(d,o) "{disp32} vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define N3(d,o) "{vex3} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Qd(d,o) "{disp32} vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define HH(d,a) "vmovaps %ymm" #a ",%ymm" #d "\n"
#define HR X(4,0)X(5,4)"vxorps %xmm6,%xmm6,%xmm6\n"U(8,6,4)U(12,6,5)HH(9,8)HH(13,12)HH(10,8)HH(14,12)HH(11,8)HH(15,12)
#define HC N(8,0)N(9,32)N(10,64)N(11,96)HH(12,8)HH(13,9)HH(14,10)HH(15,11)
#define HK(R,O) "vmovaps %ymm" #R "," #O "+7872(%rdi)\n"
#define HM(R,O) "vaddps " #O "+1728(%rdi),%ymm" #R ",%ymm" #R "\n"
#define HB "cmp $4,%eax\njne 2b\n" HK(8,0)HK(9,32)HK(10,64)HK(11,96)HK(12,128)HK(13,160)HK(14,192)HK(15,224) HC
#define Gs(V,W,Y) \
L(4,V-192)L3(5,V-160)A(6,3,5)A3(7,2,4)F(8,7,6)A3(5,0,5)Ld(6,V-128)L(7,V-96)A(4,1,4)F(12,4,5)A(4,2,6)A3(5,3,7)F(9,4,5)L(4,V-256)K(5,W+32)A3(6,1,6) \
A(7,0,7)F(13,6,7)Kd(6,W+0)F(10,6,4)F(14,5,4)L(4,V-224)F(11,6,4)F(15,5,4)L3(4,V-320)F(12,5,4)F(8,6,4)L(4,V-288)F(13,5,4)F(9,6,4)L(4,V+64)L3(5,V+96) \
A(6,0,5)A(5,3,5)A(7,1,4)A3(4,2,4)F(14,7,6)L(6,V+128)A3(1,1,6)L(7,V+160)A3(0,0,7)A(3,3,7)Ld(7,V-32)A3(2,2,6)Kd(6,W+4)F(10,4,5)F(15,1,0)F(11,2,3) \
Ld(3,V+32)Ld(1,V-64)K(0,Y+96)Kd(4,W+36)Lb(5,V+0)F(8,6,1)F(12,4,1)F(9,6,7)F(13,4,7)F(10,6,5)K(1,Y+100)K(2,Y+68)F(14,4,5)F(11,6,3)F(15,4,3)Kd(3,Y+64)
#define Ga(V,W,Y)  L3(4,V-192)L3(5,V-160)A(6,1,4)A(7,0,5)A(5,2,5)A(4,3,4)F(12,6,5)F(8,4,7)L(4,V-128)Lb(5,V-96)A3(6,0,5)A3(7,3,4)F(9,7,6)K(6,W+0)K(7,W+32)A3(5,2,5)  A(4,1,4)F(13,4,5)L(4,V-256)F(14,7,4)F(10,6,4)L3(4,V-224)F(15,7,4)F(11,6,4)L3(4,V-288)L(5,V-320)F(8,6,5)F(12,7,5)F(13,7,4)F(9,6,4)Lb(4,V+96)A3(5,2,4)  A3(4,0,4)L(6,V+64)A(7,3,6)A(6,1,6)F(10,7,4)F(14,6,5)L3(4,V+160)L(5,V+128)A3(3,3,5)A(0,0,4)K(6,W+36)Lb(7,V-64)A3(2,2,4)A(1,1,5)F(11,3,0)F(15,1,2)  Lb(1,V-32)K(3,W+4)K(0,Y+64)L(4,V+32)F(9,3,1)F(8,3,7)F(12,6,7)F(13,6,1)K(1,Y+100)K(2,Y+96)Ld(5,V+0)F(10,3,5)F(14,6,5)F(11,3,4)F(15,6,4)K(3,Y+68)
#define Gz(V,W,Y) \
L3(4,V-192)L3(5,V-160)A3(6,3,4)A(4,0,4)A(7,1,5)A(5,2,5)F(12,4,7)Lb(4,V-128)Lb(7,V-96)F(8,6,5)A(5,3,4)A(6,2,7)F(9,5,6)A3(4,0,4)K(6,W+0)K(5,W+32) \
A3(7,1,7)F(13,4,7)L(4,V-256)F(14,5,4)F(10,6,4)L(4,V-224)F(11,6,4)F(15,5,4)L3(7,V-320)L(4,V-288)F(12,5,7)F(8,6,7)F(13,5,4)F(9,6,4)L(5,V+64)L(4,V+96) \
A3(6,1,4)A(4,2,4)A(7,0,5)A(5,3,5)F(14,7,6)F(10,5,4)L(7,V+128)L(5,V+160)A(4,0,7)A3(2,2,5)A(1,1,5)L3(5,V-64)K(0,Y+100)A3(3,3,7)F(15,4,1)F(11,3,2) \
L(2,V-32)L3(3,V+0)K(1,Y+96)K(4,W+36)Kd(6,W+4)F(12,4,5)F(8,6,5)F(9,6,2)F(13,4,2)F(14,4,3)F(10,6,3)L(2,V+32)F(15,4,2)F(11,6,2)K(3,Y+68)K(2,Y+64)
__asm__(".text\n"
".p2align 7\np128_store:\n""add $320,%rdi\n""mov 8(%rsp),%r10\n""mov 16(%rsp),%r11\n"
".byte 0xe9\n.long 1f-.-4\n.fill 60,1,0xcc\n""1:\n"
 HR "movl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" HB "jmp 2b\n.fill 5,1,0x90\n""3:\n"
L(4,1344)L(5,1376)A(7,1,4)A(6,0,5)A3(4,2,4)A3(5,3,5)F(12,7,6)F(8,4,5)L(4,1408)A3(5,1,4)A3(7,2,4)L3(6,1440)A3(4,0,6)F(13,5,4)K(4,24)A3(5,3,6)F(9,7,5)
L(6,1312)L(5,1280)Kd(7,56)F(15,7,6)F(11,4,6)F(14,7,5)F(10,4,5)L(6,1216)"prefetcht1 (%r10)\n""prefetcht1 64(%r10)\n""prefetcht1 (%r11)\n""prefetcht1 64(%r11)\n"F(8,4,6)L(5,1248)F(12,7,6)F(13,7,5)L(6,1600)F(9,4,5)
L(4,1632)"prefetchw 320(%rdx)\n"A3(7,0,4)A(5,3,4)A3(4,2,6)A(6,1,6)F(10,4,5)L3(4,1696)F(14,6,7)A3(6,3,4)"prefetcht1 1024(%r10)\n""prefetcht1 1088(%r10)\n""prefetcht1 1024(%r11)\n""prefetcht1 1088(%r11)\n"L3(3,1664)A3(0,0,4)
Kd(7,60)"prefetchw 384(%rdx)\n"A3(4,2,3)Kd(2,28)F(11,4,6)L(5,1568)F(11,2,5)HM(11,96)F(15,7,5)L3(6,1536)L3(4,1472)F(14,7,6)HM(14,192)A3(5,1,3)L3(1,1504)F(8,2,4)HM(8,0)
S(14,192)F(9,2,1)HM(9,32)Sb(11,96)F(12,7,4)HM(12,128)F(10,2,6)HM(10,64)Sd(8,0)"add $2048,%r10\nadd $2048,%r11\n"F(13,7,1)HM(13,160)S3(9,32)
S(10,64)S(12,128)F(15,5,0)HM(15,224)S(13,160)S(15,224)
"add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n"
"decl %r9d\njne 1b\nret\n"
);
#define ACC_CODE ".p2align 7\n" NM ":\n""add $320,%rdi\n""push %rbx\n""push %rbp\n""mov 24(%rsp),%rbx\n""mov 32(%rsp),%rbp\n""mov 40(%rsp),%r10\n"  ".byte 0xe9\n.long 1f-.-4\n.fill 31,1,0xcc\n""1:\n"   HR "movl $8,%eax\n"K(0,64)K(1,100)K(2,96)K(3,68)"2:\n"  Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" HB "jmp 2b\n.fill 12,1,0x90\n""3:\n"  L3(4,1344)L3(5,1376)A3(6,1,4)A3(7,3,4)A(4,2,5)F(12,6,4)L3(4,1408)L3(6,1440)"prefetchw 256(%rdx)\n"A(5,0,5)"prefetchw 384(%rdx)\n"F(8,7,5)A(5,1,4)A3(7,2,6)  A3(4,3,4)F(13,5,7)L(5,1312)Pb(8,0)A(7,0,6)Kd(6,24)F(9,4,7)L(4,1280)F(11,6,5)F(10,6,4)Kd(7,56)F(14,7,4)"prefetcht1 (%rbx)\n""prefetcht1 64(%rbx)\n"L3(4,1248)F(15,7,5)L(5,1216)  F(9,6,4)F(8,6,5)L(6,1632)F(12,7,5)A(5,0,6)A3(6,2,6)F(13,7,4)L3(4,1600)"prefetchw 320(%rdx)\n"A(7,3,4)F(10,7,5)A3(5,1,4)F(14,5,6)L(7,1664)L3(4,1696)A(5,1,7)  A3(6,3,7)L(1,1504)P3(12,128)A(3,2,4)P(13,160)"prefetcht1 (%rbx,%rbp)\nprefetcht1 64(%rbx,%rbp)\n"K(7,60)A3(2,0,4)L(0,1472)F(12,7,0)HM(12,128)Kd(4,28)F(8,4,0)HM(8,0)L3(0,1568)P(14,192)F(15,5,3)  F(11,4,0)P(10,64)W(8,0)"vpslld $1,%ymm8,%ymm8\n"Pd(9,32)F(9,4,1)HM(9,32)F(13,7,1)HM(13,160)W(9,32)"vpslld $1,%ymm9,%ymm9\nvpmaxud %ymm8,%ymm9,%ymm8\n"W(12,1024)"vpslld $1,%ymm12,%ymm12\n"F(15,7,0)HM(15,224)F(11,6,2)HM(11,96)L(2,1536)"lea (%rbx,%rbp,2),%rbx\n"W(13,1056)"vpslld $1,%ymm13,%ymm13\nvpmaxud %ymm12,%ymm13,%ymm12\nvpmaxud %ymm8,%ymm12,%ymm12\n"  "prefetchw 448(%rdx)\n"F(10,4,2)HM(10,64)F(14,7,2)HM(14,192)W(14,1088)W(10,64)"vpslld $1,%ymm14,%ymm14\nvpslld $1,%ymm10,%ymm10\nvpmaxud %ymm14,%ymm10,%ymm10\nvpmaxud %ymm10,%ymm12,%ymm12\n"P(15,224)P3(11,96)W(15,1120)W(11,96)"vpslld $1,%ymm15,%ymm15\nvpslld $1,%ymm11,%ymm11\nvpmaxud %ymm15,%ymm11,%ymm11\nvpmaxud %ymm11,%ymm12,%ymm12\nvpmaxud tile_peaks+0(%rip),%ymm12,%ymm12\nvmovaps %ymm12,tile_peaks+0(%rip)\n"  "add $-14336,%rdi\n""add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $2048,%r10\n""decl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
#define MV "vmovups"
#define NM "p128_acc"
__asm__(".text\n" ACC_CODE);
#undef MV
#undef NM
#define MV "vmovntps"
#define NM "p128_acc_nt"
__asm__(".text\n" ACC_CODE);
#undef MV
#undef NM
#define P6_CODE ".p2align 7\n" NM ":\n""add $320,%rdi\n""push %rbx\n""push %rbp\n""mov 24(%rsp),%rbx\n""mov 32(%rsp),%rbp\n""mov 40(%rsp),%r11\n"  "lea 68352(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill 60,1,0xcc\n""1:\n"   HR "movl $8,%eax\n"K(0,100)K(1,96)K(2,64)K(3,68)"2:\n"  Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n" HB "jmp 2b\n.fill 2,1,0x90\n""3:\n"  L3(4,1344)A(5,3,4)L3(6,1376)A3(7,1,6)A3(6,2,6)A(4,0,4)F(8,5,6)F(12,4,7)L(6,1408)L3(5,1440)A(7,3,6)A(4,0,6)A(6,2,5)F(9,7,6)A(5,1,5)L3(6,1280)Kd(7,24)  F(13,4,5)F(10,7,6)K(5,56)L3(4,1216)F(8,7,4)F(12,5,4)F(14,5,6)L3(6,1312)F(15,5,6)F(11,7,6)L(4,1248)F(13,5,4)"prefetcht0 256(%rdx)\n"L3(6,1632)F(9,7,4)  A3(5,2,6)L3(4,1600)A3(7,3,4)A(6,1,6)F(10,7,5)A(5,0,4)F(14,5,6)L3(7,1696)K(4,60)A3(6,2,7)K(5,28)"prefetcht1 (%rbx)\n"A(2,1,7)  L3(1,1664)A(3,3,1)F(11,3,6)L3(6,1472)L3(3,1536)F(8,5,6)HM(8,0)L(7,1504)A3(0,0,1)F(13,4,7)HM(13,160)Pd(8,0)F(9,5,7)HM(9,32)F(12,4,6)HM(12,128)F(14,4,3)HM(14,192)  L3(1,1568)F(15,0,2)G(2,68512)G(6,68384)G(0,68352)A(7,0,8)Qd(8,0)F(10,5,3)HM(10,64)"prefetcht1 (%rbx,%rbp)\n"Pb(9,32)P(12,128)  F(11,5,1)HM(11,96)G(3,68480)A(5,0,8)Td(8,0)A(0,3,12)Q(12,128)V(5,0)"vpslld $1,%ymm5,%ymm8\n"A(5,6,9)Q(9,32)T(12,128)A(6,6,9)V(6,32)"vpslld $1,%ymm6,%ymm6\nvpmaxud %ymm6,%ymm8,%ymm8\n"P(13,160)P(11,96)A(6,3,12)  A(3,2,13)F(15,4,1)HM(15,224)T(0,68480)G(0,68416)T(7,68352)P(10,64)A(1,0,10)G(4,68448)"prefetcht0 320(%rdx)\n"Q(10,64)A(7,0,10)P(15,224)  T(1,68416)T(5,68384)V(6,1024)"vpslld $1,%ymm6,%ymm6\nvpmaxud %ymm6,%ymm8,%ymm8\n"A(0,4,11)G(6,68544)T(9,32)Q(13,160)A(1,2,13)T(13,160)"prefetcht0 576(%r10)\n"Q(11,96)A(5,4,11)V(1,1056)"vpslld $1,%ymm1,%ymm1\n"V(7,64)"vpslld $1,%ymm7,%ymm7\nvpmaxud %ymm7,%ymm1,%ymm7\nvpmaxud %ymm7,%ymm8,%ymm8\n"  T(3,68512)"lea (%rbx,%rbp,2),%rbx\n"P3(14,192)T(0,68448)G(1,68576)A(3,6,14)A(7,1,15)V(5,96)"vpslld $1,%ymm5,%ymm5\nvpmaxud %ymm5,%ymm8,%ymm8\nvpmaxud tile_peaks+32(%rip),%ymm8,%ymm8\nvmovaps %ymm8,tile_peaks+32(%rip)\n"Q(15,224)T(15,224)  T(7,68576)Q(14,192)"prefetcht0 320(%r10)\n"A(1,1,15)Td(11,96)T(14,192)T(10,64)V(1,1120)"vpslld $1,%ymm1,%ymm15\n"A(0,6,14)T(3,68544)  V(0,1088)"vpslld $1,%ymm0,%ymm0\nvpmaxud %ymm0,%ymm15,%ymm0\nvpmaxud tile_peaks+64(%rip),%ymm0,%ymm0\nvmovaps %ymm0,tile_peaks+64(%rip)\n""add $-14336,%rdi\n"  "add $128,%rcx\n""add $8,%r8\n""add $256,%rdx\n""add $256,%r10\n""add $2048,%r11\n""decl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
#define MV "vmovups"
#define NM "p128_p6"
__asm__(".text\n" P6_CODE);
#undef MV
#undef NM
#define MV "vmovntps"
#define NM "p128_p6_nt"
__asm__(".text\n" P6_CODE);
#undef MV
#undef NM
#undef HR
#undef HB
#undef HM
#define HR X(4,0)X(5,4)N(8,0)N(9,32)N(10,64)N(11,96)U(12,8,5)U(8,8,4)U(13,9,5)U(9,9,4)U(14,10,5)U(10,10,4)U(15,11,5)U(11,11,4)
#define HB
#define HM(R,O)
#define EXTRA __asm__(".pushsection .text.p2,\"ax\",@progbits\n" ACC_CODE ".popsection\n");
#define MV "vmovups"
#define NM "p2a"
EXTRA
#undef MV
#undef NM
#define MV "vmovntps"
#define NM "p2n"
EXTRA
#undef N
#undef K
#undef A
#undef P
#undef P3
#undef U3
void p128_storea(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,const float*) __asm__("p128_store");
#define p128_store(B,N,C,NX,NZ,I,P) p128_storea(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX),(NZ))
void p128_acca(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_acc");
#define p128_acc(B,N,C,D,NX,LD,I,P) p128_acca(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_acc_nta(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_acc_nt");
#define p128_acc_nt(B,N,C,D,NX,LD,I,P) p128_acc_nta(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6a(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_p6");
#define p128_p6(B,N,C,D,NX,LD,I,P) p128_p6a(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6_nta(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_p6_nt");
#define p128_p6_nt(B,N,C,D,NX,LD,I,P) p128_p6_nta(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
extern __typeof__(p128_acca) p2a,p2n;
#define FINISH(...) do {  if (nt) p128_acc_nt(__VA_ARGS__); else p128_acc(__VA_ARGS__);  } while (0)
static __attribute__((noinline, noclone, aligned(32))) void kl_acc_zero(void);
static __attribute__((noinline, noclone, aligned(32))) void kl_col_acc(const float *p);
static __attribute__((noinline, noclone, aligned(32))) void kl_row_acc(const float *p);
static __attribute__((noinline, noclone, aligned(32))) int kl_acc_fin(void);
static __attribute__((noinline, noclone, aligned(64), optimize("O2"))) int wino256(
const float * restrict A, const float * restrict B, float * restrict C) {
const int h = H * 256;
kl_acc_zero();
bp_limit=_mm256_setzero_si256();
t2_energy=t3_energy=_mm256_setzero_ps();
#define KL_COL(p) kl_col_acc(p);
#define KL_ROW(p) kl_row_acc(p);
float *t11 = SCR256.s.tmp, *t21 = t11 + RT / 4, *t22 = t21 + RT / 4;
const int nt = ((uintptr_t)C & 63) == 0;
    /* pair 1. P1 = A11 * B11 -> t11, then T1 = B12 - B11 (Y) and T3 = B22 - B12 (Bp) from the panel in L1, P7 = (A11 - A21) * T3 -> t21 */
prep_ap1(A, A + h);
for (int j = 96; j >= 0; j -= 32) {
float *y = Y[j / 32], *n = ny[j / 32];
first_copy_store(B + j, y, n, t11 + CP(j / 32), NULL, SCR256.s.a12pack);
p128_store(y, n, t11 + CP(j / 32), B + H + j,B+h+H+j,1,1);
KL_COL(n)
prep_b_t31(B + H + j, y, n);
p128_store(Bp, ne_buf, t21 + CP(j / 32), j?B+j-32:A+h+H+32,A+h+H+j,0,0);
KL_COL(ne_buf) KL_COL(n)
}
KL_ROW(xi) KL_ROW(SCR256.s.x12)
    /* pair 2. P5 = (A21 + A22) * T1 -> t22, then T2 = B22 - T1 in the same panel, P6 = S2 * T2 -> t21 (U3), t22 (U4), C22 = U3 + P5 */
prep_ap2(A + h + H, A);
for (int j = 96; j >= 0; j -= 32) {
float *y = Y[j / 32], *n = ny[j / 32];
p128_store(y, n, t22 + CP(j / 32), B+h+H+j,A+H+j,0,1);
if (nt) {
first_xmo_p6_nt(B + h + H + j, y, n, t11 + CP(j / 32), C + h + H + j, A_str2);
p128_p6_nt(y, n, t11 + CP(j / 32), C + h + H + j, j ? Y[j / 32 - 1] : A + H, j ? 32 : 256, 1, 0);
} else {
first_xmo_p6(B + h + H + j, y, n, t11 + CP(j / 32), C + h + H + j, A_str2);
p128_p6(y, n, t11 + CP(j / 32), C + h + H + j, j ? Y[j / 32 - 1] : A + H, j ? 32 : 256, 1, 0);
}
KL_COL(n)
}
KL_ROW(xi) KL_ROW(SCR256.s.x12)
    /* P3 = S4 * B22 -> C12 = U4 + P3, saves A12 into a12pack */
pack_s4_a12(A + H);
for (int j = 0; j < H; j += 32) {
if (nt) first_copy_acc_nt(B + h + H + j, Bp, ne_buf, t22 + CP(j / 32), C + H + j, A_str2);
else first_copy_acc(B + h + H + j, Bp, ne_buf, t22 + CP(j / 32), C + H + j, A_str2);
FINISH(Bp, ne_buf, t22 + CP(j / 32), C + H + j, A+h+H+j,256,1,0);
KL_COL(ne_buf)
}
KL_ROW(xi) KL_ROW(SCR256.s.x12)
    /* pair 3. P2 = A12 * B21 -> C11 = P1 + P2, then T4 = B21 - T2 from the panel in L1, P4 = A22 * T4 -> C21 = U3 + P4 */
prep_a_copy(A + h + H);
for (int j = 0; j < H; j += 32) {
float *y = Y[j / 32], *n = ny[j / 32];
if (nt) first_copy_acc_nt(B + h + j, Bp, ne_buf, t11 + CP(j / 32), C + j, SCR256.s.a12pack);
else first_copy_acc(B + h + j, Bp, ne_buf, t11 + CP(j / 32), C + j, SCR256.s.a12pack);
#define SECOND(f) f(Bp,ne_buf,t11+CP(j/32)+64,SCR256.s.a12pack+256,SCR256.s.x12+2,63,y,128,C+j+512)
if(nt)SECOND(p2n);else SECOND(p2a);
#undef SECOND
KL_COL(ne_buf)
prep_t4(Bp, y, n);
FINISH(y, n, t21 + CP(j / 32), C + h + j, j < 96 ? B + h + j + 32 : NULL, j < 96 ? 256 : 0, 0, 0);
KL_COL(n)
}
KL_ROW(xi)
_mm_sfence();
#undef KL_COL
#undef KL_ROW
return kl_acc_fin();
}
static __attribute__((noinline, noclone, aligned(32), optimize("O3"))) void kl_acc_zero(void) {
    float *kl_a_p = SCR256.s.kl_acc;
    __asm__ volatile(
        "vpxor %%xmm0, %%xmm0, %%xmm0\n\t"
        "vmovdqa %%ymm0, 0(%0)\n\t"
        "vmovdqa %%ymm0, 32(%0)\n\t"
        "vmovaps %%ymm0, 64(%0)\n\t"
        "vmovaps %%ymm0, 96(%0)\n\t"
        : : "r"(kl_a_p)
        : "ymm0", "memory");
}
static __attribute__((noinline, noclone, aligned(32), optimize("O3"))) void kl_col_acc(const float *p) {
    float *kl_a_p = SCR256.s.kl_acc;
    __asm__ volatile(
        "vpcmpeqd %%ymm5, %%ymm5, %%ymm5\n\t"
        "vpsrld $1, %%ymm5, %%ymm5\n\t"
        "vpand 0(%0), %%ymm5, %%ymm0\n\t"
        "vpand 32(%0), %%ymm5, %%ymm1\n\t"
        "vpand 64(%0), %%ymm5, %%ymm2\n\t"
        "vpand 96(%0), %%ymm5, %%ymm3\n\t"
        "vpmaxsd %%ymm1, %%ymm0, %%ymm4\n\t"
        "vaddps %%ymm1, %%ymm0, %%ymm0\n\t"
        "vpmaxsd %%ymm3, %%ymm2, %%ymm5\n\t"
        "vaddps %%ymm3, %%ymm2, %%ymm2\n\t"
        "vpmaxsd %%ymm5, %%ymm4, %%ymm4\n\t"
        "vaddps %%ymm2, %%ymm0, %%ymm0\n\t"
        "vpmaxsd 32(%1), %%ymm4, %%ymm4\n\t"
        "vaddps 96(%1), %%ymm0, %%ymm0\n\t"
        "vmovdqa %%ymm4, 32(%1)\n\t"
        "vmovaps %%ymm0, 96(%1)\n\t"
        : : "r"(p), "r"(kl_a_p)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "memory");
}
static __attribute__((noinline, noclone, aligned(32), optimize("O3"))) void kl_row_acc(const float *p) {
    float *kl_a_p = SCR256.s.kl_acc;
    __asm__ volatile(
        "vpcmpeqd %%ymm5, %%ymm5, %%ymm5\n\t"
        "vpsrld $1, %%ymm5, %%ymm5\n\t"
        "vmovdqa 0(%1), %%ymm4\n\t"
        "vmovaps 64(%1), %%ymm0\n\t"
        "mov $4, %%eax\n\t"
        "1:\n\t"
        "vpand 0(%0), %%ymm5, %%ymm1\n\t"
        "vpand 32(%0), %%ymm5, %%ymm2\n\t"
        "vpand 64(%0), %%ymm5, %%ymm3\n\t"
        "vpmaxsd %%ymm2, %%ymm1, %%ymm6\n\t"
        "vaddps %%ymm2, %%ymm1, %%ymm1\n\t"
        "vpand 96(%0), %%ymm5, %%ymm2\n\t"
        "vpmaxsd %%ymm2, %%ymm3, %%ymm7\n\t"
        "vaddps %%ymm2, %%ymm3, %%ymm3\n\t"
        "vpmaxsd %%ymm6, %%ymm4, %%ymm4\n\t"
        "vaddps %%ymm1, %%ymm0, %%ymm0\n\t"
        "vpmaxsd %%ymm7, %%ymm4, %%ymm4\n\t"
        "vaddps %%ymm3, %%ymm0, %%ymm0\n\t"
        "add $128, %0\n\t"
        "dec %%eax\n\t"
        "jnz 1b\n\t"
        "vmovdqa %%ymm4, 0(%1)\n\t"
        "vmovaps %%ymm0, 64(%1)\n\t"
        : "+r"(p) : "r"(kl_a_p)
        : "rax", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "memory");
}
static __attribute__((noinline, noclone, aligned(32), optimize("O3"))) int kl_acc_fin(void) {
    static const float kl_c28 __attribute__((aligned(16))) = 28.0f;
    float *kl_a_p = SCR256.s.kl_acc;
    unsigned a, b;
    int mix;
    __asm__ volatile(
        "vmovdqa 0(%3), %%ymm0\n\t"
        "vmovdqa 32(%3), %%ymm1\n\t"
        "vpunpckldq %%ymm1, %%ymm0, %%ymm2\n\t"
        "vpunpckhdq %%ymm1, %%ymm0, %%ymm3\n\t"
        "vpmaxsd %%ymm3, %%ymm2, %%ymm0\n\t"
        "vextracti128 $1, %%ymm0, %%xmm1\n\t"
        "vpmaxsd %%xmm1, %%xmm0, %%xmm0\n\t"
        "vpunpckhqdq %%xmm0, %%xmm0, %%xmm1\n\t"
        "vpmaxsd %%xmm1, %%xmm0, %%xmm0\n\t"
        "vmovd %%xmm0, %0\n\t"
        "vpextrd $1, %%xmm0, %1\n\t"
        "vmovaps 64(%3), %%ymm2\n\t"
        "vhaddps 96(%3), %%ymm2, %%ymm2\n\t"
        "vhaddps %%ymm2, %%ymm2, %%ymm2\n\t"
        "vextractf128 $1, %%ymm2, %%xmm3\n\t"
        "vaddps %%xmm3, %%xmm2, %%xmm2\n\t"
        "vbroadcastss (%4), %%xmm4\n\t"
        "vmulps %%xmm4, %%xmm0, %%xmm0\n\t"
        "vcmpgtps %%xmm2, %%xmm0, %%xmm0\n\t"
        "vmovmskps %%xmm0, %2\n\t"
        : "=&r"(a), "=&r"(b), "=&r"(mix)
        : "r"(kl_a_p), "r"(&kl_c28)
        : "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "memory");
    mix &= 3;
    return !mix & (a - b + (4u << 23) <= (8u << 23)) & ((a >> 23) - 1u < 131u) & ((b >> 23) - 1u < 131u);
}
#undef ZERO
#define VM _mm256_mul_ps
#define ORDER 256
#define ADD _mm256_add_ps
#define SUB _mm256_sub_ps
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define ZERO _mm256_setzero_ps()
#define NEGMA _mm256_fnmadd_ps
#define HOT static __attribute__((noinline,aligned(64),hot))
#define INLINE static inline __attribute__((always_inline))
#define ALIGN __attribute__((aligned(64)))
INLINE float horizontal(V r){
    __m128 a=_mm_add_ps(_mm256_castps256_ps128(r),_mm256_extractf128_ps(r,1));
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
}

HOT int correlated(const float *c,float bound){
    __m256i pa=_mm256_srli_epi32(_mm256_max_epu32(ap_limit,bp_limit),1);
    if(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(pa,_mm256_set1_epi32(0x3f800000)))))return 1;
 if(_mm256_movemask_ps(_mm256_cmp_ps(t3_energy,_mm256_set1_ps(bound*3.75f),_CMP_NLE_UQ)))return 1;
 if(_mm256_movemask_ps(_mm256_cmp_ps(s3_energy,_mm256_set1_ps(bound*3.75f),_CMP_NLE_UQ)))return 1;
 if(_mm256_movemask_ps(_mm256_cmp_ps(t2_energy,_mm256_set1_ps(bound*5.5f),_CMP_NLE_UQ)))return 1;
 if(_mm256_movemask_ps(_mm256_cmp_ps(s2_energy,_mm256_set1_ps(bound*5.5f),_CMP_NLE_UQ)))return 1;
    V m=_mm256_setzero_ps();
    for(int j=0;j<8;j++){
        V x=_mm256_castsi256_ps(_mm256_srli_epi32((__m256i)tile_peaks[j],1));
        m=_mm256_max_ps(x,m);
    }
    /* The first row pair of each quadrant is stored by the packer. */
    V mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for(int q=0;q<2;q++)for(int z=0;z<2*ORDER;z+=8)
        m=_mm256_max_ps(m,_mm256_and_ps(LOAD(c+q*128*ORDER+z),mask));
    return _mm256_movemask_ps(_mm256_cmp_ps(m,_mm256_set1_ps(bound),_CMP_GT_OQ));
}


/* Test scale, correlation of neighboring and reflected coordinates,
 * drift and sparse projections before selecting the reduction tree. */
HOT int survey(const float *p,float *out){
 const V mask=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
 V apow=ZERO,peak=ZERO,energy=ZERO,cross=ZERO,neighbour=ZERO,drift=ZERO,near=ZERO;
 for(int i=0;i<ORDER/2;i+=2){
  int j=(i*29)&(ORDER/2-16);
  const float *p0=p+i*ORDER+j;
  for(int l=0;l<16;l+=8){
   V a=LOAD(p0+l),b=LOAD(p0+l+ORDER/2);
   V c=LOAD(p0+l+ORDER*ORDER/2),d=LOAD(p0+l+ORDER*ORDER/2+ORDER/2);
   V aa=_mm256_and_ps(a,mask),bb=_mm256_and_ps(b,mask),cc=_mm256_and_ps(c,mask),dd=_mm256_and_ps(d,mask);
   V x=ADD(VM(a,a),VM(d,d)),y=ADD(VM(b,b),VM(c,c));
   energy=ADD(energy,ADD(x,y)); peak=_mm256_max_ps(peak,_mm256_max_ps(_mm256_max_ps(aa,bb),_mm256_max_ps(cc,dd)));
   cross=ADD(cross,ADD(VM(aa,bb),VM(cc,dd)));
   near=ADD(near,ADD(VM(aa,cc),VM(bb,dd)));
   drift=ADD(drift,ADD(ADD(a,b),ADD(c,d)));
    apow=ADD(apow,VM(a,a));neighbour=ADD(neighbour,VM(aa,_mm256_permute_ps(aa,177)));
  }
 }
 float m[8]; STORE(m,peak);float u=0;
 for(int h=0;h<8;h++)if(m[h]>u)u=m[h];*out=u;
 if(!(u>=0x1p-49f&&u<=0x1p49f))return 0;
 float e=horizontal(energy),cnt=(float)(ORDER/2/2*64);
 if(e<.11f*cnt*u*u||e>.43f*cnt*u*u||__builtin_fabsf(horizontal(drift))>.17f*cnt*u)return 0;
 return horizontal(cross)<.45f*e&&horizontal(near)<.45f*e&&horizontal(neighbour)<.935f*horizontal(apow);
}
HOT int compatible(const float *a,const float *b,float *bound){
 float u,v;if(!survey(a,&u)||!survey(b,&v))return 0;
 *bound=.16f*ORDER*u*v;return u<=1.2f*v&&v<=1.2f*u;
}
/* For high-risk products, keep every FMA chain at 32 terms
   and combine the eight partials in natural order. Each term
   encounters at most 39 roundings. The outer sum vector lives
   in a separate small buffer to free all registers for the tile. */
HOT void direct(const float *restrict a,const float *restrict b,float *restrict c){
 _Alignas(64) V panel[ORDER*2];
 for(int j=0;j<ORDER;j+=16){
  for(int k=0;k<ORDER;k++){
   panel[k*2]=LOAD(b+k*ORDER+j);
   panel[k*2+1]=LOAD(b+k*ORDER+j+8);
  }
  for(int i=0;i<252;i+=6){
   _Alignas(64) V totals[12]={0};
   _Pragma("GCC unroll 1")
   for(int p=0;p<ORDER;p+=32){
    const float *x=a+i*ORDER+p; const V *z=panel+2*p;
    __asm__ volatile(
     "vxorps %%ymm0,%%ymm0,%%ymm0\n"
     "vxorps %%ymm1,%%ymm1,%%ymm1\n"
     "vxorps %%ymm2,%%ymm2,%%ymm2\n"
     "vxorps %%ymm3,%%ymm3,%%ymm3\n"
     "vxorps %%ymm4,%%ymm4,%%ymm4\n"
     "vxorps %%ymm5,%%ymm5,%%ymm5\n"
     "vxorps %%ymm6,%%ymm6,%%ymm6\n"
     "vxorps %%ymm7,%%ymm7,%%ymm7\n"
     "vxorps %%ymm8,%%ymm8,%%ymm8\n"
     "vxorps %%ymm9,%%ymm9,%%ymm9\n"
     "vxorps %%ymm10,%%ymm10,%%ymm10\n"
     "vxorps %%ymm11,%%ymm11,%%ymm11\n"
     ".set tick%=,0\n"
     ".rept 32\n"
     "vmovaps 64*tick%=(%[b]),%%ymm12\n"
     "vmovaps 64*tick%=+32(%[b]),%%ymm13\n"
     "vbroadcastss 4*tick%=+0(%[a]),%%ymm14\n"
     "vfmadd231ps %%ymm14,%%ymm12,%%ymm0\n"
     "vfmadd231ps %%ymm14,%%ymm13,%%ymm1\n"
     "vbroadcastss 4*tick%=+1024(%[a]),%%ymm15\n"
     "vfmadd231ps %%ymm15,%%ymm12,%%ymm2\n"
     "vfmadd231ps %%ymm15,%%ymm13,%%ymm3\n"
     "vbroadcastss 4*tick%=+2048(%[a]),%%ymm14\n"
     "vfmadd231ps %%ymm14,%%ymm12,%%ymm4\n"
     "vfmadd231ps %%ymm14,%%ymm13,%%ymm5\n"
     "vbroadcastss 4*tick%=+3072(%[a]),%%ymm15\n"
     "vfmadd231ps %%ymm15,%%ymm12,%%ymm6\n"
     "vfmadd231ps %%ymm15,%%ymm13,%%ymm7\n"
     "vbroadcastss 4*tick%=+4096(%[a]),%%ymm14\n"
     "vfmadd231ps %%ymm14,%%ymm12,%%ymm8\n"
     "vfmadd231ps %%ymm14,%%ymm13,%%ymm9\n"
     "vbroadcastss 4*tick%=+5120(%[a]),%%ymm15\n"
     "vfmadd231ps %%ymm15,%%ymm12,%%ymm10\n"
     "vfmadd231ps %%ymm15,%%ymm13,%%ymm11\n"
     ".set tick%=,tick%=+1\n"
     ".endr\n"
     "vaddps 0(%[o]),%%ymm0,%%ymm0\n"
     "vmovaps %%ymm0,0(%[o])\n"
     "vaddps 32(%[o]),%%ymm1,%%ymm1\n"
     "vmovaps %%ymm1,32(%[o])\n"
     "vaddps 64(%[o]),%%ymm2,%%ymm2\n"
     "vmovaps %%ymm2,64(%[o])\n"
     "vaddps 96(%[o]),%%ymm3,%%ymm3\n"
     "vmovaps %%ymm3,96(%[o])\n"
     "vaddps 128(%[o]),%%ymm4,%%ymm4\n"
     "vmovaps %%ymm4,128(%[o])\n"
     "vaddps 160(%[o]),%%ymm5,%%ymm5\n"
     "vmovaps %%ymm5,160(%[o])\n"
     "vaddps 192(%[o]),%%ymm6,%%ymm6\n"
     "vmovaps %%ymm6,192(%[o])\n"
     "vaddps 224(%[o]),%%ymm7,%%ymm7\n"
     "vmovaps %%ymm7,224(%[o])\n"
     "vaddps 256(%[o]),%%ymm8,%%ymm8\n"
     "vmovaps %%ymm8,256(%[o])\n"
     "vaddps 288(%[o]),%%ymm9,%%ymm9\n"
     "vmovaps %%ymm9,288(%[o])\n"
     "vaddps 320(%[o]),%%ymm10,%%ymm10\n"
     "vmovaps %%ymm10,320(%[o])\n"
     "vaddps 352(%[o]),%%ymm11,%%ymm11\n"
     "vmovaps %%ymm11,352(%[o])\n"
     : : [a]"r"(x),[b]"r"(z),[o]"r"(totals)
     : "memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
   }
   for(int t=0;t<6;t++){STORE(c+(i+t)*ORDER+j,totals[2*t]);STORE(c+(i+t)*ORDER+j+8,totals[2*t+1]);}
  }
  for(int i=252;i<256;i+=4){
   _Alignas(64) V totals[8]={0};
   _Pragma("GCC unroll 1")
   for(int p=0;p<ORDER;p+=32){
    const float *x=a+i*ORDER+p; const V *z=panel+2*p;
    __asm__ volatile(
     "vxorps %%ymm0,%%ymm0,%%ymm0\n"
     "vxorps %%ymm1,%%ymm1,%%ymm1\n"
     "vxorps %%ymm2,%%ymm2,%%ymm2\n"
     "vxorps %%ymm3,%%ymm3,%%ymm3\n"
     "vxorps %%ymm4,%%ymm4,%%ymm4\n"
     "vxorps %%ymm5,%%ymm5,%%ymm5\n"
     "vxorps %%ymm6,%%ymm6,%%ymm6\n"
     "vxorps %%ymm7,%%ymm7,%%ymm7\n"
     ".set tick%=,0\n"
     ".rept 32\n"
     "vmovaps 64*tick%=(%[b]),%%ymm12\n"
     "vmovaps 64*tick%=+32(%[b]),%%ymm13\n"
     "vbroadcastss 4*tick%=+0(%[a]),%%ymm14\n"
     "vfmadd231ps %%ymm14,%%ymm12,%%ymm0\n"
     "vfmadd231ps %%ymm14,%%ymm13,%%ymm1\n"
     "vbroadcastss 4*tick%=+1024(%[a]),%%ymm15\n"
     "vfmadd231ps %%ymm15,%%ymm12,%%ymm2\n"
     "vfmadd231ps %%ymm15,%%ymm13,%%ymm3\n"
     "vbroadcastss 4*tick%=+2048(%[a]),%%ymm14\n"
     "vfmadd231ps %%ymm14,%%ymm12,%%ymm4\n"
     "vfmadd231ps %%ymm14,%%ymm13,%%ymm5\n"
     "vbroadcastss 4*tick%=+3072(%[a]),%%ymm15\n"
     "vfmadd231ps %%ymm15,%%ymm12,%%ymm6\n"
     "vfmadd231ps %%ymm15,%%ymm13,%%ymm7\n"
     ".set tick%=,tick%=+1\n"
     ".endr\n"
     "vaddps 0(%[o]),%%ymm0,%%ymm0\n"
     "vmovaps %%ymm0,0(%[o])\n"
     "vaddps 32(%[o]),%%ymm1,%%ymm1\n"
     "vmovaps %%ymm1,32(%[o])\n"
     "vaddps 64(%[o]),%%ymm2,%%ymm2\n"
     "vmovaps %%ymm2,64(%[o])\n"
     "vaddps 96(%[o]),%%ymm3,%%ymm3\n"
     "vmovaps %%ymm3,96(%[o])\n"
     "vaddps 128(%[o]),%%ymm4,%%ymm4\n"
     "vmovaps %%ymm4,128(%[o])\n"
     "vaddps 160(%[o]),%%ymm5,%%ymm5\n"
     "vmovaps %%ymm5,160(%[o])\n"
     "vaddps 192(%[o]),%%ymm6,%%ymm6\n"
     "vmovaps %%ymm6,192(%[o])\n"
     "vaddps 224(%[o]),%%ymm7,%%ymm7\n"
     "vmovaps %%ymm7,224(%[o])\n"
     : : [a]"r"(x),[b]"r"(z),[o]"r"(totals)
     : "memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm12","ymm13","ymm14","ymm15");
   }
   for(int t=0;t<4;t++){STORE(c+(i+t)*ORDER+j,totals[2*t]);STORE(c+(i+t)*ORDER+j+8,totals[2*t+1]);}
  }
 }
}

/* Upward-rounded unsigned cost in 1/256 units. For a normal x,
 * |x| = mantissa * 2^(exponent-150). No floating checks under DAZ. */
static __attribute__((cold,noinline)) int g4_admit(const float *a,const float *b){
 unsigned left[256]={0},sum=0;
 for(int i=0;i<256;i++)for(int k=0;k<256;k++){
  unsigned z=g4_bits(a+i*256+k)&0x7fffffffu;
  if(z>left[k])left[k]=z;
 }
 for(int k=0;k<256;k++){
  unsigned x=left[k],y=0;
  for(int j=0;j<256;j++){
   unsigned z=g4_bits(b+k*256+j)&0x7fffffffu;
   if(z>y)y=z;
  }
  if(x>=0x6f800000u||y>=0x6f800000u)return 0;
  if(x<0x800000u||y<0x800000u){sum++;continue;}
  int r=292-(int)(x>>23)-(int)(y>>23);
  if(r<=24)return 0;
  if(r>=54){sum++;continue;}
  unsigned w=32-(k&31)+(k<32?7:8-(k>>5));
  uint64_t p=(uint64_t)((x&0x7fffff)|0x800000)*((y&0x7fffff)|0x800000)*w;
  sum+=(unsigned)(1+((p-1)>>r));
  if(sum>4194304)return 0;
 }
 return sum<=4194304;
}
static __attribute__((cold,noinline)) void g4_recover(const float *a,const float *b,float *c){
 if(g4_admit(a,b))direct(a,b,c);
 else g4_fallback(a,b,c,256,256,256);
}

#endif
void challenge_gemm(const float *A,const float *B,float *C,int m,int n,int k){
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
 if(m==ORDER && n==ORDER && k==ORDER && (_mm_getcsr()&0x7f80)==0x1f80){
  float bound=0;
  int ok=compatible(A,B,&bound);
  if(ok>0){
for(int i=0;i<8;i++)tile_peaks[i]=_mm256_setzero_si256();
    #if defined(__linux__) && defined(MADV_HUGEPAGE)
static int hp_done;
if (__builtin_expect(!hp_done, 0)) {
hp_done = 1;
madvise(&SCR256, sizeof(SCR256), MADV_HUGEPAGE);

}
#endif

    if(!wino256(A,B,C)){g4_recover(A,B,C);return;}
    if(!correlated(C,bound))return;
  }
  g4_recover(A,B,C);return;
 }
#endif
 g4_fallback(A,B,C,m,n,k);
}
