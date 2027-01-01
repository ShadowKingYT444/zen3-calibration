/* Terry-Ding MIT. Bound the first 64 paired S1 and S3 terms with extra margin for deferred cancellation. */
/* Terry-Ding MIT. S3 and S1 at 32 and 64 packed terms.
 * Reuse S3 and S1 registers before advancing. Reduce the sum per individual row. */
/* Terry-Ding MIT. AP1 first visits the last 32 depths of both halves,
 * recording their joint support before the full, separate peak checks.
 * Also limit P5/P7 magnitudes when Q1 is small. */
/* Terry-Ding MIT. Weighted S2/T2 energies at formation, in registers.
 * Doubling at 32 and 64 packed entries gives the earliest terms weight four. */
/* Terry-Ding MIT. On saatvik-viniak #62404. Resolve each A11 and A22 row
 * by paired and direct halves. Combine three deferred correction magnitudes
 * and check the actual seeds while forming them. Keep full A and B coverage,
 * use only private scratch, and reconstruct extreme values in binary64. */
/* Terry-Ding MIT. Binary64 helpers from twohalves29 and #41747. Earlier credits include BajwaLabs #41742, CedarloopDataAI #39725, tcb_dna #35929 and apullin #13743. */
/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: Alerdd #29402; apullin #6973 #11995 #13743; kamenlevi
 * #30116; karnati praveen #21751; RoaringRagnar #10850 #11641; saatvik-viniak #2522 #3044 #10956 #14040 #16930 #29809;
 * SohaibAli9 #22119 #34266; tcb_dna #3180 #9090 #13537 #13884 #26078; tugay #2418; zmtrx #17221. Kernels derived from
 * entry #13743 by apullin must keep a header naming it.
 * Copyright (c) 2026 AutoPrize contributors
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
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
/* Derived from autoprize entry #52632 by IbisDotAI; changes by saatvik-viniak: full-matrix guard fused into the packing loops (every element of A and B, directly or through a block difference) with outlier, scale-ratio, exponent-window and pair-sum cancellation tests and exact binary64 fallback, on the #47258 (SohaibAli9) frame (MIT). Further change: the output/operand overlap branch and its copy path are removed (the interface declares the arrays restrict; no branch on caller addresses except alignment); the A sum packer loads both quadrant halves of one row before the next; the largest-magnitude tracker takes the registers in row-pair order; the pass maxima are stored in another order. Same guard decisions and tiles. Further change (P1f): the B-panel maximum rescans are folded into the loops that write those panels (copy and difference loops); the guard reads the same values and takes the same decisions. W22: cold binary64 fallback rewritten as 2-row x 4-column AVX2 double-precision FMA tiles with scalar edge rows/columns and NOP padding preserving the hot suffix alignment; hot fused-scan guard and Winograd path unchanged. */
/* Credits, all MIT (history notes condensed): #52632 IbisDotAI, frame #47258 SohaibAli9 and SohaibAli9 waves 4-69 (tile and load orders
 * searched per tile inside whole calls, fused peaks and correction sums, errno handling, row pair 0 of P7 formed while B is packed);
 * #34656 #34540 #34509 Violet Turner; #34638 Lexovian; #32437 quietkernel-v91; #31013 #29479 #30362 #28429 kamenlevi and saatvik-viniak
 * (order of the seven products, A operands in one pass, store tile without corrections, scratch collapse); #29843 #29768 saatvik-viniak;
 * #29169 isultanov; #24269 karnati_praveen (work_g4_sree); #25744 SohaibAli9 and #27957 tcb_dna (rolling 2x32 tiles). */
#include <errno.h>
#include <stdlib.h>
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
* The one-level Winograd structure with 2x32 mixed direct/inner-product tiles is shared with these MIT-licensed
* autoprize entries, credited here: tcb_dna #13343 #13254 #9638 #7829 #7421 #6991 #5892 #5726 #5635 #5528 #3515;
* apullin #8952 #7676 #7652 #5937 #5908 #5893 #5825 #5771 #5717 #5647 #5577; tugay #12269 #5739 #5631 #5630;
* Lexovian #16910 #6455; saatvik-viniak #8347 #7572 #7550 #5700 #3673; antoine-olivier #6314; CubeJerry #2311.
* Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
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
/* Convert a tiny FP64 result to integral subnormal units first. This
 * preserves its FP32 bits even with FTZ. Bound oversized roundoff at
 * the largest finite FP32 result. */
static inline float tg_narrow(double x) {
 if (x > 0x1.fffffep127) return 0x1.fffffep127f;
 if (x < -0x1.fffffep127) return -0x1.fffffep127f;
 if (__builtin_fabs(x) >= 0x1p-126) return (float)x;
#if defined(__x86_64__) && defined(__SSE2__)
 int i = _mm_cvtsd_si32(_mm_set_sd(x * 0x1p149));
 unsigned u = i < 0 ? 0x80000000u | (unsigned)(-i) : (unsigned)i;
 float y;
 __builtin_memcpy(&y,&u,4);
 return y;
#else
 return (float)x;
#endif
}
/* Reconstruct small inputs exactly even when denormals are zero in
 * native FP32 arithmetic. A normal binary32 is exact in binary64. */
static inline double tg_read(const float *p) {
 unsigned u;
 __builtin_memcpy(&u,p,sizeof u);
 unsigned m=u&0x7fffffffU;
 if (m>=0x800000U) return (double)*p;
 return ((u>>31)?-(double)m:(double)m)*0x1p-149;
}
/* Widen both inputs only in a small private strip. Outputs have one
 * narrowing operation each, including those that round subnormal. */
static __attribute__((noinline,cold,optimize("no-associative-math")))
void g4_fallback(const float *a,const float *b,float *c,int m,int n,int k){
 if(m<=0||n<=0)return;
 if(k<=0){for(size_t q=0;q<(size_t)m*n;q++)c[q]=0;return;}
 for(int j=0;j<n;){
 int w=n-j>12?12:n-j;
 for(int i=0;i<m;){
 int z=m-i>4?4:m-i;
 double r[4][12]={{0}};
 for(int t=0;t<k;t++){
 double v[12];
 for(int q=0;q<w;q++)v[q]=tg_read(b+(size_t)t*n+j+q);
 for(int y=0;y<z;y++){
 double x=tg_read(a+(size_t)(i+y)*k+t);
 for(int q=0;q<w;q++)r[y][q]+=x*v[q];
 }
 }
 for(int y=0;y<z;y++)for(int q=0;q<w;q++)
 c[(size_t)(i+y)*n+j+q]=tg_narrow(r[y][q]);
 i+=z;
 }
 j+=w;
 }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define H 128
#define CP(k) ((k) * 4272)
#define RT 68352
#define PAN_STRIDE 4272
#define BUF __attribute__((aligned(64)))
typedef __m256 V;
static union {
struct {
float Y[4][PAN_STRIDE] BUF;
float apartB[144] BUF;
float Bp[H * 32 + 112] BUF;
float xi[H + 8] BUF;
float ne_buf[32] BUF;
float ny[4][32] BUF;
float apartA[96] BUF;
float A_str2[H * H + 64] BUF;
float tmp[3 * RT / 4 + 64] BUF;
float a12pack[H * H + 64] BUF;
float x12[H + 8] BUF;
float x1[H + 8] BUF, x5[H + 8] BUF, x7[H + 8] BUF;
float te[64] BUF, peak[16] BUF; float n1[4][32] BUF, n5[4][32] BUF, n7[4][32] BUF;
} s;
char _hp[2097152];
} SCR256 __attribute__((aligned(2097152)));
_Static_assert(sizeof(SCR256.s) <= sizeof(SCR256._hp), "SCR256 fits in 2MB");
#define Y (SCR256.s.Y)
#define Bp (SCR256.s.Bp)
#define A_str2 (SCR256.s.A_str2)
#define xi (SCR256.s.xi)
#define ne_buf (SCR256.s.ne_buf)
#define ny (SCR256.s.ny)
/* ---- Compact op-cache-friendly A preparation into A_str2 ---- */
#define XI_REDUCE(OUT) "vaddps %%ymm1, %%ymm0, %%ymm0\n" "vextractf128 $1, %%ymm0, %%xmm1\n" "vaddps %%xmm1, %%xmm0, %%xmm0\n" "vpermilps $0x88, %%xmm0, %%xmm1\n" "vpermilps $0xdd, %%xmm0, %%xmm0\n" "vaddps %%xmm1, %%xmm0, %%xmm0\n" "vmovlps %%xmm0, (%[" #OUT "])\n"
#define XI_REDUCE4(OUT) "vaddps %%ymm2, %%ymm0, %%ymm0\n" "vaddps %%ymm3, %%ymm1, %%ymm1\n" XI_REDUCE(OUT)
#define PA_CP_PAIR(XI_OP, SOFF, DOFF, XREG, R0, R1, R2, R3, R4) "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n" "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n" "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n" "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n" "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n" "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n" "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n" "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n" "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n" "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n" XI_OP " %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XREG "\n"
#define PFX5(SOFF) "cmpq $2,%[rcnt]\njbe 8f\n" "prefetcht0 4096+" #SOFF "(%[px0])\n" "prefetcht0 5120+" #SOFF "(%[px0])\n" "prefetcht0 4096+" #SOFF "(%[px2])\n" "prefetcht0 5120+" #SOFF "(%[px2])\n"  "8:\n"
/* saatvik-viniak (MIT): full-matrix guard. Strassen-Winograd and pair-product inner products err with the LARGEST
* magnitudes meeting in a sum, so all of A and B is tracked as doubled bit patterns x+x (sign gone; NaN/Inf sort on top):
* A11, A22, A12 raw while packed, A21 through S3=A11-A21; B11, B21 from their packed copies, B12, B22 through
* T1=B12-B11, T3=B22-B12. r=max of raw blocks, l=min over group maxima of raw blocks, d=max of differences. */
static struct { __m256i ar, al, ad, br, bl, bd, sparse, seed[2]; V deferred[2],t2,tmp1;float s2,s1,s64; } GR __attribute__((aligned(32)));
_Static_assert(offsetof(__typeof__(GR),s1)==offsetof(__typeof__(GR),tmp1)+36 &&
               offsetof(__typeof__(GR),s64)==offsetof(__typeof__(GR),tmp1)+40,
               "energy record layout");
#define GD(r, t, acc) "vpaddd %%ymm" #r ", %%ymm" #r ", %%ymm" #t "\n" "vpmaxud %%ymm" #t ", %%ymm" #acc ", %%ymm" #acc "\n"
#define G4(t, acc) GD(8, t, acc) GD(10, t, acc) GD(9, t, acc) GD(11, t, acc)
static __attribute__((noinline, aligned(32))) void prep_a_copy(const float * restrict x) {
const float *px2 = x;
const float *px0 = px2 + 64;
float *d = A_str2;
float *pxi = xi;
unsigned long rcnt = H / 2, bcnt = 0;
__asm__ __volatile__(
".p2align 4\n"
"1:\n"
PFX5(0) PA_CP_PAIR("vmulps", 0, 0, 0, 8, 9, 10, 11, 12)
PA_CP_PAIR("vmulps", 32, 128, 1, 4, 5, 6, 7, 13)
PFX5(64) PA_CP_PAIR("vmulps", 64, 256, 2, 8, 9, 10, 11, 12)
PA_CP_PAIR("vmulps", 96, 384, 3, 4, 5, 6, 7, 13)
PFX5(128) PA_CP_PAIR("vfmadd231ps", 128, 512, 0, 8, 9, 10, 11, 12)
PA_CP_PAIR("vfmadd231ps", 160, 640, 1, 4, 5, 6, 7, 13)
PFX5(192) PA_CP_PAIR("vfmadd231ps", 192, 768, 2, 8, 9, 10, 11, 12)
PA_CP_PAIR("vfmadd231ps", 224, 896, 3, 4, 5, 6, 7, 13)
XI_REDUCE4(pxi)
"addq $2048, %[px0]\n" "addq $2048, %[px2]\n"
"addq $1024, %[d]\n"
"addq $8, %[pxi]\n"
"decq %[rcnt]\n" "jnz 1b\n"
: [px0]"+&r"(px0), [px2]"+&r"(px2), [d]"+&r"(d),
[pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt), [bcnt]"+&r"(bcnt)
:
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory"
);
}
#define XI_TWINS "vaddps %%ymm1, %%ymm0, %%ymm0\n" "vaddps %%ymm3, %%ymm2, %%ymm2\n" "vextractf128 $1, %%ymm0, %%xmm1\n" "vextractf128 $1, %%ymm2, %%xmm3\n" "vaddps %%xmm1, %%xmm0, %%xmm0\n" "vaddps %%xmm3, %%xmm2, %%xmm2\n" "vshufps $0x88, %%xmm2, %%xmm0, %%xmm1\n" "vshufps $0xdd, %%xmm2, %%xmm0, %%xmm3\n" "vaddps %%xmm1, %%xmm3, %%xmm1\n" "vmovlps %%xmm1, (%[px12])\n" "vmovhps %%xmm1, (%[pxi])\n"
#define S4_PAIR(SOFF, DOFF, XR12, XRS4, R0, R1, R2, R3, R4) "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n" "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n" "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n" "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n" G4(13, 14) "vmovaps %%ymm" #R0 ", " #DOFF "(%[d])\n" "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[d])\n" "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[d])\n" "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[d])\n" "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n" "vsubps " #DOFF "(%[s]), %%ymm" #R0 ", %%ymm" #R0 "\n" "vsubps 32+" #DOFF "(%[s]), %%ymm" #R2 ", %%ymm" #R2 "\n" "vmovaps %%ymm" #R0 ", " #DOFF "(%[s])\n" "vmovaps %%ymm" #R2 ", 32+" #DOFF "(%[s])\n" "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R0 "\n" "vfmadd231ps %%ymm" #R0 ", %%ymm" #R4 ", %%ymm" #XR12 "\n" "vsubps 64+" #DOFF "(%[s]), %%ymm" #R1 ", %%ymm" #R1 "\n" "vsubps 96+" #DOFF "(%[s]), %%ymm" #R3 ", %%ymm" #R3 "\n" "vmovaps %%ymm" #R1 ", 64+" #DOFF "(%[s])\n" "vmovaps %%ymm" #R3 ", 96+" #DOFF "(%[s])\n" "vshufps $0x88, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R4 "\n" "vshufps $0xdd, %%ymm" #R3 ", %%ymm" #R1 ", %%ymm" #R1 "\n" "vfmadd231ps %%ymm" #R1 ", %%ymm" #R4 ", %%ymm" #XRS4 "\n"
#define PFX4(SOFF) "prefetcht0 4096+" #SOFF "(%[px0])\n" "prefetcht0 5120+" #SOFF "(%[px0])\n" "prefetcht0 4096+" #SOFF "(%[px2])\n" "prefetcht0 5120+" #SOFF "(%[px2])\n" 
static __attribute__((noinline, aligned(32))) void pack_s4_a12(const float * restrict a12) {
const float *px2 = a12, *px0 = px2 + 64;
float *s = A_str2;
float *d = SCR256.s.a12pack;
float *pxi = xi, *px12 = SCR256.s.x12;
unsigned long rcnt = H / 2, bcnt = 0;
__asm__ __volatile__(
"vpxor %%xmm14, %%xmm14, %%xmm14\n" "vpcmpeqd %%ymm15, %%ymm15, %%ymm15\n"
".p2align 4\n"
"1:\n"
"vxorps %%xmm0, %%xmm0, %%xmm0\n"
"vxorps %%xmm1, %%xmm1, %%xmm1\n"
"vxorps %%xmm2, %%xmm2, %%xmm2\n"
"vxorps %%xmm3, %%xmm3, %%xmm3\n"
"vxorps %%xmm4, %%xmm4, %%xmm4\n"
"vxorps %%xmm5, %%xmm5, %%xmm5\n"
"vxorps %%xmm6, %%xmm6, %%xmm6\n"
"vxorps %%xmm7, %%xmm7, %%xmm7\n"
PFX4(0) S4_PAIR(0, 0, 0, 4, 8, 9, 10, 11, 12)
S4_PAIR(32, 128, 1, 5, 8, 9, 10, 11, 12)
PFX4(64) S4_PAIR(64, 256, 2, 6, 8, 9, 10, 11, 12)
S4_PAIR(96, 384, 3, 7, 8, 9, 10, 11, 12)
PFX4(128) S4_PAIR(128, 512, 0, 4, 8, 9, 10, 11, 12)
S4_PAIR(160, 640, 1, 5, 8, 9, 10, 11, 12)
PFX4(192) S4_PAIR(192, 768, 2, 6, 8, 9, 10, 11, 12)
S4_PAIR(224, 896, 3, 7, 8, 9, 10, 11, 12)
"vaddps %%ymm1, %%ymm0, %%ymm0\n" "vaddps %%ymm3, %%ymm2, %%ymm1\n" "vaddps %%ymm5, %%ymm4, %%ymm2\n" "vaddps %%ymm7, %%ymm6, %%ymm3\n"
XI_TWINS
"vpmaxud %[ar], %%ymm14, %%ymm13\n" "vmovdqa %%ymm13, %[ar]\n" "vpminud %%ymm14, %%ymm15, %%ymm15\n" "vpxor %%xmm14, %%xmm14, %%xmm14\n"
"addq $2048, %[px0]\n" "addq $2048, %[px2]\n"
"addq $1024, %[s]\n" "addq $1024, %[d]\n"
"addq $8, %[pxi]\n" "addq $8, %[px12]\n"
"decq %[rcnt]\n" "jnz 1b\n"
"vpminud %[al], %%ymm15, %%ymm15\n" "vmovdqa %%ymm15, %[al]\n"
: [px0]"+&r"(px0), [px2]"+&r"(px2), [s]"+&r"(s), [d]"+&r"(d),
[pxi]"+&r"(pxi), [px12]"+&r"(px12), [rcnt]"+&r"(rcnt), [bcnt]"+&r"(bcnt), [ar]"+m"(GR.ar), [al]"+m"(GR.al)
:
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
"ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"
);
}
/* two A operands in one pass. AP1: Aa = X, Ab = X - Y (X, Y rows of A). AP2: Aa = X + Y, Ab = (X + Y) - old Aa */
#define XI_RED2(OUT, P, Q) "vaddps %%ymm" #Q ", %%ymm" #P ", %%ymm" #P "\n" "vextractf128 $1, %%ymm" #P ", %%xmm" #Q "\n" "vaddps %%xmm" #Q ", %%xmm" #P ", %%xmm" #P "\n" "vpermilps $0x88, %%xmm" #P ", %%xmm" #Q "\n" "vpermilps $0xdd, %%xmm" #P ", %%xmm" #P "\n" "vaddps %%xmm" #Q ", %%xmm" #P ", %%xmm" #P "\n" "vmovlps %%xmm" #P ", (%[" #OUT "])\n"
#define AP_LD(SOFF) "vmovups " #SOFF "(%[px0]), %%ymm8\n" "vmovups 1024+" #SOFF "(%[px0]), %%ymm10\n" "vmovups " #SOFF "(%[px2]), %%ymm9\n" "vmovups 1024+" #SOFF "(%[px2]), %%ymm11\n"
#define AP_STA(DOFF, XA) "vmovaps %%ymm8, " #DOFF "(%[d])\n" "vmovaps %%ymm10, 32+" #DOFF "(%[d])\n" "vmovaps %%ymm9, 64+" #DOFF "(%[d])\n" "vmovaps %%ymm11, 96+" #DOFF "(%[d])\n" "vshufps $0x88, %%ymm11, %%ymm9, %%ymm12\n" "vshufps $0xdd, %%ymm11, %%ymm9, %%ymm13\n" "vfmadd231ps %%ymm13, %%ymm12, %%ymm" #XA "\n"
#define AP_STB(DOFF, XB) "vmovaps %%ymm8, " #DOFF "(%[s])\n" "vmovaps %%ymm10, 32+" #DOFF "(%[s])\n" "vmovaps %%ymm9, 64+" #DOFF "(%[s])\n" "vmovaps %%ymm11, 96+" #DOFF "(%[s])\n" "vshufps $0x88, %%ymm11, %%ymm9, %%ymm12\n" "vshufps $0xdd, %%ymm11, %%ymm9, %%ymm13\n" "vfmadd231ps %%ymm13, %%ymm12, %%ymm" #XB "\n"
#define PFX(SOFF) "prefetcht0 2048+" #SOFF "(%[px0])\n" "prefetcht0 3072+" #SOFF "(%[px0])\n" "prefetcht0 2048+" #SOFF "(%[px2])\n" "prefetcht0 3072+" #SOFF "(%[px2])\n" 
#define PFXY(SOFF) PFX(SOFF)
#define PFYY(SOFF) "cmpq $1,%[rcnt]\njbe 8f\n" "prefetcht0 2048+" #SOFF "(%[py0])\n" "prefetcht0 3072+" #SOFF "(%[py0])\n" "prefetcht0 2048+" #SOFF "(%[py2])\n" "prefetcht0 3072+" #SOFF "(%[py2])\n"  "8:\n"
#define AP1_STEP(SOFF, DOFF, XA, XB) AP_LD(SOFF) GD(8,12,5) GD(10,12,7) GD(9,12,14) GD(11,12,15) AP_STA(DOFF, XA) "vsubps " #SOFF "(%[py0]), %%ymm8, %%ymm8\n" "vsubps " #SOFF "(%[py2]), %%ymm9, %%ymm9\n" "vsubps 1024+" #SOFF "(%[py0]), %%ymm10, %%ymm10\n" "vsubps 1024+" #SOFF "(%[py2]), %%ymm11, %%ymm11\n" G4(12, 4) AP_STB(DOFF, XB) CHECK1(SOFF)
#define WEIGHT(O) "vfmadd231ps %%ymm8,%%ymm8,%%ymm4\nvfmadd231ps %%ymm10,%%ymm10,%%ymm6\nvfmadd231ps %%ymm9,%%ymm9,%%ymm4\nvfmadd231ps %%ymm11,%%ymm11,%%ymm6\n" ".if (" #O "==32)||(" #O "==96)\n" "vaddps %%ymm4,%%ymm4,%%ymm4\nvaddps %%ymm6,%%ymm6,%%ymm6\n.endif\n"
#define CHECK1(O) ".if " #O "<128\n" "vmulps %%ymm8,%%ymm8,%%ymm8\nvmulps %%ymm10,%%ymm10,%%ymm10\nvfmadd231ps %%ymm9,%%ymm9,%%ymm8\nvfmadd231ps %%ymm11,%%ymm11,%%ymm10\nvhaddps %%ymm10,%%ymm8,%%ymm13\n" ".if " #O "\nvaddps (%[gp]),%%ymm13,%%ymm13\n.endif\n.if " #O "!=96\nvmovaps %%ymm13,(%[gp])\n.endif\n.if (" #O "&32)\n" "vhaddps %%ymm13,%%ymm13,%%ymm13\nvextractf128 $1,%%ymm13,%%xmm12\nvaddps %%xmm12,%%xmm13,%%xmm13\nvpermilps $0xb1,%%xmm13,%%xmm12\nvmaxps %%xmm12,%%xmm13,%%xmm13\n" ".if " #O "==32\n" "vmaxss 36(%[gp]),%%xmm13,%%xmm13\nvmovss %%xmm13,36(%[gp])\n.else\nvmaxss 40(%[gp]),%%xmm13,%%xmm13\nvmovss %%xmm13,40(%[gp])\n.endif\n.endif\n.endif\n"
#define AP2_STEP(SOFF, DOFF, XA, XB) AP_LD(SOFF) GD(8,12,5) GD(10,12,7) GD(9,12,14) GD(11,12,15) "vsubps " #DOFF "(%[s]), %%ymm8, %%ymm8\n" "vsubps 32+" #DOFF "(%[s]), %%ymm10, %%ymm10\n" "vsubps 64+" #DOFF "(%[s]), %%ymm9, %%ymm9\n" "vsubps 96+" #DOFF "(%[s]), %%ymm11, %%ymm11\n" AP_STB(DOFF, XB) WEIGHT(SOFF) "vaddps " #DOFF "(%[d]), %%ymm8, %%ymm8\n" "vaddps 32+" #DOFF "(%[d]), %%ymm10, %%ymm10\n" "vaddps 64+" #DOFF "(%[d]), %%ymm9, %%ymm9\n" "vaddps 96+" #DOFF "(%[d]), %%ymm11, %%ymm11\n" AP_STA(DOFF, XA) CHECK1(SOFF)
#define PFX0(SOFF) "cmpq $1,%[rcnt]\njbe 8f\n" "prefetcht0 2048+" #SOFF "(%[px0])\n" "prefetcht0 3072+" #SOFF "(%[px0])\n" "8:\n"
#define PF_N(SOFF) "cmpq $1,%[rcnt]\njbe 8f\n" "prefetcht0 2048+" #SOFF "(%[px2])\n" "prefetcht0 3072+" #SOFF "(%[px2])\n" "8:\n"
#define INIT_ROWS "vpxor %%xmm5,%%xmm5,%%xmm5\nvpxor %%xmm7,%%xmm7,%%xmm7\nvpxor %%xmm14,%%xmm14,%%xmm14\nvpxor %%xmm15,%%xmm15,%%xmm15\n"
#define GEND "vpmaxud %%ymm5,%%ymm7,%%ymm8\nvpmaxud %%ymm14,%%ymm15,%%ymm9\nvpmaxud %%ymm8,%%ymm9,%%ymm8\nvpminud %%ymm8,%%ymm6,%%ymm6\nvpmaxud %[ar],%%ymm8,%%ymm8\nvmovdqa %%ymm8,%[ar]\nvpminud %%ymm5,%%ymm7,%%ymm8\nvpminud %%ymm14,%%ymm15,%%ymm9\nvpminud %%ymm8,%%ymm9,%%ymm8\nvpminud %[sparse],%%ymm8,%%ymm8\nvmovdqa %%ymm8,%[sparse]\n"
#define GEND2 "vpmaxud %%ymm5,%%ymm7,%%ymm8\nvpmaxud %%ymm14,%%ymm15,%%ymm9\nvpmaxud %%ymm8,%%ymm9,%%ymm8\nvpminud %[al],%%ymm8,%%ymm9\nvmovdqa %%ymm9,%[al]\nvpmaxud %[ar],%%ymm8,%%ymm8\nvmovdqa %%ymm8,%[ar]\nvpminud %%ymm5,%%ymm7,%%ymm8\nvpminud %%ymm14,%%ymm15,%%ymm9\nvpminud %%ymm8,%%ymm9,%%ymm8\nvpminud %[sparse],%%ymm8,%%ymm8\nvmovdqa %%ymm8,%[sparse]\n" "vextractf128 $1,%%ymm4,%%xmm8\nvextractf128 $1,%%ymm6,%%xmm9\nvaddps %%xmm4,%%xmm8,%%xmm8\nvaddps %%xmm6,%%xmm9,%%xmm9\nvhaddps %%xmm9,%%xmm8,%%xmm8\nvhaddps %%xmm8,%%xmm8,%%xmm8\nvpermilps $0xb1,%%xmm8,%%xmm9\nvmaxps %%xmm9,%%xmm8,%%xmm8\nvmaxss %[s2],%%xmm8,%%xmm8\nvmovss %%xmm8,%[s2]\n"
#define BEGIN2 "vxorps %%xmm4,%%xmm4,%%xmm4\nvxorps %%xmm6,%%xmm6,%%xmm6\n"
#define GOUT "vpmaxud %[ad],%%ymm4,%%ymm4\nvmovdqa %%ymm4,%[ad]\nvpminud %[al],%%ymm6,%%ymm6\nvmovdqa %%ymm6,%[al]\n"
#define TAILCHK "vpmaxud %%ymm5,%%ymm14,%%ymm8\nvpmaxud %%ymm7,%%ymm15,%%ymm9\nvpminud %%ymm8,%%ymm9,%%ymm8\nvpminud %[sparse],%%ymm8,%%ymm8\nvmovdqa %%ymm8,%[sparse]\n"
#define APSEQ(STEP,PF,PG) PF(0) STEP(0, 0, 0, 2) PG(0) STEP(32, 128, 1, 3) PF(64) STEP(64, 256, 0, 2) PG(64) STEP(96, 384, 1, 3) PF(128) STEP(128, 512, 0, 2) PG(128) STEP(160, 640, 1, 3) PF(192) STEP(192, 768, 0, 2) PG(192) STEP(224, 896, 1, 3)
#define APROT(STEP,PF,PG) PF(0) STEP(128, 512, 0, 2) PG(0) STEP(160, 640, 1, 3) PF(64) STEP(192, 768, 0, 2) PG(64) STEP(224, 896, 1, 3) TAILCHK PF(128) STEP(0, 0, 0, 2) PG(128) STEP(32, 128, 1, 3) PF(192) STEP(64, 256, 0, 2) PG(192) STEP(96, 384, 1, 3)
#define DEF_AP(NAME, ORDER, STEP, PF, PG, XI, XT, BEGIN, FIN, END) static __attribute__((noinline, aligned(32))) void NAME(const float * restrict x, const float * restrict y) { const float *px2 = x, *px0 = px2 + 64, *py2 = y, *py0 = py2 + 64; float *d = SCR256.s.a12pack, *s = A_str2, *pxi = XI, *px12 = XT; unsigned long rcnt = H / 2; __asm__ __volatile__("vpxor %%xmm4, %%xmm4, %%xmm4\n" "vpxor %%xmm5, %%xmm5, %%xmm5\n" "vpcmpeqd %%ymm6, %%ymm6, %%ymm6\n" "vpxor %%xmm7, %%xmm7, %%xmm7\n" ".p2align 4\n" "1:\n" "vxorps %%xmm0, %%xmm0, %%xmm0\n" "vxorps %%xmm1, %%xmm1, %%xmm1\n" "vxorps %%xmm2, %%xmm2, %%xmm2\n" "vxorps %%xmm3, %%xmm3, %%xmm3\n" INIT_ROWS BEGIN ORDER(STEP,PF,PG) XI_TWINS "addq $2048, %[px0]\n" "addq $2048, %[px2]\n" "addq $2048, %[py0]\n" "addq $2048, %[py2]\n" "addq $1024, %[s]\n" "addq $1024, %[d]\n" "addq $8, %[pxi]\n" "addq $8, %[px12]\n" FIN "decq %[rcnt]\n" "jnz 1b\n" END : [px0]"+&r"(px0), [px2]"+&r"(px2), [py0]"+&r"(py0), [py2]"+&r"(py2), [s]"+&r"(s), [d]"+&r"(d), [pxi]"+&r"(pxi), [px12]"+&r"(px12), [rcnt]"+&r"(rcnt), [ar]"+m"(GR.ar), [al]"+m"(GR.al), [ad]"+m"(GR.ad), [sparse]"+m"(GR.sparse),[s2]"+m"(GR.s2) : [gp]"r"(&GR.tmp1) : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); }
DEF_AP(prep_ap1, APROT, AP1_STEP, PFXY, PFYY, SCR256.s.x7, SCR256.s.x1,"",GEND,GOUT)
DEF_AP(prep_ap2, APSEQ, AP2_STEP, PFX0, PF_N, xi, SCR256.s.x5,BEGIN2,GEND2,"")
/* ---- Fused row-pair 0 B packing + computation + direct register epilogue ---- */
#define FK_LD_RAW(O, X, D, R) "vmovups " #O "(%[" #X "]), %%ymm" #R "\n"
#define FK_LD_ODD(O, X, D, R) "vmovups " #O "(%[" #X "],%[step]), %%ymm" #R "\n"
#define FK_ST(D, R) "vmovaps %%ymm" #R ", " #D "(%[d])\n"
#define FK_COPY(O, X, D, R) FK_LD_RAW(O, X, D, R) FK_ST(D, R)
#define FK_COPY1(O, X, D, R) FK_LD_ODD(O, X, D, R) FK_ST(D, R)
#define FK_XMO(O, X, D, R) FK_LD_RAW(O, X, D, R) "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n" FK_ST(D, R)
#define FK_XMO1(O, X, D, R) FK_LD_ODD(O, X, D, R) "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n" FK_ST(D, R)
#define FK_EPI_STC(R, O) "vmovups %%ymm" #R ", " #O "(%[c])\n"
#define FK_EPI_ADDC(R, O) "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n"
#define FK_EPI_STD(R, O) "vmovups %%ymm" #R ", " #O "(%[cout])\n"
#define FK_EPI_NTD(R, O) "vmovntps %%ymm" #R ", " #O "(%[cout])\n"
#define FK_SCR(E) E(0,0) E(1,32) E(2,64) E(3,96) E(4,128) E(5,160) E(6,192) E(7,224)
#define FK_DST(E) E(0,0) E(1,32) E(2,64) E(3,96) E(4,1024) E(5,1056) E(6,1088) E(7,1120)
/* Two lanes at a time: U2 from memory, then U3, U4 and C22 = U3 + P5. */
#define FK_P6_DUO(R, O, D, S, P, F, ST) "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n" "vmovaps " #O "+136704(%[c]), %%ymm15\n" "vaddps " #P "(%[c]), %%ymm" #S ", %%ymm" #S "\n" "vmovaps " #P "+136704(%[c]), %%ymm13\n" "vaddps " #O "+68352(%[c]), %%ymm" #R ", %%ymm14\n" "vaddps " #P "+68352(%[c]), %%ymm" #S ", %%ymm12\n" "vaddps %%ymm" #R ", %%ymm15, %%ymm" #R "\n" "vaddps %%ymm" #S ", %%ymm13, %%ymm" #S "\n" "vaddps %%ymm14, %%ymm15, %%ymm15\n" "vaddps %%ymm12, %%ymm13, %%ymm13\n" "vmovaps %%ymm14, " #O "+68352(%[c])\n" "vmovaps %%ymm12, " #P "+68352(%[c])\n" ST " %%ymm15, " #D "(%[cout])\n" ST " %%ymm13, " #F "(%[cout])\n" "vmovaps %%ymm" #R ", " #O "+136704(%[c])\n" "vmovaps %%ymm" #S ", " #P "+136704(%[c])\n"
#define FK_EPI_P6(ST) FK_P6_DUO(0, 0, 0, 1, 32, 32, ST) FK_P6_DUO(4, 128, 1024, 5, 160, 1056, ST) FK_P6_DUO(2, 64, 64, 3, 96, 96, ST) FK_P6_DUO(6, 192, 1088, 7, 224, 1120, ST)
#define FK_BASE (64*256)
#define FK_NEXT "addq $2048, %[xp]\n" "addq $2048, %[xs]\n"
#define HS "cmpl $2,%k[gc]\njbe 8f\n"
#define HE "8:\n"
#define FK_P0 HS "prefetcht0 2048(%[xs])\n" "prefetcht0 2112(%[xs])\n" "prefetcht0 3072(%[xs])\n" "prefetcht0 3136(%[xs])\n" HE 
#define FK_P1 
#define FK_P2 HS "prefetcht0 2048(%[xp])\n" "prefetcht0 2112(%[xp])\n" "prefetcht0 3072(%[xp])\n" "prefetcht0 3136(%[xp])\n" HE 
#define FK_P3 
#define GF(x, r, s) "vfmadd231ps %%ymm12, %%ymm" #x ", %%ymm" #r "\n" "vfmadd231ps %%ymm13, %%ymm" #x ", %%ymm" #s "\n"
#define GM(x, o, n) "vfnmadd231ps " #o "(%[d]), %%ymm" #x ", %%ymm" #n "\n"
#define STEPS(HEAD,MID,RIGHT,SHIFT, EV, OD) HEAD "vbroadcastss 0(%[ap]), %%ymm12\n" "vbroadcastss 32(%[ap]), %%ymm13\n" EV(0, xp, 0, 14) EV(32, xp, 32, 15) GF(14,0,4) GF(15,1,5) EV(64, xp, 64, 14) EV(RIGHT, xp, 96, 15) GF(14,2,6) GF(15,3,7) FK_P1 "vbroadcastss " #SHIFT "+64(%[ap]), %%ymm12\n" "vbroadcastss " #SHIFT "+96(%[ap]), %%ymm13\n" EV(0, xs, 128, 14) EV(32, xs, 192, 15) GF(14,0,4) GF(15,1,5) EV(64, xs, 384, 14) EV(RIGHT, xs, 448, 15) GF(14,2,6) GF(15,3,7) MID "vbroadcastss " #SHIFT "+68(%[ap]), %%ymm12\n" "vbroadcastss " #SHIFT "+100(%[ap]), %%ymm13\n" OD(0, xs, 160, 14) OD(32, xs, 224, 15) GM(14,128,8) GF(14,0,4) GM(15,192,9) GF(15,1,5) OD(64, xs, 416, 14) OD(RIGHT, xs, 480, 15) GM(14,384,10) GF(14,2,6) GM(15,448,11) GF(15,3,7) FK_P3 "vbroadcastss 4(%[ap]), %%ymm12\n" "vbroadcastss 36(%[ap]), %%ymm13\n" OD(0, xp, 256, 14) OD(32, xp, 288, 15) GF(14,0,4) GF(15,1,5) OD(64, xp, 320, 14) OD(RIGHT, xp, 352, 15) GF(14,2,6) GF(15,3,7) "addq $512, %[d]\n"
#define FK_STEP(S,E,O) STEPS(FK_P0,FK_P2,96,S,E,O)
#define EMIT_FK(BODY,NAME, EV, OD, EPI, ATTR) static __attribute__((noinline, ATTR, aligned(32))) void NAME( const float *src, float *dst, float *bias, float *c_scr, float *c_out, const float *ap) { const float *xs = src, *xp = src + FK_BASE; float *d = dst; unsigned long gc = 32; __asm__ __volatile__( "vxorps %%xmm0, %%xmm0, %%xmm0\n" "vxorps %%xmm1, %%xmm1, %%xmm1\n" "vxorps %%xmm2, %%xmm2, %%xmm2\n" "vxorps %%xmm3, %%xmm3, %%xmm3\n" "vxorps %%xmm4, %%xmm4, %%xmm4\n" "vxorps %%xmm5, %%xmm5, %%xmm5\n" "vxorps %%xmm6, %%xmm6, %%xmm6\n" "vxorps %%xmm7, %%xmm7, %%xmm7\n" "vxorps %%xmm8, %%xmm8, %%xmm8\n" "vxorps %%xmm9, %%xmm9, %%xmm9\n" "vxorps %%xmm10, %%xmm10, %%xmm10\n" "vxorps %%xmm11, %%xmm11, %%xmm11\n" ".p2align 5\n" "1:\n" BODY(0, EV, OD) FK_NEXT "addq $8, %[ap]\n" "decl %k[gc]\n" "jz 3f\n" "testb $3, %b[gc]\n" "jnz 1b\n" "addq $96, %[ap]\n" "jmp 1b\n" "3:\n" "vmovaps %%ymm8, 0(%[bias])\n" "vmovaps %%ymm9, 32(%[bias])\n" "vmovaps %%ymm10, 64(%[bias])\n" "vmovaps %%ymm11, 96(%[bias])\n" EPI : [xp]"+&r"(xp), [xs]"+&r"(xs), [ap]"+&r"(ap), [d]"+&r"(d), [gc]"+&r"(gc) : [c]"r"(c_scr), [cout]"r"(c_out), [bias]"r"(bias), [step]"r"((ptrdiff_t)1024) : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); }
#define DEF_FK_FIRST(...) EMIT_FK(FK_STEP,__VA_ARGS__)
DEF_FK_FIRST(first_copy_acc, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_STD), section(".text.rot"))
DEF_FK_FIRST(first_copy_acc_nt, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_NTD), hot)
#define WR0 HS "prefetcht0 3072(%[xs])\n" "prefetcht0 3136(%[xs])\n" "prefetcht0 4096(%[xs])\n" "prefetcht0 4160(%[xs])\n" "prefetcht0 2656(%[xs])\n" "prefetcht0 3680(%[xs])\n" HE
#define WR2 HS "prefetcht0 3072(%[xp])\n" "prefetcht0 3136(%[xp])\n" "prefetcht0 4096(%[xp])\n" "prefetcht0 4160(%[xp])\n" "prefetcht0 2656(%[xp])\n" "prefetcht0 3680(%[xp])\n" HE
#define FK_STEPW(S,E,O) STEPS(WR0,WR2,-416,S,E,O)
#define DEF_FK_FIRSTW(...) EMIT_FK(FK_STEPW,__VA_ARGS__,section(".text.rot"))
#define FK_DSTW FK_EPI_NTD(0,0) FK_EPI_NTD(1,32) FK_EPI_STD(2,64) FK_EPI_STD(3,-416) FK_EPI_NTD(4,1024) FK_EPI_NTD(5,1056) FK_EPI_STD(6,1088) FK_EPI_STD(7,608)
#define FK_EPI_P6W FK_P6_DUO(0, 0, 0, 1, 32, 32, "vmovntps") FK_P6_DUO(4, 128, 1024, 5, 160, 1056, "vmovntps") FK_P6_DUO(2, 64, 64, 3, 96, -416, "vmovups") FK_P6_DUO(6, 192, 1088, 7, 224, 608, "vmovups")
DEF_FK_FIRSTW(first_copy_acc_w, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DSTW)
/* guard statistics of the raw B values just loaded into ymm14: group maximum (doubled bits) in ymm15; after each 16-row group
 * it goes into the running maximum br and the running minimum bl (per lane), the same values gr_braw read back from the panel */
#define GB14 "vpaddd %%ymm14, %%ymm14, %%ymm14\n" "vpmaxud %%ymm14, %%ymm15, %%ymm15\n"
#define GBFOLD "vpmaxud %[br], %%ymm15, %%ymm14\n" "vmovdqa %%ymm14, %[br]\n" "vpminud %[bl], %%ymm15, %%ymm14\n" "vmovdqa %%ymm14, %[bl]\n" "vpxor %%xmm15, %%xmm15, %%xmm15\n"
#define STEPSG(HEAD,MID,RIGHT,SHIFT, EV, OD) HEAD "vbroadcastss 0(%[ap]), %%ymm12\n" "vbroadcastss 32(%[ap]), %%ymm13\n" EV(0, xp, 0, 14) GF(14,0,4) GB14 EV(32, xp, 32, 14) GF(14,1,5) GB14 EV(64, xp, 64, 14) GF(14,2,6) GB14 EV(RIGHT, xp, 96, 14) GF(14,3,7) GB14 FK_P1 "vbroadcastss " #SHIFT "+64(%[ap]), %%ymm12\n" "vbroadcastss " #SHIFT "+96(%[ap]), %%ymm13\n" EV(0, xs, 128, 14) GF(14,0,4) GB14 EV(32, xs, 192, 14) GF(14,1,5) GB14 EV(64, xs, 384, 14) GF(14,2,6) GB14 EV(RIGHT, xs, 448, 14) GF(14,3,7) GB14 MID "vbroadcastss " #SHIFT "+68(%[ap]), %%ymm12\n" "vbroadcastss " #SHIFT "+100(%[ap]), %%ymm13\n" OD(0, xs, 160, 14) GM(14,128,8) GF(14,0,4) GB14 OD(32, xs, 224, 14) GM(14,192,9) GF(14,1,5) GB14 OD(64, xs, 416, 14) GM(14,384,10) GF(14,2,6) GB14 OD(RIGHT, xs, 480, 14) GM(14,448,11) GF(14,3,7) GB14 FK_P3 "vbroadcastss 4(%[ap]), %%ymm12\n" "vbroadcastss 36(%[ap]), %%ymm13\n" OD(0, xp, 256, 14) GF(14,0,4) GB14 OD(32, xp, 288, 14) GF(14,1,5) GB14 OD(64, xp, 320, 14) GF(14,2,6) GB14 OD(RIGHT, xp, 352, 14) GF(14,3,7) GB14 "addq $512, %[d]\n"
#define FK_STEPG(S,E,O) STEPSG(FK_P0,FK_P2,96,S,E,O)
#define FK_STEPWG(S,E,O) STEPSG(WR0,WR2,-416,S,E,O)
#define EMIT_FKG(BODY,NAME, EV, OD, EPI, ATTR) static __attribute__((noinline, ATTR, aligned(32))) void NAME( const float *src, float *dst, float *bias, float *c_scr, float *c_out, const float *ap) { const float *xs = src, *xp = src + FK_BASE; float *d = dst; unsigned long gc = 32; __asm__ __volatile__( "vxorps %%xmm0, %%xmm0, %%xmm0\n" "vxorps %%xmm1, %%xmm1, %%xmm1\n" "vxorps %%xmm2, %%xmm2, %%xmm2\n" "vxorps %%xmm3, %%xmm3, %%xmm3\n" "vxorps %%xmm4, %%xmm4, %%xmm4\n" "vxorps %%xmm5, %%xmm5, %%xmm5\n" "vxorps %%xmm6, %%xmm6, %%xmm6\n" "vxorps %%xmm7, %%xmm7, %%xmm7\n" "vxorps %%xmm8, %%xmm8, %%xmm8\n" "vxorps %%xmm9, %%xmm9, %%xmm9\n" "vxorps %%xmm10, %%xmm10, %%xmm10\n" "vxorps %%xmm11, %%xmm11, %%xmm11\n" "vpxor %%xmm15, %%xmm15, %%xmm15\n" ".p2align 5\n" "1:\n" BODY(0, EV, OD) FK_NEXT "addq $8, %[ap]\n" "decl %k[gc]\n" "jz 3f\n" "testb $3, %b[gc]\n" "jnz 1b\n" GBFOLD "addq $96, %[ap]\n" "jmp 1b\n" "3:\n" GBFOLD  "vmovaps %%ymm8, 0(%[bias])\n" "vmovaps %%ymm9, 32(%[bias])\n" "vmovaps %%ymm10, 64(%[bias])\n" "vmovaps %%ymm11, 96(%[bias])\n" EPI : [br]"+m"(GR.br), [bl]"+m"(GR.bl), [xp]"+&r"(xp), [xs]"+&r"(xs), [ap]"+&r"(ap), [d]"+&r"(d), [gc]"+&r"(gc) : [c]"r"(c_scr), [cout]"r"(c_out), [bias]"r"(bias), [step]"r"((ptrdiff_t)1024) : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); }
#define DEF_FK_FIRSTG(...) EMIT_FKG(FK_STEPG,__VA_ARGS__)
#define DEF_FK_FIRSTWG(...) EMIT_FKG(FK_STEPWG,__VA_ARGS__,section(".text.rot"))
DEF_FK_FIRSTG(first_copy_store, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_STC), hot)
DEF_FK_FIRSTG(first_copy_acc_g, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_STD), section(".text.rot"))
DEF_FK_FIRSTG(first_copy_acc_nt_g, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_NTD), hot)
DEF_FK_FIRSTWG(first_copy_store_w, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_STC))
DEF_FK_FIRSTWG(first_copy_acc_w_g, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DSTW)
#undef GM
#undef GF
#undef GB14
#define GB14
#define ER0 "%%ymm8"
#define ER1 "%%ymm9"
#define ER2 "%%ymm10"
#define ER3 "%%ymm11"
#define GF(x,r,s) "vfmadd231ps %%ymm12,%%ymm14,%%ymm" #r "\nvfmadd231ps %%ymm13,%%ymm14,%%ymm" #s "\nvfmadd231ps %%ymm14,%%ymm14," ER##r "\n"
#define GM(x,o,n) "vmovaps " #n "*32-128(%[bias]),%%ymm15\nvfnmadd231ps " #o "(%[d]),%%ymm14,%%ymm15\nvmovaps %%ymm15," #n "*32-128(%[bias])\n"
#define DOUBLE2 "cmpl $25,%k[gc]\nje 7f\ncmpl $17,%k[gc]\njne 9f\n7:\nvaddps %%ymm8,%%ymm8,%%ymm8\nvaddps %%ymm9,%%ymm9,%%ymm9\nvaddps %%ymm10,%%ymm10,%%ymm10\nvaddps %%ymm11,%%ymm11,%%ymm11\n9:\n"
#define F2(S,E,O) FK_STEPG(S,E,O) DOUBLE2
#define F2W(S,E,O) FK_STEPWG(S,E,O) DOUBLE2
EMIT_FK(F2,first_xmo_p6, FK_XMO, FK_XMO1, FK_EPI_P6("vmovups"), section(".text.rot"))
EMIT_FK(F2,first_xmo_p6_nt, FK_XMO, FK_XMO1, FK_EPI_P6("vmovntps"), hot)
EMIT_FK(F2W,first_xmo_p6_w, FK_XMO, FK_XMO1, FK_EPI_P6W,section(".text.rot"))
#undef GM
#undef GF
#undef GB14
#define GM(x, o, n) "vfnmadd231ps " #o "(%[d]), %%ymm" #x ", %%ymm" #n "\n"
#define GF(x, r, s) "vfmadd231ps %%ymm12, %%ymm" #x ", %%ymm" #r "\n" "vfmadd231ps %%ymm13, %%ymm" #x ", %%ymm" #s "\n"
#define GB14 "vpaddd %%ymm14, %%ymm14, %%ymm14\n" "vpmaxud %%ymm14, %%ymm15, %%ymm15\n"
#undef FK_P0
#define FK_P0
#undef FK_P1
#define FK_P1
#undef FK_P2
#define FK_P2
#undef FK_P3
#define FK_P3
#undef FK_BASE
#define FK_BASE 0
#undef FK_NEXT
#define FK_NEXT "addq $512, %[xp]\n"
#define B_SUB(O,X,D,R) "vmovaps " #D "(%[xp]), %%ymm" #R "\n" "vsubps " #D "(%[d]), %%ymm" #R ", %%ymm" #R "\n" FK_ST(D,R)
DEF_FK_FIRST(first_t4_nt,B_SUB,B_SUB,FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_NTD),hot)
DEF_FK_FIRST(first_t4,B_SUB,B_SUB,FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_STD),section(".text.rot"))
DEF_FK_FIRST(first_t4_w,B_SUB,B_SUB,FK_SCR(FK_EPI_ADDC) FK_DSTW,section(".text.rot"))
/* T3 = B22 - B12 -> Bp (n7), T1 = B12 - B11(Y) -> Y (n5), fused with P7 row-pair 0 -> t21 */
#define T31_C(O, X1, X2, DY, R0, R1) "vmovups " #O "(%[" #X1 "]), %%ymm14\n" "vmovups " #O "(%[" #X2 "]), %%ymm15\n" "vsubps %%ymm14, %%ymm15, %%ymm15\n" "vsubps " #DY "(%[y]), %%ymm14, %%ymm14\n" "vmovaps %%ymm15, " #DY "(%[d])\n" "vmovaps %%ymm14, " #DY "(%[y])\n" "vfmadd231ps %%ymm12, %%ymm15, %%ymm" #R0 "\n" "vfmadd231ps %%ymm13, %%ymm15, %%ymm" #R1 "\n"
/* T3 and T1 are formed as before; their largest magnitude (doubled bits) is kept in ymm11, whose column correction moves to memory */
#define T31_M2 "vpaddd %%ymm15, %%ymm15, %%ymm15\n" "vpaddd %%ymm14, %%ymm14, %%ymm14\n" "vpmaxud %%ymm15, %%ymm14, %%ymm14\n" "vpmaxud %%ymm14, %%ymm11, %%ymm11\n"
#define T31_CG(O, X1, X2, DY, R0, R1) T31_C(O, X1, X2, DY, R0, R1) T31_M2
#define T31_HEAD(O, X1, X2, DO) "vmovups " #O "(%[" #X1 "]), %%ymm14\n" "vmovups " #O "(%[" #X2 "]), %%ymm15\n" "vsubps %%ymm14, %%ymm15, %%ymm15\n" "vsubps " #DO "(%[y]), %%ymm14, %%ymm14\n" "vmovaps %%ymm15, " #DO "(%[d])\n" "vmovaps %%ymm14, " #DO "(%[y])\n"
#define T31_TAIL(DE, NB) "vpaddd %%ymm15, %%ymm15, %%ymm15\n" "vpmaxud %%ymm15, %%ymm11, %%ymm11\n" "vmovaps " #NB "(%[yb]), %%ymm15\n" "vfnmadd231ps " #DE "(%[y]), %%ymm14, %%ymm15\n" "vmovaps %%ymm15, " #NB "(%[yb])\n" "vpaddd %%ymm14, %%ymm14, %%ymm14\n" "vpmaxud %%ymm14, %%ymm11, %%ymm11\n"
#define T31_COG(O, X1, X2, DE, DO, NR, R0, R1, NB) T31_HEAD(O, X1, X2, DO) "vfnmadd231ps " #DE "(%[d]), %%ymm15, %%ymm" #NR "\n" "vfmadd231ps %%ymm12, %%ymm15, %%ymm" #R0 "\n" "vfmadd231ps %%ymm13, %%ymm15, %%ymm" #R1 "\n" T31_TAIL(DE, NB)
#define T31_COM(O, X1, X2, DE, DO, R0, R1, NB, B0) T31_HEAD(O, X1, X2, DO) "vfmadd231ps %%ymm12, %%ymm15, %%ymm" #R0 "\n" "vfmadd231ps %%ymm13, %%ymm15, %%ymm" #R1 "\n" "vmovaps 96(%[ne]), %%ymm12\n" "vfnmadd231ps " #DE "(%[d]), %%ymm15, %%ymm12\n" "vmovaps %%ymm12, 96(%[ne])\n" "vbroadcastss " #B0 "(%[ap]), %%ymm12\n" T31_TAIL(DE, NB)
#define DEF_T31_P7(NAME, C3E, C3O, ATTR) static __attribute__((noinline, ATTR, aligned(32))) void NAME( \
const float * restrict x, float * restrict y, float * restrict bias, float * restrict nr, float * restrict c_scr, const float * restrict ap) { \
const float *xs = x, *xs22 = xs + H * 256, *xp = x + 64 * 256, *xb22 = xp + H * 256; \
float *d = Bp; unsigned long gc = 32; \
__asm__ __volatile__( \
"vxorps %%xmm0, %%xmm0, %%xmm0\n" "vxorps %%xmm1, %%xmm1, %%xmm1\n" \
"vxorps %%xmm2, %%xmm2, %%xmm2\n" "vxorps %%xmm3, %%xmm3, %%xmm3\n" \
"vxorps %%xmm4, %%xmm4, %%xmm4\n" "vxorps %%xmm5, %%xmm5, %%xmm5\n" \
"vxorps %%xmm6, %%xmm6, %%xmm6\n" "vxorps %%xmm7, %%xmm7, %%xmm7\n" \
"vxorps %%xmm8, %%xmm8, %%xmm8\n" "vxorps %%xmm9, %%xmm9, %%xmm9\n" \
"vxorps %%xmm10, %%xmm10, %%xmm10\n" "vxorps %%xmm11, %%xmm11, %%xmm11\n" \
"vmovaps %%ymm0, 0(%[yb])\n" "vmovaps %%ymm0, 32(%[yb])\n" \
"vmovaps %%ymm0, 64(%[yb])\n" "vmovaps %%ymm0, 96(%[yb])\n" \
"vmovaps %%ymm0, 96(%[ne])\n" \
".p2align 5\n" "1:\n" \
HS "prefetcht0 2048(%[xs22])\n""prefetcht0 2048(%[xb22])\n""prefetcht0 2048(%[xs])\n""prefetcht0 2048(%[xp])\n"  HE \
"vbroadcastss 0(%[ap]), %%ymm12\n" "vbroadcastss 32(%[ap]), %%ymm13\n" \
T31_CG(0, xp, xb22, 0, 0, 4) T31_CG(32, xp, xb22, 32, 1, 5) T31_CG(64, xp, xb22, 64, 2, 6) T31_CG(C3E, xp, xb22, 96, 3, 7) \
HS "prefetcht0 2112(%[xs22])\n""prefetcht0 2112(%[xb22])\n""prefetcht0 2112(%[xs])\n""prefetcht0 2112(%[xp])\n"  HE \
"vbroadcastss 64(%[ap]), %%ymm12\n" "vbroadcastss 96(%[ap]), %%ymm13\n" \
T31_CG(0, xs, xs22, 128, 0, 4) T31_CG(32, xs, xs22, 192, 1, 5) T31_CG(64, xs, xs22, 384, 2, 6) T31_CG(C3E, xs, xs22, 448, 3, 7) \
HS "prefetcht0 3072(%[xs22])\n""prefetcht0 3072(%[xb22])\n""prefetcht0 3072(%[xs])\n""prefetcht0 3072(%[xp])\n"  HE \
"vbroadcastss 68(%[ap]), %%ymm12\n" "vbroadcastss 100(%[ap]), %%ymm13\n" \
T31_COG(1024, xs, xs22, 128, 160, 8, 0, 4, 0) T31_COG(1056, xs, xs22, 192, 224, 9, 1, 5, 32) T31_COG(1088, xs, xs22, 384, 416, 10, 2, 6, 64) T31_COM(C3O, xs, xs22, 448, 480, 3, 7, 96, 68) \
HS "prefetcht0 3136(%[xs22])\n""prefetcht0 3136(%[xb22])\n""prefetcht0 3136(%[xs])\n""prefetcht0 3136(%[xp])\n"  HE \
"vbroadcastss 4(%[ap]), %%ymm12\n" "vbroadcastss 36(%[ap]), %%ymm13\n" \
T31_CG(1024, xp, xb22, 256, 0, 4) T31_CG(1056, xp, xb22, 288, 1, 5) T31_CG(1088, xp, xb22, 320, 2, 6) T31_CG(C3O, xp, xb22, 352, 3, 7) \
"addq $512, %[d]\n" "addq $512, %[y]\n" \
"addq $2048, %[xp]\n" "addq $2048, %[xb22]\n" "addq $2048, %[xs]\n" "addq $2048, %[xs22]\n" \
"addq $8, %[ap]\n" "decl %k[gc]\n" "testb $3, %b[gc]\n" "jnz 1b\n" \
\
"addq $96, %[ap]\n" "testl %k[gc], %k[gc]\n" "jnz 1b\n" \
"vmovaps %%ymm8, 0(%[ne])\n" "vmovaps %%ymm9, 32(%[ne])\n" \
"vmovaps %%ymm10, 64(%[ne])\n" "vpmaxud %[bd], %%ymm11, %%ymm11\n" "vmovdqa %%ymm11, %[bd]\n" \
"vmovaps %%ymm0, 0(%[c])\n" "vmovaps %%ymm1, 32(%[c])\n" \
"vmovaps %%ymm2, 64(%[c])\n" "vmovaps %%ymm3, 96(%[c])\n" \
"vmovaps %%ymm4, 128(%[c])\n" "vmovaps %%ymm5, 160(%[c])\n" \
"vmovaps %%ymm6, 192(%[c])\n" "vmovaps %%ymm7, 224(%[c])\n" \
: [bd]"+m"(GR.bd), [xp]"+&r"(xp), [xb22]"+&r"(xb22), [xs]"+&r"(xs), [xs22]"+&r"(xs22), [d]"+&r"(d), [y]"+&r"(y), [ap]"+&r"(ap), [gc]"+&r"(gc) \
: [ne]"r"(nr), [yb]"r"(bias), [c]"r"(c_scr) \
: "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7","ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory"); \
}
DEF_T31_P7(first_t31_p7, 96, 1120, section(".text"))
DEF_T31_P7(first_t31_p7_w, -416, 608, section(".text.rot"))
/* 2x32 tiles of tcb_dna #27957 (MIT): the last group of a tile is merged with the change to the next tile.
* Here the accumulating loops write to the caller's C. */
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
#define O(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define M(d,a,b) "vmulps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Xd(d,o) "{disp32} vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define N3(d,o) "{vex3} vmovaps " #o "(%rsi),%ymm" #d "\n"
#define Qd(d,o) "{disp32} vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define Gs(V,W,Y) L3(4,V-192)L3(5,V-160)A(6,1,4)A(7,3,5)A(5,0,5)A(4,2,4)F(12,5,6)F(8,4,7)L(5,V-128)Lb(4,V-96)A3(6,3,4)A3(7,2,5)F(9,7,6)K(7,W+0)K(6,W+32)A3(4,0,4)A(5,1,5)F(13,5,4)L(4,V-256)F(14,4,6)F(10,4,7)L3(5,V-224)F(15,5,6)F(11,5,7)L3(4,V-288)L(5,V-320)F(8,5,7)F(12,5,6)F(13,4,6)F(9,4,7)Lb(7,V+96)A3(5,0,7)A3(4,3,7)L(6,V+64)A(7,2,6)A(6,1,6)F(10,7,4)F(14,6,5)L3(4,V+160)L(5,V+128)A3(2,2,5)A(3,3,4)K(6,W+36)Lb(7,V-64)A3(0,0,4)A(1,1,5)F(11,3,2)F(15,1,0)Lb(0,V-32)K(2,W+4)K(3,Y+64)L(4,V+32)F(9,2,0)F(8,2,7)F(12,7,6)F(13,0,6)K(1,Y+100)K(0,Y+96)Ld(5,V+0)F(10,5,2)F(14,5,6)F(11,4,2)F(15,4,6)K(2,Y+68)
#define Ga(V,W,Y) L3(6,V-192)L(5,V-160)A(4,1,6)A3(7,0,5)A(5,2,5)A(6,3,6)F(12,5,4)F(8,6,7)L(5,V-128)Lb(4,V-96)A3(6,0,4)A3(7,3,5)F(9,6,7)K(7,W+0)K(6,W+32)A3(4,2,4)A(5,1,5)F(13,5,4)L(4,V-256)F(14,4,6)F(10,4,7)L3(5,V-224)F(15,5,6)F(11,5,7)L3(4,V-288)L(5,V-320)F(8,5,7)F(12,5,6)F(13,6,4)F(9,4,7)Lb(7,V+96)A3(5,2,7)A3(6,0,7)L(7,V+64)A(4,3,7)A(7,1,7)F(10,4,6)F(14,7,5)L(4,V+160)L(5,V+128)A3(3,3,5)A3(2,2,4)A(0,0,4)K(6,W+36)Lb(7,V-64)A3(1,1,5)F(11,0,3)F(15,1,2)Lb(2,V-32)K(3,W+4)K(0,Y+64)L(4,V+32)F(9,3,2)F(8,3,7)F(12,7,6)F(13,2,6)K(1,Y+100)K(2,Y+96)Ld(5,V+0)F(10,5,3)F(14,5,6)F(11,4,3)F(15,4,6)K(3,Y+68)
#define Gz(V,W,Y) L3(4,V-192)L3(5,V-160)A3(6,3,4)A(7,0,4)A(4,1,5)A(5,2,5)F(12,4,7)F(8,5,6)L(7,V-128)L3(4,V-96)A(5,3,7)A(6,2,4)F(9,6,5)K(6,W+0)K(5,W+32)A3(7,0,7)A3(4,1,4)F(13,4,7)L(7,V-256)F(14,7,5)F(10,7,6)L(4,V-224)F(11,6,4)F(15,5,4)L3(7,V-320)L(4,V-288)F(12,7,5)F(8,7,6)F(13,5,4)F(9,6,4)L(5,V+64)Lb(6,V+96)A3(4,1,6)A(6,2,6)A3(7,0,5)A(5,3,5)F(14,7,4)F(10,5,6)L(7,V+128)L(5,V+160)A(4,0,7)A(2,5,2)A(1,1,5)L3(5,V-64)K(0,Y+100)A3(3,3,7)F(15,1,4)F(11,3,2)L(2,V-32)L3(3,V+0)K(1,Y+96)K(4,W+36)Kd(6,W+4)F(12,5,4)F(8,6,5)F(9,6,2)F(13,4,2)F(14,4,3)F(10,3,6)L3(2,V+32)F(15,2,4)F(11,2,6)K(3,Y+68)K(2,Y+64)
__asm__(".text\n"
".p2align 7\np128_store:\n"
"add $320,%rdi\n""mov 8(%rsp),%r10\n""mov 16(%rsp),%r11\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 52,1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gs(0,0,8)"4:\n"Gs(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gs(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 5,1,0x90\n3:\n"L(4,1344)L(7,1376)"prefetcht1 (%r10)\n"A3(5,2,4)A3(6,3,7)A(4,1,4)F(8,5,6)A3(7,7,0)"prefetchw 256(%rdx)\n"Lb(5,1408)L3(6,1440)F(12,4,7)A3(4,2,5)A(7,3,6)F(9,7,4)Kd(4,24)A(6,0,6)K(7,56)A3(5,1,5)F(13,6,5)L3(6,1280)F(10,6,4)F(14,6,7)L(6,1312)F(11,6,4)F(15,6,7)L3(6,1216)L3(5,1248)F(8,6,4)F(12,6,7)F(13,7,5)F(9,5,4)L(4,1600)L(5,1632)A(6,4,1)A3(4,2,4)A(7,3,5)A(5,0,5)F(14,5,6)"prefetcht1 (%r10,%r11)\n"L(5,1664)A3(1,1,5)L(6,1696)A(3,3,6)A3(0,0,6)Kd(6,28)A(2,2,5)F(10,7,4)F(15,0,1)F(11,2,3)L(1,1472)K(4,60)Ld(5,1504)F(8,1,6)"prefetchw 384(%rdx)\n""lea (%r10,%r11,2),%r10\n"L3(3,1568)K(0,224)F(12,4,1)L(7,1536)F(13,4,5)F(9,5,6)F(10,7,6)K(1,228)F(15,3,4)F(11,3,6)Kd(3,192)F(14,7,4)K(2,196)L(4,-14528)L(5,-14496)"add $-14336,%rdi\n"S(8,0)A3(6,3,5)A3(7,2,4)A(5,0,5)M(8,7,6)"add $128,%rcx\n"A(4,1,4)Lb(6,-128)L(7,-96)S(12,128)"add $256,%rdx\n"M(12,4,5)A(5,3,7)S(9,-224)A(4,6,2)M(9,5,4)"movl $8,%eax\n"Kd(4,0)K(5,32)A3(6,1,6)A(7,0,7)S(13,-96)M(13,6,7)L3(6,-256)S(11,-160)S(14,-64)S(10,-192)M(10,4,6)M(14,5,6)L3(6,-224)M(11,4,6)S3(15,-32)L(7,-288)M(15,5,6)L3(6,-320)F(8,6,4)F(12,6,5)F(13,7,5)F(9,7,4)L3(4,64)L(5,96)A(6,1,4)A3(4,2,4)A(7,3,5)A(5,0,5)F(14,5,6)L(5,128)L(6,160)A3(3,3,6)A3(0,6,0)Kd(6,4)A(2,2,5)A3(1,1,5)Ld(5,-32)F(10,4,7)F(15,0,1)F(11,2,3)L3(3,32)L(1,-64)K(4,36)K(0,104)F(8,6,1)F(12,1,4)L(7,0)F(13,4,5)F(10,7,6)K(1,108)K(2,76)F(14,7,4)F(15,4,3)F(9,5,6)F(11,3,6)Kd(3,72)"decl %r9d\njne 4b\nret\n"
);
#define ACC_CODE ".p2align 7\n" NM ":\n""add $320,%rdi\n""push %rbx\n""push %rbp\n""mov 24(%rsp),%rbx\n""mov 32(%rsp),%rbp\n""mov 40(%rsp),%r10\n"X(0,0)X(1,4)N(4,0)U(8,4,0) U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)".byte 0xe9\n.long 1f-.-4\n.fill 31,1,0xcc\n""1:\n" "movl $8,%eax\n"K(0,64)K(1,100)K(2,96)K(3,68)"2:\n" Ga(0,0,8)Ga(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Ga(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 12,1,0x90\n""3:\n"L3(4,1344)L3(5,1376)A3(7,3,4)A3(6,1,4)A(4,2,5)F(12,4,6)L(4,1408)L(6,1440)A(5,0,5)"prefetchw 256(%rdx)\n"F(8,7,5)"prefetchw 384(%rdx)\n"A(7,1,4)A3(4,3,4)A(5,2,6)F(13,5,7)L(5,1312)A(7,0,6)Kd(6,24)F(9,7,4)Pb(8,0)L3(4,1280)F(11,6,5)F(10,4,6)K(7,56)F(14,7,4)"prefetchw 320(%rdx)\n""prefetcht1 (%rbx)\n"F(15,7,5)L(5,1216)L3(4,1248)F(9,6,4)F(8,6,5)L3(6,1632)F(13,4,7)F(12,5,7)A(5,0,6)L3(4,1600)A(6,6,2)A3(7,1,4)A(4,3,4)F(10,4,5)F(14,7,6)L(7,1664)"prefetcht1 (%rbx,%rbp)\n"A(5,1,7)L3(4,1696)A3(6,3,7)L3(1,1504)A3(3,4,0)P3(12,128)A(0,2,4)P(13,160)L(2,1472)K(7,60)P(14,192)F(12,2,7)K(4,28)F(8,4,2)W(8,0)L3(2,1568)F(13,7,1)F(15,0,5)X(0,12)F(11,2,4)Nb(5,32)P(10,64)P3(9,32)F(9,4,1)N(1,0)W(9,32)W(12,1024)F(15,2,7)F(11,3,6)L3(6,1536)"lea (%rbx,%rbp,2),%rbx\n"Xd(2,8)W(13,1056)Nd(3,64)U(8,1,2)F(14,6,7)W(14,1088)F(10,6,4)U3(13,5,0)U(9,5,2)W(10,64)P3(11,96)P(15,224)"prefetchw 448(%rdx)\n"N(4,96)"add $-14336,%rdi\n"U(10,3,2)W(15,1120)U(12,1,0)U3(14,3,0)"add $256,%rdx\n"U(15,4,0)"add $128,%rcx\n""add $8,%r8\n"W(11,96)U3(11,4,2)"add $2048,%r10\n""decl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
#define MV "vmovntps"
#define NM "p128_acc_nt"
__asm__(".text\n" ACC_CODE);
#undef MV
#undef NM
#define MV "vmovups"
#define NM "p128_acc"
__asm__(".section .text.rot,\"ax\",@progbits\n" ACC_CODE ".text\n");
#undef MV
#undef NM
#define P6_CODE ".p2align 7\n" NM ":\n""add $320,%rdi\n""push %rbx\n""push %rbp\n""mov 24(%rsp),%rbx\n""mov 32(%rsp),%rbp\n""mov 40(%rsp),%r11\n"X(0,0)X(1,4)N(4,0)U(8,4,0) U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"lea 68352(%rdx),%r10\n"".byte 0xe9\n.long 1f-.-4\n.fill 60,1,0xcc\n""1:\n" "movl $8,%eax\n"K(0,100)K(1,96)K(2,64)K(3,68)"2:\n" Gz(0,0,8)Gz(512,8,16)Gz(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 1,1,0x90\n""3:\n"L3(4,1344)A(6,3,4)L(5,1376)A3(7,1,5)A3(5,2,5)F(8,5,6)A(4,0,4)F(12,4,7)L(4,1408)A(7,3,4)L3(5,1440)A(6,2,5)A(5,1,5)F(9,6,7)A3(4,0,4)L3(6,1280)Kd(7,24)F(13,4,5)F(10,7,6)Kd(4,56)L3(5,1216)F(14,4,6)L3(6,1312)F(12,5,4)F(8,5,7)L3(5,1248)F(15,6,4)F(9,5,7)F(11,7,6)L3(7,1600)F(13,5,4)L3(6,1632)A3(5,2,6)A3(4,3,7)A(6,1,6)F(10,4,5)A(5,0,7)L3(7,1696)F(14,6,5)Kd(6,28)K(4,60)A(5,1,7)A3(2,2,7)"prefetcht1 (%rbx)\n"L(7,1504)L3(1,1664)"prefetchw 256(%rdx)\n"A(3,3,1)F(11,3,2)L3(3,1472)L3(2,1536)A3(0,0,1)F(13,7,4)F(8,3,6)Pd(8,0)F(9,7,6)F(15,0,5)G(0,68352)F(12,3,4)F(14,2,4)G(7,68384)L3(5,1568)A(3,8,0)Qd(8,0)F(11,6,5)"prefetcht1 (%rbx,%rbp)\n"F(10,2,6)Pb(9,32)G(2,68512)P(12,128)G(6,68480)A(0,0,8)A(1,6,12)Td(8,0)Q(12,128)V(0,0)A3(0,9,7)Q(9,32)"prefetchw 256(%r10)\n"T(12,128)P(10,64)A(7,7,9)P(13,160)V(7,32)T(1,68480)P(11,96)A(1,6,12)G(7,68416)A(6,2,13)F(15,5,4)T(3,68352)A(4,7,10)"prefetchw 320(%rdx)\n"Q(10,64)P(15,224)T(0,68384)G(0,68544)G(5,68448)T(9,32)V(1,1024)Q(13,160)A(3,7,10)A(1,2,13)A(2,5,11)Q(11,96)V(1,1056)V(3,64)Nb(7,32)A(5,5,11)P3(14,192)"lea (%rbx,%rbp,2),%rbx\n"V(5,96)T(6,68512)X(6,12)T(4,68416)T(2,68448)N3(2,0)G(1,68576)A(3,0,14)T(13,160)X(5,8)A(4,1,15)U3(13,7,6)U(12,2,6)Q(15,224)T(15,224)T(11,96)"add $256,%rdx\n"U3(8,2,5)Q(14,192)T(4,68576)N(2,96)T(14,192)A(1,1,15)Td(10,64)U3(9,7,5)U(11,2,5)A(4,0,14)T(3,68544)"prefetchw 384(%r10)\n"Nd(3,64)U(10,3,5)U3(14,3,6)"add $256,%r10\n"U3(15,2,6)V(1,1120)V(4,1088)"add $-14336,%rdi\n""add $128,%rcx\n""add $2048,%r11\n""add $8,%r8\n""decl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
#define MV "vmovntps"
#define NM "p128_p6_nt"
__asm__(".text\n" P6_CODE);
#undef MV
#undef NM
#define MV "vmovups"
#define NM "p128_p6"
__asm__(".section .text.rot,\"ax\",@progbits\n" P6_CODE ".text\n");
#undef W
#undef V
#undef NM
#define MW_0 "vmovntps"
#define MW_32 MW_0
#define MW_64 "vmovups"
#define MW_1024 MW_0
#define MW_1056 MW_0
#define MW_1088 MW_64
#define MW_96 MW_64
#define MW_1120 MW_64
#define OW_0 "0"
#define OW_32 "32"
#define OW_64 "64"
#define OW_96 "-416"
#define OW_1024 "1024"
#define OW_1056 "1056"
#define OW_1088 "1088"
#define OW_1120 "608"
#define W(d,o) MW_##o " %ymm" #d "," OW_##o "(%r10)\n"
#define V(d,o) MW_##o " %ymm" #d "," OW_##o "(%r11)\n"
#define NM "p128_acc_w"
__asm__(".section .text.rot,\"ax\",@progbits\n" ACC_CODE ".text\n");
#undef NM
#define NM "p128_p6_w"
__asm__(".section .text.rot,\"ax\",@progbits\n" P6_CODE ".text\n");
#undef N
#undef O
#undef M
#undef K
#undef A
#undef P
#undef P3
#undef U3
void p128_storea(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long) __asm__("p128_store");
#define p128_store(B,N,C,NX,LD,I,P) p128_storea(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0)
void p128_acca(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_acc");
#define p128_acc(B,N,C,D,NX,LD,I,P) p128_acca(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_acc_nta(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_acc_nt");
#define p128_acc_nt(B,N,C,D,NX,LD,I,P) p128_acc_nta(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_acc_wa(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_acc_w");
#define p128_acc_w(B,N,C,D,NX,LD,I,P) p128_acc_wa(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6a(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_p6");
#define p128_p6(B,N,C,D,NX,LD,I,P) p128_p6a(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6_nta(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_p6_nt");
#define p128_p6_nt(B,N,C,D,NX,LD,I,P) p128_p6_nta(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
void p128_p6_wa(const float*,const float*,float*,const float*,const float*,unsigned long,const float*,long,float*) __asm__("p128_p6_w");
#define p128_p6_w(B,N,C,D,NX,LD,I,P) p128_p6_wa(B,N,(C)+64*(I),((P)?SCR256.s.a12pack:A_str2)+256*(I),((P)?SCR256.s.x12:xi)+2*(I),64-(I),(NX)?(const float*)(NX):(B),(NX)?(LD)*4L:0,(D)+512*(I))
/* SohaibAli9: P1, P7 and P5 are stored without their corrections c = ne - xi, as in kamenlevi's 512 leaf; the products that add to them carry the sums:
* P6 + c1 + c5 + c7, P3 - c7, P4 - c5, P2 + c1. Rows 0 and 1 are direct sums in P1, P6, P3 and P2, so there the raw rows of P7 and P5 are completed at once. */
static inline __attribute__((always_inline)) void v_add(float *d, const float *a, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(d + i, _mm256_add_ps(_mm256_load_ps(d + i), _mm256_load_ps(a + i))); }
static inline __attribute__((always_inline)) void v_sub(float *d, const float *a, int n) { for (int i = 0; i < n; i += 8) _mm256_store_ps(d + i, _mm256_sub_ps(_mm256_load_ps(d + i), _mm256_load_ps(a + i))); }
static inline __attribute__((always_inline)) void v_fix(float *c, const float *n, const float *x) { for (int r = 0; r < 2; ++r) { const V e = _mm256_broadcast_ss(x + r); _Pragma("GCC unroll 4") for (int i = 0; i < 32; i += 8) _mm256_store_ps(c + 32 * r + i, _mm256_add_ps(_mm256_load_ps(c + 32 * r + i), _mm256_sub_ps(_mm256_load_ps(n + i), e))); } }
#define FINISH(...) do { if (w && j == 96) p128_acc_w(__VA_ARGS__); else if (nt) p128_acc_nt(__VA_ARGS__); else p128_acc(__VA_ARGS__); } while (0)
static inline V mag(V x){return _mm256_and_ps(x,_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));}
static inline void defer(V x,V y,V z,int side){
 V t=mag(y)+mag(z);
 GR.deferred[side]=_mm256_max_ps(GR.deferred[side],_mm256_max_ps(mag(x)+t,1.25f*_mm256_max_ps(mag(y),mag(z))));
}
static inline void capture(V x,int axis) {
__m256i t=_mm256_castps_si256(x);
GR.seed[axis]=_mm256_max_epu32(GR.seed[axis],_mm256_add_epi32(t,t));
}
static inline __attribute__((always_inline)) void fold(float*d,const float*a,int n,int side,int plus) {
 __m256i *peak=(__m256i *)(SCR256.s.peak + side);
 __m256i p=*peak,q=p;
 for(int i=0;i<n;i+=16){
 V v=_mm256_load_ps(d+i),w=_mm256_load_ps(d+i+8);
 __m256i x=_mm256_castps_si256(v),y=_mm256_castps_si256(w);
 p=_mm256_max_epu32(p,_mm256_add_epi32(x,x));
 q=_mm256_max_epu32(q,_mm256_add_epi32(y,y));
 V r=_mm256_load_ps(a+i),t=_mm256_load_ps(a+i+8);
 V a0=plus?v+r:v-r,a1=plus?w+t:w-t;
 _mm256_store_ps(d+i,a0); _mm256_store_ps(d+i+8,a1);
 capture(a0,side/8);capture(a1,side/8);
 }
 _mm256_store_si256(peak,_mm256_max_epu32(p,q));
}
#define v_add_pkb(d,a) fold(d,a,32,8,1)
#define v_sub_pkb(d,a) fold(d,a,32,8,0)
#define v_add_pka(d,a) fold(d,a,H,0,1)
#define v_sub_pka(d,a) fold(d,a,H,0,0)
static inline uint32_t gr_top(__m256i v) {
__m128i h = _mm_max_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
h = _mm_max_epu32(h, _mm_shuffle_epi32(h, 0x4e)); return (uint32_t)_mm_cvtsi128_si32(_mm_max_epu32(h, _mm_shuffle_epi32(h, 0xb1)));
}
static inline uint32_t gr_low(__m256i v) {
__m128i h = _mm_min_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
h = _mm_min_epu32(h, _mm_shuffle_epi32(h, 0x4e)); return (uint32_t)_mm_cvtsi128_si32(_mm_min_epu32(h, _mm_shuffle_epi32(h, 0xb1)));
}
/* Check complete raw and transformed peaks, dispersion and the deferred corrections. */
static inline float from_bits(uint32_t i){float x;__builtin_memcpy(&x,&i,4);return x;}
static inline float vmax(V v){return from_bits(gr_top(_mm256_castps_si256(v)));}
static __attribute__((noinline)) int gr_ok(unsigned p, unsigned q) {
const uint32_t ar = gr_top(GR.ar), al = gr_low(GR.al), br = gr_top(GR.br), bl = gr_low(GR.bl);
uint32_t ax = gr_top(GR.ad), bx = gr_top(GR.bd);
if (ar > ax) ax = ar;
if (br > bx) bx = br;
if (!((ax - (89u << 24) <= (80u << 24)) & (bx - (89u << 24) <= (80u << 24)) & (ax - bx + (6u << 24) <= (12u << 24))
& (ax <= al + (2u << 24)) & (bx <= bl + (2u << 24)))) return 0;
float fa, fb, fp, fq; const uint32_t ha = ar >> 1, hb = br >> 1, hp = p >> 1, hq = q >> 1;
__builtin_memcpy(&fa, &ha, 4); __builtin_memcpy(&fb, &hb, 4); __builtin_memcpy(&fp, &hp, 4); __builtin_memcpy(&fq, &hq, 4);
float seed=from_bits(gr_top(GR.seed[0])>>1)+from_bits(gr_top(GR.seed[1])>>1);
/* A single large energy may meet a small one. Bound their sum as
   well as each side. This caps the product via arithmetic and geometric
   means without relying on absolute input ranges. */
float ea=GR.s2/(fa*fa),eb=vmax(GR.t2)/(fb*fb);
return GR.s1<=64*fa*fa && GR.s64<=78*fa*fa && ea<=496 && eb<=496 && ea+eb<=896 && ar<=gr_low(GR.sparse)+(3u<<24) && fa<=1.75f*fb && fb<=1.75f*fa &&
 fp<=48*fa*fa && fq<=40*fb*fb && seed<112*fa*fb &&
 vmax(GR.deferred[0])+vmax(GR.deferred[1])<56*fa*fb;
}
static __attribute__((noinline)) int even_peaks(void) {
__m256i u=_mm256_load_si256((const __m256i*)SCR256.s.peak);
__m256i v=_mm256_load_si256((const __m256i*)(SCR256.s.peak+8));
__m256i g=_mm256_max_epu32(_mm256_unpacklo_epi32(u,v),_mm256_unpackhi_epi32(u,v));
__m128i t=_mm_max_epu32(_mm256_castsi256_si128(g),_mm256_extracti128_si256(g,1));
t=_mm_max_epu32(t,_mm_shuffle_epi32(t,78));
unsigned p=(unsigned)_mm_cvtsi128_si32(t),q=(unsigned)_mm_extract_epi32(t,1);
return p-q+(4u<<24)<=(8u<<24) && gr_ok(p, q);
}
static inline __attribute__((always_inline)) void combined(float*n,int k){
 V m=_mm256_castsi256_ps(_mm256_srli_epi32(_mm256_load_si256((const __m256i*)(SCR256.s.peak+8)),1));
 for(int i=0;i<32;i+=8){
  V t=_mm256_load_ps(n+i),u=_mm256_load_ps(SCR256.s.n1[k]+i);
  V v=_mm256_load_ps(SCR256.s.n5[k]+i),w=_mm256_load_ps(SCR256.s.n7[k]+i);
  V s=((t+u)+v)+w;
  m=_mm256_max_ps(m,_mm256_max_ps(_mm256_max_ps(mag(t),mag(u)),_mm256_max_ps(mag(v),mag(w))));
  _mm256_store_ps(n+i,s);capture(s,1);defer(u,v,w,1);
 }
 _mm256_store_si256((__m256i*)(SCR256.s.peak+8),_mm256_slli_epi32(_mm256_castps_si256(m),1));
}
static __attribute__((noinline, noclone, aligned(64), optimize("O2"))) int wino256(
const float * restrict A, const float * restrict B, float * restrict C) {
const int h = H * 256;
float *t11 = SCR256.s.tmp, *t21 = t11 + RT / 4, *t22 = t21 + RT / 4;
const int w = ((uintptr_t)C & 63) == 32, nt = w || ((uintptr_t)C & 63) == 0;
if (w) { B += 8; C += 8; }
/* pair 1. P1 = A11 * B11 -> t11, then T1 = B12 - B11 (Y) and T3 = B22 - B12 (Bp) from the panel in L1, P7 = (A11 - A21) * T3 -> t21 */

float *x1 = SCR256.s.x1, *x5 = SCR256.s.x5, *x7 = SCR256.s.x7, *x12 = SCR256.s.x12;

for (int j = 96; j >= 0; j -= 32) {
float *y = Y[j / 32], *n = ny[j / 32];
(w && j == 96 ? first_copy_store_w : first_copy_store)(B + j, y, SCR256.s.n1[j / 32], t11 + CP(j / 32), NULL, SCR256.s.a12pack);
p128_store(y, SCR256.s.n1[j / 32], t11 + CP(j / 32), B + H + j, 256, 1, 1);

(w && j == 96 ? first_t31_p7_w : first_t31_p7)(B + H + j, y, SCR256.s.n5[j / 32], SCR256.s.n7[j / 32], t21 + CP(j / 32), A_str2);

p128_store(Bp, SCR256.s.n7[j / 32], t21 + CP(j / 32), j ? B + j - 32 : A + h + H + 64, 256, 1, 0);
}
/* pair 2. P5 = (A21 + A22) * T1 -> t22, then T2 = B22 - T1 in the same panel, P6 = S2 * T2 -> t21 (U3), t22 (U4), C22 = U3 + P5 */
prep_ap2(A + h + H, A);
{
__m256i pa0 = _mm256_setzero_si256(), pa1 = pa0;
#pragma GCC unroll 2
for (int r = 0; r < H; r += 8) {
V vx = _mm256_load_ps(xi + r), v1 = _mm256_load_ps(x1 + r);
V v5 = _mm256_load_ps(x5 + r), v7 = _mm256_load_ps(x7 + r);
__m256i ux = _mm256_castps_si256(vx), u1 = _mm256_castps_si256(v1);
__m256i u5 = _mm256_castps_si256(v5), u7 = _mm256_castps_si256(v7);
pa0 = _mm256_max_epu32(pa0, _mm256_max_epu32(_mm256_add_epi32(ux, ux), _mm256_add_epi32(u1, u1)));
pa1 = _mm256_max_epu32(pa1, _mm256_max_epu32(_mm256_add_epi32(u5, u5), _mm256_add_epi32(u7, u7)));
V a=(vx+v1)+(v5+v7);_mm256_store_ps(xi+r,a);
defer(v1,v5,v7,0);capture(a,0);
}
_mm256_store_si256((__m256i*)SCR256.s.peak, _mm256_max_epu32(pa0, pa1));
_mm256_store_si256((__m256i*)(SCR256.s.peak+8),_mm256_setzero_si256());
}
for (int j = 96; j >= 0; j -= 32) {
float *y = Y[j / 32], *n = ny[j / 32];
p128_store(y, SCR256.s.n5[j / 32], t22 + CP(j / 32), B + h + H + j, 256, 0, 1);
v_fix(t22 + CP(j / 32), SCR256.s.n5[j / 32], x5);
float*e=SCR256.s.te;n=e+32;__builtin_memset(n,0,128);
#define SEED6 combined(n,j/32);
if (w && j == 96) {
first_xmo_p6_w(B + h + H + j, y, e, t11 + CP(j / 32), C + h + H + j, A_str2);
SEED6
p128_p6_w(y, n, t11 + CP(j / 32), C + h + H + j, j ? Y[j / 32 - 1] : A + H + 64, j ? 32 : 256, 1, 0);
} else if (nt) {
first_xmo_p6_nt(B + h + H + j, y, e, t11 + CP(j / 32), C + h + H + j, A_str2);
SEED6
p128_p6_nt(y, n, t11 + CP(j / 32), C + h + H + j, j ? Y[j / 32 - 1] : A + H + 64, j ? 32 : 256, 1, 0);
} else {
first_xmo_p6(B + h + H + j, y, e, t11 + CP(j / 32), C + h + H + j, A_str2);
SEED6
p128_p6(y, n, t11 + CP(j / 32), C + h + H + j, j ? Y[j / 32 - 1] : A + H + 64, j ? 32 : 256, 1, 0);
}
for(int v=0;v<32;v+=8)GR.t2=_mm256_max_ps(GR.t2,_mm256_load_ps(e+v));
}
/* P3 = S4 * B22 -> C12 = U4 + P3, saves A12 into a12pack */
pack_s4_a12(A + H);
v_sub_pka(xi, x7); v_add_pka(x12, x1);
for (int j = 0; j < H; j += 32) {
if (w && j == 96) first_copy_acc_w(B + h + H + j, Bp, ne_buf, t22 + CP(j / 32), C + H + j, A_str2);
else if (nt) first_copy_acc_nt(B + h + H + j, Bp, ne_buf, t22 + CP(j / 32), C + H + j, A_str2);
else first_copy_acc(B + h + H + j, Bp, ne_buf, t22 + CP(j / 32), C + H + j, A_str2);
v_sub_pkb(ne_buf, SCR256.s.n7[j / 32]);
FINISH(Bp, ne_buf, t22 + CP(j / 32), C + H + j, j < 96 ? B + h + H + j + 32 : A + h + H, 256, 1, 0);
}
/* pair 3. P2 = A12 * B21 -> C11 = P1 + P2, then T4 = B21 - T2 from the panel in L1, P4 = A22 * T4 -> C21 = U3 + P4 */
prep_a_copy(A + h + H);
x5[0] = x5[1] = 0; v_sub_pka(xi, x5);
for (int j = 0; j < H; j += 32) {
float *y = Y[j / 32], *n = ny[j / 32];
if (w && j == 96) first_copy_acc_w_g(B + h + j, Bp, ne_buf, t11 + CP(j / 32), C + j, SCR256.s.a12pack);
else if (nt) first_copy_acc_nt_g(B + h + j, Bp, ne_buf, t11 + CP(j / 32), C + j, SCR256.s.a12pack);
else first_copy_acc_g(B + h + j, Bp, ne_buf, t11 + CP(j / 32), C + j, SCR256.s.a12pack);
v_add_pkb(ne_buf, SCR256.s.n1[j / 32]);
FINISH(Bp, ne_buf, t11 + CP(j / 32), C + j, y, 32, 1, 1);
(w && j==96?first_t4_w:nt?first_t4_nt:first_t4)(Bp,y,n,t21+CP(j/32),C+h+j,A_str2);
v_sub_pkb(n, SCR256.s.n5[j / 32]);
FINISH(y, n, t21 + CP(j / 32), C + h + j, j < 96 ? B + h + j + 32 : NULL, j < 96 ? 256 : 0, 1, 0);
}
return even_peaks();
}
#endif
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static unsigned char kl_hp_done;
static __attribute__((noinline, cold)) void kl_init_thp(void) {
int saved=errno; kl_hp_done = 1;
(void)madvise(&SCR256, sizeof(SCR256), MADV_HUGEPAGE);
#ifdef MADV_POPULATE_WRITE
(void)madvise(&SCR256, sizeof(SCR256), MADV_POPULATE_WRITE);
#else
(void)madvise(&SCR256, sizeof(SCR256), 23);
#endif
(void)madvise(&SCR256, sizeof(SCR256), 25); errno=saved;
}
#endif
#endif
__attribute__((hot, aligned(64))) void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
if (__builtin_expect((((M ^ 256) | (N ^ 256) | (K ^ 256)) | !A | !B | !C) == 0 && !(_mm_getcsr() & 0x6000u), 1)) {

#if defined(__linux__) && defined(MADV_HUGEPAGE)
if (__builtin_expect(!kl_hp_done, 0)) kl_init_thp();
#endif
{
GR.s64=GR.s1=GR.s2=0;GR.t2=GR.deferred[0]=GR.deferred[1]=_mm256_setzero_ps();
GR.sparse=_mm256_set1_epi32(-1);
GR.seed[0]=GR.seed[1]=GR.ar = GR.ad = GR.br = GR.bd = _mm256_setzero_si256(); GR.al = _mm256_set1_epi32(-1); GR.bl = _mm256_set1_epi32(-1);
prep_ap1(A,A+32768);
int ok=wino256(A,B,C); _mm_sfence(); if(ok)return;
}
}
#endif
g4_fallback(A,B,C,M,N,K);
}
