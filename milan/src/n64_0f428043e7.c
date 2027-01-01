/* Terry-Ding, MIT. N64. Three groups of 8 columns and three rows.
 * Derive two columns from a fixed root using three B differences made
 * during the signed projection pass. Finish on a four-by-sixteen tile.
 * No direct tail, no old contents of C, no sampled numerical checks.
 * For 20 pairs, U,V are maximum row and column energies. L is the
 * product of the two direct-half maxima, each from all 24 direct depths.
 * Require U+V < 45.8 L and 9 U + 16 V < 579 L. A 168-case sign analysis
 * bounds the two-hop errors by (5.25 U + 9.75 V) times unit roundoff.
 * Fixed initial seed, 20 mixed updates and 24 direct FMAs, with a
 * binade allowance for each actual prefix. Other cases use FP64.
 * Based on our N64 sprint with the paired energy checks introduced in
 * our later N64 work. Inherited notices and historical notes follow. */
/* Terry-Ding (MIT). New N64 algebra and emitted schedule from our
 * 3x24 factor identities. Rotate differences of the column groups,
 * use a conventional 4x16 edge, orthogonal four-way direct summation
 * and exact-input recovery. All input peaks are reduced every call.
 * Adapted only the conversion and recovery helpers from Terry-Ding's
 * N32 sprint. Paired projections as in the Winograd method and the
 * #34321 line. Preserve notices below. Historical comments describe
 * the earlier programs, not these instructions. */
/* @Terry-Ding. Select between streaming stores and unaligned regular
 * stores after forming the shared projection panels. The numerical
 * safety checks are independent of matrix alignment. */
/* MIT. Revised by @Terry-Ding. Integer distance screen and eight-row projection variants using the Lexovian #29330 (MIT) panel and xi arithmetic. Original notices below. */
/* MIT. @Terry-Ding. Adapted 2x32 FP32 panel from Lexovian #29330.
 * New paired projection pass, store selection, balanced reduction fallback.
 * Historical implementation notes and credits retained below. */
/* WERR Zen 3 Milan N=64 v41 (inline 4-instr 1-cycle Higham guard replacing C wrapper on #29318 kamenlevi / #26516 saatvik-viniak / #26426 tcb_dna / #25127/#29246 isultanov / #16920 Lexovian, MIT) by Lexovian. */
/* Changes by kamenlevi, December 2026: instruction order and registers from a timing search on Zen 3, same arithmetic. Direct source: autoprize #26516 by saatvik-viniak, MIT; its credits and license follow. */
/* Derived from autoprize entry #26426 by tcb_dna; changes by saatvik-viniak: instruction order of the 2x32 main tile refined by timing search on Zen 3; arithmetic unchanged. */
/* Derived from autoprize entry #25127 by isultanov (is-n64-24968-waytag-waw0ab-v13), MIT-licensed, itself derived from
 * entry #24968 / #24937 by SohaibAli9 and entry #16920 by Lexovian; their notes and all earlier credits follow.
 * tcb_dna: searches on Zen 3 with timed machine code: new instruction order of the main tile, searched from a plain step pattern, first and last tile parts from an earlier order of ours, 32 of 32 direct rows and 16 of 16 row pairs of B in another order, 2 pairs with the halves swapped; the sums pass in a searched order of its own, and the column sums in another place of the page (offset 2752 in place of the way-tag place); same formula. */
/* Changes by isultanov (v13): on top of n64_v12 (#6 135.054 GF/s), added exact 0-byte-shift
 * register-only A-load WAW breaks (%ymm12 -> %ymm15 on 288/800/-736/-224(%rdi)) in wp_xi,
 * eliminating all remaining A-load and B-load WAW chains with zero reordering or offset shift. */
/* Changes by isultanov (v12): exact 0-byte-shift register-only WAW break on 32(%rcx)/288(%rcx)
 * (%ymm13 -> %ymm14) in n64_v8 wp_xi (preserving #24968 EPYC tile, 8-page way-tag selector, and
 * exact instruction order/byte offsets). */
/* Changes by isultanov: on top of SohaibAli9 #24968 / Lexovian #16920 (MIT, EPYC 7B13 tile +
 * Zen 3 L1D way-tag hash selector), eliminated back-to-back %ymm13 WAW chains in wp_xi by
 * rotating B-column loads across free regs %ymm13/%ymm14 (preserving wp_panel byte-identically). */
/* SPDX-License-Identifier: MIT */

/* Terry-Ding, MIT. New complete integer peak reductions, relative
 * dispatch, four-row direct FMA kernel and tiny-output conversion.
 * Both operand peaks must be in [2^-44,2^48). All other cases and
 * non-square shapes use exact-input binary64 accumulation.
 * Mixed products require max(A)/max(B) in [1/2,2] in magnitude.
 * Use #41742 column accumulation, #41839 repeated arithmetic and
 * switch to ordinary direct FMA for the remaining safe exponents.
 * Below are historical credits from Terry-Ding #41839 and BajwaLabs
 * #41742, including apullin #13743. Earlier guard descriptions apply
 * only to their respective older sources. */
/* Terry-Ding MIT. Derived from BajwaLabs #41742, CedarloopDataAI
 * #39725 and tcb_dna #35929, including apullin #13743. A new
 * two-term column contraction checks each leading product and
 * the following fused sum. Four groups accumulate using the
 * third output row for temporary sums. The last two rows use
 * unseeded mixed arithmetic. All further tiles use both projections
 * as seeds. Check all row products. Replace the output trigger
 * with lower witnesses on both axes at every depth. Use the
 * exact-input binary64 retry from our #41747 for all alarms.
 * Earlier descriptions refer to the sources they credit. */
/* BajwaLabs MIT. K order for main pairs of rows: [16, 20, 18, 19, 17, 21, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 4, 2, 3, 1, 5, 22, 23, 31, 24, 26, 27, 28, 30, 29, 25]. Exact signed polynomial comparison. */
/* BajwaLabs, MIT 2026. Adapted from CedarloopDataAI #39725.
 * Compute direct products on a conditioning failure before reusing the correction buffers.
 * Carry partial B corrections alongside a bound on all paired B inputs and AA products.
 * The conditioning fallback uses direct FP32 FMA.
 */
/* CedarloopDataAI, December 2026 (MIT). Derived from autoprize entry #35929 by tcb_dna; its main path, credits and licence are kept.
 * Change: products that leave the main path (operands of very different magnitude, other shapes) are accumulated in binary64. */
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
#include <stddef.h>
#if defined(__x86_64__) && defined(__SSE2__)
#include <immintrin.h>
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

__attribute__((used,cold,noinline,optimize("O3,no-unroll-loops,no-associative-math")))
static void wide64(const float *A, const float *B, float *C, int M, int N, int K)
{
    if (M<=0 || N<=0) return;
    if (K<=0) {
        for (size_t j=0;j<(size_t)M*N;j++) C[j]=0.0f;
        return;
    }
    /* 3 by 8 tiles, including partial tiles, share the widened B row. */
    for (size_t i=0;i<(size_t)M;i+=3) {
        size_t nr=((size_t)M-i<3 ? (size_t)M-i : 3);
        for (size_t j=0;j<(size_t)N;j+=8) {
            size_t nc=((size_t)N-j<8 ? (size_t)N-j : 8);
            double h[3][8]={{0}};
            for (int k=0;k<K;k++) {
                double b[8];
                for (size_t t=0;t<nc;t++) b[t]=tg_read(B+(size_t)k*N+j+t);
                for (size_t r=0;r<nr;r++) {
                    double a=tg_read(A+(i+r)*K+k);
                    for (size_t t=0;t<nc;t++) h[r][t]+=a*b[t];
                }
            }
            for (size_t r=0;r<nr;r++)
                for (size_t t=0;t<nc;t++) C[(i+r)*N+j+t]=tg_narrow(h[r][t]);
        }
    }
}
#if defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__) && defined(__AVX2__) && defined(__FMA__)
__asm__(
".pushsection .rodata\n.p2align 5\n.Ltwo: .fill 8,4,0x40000000\n.Labs: .long 0x7fffffff\n.Lsum: .float 45.8\n.Lcap: .float 579.0\n.Lua: .float 9.0\n.Lvb: .float 16.0\n.popsection\n.pushsection .bss.tg64,\"aw\",@nobits\n"
".p2align 12\n.Lscratch: .zero 8192\n.popsection\n.text\n.p2align 6\n.globl challenge_gemm\n.type challenge_gemm,@function\nchallenge_gemm:\nendbr64\nleal -64(%rcx),%eax\nleal -64(%r8),%r10d\nleal -64(%r9),%r11d\n"
"orl %r10d,%eax\norl %r11d,%eax\njnz wide64\nstmxcsr -4(%rsp)\nmovl -4(%rsp),%eax\nandl $0x7f80,%eax\ncmpl $0x1f80,%eax\njne wide64\nleaq .Lscratch(%rip),%r8\nmovq %rdi,%rcx\nmovq %r8,%r9\nmovl $16,%eax\n"
"vxorps %xmm15,%xmm15,%xmm15\n.p2align 6\n.Lrows:\nvmovups 0(%rcx),%ymm8\nvmovups 64(%rcx),%ymm9\nvmulps %ymm8,%ymm9,%ymm0\nvsubps %ymm9,%ymm8,%ymm8\nvmulps %ymm8,%ymm8,%ymm4\nvmovups 256(%rcx),%ymm10\n"
"vmovups 320(%rcx),%ymm11\nvmulps %ymm10,%ymm11,%ymm1\nvsubps %ymm11,%ymm10,%ymm10\nvmulps %ymm10,%ymm10,%ymm5\nvmovups 512(%rcx),%ymm12\nvmovups 576(%rcx),%ymm13\nvmulps %ymm12,%ymm13,%ymm2\n"
"vsubps %ymm13,%ymm12,%ymm12\nvmulps %ymm12,%ymm12,%ymm6\nvmovups 768(%rcx),%ymm8\nvmovups 832(%rcx),%ymm9\nvmulps %ymm8,%ymm9,%ymm3\nvsubps %ymm9,%ymm8,%ymm8\nvmulps %ymm8,%ymm8,%ymm7\nvmovups 32(%rcx),%ymm8\n"
"vmovups 96(%rcx),%ymm9\nvfmadd231ps %ymm8,%ymm9,%ymm0\nvsubps %ymm9,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm8,%ymm4\nvmovups 288(%rcx),%ymm10\nvmovups 352(%rcx),%ymm11\nvfmadd231ps %ymm10,%ymm11,%ymm1\n"
"vsubps %ymm11,%ymm10,%ymm10\nvfmadd231ps %ymm10,%ymm10,%ymm5\nvmovups 544(%rcx),%ymm12\nvmovups 608(%rcx),%ymm13\nvfmadd231ps %ymm12,%ymm13,%ymm2\nvsubps %ymm13,%ymm12,%ymm12\nvfmadd231ps %ymm12,%ymm12,%ymm6\n"
"vmovups 800(%rcx),%ymm8\nvmovups 864(%rcx),%ymm9\nvfmadd231ps %ymm8,%ymm9,%ymm3\nvsubps %ymm9,%ymm8,%ymm8\nvfmadd231ps %ymm8,%ymm8,%ymm7\nvextractf128 $1,%ymm0,%xmm8\nvaddps %xmm8,%xmm0,%xmm0\n"
"vextractf128 $1,%ymm1,%xmm8\nvaddps %xmm8,%xmm1,%xmm1\nvextractf128 $1,%ymm2,%xmm8\nvaddps %xmm8,%xmm2,%xmm2\nvextractf128 $1,%ymm3,%xmm8\nvaddps %xmm8,%xmm3,%xmm3\nvextractf128 $1,%ymm4,%xmm8\n"
"vaddps %xmm8,%xmm4,%xmm4\nvextractf128 $1,%ymm5,%xmm8\nvaddps %xmm8,%xmm5,%xmm5\nvextractf128 $1,%ymm6,%xmm8\nvaddps %xmm8,%xmm6,%xmm6\nvextractf128 $1,%ymm7,%xmm8\nvaddps %xmm8,%xmm7,%xmm7\nvmovups 128(%rcx),%xmm8\n"
"vmovups 144(%rcx),%xmm9\nvfmadd231ps %xmm8,%xmm9,%xmm0\nvsubps %xmm9,%xmm8,%xmm8\nvfmadd231ps %xmm8,%xmm8,%xmm4\nvmovups 384(%rcx),%xmm10\nvmovups 400(%rcx),%xmm11\nvfmadd231ps %xmm10,%xmm11,%xmm1\n"
"vsubps %xmm11,%xmm10,%xmm10\nvfmadd231ps %xmm10,%xmm10,%xmm5\nvmovups 640(%rcx),%xmm12\nvmovups 656(%rcx),%xmm13\nvfmadd231ps %xmm12,%xmm13,%xmm2\nvsubps %xmm13,%xmm12,%xmm12\nvfmadd231ps %xmm12,%xmm12,%xmm6\n"
"vmovups 896(%rcx),%xmm8\nvmovups 912(%rcx),%xmm9\nvfmadd231ps %xmm8,%xmm9,%xmm3\nvsubps %xmm9,%xmm8,%xmm8\nvfmadd231ps %xmm8,%xmm8,%xmm7\nvunpcklps %xmm1,%xmm0,%xmm8\nvunpckhps %xmm1,%xmm0,%xmm0\n"
"vaddps %xmm8,%xmm0,%xmm0\nvunpcklps %xmm3,%xmm2,%xmm8\nvunpckhps %xmm3,%xmm2,%xmm2\nvaddps %xmm8,%xmm2,%xmm2\nvblendps $204,%xmm2,%xmm0,%xmm8\nvshufps $78,%xmm2,%xmm0,%xmm0\nvaddps %xmm8,%xmm0,%xmm0\n"
"vunpcklps %xmm5,%xmm4,%xmm8\nvunpckhps %xmm5,%xmm4,%xmm4\nvaddps %xmm8,%xmm4,%xmm4\nvunpcklps %xmm7,%xmm6,%xmm8\nvunpckhps %xmm7,%xmm6,%xmm6\nvaddps %xmm8,%xmm6,%xmm6\nvblendps $204,%xmm6,%xmm4,%xmm8\n"
"vshufps $78,%xmm6,%xmm4,%xmm4\nvaddps %xmm8,%xmm4,%xmm4\nvmovaps %xmm0,(%r9)\nvfmadd231ps .Ltwo(%rip),%xmm0,%xmm4\nvpmaxud %xmm4,%xmm15,%xmm15\naddq $1024,%rcx\naddq $16,%r9\ndecl %eax\njnz .Lrows\n"
"vpshufd $78,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $177,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvmovd %xmm15,%r10d\ncmpl $0x6c800000,%r10d\nja .Lretry\nvxorps %xmm15,%xmm15,%xmm15\n"
"vmovaps %ymm15,4352(%r8)\n.macro TC3 lo,hi,t,p,q,r\nvmovups \\lo+0(%rcx),%ymm9\nvmovups \\hi+0(%rcx),%ymm12\nvmovups \\lo+32(%rcx),%ymm10\nvmovups \\hi+32(%rcx),%ymm13\nvmovups \\lo+64(%rcx),%ymm11\n"
"vmovups \\hi+64(%rcx),%ymm14\nvfnmadd231ps %ymm9,%ymm12,%ymm\\p\nvfnmadd231ps %ymm10,%ymm13,%ymm\\q\nvfnmadd231ps %ymm11,%ymm14,%ymm\\r\nvsubps %ymm9,%ymm10,%ymm15\nvmovaps %ymm15,\\t+0(%r9)\nvsubps %ymm13,%ymm14,%ymm15\n"
"vmovaps %ymm15,\\t+32(%r9)\nvsubps %ymm10,%ymm11,%ymm15\nvmovaps %ymm15,\\t+64(%r9)\nvaddps %ymm9,%ymm12,%ymm9\nvaddps %ymm10,%ymm13,%ymm10\nvaddps %ymm11,%ymm14,%ymm11\nvfmadd231ps %ymm9,%ymm9,%ymm6\n"
"vfmadd231ps %ymm10,%ymm10,%ymm7\nvfmadd231ps %ymm11,%ymm11,%ymm8\n.endm\n.macro TC2 lo,hi,t,p,q,r\nvmovups \\lo+0(%rcx),%ymm9\nvmovups \\hi+0(%rcx),%ymm12\nvmovups \\lo+32(%rcx),%ymm10\nvmovups \\hi+32(%rcx),%ymm13\n"
"vfnmadd231ps %ymm9,%ymm12,%ymm\\p\nvfnmadd231ps %ymm10,%ymm13,%ymm\\q\nvaddps %ymm9,%ymm12,%ymm9\nvaddps %ymm10,%ymm13,%ymm10\nvfmadd231ps %ymm9,%ymm9,%ymm6\nvfmadd231ps %ymm10,%ymm10,%ymm7\n.endm\nleaq 0(%rsi),%rcx\n"
"leaq 512(%r8),%r9\nvxorps %xmm0,%xmm0,%xmm0\nvxorps %xmm1,%xmm1,%xmm1\nvxorps %xmm2,%xmm2,%xmm2\nvxorps %xmm3,%xmm3,%xmm3\nvxorps %xmm4,%xmm4,%xmm4\nvxorps %xmm5,%xmm5,%xmm5\nvxorps %xmm6,%xmm6,%xmm6\n"
"vxorps %xmm7,%xmm7,%xmm7\nvxorps %xmm8,%xmm8,%xmm8\nTC3 0,4096,0,0,1,2\nTC3 256,4352,96,0,1,2\nTC3 512,4608,192,0,1,2\nTC3 768,4864,288,0,1,2\nTC3 1024,5120,384,0,1,2\nTC3 1280,5376,480,0,1,2\nTC3 1536,5632,576,0,1,2\n"
"TC3 1792,5888,672,0,1,2\nTC3 2048,6144,768,0,1,2\nTC3 2304,6400,864,0,1,2\nTC3 2560,6656,960,3,4,5\nTC3 2816,6912,1056,3,4,5\nTC3 3072,7168,1152,3,4,5\nTC3 3328,7424,1248,3,4,5\nTC3 3584,7680,1344,3,4,5\n"
"TC3 3840,7936,1440,3,4,5\nTC3 8192,9216,1536,3,4,5\nTC3 8448,9472,1632,3,4,5\nTC3 8704,9728,1728,3,4,5\nTC3 8960,9984,1824,3,4,5\nvmovaps 4352(%r8),%ymm15\nvaddps %ymm3,%ymm0,%ymm0\nvmovaps %ymm0,256(%r8)\n"
"vfmadd231ps .Ltwo(%rip),%ymm0,%ymm6\nvpmaxud %ymm6,%ymm15,%ymm15\nvaddps %ymm4,%ymm1,%ymm1\nvmovaps %ymm1,288(%r8)\nvfmadd231ps .Ltwo(%rip),%ymm1,%ymm7\nvpmaxud %ymm7,%ymm15,%ymm15\nvaddps %ymm5,%ymm2,%ymm2\n"
"vmovaps %ymm2,320(%r8)\nvfmadd231ps .Ltwo(%rip),%ymm2,%ymm8\nvpmaxud %ymm8,%ymm15,%ymm15\nvmovaps %ymm15,4352(%r8)\nleaq 96(%rsi),%rcx\nleaq 2432(%r8),%r9\nvxorps %xmm0,%xmm0,%xmm0\nvxorps %xmm1,%xmm1,%xmm1\n"
"vxorps %xmm2,%xmm2,%xmm2\nvxorps %xmm3,%xmm3,%xmm3\nvxorps %xmm4,%xmm4,%xmm4\nvxorps %xmm5,%xmm5,%xmm5\nvxorps %xmm6,%xmm6,%xmm6\nvxorps %xmm7,%xmm7,%xmm7\nvxorps %xmm8,%xmm8,%xmm8\nTC3 0,4096,0,0,1,2\n"
"TC3 256,4352,96,0,1,2\nTC3 512,4608,192,0,1,2\nTC3 768,4864,288,0,1,2\nTC3 1024,5120,384,0,1,2\nTC3 1280,5376,480,0,1,2\nTC3 1536,5632,576,0,1,2\nTC3 1792,5888,672,0,1,2\nTC3 2048,6144,768,0,1,2\n"
"TC3 2304,6400,864,0,1,2\nTC3 2560,6656,960,3,4,5\nTC3 2816,6912,1056,3,4,5\nTC3 3072,7168,1152,3,4,5\nTC3 3328,7424,1248,3,4,5\nTC3 3584,7680,1344,3,4,5\nTC3 3840,7936,1440,3,4,5\nTC3 8192,9216,1536,3,4,5\n"
"TC3 8448,9472,1632,3,4,5\nTC3 8704,9728,1728,3,4,5\nTC3 8960,9984,1824,3,4,5\nvmovaps 4352(%r8),%ymm15\nvaddps %ymm3,%ymm0,%ymm0\nvmovaps %ymm0,352(%r8)\nvfmadd231ps .Ltwo(%rip),%ymm0,%ymm6\n"
"vpmaxud %ymm6,%ymm15,%ymm15\nvaddps %ymm4,%ymm1,%ymm1\nvmovaps %ymm1,384(%r8)\nvfmadd231ps .Ltwo(%rip),%ymm1,%ymm7\nvpmaxud %ymm7,%ymm15,%ymm15\nvaddps %ymm5,%ymm2,%ymm2\nvmovaps %ymm2,416(%r8)\n"
"vfmadd231ps .Ltwo(%rip),%ymm2,%ymm8\nvpmaxud %ymm8,%ymm15,%ymm15\nvmovaps %ymm15,4352(%r8)\nleaq 192(%rsi),%rcx\nleaq 4352(%r8),%r9\nvxorps %xmm0,%xmm0,%xmm0\nvxorps %xmm1,%xmm1,%xmm1\nvxorps %xmm3,%xmm3,%xmm3\n"
"vxorps %xmm4,%xmm4,%xmm4\nvxorps %xmm6,%xmm6,%xmm6\nvxorps %xmm7,%xmm7,%xmm7\nTC2 0,4096,0,0,1,2\nTC2 256,4352,96,0,1,2\nTC2 512,4608,192,0,1,2\nTC2 768,4864,288,0,1,2\nTC2 1024,5120,384,0,1,2\nTC2 1280,5376,480,0,1,2\n"
"TC2 1536,5632,576,0,1,2\nTC2 1792,5888,672,0,1,2\nTC2 2048,6144,768,0,1,2\nTC2 2304,6400,864,0,1,2\nTC2 2560,6656,960,3,4,5\nTC2 2816,6912,1056,3,4,5\nTC2 3072,7168,1152,3,4,5\nTC2 3328,7424,1248,3,4,5\n"
"TC2 3584,7680,1344,3,4,5\nTC2 3840,7936,1440,3,4,5\nTC2 8192,9216,1536,3,4,5\nTC2 8448,9472,1632,3,4,5\nTC2 8704,9728,1728,3,4,5\nTC2 8960,9984,1824,3,4,5\nvmovaps 4352(%r8),%ymm15\nvaddps %ymm3,%ymm0,%ymm0\n"
"vmovaps %ymm0,448(%r8)\nvfmadd231ps .Ltwo(%rip),%ymm0,%ymm6\nvpmaxud %ymm6,%ymm15,%ymm15\nvaddps %ymm4,%ymm1,%ymm1\nvmovaps %ymm1,480(%r8)\nvfmadd231ps .Ltwo(%rip),%ymm1,%ymm7\nvpmaxud %ymm7,%ymm15,%ymm15\n"
"vmovaps %ymm15,4352(%r8)\n.purgem TC3\n.purgem TC2\nvextracti128 $1,%ymm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $78,%xmm15,%xmm8\nvpmaxud %xmm8,%xmm15,%xmm15\nvpshufd $177,%xmm15,%xmm8\n"
"vpmaxud %xmm8,%xmm15,%xmm15\nvmovd %xmm15,%r11d\ncmpl $0x6c800000,%r11d\nja .Lretry\nvxorps %xmm0,%xmm0,%xmm0\nvxorps %xmm1,%xmm1,%xmm1\nvxorps %xmm2,%xmm2,%xmm2\nvxorps %xmm3,%xmm3,%xmm3\nvxorps %xmm4,%xmm4,%xmm4\n"
"vxorps %xmm5,%xmm5,%xmm5\nvxorps %xmm6,%xmm6,%xmm6\nvxorps %xmm7,%xmm7,%xmm7\nvpbroadcastd .Labs(%rip),%ymm15\nleaq 160(%rdi),%rcx\nleaq 10240(%rsi),%r9\nmovl $16,%eax\n.p2align 6\n.Ldirect:\nvpand 0(%rcx),%ymm15,%ymm8\n"
"vpand 256(%rcx),%ymm15,%ymm9\nvpand 512(%rcx),%ymm15,%ymm10\nvpand 768(%rcx),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm0,%ymm0\nvpmaxud %ymm9,%ymm1,%ymm1\nvpmaxud %ymm10,%ymm2,%ymm2\nvpmaxud %ymm11,%ymm3,%ymm3\n"
"vpand 0(%r9),%ymm15,%ymm8\nvpand 32(%r9),%ymm15,%ymm9\nvpand 64(%r9),%ymm15,%ymm10\nvpand 96(%r9),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm4,%ymm4\nvpmaxud %ymm9,%ymm5,%ymm5\nvpmaxud %ymm10,%ymm6,%ymm6\n"
"vpmaxud %ymm11,%ymm7,%ymm7\nvpand 32(%rcx),%ymm15,%ymm8\nvpand 288(%rcx),%ymm15,%ymm9\nvpand 544(%rcx),%ymm15,%ymm10\nvpand 800(%rcx),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm0,%ymm0\nvpmaxud %ymm9,%ymm1,%ymm1\n"
"vpmaxud %ymm10,%ymm2,%ymm2\nvpmaxud %ymm11,%ymm3,%ymm3\nvpand 128(%r9),%ymm15,%ymm8\nvpand 160(%r9),%ymm15,%ymm9\nvpand 192(%r9),%ymm15,%ymm10\nvpand 224(%r9),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm4,%ymm4\n"
"vpmaxud %ymm9,%ymm5,%ymm5\nvpmaxud %ymm10,%ymm6,%ymm6\nvpmaxud %ymm11,%ymm7,%ymm7\nvpand 64(%rcx),%ymm15,%ymm8\nvpand 320(%rcx),%ymm15,%ymm9\nvpand 576(%rcx),%ymm15,%ymm10\nvpand 832(%rcx),%ymm15,%ymm11\n"
"vpmaxud %ymm8,%ymm0,%ymm0\nvpmaxud %ymm9,%ymm1,%ymm1\nvpmaxud %ymm10,%ymm2,%ymm2\nvpmaxud %ymm11,%ymm3,%ymm3\nvpand 256(%r9),%ymm15,%ymm8\nvpand 288(%r9),%ymm15,%ymm9\nvpand 320(%r9),%ymm15,%ymm10\n"
"vpand 352(%r9),%ymm15,%ymm11\nvpmaxud %ymm8,%ymm4,%ymm4\nvpmaxud %ymm9,%ymm5,%ymm5\nvpmaxud %ymm10,%ymm6,%ymm6\nvpmaxud %ymm11,%ymm7,%ymm7\naddq $1024,%rcx\naddq $384,%r9\ndecl %eax\njnz .Ldirect\n"
"vpmaxud %ymm2,%ymm0,%ymm0\nvpmaxud %ymm3,%ymm1,%ymm1\nvpmaxud %ymm1,%ymm0,%ymm0\nvextracti128 $1,%ymm0,%xmm8\nvpmaxud %xmm8,%xmm0,%xmm0\nvpshufd $78,%xmm0,%xmm8\nvpmaxud %xmm8,%xmm0,%xmm0\nvpshufd $177,%xmm0,%xmm8\n"
"vpmaxud %xmm8,%xmm0,%xmm0\nvmovd %xmm0,%eax\nsubl $0x33800000,%eax\ncmpl $0x18000000,%eax\nja .Lretry\nvpmaxud %ymm6,%ymm4,%ymm4\nvpmaxud %ymm7,%ymm5,%ymm5\nvpmaxud %ymm5,%ymm4,%ymm4\nvextracti128 $1,%ymm4,%xmm8\n"
"vpmaxud %xmm8,%xmm4,%xmm4\nvpshufd $78,%xmm4,%xmm8\nvpmaxud %xmm8,%xmm4,%xmm4\nvpshufd $177,%xmm4,%xmm8\nvpmaxud %xmm8,%xmm4,%xmm4\nvmovd %xmm4,%eax\nsubl $0x33800000,%eax\ncmpl $0x18000000,%eax\nja .Lretry\n"
"vmulss %xmm4,%xmm0,%xmm0\nvmovd %r10d,%xmm1\nvmovd %r11d,%xmm2\nvaddss %xmm1,%xmm2,%xmm3\nvmulss .Lsum(%rip),%xmm0,%xmm4\nvucomiss %xmm3,%xmm4\njbe .Lretry\nvmulss .Lua(%rip),%xmm1,%xmm1\n"
"vfmadd231ss .Lvb(%rip),%xmm2,%xmm1\nvmulss .Lcap(%rip),%xmm0,%xmm0\nvucomiss %xmm1,%xmm0\njbe .Lretry\nmovq %r8,%rcx\nleaq 512(%r8),%r9\naddq $256,%r8\ntestb $63,%dl\njnz .Lcached\njmp .Lstream\n.Lretry:\nmovl $64,%ecx\n"
"movl $64,%r8d\nmovl $64,%r9d\nvzeroupper\njmp wide64\n.macro VK x,y,z\nvaddps %ymm\\x,%ymm\\y,%ymm\\z\n.endm\n.macro FK x,y,z\nvfmadd231ps %ymm\\x,%ymm\\y,%ymm\\z\n.endm\n.macro SK x,y,z\nvsubps %ymm\\x,%ymm\\y,%ymm\\z\n.endm\n"
".macro AK d,x\nvbroadcastss \\d(%rdi),%ymm\\x\n.endm\n.macro BK d,x\nvmovups \\d(%rsi),%ymm\\x\n.endm\n.macro TK d,x\nvmovaps \\d(%r9),%ymm\\x\n.endm\n.macro XK d,x\nvbroadcastss \\d(%rcx),%ymm\\x\n.endm\n.macro YK d,x\n"
"vmovaps \\d(%r8),%ymm\\x\n.endm\n.macro main64 st,nt\nmovl $40,%r10d\n.p2align 6\n1:\nXK 0,9\nXK 4,10\nXK 8,11\nYK 0,13\nYK 32,14\nYK 64,15\nSK 9,13,0\nSK 10,13,3\nSK 11,13,6\nSK 9,14,1\nSK 10,14,4\nSK 11,14,7\nSK 9,15,2\n"
"SK 10,15,5\nSK 11,15,8\nBK 0,9\nAK 64,10\nAK 320,11\nAK 576,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 4096,13\nAK 0,9\nVK 13,9,15\nFK 15,10,0\nAK 256,14\nVK 13,14,15\nFK 15,11,3\nAK 512,15\nVK 13,15,13\nFK 13,12,6\nBK 4128,13\n"
"VK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 0,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 32,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 64,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\n"
"VK 13,12,12\nFK 15,12,8\nBK 256,9\nAK 68,10\nAK 324,11\nAK 580,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 4352,13\nAK 4,9\nVK 13,9,15\nFK 15,10,0\nAK 260,14\nVK 13,14,15\nFK 15,11,3\nAK 516,15\nVK 13,15,13\nFK 13,12,6\n"
"BK 4384,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 96,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 128,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 160,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\n"
"FK 14,11,5\nVK 13,12,12\nFK 15,12,8\nBK 512,9\nAK 72,10\nAK 328,11\nAK 584,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 4608,13\nAK 8,9\nVK 13,9,15\nFK 15,10,0\nAK 264,14\nVK 13,14,15\nFK 15,11,3\nAK 520,15\nVK 13,15,13\n"
"FK 13,12,6\nBK 4640,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 192,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 224,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 256,13\nVK 13,10,10\nFK 9,10,2\n"
"VK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nBK 768,9\nAK 76,10\nAK 332,11\nAK 588,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 4864,13\nAK 12,9\nVK 13,9,15\nFK 15,10,0\nAK 268,14\nVK 13,14,15\nFK 15,11,3\nAK 524,15\n"
"VK 13,15,13\nFK 13,12,6\nBK 4896,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 288,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 320,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 352,13\n"
"VK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nBK 1024,9\nAK 80,10\nAK 336,11\nAK 592,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 5120,13\nAK 16,9\nVK 13,9,15\nFK 15,10,0\nAK 272,14\nVK 13,14,15\n"
"FK 15,11,3\nAK 528,15\nVK 13,15,13\nFK 13,12,6\nBK 5152,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 384,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 416,13\nVK 13,9,9\nVK 13,14,14\n"
"VK 13,15,15\nTK 448,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 160,9\nAK 416,10\nAK 672,11\nBK 10240,13\nBK 10272,14\nBK 10304,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\n"
"FK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 1280,9\nAK 84,10\nAK 340,11\nAK 596,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 5376,13\nAK 20,9\nVK 13,9,15\nFK 15,10,0\nAK 276,14\nVK 13,14,15\nFK 15,11,3\nAK 532,15\n"
"VK 13,15,13\nFK 13,12,6\nBK 5408,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 480,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 512,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 544,13\n"
"VK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 164,9\nAK 420,10\nAK 676,11\nBK 10496,13\nBK 10528,14\nBK 10560,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\n"
"FK 10,15,5\nFK 11,15,8\nBK 1536,9\nAK 88,10\nAK 344,11\nAK 600,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 5632,13\nAK 24,9\nVK 13,9,15\nFK 15,10,0\nAK 280,14\nVK 13,14,15\nFK 15,11,3\nAK 536,15\nVK 13,15,13\nFK 13,12,6\n"
"BK 5664,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 576,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 608,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 640,13\nVK 13,10,10\nFK 9,10,2\n"
"VK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 168,9\nAK 424,10\nAK 680,11\nBK 10752,13\nBK 10784,14\nBK 10816,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\n"
"BK 1792,9\nAK 92,10\nAK 348,11\nAK 604,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 5888,13\nAK 28,9\nVK 13,9,15\nFK 15,10,0\nAK 284,14\nVK 13,14,15\nFK 15,11,3\nAK 540,15\nVK 13,15,13\nFK 13,12,6\nBK 5920,13\nVK 13,9,9\n"
"VK 13,14,14\nVK 13,15,15\nTK 672,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 704,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 736,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\n"
"VK 13,12,12\nFK 15,12,8\nAK 172,9\nAK 428,10\nAK 684,11\nBK 11008,13\nBK 11040,14\nBK 11072,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 2048,9\nAK 96,10\n"
"AK 352,11\nAK 608,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 6144,13\nAK 32,9\nVK 13,9,15\nFK 15,10,0\nAK 288,14\nVK 13,14,15\nFK 15,11,3\nAK 544,15\nVK 13,15,13\nFK 13,12,6\nBK 6176,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\n"
"TK 768,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 800,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 832,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 176,9\n"
"AK 432,10\nAK 688,11\nBK 11264,13\nBK 11296,14\nBK 11328,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 2304,9\nAK 100,10\nAK 356,11\nAK 612,12\nVK 9,10,10\n"
"VK 9,11,11\nVK 9,12,12\nBK 6400,13\nAK 36,9\nVK 13,9,15\nFK 15,10,0\nAK 292,14\nVK 13,14,15\nFK 15,11,3\nAK 548,15\nVK 13,15,13\nFK 13,12,6\nBK 6432,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 864,13\nVK 13,10,10\nFK 9,10,1\n"
"VK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 896,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 928,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 180,9\nAK 436,10\nAK 692,11\nBK 11520,13\n"
"BK 11552,14\nBK 11584,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 2560,9\nAK 104,10\nAK 360,11\nAK 616,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 6656,13\n"
"AK 40,9\nVK 13,9,15\nFK 15,10,0\nAK 296,14\nVK 13,14,15\nFK 15,11,3\nAK 552,15\nVK 13,15,13\nFK 13,12,6\nBK 6688,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 960,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\n"
"FK 15,12,7\nTK 992,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1024,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 184,9\nAK 440,10\nAK 696,11\nBK 11776,13\nBK 11808,14\nBK 11840,15\nFK 9,13,0\n"
"FK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 2816,9\nAK 108,10\nAK 364,11\nAK 620,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 6912,13\nAK 44,9\nVK 13,9,15\nFK 15,10,0\nAK 300,14\n"
"VK 13,14,15\nFK 15,11,3\nAK 556,15\nVK 13,15,13\nFK 13,12,6\nBK 6944,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1056,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 1088,13\nVK 13,9,9\n"
"VK 13,14,14\nVK 13,15,15\nTK 1120,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 188,9\nAK 444,10\nAK 700,11\nBK 12032,13\nBK 12064,14\nBK 12096,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\n"
"FK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 3072,9\nAK 112,10\nAK 368,11\nAK 624,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 7168,13\nAK 48,9\nVK 13,9,15\nFK 15,10,0\nAK 304,14\nVK 13,14,15\nFK 15,11,3\n"
"AK 560,15\nVK 13,15,13\nFK 13,12,6\nBK 7200,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1152,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 1184,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\n"
"TK 1216,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 192,9\nAK 448,10\nAK 704,11\nBK 12288,13\nBK 12320,14\nBK 12352,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\n"
"FK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 3328,9\nAK 116,10\nAK 372,11\nAK 628,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 7424,13\nAK 52,9\nVK 13,9,15\nFK 15,10,0\nAK 308,14\nVK 13,14,15\nFK 15,11,3\nAK 564,15\nVK 13,15,13\n"
"FK 13,12,6\nBK 7456,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1248,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 1280,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1312,13\nVK 13,10,10\n"
"FK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 196,9\nAK 452,10\nAK 708,11\nBK 12544,13\nBK 12576,14\nBK 12608,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\n"
"FK 11,15,8\nBK 3584,9\nAK 120,10\nAK 376,11\nAK 632,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 7680,13\nAK 56,9\nVK 13,9,15\nFK 15,10,0\nAK 312,14\nVK 13,14,15\nFK 15,11,3\nAK 568,15\nVK 13,15,13\nFK 13,12,6\nBK 7712,13\n"
"VK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1344,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 1376,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1408,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\n"
"FK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 200,9\nAK 456,10\nAK 712,11\nBK 12800,13\nBK 12832,14\nBK 12864,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 3840,9\n"
"AK 124,10\nAK 380,11\nAK 636,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 7936,13\nAK 60,9\nVK 13,9,15\nFK 15,10,0\nAK 316,14\nVK 13,14,15\nFK 15,11,3\nAK 572,15\nVK 13,15,13\nFK 13,12,6\nBK 7968,13\nVK 13,9,9\nVK 13,14,14\n"
"VK 13,15,15\nTK 1440,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 1472,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1504,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\n"
"FK 15,12,8\nAK 204,9\nAK 460,10\nAK 716,11\nBK 13056,13\nBK 13088,14\nBK 13120,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 8192,9\nAK 144,10\nAK 400,11\n"
"AK 656,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 9216,13\nAK 128,9\nVK 13,9,15\nFK 15,10,0\nAK 384,14\nVK 13,14,15\nFK 15,11,3\nAK 640,15\nVK 13,15,13\nFK 13,12,6\nBK 9248,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1536,13\n"
"VK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 1568,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1600,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 208,9\n"
"AK 464,10\nAK 720,11\nBK 13312,13\nBK 13344,14\nBK 13376,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 8448,9\nAK 148,10\nAK 404,11\nAK 660,12\nVK 9,10,10\n"
"VK 9,11,11\nVK 9,12,12\nBK 9472,13\nAK 132,9\nVK 13,9,15\nFK 15,10,0\nAK 388,14\nVK 13,14,15\nFK 15,11,3\nAK 644,15\nVK 13,15,13\nFK 13,12,6\nBK 9504,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1632,13\nVK 13,10,10\nFK 9,10,1\n"
"VK 13,11,11\nFK 14,11,4\nVK 13,12,12\nFK 15,12,7\nTK 1664,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1696,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 212,9\nAK 468,10\nAK 724,11\n"
"BK 13568,13\nBK 13600,14\nBK 13632,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 8704,9\nAK 152,10\nAK 408,11\nAK 664,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\n"
"BK 9728,13\nAK 136,9\nVK 13,9,15\nFK 15,10,0\nAK 392,14\nVK 13,14,15\nFK 15,11,3\nAK 648,15\nVK 13,15,13\nFK 13,12,6\nBK 9760,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1728,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\n"
"VK 13,12,12\nFK 15,12,7\nTK 1760,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1792,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 216,9\nAK 472,10\nAK 728,11\nBK 13824,13\nBK 13856,14\n"
"BK 13888,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nBK 8960,9\nAK 156,10\nAK 412,11\nAK 668,12\nVK 9,10,10\nVK 9,11,11\nVK 9,12,12\nBK 9984,13\nAK 140,9\n"
"VK 13,9,15\nFK 15,10,0\nAK 396,14\nVK 13,14,15\nFK 15,11,3\nAK 652,15\nVK 13,15,13\nFK 13,12,6\nBK 10016,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1824,13\nVK 13,10,10\nFK 9,10,1\nVK 13,11,11\nFK 14,11,4\nVK 13,12,12\n"
"FK 15,12,7\nTK 1856,13\nVK 13,9,9\nVK 13,14,14\nVK 13,15,15\nTK 1888,13\nVK 13,10,10\nFK 9,10,2\nVK 13,11,11\nFK 14,11,5\nVK 13,12,12\nFK 15,12,8\nAK 220,9\nAK 476,10\nAK 732,11\nBK 14080,13\nBK 14112,14\nBK 14144,15\nFK 9,13,0\n"
"FK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nAK 224,9\nAK 480,10\nAK 736,11\nBK 14336,13\nBK 14368,14\nBK 14400,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\n"
"FK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nAK 228,9\nAK 484,10\nAK 740,11\nBK 14592,13\nBK 14624,14\nBK 14656,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\n"
"AK 232,9\nAK 488,10\nAK 744,11\nBK 14848,13\nBK 14880,14\nBK 14912,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nAK 236,9\nAK 492,10\nAK 748,11\nBK 15104,13\n"
"BK 15136,14\nBK 15168,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nAK 240,9\nAK 496,10\nAK 752,11\nBK 15360,13\nBK 15392,14\nBK 15424,15\nFK 9,13,0\nFK 10,13,3\n"
"FK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nAK 244,9\nAK 500,10\nAK 756,11\nBK 15616,13\nBK 15648,14\nBK 15680,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\n"
"FK 9,15,2\nFK 10,15,5\nFK 11,15,8\nAK 248,9\nAK 504,10\nAK 760,11\nBK 15872,13\nBK 15904,14\nBK 15936,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\nAK 252,9\n"
"AK 508,10\nAK 764,11\nBK 16128,13\nBK 16160,14\nBK 16192,15\nFK 9,13,0\nFK 10,13,3\nFK 11,13,6\nFK 9,14,1\nFK 10,14,4\nFK 11,14,7\nFK 9,15,2\nFK 10,15,5\nFK 11,15,8\n\\st %ymm0,0(%rdx)\n\\st %ymm1,32(%rdx)\n\\st %ymm2,64(%rdx)\n"
"\\st %ymm3,256(%rdx)\n\\st %ymm4,288(%rdx)\n\\st %ymm5,320(%rdx)\n\\st %ymm6,512(%rdx)\n\\st %ymm7,544(%rdx)\n\\st %ymm8,576(%rdx)\ndecl %r10d\njz 4f\ntestb $1,%r10b\njz 2f\naddq $96,%rsi\naddq $96,%rdx\naddq $96,%r8\n"
"addq $1920,%r9\njmp 1b\n2:\naddq $768,%rdi\naddq $12,%rcx\nsubq $96,%rsi\naddq $672,%rdx\nsubq $96,%r8\nsubq $1920,%r9\njmp 1b\n4:\naddq $768,%rdi\naddq $12,%rcx\nsubq $96,%rsi\naddq $672,%rdx\nsubq $96,%r8\nmovl $19,%r10d\n"
".p2align 6\n5:\nXK 0,9\nXK 4,10\nXK 8,11\nXK 12,12\nYK 0,13\nYK 32,14\nSK 9,13,0\nSK 10,13,2\nSK 11,13,4\nSK 12,13,6\nSK 9,14,1\nSK 10,14,3\nSK 11,14,5\nSK 12,14,7\nBK 4096,8\nBK 4128,9\nBK 0,10\nBK 32,11\nAK 0,12\nAK 64,13\n"
"VK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 256,12\nAK 320,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 512,12\nAK 576,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\n"
"VK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 768,12\nAK 832,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nBK 4352,8\nBK 4384,9\nBK 256,10\nBK 288,11\nAK 4,12\nAK 68,13\nVK 8,12,14\nVK 10,13,15\n"
"FK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 260,12\nAK 324,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 516,12\nAK 580,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\n"
"FK 12,13,5\nAK 772,12\nAK 836,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nBK 4608,8\nBK 4640,9\nBK 512,10\nBK 544,11\nAK 8,12\nAK 72,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\n"
"VK 11,13,13\nFK 12,13,1\nAK 264,12\nAK 328,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 520,12\nAK 584,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 776,12\n"
"AK 840,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nBK 4864,8\nBK 4896,9\nBK 768,10\nBK 800,11\nAK 12,12\nAK 76,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\n"
"AK 268,12\nAK 332,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 524,12\nAK 588,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 780,12\nAK 844,13\nVK 8,12,14\n"
"VK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nBK 5120,8\nBK 5152,9\nBK 1024,10\nBK 1056,11\nAK 16,12\nAK 80,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 272,12\nAK 336,13\n"
"VK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 528,12\nAK 592,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 784,12\nAK 848,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\n"
"VK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 160,9\nAK 416,10\nAK 672,11\nAK 928,12\nBK 10240,13\nBK 10272,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 5376,8\nBK 5408,9\n"
"BK 1280,10\nBK 1312,11\nAK 20,12\nAK 84,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 276,12\nAK 340,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 532,12\n"
"AK 596,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 788,12\nAK 852,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 164,9\nAK 420,10\nAK 676,11\nAK 932,12\n"
"BK 10496,13\nBK 10528,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 5632,8\nBK 5664,9\nBK 1536,10\nBK 1568,11\nAK 24,12\nAK 88,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\n"
"VK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 280,12\nAK 344,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 536,12\nAK 600,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\n"
"AK 792,12\nAK 856,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 168,9\nAK 424,10\nAK 680,11\nAK 936,12\nBK 10752,13\nBK 10784,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\n"
"FK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 5888,8\nBK 5920,9\nBK 1792,10\nBK 1824,11\nAK 28,12\nAK 92,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 284,12\nAK 348,13\nVK 8,12,14\nVK 10,13,15\n"
"FK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 540,12\nAK 604,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 796,12\nAK 860,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\n"
"FK 12,13,7\nAK 172,9\nAK 428,10\nAK 684,11\nAK 940,12\nBK 11008,13\nBK 11040,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 6144,8\nBK 6176,9\nBK 2048,10\nBK 2080,11\n"
"AK 32,12\nAK 96,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 288,12\nAK 352,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 544,12\nAK 608,13\nVK 8,12,14\n"
"VK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 800,12\nAK 864,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 176,9\nAK 432,10\nAK 688,11\nAK 944,12\nBK 11264,13\nBK 11296,14\n"
"FK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 6400,8\nBK 6432,9\nBK 2304,10\nBK 2336,11\nAK 36,12\nAK 100,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\n"
"FK 12,13,1\nAK 292,12\nAK 356,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 548,12\nAK 612,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 804,12\nAK 868,13\n"
"VK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 180,9\nAK 436,10\nAK 692,11\nAK 948,12\nBK 11520,13\nBK 11552,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\n"
"FK 12,14,7\nBK 6656,8\nBK 6688,9\nBK 2560,10\nBK 2592,11\nAK 40,12\nAK 104,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 296,12\nAK 360,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\n"
"VK 11,13,13\nFK 12,13,3\nAK 552,12\nAK 616,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 808,12\nAK 872,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 184,9\n"
"AK 440,10\nAK 696,11\nAK 952,12\nBK 11776,13\nBK 11808,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 6912,8\nBK 6944,9\nBK 2816,10\nBK 2848,11\nAK 44,12\nAK 108,13\n"
"VK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 300,12\nAK 364,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 556,12\nAK 620,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\n"
"VK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 812,12\nAK 876,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 188,9\nAK 444,10\nAK 700,11\nAK 956,12\nBK 12032,13\nBK 12064,14\nFK 9,13,0\nFK 10,13,2\n"
"FK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 7168,8\nBK 7200,9\nBK 3072,10\nBK 3104,11\nAK 48,12\nAK 112,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 304,12\n"
"AK 368,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 560,12\nAK 624,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 816,12\nAK 880,13\nVK 8,12,14\nVK 10,13,15\n"
"FK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 192,9\nAK 448,10\nAK 704,11\nAK 960,12\nBK 12288,13\nBK 12320,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 7424,8\n"
"BK 7456,9\nBK 3328,10\nBK 3360,11\nAK 52,12\nAK 116,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 308,12\nAK 372,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\n"
"AK 564,12\nAK 628,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 820,12\nAK 884,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 196,9\nAK 452,10\nAK 708,11\n"
"AK 964,12\nBK 12544,13\nBK 12576,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 7680,8\nBK 7712,9\nBK 3584,10\nBK 3616,11\nAK 56,12\nAK 120,13\nVK 8,12,14\nVK 10,13,15\n"
"FK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 312,12\nAK 376,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 568,12\nAK 632,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\n"
"FK 12,13,5\nAK 824,12\nAK 888,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 200,9\nAK 456,10\nAK 712,11\nAK 968,12\nBK 12800,13\nBK 12832,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\n"
"FK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 7936,8\nBK 7968,9\nBK 3840,10\nBK 3872,11\nAK 60,12\nAK 124,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 316,12\nAK 380,13\nVK 8,12,14\n"
"VK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 572,12\nAK 636,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 828,12\nAK 892,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\n"
"VK 11,13,13\nFK 12,13,7\nAK 204,9\nAK 460,10\nAK 716,11\nAK 972,12\nBK 13056,13\nBK 13088,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 9216,8\nBK 9248,9\nBK 8192,10\n"
"BK 8224,11\nAK 128,12\nAK 144,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 384,12\nAK 400,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 640,12\nAK 656,13\n"
"VK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 896,12\nAK 912,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 208,9\nAK 464,10\nAK 720,11\nAK 976,12\nBK 13312,13\n"
"BK 13344,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 9472,8\nBK 9504,9\nBK 8448,10\nBK 8480,11\nAK 132,12\nAK 148,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\n"
"VK 11,13,13\nFK 12,13,1\nAK 388,12\nAK 404,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 644,12\nAK 660,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 900,12\n"
"AK 916,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 212,9\nAK 468,10\nAK 724,11\nAK 980,12\nBK 13568,13\nBK 13600,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\n"
"FK 11,14,5\nFK 12,14,7\nBK 9728,8\nBK 9760,9\nBK 8704,10\nBK 8736,11\nAK 136,12\nAK 152,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 392,12\nAK 408,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\n"
"VK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 648,12\nAK 664,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 904,12\nAK 920,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\n"
"AK 216,9\nAK 472,10\nAK 728,11\nAK 984,12\nBK 13824,13\nBK 13856,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nBK 9984,8\nBK 10016,9\nBK 8960,10\nBK 8992,11\nAK 140,12\n"
"AK 156,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,0\nVK 9,12,12\nVK 11,13,13\nFK 12,13,1\nAK 396,12\nAK 412,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,2\nVK 9,12,12\nVK 11,13,13\nFK 12,13,3\nAK 652,12\nAK 668,13\nVK 8,12,14\nVK 10,13,15\n"
"FK 14,15,4\nVK 9,12,12\nVK 11,13,13\nFK 12,13,5\nAK 908,12\nAK 924,13\nVK 8,12,14\nVK 10,13,15\nFK 14,15,6\nVK 9,12,12\nVK 11,13,13\nFK 12,13,7\nAK 220,9\nAK 476,10\nAK 732,11\nAK 988,12\nBK 14080,13\nBK 14112,14\nFK 9,13,0\n"
"FK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nAK 224,9\nAK 480,10\nAK 736,11\nAK 992,12\nBK 14336,13\nBK 14368,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\n"
"FK 11,14,5\nFK 12,14,7\nAK 228,9\nAK 484,10\nAK 740,11\nAK 996,12\nBK 14592,13\nBK 14624,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nAK 232,9\nAK 488,10\nAK 744,11\n"
"AK 1000,12\nBK 14848,13\nBK 14880,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nAK 236,9\nAK 492,10\nAK 748,11\nAK 1004,12\nBK 15104,13\nBK 15136,14\nFK 9,13,0\nFK 10,13,2\n"
"FK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nAK 240,9\nAK 496,10\nAK 752,11\nAK 1008,12\nBK 15360,13\nBK 15392,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\n"
"FK 12,14,7\nAK 244,9\nAK 500,10\nAK 756,11\nAK 1012,12\nBK 15616,13\nBK 15648,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nAK 248,9\nAK 504,10\nAK 760,11\nAK 1016,12\n"
"BK 15872,13\nBK 15904,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\nFK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\nAK 252,9\nAK 508,10\nAK 764,11\nAK 1020,12\nBK 16128,13\nBK 16160,14\nFK 9,13,0\nFK 10,13,2\nFK 11,13,4\n"
"FK 12,13,6\nFK 9,14,1\nFK 10,14,3\nFK 11,14,5\nFK 12,14,7\n\\st %ymm0,0(%rdx)\n\\st %ymm1,32(%rdx)\n\\st %ymm2,256(%rdx)\n\\st %ymm3,288(%rdx)\n\\st %ymm4,512(%rdx)\n\\st %ymm5,544(%rdx)\n\\st %ymm6,768(%rdx)\n"
"\\st %ymm7,800(%rdx)\ndecl %r10d\njz 8f\ncmpl $16,%r10d\njae 6f\nsubq $1024,%rdi\nsubq $1024,%rdx\nsubq $16,%rcx\njmp 5b\n6:\naddq $64,%rsi\naddq $64,%rdx\naddq $64,%r8\njmp 5b\n8:\n.if \\nt\nsfence\n.endif\nvzeroupper\nret\n.endm\n"
".p2align 7\n.Lstream:\nmain64 vmovntps,1\n.p2align 7\n.Lcached:\nmain64 vmovups,0\n.size challenge_gemm,.-challenge_gemm\n"
);
#else
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K){wide64(A,B,C,M,N,K);}
#endif
