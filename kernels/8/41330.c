/* Terry-Ding MIT, after RouteLark #35554 and our #41206.
 * Form the third direct diagonal using a complete memory blend.
 * Retain natural, whole-row high and low duplicate loads.
 * Fold the first two A broadcasts and products into packing.
 * Exchange reduction pairs (0,1) and (2,3) on both axes.
 * Earlier implementation notes and MIT notices follow. */
/* Terry-Ding MIT. Independent schedule search among all 24 first-bank
 * products with the first three right pairs resident. Reassign broadcast
 * lifetimes, chains and rounding order. Upper even K indices before 0/1
 * by row are 462, 426, 246, 264.
 * Opcode calendar and terminal bank based on RouteLark #35554.
 * Prior #40109, #29973, Praveen #27504, SohaibAli9 #29812 and Lexovian
 * #34199. Prior notices and historical implementation descriptions follow. */
/* RouteLark. Derived from Lexovian #34199 (MIT). Reindex pairs/rows for
 * different bank usage. Use an eight-column double-precision fallback for
 * arbitrary dimensions. Earlier release descriptions and notices follow. */
/* WERR Zen 3 Milan N=8 v60c: exact hardware-isomorphic register schedule (ymm14<->ymm15,
 * ymm10<->ymm11 within ymm8..15) preserving 100% of SohaibAli9 #29812's 4-pipe
 * vpblendw/vpblendd/vblendps balance, .space 56,0x90 2-branch/line prologue, and exact
 * 64B op-cache boundaries (11f8..154e, bit-identical FP32). Direct source: autoprize #29812
 * by SohaibAli9 (MIT); original MIT license and full upstream credits follow. */
/* MIT License
 *
 * Copyright (c) 2026 AutoPrize contributors
 * Copyright (c) 2026 SohaibAli9, tcb_dna, Pistacho369, apullin, tugay, saatvik-viniak, and faddat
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

/* SPDX-License-Identifier: MIT
 * Pure FP-domain contiguous-bank Rias 8x8 SGEMM for Zen 3 (AVX2+FMA).
 * Built on the packed-column 8x8 framework of tcb_dna #25538, Pistacho369 #24694/#24589,
 * apullin #7373/#5223, tugay #3810, saatvik-viniak #3997/#4666/#5062, tcb_dna #4287/#4711,
 * and faddat #5459 (all MIT).
 *
 * Architectural changes by SohaibAli9 (2026-12-23):
 * 1. Preserved multi-pipe Zen shuffle/blend port balance (vpblendw/vpblendd/vblendps + vpshufd/vshufps/vpermilps)
 *    while reorganizing all A/C memory accesses into contiguous upper/lower row halves.
 * 2. Reorganized bank execution into contiguous upper/lower row halves: Bank 1 computes
 *    rows 0, 1, 2, 3 (with row 3 early-finished in natural column order and stored 0, 1, 2, 3)
 *    and Bank 2 computes rows 4, 5, 6, 7 (stored sequentially 4, 5, 6, 7), improving sequential
 *    L1 access on A and C while preserving 64B op-cache entry alignment.
 * 3. Hardened non-positive dimension guards in the general FP32 fallback path. */
/* n8_lex_fpblend: built on #27479 Lexovian / #26156 SohaibAli9 (MIT); replace vpblendd with FP-domain vblendps keeping .space 56 */
/* WERR Zen 3 Milan N=8 v54d (Bank-2 WAW-break + FP-domain vpermilps epilogue on SohaibAli9 #26156 contigbank, MIT) by Lexovian.
 * Built on #26156 SohaibAli9, #25538 tcb_dna, #24694/#24589 Pistacho369, #7373/#5223 apullin,
 * #3810 tugay, #3997/#4666/#5062 saatvik-viniak, #4287/#4711 tcb_dna, #5459 faddat (all MIT).
 */
/* MIT License
 *
 * Copyright (c) 2026 AutoPrize contributors
 * Copyright (c) 2026 SohaibAli9, tcb_dna, Pistacho369, apullin, tugay, saatvik-viniak, and faddat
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

/* SPDX-License-Identifier: MIT
 * Pure FP-domain contiguous-bank Rias 8x8 SGEMM for Zen 3 (AVX2+FMA).
 * Built on the packed-column 8x8 framework of tcb_dna #25538, Pistacho369 #24694/#24589,
 * apullin #7373/#5223, tugay #3810, saatvik-viniak #3997/#4666/#5062, tcb_dna #4287/#4711,
 * and faddat #5459 (all MIT).
 *
 * Architectural changes by SohaibAli9 (2026-12-23):
 * 1. Preserved multi-pipe Zen shuffle/blend port balance (vpblendw/vpblendd/vblendps + vpshufd/vshufps/vpermilps)
 *    while reorganizing all A/C memory accesses into contiguous upper/lower row halves.
 * 2. Reorganized bank execution into contiguous upper/lower row halves: Bank 1 computes
 *    rows 0, 1, 2, 3 (with row 3 early-finished in natural column order and stored 0, 1, 2, 3)
 *    and Bank 2 computes rows 4, 5, 6, 7 (stored sequentially 4, 5, 6, 7), improving sequential
 *    L1 access on A and C while preserving 64B op-cache entry alignment.
 * 3. Hardened non-positive dimension guards in the general FP32 fallback path. */
/* SPDX-License-Identifier: MIT
 * Fixed-shape FP32 SGEMM. Original schedule generated by tiny/generate.py.
 * The x86-64 ELF path follows the System V AMD64 calling convention.
 * All matrix I/O is unaligned. The C fallback handles other sizes and ISAs.
 */
#include <stddef.h>
/* Reconstruct small inputs exactly even when denormals are zero in
 * native FP32 arithmetic. A normal binary32 is exact in binary64. */
static inline double tg_read(const float *p) {
    unsigned u;
    __builtin_memcpy(&u,p,sizeof u);
    unsigned m=u&0x7fffffffU;
    if (m>=0x800000U) return (double)*p;
    return ((u>>31)?-(double)m:(double)m)*0x1p-149;
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-associative-math")))
#endif
#if defined(__x86_64__) && defined(__ELF__) && defined(__AVX2__) && defined(__FMA__) && !defined(__ILP32__)
#define USE_SYSV 1
__attribute__((used,noinline,cold))
static void tg_slow(const float *A,const float *B,float *C,int M,int N,int K)
#else
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K)
#endif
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
                for (size_t t=0;t<nc;t++) C[(i+r)*N+j+t]=(float)h[r][t];
        }
    }
}
#if defined(USE_SYSV)
__asm__(
    ".text\n"
    ".p2align 6\n"
    ".space 56,0x90\n"
    ".globl challenge_gemm\n"
    ".type challenge_gemm, @function\n"
    "challenge_gemm:\n"
    "cmpl $8, %ecx\n"
    "jne tg_slow\n"
    "cmpl $8, %r8d\n"
    "jne tg_slow\n"
    "cmpl $8, %r9d\n"
    "jne tg_slow\n"
    "vmovups 32(%rsi), %ymm0\n"
    "vmovups 0(%rsi), %ymm1\n"
    "vmovups 160(%rsi), %ymm2\n"
    "vbroadcastsd 0(%rdi), %ymm6\n"
    "vpblendw $51, %ymm0, %ymm1, %ymm3\n"
    "vmovups 128(%rsi), %ymm4\n"
    "vpblendw $204, %ymm0, %ymm1, %ymm0\n"
    "vpshufd $177, %ymm3, %ymm1\n"
    "vbroadcastsd 112(%rdi), %ymm7\n"
    "vpblendd $85, %ymm2, %ymm4, %ymm3\n"
    "vmovshdup 192(%rsi), %ymm5\n"
    "vpblendd $170, %ymm2, %ymm4, %ymm2\n"
    "vmulps %ymm0, %ymm6, %ymm14\n"
    "vpermilps $177, %ymm3, %ymm3\n"
    "vmovups 192(%rsi), %ymm4\n"
    "vblendps $170, 224(%rsi), %ymm4, %ymm4\n"
    "vmulps %ymm1, %ymm6, %ymm15\n"
    "vmovsldup 224(%rsi), %ymm9\n"
    "vblendps $170, %ymm9, %ymm5, %ymm5\n"
    "vbroadcastsd 32(%rdi), %ymm6\n"
    "vmulps %ymm2, %ymm7, %ymm13\n"
    "vmulps %ymm3, %ymm7, %ymm12\n"
    "vbroadcastsd 24(%rdi), %ymm7\n"
    "vmulps %ymm6, %ymm0, %ymm10\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm15\n"
    "vmulps %ymm6, %ymm1, %ymm11\n"
    "vbroadcastsd 64(%rdi), %ymm6\n"
    "vbroadcastsd 96(%rdi), %ymm8\n"
    "vmulps %ymm6, %ymm1, %ymm9\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm14\n"
    "vfmadd231ps %ymm0, %ymm8, %ymm13\n"
    "vfmadd231ps %ymm1, %ymm8, %ymm12\n"
    "vmulps %ymm6, %ymm0, %ymm8\n"
    "vbroadcastsd 16(%rdi), %ymm6\n"
    "vfmadd231ps %ymm3, %ymm6, %ymm15\n"
    "vbroadcastsd 48(%rdi), %ymm7\n"
    "vfmadd231ps %ymm3, %ymm7, %ymm11\n"
    "vfmadd231ps %ymm2, %ymm6, %ymm14\n"
    "vbroadcastsd 80(%rdi), %ymm6\n"
    "vfmadd231ps %ymm2, %ymm7, %ymm10\n"
    "vbroadcastsd 56(%rdi), %ymm7\n"
    "vfmadd231ps %ymm3, %ymm6, %ymm9\n"
    "vfmadd231ps %ymm2, %ymm6, %ymm8\n"
    "vbroadcastsd 120(%rdi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm13\n"
    "vfmadd231ps %ymm5, %ymm6, %ymm12\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm11\n"
    "vbroadcastsd 88(%rdi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm8\n"
    "vfmadd231ps %ymm5, %ymm6, %ymm9\n"
    "{disp32} vmovups 64(%rsi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm10\n"
    "vblendps $170, 96(%rsi), %ymm6, %ymm6\n"
    "vpshufd $177, %ymm12, %ymm7\n"
    "vaddps %ymm7, %ymm13, %ymm13\n"
    "vmovsldup 96(%rsi), %ymm7\n"
    "vmovshdup 64(%rsi), %ymm12\n"
    "vblendps $170, %ymm7, %ymm12, %ymm7\n"
    "vbroadcastsd 8(%rdi), %ymm12\n"
    "vfmadd231ps %ymm12, %ymm7, %ymm15\n"
    "vfmadd231ps %ymm12, %ymm6, %ymm14\n"
    "vpermilps $177, %ymm15, %ymm12\n"
    "vaddps %ymm12, %ymm14, %ymm12\n"
    "vbroadcastss 108(%rdi), %ymm15\n"
    "{disp32} vbroadcastsd 40(%rdi), %ymm14\n"
    "vmovups %ymm12, 0(%rdx)\n"
    "vfmadd231ps %ymm7, %ymm14, %ymm11\n"
    "vfmadd231ps %ymm6, %ymm14, %ymm10\n"
    "vbroadcastsd 192(%rdi), %ymm12\n"
    "vshufps $177, %ymm11, %ymm11, %ymm11\n"
    "vaddps %ymm11, %ymm10, %ymm11\n"
    "vmovups %ymm11, 32(%rdx)\n"
    "vbroadcastsd 72(%rdi), %ymm11\n"
    "vfmadd231ps %ymm11, %ymm6, %ymm8\n"
    "vfmadd231ps %ymm11, %ymm7, %ymm9\n"
    "vshufps $177, %ymm9, %ymm9, %ymm9\n"
    "vaddps %ymm8, %ymm9, %ymm8\n"
    "vbroadcastss 104(%rdi), %ymm9\n"
    "vmovups %ymm8, 64(%rdx)\n"
    "{disp32} vfmadd231ps 96(%rsi), %ymm15, %ymm13\n"
    "vbroadcastsd 224(%rdi), %ymm8\n"
    "vfmadd231ps 64(%rsi), %ymm9, %ymm13\n"
    "vbroadcastsd 128(%rdi), %ymm9\n"
    "vbroadcastsd 160(%rdi), %ymm11\n"
    "vmulps %ymm0, %ymm8, %ymm14\n"
    "vbroadcastsd 208(%rdi), %ymm10\n"
    "vmulps %ymm0, %ymm12, %ymm15\n"
    "vmulps %ymm1, %ymm8, %ymm8\n"
    "vmovups %ymm13, 96(%rdx)\n"
    "vmulps %ymm1, %ymm12, %ymm13\n"
    "vmulps %ymm1, %ymm11, %ymm12\n"
    "vmulps %ymm0, %ymm11, %ymm11\n"
    "vmulps %ymm0, %ymm9, %ymm0\n"
    "vmulps %ymm1, %ymm9, %ymm9\n"
    "vbroadcastsd 168(%rdi), %ymm1\n"
    "vfmadd231ps %ymm2, %ymm10, %ymm15\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm12\n"
    "vfmadd231ps %ymm3, %ymm10, %ymm13\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm11\n"
    "vbroadcastsd 232(%rdi), %ymm1\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm8\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm14\n"
    "vbroadcastsd 200(%rdi), %ymm1\n"
    "vbroadcastsd 152(%rdi), %ymm10\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm15\n"
    "vfmadd231ps %ymm4, %ymm10, %ymm0\n"
    "vfmadd231ps %ymm5, %ymm10, %ymm9\n"
    "vbroadcastsd 176(%rdi), %ymm10\n"
    "vfmadd231ps %ymm2, %ymm10, %ymm11\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm13\n"
    "vbroadcastsd 240(%rdi), %ymm1\n"
    "vfmadd231ps %ymm3, %ymm10, %ymm12\n"
    "vfmadd231ps %ymm3, %ymm1, %ymm8\n"
    "vbroadcastsd 144(%rdi), %ymm10\n"
    "vfmadd231ps %ymm3, %ymm10, %ymm9\n"
    "vfmadd231ps %ymm2, %ymm10, %ymm0\n"
    "vbroadcastsd 216(%rdi), %ymm3\n"
    "vfmadd231ps %ymm5, %ymm3, %ymm13\n"
    "vbroadcastsd 248(%rdi), %ymm10\n"
    "vfmadd231ps %ymm4, %ymm10, %ymm14\n"
    "vfmadd231ps %ymm5, %ymm10, %ymm8\n"
    "vbroadcastsd 184(%rdi), %ymm10\n"
    "vfmadd231ps %ymm4, %ymm3, %ymm15\n"
    "vfmadd231ps %ymm5, %ymm10, %ymm12\n"
    "vfmadd231ps %ymm4, %ymm10, %ymm11\n"
    "vpermilps $177, %ymm8, %ymm3\n"
    "vbroadcastsd 136(%rdi), %ymm4\n"
    "vfmadd231ps %ymm7, %ymm4, %ymm9\n"
    "vfmadd231ps %ymm2, %ymm1, %ymm14\n"
    "vpermilps $177, %ymm13, %ymm1\n"
    "vaddps %ymm1, %ymm15, %ymm1\n"
    "vpshufd $177, %ymm9, %ymm2\n"
    "vmovups %ymm1, 192(%rdx)\n"
    "vfmadd231ps %ymm6, %ymm4, %ymm0\n"
    "vaddps %ymm3, %ymm14, %ymm1\n"
    "vpshufd $177, %ymm12, %ymm3\n"
    "vaddps %ymm2, %ymm0, %ymm0\n"
    "vaddps %ymm3, %ymm11, %ymm2\n"
    "vmovups %ymm1, 224(%rdx)\n"
    "vmovups %ymm0, 128(%rdx)\n"
    "vmovups %ymm2, 160(%rdx)\n"
    "ret\n"
    ".size challenge_gemm, .-challenge_gemm\n"
);
#endif
