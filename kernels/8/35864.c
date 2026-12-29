/* Terry-Ding MIT. New eight-row direct dot products, with even
 * and odd reductions on 4 rows and a four-entry cache on 2 rows.
 * My #33991 supplied the dispatch and fallback only. All historical
 * notices remain below, including those on the earlier paired body. */
/* Terry-Ding. MIT. Adapted from the Cadence kernel, Lexovian #27479
 * and SohaibAli9 #29812. Change reduction order and keep the column
 * corrections separate through the final stores in the second bank.
 * K pair assignments for the late and three early packs: 0,1,3,2.
 * Read-only A and B. Unaligned loads remain within the 8x8 matrices.
 */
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
#include <stddef.h>
#if defined(__x86_64__) && defined(__ELF__) && defined(__AVX2__) && defined(__FMA__) && !defined(__ILP32__)
#define USE_SYSV 1
__attribute__((used,noinline,cold))
static void tg_slow(const float *A,const float *B,float *C,int M,int N,int K)
#else
void challenge_gemm(const float *A,const float *B,float *C,int M,int N,int K)
#endif
{
    if (M <= 0 || N <= 0) return;
    for (int i=0;i<M;i++) {
        float *row=C+(size_t)i*N;
        for (int j=0;j<N;j++) row[j]=0.0f;
        for (int p=0;p<K;p++) {
            float x=A[(size_t)i*K+p];
            for (int j=0;j<N;j++) row[j]+=x*B[(size_t)p*N+j];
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
    "vmovups 0(%rsi), %ymm7\n"
    "vbroadcastf128 0(%rdi), %ymm0\n"
    "vbroadcastf128 128(%rdi), %ymm1\n"
    "vshufps $0, %ymm0, %ymm0, %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm8\n"
    "vbroadcastss 32(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm9\n"
    "vbroadcastss 64(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm10\n"
    "vbroadcastss 96(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm11\n"
    "vshufps $0, %ymm1, %ymm1, %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm12\n"
    "vbroadcastss 160(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm13\n"
    "vbroadcastss 192(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm14\n"
    "vbroadcastss 224(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm15\n"
    "vmovups 32(%rsi), %ymm7\n"
    "vshufps $85, %ymm0, %ymm0, %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm2\n"
    "vbroadcastss 36(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm3\n"
    "vbroadcastss 68(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm4\n"
    "vbroadcastss 100(%rdi), %ymm6\n"
    "vmulps %ymm7, %ymm6, %ymm5\n"
    "vshufps $85, %ymm1, %ymm1, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm12\n"
    "vbroadcastss 164(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm13\n"
    "vbroadcastss 196(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm14\n"
    "vbroadcastss 228(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm15\n"
    "vmovups 64(%rsi), %ymm7\n"
    "vshufps $170, %ymm0, %ymm0, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm8\n"
    "vbroadcastss 40(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm9\n"
    "vbroadcastss 72(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm10\n"
    "vbroadcastss 104(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm11\n"
    "vshufps $170, %ymm1, %ymm1, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm12\n"
    "vbroadcastss 168(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm13\n"
    "vbroadcastss 200(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm14\n"
    "vbroadcastss 232(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm15\n"
    "vmovups 96(%rsi), %ymm7\n"
    "vshufps $255, %ymm0, %ymm0, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm2\n"
    "vbroadcastf128 16(%rdi), %ymm0\n"
    "vbroadcastss 44(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm3\n"
    "vbroadcastss 76(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm4\n"
    "vbroadcastss 108(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm5\n"
    "vshufps $255, %ymm1, %ymm1, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm12\n"
    "vbroadcastf128 144(%rdi), %ymm1\n"
    "vbroadcastss 172(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm13\n"
    "vbroadcastss 204(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm14\n"
    "vbroadcastss 236(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm15\n"
    "vmovups 128(%rsi), %ymm7\n"
    "vshufps $0, %ymm0, %ymm0, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm8\n"
    "vbroadcastss 48(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm9\n"
    "vbroadcastss 80(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm10\n"
    "vbroadcastss 112(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm11\n"
    "vshufps $0, %ymm1, %ymm1, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm12\n"
    "vbroadcastss 176(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm13\n"
    "vbroadcastss 208(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm14\n"
    "vbroadcastss 240(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm15\n"
    "vmovups 160(%rsi), %ymm7\n"
    "vshufps $85, %ymm0, %ymm0, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm2\n"
    "vbroadcastss 52(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm3\n"
    "vbroadcastss 84(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm4\n"
    "vbroadcastss 116(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm5\n"
    "vshufps $85, %ymm1, %ymm1, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm12\n"
    "vbroadcastss 180(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm13\n"
    "vbroadcastss 212(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm14\n"
    "vbroadcastss 244(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm15\n"
    "vmovups 192(%rsi), %ymm7\n"
    "vshufps $170, %ymm0, %ymm0, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm8\n"
    "vbroadcastss 56(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm9\n"
    "vbroadcastss 88(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm10\n"
    "vbroadcastss 120(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm11\n"
    "vshufps $170, %ymm1, %ymm1, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm12\n"
    "vbroadcastss 184(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm13\n"
    "vbroadcastss 216(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm14\n"
    "vbroadcastss 248(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm15\n"
    "vmovups 224(%rsi), %ymm7\n"
    "vshufps $255, %ymm0, %ymm0, %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm2\n"
    "vbroadcastss 60(%rdi), %ymm6\n"
    "vaddps %ymm2, %ymm8, %ymm8\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm3\n"
    "vbroadcastss 92(%rdi), %ymm6\n"
    "vaddps %ymm3, %ymm9, %ymm9\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm4\n"
    "vbroadcastss 124(%rdi), %ymm6\n"
    "vaddps %ymm4, %ymm10, %ymm10\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm5\n"
    "vshufps $255, %ymm1, %ymm1, %ymm6\n"
    "vaddps %ymm5, %ymm11, %ymm11\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm12\n"
    "vbroadcastss 188(%rdi), %ymm6\n"
    "vmovups %ymm12, 128(%rdx)\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm13\n"
    "vbroadcastss 220(%rdi), %ymm6\n"
    "vmovups %ymm13, 160(%rdx)\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm14\n"
    "vbroadcastss 252(%rdi), %ymm6\n"
    "vmovups %ymm14, 192(%rdx)\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm15\n"
    "vmovups %ymm15, 224(%rdx)\n"
    "vmovups %ymm8, 0(%rdx)\n"
    "vmovups %ymm9, 32(%rdx)\n"
    "vmovups %ymm10, 64(%rdx)\n"
    "vmovups %ymm11, 96(%rdx)\n"
    "ret\n"
    ".size challenge_gemm, .-challenge_gemm\n"
);
#endif
