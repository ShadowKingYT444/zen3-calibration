/* Terry-Ding, MIT. Adapted from Terry-Ding #33991 on Lexovian
 * #27479 and SohaibAli9 #29812. Four-row waves. Direct first pair on 0 rows, direct last pair on row 3.
 * Use the existing paired-column mapping for a new register schedule.
 * Retained wrapper, fallback, license and upstream notes follow.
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
    "vmovups 0(%rsi), %ymm6\n"
    "vmovups 32(%rsi), %ymm1\n"
    "vbroadcastsd 96(%rdi), %ymm5\n"
    "vbroadcastsd 0(%rdi), %ymm2\n"
    "vbroadcastsd 32(%rdi), %ymm3\n"
    "vbroadcastsd 64(%rdi), %ymm4\n"
    "vpblendd $85, %ymm6, %ymm1, %ymm0\n"
    "vmulps %ymm0, %ymm5, %ymm14\n"
    "vmulps %ymm0, %ymm2, %ymm8\n"
    "vmulps %ymm0, %ymm3, %ymm10\n"
    "vpblendd $170, %ymm6, %ymm1, %ymm1\n"
    "vmovups 64(%rsi), %ymm6\n"
    "vmulps %ymm0, %ymm4, %ymm12\n"
    "vpshufd $177, %ymm1, %ymm1\n"
    "vmulps %ymm1, %ymm5, %ymm15\n"
    "vmulps %ymm1, %ymm2, %ymm9\n"
    "vmulps %ymm1, %ymm3, %ymm11\n"
    "vmovups 96(%rsi), %ymm3\n"
    "vmulps %ymm1, %ymm4, %ymm13\n"
    "vbroadcastsd 40(%rdi), %ymm7\n"
    "vmovups 160(%rsi), %ymm5\n"
    "vpblendd $85, %ymm6, %ymm3, %ymm2\n"
    "vfmadd231ps %ymm2, %ymm7, %ymm10\n"
    "vpblendd $170, %ymm6, %ymm3, %ymm3\n"
    "vbroadcastsd 8(%rdi), %ymm6\n"
    "vfmadd231ps %ymm2, %ymm6, %ymm8\n"
    "vpermilps $177, %ymm3, %ymm3\n"
    "vfmadd231ps %ymm3, %ymm6, %ymm9\n"
    "vfmadd231ps %ymm3, %ymm7, %ymm11\n"
    "vbroadcastsd 104(%rdi), %ymm7\n"
    "vfmadd231ps %ymm3, %ymm7, %ymm15\n"
    "vfmadd231ps %ymm2, %ymm7, %ymm14\n"
    "vbroadcastsd 72(%rdi), %ymm6\n"
    "vfmadd231ps %ymm3, %ymm6, %ymm13\n"
    "vfmadd231ps %ymm2, %ymm6, %ymm12\n"
    "vmovups 128(%rsi), %ymm6\n"
    "vbroadcastsd 48(%rdi), %ymm7\n"
    "vpblendd $85, %ymm6, %ymm5, %ymm4\n"
    "vpblendd $170, %ymm6, %ymm5, %ymm5\n"
    "vbroadcastsd 16(%rdi), %ymm6\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm8\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm10\n"
    "vshufps $177, %ymm5, %ymm5, %ymm5\n"
    "vfmadd231ps %ymm5, %ymm6, %ymm9\n"
    "vbroadcastsd 80(%rdi), %ymm6\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm11\n"
    "vbroadcastsd 112(%rdi), %ymm7\n"
    "vfmadd231ps %ymm5, %ymm7, %ymm15\n"
    "vfmadd231ps %ymm4, %ymm7, %ymm14\n"
    "vmovups 224(%rsi), %ymm7\n"
    "vfmadd231ps %ymm5, %ymm6, %ymm13\n"
    "vfmadd231ps %ymm4, %ymm6, %ymm12\n"
    "vmovups 192(%rsi), %ymm6\n"
    "vpshufd $177, %ymm15, %ymm15\n"
    "vaddps %ymm15, %ymm14, %ymm14\n"
    "vbroadcastss 120(%rdi), %ymm15\n"
    "vfmadd231ps %ymm6, %ymm15, %ymm14\n"
    "vbroadcastss 124(%rdi), %ymm15\n"
    "vfmadd231ps %ymm7, %ymm15, %ymm14\n"
    "vpblendd $170, %ymm6, %ymm7, %ymm15\n"
    "vpblendd $85, %ymm6, %ymm7, %ymm6\n"
    "vpshufd $177, %ymm15, %ymm7\n"
    "vbroadcastsd 24(%rdi), %ymm15\n"
    "vfmadd231ps %ymm7, %ymm15, %ymm9\n"
    "vfmadd231ps %ymm6, %ymm15, %ymm8\n"
    "vbroadcastsd 56(%rdi), %ymm15\n"
    "vfmadd231ps %ymm7, %ymm15, %ymm11\n"
    "vfmadd231ps %ymm6, %ymm15, %ymm10\n"
    "vbroadcastsd 88(%rdi), %ymm15\n"
    "vfmadd231ps %ymm7, %ymm15, %ymm13\n"
    "vfmadd231ps %ymm6, %ymm15, %ymm12\n"
    "vpshufd $177, %ymm9, %ymm9\n"
    "vpermilps $177, %ymm11, %ymm11\n"
    "vshufps $177, %ymm13, %ymm13, %ymm13\n"
    "vaddps %ymm9, %ymm8, %ymm8\n"
    "vbroadcastsd 160(%rdi), %ymm9\n"
    "vaddps %ymm11, %ymm10, %ymm10\n"
    "vbroadcastsd 224(%rdi), %ymm11\n"
    "vmulps %ymm0, %ymm11, %ymm15\n"
    "vmulps %ymm1, %ymm11, %ymm11\n"
    "vaddps %ymm13, %ymm12, %ymm12\n"
    "vmulps %ymm0, %ymm9, %ymm13\n"
    "vmulps %ymm1, %ymm9, %ymm9\n"
    "vmovups %ymm8, 0(%rdx)\n"
    "vbroadcastsd 128(%rdi), %ymm8\n"
    "vmovups %ymm10, 32(%rdx)\n"
    "vbroadcastsd 192(%rdi), %ymm10\n"
    "vmovups %ymm12, 64(%rdx)\n"
    "vmulps %ymm0, %ymm8, %ymm12\n"
    "vmulps %ymm1, %ymm8, %ymm8\n"
    "vmovups %ymm14, 96(%rdx)\n"
    "vmulps %ymm0, %ymm10, %ymm14\n"
    "vmulps %ymm1, %ymm10, %ymm10\n"
    "vbroadcastsd 136(%rdi), %ymm0\n"
    "vfmadd231ps %ymm3, %ymm0, %ymm8\n"
    "vbroadcastsd 168(%rdi), %ymm1\n"
    "vfmadd231ps %ymm3, %ymm1, %ymm9\n"
    "vfmadd231ps %ymm2, %ymm1, %ymm13\n"
    "vbroadcastsd 232(%rdi), %ymm1\n"
    "vfmadd231ps %ymm2, %ymm0, %ymm12\n"
    "vbroadcastsd 200(%rdi), %ymm0\n"
    "vfmadd231ps %ymm3, %ymm1, %ymm11\n"
    "vfmadd231ps %ymm3, %ymm0, %ymm10\n"
    "vfmadd231ps %ymm2, %ymm1, %ymm15\n"
    "vfmadd231ps %ymm2, %ymm0, %ymm14\n"
    "vbroadcastsd 144(%rdi), %ymm0\n"
    "vbroadcastsd 176(%rdi), %ymm1\n"
    "vfmadd231ps %ymm5, %ymm1, %ymm9\n"
    "vfmadd231ps %ymm4, %ymm1, %ymm13\n"
    "vbroadcastsd 240(%rdi), %ymm1\n"
    "vfmadd231ps %ymm5, %ymm0, %ymm8\n"
    "vfmadd231ps %ymm4, %ymm0, %ymm12\n"
    "vbroadcastsd 208(%rdi), %ymm0\n"
    "vfmadd231ps %ymm5, %ymm1, %ymm11\n"
    "vfmadd231ps %ymm5, %ymm0, %ymm10\n"
    "vfmadd231ps %ymm4, %ymm1, %ymm15\n"
    "vbroadcastsd 184(%rdi), %ymm1\n"
    "vfmadd231ps %ymm4, %ymm0, %ymm14\n"
    "vbroadcastsd 152(%rdi), %ymm0\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm9\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm13\n"
    "vbroadcastsd 248(%rdi), %ymm1\n"
    "vfmadd231ps %ymm7, %ymm0, %ymm8\n"
    "vfmadd231ps %ymm6, %ymm0, %ymm12\n"
    "vbroadcastsd 216(%rdi), %ymm0\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm11\n"
    "vfmadd231ps %ymm7, %ymm0, %ymm10\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm15\n"
    "vfmadd231ps %ymm6, %ymm0, %ymm14\n"
    "vshufps $177, %ymm9, %ymm9, %ymm9\n"
    "vpermilps $177, %ymm8, %ymm8\n"
    "vpermilps $177, %ymm11, %ymm11\n"
    "vpshufd $177, %ymm10, %ymm10\n"
    "vaddps %ymm9, %ymm13, %ymm13\n"
    "vaddps %ymm8, %ymm12, %ymm12\n"
    "vaddps %ymm11, %ymm15, %ymm15\n"
    "vaddps %ymm10, %ymm14, %ymm14\n"
    "vmovups %ymm12, 128(%rdx)\n"
    "vmovups %ymm13, 160(%rdx)\n"
    "vmovups %ymm14, 192(%rdx)\n"
    "vmovups %ymm15, 224(%rdx)\n"
    "ret\n"
    ".size challenge_gemm, .-challenge_gemm\n"
);
#endif
