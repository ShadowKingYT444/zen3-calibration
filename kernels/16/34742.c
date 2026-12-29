/* Changes by kamenlevi, December 2026: scale guard for A and B of different magnitude, read from the correction sums the kernel keeps in C. Direct source: autoprize #28037 by tcb_dna, MIT; credits follow. */
/* Derived from autoprize entry #24234 by Lexovian (lex_n16_werr_v11b_pairlast_r910), MIT-licensed; kernels derived from it must keep this credit.
 * Changes by tcb_dna, 2026-12-23: the 16x16x16 path is new. All four row blocks, not only the last three, now use two paired (Winograd-style) steps, k = 4 with 6 and 5 with 7, which needs 456 multiply-type instructions instead of 471. The column sums also start the first products, and the row sums of the first block are added at its end. The order of the steps and of the instructions was searched in the public bench.c timing loop, over several places of the loop and the code, about 70 minutes in all; this file is a later stage of that search than paired-steps-in-all-four-blocks (tcb_dna). One vzeroupper before the return, so that a caller with SSE code does not slow the kernel down.
 * The paired steps and the row sums follow #14037 by saatvik-viniak, which was derived from #12600 by apullin (via tcb_dna #12980); the sources named below stay credited.
 * Change by tcb_dna, 2026-12-24: new instruction order; the same operations and the same order of the sums. The four rows inside each row block are calculated in another order than in rule-built-order-43 and -42 (tcb_dna).
 * Change by tcb_dna, 2026-12-24: code placed at a fixed offset in the page, as in entries #26742, #26879 and #27267 by Lexovian (MIT-licensed). */
/* Derived from autoprize entries #14329 (apullin), #14037 (saatvik-viniak), and #22128 (SohaibAli9), MIT-licensed.
 * WERR Zen 3 Milan N=16 in-place C scratch + FP-domain SEED16 + destructive PAIR16 microarchitecture upgrade by Lexovian.
 */
/* SPDX-License-Identifier: MIT
 * Derived from apullin champ_n16_v6 and saatvik-viniak #14037.
 * Schedule the B half-row loads around independent row products.
 * Based on cedarloop27 #12138, tcb_dna #12334, saatvik-viniak #12223,
 * and apullin's champ_n16_v4. Copyright (c) 2026 AutoPrize contributors.
 * Keep (4,6) and (5,7) corrections in the first panel's direct stream.
 * For each of the last three panels, seed the next two accumulators
 * as soon as their predecessors have been stored. In the final panel
 * each completed row is written immediately.
 *
 * Mixed direct and Winograd panels inspired by saatvik-viniak #10218
 * and #9888, tcb_dna #9805/#9357/#2669, apullin #9295/#7393,
 * sgemm-claude #1632, Thijs-Missiaen #1792, saatvik-viniak #2999
 * and tugay #3225.
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize contributors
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
/* Peak fusion for #29525. Three AVX2 scans of all 64 A and 64 B
 * entries involved in paired products occupy register gaps during
 * the calculation. A 4x16 FMA path replaces the output for unbalanced
 * or extreme operand scales. AVX-512 keeps the original Spire path.
 */
/* SPDX-License-Identifier: MIT
 * Spire16. Original schedule for 16x16 FP32 matrix multiplication.
 * Four paired terms reuse row and column corrections. Each pair uses
 * a*x + b*y = a*b + x*y - (y-a)*(x-b). Peak exponent comparisons
 * select the conventional path on imbalanced or extreme scales.
 * The AVX2 alternative uses two paired terms per output.
 * The x86-64 ELF path follows the System V AMD64 calling convention.
 * All matrix I/O is unaligned. The C fallback handles other sizes and ISAs.
 */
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
#if defined(__AVX512F__) && defined(__AVX512VL__)
__asm__(
 ".text\n.p2align 6\n.space 4,0x90\n.Ltiny_slow_challenge_gemm:\njmp tg_slow\n.globl challenge_gemm\n"
 ".type challenge_gemm, @function\nchallenge_gemm:\ncmpl $16,%ecx\njne .Ltiny_slow_challenge_gemm\ncmpl $16,%r8d\n"
 "jne .Ltiny_slow_challenge_gemm\ncmpl $16,%r9d\njne .Ltiny_slow_challenge_gemm\nvmovups 8(%rdi),%ymm0\n"
 "vmovups 896(%rsi),%zmm24\nvmulps 312(%rdi){1to16},%zmm24,%zmm12\nvmulps 440(%rdi){1to16},%zmm24,%zmm14\n"
 "vmulps 504(%rdi){1to16},%zmm24,%zmm15\nvmulps 56(%rdi){1to16},%zmm24,%zmm8\n"
 "vmulps 120(%rdi){1to16},%zmm24,%zmm9\nvmulps 376(%rdi){1to16},%zmm24,%zmm13\n"
 "vmulps 632(%rdi){1to16},%zmm24,%zmm17\nvmovups 192(%rsi),%zmm25\nvmulps 184(%rdi){1to16},%zmm24,%zmm10\n"
 "vmulps 760(%rdi){1to16},%zmm24,%zmm19\nvsubps 404(%rdi){1to16},%zmm25,%zmm29\n"
 "vmulps 568(%rdi){1to16},%zmm24,%zmm16\nvmovups 72(%rdi),%ymm1\nvpslld $1,%zmm25,%zmm26\n"
 "vmulps 696(%rdi){1to16},%zmm24,%zmm18\nvmulps 952(%rdi){1to16},%zmm24,%zmm22\nvpslld $1,%ymm0,%ymm6\n"
 "vmulps 248(%rdi){1to16},%zmm24,%zmm11\nvmulps 888(%rdi){1to16},%zmm24,%zmm21\n"
 "vmulps 824(%rdi){1to16},%zmm24,%zmm20\nvpslld $1,%ymm1,%ymm2\nvmulps 1016(%rdi){1to16},%zmm24,%zmm23\n"
 "vmovups 320(%rsi),%zmm24\nvmulps %zmm24,%zmm25,%zmm28\nvpslld $1,%zmm24,%zmm27\n"
 "vsubps 396(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm14\nvpmaxud %ymm2,%ymm6,%ymm6\n"
 "vunpcklpd %ymm1,%ymm0,%ymm2\nvpmaxud %zmm26,%zmm27,%zmm27\nvunpckhpd %ymm1,%ymm0,%ymm0\nvmovups 200(%rdi),%ymm1\n"
 "vsubps 652(%rdi){1to16},%zmm24,%zmm30\nvmulps %ymm2,%ymm0,%ymm3\nvmovups 136(%rdi),%ymm0\n"
 "vsubps 660(%rdi){1to16},%zmm25,%zmm29\nvpslld $1,%ymm0,%ymm2\nvpmaxud %ymm2,%ymm6,%ymm6\nvpslld $1,%ymm1,%ymm2\n"
 "vpmaxud %ymm2,%ymm6,%ymm6\nvfnmadd231ps %zmm30,%zmm29,%zmm18\nvsubps 780(%rdi){1to16},%zmm24,%zmm30\n"
 "vunpcklpd %ymm1,%ymm0,%ymm2\nvunpckhpd %ymm1,%ymm0,%ymm0\nvmulps %ymm2,%ymm0,%ymm4\n"
 "vshufps $136,%ymm4,%ymm3,%ymm0\nvsubps 788(%rdi){1to16},%zmm25,%zmm29\nvshufps $221,%ymm4,%ymm3,%ymm1\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm20\nvsubps 268(%rdi){1to16},%zmm24,%zmm30\nvsubps 276(%rdi){1to16},%zmm25,%zmm29\n"
 "vaddps %ymm1,%ymm0,%ymm0\nvfnmadd231ps %zmm30,%zmm29,%zmm12\nvsubps 908(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 916(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm22\nvsubps 140(%rdi){1to16},%zmm24,%zmm30\n"
 "vextractf128 $1,%ymm0,%xmm1\nvsubps 148(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm10\n"
 "vsubps 532(%rdi){1to16},%zmm25,%zmm29\nvaddps %xmm1,%xmm0,%xmm0\nvsubps 524(%rdi){1to16},%zmm24,%zmm30\n"
 "vmovups %xmm0, -128(%rsp)\nvfnmadd231ps %zmm30,%zmm29,%zmm16\nvsubps 460(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 468(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm15\nvsubps 588(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 596(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm17\nvsubps 972(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 980(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm23\nvsubps 12(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 20(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm8\nvsubps 332(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 340(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm13\nvsubps 204(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 212(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm11\nvsubps 84(%rdi){1to16},%zmm25,%zmm29\n"
 "vsubps 76(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm9\nvsubps 852(%rdi){1to16},%zmm25,%zmm29\n"
 "vmovups 264(%rdi),%ymm0\nvsubps 844(%rdi){1to16},%zmm24,%zmm30\nvpslld $1,%ymm0,%ymm2\nvmovups 328(%rdi),%ymm1\n"
 "vpmaxud %ymm2,%ymm6,%ymm6\nvpslld $1,%ymm1,%ymm2\nvfnmadd231ps %zmm30,%zmm29,%zmm21\n"
 "vsubps 724(%rdi){1to16},%zmm25,%zmm29\nvsubps 716(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm19\n"
 "vpmaxud %ymm2,%ymm6,%ymm6\nvunpcklpd %ymm1,%ymm0,%ymm2\nvmovups 64(%rsi),%zmm24\n"
 "vfmadd231ps 708(%rdi){1to16},%zmm24,%zmm19\nvfmadd231ps 644(%rdi){1to16},%zmm24,%zmm18\n"
 "vfmadd231ps 4(%rdi){1to16},%zmm24,%zmm8\nvfmadd231ps 260(%rdi){1to16},%zmm24,%zmm12\n"
 "vunpckhpd %ymm1,%ymm0,%ymm0\nvfmadd231ps 772(%rdi){1to16},%zmm24,%zmm20\n"
 "vfmadd231ps 452(%rdi){1to16},%zmm24,%zmm15\nvfmadd231ps 836(%rdi){1to16},%zmm24,%zmm21\n"
 "vmulps %ymm2,%ymm0,%ymm3\nvfmadd231ps 900(%rdi){1to16},%zmm24,%zmm22\n"
 "vfmadd231ps 964(%rdi){1to16},%zmm24,%zmm23\nvfmadd231ps 132(%rdi){1to16},%zmm24,%zmm10\nvmovups 456(%rdi),%ymm1\n"
 "vfmadd231ps 196(%rdi){1to16},%zmm24,%zmm11\nvmovups 392(%rdi),%ymm0\nvfmadd231ps 580(%rdi){1to16},%zmm24,%zmm17\n"
 "vfmadd231ps 324(%rdi){1to16},%zmm24,%zmm13\nvfmadd231ps 68(%rdi){1to16},%zmm24,%zmm9\n"
 "vfmadd231ps 516(%rdi){1to16},%zmm24,%zmm16\nvmovups 256(%rsi),%zmm25\nvsubps 392(%rdi){1to16},%zmm25,%zmm29\n"
 "vpslld $1,%ymm0,%ymm2\nvfmadd231ps 388(%rdi){1to16},%zmm24,%zmm14\nvpmaxud %ymm2,%ymm6,%ymm6\n"
 "vpslld $1,%ymm1,%ymm2\nvmovups 768(%rsi),%zmm24\nvfmadd231ps 944(%rdi){1to16},%zmm24,%zmm22\n"
 "vfmadd231ps 304(%rdi){1to16},%zmm24,%zmm12\nvfmadd231ps 624(%rdi){1to16},%zmm24,%zmm17\n"
 "vfmadd231ps 1008(%rdi){1to16},%zmm24,%zmm23\nvfmadd231ps 48(%rdi){1to16},%zmm24,%zmm8\n"
 "vfmadd231ps 816(%rdi){1to16},%zmm24,%zmm20\nvfmadd231ps 112(%rdi){1to16},%zmm24,%zmm9\n"
 "vfmadd231ps 752(%rdi){1to16},%zmm24,%zmm19\nvfmadd231ps 560(%rdi){1to16},%zmm24,%zmm16\n"
 "vpmaxud %ymm2,%ymm6,%ymm6\nvfmadd231ps 880(%rdi){1to16},%zmm24,%zmm21\n"
 "vfmadd231ps 176(%rdi){1to16},%zmm24,%zmm10\nvunpcklpd %ymm1,%ymm0,%ymm2\n"
 "vfmadd231ps 432(%rdi){1to16},%zmm24,%zmm14\nvfmadd231ps 688(%rdi){1to16},%zmm24,%zmm18\n"
 "vfmadd231ps 240(%rdi){1to16},%zmm24,%zmm11\nvunpckhpd %ymm1,%ymm0,%ymm0\n"
 "vfmadd231ps 496(%rdi){1to16},%zmm24,%zmm15\nvfmadd231ps 368(%rdi){1to16},%zmm24,%zmm13\n"
 "vmulps %ymm2,%ymm0,%ymm4\nvmovups 128(%rsi),%zmm24\nvfmadd231ps %zmm24,%zmm25,%zmm28\n"
 "vshufps $136,%ymm4,%ymm3,%ymm0\nvsubps 400(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm14\n"
 "vsubps 656(%rdi){1to16},%zmm24,%zmm30\nvpslld $1,%zmm24,%zmm26\nvpmaxud %zmm26,%zmm27,%zmm27\n"
 "vpslld $1,%zmm25,%zmm26\nvshufps $221,%ymm4,%ymm3,%ymm1\nvsubps 648(%rdi){1to16},%zmm25,%zmm29\n"
 "vpmaxud %zmm26,%zmm27,%zmm27\nvaddps %ymm1,%ymm0,%ymm0\nvfnmadd231ps %zmm30,%zmm29,%zmm18\n"
 "vsubps 776(%rdi){1to16},%zmm25,%zmm29\nvsubps 784(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm20\n"
 "vsubps 264(%rdi){1to16},%zmm25,%zmm29\nvextractf128 $1,%ymm0,%xmm1\nvsubps 272(%rdi){1to16},%zmm24,%zmm30\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm12\nvsubps 912(%rdi){1to16},%zmm24,%zmm30\nvaddps %xmm1,%xmm0,%xmm0\n"
 "vmovups %xmm0, -112(%rsp)\nvsubps 904(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm22\n"
 "vsubps 144(%rdi){1to16},%zmm24,%zmm30\nvsubps 136(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm10\n"
 "vsubps 520(%rdi){1to16},%zmm25,%zmm29\nvsubps 528(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm16\n"
 "vsubps 464(%rdi){1to16},%zmm24,%zmm30\nvsubps 456(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm15\n"
 "vsubps 584(%rdi){1to16},%zmm25,%zmm29\nvsubps 592(%rdi){1to16},%zmm24,%zmm30\nvmovups 520(%rdi),%ymm0\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm17\nvpslld $1,%ymm0,%ymm2\nvmovups 584(%rdi),%ymm1\n"
 "vsubps 976(%rdi){1to16},%zmm24,%zmm30\nvpmaxud %ymm2,%ymm6,%ymm6\nvsubps 968(%rdi){1to16},%zmm25,%zmm29\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm23\nvsubps 16(%rdi){1to16},%zmm24,%zmm30\nvsubps 8(%rdi){1to16},%zmm25,%zmm29\n"
 "vpslld $1,%ymm1,%ymm2\nvpmaxud %ymm2,%ymm6,%ymm6\nvunpcklpd %ymm1,%ymm0,%ymm2\nvfnmadd231ps %zmm30,%zmm29,%zmm8\n"
 "vsubps 336(%rdi){1to16},%zmm24,%zmm30\nvunpckhpd %ymm1,%ymm0,%ymm0\nvsubps 328(%rdi){1to16},%zmm25,%zmm29\n"
 "vmulps %ymm2,%ymm0,%ymm3\nvmovups 648(%rdi),%ymm0\nvfnmadd231ps %zmm30,%zmm29,%zmm13\n"
 "vsubps 200(%rdi){1to16},%zmm25,%zmm29\nvsubps 208(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm11\n"
 "vmovups 712(%rdi),%ymm1\nvpslld $1,%ymm0,%ymm2\nvsubps 72(%rdi){1to16},%zmm25,%zmm29\nvpmaxud %ymm2,%ymm6,%ymm6\n"
 "vpslld $1,%ymm1,%ymm2\nvsubps 80(%rdi){1to16},%zmm24,%zmm30\nvpmaxud %ymm2,%ymm6,%ymm6\n"
 "vunpcklpd %ymm1,%ymm0,%ymm2\nvfnmadd231ps %zmm30,%zmm29,%zmm9\nvsubps 848(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 840(%rdi){1to16},%zmm25,%zmm29\nvunpckhpd %ymm1,%ymm0,%ymm0\nvmulps %ymm2,%ymm0,%ymm4\n"
 "vshufps $221,%ymm4,%ymm3,%ymm1\nvshufps $136,%ymm4,%ymm3,%ymm0\nvaddps %ymm1,%ymm0,%ymm0\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm21\nvsubps 712(%rdi){1to16},%zmm25,%zmm29\nvsubps 720(%rdi){1to16},%zmm24,%zmm30\n"
 "vmovups 960(%rsi),%zmm24\nvfmadd231ps 316(%rdi){1to16},%zmm24,%zmm12\n"
 "vfmadd231ps 444(%rdi){1to16},%zmm24,%zmm14\nvfmadd231ps 828(%rdi){1to16},%zmm24,%zmm20\n"
 "vfmadd231ps 892(%rdi){1to16},%zmm24,%zmm21\nvfmadd231ps 636(%rdi){1to16},%zmm24,%zmm17\n"
 "vfmadd231ps 1020(%rdi){1to16},%zmm24,%zmm23\nvfmadd231ps 508(%rdi){1to16},%zmm24,%zmm15\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm19\nvfmadd231ps 124(%rdi){1to16},%zmm24,%zmm9\n"
 "vfmadd231ps 572(%rdi){1to16},%zmm24,%zmm16\nvextractf128 $1,%ymm0,%xmm1\n"
 "vfmadd231ps 252(%rdi){1to16},%zmm24,%zmm11\nvfmadd231ps 380(%rdi){1to16},%zmm24,%zmm13\n"
 "vfmadd231ps 60(%rdi){1to16},%zmm24,%zmm8\nvfmadd231ps 188(%rdi){1to16},%zmm24,%zmm10\n"
 "vfmadd231ps 764(%rdi){1to16},%zmm24,%zmm19\nvaddps %xmm1,%xmm0,%xmm0\nvmovups 384(%rsi),%zmm25\n"
 "vmovups %xmm0, -96(%rsp)\nvfmadd231ps 956(%rdi){1to16},%zmm24,%zmm22\nvsubps 416(%rdi){1to16},%zmm25,%zmm29\n"
 "vfmadd231ps 700(%rdi){1to16},%zmm24,%zmm18\nvmovups 640(%rsi),%zmm24\n"
 "vfmadd231ps 232(%rdi){1to16},%zmm24,%zmm11\nvfmadd231ps 744(%rdi){1to16},%zmm24,%zmm19\n"
 "vfmadd231ps 616(%rdi){1to16},%zmm24,%zmm17\nvfmadd231ps 872(%rdi){1to16},%zmm24,%zmm21\n"
 "vfmadd231ps 40(%rdi){1to16},%zmm24,%zmm8\nvfmadd231ps 104(%rdi){1to16},%zmm24,%zmm9\n"
 "vfmadd231ps 296(%rdi){1to16},%zmm24,%zmm12\nvfmadd231ps 168(%rdi){1to16},%zmm24,%zmm10\n"
 "vfmadd231ps 424(%rdi){1to16},%zmm24,%zmm14\nvfmadd231ps 680(%rdi){1to16},%zmm24,%zmm18\n"
 "vfmadd231ps 360(%rdi){1to16},%zmm24,%zmm13\nvfmadd231ps 936(%rdi){1to16},%zmm24,%zmm22\n"
 "vfmadd231ps 808(%rdi){1to16},%zmm24,%zmm20\nvfmadd231ps 552(%rdi){1to16},%zmm24,%zmm16\n"
 "vfmadd231ps 488(%rdi){1to16},%zmm24,%zmm15\nvfmadd231ps 1000(%rdi){1to16},%zmm24,%zmm23\n"
 "vmovups 512(%rsi),%zmm24\nvsubps 408(%rdi){1to16},%zmm24,%zmm30\nvpslld $1,%zmm24,%zmm26\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm14\nvpmaxud %zmm26,%zmm27,%zmm27\nvfmadd231ps %zmm24,%zmm25,%zmm28\n"
 "vpslld $1,%zmm25,%zmm26\nvpmaxud %zmm26,%zmm27,%zmm27\nvsubps 664(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 672(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm18\nvsubps 800(%rdi){1to16},%zmm25,%zmm29\n"
 "vsubps 792(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm20\nvsubps 280(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 288(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm12\nvsubps 920(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 928(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm22\nvsubps 160(%rdi){1to16},%zmm25,%zmm29\n"
 "vsubps 152(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm10\nvsubps 536(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 544(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm16\nvsubps 480(%rdi){1to16},%zmm25,%zmm29\n"
 "vsubps 472(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm15\nvsubps 608(%rdi){1to16},%zmm25,%zmm29\n"
 "vsubps 600(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm17\nvsubps 984(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 992(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm23\nvsubps 24(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 32(%rdi){1to16},%zmm25,%zmm29\nvfnmadd231ps %zmm30,%zmm29,%zmm8\nvsubps 352(%rdi){1to16},%zmm25,%zmm29\n"
 "vsubps 344(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm13\nvsubps 224(%rdi){1to16},%zmm25,%zmm29\n"
 "vsubps 216(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm11\nvsubps 96(%rdi){1to16},%zmm25,%zmm29\n"
 "vsubps 88(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm9\nvsubps 856(%rdi){1to16},%zmm24,%zmm30\n"
 "vsubps 864(%rdi){1to16},%zmm25,%zmm29\nvmovups 776(%rdi),%ymm0\nvpslld $1,%ymm0,%ymm2\nvmovups 840(%rdi),%ymm1\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm21\nvpmaxud %ymm2,%ymm6,%ymm6\nvsubps 736(%rdi){1to16},%zmm25,%zmm29\n"
 "vpslld $1,%ymm1,%ymm2\nvsubps 728(%rdi){1to16},%zmm24,%zmm30\nvpmaxud %ymm2,%ymm6,%ymm6\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm19\nvunpcklpd %ymm1,%ymm0,%ymm2\nvmovups 704(%rsi),%zmm24\n"
 "vfmadd231ps 876(%rdi){1to16},%zmm24,%zmm21\nvfmadd231ps 428(%rdi){1to16},%zmm24,%zmm14\n"
 "vfmadd231ps 364(%rdi){1to16},%zmm24,%zmm13\nvfmadd231ps 748(%rdi){1to16},%zmm24,%zmm19\n"
 "vfmadd231ps 44(%rdi){1to16},%zmm24,%zmm8\nvfmadd231ps 492(%rdi){1to16},%zmm24,%zmm15\n"
 "vfmadd231ps 812(%rdi){1to16},%zmm24,%zmm20\nvfmadd231ps 300(%rdi){1to16},%zmm24,%zmm12\n"
 "vfmadd231ps 684(%rdi){1to16},%zmm24,%zmm18\nvfmadd231ps 940(%rdi){1to16},%zmm24,%zmm22\n"
 "vunpckhpd %ymm1,%ymm0,%ymm0\nvfmadd231ps 236(%rdi){1to16},%zmm24,%zmm11\n"
 "vfmadd231ps 556(%rdi){1to16},%zmm24,%zmm16\nvfmadd231ps 108(%rdi){1to16},%zmm24,%zmm9\nvmovups 448(%rsi),%zmm25\n"
 "vfmadd231ps 620(%rdi){1to16},%zmm24,%zmm17\nvfmadd231ps 172(%rdi){1to16},%zmm24,%zmm10\nvmovups 968(%rdi),%ymm1\n"
 "vmulps %ymm2,%ymm0,%ymm3\nvsubps 420(%rdi){1to16},%zmm25,%zmm29\nvfmadd231ps 1004(%rdi){1to16},%zmm24,%zmm23\n"
 "vmovups 832(%rsi),%zmm24\nvfmadd231ps 948(%rdi){1to16},%zmm24,%zmm22\n"
 "vfmadd231ps 756(%rdi){1to16},%zmm24,%zmm19\nvfmadd231ps 692(%rdi){1to16},%zmm24,%zmm18\n"
 "vfmadd231ps 1012(%rdi){1to16},%zmm24,%zmm23\nvfmadd231ps 500(%rdi){1to16},%zmm24,%zmm15\n"
 "vfmadd231ps 884(%rdi){1to16},%zmm24,%zmm21\nvfmadd231ps 244(%rdi){1to16},%zmm24,%zmm11\n"
 "vfmadd231ps 564(%rdi){1to16},%zmm24,%zmm16\nvfmadd231ps 820(%rdi){1to16},%zmm24,%zmm20\n"
 "vfmadd231ps 308(%rdi){1to16},%zmm24,%zmm12\nvfmadd231ps 436(%rdi){1to16},%zmm24,%zmm14\n"
 "vfmadd231ps 628(%rdi){1to16},%zmm24,%zmm17\nvfmadd231ps 116(%rdi){1to16},%zmm24,%zmm9\n"
 "vfmadd231ps 372(%rdi){1to16},%zmm24,%zmm13\nvfmadd231ps 52(%rdi){1to16},%zmm24,%zmm8\n"
 "vfmadd231ps 180(%rdi){1to16},%zmm24,%zmm10\nvmovups 576(%rsi),%zmm24\nvsubps 412(%rdi){1to16},%zmm24,%zmm30\n"
 "vfmadd231ps %zmm24,%zmm25,%zmm28\nvmovups 904(%rdi),%ymm0\nvfnmadd231ps %zmm30,%zmm29,%zmm14\n"
 "vsubps 668(%rdi){1to16},%zmm24,%zmm30\nvsubps 676(%rdi){1to16},%zmm25,%zmm29\nvpslld $1,%zmm24,%zmm26\n"
 "vpslld $1,%ymm0,%ymm2\nvfnmadd231ps %zmm30,%zmm29,%zmm18\nvpmaxud %ymm2,%ymm6,%ymm6\n"
 "vsubps 796(%rdi){1to16},%zmm24,%zmm30\nvsubps 804(%rdi){1to16},%zmm25,%zmm29\nvpslld $1,%ymm1,%ymm2\n"
 "vpmaxud %zmm26,%zmm27,%zmm27\nvfnmadd231ps %zmm30,%zmm29,%zmm20\nvpslld $1,%zmm25,%zmm26\n"
 "vpmaxud %zmm26,%zmm27,%zmm27\nvsubps 292(%rdi){1to16},%zmm25,%zmm29\nvpmaxud %ymm2,%ymm6,%ymm6\n"
 "vsubps 284(%rdi){1to16},%zmm24,%zmm30\nvunpcklpd %ymm1,%ymm0,%ymm2\nvunpckhpd %ymm1,%ymm0,%ymm0\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm12\nvsubps 924(%rdi){1to16},%zmm24,%zmm30\nvsubps 932(%rdi){1to16},%zmm25,%zmm29\n"
 "vmulps %ymm2,%ymm0,%ymm4\nvfnmadd231ps %zmm30,%zmm29,%zmm22\nvshufps $136,%ymm4,%ymm3,%ymm0\n"
 "vshufps $221,%ymm4,%ymm3,%ymm1\nvaddps %ymm1,%ymm0,%ymm0\nvextractf128 $1,%ymm0,%xmm1\nvpsrld $24,%zmm27,%zmm27\n"
 "vpsrld $24,%ymm6,%ymm6\nvsubps 164(%rdi){1to16},%zmm25,%zmm29\nvaddps %xmm1,%xmm0,%xmm0\n"
 "vmovups %xmm0, -80(%rsp)\nvpcmpeqd %ymm2,%ymm2,%ymm2\nvextracti64x4 $1,%zmm27,%ymm0\n"
 "vsubps 156(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm10\nvpsrld $25,%ymm2,%ymm2\n"
 "vsubps 548(%rdi){1to16},%zmm25,%zmm29\nvpmaxud %ymm27,%ymm0,%ymm0\nvpsubd %ymm0,%ymm6,%ymm0\n"
 "vpsubd %ymm2,%ymm6,%ymm6\nvpabsd %ymm0,%ymm0\nvpsrld $2,%ymm0,%ymm0\nvpabsd %ymm6,%ymm6\n"
 "vsubps 540(%rdi){1to16},%zmm24,%zmm30\nvfnmadd231ps %zmm30,%zmm29,%zmm16\nvsubps 476(%rdi){1to16},%zmm24,%zmm30\n"
 "vpsrld $5,%ymm6,%ymm6\nvsubps 484(%rdi){1to16},%zmm25,%zmm29\nvpor %ymm6,%ymm0,%ymm7\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm15\nvsubps 604(%rdi){1to16},%zmm24,%zmm30\nvsubps 612(%rdi){1to16},%zmm25,%zmm29\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm17\nvsubps 996(%rdi){1to16},%zmm25,%zmm29\nvsubps 988(%rdi){1to16},%zmm24,%zmm30\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm23\nvsubps 36(%rdi){1to16},%zmm25,%zmm29\nvsubps 28(%rdi){1to16},%zmm24,%zmm30\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm8\nvsubps 348(%rdi){1to16},%zmm24,%zmm30\nvsubps 356(%rdi){1to16},%zmm25,%zmm29\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm13\nvsubps 228(%rdi){1to16},%zmm25,%zmm29\nvsubps 220(%rdi){1to16},%zmm24,%zmm30\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm11\nvsubps 100(%rdi){1to16},%zmm25,%zmm29\nvsubps 92(%rdi){1to16},%zmm24,%zmm30\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm9\nvsubps 860(%rdi){1to16},%zmm24,%zmm30\nvsubps 868(%rdi){1to16},%zmm25,%zmm29\n"
 "vfnmadd231ps %zmm30,%zmm29,%zmm21\nvsubps 740(%rdi){1to16},%zmm25,%zmm29\nvsubps 732(%rdi){1to16},%zmm24,%zmm30\n"
 "vmovups 0(%rsi),%zmm24\nvfmadd231ps 640(%rdi){1to16},%zmm24,%zmm18\nvfmadd231ps 384(%rdi){1to16},%zmm24,%zmm14\n"
 "vfmadd231ps 512(%rdi){1to16},%zmm24,%zmm16\nvfmadd231ps 0(%rdi){1to16},%zmm24,%zmm8\n"
 "vfmadd231ps 128(%rdi){1to16},%zmm24,%zmm10\nvfmadd231ps 448(%rdi){1to16},%zmm24,%zmm15\n"
 "vfmadd231ps 192(%rdi){1to16},%zmm24,%zmm11\nvfnmadd231ps %zmm30,%zmm29,%zmm19\n"
 "vfmadd231ps 256(%rdi){1to16},%zmm24,%zmm12\nvfmadd231ps 64(%rdi){1to16},%zmm24,%zmm9\n"
 "vfmadd231ps 832(%rdi){1to16},%zmm24,%zmm21\nvfmadd231ps 768(%rdi){1to16},%zmm24,%zmm20\n"
 "vfmadd231ps 896(%rdi){1to16},%zmm24,%zmm22\nvfmadd231ps 960(%rdi){1to16},%zmm24,%zmm23\n"
 "vfmadd231ps 704(%rdi){1to16},%zmm24,%zmm19\nvfmadd231ps 576(%rdi){1to16},%zmm24,%zmm17\n"
 "vfmadd231ps 320(%rdi){1to16},%zmm24,%zmm13\nvptest %ymm7,%ymm7\njne tg_slow\nvaddps %zmm28,%zmm15,%zmm15\n"
 "vaddps %zmm28,%zmm22,%zmm22\nvaddps %zmm28,%zmm10,%zmm10\nvaddps %zmm28,%zmm14,%zmm14\n"
 "vaddps %zmm28,%zmm12,%zmm12\nvaddps %zmm28,%zmm17,%zmm17\nvaddps -120(%rsp){1to16},%zmm10,%zmm10\n"
 "vaddps %zmm28,%zmm21,%zmm21\nvaddps %zmm28,%zmm18,%zmm18\nvaddps %zmm28,%zmm20,%zmm20\n"
 "vaddps %zmm28,%zmm16,%zmm16\nvaddps -92(%rsp){1to16},%zmm17,%zmm17\nvaddps %zmm28,%zmm19,%zmm19\n"
 "vmovups %zmm17, 576(%rdx)\nvaddps -72(%rsp){1to16},%zmm22,%zmm22\nvaddps -88(%rsp){1to16},%zmm18,%zmm18\n"
 "vaddps %zmm28,%zmm8,%zmm8\nvaddps %zmm28,%zmm9,%zmm9\nvaddps %zmm28,%zmm11,%zmm11\n"
 "vaddps -84(%rsp){1to16},%zmm19,%zmm19\nvaddps -80(%rsp){1to16},%zmm20,%zmm20\nvmovups %zmm10, 128(%rdx)\n"
 "vaddps %zmm28,%zmm23,%zmm23\nvmovups %zmm22, 896(%rdx)\nvaddps %zmm28,%zmm13,%zmm13\n"
 "vaddps -68(%rsp){1to16},%zmm23,%zmm23\nvaddps -108(%rsp){1to16},%zmm13,%zmm13\n"
 "vaddps -76(%rsp){1to16},%zmm21,%zmm21\nvaddps -104(%rsp){1to16},%zmm14,%zmm14\nvmovups %zmm13, 320(%rdx)\n"
 "vmovups %zmm21, 832(%rdx)\nvmovups %zmm23, 960(%rdx)\nvaddps -96(%rsp){1to16},%zmm16,%zmm16\n"
 "vmovups %zmm14, 384(%rdx)\nvaddps -124(%rsp){1to16},%zmm9,%zmm9\nvmovups %zmm19, 704(%rdx)\n"
 "vmovups %zmm18, 640(%rdx)\nvmovups %zmm20, 768(%rdx)\nvmovups %zmm16, 512(%rdx)\n"
 "vaddps -128(%rsp){1to16},%zmm8,%zmm8\nvmovups %zmm8, 0(%rdx)\nvaddps -100(%rsp){1to16},%zmm15,%zmm15\n"
 "vmovups %zmm9, 64(%rdx)\nvmovups %zmm15, 448(%rdx)\nvaddps -116(%rsp){1to16},%zmm11,%zmm11\n"
 "vmovups %zmm11, 192(%rdx)\nvaddps -112(%rsp){1to16},%zmm12,%zmm12\nvmovups %zmm12, 256(%rdx)\nvzeroupper\nret\n"
 ".size challenge_gemm, .-challenge_gemm\n"
);
#else
/* SohaibAli9. Rephase the first panel for the public dispatcher.
 * Drop the entry shld, keep the later one and pad the first panel. */
/* Wave 5 by SohaibAli9. Same arithmetic as the Wave 4 final path, including
 * the alternate k permutation. Use unaligned vector loads at every alignment.
 * Removed the stack copy of B. The entry and guard below supersede earlier notes.
 * Guard: combine the three A and two B correction vectors separately.
 * Recheck when any magnitude lies outside [2^-13,8). Cancellation can cause a recheck.
 * Placement follows the page-offset experiments of saatvik-viniak #33848
 * and kamenlevi #30247 (MIT). No static scratch buffers. */
/* Wave 4 by SohaibAli9, from Wave 50 below (MIT, all notices kept). Arithmetic as in Wave 48.
 * - Two copies of the main path, picked by bit 5 of A xor B. When A and B sit on opposite 32-byte halves of a line, the
 *   second copy takes k in the order k xor 8. Loads then meet the same L1 banks as in the first copy.
 * - New guard. The bits of eight column sums are subtracted from those of eight row sums, which gives the logarithm of their ratio.
 *   One ratio within 2^7 is enough to go on, otherwise n16_recheck_fp64 looks at A and B as before. This finds a mismatch in scale
 *   between the whole of A and the whole of B, at any common scale. It does not look for one large row or column.
 * - The order of all instructions was searched again by timing on Zen 3 over unrelated page offsets.
 * B off 32 bytes: the Wave 50 path with its own guard, unchanged. */
/* Wave 50 by SohaibAli9. Wave 49 with its guard ops moved. Taking the two maxima in one block cost about 5% of a call
 * on Zen 3, because the ops form one long chain. They are now spread among the last instructions, at places found by timing on
 * Zen 3. Same sums, limits and slow path, and results are bit-identical to Wave 49. All other instructions keep their order
 * and registers. The notice of Wave 49 follows; its remark on where the guard sits is out of date. */
/* Wave 49 by SohaibAli9, fast guard. The Winograd pairs add entries of A to
 * entries of B, so they lose accuracy when the two differ greatly in size.
 * C holds the 12 row sums of A and the 16 column sums of B until the last
 * eight stores. Just before those, the largest of each kind is taken, and after
 * them the two are compared. If they are zero, not finite, extreme or more than
 * 64x apart (8x in scale), n16_recheck_fp64 takes exact maxima and recomputes C
 * in double precision unless they match. Every Wave 48 instruction is unchanged
 * and in the same order. Testing the correction sums follows kamenlevi #30247
 * and saatvik-viniak #29809 (MIT), which use one sum of each kind.
 * Earlier notices follow and describe older versions. */
/* Wave 48 by SohaibAli9. B not aligned to 32 bytes: now the design of the
 * aligned path (four Winograd pairs in each later panel) instead of two. The
 * first panel saves every B vector to an aligned stack copy after loading it,
 * and the later panels read the copy. Order refined by timing on Zen 3.
 * FP32 reduction order on that path differs from Wave 42.
 * Aligned B: Wave 47, unchanged. Earlier notices follow and describe older
 * versions. */
/* Wave 47 by SohaibAli9. Aligned B: the arithmetic of Wave 42 with
 * staggered panel seams. Each row of a panel is finished, stored and restarted
 * in turn over one shared column, instead of all rows together. The order was
 * then refined by timing changes in groups on Zen 3, mostly with the same change
 * made in all three later panels.
 * B not aligned to 32 bytes: the Wave 42 path, unchanged.
 * FP32 reduction order differs from Wave 42. Earlier notices follow and
 * describe older versions. */
/* Wave 36 by SohaibAli9, h3_2. Retains the Wave 33 FP32 reduction order.
 * Check B after two B vectors and one A broadcast. Aligned B uses the
 * original body. For other B addresses, save each vector on first use
 * and read its aligned stack slot on subsequent panels.
 * The scratch path preserves rsp in r9 and uses 1024 bytes in a frame
 * of at most 4095 bytes. It makes no calls. Earlier notices follow. */
/* Wave 33 by SohaibAli9. Split final accumulator chains and recombine by addition.
 * The new reduction order can change FP32 rounding. Earlier notices follow. */
/* Wave 33. s252 */
/* Wave 29. Final panel scheduling from Wave 27. */
/* Wave 27. Joint B reuse, Wave 005 factor swap and whole-call schedule.
 * The carry variant also swaps K1 and K9 in panel zero, changing FP32 order.
 * Earlier notices follow. */
/* Changes by SohaibAli9. N=16 AVX2/FMA, complete call scheduled by measurement
 * on Zen 3.
 * Starts from Lexovian #24234 (C used as scratch, first panel direct, two
 * Winograd pairs in each later panel). The order of every instruction in the
 * call, across panel boundaries, was searched with timed runs of the complete
 * call. Register names follow from the order. The order of additions into each
 * output element is unchanged, so results are bit-identical to #14037.
 * #14037 itself derives from apullin #12600 through saatvik-viniak #12980.
 * Earlier notices follow.
 */
/* Derived from autoprize entries #14329 (apullin), #14037 (saatvik-viniak), and #22128 (SohaibAli9), MIT-licensed.
 * WERR Zen 3 Milan N=16 in-place C scratch + FP-domain SEED16 + destructive PAIR16 microarchitecture upgrade by Lexovian.
 */
/* SPDX-License-Identifier: MIT
 * Derived from apullin champ_n16_v6 and saatvik-viniak #14037.
 * Schedule the B half-row loads around independent row products.
 * Based on cedarloop27 #12138, tcb_dna #12334, saatvik-viniak #12223,
 * and apullin's champ_n16_v4. Copyright (c) 2026 AutoPrize contributors.
 * Keep (4,6) and (5,7) corrections in the first panel's direct stream.
 * For each of the last three panels, seed the next two accumulators
 * as soon as their predecessors have been stored. In the final panel
 * each completed row is written immediately.
 *
 * Mixed direct and Winograd panels inspired by saatvik-viniak #10218
 * and #9888, tcb_dna #9805/#9357/#2669, apullin #9295/#7393,
 * sgemm-claude #1632, Thijs-Missiaen #1792, saatvik-viniak #2999
 * and tugay #3225.
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize contributors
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
/* Terry-Ding, AutoPrize N=16, MIT. The two direct row pairs form
 * column corrections as they consume B, plus the row corrections and
 * scale checks for the remaining 12 rows. C holds private temporaries
 * until the final stores. AVX2 later panels and FP64 recheck adapted
 * from SohaibAli9 #34156 (MIT, full notices above). Earlier guard and
 * schedule notes are superseded. Other shapes use the original C path.
 * Conservative bitwise bound and matched witnesses from the paired input lanes.
 */
__asm__(
".text\n.p2align 12\n.Lslow: jmp tg_slow\n.skip 18,0x90\n.globl challenge_gemm\n.type challenge_gemm,@function\n"
"challenge_gemm:\ncmpl $16,%ecx\njne .Lslow\ncmpl $16,%r8d\njne .Lslow\ncmpl $16,%r9d\n"
"jne .Lslow\n.macro qa args:vararg\nvaddps \\args\n.endm\n.macro qb args:vararg\nvblendps \\args\n"
".endm\n.macro qc args:vararg\nvbroadcastss \\args\n.endm\n.macro qd args:vararg\nvfmadd231ps \\args\n"
".endm\n.macro qe args:vararg\nvmovshdup \\args\n.endm\n.macro qf args:vararg\nvmovups \\args\n"
".endm\n.macro qg args:vararg\nvmulps \\args\n.endm\n.macro qh args:vararg\nvshufpd \\args\n"
".endm\n.macro qi args:vararg\nvsubps \\args\n.endm\n.macro qj args:vararg\nvfnmadd231ps \\args\n"
".endm\n.macro za a,b,c\nvaddps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zd a,b,c\nvfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n.macro zi a,b,c\nvsubps %ymm\\a,%ymm\\b,%ymm\\c\n.endm\n.macro zj a,b,c\nvfnmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n.macro qz a,b\nlea 0x80(%rdi),%rax\nlea 0x3c0(%rdx),%rcx\nqf 64^\\b(%rsi),%ymm0\nqf 96^\\b(%rsi),%ymm11\n"
"vmovaps %ymm0,%ymm15\nqc (4^\\a)-128(%rax),%ymm12\nqc (132^\\a)-128(%rax),%ymm13\nqg %ymm12,%ymm0,%ymm4\nqg %ymm13,%ymm0,%ymm3\nqg %ymm12,%ymm11,%ymm8\n"
"qg %ymm13,%ymm11,%ymm1\nvpor %ymm11,%ymm15,%ymm15\nqc (68^\\a)-128(%rax),%ymm12\nqc (196^\\a)-128(%rax),%ymm13\nqg %ymm12,%ymm0,%ymm10\nqg %ymm13,%ymm0,%ymm6\n"
"qg %ymm12,%ymm11,%ymm9\nqg %ymm13,%ymm11,%ymm7\nqf 192^\\b(%rsi),%ymm12\nvpor %ymm12,%ymm15,%ymm15\nqg %ymm12,%ymm0,%ymm2\nqf 224^\\b(%rsi),%ymm13\n"
"vpor %ymm13,%ymm15,%ymm15\nqg %ymm13,%ymm11,%ymm5\nqc (12^\\a)-128(%rax),%ymm0\nqc (140^\\a)-128(%rax),%ymm11\nzd 0,12,4\nzd 11,12,3\n"
"zd 0,13,8\nzd 11,13,1\nqc (76^\\a)-128(%rax),%ymm0\nqc (204^\\a)-128(%rax),%ymm11\nzd 0,12,10\nzd 11,12,6\n"
"zd 0,13,9\nzd 11,13,7\nqf 256^\\a(%rdi),%ymm0\nvpor %ymm0,%ymm15,%ymm15\nqf 320^\\a(%rdi),%ymm11\nvpor %ymm11,%ymm15,%ymm15\n"
"qb $204,%ymm11,%ymm0,%ymm13\nqh $5,%ymm11,%ymm0,%ymm0\nqg %ymm0,%ymm13,%ymm0\nqf 384^\\a(%rdi),%ymm11\nvpor %ymm11,%ymm15,%ymm15\nqf 448^\\a(%rdi),%ymm12\n"
"vpor %ymm12,%ymm15,%ymm15\nqb $204,%ymm12,%ymm11,%ymm13\nqh $5,%ymm12,%ymm11,%ymm11\nqg %ymm11,%ymm13,%ymm11\nqb $240,%ymm11,%ymm0,%ymm12\nvperm2f128 $33,%ymm11,%ymm0,%ymm0\n"
"qa %ymm0,%ymm12,%ymm0\nqe %ymm0,%ymm11\nqa %ymm11,%ymm0,%ymm0\nqf %ymm0,(%rcx)\nqf 256^\\b(%rsi),%ymm0\nqf 288^\\b(%rsi),%ymm11\n"
"vpor %ymm0,%ymm15,%ymm15\nqc (16^\\a)-128(%rax),%ymm12\nqc (144^\\a)-128(%rax),%ymm13\nzd 12,0,4\nzd 13,0,3\nzd 12,11,8\n"
"zd 13,11,1\nvpor %ymm11,%ymm15,%ymm15\nqc (80^\\a)-128(%rax),%ymm12\nqc (208^\\a)-128(%rax),%ymm13\nzd 12,0,10\nzd 13,0,6\n"
"zd 12,11,9\nzd 13,11,7\nqf 384^\\b(%rsi),%ymm12\nvpor %ymm12,%ymm15,%ymm15\nzd 12,0,2\nqf 416^\\b(%rsi),%ymm13\n"
"vpor %ymm13,%ymm15,%ymm15\nzd 13,11,5\nqc (24^\\a)-128(%rax),%ymm0\nqc (152^\\a)-128(%rax),%ymm11\nzd 0,12,4\nzd 11,12,3\n"
"zd 0,13,8\nzd 11,13,1\nqc (88^\\a)-128(%rax),%ymm0\nqc (216^\\a)-128(%rax),%ymm11\nzd 0,12,10\nzd 11,12,6\n"
"zd 0,13,9\nzd 11,13,7\nqf 512^\\a(%rdi),%ymm0\nvpor %ymm0,%ymm15,%ymm15\nqf 576^\\a(%rdi),%ymm11\nvpor %ymm11,%ymm15,%ymm15\n"
"qb $204,%ymm11,%ymm0,%ymm13\nqh $5,%ymm11,%ymm0,%ymm0\nqg %ymm0,%ymm13,%ymm0\nqf 640^\\a(%rdi),%ymm11\nvpor %ymm11,%ymm15,%ymm15\nqf 704^\\a(%rdi),%ymm12\n"
"vpor %ymm12,%ymm15,%ymm15\nqb $204,%ymm12,%ymm11,%ymm13\nqh $5,%ymm12,%ymm11,%ymm11\nqg %ymm11,%ymm13,%ymm11\nqb $240,%ymm11,%ymm0,%ymm12\nvperm2f128 $33,%ymm11,%ymm0,%ymm0\n"
"qa %ymm0,%ymm12,%ymm0\nqe %ymm0,%ymm11\nqa %ymm11,%ymm0,%ymm0\nqf %ymm0,-32(%rcx)\nqf 320^\\b(%rsi),%ymm0\nqf 352^\\b(%rsi),%ymm11\n"
"vpor %ymm0,%ymm15,%ymm15\nqc (20^\\a)-128(%rax),%ymm12\nqc (148^\\a)-128(%rax),%ymm13\nzd 12,0,4\nzd 13,0,3\nzd 12,11,8\n"
"zd 13,11,1\nvpor %ymm11,%ymm15,%ymm15\nqc (84^\\a)-128(%rax),%ymm12\nqc (212^\\a)-128(%rax),%ymm13\nzd 12,0,10\nzd 13,0,6\n"
"zd 12,11,9\nzd 13,11,7\nqf 448^\\b(%rsi),%ymm12\nvpor %ymm12,%ymm15,%ymm15\nzd 12,0,2\nqf 480^\\b(%rsi),%ymm13\n"
"vpor %ymm13,%ymm15,%ymm15\nzd 13,11,5\nqc (28^\\a)-128(%rax),%ymm0\nqc (156^\\a)-128(%rax),%ymm11\nzd 0,12,4\nzd 11,12,3\n"
"zd 0,13,8\nzd 11,13,1\nqc (92^\\a)-128(%rax),%ymm0\nqc (220^\\a)-128(%rax),%ymm11\nzd 0,12,10\nzd 11,12,6\n"
"zd 0,13,9\nzd 11,13,7\nqf 768^\\a(%rdi),%ymm0\nvpor %ymm0,%ymm15,%ymm15\nqf 832^\\a(%rdi),%ymm11\nvpor %ymm11,%ymm15,%ymm15\n"
"qb $204,%ymm11,%ymm0,%ymm13\nqh $5,%ymm11,%ymm0,%ymm0\nqg %ymm0,%ymm13,%ymm0\nqf 896^\\a(%rdi),%ymm11\nvpor %ymm11,%ymm15,%ymm15\nqf 960^\\a(%rdi),%ymm12\n"
"vpor %ymm12,%ymm15,%ymm15\nqb $204,%ymm12,%ymm11,%ymm13\nqh $5,%ymm12,%ymm11,%ymm11\nqg %ymm11,%ymm13,%ymm11\nqb $240,%ymm11,%ymm0,%ymm12\nvperm2f128 $33,%ymm11,%ymm0,%ymm0\n"
"qa %ymm0,%ymm12,%ymm0\nqe %ymm0,%ymm11\nqa %ymm11,%ymm0,%ymm0\nqf %ymm0,768(%rdx)\nqf 0^\\b(%rsi),%ymm0\nqf 32^\\b(%rsi),%ymm11\n"
"vpor %ymm0,%ymm15,%ymm15\nqc (0^\\a)-128(%rax),%ymm12\nqc (128^\\a)-128(%rax),%ymm13\nzd 12,0,4\nzd 13,0,3\nzd 12,11,8\n"
"zd 13,11,1\nvpor %ymm11,%ymm15,%ymm15\nqc (64^\\a)-128(%rax),%ymm12\nqc (192^\\a)-128(%rax),%ymm13\nzd 12,0,10\nzd 13,0,6\n"
"zd 12,11,9\nzd 13,11,7\nqf 128^\\b(%rsi),%ymm12\nvpor %ymm12,%ymm15,%ymm15\nzd 12,0,2\nqf 160^\\b(%rsi),%ymm13\n"
"vpor %ymm13,%ymm15,%ymm15\nzd 13,11,5\nqc (8^\\a)-128(%rax),%ymm0\nqc (136^\\a)-128(%rax),%ymm11\nzd 0,12,4\nzd 11,12,3\n"
"zd 0,13,8\nzd 11,13,1\nqc (72^\\a)-128(%rax),%ymm0\nqc (200^\\a)-128(%rax),%ymm11\nzd 0,12,10\nzd 11,12,6\n"
"zd 0,13,9\nzd 11,13,7\nqf %ymm2,-64(%rcx)\nqf %ymm5,-96(%rcx)\nvperm2f128 $1,%ymm15,%ymm15,%ymm11\nvpor %ymm11,%ymm15,%ymm15\n"
"qf .Lsign(%rip),%ymm12\nvpshufd $78,%ymm15,%ymm11\nvpor %ymm11,%ymm15,%ymm15\nvpand 256^\\a(%rdi),%ymm12,%ymm2\nvpshufd $177,%ymm15,%ymm11\nvpand 0^\\b(%rsi),%ymm12,%ymm5\n"
"vpor %ymm11,%ymm15,%ymm15\nvpminud %ymm2,%ymm5,%ymm2\nvpand %ymm12,%ymm15,%ymm15\nvpsubd .Lspan(%rip),%ymm15,%ymm0\nvpsubd .Llo(%rip),%ymm15,%ymm11\nvpcmpgtd %ymm0,%ymm2,%ymm2\n"
"vpsrld $29,%ymm11,%ymm11\nvpxor %ymm12,%ymm12,%ymm12\nvpcmpeqd %ymm12,%ymm11,%ymm11\nvptest %ymm2,%ymm11\nsetz %r9b\nqf 896^\\b(%rsi),%ymm12\n"
"qf 928^\\b(%rsi),%ymm0\nqc (184^\\a)-128(%rax),%ymm2\nzd 2,0,1\nzd 2,12,3\nqc (248^\\a)-128(%rax),%ymm2\nzd 2,0,7\n"
"zd 2,12,6\nqc (120^\\a)-128(%rax),%ymm2\nqc (52^\\a)-128(%rax),%ymm5\nqc (56^\\a)-128(%rax),%ymm11\nzd 2,12,10\nzd 2,0,9\n"
"zd 11,12,4\nqf 864^\\b(%rsi),%ymm2\nqc (116^\\a)-128(%rax),%ymm12\nzd 11,0,8\nqc (244^\\a)-128(%rax),%ymm0\nqf 832^\\b(%rsi),%ymm11\n"
"zd 5,2,8\nqc (172^\\a)-128(%rax),%ymm13\nqc (180^\\a)-128(%rax),%ymm14\nzd 14,2,1\nzd 14,11,3\nzd 0,11,6\n"
"qf 704^\\b(%rsi),%ymm14\nzd 12,11,10\nzd 13,14,3\nqf 736^\\b(%rsi),%ymm15\nzd 0,2,7\nzd 5,11,4\n"
"qc (108^\\a)-128(%rax),%ymm0\nqc (44^\\a)-128(%rax),%ymm5\nqc (236^\\a)-128(%rax),%ymm11\nzd 0,15,9\nzd 13,15,1\nzd 0,14,10\n"
"qf 768^\\b(%rsi),%ymm0\nzd 11,14,6\nzd 5,14,4\nzd 5,15,8\nqf 800^\\b(%rsi),%ymm5\nqc (176^\\a)-128(%rax),%ymm13\n"
"zd 11,15,7\nzd 13,5,1\nzd 12,2,9\nzd 13,0,3\nqc (252^\\a)-128(%rax),%ymm2\nqc (240^\\a)-128(%rax),%ymm11\n"
"qc (104^\\a)-128(%rax),%ymm12\nqc (112^\\a)-128(%rax),%ymm13\nqc (168^\\a)-128(%rax),%ymm14\nzd 13,5,9\nqc (48^\\a)-128(%rax),%ymm15\nzd 15,0,4\n"
"zd 15,5,8\nqf 672^\\b(%rsi),%ymm15\nzd 11,5,7\nzd 13,0,10\nqf 640^\\b(%rsi),%ymm5\nqc (232^\\a)-128(%rax),%ymm13\n"
"zd 14,15,1\nzd 11,0,6\nqc (40^\\a)-128(%rax),%ymm0\nzd 12,15,9\nzd 14,5,3\nzd 13,5,6\n"
"zd 0,5,4\nqc (188^\\a)-128(%rax),%ymm11\nzd 13,15,7\nqf 960^\\b(%rsi),%ymm13\nzd 11,13,3\nzd 0,15,8\n"
"qf 992^\\b(%rsi),%ymm0\nzd 11,0,1\nzd 2,13,6\nzd 12,5,10\nqf 512^\\b(%rsi),%ymm5\nqc (60^\\a)-128(%rax),%ymm11\n"
"qc (224^\\a)-128(%rax),%ymm12\nzd 11,0,8\nqc (124^\\a)-128(%rax),%ymm14\nzd 2,0,7\nzd 14,0,9\nqf 544^\\b(%rsi),%ymm0\n"
"zd 11,13,4\nqf 576^\\b(%rsi),%ymm2\nqc (160^\\a)-128(%rax),%ymm11\nqc (164^\\a)-128(%rax),%ymm15\nzd 11,5,3\nzd 11,0,1\n"
"zd 12,5,6\nzd 12,0,7\nqc (96^\\a)-128(%rax),%ymm11\nzd 11,5,10\nzd 11,0,9\nzd 14,13,10\n"
"qc (32^\\a)-128(%rax),%ymm11\nzd 11,5,4\nzd 11,0,8\nqf 608^\\b(%rsi),%ymm11\nqf -64(%rcx),%ymm12\nzd 15,11,1\n"
"zd 15,2,3\nqf %ymm1,160(%rdx)\nqf %ymm3,128(%rdx)\nqc 24(%rcx),%ymm1\nza 1,12,3\nqf -96(%rcx),%ymm13\n"
"za 1,13,1\nlea 0x180(%rdi),%r8\nqc (484^\\a)-384(%r8),%ymm14\nqc (228^\\a)-128(%rax),%ymm15\nzd 14,2,3\nzd 14,11,1\n"
"zd 15,2,6\nzd 15,11,7\nqf %ymm6,192(%rdx)\nqc 8(%rcx),%ymm6\nza 6,13,14\nqc (356^\\a)-384(%r8),%ymm15\n"
"za 6,12,6\nzd 15,11,14\nzd 15,2,6\nqf %ymm7,224(%rdx)\nqc 16(%rcx),%ymm7\nqc (100^\\a)-128(%rax),%ymm15\n"
"zd 15,2,10\nzd 15,11,9\nqc (420^\\a)-384(%r8),%ymm15\nqf %ymm9,96(%rdx)\nqf %ymm10,64(%rdx)\nza 7,12,9\n"
"za 7,13,7\nzd 15,2,9\nzd 15,11,7\nqc (36^\\a)-128(%rax),%ymm10\nzd 10,11,8\nzd 10,2,4\n"
"qf %ymm4,(%rdx)\nqc (352^\\a)-384(%r8),%ymm4\nqc (%rcx),%ymm10\nza 10,12,12\nza 10,13,10\nqc (292^\\a)-384(%r8),%ymm15\n"
"zd 15,11,10\nzd 15,2,12\nqc (480^\\a)-384(%r8),%ymm2\nzd 2,0,1\nzd 2,5,3\nqf %ymm8,32(%rdx)\n"
"zd 4,5,6\nzd 4,0,14\nqc (416^\\a)-384(%r8),%ymm4\nzd 4,5,9\nzd 4,0,7\nqf 64^\\b(%rsi),%ymm4\n"
"qf 96^\\b(%rsi),%ymm2\nqc (288^\\a)-384(%r8),%ymm8\nzd 8,5,12\nzd 8,0,10\nqc (460^\\a)-384(%r8),%ymm0\nzi 2,0,5\n"
"zi 4,0,11\nqf 224^\\b(%rsi),%ymm0\nqc (452^\\a)-384(%r8),%ymm8\nqf 192^\\b(%rsi),%ymm13\nzi 13,8,15\nzj 15,11,3\n"
"qc (388^\\a)-384(%r8),%ymm11\nzi 0,8,8\nzi 13,11,15\nzj 8,5,1\nqc (396^\\a)-384(%r8),%ymm5\nzi 4,5,8\n"
"zi 2,5,5\nzi 0,11,11\nzj 11,5,7\nzj 15,8,9\nqc (324^\\a)-384(%r8),%ymm5\nqc (332^\\a)-384(%r8),%ymm8\n"
"zi 13,5,11\nzi 4,8,15\nzj 11,15,6\nqc (260^\\a)-384(%r8),%ymm11\nzi 0,5,5\nqc (268^\\a)-384(%r8),%ymm15\n"
"zi 2,8,8\nzj 5,8,14\nzi 2,15,2\nzi 13,11,5\nqc (360^\\a)-384(%r8),%ymm8\nzi 4,15,4\n"
"zi 0,11,0\nqf 256^\\b(%rsi),%ymm11\nqc (488^\\a)-384(%r8),%ymm13\nzj 0,2,10\nzj 5,4,12\nqf 672^\\b(%rsi),%ymm0\n"
"qf 640^\\b(%rsi),%ymm2\nqc (424^\\a)-384(%r8),%ymm4\nqf 384^\\b(%rsi),%ymm5\nzd 13,2,3\nzd 4,2,9\nzd 8,0,14\n"
"zd 13,0,1\nzd 4,0,7\nqc (464^\\a)-384(%r8),%ymm15\nqc (296^\\a)-384(%r8),%ymm13\nzd 8,2,6\nzd 13,0,10\n"
"qc (472^\\a)-384(%r8),%ymm0\nqf 416^\\b(%rsi),%ymm4\nzd 13,2,12\nzi 11,0,2\nzi 4,15,8\nzi 5,15,13\n"
"qc (408^\\a)-384(%r8),%ymm15\nzj 13,2,3\nqf 288^\\b(%rsi),%ymm2\nzi 2,0,0\nzj 8,0,1\nzi 2,15,0\n"
"qc (400^\\a)-384(%r8),%ymm8\nzi 4,8,13\nzi 11,15,15\nzj 13,0,7\nzi 5,8,0\nqc (344^\\a)-384(%r8),%ymm8\n"
"zj 0,15,9\nqc (336^\\a)-384(%r8),%ymm0\nzi 11,8,13\nzi 5,0,15\nzj 15,13,6\nzi 2,8,8\n"
"zi 4,0,0\nqc (272^\\a)-384(%r8),%ymm13\nqc (280^\\a)-384(%r8),%ymm15\nzj 0,8,14\nzi 11,15,0\nzi 4,13,4\n"
"zi 5,13,5\nzi 2,15,2\nzj 5,0,12\nqc (376^\\a)-384(%r8),%ymm0\nqc (492^\\a)-384(%r8),%ymm5\nqf 736^\\b(%rsi),%ymm8\n"
"qf 704^\\b(%rsi),%ymm11\nzd 5,11,3\nqc (364^\\a)-384(%r8),%ymm13\nqf 320^\\b(%rsi),%ymm15\nzj 4,2,10\nqc (300^\\a)-384(%r8),%ymm2\n"
"qc (428^\\a)-384(%r8),%ymm4\nzd 13,8,14\nzd 13,11,6\nqc (440^\\a)-384(%r8),%ymm13\nzd 5,8,1\nzd 4,8,7\n"
"qf 928^\\b(%rsi),%ymm5\nzd 2,8,10\nzd 4,11,9\nzd 2,11,12\nqc (312^\\a)-384(%r8),%ymm2\nqc (504^\\a)-384(%r8),%ymm4\n"
"qf 896^\\b(%rsi),%ymm8\nqf 448^\\b(%rsi),%ymm11\nzd 4,8,3\nzd 13,5,7\nzd 4,5,1\nqf 352^\\b(%rsi),%ymm4\n"
"zd 0,8,6\nzd 13,8,9\nqc (476^\\a)-384(%r8),%ymm13\nzd 2,8,12\nzd 2,5,10\nzi 15,13,2\n"
"zd 0,5,14\nqf 480^\\b(%rsi),%ymm0\nqc (468^\\a)-384(%r8),%ymm5\nzi 4,13,8\nzi 11,5,13\nzj 2,13,3\n"
"qc (412^\\a)-384(%r8),%ymm2\nzi 0,5,5\nzj 8,5,1\nqc (404^\\a)-384(%r8),%ymm5\nzi 4,2,8\nzi 15,2,2\n"
"zi 11,5,13\nzi 0,5,5\nzj 8,5,7\nqc (340^\\a)-384(%r8),%ymm8\nzi 0,8,5\nzj 2,13,9\n"
"qc (348^\\a)-384(%r8),%ymm2\nzi 15,2,13\nzi 11,8,8\nzj 13,8,6\nqf 32^\\b(%rsi),%ymm13\nqc (276^\\a)-384(%r8),%ymm8\n"
"zi 0,8,0\nzi 4,2,2\nzi 11,8,8\nqc (284^\\a)-384(%r8),%ymm11\nzj 2,5,14\nzi 15,11,2\n"
"zi 4,11,4\nqc (500^\\a)-384(%r8),%ymm5\nqf 832^\\b(%rsi),%ymm11\nqf 864^\\b(%rsi),%ymm15\nzj 2,8,12\nqc (436^\\a)-384(%r8),%ymm2\n"
"zd 5,15,1\nzd 5,11,3\nqf 128^\\b(%rsi),%ymm5\nzj 4,0,10\nzd 2,15,7\nqc (308^\\a)-384(%r8),%ymm0\n"
"qc (448^\\a)-384(%r8),%ymm4\nqc (372^\\a)-384(%r8),%ymm8\nzd 8,11,6\nzd 8,15,14\nzi 5,4,8\nzd 2,11,9\n"
"zd 0,11,12\nqc (456^\\a)-384(%r8),%ymm2\nqf 0^\\b(%rsi),%ymm11\nzd 0,15,10\nzi 11,2,0\nzj 0,8,3\n"
"qf 160^\\b(%rsi),%ymm0\nzi 0,4,4\nqc (392^\\a)-384(%r8),%ymm8\nzi 13,2,2\nzj 2,4,1\nqc (384^\\a)-384(%r8),%ymm2\n"
"zi 11,8,4\nzi 13,8,8\nzi 5,2,15\nzj 4,15,9\nzi 0,2,2\nqc (320^\\a)-384(%r8),%ymm4\n"
"zj 8,2,7\nzi 5,4,2\nqc (328^\\a)-384(%r8),%ymm8\nzi 11,8,15\nzi 13,8,8\nzi 0,4,4\n"
"zj 15,2,6\nqc (256^\\a)-384(%r8),%ymm2\nqc (264^\\a)-384(%r8),%ymm15\nzj 8,4,14\nzi 0,2,0\nzi 13,15,8\n"
"qf 800^\\b(%rsi),%ymm4\nzi 11,15,11\nzi 5,2,2\nzj 11,2,12\nzj 8,0,10\nqc (496^\\a)-384(%r8),%ymm0\n"
"qf 768^\\b(%rsi),%ymm2\nqf 960^\\b(%rsi),%ymm5\nqc (432^\\a)-384(%r8),%ymm8\nzd 0,2,3\nzd 0,4,1\nqc (368^\\a)-384(%r8),%ymm0\n"
"zd 0,2,6\nzd 0,4,14\nqf -96(%rcx),%ymm0\nzd 8,4,7\nqc (508^\\a)-384(%r8),%ymm11\nqc (304^\\a)-384(%r8),%ymm13\n"
"zd 8,2,9\nzd 13,4,10\nzd 13,2,12\nqf 992^\\b(%rsi),%ymm8\nzd 11,8,1\nzd 11,5,3\n"
"qf -64(%rcx),%ymm11\nqf %ymm3,448(%rdx)\nqc -24(%rcx),%ymm3\nza 3,0,13\nqf %ymm1,480(%rdx)\nza 3,11,1\n"
"lea 0x280(%rdi),%rax\nqc (636^\\a)-640(%rax),%ymm3\nzd 3,5,1\nzd 3,8,13\nqc (380^\\a)-384(%r8),%ymm3\nzd 3,5,6\n"
"zd 3,8,14\nqf %ymm6,320(%rdx)\nqf %ymm14,352(%rdx)\nqc -32(%rcx),%ymm6\nza 6,0,3\nqc (572^\\a)-640(%rax),%ymm14\n"
"za 6,11,6\nzd 14,5,6\nzd 14,8,3\nqc -16(%rcx),%ymm14\nqc (444^\\a)-384(%r8),%ymm15\nzd 15,5,9\n"
"zd 15,8,7\nqf %ymm9,384(%rdx)\nqc (700^\\a)-640(%rax),%ymm9\nza 14,11,15\nqf %ymm7,416(%rdx)\nza 0,14,14\n"
"zd 9,5,15\nzd 9,8,14\nqc (316^\\a)-384(%r8),%ymm7\nzd 7,5,12\nzd 7,8,10\nqf %ymm12,256(%rdx)\n"
"qc -8(%rcx),%ymm7\nqf %ymm10,288(%rdx)\nqc (624^\\a)-640(%rax),%ymm10\nza 7,11,9\nqc (764^\\a)-640(%rax),%ymm12\nza 7,0,0\n"
"zd 12,5,9\nzd 12,8,0\nqc (560^\\a)-640(%rax),%ymm5\nzd 10,4,13\nzd 10,2,1\nzd 5,4,3\n"
"zd 5,2,6\nqc (604^\\a)-640(%rax),%ymm5\nqc (688^\\a)-640(%rax),%ymm7\nzd 7,4,14\nqf 320^\\b(%rsi),%ymm8\nqc (752^\\a)-640(%rax),%ymm10\n"
"zd 7,2,15\nzd 10,2,9\nzd 10,4,0\nqf 352^\\b(%rsi),%ymm2\nqc (596^\\a)-640(%rax),%ymm4\nqf 480^\\b(%rsi),%ymm10\n"
"qf 448^\\b(%rsi),%ymm11\nzi 8,5,12\nzi 11,4,7\nzj 7,12,1\nzi 2,5,5\nqc (660^\\a)-640(%rax),%ymm12\n"
"zi 10,4,4\nzi 11,12,7\nzj 4,5,13\nqc (668^\\a)-640(%rax),%ymm4\nzi 8,4,5\nzi 2,4,4\n"
"zi 10,12,12\nzj 12,4,14\nqc (532^\\a)-640(%rax),%ymm4\nqc (540^\\a)-640(%rax),%ymm12\nzj 7,5,15\nzi 8,12,5\n"
"zi 11,4,7\nzj 7,5,6\nqc (724^\\a)-640(%rax),%ymm5\nzi 10,4,4\nqc (732^\\a)-640(%rax),%ymm7\nzi 2,12,12\n"
"zj 4,12,3\nqc (568^\\a)-640(%rax),%ymm4\nzi 8,7,8\nzi 10,5,10\nzi 11,5,5\nqf 0^\\b(%rsi),%ymm11\n"
"qc (632^\\a)-640(%rax),%ymm12\nzi 2,7,2\nzj 10,2,0\nzj 5,8,9\nqf 928^\\b(%rsi),%ymm2\nqf 896^\\b(%rsi),%ymm5\n"
"qc (696^\\a)-640(%rax),%ymm7\nqc (760^\\a)-640(%rax),%ymm10\nzd 7,2,14\nzd 7,5,15\nzd 4,5,6\nzd 10,5,9\n"
"zd 12,5,1\nzd 12,2,13\nzd 4,2,3\nqf 128^\\b(%rsi),%ymm7\nqc (576^\\a)-640(%rax),%ymm12\nqc (584^\\a)-640(%rax),%ymm4\n"
"zi 11,4,5\nqf 160^\\b(%rsi),%ymm8\nzd 10,2,0\nzi 8,12,10\nzi 7,12,12\nqc (648^\\a)-640(%rax),%ymm2\n"
"zj 12,5,1\nqf 32^\\b(%rsi),%ymm5\nzi 5,4,4\nzj 10,4,13\nzi 5,2,4\nqc (640^\\a)-640(%rax),%ymm10\n"
"zi 8,10,12\nzi 11,2,2\nzj 12,4,14\nzi 7,10,4\nqc (520^\\a)-640(%rax),%ymm10\nzj 4,2,15\n"
"qc (512^\\a)-640(%rax),%ymm2\nzi 11,10,4\nzi 8,2,12\nzi 7,2,2\nzi 5,10,10\nzj 12,10,3\n"
"zj 2,4,6\nqc (704^\\a)-640(%rax),%ymm2\nqc (712^\\a)-640(%rax),%ymm10\nzi 11,10,11\nzi 5,10,5\nzi 7,2,7\n"
"zj 7,11,9\nqc (672^\\a)-640(%rax),%ymm4\nzi 8,2,2\nqc (616^\\a)-640(%rax),%ymm7\nqf 640^\\b(%rsi),%ymm10\nqf 672^\\b(%rsi),%ymm11\n"
"qc (552^\\a)-640(%rax),%ymm12\nzj 2,5,0\nzd 7,10,1\nqf 544^\\b(%rsi),%ymm2\nqc (736^\\a)-640(%rax),%ymm5\nzd 7,11,13\n"
"qc (744^\\a)-640(%rax),%ymm7\nqc (680^\\a)-640(%rax),%ymm8\nzd 12,11,3\nzd 12,10,6\nzd 8,11,14\nqc (608^\\a)-640(%rax),%ymm12\n"
"zd 7,11,0\nzd 8,10,15\nzd 7,10,9\nqf 64^\\b(%rsi),%ymm7\nqc (544^\\a)-640(%rax),%ymm8\nqf 512^\\b(%rsi),%ymm10\n"
"qf 192^\\b(%rsi),%ymm11\nzd 12,10,1\nzd 12,2,13\nzd 4,10,15\nzd 5,10,9\nzd 4,2,14\n"
"qf 96^\\b(%rsi),%ymm4\nzd 8,10,6\nzd 8,2,3\nqc (588^\\a)-640(%rax),%ymm8\nzi 7,8,10\nzd 5,2,0\n"
"qf 224^\\b(%rsi),%ymm2\nzi 4,8,5\nqc (580^\\a)-640(%rax),%ymm12\nzi 11,12,8\nzj 10,8,1\nqc (652^\\a)-640(%rax),%ymm8\n"
"zi 2,12,12\nzj 5,12,13\nqc (644^\\a)-640(%rax),%ymm5\nzi 2,5,12\nzi 4,8,10\nzi 7,8,8\n"
"zi 11,5,5\nzj 10,12,14\nqc (516^\\a)-640(%rax),%ymm12\nzi 2,12,10\nzi 11,12,12\nzj 8,5,15\n"
"qc (524^\\a)-640(%rax),%ymm5\nzi 7,5,8\nzj 8,12,6\nqc (708^\\a)-640(%rax),%ymm8\nzi 4,5,5\nqc (692^\\a)-640(%rax),%ymm12\n"
"zi 2,8,2\nzi 11,8,8\nzj 5,10,3\nqc (716^\\a)-640(%rax),%ymm5\nzi 7,5,7\nqc (628^\\a)-640(%rax),%ymm10\n"
"qf 832^\\b(%rsi),%ymm11\nzi 4,5,4\nqf 864^\\b(%rsi),%ymm5\nzj 7,8,9\nqf 288^\\b(%rsi),%ymm7\nzd 10,5,13\n"
"zj 4,2,0\nzd 12,5,14\nzd 10,11,1\nqf 384^\\b(%rsi),%ymm2\nqc (564^\\a)-640(%rax),%ymm4\nqc (592^\\a)-640(%rax),%ymm8\n"
"zd 4,11,6\nzd 12,11,15\nqc (756^\\a)-640(%rax),%ymm10\nzd 10,11,9\nqc (600^\\a)-640(%rax),%ymm11\nzi 2,8,12\n"
"zd 4,5,3\nqf 256^\\b(%rsi),%ymm4\nzd 10,5,0\nzi 4,11,10\nzj 10,12,1\nqf 416^\\b(%rsi),%ymm10\n"
"qc (664^\\a)-640(%rax),%ymm12\nzi 7,11,5\nzi 10,8,8\nzj 5,8,13\nzi 4,12,5\nzi 7,12,8\n"
"qc (656^\\a)-640(%rax),%ymm12\nzi 2,12,11\nzj 5,11,15\nzi 10,12,5\nqc (528^\\a)-640(%rax),%ymm12\nzj 8,5,14\n"
"zi 2,12,5\nqc (536^\\a)-640(%rax),%ymm8\nzi 4,8,11\nzj 11,5,6\nzi 10,12,5\nzi 7,8,8\n"
"qc (720^\\a)-640(%rax),%ymm12\nzi 10,12,10\nzj 8,5,3\nqc (728^\\a)-640(%rax),%ymm5\nzi 7,5,7\nzi 4,5,4\n"
"zi 2,12,5\nqf 608^\\b(%rsi),%ymm2\nzj 4,5,9\nzj 7,10,0\nqf 576^\\b(%rsi),%ymm4\nqc (612^\\a)-640(%rax),%ymm5\n"
"qf 704^\\b(%rsi),%ymm7\nqc (676^\\a)-640(%rax),%ymm10\nzd 5,2,13\nqc (548^\\a)-640(%rax),%ymm8\nzd 10,2,14\nzd 8,4,6\n"
"zd 8,2,3\nqf -64(%rcx),%ymm8\nqc (620^\\a)-640(%rax),%ymm11\nzd 10,4,15\nqc (740^\\a)-640(%rax),%ymm10\nzd 10,2,0\n"
"zd 10,4,9\nqf 736^\\b(%rsi),%ymm10\nzd 11,10,13\nzd 11,7,1\nqc 768(%rdx),%ymm11\nzd 5,4,1\n"
"qf %ymm13,608(%rdx)\nqf -96(%rcx),%ymm5\nqc (556^\\a)-640(%rax),%ymm12\nlea 0x380(%rdi),%r8\nqc (812^\\a)-896(%r8),%ymm13\nqf %ymm1,576(%rdx)\n"
"za 8,11,1\nza 5,11,11\nzd 13,10,11\nzd 13,7,1\nzd 12,10,3\nzd 12,7,6\n"
"qf %ymm3,544(%rdx)\nqc 792(%rdx),%ymm3\nqc (1004^\\a)-896(%r8),%ymm13\nza 3,8,12\nza 3,5,3\nqf %ymm6,512(%rdx)\n"
"zd 13,7,12\nzd 13,10,3\nqc 784(%rdx),%ymm6\nqc (684^\\a)-640(%rax),%ymm13\nzd 13,7,15\nzd 13,10,14\n"
"qf %ymm15,640(%rdx)\nqf %ymm14,672(%rdx)\nqc (940^\\a)-896(%r8),%ymm13\nza 6,8,14\nza 6,5,6\nzd 13,7,14\n"
"zd 13,10,6\nqc (748^\\a)-640(%rax),%ymm13\nzd 13,7,9\nzd 13,10,0\nqf %ymm9,704(%rdx)\nqc 776(%rdx),%ymm9\n"
"qf %ymm0,736(%rdx)\nza 8,9,0\nqc (932^\\a)-896(%r8),%ymm8\nzd 8,4,14\nzd 8,2,6\nqc (876^\\a)-896(%r8),%ymm13\n"
"qc (804^\\a)-896(%r8),%ymm8\nza 5,9,5\nzd 13,10,5\nzd 13,7,0\nzd 8,4,1\nzd 8,2,11\n"
"qc (996^\\a)-896(%r8),%ymm7\nzd 7,2,3\nqf 128^\\b(%rsi),%ymm8\nqc (868^\\a)-896(%r8),%ymm9\nzd 7,4,12\nqf 160^\\b(%rsi),%ymm7\n"
"qc (768^\\a)-896(%r8),%ymm10\nzd 9,2,5\nzd 9,4,0\nqc (776^\\a)-896(%r8),%ymm2\nqf 32^\\b(%rsi),%ymm4\nzi 8,10,9\n"
"qf 0^\\b(%rsi),%ymm13\nzi 13,2,15\nzj 15,9,1\nzi 7,10,9\nqc (904^\\a)-896(%r8),%ymm10\nzi 4,2,2\n"
"qc (896^\\a)-896(%r8),%ymm15\nzj 2,9,11\nzi 4,10,2\nzi 13,10,9\nzi 7,15,10\nzi 8,15,15\n"
"zj 2,10,6\nzj 9,15,14\nqc (968^\\a)-896(%r8),%ymm2\nqc (960^\\a)-896(%r8),%ymm9\nzi 8,9,10\nzi 13,2,15\n"
"zj 15,10,12\nqc (840^\\a)-896(%r8),%ymm10\nzi 4,2,2\nqc (832^\\a)-896(%r8),%ymm15\nzi 7,9,9\nzj 2,9,3\n"
"zi 7,15,2\nqc (1016^\\a)-896(%r8),%ymm7\nzi 4,10,4\nzi 13,10,9\nqf 256^\\b(%rsi),%ymm10\nzi 8,15,8\n"
"qf 928^\\b(%rsi),%ymm13\nzj 4,2,5\nzj 9,8,0\nqc (824^\\a)-896(%r8),%ymm2\nqf 896^\\b(%rsi),%ymm4\nqc (952^\\a)-896(%r8),%ymm8\n"
"qf 384^\\b(%rsi),%ymm9\nzd 2,4,1\nzd 8,4,14\nzd 2,13,11\nzd 7,13,3\nqc (888^\\a)-896(%r8),%ymm2\n"
"qc (784^\\a)-896(%r8),%ymm15\nzd 8,13,6\nzd 7,4,12\nzd 2,13,5\nqc (792^\\a)-896(%r8),%ymm7\nqf 416^\\b(%rsi),%ymm8\n"
"zd 2,4,0\nzi 10,7,2\nzi 8,15,4\nzi 9,15,13\nqc (920^\\a)-896(%r8),%ymm15\nzj 13,2,1\n"
"qf 288^\\b(%rsi),%ymm2\nzi 2,7,7\nzj 4,7,11\nzi 2,15,4\nqc (912^\\a)-896(%r8),%ymm7\nzi 8,7,13\n"
"zi 10,15,15\nzj 13,4,6\nzi 9,7,4\nqc (984^\\a)-896(%r8),%ymm7\nzj 4,15,14\nqc (976^\\a)-896(%r8),%ymm4\n"
"zi 10,7,13\nzi 9,4,15\nzi 8,4,4\nzi 2,7,7\nzj 15,13,12\nqc (848^\\a)-896(%r8),%ymm13\n"
"qc (856^\\a)-896(%r8),%ymm15\nzj 4,7,3\nzi 10,15,4\nzi 8,13,7\nzi 9,13,8\nzi 2,15,2\n"
"zj 8,4,0\nqf 960^\\b(%rsi),%ymm10\nqc (828^\\a)-896(%r8),%ymm4\nqc (1008^\\a)-896(%r8),%ymm8\nqf 992^\\b(%rsi),%ymm9\nzd 4,10,1\n"
"qc (1020^\\a)-896(%r8),%ymm13\nqf 192^\\b(%rsi),%ymm15\nzj 7,2,5\nqc (956^\\a)-896(%r8),%ymm2\nzd 13,10,12\nzd 13,9,3\n"
"qf 800^\\b(%rsi),%ymm13\nqc (892^\\a)-896(%r8),%ymm7\nzd 4,9,11\nzd 2,9,6\nqc (816^\\a)-896(%r8),%ymm4\nzd 7,9,5\n"
"qc (880^\\a)-896(%r8),%ymm9\nzd 7,10,0\nzd 2,10,14\nqc (944^\\a)-896(%r8),%ymm2\nqf 768^\\b(%rsi),%ymm7\nqf 64^\\b(%rsi),%ymm10\n"
"zd 4,7,1\nzd 2,13,6\nzd 4,13,11\nqf 224^\\b(%rsi),%ymm4\nzd 8,7,12\nzd 2,7,14\n"
"zd 8,13,3\nzd 9,7,0\nqc (772^\\a)-896(%r8),%ymm2\nzi 15,2,7\nzd 9,13,5\nqf 96^\\b(%rsi),%ymm8\n"
"qc (780^\\a)-896(%r8),%ymm9\nzi 4,2,2\nzi 10,9,13\nzj 7,13,1\nqc (900^\\a)-896(%r8),%ymm7\nzi 8,9,9\n"
"zj 2,9,11\nqc (908^\\a)-896(%r8),%ymm2\nzi 4,7,9\nzi 15,7,7\nzi 8,2,13\nzj 9,13,6\n"
"qc (972^\\a)-896(%r8),%ymm9\nzi 10,9,13\nzi 8,9,9\nzi 10,2,2\nzj 7,2,14\nqc (964^\\a)-896(%r8),%ymm2\n"
"zi 15,2,7\nzj 7,13,12\nqc (844^\\a)-896(%r8),%ymm13\nzi 4,2,2\nzi 10,13,10\nzj 2,9,3\n"
"qc (936^\\a)-896(%r8),%ymm2\nqc (836^\\a)-896(%r8),%ymm7\nzi 8,13,8\nqf 640^\\b(%rsi),%ymm9\nqc (808^\\a)-896(%r8),%ymm13\nzi 15,7,15\n"
"zi 4,7,4\nqf 672^\\b(%rsi),%ymm7\nzj 15,10,0\nqf 352^\\b(%rsi),%ymm10\nqf 448^\\b(%rsi),%ymm15\nzj 4,8,5\n"
"zd 13,7,11\nzd 13,9,1\nzd 2,7,6\nqc (872^\\a)-896(%r8),%ymm4\nqc (788^\\a)-896(%r8),%ymm8\nqc (1000^\\a)-896(%r8),%ymm13\n"
"zd 13,9,12\nzd 2,9,14\nzi 15,8,2\nzd 13,7,3\nzd 4,9,0\nqc (796^\\a)-896(%r8),%ymm9\n"
"qf 320^\\b(%rsi),%ymm13\nzd 4,7,5\nzi 13,9,4\nzi 10,9,7\nqf 480^\\b(%rsi),%ymm9\nzj 4,2,1\n"
"qc (924^\\a)-896(%r8),%ymm2\nzi 9,8,4\nzj 7,4,11\nzi 13,2,7\nzi 10,2,8\nqc (916^\\a)-896(%r8),%ymm2\n"
"zi 15,2,4\nzj 7,4,14\nzi 9,2,7\nqc (980^\\a)-896(%r8),%ymm2\nzj 8,7,6\nzi 15,2,7\n"
"qc (988^\\a)-896(%r8),%ymm8\nzi 9,2,2\nzi 10,8,4\nzi 13,8,8\nzj 8,7,12\nqc (852^\\a)-896(%r8),%ymm7\n"
"qc (860^\\a)-896(%r8),%ymm8\nzj 4,2,3\nzi 10,8,2\nzi 9,7,4\nzi 13,8,8\nzi 15,7,7\n"
"qf 864^\\b(%rsi),%ymm9\nqc (820^\\a)-896(%r8),%ymm10\nqf 832^\\b(%rsi),%ymm13\nqc (948^\\a)-896(%r8),%ymm15\nzj 8,7,0\nzj 2,4,5\n"
"zd 10,9,11\nzd 10,13,1\nzd 15,13,14\nzd 15,9,6\nqc (1012^\\a)-896(%r8),%ymm7\nqc (884^\\a)-896(%r8),%ymm4\n"
"zd 7,13,12\nqf 544^\\b(%rsi),%ymm8\nzd 4,13,0\nzd 4,9,5\nqc (992^\\a)-896(%r8),%ymm4\nqc (800^\\a)-896(%r8),%ymm10\n"
"zd 10,8,11\nzd 7,9,3\nqf 512^\\b(%rsi),%ymm7\nqc (928^\\a)-896(%r8),%ymm9\nzd 10,7,1\nzd 4,8,3\n"
"qf %ymm11,800(%rdx)\nzd 9,7,14\nqc (864^\\a)-896(%r8),%ymm2\nzd 2,8,5\nzd 2,7,0\nqf %ymm5,-96(%rcx)\n"
"zd 4,7,12\nzd 9,8,6\nqf %ymm0,-128(%rcx)\nqf %ymm12,(%rcx)\nqf %ymm14,-64(%rcx)\nqf %ymm1,768(%rdx)\n"
"qf %ymm3,32(%rcx)\nqf %ymm6,-32(%rcx)\ntestb %r9b,%r9b\njnz .Lrec\nvzeroupper\nret\n"
".endm\nmovl %esi,%eax\nxorl %edi,%eax\ntestb $32,%al\njne .Lodd\nqz 0,0\n"
".p2align 6\n.Lodd: qz 32,512\n.Lrec: vzeroupper\njmp n16_recheck_fp64\n.p2align 5\n.Llo: .fill 8,4,0x30000000\n"
".Lspan: .fill 8,4,0x01800000\n.Lsign: .fill 8,4,0x7fffffff\n.purgem qa\n.purgem qb\n.purgem qc\n.purgem qd\n"
".purgem qe\n.purgem qf\n.purgem qg\n.purgem qh\n.purgem qi\n.purgem qj\n"
".purgem za\n.purgem zd\n.purgem zi\n.purgem zj\n.purgem qz\n.size challenge_gemm,.-challenge_gemm\n"
);
#include <immintrin.h>

static unsigned n16_max(const float *p)
{
    __m256i m = _mm256_setzero_si256();
    unsigned v[8], r = 0;
    for (int i = 0; i < 256; i += 8)
        m = _mm256_max_epu32(m, _mm256_and_si256(_mm256_set1_epi32(0x7fffffff), _mm256_loadu_si256((const __m256i *)(p + i))));
    _mm256_storeu_si256((__m256i *)v, m);
    for (int i = 0; i < 8; ++i) if (v[i] > r) r = v[i];
    return r;
}
__attribute__((used, noinline))
static void n16_recheck_fp64(const float *A, const float *B, float *C)
{
    unsigned x = n16_max(A), y = n16_max(B), lo = x < y ? x : y, hi = x < y ? y : x;
    if (!lo && hi < 0x7f800000u) {
        for (int i = 0; i < 256; i += 8) _mm256_storeu_ps(C + i, _mm256_setzero_ps());
        return;
    }
    if (lo >= 0x26901d7du && hi <= 0x58635fa9u && hi - lo <= 3u << 23) return;
    for (int i = 0; i < 16; i += 2, A += 32)
        for (int j = 0; j < 16; j += 8) {
            __m256d s = _mm256_setzero_pd(), t = s, u = s, v = s;
            for (int k = 0; k < 16; ++k) {
                __m256d p = _mm256_cvtps_pd(_mm_loadu_ps(B + 16 * k + j)), q = _mm256_cvtps_pd(_mm_loadu_ps(B + 16 * k + j + 4));
                __m256d a = _mm256_set1_pd(A[k]), b = _mm256_set1_pd(A[16 + k]);
                s = _mm256_fmadd_pd(a, p, s);
                t = _mm256_fmadd_pd(a, q, t);
                u = _mm256_fmadd_pd(b, p, u);
                v = _mm256_fmadd_pd(b, q, v);
            }
            float *c = C + 16 * i + j;
            _mm_storeu_ps(c, _mm256_cvtpd_ps(s));
            _mm_storeu_ps(c + 4, _mm256_cvtpd_ps(t));
            _mm_storeu_ps(c + 16, _mm256_cvtpd_ps(u));
            _mm_storeu_ps(c + 20, _mm256_cvtpd_ps(v));
        }
}

#endif
#endif
