/* isultanov MIT via v6403. Equivalent broadcast forms for A at slots (86, 95). */
/* isultanov MIT via v5797. Exchange lane encodings 130,136 without changing opcode counts. */
/* isultanov MIT via v5375. Choose broadcast encoding by use distance 5, rule 1, invert 1. */
/* isultanov MIT via v5284. Move A broadcasts ((41, 44), (64, 73)) and match registers across all 33 intervals. */
/* isultanov MIT via v463. Move two B vectors to YMM11 and YMM9. Reverse multiply
 * inputs [92, 93] with fixed widths. Inspired by staccoverflow #45856 (MIT). */
/* isultanov MIT. v290. Change lane-copy instructions only, broadcast mask 7, blends original, shuffles original. Same FP32 operations. */
/* isultanov MIT. v263. 6 multiply operand exchanges by oldest writer in vvvv, gap >= 12. Keep FP32 reduction trees. */
/* isultanov MIT. RouteLark #35554 via v96. Map rows 01236745, iterate adjacent K pairs in physical slots 0123. Output row order 01234567. Earlier notes follow. */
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
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
// SPDX-License-Identifier: MIT
#if defined(__APPLE__)
#define ENTRY "_challenge_gemm"
#define BASIC "_lark_plain"
#else
#define ENTRY "challenge_gemm"
#define BASIC "lark_plain"
#endif
void challenge_gemm(const float*,const float*,float*,int,int,int);
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__attribute__((noinline,used,cold))
void lark_plain(const float *a,const float *b,float *c,int m,int n,int k)
#else
void challenge_gemm(const float *a,const float *b,float *c,int m,int n,int k)
#endif
{
    if (m<=0 || n<=0) return;
    for (int i=0;i<m;i++) {
        int j=0;
#if defined(__AVX2__) && defined(__FMA__)
        for (;j+8<=n;j+=8) {
            __m256d l=_mm256_setzero_pd(),h=l;
            const float *ai=a+(long)i*k;
            const float *bj=b+j;
            for (int t=k-1;t>=0;t--) {
                const float *row=bj+(long)t*n;
                __m256d x=_mm256_set1_pd((double)ai[t]);
                l=_mm256_fmadd_pd(x,_mm256_cvtps_pd(_mm_loadu_ps(row)),l);
                h=_mm256_fmadd_pd(x,_mm256_cvtps_pd(_mm_loadu_ps(row+4)),h);
            }
            float *ci=c+(long)i*n+j;
            _mm_storeu_ps(ci,_mm256_cvtpd_ps(l));
            _mm_storeu_ps(ci+4,_mm256_cvtpd_ps(h));
        }
#endif
        for (;j<n;j++) {
            double dot=0;
            for (int t=0;t<k;t++) dot+=(double)a[(long)i*k+t]*b[(long)t*n+j];
            c[(long)i*n+j]=(float)dot;
        }
    }
}
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
__asm__(
    ".text\n"
    ".p2align 6\n"
    ".space 56, 0x90\n"
    ".globl " ENTRY "\n"
    ENTRY ":\n"
    "cmpl $8, %ecx\n" "jne " BASIC "\n"
    "cmpl $8, %r8d\n" "jne " BASIC "\n"
    "cmpl $8, %r9d\n" "jne " BASIC "\n"
    "vmovups 96(%rsi), %ymm0\n"
    "vmovups 64(%rsi), %ymm1\n"
    "vmovups 160(%rsi), %ymm2\n"
    "vpblendw $51, %ymm0, %ymm1, %ymm3\n"
    "vmovups 128(%rsi), %ymm4\n"
    "vpblendw $204, %ymm0, %ymm1, %ymm0\n"
    "vpshufd $177, %ymm3, %ymm1\n"
    "vpblendd $85, %ymm2, %ymm4, %ymm3\n"
    "vmovshdup 192(%rsi), %ymm5\n"
    "vpblendd $170, %ymm2, %ymm4, %ymm2\n"
    "vpermilps $177, %ymm3, %ymm3\n"
    "vmovups 192(%rsi), %ymm4\n"
    "vmovups 224(%rsi), %ymm6\n"
    "vblendps $85, %ymm4, %ymm6, %ymm11\n"
    "vmovsldup 224(%rsi), %ymm6\n"
    "vblendps $170, %ymm6, %ymm5, %ymm9\n"
    "vbroadcastsd 8(%rdi), %ymm6\n"
    "vmulps %ymm0, %ymm6, %ymm14\n"
    "vbroadcastsd 112(%rdi), %ymm7\n"
    "vmulps %ymm1, %ymm6, %ymm15\n"
    "vbroadcastsd 40(%rdi), %ymm6\n"
    "vmulps %ymm2, %ymm7, %ymm13\n"
    "vmulps %ymm3, %ymm7, %ymm12\n"
    "vpbroadcastq 24(%rdi), %ymm7\n"
    "vmulps %ymm0, %ymm6, %ymm10\n"
    "vfmadd231ps %ymm9, %ymm7, %ymm15\n"
    "vmulps %ymm1, %ymm6, %ymm4\n"
    "vbroadcastsd 72(%rdi), %ymm6\n"
    "vpbroadcastq 104(%rdi), %ymm8\n"
    "vmulps %ymm1, %ymm6, %ymm5\n"
    "vfmadd231ps %ymm11, %ymm7, %ymm14\n"
    "vfmadd231ps %ymm0, %ymm8, %ymm13\n"
    "vfmadd231ps %ymm1, %ymm8, %ymm12\n"
    "vmulps %ymm0, %ymm6, %ymm8\n"
    "vpbroadcastq 16(%rdi), %ymm7\n"
    "vfmadd231ps %ymm3, %ymm7, %ymm15\n"
    "vpbroadcastq 48(%rdi), %ymm6\n"
    "vfmadd231ps %ymm3, %ymm6, %ymm4\n"
    "vfmadd231ps %ymm2, %ymm7, %ymm14\n"
    "vpbroadcastq 80(%rdi), %ymm7\n"
    "vfmadd231ps %ymm2, %ymm6, %ymm10\n"
    "vpbroadcastq 120(%rdi), %ymm6\n"
    "vfmadd231ps %ymm3, %ymm7, %ymm5\n"
    "vfmadd231ps %ymm2, %ymm7, %ymm8\n"
    "vpbroadcastq 56(%rdi), %ymm7\n"
    "vfmadd231ps %ymm11, %ymm6, %ymm13\n"
    "vfmadd231ps %ymm9, %ymm6, %ymm12\n"
    "vfmadd231ps %ymm9, %ymm7, %ymm4\n"
    "vpbroadcastq 88(%rdi), %ymm6\n"
    "vfmadd231ps %ymm11, %ymm6, %ymm8\n"
    "vfmadd231ps %ymm9, %ymm6, %ymm5\n"
    "{disp32} vmovups 0(%rsi), %ymm6\n"
    "vfmadd231ps %ymm11, %ymm7, %ymm10\n"
    "vblendps $170, 32(%rsi), %ymm6, %ymm6\n"
    "vpshufd $177, %ymm12, %ymm7\n"
    "vaddps %ymm7, %ymm13, %ymm13\n"
    "vmovsldup 32(%rsi), %ymm7\n"
    "vmovshdup 0(%rsi), %ymm12\n"
    "vblendps $170, %ymm7, %ymm12, %ymm7\n"
    "vpbroadcastq 0(%rdi), %ymm12\n"
    "vfmadd231ps %ymm12, %ymm7, %ymm15\n"
    "vfmadd231ps %ymm12, %ymm6, %ymm14\n"
    "vpermilps $177, %ymm15, %ymm12\n"
    "vaddps %ymm12, %ymm14, %ymm12\n"
    "vbroadcastsd 64(%rdi), %ymm15\n"
    "{disp32} vpbroadcastq 32(%rdi), %ymm14\n"
    "vmovups %ymm12, 0(%rdx)\n"
    "vfmadd231ps %ymm7, %ymm14, %ymm4\n"
    "vfmadd231ps %ymm6, %ymm14, %ymm10\n"
    "vpbroadcastq 136(%rdi), %ymm12\n"
    "{vex3} vshufps $177, %ymm4, %ymm4, %ymm4\n"
    "{vex3} vaddps %ymm4, %ymm10, %ymm4\n"
    "vmovups %ymm4, 32(%rdx)\n"
    "vbroadcastss 100(%rdi), %ymm4\n"
    "vfmadd231ps %ymm6, %ymm15, %ymm8\n"
    "vfmadd231ps %ymm7, %ymm15, %ymm5\n"
    "{vex3} vshufps $177, %ymm5, %ymm5, %ymm5\n"
    "vaddps %ymm8, %ymm5, %ymm8\n"
    "vpbroadcastd 96(%rdi), %ymm5\n"
    "vmovups %ymm8, 64(%rdx)\n"
    "{disp32} vfmadd231ps 32(%rsi), %ymm4, %ymm13\n"
    "vbroadcastsd 168(%rdi), %ymm8\n"
    "vfmadd231ps 0(%rsi), %ymm5, %ymm13\n"
    "vpbroadcastq 200(%rdi), %ymm5\n"
    "vpbroadcastq 232(%rdi), %ymm4\n"
    "vmulps %ymm0, %ymm8, %ymm14\n"
    "vpbroadcastq 144(%rdi), %ymm10\n"
    "vmulps %ymm0, %ymm12, %ymm15\n"
    "vmulps %ymm1, %ymm8, %ymm8\n"
    "vmovups %ymm13, 96(%rdx)\n"
    "vmulps %ymm1, %ymm12, %ymm13\n"
    "vmulps %ymm1, %ymm4, %ymm12\n"
    "vmulps %ymm4, %ymm0, %ymm4\n"
    "vmulps %ymm5, %ymm0, %ymm0\n"
    "vmulps %ymm1, %ymm5, %ymm5\n"
    "vbroadcastsd 224(%rdi), %ymm1\n"
    "vfmadd231ps %ymm2, %ymm10, %ymm15\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm12\n"
    "vfmadd231ps %ymm3, %ymm10, %ymm13\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm4\n"
    "vpbroadcastq 160(%rdi), %ymm1\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm8\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm14\n"
    "vpbroadcastq 128(%rdi), %ymm1\n"
    "vpbroadcastq 216(%rdi), %ymm10\n"
    "vfmadd231ps %ymm6, %ymm1, %ymm15\n"
    "vfmadd231ps %ymm11, %ymm10, %ymm0\n"
    "vfmadd231ps %ymm9, %ymm10, %ymm5\n"
    "vpbroadcastq 240(%rdi), %ymm10\n"
    "vfmadd231ps %ymm2, %ymm10, %ymm4\n"
    "vfmadd231ps %ymm7, %ymm1, %ymm13\n"
    "vpbroadcastq 176(%rdi), %ymm1\n"
    "vfmadd231ps %ymm3, %ymm10, %ymm12\n"
    "vfmadd231ps %ymm3, %ymm1, %ymm8\n"
    "vpbroadcastq 208(%rdi), %ymm10\n"
    "vfmadd231ps %ymm3, %ymm10, %ymm5\n"
    "vfmadd231ps %ymm2, %ymm10, %ymm0\n"
    "vpbroadcastq 152(%rdi), %ymm3\n"
    "vfmadd231ps %ymm9, %ymm3, %ymm13\n"
    "vpbroadcastq 184(%rdi), %ymm10\n"
    "vfmadd231ps %ymm11, %ymm10, %ymm14\n"
    "vfmadd231ps %ymm9, %ymm10, %ymm8\n"
    "vpbroadcastq 248(%rdi), %ymm10\n"
    "vfmadd231ps %ymm11, %ymm3, %ymm15\n"
    "vfmadd231ps %ymm9, %ymm10, %ymm12\n"
    "vfmadd231ps %ymm11, %ymm10, %ymm4\n"
    "vpermilps $177, %ymm8, %ymm3\n"
    "vpbroadcastq 192(%rdi), %ymm11\n"
    "vfmadd231ps %ymm7, %ymm11, %ymm5\n"
    "vfmadd231ps %ymm2, %ymm1, %ymm14\n"
    "vpshufd $177, %ymm13, %ymm1\n"
    "vaddps %ymm1, %ymm15, %ymm1\n"
    "{vex3} vpshufd $177, %ymm5, %ymm2\n"
    "vmovups %ymm1, 128(%rdx)\n"
    "vfmadd231ps %ymm6, %ymm11, %ymm0\n"
    "vaddps %ymm3, %ymm14, %ymm1\n"
    "vpermilps $177, %ymm12, %ymm3\n"
    "vaddps %ymm2, %ymm0, %ymm0\n"
    "vaddps %ymm3, %ymm4, %ymm2\n"
    "vmovups %ymm1, 160(%rdx)\n"
    "vmovups %ymm0, 192(%rdx)\n"
    "vmovups %ymm2, 224(%rdx)\n"
    "ret\n");
#endif
