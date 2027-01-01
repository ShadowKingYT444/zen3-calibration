/* Terry-Ding, MIT. New doubleword row-three final pair and fourth-row
 * join before its last diagonal FMA, with a new bank of four rows.
 * Based on isultanov AutoPrize #62814 (MIT). Older comments describe
 * predecessors. Recovery for other shapes comes from Terry-Ding sprint29.
 * All result lanes enter the nonfinite check. A short-circuit proof of
 * lower bounds >= 2^-50 on both axes at every depth combines with
 * that check. On ambiguity
 * review both complete matrices and all outputs, then widen if needed.
 */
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
static inline float narrow8(double x){
    if(x>0x1.fffffep127) return 0x1.fffffep127f;
    if(x< -0x1.fffffep127) return -0x1.fffffep127f;
    if(__builtin_fabs(x)>=0x1p-126) return (float)x;
    double y=__builtin_fabs(x)*0x1p149;
    unsigned u=(unsigned)y;
    double r=y-u;
    if(r>.5 || (r==.5 && (u&1u))) ++u;
    if(x<0)u|=0x80000000u;
    float z;
    __builtin_memcpy(&z,&u,4);
    return z;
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
                for (size_t t=0;t<nc;t++) C[(i+r)*N+j+t]=narrow8(h[r][t]);
        }
    }
}
#if defined(USE_SYSV)

/* Recheck every element before treating an inconclusive certificate as
 * evidence of danger. No caller FP state or previous result is needed. */
__attribute__((used,noinline,cold))
static void review8(const float *A,const float *B,float *C,int M,int N,int K) {
    unsigned retry=0;
    for (int k=0;k<8;k++) {
        unsigned ax=0,bx=0;
        for (int i=0;i<8;i++) {
            unsigned a,b,c;
            __builtin_memcpy(&a,A+i*8+k,4);
            __builtin_memcpy(&b,B+k*8+i,4);
            __builtin_memcpy(&c,C+k*8+i,4);
            a&=0x7fffffffU; b&=0x7fffffffU; c&=0x7fffffffU;
            if (a>ax) ax=a;
            if (b>bx) bx=b;
            retry|=c>=0x7f800000U;
        }
        retry|=ax && bx && (ax<0x26800000U || bx<0x26800000U);
    }
    if (retry) tg_slow(A,B,C,M,N,K);
}
__asm__(
    ".pushsection .rodata\n"
    ".p2align 5\n"
    ".Lbias8:\n"
    ".rept 8\n"
    ".long 0x19800000\n"
    ".endr\n"
    ".Lbit8:\n"
    ".rept 8\n"
    ".long 0x40000000\n"
    ".endr\n"
    ".popsection\n"
    ".text\n"
    ".p2align 6\n"
    ".globl challenge_gemm\n"
    ".type challenge_gemm, @function\n"
    "challenge_gemm:\n"
    "cmpl $8, %ecx\n"
    "jne tg_slow\n"
    "cmpl $8, %r8d\n"
    "jne tg_slow\n"
    "cmpl $8, %r9d\n"
    "jne tg_slow\n"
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
    "vmovshdup 0(%rsi), %ymm6\n"
    "vfmadd231ps %ymm11, %ymm7, %ymm10\n"
    "vblendps $170, 28(%rsi), %ymm6, %ymm7\n"
    "vbroadcastsd 96(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm12\n"
    "vpshufd $177, %ymm12, %ymm12\n"
    "vaddps %ymm12, %ymm13, %ymm13\n"
    "vmovups 0(%rsi), %ymm12\n"
    "vblendps $170, 32(%rsi), %ymm12, %ymm12\n"
    "vfmadd231ps %ymm12, %ymm6, %ymm13\n"
    "vbroadcastsd 0(%rdi), %ymm6\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm15\n"
    "vfmadd231ps %ymm12, %ymm6, %ymm14\n"
    "vmovups %ymm13, 96(%rdx)\n"
    "vpshufd $177, %ymm15, %ymm15\n"
    "vaddps %ymm15, %ymm14, %ymm14\n"
    "vbroadcastsd 32(%rdi), %ymm6\n"
    "vbroadcastsd 64(%rdi), %ymm15\n"
    "vmovups %ymm14, 0(%rdx)\n"
    "vfmadd231ps %ymm7, %ymm6, %ymm4\n"
    "vfmadd231ps %ymm12, %ymm6, %ymm10\n"
    "vaddps %ymm14, %ymm13, %ymm13\n"
    "vfmadd231ps %ymm7, %ymm15, %ymm5\n"
    "vfmadd231ps %ymm12, %ymm15, %ymm8\n"
    "vpshufd $177, %ymm4, %ymm4\n"
    "vaddps %ymm4, %ymm10, %ymm4\n"
    "vbroadcastsd 136(%rdi), %ymm15\n"
    "vpshufd $177, %ymm5, %ymm5\n"
    "vaddps %ymm5, %ymm8, %ymm8\n"
    "vmovups %ymm4, 32(%rdx)\n"
    "vmovups %ymm8, 64(%rdx)\n"
    "vaddps %ymm4, %ymm8, %ymm8\n"
    "vaddps %ymm8, %ymm13, %ymm13\n"
    "vmovdqa .Lbias8(%rip), %ymm5\n"
    "vpaddd %ymm0, %ymm5, %ymm4\n"
    "vpaddd %ymm2, %ymm5, %ymm6\n"
    "vpaddd %ymm11, %ymm5, %ymm10\n"
    "vpaddd %ymm12, %ymm5, %ymm14\n"
    "vpand %ymm6, %ymm4, %ymm4\n"
    "vpaddd 0(%rdi), %ymm5, %ymm5\n"
    "vpand %ymm10, %ymm14, %ymm14\n"
    "vpand %ymm5, %ymm4, %ymm4\n"
    "vpand %ymm14, %ymm4, %ymm4\n"
    "vptest .Lbit8(%rip), %ymm4\n"
    "setnc %al\n"
    "vbroadcastsd 168(%rdi), %ymm8\n"
    "vbroadcastsd 232(%rdi), %ymm4\n"
    "vmulps %ymm0, %ymm15, %ymm6\n"
    "vbroadcastsd 200(%rdi), %ymm5\n"
    "vmulps %ymm0, %ymm8, %ymm14\n"
    "vmulps %ymm1, %ymm15, %ymm15\n"
    "vmulps %ymm1, %ymm8, %ymm8\n"
    "vmulps %ymm0, %ymm4, %ymm10\n"
    "vmulps %ymm1, %ymm4, %ymm4\n"
    "vmulps %ymm0, %ymm5, %ymm0\n"
    "vmulps %ymm1, %ymm5, %ymm1\n"
    "vbroadcastsd 144(%rdi), %ymm5\n"
    "vfmadd231ps %ymm3, %ymm5, %ymm15\n"
    "vfmadd231ps %ymm2, %ymm5, %ymm6\n"
    "vbroadcastsd 224(%rdi), %ymm5\n"
    "vfmadd231ps %ymm7, %ymm5, %ymm4\n"
    "vfmadd231ps %ymm12, %ymm5, %ymm10\n"
    "vbroadcastsd 160(%rdi), %ymm5\n"
    "vfmadd231ps %ymm7, %ymm5, %ymm8\n"
    "vfmadd231ps %ymm12, %ymm5, %ymm14\n"
    "vbroadcastsd 128(%rdi), %ymm5\n"
    "vfmadd231ps %ymm7, %ymm5, %ymm15\n"
    "vfmadd231ps %ymm12, %ymm5, %ymm6\n"
    "vbroadcastsd 216(%rdi), %ymm5\n"
    "vfmadd231ps %ymm9, %ymm5, %ymm1\n"
    "vfmadd231ps %ymm11, %ymm5, %ymm0\n"
    "vbroadcastsd 240(%rdi), %ymm5\n"
    "vfmadd231ps %ymm3, %ymm5, %ymm4\n"
    "vfmadd231ps %ymm2, %ymm5, %ymm10\n"
    "vbroadcastsd 176(%rdi), %ymm5\n"
    "vfmadd231ps %ymm3, %ymm5, %ymm8\n"
    "vfmadd231ps %ymm2, %ymm5, %ymm14\n"
    "vbroadcastsd 208(%rdi), %ymm5\n"
    "vfmadd231ps %ymm3, %ymm5, %ymm1\n"
    "vfmadd231ps %ymm2, %ymm5, %ymm0\n"
    "vbroadcastsd 152(%rdi), %ymm5\n"
    "vfmadd231ps %ymm9, %ymm5, %ymm15\n"
    "vfmadd231ps %ymm11, %ymm5, %ymm6\n"
    "vpshufd $177, %ymm15, %ymm15\n"
    "vbroadcastsd 184(%rdi), %ymm5\n"
    "vfmadd231ps %ymm9, %ymm5, %ymm8\n"
    "vfmadd231ps %ymm11, %ymm5, %ymm14\n"
    "vpshufd $177, %ymm8, %ymm8\n"
    "vbroadcastsd 248(%rdi), %ymm5\n"
    "vfmadd231ps %ymm9, %ymm5, %ymm4\n"
    "vfmadd231ps %ymm11, %ymm5, %ymm10\n"
    "vbroadcastsd 192(%rdi), %ymm5\n"
    "vfmadd231ps %ymm7, %ymm5, %ymm1\n"
    "vfmadd231ps %ymm12, %ymm5, %ymm0\n"
    "vaddps %ymm15, %ymm6, %ymm6\n"
    "vpshufd $177, %ymm4, %ymm4\n"
    "vaddps %ymm8, %ymm14, %ymm14\n"
    "vpshufd $177, %ymm1, %ymm1\n"
    "vaddps %ymm4, %ymm10, %ymm10\n"
    "vmovups %ymm6, 128(%rdx)\n"
    "vaddps %ymm1, %ymm0, %ymm0\n"
    "vmovups %ymm14, 160(%rdx)\n"
    "vaddps %ymm6, %ymm14, %ymm14\n"
    "vmovups %ymm10, 224(%rdx)\n"
    "vmovups %ymm0, 192(%rdx)\n"
    "vaddps %ymm10, %ymm0, %ymm0\n"
    "vaddps %ymm13, %ymm14, %ymm14\n"
    "vaddps %ymm14, %ymm0, %ymm0\n"
    "vsubps %ymm0, %ymm0, %ymm0\n"
    "vptest %ymm0, %ymm0\n"
    "cmovne %ecx, %eax\n"
    "testb %al, %al\n"
    "jnz .Linspect8\n"
    "vzeroupper\n"
    "ret\n"
    ".Linspect8:\n"
    "vzeroupper\n"
    "jmp review8\n"
    ".size challenge_gemm, .-challenge_gemm\n"
);
#endif
