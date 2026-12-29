/* Terry-Ding (MIT): coroutinely #39403. New: the scale check reads every stored row and column sum after the product, not 4 sampled
 * values of A and B. A block at another scale gave errors up to 4.3e-3 (limit 1e-3); it now takes the rescaled path.
 * Also new: a check of B for halves that nearly repeat or negate each other (error 3.2e-3 before). */
/* MIT. OpenAI Codex and Cinna Davis. Based on coroutinely, https://autoprize.org/api/submission?id=39087
 * Decouple the two stream prefetch leads and distribute the packed A, B and Y buffers over cache sets. Test scale bounds separately. */
/* coroutinely (MIT): N=256 Wave-33 (tcb39033 zero-SQ3 + o3all + 47-swap older-in-vvvv + sk2304) on tcb_dna #39033 (MIT). */
/* coroutinely (MIT): N=256 Wave-30 (zero-SQ3 + madvise23/25 + fast 4Q guard) on tcb_dna #39033 (MIT). */
__asm__(".text\n.p2align 12\n.skip 2560,0xcc\n");
/* SPDX-License-Identifier: MIT
 * tcb_dna. Derived from or crediting these autoprize entries: antoine-olivier #6314; apullin #5577 #5647 #5717 #5771
 * #5825 #5893 #5908 #5937 #7652 #7676 #8952 #13562 #14386; CubeJerry #2311; doofzijing #26738 #27380; isultanov #29169;
 * kamenlevi #29479 #29520; karnati praveen #24269; Lexovian #6455 #16910 #27092; saatvik-viniak #3673 #5700 #7550 #7572
 * #8347 #16797 #24976 #26208 #27654 #28429; SohaibAli9 #22567 #24440 #24930 #25744 #26112 #26133 #27292 #34749; tcb_dna
 * #3515 #5528 #5635 #5726 #5892 #6991 #7421 #7829 #9638 #13254 #13343 #23933 #26395 #27957 #28125; tugay #5630 #5631
 * #5739 #12269 #23870. Also credited: Higham.
 *
 * MIT License
 *
 * Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
 * Copyright (c) 2026 the authors of the upstream entries credited here (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
 * apullin, CubeJerry, antoine-olivier), SohaibAli9 and kamenlevi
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
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, hot, section(".text.unlikely"))) void sums_in_double(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    if (K < 0) K = 0;
    for (size_t i = 0; i < (size_t)M; ++i)
        for (size_t at = 0; at < (size_t)N; at += 64) {
            const size_t w = (size_t)N - at < 64 ? (size_t)N - at : 64;
            double sums[64] = {0};
            for (size_t k = 0; k < (size_t)K; ++k) {
                const double a = A[i * (size_t)K + k];
                const float *b = B + k * (size_t)N + at;
                if (w == 64) for (int j = 0; j < 64; ++j) sums[j] += a * b[j];
                else for (size_t j = 0; j < w; ++j) sums[j] += a * b[j];
            }
            for (size_t j = 0; j < w; ++j) C[i * (size_t)N + at + j] = (float)sums[j];
        }
}
static __attribute__((noinline, cold)) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    sums_in_double(A, B, C, M, N, K);
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#define H 128
#define BUF __attribute__((aligned(64)))
typedef __m256 V;

static union {
    struct {
        float Y[H / 32][4192] BUF;
        float Bp[H * 32 + 32] BUF;
        float xi[H + 8] BUF;
        float ne_buf[32] BUF;
        float ny[H / 32][32] BUF;
        float A_str2[H * H + 224] BUF;
        float tmp[12 * 4272] BUF;
        float a12pack[H * H + 64] BUF;
        float x12[H + 8] BUF;
        __m256i top_a, top_b;
        float x1[H] BUF, x5[H] BUF, x7[H] BUF;
        float ne1[H / 32][32] BUF, ne5[H / 32][32] BUF, ne7[H / 32][32] BUF;
    } s;
    char _hp[2097152];
} SCR256 __attribute__((aligned(2097152)));
#define xi     (SCR256.s.xi)
#define ne_buf (SCR256.s.ne_buf)
#define ny     (SCR256.s.ny)
#define Bp     (SCR256.s.Bp)
#define Y      (SCR256.s.Y)
#define A_str2 (SCR256.s.A_str2)

#define PAC_HALF(SOFF, DP, D0, D1, D2, D3, XI_OP, XREG, R0, R1, R2, R3, R4) \
    "vmovups " #SOFF "(%[px0]), %%ymm" #R0 "\n\t" \
    "vmovups " #SOFF "(%[px2]), %%ymm" #R1 "\n\t" \
    "vmovups 1024+" #SOFF "(%[px0]), %%ymm" #R2 "\n\t" \
    "vmovups 1024+" #SOFF "(%[px2]), %%ymm" #R3 "\n\t" \
    "vmovaps %%ymm" #R1 ", " #D0 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R3 ", " #D1 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R0 ", " #D2 "(%[" #DP "])\n\t" \
    "vmovaps %%ymm" #R2 ", " #D3 "(%[" #DP "])\n\t" \
    "vshufps $0x88, %%ymm" #R2 ", %%ymm" #R0 ", %%ymm" #R4 "\n\t" \
    "vshufps $0xdd, %%ymm" #R2 ", %%ymm" #R0 ", %%ymm" #R0 "\n\t" \
    XI_OP " %%ymm" #R0 ", %%ymm" #R4 ", %%ymm" #XREG "\n\t"

#define DEF_PREP_A_COPY(NAME) \
static __attribute__((noinline, aligned(32))) void NAME( \
    const float * restrict x, int ld) { \
    (void)ld; \
    const float *px0 = x + (H - 2) * 256; \
    const float *px2 = px0 + 64; \
    float *d0 = A_str2 + (H / 2 - 1) * 256 + 32; \
    float *d1 = d0 + 64; \
    float *pxi = xi + (H - 2); \
    unsigned long rcnt = H / 2; \
    __asm__ __volatile__( \
        ".p2align 4\n\t" \
        "1:\n\t" \
        PAC_HALF( 0, d0, -128, -96, -64, -32, "vmulps", 0, 8, 9, 10, 11, 12) \
        PAC_HALF(32, d0,    0,  32,  64,  96, "vmulps", 1, 4, 5,  6,  7, 13) \
        PAC_HALF(64, d1, -128, -96, -64, -32, "vmulps", 2, 8, 9, 10, 11, 12) \
        PAC_HALF(96, d1,    0,  32,  64,  96, "vmulps", 3, 4, 5,  6,  7, 13) \
        "addq $128, %[px0]\n\t" \
        "addq $128, %[px2]\n\t" \
        "addq $512, %[d0]\n\t" \
        "addq $512, %[d1]\n\t" \
        PAC_HALF( 0, d0, -128, -96, -64, -32, "vfmadd231ps", 0, 8, 9, 10, 11, 12) \
        PAC_HALF(32, d0,    0,  32,  64,  96, "vfmadd231ps", 1, 4, 5,  6,  7, 13) \
        PAC_HALF(64, d1, -128, -96, -64, -32, "vfmadd231ps", 2, 8, 9, 10, 11, 12) \
        PAC_HALF(96, d1,    0,  32,  64,  96, "vfmadd231ps", 3, 4, 5,  6,  7, 13) \
        "vaddps %%ymm2, %%ymm0, %%ymm0\n\t" \
        "vaddps %%ymm3, %%ymm1, %%ymm1\n\t" \
        "vaddps %%ymm1, %%ymm0, %%ymm0\n\t" \
        "vextractf128 $1, %%ymm0, %%xmm1\n\t" \
        "vaddps %%xmm1, %%xmm0, %%xmm0\n\t" \
        "vpermilps $0x88, %%xmm0, %%xmm1\n\t" \
        "vpermilps $0xdd, %%xmm0, %%xmm0\n\t" \
        "vsubps %%xmm0, %%xmm1, %%xmm0\n\t" \
        "vmovlps %%xmm0, (%[pxi])\n\t" \
        "subq $2176, %[px0]\n\t" \
        "subq $2176, %[px2]\n\t" \
        "subq $1536, %[d0]\n\t" \
        "subq $1536, %[d1]\n\t" \
        "subq $8, %[pxi]\n\t" \
        "decq %[rcnt]\n\t" \
        "jnz 1b\n\t" \
        : [px0]"+&r"(px0), [px2]"+&r"(px2), [d0]"+&r"(d0), [d1]"+&r"(d1), \
          [pxi]"+&r"(pxi), [rcnt]"+&r"(rcnt) \
        : \
        : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7", \
          "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","cc","memory" \
    ); \
}
DEF_PREP_A_COPY(prep_a_copy)
#undef PAC_HALF
#undef DEF_PREP_A_COPY
static inline void reduce_pair(V *v, float *out) {
    V t = (v[0]+v[2])+(v[1]+v[3]);
    __m128 s = _mm256_castps256_ps128(t) + _mm256_extractf128_ps(t,1);
    _mm_storel_pi((__m64 *)out, _mm_permute_ps(s,0x88)-_mm_permute_ps(s,0xdd));
}
static __attribute__((noinline,aligned(16))) void pack_a11_s3(const float *a) {
    for(int i=0;i<H;i+=2) {
        float *s=A_str2+i*H, *d=SCR256.s.a12pack+i*H;
        V x[2]={0}, y[2]={0};
        #pragma GCC unroll 8
        for(int g=0;g<8;g++) {
            const float *p=a+256*i+8*g; const int k=32*g;
            V r0=_mm256_loadu_ps(p), r1=_mm256_loadu_ps(p+256);
            V r2=_mm256_loadu_ps(p+64), r3=_mm256_loadu_ps(p+320);
            _mm256_store_ps(d+k,r2); _mm256_store_ps(d+k+8,r3);
            _mm256_store_ps(d+k+16,r0); _mm256_store_ps(d+k+24,r1);
            V e=_mm256_shuffle_ps(r0,r1,0x88), o=_mm256_shuffle_ps(r0,r1,0xdd);
            x[g%2]=_mm256_fmadd_ps(e,o,x[g%2]);
            r0-=_mm256_loadu_ps(p+H*256); r1-=_mm256_loadu_ps(p+H*256+256);
            r2-=_mm256_loadu_ps(p+H*256+64); r3-=_mm256_loadu_ps(p+H*256+320);
            _mm256_store_ps(s+k,r2); _mm256_store_ps(s+k+8,r3);
            _mm256_store_ps(s+k+16,r0); _mm256_store_ps(s+k+24,r1);
            e=_mm256_shuffle_ps(r0,r1,0x88); o=_mm256_shuffle_ps(r0,r1,0xdd);
            y[g%2]=_mm256_fmadd_ps(e,o,y[g%2]);
        }
        V t[4]={x[0],x[1]}, u[4]={y[0],y[1]};
        reduce_pair(t,SCR256.s.x1+i);
        reduce_pair(u,SCR256.s.x7+i);
    }
}
static __attribute__((noinline,aligned(16))) void pack_s1_s2(const float *a) {
    for(int i=0;i<H;i+=2) {
        float *s=A_str2+i*H, *d=SCR256.s.a12pack+i*H;
        V x[2]={0}, y[2]={0};
        #pragma GCC unroll 8
        for(int g=0;g<8;g++) {
            const float *p=a+256*i+8*g; const int k=32*g;
            if(!(g&1)) {
                _mm_prefetch((const char *)(p+512),_MM_HINT_T0); _mm_prefetch((const char *)(p+576),_MM_HINT_T0);
                _mm_prefetch((const char *)(p+768),_MM_HINT_T0); _mm_prefetch((const char *)(p+832),_MM_HINT_T0);
            }
            V r0=_mm256_loadu_ps(p), r1=_mm256_loadu_ps(p+256);
            V r2=_mm256_loadu_ps(p+64), r3=_mm256_loadu_ps(p+320);
            r2-=_mm256_load_ps(s+k); r3-=_mm256_load_ps(s+k+8);
            r0-=_mm256_load_ps(s+k+16); r1-=_mm256_load_ps(s+k+24);
            _mm256_store_ps(s+k,r2); _mm256_store_ps(s+k+8,r3);
            _mm256_store_ps(s+k+16,r0); _mm256_store_ps(s+k+24,r1);
            V e=_mm256_shuffle_ps(r0,r1,0x88), o=_mm256_shuffle_ps(r0,r1,0xdd);
            y[g%2]=_mm256_fmadd_ps(e,o,y[g%2]);
            r2+=_mm256_load_ps(d+k); r3+=_mm256_load_ps(d+k+8);
            r0+=_mm256_load_ps(d+k+16); r1+=_mm256_load_ps(d+k+24);
            _mm256_store_ps(d+k,r2); _mm256_store_ps(d+k+8,r3);
            _mm256_store_ps(d+k+16,r0); _mm256_store_ps(d+k+24,r1);
            e=_mm256_shuffle_ps(r0,r1,0x88); o=_mm256_shuffle_ps(r0,r1,0xdd);
            x[g%2]=_mm256_fmadd_ps(e,o,x[g%2]);
        }
        V t[4]={x[0],x[1]}, u[4]={y[0],y[1]};
        reduce_pair(t,SCR256.s.x5+i);
        reduce_pair(u,xi+i);
    }
}
static __attribute__((noinline,aligned(16))) void pack_s4_a12(const float *a) {
    for(int i=H-2;i>=0;i-=2) {
        float *s=A_str2+i*H, *d=SCR256.s.a12pack+i*H;
        V x[2]={0}, y[2]={0};
        #pragma GCC unroll 8
        for(int g=0;g<8;g++) {
            const float *p=a+256*i+8*g;
            V r0=_mm256_loadu_ps(p), r1=_mm256_loadu_ps(p+256);
            V r2=_mm256_loadu_ps(p+64), r3=_mm256_loadu_ps(p+320);
            int k=32*g;
            _mm256_store_ps(d+k,r2); _mm256_store_ps(d+k+8,r3);
            _mm256_store_ps(d+k+16,r0); _mm256_store_ps(d+k+24,r1);
            V e=_mm256_shuffle_ps(r0,r1,0x88), o=_mm256_shuffle_ps(r0,r1,0xdd);
            x[g%2]=_mm256_fmadd_ps(e,o,x[g%2]);
            r2-=_mm256_load_ps(s+k); r3-=_mm256_load_ps(s+k+8);
            r0-=_mm256_load_ps(s+k+16); r1-=_mm256_load_ps(s+k+24);
            _mm256_store_ps(s+k,r2); _mm256_store_ps(s+k+8,r3);
            _mm256_store_ps(s+k+16,r0); _mm256_store_ps(s+k+24,r1);
            y[g%2]=_mm256_fmadd_ps(_mm256_shuffle_ps(r0,r1,0x88),
                                  _mm256_shuffle_ps(r0,r1,0xdd),y[g%2]);
        }
        V t[4]={x[0],x[1]}, u[4]={y[0],y[1]};
        reduce_pair(t,SCR256.s.x12+i);
        reduce_pair(u,xi+i);
    }
}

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
#define FK_P6_DUO(R, O, D, S, P, F, ST)  "vaddps " #O "(%[c]), %%ymm" #R ", %%ymm" #R "\n\t"  "vmovaps " #O "+136704(%[c]), %%ymm15\n\t"  "vaddps " #P \
    "(%[c]), %%ymm" #S ", %%ymm" #S "\n\t"  "vmovaps " #P "+136704(%[c]), %%ymm13\n\t"  "vaddps " #O "+68352(%[c]), %%ymm" #R ", %%ymm14\n\t" \
    "vaddps " #P "+68352(%[c]), %%ymm" #S ", %%ymm12\n\t"  "vaddps %%ymm" #R ", %%ymm15, %%ymm" #R "\n\t"  "vaddps %%ymm" #S ", %%ymm13, %%ymm" #S \
    "\n\t"  "vaddps %%ymm14, %%ymm15, %%ymm15\n\t"  "vaddps %%ymm12, %%ymm13, %%ymm13\n\t"  "vmovaps %%ymm14, " #O "+68352(%[c])\n\t" \
    "vmovaps %%ymm12, " #P "+68352(%[c])\n\t"  ST " %%ymm15, " #D "(%[cout])\n\t"  ST " %%ymm13, " #F "(%[cout])\n\t"  "vmovaps %%ymm" #R ", " #O \
    "+136704(%[c])\n\t"  "vmovaps %%ymm" #S ", " #P "+136704(%[c])\n\t"
#define FK_EPI_P6(ST) FK_P6_DUO(0, 0, 0, 1, 32, 32, ST) FK_P6_DUO(4, 128, 1024, 5, 160, 1056, ST) FK_P6_DUO(2, 64, 64, 3, 96, 96, ST) FK_P6_DUO(6, \
    192, 1088, 7, 224, 1120, ST)
#define FK_STEP(SHIFT, EV, OD)  "prefetcht0 2048(%[xs])\n\t" "prefetcht0 2112(%[xs])\n\t" "prefetcht0 3072(%[xs])\n\t" "prefetcht0 3136(%[xs])\n\t" \
    "prefetcht0 3072(%[xp])\n\t" "prefetcht0 3136(%[xp])\n\t" "prefetcht0 4096(%[xp])\n\t" "prefetcht0 4160(%[xp])\n\t"  "vbroadcastss " #SHIFT \
    "+64(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+96(%[ap]), %%ymm13\n\t"  EV(0, xs, 128, 14) EV(32, xs, 192, 15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t"  EV(64, xs, 384, 14) EV(96, xs, 448, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t"  "vbroadcastss " \
    #SHIFT "+68(%[ap]), %%ymm12\n\t" "vbroadcastss " #SHIFT "+100(%[ap]), %%ymm13\n\t"  OD(0, xs, 160, 14) OD(32, xs, 224, 15) \
    "vfmsub231ps 128(%[d]), %%ymm14, %%ymm8\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t" \
    "vfmsub231ps 192(%[d]), %%ymm15, %%ymm9\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t"  OD(64, xs, \
    416, 14) OD(96, xs, 480, 15)  "vfmsub231ps 384(%[d]), %%ymm14, %%ymm10\n\t"  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"  "vfmsub231ps 448(%[d]), %%ymm15, %%ymm11\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t"  "vbroadcastss 0(%[ap]), %%ymm12\n\t" "vbroadcastss 32(%[ap]), %%ymm13\n\t"  EV(0, xp, 0, 14) EV(32, \
    xp, 32, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t"  EV(64, xp, 64, 14) EV(96, xp, 96, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    "vbroadcastss 4(%[ap]), %%ymm12\n\t" "vbroadcastss 36(%[ap]), %%ymm13\n\t"  OD(0, xp, 256, 14) OD(32, xp, 288, 15) \
    "vfmadd231ps %%ymm14, %%ymm12, %%ymm0\n\t" "vfmadd231ps %%ymm14, %%ymm13, %%ymm4\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm1\n\t" \
    "vfmadd231ps %%ymm15, %%ymm13, %%ymm5\n\t"  OD(64, xp, 320, 14) OD(96, xp, 352, 15)  "vfmadd231ps %%ymm14, %%ymm12, %%ymm2\n\t" \
    "vfmadd231ps %%ymm14, %%ymm13, %%ymm6\n\t"  "vfmadd231ps %%ymm15, %%ymm12, %%ymm3\n\t" "vfmadd231ps %%ymm15, %%ymm13, %%ymm7\n\t" \
    "addq $512, %[d]\n\t"
#define DEF_FK_FIRST(NAME, EV, OD, EPI)  static __attribute__((noinline, aligned(32))) void NAME(  const float *src, float *dst, float *bias, float \
    *c_scr, float *c_out, const float *ap) {  const float *xs = src, *xp = src + 64 * 256;  float *d = dst;  unsigned long gc = 16;  __asm__ \
    __volatile__(  "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t"  "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" \
    "vxorps %%xmm3, %%xmm3, %%xmm3\n\t"  "vxorps %%xmm4, %%xmm4, %%xmm4\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t"  "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" \
    "vxorps %%xmm7, %%xmm7, %%xmm7\n\t"  "vxorps %%xmm8, %%xmm8, %%xmm8\n\t" "vxorps %%xmm9, %%xmm9, %%xmm9\n\t" \
    "vxorps %%xmm10, %%xmm10, %%xmm10\n\t" "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"  ".p2align 5\n\t" "1:\n\t"  FK_STEP(0, EV, OD) \
    "addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t" "addq $8, %[ap]\n\t"  FK_STEP(0, EV, OD)  "addq $2048, %[xp]\n\t" "addq $2048, %[xs]\n\t" \
    "addq $8, %[ap]\n\t" "decl %k[gc]\n\t" "jz 3f\n\t"  "testb $1, %b[gc]\n\t" "jnz 1b\n\t"  "addq $96, %[ap]\n\t" "jmp 1b\n\t"  "3:\n\t" \
    "vmovaps %%ymm8, 0(%[bias])\n\t" "vmovaps %%ymm9, 32(%[bias])\n\t"  "vmovaps %%ymm10, 64(%[bias])\n\t" "vmovaps %%ymm11, 96(%[bias])\n\t"  EPI  : \
    [xp]"+&r"(xp), [xs]"+&r"(xs), [ap]"+&r"(ap), [d]"+&r"(d), [gc]"+&r"(gc)  : [c]"r"(c_scr), [cout]"r"(c_out), [bias]"r"(bias), [step]"r" \
    ((ptrdiff_t)1024)  : "ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",  "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15","cc","memory" \
    );  }
DEF_FK_FIRST(first_copy_store,  FK_COPY, FK_COPY1, FK_SCR(FK_EPI_STC))
DEF_FK_FIRST(first_copy_acc,    FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_STD))
DEF_FK_FIRST(first_copy_acc_nt, FK_COPY, FK_COPY1, FK_SCR(FK_EPI_ADDC) FK_DST(FK_EPI_NTD))
DEF_FK_FIRST(first_xmo_p6,      FK_XMO,  FK_XMO1,  FK_EPI_P6("vmovups"))
DEF_FK_FIRST(first_xmo_p6_nt,   FK_XMO,  FK_XMO1,  FK_EPI_P6("vmovntps"))
static __attribute__((noinline, aligned(32))) void prep_t4(const float *restrict b, float *restrict y, float *restrict bias) {
    V e[4]={0};
    __m256i top=SCR256.s.top_b;
    for(int k=0;k<H*32;k+=128)
        #pragma GCC unroll 4
        for(int c=0;c<4;c++) {
            const int o=k+8*c, p=k+32+16*(c%2)+64*(c/2);
            V r0=_mm256_load_ps(b+o), r1=_mm256_load_ps(b+o+64), r2=_mm256_load_ps(b+p), r3=_mm256_load_ps(b+p+8);
            V q=_mm256_mul_ps(r2,r2); q=_mm256_fmadd_ps(r3,r3,q); q=_mm256_fmadd_ps(r0,r0,q); q=_mm256_fmadd_ps(r1,r1,q);
            top=_mm256_max_epu32(top,_mm256_castps_si256(q));
            r0-=_mm256_load_ps(y+o); r1-=_mm256_load_ps(y+o+64); r2-=_mm256_load_ps(y+p); r3-=_mm256_load_ps(y+p+8);
            _mm256_store_ps(y+o,r0); _mm256_store_ps(y+o+64,r1); _mm256_store_ps(y+p,r2); _mm256_store_ps(y+p+8,r3);
            e[c]=_mm256_fmsub_ps(r2,r3,e[c]);
        }
    for(int c=0;c<4;c++) _mm256_store_ps(bias+8*c,e[c]);
    SCR256.s.top_b=top;
}

#define L(d,o) "vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N(d,o) "vmovaps " #o "(%rsi),%ymm" #d "\n"
#define G(d,o) "vmovaps " #o "(%r10),%ymm" #d "\n"
#define K(d,o) "vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define X(d,o) "vbroadcastss " #o "(%r8),%ymm" #d "\n"
#define A(d,a,b) "vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define U(d,a,b) "vsubps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define F(d,a,b) "vfmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Fn(d,a,b) "vfnmadd231ps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define M(d,a,b) "vmulps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define O(d) "vxorps %xmm" #d ",%xmm" #d ",%xmm" #d "\n"
#define P(d,o) "vaddps " #o "(%rdx),%ymm" #d ",%ymm" #d "\n"
#define Q(d,o) "vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define S(d,o) "vmovaps %ymm" #d "," #o "(%rdx)\n"
#define T(d,o) "vmovaps %ymm" #d "," #o "(%r10)\n"
#define R(r,o) "leaq " #o "(%" #r "),%" #r "\n"
#define A3(d,a,b) "{vex3} vaddps %ymm" #b ",%ymm" #a ",%ymm" #d "\n"
#define Kd(d,o) "{disp32} vbroadcastss " #o "(%rcx),%ymm" #d "\n"
#define L3(d,o) "{vex3} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Lb(d,o) "{vex3} {disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define Ld(d,o) "{disp32} vmovaps " #o "(%rdi),%ymm" #d "\n"
#define N3(d,o) "{vex3} vmovaps " #o "(%rsi),%ymm" #d "\n"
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
#define W(d,o) MV " %ymm" #d "," #o "(%r10)\n"
#define V(d,o) MV " %ymm" #d "," #o "(%r11)\n"
#define Qd(d,o) "{disp32} vaddps " #o "(%r10),%ymm" #d ",%ymm" #d "\n"
#define Gs(V,W,Y) \
L3(4,V-192)L(5,V-160)A3(6,2,5)A3(7,3,4)F(8,7,6)A(5,1,5)L(6,V-128)L(7,V-96)A3(4,0,4)F(12,4,5)A(4,3,6)A(5,2,7)F(9,4,5)K(4,W+0)K(5,W+32)A(6,0,6)A3(7,1,7)F(13,6,7)L(6,V-256) \
L(7,V-224)F(14,5,6)F(10,4,6)F(11,4,7)F(15,5,7)L3(6,V-320)L(7,V-288)F(8,4,6)F(12,5,6)F(9,4,7)F(13,5,7)L3(4,V+64)A(5,0,4)A3(4,3,4)L3(6,V+96)A(7,1,6)A(6,2,6)F(10,4,6) \
L(4,V+128)A3(0,0,4)L3(6,V+160)A3(2,2,6)A3(1,1,6)Kd(6,W+4)A3(3,3,4)Ld(4,V-32)F(14,5,7)F(15,0,1)F(11,3,2)K(0,Y+100)L(1,V-64)Kd(3,W+36)L(5,V+32)L(2,V+0)F(12,3,1)F(8,6,1) \
F(9,6,4)F(13,3,4)F(10,6,2)F(14,3,2)K(1,Y+96)Kd(2,Y+64)F(15,3,5)F(11,6,5)K(3,Y+68)
#define Gm(V,W,Y) \
L3(4,V-192)L(5,V-160)A(6,3,5)A3(7,2,4)S(8,-256)M(8,7,6)A(5,0,5)L3(6,V-128)L(7,V-96)A(4,1,4)S(12,-128)M(12,4,5)A(4,2,6)A(5,3,7)S(9,-224)M(9,4,5)L3(4,V-256)K(5,W+32)A3(6,1,6) \
A(7,0,7)S(13,-96)M(13,6,7)Kd(6,W+0)S(14,-64)M(14,5,4)S(10,-192)M(10,6,4)L(4,V-224)S(15,-32)M(15,5,4)S(11,-160)M(11,6,4)L3(4,V-320)F(8,6,4)F(12,5,4)L3(4,V-288)F(13,5,4)F(9,6,4)L(4,V+64)Ld(5,V+96) \
A(6,0,5)A(5,3,5)A(7,2,4)A(4,1,4)F(14,4,6)L(4,V+128)A(2,2,4)L(6,V+160)A(3,3,6)A3(0,0,6)Ld(6,V-32)A3(1,1,4)Kd(4,W+4)F(10,7,5)F(15,1,0)F(11,2,3) \
L3(3,V+32)L(1,V-64)K(0,Y+96)K(5,W+36)L(7,V+0)F(12,5,1)F(8,4,1)F(9,4,6)F(13,5,6)F(10,4,7)K(1,Y+100)K(2,Y+68)F(14,5,7)F(15,5,3)F(11,4,3)Kd(3,Y+64)
#define Gr(V,W,Y) \
L3(4,V-192)L(5,V-160)A(6,3,5)A3(7,2,4)F(8,7,6)A(5,0,5)L3(6,V-128)L(7,V-96)A(4,1,4)F(12,4,5)A(4,2,6)A(5,3,7)F(9,4,5)L3(4,V-256)K(5,W+32)A3(6,1,6) \
A(7,0,7)F(13,6,7)Kd(6,W+0)F(14,5,4)F(10,6,4)L(4,V-224)F(15,5,4)F(11,6,4)L3(4,V-320)F(8,6,4)F(12,5,4)L3(4,V-288)F(13,5,4)F(9,6,4)L(4,V+64)Ld(5,V+96) \
A(6,0,5)A(5,3,5)A(7,2,4)A(4,1,4)F(14,4,6)L(4,V+128)A(2,2,4)L(6,V+160)A(3,3,6)A3(0,0,6)Ld(6,V-32)A3(1,1,4)Kd(4,W+4)F(10,7,5)F(15,1,0)F(11,2,3) \
L3(3,V+32)L(1,V-64)K(0,Y+96)K(5,W+36)L(7,V+0)F(12,5,1)F(8,4,1)F(9,4,6)F(13,5,6)F(10,4,7)K(1,Y+100)K(2,Y+68)F(14,5,7)F(15,5,3)F(11,4,3)Kd(3,Y+64)
#define Grn(V,W,Y) \
L3(4,V-192)L(5,V-160)U(6,3,5)U3(7,2,4)Fn(8,7,6)U(5,0,5)L3(6,V-128)L(7,V-96)U(4,1,4)Fn(12,4,5)U(4,2,6)U(5,3,7)Fn(9,4,5)L3(4,V-256)K(5,W+32)U3(6,1,6) \
U(7,0,7)Fn(13,6,7)Kd(6,W+0)F(14,5,4)F(10,6,4)L(4,V-224)F(15,5,4)F(11,6,4)L3(4,V-320)F(8,6,4)F(12,5,4)L3(4,V-288)F(13,5,4)F(9,6,4)L(4,V+64)Ld(5,V+96) \
U(6,0,5)U(5,3,5)U(7,2,4)U(4,1,4)Fn(14,4,6)L(4,V+128)U(2,2,4)L(6,V+160)U(3,3,6)U3(0,0,6)Ld(6,V-32)U3(1,1,4)Kd(4,W+4)Fn(10,7,5)Fn(15,1,0)Fn(11,2,3) \
L3(3,V+32)L(1,V-64)K(0,Y+96)K(5,W+36)L(7,V+0)F(12,5,1)F(8,4,1)F(9,4,6)F(13,5,6)F(10,4,7)K(1,Y+100)K(2,Y+68)F(14,5,7)F(15,5,3)F(11,4,3)Kd(3,Y+64)
#define Gsn(V,W,Y) \
L3(4,V-192)L(5,V-160)U3(6,2,5)U3(7,3,4)Fn(8,7,6)U(5,1,5)L(6,V-128)L(7,V-96)U3(4,0,4)Fn(12,4,5)U(4,3,6)U(5,2,7)Fn(9,4,5)K(4,W+0)K(5,W+32)U(6,0,6)U3(7,1,7)Fn(13,6,7)L(6,V-256) \
L(7,V-224)F(14,5,6)F(10,4,6)F(11,4,7)F(15,5,7)L3(6,V-320)L(7,V-288)F(8,4,6)F(12,5,6)F(9,4,7)F(13,5,7)L3(4,V+64)U(5,0,4)U3(4,3,4)L3(6,V+96)U(7,1,6)U(6,2,6)Fn(10,4,6) \
L(4,V+128)U3(0,0,4)L3(6,V+160)U3(2,2,6)U3(1,1,6)Kd(6,W+4)U3(3,3,4)Ld(4,V-32)Fn(14,5,7)Fn(15,0,1)Fn(11,3,2)K(0,Y+100)L(1,V-64)Kd(3,W+36)L(5,V+32)L(2,V+0)F(12,3,1)F(8,6,1) \
F(9,6,4)F(13,3,4)F(10,6,2)F(14,3,2)K(1,Y+96)Kd(2,Y+64)F(15,3,5)F(11,6,5)K(3,Y+68)
#define Ga(V,W,Y) \
L(4,V-192)L3(5,V-160)A3(6,1,4)A3(4,2,4)A(7,0,5)A3(5,3,5)F(12,4,7)Ld(4,V-128)L(7,V-96)F(8,6,5)A(5,3,7)A3(6,1,4)F(9,6,5)K(5,W+0)K(6,W+32)A(7,0,7)A(4,2,4)F(13,4,7) \
L3(4,V-256)L3(7,V-224)F(14,6,4)F(10,5,4)F(15,6,7)F(11,5,7)L(4,V-288)L(7,V-320)F(8,5,7)F(12,6,7)F(13,6,4)F(9,5,4)Lb(4,V+96)A3(5,3,4)A3(4,0,4)L(6,V+64)A(7,1,6)A3(6,2,6) \
F(14,6,4)L(4,V+160)L3(6,V+128)A(1,1,6)A(2,2,6)A3(0,0,4)Lb(6,V-32)F(10,7,5)A(3,3,4)L(4,V-64)F(15,2,0)F(11,1,3)K(0,Y+96)K(3,W+4)K(5,W+36)Ld(7,V+0)K(1,Y+68)F(9,3,6)F(8,3,4) \
F(12,5,4)F(13,5,6)K(2,Y+100)F(14,5,7)F(10,3,7)L(4,V+32)F(15,5,4)F(11,3,4)K(3,Y+64)
#define Gan(V,W,Y) \
L(4,V-192)L3(5,V-160)U3(6,1,4)U3(4,2,4)U(7,0,5)U3(5,3,5)Fn(12,4,7)Ld(4,V-128)L(7,V-96)Fn(8,6,5)U(5,3,7)U3(6,1,4)Fn(9,6,5)K(5,W+0)K(6,W+32)U(7,0,7)U(4,2,4)Fn(13,4,7) \
L3(4,V-256)L3(7,V-224)F(14,6,4)F(10,5,4)F(15,6,7)F(11,5,7)L(4,V-288)L(7,V-320)F(8,5,7)F(12,6,7)F(13,6,4)F(9,5,4)Lb(4,V+96)U3(5,3,4)U3(4,0,4)L(6,V+64)U(7,1,6)U3(6,2,6) \
Fn(14,6,4)L(4,V+160)L3(6,V+128)U(1,1,6)U(2,2,6)U3(0,0,4)Lb(6,V-32)Fn(10,7,5)U(3,3,4)L(4,V-64)Fn(15,2,0)Fn(11,1,3)K(0,Y+96)K(3,W+4)K(5,W+36)Ld(7,V+0)K(1,Y+68)F(9,3,6)F(8,3,4) \
F(12,5,4)F(13,5,6)K(2,Y+100)F(14,5,7)F(10,3,7)L(4,V+32)F(15,5,4)F(11,3,4)K(3,Y+64)
#define Gz(V,W,Y) \
L(4,V-192)L(5,V-160)A3(6,0,4)A(7,1,5)A(5,3,5)A(4,2,4)F(12,6,7)L3(6,V-128)Lb(7,V-96)F(8,4,5)A(4,2,6)A(5,3,7)F(9,4,5)K(4,W+0)K(5,W+32)A(6,0,6)A3(7,1,7)F(13,6,7)L3(6,V-256) \
F(10,4,6)F(14,5,6)L(6,V-224)F(15,5,6)F(11,4,6)L(6,V-320)L(7,V-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)Ld(4,V+64)L3(5,V+96)A3(6,0,4)A(7,3,5)A(5,1,5)A(4,2,4)F(14,6,5) \
L3(5,V+128)L3(6,V+160)F(10,4,7)A(3,3,6)A(0,0,5)Ld(4,V+0)A(1,1,6)A(2,2,5)L(5,V-32)F(11,2,3)F(15,0,1)K(0,Y+100)Lb(2,V-64)K(1,Y+96)Kd(3,W+36)K(6,W+4)F(8,6,2)F(9,6,5) \
F(13,3,5)F(12,3,2)Ld(5,V+32)K(2,Y+68)F(14,3,4)F(10,6,4)F(11,6,5)F(15,3,5)K(3,Y+64)
#define Gzn(V,W,Y) \
L(4,V-192)L(5,V-160)U3(6,0,4)U(7,1,5)U(5,3,5)U(4,2,4)Fn(12,6,7)L3(6,V-128)Lb(7,V-96)Fn(8,4,5)U(4,2,6)U(5,3,7)Fn(9,4,5)K(4,W+0)K(5,W+32)U(6,0,6)U3(7,1,7)Fn(13,6,7)L3(6,V-256) \
F(10,4,6)F(14,5,6)L(6,V-224)F(15,5,6)F(11,4,6)L(6,V-320)L(7,V-288)F(8,4,6)F(12,5,6)F(13,5,7)F(9,4,7)Ld(4,V+64)L3(5,V+96)U3(6,0,4)U(7,3,5)U(5,1,5)U(4,2,4)Fn(14,6,5) \
L3(5,V+128)L3(6,V+160)Fn(10,4,7)U(3,3,6)U(0,0,5)Ld(4,V+0)U(1,1,6)U(2,2,5)L(5,V-32)Fn(11,2,3)Fn(15,0,1)K(0,Y+100)Lb(2,V-64)K(1,Y+96)Kd(3,W+36)K(6,W+4)F(8,6,2)F(9,6,5) \
F(13,3,5)F(12,3,2)Ld(5,V+32)K(2,Y+68)F(14,3,4)F(10,6,4)F(11,6,5)F(15,3,5)K(3,Y+64)
__asm__(".text\n.p2align 7\np128_store:\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"jmp 1f\n.p2align 7\n.fill 27,1,0xcc\n"
"1:\nmovl $8,%eax\n"K(0,100)K(1,96)Kd(2,64)K(3,68)"2:\n"Gs(0,0,8)Gsn(512,8,16)Gs(1024,16,24)"decl %eax\nje 3f\n"Gsn(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n"
"jmp 2b\n.fill 12,1,0x90\n3:\n"L(4,1344)L(5,1376)U(6,0,4)U(7,1,5)U(5,2,5)U3(4,3,4)Fn(12,6,7)Fn(8,5,4)L(6,1408)L3(7,1440)U(4,3,6)U3(5,1,7)U(6,0,6)
Fn(13,5,6)K(5,56)Kd(6,24)"prefetcht0 320(%rdx)\n"U3(7,2,7)Fn(9,4,7)L(4,1312)L(7,1280)F(10,6,7)F(11,6,4)F(15,5,4)L(4,1216)F(12,5,4)F(14,5,7)L3(7,1248)F(13,5,7)F(9,6,7)
L3(5,1632)L(7,1600)F(8,6,4)U(4,1,5)U(6,2,5)"prefetcht0 384(%rdx)\n"U3(5,3,7)Fn(10,6,5)L3(5,1696)L(6,1568)U(7,0,7)U3(2,2,5)Fn(14,4,7)U3(4,1,5)
Kd(7,60)K(1,28)L3(5,1664)U(3,3,5)Fn(11,2,3)F(11,6,1)F(15,6,7)L3(2,1536)L3(3,1472)F(8,1,3)U(6,0,5)S3(11,96)L3(0,1504)F(14,7,2)X(5,8)F(9,1,0)Sb(9,32)F(12,7,3)N(3,0)F(10,1,2)
Sd(8,0)F(13,7,0)Xd(1,12)U(8,3,5)S(12,128)Fn(15,4,6)Nd(2,64)N3(0,96)U(11,0,5)S3(14,192)U3(12,3,1)S(10,64)U3(14,2,1)S3(13,160)N(7,32)U3(10,2,5)
U(9,7,5)S3(15,224)U(13,7,1)U3(15,0,1)"add $-14336,%rdi\nadd $128,%rcx\nadd $8,%r8\nadd $256,%rdx\n""decl %r9d\njne 1b\nret\n"
);
__asm__(
".p2align 7\np128_raw:\nmov 8(%rsp),%r10\nmov 16(%rsp),%r11\n"
"add $320,%rdi\n"O(8)O(12)O(9)O(13)O(10)O(14)O(11)O(15)".byte 0xe9\n.long 1f-.-4\n.fill 91,1,0xcc\n1:\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)"2:\n"
Gr(0,0,8)"4:\n"Grn(512,8,16)Gr(1024,16,24)"decl %eax\nje 3f\n"Grn(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n""jmp 2b\n.fill 10,1,0x90\n3:\n"
L(4,1344)U3(5,2,4)L(6,1376)U(7,1,4)U(4,0,6)U(6,3,6)Fn(8,5,6)Fn(12,7,4)L(5,1408)"prefetcht0 (%r10)\n"U3(6,2,5)U(4,1,5)L3(7,1440)U3(5,0,7)Fn(13,4,5)Kd(4,24)U3(5,3,7)Fn(9,6,5)
L(7,1312)L(5,1280)Kd(6,56)F(10,4,5)F(14,5,6)"prefetcht0 320(%rdx)\n"F(15,7,6)L(5,1216)F(12,6,5)F(11,4,7)L(7,1248)F(13,6,7)F(9,4,7)L(6,1632)"prefetcht0 (%r10,%r11)\nlea (%r10,%r11,2),%r10\n"L(7,1600)
F(8,4,5)U(4,0,6)U3(5,2,7)U(6,3,6)Fn(10,5,6)U(5,1,7)L3(6,1696)L(7,1568)Fn(14,4,5)"prefetcht0 384(%rdx)\n"L3(4,1664)U3(5,3,6)U3(3,2,4)Kd(2,60)U3(0,0,6)
K(6,28)F(11,7,6)Fn(11,5,3)F(15,7,2)L3(3,1472)L3(5,1504)F(8,6,3)U3(7,1,4)L3(1,1536)F(14,2,1)F(9,6,5)F(12,2,3)
F(10,6,1)F(13,2,5)Fn(15,0,7)
"add $-14336,%rdi\nadd $128,%rcx\nadd $256,%rdx\nmovl $8,%eax\n"K(0,96)K(1,100)K(2,68)Kd(3,64)Gm(0,0,8)"decl %r9d\njne 4b\nret\n"
);
#define MV "vmovntps"
__asm__(".p2align 7\n" "p128_add_nt" ":\nmov 8(%rsp),%r10\nmov 16(%rsp),%r11\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"jmp 1f\n.p2align 7\n.fill 58,1,0xcc\n"
"1:\nmovl $8,%eax\n"K(0,96)K(1,68)K(2,100)K(3,64)"2:\n"Ga(0,0,8)Gan(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Gan(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n"
"jmp 2b\n.fill 7,1,0x90\n3:\n"L3(4,1344)L3(5,1376)U3(6,2,4)U3(7,3,5)U3(5,0,5)"prefetcht0 256(%rdx)\n"U3(4,1,4)Fn(8,7,4)L(4,1408)L3(7,1440)"prefetcht0 384(%rdx)\n"
"prefetcht0 (%r10,%r11)\n"Fn(12,6,5)U(5,2,4)U3(6,0,7)U(7,3,7)U(4,1,4)Fn(13,5,6)L(5,1312)Fn(9,7,4)Pb(8,0)K(6,24)L(4,1280)F(11,5,6)Kd(7,56)F(10,6,4)F(15,5,7)L3(5,1248)
F(14,4,7)L(4,1216)F(12,7,4)F(8,6,4)L(4,1632)F(9,6,5)U(6,3,4)F(13,7,5)L3(5,1600)"prefetcht0 448(%rdx)\n"U(7,1,5)Fn(10,6,7)L(6,1664)U(7,2,6)U(2,2,5)L(5,1696)U3(3,3,5)
U3(1,1,6)U3(6,0,4)Fn(14,2,6)"prefetcht0 1024(%r10,%r11)\n"L(4,1472)L(2,1504)P3(12,128)Kd(6,28)P(14,192)U(0,0,5)K(5,60)F(8,4,6)P(13,160)F(12,4,5)L3(4,1568)Fn(15,7,0)Pb(9,32)
L(0,1536)F(11,6,4)Nb(7,32)P(10,64)W(8,0)W(12,1024)F(9,2,6)F(13,2,5)Nd(2,64)F(10,6,0)W(9,32)N(6,0)Fn(11,3,1)F(14,5,0)Xd(1,8)W(10,64)"prefetcht0 320(%rdx)\n"X(3,12)U(9,7,1)
U3(10,2,1)F(15,5,4)U(8,6,1)U(12,6,3)W(13,1056)W(14,1088)P3(11,96)U(13,7,3)N(0,96)U3(14,2,3)P(15,224)W(11,96)W(15,1120)U(15,0,3)U(11,0,1)
"add $-14336,%rdi\nadd $128,%rcx\nadd $8,%r8\nadd $256,%rdx\n""add $2048,%r10\ndecl %r9d\njne 1b\nret\n"
);
__asm__(".p2align 7\n" "p128_last_nt" ":\nmov 8(%rsp),%r10\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"jmp 1f\n.p2align 7\n.fill 58,1,0xcc\n"
"1:\nmovl $8,%eax\n"K(0,96)K(1,68)K(2,100)K(3,64)"2:\n"Ga(0,0,8)Gan(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Gan(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n"
"jmp 2b\n.fill 7,1,0x90\n3:\n"L3(4,1344)L3(5,1376)U3(6,2,4)U3(7,3,5)U3(5,0,5)"prefetcht0 256(%rdx)\n"U3(4,1,4)Fn(8,7,4)L(4,1408)L3(7,1440)"prefetcht0 384(%rdx)\n"Fn(12,6,5)
U(5,2,4)U3(6,0,7)U(7,3,7)U(4,1,4)Fn(13,5,6)L(5,1312)Fn(9,7,4)Pb(8,0)K(6,24)L(4,1280)F(11,5,6)Kd(7,56)F(10,6,4)F(15,5,7)L3(5,1248)F(14,4,7)L(4,1216)F(12,7,4)F(8,6,4)
L(4,1632)F(9,6,5)U(6,3,4)F(13,7,5)L3(5,1600)"prefetcht0 448(%rdx)\n"U(7,1,5)Fn(10,6,7)L(6,1664)U(7,2,6)U(2,2,5)L(5,1696)U3(3,3,5)U3(1,1,6)U3(6,0,4)Fn(14,2,6)L(4,1472)
L(2,1504)P3(12,128)Kd(6,28)P(14,192)U(0,0,5)K(5,60)F(8,4,6)P(13,160)F(12,4,5)L3(4,1568)Fn(15,7,0)Pb(9,32)L(0,1536)F(11,6,4)Nb(7,32)P(10,64)W(8,0)W(12,1024)F(9,2,6)
F(13,2,5)Nd(2,64)F(10,6,0)W(9,32)N(6,0)Fn(11,3,1)F(14,5,0)Xd(1,8)W(10,64)"prefetcht0 320(%rdx)\n"X(3,12)U(9,7,1)U3(10,2,1)F(15,5,4)U(8,6,1)U(12,6,3)W(13,1056)W(14,1088)
P3(11,96)U(13,7,3)N(0,96)U3(14,2,3)P(15,224)W(11,96)W(15,1120)U(15,0,3)U(11,0,1)"add $-14336,%rdi\nadd $128,%rcx\nadd $8,%r8\nadd $256,%rdx\n"
"add $2048,%r10\ndecl %r9d\njne 1b\nret\n"
);
__asm__(".p2align 7\n" "p128_two_nt" ":\npush %rbx\npush %rbp\nmov 24(%rsp),%r11\nmov 32(%rsp),%rbx\nmov 40(%rsp),%rbp\nlea 68352(%rdx),%r10\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"jmp 1f\n.p2align 7\n.fill 94,1,0xcc\n"
"1:\nmovl $8,%eax\n"K(0,100)K(1,96)K(2,68)K(3,64)"2:\n"Gzn(0,0,8)Gz(512,8,16)Gzn(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n"
"jmp 2b\n.fill 4,1,0x90\n3:\n"L3(4,1344)A(5,0,4)L3(6,1376)A3(7,3,6)A(4,2,4)A3(6,1,6)F(8,7,4)F(12,5,6)L3(4,1440)L(7,1408)A(5,2,7)A(6,3,4)A(4,1,4)A(7,0,7)F(13,4,7)L(4,1216)
L3(7,1280)"prefetcht1 (%rbx)\n"F(9,5,6)K(5,24)K(6,56)F(10,7,5)F(14,7,6)F(8,4,5)L(7,1312)F(12,4,6)"prefetcht0 68736(%r10)\n"F(15,6,7)L3(4,1248)F(9,5,4)F(13,6,4)
L3(4,1632)L(6,1600)F(11,5,7)A(5,1,4)A3(7,2,6)A3(4,3,4)F(10,7,4)K(4,28)A(7,0,6)L3(6,1696)A3(3,3,6)A(1,1,6)L(6,1472)F(14,5,7)L3(5,1664)A(7,2,5)F(8,4,6)
"prefetcht0 68800(%r10)\n"K(2,60)F(11,3,7)"prefetcht0 320(%rdx)\n"L(3,1536)A3(7,0,5)L3(0,1568)F(15,1,7)L3(5,1504)F(13,2,5)F(15,2,0)F(9,4,5)F(12,6,2)Pd(8,0)F(14,2,3)
G(1,68352)G(7,68512)A(5,1,8)P(12,128)G(6,68480)G(2,68384)"prefetcht0 68608(%r10)\n"Q(8,0)A(1,1,8)V(1,0)F(10,4,3)"prefetcht1 (%rbx,%rbp)\nlea (%rbx,%rbp,2),%rbx\n"A(1,6,12)Td(8,0)Pb(9,32)
A(3,2,9)Q(12,128)A(6,6,12)"prefetcht0 576(%r10)\n"Q(9,32)A(2,2,9)Td(9,32)P(13,160)V(6,1024)F(11,4,0)A(6,7,13)"prefetcht0 448(%rdx)\n"P(10,64)T(12,128)T(5,68352)G(0,68416)
T(1,68480)Q(13,160)P(11,96)A(4,7,13)A(5,0,10)V(2,32)T(5,68416)G(1,68448)Q(10,64)G(7,68544)A(2,1,11)T(2,68448)T(6,68512)"prefetcht0 68672(%r10)\n"Nb(5,32)A(2,0,10)Q(11,96)
A(6,1,11)T(13,160)P(15,224)V(2,64)V(6,96)P3(14,192)X(0,8)A(1,7,14)G(2,68576)A(6,2,15)V(4,1056)Q(15,224)T(15,224)"prefetcht0 320(%r10)\n"Xd(4,12)T(3,68384)Nb(3,0)Q(14,192)
T(14,192)A(7,7,14)T(6,68576)U(9,5,0)U(12,3,4)U(13,5,4)Nd(6,96)T(1,68544)U(8,3,0)T(11,96)T(10,64)A(5,2,15)Nd(1,64)U3(10,1,0)U3(15,6,4)V(7,1088)U3(14,1,4)U(11,6,0)V(5,1120)
"add $-14336,%rdi\nadd $128,%rcx\nadd $8,%r8\nadd $256,%rdx\n""add $256,%r10\nadd $2048,%r11\ndecl %r9d\njne 1b\npop %rbp\npop %rbx\nret\n"
);
#undef MV
#define MV "vmovups"
__asm__(".p2align 7\n" "p128_add_u" ":\nmov 8(%rsp),%r10\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"jmp 1f\n.p2align 7\n.fill 58,1,0xcc\n"
"1:\nmovl $8,%eax\n"K(0,96)K(1,68)K(2,100)K(3,64)"2:\n"Ga(0,0,8)Gan(512,8,16)Ga(1024,16,24)"decl %eax\nje 3f\n"Gan(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n"
"jmp 2b\n.fill 7,1,0x90\n3:\n"L3(4,1344)L3(5,1376)U3(6,2,4)U3(7,3,5)U3(5,0,5)"prefetcht0 256(%rdx)\n"U3(4,1,4)Fn(8,4,7)L(4,1408)L3(7,1440)"prefetcht0 384(%rdx)\n"Fn(12,6,5)
U(5,2,4)U3(6,0,7)U(7,3,7)U(4,1,4)Fn(13,5,6)L(5,1312)Fn(9,4,7)Pb(8,0)K(6,24)L(4,1280)F(11,6,5)Kd(7,56)F(10,6,4)F(15,7,5)L3(5,1248)F(14,7,4)L(4,1216)F(12,7,4)F(8,6,4)
L(4,1632)F(9,6,5)U(6,3,4)F(13,7,5)L3(5,1600)"prefetcht0 448(%rdx)\n"U(7,1,5)Fn(10,7,6)L(6,1664)U(7,2,6)U(2,2,5)L(5,1696)U3(3,3,5)U3(1,1,6)U3(6,0,4)Fn(14,2,6)L(4,1472)
L(2,1504)P3(12,128)Kd(6,28)P(14,192)U(0,0,5)K(5,60)F(8,6,4)P(13,160)F(12,5,4)L3(4,1568)Fn(15,7,0)Pb(9,32)L(0,1536)F(11,6,4)Nb(7,32)P(10,64)W(8,0)W(12,1024)F(9,6,2)
F(13,5,2)Nd(2,64)F(10,6,0)W(9,32)N(6,0)Fn(11,1,3)F(14,5,0)Xd(1,8)W(10,64)"prefetcht0 320(%rdx)\n"X(3,12)U(9,7,1)U3(10,2,1)F(15,5,4)U(8,6,1)U(12,6,3)W(13,1056)W(14,1088)
P3(11,96)U(13,7,3)N(0,96)U3(14,2,3)P(15,224)W(11,96)W(15,1120)U(15,0,3)U(11,0,1)"add $-14336,%rdi\nadd $128,%rcx\nadd $8,%r8\nadd $256,%rdx\n"
"add $2048,%r10\ndecl %r9d\njne 1b\nret\n"
);
__asm__(".p2align 7\n" "p128_two_u" ":\npush %rbx\nmov 16(%rsp),%r11\nmov 24(%rsp),%rbx\nlea 68352(%rdx),%r10\n"
"add $320,%rdi\n"X(0,0)X(1,4)N(4,0)U(8,4,0)U(12,4,1)N(4,32)U(9,4,0)U(13,4,1)N(4,64)U(10,4,0)U(14,4,1)N(4,96)U(11,4,0)U(15,4,1)"jmp 1f\n.p2align 7\n.fill 94,1,0xcc\n"
"1:\nmovl $8,%eax\n"K(0,100)K(1,96)K(2,68)K(3,64)"2:\n"Gzn(0,0,8)Gz(512,8,16)Gzn(1024,16,24)"decl %eax\nje 3f\n"Gz(1536,24,128)"add $128,%rcx\n""add $2048,%rdi\n"
"jmp 2b\n.fill 4,1,0x90\n3:\n"L3(4,1344)A(5,0,4)L3(6,1376)A3(7,3,6)A(4,2,4)A3(6,1,6)F(8,4,7)F(12,5,6)L3(4,1440)L(7,1408)A(5,2,7)A(6,3,4)A(4,1,4)A(7,0,7)F(13,7,4)L(4,1216)
L3(7,1280)F(9,5,6)K(5,24)K(6,56)F(10,5,7)F(14,6,7)F(8,5,4)L(7,1312)F(12,6,4)"prefetcht0 68736(%r10)\n"F(15,6,7)L3(4,1248)F(9,5,4)F(13,6,4)L3(4,1632)L(6,1600)F(11,5,7)
A(5,1,4)A3(7,2,6)A3(4,3,4)F(10,7,4)K(4,28)A(7,0,6)L3(6,1696)A3(3,3,6)A(1,1,6)L(6,1472)F(14,7,5)L3(5,1664)A(7,2,5)F(8,4,6)"prefetcht0 68800(%r10)\n"K(2,60)F(11,7,3)
"prefetcht0 320(%rdx)\n"L(3,1536)A3(7,0,5)L3(0,1568)F(15,7,1)L3(5,1504)F(13,2,5)F(15,2,0)F(9,4,5)F(12,2,6)Pd(8,0)F(14,2,3)G(1,68352)G(7,68512)A(5,1,8)P(12,128)G(6,68480)
G(2,68384)"prefetcht0 68608(%r10)\n"Q(8,0)A(1,1,8)V(1,0)F(10,4,3)A(1,6,12)Td(8,0)Pb(9,32)A(3,2,9)Q(12,128)A(6,6,12)"prefetcht0 576(%r10)\n"Q(9,32)A(2,2,9)Td(9,32)
P(13,160)V(6,1024)F(11,4,0)A(6,7,13)"prefetcht0 448(%rdx)\n"P(10,64)T(12,128)T(5,68352)G(0,68416)T(1,68480)Q(13,160)P(11,96)A(4,7,13)A(5,0,10)V(2,32)T(5,68416)G(1,68448)
Q(10,64)G(7,68544)A(2,1,11)T(2,68448)T(6,68512)"prefetcht0 68672(%r10)\n"Nb(5,32)A(2,0,10)Q(11,96)A(6,1,11)T(13,160)P(15,224)V(2,64)V(6,96)P3(14,192)X(0,8)A(1,7,14)
G(2,68576)A(6,2,15)V(4,1056)Q(15,224)T(15,224)"prefetcht0 320(%r10)\n"Xd(4,12)T(3,68384)Nb(3,0)Q(14,192)T(14,192)A(7,7,14)T(6,68576)U(9,5,0)U(12,3,4)U(13,5,4)Nd(6,96)
T(1,68544)U(8,3,0)T(11,96)T(10,64)A(5,2,15)Nd(1,64)U3(10,1,0)U3(15,6,4)V(7,1088)U3(14,1,4)U(11,6,0)V(5,1120)"add $-14336,%rdi\nadd $128,%rcx\nadd $8,%r8\nadd $256,%rdx\n"
"add $256,%r10\nadd $2048,%r11\ndecl %r9d\njne 1b\npop %rbx\nret\n"
);
#undef MV
#undef L
#undef N
#undef G
#undef K
#undef X
#undef A
#undef U
#undef F
#undef P
#undef Q
#undef S
#undef T
#undef R
#undef A3
#undef Kd
#undef L3
#undef Lb
#undef Ld
#undef N3
#undef Nb
#undef Nd
#undef P3
#undef Pb
#undef Pd
#undef S3
#undef Sb
#undef Sd
#undef Td
#undef U3
#undef Xd
#undef W
#undef V
#undef Qd
#undef Gs
#undef Ga
#undef Gz
#undef Gm
#undef M
#undef O
#undef Gr
#undef Grn
#undef Gmn
#undef Gan
#undef Gzn
#undef Gsn
#undef Fn
void p128_store(const float *B,const float *ne,float *t,const float *a,const float *x,unsigned long rows) __asm__("p128_store");
void p128_raw(const float *B,const float *ne,float *t,const float *a,const float *x,unsigned long rows,const float *next,ptrdiff_t step) __asm__("p128_raw");
void p128_add_nt(const float *B,const float *ne,float *t,const float *a,const float *x,unsigned long rows,float *c,ptrdiff_t next) __asm__("p128_add_nt");
void p128_last_nt(const float *B,const float *ne,float *t,const float *a,const float *x,unsigned long rows,float *c,ptrdiff_t next) __asm__("p128_last_nt");
void p128_two_nt(const float *B,const float *ne,float *t,const float *a,const float *x,unsigned long rows,float *c,const float *next,ptrdiff_t step) __asm__("p128_two_nt");
void p128_add_u(const float *B,const float *ne,float *t,const float *a,const float *x,unsigned long rows,float *c,ptrdiff_t next) __asm__("p128_add_u");
void p128_two_u(const float *B,const float *ne,float *t,const float *a,const float *x,unsigned long rows,float *c,const float *next,ptrdiff_t step) __asm__("p128_two_u");

#define SQ3(X,Y3,Z) ((void)0)
#define KEEP_SUM ((void)0)
#define T31_ROW(I,OFF) do { \
    const float *src = x + (I) * s + j; \
    V v = _mm256_loadu_ps(src); \
    __asm__("" : "+x"(v)); \
    V u = _mm256_sub_ps(_mm256_loadu_ps(src + H * s), v); \
    V t = _mm256_sub_ps(v, _mm256_load_ps(y + (OFF))); \
    _mm256_store_ps(d + (OFF), u); \
    _mm256_store_ps(y + (OFF), t); \
    SQ3(v,u,t); \
} while (0)
#define T31_COL(J,P,E,F) do { \
    const int j = (J); \
    V x0 = _mm256_loadu_ps(x + j), x1 = _mm256_loadu_ps(x + s + j); \
    __asm__("" : "+x"(x0), "+x"(x1)); \
    V u0 = _mm256_sub_ps(_mm256_loadu_ps(x + H*s + j), x0); \
    V u1 = _mm256_sub_ps(_mm256_loadu_ps(x + (H+1)*s + j), x1); \
    V t0 = _mm256_sub_ps(x0, _mm256_load_ps(y + P)); \
    V t1 = _mm256_sub_ps(x1, _mm256_load_ps(y + P + 8)); \
    _mm256_store_ps(d + P, u0); _mm256_store_ps(d + P + 8, u1); \
    _mm256_store_ps(y + P, t0); _mm256_store_ps(y + P + 8, t1); \
    E = _mm256_fmsub_ps(u0, u1, E); \
    F = _mm256_fmsub_ps(t0, t1, F); \
    SQ3(x0,u0,t0); SQ3(x1,u1,t1); KEEP_SUM; \
    T31_ROW(64,j); T31_ROW(65,j+64); KEEP_SUM; \
} while (0)
static __attribute__((noinline, hot, aligned(32))) void prep_b_t31(
    const float *restrict x, int ld, float *restrict y, float *restrict bias, float *restrict ne) {
    const ptrdiff_t s = ld;
    float *d = Bp;
    V e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
    V f0 = e0, f1 = e0, f2 = e0, f3 = e0;
    for (int g = 0; g < H/4; ++g) {
        T31_COL(0,32,e0,f0); T31_COL(8,48,e1,f1);
        T31_COL(16,96,e2,f2); T31_COL(24,112,e3,f3);
        d += 128; y += 128; x += 2*s;
    }
    _mm256_store_ps(ne,e0); _mm256_store_ps(ne+8,e1);
    _mm256_store_ps(ne+16,e2); _mm256_store_ps(ne+24,e3);
    _mm256_store_ps(bias,f0); _mm256_store_ps(bias+8,f1);
    _mm256_store_ps(bias+16,f2); _mm256_store_ps(bias+24,f3);
}
#undef T31_COL
#undef SQ3
#undef KEEP_SUM
#undef T31_ROW

static inline __attribute__((always_inline)) uint32_t top_lane(__m256i m) {
    __m128i h=_mm_max_epu32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));
    h=_mm_max_epu32(h,_mm_shuffle_epi32(h,0x4e)); h=_mm_max_epu32(h,_mm_shuffle_epi32(h,0xb1));
    return (uint32_t)_mm_cvtsi128_si32(h);
}
static __attribute__((noinline)) int too_far_apart(void) {
    const uint32_t a=top_lane(SCR256.s.top_a), b=top_lane(SCR256.s.top_b), low=27u<<23, high=227u<<23;
    return a-low>high-low || b-low>high-low || a-b+(5u<<23)>(10u<<23);
}

#define EACH(n) for (int i=0; i<(n); i+=8)
#define AT(p) _mm256_load_ps((p)+i)
static inline __attribute__((always_inline)) void plus(float *d, const float *a, int n) { EACH(n) _mm256_store_ps(d+i,AT(d)+AT(a)); }
static inline __attribute__((always_inline)) void minus(float *d, const float *a, int n) { EACH(n) _mm256_store_ps(d+i,AT(d)-AT(a)); }
static inline __attribute__((always_inline)) void both_minus(float *d, const float *a, const float *c, int n) { EACH(n) _mm256_store_ps(d+i,AT(a)+(AT(c)-AT(d))); }
static inline __attribute__((always_inline)) void two_rows(float *t, const float *ne, const float *x) {
    for (int r=0; r<2; r++) { const V v=_mm256_broadcast_ss(x+r); EACH(32) _mm256_store_ps(t+32*r+i,AT(t+32*r)+(AT(ne)-v)); }
}
#define NEXT(P,Q) ((const char *)(P)-(const char *)(Q))
#define T1(k) (SCR256.s.tmp+(k)*4272)
#define T2(k) (T1(k)+17088)
#define T3(k) (T1(k)+34176)
static int halves_alike(const float *b);
static __attribute__((noinline,noclone,aligned(64))) int wino256(
        const float * restrict A, const float * restrict B, float * restrict C, int check) {
    const int h=H*256;
    const int nt=((uintptr_t)C&31)==0;
    int bad=0;
    pack_a11_s3(A);
    for(int j=0;j<H;j+=32) {
        int k=j/32;
        first_copy_store(B+j,Y[k],SCR256.s.ne1[k],T1(k),NULL,SCR256.s.a12pack);
        bad|=halves_alike(B+j);
        p128_raw(Y[k],0,T1(k)+64,SCR256.s.a12pack+256,0,63,B+H+j,1024);
        prep_b_t31(B+H+j,256,Y[k],SCR256.s.ne5[k],SCR256.s.ne7[k]);
        bad|=halves_alike(B+H+j);
        p128_raw(Bp,0,T2(k),A_str2,0,64,j<96?B+j+32:A+h+H,1024);
    }
    if(__builtin_expect(bad,0)) return 1;
    pack_s1_s2(A+h+H); both_minus(xi,SCR256.s.x1,SCR256.s.x7,H);
    for(int j=96;j>=0;j-=32) {
        int k=j/32; float *c=C+h+H+j;
        p128_store(Y[k],SCR256.s.ne5[k],T3(k),SCR256.s.a12pack,SCR256.s.x5,64);
        two_rows(T2(k),SCR256.s.ne7[k],SCR256.s.x7);
        (nt?first_xmo_p6_nt:first_xmo_p6)(B+h+H+j,Y[k],ny[k],T1(k),c,A_str2);
        both_minus(ny[k],SCR256.s.ne1[k],SCR256.s.ne7[k],32);
        (nt?p128_two_nt:p128_two_u)(Y[k],ny[k],T1(k)+64,A_str2+256,xi+2,63,c+512,j?Y[k-1]:A+H,j?128:1024);
    }
    pack_s4_a12(A+H); plus(SCR256.s.x12,SCR256.s.x1,H); minus(xi,SCR256.s.x7,H);
    for(int j=0;j<H;j+=32) {
        int k=j/32; float *c=C+H+j;
        (nt?first_copy_acc_nt:first_copy_acc)(B+h+H+j,Bp,ne_buf,T3(k),c,A_str2);
        minus(ne_buf,SCR256.s.ne7[k],32);
        (nt?p128_add_nt:p128_add_u)(Bp,ne_buf,T3(k)+64,A_str2+256,xi+2,63,c+512,NEXT(j<96?B+h+H+j+32:B+h+96,c+512));
    }
    prep_a_copy(A+h+H,256);
    for(int j=96;j>=0;j-=32) {
        int k=j/32; float *c=C+j;
        (nt?first_copy_acc_nt:first_copy_acc)(B+h+j,Bp,ne_buf,T1(k),c,SCR256.s.a12pack);
        plus(ne_buf,SCR256.s.ne1[k],32);
        (nt?p128_last_nt:p128_add_u)(Bp,ne_buf,T1(k)+64,SCR256.s.a12pack+256,SCR256.s.x12+2,63,c+512,0);
        prep_t4(Bp,Y[k],ny[k]);
        c=C+h+j;
        if(j) (nt?p128_add_nt:p128_add_u)(Y[k],ny[k],T2(k),A_str2,xi,64,c,NEXT(B+h+j-32,c));
        else (nt?p128_last_nt:p128_add_u)(Y[k],ny[k],T2(k),A_str2,xi,64,c,0);
    }
    return 0;
}

/* Terry-Ding: columns of B whose lower half nearly repeats or negates the upper half cancel in the shared sums. 32 sampled row pairs:
 * x*x + y*y - 2.085|x||y| summed below 0 means nearly proportional,. */
static inline __attribute__((always_inline)) V near_copy(const float *v, V t) {
    const V m=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)), x=_mm256_loadu_ps(v), y=_mm256_loadu_ps(v+32768);
    return _mm256_add_ps(t,_mm256_fnmadd_ps(_mm256_mul_ps(_mm256_and_ps(x,m),_mm256_set1_ps(2.085f)),_mm256_and_ps(y,m),_mm256_fmadd_ps(x,x,_mm256_mul_ps(y,y))));
}
static __attribute__((noinline,cold)) int halves_alike_all(const float *b) {
    V s[4]={0};
    for(int h=0;h<32;h++) for(int j=0;j<4;j++) s[j]=near_copy(b+(h*4+h%4)*256+8*j,s[j]);
    return _mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(s[0],s[1]),_mm256_or_ps(s[2],s[3])));
}
/* 32 columns while the panel is cached: 8 rows first, all 32 only if those look alike */
static __attribute__((noinline)) int halves_alike(const float *b) {
    V p=_mm256_setzero_ps(), q=p, r=p, t=p;
    for(int h=0;h<8;h++) { const float *v=b+(40+h%4+(h>>2)*44)*256; p=near_copy(v,p); q=near_copy(v+8,q); r=near_copy(v+16,r); t=near_copy(v+24,t); }
    return __builtin_expect(_mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(p,q),_mm256_or_ps(r,t))),0) && halves_alike_all(b);
}
/* Terry-Ding: the largest stored row sum against the largest stored column sum. */
static __attribute__((noinline)) int sums_apart(void) {
    const __m256i no_sign=_mm256_set1_epi32(0x7fffffff);
    const float *r[4]={SCR256.s.x1,SCR256.s.x5,SCR256.s.x7,SCR256.s.x12}, *c[4]={SCR256.s.ne1[0],SCR256.s.ne5[0],SCR256.s.ne7[0],ny[0]};
    __m256i a=_mm256_setzero_si256(), b=a;
    for(int t=0;t<4;t++) for(int i=0;i<H;i+=8) {
        a=_mm256_max_epu32(a,_mm256_and_si256(no_sign,_mm256_load_si256((const __m256i *)(r[t]+i))));
        b=_mm256_max_epu32(b,_mm256_and_si256(no_sign,_mm256_load_si256((const __m256i *)(c[t]+i))));
    }
    const uint32_t x=top_lane(a), y=top_lane(b), low=27u<<23, high=227u<<23;
    return x-low>high-low || y-low>high-low || x-y+(6u<<23)>(12u<<23);
}
static __attribute__((noinline, cold)) uint32_t largest(const float *x) {
    const __m256i no_sign=_mm256_set1_epi32(0x7fffffff);
    __m256i m=_mm256_setzero_si256();
    for(size_t i=0;i<(size_t)256*256;i+=8) m=_mm256_max_epu32(m,_mm256_and_si256(no_sign,_mm256_loadu_si256((const __m256i *)(x+i))));
    return top_lane(m);
}
static __attribute__((noinline, cold)) void times_power(float *restrict d, const float *restrict x, int k) {
    const __m256 f=_mm256_castsi256_ps(_mm256_set1_epi32((127+k)<<23));
    for(size_t i=0;i<(size_t)256*256;i+=8) _mm256_store_ps(d+i,_mm256_mul_ps(f,_mm256_loadu_ps(x+i)));
}
static float even_a[256*256] BUF, even_b[256*256] BUF;
static inline __attribute__((always_inline)) int plain_only(uint32_t a, uint32_t b) {
    return a-(1u<<23)>=0x7f000000u || b-(1u<<23)>=0x7f000000u || (a>>23)+(b>>23)-164u>180u;
}
static __attribute__((noinline, cold)) int product_of_scaled(const float *A, const float *B, float *C) {
    _mm_sfence();
    const uint32_t a=largest(A), b=largest(B);
    if(plain_only(a,b)) return 1;
    int m=((int)(a-b)+(1<<22))>>23; m=m>252?252:m<-252?-252:m;
    const int p=(m+1)>>1, q=m-p;
    times_power(even_a,A,-p); times_power(even_b,B,q);
    if(wino256(even_a,even_b,C,0)) return 1;
    if(p!=q) {
        _mm_sfence();
        for(size_t i=0;i<(size_t)256*256;i+=8) { V x=_mm256_loadu_ps(C+i); _mm256_storeu_ps(C+i,x+x); }
    }
    return 0;
}
#endif

__attribute__((aligned(16)))
void challenge_gemm(const float * restrict A, const float * restrict B, float * restrict C,
                    int M, int N, int K) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    if (__builtin_expect(((M ^ 256) | (N ^ 256) | (K ^ 256)) == 0, 1)) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        static int asked;
        if (__builtin_expect(!asked, 0)) { asked = 1; madvise(&SCR256, sizeof(SCR256), MADV_HUGEPAGE); madvise(&SCR256, sizeof(SCR256), 23); madvise(&SCR256, sizeof(SCR256), 25); }
#endif
        if (__builtin_expect(wino256(A, B, C, 0), 0)) { gemm_fallback(A, B, C, M, N, K); return; }
        if (__builtin_expect(sums_apart(), 0) && product_of_scaled(A, B, C)) { gemm_fallback(A, B, C, M, N, K); return; }
        _mm_sfence();
        return;
    }
#endif
    gemm_fallback(A, B, C, M, N, K);
}

