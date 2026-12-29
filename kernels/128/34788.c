/* Terry-Ding, MIT. Derived from AutoPrize #33927, AVX2/FMA path.
 * Four balanced 32-K partials. Split the column projection into four
 * separate sums, and apply both packing corrections after reduction.
 * Eight 16-K packing partials, B corrections per 32-K main group, paired A energy.
 * Check full output, signed projections and positive norms. Balanced direct repair.
 */
/* MIT. @Terry-Ding. Adapted panel functions from Lexovian #29562.
 * Bounded cache forecasts, adapted #29915 with an all-output peak guard, new projections and scratch placement.
 * Original notices follow. */
/* WERR Zen 3 Milan N=128 v16 (4-instr 1-cycle Higham guard + xi-WAW break on #29495 kamenlevi / #26741 tcb_dna / #16887 Lexovian, MIT) by Lexovian. */
/* Changes by kamenlevi, December 2026: instruction order and registers from a timing search on Zen 3, same arithmetic. Direct source: autoprize #26741 by tcb_dna, MIT. */
/* MIT License

Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan)
Copyright (c) 2026 the authors of the upstream entries credited below (tugay, zmtrx, Lexovian, tcb_dna, saatvik-viniak,
apullin, CubeJerry, antoine-olivier) and SohaibAli9

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
/* Derived from autoprize entry #13816 by apullin (apullin-n128-c6a-s4-6882), the n=128 #2 on 2026-12-15,
 * MIT-licensed public entry. Kernels derived from it must keep
 * a header naming entry #13816 by apullin. */
/* tcb_dna: changed from the entry above: instruction order of the main tile,
 * place of each vector in the packed B,
 * the start of the next tile mixed into the last group, one load for both row sums. Found by a timing search on Zen 3, arithmetic unchanged.
 * B is now packed by two passes of four rows by 16 columns each, instead of one pass of two rows by 32,
 * and the packed panel starts at a fixed distance from the B columns of its panel (tcb_dna).
 * This version: new instruction order, searched by timing whole calls; the scratch block is chosen from the addresses of A, B and C, no clock and no state between calls; fixed registers for the pointers (tcb_dna).
 * Register reuse in this tile was also studied in entry #16887 by Lexovian.
 * The tile change started from the leaf of entry #24930 by SohaibAli9. */
/* SPDX-License-Identifier: MIT
 * Adapt the early B loads of champ_n32_v7 to packed Winograd sums.
 * After the top FMA for columns 16..23, load both vectors for
 * columns 24..31 into ymm0/1. Finish the bottom row in ymm4/5,
 * then reuse those registers for the last vector's top row.
 * Keep the eight accumulators in ymm8..15 for shorter VEX encodings
 * on the additions that form the two factors.
 * Copyright (c) 2026 AutoPrize contributors
 * Adapted from apullin champ_n128_v5. Prefetch the two outside lines
 * of each row of the reduction slice, eight rows ahead. Its 12 scratch
 * windows are gone here. The B panel starts at float 1952.
 * Based on tcb_dna #12463, tugay #12348 and apullin champ_n128_v4
 * and #10268. Pack four eta vectors while computing the first tile.
 * Keep the two high-half loads ahead of the low-half streaming stores.
 *
 * Zen 3 SGEMM for 128 x 128, derived from MIT-licensed AutoPrize work by
 * CubeJerry (#2176), tcb_dna (#2278, #2743, #2917, #4091, #4599),
 * saatvik-viniak (#2328, #2835, #2944, #4671) and tugay (#4561).
 * The packed loop follows the paired stores and the vector load order
 * developed with Lexovian (#7768). The packed loop alignment and the
 * offset of the B panel are tuned together. Workspace selection uses
 * the input addresses to stagger the scratch and matrix streams.
 *
 * Four 32-column panels share a row correction pass. In each panel the
 * first four rows pack B while accumulating their results. The remaining
 * tiles reuse that 16 KiB copy. Each group combines two direct products
 * and a Winograd pair with k indices eight apart. The corrections remove
 * the extra row and column products introduced by the pair.
 */
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif

static __attribute__((noinline, section(".text.unlikely"))) void gemm_fallback(
    const float * restrict A, const float * restrict B, float * restrict C,
    int M, int N, int K) {
    if (M <= 0 || N <= 0) return;
    for (size_t i = 0; i < (size_t)M * (size_t)N; ++i) C[i] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 64)
        for (int i = 0; i < M; ++i) {
            float *c = C + (size_t)i * (size_t)N;
            for (int k = k0; k < K && k < k0 + 64; ++k) {
                float a = A[(size_t)i * (size_t)K + (size_t)k];
                const float *b = B + (size_t)k * (size_t)N;
                for (int j = 0; j < N; ++j) c[j] += a * b[j];
            }
        }
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__ELF__)

#define H 128
typedef __m256 V;
__asm__(
".text\n"
".macro Top8;vpslld $1,%ymm8,%ymm8;vpslld $1,%ymm9,%ymm9;vpslld $1,%ymm10,%ymm10;vpslld $1,%ymm11,%ymm11;vpslld $1,%ymm12,%ymm12;vpslld $1,%ymm13,%ymm13;vpslld $1,%ymm14,%ymm14;vpslld $1,%ymm15,%ymm15;vpmaxud %ymm12,%ymm8,%ymm8;vpmaxud %ymm13,%ymm9,%ymm9;vpmaxud %ymm14,%ymm10,%ymm10;vpmaxud %ymm15,%ymm11,%ymm11;vpmaxud %ymm10,%ymm8,%ymm8;vpmaxud %ymm11,%ymm9,%ymm9;vpmaxud %ymm9,%ymm8,%ymm8;vpmaxud 128(%rcx),%ymm8,%ymm8;vmovaps %ymm8,128(%rcx);.endm\n"
".macro Ayyy a,b,c\n"
"vaddps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n"
".macro Bdiy a,b\n"
"vbroadcastss \\a(%rdi),%ymm\\b\n"
".endm\n"
".macro Bdxy a,b\n"
"vbroadcastss \\a(%rdx),%ymm\\b\n"
".endm\n"
".macro Ediy a,b\n"
"vbroadcastsd \\a(%rdi),%ymm\\b\n"
".endm\n"
".macro Laxy a,b\n"
"vmovaps \\a(%rax),%ymm\\b\n"
".endm\n"
".macro Lcxy a,b\n"
"vmovaps \\a(%rcx),%ymm\\b\n"
".endm\n"
".macro Lyax a,b\n"
"vmovaps %ymm\\a,\\b(%rax)\n"
".endm\n"
".macro Lycx a,b\n"
"vmovaps %ymm\\a,\\b(%rcx)\n"
".endm\n"
".macro Lyy a,b\n"
"vmovaps %ymm\\a,%ymm\\b\n"
".endm\n"
".macro Myyy a,b,c\n"
"vfmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n"
".macro Nyyy a,b,c\n"
"vfnmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n"
".macro T8 a\n"
"prefetcht0 \\a(%r8)\n"
".endm\n"
".macro Tdx a\n"
"prefetcht0 \\a(%rdx)\n"
".endm\n"
".macro U8y a,b\n"
"vmovups \\a(%r8),%ymm\\b\n"
".endm\n"
".macro Uysi a,b\n"
"vmovups %ymm\\a,\\b(%rsi)\n"
".endm\n"
".macro dual pr,op\n"
".p2align 12\n"
".skip 512,0x90\n"
"\\pr\\()1280:\n"
"mov %rsi,%r8;lea 7936(%rcx),%rax;mov %rdx,%rsi;mov %rdi,%r9;lea 384(%r8),%rdx;lea 4032(%rcx),%rdi;\n"
"add $0xd80,%rcx;sub %rax,%rdx;and $0x1c0,%edx;add %rdx,%rax;mov %r9,%rdx;Tdx 1024;Tdx 1536;Tdx 2048;Tdx 2560;vxorps %xmm8,%xmm8,%xmm8;vxorps %xmm9,%xmm9,%xmm9;vxorps %xmm10,%xmm10,%xmm10;vxorps %xmm11,%xmm11,%xmm11;vxorps %xmm12,%xmm12,%xmm12;vxorps %xmm13,%xmm13,%xmm13;vxorps %xmm14,%xmm14,%xmm14;vxorps %xmm15,%xmm15,%xmm15;\n"
"vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;\\pr\\()1309:\n"
"mov $0x4,%r9d; .nops 11\n"
" .nops 6\n"
"\\pr\\()1320:\n"
"Bdxy 768,2;Bdxy 1792,3;U8y 32800,1;\n"
"U8y 32768,0;Myyy 0,3,14;Myyy 1,3,15;T8 512;Bdxy 1280,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-128;U8y 0,4;Myyy 1,2,9;Lyax 1,-96;Myyy 1,3,13;Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;Nyyy 4,1,6;\n"
"Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5120;Lyax 3,64;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;Ayyy 1,2,1;\n"
"Ayyy 4,0,4;Myyy 1,4,14;Ayyy 5,0,0;Ayyy 3,2,4;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33792;Myyy 2,1,11;U8y 4096,1;U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;Bdxy 1024,4;\n"
"Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;T8 37376;Bdxy 288,2;Myyy 1,2,9;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;Myyy 1,3,11;\n"
"Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Myyy 0,2,8;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0;Myyy 0,3,14;Myyy 1,3,15;T8 1024;Bdxy 1284,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;\n"
"Lyax 0,384;Myyy 1,2,9;Lyax 1,416;U8y 512,4;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4640,3;U8y 544,5;\n"
"T8 5632;Lyax 3,576;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;\n"
"Ayyy 3,4,2;Myyy 2,1,11;T8 34304;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1060,0;Bdxy 1028,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 37408,1;\n"
"U8y 37376,0;Lyax 0,704;T8 37376;Bdxy 292,2;Myyy 1,2,9;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,736;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;add $0x400,%r8;\n"
"add $0x400,%rax;add $0x8,%rdx;dec %r9d;jz 3f;cmp $2,%r9d;jne \\pr\\()1320;vmovaps %ymm8,-2048(%rdi);vmovaps %ymm9,-2016(%rdi);vmovaps %ymm10,-1984(%rdi);vmovaps %ymm11,-1952(%rdi);vmovaps %ymm12,-1920(%rdi);vmovaps %ymm13,-1888(%rdi);vmovaps %ymm14,-1856(%rdi);vmovaps %ymm15,-1824(%rdi);vxorps %xmm8,%xmm8,%xmm8;vxorps %xmm9,%xmm9,%xmm9;vxorps %xmm10,%xmm10,%xmm10;vxorps %xmm11,%xmm11,%xmm11;vxorps %xmm12,%xmm12,%xmm12;vxorps %xmm13,%xmm13,%xmm13;vxorps %xmm14,%xmm14,%xmm14;vxorps %xmm15,%xmm15,%xmm15;jmp \\pr\\()1320;3:;vaddps -2048(%rdi),%ymm8,%ymm8;vaddps -2016(%rdi),%ymm9,%ymm9;vaddps -1984(%rdi),%ymm10,%ymm10;vaddps -1952(%rdi),%ymm11,%ymm11;vaddps -1920(%rdi),%ymm12,%ymm12;vaddps -1888(%rdi),%ymm13,%ymm13;vaddps -1856(%rdi),%ymm14,%ymm14;vaddps -1824(%rdi),%ymm15,%ymm15;\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d;jz 1f;Lycx 6,-2048;Lycx 7,-2016;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;cmp $2,%r10d;jne 2f;vaddps 0(%rcx),%ymm8,%ymm8;vaddps 32(%rcx),%ymm9,%ymm9;vaddps 64(%rcx),%ymm10,%ymm10;vaddps 96(%rcx),%ymm11,%ymm11;vaddps 128(%rcx),%ymm12,%ymm12;vaddps 160(%rcx),%ymm13,%ymm13;vaddps 192(%rcx),%ymm14,%ymm14;vaddps 224(%rcx),%ymm15,%ymm15;2:;sub $256,%rcx;Lycx 8,0;Lycx 9,32;Lycx 10,64;Lycx 11,96;Lycx 12,128;Lycx 13,160;Lycx 14,192;Lycx 15,224;vxorps %xmm8,%xmm8,%xmm8;vxorps %xmm9,%xmm9,%xmm9;vxorps %xmm10,%xmm10,%xmm10;vxorps %xmm11,%xmm11,%xmm11;vxorps %xmm12,%xmm12,%xmm12;vxorps %xmm13,%xmm13,%xmm13;vxorps %xmm14,%xmm14,%xmm14;vxorps %xmm15,%xmm15,%xmm15;jmp \\pr\\()1309;1:;add $768,%rcx;vpcmpeqd %ymm5,%ymm5,%ymm5;vpsrld $1,%ymm5,%ymm5;Lycx 6,-2816;Lcxy -2048,0;Lcxy -2304,1;Lcxy -2560,2;Ayyy 0,1,3;Ayyy 2,6,4;vandps %ymm5,%ymm0,%ymm0;vandps %ymm5,%ymm1,%ymm1;vandps %ymm5,%ymm2,%ymm2;vandps %ymm5,%ymm6,%ymm6;Ayyy 0,1,0;Ayyy 2,6,2;Ayyy 0,2,0;vmaxps 160(%rcx),%ymm0,%ymm0;Lycx 0,160;Ayyy 3,4,6;Lycx 7,-2784;Lcxy -2016,0;Lcxy -2272,1;Lcxy -2528,2;Ayyy 0,1,3;Ayyy 2,7,4;vandps %ymm5,%ymm0,%ymm0;vandps %ymm5,%ymm1,%ymm1;vandps %ymm5,%ymm2,%ymm2;vandps %ymm5,%ymm7,%ymm7;Ayyy 0,1,0;Ayyy 2,7,2;Ayyy 0,2,0;vmaxps 160(%rcx),%ymm0,%ymm0;Lycx 0,160;Ayyy 3,4,7;Bdiy 0,0;Bdiy 4,1;Bdiy 8,2;Bdiy 12,3;\n"
"sub $0x4000,%rax;sub $0x8000,%r8;sub $0x100,%rdx;\n"
"Lycx 6,0;Lycx 7,32;vaddps -768(%rcx),%ymm8,%ymm8;vaddps -512(%rcx),%ymm8,%ymm8;Ayyy 0,6,4;Ayyy 4,8,8;\\op %ymm8,(%rsi);vaddps -736(%rcx),%ymm9,%ymm9;vaddps -480(%rcx),%ymm9,%ymm9;Ayyy 0,7,4;Ayyy 4,9,9;\\op %ymm9,32(%rsi);vaddps -704(%rcx),%ymm10,%ymm10;vaddps -448(%rcx),%ymm10,%ymm10;Ayyy 1,6,4;Ayyy 4,10,10;\\op %ymm10,512(%rsi);\n"
"vaddps -672(%rcx),%ymm11,%ymm11;vaddps -416(%rcx),%ymm11,%ymm11;Ayyy 1,7,4;Ayyy 4,11,11;\\op %ymm11,544(%rsi);vaddps -640(%rcx),%ymm12,%ymm12;vaddps -384(%rcx),%ymm12,%ymm12;Ayyy 2,6,4;Ayyy 4,12,12;\\op %ymm12,1024(%rsi);vaddps -608(%rcx),%ymm13,%ymm13;vaddps -352(%rcx),%ymm13,%ymm13;Ayyy 2,7,4;Ayyy 4,13,13;\\op %ymm13,1056(%rsi);vaddps -576(%rcx),%ymm14,%ymm14;vaddps -320(%rcx),%ymm14,%ymm14;Ayyy 3,6,4;Ayyy 4,14,14;\\op %ymm14,1536(%rsi);vaddps -544(%rcx),%ymm15,%ymm15;vaddps -288(%rcx),%ymm15,%ymm15;Ayyy 3,7,4;Ayyy 4,15,15;\\op %ymm15,1568(%rsi);Top8;vxorps %xmm8,%xmm8,%xmm8;vxorps %xmm9,%xmm9,%xmm9;vxorps %xmm10,%xmm10,%xmm10;vxorps %xmm11,%xmm11,%xmm11;vxorps %xmm12,%xmm12,%xmm12;vxorps %xmm13,%xmm13,%xmm13;vxorps %xmm14,%xmm14,%xmm14;vxorps %xmm15,%xmm15,%xmm15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;\\pr\\()17ea:\n"
"mov $0x4,%r9d; .nops 11\n"
" .nops 5\n"
".p2align 6\n"
"\\pr\\()1800:\n"
"Bdxy 768,2;Bdxy 1280,3;\n"
"U8y 32864,1;U8y 32832,0;Myyy 0,3,12;Myyy 1,3,13;T8 576;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-64;Myyy 1,2,9;U8y 64,4;Lyax 1,-32;Myyy 1,3,15;Myyy 0,2,8;U8y 4160,1;Lyax 4,256;Lyax 1,288;\n"
"Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192,3;U8y 96,5;T8 5184;Lyax 5,320;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1056,0;Lyax 3,352;Bdxy 1024,2;\n"
"Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33856;Myyy 2,1,11;U8y 64,1;U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;\n"
"Bdxy 1536,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960,1;U8y 36928,0;Lyax 0,128;T8 37440;Bdxy 288,2;Myyy 1,2,9;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 800,3;\n"
"Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,160;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 772,2;Bdxy 1284,3;U8y 33376,1;U8y 33344,0;Myyy 0,3,12;Myyy 1,3,13;T8 1088;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11;\n"
"Bdxy 260,2;Lyax 0,448;Myyy 1,2,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,2,8;U8y 4672,1;Lyax 4,768;Lyax 1,800;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704,3;\n"
"U8y 608,5;T8 5696;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1060,0;Lyax 3,864;Bdxy 1028,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4;Bdxy 548,0;\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 34368;Myyy 2,1,11;U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1572,0;Bdxy 1540,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;\n"
"U8y 37472,1;U8y 37440,0;Lyax 0,640;T8 37440;Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,672;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;\n"
"add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;jz 3f;cmp $2,%r9d;jne \\pr\\()1800;vmovaps %ymm8,-2048(%rdi);vmovaps %ymm9,-2016(%rdi);vmovaps %ymm10,-1984(%rdi);vmovaps %ymm11,-1952(%rdi);vmovaps %ymm12,-1920(%rdi);vmovaps %ymm13,-1888(%rdi);vmovaps %ymm14,-1856(%rdi);vmovaps %ymm15,-1824(%rdi);vxorps %xmm8,%xmm8,%xmm8;vxorps %xmm9,%xmm9,%xmm9;vxorps %xmm10,%xmm10,%xmm10;vxorps %xmm11,%xmm11,%xmm11;vxorps %xmm12,%xmm12,%xmm12;vxorps %xmm13,%xmm13,%xmm13;vxorps %xmm14,%xmm14,%xmm14;vxorps %xmm15,%xmm15,%xmm15;jmp \\pr\\()1800;3:;vaddps -2048(%rdi),%ymm8,%ymm8;vaddps -2016(%rdi),%ymm9,%ymm9;vaddps -1984(%rdi),%ymm10,%ymm10;vaddps -1952(%rdi),%ymm11,%ymm11;vaddps -1920(%rdi),%ymm12,%ymm12;vaddps -1888(%rdi),%ymm13,%ymm13;vaddps -1856(%rdi),%ymm14,%ymm14;vaddps -1824(%rdi),%ymm15,%ymm15;\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d;jz 1f;Lycx 6,-1984;Lycx 7,-1952;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;cmp $2,%r10d;jne 2f;vaddps 0(%rcx),%ymm8,%ymm8;vaddps 32(%rcx),%ymm9,%ymm9;vaddps 64(%rcx),%ymm10,%ymm10;vaddps 96(%rcx),%ymm11,%ymm11;vaddps 128(%rcx),%ymm12,%ymm12;vaddps 160(%rcx),%ymm13,%ymm13;vaddps 192(%rcx),%ymm14,%ymm14;vaddps 224(%rcx),%ymm15,%ymm15;2:;sub $256,%rcx;Lycx 8,0;Lycx 9,32;Lycx 10,64;Lycx 11,96;Lycx 12,128;Lycx 13,160;Lycx 14,192;Lycx 15,224;vxorps %xmm8,%xmm8,%xmm8;vxorps %xmm9,%xmm9,%xmm9;vxorps %xmm10,%xmm10,%xmm10;vxorps %xmm11,%xmm11,%xmm11;vxorps %xmm12,%xmm12,%xmm12;vxorps %xmm13,%xmm13,%xmm13;vxorps %xmm14,%xmm14,%xmm14;vxorps %xmm15,%xmm15,%xmm15;jmp \\pr\\()17ea;1:;add $768,%rcx;vpcmpeqd %ymm5,%ymm5,%ymm5;vpsrld $1,%ymm5,%ymm5;Lycx 6,-2752;Lcxy -1984,0;Lcxy -2240,1;Lcxy -2496,2;Ayyy 0,1,3;Ayyy 2,6,4;vandps %ymm5,%ymm0,%ymm0;vandps %ymm5,%ymm1,%ymm1;vandps %ymm5,%ymm2,%ymm2;vandps %ymm5,%ymm6,%ymm6;Ayyy 0,1,0;Ayyy 2,6,2;Ayyy 0,2,0;vmaxps 160(%rcx),%ymm0,%ymm0;Lycx 0,160;Ayyy 3,4,6;Lycx 7,-2720;Lcxy -1952,0;Lcxy -2208,1;Lcxy -2464,2;Ayyy 0,1,3;Ayyy 2,7,4;vandps %ymm5,%ymm0,%ymm0;vandps %ymm5,%ymm1,%ymm1;vandps %ymm5,%ymm2,%ymm2;vandps %ymm5,%ymm7,%ymm7;Ayyy 0,1,0;Ayyy 2,7,2;Ayyy 0,2,0;vmaxps 160(%rcx),%ymm0,%ymm0;Lycx 0,160;Ayyy 3,4,7;Bdiy 0,0;Bdiy 4,1;Bdiy 8,2;Bdiy 12,3;\n"
"sub $0x4000,%rax;add $0x700,%rdx;\n"
"Lycx 6,64;Lycx 7,96;vaddps -768(%rcx),%ymm8,%ymm8;vaddps -512(%rcx),%ymm8,%ymm8;Ayyy 0,6,4;Ayyy 4,8,8;\\op %ymm8,64(%rsi);vaddps -736(%rcx),%ymm9,%ymm9;vaddps -480(%rcx),%ymm9,%ymm9;Ayyy 0,7,4;Ayyy 4,9,9;\\op %ymm9,96(%rsi);vaddps -704(%rcx),%ymm10,%ymm10;vaddps -448(%rcx),%ymm10,%ymm10;Ayyy 1,6,4;Ayyy 4,10,10;\\op %ymm10,576(%rsi);\n"
"vaddps -672(%rcx),%ymm11,%ymm11;vaddps -416(%rcx),%ymm11,%ymm11;Ayyy 1,7,4;Ayyy 4,11,11;\\op %ymm11,608(%rsi);vaddps -640(%rcx),%ymm12,%ymm12;vaddps -384(%rcx),%ymm12,%ymm12;Ayyy 2,6,4;Ayyy 4,12,12;\\op %ymm12,1088(%rsi);vaddps -576(%rcx),%ymm14,%ymm14;vaddps -320(%rcx),%ymm14,%ymm14;Ayyy 3,6,4;Ayyy 4,14,14;\\op %ymm14,1600(%rsi);vaddps -608(%rcx),%ymm13,%ymm13;vaddps -352(%rcx),%ymm13,%ymm13;Ayyy 2,7,4;Ayyy 4,13,13;\\op %ymm13,1120(%rsi);vaddps -544(%rcx),%ymm15,%ymm15;vaddps -288(%rcx),%ymm15,%ymm15;Ayyy 3,7,4;Ayyy 4,15,15;\\op %ymm15,1632(%rsi);Top8;Bdiy 16,7;Bdiy 20,3;add $0x10,%rdi;add $0x800,%rsi;\n"
"mov $0x4,%r10d;mov $0x3e,%r9d;Lcxy -2048,0;Lcxy -2016,1;Ayyy 0,3,12;Ayyy 1,7,9;Ayyy 1,3,13;Tdx 1024;Tdx 1536;Lcxy -1984,1;Ayyy 1,7,10;Lcxy -1952,2;Ayyy 2,3,15;Ayyy 2,7,11;Ayyy 1,3,14;Ayyy 0,7,8;\n"
"mov $1024,%r8d;xor %r11d,%r11d;jmp \\pr\\()1d90\n"
".p2align 7;.nops 16\n"
"\\pr\\()1d90:\n"
"Bdxy 256,0;Bdxy 768,1;\\pr\\()1da2:\n"
"Bdxy 32,2;Bdxy 0,3;Laxy -32,5;Laxy -128,6;Bdxy 544,4;Laxy -96,7;Myyy 6,0,8;\n"
"Myyy 6,1,12;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 32,6;Laxy -64,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 0,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 512,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 64,0;\n"
"Ayyy 0,3,1;Laxy 96,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 288,1;Myyy 0,6,13;Laxy 160,6;Bdxy 800,0;Laxy 128,5;Myyy 5,0,14;Myyy 5,1,10;Laxy 192,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 224,6;\n"
"Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 256,0;Laxy 288,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 320,6;Laxy 352,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 260,0;\n"
"Myyy 1,5,14;Ayyy 6,4,4;Bdxy 772,1;Myyy 3,2,11;Myyy 7,4,15;Bdxy 36,2;Bdxy 4,3;Bdxy 548,4;Laxy 480,5;Laxy 384,6;Myyy 6,1,12;Myyy 5,1,15;Laxy 416,7;Myyy 7,1,13;Myyy 7,0,9;Myyy 6,0,8;Laxy 544,6;Laxy 448,7;\n"
"Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 512,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 516,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 576,0;Ayyy 0,3,1;Laxy 608,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;\n"
"Ayyy 0,7,0;Bdxy 292,1;Myyy 0,6,13;Laxy 640,5;Bdxy 804,0;Myyy 5,1,10;Myyy 5,0,14;Laxy 672,6;Laxy 704,5;Myyy 6,1,11;Myyy 6,0,15;Laxy 736,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 768,0;\n"
"Laxy 800,1;Ayyy 1,3,6;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,7,1;Myyy 6,0,10;Laxy 832,6;Laxy 864,0;Ayyy 0,3,3;Ayyy 0,7,7;Myyy 1,5,14;Ayyy 6,2,2;Bdxy 264,0;Bdxy 776,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 40,2;\n"
"Bdxy 8,3;Bdxy 552,4;Laxy 992,5;Laxy 896,6;Laxy 928,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1056,6;Laxy 960,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1024,1;\n"
"Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 520,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1088,0;Ayyy 0,3,1;Laxy 1120,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,5;Bdxy 296,1;Myyy 5,6,13;Laxy 1152,5;Bdxy 808,0;\n"
"Myyy 5,1,10;Myyy 5,0,14;Laxy 1216,5;Laxy 1184,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1248,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1280,0;Laxy 1312,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;\n"
"Myyy 6,0,10;Laxy 1344,6;Ayyy 6,2,2;Laxy 1376,0;Ayyy 0,3,3;Ayyy 0,7,7;Bdxy 268,0;Myyy 1,5,14;Bdxy 780,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 44,2;Bdxy 12,3;Bdxy 556,4;Laxy 1504,5;Laxy 1408,6;\n"
"Laxy 1440,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1568,6;Laxy 1472,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1536,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 524,7;Ayyy 6,7,6;\n"
"Myyy 6,1,12;Myyy 0,5,8;Laxy 1600,0;Ayyy 0,3,1;Laxy 1632,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 300,1;Myyy 0,6,13;Bdxy 812,0;Laxy 1664,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 1728,5;Laxy 1696,6;\n"
"Myyy 6,1,11;Myyy 6,0,15;Laxy 1760,6;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Myyy 5,0,12;Laxy 1792,0;Laxy 1824,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 1856,6;Laxy 1888,0;Ayyy 0,3,3;\n"
"Ayyy 0,7,7;Ayyy 6,2,2;Bdxy 272,0;Myyy 1,5,14;Bdxy 784,1;Ayyy 6,4,4;Myyy 3,2,11;Bdxy 48,2;Bdxy 16,3;Myyy 7,4,15;Bdxy 560,4;Laxy 2016,5;Laxy 1920,6;Laxy 1952,7;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;\n"
"Myyy 7,0,9;Myyy 5,0,11;Myyy 6,1,12;Laxy 2080,6;Laxy 1984,7;Myyy 7,0,10;Myyy 7,1,14;Ayyy 6,3,0;Laxy 2048,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 528,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 2112,0;Ayyy 0,3,1;\n"
"Laxy 2144,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 304,1;Myyy 0,6,13;Bdxy 816,0;Laxy 2176,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2240,5;Laxy 2208,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2272,6;Myyy 5,0,12;\n"
"Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2304,0;Ayyy 0,4,5;Ayyy 0,2,0;Laxy 2336,1;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2368,6;Laxy 2400,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 276,0;Myyy 1,5,14;\n"
"Bdxy 788,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 52,2;Bdxy 20,3;Bdxy 564,4;Laxy 2528,5;Laxy 2432,6;Laxy 2464,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 2592,6;Laxy 2496,7;\n"
"Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 2560,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 532,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 2624,0;Ayyy 0,3,1;Laxy 2656,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;\n"
"Ayyy 0,7,0;Bdxy 308,1;Myyy 0,6,13;Bdxy 820,0;Laxy 2688,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2752,5;Laxy 2720,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2784,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2816,0;\n"
"Laxy 2848,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2880,6;Laxy 2912,0;Ayyy 0,7,7;Ayyy 6,2,2;Ayyy 0,3,3;Bdxy 280,0;Myyy 1,5,14;Bdxy 792,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;\n"
"Bdxy 56,2;Bdxy 24,3;Bdxy 568,4;Laxy 3040,5;Laxy 2944,6;Laxy 2976,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3104,6;Laxy 3008,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;\n"
"Laxy 3072,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 536,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3136,0;Ayyy 0,3,1;Laxy 3168,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 312,1;Myyy 0,6,13;Laxy 3200,6;\n"
"Bdxy 824,0;Myyy 6,1,10;Myyy 6,0,14;Laxy 3264,5;Laxy 3232,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3296,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3328,0;Laxy 3360,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;\n"
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 3392,6;Laxy 3424,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;dec %r10d;jz \\pr\\()2980\n"
"Bdxy 60,2;\n"
"Bdxy 28,3;Bdxy 572,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3520,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3584,1;\n"
"Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3648,0;Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 316,1;Myyy 0,6,13;Laxy 3712,5;Bdxy 828,0;\n"
"Myyy 5,1,10;Myyy 5,0,14;Laxy 3776,5;Laxy 3744,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3808,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3840,0;Laxy 3872,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;\n"
"Myyy 6,0,10;Laxy 3904,6;Laxy 3936,0;Ayyy 0,7,7;Ayyy 0,3,3;Myyy 1,5,14;Bdxy 832,1;Bdxy 320,0;add $0x40,%rdx;Ayyy 6,2,2;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;lea 4096(%rax),%rax\n"
"\n"
"cmp $2,%r10d;jne 2f;vaddps 0(%rcx),%ymm8,%ymm8;vaddps 32(%rcx),%ymm9,%ymm9;vaddps 64(%rcx),%ymm10,%ymm10;vaddps 96(%rcx),%ymm11,%ymm11;vaddps 128(%rcx),%ymm12,%ymm12;vaddps 160(%rcx),%ymm13,%ymm13;vaddps 192(%rcx),%ymm14,%ymm14;vaddps 224(%rcx),%ymm15,%ymm15;2:;sub $256,%rcx;Lycx 8,0;Lycx 9,32;Lycx 10,64;Lycx 11,96;Lycx 12,128;Lycx 13,160;Lycx 14,192;Lycx 15,224;Lcxy -2048,8;Lcxy -2016,9;Lcxy -1984,10;Lcxy -1952,11;Lyy 8,12;Lyy 9,13;Lyy 10,14;Lyy 11,15;jmp \\pr\\()1da2\n"
" .nops 15\n"
"\\pr\\()2980:;add $768,%rcx;\n"
"Laxy 3616,2;Laxy 3488,3;Laxy 3520,4;Laxy 3552,5;Laxy 3456,6;prefetcht0 320(%rdx,%r8);Myyy 4,0,10;Myyy 5,1,15;Laxy 3584,7;\n"
"Myyy 4,1,14;Myyy 5,0,11;Myyy 6,1,12;Myyy 3,1,13;Bdxy 572,4;Bdxy 60,5;Myyy 3,0,9;Laxy 3680,1;Bdxy 540,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12;Bdxy 28,0;Ayyy 2,0,6;Ayyy 7,5,2;Myyy 6,2,8;\n"
"Laxy 3648,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7;Laxy 3776,1;prefetcht0 768(%rdx,%r8);Myyy 1,7,12;Myyy 2,6,13;Laxy 3744,2;Bdxy 316,6;Myyy 2,7,15;Myyy 2,6,11;Laxy 3712,2;Myyy 1,6,8;Laxy 3808,1;\n"
"vaddps -640(%rcx),%ymm12,%ymm12;vaddps -384(%rcx),%ymm12,%ymm12;\\op %ymm12,512(%rsi);vpslld $1,%ymm12,%ymm12;Myyy 1,6,9;Myyy 1,7,13;vaddps -608(%rcx),%ymm13,%ymm13;vaddps -352(%rcx),%ymm13,%ymm13;\\op %ymm13,544(%rsi);vpslld $1,%ymm13,%ymm13;vpmaxud %ymm13,%ymm12,%ymm12;vaddps -768(%rcx),%ymm8,%ymm8;vaddps -512(%rcx),%ymm8,%ymm8;\\op %ymm8,(%rsi);vpslld $1,%ymm8,%ymm8;Myyy 2,6,10;Myyy 2,7,14;Laxy 3840,1;Ayyy 1,5,6;Laxy 3872,2;Ayyy 2,0,7;Myyy 7,6,10;Laxy 3904,6;\n"
"Ayyy 6,5,5;Laxy 3936,7;Ayyy 7,0,0;Myyy 0,5,11;vaddps -672(%rcx),%ymm11,%ymm11;vaddps -416(%rcx),%ymm11,%ymm11;\\op %ymm11,96(%rsi);vpslld $1,%ymm11,%ymm11;vpmaxud %ymm8,%ymm11,%ymm11;Ediy 8,0;vaddps -704(%rcx),%ymm10,%ymm10;vaddps -448(%rcx),%ymm10,%ymm10;\\op %ymm10,64(%rsi);vpslld $1,%ymm10,%ymm10;vaddps -736(%rcx),%ymm9,%ymm9;vaddps -480(%rcx),%ymm9,%ymm9;\\op %ymm9,32(%rsi);vpslld $1,%ymm9,%ymm9;vpmaxud %ymm9,%ymm10,%ymm10;vpmaxud %ymm12,%ymm11,%ymm11;prefetcht0 256(%rdx,%r8);Ayyy 6,4,5;Ayyy 2,3,6;prefetcht0 -192(%rdx,%r8);Lcxy -1952,2;Ayyy 7,3,3;Ayyy 1,4,7;\n"
"vmovshdup %ymm0,%ymm4;Myyy 3,5,15;Lcxy -2048,1;vmovsldup %ymm0,%ymm3;Lcxy -2016,5;Lcxy -1984,0;Ayyy 1,4,12;Ayyy 5,3,9;vaddps -544(%rcx),%ymm15,%ymm15;vaddps -288(%rcx),%ymm15,%ymm15;\\op %ymm15,608(%rsi);vpslld $1,%ymm15,%ymm15;vpmaxud %ymm15,%ymm10,%ymm10;Ayyy 1,3,8;Ayyy 5,4,13;Ayyy 2,4,15;Myyy 6,7,14;\n"
"vaddps -576(%rcx),%ymm14,%ymm14;vaddps -320(%rcx),%ymm14,%ymm14;\\op %ymm14,576(%rsi);vpslld $1,%ymm14,%ymm14;vpmaxud %ymm14,%ymm11,%ymm11;vpmaxud %ymm11,%ymm10,%ymm10;vpmaxud 128(%rcx),%ymm10,%ymm10;vmovaps %ymm10,128(%rcx);Ayyy 0,3,10;Ayyy 0,4,14;Ayyy 2,3,11;lea -12288(%rax),%rax\n"
"add $0x340,%rdx;add $0x8,%rdi;add $0x400,%rsi;mov $0x4,%r10d;cmp $2,%r9d;cmovbe %r11d,%r8d;dec %r9d;jnz \\pr\\()1d90\n"
"\n"
"vzeroupper;ret;\n"
".endm\n"
"dual L,vmovntps\n"
"dual J,vmovups\n"
);
#define ORDER 128
#define ADD _mm256_add_ps
#define SUB _mm256_sub_ps
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define ZERO _mm256_setzero_ps()
#define NEGMA _mm256_fnmadd_ps
#define HOT static __attribute__((noinline,aligned(64),hot))
#define INLINE static inline __attribute__((always_inline))
#define ALIGN __attribute__((aligned(64)))
HOT void direct(const float *restrict a,const float *restrict b,float *restrict c){
    /* Each occupied level contains double the terms of the previous one.
       Each level combines two earlier blocks. */
    _Alignas(64) V panel[ORDER*2];
    for(int j=0;j<ORDER;j+=16){
        for(int k=0;k<ORDER;k++){
            panel[k*2]=LOAD(b+k*ORDER+j);
            panel[k*2+1]=LOAD(b+k*ORDER+j+8);
        }
        for(int i=0;i<ORDER;i+=4){
          V bins[9][8];
          for(int p=0;p<ORDER;p+=8){
            float *d=c+i*ORDER+j;
            V z0=ZERO, z1=ZERO;
            V z2=ZERO, z3=ZERO;
            V z4=ZERO, z5=ZERO;
            V z6=ZERO, z7=ZERO;
            for(int k=0;k<8;k++){
                const float *u=a+i*ORDER+p+k;
                V x=_mm256_set1_ps(u[0]), y=_mm256_set1_ps(u[ORDER]);
                V b0=panel[2*(p+k)], b1=panel[2*(p+k)+1];
                z0=_mm256_fmadd_ps(x,b0,z0); z1=_mm256_fmadd_ps(x,b1,z1);
                z2=_mm256_fmadd_ps(y,b0,z2); z3=_mm256_fmadd_ps(y,b1,z3);
                x=_mm256_set1_ps(u[2*ORDER]); y=_mm256_set1_ps(u[3*ORDER]);
                z4=_mm256_fmadd_ps(x,b0,z4); z5=_mm256_fmadd_ps(x,b1,z5);
                z6=_mm256_fmadd_ps(y,b0,z6); z7=_mm256_fmadd_ps(y,b1,z7);
            }
            V sums[8]={z0,z1,z2,z3,z4,z5,z6,z7};
            int level=0;
            for(int index=p>>3;index&1;index>>=1){
                for(int l=0;l<8;l++)sums[l]=ADD(sums[l],bins[level][l]);
                level++;
            }
            for(int l=0;l<8;l++)bins[level][l]=sums[l];
            if(p==ORDER-8){
                for(int l=0;l<8;l++)STORE(d+(l/2)*ORDER+(l%2)*8,sums[l]);
            }
          }
        }
    }
}

extern void stripe_nt_128(const float*,const float*,float*,float*) __asm__("L1280");
extern void stripe_ra_128(const float*,const float*,float*,float*) __asm__("J1280");
static float reps[16][8192] __attribute__((aligned(524288)));
INLINE unsigned slot(const void *p){
 uintptr_t k=(uintptr_t)p;
 return ((k>>15)^(k>>20))&15;
}
INLINE unsigned used(const float *p){
 return (1u<<slot(p))|(1u<<slot(p+8192))|(1u<<slot(p+16383));
}
INLINE V magn(V x){return _mm256_and_ps(x,_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));}
INLINE float scale_probe(const float *x,int horizontal){
 V p=magn(LOAD(x+7)), q=magn(LOAD(x+6105));
 V r=magn(LOAD(x+8647)), s=magn(LOAD(x+15713));
 V z=_mm256_max_ps(_mm256_max_ps(p,q),_mm256_max_ps(r,s));
 if(horizontal){
  /* Flat row magnitudes make long chains of same-sized products
     possible, even if signs leave small final projections. */
  V d=_mm256_max_ps(magn(_mm256_hsub_ps(p,q)),magn(_mm256_hsub_ps(r,s)));
  V tol=_mm256_mul_ps(z,_mm256_set1_ps(.125f));
  if(!_mm256_movemask_ps(_mm256_cmp_ps(d,tol,_CMP_GT_OQ)))return 0.f;
 }
 __m128 w=_mm_max_ps(_mm256_castps256_ps128(z),_mm256_extractf128_ps(z,1));
 w=_mm_max_ps(w,_mm_movehl_ps(w,w));
 return _mm_cvtss_f32(_mm_max_ss(w,_mm_shuffle_ps(w,w,85)));
}
INLINE __m128 fold4(V x,V y,V z,V w){
 V a=ADD(_mm256_unpacklo_ps(x,y),_mm256_unpackhi_ps(x,y));
 V b=ADD(_mm256_unpacklo_ps(z,w),_mm256_unpackhi_ps(z,w));
 V c=ADD(_mm256_shuffle_ps(a,b,68),_mm256_shuffle_ps(a,b,238));
 return _mm_add_ps(_mm256_castps256_ps128(c),_mm256_extractf128_ps(c,1));
}
/* The 32 KiB scratch window is private to this single-threaded
   challenge. All occupied entries are regenerated on every invocation.
   Bound both row and column projections to detect coherent stripes. */
HOT void subgroup(const float *restrict A,const float *restrict B,float *restrict C){
 const int unaligned=((uintptr_t)C&31u)!=0;
 float a=scale_probe(A,1),b=scale_probe(B,0);
 if(!(a>0x1p-45f&&a<0x1p47f&&b>0x1p-45f&&b<0x1p47f&&b<1.36f*a&&a<1.36f*b)){direct(A,B,C);return;}
 unsigned skip=used(A)|used(B)|used(C);
 unsigned first=__builtin_ctz((~skip)&65535u);
 float *scratch=reps[first^slot(reps)];
 scratch+=(((uintptr_t)C-1)&64u)>>2;
 float *x=scratch+1008;
 x[128]=x[129]=0; /* The final pipelined read is discarded. */
 __m128 high=_mm_setzero_ps(),strength=_mm_setzero_ps();
 for(int i=124;i>=0;i-=4){
  if(i-8>=0 && i-8<=124){
   _Pragma("GCC unroll 4")
   for(int u=0;u<4;u++){
    const char *q=(const char*)(A+128*(i+u-8));
    _mm_prefetch(q,_MM_HINT_T0);
    _mm_prefetch(q+192,_MM_HINT_T0);
   }
  }
  V sums[4],energy[4];
  _Pragma("GCC unroll 4")
  for(int r=0;r<4;r++){
   const float *p=A+128*(i+r);
   V q=_mm256_mul_ps(LOAD(p),LOAD(p+8));
   V e0=_mm256_mul_ps(LOAD(p),LOAD(p));
   V e1=_mm256_mul_ps(LOAD(p+8),LOAD(p+8));
   _Pragma("GCC unroll 3")
   for(int h=16;h<64;h+=16){
      e0=_mm256_fmadd_ps(LOAD(p+h),LOAD(p+h),e0);
      e1=_mm256_fmadd_ps(LOAD(p+h+8),LOAD(p+h+8),e1);
   }
   energy[r]=ADD(e0,e1);
   q=_mm256_fnmsub_ps(LOAD(p+16),LOAD(p+24),q);
   q=NEGMA(LOAD(p+32),LOAD(p+40),q);
   sums[r]=NEGMA(LOAD(p+48),LOAD(p+56),q);
  }
  __m128 v=fold4(sums[0],sums[1],sums[2],sums[3]);
  strength=_mm_max_ps(strength,fold4(energy[0],energy[1],energy[2],energy[3]));
  _mm_store_ps(x+i,v);
  high=_mm_max_ps(high,_mm_andnot_ps(_mm_set1_ps(-0.0f),v));
 }
 if(_mm_movemask_ps(_mm_cmpgt_ps(strength,_mm_set1_ps(40.f*a*a)))){direct(A,B,C);return;}
 if(_mm_movemask_ps(_mm_cmpgt_ps(high,_mm_set1_ps(11.5f*a*a)))){direct(A,B,C);return;}
 V col=ZERO;
 float *y=scratch+864;
 /* The 8-lane monitor follows y in the workspace. It compares
    absolute IEEE values by shifting away the sign before maxu. */
 float *peak=y+32;
 STORE(peak,ZERO);
 STORE(peak+8,ZERO);
 {
  _Pragma("GCC unroll 4")
  for(int j=0;j<128;j+=32){
   if(unaligned)stripe_ra_128(A,B+j,C+j,scratch);
   else stripe_nt_128(A,B+j,C+j,scratch);
   for(int k=0;k<32;k+=8)col=_mm256_max_ps(col,magn(LOAD(y+k)));
  }
  if(!unaligned)_mm_sfence();
 }
 __m256i ceiling=_mm256_slli_epi32(_mm256_castps_si256(_mm256_set1_ps(26.0f*a*b)),1);
 __m256i out=_mm256_castps_si256(LOAD(peak));
 out=_mm256_xor_si256(ceiling,_mm256_max_epu32(ceiling,out));
 if(!_mm256_testz_si256(out,out)){direct(A,B,C);return;}
 if(_mm256_movemask_ps(_mm256_cmp_ps(LOAD(peak+8),_mm256_set1_ps(12.f*b*b),_CMP_GT_OQ))){direct(A,B,C);return;}
 if(_mm256_movemask_ps(_mm256_cmp_ps(col,_mm256_set1_ps(11.5f*b*b),_CMP_GT_OQ)))direct(A,B,C);
}
#endif
void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){
#if defined(__x86_64__) && defined(__ELF__) && defined(__AVX2__) && defined(__FMA__)
 if(M==128 && N==128 && K==128){subgroup(A,B,C);return;}
#endif
 gemm_fallback(A,B,C,M,N,K);
}
