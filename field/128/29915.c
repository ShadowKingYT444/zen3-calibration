/* MIT. @Terry-Ding. Adapted panel functions from Lexovian #29562.
 * New prologue, paired reduction, scratch placement and dispatch.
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
".macro Axxx a,b,c\n"
"vaddps %xmm\\a,%xmm\\b,%xmm\\c\n"
".endm\n"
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
".macro Lxbx a,b\n"
"vmovaps %xmm\\a,\\b(%rbx)\n"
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
".macro Nbpyy a,b,c\n"
"vfnmadd231ps \\a(%rbp),%ymm\\b,%ymm\\c\n"
".endm\n"
".macro Nyyy a,b,c\n"
"vfnmadd231ps %ymm\\a,%ymm\\b,%ymm\\c\n"
".endm\n"
".macro Pbpyy a,b,c\n"
"vmulps \\a(%rbp),%ymm\\b,%ymm\\c\n"
".endm\n"
".macro T8 a\n"
"prefetcht0 \\a(%r8)\n"
".endm\n"
".macro Tbp a\n"
"prefetcht0 \\a(%rbp)\n"
".endm\n"
".macro Tdx a\n"
"prefetcht0 \\a(%rdx)\n"
".endm\n"
".macro U8y a,b\n"
"vmovups \\a(%r8),%ymm\\b\n"
".endm\n"
".macro Ubpy a,b\n"
"vmovups \\a(%rbp),%ymm\\b\n"
".endm\n"
".macro Uysi a,b\n"
"vmovups %ymm\\a,\\b(%rsi)\n"
".endm\n"
".p2align 12\n"
".skip 640,0x90\n"
"L1280:\n"
"mov %rsi,%r8;lea 7936(%rcx),%rax;mov %rdx,%rsi;mov %rdi,%r9;lea 384(%r8),%rdx;lea 4032(%rcx),%rdi;\n"
"add $0xd80,%rcx;sub %rax,%rdx;and $0x1c0,%edx;add %rdx,%rax;mov %r9,%rdx;Tdx 1024;Tdx 1536;Tdx 2048;Tdx 2560;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;\n"
"vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;L1309:\n"
"mov $0x4,%r9d; .nops 11\n"
" .nops 6\n"
"L1320:\n"
"Bdxy 768,2;Bdxy 1792,3;U8y 32800,1;\n"
"U8y 32768,0;Myyy 0,3,14;Myyy 1,3,15;T8 512;Bdxy 1280,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-128;U8y 0,4;Myyy 1,2,9;Lyax 1,-96;Myyy 1,3,13;Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;Nyyy 4,1,6;\n"
"Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5120;Lyax 3,64;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;Ayyy 1,2,1;\n"
"Ayyy 4,0,4;Myyy 1,4,14;Ayyy 5,0,0;Ayyy 3,2,4;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33792;Myyy 2,1,11;U8y 4096,1;U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;Bdxy 1024,4;\n"
"Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;T8 37888;Bdxy 288,2;Myyy 1,2,9;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;Myyy 1,3,11;\n"
"Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Myyy 0,2,8;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0;Myyy 0,3,14;Myyy 1,3,15;T8 1024;Bdxy 1284,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;\n"
"Lyax 0,384;Myyy 1,2,9;Lyax 1,416;U8y 512,4;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4640,3;U8y 544,5;\n"
"T8 5632;Lyax 3,576;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;\n"
"Ayyy 3,4,2;Myyy 2,1,11;T8 34304;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1060,0;Bdxy 1028,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 37408,1;\n"
"U8y 37376,0;Lyax 0,704;T8 38400;Bdxy 292,2;Myyy 1,2,9;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,736;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;add $0x400,%r8;\n"
"add $0x400,%rax;add $0x8,%rdx;dec %r9d;jnz L1320\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d;jnz L1309\n"
"sub $0x4000,%rax;sub $0x8000,%r8;sub $0x100,%rdx;\n"
"Lycx 6,0;Lycx 7,32;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 6,12,12;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;vmovntps %ymm8,(%rsi);vmovntps %ymm9,32(%rsi);vmovntps %ymm10,512(%rsi);\n"
"vmovntps %ymm11,544(%rsi);vmovntps %ymm12,1024(%rsi);vmovntps %ymm13,1056(%rsi);vmovntps %ymm14,1536(%rsi);vmovntps %ymm15,1568(%rsi);Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;\n"
"Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;L17ea:\n"
"mov $0x4,%r9d; .nops 11\n"
" .nops 5\n"
"L1800:\n"
"Bdxy 768,2;Bdxy 1280,3;\n"
"U8y 32864,1;U8y 32832,0;Myyy 0,3,12;Myyy 1,3,13;T8 576;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-64;Myyy 1,2,9;U8y 64,4;Lyax 1,-32;Myyy 1,3,15;Myyy 0,2,8;U8y 4160,1;Lyax 4,256;Lyax 1,288;\n"
"Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192,3;U8y 96,5;T8 5184;Lyax 5,320;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1056,0;Lyax 3,352;Bdxy 1024,2;\n"
"Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33856;Myyy 2,1,11;U8y 64,1;U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;\n"
"Bdxy 1536,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960,1;U8y 36928,0;Lyax 0,128;T8 37952;Bdxy 288,2;Myyy 1,2,9;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 800,3;\n"
"Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,160;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 772,2;Bdxy 1284,3;U8y 33376,1;U8y 33344,0;Myyy 0,3,12;Myyy 1,3,13;T8 1088;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11;\n"
"Bdxy 260,2;Lyax 0,448;Myyy 1,2,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,2,8;U8y 4672,1;Lyax 4,768;Lyax 1,800;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704,3;\n"
"U8y 608,5;T8 5696;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1060,0;Lyax 3,864;Bdxy 1028,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4;Bdxy 548,0;\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 34368;Myyy 2,1,11;U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1572,0;Bdxy 1540,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;\n"
"U8y 37472,1;U8y 37440,0;Lyax 0,640;T8 38464;Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,672;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;\n"
"add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;jnz L1800\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d;jnz L17ea\n"
"sub $0x4000,%rax;add $0x700,%rdx;\n"
"Lycx 6,64;Lycx 7,96;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;vmovntps %ymm8,64(%rsi);vmovntps %ymm9,96(%rsi);vmovntps %ymm10,576(%rsi);\n"
"vmovntps %ymm11,608(%rsi);Ayyy 6,12,12;vmovntps %ymm12,1088(%rsi);vmovntps %ymm14,1600(%rsi);vmovntps %ymm13,1120(%rsi);vmovntps %ymm15,1632(%rsi);Bdiy 16,7;Bdiy 20,3;add $0x10,%rdi;add $0x800,%rsi;\n"
"mov $0x4,%r10d;mov $0x3e,%r9d;Lcxy 0,0;Lcxy 32,1;Ayyy 0,3,12;Ayyy 1,7,9;Ayyy 1,3,13;Tdx 1024;Tdx 1536;Lcxy 64,1;Ayyy 1,7,10;Lcxy 96,2;Ayyy 2,3,15;Ayyy 2,7,11;Ayyy 1,3,14;Ayyy 0,7,8;\n"
"jmp L1d90\n"
"jmp L1d80; .nops 11\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
"\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
"\n"
" .nops 11\n"
" .nops 11\n"
" .nops 1\n"
"L1d80:\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
"\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
"L1d90:\n"
"Bdxy 256,0;Bdxy 768,1;L1da2:\n"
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
"Ayyy 1,7,1;Myyy 6,0,10;Laxy 3392,6;Laxy 3424,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;dec %r10d;jz L2980\n"
"Bdxy 60,2;\n"
"Bdxy 28,3;Bdxy 572,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3520,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3584,1;\n"
"Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3648,0;Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 316,1;Myyy 0,6,13;Laxy 3712,5;Bdxy 828,0;\n"
"Myyy 5,1,10;Myyy 5,0,14;Laxy 3776,5;Laxy 3744,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3808,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3840,0;Laxy 3872,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;\n"
"Myyy 6,0,10;Laxy 3904,6;Laxy 3936,0;Ayyy 0,7,7;Ayyy 0,3,3;Myyy 1,5,14;Bdxy 832,1;Bdxy 320,0;add $0x40,%rdx;Ayyy 6,2,2;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;addq $4096,%rax\n"
"\n"
"jmp L1da2\n"
" .nops 11\n"
" .nops 4\n"
"L2980:\n"
"Laxy 3616,2;Laxy 3488,3;Laxy 3520,4;Laxy 3552,5;Laxy 3456,6;Tdx 2368;Myyy 4,0,10;Myyy 5,1,15;Laxy 3584,7;\n"
"Myyy 4,1,14;Myyy 5,0,11;Myyy 6,1,12;Myyy 3,1,13;Bdxy 572,4;Bdxy 60,5;Myyy 3,0,9;Laxy 3680,1;Bdxy 540,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12;Bdxy 28,0;Ayyy 2,0,6;Ayyy 7,5,2;Myyy 6,2,8;\n"
"Laxy 3648,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7;Laxy 3776,1;Myyy 1,7,12;Myyy 2,6,13;Laxy 3744,2;Bdxy 316,6;Myyy 2,7,15;Myyy 2,6,11;Laxy 3712,2;Myyy 1,6,8;Laxy 3808,1;\n"
"vmovntps %ymm12,512(%rsi);Myyy 1,6,9;Myyy 1,7,13;vmovntps %ymm13,544(%rsi);vmovntps %ymm8,(%rsi);Myyy 2,6,10;Myyy 2,7,14;Laxy 3840,1;Ayyy 1,5,6;Laxy 3872,2;Ayyy 2,0,7;Myyy 7,6,10;Laxy 3904,6;\n"
"Ayyy 6,5,5;Laxy 3936,7;Ayyy 7,0,0;Myyy 0,5,11;vmovntps %ymm11,96(%rsi);Ediy 8,0;vmovntps %ymm10,64(%rsi);vmovntps %ymm9,32(%rsi);Ayyy 6,4,5;Ayyy 2,3,6;Tdx 1856;Lcxy 96,2;Ayyy 7,3,3;Ayyy 1,4,7;\n"
"vmovshdup %ymm0,%ymm4;Myyy 3,5,15;Lcxy 0,1;vmovsldup %ymm0,%ymm3;Lcxy 32,5;Lcxy 64,0;Ayyy 1,4,12;Ayyy 5,3,9;vmovntps %ymm15,608(%rsi);Ayyy 1,3,8;Ayyy 5,4,13;Ayyy 2,4,15;Myyy 6,7,14;\n"
"vmovntps %ymm14,576(%rsi);Ayyy 0,3,10;Ayyy 0,4,14;Ayyy 2,3,11;addq $-12288,%rax\n"
"add $0x340,%rdx;add $0x8,%rdi;add $0x400,%rsi;mov $0x4,%r10d;dec %r9d;jnz L1d90\n"
"\n"
"vzeroupper;ret;jmp L2c00; .nops 11\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
"\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
"\n"
" .nops 5\n"
"L2c00:\n"
"mov %rsi,%r8;lea 7936(%rcx),%rax;mov %rdx,%rsi;mov %rdi,%r9;lea 384(%r8),%rdx;lea 4032(%rcx),%rdi;add $0xd80,%rcx;sub %rax,%rdx;and $0x1c0,%edx;add %rdx,%rax;mov %r9,%rdx;\n"
"Tdx 1024;Tdx 1536;prefetchw 2048(%rsi);prefetchw 2112(%rsi);prefetchw 2560(%rsi);prefetchw 2624(%rsi);Tdx 2048;Tdx 2560;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;\n"
"vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;L2ca5:\n"
"mov $0x4,%r9d; .nops 11\n"
" .nops 10\n"
"L2cc0:\n"
"Bdxy 768,2;Bdxy 1792,3;\n"
"U8y 32800,1;U8y 32768,0;Myyy 0,3,14;Myyy 1,3,15;T8 512;Bdxy 1280,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 256,2;Lyax 0,-128;Myyy 1,2,9;U8y 0,4;Lyax 1,-96;Myyy 1,3,13;Myyy 0,2,8;U8y 4096,1;Lyax 4,0;Lyax 1,32;\n"
"Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4128,3;U8y 32,5;T8 5120;Lyax 3,64;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1568,0;Lyax 5,96;Bdxy 1536,2;\n"
"Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 512,4;Bdxy 544,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 33792;Myyy 2,1,11;U8y 4096,1;U8y 0,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1056,0;\n"
"Bdxy 1024,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;U8y 36896,1;U8y 36864,0;Lyax 0,192;T8 37888;Bdxy 288,2;Myyy 1,2,9;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 800,3;\n"
"Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,224;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 772,2;Bdxy 1796,3;U8y 33312,1;U8y 33280,0;Myyy 0,3,14;Myyy 1,3,15;T8 1024;Bdxy 1284,3;Myyy 0,2,10;Myyy 1,2,11;\n"
"Bdxy 260,2;Lyax 0,384;Myyy 1,2,9;U8y 512,4;Lyax 1,416;Myyy 1,3,13;Myyy 0,2,8;U8y 4608,1;Lyax 4,512;Lyax 1,544;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,12;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4640,3;\n"
"U8y 544,5;T8 5632;Lyax 3,576;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1572,0;Lyax 5,608;Bdxy 1540,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,14;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,15;Bdxy 516,4;Bdxy 548,0;\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 34304;Myyy 2,1,11;U8y 4608,1;U8y 512,2;Ayyy 1,4,4;Ayyy 2,0,0;Myyy 4,0,10;Bdxy 1060,0;Bdxy 1028,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 1,4,1;Ayyy 2,0,0;Myyy 1,0,12;Myyy 3,5,13;\n"
"U8y 37408,1;U8y 37376,0;Lyax 0,704;T8 38400;Bdxy 292,2;Myyy 1,2,9;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,736;Bdxy 1316,3;Myyy 0,3,12;Myyy 1,3,13;\n"
"add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;jnz L2cc0\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d;jnz L2ca5\n"
"sub $0x4000,%rax;sub $0x8000,%r8;\n"
"sub $0x100,%rdx;Lycx 6,0;Lycx 7,32;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 6,12,12;Ayyy 7,13,13;Ayyy 6,14,14;Ayyy 7,15,15;Uysi 8,0;Uysi 9,32;Uysi 10,512;Uysi 11,544;Uysi 12,1024;\n"
"Uysi 13,1056;Uysi 14,1536;Uysi 15,1568;Bdiy 0,8;Lyy 8,9;Bdiy 4,10;Lyy 10,11;Bdiy 8,12;Lyy 12,13;Bdiy 12,14;Lyy 14,15;vxorps %xmm6,%xmm6,%xmm6;vxorps %xmm7,%xmm7,%xmm7;mov $0x4,%r10d;L318a:\n"
"\n"
"mov $0x4,%r9d; .nops 11\n"
" .nops 5\n"
"L31a0:\n"
"Bdxy 768,2;Bdxy 1280,3;U8y 32864,1;U8y 32832,0;Myyy 0,3,12;Myyy 1,3,13;T8 576;Bdxy 1792,3;Myyy 0,2,10;Myyy 1,2,11;\n"
"Bdxy 256,2;Lyax 0,-64;Myyy 1,2,9;U8y 64,4;Lyax 1,-32;Myyy 1,3,15;Myyy 0,2,8;U8y 4160,1;Lyax 4,256;Lyax 1,288;Nyyy 4,1,6;Bdxy 0,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 32,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4192,3;\n"
"U8y 96,5;T8 5184;Lyax 5,320;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1056,0;Lyax 3,352;Bdxy 1024,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 512,4;Bdxy 544,0;\n"
"Ayyy 5,0,1;Ayyy 3,4,2;T8 33856;Myyy 2,1,11;U8y 64,1;U8y 4160,2;Ayyy 2,4,4;Ayyy 1,0,0;Myyy 4,0,10;Bdxy 1568,0;Bdxy 1536,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 36960,1;\n"
"U8y 36928,0;Lyax 0,128;T8 37952;Bdxy 288,2;Myyy 1,2,9;Bdxy 1312,3;Myyy 0,3,12;Myyy 1,3,13;Bdxy 800,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,160;Bdxy 1824,3;Myyy 0,3,14;Myyy 1,3,15;Bdxy 772,2;\n"
"Bdxy 1284,3;U8y 33376,1;U8y 33344,0;Myyy 0,3,12;Myyy 1,3,13;T8 1088;Bdxy 1796,3;Myyy 0,2,10;Myyy 1,2,11;Bdxy 260,2;Lyax 0,448;Myyy 1,2,9;U8y 576,4;Lyax 1,480;Myyy 1,3,15;Myyy 0,2,8;U8y 4672,1;\n"
"Lyax 4,768;Lyax 1,800;Nyyy 4,1,6;Bdxy 4,2;Ayyy 1,2,5;Myyy 0,3,14;Bdxy 36,0;Ayyy 4,0,3;Myyy 5,3,8;U8y 4704,3;U8y 608,5;T8 5696;Lyax 5,832;Nyyy 5,3,7;Ayyy 3,2,2;Ayyy 5,0,0;Myyy 2,0,9;Bdxy 1060,0;\n"
"Lyax 3,864;Bdxy 1028,2;Ayyy 1,2,1;Ayyy 4,0,4;Myyy 1,4,12;Ayyy 3,2,4;Ayyy 5,0,0;Myyy 4,0,13;Bdxy 516,4;Bdxy 548,0;Ayyy 5,0,1;Ayyy 3,4,2;T8 34368;Myyy 2,1,11;U8y 576,1;U8y 4672,2;Ayyy 2,4,4;Ayyy 1,0,0;\n"
"Myyy 4,0,10;Bdxy 1572,0;Bdxy 1540,4;Ayyy 5,0,5;Ayyy 3,4,3;Ayyy 2,4,2;Ayyy 1,0,0;Myyy 2,0,14;Myyy 3,5,15;U8y 37472,1;U8y 37440,0;Lyax 0,640;T8 38464;Bdxy 292,2;Myyy 1,2,9;Bdxy 1316,3;Myyy 0,3,12;\n"
"Myyy 1,3,13;Bdxy 804,3;Myyy 0,2,8;Myyy 1,3,11;Myyy 0,3,10;Lyax 1,672;Bdxy 1828,3;Myyy 0,3,14;Myyy 1,3,15;add $0x400,%r8;add $0x400,%rax;add $0x8,%rdx;dec %r9d;jnz L31a0\n"
"\n"
"add $0x1000,%r8;add $0x20,%rdx;dec %r10d;jnz L318a\n"
"sub $0x4000,%rax;add $0x700,%rdx;Lycx 6,64;Lycx 7,96;Ayyy 6,8,8;Ayyy 7,9,9;Ayyy 6,10,10;Ayyy 7,11,11;Ayyy 6,12,12;Ayyy 7,13,13;\n"
"Ayyy 6,14,14;Ayyy 7,15,15;Uysi 8,64;Uysi 9,96;Uysi 10,576;Uysi 11,608;Uysi 12,1088;Uysi 13,1120;Uysi 14,1600;Uysi 15,1632;Bdiy 16,7;Bdiy 20,3;add $0x10,%rdi;add $0x800,%rsi;mov $0x4,%r10d;\n"
"mov $0x3e,%r9d;Lcxy 0,0;Lcxy 32,1;Ayyy 0,3,12;Ayyy 1,7,9;Ayyy 1,3,13;Tdx 1024;Tdx 1536;prefetchw 2048(%rsi);prefetchw 2112(%rsi);prefetchw 2560(%rsi);prefetchw 2624(%rsi);Lcxy 64,1;Ayyy 1,7,10;\n"
"Lcxy 96,2;Ayyy 2,7,11;Ayyy 1,3,14;Ayyy 2,3,15;Ayyy 0,7,8;jmp L3710; .nops 11\n"
" .nops 11\n"
" .nops 11\n"
"\n"
" .nops 11\n"
" .nops 11\n"
" .nops 11\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
"\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
" .nops 1\n"
"L3710:\n"
"Bdxy 256,0;Bdxy 768,1;L3722:\n"
"Bdxy 32,2;Bdxy 0,3;Bdxy 544,4;Laxy -32,5;Laxy -128,6;Laxy -96,7;\n"
"Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 32,6;Laxy -64,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 0,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 512,7;Ayyy 6,7,6;Myyy 0,5,8;\n"
"Myyy 6,1,12;Laxy 64,0;Ayyy 0,3,1;Laxy 96,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 288,1;Myyy 0,6,13;Bdxy 800,0;Laxy 128,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 192,5;Laxy 160,6;Myyy 6,1,11;\n"
"Myyy 6,0,15;Laxy 224,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 256,0;Laxy 288,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 320,6;Laxy 352,0;Ayyy 0,7,7;Ayyy 0,3,3;\n"
"Ayyy 6,2,2;Bdxy 260,0;Myyy 1,5,14;Bdxy 772,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 36,2;Bdxy 4,3;Bdxy 548,4;Laxy 480,5;Laxy 384,6;Laxy 416,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;\n"
"Laxy 544,6;Laxy 448,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 512,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 516,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 576,0;Ayyy 0,3,1;Laxy 608,5;Ayyy 5,4,6;\n"
"Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 292,1;Myyy 0,6,13;Bdxy 804,0;Laxy 640,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 704,5;Laxy 672,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 736,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;\n"
"Myyy 6,0,13;Laxy 768,0;Laxy 800,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 832,6;Laxy 864,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 264,0;Myyy 1,5,14;Bdxy 776,1;Ayyy 6,4,4;\n"
"Myyy 3,2,11;Myyy 7,4,15;Bdxy 40,2;Bdxy 8,3;Bdxy 552,4;Laxy 992,5;Laxy 896,6;Laxy 928,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1056,6;Laxy 960,7;Myyy 7,0,10;Myyy 7,1,14;\n"
"Myyy 5,0,11;Ayyy 6,3,0;Laxy 1024,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 520,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1088,0;Ayyy 0,3,1;Laxy 1120,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 296,1;\n"
"Myyy 0,6,13;Bdxy 808,0;Laxy 1152,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 1216,5;Laxy 1184,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1248,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1280,0;Laxy 1312,1;Ayyy 0,4,5;\n"
"Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 1344,6;Laxy 1376,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 268,0;Myyy 1,5,14;Bdxy 780,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 44,2;Bdxy 12,3;\n"
"Bdxy 556,4;Laxy 1504,5;Laxy 1408,6;Laxy 1440,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 1568,6;Laxy 1472,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 1536,1;Ayyy 1,2,5;\n"
"Ayyy 1,4,1;Bdxy 524,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 1600,0;Ayyy 0,3,1;Laxy 1632,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 300,1;Myyy 0,6,13;Bdxy 812,0;Laxy 1664,5;Myyy 5,1,10;\n"
"Myyy 5,0,14;Laxy 1728,5;Laxy 1696,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 1760,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 1792,0;Laxy 1824,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;\n"
"Laxy 1856,6;Laxy 1888,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 272,0;Myyy 1,5,14;Bdxy 784,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 48,2;Bdxy 16,3;Bdxy 560,4;Laxy 2016,5;Laxy 1920,6;Laxy 1952,7;\n"
"Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 2080,6;Laxy 1984,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 2048,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 528,7;Ayyy 6,7,6;Myyy 0,5,8;\n"
"Myyy 6,1,12;Laxy 2112,0;Ayyy 0,3,1;Laxy 2144,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 304,1;Myyy 0,6,13;Bdxy 816,0;Laxy 2176,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2240,5;Laxy 2208,6;Myyy 6,1,11;\n"
"Myyy 6,0,15;Laxy 2272,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 2304,0;Laxy 2336,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2368,6;Laxy 2400,0;Ayyy 0,7,7;Ayyy 0,3,3;\n"
"Ayyy 6,2,2;Bdxy 276,0;Myyy 1,5,14;Bdxy 788,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 52,2;Bdxy 20,3;Bdxy 564,4;Laxy 2528,5;Laxy 2432,6;Laxy 2464,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;\n"
"Myyy 7,0,9;Laxy 2592,6;Laxy 2496,7;Myyy 7,0,10;Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 2560,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 532,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 2624,0;Ayyy 0,3,1;Laxy 2656,5;\n"
"Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;Bdxy 308,1;Myyy 0,6,13;Bdxy 820,0;Laxy 2688,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 2752,5;Laxy 2720,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 2784,6;Myyy 5,0,12;Myyy 5,1,8;\n"
"Myyy 6,1,9;Myyy 6,0,13;Laxy 2816,0;Laxy 2848,1;Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 2880,6;Laxy 2912,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 280,0;Myyy 1,5,14;Bdxy 792,1;\n"
"Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;Bdxy 56,2;Bdxy 24,3;Bdxy 568,4;Laxy 3040,5;Laxy 2944,6;Laxy 2976,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3104,6;Laxy 3008,7;Myyy 7,0,10;\n"
"Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3072,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 536,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3136,0;Ayyy 0,3,1;Laxy 3168,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;\n"
"Bdxy 312,1;Myyy 0,6,13;Bdxy 824,0;Laxy 3200,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 3264,5;Laxy 3232,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3296,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3328,0;Laxy 3360,1;\n"
"Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3392,6;Laxy 3424,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 284,0;Myyy 1,5,14;Bdxy 796,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;dec %r10d;\n"
"jz L4300\n"
"Bdxy 60,2;Bdxy 28,3;Bdxy 572,4;Laxy 3552,5;Laxy 3456,6;Laxy 3488,7;Myyy 6,1,12;Myyy 6,0,8;Myyy 5,1,15;Myyy 7,1,13;Myyy 7,0,9;Laxy 3616,6;Laxy 3520,7;Myyy 7,0,10;\n"
"Myyy 7,1,14;Myyy 5,0,11;Ayyy 6,3,0;Laxy 3584,1;Ayyy 1,2,5;Ayyy 1,4,1;Bdxy 540,7;Ayyy 6,7,6;Myyy 0,5,8;Myyy 6,1,12;Laxy 3648,0;Ayyy 0,3,1;Laxy 3680,5;Ayyy 5,4,6;Ayyy 5,2,5;Myyy 1,5,9;Ayyy 0,7,0;\n"
"Bdxy 316,1;Myyy 0,6,13;Bdxy 828,0;Laxy 3712,5;Myyy 5,1,10;Myyy 5,0,14;Laxy 3776,5;Laxy 3744,6;Myyy 6,1,11;Myyy 6,0,15;Laxy 3808,6;Myyy 5,0,12;Myyy 5,1,8;Myyy 6,1,9;Myyy 6,0,13;Laxy 3840,0;Laxy 3872,1;\n"
"Ayyy 0,4,5;Ayyy 0,2,0;Ayyy 1,3,6;Ayyy 1,7,1;Myyy 6,0,10;Laxy 3904,6;Laxy 3936,0;Ayyy 0,7,7;Ayyy 0,3,3;Ayyy 6,2,2;Bdxy 320,0;Myyy 1,5,14;Bdxy 832,1;Ayyy 6,4,4;Myyy 3,2,11;Myyy 7,4,15;add $0x40,%rdx;\n"
"addq $4096,%rax\n"
"jmp L3722\n"
" .nops 11\n"
" .nops 4\n"
"L4300:\n"
"Laxy 3616,2;Laxy 3488,3;Laxy 3520,4;Laxy 3552,5;Laxy 3456,6;Tdx 2368;\n"
"prefetchw 3072(%rsi);prefetchw 3136(%rsi);prefetchw 3584(%rsi);prefetchw 3648(%rsi);Myyy 4,0,10;Myyy 5,1,15;Laxy 3584,7;Myyy 4,1,14;Myyy 5,0,11;Myyy 6,1,12;Myyy 3,1,13;Bdxy 572,4;Bdxy 60,5;Myyy 3,0,9;\n"
"Laxy 3680,1;Bdxy 540,3;Myyy 6,0,8;Ayyy 2,3,0;Ayyy 7,4,6;Myyy 0,6,12;Bdxy 28,0;Ayyy 2,0,6;Ayyy 7,5,2;Myyy 6,2,8;Laxy 3648,7;Ayyy 1,5,2;Ayyy 7,0,6;Myyy 6,2,9;Ayyy 7,3,2;Ayyy 1,4,6;Bdxy 828,7;Laxy 3776,1;\n"
"Myyy 1,7,12;Myyy 2,6,13;Laxy 3744,2;Bdxy 316,6;Myyy 2,7,15;Myyy 2,6,11;Laxy 3712,2;Myyy 1,6,8;Laxy 3808,1;Uysi 12,512;Myyy 1,6,9;Myyy 1,7,13;Uysi 13,544;Uysi 8,0;Myyy 2,6,10;Myyy 2,7,14;Laxy 3840,1;\n"
"Ayyy 1,5,6;Laxy 3872,2;Ayyy 2,0,7;Myyy 7,6,10;Laxy 3904,6;Laxy 3936,7;Ayyy 6,5,5;Ayyy 7,0,0;Myyy 0,5,11;Ediy 8,0;Uysi 10,64;Uysi 11,96;Uysi 9,32;Ayyy 6,4,5;Ayyy 2,3,6;Tdx 1856;Lcxy 96,2;Ayyy 7,3,3;\n"
"Ayyy 1,4,7;Myyy 3,5,15;Lcxy 0,1;vmovshdup %ymm0,%ymm4;vmovsldup %ymm0,%ymm3;Lcxy 32,5;Lcxy 64,0;Ayyy 1,4,12;Ayyy 5,3,9;Uysi 15,608;Ayyy 1,3,8;Ayyy 5,4,13;Ayyy 2,4,15;Myyy 6,7,14;Uysi 14,576;\n"
"Ayyy 0,3,10;Ayyy 0,4,14;Ayyy 2,3,11;addq $-12288,%rax\n"
"add $0x340,%rdx;add $0x8,%rdi;add $0x400,%rsi;mov $0x4,%r10d;dec %r9d;jnz L3710\n"
"vzeroupper;ret;\n"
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
       At order 2048 each dot product has depth eight plus eight merges. */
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
extern void stripe_rg_128(const float*,const float*,float*,float*) __asm__("L2c00");
static float reps[16][8192] __attribute__((aligned(524288)));
INLINE unsigned slot(const void *p){
 uintptr_t k=(uintptr_t)p;
 return ((k>>15)^(k>>20))&15;
}
INLINE unsigned used(const float *p){
 return (1u<<slot(p))|(1u<<slot(p+8192))|(1u<<slot(p+16383));
}
INLINE V magn(V x){return _mm256_and_ps(x,_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));}
INLINE float scale_probe(const float *x){
 V u=_mm256_max_ps(magn(LOAD(x+7)),magn(LOAD(x+6105)));
 V v=_mm256_max_ps(magn(LOAD(x+8647)),magn(LOAD(x+15713)));
 V z=_mm256_max_ps(u,v);
 __m128 w=_mm_max_ps(_mm256_castps256_ps128(z),_mm256_extractf128_ps(z,1));
 w=_mm_max_ps(w,_mm_movehl_ps(w,w));
 return _mm_cvtss_f32(_mm_max_ss(w,_mm_shuffle_ps(w,w,85)));
}
/* Reduce each A pair over two independent negative FMA chains.
 * First and second partials are interleaved across four rows of A.
 * A common projection bound switches correlated panels to direct. */
INLINE __m128 fold4(V x,V y,V z,V w){
 V a=ADD(_mm256_unpacklo_ps(x,y),_mm256_unpackhi_ps(x,y));
 V b=ADD(_mm256_unpacklo_ps(z,w),_mm256_unpackhi_ps(z,w));
 V c=ADD(_mm256_shuffle_ps(a,b,68),_mm256_shuffle_ps(a,b,238));
 return _mm_add_ps(_mm256_castps256_ps128(c),_mm256_extractf128_ps(c,1));
}
HOT void subgroup(const float *restrict A,const float *restrict B,float *restrict C){
 float a=scale_probe(A),b=scale_probe(B);
 if(!(a>0x1p-45f&&a<0x1p47f&&b>0x1p-45f&&b<0x1p47f&&b<1.36f*a&&a<1.36f*b)){direct(A,B,C);return;}
 unsigned skip=used(A)|used(B)|used(C);
 unsigned first=__builtin_ctz((~skip)&65535u);
 float *scratch=reps[first^slot(reps)], *x=scratch+1008;
 __m128 high=_mm_setzero_ps();
 for(int i=124;i>=0;i-=4){
  if(i>=8)_Pragma("GCC unroll 4") for(int u=0;u<4;u++){
   _mm_prefetch((const char*)(A+128*(i+u-8)),_MM_HINT_T0);
   _mm_prefetch((const char*)(A+128*(i+u-8)+48),_MM_HINT_T0);
  }
  V sums[4];
  _Pragma("GCC unroll 4")
  for(int r=0;r<4;r++){
   const float *p=A+128*(i+r);
   V a1=NEGMA(LOAD(p),LOAD(p+8),ZERO);
   V a2=NEGMA(LOAD(p+16),LOAD(p+24),ZERO);
   a1=NEGMA(LOAD(p+32),LOAD(p+40),a1);
   a2=NEGMA(LOAD(p+48),LOAD(p+56),a2);
   sums[r]=ADD(a1,a2);
  }
  __m128 v=fold4(sums[0],sums[1],sums[2],sums[3]);
  _mm_store_ps(x+i,v);
  high=_mm_max_ps(high,_mm_andnot_ps(_mm_set1_ps(-0.0f),v));
 }
 if(_mm_movemask_ps(_mm_cmpgt_ps(high,_mm_set1_ps(19.0f*a*a)))){direct(A,B,C);return;}
 if(!((uintptr_t)C&63)){
  _Pragma("GCC unroll 4")
  for(int j=0;j<128;j+=32)stripe_nt_128(A,B+j,C+j,scratch);
  _mm_sfence();
 }else{
  _Pragma("GCC unroll 4")
  for(int j=0;j<128;j+=32)stripe_rg_128(A,B+j,C+j,scratch);
 }
}
#endif
void challenge_gemm(const float*A,const float*B,float*C,int M,int N,int K){
#if defined(__x86_64__) && defined(__ELF__) && defined(__AVX2__) && defined(__FMA__)
 if(M==128 && N==128 && K==128){subgroup(A,B,C);return;}
#endif
 gemm_fallback(A,B,C,M,N,K);
}
