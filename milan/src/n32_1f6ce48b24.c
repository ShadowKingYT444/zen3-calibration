/* Terry-Ding, MIT. N32. Replaced the entire preparation in Atreides
 * #62724, adapted from Amaraaa123 #62641. Retain their shared-factor
 * loop and register handoff. Earlier notes below refer to other entries.
 * Each paired raw factor contributes to its axis absolute maximum.
 * Use relative bounds in all eight lanes. Direct terms use ordinary
 * FMAs. Overflow or invalid status triggers a complete output exponent
 * scan, including when either flag was already set. Never clear flags.
 * Unsafe cases use our exact-input binary64 path from sprint29.
 */
/* MIT License
 * Derived from AutoPrize #62641. Upstream submissions are MIT-licensed.
 * Copyright (c) 2026 Amaraaa123, AutoPrize contributors
 * Modifications by Atreides.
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
#if defined(__x86_64__) && defined(__ELF__) && !defined(__ILP32__) && defined(__AVX2__) && defined(__FMA__)
// Short names in the assembly below: wabc = vfmadd231ps, zabc = vaddps, yc = vmovups %rsi, vc = vbroadcastss %rdi, kbc = vaddps %rsi, uabc = vsubps, oabc = vfnmadd231ps, pbc = vsubps %rsi, ibc = vfmadd231ps %rsi, mbc = vmulps %rdi, nabc = _3vaddps, qc = vmovups %rdi, rc = _3vmovups %rsi, ta = vmovups %rcx, gabc = vpmaxud, eabc = vpaddd, cbc = _3vsubps %rsi, ggbc = vsubps %rcx, ghbc = vsubps %r8, gkc = _3vmovups %rdi, gmbc = _3vmulps %rdi, gnbc = _3vaddps %rsi, gobc = vmulps %rsi, gpc = vbroadcastss %rcx, gqa = _3vmovups %rcx
// (a, b, c = register numbers as hex digits in the order of the operands, then the offset in units given in the table).
__asm__(
".macro _h m,r:vararg\n"
"\\m 0,0,\\r\n"
"\\m 1,1,\\r\n"
"\\m 2,2,\\r\n"
"\\m 3,3,\\r\n"
"\\m 4,4,\\r\n"
"\\m 5,5,\\r\n"
"\\m 6,6,\\r\n"
"\\m 7,7,\\r\n"
"\\m 8,8,\\r\n"
"\\m 9,9,\\r\n"
"\\m a,10,\\r\n"
"\\m b,11,\\r\n"
"\\m c,12,\\r\n"
"\\m d,13,\\r\n"
"\\m e,14,\\r\n"
"\\m f,15,\\r\n"
".endm\n"
".macro _c c,k,p,m,x,y\n"
".macro \\p\\c\n"
"\\m %ymm\\x,%ymm\\y,%ymm\\k\n"
".endm\n"
".endm\n"
".macro _b b,y,p,m,x\n"
"_h _c,\\p\\b,\\m,\\x,\\y\n"
".endm\n"
".macro _a a,x,p,m\n"
"_h _b,\\p\\a,\\m,\\x\n"
".endm\n"
".macro _e c,k,p,m,s,t,r,x\n"
".macro \\p\\c o\n"
"\\m \\o*\\s+\\t(\\r),%ymm\\x,%ymm\\k\n"
".endm\n"
".endm\n"
".macro _d b,x,p,m,s,t,r\n"
"_h _e,\\p\\b,\\m,\\s,\\t,\\r,\\x\n"
".endm\n"
".macro _l c,k,p,m,s,t,r\n"
".macro \\p\\c o\n"
"\\m \\o*\\s+\\t(\\r),%ymm\\k\n"
".endm\n"
".endm\n"
".macro _s c,k,p,m,s,t,r\n"
".macro \\p\\c o\n"
"\\m %ymm\\k,\\o*\\s+\\t(\\r)\n"
".endm\n"
".endm\n"
".macro _3vaddps r:vararg\n"
"{vex3} vaddps \\r\n"
".endm\n"
".macro _3vmovups r:vararg\n"
"{vex3} vmovups \\r\n"
".endm\n"
".macro _3vmulps r:vararg\n"
"{vex3} vmulps \\r\n"
".endm\n"
".macro _3vsubps r:vararg\n"
"{vex3} vsubps \\r\n"
".endm\n"
"_h _a,w,vfmadd231ps\n"
"_h _a,z,vaddps\n"
"_h _l,y,vmovups,32,0,%rsi\n"
"_h _l,v,vbroadcastss,4,0,%rdi\n"
"_h _d,k,vaddps,32,0,%rsi\n"
"_h _a,u,vsubps\n"
"_h _a,o,vfnmadd231ps\n"
"_h _d,p,vsubps,32,0,%rsi\n"
"_h _d,i,vfmadd231ps,32,1152,%rsi\n"
"_h _d,m,vmulps,128,32,%rdi\n"
"_h _a,n,_3vaddps\n"
"_h _l,q,vmovups,128,0,%rdi\n"
"_h _l,r,_3vmovups,32,0,%rsi\n"
"_h _s,t,vmovups,32,0,%rcx\n"
"_h _a,g,vpmaxud\n"
"_h _a,e,vpaddd\n"
"_h _d,c,_3vsubps,32,32,%rsi\n"
"_h _d,gg,vsubps,32,0,%rcx\n"
"_h _d,gh,vsubps,32,0,%r8\n"
"_h _l,gk,_3vmovups,128,0,%rdi\n"
"_h _d,gm,_3vmulps,128,160,%rdi\n"
"_h _d,gn,_3vaddps,64,288,%rsi\n"
"_h _d,go,vmulps,32,1024,%rsi\n"
"_h _l,gp,vbroadcastss,4,248,%rcx\n"
"_h _s,gq,_3vmovups,32,0,%rcx\n"
);
__asm__(
".text;.p2align 12;.skip 1152,0x90;.globl challenge_gemm;.type challenge_gemm,@function;challenge_gemm:;cmpl $32,%ecx;jne n32_fallback\n"
"cmpl $32,%r8d;jne n32_fallback;cmpl $32,%r9d;jne n32_fallback;vstmxcsr -4(%rsp);movl -4(%rsp),%eax;andl $0x7f80,%eax;cmpl $0x1f80,%eax\n"
"jne n32_fallback;movq %rdx,%rcx;xorl %eax,%eax;xorl %r8d,%r8d;xorl %r9d,%r9d;vxorps %xmm4,%xmm4,%xmm4;vxorps %xmm5,%xmm5,%xmm5;vxorps %xmm6,%xmm6,%xmm6\n"
"vxorps %xmm7,%xmm7,%xmm7;vxorps %xmm8,%xmm8,%xmm8;vxorps %xmm9,%xmm9,%xmm9;.p2align 5;.Lprojections:;vmovups 0(%rdi,%rax),%ymm10;vmovups 0(%rsi,%r8),%ymm12;vmovups 32(%rdi,%rax),%ymm11\n"
"vmovups 1024(%rsi,%r8),%ymm13;vmulps %ymm10,%ymm11,%ymm0;vfmadd231ps %ymm12,%ymm13,%ymm4;vpslld $1,%ymm10,%ymm10;vpslld $1,%ymm12,%ymm12;vpslld $1,%ymm11,%ymm11;vpslld $1,%ymm13,%ymm13;vpmaxud %ymm10,%ymm11,%ymm14\n"
"vpmaxud %ymm12,%ymm13,%ymm15;vpmaxud %ymm14,%ymm8,%ymm8;vpmaxud %ymm15,%ymm9,%ymm9;vmovups 128(%rdi,%rax),%ymm10;vmovups 32(%rsi,%r8),%ymm12;vmovups 160(%rdi,%rax),%ymm11;vmovups 1056(%rsi,%r8),%ymm13;vmulps %ymm10,%ymm11,%ymm1\n"
"vfmadd231ps %ymm12,%ymm13,%ymm5;vpslld $1,%ymm10,%ymm10;vpslld $1,%ymm12,%ymm12;vpslld $1,%ymm11,%ymm11;vpslld $1,%ymm13,%ymm13;vpmaxud %ymm10,%ymm11,%ymm14;vpmaxud %ymm12,%ymm13,%ymm15;vpmaxud %ymm14,%ymm8,%ymm8\n"
"vpmaxud %ymm15,%ymm9,%ymm9;vmovups 256(%rdi,%rax),%ymm10;vmovups 64(%rsi,%r8),%ymm12;vmovups 288(%rdi,%rax),%ymm11;vmovups 1088(%rsi,%r8),%ymm13;vmulps %ymm10,%ymm11,%ymm2;vfmadd231ps %ymm12,%ymm13,%ymm6;vpslld $1,%ymm10,%ymm10\n"
"vpslld $1,%ymm12,%ymm12;vpslld $1,%ymm11,%ymm11;vpslld $1,%ymm13,%ymm13;vpmaxud %ymm10,%ymm11,%ymm14;vpmaxud %ymm12,%ymm13,%ymm15;vpmaxud %ymm14,%ymm8,%ymm8;vpmaxud %ymm15,%ymm9,%ymm9;vmovups 384(%rdi,%rax),%ymm10\n"
"vmovups 96(%rsi,%r8),%ymm12;vmovups 416(%rdi,%rax),%ymm11;vmovups 1120(%rsi,%r8),%ymm13;vmulps %ymm10,%ymm11,%ymm3;vfmadd231ps %ymm12,%ymm13,%ymm7;vpslld $1,%ymm10,%ymm10;vpslld $1,%ymm12,%ymm12;vpslld $1,%ymm11,%ymm11\n"
"vpslld $1,%ymm13,%ymm13;vpmaxud %ymm10,%ymm11,%ymm14;vpmaxud %ymm12,%ymm13,%ymm15;vpmaxud %ymm14,%ymm8,%ymm8;vpmaxud %ymm15,%ymm9,%ymm9;vshufps $0x88,%ymm1,%ymm0,%ymm14;vshufps $0xdd,%ymm1,%ymm0,%ymm15;vaddps %ymm14,%ymm15,%ymm10\n"
"vshufps $0x88,%ymm3,%ymm2,%ymm14;vshufps $0xdd,%ymm3,%ymm2,%ymm15;vaddps %ymm14,%ymm15,%ymm11;vshufps $0x88,%ymm11,%ymm10,%ymm14;vshufps $0xdd,%ymm11,%ymm10,%ymm15;vaddps %ymm14,%ymm15,%ymm12;vextractf128 $1,%ymm12,%xmm13;vaddps %xmm12,%xmm13,%xmm12\n"
"vmovups %xmm12,128(%rcx,%r9);addq $16,%r9;addq $512,%rax;addq $128,%r8;cmpl $4096,%eax;jne .Lprojections;vpsrld $1,%ymm8,%ymm8;vpsrld $1,%ymm9,%ymm9\n"
"vpsubd %ymm9,%ymm8,%ymm10;vpaddd .Lbias(%rip),%ymm10,%ymm10;vpsubd .Lbase(%rip),%ymm8,%ymm13;vpsrld $5,%ymm13,%ymm13;vpor %ymm13,%ymm10,%ymm10;vptest .Lmask(%rip),%ymm10;vmovups %ymm4,(%rcx);vmovups %ymm5,32(%rcx)\n"
"vmovups %ymm6,64(%rcx);vmovups %ymm7,96(%rcx);vmovaps %ymm5,%ymm12;vmovaps %ymm6,%ymm8;vmovaps %ymm7,%ymm11;v1 968;v0 1000;v4 992\n"
"v5 960;vbroadcastsd 248(%rcx),%ymm7;u100;jnz .Lwide;p1d 0;vmovshdup %ymm7,%ymm3;{vex3} vmovsldup %ymm7,%ymm7;c5f 31\n"
"{vex3} vsubps %ymm7,%ymm3,%ymm3;nc79;{vex3} vsubps %ymm5,%ymm4,%ymm4;c5e 32;n87a;{vex3} vaddps 0(%rcx),%ymm7,%ymm8;n83c;nb7b\n"
"c17 0;ofd8;nd0d;nf4f;ofdc;ne4f;p56 34;n93d\n"
"p55 35;oe79;n707;of7d;p17 3;p11 2;nb3f;na3e\n"
"o61a;z101;o57b;z646;o61e;z545;y3 64;v4 976\n"
"y6 65;z700;v7 1008;w438;o50f;y0 67;w70f;w469\n"
"w40b;y0 71;w73c;v5 961;v3 969;w76d;y6 66;w46a\n"
"v4 1009;w76e;r7 69;v6 977;w47d;w679;r7 68;v1 993\n"
"w60b;u511;w40f;y2 70;w42e;p30 7;w678;w47c\n"
"p54 36;z417;w62a;p32 4;v6 1001;o428;{vex3} vsubps %ymm3,%ymm6,%ymm4;n242\n"
"o72c;c32 4;c37 5;n743;c56 36;o629;z616;n242\n"
"o62d;c52 37;c56 38;o27a;n044;v5 978;n217;y2 72\n"
"z611;o73e;y7 74;y3 73;o60b;v0 994;v6 1010;o14f\n"
"w62c;v4 979;w63d;w528;y1 78;v2 1011;w67e;w539\n"
"y3 79;w57a;r7 75;w57b;w41a;w67f;y6 77;v5 962\n"
"y7 76;w478;w23f;w27c;w469;v7 970;w43b;p53 40\n"
"u500;w26d;c76 8;w21e;p71 8;v4 1002;o318;z303\n"
"c52 40;u744;o269;z141;o31c;c71 9;p53 42;o31a\n"
"c77 10;z141;p55 43;z303;z646;o31e;n203;v1 980\n"
"o57b;o36d;v3 963;y6 81;y2 83;n744;z500;r7 80\n"
"v5 1012;o04f;w178;y0 82;w169;w56d;v6 1013;w52f\n"
"w57c;w10a;r4 84;w12b;r1 87;w61f;v2 981;w21b\n"
"w64c;v7 971;w50e;c71 11;p30 44;r5 85;w248;y4 86\n"
"w64e;w259;w24a;v2 995;u322;v4 1003;u744;w65d\n"
"o018;p36 45;z145;c71 12;o619;z141;z626;o61d\n"
"p76 15;p31 46;z020;o05c;p33 47;o36b;z323;c77 13\n"
"r0 88;z122;n646;z745;o25e;v2 1014;r5 89;r4 94\n"
"o36f;r6 90;v3 1015;o17a;v1 982;w159;w26e;w20c\n"
"r7 91;w17b;w108;y0 92;w34e;w16a;w25d;r6 93\n"
"w36d;y5 95;w27f;w30c;v7 983;w769;w708;w74a\n"
"subq %rdi,%rdx;movq %rcx,%r8;w75b;w35f;addq $3840,%rdi;movl $112,%r9d;jmp 1f;.org challenge_gemm+3554,0x90\n"
"1:;v3 44;v0 36;v1 4;v2 12;u104;p15 48;z546\n"
"p27 16;o578;u230;z705;o65c;p23 17;p17 49;o739\n"
"z746;z305;o65d;p23 18;p17 51;p15 50;p26 19;z741\n"
"z602;z544;o53a;o76b;y5 98;y7 96;z306;v0 56\n"
"o12f;w05e;v3 24;y2 99;y1 97;w378;w07c;v7 57\n"
"o46e;w01d;w32b;w35a;w319;w02f;y0 102;v1 25\n"
"v2 5;y4 100;w74c;w148;y5 101;w75d;w159;w70e\n"
"w10a;v6 37;y3 103;w13b;w73f;p23 52;v5 13;v4 45\n"
"u261;u540;p57 20;o378;z704;z316;o64c;p26 53\n"
"p54 21;z617;z403;o73d;o649;p57 22;z704;p26 55\n"
"p23 54;p52 23;o37a;o62b;z617;z200;y6 104;y5 106\n"
"v2 58;z311;w25e;w26c;o70f;v0 26;y7 107;w068\n"
"y3 105;w23d;w05a;o14e;w039;v6 59;y5 108;v3 27\n"
"y4 110;w27f;w07b;y1 109;y2 111;w358;w65c;w34a\n"
"w319;w61d;w64e;w62f;w32b;v1 6;v6 38;u165\n"
"p13 56;v2 46;v7 14;u720;p74 24;o348;z406;z352\n"
"o26c;p13 57;p74 25;o349;z402;z356;o62d;p74 26\n"
"p12 58;o24a;z403;p76 27;p17 59;z604;o76b;z250\n"
"y2 112;y1 114;z756;v5 60;o64f;w52c;v7 28;o03e\n"
"w728;y4 113;y6 115;w71a;w76b;v0 61;w51e;w749\n"
"w54d;w56f;y3 118;v2 29;v1 39;y7 116;w07c;w278\n"
"y4 117;w04d;w249;w03e;v5 7;y6 119;w06f;u517\n"
"w23a;p54 60;v0 15;z471;v3 47;w26b;p02 28;o428\n"
"u033;z232;o12c;p56 61;p01 29;z674;z132;o619\n"
"o42d;p51 62;p56 63;p02 30;z675;z234;p00 31;o60b\n"
"z176;y7 120;o12a;y1 122;z032;v0 30;v3 62;o52f\n"
"o64e;y2 123;w078;w37c;y5 121;vbroadcastss 132(%r8,%r9),%ymm4;w35d;w059\n"
"y6 124;w32f;w31e;w02b;v7 31;w01a;vbroadcastss 128(%r8,%r9),%ymm2;y0 126\n"
"w768;v1 63;w16c;y6 125;y3 127;vmovups %ymm8,0(%rdi,%rdx);w769;vmovups %ymm9,32(%rdi,%rdx)\n"
"w10e;u245;w70a;w16d;v8 -32;w73b;vmovups %ymm12,128(%rdi,%rdx);v6 -64\n"
"p69 32;u684;v0 -56;w13f;vaddps 0(%r8),%ymm2,%ymm8;z941;vmovups %ymm10,64(%rdi,%rdx);v7 -24\n"
"z85c;u073;p0a 0;p67 33;o9a8;za39;o19c;vmovups %ymm14,192(%rdi,%rdx)\n"
"z741;vaddps 64(%r8),%ymm2,%ymm10;vaddps 32(%r8),%ymm2,%ymm9;vmovups %ymm13,160(%rdi,%rdx);p0e 1;z95d;o7e9;ze37\n"
"o17d;p01 2;p67 35;p00 3;za5e;vmovups %ymm15,224(%rdi,%rdx);vmovups %ymm11,96(%rdi,%rdx);p66 34\n"
"vaddps 96(%r8),%ymm2,%ymm11;z032;z133;zb5f;o70b;z747;v5 -16;y0 64\n"
"o61a;z641;y4 66;y6 70;w54e;o72f;w50c;y7 67\n"
"y2 65;o13e;v1 -48;w129;w14a;w108;w57f;w52d\n"
"v5 -47;y4 69;y0 68;w56a;v3 -15;y2 71;w508;w17b\n"
"v1 -63;w52b;w34d;w36e;w30c;v7 -55;w32f;w549\n"
"v6 -23;u760;p72 4;v3 -31;u134;p15 36;z546;z203\n"
"o528;o63c;p72 5;p15 37;o529;z543;p16 38;z205\n"
"o35d;p75 7;p72 6;o62a;z647;p13 39;z206;y2 74\n"
"y1 72;o35b;z343;z500;v4 -14;v5 -46;w42e;o30f\n"
"w41c;y0 73;w518;w40d;w52a;y1 75;v3 -45;w51b\n"
"o76e;y6 79;w509;v2 -13;y5 76;w41f;y7 77;w358\n"
"y4 78;w379;w34a;w25c;w36b;w27d;w24e;v7 -54\n"
"v5 -30;w26f;v6 -22;v0 -62;p01 40;u053;z134;p75 8\n"
"o158;u766;z561;o41c;p74 9;z462;p01 41;z135\n"
"o52d;o149;p01 42;p04 43;p70 10;p72 11;o10a;o42b\n"
"z131;z267;z434;z060;v5 -12;y2 82;y6 80;o47f\n"
"v3 -44;w52e;y4 83;w368;w56c;y7 81;w57d;w34b\n"
"y6 85;w54f;w379;y7 86;o10e;v5 -11;w32a;y4 84\n"
"v0 -43;y1 87;w01b;w56d;w51f;w57e;w54c;w069\n"
"v2 -61;w07a;w048;v3 -29;v5 -21;v1 -53;u230;u153\n"
"p26 44;p17 12;o678;z605;z736;o56c;p16 13;p27 45\n"
"z635;o769;p24 46;z706;o65d;p17 15;p15 14;p26 47\n"
"z401;z602;z730;o67b;o45a;z535;y3 90;v7 -42\n"
"y6 88;v4 -10;w43e;o20f;w46c;w768;y0 91;y6 93\n"
"y2 89;w73a;o15e;w40f;w70b;w729;w42d;y0 92\n"
"v3 -41;y2 94;v4 -9;w369;w308;w40c;w46d;y7 95\n"
"w47f;w37b;w32a;w42e;subq $256,%rdi;subq $8,%r9;{disp32} jns 1b;v0 12\n"
"v1 36;v2 4;p25 48;u214;v3 44;z546;p07 16;o578\n"
"u031;z715;o65c;p03 17;p27 49;z315;z746;o65d\n"
"o739;p03 18;p26 51;p27 50;z642;z745;p00 19;z314\n"
"o54e;o73a;z011;y5 101;v4 56;y7 98;o60b;o21f\n"
"v2 24;w27a;y3 96;y1 97;w43c;w219;w41d;y0 99\n"
"w20b;w40f;w47e;w238;y4 100;v3 57;w34c;v6 45\n"
"y1 102;v7 25;y0 103;w759;w30f;w748;w70b;v4 13\n"
"u460;w71a;w35d;w31e;v7 5;p71 53;v2 37;p45 20\n"
"u726;p73 52;o358;z502;z365;o52c;p43 21;o139\n"
"p75 55;p42 22;p77 54;p44 23;o72a;z161;z303;o13d\n"
"z401;o54b;z204;z563;y2 110;v5 26;y0 105;z766\n"
"v7 58;o64e;o31f;y1 104;y4 106;w54a;w509;y6 107\n"
"y3 108;w70d;v0 14;w74e;w71c;y4 109;w56b;w518\n"
"v1 59;w76f;w12e;v7 27;w72a;v5 46;w13c;w14d\n"
"y2 111;v6 6;w738;w12f;v1 38;p03 24;u055;w72b\n"
"p62 56;u611;o238;z212;z353;o23c;p03 25;p62 57\n"
"o239;w749;p04 26;z357;z212;p00 27;o27d;p63 59\n"
"z057;p62 58;o24a;z316;o67f;z455;y6 115;v4 29\n"
"z211;o30b;vbroadcastsd 240(%rdi),%ymm2;y7 114;vmovsldup %ymm2,%ymm0;o15e;y1 112;w06f\n"
"v3 28;w37a;w01c;w07e;y7 116;y5 113;w05d;w318\n"
"v0 47;y1 119;w359;y5 118;w41b;vmovshdup %ymm2,%ymm2;w36b;w478\n"
"v3 7;v6 15;w45a;w25e;w27c;v7 39;y5 117;w21f\n"
"p61 28;u600;w25d;p32 60;w459;u375;z257;z104\n"
"o74c;p34 61;o218;p67 30;p61 29;p32 62;p33 63;o419\n"
"z454;z101;o41d;o27a;p64 31;y1 126;z406;z700\n"
"z357;o76f;o34b;vbroadcastsd 120(%rdi),%ymm4;z252;vbroadcastsd 248(%rdi),%ymm7;o20e;vmovsldup %ymm4,%ymm0\n"
"vmovshdup %ymm4,%ymm2;vmovshdup %ymm7,%ymm5;y3 122;y6 123;w21a;vmovsldup %ymm7,%ymm7;w03a;y4 124\n"
"w248;w73e;w51e;vmovups %ymm14,192(%rdi,%rdx);ye 120;y3 127;w76f;w06b\n"
"y1 121;w7ec;w54c;vmovups %ymm10,64(%rdi,%rdx);w0e8;w23b;w71d;ya 125\n"
"vmovups %ymm11,96(%rdi,%rdx);w019;w53f;vmovups %ymm15,224(%rdi,%rdx);vmovups %ymm8,0(%rdi,%rdx);w5ad;w2a9;vmovups %ymm9,32(%rdi,%rdx)\n"
"vmovups %ymm13,160(%rdi,%rdx);vmovups %ymm12,128(%rdi,%rdx);vstmxcsr -4(%rsp);testb $9,-4(%rsp);jnz .Lscan;vzeroupper;ret;.Lscan:\n"
"xorl %eax,%eax;vpcmpeqd %ymm1,%ymm1,%ymm1;vpsrld $24,%ymm1,%ymm1;.Lcheck:;vmovups (%rcx,%rax),%ymm0;vpslld $1,%ymm0,%ymm0;vpsrld $24,%ymm0,%ymm0;vpcmpeqd %ymm1,%ymm0,%ymm0\n"
"vptest %ymm0,%ymm0;jnz .Lwide;addq $32,%rax;cmpl $4096,%eax;jne .Lcheck;vzeroupper;ret;.Lwide:\n"
"vzeroupper;movq %rcx,%rdx;movl $32,%ecx;movl $32,%r8d;movl $32,%r9d;jmp n32_fallback;.size challenge_gemm,.-challenge_gemm;.balign 32,0x90\n"
".Lbase: .fill 8,4,796917760;.Lbias: .fill 8,4,8388608;.Lmask: .fill 8,4,0xff000000\n"
);

__attribute__((used, noinline, optimize("Os,no-unroll-loops,no-associative-math")))
static void n32_fallback(const float *A, const float *B, float *C, int M, int N, int K)
#else
void challenge_gemm(const float *A, const float *B, float *C, int M, int N, int K)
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
                for (size_t t=0;t<nc;t++) C[(i+r)*N+j+t]=tg_narrow(h[r][t]);
        }
    }
}
