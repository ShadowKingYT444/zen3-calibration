/* SPDX-License-Identifier: MIT
 * Lexovian N=8 v68a_47261_g5: Derived from AutoPrize entry #47261 (Amaraaa123, 8_13, 112.290 WR);
 * adds 34 exact 0-byte-shift gap>=5 older-in-vvvv wXYd->wYXd FMA swaps across both entry paths.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this software
 * and associated documentation files (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge, publish, distribute,
 * sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * The above copyright notice and this permission notice shall be included in all copies or
 * substantial portions of the Software.
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
 */
// Single-thread row-major SGEMM for disjoint C and inputs A and B.
// Each 8 x 8 result uses eight products in two partial sums. Most
// adjacent coefficients share one broadcast. A shuffle realigns lanes.
// The relative addresses select an instruction schedule. Every schedule
// computes the same floating-point expressions. No state persists.
// Other dimensions use the direct loop. Assumes normal finite products
// and sums or zeros under the contest's fast-math options.
#include <stddef.h>
// Short names in the assembly below: wabc = vfmadd231ps, zabc = _3vmulps, yabc = _3vaddps, vabc = vfmadd132ps, kabc = vfmadd213ps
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
".macro _3vaddps r:vararg\n"
"{vex3} vaddps \\r\n"
".endm\n"
".macro _3vmulps r:vararg\n"
"{vex3} vmulps \\r\n"
".endm\n"
"_h _a,w,vfmadd231ps\n"
"_h _a,z,_3vmulps\n"
"_h _a,y,_3vaddps\n"
"_h _a,v,vfmadd132ps\n"
"_h _a,k,vfmadd213ps\n"
);
static __attribute__((noinline, used, cold)) void yj_direct(
 const float *A, const float *B, float *C, int M, int N, int K) {
 for (long i = 0; i < M; ++i)
 for (long j = 0; j < N; ++j) {
 float s = 0;
 for (long k = 0; k < K; ++k)
 s += A[i*K + k] * B[k*N + j];
 C[i*N + j] = s;
 }
}
__asm__(
".text;.p2align 12;.skip 2648,0x90;.Lyj_direct:;jmp yj_direct;.globl challenge_gemm;.type challenge_gemm,@function;challenge_gemm:;cmp $0x8,%r9d;jne .Lyj_direct;cmp $0x8,%ecx;jne .Lyj_direct\n"
"cmp $0x8,%r8d;jne .Lyj_direct;cmp %dl,%spl;jns .Lyj_971;vmovdqu 0x5c(%rsi),%ymm9;{vex3} vmovdqu 0x40(%rsi),%ymm10;{disp32} vblendps $0x55,0x44(%rsi),%ymm9,%ymm4\n"
"vpblendd $0xaa,0x60(%rsi),%ymm10,%ymm10;{disp32} vbroadcastsd 0x68(%rdi),%ymm7;vpbroadcastq 0x8(%rdi),%ymm8;vmulps %ymm4,%ymm8,%ymm3;z746;vpbroadcastq 0x28(%rdi),%ymm14;za77;z8af\n"
"{disp32} vpbroadcastq 0x48(%rdi),%ymm13;{disp32} {vex3} vmovups 0xe0(%rsi),%ymm0;z4d9;ze4b;zad2;zae5;{disp32} {vex3} vmovdqu 0xdc(%rsi),%ymm14;vpbroadcastq 0x18(%rdi),%ymm1\n"
"{disp32} vpblendd $0x55,0xc4(%rsi),%ymm14,%ymm14;{disp32} vbroadcastsd 0x78(%rdi),%ymm13;wed6;we13;{disp32} vblendps $0x55,0xc0(%rsi),%ymm0,%ymm0;wd07;w10f;vpbroadcastq 0x38(%rdi),%ymm1\n"
"vpbroadcastq 0x58(%rdi),%ymm8;w802;w8e9;w1eb;w105;{disp32} vmovdqu 0x20(%rsi),%ymm12;{disp32} vpbroadcastq 0x60(%rdi),%ymm13;{disp32} {vex3} vmovups 0x4(%rsi),%ymm1\n"
"{disp32} vblendps $0xaa,0x1c(%rsi),%ymm1,%ymm1;vbroadcastsd (%rdi),%ymm8;{disp32} vblendps $0x55,0x0(%rsi),%ymm12,%ymm12;wcd7;w8cf;w813;v16d;vbroadcastsd 0x20(%rdi),%ymm6;w6c5;v1b6\n"
"{disp32} vpbroadcastq 0x40(%rdi),%ymm11;wbc2;k91b;vbroadcastss 0x30(%rdi),%ymm8;{disp32} vfmadd231ps 0x80(%rsi),%ymm8,%ymm5;vbroadcastss 0x34(%rdi),%ymm8;{disp32} vmovdqu 0x80(%rsi),%ymm9\n"
"{disp32} vfmadd231ps 0xa0(%rsi),%ymm8,%ymm5;vpermilps $0xb1,%ymm6,%ymm6;{disp32} vpblendd $0xaa,0xa0(%rsi),%ymm9,%ymm9;{disp32} vmovups 0x84(%rsi),%ymm8;y656\n"
"{disp32} vblendps $0xaa,0x9c(%rsi),%ymm8,%ymm5;{vex3} vmovdqu %ymm6,0x20(%rdx);vpbroadcastq 0x10(%rdi),%ymm6;w653;vpermilps $0xb1,%ymm3,%ymm3;{disp32} vbroadcastsd 0x70(%rdi),%ymm8;w69f;w897\n"
"w85d;{disp32} vbroadcastsd 0xe8(%rdi),%ymm6;{disp32} vpbroadcastq 0x50(%rdi),%ymm8;yf3f;vpermilps $0xb1,%ymm13,%ymm13;w85b;yd7d;{disp32} vbroadcastsd 0xc8(%rdi),%ymm7\n"
"{disp32} {vex3} vmovdqu %ymm15,0x0(%rdx);z64f;vmulps %ymm6,%ymm10,%ymm6;{vex3} vmovups %ymm13,0x60(%rdx);za7d;w892;z743;{disp32} vpbroadcastq 0xa8(%rdi),%ymm7;za78;z747\n"
"{vex3} vpshufd $0xb1,%ymm11,%ymm11;vaddps %ymm2,%ymm11,%ymm2;{disp32} {vex3} vmovdqu %ymm2,0x40(%rdx);{disp32} vpbroadcastq 0x88(%rdi),%ymm2;{disp32} vbroadcastsd 0xf8(%rdi),%ymm11;z244;z2aa\n"
"wbef;{disp32} vbroadcastsd 0xd8(%rdi),%ymm2;w20d;w2e3;{disp32} vpbroadcastq 0xb8(%rdi),%ymm2;w2e7;v082;{disp32} vpbroadcastq 0x98(%rdi),%ymm8;w80a;w8e4;{disp32} vbroadcastsd 0xc0(%rdi),%ymm8\n"
"k60b;{disp32} vpbroadcastq 0xa0(%rdi),%ymm14;{disp32} vbroadcastsd 0xe0(%rdi),%ymm0;w01f;we17;w8cd;w813;k2ce;kbc0;{disp32} vbroadcastsd 0xd0(%rdi),%ymm11\n"
"{disp32} vpbroadcastq 0x80(%rdi),%ymm2;{disp32} vbroadcastsd 0xf0(%rdi),%ymm8;v241;w2ca;{disp32} vpbroadcastq 0xb0(%rdi),%ymm12;wb9d;wb53;w85f;wc57;v9ec;w890\n"
"{disp32} vbroadcastsd 0x90(%rdi),%ymm14;we9a;we51;{vex3} vpshufd $0xb1,%ymm15,%ymm15;imul $0x10,%r8d,%eax;lea (%rdx,%rax,1),%rax;yf00;vpermilps $0xb1,%ymm3,%ymm3;yd32\n"
"{disp32} {vex3} vmovups %ymm2,0xc0(%rdx);{disp32} {vex3} vmovups %ymm0,0x60(%rax);vpshufd $0xb1,%ymm1,%ymm13;yad5;{vex3} vpshufd $0xb1,%ymm7,%ymm9;yc9d\n"
"{disp32} {vex3} vmovdqu %ymm13,0x20(%rax);{disp8} vmovups %ymm5,0x0(%rax);vzeroupper;nop;ret;.skip 53,0x90;.Lyj_971:;vmovdqu 0x5c(%rsi),%ymm9;{vex3} vmovdqu 0x40(%rsi),%ymm10\n"
"{disp32} vblendps $0x55,0x44(%rsi),%ymm9,%ymm4;vpblendd $0xaa,0x60(%rsi),%ymm10,%ymm10;{disp32} vbroadcastsd 0xe8(%rdi),%ymm7;vpbroadcastq 0x8(%rdi),%ymm8;vmulps %ymm4,%ymm8,%ymm3;z746\n"
"vpbroadcastq 0x28(%rdi),%ymm14;za77;z8af;{disp32} vpbroadcastq 0xc8(%rdi),%ymm13;{disp32} {vex3} vmovups 0xe0(%rsi),%ymm0;z4d9;ze4b;zad2;zae5;{disp32} {vex3} vmovdqu 0xdc(%rsi),%ymm14\n"
"vpbroadcastq 0x18(%rdi),%ymm1;{disp32} vpblendd $0x55,0xc4(%rsi),%ymm14,%ymm14;{disp32} vbroadcastsd 0xf8(%rdi),%ymm13;wed6;we13;{disp32} vblendps $0x55,0xc0(%rsi),%ymm0,%ymm0;wd07;w10f\n"
"vpbroadcastq 0x38(%rdi),%ymm1;{disp32} vpbroadcastq 0xd8(%rdi),%ymm8;w802;w8e9;w1eb;w105;{disp32} vmovdqu 0x20(%rsi),%ymm12;{disp32} vpbroadcastq 0xe0(%rdi),%ymm13\n"
"{disp32} {vex3} vmovups 0x4(%rsi),%ymm1;{disp32} vblendps $0xaa,0x1c(%rsi),%ymm1,%ymm1;vbroadcastsd (%rdi),%ymm8;{disp32} vblendps $0x55,0x0(%rsi),%ymm12,%ymm12;wcd7;w8cf;w813;v16d\n"
"vbroadcastsd 0x20(%rdi),%ymm6;w6c5;v1b6;{disp32} vpbroadcastq 0xc0(%rdi),%ymm11;wbc2;k91b;vbroadcastss 0x30(%rdi),%ymm8;{disp32} vfmadd231ps 0x80(%rsi),%ymm8,%ymm5\n"
"vbroadcastss 0x34(%rdi),%ymm8;{disp32} vmovdqu 0x80(%rsi),%ymm9;{disp32} vfmadd231ps 0xa0(%rsi),%ymm8,%ymm5;vpermilps $0xb1,%ymm6,%ymm6;{disp32} vpblendd $0xaa,0xa0(%rsi),%ymm9,%ymm9\n"
"{disp32} vmovups 0x84(%rsi),%ymm8;y656;{disp32} vblendps $0xaa,0x9c(%rsi),%ymm8,%ymm5;{vex3} vmovdqu %ymm6,0x20(%rdx);vpbroadcastq 0x10(%rdi),%ymm6;w653;vpermilps $0xb1,%ymm3,%ymm3\n"
"{disp32} vbroadcastsd 0xf0(%rdi),%ymm8;w69f;w897;w85d;{disp32} vbroadcastsd 0x68(%rdi),%ymm6;{disp32} vpbroadcastq 0xd0(%rdi),%ymm8;yf3f;vpermilps $0xb1,%ymm13,%ymm13;w85b;yd7d\n"
"{disp32} vbroadcastsd 0x88(%rdi),%ymm7;{disp32} {vex3} vmovdqu %ymm15,0x0(%rdx);z64f;vmulps %ymm6,%ymm10,%ymm6;{disp32} {vex3} vmovups %ymm13,0xe0(%rdx);za7d;w892;z743\n"
"{disp32} vpbroadcastq 0xa8(%rdi),%ymm7;za78;z747;{vex3} vpshufd $0xb1,%ymm11,%ymm11;vaddps %ymm2,%ymm11,%ymm2;{disp32} {vex3} vmovdqu %ymm2,0xc0(%rdx);{disp32} vpbroadcastq 0x48(%rdi),%ymm2\n"
"vbroadcastsd 0x78(%rdi),%ymm11;z244;z2aa;wbef;{disp32} vbroadcastsd 0x98(%rdi),%ymm2;w20d;w2e3;{disp32} vpbroadcastq 0xb8(%rdi),%ymm2;w2e7;v082;vpbroadcastq 0x58(%rdi),%ymm8;w80a;w8e4\n"
"{disp32} vbroadcastsd 0x80(%rdi),%ymm8;k60b;{disp32} vpbroadcastq 0xa0(%rdi),%ymm14;vbroadcastsd 0x60(%rdi),%ymm0;w01f;we17;w8cd;w813;k2ce;kbc0;{disp32} vbroadcastsd 0x90(%rdi),%ymm11\n"
"{disp32} vpbroadcastq 0x40(%rdi),%ymm2;vbroadcastsd 0x70(%rdi),%ymm8;v241;w2ca;{disp32} vpbroadcastq 0xb0(%rdi),%ymm12;wb9d;wb53;w85f;wc57;v9ec;w890;{disp32} vbroadcastsd 0x50(%rdi),%ymm14\n"
"we9a;we51;{vex3} vpshufd $0xb1,%ymm15,%ymm15;imul $0x10,%r8d,%eax;lea (%rdx,%rax,1),%rax;yf00;vpermilps $0xb1,%ymm3,%ymm3;yd32;{disp32} {vex3} vmovups %ymm2,0x80(%rdx)\n"
"{disp32} {vex3} vmovups %ymm0,-0x20(%rax);vpshufd $0xb1,%ymm1,%ymm13;yad5;{vex3} vpshufd $0xb1,%ymm7,%ymm9;yc9d;{disp32} {vex3} vmovdqu %ymm13,0x20(%rax);vmovups %ymm5,-0x40(%rax);vzeroupper\n"
"nop;ret;.size challenge_gemm,.-challenge_gemm\n"
);
/*r844*/