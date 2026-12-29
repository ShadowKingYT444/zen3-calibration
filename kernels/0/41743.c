/* Terry-Ding #40749 (MIT). Four independently checked-input 48 sections. See inherited credits below. */
/* Terry-Ding MIT #40576. Merge independent vector loads and arithmetic, retaining each check and complete FP64 retry. */
/* Terry-Ding MIT #35755 #35158 #35108 #34802 #34309 on isultanov #34087. Interleave checked partial stores.
 * C-relative panels and dispatch and 7 placement after SohaibAli9 #34898 (MIT). Rectangle registers after Violet_Turner #34540 via #34898 (MIT). */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__ELF__)
/* isultanov (v29): Lexovian #33852 (112.718 @ jit=1.51%, MIT, on SohaibAli9 #33727 w040) + likely square dispatch hint (<=65536B). */
/* WERR Zen 3 Milan N=0 v113b: zero-mul bit-packed dispatch + direct tail-calls (45^3/100^3/rect) on #33727 SohaibAli9 (112.859 @ 1.33%, MIT). */
/* n0_general_w4, by SohaibAli9 (MIT, Copyright (c) 2026 SohaibAli9), 2026-12-27. */
/* n0_general_v2, by SohaibAli9 (MIT), 2026-12-27. */
/* n0_general_v1. Derived from autoprize entry #31473 by saatvik-viniak (MIT), itself from #30463 by kamenlevi and #28123, #26336 by tcb_dna; all notices follow.
 * Changes by SohaibAli9, 2026-12-27 (MIT, Copyright (c) 2026 SohaibAli9):
 * The 50 cubed and 128x16x128 tiles are our own, in instruction orders found by timing search, from our N = 128 kernel: #16920 and #16887 by Lexovian,
 * #13816, #8776 and #7467 by apullin, #14361, #12473 and #3541 by tcb_dna, #3119 by tugay, #2589 and #3033 by saatvik-viniak (all MIT). */
/* Derived from autoprize entry #30463 by kamenlevi; changes by saatvik-viniak: pair-sum guards on every paired-step path (exact fallback; pair sums above 2^6 also fall back), the 8-sample power-of-2 prescaling removed, the 23-cubed pair-sum test moved to the tail of its tile code. */
/* Changes by kamenlevi, December 2026: the 45 and 63 cubed tiles and packing strips in new instruction orders. Direct source: autoprize #28123 by tcb_dna, MIT; credits follow. 23 cubed: new, 4 pairs of steps as (a+b')(a'+b), tiles of 3 rows by 3 vectors after a first tile that packs B. 7 cubed: new, two steps to one 8-byte broadcast, at the entry itself. 50 cubed: new packing strip. 31 cubed: packed strip at a fixed distance from C. */
/* n0-shape-paths-82: autoprize #27188 by saatvik-viniak with changes by tcb_dna, 2026-12-24 (MIT). Its tiles, its order and places of the code; new here:
 * 63 cubed: its looped 4 by 16 tile of 45 cubed extended to 4 * 15 + 3 depth steps and written out without the loop, with a packing strip for 3 first rows.
 * 31 and 50 cubed: only the row sums that are used, four rows added up by unpack and shuffle (the latter as #27305 by doofzijing, MIT).
 * 100 cubed: exact row sums and the last columns 5 rows at a time, as #27165 by karnati praveen (MIT).
 * 45, 50, 63 and 100 cubed, 16x128x128: packed block at the first of 8 places whose address bits differ from those of A, B and C;
 * tried from the first to the last at 45 cubed and from the last to the first at the others.
 * Row and column sums of 63 cubed, 48x48x100 and 128x16x128, row sums of 45 cubed and column sums of 50 and 100 cubed in that block too.
 * 31 cubed (rows 3 to 30), 63 cubed, 48x48x100: another order of the instructions in the tile.
 * 13 cubed asked for directly, the other cubes through the table. */
/* Derived from autoprize entry #26336 by tcb_dna; changes by saatvik-viniak: its 50 cubed tile and packing strip unchanged but at another code address, looped 4x16 tile for 45 cubed, 100 cubed with B packed in tile order, 16x128x128 with the tile of #26133 by SohaibAli9, 48x48x100 with streaming stores when C is aligned (all as in our #26526); 128x16x128 with the tile of our #26250 at another code address and the column sums of #26769 by isultanov; 15 cubed with the tile of #26717 by doofzijing; 13 cubed first tile in a searched instruction order. */
/* paired-steps-shapes-42: single precision C = A * B for the General shapes, for Zen 3. tcb_dna, 2026-12-23.
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 tcb_dna and the AutoPrize contributors named here.
 * Two direct depth steps and one pair (a1+b2)(a2+b1) per group, order of the 2 by 32 tile and layout of the packed B: from the N128 kernel
 * autoprize #13816 by apullin with changes by tcb_dna, #16887 by Lexovian and #24930 by SohaibAli9 (MIT). Tiles for 7, 13, 15 and 23 cubed: tcb_dna.
 * B read in place at 48x48x100 and 128x16x128, sums of A 16 rows at a time, jumps between groups, order of the direct 2 by 32 tile: from #26112 by SohaibAli9 (MIT).
 * Rows 5, 5, 5 at 15 cubed: as #26153 by Lexovian (MIT).
 * Packing, first rows and column sums in one pass at 31, 45, 50 and 63 cubed, panels of 16 columns at 48x48x100 and 50 cubed: ideas from #26208 by saatvik-viniak and #26133 by SohaibAli9 (MIT).
 * 50 and 100 cubed: the complete paths of #26239 by saatvik-viniak (MIT), also in #26286 by Lexovian (MIT); credits there.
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
SOFTWARE. */
#include<immintrin.h>
#include<stdint.h>
#define Za ";.endm;.macro "
#define Zb "00(%rsi,%r8,1),%ym"
#define Zc "r10d;je 9f;cmp $4,%r10d;je 7f;VG 8,2,-32,cx,SI,-512;jmp 9f;7:;VG 8,2,-32,cx,SN,-512;9:;dec %r10d;.byte 1"
#define Zd "vblendps $204,%ymm"
#define Ze ".p2align 12;.skip "
#define Zf ";vbroadcastss "
#define Zg "vblendps $"
#define Zh "\n.p2align"
#define Zi ";.endif;.e"
#define Zj "vbroadcast"
#define Zk "(%r8),%ymm"
#define Zl "vaddps %ym"
#define Zm "byte 15,133;.long "
#define Zn "G1dK1J01ZD17T0Jb0mrR0V"
#define Zo "refetcht0 "
#define Zp "%ymm8,%ymm"
#define Zq "vshufps $78,%y"
#define Zr "ymm12,%ymm"
#define Zs "(%rcx),%ym"
#define Zt "vmovups %y"
#define Zu ";vmovups 3"
#define Zv "(%rsi),%ym"
#define Zw "vpermilps "
#define Zx ",%ymm0,%ym"
#define Zy "%ymm4,%ymm"
#define Zz "ymm13,%ymm"
#define ZA "ymm10,%ymm"
#define ZB "madd231ps "
#define ZC "%ymm1,%ymm"
#define ZD "(%r9),%ymm"
#define ZE "u06i1ZS0My0LuR"
#define ZF "Z \\BB,\\ZZ;.if ok"
#define ZG "80Jz1NC10L0JvQ"
#define ZH "eII0IrGI40;VT 0,-64,cx;kQ "
#define ZI "-96,11;kQ "
#define ZJ "%ymm9,%ymm"
#define ZK "%ymm2,%ymm"
#define ZL "ymm\\DD;.endif"
#define ZM "ymm11,%ymm"
#define ZN ";.if s==\\NN;v"
#define ZO ",%rdi;add "
#define ZP "%ymm\\a,%ymm\\"
#define ZQ "vperm2f128 $33,%ym"
#define ZR "ymm14,%ymm"
#define ZS "function\n"
#define ZT ".irp i,0,1,2,3,4,5,6,7"
#define ZU "vtPAWO0D3SCTX18t1w.1hx0l7SETi1f.0VB1B.PCWWPDWe1gx0_FTEU2"
#define ZV "kK %.Lo,%(.Lx-.Lx/16*16),%(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly"
#define ZW "G15H1bC1W81dLR"
#define ZX "0(%rdx,%r8,1);"
#define ZY "if s==\\NN"
#define Ya "\ndec %eax"
#define Yb ";add $8,%r"
#define Yc ";.p2align "
#define Yd ",%ymm\\r;."
#define Ye ",%rdx;add "
#define Yf "m0Nn07W0Jv"
#define Yg "W10rm0mXQ7"
#define Yh "W05W0LmR4W"
#define Yi "O1IK1Y50ni"
#define Yj "81GK13DR6U"
#define Yk "1ig1.k0jR0wE1Vc1Cg"
#define Yl "(%rdi),%ym"
#define Ym "(%rdi),%r1"
#define Yn "t,15;hP 11,15,"
#define Yo "vmovaps %y"
#define Yp "r8;decq %r9;jnz 1b;popq %rbx;vzeroupper;"
#define Yq "kQ O8U08O2OAU18w2OCU28S3OEU38_33cP3tT;mo"
#define Yr "b-.-4;add $4096,%r8;add $32,%rdx;cmp $1,"
#define Ys ";vpmaxud %"
#define Yt ";vmovups 1"
#define Yu "(%rip),%ym"
#define Yv "(%rdx);kQ "
#define Yw "xmm3,%xmm2,%xm"
#define Yx "vpbroadcastd ."
#define Yy "j_1yw0lB1Ds1Sw"
#define Yz "G9rS1Z815002aR"
#define YA ";vmovups 7"
#define YB ";vfnmsub231ps "
#define YC "1j_1Ds0DJ0l3SE"
#define YD "0jJ0i30zN0y7TD"
#define YE ",%ecx;je g"
#define YF "(%r8);kQ 0Iid1"
#define YG "m\\AA,%ymm\\BB,%ym"
#define YH "kQ i0Tmi1Tui2Tmi3Tui4Tmi5Tui6Tmi"
#define YI ";pushq %rbx;addq $128,%rdi;leaq "
#define YJ ";Ssv3;s=s+1;.endr;"
#define YK "5,%ymm15;hP 12,15,"
#define YL "3003H43Y83pC34H3LL"
#define YM "1.k1ig1Ds0jR0wE1Cg"
#define YN "kQ 700;ret"
#define YO "\\RR;.endi"
#define YP ";vmovups 4"
#define YQ ";VG 0,12,-"
#define YR ",15;F 0,0,"
#define YS ",%rsi;mov "
#define YT " 6\n0:;kQ "
#define YU "vUSCTtTETtPAW0OBTt0R3P9W80"
#define YV "rdx\nSX SA,8,cx,-512;kQ V6"
#define YW "dd $1024,%r8;add $1024,%ra"
#define YX "WEU20ER0UVSFU2OEU20E30U70F"
#define YZ "52,%rdi;sub $3072,%rcx;add"
#define Xa "yw1j_0lB1SwbCT"
#define Xb "x;VT 14,928,cx"
#define Xc "v %r9,%r11;kQ "
#define Xd "jJ0i30y70zNTDT"
#define Xe "challenge_gemm"
#define Xf "\nVS 8,-32,cx,"
#define Xg "9d1uZ1xl09Q0jJ"
#define Xh "4-128(%r\\RR),"
#define Xi "0SI0R20h60iMP9"
#define Xj "0R20SI0iM0h6P9"
#define Xk "0DJ1ks1.o0D7PC"
#define Xl " BB,ZZ,RR,DD;K"
#define Ja _mm256_shuffle_ps
#define Jb _mm256_loadu_ps
#define Jc _mm256_fmadd_ps
#define Jd _mm256_zextps128_ps256
#define Je _mm256_add_ps
#define Jf _mm256_unpacklo_ps
#define Jg _mm_loadu_ps
#define Jh _mm256_setzero_ps
#define Ji _mm256_permute2f128_ps
#define Jj _mm256_mul_ps
#define Jk _mm256_storeu_ps
#define Jl _mm256_castpd_ps
#define Jn always_inline
#define U1 _Pragma("GCC unroll 1")
#define U2 _Pragma("GCC unroll 2")
#define U3 _Pragma("GCC unroll 3")
#define U4 _Pragma("GCC unroll 4")
#define U6 _Pragma("GCC unroll 6")
#define U8 _Pragma("GCC unroll 8")
#define Fn _mm256_fnmadd_ps
#define La _mm256_load_ps
#define Sa _mm256_store_ps
typedef const float CF;typedef __m256i VI;typedef __m256 V;typedef long L;typedef signed char G;
#define AI __attribute__((Jn))static inline
#define NI __attribute__((noinline,noclone,no_reorder,aligned(64)))static
#define NG(n) __asm__(".p2align 12;.skip " #n);NI
#define GA CF*a,CF*b,float*c
#define PSBIAS 0x31800000u
#define PSMIN (0x3d800000u-PSBIAS)
#define PSMAX (0x42800000u-PSBIAS)
#define GZ _mm256_setzero_si256()


#define GU(x,h,M,N,K,r) if(__builtin_expect(!gk_(x,h,K)||(r)||hp_(a,b,M,N,K),0)){if(M==48||M==16||M==128)_mm_sfence();fl(a,b,c,M,N,K);}
#define GD(x,h,M,N,K) GU(x,h,M,N,K,0)
#define GX(x,h,M,N,K,p) GU(x,h,M,N,K,!_mm256_testz_si256(_mm256_castps_si256(La(P+p)),_mm256_set1_epi32(0x60000000))||QT(La(P+p+(M==48?8:-8))))
AI VI gm_(VI m,CF*p){return _mm256_max_epu32(m,_mm256_sub_epi32(_mm256_and_si256(_mm256_set1_epi32(0x7fffffff),_mm256_loadu_si256((const VI*)p)),_mm256_set1_epi32(PSBIAS)));}
AI VI gd_(VI m,CF*p,int n){VI q=GZ;int i=0;for(;i<n-16;i+=16){m=gm_(m,p+i);q=gm_(q,p+i+8);}for(;i<n-8;i+=8)m=gm_(m,p+i);return _mm256_max_epu32(gm_(m,p+n-8),q);}
AI int gk_(VI x,VI e,int k){VI t=_mm256_max_epu32(_mm256_unpacklo_epi32(x,e),_mm256_unpackhi_epi32(x,e));__m128i v=_mm_max_epu32(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));
v=_mm_max_epu32(v,_mm_shuffle_epi32(v,78));uint64_t w=_mm_cvtsi128_si64(v);uint32_t X=w,E=w>>32;uint32_t T=0x41180000u-PSBIAS;return X-E+0x03000000u<=0x06000000u&&X-PSMIN<(k>=63?T:PSMAX)-PSMIN&&(k<63||E<T);}
__attribute__((noinline,noclone,no_reorder,section(".text.unlikely")))static void fl(CF*a,CF*b,float*c,L M,L N,L K);
/* ---- 50 and 100 cubed: complete paths of autoprize #26239 by saatvik-viniak (MIT; also in #26286 by Lexovian, MIT), derived from #26133 by SohaibAli9
 * (MIT); order of the 2 by 32 group: SohaibAli9, on #16920 by Lexovian, from #8776 and #7467 by apullin, #12473 and #3541 by tcb_dna, #3119 by tugay, #2589 and
 * #3033 by saatvik-viniak. Copyright (c) 2026 AutoPrize & Contributors (sgemm-claude, muatfan-Najm, CubeJerry, rpinho, zianyan). */
static float RW[73728]__attribute__((aligned(4096)));
/* pk: the packed block at the first (d < 0: last) of 8 places in RW whose address bits 15 to 24 (upper five xor lower five) differ from those of A, B and C; the first place if none does: tcb_dna */
AI unsigned hb(CF*p){size_t x=(size_t)p>>15;return 1u<<((x^x>>5)&31);}
AI float*pk(CF*a,long m,CF*b,long n,CF*c,long l,long d){unsigned h=hb(a)|hb(a+m-1)|hb(b)|hb(b+n-1)|hb(c)|hb(c+l-1);
if(m>8192)h|=hb(a+m/2);if(n>8192)h|=hb(b+n/2);if(l>8192)h|=hb(c+l/2);uintptr_t o=((uintptr_t)RW+32767)&-(uintptr_t)32768,p=d>0?o:o+229376;
U1 for(int k=0;k<8;k++,p+=4*d)if(!(h&hb((CF*)p)))return(float*)p;return(float*)o;}
#define HH(a,b)Je(Jf(a,b),_mm256_unpackhi_ps(a,b))
#define H2(a,b)Je(Ja(a,b,0x44),Ja(a,b,0xee))
#define XI1(R,a,x,K){V v[8];_Pragma("GCC unroll 8")for(int t=0;t<8;t++)v[t]=R((a)+t*(K));V p=H2(HH(v[0],v[1]),HH(v[2],v[3])),q=H2(HH(v[4],v[5]),HH(v[6],v[7]));V z_=Je(Ji(p,q,0x20),Ji(p,q,0x31));Jk(x,_mm256_xor_ps(z_,_mm256_set1_ps(-0.f)));}
static const VI m7_={-1,-1,-1,0xffffffff};
__asm__(".text;.p2align 12;.skip 320");
__asm__(".text\n"
".altmacro;.macro VO a,b;vorps "ZP"b,%ymm\\b"Za"VX x,y,b;vpsubd %ymm\\b,%ymm\\x,%ymm\\y"Za"VG a,b,d,R,q=,D=0;"Yx"Lqx"Yu"m\\b;.irp t,0,1,2,3,4,5,6,7;.if \\t<2;VX %(\\a+\\t),%(\\b+1+\\t),\\b;.else;VX %(\\a+\\t),%(\\b+3),\\b;VO %(\\b+3),%(\\b+1+\\t-\\t/2*2);.endif;.ifnb \\q;\\q %(\\a+\\t),\\R,\\D+32*\\t"Zi"ndr;VO %(\\b+2),%(\\b+1);VT %(\\b+1),\\d,\\R"Za"VT a,d,R;vorps \\d(%r\\R),"ZP"a;vmovdqa %ymm\\a,\\d(%r\\R)"Za"SN a,R,D;"Yo"mm\\a,\\D(%r\\R);vxorps "ZP"a,%ymm\\a"Za"SA a,R,D;vaddps \\D(%r\\R),"ZP"a"Za"SI a,R,D;SA \\a,\\R,\\D;SN \\a,\\R,\\D"Za"SX cmd,t,R,D;"ZT";\\cmd %(\\t+\\i),\\R,\\D+32*\\i;.endr"Za"VS u,d,r,t;"Yx"Lqx"Yu"m\\t;"ZT";VX %(\\u+\\i),%(\\u+\\i),\\t;.endr;.irp i,0,2,4,6;VO %(\\u+\\i+1),%(\\u+\\i);.endr;VO %(\\u+2),\\u;VO %(\\u+6),%(\\u+4);VO %(\\u+4),\\u;VT \\u,\\d,\\r"Za"KM GG,ZZ;kg=(\\GG)-(\\GG)/4*4;.if (\\GG)==24;kq=96+\\ZZ;.elseif \\ZZ<2;kq=(\\GG)/4*16+kg+kg/2*2+2*\\ZZ;.else;kq=(\\GG)/4*16+6+2*kg+\\ZZ;.endif"Za"KY ZZ,GG;kk=y\\ZZ\\()_\\GG-kb"Za"KZ BB,ZZ;g=s-(\\BB);ok=(g>=0)&(g<NG);.if SQ;kk=g*4+\\ZZ-kb;.if HG*(\\ZZ<2);.if g==NG-1;ok=0"Zi"ndif;.elseif ok;.if g<8*FB;kk=g/8*32+g-g/8*8+\\ZZ*8-kb;.else;KY \\ZZ,%g;ok=kk+kb>=0"Zi"ndif"Za"B BB,ZZ,VV,DD;K"ZF";vmovups kk*PS+32*\\VV"Zv"m\\DD;.endif"Za"A"Xl""ZF";.if SQ;KM %g,\\ZZ;kk=kq-kb;.endif"Zf"kk*"Xh"%"ZL""Za"AD"Xl""ZF";"Zj"sd kk*"Xh"%"ZL""Za"W BB,ZZ,DD,XX;K"ZF";"Zw"$0xb1,%ymm\\XX,%"ZL""Za"P BB,DD,XX,YY;KZ \\BB,0;.if ok;"Zl"m\\YY,%ymm\\XX,%"ZL""Za"F BB,ZZ,DD,XX,YY;K"ZF";vf"ZB"%ymm\\YY,%ymm\\XX,%"ZL""Za"U0 NN,DD,RR"ZN"movups \\DD"Zv"m"YO"f"Za"U1 NN,DD,GG,RR;."ZY""Zf"\\DD(%r\\GG),%ymm"YO"f"Za"U2 NN,AA,BB,CC"ZN"f"ZB"%ym"YG"m\\CC;.endif"Za"U3 NN,RR,DD;."ZY";"Zt"mm\\RR,\\DD(%rdx);.endif"Za"U4 NN,DD,RR"ZN"movups \\DD"Zs"m"YO"f"Za"U5 NN,DD,RR;."ZY""Zf"\\DD"Zk""YO"f"Za"U6 NN,AA,BB,CC;."ZY";"Zl""YG"m\\CC;.endif"Za"T NN,II:vararg;."ZY";\\II;.endif"Za"XQa RR,UU"Zf"\\RR*SA+4*i"Yl"m\\UU"Za"XQf AA,UU,XX;vf"ZB"%ymm\\XX,%ymm\\UU,%ymm\\AA"Za"XQz NN;vxorps %xmm\\NN,%xmm\\NN,%xmm\\NN"Za"XQs AA,OO,BB;"Zt"mm\\AA,\\OO(%\\BB)"Za"XRv ZZ,VV,XX,NN;vmovups i*SB+32*\\VV"Zv"m\\XX;.if \\ZZ<2;VO \\XX,15;.endif;"Yo"mm\\XX,x\\ZZ\\()_\\VV+128*(gg-gg/4*4)*4(%r8);r=0;.rept HR;XQf %(r*VR+\\VV),%(HR*VR+VR+r),\\XX;r=r+1;.endr;.if \\ZZ==1;vfn"ZB"x0_\\VV+128*(gg-gg/4*4)*4"Zk"\\XX,%ymm\\NN;.endif"Za"XRz ZZ;KM gg,\\ZZ;i=kq-ko;r=0;.rept HR;XQa %r,%(HR*VR+VR+r);r=r+1;.endr;v=0;.rept VR;XRv \\ZZ,%v,%(HR*VR+VR+HR),%(HR*VR+v);v=v+1;.endr"Za"XRe AA,BB;"Zl""YG"m\\BB"Za"DS NN,RR,DD;."ZY";SA \\RR,si,-10688+32*"YO"f;U3 \\NN,\\RR,\\DD"Za"Ssv3;F 1,0,7,9,10;DS 28,7,496;B 0,2,-8,14;B 0,2,-7,9;B 0,2,-6,13;A 0,2,10,12;B 0,2,-5,10;U4 25,96,9;F 0,2,0,9,11;DS 26,1,32;F 0,2,4,9,12;F 0,2,5,10,12;F 0,2,1,10,11;A 0,1,di,10;F 0,2,2,14,11;F 0,2,6,14,12;A 0,0,10,9;F 0,2,3,13,11;F 0,2,7,13,12;B 0,0,4,13;DS 25,3,96;A 0,0,di,11;B 0,1,1,12;P 0,15,10,13;DS 25,2,64;P 0,14,11,12;F 0,0,0,14,15;B 0,0,6,14;P 0,12,9,12;P 0,13,8,13;B 0,1,3"YR"4,12,13;P 0,13,10,14;P 0,12,11"YR"1,12,13;A 0,3,di,12;A 0,3,10,13;P 0,14,8,14;P 0,15,9"YR"5,15,14;B 0,3,-4,15;B 0,3,-3,14;F 0,3,2,14,12;F 0,3,6,14,13;F 0,3,3,15,12;F 0,3,7,15,13;U5 25,12,10;B 0,3,-2,14;B 0,3,-1,15;F 0,3,4,14,13;F 0,3,0,14,12;F 0,3,5,15,13;F 0,3,1,15,12;B 0,1,8,12;B 0,0,13,13;P 0,14,11,12;P 0,15,10,13;DS 24,0,0;F 0,0,2,14,15;P 0,14,9,12;B 0,0,14,12;B 0,1,11,15;P 0,13,8,13;DS 25,5,432;P 0,10,10,12;DS 24,4,400;P 0,11,11"YR"6,14,13;U5 24,8,13;F 0,0,3,11,10;U4 24,64,11;P 0,9,9,15;U4 24,32,14;DS 24,6,464;P 0,10,8,12;U4 24,0,8;A -1,1,10,8;A -1,2,di,11;.endm;HG=0;NG=25;FB=3;PS=128;PA=800;SQ=1;kb=0"Yc"6;sv3:"YI"400"Ym"0;vmovups 0"Zs"m8"Zu"2"Zs"m9;vmovups 64"Zs"m10;vmovups 96"Zs"m11"Zf"0"Zk"12;"Zl"m12,"Zp"0;"Zl"m12,"ZJ"1;"Zl"m12,%"ZA"2;"Zl"m12,%"ZM"3"Zf"4"Zk"12;"Zl"m12,"Zp"4;"Zl"m12,"ZJ"5;"Zl"m12,%"ZA"6;"Zl"m12,%"ZM"7"Yc"6;1:;s=-1;.rept 2"YJ"movl $5,%ebx"Yc"6;2:;.rept 4"YJ"addq $64,%rdi;addq $64,%r10;addq $2048,%rsi;cmp $3,%ebx;jne 9f"YQ"6176,si,SN,-6592;9:;decl %ebx;jnz 2b;kb=80;s=21;.rept 11"YJ"addq $480,%rdi;addq $480,%r10;addq $-10240,%rsi;VS 0,-32,si,12;"Zl"m13,"Zp"0;"Zl"m13,"ZJ"3;"Zl"m10,"Zp"4;"Zl"m13,%"ZM"2;"Zl"m10,%"ZR"5;"Zl"m13,%"ZR"1;"Zl"m10,"ZJ"7;"Zl"m10,%"ZM"6;addq $800,%rdx;addq $8,%"Yp"ret;PB=4;A2=0;SWD=0;MK=0;HR=2;VR=4;PS=128;SB=400;SA=400;x2_0=32;x2_1=96;x2_2=0;x2_3=64;x3_0=320;x3_1=352;x3_2=288;x3_3=256;x0_0=128;x1_0=160;x0_1=192;x1_1=224;x0_2=416;x1_2=384;x0_3=448;x1_3=480;sv4:;XQz 15;n=0;.rept HR*VR+VR;XQz %n;n=n+1;.endr;ko=0;movl $6,%eax"Yc"5;8:;gg=0;.rept 4;XRz 0;XRz 1;XRz 2;XRz 3;gg=gg+1;.endr;addq $16*SB,%rsi;addq $64,%rdi;addq $16*PS,%r8;cmp $4,%eax;jne 9f;VT 15,-6208,8"YQ"6176,8;XQz 15;9:;decl %eax;jnz 8b;gg=24;ko=96;XRz 0;XRz 1;XRz 2;XRz 3;n=0;.rept VR;XQs %(HR*VR+n),%(32*n),rcx;n=n+1;.endr;n=0;.rept HR*VR;XQs %n,%(n/VR*SB+(n-n/VR*VR)*32),rdx;n=n+1;.endr;VT 15,-12352,8;VS 0,-12320,8,12;ret\n"
);
extern void sv4(CF*a,CF*b,float*c,float*eta,float*d);
__asm__(".noaltmacro\n");
typedef void PF(CF*,CF*,float*,float*,L,float*);extern PF w50,f128n;extern void f5(CF*,float*,float*,V*);
extern void sv3(CF*a,CF*b,float*c,CF*eta,CF*xi,long n);
#define Z2(p)Jd(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(p))))
__asm__(".p2align 12;.skip 3072");
#define J2(a,b)_mm256_insertf128_ps(_mm256_castps128_ps256(a),b,1)
#define QT(t) !_mm256_testz_si256(_mm256_castps_si256(t),_mm256_set1_epi32(1<<30))
#define QR(x,y) _mm256_or_ps(x,y)
#define QG(i,x) v[(i)&3]=QR(v[(i)&3],x)
AI int hp_(CF*a,CF*b,int m,int n,int k){V v[4]={};
if(m==16)U2 for(int i=0;i<16;i++){U8 for(int t=0;t<8;t++)QG(t,Jb(a+128*i+8*t));}
return QT(QR(QR(v[0],v[1]),QR(v[2],v[3])));}
extern void f3(float*,CF*,float*,V*);
NI void g100_100_100(GA){float*P=pk(a,10000,b,10000,c,10000,-8192),*e=P+224,*x=P+512;V*D=(V*)(P+7168);CF*r=b+96;
#define L2(p,q)J2(Jg(p),Jg(q))
#define T4(a,b,c,d,o){V l=Jf(a,b),h=_mm256_unpackhi_ps(a,b),m=Jf(c,d),n=_mm256_unpackhi_ps(c,d);(o)[0]=Ja(l,m,68);(o)[1]=Ja(l,m,238);(o)[2]=Ja(h,n,68);(o)[3]=Ja(h,n,238);}
_Pragma("GCC unroll 12")for(int k=0;k<12;k++,r+=800)T4(L2(r,r+400),L2(r+100,r+500),L2(r+200,r+600),L2(r+300,r+700),D+4*k)
for(int k=0;k<4;k++)D[48+k]=_mm256_broadcast_ps((const __m128*)(r+k*100));
Sa(P+1024,Jh());Sa(P+1032,Jh());f3(x,a,c+96,D);
U3 for(int j=0;j<96;j+=32,e+=32){sv4(a,b+j,c+j,e,P+1040);sv3(a+200,P+1040,c+200+j,e,x+2,49);}GX(gd_(GZ,x,100),gd_(GZ,P+224,96),100,100,100,1032)}
__asm__(".p2align 12;.skip 832");
#define HP(q)_mm_loadh_pi(_mm_castpd_ps(_mm_load_sd((const double*)(r+(q)))),(const __m64*)(r+(q)+50))
NI void g50_50_50(GA){float*P=(RW+((((L)c+960)&4032)>>2));V*D=(V*)(P+256);CF*r=b+48;
U6 for(int k=0;k<6;k++,r+=400){V l=J2(HP(0),HP(200)),h=J2(HP(100),HP(300));D[2*k]=Ja(l,h,0x88);D[2*k+1]=Ja(l,h,0xdd);}
D[12]=Jl(_mm256_permute4x64_pd(_mm256_castps_pd(Jd(HP(0))),0x50));D[13]=_mm256_castsi256_ps(_mm256_setr_epi32(0,0,2,2,1,1,3,3));
Sa(P+488,Jh());f5(a,P+512,c+48,D);VI h=GZ;U3 for(int j=0;j<48;j+=16){w50(a,b+j,c+j,P+1040,32,P+512);h=gd_(h,P+496,16);}GU(gd_(GZ,P+512,50),h,50,50,50,QT(La(P+488)))}
__asm__(".p2align 12\n");
static __attribute__((used)) float W[6528]__attribute__((aligned(4096)));

extern PF w31;
#define HB(a,b)Je(Ja(a,b,0x4e),_mm256_blend_ps(a,b,0xcc))
AI void x31(CF*a,float*x,V*z){V v[4],p,q;U4 for(int t=0;t<4;t++,a+=31){V l=Jb(a),r=Jb(a+16),g=Jb(a+124),h=Jb(a+140),m=Jj(l,r),n=Jj(g,h);*z=QR(*z,QR(QR(l,r),QR(g,h)));v[t]=Je(Ji(m,n,0x21),_mm256_blend_ps(m,n,0xf0));}
p=HB(v[0],v[1]);q=HB(v[2],v[3]);Jk(x,_mm256_xor_ps(Je(Ja(p,q,0x88),Ja(p,q,0xdd)),_mm256_set1_ps(-0.f)));}
NG(512) void g31_31_31(GA){float*w=W+(((L)c+3520&4032)>>2),*x=w+1088;V rb=Jh();x31(a,x,&rb);x31(a+248,x+8,&rb);x31(a+496,x+16,&rb);x31(a+713,x+23,&rb);Sa(x-24,rb);
w31(a,b,c,w,32,x);VI h=gd_(GZ,x-16,16);w31(a,b+16,c+16,w,28,x);h=gd_(h,x-16,16);GU(gd_(GZ,x,31),h,31,31,31,QT(La(x-24)))}
extern void t63x(CF*a,CF*bp,float*c,CF*eta,CF*xi,long n);extern V sw63(CF*a,CF*b,float*c,float*eta,float*d);
AI V rr63(CF*a,V*z){V l=Jb(a),r=Jb(a+15),u=Jb(a+8),v=Jb(a+23),t=_mm256_castsi256_ps(m7_);*z=QR(*z,QR(QR(l,r),_mm256_and_ps(QR(u,v),t)));return Jc(l,r,Jj(_mm256_and_ps(u,t),v));}
#define rq63(p) rr63(p,&rb)
NG(2304) void d51d63_63_63(GA){V rb=Jh();float*P=pk(a,3969,b,3969,c,3969,-8192);for(L i=3;i<63;i+=8){if(i>55)i=55;XI1(rq63,a+i*63,P+64+i,63)}
float*e=P+224;U4 for(L j=0;j<63;j+=16,e+=16){if(j>47)j=47;rb=QR(rb,sw63(a,b+j,c+j,e,P+1040));t63x(a+189,P+1040,c+189+j,e,P+64+3,15);}GU(gd_(GZ,P+67,60),gd_(GZ,P+224,64),63,63,63,QT(rb))}
__asm__(".p2align 12;.skip 896");
/* Terry-Ding, MIT. Six-group 48 sections, bounded mixed products and direct recovery. */
extern void t48(CF*,CF*,float*,CF*,CF*,float*);
#pragma GCC push_options
#pragma GCC optimize("no-fast-math","fp-contract=off")
AI double d48x(CF*p){unsigned x;__builtin_memcpy(&x,p,4);unsigned m=x&0x7fffffff;
return m>=0x800000?(double)*p:(x>>31?-(double)m:(double)m)*0x1p-149;}
__attribute__((cold,noinline,no_reorder))static void d48(GA){
VI q=GZ,t=_mm256_set1_epi32((int)0x88f40000u);
for(int k=0;k<4800;k+=8){VI x=_mm256_castps_si256(Jb(a+k)),y=_mm256_castps_si256(Jb(b+k));q=_mm256_max_epu32(q,_mm256_max_epu32(_mm256_add_epi32(x,x),_mm256_add_epi32(y,y)));}
q=_mm256_xor_si256(t,_mm256_max_epu32(t,q));
if((_mm_getcsr()&0x6000)||!_mm256_testz_si256(q,q)){
for(int i=0;i<48;i++)for(int j=0;j<48;j++){double v=0;for(int k=0;k<100;k++)v+=d48x(a+100*i+k)*d48x(b+48*k+j);c[i*48+j]=v;}return;}
for(int i=0;i<48;i+=4)for(int j=0;j<48;j+=16){
V z[4][2]={};
U1 for(int h=0;h<3;h++){V y[4][2]={};
U4 for(int k=32*h;k<(h<2?32*h+32:100);k++){
V l=Jb(b+k*48+j),r=Jb(b+k*48+j+8);
U4 for(int g=0;g<4;g++){V v=_mm256_set1_ps(a[(i+g)*100+k]);y[g][0]=Jc(v,l,y[g][0]);y[g][1]=Jc(v,r,y[g][1]);}}
U4 for(int g=0;g<4;g++)U2 for(int f=0;f<2;f++)z[g][f]=h?Je(z[g][f],y[g][f]):y[g][f];}
U4 for(int g=0;g<4;g++)U2 for(int f=0;f<2;f++)Jk(c+(i+g)*48+j+8*f,z[g][f]);}}
AI V m48(V x){return _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(0x3f800000),_mm256_castps_si256(x)));}
AI V ra48(CF*a,V*z){V s=Jj(Jd(_mm_load_ss(a+96)),Jd(_mm_load_ss(a+97))),q=m48(Z2(a+96));
U3 for(int j=0;j<24;j+=8){V x=Jb(a+j),y=Jb(a+24+j);q=QR(q,QR(m48(x),m48(y)));s=Jc(x,y,s);}*z=QR(*z,q);return s;}
#define rs48(p) ra48(p,&rb)
NG(2048) void g48_48_100(GA){
unsigned mx=_mm_getcsr();
if(__builtin_expect((mx&0x6000)||QT(QR(Jb(a),Jb(b))),0))return d48(a,b,c);
if(mx&0x8040){V v=Jb(a+92);U6 for(int k=48;k<96;k+=8)v=_mm256_and_ps(v,Jb(a+k));
U8 for(int k=48;k<96;k++)v=_mm256_and_ps(v,Jb(b+48*k));
v=_mm256_and_ps(v,_mm256_and_ps(Jb(b+98*48),Jb(b+99*48)));
if(!_mm256_testc_si256(_mm256_castps_si256(v),_mm256_set1_epi32(0x30000000)))return d48(a,b,c);}
V rb=Jh();float*P=pk(a,4800,b,4800,c,2304,-8192);
U1 for(int i=0;i<48;i+=8)XI1(rs48,a+i*100,P+64+i,100)
float*e=P+224;
U1 for(int j=0;j<48;j+=16){
V z[4][2]={};
U1 for(int d=0;d<6;d++)U4 for(int g=0;g<4;g++)U2 for(int h=0;h<2;h++){
CF*r=b+(6*g+d)*48+j+8*h;V x=Jb(r),y=Jb(r+24*48);rb=QR(rb,QR(m48(x),m48(y)));z[g][h]=Fn(x,y,z[g][h]);}
U2 for(int h=0;h<2;h++){CF*r=b+96*48+j+8*h;V x=Jb(r),y=Jb(r+48);rb=QR(rb,QR(m48(x),m48(y)));z[3][h]=Fn(x,y,z[3][h]);Sa(e+j+8*h,Je(Je(z[0][h],z[1][h]),Je(z[2][h],z[3][h])));}}
if(__builtin_expect(QT(rb),0))return d48(a,b,c);
U1 for(int j=0;j<48;j+=16)t48(a,b+j,c+j,e+j,P+64,P+112);}
#pragma GCC pop_options
__asm__(".p2align 12;.skip 3072");
void g23(GA);
void g15_15_15(GA);
void g13_13_13(GA);
extern void t45x(CF*a,CF*bp,float*c,CF*eta,CF*xi,long n);
extern V sw45(CF*a,CF*b,float*c,float*eta,float*d);
/* 45 cubed. Rows 0..4: one packing strip that also forms the column sums; rows 5..44: one rolling tile of 4x16. The split 5 rows + 10 tiles is that of #26240/#26291 by tcb_dna (MIT). Group g of the packed B holds the steps g, g+11, g+22, g+33 of B (pairs (k,k+11)). */
/* -sum a[k]*a[k+11], k<11 */
AI V rr45(CF*a,V*z){V l=Jb(a),r=Jb(a+11),u=Jd(Jg(a+8)),v=Jd(_mm_maskload_ps(a+19,_mm_setr_epi32(-1,-1,-1,0)));*z=QR(*z,QR(QR(l,r),QR(u,v)));return Jc(u,v,Jj(l,r));}
#define rq45(p) rr45(p,&rb)
NG(2048) void d51d45_45_45(GA){V rb=Jh();float*P=(RW+((((L)c+2880)&4032)>>2));float e[16]__attribute__((aligned(64)));for(int i=5;i<45;i+=8)XI1(rq45,a+i*45,P+64+i,45)
VI h=GZ;U3 for(int j=0;j<45;j+=16){if(j>29)j=29;rb=QR(rb,sw45(a,b+j,c+j,e,P+1040));t45x(a+225,P+1040,c+225+j,e,P+64+5,10);h=gd_(h,e,16);}GU(gd_(GZ,P+69,40),h,45,45,45,QT(rb))}
/* 16x128x128: the 2x32 tile and the packing pass of our n=128 kernel, from #13816 by apullin, #26574 by tcb_dna, #24930 by SohaibAli9, #16887 by Lexovian (MIT) */
AI V r16_128_128(CF*a,V*z){V s;U4 for(L i=0;i<4;i++){V u=Jb(a+32*i),v=Jb(a+32*i+8);*z=QR(*z,QR(u,v));s=i?Jc(u,v,s):Jj(u,v);}return s;}
extern void p16n(CF*,CF*,float*,float*);
AI V r16w(CF*a){return Jc(Jb(a),Jb(a+8),Jc(Jb(a+16),Jb(a+24),Jc(Jb(a+32),Jb(a+40),Jj(Jb(a+48),Jb(a+56)))));}
NI void sg16(CF*a,CF*b,float*c){float*P=pk(a,2048,b,16384,c,2048,-8192);Sa(P+856,Jh());Sa(P+848,Jh());XI1(r16w,a,P+1008,128)XI1(r16w,a+1024,P+1016,128)VI h=GZ;L z=0;U4 for(L j=z;j<128;j+=32){p16n(a,b+j,c+j,P);h=gd_(h,P+864,32);}GX(gd_(GZ,P+1008,16),h,16,128,128,856)}
AI void quarter_cols(CF*b,float*e,V*z){V x[4],y[4];U4 for(int i=0;i<4;i++)x[i]=y[i]=Jh();U8 for(int j=0;j<8;j++)U4 for(int i=0;i<4;i++){CF*r=b+16*(32*i+j);V u=Jb(r),v=Jb(r+128),w=Jb(r+8),t=Jb(r+136);*z=QR(*z,QR(QR(u,v),QR(w,t)));x[i]=Fn(u,v,x[i]);y[i]=Fn(w,t,y[i]);}Sa(e,Je(Je(x[0],x[2]),Je(x[1],x[3])));Sa(e+8,Je(Je(y[0],y[2]),Je(y[1],y[3])));}
__asm__(".p2align 12;.skip 1472");
NI void sg128(CF*a,CF*b,float*c){float*P=pk(a,16384,b,2048,c,2048,-8192);V z=Jh(),v[4];U4 for(int t=0;t<4;t++)v[t]=r16_128_128(a+128*t,&z);V p=H2(HH(v[0],v[1]),HH(v[2],v[3]));Sa(P+512,Je(p,Ji(p,p,1)));Sa(P+472,_mm256_castsi256_ps(_mm256_set1_epi32(PSBIAS)));Sa(P+480,_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));Sa(P+488,Jh());Sa(P+464,Jh());quarter_cols(b,P+496,&z);Sa(P+456,z);
f128n(a,0,c,(float*)b,32,P+512);

GX(_mm256_castps_si256(La(P+488)),gd_(GZ,P+496,16),128,16,128,464)}
__attribute__((noinline,noclone,no_reorder,section(".text.unlikely")))static void fl(CF*a,CF*b,float*c,L M,L N,L K){if(M>=4&&N>=8&&K<=128){for(L i=0;i<M;i+=4){if(i>M-4)i=M-4;
double h[4][128];U4 for(L r=0;r<4;r++)for(L k=0;k<K;k++)h[r][k]=a[(i+r)*K+k];
for(L j=0;j<N;j+=8){if(j>N-8)j=N-8;
typedef __m256d VD;VD x[4][2]={},l[2];
U1 for(L k=0;k<K;k++){U2 for(L t=0;t<2;t++)l[t]=_mm256_cvtps_pd(Jg(b+k*N+j+4*t));
U4 for(L r=0;r<4;r++){VD v=_mm256_set1_pd(h[r][k]);
U2 for(L t=0;t<2;t++)x[r][t]=_mm256_fmadd_pd(v,l[t],x[r][t]);}}
U4 for(L r=0;r<4;r++)U2 for(L t=0;t<2;t++)_mm_storeu_ps(c+(i+r)*N+j+4*t,_mm256_cvtpd_ps(x[r][t]));}}return;}
for(L i=0;i<M;i++)for(L j=0;j<N;j++){double z=0;for(L k=0;k<K;k++)z+=(double)a[i*K+k]*b[k*N+j];c[i*N+j]=z;}}
__asm__(".section .rodata,\"a\",@progbits"Zh" 3\n.Lg23c:.long 0x7fffffff,0x31800000"Zh" 5;.Lqx:.fill 8,4,0x21a00000\n.text\n");
/* the rolling tile and the packing strip of 45 cubed, generated gas; here at the end so that no other code moves */
__asm__(".altmacro\n");
__asm__(
".macro A2"Xl""ZF""Zf"((\\ZZ)*GD+HG*(\\ZZ/3)+g-kb/4)*"Xh"%"ZL""Za"St63x;F 1,0,6,12,10;F 1,0,7,11,9;A2 0,2,10,9;A2 0,2,11,10;B 0,0,9,12;A2 0,2,di,15;B 0,1,4,14;F 0,2,1,13,15;F 0,2,0,8,15;F 0,2,2,8,9;F 0,2,3,13,9;U1 15,120,10,14;A2 0,0,di,15;F 0,2,4,8,10;F 0,2,5,13,10;P 0,10,15,14;A2 0,2,ax,11;U2 18,12,10,4;U1 18,120,ax,8;U2 18,12,15,5;U3 18,5,536;U2 18,8,10,6;U4 18,32,12;U3 18,6,756;F 0,2,7,13,11;B 0,0,11,9;A2 0,1,di,13;F 0,2,6,8,11;P 0,8,13,9;P 0,13,13,12;B 0,1,8,11;P 0,15,15,11;F 0,0,1,15,8;A2 0,1,10,15;A2 0,0,10,8;F 0,0,0,10,13;P 0,13,15,12;P 0,10,8,14;U2 16,14,10,2;U2 16,11,15,1;U3 16,1,32;F 0,0,2,10,13;B 0,3,6,13;P 0,8,8,11;P 0,10,15,9;B 0,3,7"YR"3,8,10;A2 0,3,11,8;F 0,3,5,15,8;F 0,3,4,13,8;A2 0,3,ax,8;F 0,3,6,13,8;F 0,3,7,15,8;A2 0,3,10,8;U5 15,28,9;A2 0,3,di,10;F 0,3,0,13,10;F 0,3,1,15,10;F 0,3,3,15,8;U0 15,4352,10;U1 15,120,11,12;F 0,3,2,13,8;U0 15,4384,15;U1 15,120,di,11;A2 0,1,11,10;P 0,13,10,9;P 0,8,10,12;A2 0,0,11,15;P 0,10,15,14;P 0,15,15,11;F 0,0,5,15,13;A2 0,0,ax,15;A2 0,1,ax,13;F 0,0,4,10,8;P 0,9,13,9;P 0,10,13,12;B -1,2,3,8;B -1,2,4,13;P 0,12,15,14;P 0,11,15,11;U3 19,2,252;U2 19,14,15,3;U5 19,20,13;U2 19,11,10,0;U5 19,16,10;U6 19,10,12,1;U5 19,24,14;U4 19,0,11;U6 19,13,11,2;U3 19,4,504;U2 19,8,15,7;U3 19,0,0;U6 19,9,11,6;U6 19,14,11,4;U3 19,7,788;U6 19,14,12,5;U6 19,10,11,0;U3 19,3,284;U6 19,13,12,3;U6 19,9,12,7"Za"Uv q;U6 s,10,8,\\q;U6 s,10,9,%(\\q+1);.endm;FB=1;PS=64;PA=0;SQ=1;.text 1;"Ze"2720;\n"
"NG=16;HG=1;GD=15;SC=252;DN=5;OFA=120;OFB=4352;kb=0;"Ze"3392;t63x:"YI"SC"Ym"0;leaq 2*SC"Ym"1;leaq 3*SC(%rdi),%rax;vmovups 0"Zs"m8"Zu"2"Zs"m9;i=0;.rept 4"Zf"4*i"Zk"10;Uv %(2*i);i=i+1;.endr"Yc"5;1:;s=-1;.rept 1;St63x;s=s+1;.endr;.rept 48;St63x;s=s+1;.endr;.irp q,rdi,r10,r11,rax;addq $4*SC,%\\q;.endr;addq $4*SC,%rdx;addq $16,%"Yp"ret;.text 0\n"
);
__asm__(".noaltmacro\n");
#define dT(n,s) ".macro k" #n " x,y,z\n" s "\n.endm\n"
#define dY(n,o) dT(n,o " %ymm\\x,%ymm\\y,%ymm\\z")
#define dM(n,o,r) dT(n,o " " kE "(%" r "),%ymm\\x")
#define dS(n,o,r) dT(n,o " %ymm\\x," kE "(%" r ")")
#define kE "(\\y*64+\\z)*4-7680"
#define kF "\\z*32-7680"
__asm__(".text\n.altmacro\n.Li=0\n.irpc c,0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_.\n.Lk\\c=.Li\n.Li=.Li+1\n.endr\n"
dY(0,"vfmadd231ps")dY(1,"vaddps")dY(2,"vmulps")dT(3,"vxorps %xmm\\x,%xmm\\y,%xmm\\z")dT(4,"vshufps $221,%ymm\\x,%ymm\\y,%ymm\\z")dT(5,"vshufps $136,%ymm\\x,%ymm\\y,%ymm\\z")dT(6,"vextractf128 $1,%ymm\\x,%xmm\\y")dT(7,"vzeroupper")dT(8,"vmovaps %ymm\\x,%ymm\\y")dY(9,"vfnmadd231ps")dY(10,"vunpcklps")dY(11,"vunpckhps")dT(12,"vaddps %xmm\\x,%xmm\\y,%xmm\\z")dY(13,"{vex3} vaddps")dY(14,"vsubps")dT(15,"vshufps $177,%ymm\\x,%ymm\\y,%ymm\\z")dT(16,"vshufps $68,%ymm\\x,%ymm\\y,%ymm\\z")dT(17,"vshufps $238,%ymm\\x,%ymm\\y,%ymm\\z")dY(18,"vorps")dT(21,"vorps %ymm\\x,%ymm\\y,%ymm\\x;VT \\x,-24576,cx")dT(22,"vorps %xmm\\x,%xmm\\y,%xmm\\z")dY(19,"{vex3} vmulps")dY(20,"{vex3} vsubps")dT(23,"vpblendd $85,%ymm\\x,%ymm\\y,%ymm\\z")dM(24,"vbroadcastss","rdi")dM(25,"vmovups","rsi")dM(26,"vmovaps","rax")dM(27,"vbroadcastss","rdx")dM(28,"vbroadcastss","r10")dM(29,"vbroadcastss","r11")dS(30,"vmovups","rdx")dS(31,"vmovaps","rcx")dM(32,"vbroadcastss","rax")dM(33,"vmovaps","rcx")dM(34,"vmovaps","rsi")dS(35,"vmovaps","r8")dM(36,"vbroadcastss","r8")dM(37,"vbroadcastss","rcx")dS(38,"vmovaps","rax")dM(39,"vmovups","r8")dS(40,"vmovups","rsi")dM(41,"vmovups","rdi")dM(42,"vbroadcastsd","rdi")dM(44,"vmovaps","r11")dM(46,"vmovups","r9")dM(47,"vmovups","rcx")dM(48,"vmovups","r11")dS(49,"vmovups","rdx")dT(50,"vmovups %xmm\\x," kE "(%rdx)")dT(51,"vmovups %xmm\\x," kE "(%rcx)")dT(52,"vaddps " kE "(%rcx),%ymm\\x,%ymm\\x")dM(53,"{disp32} vbroadcastsd","rdi")dM(54,"vmovups","rax")dS(55,"vmovups","rcx")dM(58,"{disp32} vmovups","rsi")dM(59,"{vex3} vmovups","rsi")dM(60,"{disp32} vbroadcastss","rdi")dT(61,"vaddps " kF "(%rcx),%ymm\\x,%ymm\\y")dT(62,"vfnmadd231ps " kF "(%rcx),%ymm\\x,%ymm\\y")dM(43,"vmovups","rsi,%r8,1")dM(45,"vbroadcastss","r9")dS(56,"vmovups","rdx,%r8,1")dS(57,"vmovaps","r11")dT(63,"vfnmadd231ps " kF "(%r8),%ymm\\x,%ymm\\y")
"tf=0;tm=0;ta=0;.macro kK o,x,y,z\nk\\o \\x,\\y,\\z\n.endm\n.macro kQ s\n.Ln=0\n.irpc c,\\s\n.if .Ln==0\n.Lo=.Lk\\c\n.elseif .Ln==1\n.Lx=.Lk\\c\n.elseif .Ln==2\n.Ly=.Lk\\c\n.if .Lo<24\n"ZV"/4)\n.Ln=3\n.endif\n.elseif .Lo<61\nkK %.Lo,%.Lx,%.Ly,%.Lk\\c\n.else\n"ZV"/4+.Lk\\c*16)\n.endif\n.Ln=(.Ln+1)&3\n.endr\n.endm\n"
""Ze"3392\n.type t45x,@"ZS"t45x:;push %rbx;add $128,%rdi;lea 180"Ym"0;kQ aAU0;lea 360"Ym"1;lea 540(%rdi),%rax;kQ l8U0l9U81Q61A2aAU11AA1QEaAU21AI1QMaAU31AQ1QU"Zh""YT"P8UmPDUu;mov $4,%ebx"Zh" 5\n1:;kQ OBTsTETsPAV0SCTs0h6P9V80R30SB0iEWBTs0RR0hU0UJ0kMOETW1epPBVGOFTh1hxPAVO1vt1w.0l70D3SCTW18tSETh1f.1gx0VB1B.PCVW0_FPDVeTEU10EJ0UNWEU10UV0EROEU10E30U7SFU10VF0FBTETW1hp1exTDTh1Q.1Pt0jJ0FNWEThWFTW1fd1uZ09QPDVuP8Vm1xl1gd0"YU"h60iE0SB0kMWBTt0UJ0RR0hUOETX1epPBWGOFTi1"ZU"0EJ0UN"YX"B0VFTETXTDTi1Q.1Pt1hp1ex\n"
"add $8,%rdi;kQ 0jJ0FNWCTiWFTX1uZ19d09Q1xl1Ad0vUPDWu"Yb"10"Yb"11"Yb"ax;kQ P8Wm;add $512,%rsi\ndec %ebx;."Zm"1b-.-4;kQ SCTsTETsPAV0OBTsP9V80R30h60kM0UJWBTs0SB0RR0hUOETW0iEPBVG1epOFTh1vtPAVO0D3SCTW18t1w.1hx0l7SETh1f.0VB1B.PCVWPDVe1gx0_FTEU10UN0EJWEU10ER0UVSFU1OEU10E30U70FB0VFTDThTETW1Q.1hp0FNWCTh1Pt1exWFTW1"Xg"P8VmPDVu1Ad0"YU"h60kM0UJ0SBWBTt0RR0hUOETX0iE1epPBWGOFTi1"ZU"0UN0EJ"YX"B0VFTDTiTETX1Q.1hp0FNWCTi1Pt1exWFTX1"Xg"P8WmPDWu1Ad0vUSCTuTETuPAX0OBTuP9X80R30h60iE0kM0UJ0SBWBTu0RR0hUOETY1epPBXGOFTj1vtPAXO0D3SCTY18t1w.1hx0l7SETj1f.0VB1B.PCXWPDXe1gx0_FTEU30EJ0UNWEU30ER0UVSFU3OEU30E30U70FB0VFTDTjTETY1Q.1hp0FNWCTj1Pt1exWFTY1"Xg"1AdO8U40vUP9Y0SAU4TBU40QAlCU8PDY80O70O2U1U80QFU2Uj0RNa8U4lAU0WEU4aFU50RI0UQ0UVU6W7U7WFaBU7a9U61BV1lAU4VQU5VY19N1fI\n"
"add $688,%rdi;kQ U3Ur1hQU0U0;add $688,%r10;kQ 1e2;add $688,%r11;add $688,%rax;add $-2048,%rsi;add $720"Ye"$16,%r8\ndec %r9;kQ 1FF187;."Zm"0b-.-4;pop %rbx;"YN"\n"Ze"1600\n.type sw45,@"ZS"sw45:;add $360,%rsi"Yb"di;kQ 3.."YL"3cP3tT38Y3Pc3gg3xk;mov $11,%eax"Zh" 5\n0:;kQ PDSkIz.PCScIy.ZCV8ZDVOOET_0j72ix1E0OEUh0jF2ix1k8OEVO0iJ0jNOEW50jV0iROEWo0jd2ixPCaLIy.1EYOEU9PDaTIz.0j70i3OEUs0iB0jFOEVZ0jN0iJOEWG0iR0jVOEWz0iZ2jx.zkF.icFZCUm1UcPCi4ZCUuZDVGPDiCOEUK0j72ix1E0OEV10jF0iBOEVk0jN0iJOEWR0iR2jx1_TOEX8ZDV02ip2Ut1TcPDpxZDVe1CYPCppZCVW\n"
"add $180,%rsi;kQ OEUV0j70i3OEVC0iB0jFOEVv0jN0iJOEWc0jV2ix1kPOEXJ;add $4"ZO"$256,%r8;kQ 0jd0iZ"Ya";."Zm"0b-.-4;kQ tBU8PDpxPCppZCV0ZDV8OEUV0i32jx1U4OEVC0iB2jx1_COEVv0iJ2jx1ULOEWc0jV2ix1kPOEXJ0iZtAU00jdU1U8U0U0U4VQU5VYU6W7U7WFU8WqU9WyU2UjU3Ur8F0;ret\n"Ze"2720\n.type sw63,@"ZS"sw63:;kQ 3.."YL"3gg3xk;mov $15,%eax"Zh" 5\n0:;kQ OEU0PCU0Iy.0i3ZCV8PDU8Iz.0j7ZDVOOEU.0iB0jFOEV_0jNPDivIz.0iJOEUFPCinIy.ZCUm0i30j7OEVE0jF0iBOEWD0iJ.icFPCxY0jN.zkFZDVGPDxgZDV0OEUU0j70i3OEVT0jF0iBOEWS0iJ0jNZCUu"Yt"1592"Zv"m12;kQ ZCVW"Yt"1624"Zv"m13\n"
"kQ ZDVe;add $252,%rsi;kQ OEUk0i30j7OEVj0jF0iBOEWi;add $4"ZO"$256,%r8"Ya";kQ 0iJ0jN;."Zm"0b-.-4;kQ PCxYOEUUPDxg0j70i3OEVT0jF0iBOEWS0jN0iJZCUu"Yt"1592"Zv"m12;kQ ZDV0"Yt"1624"Zv"m13;kQ VBU8ZDVeOEUk0j70i3OEVj0iB0jFOEWi0jN0iJ"Yt"1876"Zv"m13;kQ ZDW8ZCVW"Yt"1844"Zv"m12;kQ VAU0ZCW0OEUl0j70i3OEVk0jF0iBOEWj0jN0iJU3V7U1U8U4V_U2U.U5W6U0U08F0;ret\n.macro blk16 nm;rr=0;"Ze"2816\n.type \\nm,@"ZS"\\nm:;mov %rsi,%r8;mov %rdx"YS"%rdi,%rdx;lea 4032(%rcx),%rdi;lea 7936(%rcx),%rax;lea 384(%r8),%r9;sub %rax,%r9\nand $448,%r9d;add %r9,%rax;add $3456,%rcx;p"Zo"1024(%rdx);p"Zo"1536(%rdx);p"Zo"2048(%rdx);p"Zo"2560(%rdx);"Yq"v $4,%r10d\n0:;mov $4,%r9d"Zh" 5\n1:;kQ R2X0R3b0\n"
"vmovups 32800"Zk"1"Zu"2768"Zk"0;kQ 0mu0ny;p"Zo"512(%r8);kQ R3Z00We0XiR2V0c0TW0Xad4U0c1Te0nq0WWd1k0c4U0c1U89KOR2U01XK0mmR0U814C0rWd3k8d5U8;p"Zo"5120(%r8);kQ c3U"Yz"0a8c5UOR2a01X414G01v1ZG15004yR4W0R0W8154139;p"Zo"33792"YF"k0d2U011H12004"ZH"R0Y8R4Y015K13D11512001m0Jr"Zu"6896"Zk"1"Zu"6864"Zk"0;kQ c0Um;kQ R2V80XaR3b80mu0nyR3X80WW0ni0mec1UuR3Z80mm0nqR2X1R3b1"Zu"3312"Zk"1"Zu"3280"Zk"0;kQ 0mu0ny;p"Zo"1024(%r8);kQ R3Z10We0XiR2V1c0VW0Xad4W0c1Ve0nq0WWd1m0c4W0c1W89KOR2U11XK0mmR0U914C0rWd3m8d5W8\n"
"p"Zo"5632(%r8);kQ c3W"Yz"0a9c5WOR2a11X414G01v1ZG15004yR4W1R0W9154139;p"Zo"34304"YF"m0d2W011H12004"ZH"R0Y9R4Y115K13D11512001m0Jr"Zu"7408"Zk"1"Zu"7376"Zk"0;kQ c0Wm;kQ R2V90XaR3b90mu0nyR3X90WW0ni0mec1WuR3Z90mm0nq;a"YW"x"Yb"dx\ndec %r9d;."Zm"1"Yr"%"Zc"5,133;.long 0b-.-4;sub $16384,%rax;sub $32768,%r8;sub $256,%"YV"U0V7U816Y1Nc1cg1tk16p1Nt1cxe8U01t.e9U8eAW0eBW8eCY0eDY8eEa0eFa8"Xf"5;"Yq"v $4,%r10d\n"
"2:;mov $4,%r9d"Zh" 7\n3:;kQ R2X0R3Z0"Zu"2864-rr"Zk"1"Zu"2832"Zk"0;kQ 0mm0nq;p"Zo"576(%r8);kQ R3b00We0XiR2V0c0Tm0Xad4UGc1Tu0ny0WWd1kGc4V0c1V89KOR2U01XK0muR0U814C0rWd3kOd5UO;p"Zo"5184(%r8);kQ c5V"Yz"0Y8c3VOR2Y01X414G01n1ZG15004qR4W0R0W8154139;p"Zo"33856"YF"UGd2kG12H11004"ZH"R0a8R4a015K13D12911002u0Jz"Zu"6960-rr"Zk"1"Zu"6928"Zk"0;kQ c0UW;kQ R2V80XaR3Z80mm0nqR3X80WW0ni0mec1UeR3b80mu0nyR2X1R3Z1"Zu"3376-rr"Zk"1"Zu"3344"Zk"0;kQ 0mm0nq;p"Zo"1088(%r8);kQ R3b10We0XiR2V1c0Vm0Xad4WGc1Vu0ny0WWd1mGc4X0c1X89KOR2U11XK0muR0U914C0rWd3mOd5WO\n"
"p"Zo"5696(%r8);kQ c5X"Yz"0Y9c3XOR2Y11X414G01n1ZG15004qR4W1R0W9154139;p"Zo"34368"YF"WGd2mG12H11004"ZH"R0a9R4a115K13D12911002u0Jz"Zu"7472-rr"Zk"1"Zu"7440"Zk"0;kQ c0WW;kQ R2V90XaR3Z90mm0nqR3X90WW0ni0mec1WeR3b90mu0ny;a"YW"x"Yb"dx\ndec %r9d;."Zm"3"Yr"%"Zc"5,133;.long 2b-.-4;sub $16384,%rax;add $1792,%"YV"UGV7UO16Y1Nc1cg1tk16p1Nte8UG1cx1t.e9UOeAWGeBWOeCYGeDYOeEaGeFaO"Xf"7;kQ O7U4O3U5;add $16"ZO"$2048"YS"$4,%r10d;mov $6,%r9d\n"
"kQ X0U0X1U81mm1nb1nq;p"Zo"1024(%rdx);p"Zo"1536"Yv"X1UG1nfX2UO1oj1nu1oy1mX;.byte 233,170,0,0,0;.skip 170,144\n"
"4:;kQ R0V0R1X0\n5:;kQ R2U8Q3U0Q5T"Yh"8Q5TmQ7Te0Nq07aQ6T"ZE"1W005eQ0U"Yj"01"Yg"UOQ3U"Zn"8Q3UWR5X8Q7U"Yf"Q7Uu03e0NrQ3Ue03i07aQ0V0Q7V"ZG"5V"ZW"0V10beQ2V"Yi"R1X105zR2U9Q3W0Q5V"Yh"9Q5VmQ7Ve0Nq07aQ6V"ZE"1W105eQ0W"Yj"11"Yg"WOQ3W"Zn"9Q3WWR5X9Q7W"Yf"Q7Wu03e0NrQ3We03i07aQ0X0Q7X"ZG"5X"ZW"0V20beQ2X"Yi"R1X205zR2UAQ3Y0Q5X"Yh"AQ5XmQ7Xe0Nq07aQ6X"ZE"1W205eQ0Y"Yj"21"Yg"YOQ3Y"Zn"AQ3YWR5XAQ7Y"Yf"Q7Yu03e0NrQ3Ye03i07aQ0Z0Q7Z"ZG"5Z"ZW"0V30beQ2Z"Yi"R1X305zR2UBQ3a0Q5Z"Yh"BQ5ZmQ7Ze0Nq07aQ6Z"ZE"1W305eQ0a"Yj"31"Yg"aOQ3a"Zn"BQ3aWR5XBQ7a"Yf"Q7au03e0NrQ3ae03i07aQ0b0Q7b"ZG"5b"ZW"0V40beQ2b"Yi"R1X405zR2UCQ3c0Q5b"Yh"CQ5bmQ7be0Nq07aQ6b"ZE"1W405eQ0c"Yj"41"Yg"cOQ3c"Zn"CQ3cWR5XCQ7c"Yf"Q7cu03e0NrQ3ce03i07aQ0d0Q7d"ZG"5d"ZW"0V50beQ2d"Yi"R1X505zR2UDQ3e0Q5d"Yh"DQ5dmQ7de0Nq07aQ6d"ZE"1W505eQ0e"Yj"51"Yg"eOQ3e"Zn"DQ3eWR5XDQ7e"Yf"Q7eu03e0NrQ3ee03i07aQ0f0Q7f"ZG"5f"ZW"0V60beQ2f"Yi"R1X605zR2UEQ3g0Q5f"Yh"EQ5fmQ7fe0Nq07aQ6f"ZE"1W605eQ0g"Yj"61"Yg"gOQ3g"Zn"EQ3gWR5XEQ7g"Yf"Q7gu03e0NrQ3ge03i07aQ0h0Q7h"ZG"5hG15H1bC1W81dL0beR0V7Q2h"Yi"R1X705z\n"
"cmp $1,%"Zc"5,132;.long 6f-.-4;kQ R2UFQ3i0Q5h"Yh"FQ5hmQ7he0Nq07aQ6h"ZE"1W705eQ0i"Yj"71"Yg"iOQ3i"Zn"FQ3iWR5XFQ7i"Yf"Q7iu03e0NrQ3ie03i07aQ0j0Q7j"ZG"5jG15H1bC1W81dL0beR0VGQ2j"Yi"R1XG05z;add $64,%rdx;.byte 72,129,192,0,16,0,0;.byte 0xe9;.long 5b-.-4"Zh" 4\n6:;kQ R2W7Q3heQ4hWQ5hm0Km05e0Lu04WQ6hu03aQ7i0Q4i806iR5U7;kQ 0JqR0UF0My1aCR1WF1NO17S1KH0qXQ4iGQ7iO0Zn1aO1KD1NG06r17GQ6iuR7XF03bQ3imR4VF03X06b0pnQ3iW0sr03f0pvQ6j0Q3ie03j;SA 13,cx,-352;kQ eDW80pzQ3j816G;SA 8,cx,-512;kQ e8U0;SA 12,cx,-384;kQ eCW01MS1ZO1JD03f;SA 9,cx,-480;kQ e9U80svQ3jOX4UG1ZOQ2jG1JT12K1ICg1U20syX0U0;SA 14,cx,-320;kQ eEWG0NjX2UO\n"
"vmovshdup "ZC"3;kQ X6U8;SA 11,cx,-416;kQ eBUO;SA 15,cx,-288;kQ eFWO;SA 10,cx,-448;kQ eAUG"Xf"5;vmovsldup "ZC"5;kQ 1mm1qu1Mb1oy1GX1sq1Kf1Ij;.byte 72,129,192,0,208,255,255;add $832"Ye"$8"ZO"$1024"YS"$4,%r10d\ndec %r9d;."Zm"4b-.-4;"YN"\n.endm;blk16 p16n;\n"Ze"3008\n.type g23,@"ZS"g23:;lea W+256(%rip),%r9;leal 2560(%rdx),%eax\nand $4032,%eax;add %rax,%r9;lea 128(%r9),%rcx;mov %rdi,-128(%r9);mov %rsi,-120(%r9);mov %rdx,-112(%r9);mov $60,%r8d;mo"Xc"P0U0P1UkO2U0P3UsO4UPh5U0V3UWP6VSf7U0P8U8V8U8O9U2V1UO2HgfBUN5xn0We2Js2bu21z4x5OBUN23TP3VaV0U00m_h0UkV0Ue0uU2Sm0Gw0eq2r6V5UGO9UTO8URh2VSOBU403Uf5Uk02606_P8WIV3Uu0psV6Umf3V5005V2V04J15JHO3U6V8VG24KP4WA0OU0ow0sgh0WA0qef2Vpf6VSV0VO0K_55l0mu0uqP8UN0G6V4V85YD4Y145dV8VWP4V5O2U323O3LL_KDF1RoO3U1V4VuO0UO_O1FOBUQh9UN0vu0q_08y0aeP4UV0ue09404S0qqP8VDf0WXh3V5V4Ve0uU0p60eqfBWA0Zu5mA4m222iP2VpV3W8300_44F5hH_IPF_8GF4hj3cP_f9F1qIV9VmOBUSP9VxV9WOV8W0O8U5_ZLFh3VpV3WW0p603w02g_ZXF3pC0vU_9SF09s;"ZQ"m4,%"Zr"9;kQ V2WGP8WfEva;"Zg"240,%ymm4,%"Zr"3;kQ 0o_P4WXhCWXO2UU_8eF_KbFEJkv0TmO3U7V8Wmf9XFv5Te0eS0uq0i40ayf0Wu0yuO5U9_ijF59W;"Zt"mm11,0(%r9);kQ P2XkfBXz49a0qeO0UW2OEv6TuP8XNf9Xc5RQ4Rk0OrP9XF09yV8XWV4We08Sh4XFO8UX044h0Wu0KvV0XG0PfVCWuO5UVPCX02sQV9XOOBU8O9UA0STV4XeP4Wu0mw0G5h0Xc0Kz02UV4X0VCX85sK0ys4sm0Isf6YK0060Gw0qgO3UBf4YhPBXc15NPCXz0B_V2Xu4aXO2UY0RgVBXm0iyf9Z2PBY50xqVCY85aHf6ZP24I4MY0hS5MQh9XzV0Y00vu0yeVBYGP0YKhCYKV9YOP3YSVCYmOBUC0f40yw26ch2Yh0psO6UZ0ZT59XV0YW49b0Wz0i51OIPCYh0mgO6UaV3Ye;vperm2f128 $33,"Zy"5,%ymm8;kQ 3PcP0ZX;"Zg"240,"Zy"5,%ymm11;kQ VCYuP3ZAP4Z2EOM0Y5O8UD02wh9Z2V2Z8V4ZGP2Yp02sERjV2Z0O5UF0YTO2Uc0CgO8Ub04_0iz0GrPCZP096f6ZP0WS;"Zt"mm11,32(%r9);kQ V0Zm03UOBUEf0aU0qgVCZef8a70iyf4Zm0Sf0psV3ZO5an4aD40Ih6ZP0vw0MvPBZuO5UdV9ZW50cV6Zu2912yWVBa8h9a740IOCUe50E0RTV9ae131h8ZmP3Zm0c4P4aF0JzO6UG0hrP2a7OBUH04VV3a00Zfh3aUV8aG0vw0evP6aU0O5097O8Uf0qsP5acV3b0O9UI06_02.fCar0og0360JwfBbC0MgV4aWV6am5BFf4bZ4BROBUKfCbw05UV2aO5CX4C92Znh4bC0LsV4bmO3UhP6bK0sS2ea0ss59Z0qw0q4O2UJ49JV5auP9bC0vyV6bePCarV9bWP5az18D0vgVCb8O6Ugh8ar0iz0e5O4UMO9Ui0eu0ie0bTPBbh0bqPCc2h6bZ3Y8VCcOV5bGO5ULV8bO;"Zg"240,%ymm3"Zx"m8;"ZQ"m3"Zx"m3;kQ P0bZV0bu0M60Rr0G_0Gfh0bw0RU0MvEZa0CrP5bwO3UjEOA00v0yS0m405f0ryUDU8UAU0uEU0V0cW;"Zt"mm2,60(%r9);kQ UFUNV5cGu1UNU7UVVBc0V6c8;add $184"ZO"$184,%rdx"Yb"9;mov $7,%eax"Zh""YT"O0U8l1XGj2U2i3Tuj4U0l5X8j6U1i7Te1qXi9TmlAX01Kk05i1sm1oq1svOFUV0AW1qG1oD0wx1MU1IQl2XeO9Us01G0rV0np0QEO0U9lFXO0HslAXW0FW0Ai02GO1UWO0Ut0FC0Im0Vu02q0QSlFXmO2UX0AO0LQl1XulAY0l0VWO5U0O9UA0Hk0gm0QI0VYO9Uu0XS0HQl1Ve0lu0VEl2Vm0Qs1HzOAU1zQ6F0Vkzw3F1IbqAUG1GL0rZO5UOOFUN0fI1mdzb2F0fwzLAFzb6F1oN0Lo1nNO9Ul0bUzv3FzP9FOAUk1X61W2q9U80mF0HQO0UYlFYOO1UB1Ycl2YG0FmlAY80Prl9Ym02SO5Uv0Vr0AuO0UC0QW0IP0QD0Ii09G0VGlAYWO5Uwl2YeOFUZl1Yu0wx0QD0AW0vplAZ00Pr02iO9UD0IPO0Ua0oVl5Z80LI0HYl2ZWlFZG05m0QkO9Ux0AS01ul0ZO0HEO1UE0Ls0QQO5Uy0VWOAUb0Gi0lw0GPO9U20WU0IG0VDO0U3l1Vu0YozmFF0IrlAW01HAl5W80oZ1LA1Q_zGIFq0Ue02G0VkO2UP1X0OFUQzVEF0GwzFGF1gaqFUe1b80opO2UnOFUm09SzIIF1w3zYEF1n71rNOFU.0GQz2KF05ql9ZeO2UF0fWl5Zu0XE0bGl0ZmO1Uc0Wi0PuOAUz0GS0WQ0bs0Lml2a8l0a0O5Udl1aG0fEO9UG0ITOAU_0Ik0Gv0HI0GY0YQ0Hnl9aW0Xsl2aO0WEl5WGO1UHO0Ue0IWlAae0QG02u0wt0Am0PilAaml1b009S0oF0vRO0UIl2au0AW02iO9V001GOFUfO0U50wx0oV0QEOAU40Hs0np0IQ1b6zmRF0nZl2WOl9WWzGWF1f_1Ygq0Uu0Ai0VGOAURO0USzmRF1b60nx1Y6zmVF0nV1f6OFUo1ohzWWFO0Up0XmzGSF0QOzWOF1rh0gC1v7O5UJzWYFl2bOl9b8lFbG0XsO0Ug0PX0Vjl1bm02m0IH09u0FSOAV10Ysl5bel0bWO2V20Xq0lQ0fElFc8O9UKOAUh0Lk0GY0WC0Ww0HIO0ULO9U60bOl2c00FG0bU0Xo02il5buO1UilAWm0IS05WO0V302O0Vm0Lu05Cl2WeO1U71IM0FqzndFl0Wu0rZ1QMznhF0rlO5UUzrdF1Gcq1VO0PGO9UT1I60nx1G6zrhF1Qcq5VO0Hn0vVO1Uq1QKO9UrzvhF1Gel0cG0rRzPbF1IyzfiF0gql1cOO9UMlAcW0GY0HkU8U00QIO2V4O8Uj0VD0XO01UUBU800wu4U00WCUEUNU7UV0gq0AouCUNU3UkU6UsuDUk;add $276"ZO"$276"Ye"$12,%r9"Ya";jne 0b\n.Lai=0;.macro AT23;.irp r,8,9,10,11,12,13,14,15;.if .Lai<23;.if .Lai<8;vmovups 92*.Lai-2116(%rdi)"Yd"else;vorps 92*.Lai-2116"Yl"m\\r"Yd"endif;vorps 32*.Lai"Zv"m\\r"Yd"Lai=.Lai+1"Zi"ndr;.endm;AT23;"Yx"Lg23c"Yu"m0;"Yx"Lg23c+4"Yu"m7\nAT23;vpand 0(%r11)"Zx"m1;vpand 32(%r11)"Zx"m2;vpand 60(%r11)"Zx"m3;vpand -96(%r11)"Zx"m4;vpand -64(%r11)"Zx"m5;vpand -32(%r11)"Zx"m6\nAT23;.irp x,1,2,3,4,5,6;vpsubd %ymm7,%ymm\\x,%ymm\\x;.endr\nVO 12,8;VO 13,9;VO 14,10;VO 15,11;VO 10,8;VO 11,9;VO 9,8;vpslld $1,"Zp"8"Ys"ymm2,"ZC"1"Ys"ymm5,"Zy"4"Ys"ymm3,"ZC"1"Ys"ymm6,"Zy"4;vpunpckldq "Zy"1,%ymm2;vpunpckhdq "Zy"1,%ymm3"Ys"ymm3,"ZK"2;vtestps "Zp"8;jnz 1f;vextracti128 $1,%ymm2,%xmm3"Ys""Yw"m2;vpshufd $0x4e,%xmm2,%xmm3"Ys""Yw"m2;vmovq %xmm2,%rax;mov %rax,%rcx\nshr $32,%rcx;lea 0x3000000(%rax),%r8d;sub %ecx,%r8d;cmp $0x6000000,%r8d;ja 1f;sub $0x0c000000,%eax;cmp $0x04ffffff,%eax;ja 1f\nvzeroupper;ret\n.pushsection .text.unlikely,\"ax\",@progbits\n1:\nvzeroupper;mov -128(%r11),%rdi;mov -120(%r11)"YS"-112(%r11),%rdx;mov $23,%ecx;mov $23,%r8d;mov $23,%r9d;jmp fl\n.popsection\n"Ze"2560\n.type w31,@"ZS"w31:;mo"Xc"O0U8P1XuO2Udj3U0V1W0j4U1h5U0O6V6j7U28428p2h9XuPAbm01C8730XT0fnhDbm3..9L.V9W809iO6UGO0U00XGV5U81D41A00fWP9U01b91fP0WD0XiVAV0IQ1IPRI60;VT 0,"ZI"O0UVO6Ul1b51D8VDV81A00IWO2VEV9U01f53kx9fw1fO0GGO9UeO0U_P1Ys1Dq1Aeh0YN0gT1beP6YNV6WGh5Ys0joO2U9ODV70cC0MIV0WO0GphAcF0MV0GYO6UfODUAV5WeO9V80HF0WiP0UVO2UH0bX0Ll0XH0LoPDcF0HUh6UVV1WW1cK1WaO1U1VDVG1T81Q40Hj0IEIW6IMNIL4;VT 1,"ZI"O1Um1MKVAVO9c_O2UW1ga0PX1GaO5VF1j4O2V9V6UO1MP9Gx0HIO1U.1QahAZLV0UG0gm1TqP1ZL1G1h5fe0fn0DSO9UB0HEh6U_ODUgV1Wm0Qk0QZO0UOVAWu0HJO9VM0XSPAU_0Lo05iV5X8PDfe0DCO1UtO2U2h0ck96y0TG0LW0TUVDX0P5ckIg5I5aIP4;VT 1,"ZI"O1UI1WaV6Ue1Qq1M40Pi1baO1UXO2Un0PF9Qv1LaV5VW1gq1c81G40XWh1g7VAUWP2g7V0Ve0PJO9VG1MsO6V01QgV1XO1Wb1b1O5VNO6Uu0WU0XXO0UP0Pp0HnOAVOh9VT02C01i0ITPDgcP1VTV2XGO0Uv0jUh5gc0YH0DG05WO2UQV5Xe0boO6UJh0dD1ffVDXW0jCPDdD9Hx0biO5U399y1X91GPV9Uu1TL0ck0bCIHQIDeIgP;VT 6,"ZI"O6UY1WfO5Uo1P91HL0gWOAVHV1UmO2V1V0Vu1W01j81fc1X60ISOAVPO2Uw0Go1j5h0h5V0Xu0HHP9h5O6VAO1URV9Xmh5Zq0fG0fU0GiVDVmPDZq0WWh2Vy0PCP9di0WoO1Uhh0di0jTOAUC92yVDa00jEV2Y80TG0bkODU4OAUK0bn0LW1GRV5a81Y6O5UZ1Pt0MiP6Vy1c61Pf0TCODUp1G51MN1ItV9Z00HZ9MwV6Y0If4I6qIT4;VT 1,"ZI"O1V2ODVI1IB1MR1Pq0jT0QH1GaPDaJh6aJVDaGOAUDO5UiV6aOO1UE0fmh9aoV0Z8O2VB0ck0cm0jSP0ao0Pi0jEP2WRhAWR0MXh6eBV9ae0THODUjO5UL0GJV0aW0PZODVC0GCP1eB0PpV2YG1Qb1IL0GVO0U511q1609gz9IuVAYO0GkO0Ua0TDO9Uq1Is11KV1ZG1Qc1600GYO0VD0LJIgaIXLILc;VT 9,"ZI"O9V3O5VJhDbHV6ZO1MQ1I91Qf1HMh1haP9bH0bSO5USO2Uk0jW0fGO2UF0coV9am0ji0fCh6Ww0DmVDauPAWw0HjV1b809SP2haODUx0IDO9VQO0U60IJ0Ho0IU0HZh5egP9egV2b0Ig5IPrIT4;VT 1,"ZI"O1UM15q9Mz1981M00DiODUb1P31Q40IC9QwO2Ur1L71gqV6YeV9ZW0GJh0i31cqO2VK1cO0HZO1UTV5ZeODV41g81LN1PdhDXP0bn0fSVAYWP5iY0GiV0bOO6VR0WnP9i30PCO2Uy0WW0fGOAUNO1VSV9bG0fTP0XPh2iYO9Uz0IY0Im1jQ0LI0LSO9UUV2be0LE1W6V5bW0IkPAf9V0YmO5U7h2f9VAZm1Ib1QL0LC0fjO5UcIG7IYcIP4;VT 1,"ZI"O1Us9Ww1Ib9jy1TO0fXV2ZuO9VL1GOO1V51QLvETm0bHVDYu1TM1GQ1Qq1.21Ia1_e0jTvFTuUAU00Pn1Ej1FAu0U0UBUVu2UV1F71_Du1U_U3U_;mov $7,%eax;kQ j8U31e31u7j9U41fB1vFjAU51gJ1wNjBU61hR1xV;add $372"ZO"$496,%rsi;add $372"Ye"$12,%r9"Zh""YT"l8W0l9W8OAV6OBU8OCUd09F0u20fMODVb0eI0OROEUe0v608BOFU9lAU80PVlBWGO8U0lCWO0y70iFl9V00hB0x3ODVclEU00SVOFV70xJ0yNlCV8OFUG0RR1_l19s1CY0z2ODUV1wl0u6OFUl1_Z1Pl0BA1wlO8U_OFVE1St0zE1Cs1wl0zMODVj19k1_ZOFVT0BI1vlO8V8O9Vd1Ux0hRlBWe1Qx1yhlDWWOCUAOFUf0gVlAWm0B70xFOEUB0RU0BM0TQ0zBlBUO0DI0D3l9VG0g3lFUGl8WuODUHOCUg0AB08F0e7OCV90AJlEVO08NOCVe0AR08V1VZOAU11ko1fg0A2OAUm1RZ0C6ODUW1lo1PZ08BO8VF1Up1hs1Bg0SFOCU.19t1Ep1FY0iMOCVUOAVk0DI1hs1lYlBX0lFXGOAVN19d1Ex0UV09QOCUtlEX80BBlDUWO9UOO8Vr0U60R2O9VM0EF0RI0UMlCXO0EUO9U2OEUu0BQOBUPl8Ue0y60.20lB0iFOBVslEVe0lI0iM0yU0.QlAVW1QoOFUI1ul1z.1Uc0v6O9UnOBUX0y31Oo1T_1wc1_k0BF0vBOBVGOCV01Ad1z_0vJO9Vl1u_1ElOCVV0xN1Ok1A.l8XWlAXe1ExlCVm0_U1TwOBUQ0lRODUv0w60u2l9Xm0OB0QFOFVtOEVOlBXu0eJODUw0wV0gNlAVu0uROEUJO8UR0920B60PBOFVPO8U30RF0xN0vJlDUuOFVu0vR0xV1jl1A_O9Uo1CY0.6lFUm1ll0u21VwO8UY1Ck0hBOBV11AwO8VH1Tc0UE1yw1Fc0UI1wwO9VmOBVW1DY1V_1yo1Ts1wc0EMOAVflBa80PV0yRlEaGO8UCO9UhODUDlCa0OFVA0C20B60SA0REl8Y80iQ0yJ0xNl9Z8lCaOOFUi0S70hUOBU40U3OAVB0yF0_BlDZ00iM0kIOFVg0yV0_RlAY0OCUK18x1v_1zk1Ap0l7OFUZOEUp0B31zl1gp0BB1vlOCV2OFVI1ex0hF19l1ux0hN1DlOEVnOCVX1w.0xJOBVC1D.ODVh1gh0lQlFae1ehl8aW19xl9amOCUE0kU083lEYGOAUj0uI0F7lCYO0.M0eA0lEOBUFlAau0VV0ORlFZG0v2O8UkODUL0w6OBVD0AE09AO8Vi0AU09Q0vIO8U5l9ZO0wM1Uh1Fk19Y1St0h2OBUa0O7OAUq1kY1.s1vk0DAODVJ1iY0BE1ShOBV31.Y1Ut0OJO8VY19s1vcOBVo1F_0fMl8bGO9VR1_g1yw0lQOCUSOBUxlFb8lAb00jVODVQ0A30.E0OIOEVv0wA0gRlBYW0F70QJOCUT0lV0VNOAVwlEYelFbO0F70830VMODUM0lUOCUyO9U60FF08B0eQ1UZlFZelCZW1Rh1Ss1Vc096O9UrO8Ub0j21Rs1Fg1Uc1CY0QEOAVK1hc0OBO8V41Cs0TIlDbeO9Vp1FY1kg0eMO8UzOAVZ1io1l_1Rg1Uk0.UlEZuO9Vx0DElFbWOBUU0iQ0z6OCU70FAOAVS0lI0TUl8Zm0.20VQ0jM1EllFYmO9UNlDYu1Tg18p1Vc0S2OCUc0h6O9Usu1U01El1Vg18p0iAOCV5U2UV1Tg0hEO9VL18l1Ehu3UV1Vo0BJ1TkOCVaU0U0O9Vq1Ex18Z0wM1VojAU5jBU408RiFTui8TmU4U_1AA1To0EV1B2U6VTjDU7u7VT1x71DQ1zVj9U619I1wFu5U_1vN;add $496"ZO"$496"Ye"$16,%r9"Ya";jne 0b;"YN"\n"Ze"3072\n.type g15_15_15,@"ZS"g15_15_15:;push %rbx;mov %rdx,%r8;mov %rdi,%rbx;sub $-128"YS"$128,%ecx\n0:;lea (%rbx,%rcx,1),%rdi;lea (%r8,%rcx,1),%rdx;lea 256"Ym"0;lea 256(%rsi),%r9;lea 512(%rsi),%r11;lea 768(%rsi),%rax;kQ P0TWO1T_O2TWO3Tl23GP5Td22O2IT2HX21a2JfPBTlOCUS25tPETsOFTm20BO1TX0nQ0lhO3T.OCUD20325p0pc0ZZO5UE0r20XV0.I0bpP3T_O1TYOFUT0nOO5To0.APBU50ltOFTn0pJOEUU0_s0.gOFUF0nU0.oO1U00na0nYP1UK0p30ZBPBUDOFTZ0.QOEUV0nV0rIk3TZOFU10_A0Le0nZ0Xt0.cO5Ta0rSPEUSOFTp0bRO5UG0lJ0Lm0r2O1U30phO5U20rWOBUH0po0bdSFTW0h3O5Tb0ptkBTo0lB0nYO3UI0rUOFTq0.gkETh0bRO5Tc0lJkFTw0po0XdS1TX0XB0Z30nsO3Tr0pJkEU10rR0ZhO1U4OBTs0XZO3UJ0Zp0p3S3TY0nd0bVk1UG0pB0ZtS5TZ0LqkFU90rBO3U50JW0pdOEUK0ng0XpO5TeO3Td0JSO1Tt0_30pR0xJkEUO0bRk3UV0rSSBTa0psOFU60ld0pZ0hBO5UL0neSFTbmBTk0rm0.s0b3O3Tum5Td0JH0XJO1UM0rBOETf0noOFU70_U0rd0bR0pgOETvm3Ts0.Y0H1OFTg0ZJ0pRmBTz0.UO1U80_g0nYO5UN0r00roOFTwSETcm5UC0ZB0_sOEThmBU50na0_Q0rhO1U9O3Tx0.I0nc0bVSFTd0.AOEUO0HX0rtm1UK0JGOFTi0nR0_20bpmBUR0.UOEUA0_YS5Te0rs0XdOFUP0.o0L80pgsETZS5TfO3Tj0n3OBUB0ZR0hdsFTg0pV0xZO1UQ0npO3Ty0ph0ZJOBTk0rt0bBs3TvOFUCs5To0rd0pUU9T_0pZO9Tz0X30JgU8U50LISFTg0rQO1URUATs0rBU4Tl0nmUCUKU2USU6TWU7Td0H1U0UD0ptUDUZ\n"
"add $300,%rcx;cmp $1028,%rcx;."Zm"0b-.-4;kQ 700;pop %rbx;ret"Zh" 11;.skip 512\n.type g13_13_13,@"ZS"g13_13_13:\n.macro hA o,r;.if (bX+\\o)<64"Zf"4*(bX+\\o)-128(%rdi)"Yd"elseif (bX+\\o)<128"Zf"4*(bX+\\o)-384(%rax)"Yd"else"Zf"4*(bX+\\o)-640"Zk"\\r;.endif"Za"hB o,r;.if (\\o)<64"YP"*(\\o)-128"Zv"m\\r;.elseif (\\o)<128"YP"*(\\o)-384(%r10)"Yd"else"YP"*(\\o)-640(%r11)"Yd"endif"Za"hP a,b,c;.if t==0;vmulps "ZP"b,%ymm\\c;.else;vf"ZB""ZP"b,%ymm\\c;.endif"Za"hS r,d;"Zt"mm\\r,4*(bX+\\d)-128(%rdx);.endm;sub $-128,%rdi;sub $-128,%rdx;sub $-128,%rsi;lea 256(%rsi),%r10;lea 512(%rsi),%r11;lea 256(%rdi),%rax;lea 512(%rdi),%r8;.macro hT o;.if (\\o)<64;"Zg"7,4*(\\o)-128(%rsi),%"Zr"12;.elseif (\\o)<128;"Zg"7,4*(\\o)-384(%r10),%"Zr"12;.else;"Zg"7,4*(\\o)-640(%r11),%"Zr"12"Zi"ndm;.irp f0,91,0;bX=\\f0;hA 13,13;.irp t0,0,1,2,3,4,5,6,7,8,9,10,11,12;t=\\t0;hB 13*t+5,12;hP 12,13,1;hA 52+t,14;hP 12,14,6;hB 13*t,11;.if bX;hA 78-bX+t,15;hP 12,15,10;.endif;"Zg"7,%ymm11,%"Zr"12;hA 0+"Yn"0;"Zg"7,%"Zz"1"YK"3;hA 39+"Yn"5;"Zg"7,%"ZR"1"YK"8;.if !bX;hA 78-bX+"Yn"10;.endif;hA 26+"Yn"2;hT 13*t+2;"Zg"7,%"Zz"15,%ymm15;.if t<12;hA 14+t,13;.endif;hP 12,15,4;hA 65+"Yn"7;"Zg"7,%"ZR"1"YK"9;.endr;hS 3,5;hS 3,13;hS 4,15;hS 4,31;hS 0,0;hS 1,18;hS 2,26;hS 8,44;hS 8,52;hS 9,54;hS 9,70;hS 5,39;hS 6,57;hS 7,65;.if bX;hS 10,-8;.else;hS 10,78"Zi"ndr;vzeroupper\n"
"ret\n"Ze"496\n.globl "Xe"\n.type "Xe",@"ZS""Xe":;cmp $7,%r8d;jne .Lfast;cmp $7,%r9d;jne .Lfast;{vex3} {disp32} vmovups 56"Zv"m6;kQ w2UL;cmp $7,%ecx;jne .Lfast;kQ w3USrFU2;vmovups .Lm7s"Yu"m1;kQ rDU9x0UZNcWgAUGg7UINY9y4UDOCUK;{vex3} vshufps $177,"ZK"2,%ymm11;kQ 2ec;vmaskmovps 168"Zv"m1,%ymm2;kQ r5U42Ox02d2wQOCU62.62Rh2u.0au;vpblendw $204"Zx"m3,%ymm4;vpblendw $51"Zx"m3,%ymm13;"Zw"$177,%"Zz"3;kQ xDU70iy0J505zP0U0g5UB0JfgCU00qb05vg5UP0pP;vpblendw $51,%ymm13"Zx"m7;"Zg"170,%ymm13"Zx"m0;kQ gDUd;"Zw"$177,%ymm7,%ymm7;kQ 00.0y5rCU70yf00xgCUE0Ca0yPgCUkFH41V4FgggFUW;{vex3} vpshufd $177,%ymm6,%ymm6;kQ 1gxDMQU1U0JKf2rK2C5g9UN2ym;{vex3} "Zt"mm14,28"Yv"2qx0Og;{disp32} "Zt"mm6,56"Yv"2DHg6UL0vMg9Ui2p.0O60Ro2JFg9UUgDUb0R_0Ow06e0DIr9US0RF0dLO8UmgDUgg6UZ0Np0D4yDUR0dD;vpshufd $177,%"Zr"11;kQ 0je0Gw0vz;.byte 15,31,0;kQ O9UYODUf0fuFLn1ic06GF.V0e4DnY;{disp32} vmovdqu %ymm9,84(%rdx);{vex3} vshufps $177,%ymm3,%ymm3,%ymm12;kQ 1_T0IJ;{vex3} {disp32} "Zt"mm7,112"Yv"1C1;vmovdqu %ymm0,140"Yv"6u3;.byte 102,144;kQ o8Ug;vpalignr $12,%xmm8,%xmm15,%xmm11;kQ oBUj;ret"Zh" 6\n.Lm7s:.long -1,-1,-1,-1,-1,-1,-1,0"Zh" 6;.Lfast:cmp %ecx,%r8d;jne .Lother;cmp %ecx,%r9d;jne .Lother;cmp $13"YE"13_13_13;cmp $15"YE"15_15_15;cmp $23"YE"23;cmp $31"YE"31_31_31;cmp $45,%ecx;je d51d45_45_45;cmp $50"YE"50_50_50;cmp $63,%ecx;je d51d63_63_63;cmp $100"YE"100_100_100;.Lother:jmp cg2;"
""Ze"2560\nw50:;mo"Xc""YL"3cP3tT3kx3..;mov $3,%r10d"Zh" 6\n0:;vmovups 2"Zb"m8;kQ P9U0;vmovups (%rsi,%r8,1),%ymm10;kQ OBUoOCU0VAU80A7V9U00vA0wE093IfoPDUoOAUpVDUGOBU1O9UqV8UO0uM0jQ0eUIOZICY;VT 8,"ZI"OCVAP8Va"YP""Zb"m10;kQ 0zI0OAODU2V8UWVAUe0QEPBWM;vmovups 6"Zb"m9;kQ 0O30Q7IeYIRsIDY;VT 8,"ZI"O8UrOAU3VBUmV9Uu"YP"8"Zb"m13;kQ 0hI09U0fMP9mmOAUO0BQVDV80f2;vmovups 50"Zb"m11;kQ 0j6V9V009B0DFP8nYOAUPOCVB08R0hM0BV0eIPCp6;vmovups 52"Zb"m10;kQ VBVO_xFFIBkIzkIvk;VT 11,"ZI"PBoK_hJF_f3F_z7FVBVWO9URODVC_eBFV8VGO8UQ0A60B20QFVAVe;vmovups 54"Zb"m8;kQ _wNFIhgIigIeg;VT 10,"ZI"OAVDV8Vu0eUVCVm_iRF0SI0OM_uVF;vmovups 24"Zb"m9;kQ O8UC0iQV9W8OCU_PAdOVAW00A209F0ABPAeA0RBOCU.0960ARVAWG;vmovups 26"Zb"m11;kQ ODUD0RN0BVP9ey0QJV9WW"YA"2"Zb"m8;vmovups 28"Zb"m12;kQ VCWeOAV0ODUE0iE0S7VBWO0fAPCw80P3OBUaOAVMVCX00u6O9UF0eE"YA"4"Zb"m13;kQ 0iA0y2"Zu"0"Zb"m10;kQ V8X8PCfkVCWmPBww0QMO8V1VAWu0AU0SIOAVNVBXG0CQO9Ub0hQ"YA"6"Zb"m12;kQ 0jUP8xi0RIOAVOVDXOOBUcV8XW0u2VCXe0eA0y60iEP8yUOBVP"YA"8"Zb"m12;kQ V8XmOAUd0yU0eI0iMVCXu0TM0uQ;add $16"ZO"$1024,%rcx;add $800,%rsi\ndec %r10d;jne 0b;kQ P8w8O9UaPAww"YA"4"Zb"m11;kQ OCVM08B"YA"2"Zb"m13;kQ 0T60O2O9UbVBUO0QI;"Yo"mm15,-32(%r11);kQ 0RM0DFO9VN0RU1Lm;"Zt"mm12,"ZX"kQ 0QQ1ci14m1ta;"Zt"mm9,20"ZX"kQ VAUGUCU0UBUo;"Yo"mm14,-64(%r11);kQ VDU8V8U0;add $3"YZ" $400,%rdx"Yb"9;mov $12,%eax"Zf""ZD"8;kQ 1e31u7"Zf"4"ZD"9;kQ 1fB1vF"Zf"8"ZD"10;kQ 1gJ1wN"Zf"12"ZD"11;kQ 1hR1xV"Zh" 6\n1:;mov $3,%r10d"Zh" 5\n2:;kQ O8UCO9UDlAW0OBU_lCW8ODWY0C60A20wAOEU.OFVm0yEl8U80yNlBWG0wJ0SV0QROFU00R2lCWOlAV80S6lDV00iF0hBO9WZOEVn0hJ0iN0SU0RQlEU01zp1wlO9UO1U_1Oc0R60y3OBUoO9VA1wo1O_0yF1zo1U_0yBOBVyO9Va1Qo1u_0yN1ToOFWkO9WM1_k0yIOCVo1TkODWa1_x0hRlBWW1QwlAWe1ud0UUl8UGlFWuOEUE0h30g7O9V0OEUF0RA0QE0AN0BJl9VGlCUO0RR0QVlBWm0l7OAUPODV10h30RB0VFlEVOODVp0VN0RJODWb0VV0RR1e_OBU11vs1_k0z31isOFVB0R7OAUp1fk1ut0RBOBVz1ys1kg1y.0wFOAVb1u_1fk1kg0QNOAWlODWN0xJOBVM1U.1iw1eol8X0OAW91Pd0lVODUalFX8OEW809Rl9UWOCWw0.E0V70O30uA0lNlDXGOBWx0eJ0FVOEU2OFVN08Rl8XOOCUb0zB0uF0D3lFVe087lCVW0jI0eM0uUOAUQ0zQl8Ue1es1il1lx1fg0U70h2OEVCODUq1Sl1eh1fx1Vt0hBOBV_OEVc0jE1it1vg0jIOAWm1ltOEWO1uk0zM1eslBXel8XW1fc1ih1lp0QQOFUc0SV0x7OEWyOAVOO9WAlCVm0u30hE0eAlDXm0RMlFXu0eR0OIOAUd0hVO8WBl9Vu0l60j2lBUuOEUROAVP0jA0lEOAU30DI0FMO8Wz0DQ0FUlDUm1h.1jZ1iw1fg0w70E2OAUrOFVD1zx1iY0eB1xZOEVdOFV.1fg0AE1zh1fZ1ix1x.0uNO8Wn1D_1BsOBWP0kI1vY1yw0OV0_R;add $16"ZO"$1024,%rcx\ndec %r10d;jne 2b;kQ O8WwO9W8lAU8OBUalCU0lDUO0SIOEVM0CQ0QMOFUb0AU"Zf"20"ZD"9;kQ l8UG0y20w60u3U0U00gFOBVN0zE0iB"Zf"16"ZD"10;kQ 0uA"Zf"24"ZD"12;kQ OEW90z7OBWx0uQU2Uo0zUiFTu0eJiBTm0jN;"Zt"mm1,"ZX"kQ U4Va1w21vA1yI;"Zt"mm3,20"ZX"kQ 1vF1w7U6WM"Zf"28"ZD"8;"Zt"mm5,40"ZX""Zt"mm7,60"ZX"kQ 1uQ1yN1uV;add $7"YZ" $800"Ye"$16,%r9"Ya";jne 1b;"YN"\n"
""Ze"448\nf3:;mov $25,%eax"Zh""YT"P0Val1U82G8l3UOl4U0P5ViP6U020Tl8UWl9UG05UGWflBUm2mm26rHWvPFU82rI0Fs38Y9gZLgZ2se0GIPEVqP3UOl0Ue2M40F42MQ058l9Uu0Vg0Lol0VOP5UG0.Ql9V8HUz0L6GUj9xZLxZlBVGlFVW05e0Eml0Ve0UA034l9V00Ls0pt0rQ0UUP5Vyl9Vm0_IPEUW0LI0JQlBW0l9Vu0rV0Jg0LoPFWCl3W8P9W40580_4l5WOGf30v8HfF0Uf0vU0_slBWu0.o9mWLmWl0WG0EO0Pnl3WW09GlEWeP5Ue0rq0.S0b7P9Um0lBl0Wml3XG0FG0rglEX805OlFXOPBWK0vOGRM0vhP0WS0xG0xp0f7HRE9rWLrWPFUul5Xm0hBl3X00GH0VPlEYeP5Wa0xS0vqlBXWl9Xe0.s0V6P3V00mU0GAGriHra9RYLRYlBXul9Y00.glFYO0mo0Jsl0Y80ph0LUPBV8l9YW0rp0Rs034PFWi058l0YG0VU0h7l9Yu0lB05G0RgPEWq03O0Vol5Ym0RPP3VG0VHH_0l9ZOG_ilFZ8l5Z00Uo0p70Jr0_B9BWLBWPFWylBZG0UTl0Ze0Jg0_I0pQP5VOl9ZW;"Zj"f128 384"Zv"m14;kQ 0F8;"Zj"f128 784"Zv"m3;kQ 0LslBZu0rg054P0Yi0.o;"Zg"240,%ymm3,%"ZR"11;kQ P3X80VUlEZm;"Zd"2,%ymm7,%ymm9;kQ 0bR0lJ;"Zq"mm2,%ymm7,%ymm5;"Zq"mm1,%"Zz"15;kQ lEU0;"Zd"10,%ymm6,%ymm2;"Zq"mm10,%ymm6,%ymm7;kQ lAUGGmO1dS;"Zd"1,%"Zz"2;kQ 1l4;"Zd"12,"Zy"13;kQ 1L_2WB2ZN;"Zq"mm12,"Zy"9;kQ 1PxlCUOl4U85Na4Nq4_V2375_x1P.;"Zw"$85,%"ZM"9;kQ Hmq1_v3tT9MVLMV;"Zw"$255,%"ZM"6;vmulps 1632"Zs"m6,%ymm13;vf"ZB"1568"Zs"m9,%ymm13;"Zw"$0,%"ZM"6;kQ 2Wc;"Zw"$170,%"ZM"11;vf"ZB"1600"Zs"m11,%ymm13;vf"ZB"1536"Zs"m6,%ymm13;kQ PBXG20P203;"Zg"240,%"ZR"15,%ymm12;"ZQ"m14,%ymm15,%ymm14;kQ PFYq1Ex1Up2ZwlDUe23f0Rhl3UWoCU00xKl4Uu0VR0.8lDUm;vextractf128 $1,%ymm12,400(%rdx);vpsubd .Lqx(%rip),%"Zr"12;VT 12,-24544,cx;kQ 0F1P3Yy0VdPCXO0B50RxlFV80yhH3JlBVGG3t0pR9DTLDT0pclFVOlDVe0y70ywP4ZClBV00yM0p30pAPCXePFZ4P3XW0Jh0VRH4llDVW0JN0VBG4t9zULzUlDVm0Jx0VdlBW0lDVu0qA0J7l3WG0V3lFW80yMlDWO0yhPBXm0K30qRlFWe0qal4WW0S7PDZS0yuPCXuP3ZK0390xh0BLl4Wu0pRlFWm0pd0xx0B5lFXW031HDll3X8GDJ9qULqU0yel4XGlBXO0zO0y60z20CvP3ZalBX00yM0zA0Db0pBlCXuPBY0lDXe0B70xN033l4Y8PFZi0Rh0FP0JRlCYGlDXm0Fd0Jd0RxP3Y8H.iG.q03f9zULzU03xl4YmPDZqlBYO0Db0.2lCY00p603NPBYG0FBl3Z0lFYW0Bv0xN0zBPCYOl4Yu0yKPFZy0.80B50D1l3Z8l4Ye0DP0Bf0.O0yePDYWHFll4ZGGFF0Fb0Cv9pULpUl4ZWl3ZelBZO0ze0DL0y60.2PCa4;"Zq"mm10,%ymm5,%ymm15;kQ 0C9lBZm;"Zd"10,%ymm5,%ymm4;kQ lAZu;"Zj"f128 1584"Zv"m5;kQ 0zw0yO0yc0i20j61FD;"Zd"6,"ZK"11;kQ 57o;"Zj"f128 1184"Zv"m13;"Zq"mm6,"ZK"10;"Zq"mm1,%"ZR"15;"Zg"240,%ymm5,%"Zz"4;"Zq"mm0,"ZJ"6;kQ 1wA;"Zw"$85,"Zy"5;"Zd"1,%"ZR"13;kQ 1Vh;"Zd"0,"ZJ"11;vmulps 1568"Zs"m5,%ymm1;kQ 1sw5wy4wq;"Zw"$255,"Zy"0;kQ 1Vd;"Zw"$0,"Zy"5;"Zw"$170,"Zy"6;vf"ZB"1536"Zs"m5,%ymm1;vf"ZB"1632"Zs"m0,%ymm1;vf"ZB"1600"Zs"m6,%ymm1;kQ 47k5ke1yE4ky1wt631;vperm2f128 $33,%"Zz"9,%ymm5;"Zg"240,%"Zz"9,%ymm0;kQ CqO15S;vmovsd 384(%rsi),%xmm2;vmovhpd 784(%rsi),%xmm2,%xmm2;vmovsd 1184(%rsi),%xmm3;vmovhpd 1584(%rsi),%xmm3,%xmm3;vshufps $0x88,%"Yw"m4;vshufps $0xdd,%"Yw"m9;vfn"ZB"%xmm9,%xmm4,%xmm6;kQ L9P;vmovups %xmm6,0(%rdi);kQ 1NW;vextractf128 $1,%ymm8,1200"Yv"o8X8;vpsubd .Lqx(%rip),"Zp"8;VT 8,-24544,cx;add $1600,%rsi;add $1600"Ye"$16,%rdi"Ya";jne 0b;"YN"\n"
""Ze"1984\nf5:;mov $13,%eax;mov $400,%r8d;mov $8,%r9d"Zh""YT"l0UOf1Vil2UGf3Uw2XG2ZKf6U8f7WUMJuMdzMl"Xb";vmulps 528(%rdi),%xmm1,%xmm8;kQ 2da2celBU021m27qfEU026y;vmulps 328(%rdi),%xmm3,%xmm2;kQ 0_g;vmulps 128(%rdi),%xmm6,%xmm1;kQ 23Ol3U8;vmulps 728(%rdi),%xmm7,%xmm0;kQ f7Uo0_y"YB"96(%rdi),%"ZR"1;kQ Idx"YB"296"Yl"m7,%ymm2;kQ 0tO0tMf7Va"YB"496"Yl"m7,%ymm8;kQ 0tm0tIIdxf7WM0tc0tqfBUGl3Ue"YB"696"Yl"m7,%ymm0;kQ Id"Xb";kQ lEUWf7Wc0xy0hhfBV20hN0xOfBVq0hJ0xm0dd0tqlBUulEUmf7VA0dNf3UO0tQ0p_0ZhItCf7Vy0dJ0toItCf7Wk0ts0ddItC;VT 3,928,cx;kQ l7V0lBV8f3UW0pf0p_fEW40_H0_oMZxf3VI0pL0pQMZxf3Ws0ps0pbMZ"Xb";kQ lEVGlBVOf3Uef7W_0p_0Zhf3WC0ts0ddf7VQ0dN0ZJ0po;"Zq"mm0,"Zp"14;kQ BlE0tQAlUACjAMz;"Zd"2,"ZC"10;"Zd"0,"Zp"0;kQ BMX1WR;"Zq"mm2,"ZC"5;kQ 1Q156u1p9BC51uhATM;"Zd"10,"ZK"3;kQ 46SBTo1SH1nY;"Zq"mm4,"Zp"15;"Zd"4,"Zp"6;kQ 1s3g9VYgCUm1dtg5WK;"Zd"9,%"Zr"1\nkQ gBX6\n"Zq"mm10,"ZK"4\n"Zd"11,%ymm5,%ymm8\n"Zw"416(%rcx),"Zp"6\nkQ 13z\n"Zw"416"Zs"m1,%ymm7\nvf"ZB"384"Zs"m6,%ymm0\nkQ 6W3\nvf"ZB"384"Zs"m7,%ymm15\nkQ 6V26D3CSh\nvmovups %xmm10,0(%rsi)\nkQ CE8\nvmovlps %xmm2,400(%rdx)\nkQ Cvl\nvmovlps %xmm11,0(%rdx)\nvmovhps %xmm2,600(%rdx)\nvmovhps %xmm11,200(%rdx)\nadd %r8,%rdi\nadd %r8,%rdx\nadd %r9,%rsi\nmov $800,%r8d\nmov $16,%r9d"Ya"\njne 0b\nkQ 700\nret\n"
".macro blk128 nm;"Ze"3392\n\\nm:\nmov %r9,%r11\nlea 2048(%rdi),%r9\nmov $32,%eax\n"YH"7Tu"Zh" 6\n0:\nmov $256,%r10d"Zh" 5\n1:\n.irp pn,0,1;kQ O8UGO9WGlAY0OBYGlFYOlDY8OEaG0TEOCU80A20QA0zM0D6O9WHl8YG0gR0wIOAYHOBaH0lM0eIOAUH0l60e20OAlAU80jV0VEODU00uQOEW8l9W00.Ul8U018.1Al1Pp0y3lFW81Vt0z6OCW019l1et0RB1Fp1gl0yEODY81QxOCY019l1Fp0iN1OtOEa80RJ1ghlBYWlCYeODa01ex1VZlFYm1Pt0jROEUIO9aI0eUO8YIOAWIODUJ0BI0RQ0hA0h3lBYu0iE0i7OEU90R70V30SU0CMOAYJODWJl9WG\np"Zo"64(%r9)\nkQ 0VBOCaJl8UO0RF0lI0hM0BVlDUGOAU10FRlBWO1h_1ep1jx1fg0g30F7OFW1OEW91xh1vp1e.0wFOFY11vh1x.1jx0iBOCY91Dx18p0FN0gJOFa9OCa1kAU01BxlBaG1zt1uZ0EU\nvmovups 32"ZD"14;kQ 2k_IkgkEUW19Z"Yt"60"ZD"9;kQ 0f.IfxIkg;VT 10,-224,11;kQ OAYOO9aO\nkQ 0ORlCa8lEa00UQO8UO0kI0C6ODaP0iM0E2OAWO0kA0iEl8UWOEUP0SUlAaOOCWP0g7\n"Zt"mm15,-32*\\pn(%r11,%r10,1)\nkQ O9UA0h30QVOFYPlEWW0RR1Os0BB0xJ0wNlBUeOFU20AF1_h0Q3lCWe1y.1RsOAWA0V71hcOFW21_t1y.0VE1egO9YA0jAOFY21yt1_h1O_1Rc0TM0wJODaA1RdOAWQOFa2OBYQ1yp1OZ0SUODURlCaWO9UQ0S21_xOFaQ0EQ\np"Zo"192(%r9)\nkQ lEaeO8YR0U60iA0yI0_Ml9au0_V0kEOBWROEU3lAWu0yRlCam0S30CI0P70yAOFaR0vElDWm09M1jl0vVO8UB0yRl9UulCUm1g.19w1CY0B20l7OBW31zYOFWB1yx1v.0eB1wYOEY30uFOBYB1j.1yY0FIO8a3OFaB1Ds1vk1gx1Ag1vZ1yd0_M0AU0TQ\nadd $256,%r9\nadd $16+96*\\pn"ZO"$256+1536*\\pn,%rcx;.endr;cmp $64,%r10d;je 5f;cmp $256,%r10d;je 7f"YQ"192,11,SI,-512;jmp 9f;7:"YQ"192,11,SN,-512;jmp 9f;5:"YQ"192,11;9:;sub $64,%r10d\njne 1b\nSX SA,0,11,-512;kQ i8U0i9UmiAV0\nvaddps 160(%r11),"ZJ"11\n"Zw"$0,"Zp"12\nkQ EC0U0U0\n"Zw"$255,"Zp"14\nkQ iFUW\nvaddps 224(%r11),%"ZA"9\nkQ iDUGEkP\nvaddps 32(%r11),%"Zz"13\nkQ E_TU6Um\nvaddps 96(%r11),%ymm15,%ymm10\nkQ U7Uu\nkQ AR_BRwES4U1U8\nkQ 1ldBjo\n"Zw"$170,"Zp"11\n"Zw"$85,"Zp"15\nvpand -128(%r11),"Zp"8\nvpsubd -160(%r11),"Zp"8\nvpmaxud -96(%r11),"Zp"8\nkQ Ajw\n"Yo"mm8,-96(%r11)\nkQ El8U2UG\nkQ 1EtERLU5Ue\nkQ E.CU3UO\nkQ GTwHToEBH1E.\nvperm2f128 $1,%ymm15,%ymm15,%ymm8\nkQ 1FsU4UW\n"Zt"mm13,0(%r11)\nVS 0,-192,11,12;"YH"7Tu\nlea -2048(%r9),%r10\ncmp $2,%eax\ncmove %r10,%r9\nadd $1536,%rdi\nsub $8192,%rcx\nadd $256,%rdx"Ya"\njne 0b\nkQ 700\nret\n.endm;blk128 f128n;\n"
".macro T48c i,j\nvaddps 32*\\i"ZD"\\i,%ymm\\i\n"Zl"m\\j,%ymm\\i,%ymm\\i\n"Yo"mm\\i,768+32*\\i(%r9)\n.endm"Zh" 12\n.skip 64\n.type t48,@"ZS"t48:\nmov %rcx,-8(%rsp)\nadd $112,%rdi\nadd $6912,%rsi"Zh" 6\n0:\nlea 400"Ym"0\nlea 800"Ym"1\nlea 1200(%rdi),%rcx\nmov $4,%eax"Zh" 5\n1:\nkQ P8L8PBd0TEUKbDUKSAUKPCd8O9UK2SI2R22h62iMP9382iR2hBPAL02RF2SVOCTyPB301yw1SoODTa"YC"TaSFTy1.o1ks0D7PCv0PDv81V_1Ew0_NTEUi0iB0jRbFUi0zV0yFOEUiSFUi"YD"TaTCTy1"Yy"bCTabFTy"Yk"P8LuPBdm0QUTEULO9ULbDULPCduSAUL"Xj"3u0hB0iRPALm0RF0SVOCTzODTbPB3m1j_1yw0l3SETb1So1DsSFTz"Xk"vmPDvu1Ew1V_0_NTEUj0iB0jRbFUj0yF0zVSFUjOEUj0"Xd"bTCTz1"Xa"bbFTz"YM"P8MePBeW1Vc0QUTEUMbDUMSAUMPCeeO9UM"Xi"4e0iR0hBPAMW0RF0SVOCT_PB4W1yw1SoODTc"YC"TcSFT_1.o1ks0D7PCwWPDwe1V_1Ew0_NTEUk0iB0jRbFUk0zV0yFOEUkSFUk"YD"TcTCT_1"Yy"bCTcbFT_"Yk"P8NOPBfG0QUTEUNO9UNbDUNPCfOSAUN"Xj"5O0hB0iRPANG0RF0SVOCT.ODTdPB5G1j_1yw0l3SETd1So1DsSFT."Xk"xGPDxO1Ew1V_0_NTEUl0iB0jRbFUl0yF0zVSFUlOEUl0"Xd"dTCT.1"Xa"dbFT."YM"P8O8PBg01Vc0QUTEUObDUOSAUOPCg8O9UO"Xi"680iR0hBPAO00RF0SVOCU0PB601yw1SoODTe"YC"TeSFU01.o1ks0D7PCy0PDy81V_1Ew0_NTEUm0iB0jRbFUm0zV0yFOEUmSFUm"YD"TeTCU01"Yy"bCTebFU0"Yk"P8OuPBgm0QUTEUPO9UPbDUPPCguSAUP"Xj"6u0hB0iRPAOm0RF0SVOCU1ODTfPB6m1j_1yw0l3SETf1So1DsSFU1"Xk"ymPDyu1Ew1V_0_NTEUn0iB0jRbFUn0yF0zVSFUnOEUn0"Xd"fTCU11"Xa"fbFU1"YM"1Vc0QU\nadd $24,%rdi\nadd $24,%r10\nadd $24,%r11\nadd $24,%rcx\nadd $1152,%rsi\ncmp $1,%eax\nje 4f\ncmp $3,%eax\nje 3f\n"ZT"\n"Yo"mm\\i,32*\\i(%r9)\n.endr"Ya"\njmp 1b\n3:\nmov -8(%rsp),%rax\nvmovups (%rax),%ymm8\nvmovups 32(%rax),%ymm9\n.irp i,0,1,2,3\n"Zj"ss 4*\\i"Zk"10\n"Zl"m8,%"ZA"11\n"Zl"m9,%"ZA"12\nT48c \\i,11\nT48c %(4+\\i),12\n.endr\nmov $2,%eax\njmp 1b\n4:\nkQ P8vuPBwWTEUkbDUkSAUkPCweO9Uk"Xi"v80iR0hBPAvm0RF0SVOCUjPBv01yw1SoODUi"YC"UiSFUj1.o1ks0D7PCxGPDxO1V_1Ew0_NTEUl0iB0jRbFUl0zV0yFOEUlSFUl"YD"UiTCUj1"Yy"bCUibFUj"Yk"0QU\n"ZT"\nvaddps 32*\\i"ZD"\\i,%ymm\\i\nvaddps 768+32*\\i"ZD"\\i,%ymm\\i\n"Zt"mm\\i,(\\i-\\i/4*4)*192+\\i/4*32(%rdx)\n.endr\nsub $4608,%rsi\nadd $1504,%rdi\nadd $768,%rdx\nadd $16,%r8\ncmp %r8,%r9\njne 0b\nvzeroupper\nret\n.size t48,.-t48\n.purgem T48c\n.noaltmacro\n");
__asm__(".text;.p2align 12;.skip 1280");
__attribute__((aligned(64),used))static void cg2(CF*a,CF*b,float*c,int M,int N,int K){
if(__builtin_expect(((M^N)|(N^K))==0,1)){switch(M){case 13:g13_13_13(a,b,c);return;case 15:g15_15_15(a,b,c);return;case 23:g23(a,b,c);return;case 31:g31_31_31(a,b,c);return;case 45:d51d45_45_45(a,b,c);return;case 50:g50_50_50(a,b,c);return;case 63:d51d63_63_63(a,b,c);return;case 100:g100_100_100(a,b,c);return;default:break;}}
else if((unsigned)(M|N|K)<256u){switch(((unsigned)M<<16)|((unsigned)N<<8)|(unsigned)K){case (48u<<16)|(48u<<8)|100u:g48_48_100(a,b,c);return;case (16u<<16)|(128u<<8)|128u:sg16(a,b,c);return;case (128u<<16)|(16u<<8)|128u:sg128(a,b,c);return;default:break;}}
fl(a,b,c,M,N,K);}

#else
void challenge_gemm(const float*a,const float*b,float*c,int m,int n,int k){
for(int i=0;i<m;i++)for(int j=0;j<n;j++){double z=0;
for(int q=0;q<k;q++)z+=(double)a[(long)i*k+q]*b[(long)q*n+j];
c[(long)i*n+j]=z;}}
#endif
