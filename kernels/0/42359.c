/* Terry-Ding MIT on #42343. Reuse blended columns at 7 and the free registers among terminal 13 stores. */
/* Terry-Ding MIT. Opposite-depth witnesses, complete tiny-input widening and fallback. */
/* Terry-Ding MIT on #40749. Recover the 15 row projection from two overlapping windows. */
/* Terry-Ding MIT #40576. Merge independent vector loads and arithmetic, retaining each check and complete FP64 retry. */
/* Terry-Ding MIT #35755 #35158 #35108 #34802 #34309 on isultanov #34087. Interleave checked partial stores.
 * C-relative panels and dispatch and 7 placement after SohaibAli9 #34898 (MIT). Rectangle registers after Violet_Turner #34540 via #34898 (MIT). */

#pragma GCC push_options
#pragma GCC optimize("no-fast-math","fp-contract=off","no-unroll-loops","no-tree-vectorize")
static inline double egX(const float*p){unsigned x;__builtin_memcpy(&x,p,4);unsigned m=x&0x7fffffff;
return m>=0x800000?(double)*p:(x>>31?-(double)m:(double)m)*0x1p-149;}
#define EG __attribute__((noinline,used,noclone,no_reorder,section(".text.eg15")))static void
EG egExact(const float*a,const float*b,float*c,int M,int N,int K){
for(long i=0;i<M;i++)for(long j=0;j<N;j++){double v=0;
for(long k=0;k<K;k++)v+=egX(a+i*K+k)*egX(b+k*N+j);
c[i*N+j]=v;}}
#pragma GCC pop_options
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
#define Zd ";vbroadcastss "
#define Ze ";.endif;.e"
#define Zf "vblendps $204,%ymm"
#define Zg ".p2align 12;.skip "
#define Zh "vblendps $"
#define Zi "\n.p2align"
#define Zj "%ymm0,%ymm"
#define Zk "(%rsi),%ym"
#define Zl "ymm12,%ymm"
#define Zm "vbroadcast"
#define Zn "byte 15,133;.long "
#define Zo "%ymm4,%ymm"
#define Zp "(%r8),%ymm"
#define Zq "vaddps %ym"
#define Zr "(%rdi),%ym"
#define Zs "ymm13,%ymm"
#define Zt "ymm11,%ymm"
#define Zu "ymm10,%ymm"
#define Zv "vmovups %y"
#define Zw "refetcht0 "
#define Zx "%ymm8,%ymm"
#define Zy "vshufps $78,%y"
#define Zz "madd231ps "
#define ZA ";vmovups 3"
#define ZB "(%rcx),%ym"
#define ZC "%ymm1,%ymm"
#define ZD "(%r11),%ym"
#define ZE ";vshufps $78,%"
#define ZF "vpermilps "
#define ZG "%ymm2,%ymm"
#define ZH "%ymm9,%ymm"
#define ZI "ymm14,%ymm"
#define ZJ "24nY10nb34na00;VT 0,-64,cx;kQ pm"
#define ZK ",%ymm\\r;."
#define ZL ";.p2align "
#define ZM ";vshufps $"
#define ZN ",%rdi;add "
#define ZO "Z \\BB,\\ZZ;.if ok"
#define ZP "N8BBpFd1h5upmV"
#define ZQ "ub $-128,%"
#define ZR "-96,11;kQ "
#define ZS "ymm\\DD;.endif"
#define ZT ";.if s==\\NN;v"
#define ZU "(%r9),%ymm"
#define ZV "%ymm\\a,%ymm\\"
#define ZW "function\n"
#define ZX ";vmovups 1"
#define ZY "(%rip),%ym"
#define Ya "0(%rdx,%r8,1);"
#define Yb "m\\r;.else"
#define Yc "if s==\\NN"
#define Yd ";add $8,%r"
#define Ye ",%rdx;add "
#define Yf "%ymm7,%ymm"
#define Yg "vandps %ym"
#define Yh "\ndec %eax"
#define Yi "6FJ7E6DpnW"
#define Yj "0(%rdi),%r"
#define Yk ",0,1,2,3,4"
#define Yl ",%(.Lx-.Lx/16*16),"
#define Ym "vperm2f128 $33"
#define Yn "t,15;hP 11,15,"
#define Yo "zeroupper;"
#define Yp "vjAZGbqCTXTWVwUpHtqETiVnIlVZjCajDbUoJ_qU"
#define Yq "sCU0XC2XSIsCU1XC6XSMsCU2XCAXSQsCU3XCEXSU"
#define Yr "kQ i8WeO2iAXew2iCYeS3iEZe_3ZcPZtT;mov $4"
#define Ys "b-.-4;add $4096,%r8;add $32,%rdx;cmp $1,"
#define Yt ";vpmaxud %"
#define Yu "+1;.endr;."
#define Yv "(%rdx);kQ "
#define Yw "xmm3,%xmm2,%xm"
#define Yx "vpbroadcastd ."
#define Yy "vmovaps %y"
#define Yz "ecx;je .Le"
#define YA "bBLAGDtpmV"
#define YB "QKRVMrJQPFQ4jO"
#define YC ";vmovups 7"
#define YD ";vmovups 4"
#define YE ";vmovups 2"
#define YF ";vfnmsub231ps "
#define YG ";jmp egExact;."
#define YH "u0Tmu1Tuu2Tmu3Tuu4Tmu5Tuu6Tmu7Tu"
#define YI "m\\AA,%ymm\\BB,%ym"
#define YJ "Z00ZH4ZY8ZpCZ4HZLL"
#define YK ";pushq %rbx;addq $128,%rdi;leaq "
#define YL ";jne egExact;cmp $"
#define YM ";Ssv3;s=s+1;.endr;"
#define YN "5,%ymm15;hP 12,15,"
#define YO ",%r8;decq %r9;jnz 1b;popq %rbx;v"
#define YP "(.Lx/16+(.Ly-.Ly/4*4)*4),%(.Ly/4"
#define YQ "kQ d00;ret"
#define YR "\\RR;.endi"
#define YS ";VG 0,12,-"
#define YT ",15;F 0,0,"
#define YU " 6\n0:;kQ "
#define YV "rdx\nSX SA,8,cx,-512;kQ l6"
#define YW "i,%(.Leq-.Leq/4*4);.Leq=.L"
#define YX "dd $1024,%r8;add $1024,%ra"
#define YZ "52,%rdi;sub $3072,%rcx;add"
#define Xa "v %r9,%r11;kQ "
#define Xb "challenge_gemm"
#define Xc "\nVS 8,-32,cx,"
#define Xd "RVQKT5MrJQQ4jO"
#define Xe "EE;VT 14,928,c"
#define Xf ";egB %(60*\\k+"
#define Xg "4-128(%r\\RR),"
#define Xh " BB,ZZ,RR,DD;K"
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
".altmacro;.macro VO a,b;vorps "ZV"b,%ymm\\b"Za"VX x,y,b;vpsubd %ymm\\b,%ymm\\x,%ymm\\y"Za"VG a,b,d,R,q=,D=0;"Yx"Lqx"ZY"m\\b;.irp t"Yk",5,6,7;.if \\t<2;VX %(\\a+\\t),%(\\b+1+\\t),\\b;.else;VX %(\\a+\\t),%(\\b+3),\\b;VO %(\\b+3),%(\\b+1+\\t-\\t/2*2);.endif;.ifnb \\q;\\q %(\\a+\\t),\\R,\\D+32*\\t"Ze"ndr;VO %(\\b+2),%(\\b+1);VT %(\\b+1),\\d,\\R"Za"VT a,d,R;vorps \\d(%r\\R),"ZV"a;vmovdqa %ymm\\a,\\d(%r\\R)"Za"SN a,R,D;"Yy"mm\\a,\\D(%r\\R);vxorps "ZV"a,%ymm\\a"Za"SA a,R,D;vaddps \\D(%r\\R),"ZV"a"Za"SI a,R,D;SA \\a,\\R,\\D;SN \\a,\\R,\\D"Za"SX cmd,t,R,D;.irp i"Yk",5,6,7;\\cmd %(\\t+\\i),\\R,\\D+32*\\i;.endr"Za"VS u,d,r,t;"Yx"Lqx"ZY"m\\t;.irp i"Yk",5,6,7;VX %(\\u+\\i),%(\\u+\\i),\\t;.endr;.irp i,0,2,4,6;VO %(\\u+\\i+1),%(\\u+\\i);.endr;VO %(\\u+2),\\u;VO %(\\u+6),%(\\u+4);VO %(\\u+4),\\u;VT \\u,\\d,\\r"Za"KM GG,ZZ;kg=(\\GG)-(\\GG)/4*4;.if (\\GG)==24;kq=96+\\ZZ;.elseif \\ZZ<2;kq=(\\GG)/4*16+kg+kg/2*2+2*\\ZZ;.else;kq=(\\GG)/4*16+6+2*kg+\\ZZ;.endif"Za"KY ZZ,GG;kk=y\\ZZ\\()_\\GG-kb"Za"KZ BB,ZZ;g=s-(\\BB);ok=(g>=0)&(g<NG);.if SQ;kk=g*4+\\ZZ-kb;.if HG*(\\ZZ<2);.if g==NG-1;ok=0"Ze"ndif;.elseif ok;.if g<8*FB;kk=g/8*32+g-g/8*8+\\ZZ*8-kb;.else;KY \\ZZ,%g;ok=kk+kb>=0"Ze"ndif"Za"B BB,ZZ,VV,DD;K"ZO";vmovups kk*PS+32*\\VV"Zk"m\\DD;.endif"Za"A"Xh""ZO";.if SQ;KM %g,\\ZZ;kk=kq-kb;.endif"Zd"kk*"Xg"%"ZS""Za"AD"Xh""ZO";"Zm"sd kk*"Xg"%"ZS""Za"W BB,ZZ,DD,XX;K"ZO";"ZF"$0xb1,%ymm\\XX,%"ZS""Za"P BB,DD,XX,YY;KZ \\BB,0;.if ok;"Zq"m\\YY,%ymm\\XX,%"ZS""Za"F BB,ZZ,DD,XX,YY;K"ZO";vf"Zz"%ymm\\YY,%ymm\\XX,%"ZS""Za"U0 NN,DD,RR"ZT"movups \\DD"Zk"m"YR"f"Za"U1 NN,DD,GG,RR;."Yc""Zd"\\DD(%r\\GG),%ymm"YR"f"Za"U2 NN,AA,BB,CC"ZT"f"Zz"%ym"YI"m\\CC;.endif"Za"U3 NN,RR,DD;."Yc";"Zv"mm\\RR,\\DD(%rdx);.endif"Za"U4 NN,DD,RR"ZT"movups \\DD"ZB"m"YR"f"Za"U5 NN,DD,RR;."Yc""Zd"\\DD"Zp""YR"f"Za"U6 NN,AA,BB,CC;."Yc";"Zq""YI"m\\CC;.endif"Za"T NN,II:vararg;."Yc";\\II;.endif"Za"XQa RR,UU"Zd"\\RR*SA+4*i"Zr"m\\UU"Za"XQf AA,UU,XX;vf"Zz"%ymm\\XX,%ymm\\UU,%ymm\\AA"Za"XQz NN;vxorps %xmm\\NN,%xmm\\NN,%xmm\\NN"Za"XQs AA,OO,BB;"Zv"mm\\AA,\\OO(%\\BB)"Za"XRv ZZ,VV,XX,NN;vmovups i*SB+32*\\VV"Zk"m\\XX;.if \\ZZ<2;VO \\XX,15;.endif;"Yy"mm\\XX,x\\ZZ\\()_\\VV+128*(gg-gg/4*4)*4(%r8);r=0;.rept HR;XQf %(r*VR+\\VV),%(HR*VR+VR+r),\\XX;r=r"Yu"if \\ZZ==1;vfn"Zz"x0_\\VV+128*(gg-gg/4*4)*4"Zp"\\XX,%ymm\\NN;.endif"Za"XRz ZZ;KM gg,\\ZZ;i=kq-ko;r=0;.rept HR;XQa %r,%(HR*VR+VR+r);r=r+1;.endr;v=0;.rept VR;XRv \\ZZ,%v,%(HR*VR+VR+HR),%(HR*VR+v);v=v+1;.endr"Za"XRe AA,BB;"Zq""YI"m\\BB"Za"DS NN,RR,DD;."Yc";SA \\RR,si,-10688+32*"YR"f;U3 \\NN,\\RR,\\DD"Za"Ssv3;F 1,0,7,9,10;DS 28,7,496;B 0,2,-8,14;B 0,2,-7,9;B 0,2,-6,13;A 0,2,10,12;B 0,2,-5,10;U4 25,96,9;F 0,2,0,9,11;DS 26,1,32;F 0,2,4,9,12;F 0,2,5,10,12;F 0,2,1,10,11;A 0,1,di,10;F 0,2,2,14,11;F 0,2,6,14,12;A 0,0,10,9;F 0,2,3,13,11;F 0,2,7,13,12;B 0,0,4,13;DS 25,3,96;A 0,0,di,11;B 0,1,1,12;P 0,15,10,13;DS 25,2,64;P 0,14,11,12;F 0,0,0,14,15;B 0,0,6,14;P 0,12,9,12;P 0,13,8,13;B 0,1,3"YT"4,12,13;P 0,13,10,14;P 0,12,11"YT"1,12,13;A 0,3,di,12;A 0,3,10,13;P 0,14,8,14;P 0,15,9"YT"5,15,14;B 0,3,-4,15;B 0,3,-3,14;F 0,3,2,14,12;F 0,3,6,14,13;F 0,3,3,15,12;F 0,3,7,15,13;U5 25,12,10;B 0,3,-2,14;B 0,3,-1,15;F 0,3,4,14,13;F 0,3,0,14,12;F 0,3,5,15,13;F 0,3,1,15,12;B 0,1,8,12;B 0,0,13,13;P 0,14,11,12;P 0,15,10,13;DS 24,0,0;F 0,0,2,14,15;P 0,14,9,12;B 0,0,14,12;B 0,1,11,15;P 0,13,8,13;DS 25,5,432;P 0,10,10,12;DS 24,4,400;P 0,11,11"YT"6,14,13;U5 24,8,13;F 0,0,3,11,10;U4 24,64,11;P 0,9,9,15;U4 24,32,14;DS 24,6,464;P 0,10,8,12;U4 24,0,8;A -1,1,10,8;A -1,2,di,11;.endm;HG=0;NG=25;FB=3;PS=128;PA=800;SQ=1;kb=0"ZL"6;sv3:"YK"40"Yj"10;vmovups 0"ZB"m8"ZA"2"ZB"m9;vmovups 64"ZB"m10;vmovups 96"ZB"m11"Zd"0"Zp"12;vaddps %"Zl"8,%ymm0;vaddps %"Zl"9,%ymm1;vaddps %"Zl"10,%ymm2;vaddps %"Zl"11,%ymm3"Zd"4"Zp"12;vaddps %"Zl"8,%ymm4;vaddps %"Zl"9,%ymm5;vaddps %"Zl"10,%ymm6;vaddps %"Zl"11,%ymm7"ZL"6;1:;s=-1;.rept 2"YM"movl $5,%ebx"ZL"6;2:;.rept 4"YM"addq $64,%rdi;addq $64,%r10;addq $2048,%rsi;cmp $3,%ebx;jne 9f"YS"6176,si,SN,-6592;9:;decl %ebx;jnz 2b;kb=80;s=21;.rept 11"YM"addq $480,%rdi;addq $480,%r10;addq $-10240,%rsi;VS 0,-32,si,12;"Zq"m13,"Zx"0;"Zq"m13,"ZH"3;"Zq"m10,"Zx"4;"Zq"m13,%"Zt"2;"Zq"m10,%"ZI"5;"Zq"m13,%"ZI"1;"Zq"m10,"ZH"7;"Zq"m10,%"Zt"6;addq $800,%rdx;addq $8"YO""Yo"ret;PB=4;A2=0;SWD=0;MK=0;HR=2;VR=4;PS=128;SB=400;SA=400;x2_0=32;x2_1=96;x2_2=0;x2_3=64;x3_0=320;x3_1=352;x3_2=288;x3_3=256;x0_0=128;x1_0=160;x0_1=192;x1_1=224;x0_2=416;x1_2=384;x0_3=448;x1_3=480;sv4:;XQz 15;n=0;.rept HR*VR+VR;XQz %n;n=n+1;.endr;ko=0;movl $6,%eax"ZL"5;8:;gg=0;.rept 4;XRz 0;XRz 1;XRz 2;XRz 3;gg=gg+1;.endr;addq $16*SB,%rsi;addq $64,%rdi;addq $16*PS,%r8;cmp $4,%eax;jne 9f;VT 15,-6208,8"YS"6176,8;XQz 15;9:;decl %eax;jnz 8b;gg=24;ko=96;XRz 0;XRz 1;XRz 2;XRz 3;n=0;.rept VR;XQs %(HR*VR+n),%(32*n),rcx;n=n+1;.endr;n=0;.rept HR*VR;XQs %n,%(n/VR*SB+(n-n/VR*VR)*32),rdx;n=n+1;.endr;VT 15,-12352,8;VS 0,-12320,8,12;ret\n"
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
/* zbig: 48x48x100: tile of 4 x 16 with the frame of the 2 x 32 tile (A and B change places), written out for 8 groups, 25 pairs, searched */
extern void t48(CF*,CF*,float*,CF*,CF*,float*);
AI V ra48(CF*a,V*z){V t=Z2(a+96),q[6];U6 for(int j=0;j<6;j++){q[j]=Jb(a+32*(j/2)+8*(j%2));t=QR(t,q[j]);}*z=QR(*z,t);return Jc(q[0],q[1],Jc(q[2],q[3],Jc(q[4],q[5],Jj(Jd(_mm_load_ss(a+96)),Jd(_mm_load_ss(a+97))))));}
#define rs48(p) ra48(p,&rb)
#define RB(r,d,h) {V u=Jb((r)+8*c0),v=Jb((r)+(d)+8*c0);rb=QR(rb,QR(u,v));h[c0]=Fn(u,v,h[c0]);}
NG(2048) void g48_48_100(GA){V rb=Jh();float*P=pk(a,4800,b,4800,c,2304,-8192);U1 for(int i=0;i<48;i+=8)XI1(rs48,a+i*100,P+64+i,100)
float*e=P+224;V x[6],y[6];U6 for(int c0=0;c0<6;c0++)x[c0]=y[c0]=Jh();
U1 for(int g=0;g<96;g+=32){U1 for(int k=0;k<8;k+=2){CF*r0=b+48*(g+k),*r1=r0+48;
U6 for(int c0=0;c0<6;c0++){RB(r0,384,x)RB(r1,384,y)}}}
CF*q=b+4608;U6 for(int c0=0;c0<6;c0++){RB(q,48,y)Sa(e+8*c0,Je(x[c0],y[c0]));}Sa(P+120,rb);
Sa(P+112,Jh());int z=0;
U1 for(int j=z;j<48;j+=16)t48(a,b+j,c+j,e+j,P+64,P+112);GX(gd_(GZ,P+64,48),gd_(GZ,e,48),48,48,100,112)}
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
__asm__(".section .rodata,\"a\",@progbits"Zi" 3\n.Lg23c:.long 0x7fffffff,0x31800000"Zi" 5;.Lqx:.fill 8,4,0x21a00000\n.text\n");
/* the rolling tile and the packing strip of 45 cubed, generated gas; here at the end so that no other code moves */
__asm__(".altmacro\n");
__asm__(
".macro A2"Xh""ZO""Zd"((\\ZZ)*GD+HG*(\\ZZ/3)+g-kb/4)*"Xg"%"ZS""Za"St63x;F 1,0,6,12,10;F 1,0,7,11,9;A2 0,2,10,9;A2 0,2,11,10;B 0,0,9,12;A2 0,2,di,15;B 0,1,4,14;F 0,2,1,13,15;F 0,2,0,8,15;F 0,2,2,8,9;F 0,2,3,13,9;U1 15,120,10,14;A2 0,0,di,15;F 0,2,4,8,10;F 0,2,5,13,10;P 0,10,15,14;A2 0,2,ax,11;U2 18,12,10,4;U1 18,120,ax,8;U2 18,12,15,5;U3 18,5,536;U2 18,8,10,6;U4 18,32,12;U3 18,6,756;F 0,2,7,13,11;B 0,0,11,9;A2 0,1,di,13;F 0,2,6,8,11;P 0,8,13,9;P 0,13,13,12;B 0,1,8,11;P 0,15,15,11;F 0,0,1,15,8;A2 0,1,10,15;A2 0,0,10,8;F 0,0,0,10,13;P 0,13,15,12;P 0,10,8,14;U2 16,14,10,2;U2 16,11,15,1;U3 16,1,32;F 0,0,2,10,13;B 0,3,6,13;P 0,8,8,11;P 0,10,15,9;B 0,3,7"YT"3,8,10;A2 0,3,11,8;F 0,3,5,15,8;F 0,3,4,13,8;A2 0,3,ax,8;F 0,3,6,13,8;F 0,3,7,15,8;A2 0,3,10,8;U5 15,28,9;A2 0,3,di,10;F 0,3,0,13,10;F 0,3,1,15,10;F 0,3,3,15,8;U0 15,4352,10;U1 15,120,11,12;F 0,3,2,13,8;U0 15,4384,15;U1 15,120,di,11;A2 0,1,11,10;P 0,13,10,9;P 0,8,10,12;A2 0,0,11,15;P 0,10,15,14;P 0,15,15,11;F 0,0,5,15,13;A2 0,0,ax,15;A2 0,1,ax,13;F 0,0,4,10,8;P 0,9,13,9;P 0,10,13,12;B -1,2,3,8;B -1,2,4,13;P 0,12,15,14;P 0,11,15,11;U3 19,2,252;U2 19,14,15,3;U5 19,20,13;U2 19,11,10,0;U5 19,16,10;U6 19,10,12,1;U5 19,24,14;U4 19,0,11;U6 19,13,11,2;U3 19,4,504;U2 19,8,15,7;U3 19,0,0;U6 19,9,11,6;U6 19,14,11,4;U3 19,7,788;U6 19,14,12,5;U6 19,10,11,0;U3 19,3,284;U6 19,13,12,3;U6 19,9,12,7"Za"Uv q;U6 s,10,8,\\q;U6 s,10,9,%(\\q+1);.endm;FB=1;PS=64;PA=0;SQ=1;.text 1;"Zg"2720;\n"
"NG=16;HG=1;GD=15;SC=252;DN=5;OFA=120;OFB=4352;kb=0;"Zg"3392;t63x:"YK"SC(%rdi),%r10;leaq 2*SC(%rdi),%r11;leaq 3*SC(%rdi),%rax;vmovups 0"ZB"m8"ZA"2"ZB"m9;i=0;.rept 4"Zd"4*i"Zp"10;Uv %(2*i);i=i+1;.endr"ZL"5;1:;s=-1;.rept 1;St63x;s=s"Yu"rept 48;St63x;s=s"Yu"irp q,rdi,r10,r11,rax;addq $4*SC,%\\q;.endr;addq $4*SC,%rdx;addq $16"YO""Yo"ret;.text 0\n"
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
"tf=0;tm=0;ta=0;.macro kK o,x,y,z\nk\\o \\x,\\y,\\z\n.endm\n.macro kQ s;.Ln=0;.irpc c,\\s;.Ld=.Lk\\c;.if .Ln==0;.Lo=.Ld;.elseif .Ln==1;.Lx=.Ld;.if .Lo<32;.Lh=.Lo/16;.Lp=.Lo/8-.Lh*2;kK %.Lp,%(.Lh*8+.Lx-.Lx/8*8),%(.Lh*8+.Lx/8),%(.Lo-.Lo/8*8+8*((1-.Lh)*(1-.Lp)+.Lh*.Lp));.Ln=3"Ze"lseif .Ln==2;.Ly=.Ld;.if .Lo<44;kK %(.Lo-32)"Yl"%"YP");.Ln=3;.elseif .Lo<48;.Lr=.Lx/16*64+.Ly;.Lu=.Lo-20;.if .Lo==44;.Lr=.Lr+1888;.elseif .Lo==47;.Lu=31+16*(.Lr/128);.Lr=1920+8*(.Lr-.Lr/128*128);.else;.Lr=1792+.Lr*8;.endif;kK %.Lu"Yl"%(.Lr/64),%(.Lr-.Lr/64*64);.Ln=3"Ze"lseif .Lo<61;kK %(12+(.Lo-48)*4+.Lx/16)"Yl"%.Ly,%.Ld;.else;kK %.Lo"Yl"%"YP"+.Ld*16);.endif;.Ln=(.Ln+1)&3;.endr;.endm;"
""Zg"3392\n.type t45x,@"ZW"t45x:;push %rbx;add $128,%rdi;lea 18"Yj"10;kQ sAU0;lea 36"Yj"11;lea 54"Yj"ax;kQ le0lf1XQ6XA2sAU1XAAXQEsAU2XAIXQMsAU3XAQXQU"Zi""YU"j8MjDN;mov $4,%ebx"Zi" 5\n1:;kQ iBMqUTsjAOqCTsHJj9PGhIiJKrBTsMhNJKkLMiE0SmjBQiFBUpjARTvVwHtGbqCTWTWqEThVnUoIlVZjCSJ_jDTqUU1KcLkrEU1NkMciEXGcHkqFU1JlIdqUTWSpUmqTThVgTfKrLdrEThrFTWPnOuM1jDVj8URxPoNPqCTtqUTtjAWiBNGhj9XHJJKIiLMrBTtKkMhNJiE1SmjBYiFCT"Yp"U2KcLkrEU2McNkqFU2iEYGcHkIdJlqUTXqTTiVgTfSpUm\n"
"add $8,%rdi;kQ KrLdrCTirFTXOuPXM1RxPYNPjDd"Yd"10"Yd"11"Yd"ax;kQ j8c;add $512,%rsi\ndec %ebx;."Zn"1b-.-4;kQ qCTsqUTsjAOiBMj9PGhHJLMKkrBTsIiMhNJiE0JKjBQSmiFBTvjARGbqCTWTWVwUpHtqEThVnIlVZjCSjDTUoJ_qUU1LkKcrEU1McNkqFU1iEXGcHkIdJlqTThqUTWVgSpLdrCThTfUmrFTWPXOuRxM1Krj8UjDVPYNPqCTtqUTtjAWiBNGhj9XHJLMKkIirBTtMhNJiE1JKSmjBYiFCT"Yp"U2LkKcrEU2McNkqFU2iEYGcHkIdJlqTTiqUTXVgSpLdrCTiTfUmrFTXPXOuRxM1Krj8cjDdPYNPqCTuqUTujAeiBOj9fGhHJJKLMKkIirBTuMhNJiE2SmjBgiFDTvjAhGbqCTYTWVwUpHtqETjVnIlVZjCijDjUoJ_qUU3KcLkrEU3McNkqFU3iEZGcHkIdJlqTTjqUTYVgSpLdrCTjTfUmrFTYPXOuRxM1KrPYi8aNPj9mqAU4qRU4IAli1jDnHeG8qXU8JgqYUjLhs8U4lg0rEU4sFU5KBMENkqcW7qdWFsBU7s9U6XBVXlAqaVQqbVYX9NXfI\n"
"add $688,%rdi;kQ qZUrXhQqWU0;add $688,%r10;kQ Xe2;add $688,%r11;add $688,%rax;add $-2048,%rsi;add $720"Ye"$16,%r8\ndec %r9;kQ XFFX87;."Zn"0b-.-4;pop %rbx;"YQ"\n"Zg"1600\n.type sw45,@"ZW"sw45:;add $360,%rsi"Yd"di;kQ Z.."YJ"ZcPZtTZ8YZPcZggZxk;mov $11,%eax"Zi" 5\n0:;kQ pTSknjFFpSScniFFryV8rzVOiEUHrYixXE0iUBJrYixXk8iUuKqLrikbNrMqi_IWjdYixpSaLniFFO6iEfpTaTnjFFHrGqiUMIqJrik3LrKqikmMqNri_TWiZYjx.zkF.icFryUmPEpSi4ryUurzVGpTiCiEqHrYixXE0iUXJrIqikELrKqikxMqYjxX_Ti_erzV0YipYUtPDpTpxrzVeO4pSppryVW\n"
"add $180,%rsi;kQ iE.HrGqiUiIqJrikPLrKqi_6NrYixXkPi_p;add $4"ZN"$256,%r8;kQ WjdWiZ"Yh";."Zn"0b-.-4;kQ wxU8pTpxpSppryV0rzV8iE.GqYjxXU4iUiIqYjxX_CikPKqYjxXULi_6NrYixXkPi_pWiZwwU0WjdqXU8qWU0qaVQqbVYqcW7qdWFqeWqqfWyqYUjqZUreF0;ret\n"Zg"2720\n.type sw63,@"ZW"sw63:;kQ Z.."YJ"ZggZxk;mov $15,%eax"Zi" 5\n0:;kQ iEWjCGniFFGqryV8jDHnjFFHrrzVOiUVIqJrikULrpTivnjFFKqiElpSinniFFryUmGqHriUkJrIqikjKq.icFpSxYLr.zkFrzVGpTxgrzV0iE_HrGqiUzJrIqikyKqLrryUu"ZX"1592"Zk"m12;kQ ryVW"ZX"1624"Zk"m13\n"
"kQ rzVe;add $252,%rsi;kQ iUEGqHrikDJrIqi_C;add $4"ZN"$256,%r8"Yh";kQ KqLr;."Zn"0b-.-4;kQ pSxYiE_pTxgHrGqiUzJrIqikyLrKqryUu"ZX"1592"Zk"m12;kQ rzV0"ZX"1624"Zk"m13;kQ lB1rzVeiUEHrGqikDIqJri_CLrKq"ZX"1876"Zk"m13;kQ rzW8ryVW"ZX"1844"Zk"m12;kQ lA0ryW0iUFHrGqikEJrIqi_DLrKqqZV7qXU8qaV_qYU.qbW6qWU0eF0;ret\n.macro blk16 nm;rr=0;"Zg"2816\n.type \\nm,@"ZW"\\nm:;mov %rsi,%r8;mov %rdx,%rsi;mov %rdi,%rdx;lea 4032(%rcx),%rdi;lea 7936(%rcx),%rax;lea 384(%r8),%r9;sub %rax,%r9\nand $448,%r9d;add %r9,%rax;add $3456,%rcx;p"Zw"1024(%rdx);p"Zw"1536(%rdx);p"Zw"2048(%rdx);p"Zw"2560(%rdx);"Yr",%r10d\n0:;mov $4,%r9d"Zi" 5\n1:;kQ poX0ppb0\n"
"vmovups 32800"Zp"1"ZA"2768"Zp"0;kQ 6O7P;p"Zw"512(%r8);kQ ppZ02G3HpoV0sWTW1HsqU0sXTe5P0Gsnk0saU0sXU8fKOpoU0DH4OpmU8B40Tspk8srU8;p"Zw"5120(%r8);kQ sZUGfrSAJ8512pma8sbUOpoa09HC46XCJ8574pqW0pmW895AZ;p"Zw"33792(%r8);kQ 3Asnk0soU0CX82"ZJ"Y8pqY0D5BZ9X82415h"ZA"6896"Zp"1"ZA"6864"Zp"0;kQ sWUm;kQ poV81Hppb86O7PppX80G3P2OsXUuppZ84O5PpoX1ppb1"ZA"3312"Zp"1"ZA"3280"Zp"0;kQ 6O7P;p"Zw"1024(%r8);kQ ppZ12G3HpoV1sWVW1HsqW0sXVe5P0Gsnm0saW0sXW8fKOpoU1DH4OpmU9B40Tspm8srW8\n"
"p"Zw"5632(%r8);kQ sZWGfrSAJ8512pma9sbWOpoa19HC46XCJ8574pqW1pmW995AZ;p"Zw"34304(%r8);kQ 3Asnm0soW0CX82"ZJ"Y9pqY1D5BZ9X82415h"ZA"7408"Zp"1"ZA"7376"Zp"0;kQ sWWm;kQ poV91Hppb96O7PppX90G3P2OsXWuppZ94O5P;a"YX"x"Yd"dx\ndec %r9d;."Zn"1"Ys"%"Zc"5,133;.long 0b-.-4;sub $16384,%rax;sub $32768,%r8;sub $256,%"YV"0l71X6YXNcXcgXtkX6pXNtXcxt8U0Xt.t9U8tAW0tBW8tCY0tDY8tEa0tFa8"Xc"5;"Yr",%r10d\n"
"2:;mov $4,%r9d"Zi" 7\n3:;kQ poX0ppZ0"ZA"2864-rr"Zp"1"ZA"2832"Zp"0;kQ 4O5P;p"Zw"576(%r8);kQ ppb02G3HpoV0sWTm1HsqUGsXTu7P0GsnkGsaV0sXV8fKOpoU0DH6OpmU8B40TspkOsrUO;p"Zw"5184(%r8);kQ sbVGfrSAJ8512pmY8sZVOpoY09HC44XCJ8554pqW0pmW895AZ;p"Zw"33856(%r8);kQ 3AsnUGsokGCY81"ZJ"a8pqa0D5BZAY81627h"ZA"6960-rr"Zp"1"ZA"6928"Zp"0;kQ sWUW;kQ poV81HppZ84O5PppX80G3P2OsXUeppb86O7PpoX1ppZ1"ZA"3376-rr"Zp"1"ZA"3344"Zp"0;kQ 4O5P;p"Zw"1088(%r8);kQ ppb12G3HpoV1sWVm1HsqWGsXVu7P0GsnmGsaX0sXX8fKOpoU1DH6OpmU9B40TspmOsrWO\n"
"p"Zw"5696(%r8);kQ sbXGfrSAJ8512pmY9sZXOpoY19HC44XCJ8554pqW1pmW995AZ;p"Zw"34368(%r8);kQ 3AsnWGsomGCY81"ZJ"a9pqa1D5BZAY81627h"ZA"7472-rr"Zp"1"ZA"7440"Zp"0;kQ sWWW;kQ poV91HppZ94O5PppX90G3P2OsXWeppb96O7P;a"YX"x"Yd"dx\ndec %r9d;."Zn"3"Ys"%"Zc"5,133;.long 2b-.-4;sub $16384,%rax;add $1792,%"YV"2l73X6YXNcXcgXtkX6pXNtt8UGXcxXt.t9UOtAWGtBWOtCYGtDYOtEaGtFaO"Xc"7;kQ i7ai3b;add $16"ZN"$2048,%rsi;mov $4,%r10d;mov $6,%r9d\n"
"kQ rGU0rHU8XmmXnbXnq;p"Zw"1024(%rdx);p"Zw"1536"Yv"rHUGXnfrIUOXojXnuXoyXmX;.byte 233,170,0,0,0;.skip 170,144\n"
"4:;kQ pmV0pnX0\n5:;kQ poU8k3Gk5C054DpqW8k5Ek7D5F17k6F3"Yi"025k0HD8BZpsU08m4T0uk7Jk3ID"ZP"8k3KprX8k7M4l076hk7N235lk3L3317k0Ok7P7hBFDW6hk5QC"YA"12Lk2RDA9o3PpnX17bpoU9k3Wk5S054DpqW9k5Uk7T5F17k6V3"Yi"125k0XD8BZpsU18m4T0uk7Zk3YD"ZP"9k3aprX9k7c4l076hk7d235lk3b3317k0ek7f7hBFDW6hk5gC"YA"22Lk2hDA9o3PpnX27bpoUAk3mk5i054DpqWAk5kk7j5F17k6l3"Yi"225k0nD8BZpsU28m4T0uk7pk3oD"ZP"Ak3qprXAk7s4l076hk7t235lk3r3317k0uk7v7hBFDW6hk5wC"YA"32Lk2xDA9o3PpnX37bpoUBkJ0k5y054DpqWBk5_k7z5F17k6.3"Yi"325kG1D8BZpsU38m4T0ukN3kJ2D"ZP"BkJ4prXBkN64l076hkN7235lkJ53317kG8kN97hBFDW6hkLAC"YA"42LkIBDA9o3PpnX47bpoUCkJGkLC054DpqWCkLEkND5F17kMF3"Yi"425kGHD8BZpsU48m4T0ukNJkJID"ZP"CkJKprXCkNM4l076hkNN235lkJL3317kGOkNP7hBFDW6hkLQC"YA"52LkIRDA9o3PpnX57bpoUDkJWkLS054DpqWDkLUkNT5F17kMV3"Yi"525kGXD8BZpsU58m4T0ukNZkJYD"ZP"DkJaprXDkNc4l076hkNd235lkJb3317kGekNf7hBFDW6hkLgC"YA"62LkIhDA9o3PpnX67bpoUEkJmkLi054DpqWEkLkkNj5F17kMl3"Yi"625kGnD8BZpsU68m4T0ukNpkJoD"ZP"EkJqprXEkNs4l076hkNt235lkJr3317kGukNv7hBFDW6hkLwCbBLAGDt2LpmV7kIxDA9o3PpnX77b\n"
"cmp $1,%"Zc"5,132;.long 6f-.-4;kQ poUFkZ0kLy054DpqWFkL_kNz5F17kM.3"Yi"725kW1D8BZpsU78m4T0ukd3kZ2D"ZP"FkZ4prXFkd64l076hkd7235lkZ53317kW8kd97hBFDW6hkbACbBLAGDt2LpmVGkYBDA9o3PpnXG7b;add $64,%rdx;.byte 72,129,192,0,16,0,0;.byte 0xe9;.long 5b-.-4"Zi" 4\n6:;kQ poW7kJzkKykL_4C256D04kM.13kd0ka136prU7;kQ 5BpmUF7EBKpnWFEFF7Ci0yka2kd34pEKBiCF5cC7kc7ptXF1ZkZ6pqVF0Z1c4xkZ45_2Z6xkc8kZ53Z;SA 13,cx,-352;kQ tDW87xkZ9C6;SA 8,cx,-512;kQ t8U0;SA 12,cx,-384;kQ tCW0FEEJBh2Z;SA 9,cx,-480;kQ t9U86_kZBrKUGEJkYAFhD2BAtXU27UrGU0;SA 14,cx,-320;kQ tEWG3lrIUO\n"
"vmovshdup "ZC"3;kQ rMU8;SA 11,cx,-416;kQ tBUO;SA 15,cx,-288;kQ tFWO;SA 10,cx,-448;kQ tAUG"Xc"5;vmovsldup "ZC"5;kQ XmmXquXMbXoyXGXXsqXKfXIj;.byte 72,129,192,0,208,255,255;add $832"Ye"$8"ZN"$1024,%rsi;mov $4,%r10d\ndec %r9d;."Zn"4b-.-4;"YQ"\n.endm;blk16 p16n;\n"Zg"3008\n.type g23,@"ZW"g23:;lea W+256(%rip),%r9;leal 2560(%rdx),%eax\nand $4032,%eax;add %rax,%r9;lea 128(%r9),%rcx;mov %rdi,-128(%r9);mov %rsi,-120(%r9);mov %rdx,-112(%r9);mov $60,%r8d;mo"Xa"j0GpHUki2WpJUsi4vtrU0l34pMVStNU0j8Hl81i9Yl13YHgtRUNbxn2GYJsYbuY1zax5iBtY3TpJVal00Wm_tmUkl05NOYSmWGwWeqYr6l52i9zi8xtoVSiBaW3UtLUkW26W6_pOWIl37Wpsl66tJV5W05l28aJ1bJHi3cl8AY4KpKWAN8WowWsgtmWA2StIVptMVSl0BWK_b5l6OWuqpOUNWG6l49bYDaY1a5dl8CpKV5i2ZY3OZLL_KDFSBi3Xl4Fi0u_O1FiBwtvUNWvuWq_W8y2KpKUVWueW94W4S5SpOVDtGWXtpV5l4DNOWp6WeqtRWA6JbmAam2Y2ipIVpl3HZ00_44FbhH_IPF_8GFahjZcP_f9FXqIl9EiBypPVxl9Jl8Gi8b_ZLFtpVpl3KWp6W3wW2g_ZXFZpCNP_9SFW9s;"Ym",%ymm4,%"Zl"9;kQ l2IpOWfmf39;"Zh"240,%ymm4,%"Zl"3;kQ Wo_pKWXtyWXi2__8eF_KbFmZ9BxGTmi3dl8MtPXFxLTeWeSWuqWi47KtGWuWyui5f_ijFb9W;"Zv"mm11,0(%r9);kQ pIXktRXza9a2SiG0YOExMTupOXNtPXcbRQaRkWOrpPXFW9yl8Sl4LW8StqXFiO1W44tmWu6il0QWPflCNi5.jCeYsQl9RiBei9gWSTl4Tj4dWmwWG5tmXc7iW2Ul4OlCPbsKWysasmWIstMYKW06WGwWqgi3htKYhpRXcX5NpSXzWB_l2VaaXiI2WRglBUWiytPZ2pRY5WxqlCXbaHtMZPY4IaMYWhSbMQtvXzl0WWvuWyelBYpGYKtyYKl9ZpJYSlCciBiWf4WywY6ctoYhWpsiM3WZTb9Xl0aa9b7mWi5XOIpSYhWmgiM4l3b;"Ym","Zo"5,%ymm8;kQ ZPcpGZX;"Zh"240,"Zo"5,%ymm11;kQ lCdpJZApKZ2me95WY5i8jW2wtvZ2l2fl4gpIYpW2smh5Bl2ei5lWYTiI6WCgiO5W4_Wiz5epSZPH1tMZPWWS;"Zv"mm11,32(%r9);kQ l0kW3UiBktGaUWqglCjtOa7WiytKZmWSfWpsl3hbanaaDa0ItsZPWvw6kjB.iL7l9ib0cl6lY91YyWlBntva7a0IiS8b0EWRTl9r8ZtuZmj3_Wc4pKaF7hi6mWhrpIa7iBnW4Vl3m2ptpaUl8oWvwWevpMaUWO5HXiO9WqspLacl3ui9oW6_W2.tSarWogW36WJwtRbCWMgl4ql6sbBFtKbZaBRiBqtSbwW5Ul2pbCXaC9YZntqbCWLsl4_iJBpMbKWsSYeaWssb9ZWqwWq4i2pa9Jl5tpPbCWvyl6zpSarl9ypLazX8DWvglCviMAtuarWizWe5i4siPCWeuWieWbTpRbh5LpSc2tsbZZY8lS3l5wi5rl8x;"Zh"240,%ymm3,"Zj"8;"Ym",%ymm3,"Zj"3;kQ pGbZl0.WM6WRrWG_2etmbwNB6kmZ29WCrpLbwiJDme926WWySWm42b7TqjU8qgU0xEU0lG4;"Zv"mm2,60(%r9);kQ qlUNlL2x1UNqdUVlR0lM1;add $184"ZN"$184,%rdx"Yd"9;mov $7,%eax"Zi""YU"i0elXQuIU2u3TuuKU0lbPuMU1u7TeXqXu9TmlgOXKk35XsmXoqXsviF.WAWCSBwWwxXMUXIQlYTiPMW1GWrVWnpJAi0fllRWHslgSWFWWAiW2GiH0iGNWFC4AWVu52WQSllUiI1WAOWLQlXVlgWlWCi5Wi9gWHkWgmKAWVYiPOWXSWHQlXDWluJFlYEWQsXHziAXzQ6FWVkzw3FXIbwAUGDeWrZi5uiFtKHXmdzb2FWfwzLAFzb6FXoNWLoXnNiPFWbUzv3FzP9FiQEXX6XW2w9U8WmFWHQiG2llZi1hXYclYYWFmlgXWPrlfcW2SiLPWVrWAui0iWQWWIPWQD3AW9GWVGlgaiLQlYbiV3lXdWwxWQDWAWWvplgeWPr32i9jWIPiG4WoVlbfWLIWHYlYillg45WQkiPRWAS61lWhWHEi1kWLsMAiLSWVWiQ538WlwWGPi9YWWUWIGWVDi0ZlXFWYozmFF5glgGXHAlbHWoZXLAVAzGIFw0UeW2GWVki2v8HiFwzVEFWGwzFGFXgawFUeALWopiIHiVGW9SzIIFXw3zYEFXn7XrNiVVWGQz2KF55lfji2lWfWlblWXEWbGlWkiH63GWPuiQTWGSWWQWbs4DlYnlWmiL7lXoJHi9mWITiQUWIk6eWHIWGYWYQ4flfqWXslYpWWElbIi1niG80AlgrWQG62WwtWAmWPilgslXuW9SWoFMvi0olYtWAW32iPWW1GiV9i0bWwxWoVJAiAaWHsWnpWIQXb6zmRFWnZlYJlfKzGWFVHXYgw0UuWAiWVGiAxi0yzmRFXb6WnxXY6zmVFWnVXf6iVIXohzWWFiGJ4HzGSFWQOzWOFXrhWgCXv7i5pzWYFlYxlfvllwWXsiGAWPXWVjlX_42WIHW9uWFSiQXWYslbzlWyiIY5HMNJHl.1i9qiQBWLkWGYWWCWWwWHIi0ri9cWbOlo0WFGWbUWXo32lb.iHClgMWIS05iGZW2OWVm6DW5ClYLi1dXIMWFqzndFlWNWrZXQMznhFWrli5_zrdFXGcw1VOWPGi9zXI6WnxXG6zrhFPAw5VO4fNviHKXQKiPLzvhFXGelm2WrRzPbFXIyzfiFWgqln3i9slw4WGYWHkqeU0KAiIaiODWVDWXOW1UqhU8W0wx4U0WWCqkUNqdUVWgqWAoxCUNqZUkqcUsxDUk;add $276"ZN"$276"Ye"$12,%r9"Yh";jne 0b\n.Lai=0;.macro AT23;.irp r,8,9,10,11,12,13,14,15;.if .Lai<23;.if .Lai<8;vmovups 92*.Lai-2116"Zr""Yb";vorps 92*.Lai-2116"Zr"m\\r"ZK"endif;vorps 32*.Lai"Zk"m\\r"ZK"Lai=.Lai+1"Ze"ndr;.endm;AT23;"Yx"Lg23c"ZY"m0;"Yx"Lg23c+4"ZY"m7\nAT23;vpand 0(%r11),"Zj"1;vpand 32(%r11),"Zj"2;vpand 60(%r11),"Zj"3;vpand -96(%r11),"Zj"4;vpand -64(%r11),"Zj"5;vpand -32(%r11),"Zj"6\nAT23;.irp x,1,2,3,4,5,6;vpsubd "Yf"\\x,%ymm\\x;.endr\nVO 12,8;VO 13,9;VO 14,10;VO 15,11;VO 10,8;VO 11,9;VO 9,8;vpslld $1,"Zx"8"Yt"ymm2,"ZC"1"Yt"ymm5,"Zo"4"Yt"ymm3,"ZC"1"Yt"ymm6,"Zo"4;vpunpckldq "Zo"1,%ymm2;vpunpckhdq "Zo"1,%ymm3"Yt"ymm3,"ZG"2;vtestps "Zx"8;jnz 1f;vextracti128 $1,%ymm2,%xmm3"Yt""Yw"m2;vpshufd $0x4e,%xmm2,%xmm3"Yt""Yw"m2;vmovq %xmm2,%rax;mov %rax,%rcx\nshr $32,%rcx;lea 0x3000000(%rax),%r8d;sub %ecx,%r8d;cmp $0x6000000,%r8d;ja 1f;sub $0x0c000000,%eax;cmp $0x04ffffff,%eax;ja 1f\nv"Yo"ret\n.pushsection .text.unlikely,\"ax\",@progbits\n1:\nv"Yo"mov -128(%r11),%rdi;mov -120(%r11),%rsi;mov -112(%r11),%rdx;mov $23,%ecx;mov $23,%r8d;mov $23,%r9d;jmp fl\n.popsection\n"Zg"2560\n.type w31,@"ZW"w31:;mo"Xa"i0ej1liI7uJU0l1GuKU1trU0iMcuNU2e42ep2tvXujQEW1Ce73WXTWfntzbmZ..fL.l9HW9ii6mi0WWXGl51XD4XA0WfWj9GArXfPWWD3HlA8ng50nfD6nc00;VT 0,"ZR"i0.iMF9rXD8lD9XA00AiIkl90Xf5ZkxffwXfOWGGiP8iGUpHYsXDqXAetmYNWgTXbepMYNl6ItrYsWjoi2fiTdWcCWMIl0JWGptwcFWMVWGYiM9iDgl5LiPeWHF3GpGUVi2n0rWLlWXHWLopTcFWHUtsUVl1KDMXWai1XlDAXT8XQ43fWIEnWA1ncD5nb11;VT 1,"ZR"iHGDElABfc_iI0XgaWPXXGaiLlXj4iIfl63EkfGxWHIiHVXQatwZLl02WgmXTqpHZL8etrfeWfnWDSi9hWHEtsU_iTAl1MWQkWQZi0ulANWHJiPsWXSpQU_WLo35l5PjTjWDCiHNi2Ytmckf6yWTG0DNDlDOpLckng61nb09nf11;VT 1,"ZR"i1oXWal65XQq9EWPiXbaiH1iIHJffQvXLal5CXgqAM980Htng7lA4pIg7l0DKfiPmXMsiMWQAl1RXWb8riLtiMOWWU0ni0vWPp4fiQutvVTW2C31WITpTgcpHVTl2QiGPNLtrgcWYHWDG05i2wl5TWboi6ptmdDXfflDSWjCpTdDfHx3Li5Zf9yAnEel97XTLWckWbCnX96nj0Ang66;VT 6,"ZR"iM2XWfiLIXP9DfWgWiQnl16iIXl0F8GXj8PHXX6WISiQviIQWGoXj5tmh5l0VWHHpPh5iMgi1xl9UtrZqWfGNH38lDEpTZq0GtoVyWPCpPdiWWoiHBtmdiWjTiAif2ylDmJLl2XWTGWbkiDaiAq4r0DXGRl5nXY6iL3Tf3EpMVyXc6XPfWTCiTJ9eXMNXItl9eWHZfMwl6Wnf21nc0Dnj11;VT 1,"ZR"iHYiToXIBXMRXPqWjTWQHXGapTaJtsaJlDoiAjiLCl6pi1kWfmtvaol0fiIhWck4MWjSpGaoWPiJLpIWRtwWR0ktseBl9rWTHiTDi5rWGJl0qWPZiTiWGCpHeBWPpl2YXQbDgWGVi0bX1q86fgzfIulAZWGkiG4WTDiPKXIsD1l1gPA86WGYiGjWLJng29nX65nb99;VT 9,"ZR"iPZiLptzbHl6hXMQAgXQfXHMtnhapPbHWbSi5yiIEWjWWfGi2lWcol9sWjiWfCtsWwWDmlDtpQWw3fl1vW9SpIhaiTRWIDiPwi0cWIJWHoWIUWHZtregpPegl2ung61nf5Dnj11;VT 1,"ZR"i1sX5qfMzX988EWDiiT5XP3XQ4WICfQwiILXL7Xgql6bl9iWGJtmi3XcqiIqEMWHZi1zl5jiTaXg8XLNPftzXP4rWfSlAapLiY38l0xiMx4mpPi3WPCiIS0GWfGiAtiHyl9wWfTpGXPtoiYiPTWIY4AXjQWLIWLSi9_l2zWLEXW6l5yWIkpQf9l0ci5dtof9lAkXIbXQLWLCWfjiL6nWD1nYA9nf11;VT 1,"ZR"iHMfWwXIbfjyXTOWfXl2liPrE8iHbXQLxUTmWbHlDdXTMXGQXQqX.2XIaX_eWjTxVTuqgU0WPnXEjXFAx0U0qhUVx2UVXF7X_Dx1U_qZU_;mov $7,%eax;kQ uOU3Xe3Xu7uPU4XfBXvFuQU5XgJXwNuRU6XhRXxV;add $372"ZN"$496,%rsi;add $372"Ye"$12,%r9"Zi""YU"leGlfHiQciBeiS7JXGOLHij5KGMeiU8HPIWiFflg1NflhIi8WliJHyJqlf8IpGxij6lk0NiiVdKxLyli9iFmMhR_T1O4GTiD.RwHOiVFO_RfI3RwiOUiVkTiJTT4RwLTijDR1O_iVzK3RviOeif7UkMplhLUgQyljKiCgiV9NolgMHZJxiEhNBL3MDIzlh3K5GblfAGoll2leNiDniSAIYJWHmiSfKYlkBLWii8MYNWOliAXSMQHG2iQGOhH4iT0SNOfIWiOlSkTJQ3JiiSVTXScO7LKiS_igEK5TJONlhOllQiQtPXUcNkM1iSNlkPIZlj4i9uieLHEGBiPsJcKBLEliRN6i9YiUOM3iBvle5HSGVItJqihMlkDKNLKNSMVlgCSAiFoRuVzPEHPiPHiR1GyS8VDPQRUJZIviRmiSWPYVTKvifFVORciS.LxR8VYleSlgTUcliENUUDiBwMtiTPHQGOlfUIeJgilNiUulhVKmiTQNwLolgFMuiEpi8xG1H3IfiVvi8ZJhLxKvlj7ilOMvNxRrV2iPIO4HVll6RtGOUFiO2R4IpiRXU2iOnPDJEUSP7KEUQifGih0O5VFSSTDPQL6ig9lhnNfMylkoi8iiPBiDjlimiVgG4H3ICJBleXMKKyLxlfflipiVCHiNJiBaGkiQhJyI_ljeLKKMilANyM_lgWiCqUWVPRTSYHtiV3iUJGZRzSoIZRviSYiVoUmJpRXUuLpRbikHii1VwKxiRiVbijBQoMNllrQmleqUXlfsiCkNMGWlkYiQDKOHdliZLVIGJNiBllgtNlMellgGPiOEiDrHQiRjJ2I1ieCN2M1KPi8blfhLQQkR7O1TiGJiR4HeiQKOMTVRPI5iTpOKJ3QiiRZOVTkKeie2T1PPihIV7LHlewiPxQUUSMNiCyiRRllvlguNriTwGYJVK8ikPIQMolhaHdKgiCzNtLligQlkbllxHdGWLFiDsNNiSSi9cJdIWMGOklljliiQhTCPFH1iPLiO5GLTBQ7PEO4JAiQqPJIeiOaT4KDljzifJO7QMLGiOTig3SKVNQBRENVlklifRJ5llyiB_MKHTiCdI7iQyKNNDlekGVMFLLRcllci9tljdQDSWPFGCiS6HJiPMx1U0RcQFSWIKiSbqYUVQDJJiPrRWQcx3UVSFKZRDii4qWU0ifKUcOWLQSFuQU5uRU4MWuFTuu8TmqaU_XAASDNcXB2qcVTuTU7x7VTXx7XDQXzVuPU6X9IXwFx5U_XvN;add $496"ZN"$496"Ye"$16,%r9"Yh";jne 0b;"YQ"\n"Zg"3072\n.type g15_15_15,@"ZW"g15_15_15:;vmovups "Zr"m0"ZA"2"Zr"m1;vmovups 64"Zr"m2;vmovups 96"Zr"m3;vpand "Zj"1,%ymm8;vpcmpeqd "ZH"9,%ymm9;vpslld $30,"ZH"9;vpsrld $2,"ZH"9;.irp g"Yk",5,6"ZX"20*\\g"Zk"m4"ZX"20*\\g+60"Zk"m5;.if \\g<6;vorps 128+128*\\g(%rdi),"Zj"0;vorps 160+128*\\g"Zr"m1,%ymm1;.else;vorps 868(%rdi),"Zj"0;.endif;.if \\g==0;vmulps "Zo"5,%ymm6;.elseif \\g==1;vmulps "Zo"5,%ymm7;.elseif (\\g-2*(\\g/2));vf"Zz""Zo"5,%ymm7;.else;vf"Zz""Zo"5,%ymm6;.endif;vorps "Zo"5,%ymm4;.if \\g<6;vorps 192+128*\\g"Zr"m2,%ymm2;vorps 224+128*\\g"Zr"m3,%ymm3;.endif;.if \\g==0;vmovaps "Zo"10;.else;vorps "Zo"10,%ymm10"Ze"ndr;vorps %ymm1,"Zj"0;vorps %ymm3,"ZG"2;"Zq"m6,"Yf"6;vorps %ymm2,"Zj"0;vptest "ZH"8;jnc 9f;vorps %ymm10,"Zj"0;vpslld $1,"Zj"0;"Zv"mm6,-32(%rsp);vtestps "Zj"0;jnz 9f;lea 24"Yj"8;s"ZQ"rdi;s"ZQ"rdx;s"ZQ"rsi;lea 256(%rsi),%r9;lea 512(%rsi),%r10;lea 768(%rsi),%r11;mov $3,%ecx;.macro egA i,t,r;.if \\i<3"Zd"60*\\i+4*(\\t)-128"Zr""Yb""Zd"60*\\i+4*(\\t)-240"Zp"\\r;.endif"Za"egB t,r;.if \\t<256;vmovups \\t-128"Zk""Yb"if \\t<512;vmovups \\t-384(%r9)"ZK"elseif \\t<768;vmovups \\t-640(%r10)"ZK"else;vmovups \\t-896"ZD"m\\r;.endif"Za"egT i,r;egA \\i,14,\\i;vmulps %"Zt"\\i,%ymm\\r;vfmsub213ps %"Zl"10,%ymm\\i"Za"egF i,r,t;egA \\i,\\t,14;egA \\i,\\t+1,15;vf"Zz"%ymm14,%"Zl"\\r;vf"Zz"%ymm15,%"Zs"\\r;"Zq"m11,%"ZI"14;"Zq"m10,%ymm15,%ymm15;vf"Zz"%"ZI"15,%ymm\\i"Za"egO i,r;vpermps %ymm\\i,%"Zt"12;vpermps %ymm\\r,%"Zu"13;vsubps %ymm13,%"Zl"12;vsubps %"Zl"\\i,%ymm\\i;"Zv"mm\\i,60*\\i-128(%rdx);"Zv"mm\\r,60*\\i-100(%rdx);.endm"ZL"5;0:;egB 840,10;egB 868,11;vmovups -32(%rsp),%ymm12;.irp i"Yk";egT \\i,%(5+\\i);.endr;.irp k,0,2,4,6,8,10,12;egB %(60*\\k),10"Xf"60),11"Xf"28),12"Xf"88),13;.irp i"Yk";egF \\i,%(5+\\i),\\k;.endr;.endr;vpxor %"Zu"10,%ymm10;vpcmpeqd %"Zt"11,%ymm11;.irp i"Yk";egO \\i,%(5+\\i);.endr;add $300"ZN"$300,%r8;add $300,%rdx;dec %ecx;jne 0b;v"Yo"ret;9:;v"Yo"jmp eg15slow"Zi" 11;.skip 512\n.type g13_13_13,@"ZW"g13_13_13:\n.macro hA o,r;.if (bX+\\o)<64"Zd"4*(bX+\\o)-128"Zr""Yb"if (bX+\\o)<128"Zd"4*(bX+\\o)-384(%rax)"ZK"else"Zd"4*(bX+\\o)-640"Zp"\\r;.endif"Za"hB o,r;.if (\\o)<64"YD"*(\\o)-128"Zk""Yb"if (\\o)<128"YD"*(\\o)-384(%r10)"ZK"else"YD"*(\\o)-640"ZD"m\\r;.endif"Za"hP a,b,c;.if t==0;vmulps "ZV"b,%ymm\\c;.else;vf"Zz""ZV"b,%ymm\\c;.endif"Za"hS r,d;"Zv"mm\\r,4*(bX+\\d)-128(%rdx);.endm;s"ZQ"rdi;s"ZQ"rdx;s"ZQ"rsi;lea 256(%rsi),%r10;lea 512(%rsi),%r11;lea 256(%rdi),%rax;lea 512(%rdi),%r8;.macro hT o;.if (\\o)<64;"Zh"7,4*(\\o)-128"Zk"m12,%ymm12;.elseif (\\o)<128;"Zh"7,4*(\\o)-384(%r10),%"Zl"12;.else;"Zh"7,4*(\\o)-640(%r11),%"Zl"12"Ze"ndm;.irp f0,91,0;bX=\\f0;hA 13,13;.irp t0"Yk",5,6,7,8,9,10,11,12;t=\\t0;hB 13*t+5,12;hP 12,13,1;hA 52+t,14;hP 12,14,6;hB 13*t,11;.if bX;hA 78-bX+t,15;hP 12,15,10;.endif;"Zh"7,%ymm11,%"Zl"12;hA 0+"Yn"0;"Zh"7,%"Zs"1"YN"3;hA 39+"Yn"5;"Zh"7,%"ZI"1"YN"8;.if !bX;hA 78-bX+"Yn"10;.endif;hA 26+"Yn"2;hT 13*t+2;"Zh"7,%"Zs"15,%ymm15;.if t<12;hA 14+t,13;.endif;hP 12,15,4;hA 65+"Yn"7;"Zh"7,%"ZI"1"YN"9;.endr;.if bX;hS 3,5;hS 3,13;hS 4,15;hS 4,31;hS 0,0;hS 1,18;hS 2,26;hS 8,44;hS 8,52;hS 9,54;hS 9,70;hS 5,39;hS 6,57;hS 7,65;hS 10,-8;.else;vmovups -128"Zr"m11;hS 3,5;vmovups -80"Zk"m12;hS 3,13"YE"4"Zk"m13;hS 4,15;vmovups -128(%r10),%ymm14;hS 4,31;vandps -96"Zr"m11,%ymm11;hS 0,0;vandps -24(%r10),%"Zl"12;hS 1,18;vandps 80(%r10),%"Zs"13;hS 2,26;vandps -72"ZD"m14,%ymm14;hS 8,44;vandps -16(%r11),%"Zt"11;hS 8,52;"Yg"m13,%"Zl"12;hS 9,54;"Yg"m14,%"Zt"11;hS 9,70;vandps %"Zl"11,%ymm11;hS 5,39;vptest .Le29"ZY"m11;hS 6,57;hS 7,65;hS 10,78"Ze"ndr;v"Yo"jnc 9f;ret;9:;add $-128"ZN"$-128,%rsi;add $-128,%rdx;mov $13,%ecx;mov $13,%r8d;mov $13,%r9d;jmp egRisk\n"Zg"496\n.globl "Xb"\n.type "Xb",@"ZW""Xb":;cmp $7,%r8d;jne .Lfast;cmp $7,%r9d;jne .Lfast;cmp $7,%ecx;jne .Lfast;{vex3} {disp32} vmovups 56"Zk"m6;kQ xYUL;kQ xZUSwVU2;vmovups .Lm7s"ZY"m1;kQ wTU9xmUZos28tgUGtdUIoo62y4UDiCq;{vex3} vshufps $177,"ZG"2,%ymm11;kQ Yec;vmaskmovps 168"Zk"m1,%ymm2;kQ wLU4YOxW2dYwQiCcY.6YRhYu.6K;vpblendw $204,"Zj"3,%ymm4;vpblendw $51,"Zj"3,%ymm13;"ZF"$177,%"Zs"3;kQ xzU7WiyWJ57bj0GtbUB2htiU01y6btbUPWpP;vpblendw $51,%ymm13,"Zj"7;"Zh"170,%ymm13,"Zj"0;"Yg"m8,"Zo"13;"ZF"$177,"Yf"7;kQ W0.Wy5wSU7;vandps "Zj"13,%ymm13;kQ WyfW0xtiUE;vandps "Zr"m13,%ymm13;kQ WCaWyPtiUkmn11;vptest .Le29"ZY"m13;kQ XV4mwAAtjUdtlUW;{vex3} vpshufd $177,%ymm6,%ymm6;kQ UomM96qXU0nq5AYrKYC5tfUNYym;{vex3} "Zv"mm14,28"Yv"YqxWOg;{disp32} "Zv"mm6,56"Yv"YDHtcULLPtfUiYp.H8WRoYJFtfUUtjUbWR_WOw26K5wPUSJhWdLiOGtjUgtcUZWNpWD4yDURWdD;vpshufd $177,%"Zl"11;kQ WjeWGwWvz;.byte 15,31,0;kQ iP2iT9Wfumr5CPKW6Gm.F7We4mHB8;{disp32} vmovdqu %ymm9,84(%rdx);{vex3} vshufps $177,%ymm3,%ymm3,%ymm12;kQ X_TWIJ;{vex3} {disp32} "Zv"mm7,112"Yv"XC1;vmovdqu %ymm0,140"Yv"cu3;.byte 102,144;kQ veUg;vpalignr $12,%xmm8,%xmm15,%xmm11;kQ vhUj;jnc egRisk;ret"Zi" 6\n.Lm7s:.long -1,-1,-1,-1,-1,-1,-1,0\n.Le29:.fill 8,4,0x20000000"ZL"6;.Lfast:;cmp %ecx,%r8d;jne .Lother;cmp %ecx,%r9d;jne .Lother;cmp $13,%ecx;je g13_13_13;cmp $15,%ecx;je g15_15_15;cmp $23,%"Yz"g23;cmp $31,%"Yz"g31;cmp $45,%"Yz"g45;cmp $50,%"Yz"g50;cmp $63,%"Yz"g63;cmp $100,%"Yz"g100"YG"Lother:;cmp $128,%r9d;je .Leg128k;cmp $100,%r9d"YL"48,%ecx"YL"48,%r8d;je .Leg48"YG"Leg128k:;cmp $16,%ecx;jne .LegT;cmp $128,%r8d;je .Leg16"YG"LegT:;cmp $128,%ecx"YL"16,%r8d;je .Leg128"YG"macro ecA h,b,i;vandps \\h(%\\b),%ymm\\i,%ymm\\i"Za"eCheck m,n,k,f"ZL"4;.Leg\\m:;vmovups "Zr"m0"YD"*\\n-16"Zk"m1"ZX"2*\\n-16"Zk"m2"YE"0*\\n-16"Zk"m3;.Leq=1;.rept ((\\k+7)/8)-1;ecA %(.Leq*32),rd"YW"eq"Yu"Leq=3;.rept (\\k/2)-3;ecA %((2*.Leq+1)*\\n*4-16),rs"YW"eq"Yu"if (\\k-\\k/2*2);vandps 4*\\k*\\n-32"Zk"m1,%ymm1;.endif;"Yg"m1,"Zj"0;"Yg"m3,"ZG"2;"Yg"m2,"Zj"0;vptest .Le29"ZY"m0;jnc egRisk;jmp \\f;.endm;eCheck 23,23,23,g23;eCheck 31,31,31,g31_31_31;eCheck 45,45,45,d51d45_45_45;eCheck 50,50,50,g50_50_50;eCheck 63,63,63,d51d63_63_63;eCheck 100,100,100,g100_100_100"ZL"12;.LegL:;eCheck 48,48,100,g48_48_100;eCheck 16,128,128,sg16;eCheck 128,16,128,sg128;.org .LegL+2560\nw50:;mo"Xa""YJ"ZcPZtTZkxZ..;mov $3,%r10d"Zi" 6\n0:"YE""Zb"m8;kQ j9G;vmovups (%rsi,%r8,1),%ymm10;kQ iRIiCWlA1HYl90IPJQGXnfACpTUoiQJlD2iBXiPKl83LOMLNGneD8ni88;VT 8,"ZR"iSgpOVa"YD""Zb"m10;kQ KTI8iDYl84lA5JApRWM;vmovups 6"Zb"m9;kQ GeHgneA8nh9Dnj88;VT 8,"ZR"iOLiAZlB6l97"YD"8"Zb"m13;kQ KJN1LHjfciAuM3lD9GH;vmovups 50"Zb"m11;kQ HLl98IXJbpOnYiAviShMWLJNZKGpSp6;vmovups 52"Zb"m10;kQ lBB_xFFnh8BnjBBnfBB;VT 11,"ZR"pRoK_hJF_f3F_z7FlBCi9xiTi_eBFl8Ai8wH2G3JglAD;vmovups 54"Zb"m8;kQ _wNFnhAAniAAneAA;VT 10,"ZR"iQjl8FNGlCE_iRFKCL8_uVF"YE"4"Zb"m9;kQ i8iMKl9HiSUjQRlAGG2JXIYpQeAIhiSVH1MYlAI"YE"6"Zb"m11;kQ iDjLhNZpPeyKgl9K"YC"2"Zb"m8"YE"8"Zb"m12;kQ lCLiQWiDkJKHilBJIHjynGfiR4iQslCOHOi9lJG"YC"4"Zb"m13;kQ IKGS"ZA"0"Zb"m10;kQ l8PpSfklCMpRwwLAiOXlANN2KCiQtlBQM4iP5MJ"YC"6"Zb"m12;kQ NLpOxiKBiQulDRiR6l8SGOlCTIGHSJKpOyUiRv"YC"8"Zb"m12;kQ l8UiQ7NSKGLKlCVLDMO;add $16"ZN"$1024,%rcx;add $800,%rsi\ndec %r10d;jne 0b;kQ juniP4pQww"YC"4"Zb"m11;kQ iSsIW"YC"2"Zb"m13;kQ HDG8iP5lB3KA;"Yy"mm15,-32(%r11);kQ LBJbiPtNBXLm;"Zv"mm12,"Ya"kQ MAXciX4mXta;"Zv"mm9,20"Ya"kQ lA2qiU0qhUo;"Yy"mm14,-64(%r11);kQ lD1l80;add $3"YZ" $400,%rdx"Yd"9;mov $12,%eax"Zd""ZU"8;kQ Xe3Xu7"Zd"4"ZU"9;kQ XfBXvF"Zd"8"ZU"10;kQ XgJXwN"Zd"12"ZU"11;kQ XhRXxV"Zi" 6\n1:;mov $3,%r10d"Zi" 5\n2:;kQ i8ii9jlgGiRUliHiz2H4G2IQiUVilGJSle1LylhIKwNiMgiFWGBliJlg9HClj8JqIpiv3ikHKpLqNCMBlk0SzRwi9uVEP8HBGyiRIiPgSQV8JySTVEIyihSif4SAVOLySDi.EifsRUKSiiIRDiz4U_MplhKUAlgLPuNEle2llNiEkGpHoiPWiElIBJALYKZlfAli3MhNglhMHtiAviTXGpIhJllkBijJLlKhiz5NlMhVGiBXTPRUGzTKiVhHhiQJRHTuIhihTTSQMVyJwig5VORHQMLgiwFijtKxiRsVkUKSGleOigfPfNtiT4llPikeMXlf4iyQJVHlGeIOLtljQixRKmNdiEYiVtMWleRiS5IzJuGbllDHWliCKLLGNOiAwMTle5TGRqUtQHHkGJiUiiTKRiQmUnTlIpihUik6JLTqQPKLiwGTtikuROLTTGlhTleSPHQqStMAiV6NiHxi_SiQuifgliEGuJJIGljULBllVMmK8iQ7NpiehlfFHNGLlh7iExiQvILJNiAZK5L7iuTM5N7lj6VpOrUKQHHwG6iQLiVjUzOKImOxik7ilVQHJ2QzOnUqVxLuiuHV5T3ihvKMOPUSNeM_;add $16"ZN"$1024,%rcx\ndec %r10d;jne 2b;kQ iuQifelg1iR4li0lj3KCiUsM4LAiV5N2"Zd"20"ZU"9;kQ le2GSHQGuqWU0JoiRtJTIq"Zd"16"ZU"10;kQ IO"Zd"24"ZU"12;kQ ikfHzixRMOqYUoNTuFTuKmuBTmLr;"Zv"mm1,"Ya"kQ qaVaXw2XvAXyI;"Zv"mm3,20"Ya"kQ XvFXw7qcWM"Zd"28"ZU"8;"Zv"mm5,40"Ya""Zv"mm7,60"Ya"kQ XuQXyNXuV;add $7"YZ" $800"Ye"$16,%r9"Yh";jne 1b;"YQ"\n"
""Zg"448\nf3:;mov $25,%eax"Zi""YU"pGValX1YG8lZ3la0pLVij6GY0Tle4lf2W5Un06Alh6YmmY6rnG6EjFHYrIWFsZ8YfgZoQE8YseWGIpUVqj3JlW5YM4WF4YMQW58lf7WVgWLolWBj5IMVlf9nU5FWL6nE5BfxZoRF8lhAllC25WEmlWDIEW34lf8WLsWptWrQNEpLVylfEKUjEKWLIWJQlhGlfFWrVWJgWLopVWClZHpPW4W58W_4lbJn9E0Wv8nPE3WUfNPW_slhNW.ofmWoG38lWIWEOWPnlZKW9GlkLj5L5TW.SWb7j9MItlWMlZQWFGWrglkPW5OllRpRWKWvOnB95WvhpGWSWxGWxpHnnR93frWoL38jFNlbUIplZOWGHWVPlkbpLWaWxSWvqlhSlfTW.sHFj3OWmUWGAn53BnL39fRYoR98lhVlfWW.gllZWmoWJslWXWphWLUjBPlfaWrpWRsW34pVWiW58lWYNFHplfdItW5GWRgpUWqW3OWVolbcWRPj3QWVHnU30lfhnE3BllflbeWUoWp75hI_fBWoR08pVWylhgWUTlWjWJgKUWpQj5Rlfi;"Zm"f128 384"Zk"m14;kQ WF8;"Zm"f128 784"Zk"m3;kQ WLslhlWrgW54pGYiW.o;"Zh"240,%ymm3,%"ZI"11;kQ j3fNFlkk;"Zf"2,"Yf"9;kQ WbRKt;"Zy"mm2,"Yf"5;"Zy"mm1,%"Zs"15;kQ lk0;"Zf"10,%ymm6,%ymm2"ZE""Zu"6,%ymm7;kQ lg2n036FN;"Zf"1,%"Zs"2;kQ Xl4;"Zf"12,"Zo"13;kQ XL_YWBYZN"ZE""Zl"4,%ymm9;kQ Ufli3la1bNaaNqa_VY37b_xVf;"ZF"$85,%"Zt"9;kQ nG3DX_vZtTfMVoMD7;"ZF"$255,%"Zt"6;vmulps 1632"ZB"m6,%ymm13;vf"Zz"1568"ZB"m9,%ymm13;"ZF"$0,%"Zt"6;kQ YWc;"ZF"$170,%"Zt"11;vf"Zz"1600(%rcx),%"Zt"13;vf"Zz"1536"ZB"m6,%ymm13;kQ jBgY0PY03;"Zh"240,%"ZI"15,%ymm12;"Ym",%"ZI"15,%ymm14;kQ pVYqUcSkYZwlj5Y3fWRhlZ4viU0WxKla7MlW.8lj6;vextractf128 $1,%ymm12,400(%rdx);vpsubd .Lqx(%rip),%"Zl"12;VT 12,-24544,cx;kQ WF1pJYyWVdjChWB5WRxll9WyhnJC4lhAn3CDWpRfDToT47WpcllBljDHyWywpKZClh8LSWp3WpAjCjpVZ4j3iWJhMlnKCBljCWJNIln4CDfzUoTB7ljEWJxWVdlhGljFWqAWJ7lZIGlllHLSljJWyhjBkWK3WqRllL1SlaKHipTZSWyujClpJZKW39WxhWBLlaNWpRllMWpdWxxWB5llSW31nTCBlZPnDC4fqUoKB7WyelaQlhRWzOHSGTWCvpJZalhOLSITWDbWpBliVjBmljTHZLxW33laXpVZiWRhWFPWJRliYljUWFdWJdWRxj3nnV3BnF3D2ZfzUoTB7W3xlacpTZqlhZWDbGVliWWp6W3NjBoIdlZellaWBvLxIzjCpladWyKpVZyW.8WB5WD1lZflabWDPWBfW.OWyejDqnVCBlagnFC3WFbWCvfpUoJB7lailZjlhhWzeWDLHSGVpSa4"ZE""Zu"5,%ymm15;kQ WC9lhk;"Zf"10,%ymm5,%ymm4;kQ lgl;"Zm"f128 1584"Zk"m5;kQ WzwWyOWycGKHLXFD;"Zf"6,"ZG"11;kQ b7o;"Zm"f128 1184"Zk"m13;"Zy"mm6,"ZG"10;"Zy"mm1,%"ZI"15;"Zh"240,%ymm5,%"Zs"4"ZM"78,"Zj"9,%ymm6;kQ XwA;"ZF"$85,"Zo"5;"Zf"1,%"ZI"13;kQ Ql;"Zf"0,"ZH"11;vmulps 1568"ZB"m5,%ymm1;kQ Xswbwyawq;"ZF"$255,"Zo"0;kQ Pl;"ZF"$0,"Zo"5;"ZF"$170,"Zo"6;vf"Zz"1536"ZB"m5,%ymm1;vf"Zz"1632(%rcx),"Zj"1;vf"Zz"1600"ZB"m6,%ymm1;kQ a7kbkeXyEakyTwc31;"Ym",%"Zs"9,%ymm5;"Zh"240,%"Zs"9,%ymm0;kQ m436F5;vmovsd 384(%rsi),%xmm2;vmovhpd 784(%rsi),%xmm2,%xmm2;vmovsd 1184(%rsi),%xmm3;vmovhpd 1584(%rsi),%xmm3,%xmm3"ZM"0x88,%"Yw"m4"ZM"0xdd,%"Yw"m9;vfn"Zz"%xmm9,%xmm4,%xmm6;kQ oP46;vmovups %xmm6,0(%rdi);kQ XNW;vextractf128 $1,%ymm8,1200"Yv"veX8;vpsubd .Lqx(%rip),"Zx"8;VT 8,-24544,cx;add $1600,%rsi;add $1600"Ye"$16,%rdi"Yh";jne 0b;"YQ"\n"
""Zg"1984\nf5:;mov $13,%eax;mov $400,%r8d;mov $8,%r9d"Zi""YU"lW3tHVilY2tJUwYXGYZKtMU8tNWUoZ1Eod6Fol"Xe"x;vmulps 528(%rdi),%xmm1,%xmm8;kQ YdaYcelh0Y1mY7qtUU0Y6y;vmulps 328(%rdi),%xmm3,%xmm2;kQ W_g;vmulps 128(%rdi),%xmm6,%xmm1;kQ Y3OlZ1;vmulps 728(%rdi),%xmm7,%xmm0;kQ tNUoW_y"YF"96"Zr"m14,%ymm1;kQ ndEE"YF"296"Zr"m7,%ymm2;kQ WtOWtMtNVa"YF"496"Zr"m7,%ymm8;kQ 4VWtIndEEtNWMWtc5VtRUGlZ5"YF"696"Zr"m7,%ymm0;kQ nd"Xe"x;kQ lk4tNWcWxyWhhtRV2LpWxOtRVqKpWxmWdd5Vlh7lk6tNVAWdNtJUOWtQWp_WZhnd33tNVyWdJWtond33tNWkWtsWddnd33;VT 3,928,cx;kQ ld8lh9tJUW2xWp_tUW4W_HW_ooZEEtJVIWpLWpQoZEEtJWsWps1xoZ"Xe"x;kQ lkAlhBtJUetNW_Wp_WZhtJWCWtsWddtNVQWdNWZJWpo"ZM"78,"Zj"8,%ymm14;kQ hlEWtQglUgCjgMz;"Zf"2,"ZC"10;"Zf"0,"Zx"0;kQ hMXXWR;"Zy"mm2,"ZC"5;kQ XQ1b6uAxhC5QugTM;"Zf"10,"ZG"3;kQ a6ShToXSHXnY"ZM"78,"Zo"8,%ymm15;"Zf"4,"Zx"6;kQ Xs3tfVYtiUmXdttbWK;"Zf"9,%"Zl"1\nkQ thX6\nvshufps $78,%"Zu"2,%ymm4\n"Zf"11,%ymm5,%ymm8\n"ZF"416(%rcx),"Zx"6\nkQ X3z\n"ZF"416"ZB"m1,%ymm7\nvf"Zz"384"ZB"m6,%ymm0\nkQ cW3\nvf"Zz"384"ZB"m7,%ymm15\nkQ cV2cD3mCDA\nvmovups %xmm10,0(%rsi)\nkQ mE02\nvmovlps %xmm2,400(%rdx)\nkQ m9FB\nvmovlps %xmm11,0(%rdx)\nvmovhps %xmm2,600(%rdx)\nvmovhps %xmm11,200(%rdx)\nadd %r8,%rdi\nadd %r8,%rdx\nadd %r9,%rsi\nmov $800,%r8d\nmov $16,%r9d"Yh"\njne 0b\nkQ d00\nret\n"
".macro blk128 nm;"Zg"3392\n\\nm:\nmov %r9,%r11\nlea 2048(%rdi),%r9\nmov $32,%eax\nkQ "YH""Zi" 6\n0:\nmov $256,%r10d"Zi" 5\n1:\n.irp pn,0,1;kQ i8mifmlgWpBYGllZljXpEaGJDiCeG2IALTH5ifnleYMoKQpAYHpBaHLNKGiAnHNGGI8lg1NrJFiDWMOikelfGNVle0VWRYSfGyllHTlHTiiWRXTmIhSdRoJSpDY8UgpCY0RXSdLqTepEa8KhQolhalibpDa0UmOlllcTfMriEop9aINGp8YIigoiDpK3MBIJGplhdJKHqiEfHhGlNCL4pAYJijplfI\np"Zw"64(%r9)\nkQ IlpCaJle3JhKNLJNZlj2iAXMdlhJVJSmUrQHGoHdilXikfQxSvVmJwpFY1QvVxUrIqpCY9UbSWLdKopFa9pCa1ugU0UZlhoTzOuN6\nvmovups 32"ZU"14;kQ Yk_nkAAukUWOX"ZX"60"ZU"9;kQ Wf.nfEEnkAA;VT 10,-224,11;kQ pAYOp9aO\nkQ MelinlkmMEi8uKMH4pDaPLKG6iguIMJKle4iEvNClgpiivHo\n"Zv"mm15,-32*\\pn(%r11,%r10,1)\nkQ i9gGpNgpFYPlkKMhT8IZKxLwlh5iFYJYQ_GgliLVyTBiggHlPJilYT_VyJFQGp9YAILpFY2TyQ_V8PBLDKwpDaAPhigwpFa2pBYQSyOeNCiDxliqi9wGCU_pFaQM6\np"Zw"192(%r9)\nkQ lkrp8YRHEIKKSLUlftN_JMihxiEZlgNMylisGiK4HfISpFaRJPljML1RrNvi8hMylf7li6VoU1O4G3HtihZOTilhUyVvImOQpEY3JupBYBVrOSK7p8a3pFaBT5RPUoQ2OvPyLUN2MD\nadd $256,%r9\nadd $16+96*\\pn"ZN"$256+1536*\\pn,%rcx;.endr;cmp $64,%r10d;je 5f;cmp $256,%r10d;je 7f"YS"192,11,SI,-512;jmp 9f;7:"YS"192,11,SN,-512;jmp 9f;5:"YS"192,11;9:;sub $64,%r10d\njne 1b\nSX SA,0,11,-512;kQ u8U0u9UmuAV0\nvaddps 160"ZD"m9,%ymm11\n"ZF"$0,"Zx"12\nkQ mi00qWU0\n"ZF"$255,"Zx"14\nkQ uFUW\nvaddps 224(%r11),%"Zu"9\nkQ uDUGmk66\nvaddps 32(%r11),%"Zs"13\nkQ mk77qcUm\nvaddps 96"ZD"m15,%ymm10\nkQ qdUu\nkQ gR_hRwmi11qXU8\nkQ Pthjo\n"ZF"$170,"Zx"11\n"ZF"$85,"Zx"15\nvpand -128(%r11),"Zx"8\nvpsubd -160(%r11),"Zx"8\nvpmaxud -96(%r11),"Zx"8\nkQ gjw\n"Yy"mm8,-96(%r11)\nkQ ml22qYUG\nkQ Tcmh55qbUe\nkQ ml33qZUO\nkQ nD9EnT9Cmh44Vc\nvperm2f128 $1,%ymm15,%ymm15,%ymm8\nkQ T7qaUW\n"Zv"mm13,0(%r11)\nVS 0,-192,11,12;kQ "YH"\nlea -2048(%r9),%r10\ncmp $2,%eax\ncmove %r10,%r9\nadd $1536,%rdi\nsub $8192,%rcx\nadd $256,%rdx"Yh"\njne 0b\nkQ d00\nret\n.endm;blk128 f128n;\n"
".macro blk48 nm;"Zg"64\n.type \\nm,@"ZW"\\nm:\nmov %rcx,-8(%rsp)\ns"ZQ"rdi\ns"ZQ"rsi\nkQ le0lf1"Yq""Zi" 6\n0:\nkQ ZPcZggZ..\nlea 40"Yj"10\nlea 80"Yj"11\nlea 120"Yj"cx\nmov $3,%eax"Zi" 8\n1:\nkQ j8zjRiPFNAqUTmsTTmqATmjSji9GKCGBHJLKj9DMqIpjAyJhNiiC8jBCUSSCiD0VLT5KbGtqETWqFTeSVTMHbjiSjjTVFU6L_qUTuIqMrsVTuNzJyiEOqFTuKrGqLzHyqTTWqSTeVLUSItT5UCsSTWsVTe"YB"3jRoNAqUTni9HsTTnjSpqATnGBKCLKHJj9JIpMqjQ2JhNiiC9iD1jBIVLUSGtqETXSCT5qFTfKbTMSVHbjiYjjZU6VFL_qUTvIqMrsVTvJyNzqFTviEPKrGqHyLzqTTXqSTfUSVLItUCsSTXsVTf"Xd"9jRuPFNAqUTosTToqATojSvi9IKCGBHJLKj9PMqIpjQ8JhNiiCAjBOUSSCiD2VLT5KbGtqETYqFTgSVTMHbjiejjfVFU6L_qUTwIqMrsVTwNzJyiEQqFTwKrGqLzHyqTTYqSTgVLUSItT5UCsSTYsVTg"YB"FjR_NAqUTpi9JsTTpjS.qATpGBKCLKHJj9VIpMqjQEJhNiiCBiD3jBUVLUSGtqETZSCT5qFThKbTMSVHbjikjjlU6VFL_qUTxIqMrsVTxJyNzqFTxiERKrGqHyLzqTTZqSThUSVLItUCsSTZsVTh"Xd"Ljh4PFNAqUTqsTTqqATqji5i9KKCGBHJLKj9bMqIpjQKJhNiiCCjBaUSSCiD4VLT5KbGtqETaqFTiSVTMHbjiqjjrVFU6L_qUTyIqMrsVTyNzJyiESqFTyKrGqLzHyqTTaqSTiVLUSItT5UCsSTasVTi"YB"RjhANAqUTri9LsTTrjiBqATrGBKCLKHJj9hIpMqjQQJhNiiCDiD5jBgVLUSGtqETbSCT5qFTjKbTMSVHbjiwjjxU6VFL_qUTzIqMrsVTzJyNzqFTziETKrGqHyLzqTTbqSTjUSVLItUCsSTbsVTj"Xd"XjhGPFNAqUTssTTsqATsjiHi9MKCGBHJLKj9nMqIpjQWJhNiiCEjBmUSSCiD6VLT5KbGtqETcqFTkSVTMHbjy0jz1VFU6L_qUT_IqMrsVT_NzJyiEUqFT_KrGqLzHyqTTcqSTkVLUSItT5UCsSTcsVTk"YB"djhMNAqUTti9NsTTtjiNqATtGBKCLKHJj9tIpMqjQcJhNiiCFiD7jBsVLUSGtSCqETdT5qFTlKbTMSVHbjy6jz7U6VFL_qUT.IqMrsVT.JyNzqFT.iEVKrGqHyLzqTTdqSTlUSVLItUCsSTdsVTlRVQKT5MrJQQ4\n"
"s"ZQ"rdi\ns"ZQ"r10\ns"ZQ"r11\ns"ZQ"rcx\nadd $6144,%rsi\ncmp $1,%eax;je 9f;cmp $3,%eax;je 7f;VG 0,11,0,9,SI,64;jmp 9f;7:;VG 0,11,0,9,SN,64;9:;dec %eax\n."Zn"1b-.-4\nkQ i82iC1sTTYjBOUFNoqETYjFPG3K7j9DqQTYIJJhHpLtjBCj8JUSSCMNNliD0jAIVLT5KbGtqFTXqETWTMSVHbjCUjDVVFU6L_qUTZIqsVTZJyMrNzqFTZiE3Gq;SA 0,9,64;kQ vGU0KrHyqSTXLzqTTWVLUS;SA 5,9,224;kQ vLUuItsVTXRVUCsSTWQK;SA 1,9,96;kQ vHUm;SA 4,9,192;kQ vKU8T5JQPFQ4NA;SA 7,9,288;kQ vNWO;SA 3,9,160;kQ vJWG;SA 2,9,128;kQ vIVW\nadd $1216,%rdi\nkQ Mr;SA 6,9,256;kQ vMVe\nVS 0,0,9,12;sub $18432,%rsi\nadd $768,%rdx\nadd $16,%r8\nmov -8(%rsp),%rcx\nkQ le0lf1"Yq"\ncmp %r9,%r8\n."Zn"0b-.-4\n"
"kQ d00\nret\n.endm;blk48 t48;\n.noaltmacro\n");
__asm__(".text;.p2align 12;.skip 1280");
__attribute__((aligned(64),used))static void cg2(CF*a,CF*b,float*c,int M,int N,int K){
if(__builtin_expect(((M^N)|(N^K))==0,1)){switch(M){case 13:g13_13_13(a,b,c);return;case 15:g15_15_15(a,b,c);return;case 23:g23(a,b,c);return;case 31:g31_31_31(a,b,c);return;case 45:d51d45_45_45(a,b,c);return;case 50:g50_50_50(a,b,c);return;case 63:d51d63_63_63(a,b,c);return;case 100:g100_100_100(a,b,c);return;default:break;}}
else if((unsigned)(M|N|K)<256u){switch(((unsigned)M<<16)|((unsigned)N<<8)|(unsigned)K){case (48u<<16)|(48u<<8)|100u:g48_48_100(a,b,c);return;case (16u<<16)|(128u<<8)|128u:sg16(a,b,c);return;case (128u<<16)|(16u<<8)|128u:sg128(a,b,c);return;default:break;}}
fl(a,b,c,M,N,K);}


EG eg15slow(GA){egExact(a,b,c,15,15,15);}
AI int egOK(CF*p,int n){
unsigned v=0;
for(int i=0;i<n;i++){unsigned x;__builtin_memcpy(&x,p+i,4);
if(x+x>v)v=x+x;}
return v<0xbe000000u;}
EG egRisk(GA,int M,int N,int K){
if(egOK(a,M*K)&&egOK(b,N*K)){if(M!=7&&M!=13)cg2(a,b,c,M,N,K);}
else egExact(a,b,c,M,N,K);}
#else
void challenge_gemm(const float*a,const float*b,float*c,int m,int n,int k){
egExact(a,b,c,m,n,k);}
#endif
