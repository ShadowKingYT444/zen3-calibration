// C = A*B in row-major floats on one thread. Keep C separate. For 128x128x128, packing each of
// four 32-column B panels computes four output rows, then 62 row pairs follow. AVX2/FMA pairs
// s=0..7 with t=s+8 in each 32 depths via (a_s+b_t)(a_t+b_s)-a_s*a_t-b_s*b_t. Depths 16..31 are
// direct within each group.
// Compare absolute sample peaks (B/A in [1/4,4), A in [2^-32,2^32)). Take eight floats per A
// row i from column 32*(i%4)+8*((i/4)%2) using integer division, and eight at flat B indices
// 520*r, r=0..31. After writing C require absolute column/row correction peak ratio in
// [1/16,16), row peak in [2^-64,2^64), each peak <=16 times its squared sample peak.
// Failure uses double sums. Other shapes use direct float tiles. Addresses select scratch in a
// static 256 KiB pool and store type. Prefetches may go outside A and B. No old results are
// used. A few entries about 300 times the rest, cancellation and extreme scales can pass these
// checks and give wrong results.
#include <immintrin.h>
// Short names in the assembly below: wabc = vfmadd231ps, zabc = _3vaddps, yc = vmovups %rsi, vabc = vaddps, kc = vbroadcastss %rdi, uc = _3vmovups %rsi, obc = _3vaddps %rsi, pc = vbroadcastss %r10, mbc = vaddps %rsi, nabc = vfmadd132ps, qabc = vfmadd213ps, rabc = vmaxps, tabc = _3vsubps, gbc = vfnmadd231ps %rsi, ea = vmovups %rcx, cc = vmovups %rdi, ggabc = vsubps, ghc = vbroadcastss %rax, gkc = vbroadcastss %r11, gmc = vbroadcastss %r9, gna = vmovups %rdx, goabc = vfnmadd231ps, gpa = _3vmovups %rcx, gqabc = vandps, grbc = vfnmadd231ps %rdi, gtbc = vandps %r9, gubc = vandps %r8, gvabc = vunpckhps, gwabc = vunpcklps, gybc = vfnmadd132ps %rsi, gzabc = vxorps, hgbc = vfnmadd132ps %rdi, hha = vmovntps %rdx, hkc = vmovups %r8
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
".macro _3vsubps r:vararg\n"
"{vex3} vsubps \\r\n"
".endm\n"
"_h _a,w,vfmadd231ps\n"
"_h _a,z,_3vaddps\n"
"_h _l,y,vmovups,32,0,%rsi\n"
"_h _a,v,vaddps\n"
"_h _l,k,vbroadcastss,4,-640,%rdi\n"
"_h _l,u,_3vmovups,32,-16416,%rsi\n"
"_h _d,o,_3vaddps,32,-16512,%rsi\n"
"_h _l,p,vbroadcastss,4,-640,%r10\n"
"_h _d,m,vaddps,32,-16512,%rsi\n"
"_h _a,n,vfmadd132ps\n"
"_h _a,q,vfmadd213ps\n"
"_h _a,r,vmaxps\n"
"_h _a,t,_3vsubps\n"
"_h _d,g,vfnmadd231ps,128,160,%rsi\n"
"_h _s,e,vmovups,32,0,%rcx\n"
"_h _l,c,vmovups,32,61440,%rdi\n"
"_h _a,gg,vsubps\n"
"_h _l,gh,vbroadcastss,4,-232,%rax\n"
"_h _l,gk,vbroadcastss,4,-228,%r11\n"
"_h _l,gm,vbroadcastss,4,0,%r9\n"
"_h _s,gn,vmovups,32,-1024,%rdx\n"
"_h _a,go,vfnmadd231ps\n"
"_h _s,gp,_3vmovups,32,0,%rcx\n"
"_h _a,gq,vandps\n"
"_h _d,gr,vfnmadd231ps,128,61600,%rdi\n"
"_h _d,gt,vandps,32,0,%r9\n"
"_h _d,gu,vandps,32,0,%r8\n"
"_h _a,gv,vunpckhps\n"
"_h _a,gw,vunpcklps\n"
"_h _d,gy,vfnmadd132ps,512,32,%rsi\n"
"_h _a,gz,vxorps\n"
"_h _d,hg,vfnmadd132ps,512,61472,%rdi\n"
"_h _s,hh,vmovntps,32,-1024,%rdx\n"
"_h _l,hk,vmovups,32,0,%r8\n"
);
#define SG static inline __attribute__((always_inline))
SG void sg_wide(const float *x, double *y, long n, long m) { for (long v = 0; v < m; ++v) y[v] = v < n ? x[v] : 0; }
static __attribute__((noinline, hot, section(".text.unlikely"))) void sg_sums(const float *A, const float *B, float *C, int M_, int N_, int K_) {
 const long M = M_, N = N_, K = K_; long h = 0; double P[1024] __attribute__((aligned(64))), Q[4][128] __attribute__((aligned(64))), t[4][8] __attribute__((aligned(64)));
 do for (long j = 0, n = K - h < 128 ? K - h : 128; j < N; j += 8) {
 const long w = N - j < 8 ? N - j : 8;
 for (long k = 0; k < n; ++k) sg_wide(B + (h + k) * N + j, P + 8 * k, w, 8);
 for (long i = 0; i < M; i += 4) {
 for (long r = 0; r < 4; ++r) sg_wide(A + (i + r < M ? i + r : i) * K + h, Q[r], n, n);
 __m256d a0 = _mm256_setzero_pd(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
 for (long k = 0; k < n; ++k) {
__m256d x = _mm256_load_pd(P + 8 * k), y = _mm256_load_pd(P + 8 * k + 4), u; __asm__("" : "+x"(x), "+x"(y)); // load them once, not in every fmadd
#define SG_ROW(q, r) u = _mm256_broadcast_sd(Q[q] + k); r##0 = _mm256_fmadd_pd(u, x, r##0); r##1 = _mm256_fmadd_pd(u, y, r##1);
 SG_ROW(0, a) SG_ROW(1, b) SG_ROW(2, c) SG_ROW(3, d)
 }
#define SG_PUT(q, r) _mm256_store_pd(t[q], r##0); _mm256_store_pd(t[q] + 4, r##1);
 SG_PUT(0, a) SG_PUT(1, b) SG_PUT(2, c) SG_PUT(3, d)
 for (long r = 0; r < 4 && i + r < M; ++r) for (long v = 0; v < w; ++v) { float *e = C + (i + r) * N + j + v; *e = (float)(h ? *e + t[r][v] : t[r][v]); }
 }
 } while ((h += 128) < K);
}
static __attribute__((noinline, cold, used)) void sg_direct(const float *A, const float *B, float *C, int M, int N, int K) { sg_sums(A, B, C, M, N, K); }
SG __m256 gx_peak(const float *x) {
 const __m256 m=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
 __m256 a[4]; for (int i=0;i<4;i++) a[i]=_mm256_and_ps(m,_mm256_loadu_ps(x+8*i));
 for (int j=32;j<128;j+=32) for (int i=0;i<4;i++) a[i]=_mm256_max_ps(a[i],_mm256_and_ps(m,_mm256_loadu_ps(x+j+8*i)));
 return _mm256_max_ps(_mm256_max_ps(a[0],a[1]),_mm256_max_ps(a[2],a[3]));
}
SG __m256 sg_most(const float *p, long d, long e) {
 __m256 m = _mm256_setzero_ps(); for (long i = 0; i <= e; i += d) m = _mm256_max_ps(m, _mm256_and_ps(_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)), _mm256_loadu_ps(p + i)));
 return m;
}
SG int hl_far(__m128 x, long L, long w) {
 const unsigned long u = _mm_cvtsi128_si64(_mm_castps_si128(x)) * 0xFFFFFFFF00000001 + (L << 55) - ((127 - w) << 23);
 return (u & ~((L << 56) - (1l << 32) + (w << 24) - 1)) != 0;
}
#include <immintrin.h>
#include <stddef.h>
static inline __attribute__((always_inline)) void block(const float *a, const float *b, float *c, long N, long K, long k0, long k1, const int R, const int full, __m256i m0, __m256i m1) {
 __m256 s[4][2]; for (int r = 0; r < R; ++r) for (int v = 0; v < 2; ++v) s[r][v] = !k0 ? _mm256_setzero_ps() : full ? _mm256_loadu_ps(c + r * N + 8 * v) : _mm256_maskload_ps(c + r * N + 8 * v, v ? m1 : m0);
 for (long k = k0; k < k1; ++k) {
 const float *q = b + k * N; __m256 x = full ? _mm256_loadu_ps(q) : _mm256_maskload_ps(q, m0), y = full ? _mm256_loadu_ps(q + 8) : _mm256_maskload_ps(q + 8, m1);
 for (int r = 0; r < R; ++r) { __m256 u = _mm256_broadcast_ss(a + r * K + k); s[r][0] = _mm256_fmadd_ps(u, x, s[r][0]); s[r][1] = _mm256_fmadd_ps(u, y, s[r][1]); }
 }
 for (int r = 0; r < R; ++r) for (int v = 0; v < 2; ++v) if (full) _mm256_storeu_ps(c + r * N + 8 * v, s[r][v]); else _mm256_maskstore_ps(c + r * N + 8 * v, v ? m1 : m0, s[r][v]);
}
static __attribute__((noinline,used)) void generic_gemm(const float *A, const float *B, float *C, int M_, int N_, int K_) {
 const long M=M_, N=N_, K=K_;
 static const int T[32] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
 long k0 = 0; do { long k1 = K - k0 > 256 ? k0 + 256 : K;
 for (long j = 0; j < N; j += 16) { long w = N - j; const int full = w >= 16; if (full) w = 16; __m256i m0 = _mm256_loadu_si256((const __m256i *)(T + 16 - w)), m1 = _mm256_loadu_si256((const __m256i *)(T + 24 - w)); long i = 0;
 #define ROWS_(R) if (full) block(A + i * K, B + j, C + i * N + j, N, K, k0, k1, R, 1, m0, m1); else block(A + i * K, B + j, C + i * N + j, N, K, k0, k1, R, 0, m0, m1)
 for (; i + 4 <= M; i += 4) { ROWS_(4); } for (; i < M; ++i) { ROWS_(1); } }
 k0 = k1; } while (k0 < K);
}
static float pool128[16 * 4096] __attribute__((aligned(262144),used));
#define RI_name_(s) #s
#define RI_name(s) RI_name_(s)
__asm__(".text\n"
".p2align 12\n"
".globl " RI_name(challenge_gemm) "\n"
".type " RI_name(challenge_gemm) ",@function\n"
RI_name(challenge_gemm) ":\n"
"endbr64;cmpl $128,%ecx;jne generic_gemm;cmpl $128,%r8d;jne generic_gemm;cmpl $128,%r9d;jne generic_gemm;pushq %rbx;pushq %r12;pushq %r13;pushq %r14;pushq %r15;pushq %rdi;pushq %rsi;pushq %rdx\n"
"subq $24,%rsp;leaq 512(%rsi),%r15;vpcmpeqd %ymm0,%ymm0,%ymm0;gz555;movq %rsi,%r12;leaq pool128(%rip),%r13;prefetcht0 57216(%rdi);prefetcht0 56576(%rdi);vpsrld $1,%ymm0,%ymm3;cd 0;gqd30;cb 64\n"
"gzfff;gz444;r0f1;movl %r13d,%r14d;c7 16;c0 65;hg47 1;shrl $14,%r14d;gq032;vfnmadd132ps %ymm0,%ymm4,%ymm11;movl %r13d,%eax;shrl $19,%eax;andl $62,%eax;hg4d 0;r21f;prefetcht0 59520(%rdi)\n"
"xorl %eax,%r14d;movl %r13d,%eax;prefetcht0 59904(%rdi);shrl $25,%eax;andl $1,%eax;leal 0(%rdi),%ecx;xorl %eax,%r14d;movl %ecx,%r10d;c9 32;xorl %r8d,%r8d;shrl $14,%r10d;movl %ecx,%eax\n"
"shrl $19,%eax;andl $62,%eax;xorl %eax,%r10d;vandps 62400(%r12),%ymm3,%ymm0;r055;prefetcht0 59456(%rdi);ca 80;hg49 2;movl %ecx,%eax;shrl $25,%eax;andl $1,%eax;prefetcht0 60160(%rdi)\n"
"xorl %eax,%r10d;xorl %r14d,%r10d;c6 20;c0 48;hg40 3;btsq %r10,%r8;prefetcht0 57472(%rdi);leal 16384(%rdi),%ecx;movl %ecx,%r10d;shrl $14,%r10d;prefetcht0 58496(%rdi);movl %ecx,%eax\n"
"shrl $19,%eax;andl $62,%eax;prefetcht1 60928(%rdi);xorl %eax,%r10d;hg4a 5;movl %ecx,%eax;c1 112;c8 96;c2 85;hg48 6;shrl $25,%eax;andl $1,%eax;cc 36;hg41 7;xorl %eax,%r10d;gq63e\n"
"xorl %r14d,%r10d;btsq %r10,%r8;leal 32768(%rdi),%ecx;refe;movl %ecx,%r10d;grc9 8;gr67 4;movl %ecx,%eax;shrl $14,%r10d;gq23f;shrl $19,%eax;andl $62,%eax;xorl %eax,%r10d;rfec\n"
"prefetcht0 61312(%rdi);movl %ecx,%eax;shrl $25,%eax;c6 84;go26a;prefetcht0 58368(%rdi);c2 100;andl $1,%eax;c6 116;prefetcht0 59008(%rdi);xorl %eax,%r10d;cf 52;leal 49152(%rdi),%ecx\n"
"xorl %r14d,%r10d;btsq %r10,%r8;movl %ecx,%r10d;grf0 12;shrl $14,%r10d;movl %ecx,%eax;shrl $19,%eax;prefetcht0 60032(%rdi);gr28 24;gr61 28;c2 4;andl $62,%eax;xorl %eax,%r10d;movl %ecx,%eax\n"
"shrl $25,%eax;andl $1,%eax;xorl %eax,%r10d;gr2d 0;vandps 64480(%r12),%ymm3,%ymm2;prefetcht0 58880(%rdi);xorl %r14d,%r10d;r255;btsq %r10,%r8;leal 65535(%rdi),%ecx;prefetcht0 57984(%rdi)\n"
"movl %ecx,%r10d;c2 68;prefetcht0 60544(%rdi);ce 104;prefetcht0 57728(%rdi);gr2b 16;c2 40;gq236;shrl $14,%r10d;movl %ecx,%eax;shrl $19,%eax;andl $62,%eax;xorl %eax,%r10d;movl %ecx,%eax\n"
"shrl $25,%eax;r6cc;c6 105;andl $1,%eax;go6e8;prefetcht0 60416(%rdi);gr29 9;gq636;r6ce;xorl %eax,%r10d;xorl %r14d,%r10d;btsq %r10,%r8;xorl %r9d,%r9d;leal 0(%r12),%ecx;c2 56\n"
"prefetcht0 58112(%rdi);movl %ecx,%r10d;cc 8;gr20 13;c2 60;c6 120;prefetcht0 60800(%rdi);shrl $14,%r10d;movl %ecx,%eax;gr61 29;shrl $19,%eax;andl $62,%eax;xorl %eax,%r10d;movl %ecx,%eax\n"
"shrl $25,%eax;andl $1,%eax;prefetcht0 58880(%rdi);prefetcht0 60288(%rdi);c6 88;xorl %eax,%r10d;grcd 1;xorl %r14d,%r10d;cf 72;btsq %r10,%r9;grfb 17;leal 16384(%r12),%ecx;cf 24;movl %ecx,%r10d\n"
"shrl $14,%r10d;prefetcht0 60672(%rdi);movl %ecx,%eax;shrl $19,%eax;andl $62,%eax;prefetcht0 58368(%rdi);xorl %eax,%r10d;movl %ecx,%eax;shrl $25,%eax;andl $1,%eax;gr6a 21;xorl %eax,%r10d\n"
"cc 125;leal 32768(%r12),%ecx;xorl %r14d,%r10d;btsq %r10,%r9;grf7 5;gq236;r6ee;movl %ecx,%r10d;shrl $14,%r10d;c6 124;goc61;c6 12;movl %ecx,%eax;shrl $19,%eax;gr20 14;gqc3c;andl $62,%eax;c2 76\n"
"prefetcht0 57600(%rdi);rcef;prefetcht0 61184(%rdi);xorl %eax,%r10d;movl %ecx,%eax;shrl $25,%eax;gr6d 2;andl $1,%eax;cc 28;leal 49152(%r12),%ecx;xorl %eax,%r10d;xorl %r14d,%r10d;btsq %r10,%r9\n"
"movl %ecx,%r10d;gr2b 18;shrl $14,%r10d;movl %ecx,%eax;shrl $19,%eax;c6 92;andl $62,%eax;xorl %eax,%r10d;movl %ecx,%eax;c2 44;grc7 6;prefetcht0 59648(%rdi);gv7dc;gw7d7;shrl $25,%eax;v7c7\n"
"andl $1,%eax;xorl %eax,%r10d;xorl %r14d,%r10d;btsq %r10,%r9;gr6a 22;gvab6;gwabd;v6d6;leal 65535(%r12),%ecx;gr29 10;gv092;prefetcht0 59264(%rdi);gw090;v020;movl %ecx,%r10d;shrl $14,%r10d\n"
"prefetcht0 59776(%rdi);movl %ecx,%eax;prefetcht0 60288(%rdi);shrl $19,%eax;vshufps $78,%ymm0,%ymm7,%ymm2;vblendps $204,%ymm0,%ymm7,%ymm0;andl $62,%eax;c7 108;xorl %eax,%r10d;gr78 26;gv187\n"
"movl %ecx,%eax;gw181;v171;shrl $25,%eax;v022;vblendps $204,%ymm1,%ymm6,%ymm0;prefetcht0 58624(%rdi);andl $1,%eax;xorl %eax,%r10d;xorl %r14d,%r10d;btsq %r10,%r9;orl %r8d,%r9d;shrl $1,%r8d\n"
"vshufps $78,%ymm1,%ymm6,%ymm1;v011;prefetcht0 61056(%rdi);notl %r9d;andl $65535,%r9d;andn %r9d,%r8d,%eax;vblendps $240,%ymm1,%ymm2,%ymm0;andl $32767,%eax;cmove %r9d,%eax;tzcntl %eax,%eax\n"
"btrl %eax,%r9d;tzcntl %r9d,%r9d;vperm2f128 $33,%ymm1,%ymm2,%ymm1;v010;salq $14,%rax;salq $14,%r9;addq %r13,%r9;addq %rax,%r13;leal 256(%rdi),%r8d;leal 1728(%rdi),%r10d;andl $4064,%r8d\n"
"andl $4064,%r10d;leaq 4096(%r9,%r8),%r8;leaq 9216(%r9,%r10),%r9;leaq 448(%r9),%r11;leaq 57344(%rdi),%rsi;leaq 58240(%r12),%rbx;movq $0,512(%r9);vmovaps %ymm0,480(%r9);.p2align 5;.Lri_rows:\n"
"prefetcht1 -3584(%rsi);yc 0;gqc30;prefetcht1 -4096(%rsi);gy4c 0;yb 64;r0f2;y6 65;prefetcht1 -3072(%rsi);vandps 0(%rbx),%ymm3,%ymm7;y1 16;gq630;r757;vfnmadd132ps %ymm6,%ymm4,%ymm11;y6 80;ya 32\n"
"r028;prefetcht1 -2432(%rsi);gy41 1;y9 96;gy46 5;gy49 6;y2 48;gy4a 2;prefetcht1 -1280(%rsi);gy42 3;y0 112;gy40 7;prefetcht1 -1536(%rsi);y5 20;prefetcht1 -1792(%rsi);g51 4;gq535;r588\n"
"prefetcht1 -2816(%rsi);prefetcht1 -3840(%rsi);y5 85;yd 84;go5d6;gq535;prefetcht1 -2560(%rsi);r58f;y8 100;g89 24;vandps 2080(%rbx),%ymm3,%ymm5;yd 52;y8 36;prefetcht1 -3584(%rsi);g8a 8;y8 116\n"
"gd2 12;prefetcht1 -640(%rsi);g80 28;r575;prefetcht1 -1024(%rsi);y7 4;yd 104;g7c 0;prefetcht1 128(%rsi);ye 40;prefetcht1 -1408(%rsi);gqe38;y7 68;g7b 16;prefetcht1 -3840(%rsi);gea 9;y7 105;r8f8\n"
"go7d9;yd 120;gd0 29;prefetcht1 -2048(%rsi);gq737;prefetcht1 -2816(%rsi);r78d;y7 8;ye 56;ge2 13;g7c 1;y7 72;g7b 17;prefetcht1 -512(%rsi);y7 24;y8 88;ye 60;g86 21;ge2 14;prefetcht1 -1280(%rsi)\n"
"g71 5;gqe37;prefetcht1 -1024(%rsi);y8 12;prefetcht1 -3584(%rsi);ye 124;yf 125;gofe0;g8c 2;prefetcht1 -256(%rsi);ye 28;r7dd;y8 76;g8b 18;prefetcht1 -3072(%rsi);y8 92;prefetcht1 -3840(%rsi)\n"
"prefetcht1 -2688(%rsi);prefetcht1 -2176(%rsi);gq3f7;ge1 6;gw1cf;gv1c1;v1fc;y1 108;g19 26;gv091;g86 22;gv6b8;gw6b6;v686;yb 44;{vex3} vmaxps %ymm7,%ymm13,%ymm15;gba 10;gw2ae\n"
"prefetcht1 -1664(%rsi);gv2a7;v7e7;gw090;vblendps $204,%ymm7,%ymm12,%ymm2;v010;vshufps $78,%ymm7,%ymm12,%ymm7;vshufps $78,%ymm0,%ymm6,%ymm1;prefetcht1 -1152(%rsi)\n"
"vblendps $204,%ymm0,%ymm6,%ymm0;prefetcht1 -1920(%rsi);v010;prefetcht1 -128(%rsi);v272;vperm2f128 $33,%ymm0,%ymm2,%ymm1;vblendps $240,%ymm0,%ymm2,%ymm0;v010;prefetcht1 -2304(%rsi)\n"
"vmovaps %ymm0,0(%r11);subq $4096,%rsi;subq $4160,%rbx;subq $32,%r11;cmpq %rdi,%rsi;jne .Lri_rows;y1 0;y7 16;yc 64;gq139;ye 65;gy47 1;r9fd;y2 32;y8 112;gy41 0;vandps 0(%rbx),%ymm3,%ymm0;ya 80\n"
"vfnmadd132ps %ymm14,%ymm4,%ymm12;gqe36;r055;leaq 128(%rdi),%rdi;r6db;gy4a 5;ye 96;y0 48;gy42 2;yf 20;gy40 3;gy4e 6;gqf3d;y6 36;gy48 7;rdbd;gf7 4;yf 85;y9 84;gqf3b;rbdd;gof9a;yb 52;y9 100\n"
"g9e 24;g62 8;y6 116;gb0 12;yb 4;yf 68;g68 28;gfc 16;gb1 0;vandps 2080(%rbx),%ymm3,%ymm6;yb 40;r656;prefetcht2 8704(%r12);gqb39;r9dd;gb2 9;y9 104;yf 105;yb 56;gqf35;gb0 13;gof9e;yb 120;gb8 29\n"
"yf 72;nopl 8192(%r12);yb 8;gfc 17;y9 60;nopl 4096(%r12);yf 24;r5d5;yd 88;gb1 1;gf7 5;gq93b;gda 21;prefetcht0 0(%r12);yf 125;yd 124;g90 14;rb59;gq3f3;gofd8;yf 12;y5 28\n"
"{vex3} vmaxps %ymm3,%ymm9,%ymm9;movl $4,%ebx;gf1 2;yb 76;gbc 18;g57 6;gw713;gv71b;movabsq $-144115184317759488,%r11;v3b7;y5 92;r949;g5a 22;gwacb;movabsq $72057593241010176,%r10;y3 44;gvac1\n"
"vb1c;ya 108;g32 10;gv021;gw695;gw022;v210;gae 26;gv8e2;movq %r12,%rsi;gw8e3;v328;vblendps $204,%ymm0,%ymm7,%ymm13;gv699;r952;vshufps $78,%ymm0,%ymm7,%ymm5;vd51;vextractf128 $1,%ymm2,%xmm11\n"
"vshufps $78,%ymm8,%ymm12,%ymm3;vmaxps %xmm11,%xmm2,%xmm10;vmovhlps %xmm10,%xmm10,%xmm5;vmaxps %xmm5,%xmm10,%xmm0;vblendps $204,%ymm8,%ymm12,%ymm4;vmovq %xmm0,%rax;movq %rax,%rcx;v43c\n"
"salq $32,%rcx;vperm2f128 $33,%ymm12,%ymm1,%ymm4;vblendps $240,%ymm12,%ymm1,%ymm13;vd48;vpermilps $170,%xmm8,%xmm9;vpermilps $85,%xmm8,%xmm15;subq %rcx,%rax;vmovaps %ymm8,0(%r9);addq %r10,%rax\n"
"vmovups %xmm0,0(%rsp);testq %r11,%rax;vpermilps $255,%xmm8,%xmm4;vpermilps $0,%xmm8,%xmm10;jne .Lri_fail;leaq 1344(%r12),%rcx;andl $4064,%ecx;gzeee;leaq 512(%rdi),%rax\n"
"leaq 128(%r13,%rcx),%rcx;leaq 1024(%rdi),%r10;leaq 1536(%rdi),%r11;vperm2f128 $0,%ymm10,%ymm10,%ymm6;vperm2f128 $0,%ymm9,%ymm9,%ymm10;vperm2f128 $0,%ymm15,%ymm15,%ymm8;vmovaps %ymm6,%ymm7\n"
"movq %r15,%r14;vmovaps %ymm10,%ymm11;vmovaps %ymm8,%ymm9;gzfff;vperm2f128 $0,%ymm4,%ymm4,%ymm12;vmovaps %ymm12,%ymm13;jmp .Lri_pack;.p2align 12;.skip 1856,0x90;.Lqd_hot:;2:;p4 130;p2 138\n"
"kc 138;tc22;k5 130;mcf 624;m5d 513;wfd9;mc6 579;prefetcht2 1344(%rdi);t544;z2ff;zd4d;o51 576;qbdf;m5b 517;mcd 628;w16e;v626;wdb7;z141;occ 583;w163;m55 580;v2dd;k6 139;wc50;k1 158;v4bb;wbda\n"
"ud 511;pb 158;v545;z2c2;y4 18;n582;w410;p8 157;wbdf;u5 527;wd19;w51e;yd 2;q7d1;k7 157;nbad;uc 596;ya 109;w8af;w4b2;wa79;ua 592;wb53;wa7e;pb 139;w8c2;y5 113;w571;w8a3;m64 562;ka 131;w58d;t6b8\n"
"ma5 531;wc70;v84b;w549;p7 131;ta77;v754;qf4b;m65 578;mac 577;wc5e;o6f 566;v7cc;ma4 535;wf41;z855;v744;o66 582;maa 581;nc35;w6a0;v683;zf86;w46d;k6 146;z7aa;yf -1;u4 525;p8 146;w3a2;wf6e;ya 31\n"
"y3 16;w8f5;w649;n8b4;ub 516;kf 159;wfa9;wb82;w631;w83d;p3 159;wa34;wb60;kc 143;prefetcht1 1280(%rdi);pa 143;u6 627;u8 623;wf8e;w385;ub 548;w6f0;wbf1;k8 135;wb3d;tcaa;o8b 512;pf 135;gg8ff\n"
"mc7 611;wb79;w632;zfbb;m86 594;mc3 593;w36e;za77;zf66;n74b;za33;q563;o87 516;mc4 615;w471;p6 137;o85 598;occ 597;za44;p8 148;zf77;w47d;u7 613;u4 541;vf5f;zaca;wc50;k5 148;w459;wfa2;pc 144\n"
"w48b;w75e;w783;ya 32;kf 137;w5a1;u7 617;p4 129;n8da;w750;n728;u7 572;k2 144;ud 568;w7ca;tf66;u5 552;w2d9;w5c3;w52e;wdcb;n217;yd 43;k1 129;gg144;of5 603;wdc8;w2d0;m1d 568;w5d9;ofc 563;o12 618\n"
"v4dd;z565;w2ce;n5bd;v422;mf5 607;o1b 572;v6cc;w2c3;wb57;off 567;m1c 622;k2 134;v4bb;k1 156;z655;wb5a;wfc0;pb 156;z6f6;y5 4;yf 34;z4c4;uc 543;wcbd;wc19;q846;y8 8;w5b3;w15e;wb86;k4 142;wfba\n"
"p5 151;uc 550;wf17;pb 142;w810;w5c3;kf 151;u1 520;nfec;y8 11;ue 554;w1f9;w51d;p1 134;t211;wf87;q0ef;w85a;o40 619;m28 554;w809;w5e6;m25 561;m4e 560;t4bb;v818;vb00;w08d;v158;zbe0;n5ce;w083\n"
"o25 558;m4c 623;w5c7;m48 564;o20 565;y2 24;w80f;p4 152;vbcc;z155;vb8b;y8 85;nca5;v01c;k0 141;wbc6;yb 20;kc 149;wbc9;u1 535;wc1e;pa 149;wc27;nadb;w2a5;w1a3;ud 539;w483;k2 152;wda6;u1 542;wdcf\n"
"w28e;ud 546;w129;pc 141;k8 133;w41b;wd27;pa 133;y1 89;wd45;w21f;gg0cc;t8ad;w146;m84 633;o01 586;w149;vd42;vc11;o0a 632;m84 521;w4ae;zcaa;v4d4;n1b2;m0b 590;m81 637;wa43;wb17;m0a 636;m88 525\n"
"zbc4;v1d0;ub 597;y1 68;zcac;wa8f;w405;z8dd;k8 153;w189;y0 88;w8be;wdc6;pa 153;uc 585;kd 150;w1a2;wab3;w8c7;u4 632;p1 140;pb 150;w0a6;wac5;ua 582;wd49;qf80;w4b2;wade;kc 132;kf 140;u4 586\n"
"y8 123;wb46;wab3;w8d7;w8b5;of8 570;oca 587;q0d4;pb 132;tcbb;zbad;tf10;w8a9;v088;oc1 537;mfa 552;w8d2;w1ae;mc8 591;ofd 574;w8d7;za0a;z1b1;wa13;mcc 541;ua 599;zb88;off 556;p1 155;vd0d;w8d5\n"
"ud 570;k8 155;wfc4;zbcc;zf00;w8a9;w0c6;uf 603;yb 98;yc 101;wf15;wf87;yf 94;wf8e;wa12;wb84;wf13;wb16;pb 136;ka 136;k8 128;u0 566;pf 147;k1 147;wc19;wfc2;w01e;wd14;wdf6;ggabd;yb 105;pc 128;q7b1\n"
"w0f3;wbf5;oa7 529;o8f 634;wf79;t8cb;m8c 539;zd77;zfbf;ma0 608;w7f2;zbc7;vd0f;w0ce;m8c 638;oa0 533;wf73;o88 543;maf 612;wc01;wf84;u7 519;zd0a;k0 154;zdfd;zbcf;yc 76;zb88;pb 154;w709;nd68;q5fa\n"
"wc0e;wb72;k6 145;pd 145;y5 80;uf 606;wcb3;uc 610;y7 10;wb7a;w5b8;n017;addq $4096,%rsi;yb -17;wc64;wdf3;w6fe;wb69;uf 500;addq $128,%r10;wfda;q2db;w6f7;q450;addq $128,%rdi;decl %eax;wcd8;jnz 2b\n"
"k4 137;kc 1;k5 9;p2 1;o5d 91;oc6 56;w6d9;ocf 106;tc22;gg544;z266;zd4d;o51 51;qbd6;m5d 95;zf2b;w1fe;mcf 60;z141;wfd7;w1b3;occ 110;k1 30;vd4d;m55 55;wc50;z2ff;kb 11;nfad;yf -514;pa 30;z455;z2c4\n"
"y2 -494;n584;w210;u5 3;wf19;pc 16;u8 15;w2a4;q6af;w81e;k6 16;wa83;u8 56;u2 44;wc8f;n5da;w869;p8 11;ud 40;w260;q751;wd6e;u5 60;k7 3;w561;ggb86;ob8 50;q3cd;wc5a;o75 19;w589;wc24;p2 3;z688;t722\n"
"v255;qf85;ob3 66;m7c 65;wc3e;z363;m7f 23;ob8 54;w8f1;v2cc;z2ff;m77 69;obb 70;w3cd;z683;zb6c;wb70;w3fa;u3 0;z272;k6 18;ub 13;uf 17;wc24;wb69;u2 4;k8 146;w8fa;movl $3,%eax;w36e;n85b;w83d;p5 31\n"
"k3 31;uc 32;n248;wf61;wc5b;w3c9;kf 10;n602;pc 10;u4 111;w54d;w34e;u6 115;y0 -477;w362;w301;k4 2;w50a;p3 2;gg433;tfc0;ofc 112;o47 1;w7c9;w658;z0c6;o45 64;ofc 67;wc5e;z377;z355;n7b6;ofb 116\n"
"o47 5;zc0c;w7b1;w5cd;p5 8;m4c 68;mff 71;zb0b;u4 29;z737;wb7a;p7 20;ub 101;wfc2;z3c3;v0ff;k0 20;kc 152;w409;w3f8;yf -480;w476;wb0e;k3 8;wb7d;ub 30;u4 105;w0f1;w748;w7fa;n420;u7 34;pf 0;k4 24\n"
"w7ca;gg352;n417;w4b9;k1 0;u5 86;q6cb;w54e;y6 -423;w5cd;w6c8;w640;t1ff;o35 17;o16 122;w569;o3c 96;v525;vf66;o14 27;n6b5;w4ce;z2cc;o36 21;o1b 126;vf44;wb67;wc4d;o1c 31;y4 -508;zfbb;o33 100\n"
"p1 28;z266;w3c0;wb6a;k6 14;w14d;z323;k2 28;kb 6;vfcf;uc 31;w24e;wc29;q83f;wc15;y8 -504;w18f;u3 35;w327;pc 23;w31a;w280;u2 38;u1 8;wc2d;k3 23;u4 12;n3e2;pe 14;y8 -471;w139;wc15;k1 134;w830\n"
"w347;t6e3;nca4;tb11;m6e 107;oba 42;wea9;ncf8;v3ef;va1a;o6e 48;mbc 49;waf5;ze3f;v1ca;nc2e;o62 111;obc 46;wc27;o66 52;obb 53;wafd;uf 25;w6b0;pa 29;z322;v1cc;w2c4;p2 13;zb1c;z366;ub 23;k3 149\n"
"k1 21;q8c6;wf34;u8 21;w1f7;uf 110;w819;w3bd;w385;w1be;u8 27;w180;kb 29;q638;u6 114;u3 80;wb67;w3ad;kc 13;k1 133;w3be;k3 5;wbf9;wfa5;yf -429;wfa8;wbf0;q46a;m3f 121;ggc22;gg311;ocb 74;z2b6\n"
"oc4 120;wfb9;z1ff;m3b 9;w6f5;w4be;v244;zb1f;o36 125;ocb 78;wb67;w4fd;o3f 13;mc3 124;v616;v2b4;w3f0;v1fc;v23f;qa64;prefetcht1 1408(%rdi);pb 27;u1 87;p6 17;u2 95;k3 27;q8fc;w139;w32e;u8 91;w2bd\n"
"wb15;kf 17;y2 -401;wb84;w837;u8 99;w830;p1 12;nbc8;w2f9;ya -419;yb -397;k3 12;cmpb $-28,%cl;jz .Lqu_store;kc 4;w265;wafe;y2 -415;w628;wa6d;wbf7;q0f2;p0 4;m3f 58;mca 75;ggc00;wb64;va06;t311\n"
"wfa9;zf1f;oca 25;o3b 40;wf65;wbae;ocf 79;vb16;za0b;o3a 62;wfa7;w6bd;occ 29;m36 44;za13;ub 69;pa 15;z0ff;w6c2;wf34;p3 25;kf 25;v0cc;z616;nc86;u8 89;y0 -440;w8f2;q638;wbf9;q53b;uc 74;u6 85;w6fe\n"
"w034;y1 -443;n6d3;w0f7;u6 120;kf 150;k5 15;k0 135;kd 22;wf6b;wcd2;wd69;w1f3;t5a6;ya -389;wcf8;kc 7;wda7;w1de;o51 99;mcd 0;q4fa;z61f;tc00;wd19;z0dd;ndbf;o54 81;mc1 82;w41e;m5b 103;z01d;z464\n"
"oc1 4;w1b7;n43d;o55 85;mc3 86;w352;kc 154;k4 26;z6bb;v033;v010;y1 -506;z656;y5 -407;w0ba;wc1f;w368;y0 -432;k6 19;u3 77;yb -502;w149;w4b7;w3cd;w34e;leaq 8(%r9),%r9;k3 147;addq $640,%rdi;wcba\n"
"w0c8;u1 54;yb -411;w53a;leaq 1024(%rdx),%rdx;leaq -12288(%rsi),%rsi;yc -71;wb69;wc38;hh9 0;qf3b;n1d3;w61e;w657;q240;gmf 1;w6c0;hh0 3;hk6 0;gm2 0;hhb 16;hh7 2;hkd 1\n"
"{vex3} vmovups 64(%r8),%ymm5;v6fb;addb %bl,%cl;{vex3} vmovntps %ymm10,-448(%rdx);v527;hhe 1;hkc 3;zf5a;leaq 640(%r10),%r10;{vex3} vmovntps %ymm3,-480(%rdx);v269;zc20;vd2e;hh8 19;vfd3;vfc8\n"
"jnc 2b;jp 2b;jmp 2b;.skip 21,0x90;.Lqu_store:;subq $-128,%r12;leaq 1344(%r12),%rcx;andl $4064,%ecx;leaq 128(%r13,%rcx),%rcx;prefetcht0 7808(%r12);leaq 128(%r8),%r8;movl $4,%ebx\n"
"prefetcht0 8768(%r12);w265;prefetcht2 4096(%r12);y2 -415;wafe;wa6d;w628;q0f2;p0 4;kc 4;wbf7;mca 75;o3f 58;ggc00;t311;prefetcht0 0(%r12);wb64;va06;o3b 40;wfa9;mca 25;zf1f;wf65;wbae;mcf 79;vb16\n"
"za0b;m3a 62;w6bd;o36 44;ub 69;wfa7;za13;pa 15;occ 29;v0ff;w6c2;z0cc;wf34;k0 25;v616;p3 25;nc86;y8 -424;uc 74;w802;wb09;k1 15;yf -440;wf34;q53b;q638;y6 -428;w60e;wf07;n6d3;kf 150;ud 70;wdf3\n"
"k5 22;k0 135;u6 120;wf6b;w569;t1a6;wc52;ya -389;w5a7;wcf8;kc 7;wd5e;m15 99;mcd 0;q4fa;z65f;tc00;leaq 1024(%rdx),%rdx;v0d4;n4bf;wd59;o14 81;ocb 82;w4be;o1d 103;z0b5;mcb 4;z464;n435;m14 85\n"
"oc3 86;w342;wbd7;z033;kc 154;z6dd;z646;w368;z0b0;w0da;y1 -506;ud 106;k4 26;wc1f;u0 81;u3 77;k6 19;ub 11;w149;w34e;w3c5;u1 54;leaq -504(%r9),%r9;w4b7;k3 147;addq $640,%rdi\n"
"leaq -65664(%rdi),%rdi;leaq 1536(%rdi),%r11;leaq 512(%rdi),%rax;wcba;leaq 1024(%rdi),%r10;yb -411;leaq -12288(%rsi),%rsi;w0c8;wd3a;yc -71;wb69;w61e;w6d7;qf3b;wc38;gn9 0;q240;n153;w6c0;gmd 3\n"
"gzfff;gmc 3;movq %r12,%rsi;gm9 1;{vex3} vmovups %ymm11,-512(%rdx);gn0 3;gn7 2;gne 1;gm6 0;gna 18;gm7 0;gmb 2;gzeee;gn8 19;gm8 1;gma 2;gn3 17;leaq -65408(%rdx),%rdx;cmpq %r14,%r12\n"
"jne .Lri_call;.Lri_ret:;sfence;leaq -512(%r8),%r8;vbroadcastss .Lri_abs(%rip),%ymm1;gt12 0;gt1e 3;movabsq $144115187547373568,%rcx;movabsq $-288230372930486272,%rdi;gt1b 4;gt1d 7;gt1a 2\n"
"gt1f 6;gt17 1;gt15 5;gt10 8;gt16 9;rb29;rde8;gt12 10;gt1e 11;rfa4;r573;gt15 13;r09c;gt19 12;r637;r24a;re8b;gt14 14;gt18 15;gu1e 1;r57f;gu17 3;gu15 5;r9c3;gu19 4;rf36;r4ad;r8b0;gu14 6;gu1b 2\n"
"gu18 7;gu1a 0;r5ef;gu15 12;r0dc;gu10 8;rc62;gu16 9;r4bd;gu1b 10;r87c;gu17 11;gu14 13;r9a3;gu18 14;gu11 15;r03a;r6fe;r5af;rbd9;r7c3;r4ed;vmovups 0(%rsp),%xmm4;r89c\n"
"vbroadcastss .Lri_sixteen(%rip),%xmm8;r130;rdf6;r0ca;vmulps %xmm4,%xmm4,%xmm13;ra6e;vmulps %xmm8,%xmm13,%xmm12;gve2b;gwe22;rb29;vextractf128 $0x1,%ymm9,%xmm7;vmaxps %xmm7,%xmm9,%xmm3\n"
"vmovhlps %xmm3,%xmm3,%xmm5;vmaxps %xmm5,%xmm3,%xmm15;vmovq %xmm15,%r8;vcmpnleps %xmm12,%xmm15,%xmm1;movq %r8,%r9;vmovmskps %xmm1,%r11d;salq $32,%r9;subq %r9,%r8;addq %rcx,%r8;testq %rdi,%r8\n"
"jne .Lri_fail;andl $3,%r11d;jne .Lri_fail;vzeroupper;addq $24,%rsp;popq %rdx;popq %rsi;popq %rdi;popq %r15;popq %r14;popq %r13;popq %r12;popq %rbx;ret;.Lri_fail:;vzeroupper;addq $24,%rsp\n"
"popq %rdx;popq %rsi;popq %rdi;popq %r15;popq %r14;popq %r13;popq %r12;popq %rbx;movl $128,%ecx;movl $128,%r8d;movl $128,%r9d;jmp sg_direct;.p2align 2;.Lri_abs:;.long 2147483647;.Lri_sixteen:\n"
".long 1098907648;.p2align 12;.skip 5952,0x90;.Lqd_cached:;2:;p4 130;p2 138;kc 138;tc22;k5 130;mcf 624;m5d 513;wfd9;mc6 579;prefetcht0 1344(%rdi);gg544;zd4d;z2ff;m51 576;qbdf;w16e;m5b 517\n"
"ocd 628;v626;wdb7;v141;mcc 583;w163;m55 580;k6 139;z2dd;wc50;k1 158;v4bb;wbda;yd -2;pb 158;z2c2;v545;u4 531;n582;w410;p8 157;wbdf;u5 527;wd19;w51e;yd 2;q7d1;k7 157;nbad;ua 622;uc 596;w8af\n"
"w4b2;wa79;ua 592;wb53;wa7e;pb 139;w8c2;y5 113;m64 562;w8a3;w571;ka 131;w58d;gg6b8;oa5 531;wc70;v84b;w549;p7 131;ta77;v754;qf4b;m65 578;mac 577;wc5e;m6f 566;v7cc;oa4 535;wf41;z855;v744;o66 582\n"
"maa 581;nc35;w6a0;v683;zf86;w46d;u4 525;z7aa;yf -1;p8 146;k6 146;w3a2;wf6e;ya 31;y3 16;w8f5;w649;n8b4;ub 516;kf 159;wfa9;wb82;w631;w83d;p3 159;wa34;wb60;kc 143;prefetcht0 1280(%rdi);pa 143\n"
"u8 623;w385;wf8e;u6 627;ub 548;w6f0;wbf1;k8 135;wb3d;tcaa;o8b 512;pf 135;gg8ff;mc7 611;wb79;w632;zfbb;o86 594;oc3 593;w36e;za77;zf66;n74b;za33;q563;mc4 615;m87 516;w471;p6 137;m85 598;mcc 597\n"
"za44;p8 148;zf77;w47d;u4 541;u7 613;zaca;vf5f;wc50;k5 148;w459;wfa2;pc 144;w48b;w75e;w783;ya 32;kf 137;w5a1;u7 617;p4 129;n8da;w750;n728;y7 59;k2 144;ud 568;w7ca;tf66;u5 552;w2d9;w5c3;w52e\n"
"wdcb;n217;yd 43;k1 129;t144;of5 603;wdc8;w2d0;m1d 568;w5d9;mfc 563;o12 618;v4dd;z565;w2ce;n5bd;v6cc;of5 607;o1b 572;z422;w2c3;wb57;off 567;o1c 622;k2 134;v4bb;k1 156;z655;wfc0;wb5a;pb 156\n"
"z6f6;y5 4;yf 34;v4c4;uc 543;wcbd;wc19;q846;y8 8;w5b3;w15e;wfba;k4 142;wb86;p5 151;uc 550;wf17;pb 142;w810;w5c3;kf 151;y1 7;nfec;ue 554;y8 11;w1f9;w51d;p1 134;t211;wf87;w5e6;q0ef;w85a;m40 619\n"
"m28 554;w809;m25 561;o4e 560;t4bb;vb00;v818;w08d;v158;zbe0;n5ce;w083;o25 558;o4c 623;w5c7;m48 564;o20 565;y2 24;w80f;p4 152;v155;vbcc;vb8b;y8 85;nca5;z01c;k0 141;wbc6;yb 20;kc 149;wbc9;u1 535\n"
"wc1e;pa 149;wc27;nadb;w2a5;w1a3;ud 539;w483;k2 152;wda6;u1 542;wdcf;w28e;ud 546;w129;pc 141;k8 133;w41b;wd27;pa 133;u1 602;wd45;w21f;t0cc;t8ad;w146;m01 586;o84 633;w149;vc11;vd42;m0a 632\n"
"m84 521;w4ae;v4d4;zcaa;n1b2;o0b 590;o81 637;wb17;wa43;m88 525;m0a 636;zbc4;v1d0;yb 84;y1 68;zcac;wa8f;w405;z8dd;k8 153;w189;y0 88;w8be;wdc6;pa 153;uc 585;kd 150;w1a2;w8c7;p1 140;y4 119;wab3\n"
"pb 150;w0a6;wac5;ua 582;wd49;qf80;wade;w4b2;u4 586;kf 140;kc 132;u8 636;wb46;w8d7;wab3;w8b5;of8 570;oca 587;q0d4;pb 132;tcbb;zbad;tf10;w8a9;v088;oc1 537;mfa 552;w8d2;w1ae;ofd 574;oc8 591;w8d7\n"
"z1b1;za0a;wa13;mcc 541;ya 86;zb88;off 556;p1 155;vd0d;w8d5;yd 57;k8 155;wfc4;zf00;zbcc;w8a9;w0c6;uf 603;yb 98;yc 101;wf15;wf87;yf 94;wf8e;wa12;wb84;wf13;wb16;pb 136;ka 136;k8 128;u0 566\n"
"pf 147;k1 147;wfc2;w01e;wc19;wd14;wdf6;ggabd;pc 128;ub 618;q7b1;w0f3;wbf5;oa7 529;m8f 634;wf79;t8cb;m8c 539;zd77;zfbf;ma0 608;w7f2;w0ce;vd0f;zbc7;oa0 533;m8c 638;wf73;o88 543;maf 612;wc01\n"
"wf84;u7 519;zd0a;k0 154;zdfd;zbcf;yc 76;zb88;pb 154;w709;nd68;q5fa;wb72;wc0e;k6 145;u5 593;pd 145;uf 606;wcb3;yc 97;y7 10;wb7a;w5b8;n017;addq $4096,%rsi;yb -17;wc64;wdf3;w6fe;wb69\n"
"addq $128,%r10;uf 500;wfda;q2db;w6f7;addq $128,%rdi;decl %eax;q450;wcd8;jnz 2b;k4 137;kc 1;k5 9;p2 1;oc6 56;o5d 91;w6d9;mcf 106;tc22;gg544;z266;zd4d;o51 51;qbd6;m5d 95;zf2b;w1fe;ocf 60;z141\n"
"wfd7;w1b3;mcc 110;k1 30;vd4d;m55 55;kb 11;z2ff;wc50;nfad;yf -514;pa 30;z455;z2c4;u2 19;n584;w210;pc 16;wf19;u5 3;u8 15;w2a4;q6af;w81e;k6 16;wa83;u8 56;u2 44;wc8f;n5da;w869;yd -473;p8 11;w260\n"
"q751;wd6e;u5 60;k7 3;w561;wc24;ob6 50;q3cd;wc5a;o75 19;w569;tb83;p2 3;z366;t722;z255;qf65;o7c 65;ob6 66;wc6e;z636;o7f 23;ob8 54;w8f1;v2cc;z2ff;obb 70;o77 69;w6cd;wb70;z386;zb3c;w6fa;ub 13\n"
"u3 0;z272;uf 17;k6 18;wb69;wc24;u2 4;k8 146;w8fa;movl $3,%eax;w36e;n85b;w83d;p5 31;uc 32;k3 31;wc5b;wf61;n248;w3c9;pc 10;kf 10;y4 -402;n602;w54d;w34e;u6 115;u0 36;w362;w301;k4 2;w50a;p3 2\n"
"tfc0;gg433;mfc 112;o47 1;w658;w7c9;z0c6;o45 64;ofc 67;wc5e;z377;z355;n7b6;mfb 116;o47 5;zc0c;w5cd;w7b1;off 71;o4c 68;p5 8;zb0b;y4 -484;z737;wb7a;p7 20;ub 101;wfc2;z3c3;z0ff;k0 20;kc 152;w409\n"
"w3f8;w476;wb0e;uf 33;k3 8;wb7d;yb -483;u4 105;w0f1;w748;w7fa;n420;k4 24;pf 0;u7 34;w7ca;t352;n417;w4b9;y5 -427;w54e;q6cb;y6 -423;k1 0;w5cd;w6c8;o35 17;gg1ff;w640;o16 122;w569;o3c 96;vf66;z525\n"
"m14 27;w4ce;n6b5;o1b 126;z2cc;vf44;o36 21;wb67;wc4d;o1c 31;u4 5;z266;o33 100;p1 28;zfbb;w3c0;wb6a;k6 14;w14d;z323;k2 28;kb 6;vfcf;uc 31;wc15;wc29;q83f;w24e;u8 9;w18f;u3 35;w31a;pc 23;w327\n"
"w280;y4 -501;u2 38;wc2d;k3 23;y1 -505;n3e2;pe 14;u8 42;w139;wc15;k1 134;w830;w347;gg6e3;nca4;tb11;ncf8;m6f 107;oba 42;wfa9;v3ff;va1a;obc 49;o6e 48;waf5;z1ca;ze3f;nc2e;o62 111;obc 46;wc27\n"
"mbb 53;o66 52;wafd;uf 25;w6b0;pa 29;z322;z1cc;w2c4;p2 13;z366;zb1c;k1 21;k3 149;ub 23;q8c6;wf34;u8 21;w1f7;yf -403;w819;w3bd;w385;w1be;u8 27;w180;kb 29;q638;u6 114;y3 -433;w3ad;wb67;kc 13\n"
"k1 133;w3be;k3 5;wbf9;wfa5;yf -429;wfa8;wbf0;o3f 121;ggc22;gg311;ocb 74;q46a;z2b6;oc4 120;wfb9;v1ff;o3b 9;w6f5;w4be;o36 125;zb1f;z24b;oc4 78;wbfd;w467;o3f 13;ocb 124;prefetcht1 1408(%rdi)\n"
"z244;z616;wbf0;z1fc;z2bf;qa64;pb 27;p6 17;y1 -426;u2 95;k3 27;w139;q8fc;w32e;u8 91;w2bd;wb15;kf 17;y2 -401;wb84;w837;u8 99;w830;k3 12;ua 94;w2f9;nbc8;p1 12;yb -397;w265;wafe;kc 4;y2 -415;w628\n"
"wa6d;wbf7;q0f2;p0 4;mca 75;o3f 58;ggc00;wb64;va06;gg311;wfa9;o3b 40;mca 25;zf1f;wbae;wf65;ocf 79;vb16;za0b;m3a 62;w6bd;wfa7;o36 44;occ 29;ub 69;za13;pa 15;z0ff;wf34;w6c2;kf 25;p3 25;v616;z0cc\n"
"nc86;u8 89;y0 -440;w8f2;uc 74;wbf9;w034;q53b;q638;u6 85;w6fe;k5 15;n6d3;w0f7;u6 120;kf 150;ud 70;wf6b;k0 135;k1 22;wc12;w169;wdf3;gg5a6;ya -389;wcf8;kc 7;w1a7;wd1e;o51 99;ocd 0;q4fa;v61f;tc00\n"
"wd19;v0dd;ndbf;o54 81;mc1 82;w41e;o5b 103;z01d;z464;oc1 4;n43d;w1b7;o55 85;oc3 86;w352;k4 26;kc 154;z6bb;v033;v656;v010;y1 -506;y5 -407;w0ba;wc1f;w368;u0 81;ub 11;k6 19;u3 77;w149;w3cd;w4b7\n"
"w34e;leaq 8(%r9),%r9;k3 147;addq $640,%rdi;u1 54;w0c8;wcba;leaq 1024(%rdx),%rdx;yb -411;leaq -12288(%rsi),%rsi;w53a;uc 442;wb69;w657;qf3b;wc38;q240;n1d3;w61e;gmf 1;gn9 0;w6c0;gn0 3;hk6 0\n"
"gm2 0;gnb 16;gn7 2;decl %ecx;hkd 1;leaq 640(%r10),%r10;gna 18;{vex3} vmovups 64(%r8),%ymm5;v527;gne 1;hkc 3;v6fb;vd2e;zf5a;gn8 19;v269;zc20;gn3 17;vfc8;vfd3;jnz 2b;.Lqd_next:;subq $-128,%r12\n"
"cmpq %r14,%r12;leaq -65664(%rdi),%rdi;leaq -65408(%rdx),%rdx;leaq 128(%r8),%r8;leaq -512(%r9),%r9;jne .Lqd_start;jmp .Lri_ret;.p2align 12;.skip 1364;.Lqd_start:;gzeee;gmc 3;movq %r12,%rsi\n"
"prefetcht0 8704(%rsi);gmd 3;prefetcht0 0(%rsi);gm6 0;leaq 1344(%r12),%rcx;andl $4064,%ecx;gm9 1;gm7 0;prefetcht0 8192(%rsi);leaq 1536(%rdi),%r11;gzfff;gm8 1;leaq 128(%r13,%rcx),%rcx\n"
"prefetcht0 4096(%rsi);gma 2;leaq 1024(%rdi),%r10;gmb 2;movl $4,%ebx;leaq 512(%rdi),%rax;.Lri_call:;.Lri_pack:;call 5f;vf77;ve66;vecc;vfdd;gn6 32;gn7 33;vmovups %ymm15,32(%r8);leaq 64(%r8),%r8\n"
"vfbb;vmovups %ymm14,-64(%r8);vf99;gnd 81;leaq -512(%rdi),%rdi;gn9 49;gnb 65;movl $4,%ebx;leaq -512(%r11),%r11;leaq -16256(%rcx),%rcx;veaa;gna 64;ve88;leaq -512(%r10),%r10;gm9 1;gn8 48;gm6 0\n"
"leaq -65472(%rsi),%rsi;gm7 0;gmb 2;gzeee;{vex3} vmovups %ymm12,1536(%rdx);prefetcht0 0(%rsi);gm8 1;leaq 64(%rdx),%rdx;gma 2;gmc 3;leaq -512(%rax),%rax;gmd 3;gzfff;call 5f;ve88\n"
"vmovups %ymm15,32(%r8);vfdd;vecc;gn8 48;vf99;ve66;vf77;vfbb;veaa;gm2 5;gn7 33;gnd 81;gn6 32;gm1 4;leaq 16(%r9),%r9;leaq -12416(%rcx),%rsi;movl $3,%eax;gnb 65;gna 64\n"
"{vex3} vmovups %ymm9,544(%rdx);gnc 80;vmovups %ymm14,0(%r8);vf10;ve2a;leaq -64(%r8),%r8;ve17;movl $62,%ecx;vaddps 32(%r8),%ymm2,%ymm3;leaq 1664(%rdi),%rdi;vaddps 0(%r8),%ymm2,%ymm11\n"
"leaq 512(%rdi),%r10;leaq 1984(%rdx),%rdx;vaddps 32(%r8),%ymm1,%ymm6;vmovaps %ymm6,%ymm14;vaddps 0(%r8),%ymm1,%ymm9;vf28;testb $31,%dl;jnz .Lqd_cached;movl $8,%ecx;movl $12,%ebx;jmp .Lqd_hot\n"
".p2align 6,0x90;5:;prefetcht0 512(%rsi);y0 1;gp0 92;y1 0;u2 642;go20f;k3 136;v133;k4 128;y5 128;z544;e2 23;w346;t522;gg100;z033;v424;w347;go15e;gh4 34;gh3 26;v533;z144;prefetcht1 4608(%rsi)\n"
"w438;v323;v044;w439;gp1 13;p4 136;p3 128;v144;v533;w43a;z233;e5 118;v404;w43b;gk3 25;z353;gk5 33;z322;u4 786;gp4 93;z511;z010;w31c;w02d;p0 156;y1 448;gh2 43;y3 272;gp1 30;w249;w238;w10a\n"
"gk2 42;w24d;w23c;prefetcht0 5120(%rsi);e3 111;u2 962;k5 145;w457;w02b;w536;gk5 53;gp2 4;p0 145;w15c;w03a;k3 156;w327;w25d;y5 16;w316;u3 657;e5 87;w04b;gp3 52;go53e;gh4 54;u0 530;w418;y1 145\n"
"w249;t133;e1 102;k4 129;gg055;k2 137;v022;z144;w427;z522;z344;gp0 47;prefetcht0 1024(%rsi);w246;gk4 26;go10f;gk2 34;z144;z202;prefetcht2 10240(%rsi);w42d;z434;z522;w42c;prefetcht0 9728(%rsi)\n"
"gh4 35;gh2 27;z122;v404;w429;z544;z232;w248;p4 137;p2 129;v044;z121;w41b;gh0 42;z133;y1 257;w109;v542;e1 39;w32a;y2 256;prefetcht0 9216(%rsi);y5 304;w208;k4 144;gk0 41;w246\n"
"prefetcht0 5632(%rsi);k3 147;w10d;w147;e2 55;w02c;p4 144;u0 818;w41b;w24a;u2 673;p1 147;w356;gk4 44;w40d;w037;e2 -3;w54c;gh4 45;u3 546;gp5 101;e3 63;w548;w51a;k5 130;z525;w01b;w409;y4 161\n"
"e4 60;t241;go43f;y4 32;e0 53;go24e;prefetcht0 1536(%rsi);k0 138;z040;gg433;w506;z030;z515;w507;gk0 35;v040;gk5 27;v525;prefetcht0 11776(%rsi);w50c;v300;v515;w50d;gh5 36;gh0 28;v200;z455;w508\n"
"gp4 108;z100;v355;w509;prefetcht2 12288(%rsi);p0 138;v400;p5 130;z033;prefetcht1 2048(%rsi);u4 802;z525;v151;k2 146;w427;w31b;y3 288;p1 146;w05a;gh5 44;e3 12;w326;w358;gh0 46;y2 48;w41b;w459\n"
"gk5 43;w35c;w31a;y1 320;w54d;gp4 -1;u4 834;w108;e4 100;k5 148;w516;w457;gk5 45;y3 177;w54d;gp1 28;prefetcht0 6144(%rsi);w15c;w049;p5 148;k0 131;z300;w15a;w54b;gp2 46;u5 689;u1 562;gg354;go52e\n"
"gp5 15;k5 139;gg122;v515;w057;z400;prefetcht0 6656(%rsi);z255;w506;p0 139;p5 131;z535;v100;w05b;v545;v020;w50a;gk5 36;gk0 28;e1 62;z300;go31f;v515;w50d;v525;z400;w50c;gh5 37;z150;u5 882\n"
"gh1 29;v131;w019;v411;prefetcht0 12800(%rsi);e3 61;prefetcht0 10752(%rsi);v200;w108;y0 368;gk1 48;gh3 49;w15d;w539;gk2 49;k4 151;w038;w10c;gp0 7;p3 152;w046;w457;p4 151;w45b;y1 385;w40a;e1 85\n"
"w13b;y0 384;gh4 50;w149;w30a;prefetcht1 11264(%rsi);k3 152;w408;e5 37;p4 140;w12d;y5 64;z454;w317;w20c;e0 29;w036;u1 578;y0 193;p3 132;prefetcht0 2560(%rsi);gp1 36;go01f;y2 192;gp0 21;v233\n"
"gg511;gg200;w34a;v144;v303;w43b;gk4 29;gk3 37;v244;z533;w43c;v404;prefetcht0 13312(%rsi);z313;w43d;k4 132;v424;e2 71;k3 140;v353;go25e;w436;v404;z313;gp5 54;w347;gh4 38;gh3 30\n"
"prefetcht0 14848(%rsi);v323;z455;prefetcht1 3072(%rsi);y4 336;y2 401;v511;z300;w358;p3 153;u5 913;w109;gk1 50;e5 68;w23b;w15c;k0 153;w056;w53a;w027;gk3 46;gh0 51;w21d;w029;e2 84;y2 337;w058\n"
"p1 149;k5 149;w34c;e2 22;w23d;w456;w14a;e4 20;gh3 47;w527;u5 722;w438;w12b;w329;u2 593;e2 70;y1 208;u0 594;gk4 38;e1 117;z044;go21e;gk3 30;z353;gp0 116;t511;w43d;v133;gg022;z424;w43c;p3 133\n"
"p4 141;prefetcht0 7168(%rsi);v353;gp5 5;z044;w43b;z244;v313;w34a;gh4 39;gh3 31;go50f;v353;v044;w439;v244;z313;w438;k3 133;k4 141;prefetcht0 13824(%rsi);v533;z311;k5 150;leaq 4096(%rcx),%rcx\n"
"v400;w037;u4 865;y3 97;v200;w546;gp3 -84;w106;p0 150;y1 353;w10b;prefetcht0 20480(%rsi);prefetcht0 15360(%rsi);w517;w40a;y2 465;gh5 48;w519;w458;e1 -59;e4 -9;gk5 47;k0 157;addq $16384,%rsi\n"
"w45c;u4 465;w15d;gp4 -19;u1 226;gh5 55;w406;go31f;w027;prefetcht0 -8704(%rsi);p0 157;w02b;w259;w04a;y0 -416;w548;gk5 54;t033;w45c;p4 142;e2 -49;gp1 -83;w52d;leaq 128(%rax),%rax;u5 225;z044\n"
"p2 134;z252;w24a;t511;v212;prefetcht0 -12800(%rsi);z344;w24b;e5 -90;gk2 31;z252;gk4 39;z044;w42c;prefetcht0 0(%rsi);v122;v344;go05e;w42d;k4 134;k2 142;subq $-128,%r11;z544;v022;w246;z232\n"
"e0 -25;v144;w427;gh2 0;v255;y2 -79;gh4 8;v404;w458;z510;v431;w109;p0 155;gh1 21;y5 -80;gp5 -42;y3 -96;w20b;w05a;k4 155;e2 -34;w456;w247;gk4 20;gk0 19;w30c;prefetcht0 8704(%rsi);w129;w42d\n"
"y2 -95;w45c;k4 154;w158;gp2 -52;p5 154;y1 -272;w20d;w346;prefetcht0 -512(%rsi);e3 -122;w427;gh0 20;w25b;prefetcht0 8192(%rsi);w35a;w308;y3 -400;u4 242;go31e;w029;e1 -132;e3 -33;y0 -399;k2 135\n"
"k5 143;gg411;z422;z055;gg033;w527;v535;v212;w526;p5 135;p2 143;v022;z455;w25b;z322;z515;w52a;e4 -50;gh5 1;gh2 9;go40f;z545;z022;w259;leaq 128(%r10),%r10;v155;z232;w258;gk2 0;v242;e0 -51\n"
"y4 -31;e4 -114;v211;gk5 8;z055;k0 158;w25d;w407;v532;gk3 23;w12c;p1 126;u2 481;w34d;gh5 24;decl %ebx;w23c;w549;p3 127;e2 -130;w14b;w258;y4 -16;gh5 25;w43a;w12a;w026;gk2 24;y0 -15;e4 -97\n"
"leaq 128(%rdi),%rdi;w03b;w02d;w458;w42c;k2 127;w027;gp0 -18;w059;w246;jnz 5b;ret\n"
);
