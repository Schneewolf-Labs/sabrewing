/* moe_matmul.h — shared f32 GEMV/GEMM for the MoE engines.
 * Phase 1 of the MoE-runtime refactor (docs/moe-runtime-plan.md).
 *
 * y[S,O] = x[S,I] @ W[O,I]^T  (W row-major [out,in], HF Linear convention).
 * Batched over S rows — the general/prefill-friendly form (inkling was already
 * batched; laguna called the S=1 special case). One canonical implementation:
 * AVX-512 FMA (f32 accumulate) for speed, with an `exact` double-accumulate
 * fallback used by the token-exact oracle. For S=1 this is bit-identical to
 * laguna's previous single-row matmul (same per-output reduction order); the
 * batched path reduces each (o,s) independently, so S>1 is just the same dot
 * repeated — no cross-row reduction that could perturb numerics.
 *
 * This is the ONLY oracle-covered kernel (the tiny oracle runs bits=0 = f32).
 * The bf16/int8/int4 kernels have real per-engine contract differences (laguna
 * keeps activations f32; inkling rounds them to bf16) and are NOT unified here —
 * they need a dedicated kernel test harness first. */
#ifndef MOE_MATMUL_H
#define MOE_MATMUL_H
#include <stdint.h>
#include <stdlib.h>
#include "moe_math.h"          /* bf16_f32 */
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#define MOE_HAS_TILED 1
#endif
#if defined(__AVX512F__) && !defined(MOE_FORCE_AVX2)
#define MOE_USE_AVX512 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define MOE_NOINLINE __attribute__((noinline))
#if defined(MOE_USE_AVX512)
#define MOE_PIN_VEC(v) __asm__("" : "+v"(v))
#elif defined(__AVX2__)
#define MOE_PIN_VEC(v) __asm__("" : "+x"(v))
#else
#define MOE_PIN_VEC(v) ((void)(v))
#endif
#else
#define MOE_NOINLINE
#define MOE_PIN_VEC(v) ((void)(v))
#endif

/* ---------- register-blocked batched core (S > 1) ----------
 *
 * The batched kernels used to reduce every (o,s) output with ONE dependent FMA
 * chain, so a prefill chunk or a decode batch ran at FMA *latency*, not throughput:
 * ~45-80 GFLOP/s on a 4-core AVX-512 box where the units sustain several times
 * that. This core computes a 4-output x up-to-4-row tile at once — 16 independent
 * accumulators, each weight chunk loaded once for 4 rows and each activation chunk
 * once for 4 outputs.
 *
 * Numerics are untouched: every output still owns exactly one accumulator that
 * sees the same 16-wide FMAs in the same ascending order, then the same
 * _mm512_reduce_add_ps, then the same scalar tail, then the same scale multiply.
 * Tiling only interleaves independent reductions, so S>1 stays BIT-IDENTICAL to
 * the S=1 kernels (tools/kernel_check.c asserts it for every format).
 *
 * Weights reach the core as f32 rows: f32 weights directly, the quantized formats
 * via a per-thread dequant of the tile's 4 rows (amortized over up to MOE_SCHUNK
 * activation rows). Activations are walked in MOE_SCHUNK-row chunks so a long
 * prefill's x stays cache-resident across all output tiles. */
#if defined(MOE_USE_AVX512)
#define MOE_TO     4     /* output rows per tile */
#define MOE_TS     4     /* activation rows per tile */
#define MOE_SCHUNK 64    /* activation rows per cache chunk (64 x 2304 f32 = 576 KB, fits in L2) */

/* finish one output: the S=1 epilogue, verbatim */
static inline float moe_tile_fin(__m512 acc, const float *x, const float *w, int i, int I, float sc) {
    float sm = _mm512_reduce_add_ps(acc);
    for (; i < I; i++) sm = fmaf(x[i], w[i], sm);
    return sm * sc;
}

/* MOE_TO outputs x ns rows; ns is a compile-time constant after inlining.
 * MOE_PIN_VEC prevents GCC (-mtune=znver4) from folding memory loads into FMAs
 * (which would turn 4 reused loads into 16 redundant 64B L1D loads per K-step). */
static inline __attribute__((always_inline))
void moe_tile_4xn(float *y, int64_t ldy, const float *x, int64_t ldx, int I,
                  const float *w, int64_t ldw, const float *sc, const int ns) {
    __m512 acc[MOE_TO][MOE_TS];
    for (int a = 0; a < MOE_TO; a++) for (int b = 0; b < ns; b++) acc[a][b] = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= I; i += 16) {
        __m512 wv[MOE_TO];
        for (int a = 0; a < MOE_TO; a++) { wv[a] = _mm512_loadu_ps(w + a * ldw + i); MOE_PIN_VEC(wv[a]); }
        for (int b = 0; b < ns; b++) {
            __m512 xv = _mm512_loadu_ps(x + b * ldx + i);
            MOE_PIN_VEC(xv);
            for (int a = 0; a < MOE_TO; a++) acc[a][b] = _mm512_fmadd_ps(xv, wv[a], acc[a][b]);
        }
    }
    for (int b = 0; b < ns; b++)
        for (int a = 0; a < MOE_TO; a++)
            y[b * ldy + a] = moe_tile_fin(acc[a][b], x + b * ldx, w + a * ldw, i, I, sc ? sc[a] : 1.f);
}

/* Isolated noinline 4x4 hot loop with explicit scalar vector accumulators so GCC never
 * spills acc[][] to the stack inside the K-loop (21 live ZMMs out of 32). */
static MOE_NOINLINE
void moe_tile_4x4_loop(float *y, int64_t ldy, const float *x, int64_t ldx, int S, int I,
                       const float *w, int64_t ldw, const float *sc) {
    const float *w0 = w, *w1 = w + ldw, *w2 = w + 2 * ldw, *w3 = w + 3 * ldw;
    const float s0 = sc ? sc[0] : 1.f, s1 = sc ? sc[1] : 1.f, s2 = sc ? sc[2] : 1.f, s3 = sc ? sc[3] : 1.f;
    for (int s = 0; s + 4 <= S; s += 4) {
        const float *x0 = x + (int64_t)s * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
        __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
        __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
        __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
        __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= I; i += 16) {
            __m512 v0 = _mm512_loadu_ps(w0 + i); MOE_PIN_VEC(v0);
            __m512 v1 = _mm512_loadu_ps(w1 + i); MOE_PIN_VEC(v1);
            __m512 v2 = _mm512_loadu_ps(w2 + i); MOE_PIN_VEC(v2);
            __m512 v3 = _mm512_loadu_ps(w3 + i); MOE_PIN_VEC(v3);
            __m512 xv;
            xv = _mm512_loadu_ps(x0 + i); MOE_PIN_VEC(xv);
            c00 = _mm512_fmadd_ps(xv, v0, c00); c10 = _mm512_fmadd_ps(xv, v1, c10);
            c20 = _mm512_fmadd_ps(xv, v2, c20); c30 = _mm512_fmadd_ps(xv, v3, c30);
            xv = _mm512_loadu_ps(x1 + i); MOE_PIN_VEC(xv);
            c01 = _mm512_fmadd_ps(xv, v0, c01); c11 = _mm512_fmadd_ps(xv, v1, c11);
            c21 = _mm512_fmadd_ps(xv, v2, c21); c31 = _mm512_fmadd_ps(xv, v3, c31);
            xv = _mm512_loadu_ps(x2 + i); MOE_PIN_VEC(xv);
            c02 = _mm512_fmadd_ps(xv, v0, c02); c12 = _mm512_fmadd_ps(xv, v1, c12);
            c22 = _mm512_fmadd_ps(xv, v2, c22); c32 = _mm512_fmadd_ps(xv, v3, c32);
            xv = _mm512_loadu_ps(x3 + i); MOE_PIN_VEC(xv);
            c03 = _mm512_fmadd_ps(xv, v0, c03); c13 = _mm512_fmadd_ps(xv, v1, c13);
            c23 = _mm512_fmadd_ps(xv, v2, c23); c33 = _mm512_fmadd_ps(xv, v3, c33);
        }
        float *y0 = y + (int64_t)s * ldy, *y1 = y0 + ldy, *y2 = y1 + ldy, *y3 = y2 + ldy;
        y0[0] = moe_tile_fin(c00, x0, w0, i, I, s0); y0[1] = moe_tile_fin(c10, x0, w1, i, I, s1);
        y0[2] = moe_tile_fin(c20, x0, w2, i, I, s2); y0[3] = moe_tile_fin(c30, x0, w3, i, I, s3);
        y1[0] = moe_tile_fin(c01, x1, w0, i, I, s0); y1[1] = moe_tile_fin(c11, x1, w1, i, I, s1);
        y1[2] = moe_tile_fin(c21, x1, w2, i, I, s2); y1[3] = moe_tile_fin(c31, x1, w3, i, I, s3);
        y2[0] = moe_tile_fin(c02, x2, w0, i, I, s0); y2[1] = moe_tile_fin(c12, x2, w1, i, I, s1);
        y2[2] = moe_tile_fin(c22, x2, w2, i, I, s2); y2[3] = moe_tile_fin(c32, x2, w3, i, I, s3);
        y3[0] = moe_tile_fin(c03, x3, w0, i, I, s0); y3[1] = moe_tile_fin(c13, x3, w1, i, I, s1);
        y3[2] = moe_tile_fin(c23, x3, w2, i, I, s2); y3[3] = moe_tile_fin(c33, x3, w3, i, I, s3);
    }
}

/* mo (<= MOE_TO) outputs x S rows. y/x/w/sc are already offset to the tile. */
static void moe_tile(float *y, int64_t ldy, const float *x, int64_t ldx, int S, int I,
                     const float *w, int64_t ldw, int mo, const float *sc) {
    if (mo == MOE_TO) {
        int s4 = S & ~3;
        if (s4) moe_tile_4x4_loop(y, ldy, x, ldx, s4, I, w, ldw, sc);
        switch (S - s4) {
        case 3: moe_tile_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, I, w, ldw, sc, 3); break;
        case 2: moe_tile_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, I, w, ldw, sc, 2); break;
        case 1: moe_tile_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, I, w, ldw, sc, 1); break;
        }
        return;
    }
    for (int s = 0; s < S; s++)                         /* ragged last tile: one chain each */
        for (int a = 0; a < mo; a++) {
            const float *xs = x + (int64_t)s * ldx, *wa = w + (int64_t)a * ldw;
            __m512 acc = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= I; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(xs + i), _mm512_loadu_ps(wa + i), acc);
            y[(int64_t)s * ldy + a] = moe_tile_fin(acc, xs, wa, i, I, sc ? sc[a] : 1.f);
        }
}

/* Expand weight rows [o, o+n) to f32 into dst[n][I]. NULL = rows are already f32. */
typedef void (*moe_deq_fn)(float *dst, const void *W, const void *aux, int64_t o, int n, int I);

/* Single-threaded tiled GEMM (for callers already inside an OpenMP parallel region).
 * wf must hold at least MOE_TO * I floats when deq != NULL. */
static void moe_gemm_tiled_st(float *y, const float *x, int S, int I, int O,
                              const void *W, moe_deq_fn deq, const void *aux, const float *scale,
                              float *wf) {
    int nt = (O + MOE_TO - 1) / MOE_TO;
    int ch = deq ? (S <= 96 ? S : MOE_SCHUNK) : MOE_SCHUNK;
    for (int s0 = 0; s0 < S; s0 += ch) {
        int sn = S - s0 < ch ? S - s0 : ch;
        for (int t = 0; t < nt; t++) {
            int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
            const float *w = (const float*)W + (int64_t)o * I;
            if (deq) { deq(wf, W, aux, o, mo, I); w = wf; }
            moe_tile(y + (int64_t)s0 * O + o, O, x + (int64_t)s0 * I, I, sn, I,
                     w, I, mo, scale ? scale + o : NULL);
        }
    }
}

/* y[S,O] = x[S,I] @ W^T (* scale[o] if scale), any weight format via deq. */
static void moe_gemm_tiled(float *y, const float *x, int S, int I, int O,
                           const void *W, moe_deq_fn deq, const void *aux, const float *scale) {
    int nt = (O + MOE_TO - 1) / MOE_TO;
    #pragma omp parallel if(MOE_MM_PAR(S, O))
    {
        float wf_stk[MOE_TO * 4096];
        float *wf = NULL;
        if (deq) wf = I <= 4096 ? wf_stk : (float*)malloc((size_t)MOE_TO * I * sizeof(float));
        for (int s0 = 0; s0 < S; s0 += MOE_SCHUNK) {
            int sn = S - s0 < MOE_SCHUNK ? S - s0 : MOE_SCHUNK;
            #pragma omp for schedule(static) nowait
            for (int t = 0; t < nt; t++) {
                int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
                const float *w = (const float*)W + (int64_t)o * I;
                if (deq) { deq(wf, W, aux, o, mo, I); w = wf; }
                moe_tile(y + (int64_t)s0 * O + o, O, x + (int64_t)s0 * I, I, sn, I,
                         w, I, mo, scale ? scale + o : NULL);
            }
        }
        if (deq && I > 4096) free(wf);
    }
}

/* bf16 -> f32 is exact (top 16 bits), so the tiled path matches the in-loop convert */
static void moe_deq_bf16(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    (void)aux;
    if (n <= 0 || I <= 0) return;
    const uint16_t *w = (const uint16_t*)W + o * I;
    int64_t total = (int64_t)n * I, i = 0;
    for (; i + 16 <= total; i += 16) {
        __m512i we = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w + i))), 16);
        _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(we));
    }
    for (; i < total; i++) dst[i] = bf16_f32(w[i]);
}

/* S=1 f32 GEMV over output rows [o0, o1): single prefetch stream per core, bit-identical to tiled. */
static void moe_f32_gemv_range(float *y, const float *x, const float *W, int I, int o0, int o1) {
    for (int o = o0; o < o1; o++) {
        const float *w = W + (int64_t)o * I;
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= I; i += 16)
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(w + i), acc);
        y[o] = moe_tile_fin(acc, x, w, i, I, 1.f);
    }
}

/* S=1 bf16 (round_x=0) GEMV over output rows [o0, o1): single prefetch stream, bit-identical to tiled. */
static void moe_bf16_gemv_range(float *y, const float *x, const uint16_t *W, int I, int o0, int o1) {
    for (int o = o0; o < o1; o++) {
        const uint16_t *w = W + (int64_t)o * I;
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= I; i += 16) {
            __m512i we = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w + i))), 16);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_castsi512_ps(we), acc);
        }
        float sm = _mm512_reduce_add_ps(acc);
        for (; i < I; i++) sm = fmaf(x[i], bf16_f32(w[i]), sm);
        y[o] = sm;
    }
}

#if defined(__AVX512BF16__)
#define MOE_HAS_BF16 1
/* Convert S rows of I f32 values to bf16 (I % 32 == 0). */
static inline void moe_f32_to_bf16_rows(uint16_t *dst, const float *src, int S, int I) {
    for (int s = 0; s < S; s++) {
        const float *xs = src + (int64_t)s * I;
        uint16_t *xd = dst + (int64_t)s * I;
        for (int i = 0; i < I; i += 32) {
            __m512 a = _mm512_loadu_ps(xs + i), b = _mm512_loadu_ps(xs + i + 16);
            _mm512_storeu_si512(xd + i, (__m512i)_mm512_cvtne2ps_pbh(b, a));
        }
    }
}

/* Register-blocked 4x{1..4} vdpbf16ps tile (I % 32 == 0). Bit-identical to 1x1 vdpbf16ps. */
static inline __attribute__((always_inline))
void moe_tile_bf16_4xn(float *y, int64_t ldy, const uint16_t *x, int64_t ldx, int I,
                       const uint16_t *w, int64_t ldw, const float *sc, const int ns) {
    __m512 acc[MOE_TO][MOE_TS];
    for (int a = 0; a < MOE_TO; a++) for (int b = 0; b < ns; b++) acc[a][b] = _mm512_setzero_ps();
    for (int i = 0; i < I; i += 32) {
        __m512bh wv[MOE_TO];
        for (int a = 0; a < MOE_TO; a++) { wv[a] = (__m512bh)_mm512_loadu_si512(w + a * ldw + i); MOE_PIN_VEC(wv[a]); }
        for (int b = 0; b < ns; b++) {
            __m512bh xv = (__m512bh)_mm512_loadu_si512(x + b * ldx + i);
            MOE_PIN_VEC(xv);
            for (int a = 0; a < MOE_TO; a++) acc[a][b] = _mm512_dpbf16_ps(acc[a][b], xv, wv[a]);
        }
    }
    for (int b = 0; b < ns; b++)
        for (int a = 0; a < MOE_TO; a++) {
            float sm = _mm512_reduce_add_ps(acc[a][b]);
            y[b * ldy + a] = sc ? sm * sc[a] : sm;
        }
}

static MOE_NOINLINE
void moe_tile_bf16_4x4_loop(float *y, int64_t ldy, const uint16_t *x, int64_t ldx, int S, int I,
                            const uint16_t *w, int64_t ldw, const float *sc) {
    const uint16_t *w0 = w, *w1 = w + ldw, *w2 = w + 2 * ldw, *w3 = w + 3 * ldw;
    const float s0 = sc ? sc[0] : 1.f, s1 = sc ? sc[1] : 1.f, s2 = sc ? sc[2] : 1.f, s3 = sc ? sc[3] : 1.f;
    for (int s = 0; s + 4 <= S; s += 4) {
        const uint16_t *x0 = x + (int64_t)s * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
        __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
        __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
        __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
        __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
        for (int i = 0; i < I; i += 32) {
            __m512bh v0 = (__m512bh)_mm512_loadu_si512(w0 + i); MOE_PIN_VEC(v0);
            __m512bh v1 = (__m512bh)_mm512_loadu_si512(w1 + i); MOE_PIN_VEC(v1);
            __m512bh v2 = (__m512bh)_mm512_loadu_si512(w2 + i); MOE_PIN_VEC(v2);
            __m512bh v3 = (__m512bh)_mm512_loadu_si512(w3 + i); MOE_PIN_VEC(v3);
            __m512bh xv;
            xv = (__m512bh)_mm512_loadu_si512(x0 + i); MOE_PIN_VEC(xv);
            c00 = _mm512_dpbf16_ps(c00, xv, v0); c10 = _mm512_dpbf16_ps(c10, xv, v1);
            c20 = _mm512_dpbf16_ps(c20, xv, v2); c30 = _mm512_dpbf16_ps(c30, xv, v3);
            xv = (__m512bh)_mm512_loadu_si512(x1 + i); MOE_PIN_VEC(xv);
            c01 = _mm512_dpbf16_ps(c01, xv, v0); c11 = _mm512_dpbf16_ps(c11, xv, v1);
            c21 = _mm512_dpbf16_ps(c21, xv, v2); c31 = _mm512_dpbf16_ps(c31, xv, v3);
            xv = (__m512bh)_mm512_loadu_si512(x2 + i); MOE_PIN_VEC(xv);
            c02 = _mm512_dpbf16_ps(c02, xv, v0); c12 = _mm512_dpbf16_ps(c12, xv, v1);
            c22 = _mm512_dpbf16_ps(c22, xv, v2); c32 = _mm512_dpbf16_ps(c32, xv, v3);
            xv = (__m512bh)_mm512_loadu_si512(x3 + i); MOE_PIN_VEC(xv);
            c03 = _mm512_dpbf16_ps(c03, xv, v0); c13 = _mm512_dpbf16_ps(c13, xv, v1);
            c23 = _mm512_dpbf16_ps(c23, xv, v2); c33 = _mm512_dpbf16_ps(c33, xv, v3);
        }
        float *y0 = y + (int64_t)s * ldy, *y1 = y0 + ldy, *y2 = y1 + ldy, *y3 = y2 + ldy;
        y0[0] = _mm512_reduce_add_ps(c00) * s0; y0[1] = _mm512_reduce_add_ps(c10) * s1;
        y0[2] = _mm512_reduce_add_ps(c20) * s2; y0[3] = _mm512_reduce_add_ps(c30) * s3;
        y1[0] = _mm512_reduce_add_ps(c01) * s0; y1[1] = _mm512_reduce_add_ps(c11) * s1;
        y1[2] = _mm512_reduce_add_ps(c21) * s2; y1[3] = _mm512_reduce_add_ps(c31) * s3;
        y2[0] = _mm512_reduce_add_ps(c02) * s0; y2[1] = _mm512_reduce_add_ps(c12) * s1;
        y2[2] = _mm512_reduce_add_ps(c22) * s2; y2[3] = _mm512_reduce_add_ps(c32) * s3;
        y3[0] = _mm512_reduce_add_ps(c03) * s0; y3[1] = _mm512_reduce_add_ps(c13) * s1;
        y3[2] = _mm512_reduce_add_ps(c23) * s2; y3[3] = _mm512_reduce_add_ps(c33) * s3;
    }
}

static void moe_tile_bf16(float *y, int64_t ldy, const uint16_t *x, int64_t ldx, int S, int I,
                          const uint16_t *w, int64_t ldw, int mo, const float *sc) {
    if (mo == MOE_TO) {
        int s4 = S & ~3;
        if (s4) moe_tile_bf16_4x4_loop(y, ldy, x, ldx, s4, I, w, ldw, sc);
        switch (S - s4) {
        case 3: moe_tile_bf16_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, I, w, ldw, sc, 3); break;
        case 2: moe_tile_bf16_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, I, w, ldw, sc, 2); break;
        case 1: moe_tile_bf16_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, I, w, ldw, sc, 1); break;
        }
        return;
    }
    for (int s = 0; s < S; s++)
        for (int a = 0; a < mo; a++) {
            const uint16_t *xs = x + (int64_t)s * ldx, *wa = w + (int64_t)a * ldw;
            __m512 acc = _mm512_setzero_ps();
            for (int i = 0; i < I; i += 32)
                acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(xs + i), (__m512bh)_mm512_loadu_si512(wa + i));
            float sm = _mm512_reduce_add_ps(acc);
            y[(int64_t)s * ldy + a] = sc ? sm * sc[a] : sm;
        }
}

/* Expand weight rows [o, o+n) directly to bf16 into dst[n][I] (I % 32 == 0). */
typedef void (*moe_deq_bf16_fn)(uint16_t *dst, const void *W, const void *aux, int64_t o, int n, int I);

/* Single-threaded vdpbf16ps GEMM for callers inside an OpenMP parallel region (I % 32 == 0).
 * xh is pre-converted bf16 [S, I]. If deq_b != NULL, expands each 4-row tile directly to bf16 in wb. */
static void moe_gemm_bf16_tiled_st(float *y, const uint16_t *xh, int S, int I, int O,
                                   const void *W, moe_deq_bf16_fn deq_b, const void *aux, const float *scale,
                                   uint16_t *wb) {
    int nt = (O + MOE_TO - 1) / MOE_TO;
    if (deq_b) {
        int ch = S <= 256 ? S : 128;
        for (int s0 = 0; s0 < S; s0 += ch) {
            int sn = S - s0 < ch ? S - s0 : ch;
            for (int t = 0; t < nt; t++) {
                int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
                deq_b(wb, W, aux, o, mo, I);
                moe_tile_bf16(y + (int64_t)s0 * O + o, O, xh + (int64_t)s0 * I, I, sn, I,
                              wb, I, mo, scale ? scale + o : NULL);
            }
        }
    } else {
        int ch = S <= 128 ? S : 128;
        for (int s0 = 0; s0 < S; s0 += ch) {
            int sn = S - s0 < ch ? S - s0 : ch;
            for (int t = 0; t < nt; t++) {
                int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
                moe_tile_bf16(y + (int64_t)s0 * O + o, O, xh + (int64_t)s0 * I, I, sn, I,
                              (const uint16_t*)W + (int64_t)o * I, I, mo, scale ? scale + o : NULL);
            }
        }
    }
}
#endif

#if defined(__AVX512VNNI__)
#define MOE_HAS_VNNI 1
#define MOE_VNNI_KALIGN 64
/* Per-row dynamic symmetric int8 activation quantization for u8*s8 vpdpbusd GEMM (I % 16 == 0).
 * Stores signed int8 activations in xi[S, I], per-row scale in xsc[S], and row sum in xsum[S]
 * so the (nibble - 8) zero-point bias is subtracted once at the tile epilogue (-8 * xsum[s]). */
static inline void moe_quant_x_i8_rows(int8_t *xi, float *xsc, int32_t *xsum, const float *x, int S, int I) {
    const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i vlo = _mm512_set1_epi32(-127), vhi = _mm512_set1_epi32(127);
    for (int s = 0; s < S; s++) {
        const float *xs = x + (int64_t)s * I;
        int8_t *xd = xi + (int64_t)s * I;
        __m512 vmax = _mm512_setzero_ps();
        for (int i = 0; i < I; i += 16)
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(xs + i), vabs));
        float amax = _mm512_reduce_max_ps(vmax);
        float sc = amax / 127.f;
        if (sc < 1e-12f) sc = 1e-12f;
        xsc[s] = sc;
        __m512 vinv = _mm512_set1_ps(1.f / sc);
        __m512i vsum = _mm512_setzero_si512();
        for (int i = 0; i < I; i += 16) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xs + i), vinv));
            q = _mm512_min_epi32(_mm512_max_epi32(q, vlo), vhi);
            vsum = _mm512_add_epi32(vsum, q);
            _mm_storeu_si128((__m128i*)(xd + i), _mm512_cvtsepi32_epi8(q));
        }
        xsum[s] = _mm512_reduce_add_epi32(vsum);
    }
}

/* Register-blocked 4x{1..4} vpdpbusd tile: wu is unsigned nibbles [0..15], xi is signed int8 [-127..127] (I % 64 == 0). */
static inline __attribute__((always_inline))
void moe_tile_vnni_u8s8_4xn(float *y, int64_t ldy, const int8_t *x, int64_t ldx,
                            const float *xsc, const int32_t *xsum, int I,
                            const uint8_t *w, int64_t ldw, const float *sc, const int ns) {
    __m512i acc[MOE_TO][MOE_TS];
    for (int a = 0; a < MOE_TO; a++) for (int b = 0; b < ns; b++) acc[a][b] = _mm512_setzero_si512();
    for (int i = 0; i < I; i += 64) {
        __m512i wv[MOE_TO];
        for (int a = 0; a < MOE_TO; a++) { wv[a] = _mm512_loadu_si512(w + a * ldw + i); MOE_PIN_VEC(wv[a]); }
        for (int b = 0; b < ns; b++) {
            __m512i xv = _mm512_loadu_si512(x + b * ldx + i);
            MOE_PIN_VEC(xv);
            for (int a = 0; a < MOE_TO; a++) acc[a][b] = _mm512_dpbusd_epi32(acc[a][b], wv[a], xv);
        }
    }
    for (int b = 0; b < ns; b++) {
        const float xb_sc = xsc[b];
        const int32_t bias = 8 * xsum[b];
        for (int a = 0; a < MOE_TO; a++) {
            int32_t dot = _mm512_reduce_add_epi32(acc[a][b]) - bias;
            y[b * ldy + a] = (float)dot * xb_sc * (sc ? sc[a] : 1.f);
        }
    }
}

static MOE_NOINLINE
void moe_tile_vnni_u8s8_4x4_loop(float *y, int64_t ldy, const int8_t *x, int64_t ldx,
                                 const float *xsc, const int32_t *xsum, int S, int I,
                                 const uint8_t *w, int64_t ldw, const float *sc) {
    const uint8_t *w0 = w, *w1 = w + ldw, *w2 = w + 2 * ldw, *w3 = w + 3 * ldw;
    const float s0 = sc ? sc[0] : 1.f, s1 = sc ? sc[1] : 1.f, s2 = sc ? sc[2] : 1.f, s3 = sc ? sc[3] : 1.f;
    for (int s = 0; s + 4 <= S; s += 4) {
        const int8_t *x0 = x + (int64_t)s * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx, *x3 = x2 + ldx;
        __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512(), c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
        __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512(), c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
        __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512(), c22 = _mm512_setzero_si512(), c23 = _mm512_setzero_si512();
        __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512(), c32 = _mm512_setzero_si512(), c33 = _mm512_setzero_si512();
        for (int i = 0; i < I; i += 64) {
            __m512i v0 = _mm512_loadu_si512(w0 + i); MOE_PIN_VEC(v0);
            __m512i v1 = _mm512_loadu_si512(w1 + i); MOE_PIN_VEC(v1);
            __m512i v2 = _mm512_loadu_si512(w2 + i); MOE_PIN_VEC(v2);
            __m512i v3 = _mm512_loadu_si512(w3 + i); MOE_PIN_VEC(v3);
            __m512i xv;
            xv = _mm512_loadu_si512(x0 + i); MOE_PIN_VEC(xv);
            c00 = _mm512_dpbusd_epi32(c00, v0, xv); c10 = _mm512_dpbusd_epi32(c10, v1, xv);
            c20 = _mm512_dpbusd_epi32(c20, v2, xv); c30 = _mm512_dpbusd_epi32(c30, v3, xv);
            xv = _mm512_loadu_si512(x1 + i); MOE_PIN_VEC(xv);
            c01 = _mm512_dpbusd_epi32(c01, v0, xv); c11 = _mm512_dpbusd_epi32(c11, v1, xv);
            c21 = _mm512_dpbusd_epi32(c21, v2, xv); c31 = _mm512_dpbusd_epi32(c31, v3, xv);
            xv = _mm512_loadu_si512(x2 + i); MOE_PIN_VEC(xv);
            c02 = _mm512_dpbusd_epi32(c02, v0, xv); c12 = _mm512_dpbusd_epi32(c12, v1, xv);
            c22 = _mm512_dpbusd_epi32(c22, v2, xv); c32 = _mm512_dpbusd_epi32(c32, v3, xv);
            xv = _mm512_loadu_si512(x3 + i); MOE_PIN_VEC(xv);
            c03 = _mm512_dpbusd_epi32(c03, v0, xv); c13 = _mm512_dpbusd_epi32(c13, v1, xv);
            c23 = _mm512_dpbusd_epi32(c23, v2, xv); c33 = _mm512_dpbusd_epi32(c33, v3, xv);
        }
        float *y0 = y + (int64_t)s * ldy, *y1 = y0 + ldy, *y2 = y1 + ldy, *y3 = y2 + ldy;
        const float xs0 = xsc[s], xs1 = xsc[s + 1], xs2 = xsc[s + 2], xs3 = xsc[s + 3];
        const int32_t b0 = 8 * xsum[s], b1 = 8 * xsum[s + 1], b2 = 8 * xsum[s + 2], b3 = 8 * xsum[s + 3];
        y0[0] = (float)(_mm512_reduce_add_epi32(c00) - b0) * xs0 * s0;
        y0[1] = (float)(_mm512_reduce_add_epi32(c10) - b0) * xs0 * s1;
        y0[2] = (float)(_mm512_reduce_add_epi32(c20) - b0) * xs0 * s2;
        y0[3] = (float)(_mm512_reduce_add_epi32(c30) - b0) * xs0 * s3;
        y1[0] = (float)(_mm512_reduce_add_epi32(c01) - b1) * xs1 * s0;
        y1[1] = (float)(_mm512_reduce_add_epi32(c11) - b1) * xs1 * s1;
        y1[2] = (float)(_mm512_reduce_add_epi32(c21) - b1) * xs1 * s2;
        y1[3] = (float)(_mm512_reduce_add_epi32(c31) - b1) * xs1 * s3;
        y2[0] = (float)(_mm512_reduce_add_epi32(c02) - b2) * xs2 * s0;
        y2[1] = (float)(_mm512_reduce_add_epi32(c12) - b2) * xs2 * s1;
        y2[2] = (float)(_mm512_reduce_add_epi32(c22) - b2) * xs2 * s2;
        y2[3] = (float)(_mm512_reduce_add_epi32(c32) - b2) * xs2 * s3;
        y3[0] = (float)(_mm512_reduce_add_epi32(c03) - b3) * xs3 * s0;
        y3[1] = (float)(_mm512_reduce_add_epi32(c13) - b3) * xs3 * s1;
        y3[2] = (float)(_mm512_reduce_add_epi32(c23) - b3) * xs3 * s2;
        y3[3] = (float)(_mm512_reduce_add_epi32(c33) - b3) * xs3 * s3;
    }
}

static void moe_tile_vnni_u8s8(float *y, int64_t ldy, const int8_t *x, int64_t ldx,
                               const float *xsc, const int32_t *xsum, int S, int I,
                               const uint8_t *w, int64_t ldw, int mo, const float *sc) {
    if (mo == MOE_TO) {
        int s4 = S & ~3;
        if (s4) moe_tile_vnni_u8s8_4x4_loop(y, ldy, x, ldx, xsc, xsum, s4, I, w, ldw, sc);
        switch (S - s4) {
        case 3: moe_tile_vnni_u8s8_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, xsc + s4, xsum + s4, I, w, ldw, sc, 3); break;
        case 2: moe_tile_vnni_u8s8_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, xsc + s4, xsum + s4, I, w, ldw, sc, 2); break;
        case 1: moe_tile_vnni_u8s8_4xn(y + (int64_t)s4 * ldy, ldy, x + (int64_t)s4 * ldx, ldx, xsc + s4, xsum + s4, I, w, ldw, sc, 1); break;
        }
        return;
    }
    for (int s = 0; s < S; s++) {
        const float xb_sc = xsc[s];
        const int32_t bias = 8 * xsum[s];
        const int8_t *xs = x + (int64_t)s * ldx;
        for (int a = 0; a < mo; a++) {
            const uint8_t *wa = w + (int64_t)a * ldw;
            __m512i acc = _mm512_setzero_si512();
            for (int i = 0; i < I; i += 64)
                acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(wa + i), _mm512_loadu_si512(xs + i));
            int32_t dot = _mm512_reduce_add_epi32(acc) - bias;
            y[(int64_t)s * ldy + a] = (float)dot * xb_sc * (sc ? sc[a] : 1.f);
        }
    }
}
#endif
#elif defined(__AVX2__) && defined(__FMA__)
/* ---------- AVX2 + FMA register-blocked core (x86-64-v3) ----------
 * 4 outputs x 3 activation rows = 12 YMM accumulators + 3 pinned xv + 1 streaming wv = 16 YMMs
 * (exact fit in AVX2's 16 registers, zero spills). Every output owns one 8-wide accumulator
 * reduced by moe_hsum256, identical to the S=1 GEMV kernels so S>1 stays bit-identical to S=1. */
#define MOE_TO     4
#define MOE_TS     3
#define MOE_SCHUNK 64

static inline float moe_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, sh);
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

static inline float moe_tile_fin(__m256 acc, const float *x, const float *w, int i, int I, float sc) {
    float sm = moe_hsum256(acc);
    for (; i < I; i++) sm = fmaf(x[i], w[i], sm);
    return sm * sc;
}

static inline __attribute__((always_inline))
void moe_tile_4xn(float *y, int64_t ldy, const float *x, int64_t ldx, int I,
                  const float *w, int64_t ldw, const float *sc, const int ns) {
    __m256 acc[MOE_TO][MOE_TS];
    for (int a = 0; a < MOE_TO; a++) for (int b = 0; b < ns; b++) acc[a][b] = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= I; i += 8) {
        __m256 xv[MOE_TS];
        for (int b = 0; b < ns; b++) { xv[b] = _mm256_loadu_ps(x + b * ldx + i); MOE_PIN_VEC(xv[b]); }
        for (int a = 0; a < MOE_TO; a++) {
            __m256 wv = _mm256_loadu_ps(w + a * ldw + i);
            MOE_PIN_VEC(wv);
            for (int b = 0; b < ns; b++) acc[a][b] = _mm256_fmadd_ps(xv[b], wv, acc[a][b]);
        }
    }
    for (int b = 0; b < ns; b++)
        for (int a = 0; a < MOE_TO; a++)
            y[b * ldy + a] = moe_tile_fin(acc[a][b], x + b * ldx, w + a * ldw, i, I, sc ? sc[a] : 1.f);
}

static MOE_NOINLINE
void moe_tile_4x3_loop(float *y, int64_t ldy, const float *x, int64_t ldx, int S, int I,
                       const float *w, int64_t ldw, const float *sc) {
    const float *w0 = w, *w1 = w + ldw, *w2 = w + 2 * ldw, *w3 = w + 3 * ldw;
    const float s0 = sc ? sc[0] : 1.f, s1 = sc ? sc[1] : 1.f, s2 = sc ? sc[2] : 1.f, s3 = sc ? sc[3] : 1.f;
    for (int s = 0; s + 3 <= S; s += 3) {
        const float *x0 = x + (int64_t)s * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx;
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= I; i += 8) {
            __m256 xv0 = _mm256_loadu_ps(x0 + i); MOE_PIN_VEC(xv0);
            __m256 xv1 = _mm256_loadu_ps(x1 + i); MOE_PIN_VEC(xv1);
            __m256 xv2 = _mm256_loadu_ps(x2 + i); MOE_PIN_VEC(xv2);
            __m256 wv;
            wv = _mm256_loadu_ps(w0 + i); MOE_PIN_VEC(wv);
            c00 = _mm256_fmadd_ps(xv0, wv, c00); c01 = _mm256_fmadd_ps(xv1, wv, c01); c02 = _mm256_fmadd_ps(xv2, wv, c02);
            wv = _mm256_loadu_ps(w1 + i); MOE_PIN_VEC(wv);
            c10 = _mm256_fmadd_ps(xv0, wv, c10); c11 = _mm256_fmadd_ps(xv1, wv, c11); c12 = _mm256_fmadd_ps(xv2, wv, c12);
            wv = _mm256_loadu_ps(w2 + i); MOE_PIN_VEC(wv);
            c20 = _mm256_fmadd_ps(xv0, wv, c20); c21 = _mm256_fmadd_ps(xv1, wv, c21); c22 = _mm256_fmadd_ps(xv2, wv, c22);
            wv = _mm256_loadu_ps(w3 + i); MOE_PIN_VEC(wv);
            c30 = _mm256_fmadd_ps(xv0, wv, c30); c31 = _mm256_fmadd_ps(xv1, wv, c31); c32 = _mm256_fmadd_ps(xv2, wv, c32);
        }
        float *y0 = y + (int64_t)s * ldy, *y1 = y0 + ldy, *y2 = y1 + ldy;
        y0[0] = moe_tile_fin(c00, x0, w0, i, I, s0); y0[1] = moe_tile_fin(c10, x0, w1, i, I, s1);
        y0[2] = moe_tile_fin(c20, x0, w2, i, I, s2); y0[3] = moe_tile_fin(c30, x0, w3, i, I, s3);
        y1[0] = moe_tile_fin(c01, x1, w0, i, I, s0); y1[1] = moe_tile_fin(c11, x1, w1, i, I, s1);
        y1[2] = moe_tile_fin(c21, x1, w2, i, I, s2); y1[3] = moe_tile_fin(c31, x1, w3, i, I, s3);
        y2[0] = moe_tile_fin(c02, x2, w0, i, I, s0); y2[1] = moe_tile_fin(c12, x2, w1, i, I, s1);
        y2[2] = moe_tile_fin(c22, x2, w2, i, I, s2); y2[3] = moe_tile_fin(c32, x2, w3, i, I, s3);
    }
}

static void moe_tile(float *y, int64_t ldy, const float *x, int64_t ldx, int S, int I,
                     const float *w, int64_t ldw, int mo, const float *sc) {
    if (mo == MOE_TO) {
        int s3 = (S / 3) * 3;
        if (s3) moe_tile_4x3_loop(y, ldy, x, ldx, s3, I, w, ldw, sc);
        switch (S - s3) {
        case 2: moe_tile_4xn(y + (int64_t)s3 * ldy, ldy, x + (int64_t)s3 * ldx, ldx, I, w, ldw, sc, 2); break;
        case 1: moe_tile_4xn(y + (int64_t)s3 * ldy, ldy, x + (int64_t)s3 * ldx, ldx, I, w, ldw, sc, 1); break;
        }
        return;
    }
    for (int s = 0; s < S; s++)
        for (int a = 0; a < mo; a++) {
            const float *xs = x + (int64_t)s * ldx, *wa = w + (int64_t)a * ldw;
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= I; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(xs + i), _mm256_loadu_ps(wa + i), acc);
            y[(int64_t)s * ldy + a] = moe_tile_fin(acc, xs, wa, i, I, sc ? sc[a] : 1.f);
        }
}

typedef void (*moe_deq_fn)(float *dst, const void *W, const void *aux, int64_t o, int n, int I);

static void moe_gemm_tiled_st(float *y, const float *x, int S, int I, int O,
                              const void *W, moe_deq_fn deq, const void *aux, const float *scale,
                              float *wf) {
    int nt = (O + MOE_TO - 1) / MOE_TO;
    int ch = deq ? (S <= 96 ? S : MOE_SCHUNK) : MOE_SCHUNK;
    for (int s0 = 0; s0 < S; s0 += ch) {
        int sn = S - s0 < ch ? S - s0 : ch;
        for (int t = 0; t < nt; t++) {
            int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
            const float *w = (const float*)W + (int64_t)o * I;
            if (deq) { deq(wf, W, aux, o, mo, I); w = wf; }
            moe_tile(y + (int64_t)s0 * O + o, O, x + (int64_t)s0 * I, I, sn, I,
                     w, I, mo, scale ? scale + o : NULL);
        }
    }
}

static void moe_gemm_tiled(float *y, const float *x, int S, int I, int O,
                           const void *W, moe_deq_fn deq, const void *aux, const float *scale) {
    int nt = (O + MOE_TO - 1) / MOE_TO;
    #pragma omp parallel if(MOE_MM_PAR(S, O))
    {
        float wf_stk[MOE_TO * 4096];
        float *wf = NULL;
        if (deq) wf = I <= 4096 ? wf_stk : (float*)malloc((size_t)MOE_TO * I * sizeof(float));
        for (int s0 = 0; s0 < S; s0 += MOE_SCHUNK) {
            int sn = S - s0 < MOE_SCHUNK ? S - s0 : MOE_SCHUNK;
            #pragma omp for schedule(static) nowait
            for (int t = 0; t < nt; t++) {
                int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
                const float *w = (const float*)W + (int64_t)o * I;
                if (deq) { deq(wf, W, aux, o, mo, I); w = wf; }
                moe_tile(y + (int64_t)s0 * O + o, O, x + (int64_t)s0 * I, I, sn, I,
                         w, I, mo, scale ? scale + o : NULL);
            }
        }
        if (deq && I > 4096) free(wf);
    }
}

static void moe_deq_bf16(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    (void)aux;
    if (n <= 0 || I <= 0) return;
    const uint16_t *w = (const uint16_t*)W + o * I;
    int64_t total = (int64_t)n * I, i = 0;
    for (; i + 8 <= total; i += 8) {
        __m256i we = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i))), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(we));
    }
    for (; i < total; i++) dst[i] = bf16_f32(w[i]);
}

static void moe_f32_gemv_range(float *y, const float *x, const float *W, int I, int o0, int o1) {
    for (int o = o0; o < o1; o++) {
        const float *w = W + (int64_t)o * I;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= I; i += 8)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(w + i), acc);
        y[o] = moe_tile_fin(acc, x, w, i, I, 1.f);
    }
}

static void moe_bf16_gemv_range(float *y, const float *x, const uint16_t *W, int I, int o0, int o1) {
    for (int o = o0; o < o1; o++) {
        const uint16_t *w = W + (int64_t)o * I;
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= I; i += 8) {
            __m256i we = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i))), 16);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_castsi256_ps(we), acc);
        }
        float sm = moe_hsum256(acc);
        for (; i < I; i++) sm = fmaf(x[i], bf16_f32(w[i]), sm);
        y[o] = sm;
    }
}

#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
#define MOE_HAS_VNNI 1
#define MOE_VNNI_KALIGN 32

static inline int32_t moe_hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline float moe_hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m  = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
}

/* Per-row dynamic symmetric int8 activation quantization for 256-bit vpdpbusd GEMM (I % 32 == 0).
 * Stores signed int8 activations in xi[S, I], per-row scale in xsc[S], and row sum in xsum[S]
 * so the (nibble - 8) zero-point bias is subtracted once at the tile epilogue (-8 * xsum[s]). */
static inline void moe_quant_x_i8_rows(int8_t *xi, float *xsc, int32_t *xsum, const float *x, int S, int I) {
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vlo = _mm256_set1_epi32(-127), vhi = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int s = 0; s < S; s++) {
        const float *xs = x + (int64_t)s * I;
        int8_t *xd = xi + (int64_t)s * I;
        __m256 vmax = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= I; i += 8)
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(xs + i), vabs));
        float amax = moe_hmax256_ps(vmax);
        for (; i < I; i++) { float a = xs[i] < 0.f ? -xs[i] : xs[i]; if (a > amax) amax = a; }
        float sc = amax / 127.f;
        if (sc < 1e-12f) sc = 1e-12f;
        xsc[s] = sc;
        const float inv = 1.f / sc;
        const __m256 vinv = _mm256_set1_ps(inv);
        __m256i vsum = _mm256_setzero_si256();
        i = 0;
        for (; i + 32 <= I; i += 32) {
            __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + i),      vinv)), vlo), vhi);
            __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + i + 8),  vinv)), vlo), vhi);
            __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + i + 16), vinv)), vlo), vhi);
            __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xs + i + 24), vinv)), vlo), vhi);
            vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
            __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
            _mm256_storeu_si256((__m256i*)(xd + i), _mm256_permutevar8x32_epi32(b, perm));
        }
        int32_t sum = moe_hsum256_epi32(vsum);
        for (; i < I; i++) {
            int q = (int)lrintf(xs[i] * inv);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            xd[i] = (int8_t)q;
            sum += q;
        }
        xsum[s] = sum;
    }
}

/* Per-row symmetric int8 weight quantization shifted by +128 -> uint8 [1..255] for vpdpbusd
 * (wbias = 128). xor 0x80 maps signed [-127..127] directly to unsigned [1..255]. */
static inline void moe_quant_w_u8_rows(uint8_t *wu, float *wsc, const float *wf, int n, int I) {
    const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i vlo = _mm256_set1_epi32(-127), vhi = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i x80 = _mm256_set1_epi8((char)0x80);
    for (int r = 0; r < n; r++) {
        const float *ws = wf + (int64_t)r * I;
        uint8_t *wd = wu + (int64_t)r * I;
        __m256 vmax = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= I; i += 8)
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(ws + i), vabs));
        float amax = moe_hmax256_ps(vmax);
        for (; i < I; i++) { float a = ws[i] < 0.f ? -ws[i] : ws[i]; if (a > amax) amax = a; }
        float sc = amax / 127.f;
        if (sc < 1e-12f) sc = 1e-12f;
        wsc[r] = sc;
        const float inv = 1.f / sc;
        const __m256 vinv = _mm256_set1_ps(inv);
        i = 0;
        for (; i + 32 <= I; i += 32) {
            __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(ws + i),      vinv)), vlo), vhi);
            __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(ws + i + 8),  vinv)), vlo), vhi);
            __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(ws + i + 16), vinv)), vlo), vhi);
            __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(ws + i + 24), vinv)), vlo), vhi);
            __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
            _mm256_storeu_si256((__m256i*)(wd + i), _mm256_xor_si256(_mm256_permutevar8x32_epi32(b, perm), x80));
        }
        for (; i < I; i++) {
            int q = (int)lrintf(ws[i] * inv);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            wd[i] = (uint8_t)(q + 128);
        }
    }
}

/* Register-blocked 4x{1..3} 256-bit vpdpbusd tile: wu is unsigned (shifted by wbias:
 * 8 for int4 nibbles [0..15], 128 for shifted symmetric int8 [1..255]), xi is signed int8 (I % 32 == 0). */
static inline __attribute__((always_inline))
void moe_tile_vnni_u8s8_4xn(float *y, int64_t ldy, const int8_t *x, int64_t ldx,
                            const float *xsc, const int32_t *xsum, int I,
                            const uint8_t *w, int64_t ldw, const float *sc, int wbias, const int ns) {
    __m256i acc[MOE_TO][MOE_TS];
    for (int a = 0; a < MOE_TO; a++) for (int b = 0; b < ns; b++) acc[a][b] = _mm256_setzero_si256();
    for (int i = 0; i < I; i += 32) {
        __m256i xv[MOE_TS];
        for (int b = 0; b < ns; b++) { xv[b] = _mm256_loadu_si256((const __m256i*)(x + b * ldx + i)); MOE_PIN_VEC(xv[b]); }
        for (int a = 0; a < MOE_TO; a++) {
            __m256i wv = _mm256_loadu_si256((const __m256i*)(w + a * ldw + i));
            MOE_PIN_VEC(wv);
            for (int b = 0; b < ns; b++) acc[a][b] = _mm256_dpbusd_epi32(acc[a][b], wv, xv[b]);
        }
    }
    for (int b = 0; b < ns; b++) {
        const float xb_sc = xsc[b];
        const int32_t bias = wbias * xsum[b];
        for (int a = 0; a < MOE_TO; a++) {
            int32_t dot = moe_hsum256_epi32(acc[a][b]) - bias;
            y[b * ldy + a] = (float)dot * xb_sc * (sc ? sc[a] : 1.f);
        }
    }
}

/* Isolated noinline 4x3 K-loop: 12 YMM accumulators + 3 pinned xv + 1 streaming wv = 16 YMMs.
 * Keeping the horizontal epilogue out of this function avoids GCC IRA/LRA accumulator spills
 * when all 16 YMM registers are live (21 insns / 384 MACs, zero spills on Alder Lake & Zen 4). */
static MOE_NOINLINE
void moe_vnni_kloop_4x3(int32_t *out, const int8_t *x0, const int8_t *x1, const int8_t *x2,
                        const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3, int I) {
    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256(), c02 = _mm256_setzero_si256();
    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256(), c12 = _mm256_setzero_si256();
    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256(), c22 = _mm256_setzero_si256();
    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256(), c32 = _mm256_setzero_si256();
    for (int i = 0; i < I; i += 32) {
        __m256i xv0 = _mm256_loadu_si256((const __m256i*)(x0 + i)); MOE_PIN_VEC(xv0);
        __m256i xv1 = _mm256_loadu_si256((const __m256i*)(x1 + i)); MOE_PIN_VEC(xv1);
        __m256i xv2 = _mm256_loadu_si256((const __m256i*)(x2 + i)); MOE_PIN_VEC(xv2);
        __m256i wv;
        wv = _mm256_loadu_si256((const __m256i*)(w0 + i)); MOE_PIN_VEC(wv);
        c00 = _mm256_dpbusd_epi32(c00, wv, xv0); c01 = _mm256_dpbusd_epi32(c01, wv, xv1); c02 = _mm256_dpbusd_epi32(c02, wv, xv2);
        wv = _mm256_loadu_si256((const __m256i*)(w1 + i)); MOE_PIN_VEC(wv);
        c10 = _mm256_dpbusd_epi32(c10, wv, xv0); c11 = _mm256_dpbusd_epi32(c11, wv, xv1); c12 = _mm256_dpbusd_epi32(c12, wv, xv2);
        wv = _mm256_loadu_si256((const __m256i*)(w2 + i)); MOE_PIN_VEC(wv);
        c20 = _mm256_dpbusd_epi32(c20, wv, xv0); c21 = _mm256_dpbusd_epi32(c21, wv, xv1); c22 = _mm256_dpbusd_epi32(c22, wv, xv2);
        wv = _mm256_loadu_si256((const __m256i*)(w3 + i)); MOE_PIN_VEC(wv);
        c30 = _mm256_dpbusd_epi32(c30, wv, xv0); c31 = _mm256_dpbusd_epi32(c31, wv, xv1); c32 = _mm256_dpbusd_epi32(c32, wv, xv2);
    }
    _mm256_storeu_si256((__m256i*)(out +  0), c00); _mm256_storeu_si256((__m256i*)(out +  8), c10);
    _mm256_storeu_si256((__m256i*)(out + 16), c20); _mm256_storeu_si256((__m256i*)(out + 24), c30);
    _mm256_storeu_si256((__m256i*)(out + 32), c01); _mm256_storeu_si256((__m256i*)(out + 40), c11);
    _mm256_storeu_si256((__m256i*)(out + 48), c21); _mm256_storeu_si256((__m256i*)(out + 56), c31);
    _mm256_storeu_si256((__m256i*)(out + 64), c02); _mm256_storeu_si256((__m256i*)(out + 72), c12);
    _mm256_storeu_si256((__m256i*)(out + 80), c22); _mm256_storeu_si256((__m256i*)(out + 88), c32);
}

static void moe_tile_vnni_u8s8_4x3_loop(float *y, int64_t ldy, const int8_t *x, int64_t ldx,
                                        const float *xsc, const int32_t *xsum, int S, int I,
                                        const uint8_t *w, int64_t ldw, const float *sc, int wbias) {
    const uint8_t *w0 = w, *w1 = w + ldw, *w2 = w + 2 * ldw, *w3 = w + 3 * ldw;
    const float s0 = sc ? sc[0] : 1.f, s1 = sc ? sc[1] : 1.f, s2 = sc ? sc[2] : 1.f, s3 = sc ? sc[3] : 1.f;
    int32_t acc[96];
    for (int s = 0; s + 3 <= S; s += 3) {
        const int8_t *x0 = x + (int64_t)s * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx;
        moe_vnni_kloop_4x3(acc, x0, x1, x2, w0, w1, w2, w3, I);
        float *y0 = y + (int64_t)s * ldy, *y1 = y0 + ldy, *y2 = y1 + ldy;
        const float xs0 = xsc[s], xs1 = xsc[s + 1], xs2 = xsc[s + 2];
        const int32_t b0 = wbias * xsum[s], b1 = wbias * xsum[s + 1], b2 = wbias * xsum[s + 2];
        y0[0] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc +  0))) - b0) * xs0 * s0;
        y0[1] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc +  8))) - b0) * xs0 * s1;
        y0[2] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 16))) - b0) * xs0 * s2;
        y0[3] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 24))) - b0) * xs0 * s3;
        y1[0] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 32))) - b1) * xs1 * s0;
        y1[1] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 40))) - b1) * xs1 * s1;
        y1[2] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 48))) - b1) * xs1 * s2;
        y1[3] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 56))) - b1) * xs1 * s3;
        y2[0] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 64))) - b2) * xs2 * s0;
        y2[1] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 72))) - b2) * xs2 * s1;
        y2[2] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 80))) - b2) * xs2 * s2;
        y2[3] = (float)(moe_hsum256_epi32(_mm256_loadu_si256((const __m256i*)(acc + 88))) - b2) * xs2 * s3;
    }
}

static void moe_tile_vnni_u8s8_b(float *y, int64_t ldy, const int8_t *x, int64_t ldx,
                                 const float *xsc, const int32_t *xsum, int S, int I,
                                 const uint8_t *w, int64_t ldw, int mo, const float *sc, int wbias) {
    if (mo == MOE_TO) {
        int s3 = (S / 3) * 3;
        if (s3) moe_tile_vnni_u8s8_4x3_loop(y, ldy, x, ldx, xsc, xsum, s3, I, w, ldw, sc, wbias);
        switch (S - s3) {
        case 2: moe_tile_vnni_u8s8_4xn(y + (int64_t)s3 * ldy, ldy, x + (int64_t)s3 * ldx, ldx, xsc + s3, xsum + s3, I, w, ldw, sc, wbias, 2); break;
        case 1: moe_tile_vnni_u8s8_4xn(y + (int64_t)s3 * ldy, ldy, x + (int64_t)s3 * ldx, ldx, xsc + s3, xsum + s3, I, w, ldw, sc, wbias, 1); break;
        }
        return;
    }
    for (int s = 0; s < S; s++) {
        const float xb_sc = xsc[s];
        const int32_t bias = wbias * xsum[s];
        const int8_t *xs = x + (int64_t)s * ldx;
        for (int a = 0; a < mo; a++) {
            const uint8_t *wa = w + (int64_t)a * ldw;
            __m256i acc = _mm256_setzero_si256();
            for (int i = 0; i < I; i += 32)
                acc = _mm256_dpbusd_epi32(acc, _mm256_loadu_si256((const __m256i*)(wa + i)),
                                               _mm256_loadu_si256((const __m256i*)(xs + i)));
            int32_t dot = moe_hsum256_epi32(acc) - bias;
            y[(int64_t)s * ldy + a] = (float)dot * xb_sc * (sc ? sc[a] : 1.f);
        }
    }
}

static inline void moe_tile_vnni_u8s8(float *y, int64_t ldy, const int8_t *x, int64_t ldx,
                                      const float *xsc, const int32_t *xsum, int S, int I,
                                      const uint8_t *w, int64_t ldw, int mo, const float *sc) {
    moe_tile_vnni_u8s8_b(y, ldy, x, ldx, xsc, xsum, S, I, w, ldw, mo, sc, 8);
}
#endif
#endif

#if !defined(MOE_HAS_TILED)
/* ---------- portable fast path (no AVX-512) ----------
 * Every fast path above is AVX-512, and the Makefile's default ARCH is x86-64-v3, so a
 * plain `make` (or an AVX2-only Zen 2/3 box, or arm64) used to run every GEMM through the
 * scalar double-accumulate ORACLE loop: 4-8 GFLOP/s. Sixteen independent float lanes in
 * plain C vectorize on whatever the compiler targets (AVX2: two ymm, NEON: four q). Not
 * bit-identical to the AVX-512 build (different reduction tree) — nothing non-exact is
 * across builds — but S>1 and S=1 run the same function, so batched stays bit-identical
 * to single-row within a build. */
#define MOE_LANES 16
static inline float moe_dot_lanes(const float *x, const float *w, int I) {
    float acc[MOE_LANES] = {0};
    int i = 0;
    for (; i + MOE_LANES <= I; i += MOE_LANES)
        for (int l = 0; l < MOE_LANES; l++) acc[l] += x[i + l] * w[i + l];
    float s = 0;
    for (int l = 0; l < MOE_LANES; l++) s += acc[l];
    for (; i < I; i++) s += x[i] * w[i];
    return s;
}
/* y[S,O] = (x[S,I] . wrow(o)) * scale[o]: deq expands one weight row to f32 (NULL = W is
 * f32 already), once per output row for all S activation rows. */
typedef void (*moe_row_deq_fn)(float *dst, const void *W, const void *aux, int64_t o, int I);
static void moe_gemm_lanes(float *y, const float *x, int S, int I, int O, const void *W,
                           moe_row_deq_fn deq, const void *aux, const float *scale) {
    #pragma omp parallel if(MOE_MM_PAR(S, O))
    {
        float *wf = deq ? (float*)malloc((size_t)I * sizeof(float)) : NULL;
        #pragma omp for schedule(static)
        for (int o = 0; o < O; o++) {
            const float *w = (const float*)W + (int64_t)o * I;
            if (deq) { deq(wf, W, aux, o, I); w = wf; }
            float sc = scale ? scale[o] : 1.f;
            for (int s = 0; s < S; s++)
                y[(int64_t)s * O + o] = moe_dot_lanes(x + (int64_t)s * I, w, I) * sc;
        }
        free(wf);
    }
}
static void moe_rdeq_bf16(float *dst, const void *W, const void *aux, int64_t o, int I) {
    (void)aux;
    const uint16_t *w = (const uint16_t*)W + o * I;
    for (int i = 0; i < I; i++) dst[i] = bf16_f32(w[i]);
}
#endif

static void matmul_f32(float *y, const float *x, const float *W, int S, int I, int O, int exact) {
#if defined(MOE_HAS_TILED)
    if (!exact && S > 1) { moe_gemm_tiled(y, x, S, I, O, W, NULL, NULL, NULL); return; }
    if (!exact) {
        int nt = (O + MOE_TO - 1) / MOE_TO;
        #pragma omp parallel for schedule(static) if(MOE_MM_PAR(S, O))
        for (int t = 0; t < nt; t++) {
            int o0 = t * MOE_TO, o1 = o0 + MOE_TO < O ? o0 + MOE_TO : O;
            moe_f32_gemv_range(y, x, W, I, o0, o1);
        }
        return;
    }
#else
    if (!exact) { moe_gemm_lanes(y, x, S, I, O, W, NULL, NULL, NULL); return; }
#endif
    /* exact double-accumulate reference (the oracle path) */
    #pragma omp parallel for schedule(static) if(MOE_MM_PAR(S, O))
    for (int o = 0; o < O; o++) {
        const float *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            double sm = 0; for (int i = 0; i < I; i++) sm += (double)xs[i] * w[i];
            y[(int64_t)s * O + o] = (float)sm;
        }
    }
}

/* bf16-weight GEMM: W is raw bf16 [O,I]. Two activation contracts:
 *   round_x=0 — activations kept f32, weight expanded bf16->f32 EXACT, f32 FMA
 *               (laguna's default; strictly more accurate).
 *   round_x=1 — activations ALSO rounded to bf16, hardware vdpbf16ps dot where
 *               available (inkling's default; matches an HF bf16-activations ref).
 * exact forces the double-accumulate scalar reference (round_x=0 contract). For
 * S=1 the round_x=0 SIMD path is bit-identical to laguna's old matmul_bf16; the
 * round_x=1 dpbf16 path is bit-identical to inkling's matmul_h fast path. */
static void matmul_bf16_k(float *y, const float *x, const uint16_t *W, int S, int I, int O, int round_x, int exact) {
#if defined(MOE_HAS_BF16)
    if (round_x && !exact && I % 32 == 0) {
        uint16_t xh_stk[4096];
        uint16_t *xh = (S == 1 && I <= 4096) ? xh_stk : (uint16_t*)malloc((size_t)S * I * sizeof(uint16_t));
        #pragma omp parallel for schedule(static) if(S >= 8)
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I; uint16_t *xd = xh + (int64_t)s * I;
            for (int i = 0; i < I; i += 32) {
                __m512 a = _mm512_loadu_ps(xs + i), b = _mm512_loadu_ps(xs + i + 16);
                _mm512_storeu_si512(xd + i, (__m512i)_mm512_cvtne2ps_pbh(b, a));
            }
        }
        if (S > 1) {
            int nt = (O + MOE_TO - 1) / MOE_TO;
            /* 128 x 2304 bf16 = 576 KB: keeps xh chunk in per-core L2 while amortizing W reads */
            int ch = S <= 128 ? S : 128;
            #pragma omp parallel if(MOE_MM_PAR(S, O))
            {
                for (int s0 = 0; s0 < S; s0 += ch) {
                    int sn = S - s0 < ch ? S - s0 : ch;
                    #pragma omp for schedule(static) nowait
                    for (int t = 0; t < nt; t++) {
                        int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
                        moe_tile_bf16(y + (int64_t)s0 * O + o, O, xh + (int64_t)s0 * I, I, sn, I,
                                      W + (int64_t)o * I, I, mo, NULL);
                    }
                }
            }
        } else {
            #pragma omp parallel for schedule(static) if(MOE_MM_PAR(S, O))
            for (int o = 0; o < O; o++) {
                const uint16_t *w = W + (int64_t)o * I;
                __m512 acc = _mm512_setzero_ps();
                for (int i = 0; i < I; i += 32)
                    acc = _mm512_dpbf16_ps(acc, (__m512bh)_mm512_loadu_si512(xh + i),
                                                (__m512bh)_mm512_loadu_si512(w + i));
                y[o] = _mm512_reduce_add_ps(acc);
            }
        }
        if (xh != xh_stk) free(xh);
        return;
    }
#endif
#if defined(MOE_HAS_TILED)
    if (!exact && S > 1) { moe_gemm_tiled(y, x, S, I, O, W, moe_deq_bf16, NULL, NULL); return; }
    if (!exact) {   /* weight bf16->f32 exact, activations f32 */
        int nt = (O + MOE_TO - 1) / MOE_TO;
        #pragma omp parallel for schedule(static) if(MOE_MM_PAR(S, O))
        for (int t = 0; t < nt; t++) {
            int o0 = t * MOE_TO, o1 = o0 + MOE_TO < O ? o0 + MOE_TO : O;
            moe_bf16_gemv_range(y, x, W, I, o0, o1);
        }
        return;
    }
#else
    if (!exact) { moe_gemm_lanes(y, x, S, I, O, W, moe_rdeq_bf16, NULL, NULL); return; }
#endif
    #pragma omp parallel for schedule(static) if(MOE_MM_PAR(S, O))
    for (int o = 0; o < O; o++) {
        const uint16_t *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            double sm = 0; for (int i = 0; i < I; i++) sm += (double)xs[i] * bf16_f32(w[i]);
            y[(int64_t)s * O + o] = (float)sm;
        }
    }
}

#endif
