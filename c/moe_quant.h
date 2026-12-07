/* moe_quant.h — shared quantized GEMV kernels for the MoE engines.
 * Phase 1 of the MoE-runtime refactor (docs/moe-runtime-plan.md).
 *
 * These are NOT oracle-covered (the tiny oracle runs bits=0 = f32), so they are
 * validated by a kernel harness (tools/kernel_check.c: dequant double-precision
 * reference) plus real-model perplexity. The int4 kernel carries BOTH engines'
 * activation contracts, selected per call so each stays bit-identical to its
 * origin:
 *   MOE_Q4_F32  — activations kept in f32, AVX-512 FMA over unpacked nibbles
 *                 (laguna's default; the accurate path).
 *   MOE_Q4_IDOT — activations quantized to int8 per 32-block, int8xint4 dot via
 *                 AVX2/VNNI (inkling's default; fast, lossy).
 * Packing is the shared container: nibbles low=even col / high=odd col, value =
 * nibble-8, one f32 scale per output row. */
#ifndef MOE_QUANT_H
#define MOE_QUANT_H
#include <stdint.h>
#include <math.h>
#include <string.h>            /* memcpy: ue8m0 bit-pattern decode */
#include "moe_matmul.h"        /* moe_gemm_tiled: the batched (S>1) register-blocked core */
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

enum { MOE_Q4_F32 = 0, MOE_Q4_IDOT = 1 };
enum { MOE_Q8_F32 = 0, MOE_Q8_IDOT = 1 };

#if !defined(MOE_HAS_TILED)
/* Row expanders for the portable lane path (moe_gemm_lanes, moe_matmul.h): the values the
 * kernels' FMAs consume — the per-row scale is applied by the caller. */
static void moe_rdeq_q4(float *dst, const void *W, const void *aux, int64_t o, int I) {
    (void)aux;
    const uint8_t *p = (const uint8_t*)W + o * (I / 2);
    for (int c = 0; c < I / 2; c++) {
        dst[2 * c] = (float)((int)(p[c] & 0xF) - 8);
        dst[2 * c + 1] = (float)((int)(p[c] >> 4) - 8);
    }
}
static void moe_rdeq_q8(float *dst, const void *W, const void *aux, int64_t o, int I) {
    (void)aux;
    const int8_t *q = (const int8_t*)W + o * I;
    for (int i = 0; i < I; i++) dst[i] = (float)q[i];
}
#endif

#if defined(__AVX2__)
/* int8·int8 -> int32 dot accumulate over a 32-lane block, sign-folded so the
 * unsigned-times-signed VNNI op is exact for signed a. */
static inline __m256i i8dot_block(__m256i acc, __m256i a, __m256i b) {
    __m256i ax = _mm256_sign_epi8(a, a);        /* |a| as u8 */
    __m256i sy = _mm256_sign_epi8(b, a);        /* b * sign(a) */
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    return _mm256_dpbusd_epi32(acc, ax, sy);
#else
    __m256i p = _mm256_maddubs_epi16(ax, sy);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_set1_epi16(1)));
#endif
}
#endif

#if defined(MOE_USE_AVX512)
/* S=1 int4 (MOE_Q4_F32) GEMV over output rows [o0, o1): single prefetch stream, bit-identical. */
static void moe_q4_gemv_range(float *y, const float *x, const uint8_t *packed, const float *scale,
                              int I, int o0, int o1) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512 v8 = _mm512_set1_ps(8.f);
    const int64_t rb = I / 2;
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = packed + (int64_t)o * rb;
        __m512 acc = _mm512_setzero_ps();
        int c = 0;
        for (; c + 16 <= I / 2; c += 16) {
            __m128i b  = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(b, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
            __m512 f0 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi))), v8);
            __m512 f1 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi))), v8);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + 2 * c), f0, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + 2 * c + 16), f1, acc);
        }
        float s = _mm512_reduce_add_ps(acc);
        for (; c < I / 2; c++) { uint8_t b = p[c]; s += x[2 * c] * ((int)(b & 0xF) - 8) + x[2 * c + 1] * ((int)(b >> 4) - 8); }
        y[o] = s * scale[o];
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static void moe_q4_gemv_range(float *y, const float *x, const uint8_t *packed, const float *scale,
                              int I, int o0, int o1) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256 v8 = _mm256_set1_ps(8.f);
    const int64_t rb = I / 2;
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = packed + (int64_t)o * rb;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 16 <= I / 2; c += 16) {
            __m128i b  = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(b, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
            __m128i il0 = _mm_unpacklo_epi8(lo, hi);
            __m128i il1 = _mm_unpackhi_epi8(lo, hi);
            __m256 f0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(il0)), v8);
            __m256 f1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(il0, 8))), v8);
            __m256 f2 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(il1)), v8);
            __m256 f3 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(il1, 8))), v8);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c),      f0, acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 8),  f1, acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 16), f2, acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 24), f3, acc);
        }
        float s = moe_hsum256(acc);
        for (; c < I / 2; c++) { uint8_t b = p[c]; s += x[2 * c] * ((int)(b & 0xF) - 8) + x[2 * c + 1] * ((int)(b >> 4) - 8); }
        y[o] = s * scale[o];
    }
}
#endif

/* y[O] = x[I] @ dequant(packed)^T; packed [O,I/2] int4 (nibble-8) * scale[o].
 * mode selects the activation contract; exact forces the double-accumulate
 * scalar reference (only consulted on the MOE_Q4_F32 path). */
static void matmul_q4_k(float *y, const float *x, const uint8_t *packed, const float *scale,
                        int I, int O, int mode, int exact) {
#if defined(__AVX2__)
    if (mode == MOE_Q4_IDOT && I % 32 == 0 && I <= 8192) {
        /* per-32-block int8 activation quant, then int8xint4 integer dot */
        int nb = I / 32;
        int8_t xi[8192]; float xs[256];
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b * 32;
            float am = 0.f; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float s = am / 127.f; if (s < 1e-12f) s = 1e-12f;
            xs[b] = s; float inv = 1.f / s;
            for (int i = 0; i < 32; i++) xi[b * 32 + i] = (int8_t)lrintf(xb[i] * inv);
        }
        const __m128i m4 = _mm_set1_epi8(0x0F);
        const __m256i b8 = _mm256_set1_epi8(8);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint8_t *w = packed + (int64_t)o * (I / 2);
            float acc = 0.f;
            for (int b = 0; b < nb; b++) {
                __m128i by = _mm_loadu_si128((const __m128i*)(w + b * 16));  /* 16 B = 32 nibbles */
                __m128i lo = _mm_and_si128(by, m4);                         /* even columns */
                __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m4);      /* odd columns  */
                __m256i nib = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi),   /* cols 16..31 */
                                               _mm_unpacklo_epi8(lo, hi));  /* cols  0..15 */
                nib = _mm256_sub_epi8(nib, b8);
                __m256i vacc = i8dot_block(_mm256_setzero_si256(),
                                           _mm256_loadu_si256((const __m256i*)(xi + b * 32)), nib);
                __m128i l = _mm256_castsi256_si128(vacc), h = _mm256_extracti128_si256(vacc, 1);
                __m128i s4 = _mm_add_epi32(l, h);
                s4 = _mm_hadd_epi32(s4, s4); s4 = _mm_hadd_epi32(s4, s4);
                acc += xs[b] * (float)_mm_cvtsi128_si32(s4);
            }
            y[o] = acc * scale[o];
        }
        return;
    }
#endif
#if defined(MOE_HAS_TILED)
    if (mode == MOE_Q4_F32 && !exact) {
        int nt = (O + MOE_TO - 1) / MOE_TO;
        #pragma omp parallel for schedule(static) if(O >= 512)   /* single-row kernel: O is the whole work */
        for (int t = 0; t < nt; t++) {
            int o0 = t * MOE_TO, o1 = o0 + MOE_TO < O ? o0 + MOE_TO : O;
            moe_q4_gemv_range(y, x, packed, scale, I, o0, o1);
        }
        return;
    }
#else
    if (mode == MOE_Q4_F32 && !exact && I % 2 == 0) {
        moe_gemm_lanes(y, x, 1, I, O, packed, moe_rdeq_q4, NULL, scale);
        return;
    }
#endif
    /* portable double-accumulate reference (laguna's exact path; also the fallback
     * for the f32 contract when AVX-512 is absent). More accurate than a float
     * accumulate — inkling's old IDOT=0 debug path converges here, harmlessly, as
     * its real path is always MOE_Q4_IDOT. */
    #pragma omp parallel for schedule(static) if(O >= 512)   /* single-row kernel: O is the whole work */
    for (int o = 0; o < O; o++) {
        const uint8_t *p = packed + (int64_t)o * (I / 2);
        double s = 0;
        for (int c = 0; c < I / 2; c++) {
            uint8_t b = p[c];
            s += (double)x[2 * c] * ((int)(b & 0xF) - 8) + (double)x[2 * c + 1] * ((int)(b >> 4) - 8);
        }
        y[o] = (float)(s * scale[o]);
    }
}

#if defined(MOE_USE_AVX512)
/* int4 rows -> f32 (nibble - 8, scale applied by the caller): exactly the values the
 * S=1 kernel feeds its FMAs. I % 32 == 0. */
static void moe_deq_q4(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    (void)aux;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512 v8 = _mm512_set1_ps(8.f);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        float *d = dst + (int64_t)r * I;
        for (int c = 0; c < I / 2; c += 16) {
            __m128i b  = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(b, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
            _mm512_storeu_ps(d + 2 * c,      _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi))), v8));
            _mm512_storeu_ps(d + 2 * c + 16, _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi))), v8));
        }
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static void moe_deq_q4(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    (void)aux;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256 v8 = _mm256_set1_ps(8.f);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        float *d = dst + (int64_t)r * I;
        for (int c = 0; c < I / 2; c += 16) {
            __m128i b  = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(b, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
            __m128i il0 = _mm_unpacklo_epi8(lo, hi);
            __m128i il1 = _mm_unpackhi_epi8(lo, hi);
            _mm256_storeu_ps(d + 2 * c,      _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(il0)), v8));
            _mm256_storeu_ps(d + 2 * c + 8,  _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(il0, 8))), v8));
            _mm256_storeu_ps(d + 2 * c + 16, _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(il1)), v8));
            _mm256_storeu_ps(d + 2 * c + 24, _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(il1, 8))), v8));
        }
    }
}
#endif

/* Batched int4: y[S,O] = x[S,I] @ dequant(packed)^T, reading each weight ROW ONCE
 * for all S activation rows. This is the group-by-expert lever: an expert's int4
 * blob streams from RAM (or VRAM) once and serves every token routed to it, so a
 * group of n tokens costs one weight read instead of n.
 *
 * Every (o,s) output reduces independently, in the same order as the S=1 kernel,
 * so each row is BIT-IDENTICAL to matmul_q4_k — grouping changes bandwidth, not
 * numerics. The fast paths unpack the weight row once (into an L1-resident buffer)
 * and reuse it across the S rows, which also removes the repeated nibble unpack;
 * they need I%32==0 (laguna: D=3072, I=1024) and defer to the per-row loop
 * otherwise, same result either way. The f32 contract runs on the shared
 * register-blocked core (moe_gemm_tiled, moe_matmul.h). */
static void matmul_q4_kb(float *y, const float *x, const uint8_t *packed, const float *scale,
                         int S, int I, int O, int mode, int exact) {
    if (S == 1) { matmul_q4_k(y, x, packed, scale, I, O, mode, exact); return; }
#if defined(__AVX2__)
    if (mode == MOE_Q4_IDOT && I % 32 == 0 && I <= 8192) {
        int nb = I / 32;
        int8_t *xi = (int8_t*)malloc((size_t)S * I);
        float  *xs = (float*)malloc((size_t)S * nb * sizeof(float));
        for (int s = 0; s < S; s++) {   /* per-row int8 quant, identical to the S=1 path */
            const float *xr = x + (int64_t)s * I;
            for (int b = 0; b < nb; b++) {
                const float *xb = xr + b * 32;
                float am = 0.f; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
                float sc = am / 127.f; if (sc < 1e-12f) sc = 1e-12f;
                xs[(int64_t)s * nb + b] = sc; float inv = 1.f / sc;
                for (int i = 0; i < 32; i++) xi[(int64_t)s * I + b * 32 + i] = (int8_t)lrintf(xb[i] * inv);
            }
        }
        const __m128i m4 = _mm_set1_epi8(0x0F);
        const __m256i b8 = _mm256_set1_epi8(8);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint8_t *w = packed + (int64_t)o * (I / 2);
            int8_t wq[8192];                                  /* the row's nibbles, unpacked once */
            for (int b = 0; b < nb; b++) {
                __m128i by = _mm_loadu_si128((const __m128i*)(w + b * 16));
                __m128i lo = _mm_and_si128(by, m4);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m4);
                __m256i nib = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
                _mm256_storeu_si256((__m256i*)(wq + b * 32), _mm256_sub_epi8(nib, b8));
            }
            for (int s = 0; s < S; s++) {
                float acc = 0.f;
                for (int b = 0; b < nb; b++) {
                    __m256i vacc = i8dot_block(_mm256_setzero_si256(),
                                               _mm256_loadu_si256((const __m256i*)(xi + (int64_t)s * I + b * 32)),
                                               _mm256_loadu_si256((const __m256i*)(wq + b * 32)));
                    __m128i l = _mm256_castsi256_si128(vacc), h = _mm256_extracti128_si256(vacc, 1);
                    __m128i s4 = _mm_add_epi32(l, h);
                    s4 = _mm_hadd_epi32(s4, s4); s4 = _mm_hadd_epi32(s4, s4);
                    acc += xs[(int64_t)s * nb + b] * (float)_mm_cvtsi128_si32(s4);
                }
                y[(int64_t)s * O + o] = acc * scale[o];
            }
        }
        free(xi); free(xs);
        return;
    }
#endif
#if defined(MOE_HAS_TILED)
    if (mode == MOE_Q4_F32 && !exact && I % 32 == 0) {
        moe_gemm_tiled(y, x, S, I, O, packed, moe_deq_q4, NULL, scale);
        return;
    }
#else
    if (mode == MOE_Q4_F32 && !exact && I % 2 == 0) {   /* same function as S=1: bit-identical */
        moe_gemm_lanes(y, x, S, I, O, packed, moe_rdeq_q4, NULL, scale);
        return;
    }
#endif
    for (int s = 0; s < S; s++)
        matmul_q4_k(y + (int64_t)s * O, x + (int64_t)s * I, packed, scale, I, O, mode, exact);
}

/* ---------- fp4 (e2m1) with per-32-block ue8m0 scales ----------
 *
 * DeepSeek-V4-Flash ships its routed experts in this format natively, so the
 * sabrewing container stores them VERBATIM: converting them to the int4 container
 * above would be a lossy re-grid, not a repack. Measured on real V4-Flash experts
 * (layer 0, w1/w2/w3), taking the fp4 weights as ground truth:
 *
 *     int4 per-row scale   17.0% relative error   (the int4 container's shape)
 *     int4 group-128       11.8%
 *     int4 group-32         9.7%                  (same scale granularity!)
 *     fp4 verbatim          0%
 *
 * The loss is not dynamic range — the per-row ue8m0 exponent spread is only ~1
 * power of 2. It is that e2m1's levels are NON-UNIFORM ({0,.5,1,1.5,2,3,4,6}),
 * so re-gridding them onto int4's uniform ladder quantizes twice. Keeping the
 * source format is both lossless and a pure byte repack at convert time.
 *
 * Layout matches the int4 container's nibble convention exactly — low nibble =
 * even column, high nibble = odd column — so only the value mapping differs:
 * int4 is (nibble - 8), fp4 is LUT[nibble] * 2^(es[block] - 127).
 *
 *   packed [O, I/2]  u8   two e2m1 codes per byte
 *   es     [O, I/32] u8   ue8m0 biased exponent, one per 32 input columns
 */
static const float moe_fp4_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

/* 2^(e-127) for a ue8m0 byte. e=0xFF is the format's NaN; it never appears in a
 * weight file, and mapping it to 0 keeps a corrupt file from poisoning the sum. */
static inline float moe_ue8m0(uint8_t e) {
    if (e == 0xFF) return 0.f;
    if (e == 0)    return 5.8774717541114375e-39f;  /* 2^-127: denormal, not (0<<23) */
    uint32_t u = (uint32_t)e << 23;                 /* exponent field, mantissa 0 */
    float f; memcpy(&f, &u, 4); return f;
}

#if !defined(MOE_HAS_TILED)
static void moe_rdeq_fp4(float *dst, const void *W, const void *aux, int64_t o, int I) {
    const uint8_t *p = (const uint8_t*)W + o * (I / 2);
    const uint8_t *e = (const uint8_t*)aux + o * (I / 32);
    for (int b = 0; b < I / 32; b++) {             /* 16 bytes = 32 columns = one scale */
        float bs = moe_ue8m0(e[b]);
        const uint8_t *pb = p + b * 16;
        float *d = dst + b * 32;
        for (int c = 0; c < 16; c++) {
            d[2 * c] = moe_fp4_lut[pb[c] & 0xF] * bs;
            d[2 * c + 1] = moe_fp4_lut[pb[c] >> 4] * bs;
        }
    }
}
#endif

/* y[O] = x[I] @ dequant(packed, es)^T. `exact` forces the double-accumulate
 * reference, which is the oracle contract the f32 path is compared against. */
static void matmul_fp4_k(float *y, const float *x, const uint8_t *packed, const uint8_t *es,
                         int I, int O, int exact) {
#if defined(MOE_USE_AVX512)
    if (!exact && I % 32 == 0) {
        const __m512 lut = _mm512_loadu_ps(moe_fp4_lut);
        #pragma omp parallel for schedule(static) if(O >= 512)
        for (int o = 0; o < O; o++) {
            const uint8_t *p = packed + (int64_t)o * (I / 2);
            const uint8_t *e = es + (int64_t)o * (I / 32);
            __m512 acc = _mm512_setzero_ps();
            const __m128i m0f = _mm_set1_epi8(0x0F);
            /* 16 bytes = 32 nibbles = 32 input columns = EXACTLY one scale block */
            for (int c = 0, b = 0; c + 16 <= I / 2; c += 16, b++) {
                __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
                __m128i lo = _mm_and_si128(by, m0f);                    /* even columns */
                __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m0f); /* odd columns  */
                __m128i il0 = _mm_unpacklo_epi8(lo, hi);                /* cols 2c..2c+15 */
                __m128i il1 = _mm_unpackhi_epi8(lo, hi);                /* cols 2c+16..2c+31 */
                /* scale the WEIGHT: LUT * 2^k is exact, so this is the true dequantized
                 * value and the batched path can reuse it across rows */
                __m512 bs = _mm512_set1_ps(moe_ue8m0(e[b]));
                __m512 f0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(il0), lut), bs);
                __m512 f1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(il1), lut), bs);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + 2 * c), f0, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + 2 * c + 16), f1, acc);
            }
            y[o] = _mm512_reduce_add_ps(acc);
        }
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (!exact && I % 32 == 0) {
        const __m128i lut8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        #pragma omp parallel for schedule(static) if(O >= 512)
        for (int o = 0; o < O; o++) {
            const uint8_t *p = packed + (int64_t)o * (I / 2);
            const uint8_t *e = es + (int64_t)o * (I / 32);
            __m256 acc = _mm256_setzero_ps();
            for (int c = 0, b = 0; c + 16 <= I / 2; c += 16, b++) {
                __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
                __m128i lo = _mm_shuffle_epi8(lut8, _mm_and_si128(by, m0f));
                __m128i hi = _mm_shuffle_epi8(lut8, _mm_and_si128(_mm_srli_epi16(by, 4), m0f));
                __m128i il0 = _mm_unpacklo_epi8(lo, hi);
                __m128i il1 = _mm_unpackhi_epi8(lo, hi);
                __m256 bs = _mm256_set1_ps(moe_ue8m0(e[b]) * 0.5f);
                __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il0)), bs);
                __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(il0, 8))), bs);
                __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il1)), bs);
                __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(il1, 8))), bs);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c),      f0, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 8),  f1, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 16), f2, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 24), f3, acc);
            }
            y[o] = moe_hsum256(acc);
        }
        return;
    }
#else
    if (!exact && I % 32 == 0) { moe_gemm_lanes(y, x, 1, I, O, packed, moe_rdeq_fp4, es, NULL); return; }
#endif
    /* portable double-accumulate reference */
    #pragma omp parallel for schedule(static) if(O >= 512)
    for (int o = 0; o < O; o++) {
        const uint8_t *p = packed + (int64_t)o * (I / 2);
        const uint8_t *e = es + (int64_t)o * (I / 32);
        double s = 0;
        for (int c = 0; c < I / 2; c++) {
            uint8_t b = p[c];
            double sc = moe_ue8m0(e[(2 * c) / 32]);
            s += ((double)x[2 * c] * moe_fp4_lut[b & 0xF]
                + (double)x[2 * c + 1] * moe_fp4_lut[b >> 4]) * sc;
        }
        y[o] = (float)s;
    }
}

#if defined(MOE_USE_AVX512)
/* fp4 rows -> f32 (LUT * 2^k, exact), the values matmul_fp4_k's FMAs consume. */
static void moe_deq_fp4(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    const __m512 lut = _mm512_loadu_ps(moe_fp4_lut);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        const uint8_t *e = (const uint8_t*)aux + (o + r) * (I / 32);
        float *d = dst + (int64_t)r * I;
        for (int c = 0, b = 0; c < I / 2; c += 16, b++) {
            __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(by, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m0f);
            __m512 bs = _mm512_set1_ps(moe_ue8m0(e[b]));
            _mm512_storeu_ps(d + 2 * c,      _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)), lut), bs));
            _mm512_storeu_ps(d + 2 * c + 16, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi)), lut), bs));
        }
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static void moe_deq_fp4(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    const __m128i lut8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        const uint8_t *e = (const uint8_t*)aux + (o + r) * (I / 32);
        float *d = dst + (int64_t)r * I;
        for (int c = 0, b = 0; c < I / 2; c += 16, b++) {
            __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_shuffle_epi8(lut8, _mm_and_si128(by, m0f));
            __m128i hi = _mm_shuffle_epi8(lut8, _mm_and_si128(_mm_srli_epi16(by, 4), m0f));
            __m128i il0 = _mm_unpacklo_epi8(lo, hi);
            __m128i il1 = _mm_unpackhi_epi8(lo, hi);
            __m256 bs = _mm256_set1_ps(moe_ue8m0(e[b]) * 0.5f);
            _mm256_storeu_ps(d + 2 * c,      _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il0)), bs));
            _mm256_storeu_ps(d + 2 * c + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(il0, 8))), bs));
            _mm256_storeu_ps(d + 2 * c + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il1)), bs));
            _mm256_storeu_ps(d + 2 * c + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(il1, 8))), bs));
        }
    }
}
#endif

/* Batched fp4: y[S,O] = x[S,I] @ dequant(...)^T, reading each weight row once for
 * all S activation rows — the group-by-expert lever, same contract as
 * matmul_q4_kb. Each (o,s) reduces in the same order as the S=1 kernel above, so
 * grouping changes bandwidth, not numerics. */
static void matmul_fp4_kb(float *y, const float *x, const uint8_t *packed, const uint8_t *es,
                          int S, int I, int O, int exact) {
#if defined(MOE_HAS_TILED)
    if (!exact && I % 32 == 0 && S > 1) {
        moe_gemm_tiled(y, x, S, I, O, packed, moe_deq_fp4, es, NULL);
        return;
    }
#else
    if (!exact && I % 32 == 0) { moe_gemm_lanes(y, x, S, I, O, packed, moe_rdeq_fp4, es, NULL); return; }
#endif
    for (int s = 0; s < S; s++)
        matmul_fp4_k(y + (int64_t)s * O, x + (int64_t)s * I, packed, es, I, O, exact);
}

/* y[O] = x[I] @ dequant(q)^T; q = signed int8 [O,I], per-row f32 scale[o] (given
 * as a SEPARATE pointer — laguna's embedded [int8 O*I][f32 O] buffer splits into
 * (q, q+I*O) at the wrapper). mode selects the activation contract, like q4:
 *   MOE_Q8_F32  — activations f32, AVX-512 cvtepi8->f32 FMA (laguna's default).
 *   MOE_Q8_IDOT — activations int8 per-32-block, VNNI dot (inkling's default). */
static void matmul_q8_k(float *y, const float *x, const int8_t *q, const float *scale,
                        int I, int O, int mode, int exact) {
#if defined(__AVX2__)
    if (mode == MOE_Q8_IDOT && I % 32 == 0 && I <= 8192) {
        int nb = I / 32;
        int8_t xi[8192]; float xs[256];
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b * 32;
            float am = 0.f; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float s = am / 127.f; if (s < 1e-12f) s = 1e-12f;
            xs[b] = s; float inv = 1.f / s;
            for (int i = 0; i < 32; i++) xi[b * 32 + i] = (int8_t)lrintf(xb[i] * inv);
        }
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const int8_t *w = q + (int64_t)o * I;
            float acc = 0.f;
            for (int b = 0; b < nb; b++) {
                __m256i vacc = i8dot_block(_mm256_setzero_si256(),
                                           _mm256_loadu_si256((const __m256i*)(xi + b * 32)),
                                           _mm256_loadu_si256((const __m256i*)(w + b * 32)));
                __m128i lo = _mm256_castsi256_si128(vacc), hi = _mm256_extracti128_si256(vacc, 1);
                __m128i s4 = _mm_add_epi32(lo, hi);
                s4 = _mm_hadd_epi32(s4, s4); s4 = _mm_hadd_epi32(s4, s4);
                acc += xs[b] * (float)_mm_cvtsi128_si32(s4);
            }
            y[o] = acc * scale[o];
        }
        return;
    }
#endif
#if defined(MOE_USE_AVX512)
    if (mode == MOE_Q8_F32 && !exact) {
        #pragma omp parallel for schedule(static) if(O >= 512)   /* single-row kernel: O is the whole work */
        for (int o = 0; o < O; o++) {
            const int8_t *w = q + (int64_t)o * I;
            __m512 acc = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= I; i += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + i),
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w + i)))), acc);
            float s = _mm512_reduce_add_ps(acc);
            for (; i < I; i++) s += x[i] * w[i];
            y[o] = s * scale[o];
        }
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (mode == MOE_Q8_F32 && !exact) {
        #pragma omp parallel for schedule(static) if(O >= 512)
        for (int o = 0; o < O; o++) {
            const int8_t *w = q + (int64_t)o * I;
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= I; i += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w + i)))), acc);
            float s = moe_hsum256(acc);
            for (; i < I; i++) s += x[i] * w[i];
            y[o] = s * scale[o];
        }
        return;
    }
#endif
#if !defined(MOE_HAS_TILED)
    if (mode == MOE_Q8_F32 && !exact) { moe_gemm_lanes(y, x, 1, I, O, q, moe_rdeq_q8, NULL, scale); return; }
#endif
    #pragma omp parallel for schedule(static) if(O >= 512)   /* single-row kernel: O is the whole work */
    for (int o = 0; o < O; o++) {
        const int8_t *w = q + (int64_t)o * I;
        double s = 0; for (int i = 0; i < I; i++) s += (double)x[i] * w[i];
        y[o] = (float)(s * scale[o]);
    }
}

/* ---------- planar int4 g64 (upstream colibri 2-way compatible) ----------
 *
 * Per-row blocks of 64 input columns (I % 64 == 0), 32 bytes per block:
 *   byte k (0..31) holds col b*64 + k in low nibble (& 0xF) and col b*64 + 32 + k
 *   in high nibble (>> 4), both encoded as (v + 8) for signed v in -8..7.
 *   scale[o * (I/64) + b]: one f32 scale per 64-col block.
 *
 * Planar layout eliminates the nibble-interleave shuffle on both AVX-512 FMA and
 * AVX2/VNNI IDOT (lo is cols 0..31 contiguous, hi is cols 32..63 contiguous). */
#if !defined(MOE_HAS_TILED)
static void moe_rdeq_q4g64(float *dst, const void *W, const void *aux, int64_t o, int I) {
    const int ng = I / 64;
    const uint8_t *p = (const uint8_t*)W + o * (I / 2);
    const float *sc = (const float*)aux + o * ng;
    for (int b = 0; b < ng; b++) {
        const uint8_t *pb = p + b * 32;
        float *d = dst + b * 64;
        float bs = sc[b];
        for (int k = 0; k < 32; k++) {
            d[k]      = (float)((int)(pb[k] & 0xF) - 8) * bs;
            d[k + 32] = (float)((int)(pb[k] >> 4)  - 8) * bs;
        }
    }
}
#endif

#if defined(MOE_USE_AVX512)
/* S=1 planar int4-g64 (MOE_Q4_F32) GEMV over [o0, o1): single prefetch stream, bit-identical. */
static void moe_q4g64_gemv_range(float *y, const float *x, const uint8_t *packed, const float *scale,
                                 int I, int o0, int o1) {
    const int ng = I / 64;
    const int64_t rb = I / 2;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512 v8 = _mm512_set1_ps(8.f);
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = packed + (int64_t)o * rb;
        const float *sc = scale + (int64_t)o * ng;
        __m512 acc = _mm512_setzero_ps();
        for (int b = 0; b < ng; b++) {
            __m128i b0 = _mm_loadu_si128((const __m128i*)(p + b * 32));
            __m128i b1 = _mm_loadu_si128((const __m128i*)(p + b * 32 + 16));
            __m512 bs  = _mm512_set1_ps(sc[b]);
            __m512 f0  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b0, m0f))), v8), bs);
            __m512 f1  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b1, m0f))), v8), bs);
            __m512 f2  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b0, 4), m0f))), v8), bs);
            __m512 f3  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b1, 4), m0f))), v8), bs);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + b * 64),      f0, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + b * 64 + 16), f1, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + b * 64 + 32), f2, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + b * 64 + 48), f3, acc);
        }
        y[o] = _mm512_reduce_add_ps(acc);
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static void moe_q4g64_gemv_range(float *y, const float *x, const uint8_t *packed, const float *scale,
                                 int I, int o0, int o1) {
    const int ng = I / 64;
    const int64_t rb = I / 2;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256 v8 = _mm256_set1_ps(8.f);
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = packed + (int64_t)o * rb;
        const float *sc = scale + (int64_t)o * ng;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < ng; b++) {
            __m128i b0 = _mm_loadu_si128((const __m128i*)(p + b * 32));
            __m128i b1 = _mm_loadu_si128((const __m128i*)(p + b * 32 + 16));
            __m128i lo0 = _mm_and_si128(b0, m0f), lo1 = _mm_and_si128(b1, m0f);
            __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), m0f);
            __m128i hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), m0f);
            __m256 bs = _mm256_set1_ps(sc[b]);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 64),      _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), v8), bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 64 + 8),  _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), v8), bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 64 + 16), _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), v8), bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 64 + 24), _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), v8), bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 64 + 32), _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), v8), bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 64 + 40), _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), v8), bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 64 + 48), _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), v8), bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 64 + 56), _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), v8), bs), acc);
        }
        y[o] = moe_hsum256(acc);
    }
}
#endif

static void matmul_q4g64_k(float *y, const float *x, const uint8_t *packed, const float *scale,
                           int I, int O, int mode, int exact) {
    const int ng = I / 64;
#if defined(__AVX2__)
    if (mode == MOE_Q4_IDOT && I % 64 == 0 && I <= 8192) {
        int nb = I / 32;
        int8_t xi[8192]; float xs[256];
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b * 32;
            float am = 0.f; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float s = am / 127.f; if (s < 1e-12f) s = 1e-12f;
            xs[b] = s; float inv = 1.f / s;
            for (int i = 0; i < 32; i++) xi[b * 32 + i] = (int8_t)lrintf(xb[i] * inv);
        }
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        const __m256i b8 = _mm256_set1_epi8(8);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint8_t *w = packed + (int64_t)o * (I / 2);
            const float *sc = scale + (int64_t)o * ng;
            float acc = 0.f;
            for (int b = 0; b < ng; b++) {
                __m256i by = _mm256_loadu_si256((const __m256i*)(w + b * 32));
                __m256i lo = _mm256_sub_epi8(_mm256_and_si256(by, m4), b8);
                __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(by, 4), m4), b8);
                __m256i v0 = i8dot_block(_mm256_setzero_si256(),
                                         _mm256_loadu_si256((const __m256i*)(xi + b * 64)), lo);
                __m256i v1 = i8dot_block(_mm256_setzero_si256(),
                                         _mm256_loadu_si256((const __m256i*)(xi + b * 64 + 32)), hi);
                __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1));
                s0 = _mm_hadd_epi32(s0, s0); s0 = _mm_hadd_epi32(s0, s0);
                __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1));
                s1 = _mm_hadd_epi32(s1, s1); s1 = _mm_hadd_epi32(s1, s1);
                acc += (xs[2 * b] * (float)_mm_cvtsi128_si32(s0)
                      + xs[2 * b + 1] * (float)_mm_cvtsi128_si32(s1)) * sc[b];
            }
            y[o] = acc;
        }
        return;
    }
#endif
#if defined(MOE_HAS_TILED)
    if (mode == MOE_Q4_F32 && !exact && I % 64 == 0) {
        int nt = (O + MOE_TO - 1) / MOE_TO;
        #pragma omp parallel for schedule(static) if(O >= 512)
        for (int t = 0; t < nt; t++) {
            int o0 = t * MOE_TO, o1 = o0 + MOE_TO < O ? o0 + MOE_TO : O;
            moe_q4g64_gemv_range(y, x, packed, scale, I, o0, o1);
        }
        return;
    }
#else
    if (mode == MOE_Q4_F32 && !exact && I % 64 == 0) {
        moe_gemm_lanes(y, x, 1, I, O, packed, moe_rdeq_q4g64, scale, NULL);
        return;
    }
#endif
    #pragma omp parallel for schedule(static) if(O >= 512)
    for (int o = 0; o < O; o++) {
        const uint8_t *p = packed + (int64_t)o * (I / 2);
        const float *sc = scale + (int64_t)o * ng;
        double s = 0;
        for (int b = 0; b < ng; b++) {
            const uint8_t *pb = p + b * 32;
            double sb = 0;
            for (int k = 0; k < 32; k++) {
                uint8_t by = pb[k];
                sb += (double)x[b * 64 + k]      * ((int)(by & 0xF) - 8)
                    + (double)x[b * 64 + 32 + k] * ((int)(by >> 4)  - 8);
            }
            s += sb * (double)sc[b];
        }
        y[o] = (float)s;
    }
}

#if defined(MOE_USE_AVX512)
static void moe_deq_q4g64(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    const int ng = I / 64;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512 v8 = _mm512_set1_ps(8.f);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        const float *sc = (const float*)aux + (o + r) * ng;
        float *d = dst + (int64_t)r * I;
        for (int b = 0; b < ng; b++) {
            __m128i b0 = _mm_loadu_si128((const __m128i*)(p + b * 32));
            __m128i b1 = _mm_loadu_si128((const __m128i*)(p + b * 32 + 16));
            __m512 bs  = _mm512_set1_ps(sc[b]);
            _mm512_storeu_ps(d + b * 64,      _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b0, m0f))), v8), bs));
            _mm512_storeu_ps(d + b * 64 + 16, _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b1, m0f))), v8), bs));
            _mm512_storeu_ps(d + b * 64 + 32, _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b0, 4), m0f))), v8), bs));
            _mm512_storeu_ps(d + b * 64 + 48, _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b1, 4), m0f))), v8), bs));
        }
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static void moe_deq_q4g64(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    const int ng = I / 64;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256 v8 = _mm256_set1_ps(8.f);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        const float *sc = (const float*)aux + (o + r) * ng;
        float *d = dst + (int64_t)r * I;
        for (int b = 0; b < ng; b++) {
            __m128i b0 = _mm_loadu_si128((const __m128i*)(p + b * 32));
            __m128i b1 = _mm_loadu_si128((const __m128i*)(p + b * 32 + 16));
            __m128i lo0 = _mm_and_si128(b0, m0f), lo1 = _mm_and_si128(b1, m0f);
            __m128i hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), m0f);
            __m128i hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), m0f);
            __m256 bs = _mm256_set1_ps(sc[b]);
            _mm256_storeu_ps(d + b * 64,      _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo0)), v8), bs));
            _mm256_storeu_ps(d + b * 64 + 8,  _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo0, 8))), v8), bs));
            _mm256_storeu_ps(d + b * 64 + 16, _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo1)), v8), bs));
            _mm256_storeu_ps(d + b * 64 + 24, _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo1, 8))), v8), bs));
            _mm256_storeu_ps(d + b * 64 + 32, _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi0)), v8), bs));
            _mm256_storeu_ps(d + b * 64 + 40, _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi0, 8))), v8), bs));
            _mm256_storeu_ps(d + b * 64 + 48, _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi1)), v8), bs));
            _mm256_storeu_ps(d + b * 64 + 56, _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi1, 8))), v8), bs));
        }
    }
}
#endif

static void matmul_q4g64_kb(float *y, const float *x, const uint8_t *packed, const float *scale,
                            int S, int I, int O, int mode, int exact) {
    if (S == 1) { matmul_q4g64_k(y, x, packed, scale, I, O, mode, exact); return; }
#if defined(__AVX2__)
    if (mode == MOE_Q4_IDOT && I % 64 == 0 && I <= 8192) {
        const int ng = I / 64, nb = I / 32;
        int8_t *xi = (int8_t*)malloc((size_t)S * I);
        float  *xs = (float*)malloc((size_t)S * nb * sizeof(float));
        for (int s = 0; s < S; s++) {
            const float *xr = x + (int64_t)s * I;
            for (int b = 0; b < nb; b++) {
                const float *xb = xr + b * 32;
                float am = 0.f; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
                float sc = am / 127.f; if (sc < 1e-12f) sc = 1e-12f;
                xs[(int64_t)s * nb + b] = sc; float inv = 1.f / sc;
                for (int i = 0; i < 32; i++) xi[(int64_t)s * I + b * 32 + i] = (int8_t)lrintf(xb[i] * inv);
            }
        }
        const __m256i m4 = _mm256_set1_epi8(0x0F);
        const __m256i b8 = _mm256_set1_epi8(8);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint8_t *w = packed + (int64_t)o * (I / 2);
            const float *sc = scale + (int64_t)o * ng;
            int8_t wq[8192];
            for (int b = 0; b < ng; b++) {
                __m256i by = _mm256_loadu_si256((const __m256i*)(w + b * 32));
                _mm256_storeu_si256((__m256i*)(wq + b * 64),      _mm256_sub_epi8(_mm256_and_si256(by, m4), b8));
                _mm256_storeu_si256((__m256i*)(wq + b * 64 + 32), _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(by, 4), m4), b8));
            }
            for (int s = 0; s < S; s++) {
                float acc = 0.f;
                for (int b = 0; b < ng; b++) {
                    __m256i v0 = i8dot_block(_mm256_setzero_si256(),
                                             _mm256_loadu_si256((const __m256i*)(xi + (int64_t)s * I + b * 64)),
                                             _mm256_loadu_si256((const __m256i*)(wq + b * 64)));
                    __m256i v1 = i8dot_block(_mm256_setzero_si256(),
                                             _mm256_loadu_si256((const __m256i*)(xi + (int64_t)s * I + b * 64 + 32)),
                                             _mm256_loadu_si256((const __m256i*)(wq + b * 64 + 32)));
                    __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1));
                    s0 = _mm_hadd_epi32(s0, s0); s0 = _mm_hadd_epi32(s0, s0);
                    __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1));
                    s1 = _mm_hadd_epi32(s1, s1); s1 = _mm_hadd_epi32(s1, s1);
                    acc += (xs[(int64_t)s * nb + 2 * b] * (float)_mm_cvtsi128_si32(s0)
                          + xs[(int64_t)s * nb + 2 * b + 1] * (float)_mm_cvtsi128_si32(s1)) * sc[b];
                }
                y[(int64_t)s * O + o] = acc;
            }
        }
        free(xi); free(xs);
        return;
    }
#endif
#if defined(MOE_HAS_TILED)
    if (mode == MOE_Q4_F32 && !exact && I % 64 == 0) {
        moe_gemm_tiled(y, x, S, I, O, packed, moe_deq_q4g64, scale, NULL);
        return;
    }
#else
    if (mode == MOE_Q4_F32 && !exact && I % 64 == 0) {
        moe_gemm_lanes(y, x, S, I, O, packed, moe_rdeq_q4g64, scale, NULL);
        return;
    }
#endif
    for (int s = 0; s < S; s++)
        matmul_q4g64_k(y + (int64_t)s * O, x + (int64_t)s * I, packed, scale, I, O, mode, exact);
}

/* ---------- OCP FP8 E4M3FN decode, native NVFP4, and native MXFP8 ----------
 *
 * Official thinkingmachines/Inkling-2 checkpoints ship layers 0..19 in NVFP4 and
 * layers 20..23 in MXFP8. Reading them directly avoids a lossy re-quantization
 * pass and lets `./inkling2` run official HF snapshots with zero conversion.
 *
 *   NVFP4  packed [O, I/2] U8 (e2m1, low=even, high=odd), sc [O, I/16] F8_E4M3,
 *          per-matrix scalar alpha = amax[e] / outer_scale_denominator.
 *   MXFP8  w [O, I] F8_E4M3, es [O, I/32] U8 (ue8m0). */
static const float moe_e4m3_lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f,
};

static inline float moe_e4m3(uint8_t b) { return moe_e4m3_lut[b]; }

typedef struct { const uint8_t *sc; float alpha; } moe_nvfp4_aux;

#if defined(MOE_USE_AVX512)
/* S=1 NVFP4 GEMV over output rows [o0, o1): single prefetch stream, bit-identical to tiled. */
static void moe_nvfp4_gemv_range(float *y, const float *x, const uint8_t *packed, const uint8_t *sc,
                                 float alpha, int I, int o0, int o1) {
    const __m512 lut = _mm512_loadu_ps(moe_fp4_lut);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const int64_t rb = I / 2, sb = I / 16;
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = packed + (int64_t)o * rb;
        const uint8_t *s = sc + (int64_t)o * sb;
        __m512 acc = _mm512_setzero_ps();
        for (int c = 0, b = 0; c + 16 <= I / 2; c += 16, b += 2) {
            __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(by, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m0f);
            __m512 bs0 = _mm512_set1_ps(moe_e4m3_lut[s[b]]     * alpha);
            __m512 bs1 = _mm512_set1_ps(moe_e4m3_lut[s[b + 1]] * alpha);
            __m512 f0  = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)), lut), bs0);
            __m512 f1  = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi)), lut), bs1);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + 2 * c),      f0, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + 2 * c + 16), f1, acc);
        }
        y[o] = _mm512_reduce_add_ps(acc);
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static void moe_nvfp4_gemv_range(float *y, const float *x, const uint8_t *packed, const uint8_t *sc,
                                 float alpha, int I, int o0, int o1) {
    const __m128i lut8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const float halpha = alpha * 0.5f;
    const int64_t rb = I / 2, sb = I / 16;
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = packed + (int64_t)o * rb;
        const uint8_t *s = sc + (int64_t)o * sb;
        __m256 acc = _mm256_setzero_ps();
        for (int c = 0, b = 0; c + 16 <= I / 2; c += 16, b += 2) {
            __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_shuffle_epi8(lut8, _mm_and_si128(by, m0f));
            __m128i hi = _mm_shuffle_epi8(lut8, _mm_and_si128(_mm_srli_epi16(by, 4), m0f));
            __m128i il0 = _mm_unpacklo_epi8(lo, hi);
            __m128i il1 = _mm_unpackhi_epi8(lo, hi);
            __m256 bs0 = _mm256_set1_ps(moe_e4m3_lut[s[b]]     * halpha);
            __m256 bs1 = _mm256_set1_ps(moe_e4m3_lut[s[b + 1]] * halpha);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c),      _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il0)), bs0), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 8),  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(il0, 8))), bs0), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il1)), bs1), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + 2 * c + 24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(il1, 8))), bs1), acc);
        }
        y[o] = moe_hsum256(acc);
    }
}
#endif

#if !defined(MOE_HAS_TILED)
static void moe_rdeq_nvfp4(float *dst, const void *W, const void *aux, int64_t o, int I) {
    const moe_nvfp4_aux *a = (const moe_nvfp4_aux*)aux;
    const uint8_t *p = (const uint8_t*)W + o * (I / 2);
    const uint8_t *s = a->sc + o * (I / 16);
    const float alpha = a->alpha;
    for (int b = 0; b < I / 16; b++) {
        float bs = moe_e4m3(s[b]) * alpha;
        const uint8_t *pb = p + b * 8;
        float *d = dst + b * 16;
        for (int c = 0; c < 8; c++) {
            d[2 * c]     = moe_fp4_lut[pb[c] & 0xF] * bs;
            d[2 * c + 1] = moe_fp4_lut[pb[c] >> 4]  * bs;
        }
    }
}
#endif

static void matmul_nvfp4_k(float *y, const float *x, const uint8_t *packed, const uint8_t *sc,
                           float alpha, int I, int O, int exact) {
#if defined(MOE_HAS_TILED)
    if (!exact && I % 32 == 0) {
        int nt = (O + MOE_TO - 1) / MOE_TO;
        #pragma omp parallel for schedule(static) if(O >= 512)
        for (int t = 0; t < nt; t++) {
            int o0 = t * MOE_TO, o1 = o0 + MOE_TO < O ? o0 + MOE_TO : O;
            moe_nvfp4_gemv_range(y, x, packed, sc, alpha, I, o0, o1);
        }
        return;
    }
#else
    if (!exact && I % 16 == 0) {
        moe_nvfp4_aux aux = { sc, alpha };
        moe_gemm_lanes(y, x, 1, I, O, packed, moe_rdeq_nvfp4, &aux, NULL);
        return;
    }
#endif
    #pragma omp parallel for schedule(static) if(O >= 512)
    for (int o = 0; o < O; o++) {
        const uint8_t *p = packed + (int64_t)o * (I / 2);
        const uint8_t *s = sc + (int64_t)o * (I / 16);
        double acc = 0;
        for (int c = 0; c < I / 2; c++) {
            uint8_t by = p[c];
            double bs = (double)moe_e4m3(s[(2 * c) / 16]) * (double)alpha;
            acc += ((double)x[2 * c] * moe_fp4_lut[by & 0xF]
                  + (double)x[2 * c + 1] * moe_fp4_lut[by >> 4]) * bs;
        }
        y[o] = (float)acc;
    }
}

#if defined(MOE_USE_AVX512)
static void moe_deq_nvfp4(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    const moe_nvfp4_aux *a = (const moe_nvfp4_aux*)aux;
    const __m512 lut = _mm512_loadu_ps(moe_fp4_lut);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const float alpha = a->alpha;
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        const uint8_t *s = a->sc + (o + r) * (I / 16);
        float *d = dst + (int64_t)r * I;
        for (int c = 0, b = 0; c < I / 2; c += 16, b += 2) {
            __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(by, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m0f);
            __m512 bs0 = _mm512_set1_ps(moe_e4m3(s[b])     * alpha);
            __m512 bs1 = _mm512_set1_ps(moe_e4m3(s[b + 1]) * alpha);
            _mm512_storeu_ps(d + 2 * c,      _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)), lut), bs0));
            _mm512_storeu_ps(d + 2 * c + 16, _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi)), lut), bs1));
        }
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static void moe_deq_nvfp4(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    const moe_nvfp4_aux *a = (const moe_nvfp4_aux*)aux;
    const __m128i lut8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const float halpha = a->alpha * 0.5f;
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        const uint8_t *s = a->sc + (o + r) * (I / 16);
        float *d = dst + (int64_t)r * I;
        for (int c = 0, b = 0; c < I / 2; c += 16, b += 2) {
            __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_shuffle_epi8(lut8, _mm_and_si128(by, m0f));
            __m128i hi = _mm_shuffle_epi8(lut8, _mm_and_si128(_mm_srli_epi16(by, 4), m0f));
            __m128i il0 = _mm_unpacklo_epi8(lo, hi);
            __m128i il1 = _mm_unpackhi_epi8(lo, hi);
            __m256 bs0 = _mm256_set1_ps(moe_e4m3_lut[s[b]]     * halpha);
            __m256 bs1 = _mm256_set1_ps(moe_e4m3_lut[s[b + 1]] * halpha);
            _mm256_storeu_ps(d + 2 * c,      _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il0)), bs0));
            _mm256_storeu_ps(d + 2 * c + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(il0, 8))), bs0));
            _mm256_storeu_ps(d + 2 * c + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il1)), bs1));
            _mm256_storeu_ps(d + 2 * c + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(il1, 8))), bs1));
        }
    }
}
#endif

static void matmul_nvfp4_kb(float *y, const float *x, const uint8_t *packed, const uint8_t *sc,
                            float alpha, int S, int I, int O, int exact) {
#if defined(MOE_HAS_TILED)
    if (!exact && I % 32 == 0 && S > 1) {
        moe_nvfp4_aux aux = { sc, alpha };
        moe_gemm_tiled(y, x, S, I, O, packed, moe_deq_nvfp4, &aux, NULL);
        return;
    }
#else
    if (!exact && I % 16 == 0) {
        moe_nvfp4_aux aux = { sc, alpha };
        moe_gemm_lanes(y, x, S, I, O, packed, moe_rdeq_nvfp4, &aux, NULL);
        return;
    }
#endif
    for (int s = 0; s < S; s++)
        matmul_nvfp4_k(y + (int64_t)s * O, x + (int64_t)s * I, packed, sc, alpha, I, O, exact);
}

/* MXFP8: w [O, I] F8_E4M3 + es [O, I/32] U8 (ue8m0). */
#if defined(MOE_USE_AVX512)
/* Branchless 16-lane OCP FP8 E4M3FN -> f32; bit-identical to moe_e4m3() for all 256 byte values. */
static inline __m512 moe_e4m3_avx512(__m128i raw) {
    __m512i b   = _mm512_cvtepu8_epi32(raw);
    __m512i u   = _mm512_and_si512(b, _mm512_set1_epi32(0x7F));
    __m512i sgn = _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0x80)), 24);
    __m512i nrm = _mm512_add_epi32(_mm512_slli_epi32(u, 20), _mm512_set1_epi32(120 << 23));
    __m512  sub = _mm512_mul_ps(_mm512_cvtepi32_ps(u), _mm512_set1_ps(1.f / 512.f));
    __mmask16 k_sub = _mm512_cmplt_epu32_mask(u, _mm512_set1_epi32(8));
    __mmask16 k_nan = _mm512_cmpeq_epi32_mask(u, _mm512_set1_epi32(0x7F));
    __m512  mag = _mm512_mask_blend_ps(k_sub, _mm512_castsi512_ps(nrm), sub);
    __m512  val = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(mag), sgn));
    return _mm512_mask_blend_ps(k_nan, val, _mm512_setzero_ps());
}

static void moe_deq_mxfp8(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * I;
        const uint8_t *e = (const uint8_t*)aux + (o + r) * (I / 32);
        float *d = dst + (int64_t)r * I;
        for (int b = 0; b < I / 32; b++) {
            __m512 bs = _mm512_set1_ps(moe_ue8m0(e[b]));
            _mm512_storeu_ps(d + b * 32,      _mm512_mul_ps(moe_e4m3_avx512(_mm_loadu_si128((const __m128i*)(p + b * 32))), bs));
            _mm512_storeu_ps(d + b * 32 + 16, _mm512_mul_ps(moe_e4m3_avx512(_mm_loadu_si128((const __m128i*)(p + b * 32 + 16))), bs));
        }
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
/* Branchless 8-lane OCP FP8 E4M3FN -> f32; bit-identical to moe_e4m3() for all 256 byte values. */
static inline __m256 moe_e4m3_avx2(__m128i raw8) {
    __m256i b   = _mm256_cvtepu8_epi32(raw8);
    __m256i u   = _mm256_and_si256(b, _mm256_set1_epi32(0x7F));
    __m256i sgn = _mm256_slli_epi32(_mm256_and_si256(b, _mm256_set1_epi32(0x80)), 24);
    __m256i nrm = _mm256_add_epi32(_mm256_slli_epi32(u, 20), _mm256_set1_epi32(120 << 23));
    __m256  sub = _mm256_mul_ps(_mm256_cvtepi32_ps(u), _mm256_set1_ps(1.f / 512.f));
    __m256  m_sub = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(8), u));
    __m256  m_nan = _mm256_castsi256_ps(_mm256_cmpeq_epi32(u, _mm256_set1_epi32(0x7F)));
    __m256  mag = _mm256_blendv_ps(_mm256_castsi256_ps(nrm), sub, m_sub);
    __m256  val = _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn));
    return _mm256_andnot_ps(m_nan, val);
}

static void moe_deq_mxfp8(float *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * I;
        const uint8_t *e = (const uint8_t*)aux + (o + r) * (I / 32);
        float *d = dst + (int64_t)r * I;
        for (int b = 0; b < I / 32; b++) {
            __m256 bs = _mm256_set1_ps(moe_ue8m0(e[b]));
            _mm256_storeu_ps(d + b * 32,      _mm256_mul_ps(moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)(p + b * 32))),      bs));
            _mm256_storeu_ps(d + b * 32 + 8,  _mm256_mul_ps(moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)(p + b * 32 + 8))),  bs));
            _mm256_storeu_ps(d + b * 32 + 16, _mm256_mul_ps(moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)(p + b * 32 + 16))), bs));
            _mm256_storeu_ps(d + b * 32 + 24, _mm256_mul_ps(moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)(p + b * 32 + 24))), bs));
        }
    }
}
#else
static void moe_rdeq_mxfp8(float *dst, const void *W, const void *aux, int64_t o, int I) {
    const uint8_t *p = (const uint8_t*)W + o * I;
    const uint8_t *e = (const uint8_t*)aux + o * (I / 32);
    for (int b = 0; b < I / 32; b++) {
        float bs = moe_ue8m0(e[b]);
        const uint8_t *pb = p + b * 32;
        float *d = dst + b * 32;
        for (int i = 0; i < 32; i++) d[i] = moe_e4m3(pb[i]) * bs;
    }
}
#endif

#if defined(MOE_USE_AVX512)
/* S=1 MXFP8 GEMV over output rows [o0, o1): single prefetch stream, bit-identical to tiled. */
static void moe_mxfp8_gemv_range(float *y, const float *x, const uint8_t *w, const uint8_t *es,
                                 int I, int o0, int o1) {
    const int64_t eb = I / 32;
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = w + (int64_t)o * I;
        const uint8_t *e = es + (int64_t)o * eb;
        __m512 acc = _mm512_setzero_ps();
        for (int b = 0; b < I / 32; b++) {
            __m512 bs = _mm512_set1_ps(moe_ue8m0(e[b]));
            __m512 f0 = _mm512_mul_ps(moe_e4m3_avx512(_mm_loadu_si128((const __m128i*)(p + b * 32))), bs);
            __m512 f1 = _mm512_mul_ps(moe_e4m3_avx512(_mm_loadu_si128((const __m128i*)(p + b * 32 + 16))), bs);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + b * 32),      f0, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + b * 32 + 16), f1, acc);
        }
        y[o] = _mm512_reduce_add_ps(acc);
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static void moe_mxfp8_gemv_range(float *y, const float *x, const uint8_t *w, const uint8_t *es,
                                 int I, int o0, int o1) {
    const int64_t eb = I / 32;
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = w + (int64_t)o * I;
        const uint8_t *e = es + (int64_t)o * eb;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < I / 32; b++) {
            __m256 bs = _mm256_set1_ps(moe_ue8m0(e[b]));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 32),      _mm256_mul_ps(moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)(p + b * 32))),      bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 32 + 8),  _mm256_mul_ps(moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)(p + b * 32 + 8))),  bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 32 + 16), _mm256_mul_ps(moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)(p + b * 32 + 16))), bs), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + b * 32 + 24), _mm256_mul_ps(moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)(p + b * 32 + 24))), bs), acc);
        }
        y[o] = moe_hsum256(acc);
    }
}
#endif

static void matmul_mxfp8_k(float *y, const float *x, const uint8_t *w, const uint8_t *es,
                           int I, int O, int exact) {
#if defined(MOE_HAS_TILED)
    if (!exact && I % 32 == 0) {
        int nt = (O + MOE_TO - 1) / MOE_TO;
        #pragma omp parallel for schedule(static) if(O >= 512)
        for (int t = 0; t < nt; t++) {
            int o0 = t * MOE_TO, o1 = o0 + MOE_TO < O ? o0 + MOE_TO : O;
            moe_mxfp8_gemv_range(y, x, w, es, I, o0, o1);
        }
        return;
    }
#else
    if (!exact && I % 32 == 0) {
        moe_gemm_lanes(y, x, 1, I, O, w, moe_rdeq_mxfp8, es, NULL);
        return;
    }
#endif
    #pragma omp parallel for schedule(static) if(O >= 512)
    for (int o = 0; o < O; o++) {
        const uint8_t *p = w + (int64_t)o * I;
        const uint8_t *e = es + (int64_t)o * (I / 32);
        double acc = 0;
        for (int b = 0; b < I / 32; b++) {
            double bs = moe_ue8m0(e[b]);
            double sb = 0;
            for (int i = 0; i < 32; i++) sb += (double)x[b * 32 + i] * moe_e4m3(p[b * 32 + i]);
            acc += sb * bs;
        }
        y[o] = (float)acc;
    }
}

static void matmul_mxfp8_kb(float *y, const float *x, const uint8_t *w, const uint8_t *es,
                            int S, int I, int O, int exact) {
#if defined(MOE_HAS_TILED)
    if (!exact && I % 32 == 0 && S > 1) {
        moe_gemm_tiled(y, x, S, I, O, w, moe_deq_mxfp8, es, NULL);
        return;
    }
#else
    if (!exact && I % 32 == 0) {
        moe_gemm_lanes(y, x, S, I, O, w, moe_rdeq_mxfp8, es, NULL);
        return;
    }
#endif
    for (int s = 0; s < S; s++)
        matmul_mxfp8_k(y + (int64_t)s * O, x + (int64_t)s * I, w, es, I, O, exact);
}

#if defined(MOE_HAS_BF16)
/* Register-fused quant -> bf16 expanders for moe_gemm_bf16_tiled_st (zero f32 temp buffer). */
static void moe_deq_q4_bf16(uint16_t *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    (void)aux;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512 v8 = _mm512_set1_ps(8.f);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        uint16_t *d = dst + (int64_t)r * I;
        for (int c = 0; c < I / 2; c += 16) {
            __m128i b  = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(b, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
            __m512 f0  = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi))), v8);
            __m512 f1  = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi))), v8);
            _mm512_storeu_si512(d + 2 * c, (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
        }
    }
}

static void moe_deq_q4g64_bf16(uint16_t *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    const int ng = I / 64;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512 v8 = _mm512_set1_ps(8.f);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        const float *sc = (const float*)aux + (o + r) * ng;
        uint16_t *d = dst + (int64_t)r * I;
        for (int b = 0; b < ng; b++) {
            __m128i b0 = _mm_loadu_si128((const __m128i*)(p + b * 32));
            __m128i b1 = _mm_loadu_si128((const __m128i*)(p + b * 32 + 16));
            __m512 bs  = _mm512_set1_ps(sc[b]);
            __m512 f0  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b0, m0f))), v8), bs);
            __m512 f1  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(b1, m0f))), v8), bs);
            __m512 f2  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b0, 4), m0f))), v8), bs);
            __m512 f3  = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b1, 4), m0f))), v8), bs);
            _mm512_storeu_si512(d + b * 64,      (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
            _mm512_storeu_si512(d + b * 64 + 32, (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
        }
    }
}

static void moe_deq_nvfp4_bf16(uint16_t *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    const moe_nvfp4_aux *a = (const moe_nvfp4_aux*)aux;
    const __m512 lut = _mm512_mul_ps(_mm512_loadu_ps(moe_fp4_lut), _mm512_set1_ps(a->alpha));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * (I / 2);
        const uint8_t *s = a->sc + (o + r) * (I / 16);
        uint16_t *d = dst + (int64_t)r * I;
        for (int c = 0, b = 0; c < I / 2; c += 16, b += 2) {
            __m128i by = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(by, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(by, 4), m0f);
            __m512 bs0 = _mm512_set1_ps(moe_e4m3_lut[s[b]]);
            __m512 bs1 = _mm512_set1_ps(moe_e4m3_lut[s[b + 1]]);
            __m512 f0  = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)), lut), bs0);
            __m512 f1  = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi)), lut), bs1);
            _mm512_storeu_si512(d + 2 * c, (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
        }
    }
}

static void moe_deq_mxfp8_bf16(uint16_t *dst, const void *W, const void *aux, int64_t o, int n, int I) {
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t*)W + (o + r) * I;
        const uint8_t *e = (const uint8_t*)aux + (o + r) * (I / 32);
        uint16_t *d = dst + (int64_t)r * I;
        for (int b = 0; b < I / 32; b++) {
            __m512 bs = _mm512_set1_ps(moe_ue8m0(e[b]));
            __m512 f0 = _mm512_mul_ps(moe_e4m3_avx512(_mm_loadu_si128((const __m128i*)(p + b * 32))), bs);
            __m512 f1 = _mm512_mul_ps(moe_e4m3_avx512(_mm_loadu_si128((const __m128i*)(p + b * 32 + 16))), bs);
            _mm512_storeu_si512(d + b * 32, (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
        }
    }
}
#endif

#if defined(MOE_HAS_VNNI)
/* Unpack interleaved int4 nibbles [0..15] to contiguous uint8 bytes for vpdpbusd (I % 32 == 0). */
static void moe_deq_q4_u8(uint8_t *dst, const uint8_t *packed, int64_t o, int n, int I) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = packed + (o + r) * (I / 2);
        uint8_t *d = dst + (int64_t)r * I;
        for (int c = 0; c < I / 2; c += 16) {
            __m128i b  = _mm_loadu_si128((const __m128i*)(p + c));
            __m128i lo = _mm_and_si128(b, m0f);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
            _mm_storeu_si128((__m128i*)(d + 2 * c),      _mm_unpacklo_epi8(lo, hi));
            _mm_storeu_si128((__m128i*)(d + 2 * c + 16), _mm_unpackhi_epi8(lo, hi));
        }
    }
}

/* Single-threaded vpdpbusd int4 GEMM for callers inside an OpenMP parallel region
 * (I % MOE_VNNI_KALIGN == 0: 64 on AVX-512 VNNI, 32 on 256-bit AVX-VNNI).
 * xi/xsc/xsum come from moe_quant_x_i8_rows(); wu is a scratch buffer of MOE_TO * I bytes. */
static void moe_gemm_vnni_q4_tiled_st(float *y, const int8_t *xi, const float *xsc, const int32_t *xsum,
                                      int S, int I, int O, const uint8_t *packed, const float *scale,
                                      uint8_t *wu) {
    int nt = (O + MOE_TO - 1) / MOE_TO;
    int ch = S <= 256 ? S : 128;
    for (int s0 = 0; s0 < S; s0 += ch) {
        int sn = S - s0 < ch ? S - s0 : ch;
        for (int t = 0; t < nt; t++) {
            int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
            moe_deq_q4_u8(wu, packed, o, mo, I);
            moe_tile_vnni_u8s8(y + (int64_t)s0 * O + o, O, xi + (int64_t)s0 * I, I,
                               xsc + s0, xsum + s0, sn, I, wu, I, mo, scale ? scale + o : NULL);
        }
    }
}

#if !defined(MOE_HAS_BF16) && !defined(MOE_USE_AVX512)
/* Single-threaded 256-bit vpdpbusd GEMM for non-Q4 quantized weights on AVX-VNNI CPUs
 * lacking AVX-512 BF16: dequantizes each 4-row tile via deq_f32 into wf, quantizes per-row
 * to shifted uint8 [1..255] (wbias = 128) in wu once per S-chunk, and runs the 4x3 VNNI core. */
static void moe_gemm_vnni_f32w_tiled_st(float *y, const int8_t *xi, const float *xsc, const int32_t *xsum,
                                        int S, int I, int O, const void *W, moe_deq_fn deq,
                                        const void *aux, float *wf, uint8_t *wu) {
    int nt = (O + MOE_TO - 1) / MOE_TO;
    int ch = S <= 256 ? S : 128;
    for (int s0 = 0; s0 < S; s0 += ch) {
        int sn = S - s0 < ch ? S - s0 : ch;
        for (int t = 0; t < nt; t++) {
            int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
            const float *wsrc = (const float*)W + (int64_t)o * I;
            if (deq) { deq(wf, W, aux, o, mo, I); wsrc = wf; }
            float wsc[MOE_TO];
            moe_quant_w_u8_rows(wu, wsc, wsrc, mo, I);
            moe_tile_vnni_u8s8_b(y + (int64_t)s0 * O + o, O, xi + (int64_t)s0 * I, I,
                                 xsc + s0, xsum + s0, sn, I, wu, I, mo, wsc, 128);
        }
    }
}
#endif
#endif

/* ---------- unified multi-format expert bank dispatchers ----------
 * Collapses repeated per-format switch blocks (F32, Q4, Q4G64, NVFP4, MXFP8)
 * into zero-overhead static inline calls with identical pointer math. */
enum {
    MOE_XF_F32   = 0,
    MOE_XF_Q4    = 1,
    MOE_XF_Q4G64 = 2,
    MOE_XF_NVFP4 = 3,
    MOE_XF_MXFP8 = 4
};

typedef struct {
    int fmt;
    const float *f32;
    const uint8_t *q;
    const float *sf;
    const uint8_t *bs;
    const float *al;
    int O;
    int I;
} MoeExpertBank;

#if defined(MOE_HAS_TILED)
static inline void moe_xbank_gemv_range(const MoeExpertBank *b, int e, float *y,
                                        const float *x, int o0, int o1) {
    const int64_t I = b->I, O = b->O;
    switch (b->fmt) {
    case MOE_XF_Q4:
        moe_q4_gemv_range(y, x, b->q + (int64_t)e * O * (I / 2), b->sf + (int64_t)e * O, (int)I, o0, o1);
        break;
    case MOE_XF_Q4G64:
        moe_q4g64_gemv_range(y, x, b->q + (int64_t)e * O * (I / 2), b->sf + (int64_t)e * O * (I / 64), (int)I, o0, o1);
        break;
    case MOE_XF_NVFP4:
        moe_nvfp4_gemv_range(y, x, b->q + (int64_t)e * O * (I / 2), b->bs + (int64_t)e * O * (I / 16), b->al[e], (int)I, o0, o1);
        break;
    case MOE_XF_MXFP8:
        moe_mxfp8_gemv_range(y, x, b->q + (int64_t)e * O * I, b->bs + (int64_t)e * O * (I / 32), (int)I, o0, o1);
        break;
    default:
        moe_f32_gemv_range(y, x, b->f32 + (int64_t)e * O * I, (int)I, o0, o1);
        break;
    }
}

static inline void moe_xbank_gemm_f32_st(const MoeExpertBank *b, int e, float *y,
                                         const float *x, int S, float *wf) {
    const int64_t I = b->I, O = b->O;
    switch (b->fmt) {
    case MOE_XF_Q4:
        moe_gemm_tiled_st(y, x, S, (int)I, (int)O, b->q + (int64_t)e * O * (I / 2),
                          moe_deq_q4, NULL, b->sf + (int64_t)e * O, wf);
        break;
    case MOE_XF_Q4G64:
        moe_gemm_tiled_st(y, x, S, (int)I, (int)O, b->q + (int64_t)e * O * (I / 2),
                          moe_deq_q4g64, b->sf + (int64_t)e * O * (I / 64), NULL, wf);
        break;
    case MOE_XF_NVFP4: {
        moe_nvfp4_aux aux = { b->bs + (int64_t)e * O * (I / 16), b->al[e] };
        moe_gemm_tiled_st(y, x, S, (int)I, (int)O, b->q + (int64_t)e * O * (I / 2),
                          moe_deq_nvfp4, &aux, NULL, wf);
        break;
    }
    case MOE_XF_MXFP8:
        moe_gemm_tiled_st(y, x, S, (int)I, (int)O, b->q + (int64_t)e * O * I,
                          moe_deq_mxfp8, b->bs + (int64_t)e * O * (I / 32), NULL, wf);
        break;
    default:
        moe_gemm_tiled_st(y, x, S, (int)I, (int)O, b->f32 + (int64_t)e * O * I, NULL, NULL, NULL, NULL);
        break;
    }
}
#endif

#if defined(MOE_HAS_BF16)
static inline void moe_xbank_gemm_bf16_st(const MoeExpertBank *b, int e, float *y,
                                          const uint16_t *xh, int S, uint16_t *wb) {
    const int64_t I = b->I, O = b->O;
    switch (b->fmt) {
    case MOE_XF_Q4:
        moe_gemm_bf16_tiled_st(y, xh, S, (int)I, (int)O, b->q + (int64_t)e * O * (I / 2),
                               moe_deq_q4_bf16, NULL, b->sf + (int64_t)e * O, wb);
        break;
    case MOE_XF_Q4G64:
        moe_gemm_bf16_tiled_st(y, xh, S, (int)I, (int)O, b->q + (int64_t)e * O * (I / 2),
                               moe_deq_q4g64_bf16, b->sf + (int64_t)e * O * (I / 64), NULL, wb);
        break;
    case MOE_XF_NVFP4: {
        moe_nvfp4_aux aux = { b->bs + (int64_t)e * O * (I / 16), b->al[e] };
        moe_gemm_bf16_tiled_st(y, xh, S, (int)I, (int)O, b->q + (int64_t)e * O * (I / 2),
                               moe_deq_nvfp4_bf16, &aux, NULL, wb);
        break;
    }
    case MOE_XF_MXFP8:
        moe_gemm_bf16_tiled_st(y, xh, S, (int)I, (int)O, b->q + (int64_t)e * O * I,
                               moe_deq_mxfp8_bf16, b->bs + (int64_t)e * O * (I / 32), NULL, wb);
        break;
    default:
        break;
    }
}
#elif defined(MOE_HAS_VNNI) && !defined(MOE_USE_AVX512)
static inline void moe_xbank_gemm_vnni_st(const MoeExpertBank *b, int e, float *y,
                                          const int8_t *xi, const float *xsc, const int32_t *xsum,
                                          int S, float *wf, uint8_t *wu) {
    const int64_t I = b->I, O = b->O;
    switch (b->fmt) {
    case MOE_XF_Q4:
        moe_gemm_vnni_q4_tiled_st(y, xi, xsc, xsum, S, (int)I, (int)O,
                                  b->q + (int64_t)e * O * (I / 2), b->sf + (int64_t)e * O, wu);
        break;
    case MOE_XF_Q4G64:
        moe_gemm_vnni_f32w_tiled_st(y, xi, xsc, xsum, S, (int)I, (int)O,
                                    b->q + (int64_t)e * O * (I / 2), moe_deq_q4g64,
                                    b->sf + (int64_t)e * O * (I / 64), wf, wu);
        break;
    case MOE_XF_NVFP4: {
        moe_nvfp4_aux aux = { b->bs + (int64_t)e * O * (I / 16), b->al[e] };
        moe_gemm_vnni_f32w_tiled_st(y, xi, xsc, xsum, S, (int)I, (int)O,
                                    b->q + (int64_t)e * O * (I / 2), moe_deq_nvfp4, &aux, wf, wu);
        break;
    }
    case MOE_XF_MXFP8:
        moe_gemm_vnni_f32w_tiled_st(y, xi, xsc, xsum, S, (int)I, (int)O,
                                    b->q + (int64_t)e * O * I, moe_deq_mxfp8,
                                    b->bs + (int64_t)e * O * (I / 32), wf, wu);
        break;
    default:
        break;
    }
}
#endif

static inline void moe_xbank_matmul_k(const MoeExpertBank *b, int e, float *y,
                                      const float *x, int qmode, int exact) {
    const int64_t I = b->I, O = b->O;
    switch (b->fmt) {
    case MOE_XF_Q4:
        matmul_q4_k(y, x, b->q + (int64_t)e * O * (I / 2), b->sf + (int64_t)e * O, (int)I, (int)O, qmode, exact);
        break;
    case MOE_XF_Q4G64:
        matmul_q4g64_k(y, x, b->q + (int64_t)e * O * (I / 2), b->sf + (int64_t)e * O * (I / 64), (int)I, (int)O, qmode, exact);
        break;
    case MOE_XF_NVFP4:
        matmul_nvfp4_k(y, x, b->q + (int64_t)e * O * (I / 2), b->bs + (int64_t)e * O * (I / 16), b->al[e], (int)I, (int)O, exact);
        break;
    case MOE_XF_MXFP8:
        matmul_mxfp8_k(y, x, b->q + (int64_t)e * O * I, b->bs + (int64_t)e * O * (I / 32), (int)I, (int)O, exact);
        break;
    default:
        matmul_f32(y, x, b->f32 + (int64_t)e * O * I, 1, (int)I, (int)O, exact);
        break;
    }
}

static inline void moe_xbank_matmul_kb(const MoeExpertBank *b, int e, float *y,
                                       const float *x, int S, int qmode, int exact) {
    const int64_t I = b->I, O = b->O;
    switch (b->fmt) {
    case MOE_XF_Q4:
        matmul_q4_kb(y, x, b->q + (int64_t)e * O * (I / 2), b->sf + (int64_t)e * O, S, (int)I, (int)O, qmode, exact);
        break;
    case MOE_XF_Q4G64:
        matmul_q4g64_kb(y, x, b->q + (int64_t)e * O * (I / 2), b->sf + (int64_t)e * O * (I / 64), S, (int)I, (int)O, qmode, exact);
        break;
    case MOE_XF_NVFP4:
        matmul_nvfp4_kb(y, x, b->q + (int64_t)e * O * (I / 2), b->bs + (int64_t)e * O * (I / 16), b->al[e], S, (int)I, (int)O, exact);
        break;
    case MOE_XF_MXFP8:
        matmul_mxfp8_kb(y, x, b->q + (int64_t)e * O * I, b->bs + (int64_t)e * O * (I / 32), S, (int)I, (int)O, exact);
        break;
    default:
        matmul_f32(y, x, b->f32 + (int64_t)e * O * I, S, (int)I, (int)O, exact);
        break;
    }
}

#endif
