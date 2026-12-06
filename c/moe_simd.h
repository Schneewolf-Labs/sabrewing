/* moe_simd.h — shared AVX-512 / AVX2 / scalar SIMD math and vector primitives
 * for the MoE engines (extracted from inkling2.c).
 *
 * Provides fast 1-ULP vectorized exp/tanh/sigmoid (for !exact fast paths),
 * BF16 load/pack helpers, F32 dot/unorm/l2clip, and weighted K-way combine.
 * Self-contained; includes moe_matmul.h when needed for SIMD intrinsics. */
#ifndef MOE_SIMD_H
#define MOE_SIMD_H

#include <math.h>
#include <stdint.h>
#include <string.h>
#include "moe_matmul.h"

static inline float moe_sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }

static inline void moe_f32_to_bf16_vec(uint16_t *dst, const float *src, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
    for (; i + 32 <= n; i += 32) {
        __m512 a = _mm512_loadu_ps(src + i), b = _mm512_loadu_ps(src + i + 16);
        _mm512_storeu_si512(dst + i, (__m512i)_mm512_cvtne2ps_pbh(b, a));
    }
#elif defined(__AVX512F__)
    const __m512i v7fff = _mm512_set1_epi32(0x7FFF), v1 = _mm512_set1_epi32(1);
    for (; i + 16 <= n; i += 16) {
        __m512i u = _mm512_castps_si512(_mm512_loadu_ps(src + i));
        __m512i b = _mm512_add_epi32(v7fff, _mm512_and_si512(_mm512_srli_epi32(u, 16), v1));
        _mm256_storeu_si256((__m256i*)(dst + i), _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(u, b), 16)));
    }
#elif defined(__AVX2__)
    const __m256i v7fff = _mm256_set1_epi32(0x7FFF), v1 = _mm256_set1_epi32(1);
    for (; i + 8 <= n; i += 8) {
        __m256i u = _mm256_castps_si256(_mm256_loadu_ps(src + i));
        __m256i b = _mm256_add_epi32(v7fff, _mm256_and_si256(_mm256_srli_epi32(u, 16), v1));
        __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, b), 16);
        __m256i p = _mm256_packus_epi32(r, r);
        p = _mm256_permute4x64_epi64(p, 0xD8);
        _mm_storeu_si128((__m128i*)(dst + i), _mm256_castsi256_si128(p));
    }
#endif
    for (; i < n; i++) {
        uint32_t u; memcpy(&u, src + i, 4);
        u += 0x7FFF + ((u >> 16) & 1);
        dst[i] = (uint16_t)(u >> 16);
    }
}

#if defined(__AVX512F__)
static inline __m512 moe_load_bf16_512(const uint16_t *p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

/* 1-ULP AVX-512 expf / tanhf / sigmoidf for !exact fast paths (max exp rel err ~6e-8). */
static inline __m512 moe_exp512(__m512 x) {
    const __mmask16 k_lo = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.33654475f), _CMP_GE_OQ);
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.33654475f));
    x = _mm512_min_ps(x, _mm512_set1_ps( 88.37626266f));
    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f)));
    __m512i n = _mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127));
    return _mm512_maskz_mul_ps(k_lo, p, _mm512_castsi512_ps(_mm512_slli_epi32(n, 23)));
}

static inline __m512 moe_tanh512(__m512 x) {
    const __m512 sm = _mm512_set1_ps(-0.0f);
    __m512 sgn = _mm512_and_ps(x, sm);
    __m512 ax  = _mm512_andnot_ps(sm, x);
    __mmask16 k_small = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.05f), _CMP_LT_OQ);
    __m512 axc = _mm512_min_ps(ax, _mm512_set1_ps(10.0f));
    __m512 e2  = moe_exp512(_mm512_mul_ps(_mm512_set1_ps(-2.f), axc));
    __m512 big = _mm512_div_ps(_mm512_sub_ps(_mm512_set1_ps(1.f), e2), _mm512_add_ps(_mm512_set1_ps(1.f), e2));
    __m512 x2  = _mm512_mul_ps(ax, ax);
    __m512 sml = _mm512_mul_ps(ax, _mm512_fnmadd_ps(x2, _mm512_set1_ps(1.f / 3.f), _mm512_set1_ps(1.f)));
    return _mm512_or_ps(_mm512_mask_blend_ps(k_small, big, sml), sgn);
}

static inline __m512 moe_sigmoid512(__m512 x) {
    const __m512 v1 = _mm512_set1_ps(1.f);
    return _mm512_div_ps(v1, _mm512_add_ps(v1, moe_exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
#endif

#if defined(__AVX2__)
static inline __m256 moe_load_bf16_256(const uint16_t *p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p)), 16));
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
static inline float moe_simd_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline __m256 moe_exp256(__m256 x) {
    const __m256 m_lo = _mm256_cmp_ps(x, _mm256_set1_ps(-87.33654475f), _CMP_GE_OQ);
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.33654475f));
    x = _mm256_min_ps(x, _mm256_set1_ps( 88.37626266f));
    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.f)));
    __m256i n = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    return _mm256_and_ps(m_lo, _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(n, 23))));
}

static inline __m256 moe_tanh256(__m256 x) {
    const __m256 sm = _mm256_set1_ps(-0.0f);
    __m256 sgn = _mm256_and_ps(x, sm);
    __m256 ax  = _mm256_andnot_ps(sm, x);
    __m256 m_small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.05f), _CMP_LT_OQ);
    __m256 axc = _mm256_min_ps(ax, _mm256_set1_ps(10.0f));
    __m256 e2  = moe_exp256(_mm256_mul_ps(_mm256_set1_ps(-2.f), axc));
    __m256 big = _mm256_div_ps(_mm256_sub_ps(_mm256_set1_ps(1.f), e2), _mm256_add_ps(_mm256_set1_ps(1.f), e2));
    __m256 x2  = _mm256_mul_ps(ax, ax);
    __m256 sml = _mm256_mul_ps(ax, _mm256_fnmadd_ps(x2, _mm256_set1_ps(1.f / 3.f), _mm256_set1_ps(1.f)));
    return _mm256_or_ps(_mm256_blendv_ps(big, sml, m_small), sgn);
}

static inline __m256 moe_sigmoid256(__m256 x) {
    const __m256 v1 = _mm256_set1_ps(1.f);
    return _mm256_div_ps(v1, _mm256_add_ps(v1, moe_exp256(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
#endif

static inline float moe_dot_f32(const float *a, const float *b, int n, int exact) {
    if (exact) {
        double s = 0.0;
        for (int i = 0; i < n; i++) s += (double)a[i] * b[i];
        return (float)s;
    }
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16)
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    float s = moe_simd_hsum256(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

/* Scale a vector in-place by scalar f (SIMD when !exact). */
static inline void moe_scale_f32(float *dst, const float *src, int n, float f, int exact) {
#if defined(__AVX512F__)
    if (!exact) {
        __m512 vf = _mm512_set1_ps(f);
        int i = 0;
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vf));
        for (; i < n; i++) dst[i] = src[i] * f;
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (!exact) {
        __m256 vf = _mm256_set1_ps(f);
        int i = 0;
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vf));
        for (; i < n; i++) dst[i] = src[i] * f;
        return;
    }
#endif
    (void)exact;
    for (int i = 0; i < n; i++) dst[i] = src[i] * f;
}

/* Unweighted RMSNorm: out = x / sqrt(mean(x^2) + eps). */
static inline void moe_unorm_row(float *out, const float *x, int n, float eps, int exact) {
    float ms = moe_dot_f32(x, x, n, exact);
    float r = 1.f / sqrtf(ms / (float)n + eps);
    moe_scale_f32(out, x, n, r, exact);
}

/* Optional per-element scale followed by L2 norm clipping to `thr`. */
static inline void moe_l2clip_row(float *v, const float *s, int n, float thr, int exact) {
    if (!exact) {
        float ss = 0.f;
#if defined(__AVX512F__)
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        if (s) {
            for (; i + 16 <= n; i += 16) {
                __m512 vv = _mm512_mul_ps(_mm512_loadu_ps(v + i), _mm512_loadu_ps(s + i));
                _mm512_storeu_ps(v + i, vv);
                acc = _mm512_fmadd_ps(vv, vv, acc);
            }
            ss = _mm512_reduce_add_ps(acc);
            for (; i < n; i++) { v[i] *= s[i]; ss += v[i] * v[i]; }
        } else {
            for (; i + 16 <= n; i += 16) {
                __m512 vv = _mm512_loadu_ps(v + i);
                acc = _mm512_fmadd_ps(vv, vv, acc);
            }
            ss = _mm512_reduce_add_ps(acc);
            for (; i < n; i++) ss += v[i] * v[i];
        }
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        if (s) {
            for (; i + 8 <= n; i += 8) {
                __m256 vv = _mm256_mul_ps(_mm256_loadu_ps(v + i), _mm256_loadu_ps(s + i));
                _mm256_storeu_ps(v + i, vv);
                acc = _mm256_fmadd_ps(vv, vv, acc);
            }
            ss = moe_simd_hsum256(acc);
            for (; i < n; i++) { v[i] *= s[i]; ss += v[i] * v[i]; }
        } else {
            for (; i + 8 <= n; i += 8) {
                __m256 vv = _mm256_loadu_ps(v + i);
                acc = _mm256_fmadd_ps(vv, vv, acc);
            }
            ss = moe_simd_hsum256(acc);
            for (; i < n; i++) ss += v[i] * v[i];
        }
#else
        if (s) for (int i = 0; i < n; i++) v[i] *= s[i];
        for (int i = 0; i < n; i++) ss += v[i] * v[i];
#endif
        float f = thr / (sqrtf(ss) + 1e-6f);
        if (f < 1.f) moe_scale_f32(v, v, n, f, 0);
        return;
    }
    if (s) for (int i = 0; i < n; i++) v[i] *= s[i];
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * v[i];
    float f = thr / ((float)sqrt(ss) + 1e-6f);
    if (f < 1.f) for (int i = 0; i < n; i++) v[i] *= f;
}

/* Weighted sum of K rows of width D: out[d] = sum_{k=0..K-1} w[k] * y[k*D + d]. */
static inline void moe_weighted_combine_row(float *out, const float *w, const float *y, int K, int D) {
    int d = 0;
#if defined(__AVX512F__)
    for (; d + 16 <= D; d += 16) {
        __m512 acc = _mm512_setzero_ps();
        for (int k = 0; k < K; k++)
            acc = _mm512_fmadd_ps(_mm512_set1_ps(w[k]), _mm512_loadu_ps(y + (int64_t)k * D + d), acc);
        _mm512_storeu_ps(out + d, acc);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; d + 8 <= D; d += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < K; k++)
            acc = _mm256_fmadd_ps(_mm256_set1_ps(w[k]), _mm256_loadu_ps(y + (int64_t)k * D + d), acc);
        _mm256_storeu_ps(out + d, acc);
    }
#endif
    for (; d < D; d++) {
        float sum = 0.f;
        for (int k = 0; k < K; k++) sum += w[k] * y[(int64_t)k * D + d];
        out[d] = sum;
    }
}

#endif
