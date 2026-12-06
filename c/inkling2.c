/* inkling2.c — Inkling-2 & Inkling-2-Mini engine (thinkingmachines/Inkling-2-Mini,
 * transformers `inkling2_loop` and `inkling2`).
 *
 * Text-only CPU + CUDA engine (full-GPU and loop-aware partial layer offload
 * via backend_cuda_ink2, with zero external library dependencies).
 * reusing sabrewing's shared substrate (`moe_matmul.h`, `moe_quant.h`, `moe_sample.h`,
 * `moe_serve.h`, `st.h`, `tok.h`). Validated token-exact against transformers'
 * `Inkling2LoopForCausalLM` (`tools/make_tiny_inkling2_loop.py`).
 *
 * Architecture highlights:
 *   residuals  Block attention residuals: every `n_layers_per_attn_res_block` layers
 *              the stream is saved as a block state; each sublayer mixes normalized
 *              block states and the current partial stream via softmax(q . n / sqrt(D)).
 *              Global layers have separate q/k/v queries and input norms.
 *   loop       Inkling-2-Mini (`loop_config`): layers [loop_s, loop_e) run `loop_p`
 *              passes with shared weights, separate KV + conv state per pass, and from
 *              pass 2 onward four cross-pass messages (q, k, v, mlp) gated by rank-r
 *              forget/gain gates: (1 - tanh(F z)) * h + tanh(G z) * m.
 *   attention  Sliding-window local layers + global layers (no RoPE), learned relative
 *              position bias bank, causal short convs on K/V (dynamic on global layers),
 *              post-attn and post-MLP, L2 clips on Q/K/rel, unweighted RMSNorm on V,
 *              per-head sink logit in the softmax denominator, sigmoid output gate, and
 *              log-length scaling tau on global layers.
 *   MoE        Every layer sparse, sigmoid router + selection-only bias, renormalized
 *              top-K x route_scale, softcapped SwiGLU, final logit softcap, sliced to
 *              `unpadded_vocab_size`.
 *
 * Validation:  SNAP=tiny_inkling2 ./inkling2 tiny_inkling2/ref_inkling2.json
 * Real model:  tools/convert_inkling2_int4.py -> bf16 residents + int4 routed experts.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "compat.h"
#include "json.h"
#include "moe_math.h"
#include "moe_matmul.h"
#include "moe_quant.h"
#include "moe_sample.h"
#include "moe_serve.h"
#include "moe_util.h"
#ifdef COLI_CUDA
#include "backend_cuda_ink2.h"
#endif
#include "st.h"
#include "tok.h"

#ifdef _OPENMP
#include <omp.h>
static inline int ink2_omp_tid(void)  { return omp_get_thread_num(); }
static inline int ink2_omp_nth(void)  { return omp_get_num_threads(); }
static inline int ink2_omp_maxt(void) { return omp_get_max_threads(); }
#else
static inline int ink2_omp_tid(void)  { return 0; }
static inline int ink2_omp_nth(void)  { return 1; }
static inline int ink2_omp_maxt(void) { return 1; }
#endif

#define MAXL 128

static int g_exact = 0;        /* double-accumulate GEMMs: the oracle contract */
static int g_idot = 0;         /* INK2_IDOT=1: int8-act VNNI for int4/int4-g64 experts */
static int g_f32_act = 0;      /* INK2_F32_ACT=1: force f32 activations (disable vdpbf16ps prefill) */
static int g_f32_kv = 0;       /* INK2_F32_KV=1: force fp32 KV cache instead of bf16 */
static int g_no_vnni = 0;      /* INK2_NO_VNNI=1: disable AVX-512 VNNI u8*s8 prefill for int4 experts */
static int g_prof = 0;
static int g_gpu_layers = -1;  /* INK2_GPU_LAYERS=N: cap expert layers on GPU (-1 = auto-fit VRAM) */
static int g_oracle_gpu = 0;   /* INK2_ORACLE_GPU=1: run oracle against GPU backend */
static inline int use_bf16_kv(void) { return !g_exact && !g_f32_kv; }
static double g_t_res, g_t_lgate, g_t_aproj, g_t_sdpa, g_t_conv, g_t_moer, g_t_moee, g_t_head;
static void prof_reset(void) {
    g_t_res = g_t_lgate = g_t_aproj = g_t_sdpa = g_t_conv = g_t_moer = g_t_moee = g_t_head = 0.0;
}
static void prof_print(const char *tag) {
    fprintf(stderr, "[prof %-7s] res %.2fs lgate %.2fs aproj %.2fs sdpa %.2fs conv %.2fs moer %.2fs moee %.2fs head %.2fs\n",
            tag, g_t_res, g_t_lgate, g_t_aproj, g_t_sdpa, g_t_conv, g_t_moer, g_t_moee, g_t_head);
}

enum { XF_F32 = 0, XF_Q4 = 1, XF_Q4G64 = 2, XF_NVFP4 = 3, XF_MXFP8 = 4 };

/* ---------- config ---------- */
typedef struct {
    int n_layers, D, vocab, unpad_vocab;
    int n_heads, n_kv, head_dim;          /* global layers */
    int swa_heads, swa_kv, swa_hd;        /* local sliding-window layers */
    int window, d_rel, rel_extent, conv_k;
    double log_floor;
    float log_alpha;
    int E, K, moe_I;
    float eps, route_scale;
    int res_block;
    float qk_clip, rel_clip;
    float gate_cap, up_cap, logit_cap;
    int loop_s, loop_e, loop_p, loop_r, n_state;
    int ctx_max;
    int eos[8], n_eos;
    unsigned char local[MAXL];            /* indexed by weight layer OR state layer */
} Cfg;

static inline int wl_of(const Cfg *c, int v) {
    return v < c->n_layers ? v : c->loop_s + (v - c->n_layers) % (c->loop_e - c->loop_s);
}
static inline int sl_of(const Cfg *c, int p, int i) {
    return p == 0 ? i : c->n_layers + (p - 1) * (c->loop_e - c->loop_s) + (i - c->loop_s);
}
#define L_HEADS(c,i) ((c)->local[i] ? (c)->swa_heads : (c)->n_heads)
#define L_KV(c,i)    ((c)->local[i] ? (c)->swa_kv    : (c)->n_kv)
#define L_HD(c,i)    ((c)->local[i] ? (c)->swa_hd    : (c)->head_dim)
#define L_EXT(c,i)   ((c)->local[i] ? (c)->window    : (c)->rel_extent)

typedef struct { const float *f; const uint16_t *b; void *d; } Wt;

typedef struct {
    float *in_ln;                         /* local: attn_norm */
    float *qin_ln, *kin_ln, *vin_ln;      /* global: q/k/v_input_norm */
    float *post_ln;                       /* mlp_norm */
    Wt q, k, v, r, o, ag;                 /* attention projections + output gate */
    Wt sink;                              /* [H, D] */
    float *q_clip, *r_clip;               /* [H, hd], [H, d_rel] */
    float *relp;                          /* [d_rel, ext] */
    float *k_cw, *v_cw, *a_cw, *m_cw;     /* static sconv weights [C, K] */
    float *k_st, *v_st;                   /* global dynamic sconv static_w [K, kvdim] */
    float *k_wp, *v_wp;                   /* global dynamic sconv weight_proj [KV*K, D] */
    float *aq; int naq;                   /* attn_res.attn_queries.(i-1): [naq, D] */
    float *mq;                            /* attn_res.mlp_queries.i: [D] */
    Wt lg_down[4], lg_fgt[4], lg_gain[4]; /* loop message gates: attn, k, v, mlp */
    Wt router; float *rbias;              /* [E, D], [E] */
    int xfmt;                             /* XF_F32 / XF_Q4 / XF_Q4G64 / XF_NVFP4 / XF_MXFP8 */
    float *e_gu, *e_dn;                   /* XF_F32: [E, 2I, D] (gate then up), [E, D, I] */
    uint8_t *q_gu, *q_dn;                 /* packed/fp8 weights: [E*2I, D/2|D], [E*D, I/2|I] */
    float *s_gu, *s_dn;                   /* XF_Q4: [E*2I]/[E*D]; XF_Q4G64: [E*2I, D/64]/[E*D, I/64] */
    uint8_t *bs_gu, *bs_dn;               /* XF_NVFP4: F8_E4M3 [..., /16]; XF_MXFP8: U8 ue8m0 [..., /32] */
    float *al_gu, *al_dn;                 /* XF_NVFP4: per-expert amax[e] / outer_scale_denominator */
} Layer;

typedef struct {
    shards S;
    Cfg c;
    Layer L[MAXL];
    Wt embed, lm_head;
    float *embed_norm, *final_norm;
    float *out_query;                     /* [D] */
    float *loopq;                         /* [loop_e - loop_s][4][D]: q, k, v, mlp */
    int xq_mask;                          /* bitmask of (1 << L[i].xfmt) across layers */
#ifdef COLI_CUDA
    Ink2CudaModel gm;
#endif
} Model;

/* Per-state-layer KV and short-conv state. Sliding layers keep a fixed ring of
 * `window` KV rows; global layers grow dynamically to `cap` rows. */
typedef struct {
    float *K, *V;
    uint16_t *Kb, *Vb;
    float *cs[4];                         /* k, v, attn, mlp conv states [C * (conv_k - 1)] */
    int cap;
    int kv_bf16;                          /* 1 if KV stored in Kb/Vb (bf16), 0 if K/V (f32) */
} LState;
typedef struct {
    LState *l;
    int len;
#ifdef COLI_CUDA
    Ink2CudaState gs;
#endif
} State;

/* ---------- math helpers ---------- */
static inline float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }

static inline void ink2_f32_to_bf16_vec(uint16_t *dst, const float *src, int64_t n) {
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

static inline float dot_exact(const float *a, const float *b, int n) {
    if (g_exact) {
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
    float s = moe_hsum256(acc);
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

static inline void unorm_row(float *out, const float *x, int n, float eps) {
#if defined(__AVX512F__)
    if (!g_exact) {
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_loadu_ps(x + i);
            acc = _mm512_fmadd_ps(v, v, acc);
        }
        float ms = _mm512_reduce_add_ps(acc);
        for (; i < n; i++) ms += x[i] * x[i];
        float r = 1.f / sqrtf(ms / (float)n + eps);
        __m512 vr = _mm512_set1_ps(r);
        i = 0;
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vr));
        for (; i < n; i++) out[i] = x[i] * r;
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (!g_exact) {
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            acc = _mm256_fmadd_ps(v, v, acc);
        }
        float ms = moe_hsum256(acc);
        for (; i < n; i++) ms += x[i] * x[i];
        float r = 1.f / sqrtf(ms / (float)n + eps);
        __m256 vr = _mm256_set1_ps(r);
        i = 0;
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vr));
        for (; i < n; i++) out[i] = x[i] * r;
        return;
    }
#endif
    double ms = 0.0;
    for (int i = 0; i < n; i++) ms += (double)x[i] * x[i];
    float r = 1.f / sqrtf((float)(ms / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

static inline void l2clip_row(float *v, const float *s, int n, float thr) {
#if defined(__AVX512F__)
    if (!g_exact) {
        __m512 acc = _mm512_setzero_ps();
        int i = 0;
        if (s) {
            for (; i + 16 <= n; i += 16) {
                __m512 vv = _mm512_mul_ps(_mm512_loadu_ps(v + i), _mm512_loadu_ps(s + i));
                _mm512_storeu_ps(v + i, vv);
                acc = _mm512_fmadd_ps(vv, vv, acc);
            }
            float ss = _mm512_reduce_add_ps(acc);
            for (; i < n; i++) { v[i] *= s[i]; ss += v[i] * v[i]; }
            float f = thr / (sqrtf(ss) + 1e-6f);
            if (f < 1.f) {
                __m512 vf = _mm512_set1_ps(f);
                i = 0;
                for (; i + 16 <= n; i += 16)
                    _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), vf));
                for (; i < n; i++) v[i] *= f;
            }
            return;
        }
        for (; i + 16 <= n; i += 16) {
            __m512 vv = _mm512_loadu_ps(v + i);
            acc = _mm512_fmadd_ps(vv, vv, acc);
        }
        float ss = _mm512_reduce_add_ps(acc);
        for (; i < n; i++) ss += v[i] * v[i];
        float f = thr / (sqrtf(ss) + 1e-6f);
        if (f < 1.f) {
            __m512 vf = _mm512_set1_ps(f);
            i = 0;
            for (; i + 16 <= n; i += 16)
                _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), vf));
            for (; i < n; i++) v[i] *= f;
        }
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (!g_exact) {
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        if (s) {
            for (; i + 8 <= n; i += 8) {
                __m256 vv = _mm256_mul_ps(_mm256_loadu_ps(v + i), _mm256_loadu_ps(s + i));
                _mm256_storeu_ps(v + i, vv);
                acc = _mm256_fmadd_ps(vv, vv, acc);
            }
            float ss = moe_hsum256(acc);
            for (; i < n; i++) { v[i] *= s[i]; ss += v[i] * v[i]; }
            float f = thr / (sqrtf(ss) + 1e-6f);
            if (f < 1.f) {
                __m256 vf = _mm256_set1_ps(f);
                i = 0;
                for (; i + 8 <= n; i += 8)
                    _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vf));
                for (; i < n; i++) v[i] *= f;
            }
            return;
        }
        for (; i + 8 <= n; i += 8) {
            __m256 vv = _mm256_loadu_ps(v + i);
            acc = _mm256_fmadd_ps(vv, vv, acc);
        }
        float ss = moe_hsum256(acc);
        for (; i < n; i++) ss += v[i] * v[i];
        float f = thr / (sqrtf(ss) + 1e-6f);
        if (f < 1.f) {
            __m256 vf = _mm256_set1_ps(f);
            i = 0;
            for (; i + 8 <= n; i += 8)
                _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vf));
            for (; i < n; i++) v[i] *= f;
        }
        return;
    }
#endif
    if (s) for (int i = 0; i < n; i++) v[i] *= s[i];
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * v[i];
    float f = thr / ((float)sqrt(ss) + 1e-6f);
    if (f < 1.f) for (int i = 0; i < n; i++) v[i] *= f;
}

#if defined(__AVX512F__)
/* 1-ULP AVX-512 expf / tanhf for !g_exact fast paths (max exp rel err ~6e-8, tanh abs err ~1.2e-7). */
static inline __m512 ink2_exp512(__m512 x) {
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

static inline __m512 ink2_tanh512(__m512 x) {
    const __m512 sm = _mm512_set1_ps(-0.0f);
    __m512 sgn = _mm512_and_ps(x, sm);
    __m512 ax  = _mm512_andnot_ps(sm, x);
    __mmask16 k_small = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.05f), _CMP_LT_OQ);
    __m512 axc = _mm512_min_ps(ax, _mm512_set1_ps(10.0f));
    __m512 e2  = ink2_exp512(_mm512_mul_ps(_mm512_set1_ps(-2.f), axc));
    __m512 big = _mm512_div_ps(_mm512_sub_ps(_mm512_set1_ps(1.f), e2), _mm512_add_ps(_mm512_set1_ps(1.f), e2));
    __m512 x2  = _mm512_mul_ps(ax, ax);
    __m512 sml = _mm512_mul_ps(ax, _mm512_fnmadd_ps(x2, _mm512_set1_ps(1.f / 3.f), _mm512_set1_ps(1.f)));
    return _mm512_or_ps(_mm512_mask_blend_ps(k_small, big, sml), sgn);
}

static inline __m512 ink2_sigmoid512(__m512 x) {
    const __m512 v1 = _mm512_set1_ps(1.f);
    return _mm512_div_ps(v1, _mm512_add_ps(v1, ink2_exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
#elif defined(__AVX2__) && defined(__FMA__)
/* 1-ULP AVX2 expf / tanhf / sigmoidf for !g_exact fast paths. */
static inline __m256 ink2_exp256(__m256 x) {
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

static inline __m256 ink2_tanh256(__m256 x) {
    const __m256 sm = _mm256_set1_ps(-0.0f);
    __m256 sgn = _mm256_and_ps(x, sm);
    __m256 ax  = _mm256_andnot_ps(sm, x);
    __m256 m_small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.05f), _CMP_LT_OQ);
    __m256 axc = _mm256_min_ps(ax, _mm256_set1_ps(10.0f));
    __m256 e2  = ink2_exp256(_mm256_mul_ps(_mm256_set1_ps(-2.f), axc));
    __m256 big = _mm256_div_ps(_mm256_sub_ps(_mm256_set1_ps(1.f), e2), _mm256_add_ps(_mm256_set1_ps(1.f), e2));
    __m256 x2  = _mm256_mul_ps(ax, ax);
    __m256 sml = _mm256_mul_ps(ax, _mm256_fnmadd_ps(x2, _mm256_set1_ps(1.f / 3.f), _mm256_set1_ps(1.f)));
    return _mm256_or_ps(_mm256_blendv_ps(big, sml, m_small), sgn);
}

static inline __m256 ink2_sigmoid256(__m256 x) {
    const __m256 v1 = _mm256_set1_ps(1.f);
    return _mm256_div_ps(v1, _mm256_add_ps(v1, ink2_exp256(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}
#endif

static inline void ink2_glu(const Cfg *c, float *g, const float *u, int64_t n) {
    const float gc = c->gate_cap, uc = c->up_cap;
#if defined(__AVX512F__)
    if (!g_exact) {
        const __m512 vgc = _mm512_set1_ps(gc), vigc = _mm512_set1_ps(1.f / gc);
        const __m512 vuc = _mm512_set1_ps(uc), viuc = _mm512_set1_ps(1.f / uc);
        int64_t i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 gi = _mm512_loadu_ps(g + i), ui = _mm512_loadu_ps(u + i);
            __m512 tg = _mm512_mul_ps(ink2_tanh512(_mm512_mul_ps(gi, vigc)), vgc);
            __m512 sg = ink2_sigmoid512(gi);
            __m512 tu = _mm512_mul_ps(ink2_tanh512(_mm512_mul_ps(ui, viuc)), vuc);
            _mm512_storeu_ps(g + i, _mm512_mul_ps(_mm512_mul_ps(tg, sg), tu));
        }
        for (; i < n; i++) {
            const float gi = g[i], ui = u[i];
            g[i] = tanhf(gi / gc) * gc * (1.f / (1.f + expf(-gi))) * (tanhf(ui / uc) * uc);
        }
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (!g_exact) {
        const __m256 vgc = _mm256_set1_ps(gc), vigc = _mm256_set1_ps(1.f / gc);
        const __m256 vuc = _mm256_set1_ps(uc), viuc = _mm256_set1_ps(1.f / uc);
        int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 gi = _mm256_loadu_ps(g + i), ui = _mm256_loadu_ps(u + i);
            __m256 tg = _mm256_mul_ps(ink2_tanh256(_mm256_mul_ps(gi, vigc)), vgc);
            __m256 sg = ink2_sigmoid256(gi);
            __m256 tu = _mm256_mul_ps(ink2_tanh256(_mm256_mul_ps(ui, viuc)), vuc);
            _mm256_storeu_ps(g + i, _mm256_mul_ps(_mm256_mul_ps(tg, sg), tu));
        }
        for (; i < n; i++) {
            const float gi = g[i], ui = u[i];
            g[i] = tanhf(gi / gc) * gc * (1.f / (1.f + expf(-gi))) * (tanhf(ui / uc) * uc);
        }
        return;
    }
#endif
    for (int64_t i = 0; i < n; i++) {
        const float gi = g[i], ui = u[i];
        g[i] = tanhf(gi / gc) * gc * (1.f / (1.f + expf(-gi))) * (tanhf(ui / uc) * uc);
    }
}

static inline void ink2_head_post(const Cfg *c, float *lo, int64_t n) {
    if (c->logit_cap <= 0.f) return;
    const float cap = c->logit_cap;
#if defined(__AVX512F__)
    if (!g_exact) {
        const __m512 vc = _mm512_set1_ps(cap), vic = _mm512_set1_ps(1.f / cap);
        const int64_t nv = n & ~(int64_t)15;
        #pragma omp parallel for schedule(static) if (n >= 4096)
        for (int64_t i = 0; i < nv; i += 16)
            _mm512_storeu_ps(lo + i, _mm512_mul_ps(ink2_tanh512(_mm512_mul_ps(_mm512_loadu_ps(lo + i), vic)), vc));
        for (int64_t i = nv; i < n; i++) lo[i] = tanhf(lo[i] / cap) * cap;
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (!g_exact) {
        const __m256 vc = _mm256_set1_ps(cap), vic = _mm256_set1_ps(1.f / cap);
        const int64_t nv = n & ~(int64_t)7;
        #pragma omp parallel for schedule(static) if (n >= 4096)
        for (int64_t i = 0; i < nv; i += 8)
            _mm256_storeu_ps(lo + i, _mm256_mul_ps(ink2_tanh256(_mm256_mul_ps(_mm256_loadu_ps(lo + i), vic)), vc));
        for (int64_t i = nv; i < n; i++) lo[i] = tanhf(lo[i] / cap) * cap;
        return;
    }
#endif
    #pragma omp parallel for schedule(static) if (n >= 4096)
    for (int64_t i = 0; i < n; i++) lo[i] = tanhf(lo[i] / cap) * cap;
}

/* ---------- config loading ---------- */
static void cfg_load(Cfg *c, const char *dir) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    buf[n] = 0; fclose(f);
    jval *root = json_parse_checked(buf);
    if (!root || root->t != J_OBJ) { fprintf(stderr, "%s: not a JSON object\n", path); exit(1); }
    jval *o = json_get(root, "text_config");
    if (!o || o->t != J_OBJ) o = root;

    memset(c, 0, sizeof(*c));
    c->n_layers    = (int)jnum(o, "num_hidden_layers", 0);
    c->D           = (int)jnum(o, "hidden_size", 0);
    c->vocab       = (int)jnum(o, "vocab_size", 0);
    c->unpad_vocab = (int)jnum(o, "unpadded_vocab_size", c->vocab);
    c->n_heads     = (int)jnum(o, "num_attention_heads", 0);
    c->n_kv        = (int)jnum(o, "num_key_value_heads", 8);
    c->head_dim    = (int)jnum(o, "head_dim", 128);
    c->swa_heads   = (int)jnum(o, "swa_num_attention_heads", c->n_heads);
    c->swa_kv      = (int)jnum(o, "swa_num_key_value_heads", c->n_kv);
    c->swa_hd      = (int)jnum(o, "swa_head_dim", c->head_dim);
    c->window      = (int)jnum(o, "sliding_window_size", 1024);
    c->d_rel       = (int)jnum(o, "d_rel", 16);
    c->rel_extent  = (int)jnum(o, "rel_extent", 1024);
    c->log_floor   = jnum(o, "log_scaling_n_floor", 0);
    c->log_alpha   = (float)jnum(o, "log_scaling_alpha", 0.1);
    c->conv_k      = (int)jnum(o, "sconv_kernel_size", jnum(o, "conv_kernel_size", 4));
    c->E           = (int)jnum(o, "n_routed_experts", 128);
    c->K           = (int)jnum(o, "num_experts_per_tok", 8);
    c->moe_I       = (int)jnum(o, "moe_intermediate_size", jnum(o, "intermediate_size", 1152));
    c->eps         = (float)jnum(o, "rms_norm_eps", 1e-6);
    c->route_scale = (float)jnum(o, "route_scale", 8.0);
    c->res_block   = (int)jnum(o, "n_layers_per_attn_res_block", 6);
    c->qk_clip     = (float)jnum(o, "qk_l2_clip_threshold", 22.627416997969522);
    c->rel_clip    = (float)jnum(o, "rel_l2_clip_threshold", 8.0);
    c->gate_cap    = (float)jnum(o, "mlp_gate_softcap", 4.0);
    c->up_cap      = (float)jnum(o, "mlp_up_softcap", 25.0);
    c->logit_cap   = (float)jnum(o, "final_logit_softcapping", 30.0);
    c->ctx_max     = (int)jnum(o, "max_position_embeddings", 65536);

    c->loop_p = 1; c->loop_s = c->loop_e = c->loop_r = 0;
    jval *lc = json_get(o, "loop_config");
    if (lc && lc->t == J_OBJ) {
        c->loop_s = (int)jnum(lc, "core_start", 0);
        c->loop_e = (int)jnum(lc, "core_end", 0);
        c->loop_p = (int)jnum(lc, "num_passes", 1);
        c->loop_r = (int)jnum(lc, "gate_rank", 0);
    } else if (json_get(o, "loop_num_passes")) {
        c->loop_s = (int)jnum(o, "loop_layer_index_start", 0);
        c->loop_e = (int)jnum(o, "loop_layer_index_end", 0);
        c->loop_p = (int)jnum(o, "loop_num_passes", 1);
        c->loop_r = (int)jnum(o, "loop_gate_rank", 0);
    }

    if (c->n_layers < 1 || c->n_layers > MAXL || c->D < 1 || c->vocab < 1 ||
        c->unpad_vocab < 1 || c->unpad_vocab > c->vocab ||
        c->n_heads < 1 || c->n_kv < 1 || c->n_heads % c->n_kv || c->head_dim < 1 ||
        c->swa_heads < 1 || c->swa_kv < 1 || c->swa_heads % c->swa_kv || c->swa_hd < 1 ||
        c->window < 1 || c->d_rel < 1 || c->rel_extent < 1 || c->conv_k < 1 ||
        c->E < 1 || c->E > 1024 || c->K < 1 || c->K > c->E || c->K > 64 || c->moe_I < 1 ||
        c->res_block < 1 || !(c->qk_clip > 0) || !(c->rel_clip > 0) ||
        !(c->gate_cap > 0) || !(c->up_cap > 0) || !(c->logit_cap >= 0)) {
        fprintf(stderr, "config.json: unsupported or out-of-range inkling2 dimensions\n");
        exit(1);
    }
    if (c->loop_p != 1 && (c->loop_p < 1 || c->loop_p > 16 || c->loop_s <= 0 ||
                           c->loop_e <= c->loop_s || c->loop_e > c->n_layers ||
                           c->loop_s % c->res_block || c->loop_e % c->res_block ||
                           c->loop_r < 1 || c->loop_r > 4096)) {
        fprintf(stderr, "config.json: inkling2 loop out of range (%d..%d, %d passes, rank %d, block %d)\n",
                c->loop_s, c->loop_e, c->loop_p, c->loop_r, c->res_block);
        exit(1);
    }
    c->n_state = c->n_layers + (c->loop_p > 1 ? (c->loop_p - 1) * (c->loop_e - c->loop_s) : 0);
    if (c->n_state > MAXL) {
        fprintf(stderr, "config.json: %d state layers > MAXL (%d)\n", c->n_state, MAXL);
        exit(1);
    }

    jval *lt = json_get(o, "layer_types");
    jval *ll = json_get(o, "local_layer_ids");
    for (int i = 0; i < c->n_layers; i++) {
        const char *ltype = (lt && lt->t == J_ARR && i < lt->len) ? jstr_at(lt, i) : NULL;
        if (ltype) c->local[i] = (strcmp(ltype, "hybrid_sliding") == 0);
        else if (ll && ll->t == J_ARR) {
            c->local[i] = 0;
            for (int j = 0; j < ll->len; j++)
                if (ll->kids[j] && ll->kids[j]->t == J_NUM && (int)ll->kids[j]->num == i) {
                    c->local[i] = 1; break;
                }
        } else c->local[i] = ((i + 1) % 6) != 0;
    }
    for (int v = c->n_layers; v < c->n_state; v++) c->local[v] = c->local[wl_of(c, v)];

    /* eos: generation_config.json, then root, then text_config */
    c->n_eos = 0;
    for (int pass = 0; pass < 3 && !c->n_eos; pass++) {
        jval *src = (pass == 1) ? root : (pass == 2) ? o : NULL;
        jval *groot = NULL; char *gbuf = NULL;
        if (pass == 0) {
            char gp[1024]; snprintf(gp, sizeof(gp), "%s/generation_config.json", dir);
            FILE *gf = fopen(gp, "rb");
            if (gf) {
                fseek(gf, 0, SEEK_END); long gn = ftell(gf); fseek(gf, 0, SEEK_SET);
                gbuf = malloc((size_t)gn + 1);
                if (gbuf && fread(gbuf, 1, (size_t)gn, gf) == (size_t)gn) {
                    gbuf[gn] = 0; src = groot = json_parse_checked(gbuf);
                }
                fclose(gf);
            }
        }
        jval *e = src ? json_get(src, "eos_token_id") : NULL;
        if (e && e->t == J_NUM) c->eos[c->n_eos++] = (int)e->num;
        else if (e && e->t == J_ARR)
            for (int i = 0; i < e->len && c->n_eos < 8; i++)
                if (e->kids[i] && e->kids[i]->t == J_NUM) c->eos[c->n_eos++] = (int)e->kids[i]->num;
        json_free(groot); free(gbuf);
    }
    json_free(root); free(buf);
}

/* ---------- weight loading ---------- */
static float *fzalloc(int64_t n) {
    float *p = calloc((size_t)(n > 0 ? n : 1), sizeof(float));
    if (!p) { fprintf(stderr, "OOM %lld floats\n", (long long)n); exit(1); }
    return p;
}

static uint16_t *u16alloc(int64_t n) {
    uint16_t *p = malloc((size_t)(n > 0 ? n : 1) * sizeof(uint16_t));
    if (!p) { fprintf(stderr, "OOM %lld bf16\n", (long long)n); exit(1); }
    return p;
}

static uint16_t *u16zalloc(int64_t n) {
    uint16_t *p = calloc((size_t)(n > 0 ? n : 1), sizeof(uint16_t));
    if (!p) { fprintf(stderr, "OOM %lld bf16\n", (long long)n); exit(1); }
    return p;
}

static int has_t(Model *m, const char *name) { return st_find(&m->S, name) != NULL; }

static float *load_f(Model *m, const char *name, int64_t want) {
    int64_t n = st_numel(&m->S, name);
    if (n < 0) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    if (want >= 0 && n != want) {
        fprintf(stderr, "tensor %s has %lld elements, expected %lld\n", name, (long long)n, (long long)want);
        exit(1);
    }
    float *p = falloc(n);
    st_read_f32(&m->S, name, p, 0);
    return p;
}

static Wt load_w(Model *m, const char *name, int64_t O, int64_t I) {
    st_tensor *t = st_find(&m->S, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    if (t->numel != O * I) {
        fprintf(stderr, "tensor %s has %lld elements, expected %lld x %lld\n",
                name, (long long)t->numel, (long long)O, (long long)I);
        exit(1);
    }
    Wt w = {NULL, NULL, NULL};
    if (t->dtype == 0) {
        uint16_t *p = malloc((size_t)t->numel * sizeof(uint16_t));
        if (!p) { fprintf(stderr, "OOM for %s\n", name); exit(1); }
        st_read_raw(&m->S, name, p, 1);
        w.b = p;
    } else w.f = load_f(m, name, -1);
    return w;
}

static void mmw(float *y, const float *x, Wt w, int S, int I, int O) {
    int rx = (!g_exact && !g_f32_act && S > 1);
    if (w.b) matmul_bf16_k(y, x, w.b, S, I, O, rx, g_exact);
    else     matmul_f32(y, x, w.f, S, I, O, g_exact);
}

static inline const float *wt_row(Wt w, int64_t off, float *tmp, int n) {
    if (w.f) return w.f + off;
    for (int i = 0; i < n; i++) tmp[i] = bf16_f32(w.b[off + i]);
    return tmp;
}

static uint8_t *load_raw_u8(Model *m, const char *name, int want_dtype, int64_t want_bytes) {
    st_tensor *t = st_find(&m->S, name);
    if (!t || (want_dtype >= 0 && t->dtype != want_dtype) || t->nbytes != want_bytes) {
        fprintf(stderr, "%s: missing or unexpected dtype/size (got dt=%d nb=%lld, want dt=%d nb=%lld)\n",
                name, t ? t->dtype : -1, t ? (long long)t->nbytes : -1LL, want_dtype, (long long)want_bytes);
        exit(1);
    }
    uint8_t *p = malloc((size_t)want_bytes);
    if (!p) { fprintf(stderr, "OOM for %s\n", name); exit(1); }
    st_read_raw(&m->S, name, p, 1);
    return p;
}

static void deinterleave_bytes(const uint8_t *src, uint8_t *dst, int E, int I, int64_t row_bytes) {
    for (int e = 0; e < E; e++) {
        const uint8_t *se = src + (int64_t)e * 2 * I * row_bytes;
        uint8_t *de = dst + (int64_t)e * 2 * I * row_bytes;
        for (int r = 0; r < I; r++) {
            memcpy(de + (int64_t)r * row_bytes,       se + (int64_t)(2 * r) * row_bytes,     (size_t)row_bytes);
            memcpy(de + (int64_t)(I + r) * row_bytes, se + (int64_t)(2 * r + 1) * row_bytes, (size_t)row_bytes);
        }
    }
}

static void load_experts(Model *m, Layer *L, int i) {
    Cfg *c = &m->c;
    const int E = c->E, I = c->moe_I, D = c->D;
    char nm[256], nms[256];
    snprintf(nm, sizeof(nm), "model.llm.layers.%d.mlp.experts.gate_up_proj", i);
    st_tensor *t = st_find(&m->S, nm);
    if (t && t->dtype == 3) {                       /* int4 container: per-row OR planar g64 */
        if (D % 2 != 0 || I % 2 != 0) { fprintf(stderr, "int4 requires even D and I\n"); exit(1); }
        L->q_gu = load_raw_u8(m, nm, 3, (int64_t)E * 2 * I * (D / 2));
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.gate_up_proj.qs", i);
        st_tensor *qt = st_find(&m->S, nms);
        if (!qt) { fprintf(stderr, "missing tensor %s\n", nms); exit(1); }
        if (qt->ndim == 3 && D % 64 == 0 && I % 64 == 0 && qt->numel == (int64_t)E * 2 * I * (D / 64)) {
            L->xfmt = XF_Q4G64;
            L->s_gu = load_f(m, nms, (int64_t)E * 2 * I * (D / 64));
        } else if (qt->ndim != 3 && qt->numel == (int64_t)E * 2 * I) {
            L->xfmt = XF_Q4;
            L->s_gu = load_f(m, nms, (int64_t)E * 2 * I);
        } else {
            fprintf(stderr, "%s: unexpected shape/count (ndim=%d numel=%lld; expected 2D %lld per-row or 3D %lld g64)\n",
                    nms, qt->ndim, (long long)qt->numel, (long long)E * 2 * I, (long long)E * 2 * I * (D / 64));
            exit(1);
        }
        snprintf(nm, sizeof(nm), "model.llm.layers.%d.mlp.experts.down_proj", i);
        L->q_dn = load_raw_u8(m, nm, 3, (int64_t)E * D * (I / 2));
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.down_proj.qs", i);
        L->s_dn = load_f(m, nms, L->xfmt == XF_Q4G64 ? (int64_t)E * D * (I / 64) : (int64_t)E * D);
        m->xq_mask |= 1 << L->xfmt;
        return;
    }
    if (t) {                                        /* converted f32/bf16 container (gate then up) */
        L->xfmt = XF_F32;
        L->e_gu = load_f(m, nm, (int64_t)E * 2 * I * D);
        snprintf(nm, sizeof(nm), "model.llm.layers.%d.mlp.experts.down_proj", i);
        L->e_dn = load_f(m, nm, (int64_t)E * D * I);
        m->xq_mask |= 1 << XF_F32;
        return;
    }
    /* Official HF checkpoint: w13_weight (interleaved even=gate, odd=up) + w2_weight */
    snprintf(nm, sizeof(nm), "model.llm.layers.%d.mlp.experts.w13_weight", i);
    st_tensor *tw = st_find(&m->S, nm);
    if (!tw) { fprintf(stderr, "missing experts for layer %d\n", i); exit(1); }
    if (tw->dtype == 3) {                           /* native NVFP4: U8 + F8_E4M3 block-16 scales + amax/den */
        if (D % 16 != 0 || I % 16 != 0) { fprintf(stderr, "NVFP4 requires D and I multiples of 16\n"); exit(1); }
        L->xfmt = XF_NVFP4;
        uint8_t *raw_w = load_raw_u8(m, nm, 3, (int64_t)E * 2 * I * (D / 2));
        L->q_gu = malloc((size_t)E * 2 * I * (D / 2));
        if (!L->q_gu) { fprintf(stderr, "OOM for %s\n", nm); exit(1); }
        deinterleave_bytes(raw_w, L->q_gu, E, I, D / 2);
        free(raw_w);
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.w13_weight_scale", i);
        uint8_t *raw_s = load_raw_u8(m, nms, 5, (int64_t)E * 2 * I * (D / 16));
        L->bs_gu = malloc((size_t)E * 2 * I * (D / 16));
        if (!L->bs_gu) { fprintf(stderr, "OOM for %s\n", nms); exit(1); }
        deinterleave_bytes(raw_s, L->bs_gu, E, I, D / 16);
        free(raw_s);
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.w13_weight_amax", i);
        L->al_gu = load_f(m, nms, E);
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.w13_weight_outer_scale_denominator", i);
        float *den1 = load_f(m, nms, 1);
        for (int e = 0; e < E; e++) L->al_gu[e] = (float)((double)L->al_gu[e] / (double)den1[0]);
        free(den1);

        snprintf(nm, sizeof(nm), "model.llm.layers.%d.mlp.experts.w2_weight", i);
        L->q_dn = load_raw_u8(m, nm, 3, (int64_t)E * D * (I / 2));
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.w2_weight_scale", i);
        L->bs_dn = load_raw_u8(m, nms, 5, (int64_t)E * D * (I / 16));
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.w2_weight_amax", i);
        L->al_dn = load_f(m, nms, E);
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.w2_weight_outer_scale_denominator", i);
        float *den2 = load_f(m, nms, 1);
        for (int e = 0; e < E; e++) L->al_dn[e] = (float)((double)L->al_dn[e] / (double)den2[0]);
        free(den2);
        m->xq_mask |= 1 << XF_NVFP4;
        return;
    }
    if (tw->dtype == 5) {                           /* native MXFP8: F8_E4M3 + U8 ue8m0 block-32 scales */
        if (D % 32 != 0 || I % 32 != 0) { fprintf(stderr, "MXFP8 requires D and I multiples of 32\n"); exit(1); }
        L->xfmt = XF_MXFP8;
        uint8_t *raw_w = load_raw_u8(m, nm, 5, (int64_t)E * 2 * I * D);
        L->q_gu = malloc((size_t)E * 2 * I * D);
        if (!L->q_gu) { fprintf(stderr, "OOM for %s\n", nm); exit(1); }
        deinterleave_bytes(raw_w, L->q_gu, E, I, D);
        free(raw_w);
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.w13_weight_scale", i);
        uint8_t *raw_s = load_raw_u8(m, nms, 3, (int64_t)E * 2 * I * (D / 32));
        L->bs_gu = malloc((size_t)E * 2 * I * (D / 32));
        if (!L->bs_gu) { fprintf(stderr, "OOM for %s\n", nms); exit(1); }
        deinterleave_bytes(raw_s, L->bs_gu, E, I, D / 32);
        free(raw_s);

        snprintf(nm, sizeof(nm), "model.llm.layers.%d.mlp.experts.w2_weight", i);
        L->q_dn = load_raw_u8(m, nm, 5, (int64_t)E * D * I);
        snprintf(nms, sizeof(nms), "model.llm.layers.%d.mlp.experts.w2_weight_scale", i);
        L->bs_dn = load_raw_u8(m, nms, 3, (int64_t)E * D * (I / 32));
        m->xq_mask |= 1 << XF_MXFP8;
        return;
    }
    L->xfmt = XF_F32;
    float *raw = load_f(m, nm, (int64_t)E * 2 * I * D);
    L->e_gu = falloc((int64_t)E * 2 * I * D);
    deinterleave_bytes((const uint8_t*)raw, (uint8_t*)L->e_gu, E, I, (int64_t)D * sizeof(float));
    free(raw);
    snprintf(nm, sizeof(nm), "model.llm.layers.%d.mlp.experts.w2_weight", i);
    L->e_dn = load_f(m, nm, (int64_t)E * D * I);
    m->xq_mask |= 1 << XF_F32;
}

#ifdef COLI_CUDA
static size_t cuda_wt_bytes(Wt w, int64_t n) { return (size_t)n * (w.b ? sizeof(uint16_t) : sizeof(float)); }

static Ink2CudaWt cuda_up_wt(Wt w, int64_t n, int *ok) {
    Ink2CudaWt cw = { NULL, w.b != NULL };
    if (!*ok) return cw;
    const void *src = w.b ? (const void *)w.b : (const void *)w.f;
    cw.d = ink2_cuda_upload(src, cuda_wt_bytes(w, n));
    if (!cw.d) *ok = 0;
    return cw;
}

static float *cuda_up_f(const float *p, int64_t n, int *ok) {
    if (!p || !*ok) return NULL;
    float *d = (float *)ink2_cuda_upload(p, (size_t)n * sizeof(float));
    if (!d) *ok = 0;
    return d;
}

static size_t cuda_layer_exp_bytes(const Cfg *c, const Layer *L) {
    const size_t E = (size_t)c->E, I = (size_t)c->moe_I, D = (size_t)c->D;
    switch (L->xfmt) {
    case XF_Q4:
        return E * 2 * I * (D / 2) + E * D * (I / 2) + (E * 2 * I + E * D) * sizeof(float);
    case XF_Q4G64:
        return E * 2 * I * (D / 2) + E * D * (I / 2) + (E * 2 * I * (D / 64) + E * D * (I / 64)) * sizeof(float);
    case XF_NVFP4:
        return E * 2 * I * (D / 2) + E * D * (I / 2) + E * 2 * I * (D / 16) + E * D * (I / 16) + 2 * E * sizeof(float);
    case XF_MXFP8:
        return E * 2 * I * D + E * D * I + E * 2 * I * (D / 32) + E * D * (I / 32);
    default:
        return (E * 2 * I * D + E * D * I) * sizeof(float);
    }
}

/* Upload Tier-1 dense residents (excluding embed.weight, which stays on host RAM
 * for O(1) row lookup) plus routed experts in loop-aware priority order:
 * loop-core layers execute loop_p times per token (3x on Inkling-2-Mini = 75% of
 * all MoE compute in 12 layers), so maximizing passes/byte puts the loop core
 * on GPU first, then smaller non-loop layers (NVFP4/int4), then larger MXFP8. */
static void cuda_upload_model(Model *m) {
    if (g_exact || getenv("INK2_NOCUDA")) return;
    if (ink2_cuda_init(0) != 0) return;

    const Cfg *c = &m->c;
    Ink2CudaModel *gm = &m->gm;
    memset(gm, 0, sizeof(*gm));
    Ink2CudaCfg *gc = &gm->c;
    gc->n_layers = c->n_layers; gc->D = c->D; gc->vocab = c->vocab; gc->unpad_vocab = c->unpad_vocab;
    gc->n_heads = c->n_heads; gc->n_kv = c->n_kv; gc->head_dim = c->head_dim;
    gc->swa_heads = c->swa_heads; gc->swa_kv = c->swa_kv; gc->swa_hd = c->swa_hd;
    gc->window = c->window; gc->d_rel = c->d_rel; gc->rel_extent = c->rel_extent; gc->conv_k = c->conv_k;
    gc->log_floor = c->log_floor; gc->log_alpha = c->log_alpha;
    gc->E = c->E; gc->K = c->K; gc->moe_I = c->moe_I;
    gc->eps = c->eps; gc->route_scale = c->route_scale;
    gc->res_block = c->res_block;
    gc->qk_clip = c->qk_clip; gc->rel_clip = c->rel_clip;
    gc->gate_cap = c->gate_cap; gc->up_cap = c->up_cap; gc->logit_cap = c->logit_cap;
    gc->loop_s = c->loop_s; gc->loop_e = c->loop_e; gc->loop_p = c->loop_p; gc->loop_r = c->loop_r;
    gc->n_state = c->n_state;
    memcpy(gc->local, c->local, sizeof(gc->local));

    const int D = c->D, K = c->conv_k, dr = c->d_rel;
    size_t dense_bytes = (size_t)D * sizeof(float) * 2
        + cuda_wt_bytes(m->lm_head, (int64_t)c->unpad_vocab * D);
    if (c->loop_p > 1) dense_bytes += (size_t)(c->loop_e - c->loop_s) * 4 * D * sizeof(float);
    for (int i = 0; i < c->n_layers; i++) {
        const Layer *L = &m->L[i];
        const int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), ext = L_EXT(c, i);
        const int qdim = H * hd, kvdim = KV * hd;
        dense_bytes += (size_t)(c->local[i] ? 2 : 4) * D * sizeof(float);
        dense_bytes += cuda_wt_bytes(L->q, (int64_t)qdim * D) + cuda_wt_bytes(L->k, (int64_t)kvdim * D)
            + cuda_wt_bytes(L->v, (int64_t)kvdim * D) + cuda_wt_bytes(L->r, (int64_t)H * dr * D)
            + cuda_wt_bytes(L->o, (int64_t)D * qdim) + cuda_wt_bytes(L->ag, (int64_t)qdim * D)
            + cuda_wt_bytes(L->sink, (int64_t)H * D);
        dense_bytes += ((size_t)qdim + (size_t)H * dr + (size_t)dr * ext) * sizeof(float);
        if (c->local[i]) dense_bytes += (size_t)kvdim * K * 2 * sizeof(float);
        else dense_bytes += ((size_t)K * kvdim * 2 + (size_t)KV * K * D * 2) * sizeof(float);
        dense_bytes += (size_t)D * K * 2 * sizeof(float);
        dense_bytes += cuda_wt_bytes(L->router, (int64_t)c->E * D) + (size_t)c->E * sizeof(float);
        if (L->aq) dense_bytes += (size_t)L->naq * D * sizeof(float);
        dense_bytes += (size_t)D * sizeof(float);
        if (c->loop_p > 1 && i >= c->loop_s && i < c->loop_e) {
            const int64_t r = c->loop_r;
            for (int j = 0; j < 4; j++) {
                dense_bytes += cuda_wt_bytes(L->lg_down[j], r * 2 * D)
                    + cuda_wt_bytes(L->lg_fgt[j], (int64_t)D * r)
                    + cuda_wt_bytes(L->lg_gain[j], (int64_t)D * r);
            }
        }
    }

    size_t freeb = ink2_cuda_free_bytes();
    double gb = getenv("INK2_CUDA_GB") ? atof(getenv("INK2_CUDA_GB")) : 0.0;
    size_t reserve = freeb > (size_t)2e9 ? (size_t)1500000000ULL : freeb / 4;
    size_t budget = 0;
    if (gb > 0.0) {
        budget = (size_t)(gb * 1e9);
        size_t max_safe = freeb > (size_t)500000000ULL ? freeb - (size_t)500000000ULL : freeb / 2;
        if (budget > max_safe) budget = max_safe;
    } else if (freeb > reserve) {
        budget = freeb - reserve;
    }
    if (dense_bytes > budget) {
        fprintf(stderr, "[inkling2] cuda: dense weights (%.2f GB) exceed VRAM budget (%.2f GB) — running on CPU\n",
                dense_bytes / 1e9, budget / 1e9);
        return;
    }

    int ok = 1;
    gm->final_norm = cuda_up_f(m->final_norm, D, &ok);
    gm->out_query  = cuda_up_f(m->out_query, D, &ok);
    if (m->loopq) gm->loopq = cuda_up_f(m->loopq, (int64_t)(c->loop_e - c->loop_s) * 4 * D, &ok);
    gm->lm_head    = cuda_up_wt(m->lm_head, (int64_t)c->unpad_vocab * D, &ok);

    for (int i = 0; i < c->n_layers && ok; i++) {
        const Layer *L = &m->L[i];
        Ink2CudaLayer *gL = &gm->L[i];
        const int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), ext = L_EXT(c, i);
        const int qdim = H * hd, kvdim = KV * hd;
        if (c->local[i]) gL->in_ln = cuda_up_f(L->in_ln, D, &ok);
        else {
            gL->qin_ln = cuda_up_f(L->qin_ln, D, &ok);
            gL->kin_ln = cuda_up_f(L->kin_ln, D, &ok);
            gL->vin_ln = cuda_up_f(L->vin_ln, D, &ok);
        }
        gL->post_ln = cuda_up_f(L->post_ln, D, &ok);
        gL->q    = cuda_up_wt(L->q, (int64_t)qdim * D, &ok);
        gL->k    = cuda_up_wt(L->k, (int64_t)kvdim * D, &ok);
        gL->v    = cuda_up_wt(L->v, (int64_t)kvdim * D, &ok);
        gL->r    = cuda_up_wt(L->r, (int64_t)H * dr * D, &ok);
        gL->o    = cuda_up_wt(L->o, (int64_t)D * qdim, &ok);
        gL->ag   = cuda_up_wt(L->ag, (int64_t)qdim * D, &ok);
        gL->sink = cuda_up_wt(L->sink, (int64_t)H * D, &ok);
        gL->q_clip = cuda_up_f(L->q_clip, qdim, &ok);
        gL->r_clip = cuda_up_f(L->r_clip, (int64_t)H * dr, &ok);
        gL->relp   = cuda_up_f(L->relp, (int64_t)dr * ext, &ok);
        if (c->local[i]) {
            gL->k_cw = cuda_up_f(L->k_cw, (int64_t)kvdim * K, &ok);
            gL->v_cw = cuda_up_f(L->v_cw, (int64_t)kvdim * K, &ok);
        } else {
            gL->k_st = cuda_up_f(L->k_st, (int64_t)K * kvdim, &ok);
            gL->v_st = cuda_up_f(L->v_st, (int64_t)K * kvdim, &ok);
            gL->k_wp = cuda_up_f(L->k_wp, (int64_t)KV * K * D, &ok);
            gL->v_wp = cuda_up_f(L->v_wp, (int64_t)KV * K * D, &ok);
        }
        gL->a_cw = cuda_up_f(L->a_cw, (int64_t)D * K, &ok);
        gL->m_cw = cuda_up_f(L->m_cw, (int64_t)D * K, &ok);
        gL->router = cuda_up_wt(L->router, (int64_t)c->E * D, &ok);
        gL->rbias  = cuda_up_f(L->rbias, c->E, &ok);
        if (L->aq) { gL->naq = L->naq; gL->aq = cuda_up_f(L->aq, (int64_t)L->naq * D, &ok); }
        gL->mq = cuda_up_f(L->mq, D, &ok);
        if (c->loop_p > 1 && i >= c->loop_s && i < c->loop_e) {
            const int64_t r = c->loop_r;
            for (int j = 0; j < 4; j++) {
                gL->lg_down[j] = cuda_up_wt(L->lg_down[j], r * 2 * D, &ok);
                gL->lg_fgt[j]  = cuda_up_wt(L->lg_fgt[j], (int64_t)D * r, &ok);
                gL->lg_gain[j] = cuda_up_wt(L->lg_gain[j], (int64_t)D * r, &ok);
            }
        }
        gL->xfmt = L->xfmt;
    }
    if (!ok) {
        fprintf(stderr, "[inkling2] cuda: failed uploading dense weights — falling back to CPU\n");
        memset(gm, 0, sizeof(*gm));
        return;
    }

    int order[MAXL], passes[MAXL];
    size_t exp_bytes[MAXL];
    int total_passes = 0;
    for (int i = 0; i < c->n_layers; i++) {
        order[i] = i;
        passes[i] = (c->loop_p > 1 && i >= c->loop_s && i < c->loop_e) ? c->loop_p : 1;
        exp_bytes[i] = cuda_layer_exp_bytes(c, &m->L[i]);
        total_passes += passes[i];
    }
    for (int a = 0; a < c->n_layers; a++) {
        for (int b = a + 1; b < c->n_layers; b++) {
            int ia = order[a], ib = order[b];
            double ra = (double)passes[ia] / (double)(exp_bytes[ia] ? exp_bytes[ia] : 1);
            double rb = (double)passes[ib] / (double)(exp_bytes[ib] ? exp_bytes[ib] : 1);
            int swap = (rb > ra + 1e-18) ||
                       (fabs(rb - ra) <= 1e-18 && (passes[ib] > passes[ia] ||
                       (passes[ib] == passes[ia] && (exp_bytes[ib] < exp_bytes[ia] ||
                       (exp_bytes[ib] == exp_bytes[ia] && ib < ia)))));
            if (swap) { order[a] = ib; order[b] = ia; }
        }
    }

    const int max_exp = g_gpu_layers >= 0 ? g_gpu_layers : c->n_layers;
    const size_t E = (size_t)c->E, I = (size_t)c->moe_I;
    size_t used_bytes = dense_bytes;
    int n_exp_gpu = 0, gpu_passes = 0;
    for (int k = 0; k < c->n_layers && n_exp_gpu < max_exp; k++) {
        int i = order[k];
        if (used_bytes + exp_bytes[i] > budget) continue;
        Layer *L = &m->L[i];
        Ink2CudaLayer *gL = &gm->L[i];
        int eok = 1;
        switch (L->xfmt) {
        case XF_Q4:
            gL->d_q_gu = ink2_cuda_upload(L->q_gu, E * 2 * I * ((size_t)D / 2));
            gL->d_q_dn = ink2_cuda_upload(L->q_dn, E * (size_t)D * (I / 2));
            gL->d_s_gu = ink2_cuda_upload(L->s_gu, E * 2 * I * sizeof(float));
            gL->d_s_dn = ink2_cuda_upload(L->s_dn, E * (size_t)D * sizeof(float));
            eok = gL->d_q_gu && gL->d_q_dn && gL->d_s_gu && gL->d_s_dn;
            break;
        case XF_Q4G64:
            gL->d_q_gu = ink2_cuda_upload(L->q_gu, E * 2 * I * ((size_t)D / 2));
            gL->d_q_dn = ink2_cuda_upload(L->q_dn, E * (size_t)D * (I / 2));
            gL->d_s_gu = ink2_cuda_upload(L->s_gu, E * 2 * I * ((size_t)D / 64) * sizeof(float));
            gL->d_s_dn = ink2_cuda_upload(L->s_dn, E * (size_t)D * (I / 64) * sizeof(float));
            eok = gL->d_q_gu && gL->d_q_dn && gL->d_s_gu && gL->d_s_dn;
            break;
        case XF_NVFP4:
            gL->d_q_gu  = ink2_cuda_upload(L->q_gu,  E * 2 * I * ((size_t)D / 2));
            gL->d_q_dn  = ink2_cuda_upload(L->q_dn,  E * (size_t)D * (I / 2));
            gL->d_s_gu  = ink2_cuda_upload(L->bs_gu, E * 2 * I * ((size_t)D / 16));
            gL->d_s_dn  = ink2_cuda_upload(L->bs_dn, E * (size_t)D * (I / 16));
            gL->d_al_gu = (float *)ink2_cuda_upload(L->al_gu, E * sizeof(float));
            gL->d_al_dn = (float *)ink2_cuda_upload(L->al_dn, E * sizeof(float));
            eok = gL->d_q_gu && gL->d_q_dn && gL->d_s_gu && gL->d_s_dn && gL->d_al_gu && gL->d_al_dn;
            break;
        case XF_MXFP8:
            gL->d_q_gu = ink2_cuda_upload(L->q_gu,  E * 2 * I * (size_t)D);
            gL->d_q_dn = ink2_cuda_upload(L->q_dn,  E * (size_t)D * I);
            gL->d_s_gu = ink2_cuda_upload(L->bs_gu, E * 2 * I * ((size_t)D / 32));
            gL->d_s_dn = ink2_cuda_upload(L->bs_dn, E * (size_t)D * (I / 32));
            eok = gL->d_q_gu && gL->d_q_dn && gL->d_s_gu && gL->d_s_dn;
            break;
        default:
            gL->d_q_gu = ink2_cuda_upload(L->e_gu, E * 2 * I * (size_t)D * sizeof(float));
            gL->d_q_dn = ink2_cuda_upload(L->e_dn, E * (size_t)D * I * sizeof(float));
            eok = gL->d_q_gu && gL->d_q_dn;
            break;
        }
        if (!eok) {
            ink2_cuda_free(gL->d_q_gu); ink2_cuda_free(gL->d_q_dn);
            ink2_cuda_free(gL->d_s_gu); ink2_cuda_free(gL->d_s_dn);
            ink2_cuda_free(gL->d_al_gu); ink2_cuda_free(gL->d_al_dn);
            gL->d_q_gu = gL->d_q_dn = gL->d_s_gu = gL->d_s_dn = NULL;
            gL->d_al_gu = gL->d_al_dn = NULL;
            break;
        }
        gL->exp_on_gpu = 1;
        /* Free host copies of GPU-resident experts to keep host RSS minimal. */
        free(L->e_gu);  L->e_gu  = NULL; free(L->e_dn);  L->e_dn  = NULL;
        free(L->q_gu);  L->q_gu  = NULL; free(L->q_dn);  L->q_dn  = NULL;
        free(L->s_gu);  L->s_gu  = NULL; free(L->s_dn);  L->s_dn  = NULL;
        free(L->bs_gu); L->bs_gu = NULL; free(L->bs_dn); L->bs_dn = NULL;
        free(L->al_gu); L->al_gu = NULL; free(L->al_dn); L->al_dn = NULL;
        used_bytes += exp_bytes[i];
        n_exp_gpu++;
        gpu_passes += passes[i];
    }

    gm->active = 1;
    gm->n_exp_gpu = n_exp_gpu;
    fprintf(stderr, "[inkling2] cuda: %.2f GB VRAM (%.2f GB dense + %d/%d expert layers, %d/%d MoE passes on GPU)\n",
            used_bytes / 1e9, dense_bytes / 1e9, n_exp_gpu, c->n_layers, gpu_passes, total_passes);
}
#endif

static void model_load(Model *m, const char *dir) {
    memset(m, 0, sizeof(*m));
    cfg_load(&m->c, dir);
    st_init(&m->S, dir);
    Cfg *c = &m->c;
    const int D = c->D;
    char nm[256];

    m->embed = load_w(m, "model.llm.embed.weight", c->vocab, D);
    m->embed_norm = has_t(m, "model.llm.embed_norm.weight") ? load_f(m, "model.llm.embed_norm.weight", D) : NULL;
    m->final_norm = load_f(m, "model.llm.norm.weight", D);
    m->lm_head = load_w(m, "model.llm.unembed.weight", c->vocab, D);
    m->out_query = load_f(m, "model.llm.attn_res.output_query", D);

    if (c->loop_p > 1) {
        const int nl = c->loop_e - c->loop_s;
        float *q = load_f(m, "model.llm.middle_cycle_cross_pass_queries", (int64_t)2 * nl * D);
        float *kv = load_f(m, "model.llm.middle_cycle_cross_pass_kv_queries", (int64_t)2 * nl * D);
        m->loopq = falloc((int64_t)nl * 4 * D);
        for (int j = 0; j < nl; j++) {
            float *o = m->loopq + (int64_t)j * 4 * D;
            memcpy(o,         q  + (int64_t)(2 * j) * D,     (size_t)D * sizeof(float));
            memcpy(o + D,     kv + (int64_t)(2 * j) * D,     (size_t)2 * D * sizeof(float));
            memcpy(o + 3 * D, q  + (int64_t)(2 * j + 1) * D, (size_t)D * sizeof(float));
        }
        free(q); free(kv);
    }

    for (int i = 0; i < c->n_layers; i++) {
        Layer *L = &m->L[i];
        const int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), ext = L_EXT(c, i);
        const int qdim = H * hd, kvdim = KV * hd, dr = c->d_rel, K = c->conv_k;
        #define P2(suf) (snprintf(nm, sizeof(nm), "model.llm.layers.%d." suf, i), nm)
        if (c->local[i]) L->in_ln = load_f(m, P2("attn_norm.weight"), D);
        else {
            L->qin_ln = load_f(m, P2("q_input_norm.weight"), D);
            L->kin_ln = load_f(m, P2("k_input_norm.weight"), D);
            L->vin_ln = load_f(m, P2("v_input_norm.weight"), D);
        }
        L->post_ln = load_f(m, P2("mlp_norm.weight"), D);
        L->q  = load_w(m, P2("attn.wq_du.weight"), qdim, D);
        L->k  = load_w(m, P2("attn.wk_dv.weight"), kvdim, D);
        L->v  = load_w(m, P2("attn.wv_dv.weight"), kvdim, D);
        L->r  = load_w(m, P2("attn.wr_du.weight"), (int64_t)H * dr, D);
        L->o  = load_w(m, P2("attn.wo_ud.weight"), D, qdim);
        L->ag = load_w(m, P2("attn.gate_attn.weight"), qdim, D);
        L->sink   = load_w(m, P2("attn.attn_sink_proj.weight"), H, D);
        L->q_clip = load_f(m, P2("attn.q_l2_clip.scale"), qdim);
        L->r_clip = load_f(m, P2("attn.rel_l2_clip.scale"), (int64_t)H * dr);
        L->relp   = load_f(m, P2("attn.rel_logits_proj.proj"), (int64_t)dr * ext);
        if (c->local[i]) {
            L->k_cw = load_f(m, P2("attn.k_sconv.weight"), (int64_t)kvdim * K);
            L->v_cw = load_f(m, P2("attn.v_sconv.weight"), (int64_t)kvdim * K);
        } else {
            L->k_st = load_f(m, P2("attn.k_sconv.static_w"), (int64_t)K * kvdim);
            L->v_st = load_f(m, P2("attn.v_sconv.static_w"), (int64_t)K * kvdim);
            L->k_wp = load_f(m, P2("attn.k_sconv.weight_proj"), (int64_t)KV * K * D);
            L->v_wp = load_f(m, P2("attn.v_sconv.weight_proj"), (int64_t)KV * K * D);
        }
        L->a_cw = load_f(m, P2("attn_sconv.weight"), (int64_t)D * K);
        L->m_cw = load_f(m, P2("mlp_sconv.weight"), (int64_t)D * K);
        L->router = load_w(m, P2("mlp.gate.weight"), c->E, D);
        L->rbias  = load_f(m, P2("mlp.gate.bias"), c->E);
        #undef P2

        if (i > 0) {
            snprintf(nm, sizeof(nm), "model.llm.attn_res.attn_queries.%d", i - 1);
            L->naq = c->local[i] ? 1 : 3;
            L->aq = load_f(m, nm, (int64_t)L->naq * D);
        }
        snprintf(nm, sizeof(nm), "model.llm.attn_res.mlp_queries.%d", i);
        L->mq = load_f(m, nm, D);

        if (c->loop_p > 1 && i >= c->loop_s && i < c->loop_e) {
            static const char *const gn[4] = { "attn", "k", "v", "mlp" };
            const int64_t r = c->loop_r;
            for (int j = 0; j < 4; j++) {
                snprintf(nm, sizeof(nm), "model.llm.layers.%d.controllers.%s.down_weight", i, gn[j]);
                L->lg_down[j] = load_w(m, nm, r, 2 * D);
                snprintf(nm, sizeof(nm), "model.llm.layers.%d.controllers.%s.forget_weight", i, gn[j]);
                L->lg_fgt[j]  = load_w(m, nm, D, r);
                snprintf(nm, sizeof(nm), "model.llm.layers.%d.controllers.%s.gain_weight", i, gn[j]);
                L->lg_gain[j] = load_w(m, nm, D, r);
            }
        }
        load_experts(m, L, i);
    }
#ifdef COLI_CUDA
    cuda_upload_model(m);
#endif
}

/* ---------- sequence state ---------- */
static void state_init(const Model *m, State *s) {
    memset(s, 0, sizeof(*s));
    const Cfg *c = &m->c;
    const int P = c->conv_k - 1;
    const int bf16 = use_bf16_kv();
#ifdef COLI_CUDA
    if (m->gm.active && !g_exact) {
        if (ink2_cuda_state_init(&m->gm, &s->gs, bf16) != 0) {
            fprintf(stderr, "OOM CUDA state\n"); exit(1);
        }
        return;
    }
#endif
    s->l = calloc((size_t)c->n_state, sizeof(LState));
    if (!s->l) { fprintf(stderr, "OOM state\n"); exit(1); }
    s->len = 0;
    for (int v = 0; v < c->n_state; v++) {
        const int kvdim = L_KV(c, v) * L_HD(c, v);
        s->l[v].kv_bf16 = bf16;
        s->l[v].cs[0] = fzalloc((int64_t)kvdim * P);
        s->l[v].cs[1] = fzalloc((int64_t)kvdim * P);
        s->l[v].cs[2] = fzalloc((int64_t)c->D * P);
        s->l[v].cs[3] = fzalloc((int64_t)c->D * P);
        if (c->local[v]) {
            s->l[v].cap = c->window;
            int64_t elems = (int64_t)L_KV(c, v) * c->window * L_HD(c, v);
            if (bf16) {
                s->l[v].Kb = u16zalloc(elems);
                s->l[v].Vb = u16zalloc(elems);
            } else {
                s->l[v].K = fzalloc(elems);
                s->l[v].V = fzalloc(elems);
            }
        }
    }
}

static void state_reserve(const Model *m, State *s, int need) {
#ifdef COLI_CUDA
    if (s->gs.l) {
        if (ink2_cuda_state_reserve(&m->gm, &s->gs, need) != 0) {
            fprintf(stderr, "OOM CUDA KV reserve (%d)\n", need); exit(1);
        }
        return;
    }
#endif
    const Cfg *c = &m->c;
    for (int v = 0; v < c->n_state; v++) {
        if (c->local[v] || need <= s->l[v].cap) continue;
        int ncap = s->l[v].cap ? s->l[v].cap : 64;
        while (ncap < need) ncap *= 2;
        const int KV = L_KV(c, v), hd = L_HD(c, v), old = s->l[v].cap;
        if (s->l[v].kv_bf16) {
            uint16_t *nK = u16zalloc((int64_t)KV * ncap * hd);
            uint16_t *nV = u16zalloc((int64_t)KV * ncap * hd);
            if (old > 0 && s->len > 0) {
                const int copy = s->len < old ? s->len : old;
                for (int h = 0; h < KV; h++) {
                    memcpy(nK + (int64_t)h * ncap * hd, s->l[v].Kb + (int64_t)h * old * hd, (size_t)copy * hd * sizeof(uint16_t));
                    memcpy(nV + (int64_t)h * ncap * hd, s->l[v].Vb + (int64_t)h * old * hd, (size_t)copy * hd * sizeof(uint16_t));
                }
            }
            free(s->l[v].Kb); free(s->l[v].Vb);
            s->l[v].Kb = nK; s->l[v].Vb = nV; s->l[v].cap = ncap;
        } else {
            float *nK = fzalloc((int64_t)KV * ncap * hd);
            float *nV = fzalloc((int64_t)KV * ncap * hd);
            if (old > 0 && s->len > 0) {
                const int copy = s->len < old ? s->len : old;
                for (int h = 0; h < KV; h++) {
                    memcpy(nK + (int64_t)h * ncap * hd, s->l[v].K + (int64_t)h * old * hd, (size_t)copy * hd * sizeof(float));
                    memcpy(nV + (int64_t)h * ncap * hd, s->l[v].V + (int64_t)h * old * hd, (size_t)copy * hd * sizeof(float));
                }
            }
            free(s->l[v].K); free(s->l[v].V);
            s->l[v].K = nK; s->l[v].V = nV; s->l[v].cap = ncap;
        }
    }
}

static void state_free(const Model *m, State *s) {
#ifdef COLI_CUDA
    if (s->gs.l) ink2_cuda_state_free(&s->gs);
#endif
    if (!s->l) { s->len = 0; return; }
    for (int v = 0; v < m->c.n_state; v++) {
        free(s->l[v].K); free(s->l[v].V);
        free(s->l[v].Kb); free(s->l[v].Vb);
        for (int b = 0; b < 4; b++) free(s->l[v].cs[b]);
    }
    free(s->l); s->l = NULL; s->len = 0;
}

static void state_clone(const Model *m, State *dst, const State *src) {
    memset(dst, 0, sizeof(*dst));
    const Cfg *c = &m->c;
    const int P = c->conv_k - 1;
#ifdef COLI_CUDA
    if (src->gs.l) {
        /* Snapshot live GPU KV+conv state into compact host RAM (0 VRAM pinned in PCSlot). */
        dst->l = calloc((size_t)c->n_state, sizeof(LState));
        if (!dst->l) { fprintf(stderr, "OOM state\n"); exit(1); }
        dst->len = src->len;
        for (int v = 0; v < c->n_state; v++) {
            const int KV = L_KV(c, v), hd = L_HD(c, v), kvdim = KV * hd;
            const int bf16 = src->gs.l[v].kv_bf16;
            const int cap = c->local[v] ? c->window : src->len;
            dst->l[v].kv_bf16 = bf16;
            dst->l[v].cap = cap;
            dst->l[v].cs[0] = fzalloc((int64_t)kvdim * P);
            dst->l[v].cs[1] = fzalloc((int64_t)kvdim * P);
            dst->l[v].cs[2] = fzalloc((int64_t)c->D * P);
            dst->l[v].cs[3] = fzalloc((int64_t)c->D * P);
            void *hK = NULL, *hV = NULL;
            if (cap > 0) {
                if (bf16) {
                    dst->l[v].Kb = u16zalloc((int64_t)KV * cap * hd);
                    dst->l[v].Vb = u16zalloc((int64_t)KV * cap * hd);
                    hK = dst->l[v].Kb; hV = dst->l[v].Vb;
                } else {
                    dst->l[v].K = fzalloc((int64_t)KV * cap * hd);
                    dst->l[v].V = fzalloc((int64_t)KV * cap * hd);
                    hK = dst->l[v].K; hV = dst->l[v].V;
                }
            }
            if (ink2_cuda_state_snapshot_layer(&src->gs.l[v], hK, hV, cap, dst->l[v].cs, src->len) != 0) {
                fprintf(stderr, "CUDA state snapshot failed\n"); exit(1);
            }
        }
        return;
    }
    if (m->gm.active && !g_exact && src->l) {
        /* Restore host-RAM PCSlot snapshot into live GPU state. */
        const int bf16 = src->l[0].kv_bf16;
        if (ink2_cuda_state_init(&m->gm, &dst->gs, bf16) != 0 ||
            ink2_cuda_state_reserve(&m->gm, &dst->gs, src->len) != 0) {
            fprintf(stderr, "OOM CUDA state restore\n"); exit(1);
        }
        dst->len = dst->gs.len = src->len;
        for (int v = 0; v < c->n_state; v++) {
            const void *hK = bf16 ? (const void *)src->l[v].Kb : (const void *)src->l[v].K;
            const void *hV = bf16 ? (const void *)src->l[v].Vb : (const void *)src->l[v].V;
            if (ink2_cuda_state_restore_layer(&dst->gs.l[v], hK, hV, src->l[v].cap, src->l[v].cs, src->len) != 0) {
                fprintf(stderr, "CUDA state restore failed\n"); exit(1);
            }
        }
        return;
    }
#endif
    dst->l = calloc((size_t)c->n_state, sizeof(LState));
    if (!dst->l) { fprintf(stderr, "OOM state\n"); exit(1); }
    dst->len = src->len;
    for (int v = 0; v < c->n_state; v++) {
        const int KV = L_KV(c, v), hd = L_HD(c, v), kvdim = KV * hd;
        const int bf16 = src->l[v].kv_bf16;
        dst->l[v].kv_bf16 = bf16;
        dst->l[v].cs[0] = falloc((int64_t)kvdim * P);
        dst->l[v].cs[1] = falloc((int64_t)kvdim * P);
        dst->l[v].cs[2] = falloc((int64_t)c->D * P);
        dst->l[v].cs[3] = falloc((int64_t)c->D * P);
        memcpy(dst->l[v].cs[0], src->l[v].cs[0], (size_t)kvdim * P * sizeof(float));
        memcpy(dst->l[v].cs[1], src->l[v].cs[1], (size_t)kvdim * P * sizeof(float));
        memcpy(dst->l[v].cs[2], src->l[v].cs[2], (size_t)c->D * P * sizeof(float));
        memcpy(dst->l[v].cs[3], src->l[v].cs[3], (size_t)c->D * P * sizeof(float));
        if (c->local[v]) {
            const int cap = c->window;
            dst->l[v].cap = cap;
            if (bf16) {
                if (src->len >= cap) {
                    dst->l[v].Kb = u16alloc((int64_t)KV * cap * hd);
                    dst->l[v].Vb = u16alloc((int64_t)KV * cap * hd);
                    memcpy(dst->l[v].Kb, src->l[v].Kb, (size_t)KV * cap * hd * sizeof(uint16_t));
                    memcpy(dst->l[v].Vb, src->l[v].Vb, (size_t)KV * cap * hd * sizeof(uint16_t));
                } else {
                    dst->l[v].Kb = u16zalloc((int64_t)KV * cap * hd);
                    dst->l[v].Vb = u16zalloc((int64_t)KV * cap * hd);
                    if (src->len > 0) {
                        for (int h = 0; h < KV; h++) {
                            memcpy(dst->l[v].Kb + (int64_t)h * cap * hd, src->l[v].Kb + (int64_t)h * cap * hd, (size_t)src->len * hd * sizeof(uint16_t));
                            memcpy(dst->l[v].Vb + (int64_t)h * cap * hd, src->l[v].Vb + (int64_t)h * cap * hd, (size_t)src->len * hd * sizeof(uint16_t));
                        }
                    }
                }
            } else if (src->len >= cap) {
                dst->l[v].K = falloc((int64_t)KV * cap * hd);
                dst->l[v].V = falloc((int64_t)KV * cap * hd);
                memcpy(dst->l[v].K, src->l[v].K, (size_t)KV * cap * hd * sizeof(float));
                memcpy(dst->l[v].V, src->l[v].V, (size_t)KV * cap * hd * sizeof(float));
            } else {
                dst->l[v].K = fzalloc((int64_t)KV * cap * hd);
                dst->l[v].V = fzalloc((int64_t)KV * cap * hd);
                if (src->len > 0) {
                    for (int h = 0; h < KV; h++) {
                        memcpy(dst->l[v].K + (int64_t)h * cap * hd, src->l[v].K + (int64_t)h * cap * hd, (size_t)src->len * hd * sizeof(float));
                        memcpy(dst->l[v].V + (int64_t)h * cap * hd, src->l[v].V + (int64_t)h * cap * hd, (size_t)src->len * hd * sizeof(float));
                    }
                }
            }
        } else if (src->len > 0) {
            const int cap = src->len, scap = src->l[v].cap;
            dst->l[v].cap = cap;
            if (bf16) {
                dst->l[v].Kb = u16alloc((int64_t)KV * cap * hd);
                dst->l[v].Vb = u16alloc((int64_t)KV * cap * hd);
                for (int h = 0; h < KV; h++) {
                    memcpy(dst->l[v].Kb + (int64_t)h * cap * hd, src->l[v].Kb + (int64_t)h * scap * hd, (size_t)cap * hd * sizeof(uint16_t));
                    memcpy(dst->l[v].Vb + (int64_t)h * cap * hd, src->l[v].Vb + (int64_t)h * scap * hd, (size_t)cap * hd * sizeof(uint16_t));
                }
            } else {
                dst->l[v].K = falloc((int64_t)KV * cap * hd);
                dst->l[v].V = falloc((int64_t)KV * cap * hd);
                for (int h = 0; h < KV; h++) {
                    memcpy(dst->l[v].K + (int64_t)h * cap * hd, src->l[v].K + (int64_t)h * scap * hd, (size_t)cap * hd * sizeof(float));
                    memcpy(dst->l[v].V + (int64_t)h * cap * hd, src->l[v].V + (int64_t)h * scap * hd, (size_t)cap * hd * sizeof(float));
                }
            }
        }
    }
}

/* ---------- short convolutions ---------- */
static void sconv_static(float *seq, int S, int C, const float *w, float *state, int K) {
    const int P = K - 1;
    const float sc = (float)sqrt((double)(K + 1));
    #pragma omp parallel if (C >= 128)
    {
        float col_stk[64];
        float *col = (P + S <= 64) ? col_stk : malloc((size_t)(P + S) * sizeof(float));
        if (!col) { fprintf(stderr, "OOM\n"); exit(1); }
        #pragma omp for schedule(static)
        for (int ch = 0; ch < C; ch++) {
            for (int j = 0; j < P; j++) col[j] = state[(int64_t)ch * P + j];
            for (int t = 0; t < S; t++) col[P + t] = seq[(int64_t)t * C + ch];
            const float *wc = w + (int64_t)ch * K;
            for (int t = 0; t < S; t++) {
                float acc = 0.f;
                for (int j = 0; j < K; j++) acc += wc[j] * col[t + j];
                seq[(int64_t)t * C + ch] = (acc + col[P + t]) / sc;
            }
            for (int j = 0; j < P; j++) state[(int64_t)ch * P + j] = col[S + j];
        }
        if (col != col_stk) free(col);
    }
}

static void sconv_dynamic(float *seq, const float *xin, int S, int C, int hd,
                          const float *st, const float *wp, float *state, int K, int D) {
    const int KV = C / hd, P = K - 1;
    const float sc = (float)sqrt((double)(2 * K + 1));
    float dyn_stk[512];
    const int64_t ndyn = (int64_t)S * KV * K;
    float *dyn = (ndyn <= 512) ? dyn_stk : falloc(ndyn);
    matmul_f32(dyn, xin, wp, S, D, KV * K, g_exact);
    #pragma omp parallel if (C >= 128)
    {
        float col_stk[64];
        float *col = (P + S <= 64) ? col_stk : malloc((size_t)(P + S) * sizeof(float));
        if (!col) { fprintf(stderr, "OOM\n"); exit(1); }
        #pragma omp for schedule(static)
        for (int ch = 0; ch < C; ch++) {
            const int h = ch / hd;
            for (int j = 0; j < P; j++) col[j] = state[(int64_t)ch * P + j];
            for (int t = 0; t < S; t++) col[P + t] = seq[(int64_t)t * C + ch];
            for (int t = 0; t < S; t++) {
                const float *dw = dyn + (int64_t)t * KV * K + (int64_t)h * K;
                float acc = 0.f;
                for (int lag = 0; lag < K; lag++) acc += col[P + t - lag] * (st[(int64_t)lag * C + ch] + dw[lag]);
                seq[(int64_t)t * C + ch] = (acc + col[P + t]) / sc;
            }
            for (int j = 0; j < P; j++) state[(int64_t)ch * P + j] = col[S + j];
        }
        if (col != col_stk) free(col);
    }
    if (dyn != dyn_stk) free(dyn);
}

#if defined(__AVX512F__)
static inline __m512 ink2_load_bf16_512(const uint16_t *p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m256 ink2_load_bf16_256(const uint16_t *p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p)), 16));
}
#endif

/* ---------- attention ---------- */
static void attention(const Model *m, const Layer *L, LState *st, int li,
                      const float *xq, const float *xk, const float *xv,
                      int S, int pos0, float *out) {
    const Cfg *c = &m->c;
    const int D = c->D, H = L_HEADS(c, li), KV = L_KV(c, li), hd = L_HD(c, li), ext = L_EXT(c, li);
    const int local = c->local[li], dr = c->d_rel, qdim = H * hd, kvdim = KV * hd, group = H / KV;
    float q_stk[4096], k_stk[2048], v_stk[2048], r_stk[1024], g_stk[4096], sk_stk[128], ctx_stk[4096];
    float *q   = (S == 1 && qdim <= 4096)   ? q_stk   : falloc((int64_t)S * qdim);
    float *k   = (S == 1 && kvdim <= 2048)  ? k_stk   : falloc((int64_t)S * kvdim);
    float *vv  = (S == 1 && kvdim <= 2048)  ? v_stk   : falloc((int64_t)S * kvdim);
    float *rr  = (S == 1 && H * dr <= 1024) ? r_stk   : falloc((int64_t)S * H * dr);
    float *gt  = (S == 1 && qdim <= 4096)   ? g_stk   : falloc((int64_t)S * qdim);
    float *sk  = (S == 1 && H <= 128)       ? sk_stk  : falloc((int64_t)S * H);
    float *ctx = (S == 1 && qdim <= 4096)   ? ctx_stk : falloc((int64_t)S * qdim);
    double t_p0 = g_prof ? now_s() : 0.0;
    int fused_proj = 0;
#if defined(MOE_HAS_TILED)
    if (S == 1 && !g_exact && !L->q.d && !L->k.d && !L->v.d && !L->r.d && !L->ag.d && !L->sink.d) {
        struct { float *y; const float *x; Wt w; int O; } ps[6] = {
            { q, xq, L->q, qdim }, { k, xk, L->k, kvdim }, { vv, xv, L->v, kvdim },
            { rr, xq, L->r, H * dr }, { gt, xq, L->ag, qdim }, { sk, xq, L->sink, H }
        };
        const int blk = 64;
        int off[7]; off[0] = 0;
        for (int p = 0; p < 6; p++) off[p + 1] = off[p] + (ps[p].O + blk - 1) / blk;
        const int tot = off[6];
        #pragma omp parallel for schedule(static) if (tot >= 4)
        for (int job = 0; job < tot; job++) {
            int p = 0;
            while (job >= off[p + 1]) p++;
            int bi = job - off[p];
            int o0 = bi * blk, o1 = o0 + blk < ps[p].O ? o0 + blk : ps[p].O;
            if (ps[p].w.b) moe_bf16_gemv_range(ps[p].y, ps[p].x, ps[p].w.b, D, o0, o1);
            else           moe_f32_gemv_range(ps[p].y, ps[p].x, ps[p].w.f, D, o0, o1);
        }
        fused_proj = 1;
    }
#endif
#if defined(__AVX512F__) && defined(__AVX512BF16__)
    if (!fused_proj && S > 1 && !g_exact && !g_f32_act && D % 32 == 0 &&
        L->q.b && L->k.b && L->v.b && L->ag.b &&
        !L->q.d && !L->k.d && !L->v.d && !L->r.d && !L->ag.d && !L->sink.d) {
        uint16_t *xh_q = malloc((size_t)S * D * sizeof(uint16_t));
        uint16_t *xh_k = (xk == xq) ? xh_q : malloc((size_t)S * D * sizeof(uint16_t));
        uint16_t *xh_v = (xv == xq) ? xh_q : (xv == xk ? xh_k : malloc((size_t)S * D * sizeof(uint16_t)));
        if (!xh_q || !xh_k || !xh_v) { fprintf(stderr, "OOM\n"); exit(1); }
        #pragma omp parallel for schedule(static) if (S >= 8)
        for (int s = 0; s < S; s++) {
            moe_f32_to_bf16_rows(xh_q + (int64_t)s * D, xq + (int64_t)s * D, 1, D);
            if (xh_k != xh_q) moe_f32_to_bf16_rows(xh_k + (int64_t)s * D, xk + (int64_t)s * D, 1, D);
            if (xh_v != xh_q && xh_v != xh_k) moe_f32_to_bf16_rows(xh_v + (int64_t)s * D, xv + (int64_t)s * D, 1, D);
        }
        typedef struct { float *y; const uint16_t *xh; const uint16_t *W; int O; } BF16Proj;
        BF16Proj ps[6];
        int nps = 0;
        ps[nps++] = (BF16Proj){ q,  xh_q, L->q.b,  qdim  };
        ps[nps++] = (BF16Proj){ k,  xh_k, L->k.b,  kvdim };
        ps[nps++] = (BF16Proj){ vv, xh_v, L->v.b,  kvdim };
        if (L->r.b)    ps[nps++] = (BF16Proj){ rr, xh_q, L->r.b,    H * dr };
        ps[nps++] = (BF16Proj){ gt, xh_q, L->ag.b, qdim  };
        if (L->sink.b) ps[nps++] = (BF16Proj){ sk, xh_q, L->sink.b, H      };
        int off[7]; off[0] = 0;
        for (int p = 0; p < nps; p++) off[p + 1] = off[p] + (ps[p].O + MOE_TO - 1) / MOE_TO;
        const int tot = off[nps];
        const int ch = S <= 128 ? S : 128;
        #pragma omp parallel if (MOE_MM_PAR(S, qdim))
        {
            for (int s0 = 0; s0 < S; s0 += ch) {
                const int sn = S - s0 < ch ? S - s0 : ch;
                #pragma omp for schedule(static) nowait
                for (int job = 0; job < tot; job++) {
                    int p = 0;
                    while (job >= off[p + 1]) p++;
                    int t = job - off[p];
                    int o = t * MOE_TO, mo = ps[p].O - o < MOE_TO ? ps[p].O - o : MOE_TO;
                    moe_tile_bf16(ps[p].y + (int64_t)s0 * ps[p].O + o, ps[p].O,
                                  ps[p].xh + (int64_t)s0 * D, D, sn, D,
                                  ps[p].W + (int64_t)o * D, D, mo, NULL);
                }
            }
        }
        if (xh_v != xh_q && xh_v != xh_k) free(xh_v);
        if (xh_k != xh_q) free(xh_k);
        free(xh_q);
        if (!L->r.b)    mmw(rr, xq, L->r,    S, D, H * dr);
        if (!L->sink.b) mmw(sk, xq, L->sink, S, D, H);
        fused_proj = 1;
    }
#endif
#if defined(MOE_HAS_TILED)
    if (!fused_proj && S > 1 && !g_exact && !L->q.d && !L->k.d && !L->v.d && !L->r.d && !L->ag.d && !L->sink.d) {
        struct { float *y; const float *x; Wt w; int O; } ps[6] = {
            { q, xq, L->q, qdim }, { k, xk, L->k, kvdim }, { vv, xv, L->v, kvdim },
            { rr, xq, L->r, H * dr }, { gt, xq, L->ag, qdim }, { sk, xq, L->sink, H }
        };
        int off[7]; off[0] = 0;
        for (int p = 0; p < 6; p++) off[p + 1] = off[p] + (ps[p].O + MOE_TO - 1) / MOE_TO;
        const int tot = off[6];
        #pragma omp parallel if (MOE_MM_PAR(S, qdim))
        {
            float wf_stk[MOE_TO * 4096];
            float *wf = D <= 4096 ? wf_stk : falloc((int64_t)MOE_TO * D);
            for (int s0 = 0; s0 < S; s0 += MOE_SCHUNK) {
                const int sn = S - s0 < MOE_SCHUNK ? S - s0 : MOE_SCHUNK;
                #pragma omp for schedule(static) nowait
                for (int job = 0; job < tot; job++) {
                    int p = 0;
                    while (job >= off[p + 1]) p++;
                    int t = job - off[p];
                    int o = t * MOE_TO, mo = ps[p].O - o < MOE_TO ? ps[p].O - o : MOE_TO;
                    const float *w;
                    if (ps[p].w.b) { moe_deq_bf16(wf, ps[p].w.b, NULL, o, mo, D); w = wf; }
                    else           { w = ps[p].w.f + (int64_t)o * D; }
                    moe_tile(ps[p].y + (int64_t)s0 * ps[p].O + o, ps[p].O,
                             ps[p].x + (int64_t)s0 * D, D, sn, D, w, D, mo, NULL);
                }
            }
            if (D > 4096) free(wf);
        }
        fused_proj = 1;
    }
#endif
    if (!fused_proj) {
        mmw(q,  xq, L->q,  S, D, qdim);
        mmw(k,  xk, L->k,  S, D, kvdim);
        mmw(vv, xv, L->v,  S, D, kvdim);
        mmw(rr, xq, L->r,  S, D, H * dr);
        mmw(gt, xq, L->ag, S, D, qdim);
        mmw(sk, xq, L->sink, S, D, H);
    }
    if (g_prof) g_t_aproj += now_s() - t_p0;

    double t_c0 = g_prof ? now_s() : 0.0;
    if (local) {
        sconv_static(k,  S, kvdim, L->k_cw, st->cs[0], c->conv_k);
        sconv_static(vv, S, kvdim, L->v_cw, st->cs[1], c->conv_k);
    } else {
        sconv_dynamic(k,  xk, S, kvdim, hd, L->k_st, L->k_wp, st->cs[0], c->conv_k, D);
        sconv_dynamic(vv, xv, S, kvdim, hd, L->v_st, L->v_wp, st->cs[1], c->conv_k, D);
    }
    if (g_prof) g_t_conv += now_s() - t_c0;

    double t_s0 = g_prof ? now_s() : 0.0;
    #pragma omp parallel for schedule(static) if (S >= 4)
    for (int s = 0; s < S; s++) {
        for (int h = 0; h < H; h++) {
            l2clip_row(q  + (int64_t)s * qdim + h * hd, L->q_clip + (int64_t)h * hd, hd, c->qk_clip);
            l2clip_row(rr + (int64_t)s * H * dr + h * dr, L->r_clip + (int64_t)h * dr, dr, c->rel_clip);
        }
        for (int h = 0; h < KV; h++) {
            l2clip_row(k  + (int64_t)s * kvdim + h * hd, NULL, hd, c->qk_clip);
            unorm_row(vv  + (int64_t)s * kvdim + h * hd, vv + (int64_t)s * kvdim + h * hd, hd, c->eps);
        }
    }

    const int kv_bf16 = st->kv_bf16;
    uint16_t kb_stk[2048], vb_stk[2048];
    uint16_t *k_bf16 = NULL, *v_bf16 = NULL;
    if (kv_bf16) {
        k_bf16 = (S == 1 && kvdim <= 2048) ? kb_stk : u16alloc((int64_t)S * kvdim);
        v_bf16 = (S == 1 && kvdim <= 2048) ? vb_stk : u16alloc((int64_t)S * kvdim);
        #pragma omp parallel for schedule(static) if (S >= 4)
        for (int s = 0; s < S; s++) {
            ink2_f32_to_bf16_vec(k_bf16 + (int64_t)s * kvdim, k  + (int64_t)s * kvdim, kvdim);
            ink2_f32_to_bf16_vec(v_bf16 + (int64_t)s * kvdim, vv + (int64_t)s * kvdim, kvdim);
        }
    }

    const int stride = st->cap;
    const float scale = (float)(1.0 / sqrt((double)hd));
    const int max_n = local ? c->window : (pos0 + S);

#if defined(__AVX512F__)
    if (!g_exact && hd == 128 && group <= 8) {
        const int64_t nrl_tot = (int64_t)group * ext;
        const int64_t nsc_tot = (int64_t)group * (max_n > 0 ? max_n : 1);
        #pragma omp parallel if (KV * S >= 4)
        {
            float rl_stk[4096], sc_stk[16384];
            float *rl_all = (nrl_tot <= 4096)  ? rl_stk : malloc((size_t)nrl_tot * sizeof(float));
            float *sc_all = (nsc_tot <= 16384) ? sc_stk : malloc((size_t)nsc_tot * sizeof(float));
            if (!rl_all || !sc_all) { fprintf(stderr, "OOM\n"); exit(1); }
            #pragma omp for collapse(2) schedule(static, 1)
            for (int g = 0; g < KV; g++) {
                for (int s = 0; s < S; s++) {
                    const int qpos = pos0 + s;
                    const int t0 = local && qpos - c->window + 1 > 0 ? qpos - c->window + 1 : 0;
                    const int tb = pos0 > t0 ? pos0 : t0;
                    const int n = qpos - t0 + 1;
                    const int n_rel = n < ext ? n : ext;
                    float tau = 1.f;
                    if (!local && c->log_floor > 0) {
                        double en = (double)(qpos + 1) / c->log_floor;
                        if (en > 1.0) tau = 1.f + c->log_alpha * (float)log(en);
                    }
                    const float *qvs[8];
                    float mx[8], den[8], sink_h[8];
                    for (int hh = 0; hh < group; hh++) {
                        const int h = g * group + hh;
                        qvs[hh] = q + (int64_t)s * qdim + h * 128;
                        sink_h[hh] = sk[(int64_t)s * H + h];
                        mx[hh] = sink_h[hh];
                        const float *rv = rr + (int64_t)s * H * dr + h * dr;
                        float *rl = rl_all + (int64_t)hh * ext;
                        const float rv0 = rv[0];
                        const float *rp0 = L->relp;
                        for (int e = 0; e < n_rel; e++) rl[e] = rv0 * rp0[e];
                        for (int d = 1; d < dr; d++) {
                            const float rvd = rv[d];
                            const float *rpd = L->relp + (int64_t)d * ext;
                            for (int e = 0; e < n_rel; e++) rl[e] += rvd * rpd[e];
                        }
                    }
                    if (kv_bf16) {
                        const uint16_t *Khb = st->Kb + (int64_t)g * stride * 128;
                        const uint16_t *Vhb = st->Vb + (int64_t)g * stride * 128;
                        const uint16_t *Kbb = k_bf16 + (int64_t)g * 128;
                        const uint16_t *Vbb = v_bf16 + (int64_t)g * 128;
#if defined(__AVX512BF16__)
                        if (!g_f32_act) {
                            if (group == 3) {
                                const float *q0 = qvs[0], *q1 = qvs[1], *q2 = qvs[2];
                                __m512bh q00 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q0 + 16),  _mm512_loadu_ps(q0));
                                __m512bh q01 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q0 + 48),  _mm512_loadu_ps(q0 + 32));
                                __m512bh q02 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q0 + 80),  _mm512_loadu_ps(q0 + 64));
                                __m512bh q03 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q0 + 112), _mm512_loadu_ps(q0 + 96));
                                __m512bh q10 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q1 + 16),  _mm512_loadu_ps(q1));
                                __m512bh q11 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q1 + 48),  _mm512_loadu_ps(q1 + 32));
                                __m512bh q12 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q1 + 80),  _mm512_loadu_ps(q1 + 64));
                                __m512bh q13 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q1 + 112), _mm512_loadu_ps(q1 + 96));
                                __m512bh q20 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q2 + 16),  _mm512_loadu_ps(q2));
                                __m512bh q21 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q2 + 48),  _mm512_loadu_ps(q2 + 32));
                                __m512bh q22 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q2 + 80),  _mm512_loadu_ps(q2 + 64));
                                __m512bh q23 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(q2 + 112), _mm512_loadu_ps(q2 + 96));
                                const float *rl0 = rl_all, *rl1 = rl_all + ext, *rl2 = rl_all + (int64_t)2 * ext;
                                float *sc0 = sc_all, *sc1 = sc_all + max_n, *sc2 = sc_all + (int64_t)2 * max_n;
                                float mx0 = mx[0], mx1 = mx[1], mx2 = mx[2];
                                for (int t = t0; t <= qpos; t++) {
                                    const uint16_t *kv = t < tb ? Khb + (int64_t)(local ? t % stride : t) * 128
                                                                : Kbb + (int64_t)(t - pos0) * kvdim;
                                    const int dist = qpos - t, idx = t - t0;
                                    __m512bh k0 = (__m512bh)_mm512_loadu_si512(kv);
                                    __m512bh k1 = (__m512bh)_mm512_loadu_si512(kv + 32);
                                    __m512bh k2 = (__m512bh)_mm512_loadu_si512(kv + 64);
                                    __m512bh k3 = (__m512bh)_mm512_loadu_si512(kv + 96);
                                    __m512 a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q00, k0);
                                    __m512 a1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q10, k0);
                                    __m512 a2 = _mm512_dpbf16_ps(_mm512_setzero_ps(), q20, k0);
                                    a0 = _mm512_dpbf16_ps(a0, q01, k1); a1 = _mm512_dpbf16_ps(a1, q11, k1); a2 = _mm512_dpbf16_ps(a2, q21, k1);
                                    a0 = _mm512_dpbf16_ps(a0, q02, k2); a1 = _mm512_dpbf16_ps(a1, q12, k2); a2 = _mm512_dpbf16_ps(a2, q22, k2);
                                    a0 = _mm512_dpbf16_ps(a0, q03, k3); a1 = _mm512_dpbf16_ps(a1, q13, k3); a2 = _mm512_dpbf16_ps(a2, q23, k3);
                                    float lg0 = tau * (_mm512_reduce_add_ps(a0) * scale + (dist < ext ? rl0[dist] : 0.f));
                                    float lg1 = tau * (_mm512_reduce_add_ps(a1) * scale + (dist < ext ? rl1[dist] : 0.f));
                                    float lg2 = tau * (_mm512_reduce_add_ps(a2) * scale + (dist < ext ? rl2[dist] : 0.f));
                                    sc0[idx] = lg0; if (lg0 > mx0) mx0 = lg0;
                                    sc1[idx] = lg1; if (lg1 > mx1) mx1 = lg1;
                                    sc2[idx] = lg2; if (lg2 > mx2) mx2 = lg2;
                                }
                                mx[0] = mx0; mx[1] = mx1; mx[2] = mx2;
                            } else {
                                __m512bh qh[8][4];
                                for (int hh = 0; hh < group; hh++) {
                                    const float *qv = qvs[hh];
                                    qh[hh][0] = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(qv + 16),  _mm512_loadu_ps(qv));
                                    qh[hh][1] = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(qv + 48),  _mm512_loadu_ps(qv + 32));
                                    qh[hh][2] = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(qv + 80),  _mm512_loadu_ps(qv + 64));
                                    qh[hh][3] = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(qv + 112), _mm512_loadu_ps(qv + 96));
                                }
                                for (int t = t0; t <= qpos; t++) {
                                    const uint16_t *kv = t < tb ? Khb + (int64_t)(local ? t % stride : t) * 128
                                                                : Kbb + (int64_t)(t - pos0) * kvdim;
                                    const int dist = qpos - t;
                                    __m512bh k0 = (__m512bh)_mm512_loadu_si512(kv);
                                    __m512bh k1 = (__m512bh)_mm512_loadu_si512(kv + 32);
                                    __m512bh k2 = (__m512bh)_mm512_loadu_si512(kv + 64);
                                    __m512bh k3 = (__m512bh)_mm512_loadu_si512(kv + 96);
                                    for (int hh = 0; hh < group; hh++) {
                                        __m512 a0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), qh[hh][0], k0);
                                        a0 = _mm512_dpbf16_ps(a0, qh[hh][1], k1);
                                        a0 = _mm512_dpbf16_ps(a0, qh[hh][2], k2);
                                        a0 = _mm512_dpbf16_ps(a0, qh[hh][3], k3);
                                        float rb = dist < ext ? rl_all[(int64_t)hh * ext + dist] : 0.f;
                                        float lg = tau * (_mm512_reduce_add_ps(a0) * scale + rb);
                                        sc_all[(int64_t)hh * max_n + (t - t0)] = lg;
                                        if (lg > mx[hh]) mx[hh] = lg;
                                    }
                                }
                            }
                        } else
#endif
                        {
                            for (int t = t0; t <= qpos; t++) {
                                const uint16_t *kv = t < tb ? Khb + (int64_t)(local ? t % stride : t) * 128
                                                            : Kbb + (int64_t)(t - pos0) * kvdim;
                                const int dist = qpos - t;
                                const __m512 k0 = ink2_load_bf16_512(kv),       k1 = ink2_load_bf16_512(kv + 16);
                                const __m512 k2 = ink2_load_bf16_512(kv + 32),  k3 = ink2_load_bf16_512(kv + 48);
                                const __m512 k4 = ink2_load_bf16_512(kv + 64),  k5 = ink2_load_bf16_512(kv + 80);
                                const __m512 k6 = ink2_load_bf16_512(kv + 96),  k7 = ink2_load_bf16_512(kv + 112);
                                for (int hh = 0; hh < group; hh++) {
                                    const float *qv = qvs[hh];
                                    __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(qv),      k0);
                                    __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(qv + 16), k1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 32),  k2, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 48),  k3, a1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 64),  k4, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 80),  k5, a1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 96),  k6, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 112), k7, a1);
                                    float dp = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
                                    float rb = dist < ext ? rl_all[(int64_t)hh * ext + dist] : 0.f;
                                    float lg = tau * (dp * scale + rb);
                                    sc_all[(int64_t)hh * max_n + (t - t0)] = lg;
                                    if (lg > mx[hh]) mx[hh] = lg;
                                }
                            }
                        }
                        for (int hh = 0; hh < group; hh++) {
                            float *sc = sc_all + (int64_t)hh * max_n;
                            const float mxh = mx[hh];
                            __m512 vmx = _mm512_set1_ps(mxh);
                            __m512 vsum = _mm512_setzero_ps();
                            int j = 0;
                            for (; j + 16 <= n; j += 16) {
                                __m512 e = ink2_exp512(_mm512_sub_ps(_mm512_loadu_ps(sc + j), vmx));
                                _mm512_storeu_ps(sc + j, e);
                                vsum = _mm512_add_ps(vsum, e);
                            }
                            float d_acc = expf(sink_h[hh] - mxh) + _mm512_reduce_add_ps(vsum);
                            for (; j < n; j++) { sc[j] = expf(sc[j] - mxh); d_acc += sc[j]; }
                            den[hh] = d_acc;
                        }
                        if (group == 3) {
                            __m512 c0[8], c1[8], c2[8];
                            for (int i = 0; i < 8; i++) c0[i] = c1[i] = c2[i] = _mm512_setzero_ps();
                            const float *sc0 = sc_all, *sc1 = sc_all + max_n, *sc2 = sc_all + (int64_t)2 * max_n;
                            for (int t = t0; t <= qpos; t++) {
                                const uint16_t *vrow = t < tb ? Vhb + (int64_t)(local ? t % stride : t) * 128
                                                              : Vbb + (int64_t)(t - pos0) * kvdim;
                                const int idx = t - t0;
                                const __m512 a0 = _mm512_set1_ps(sc0[idx]);
                                const __m512 a1 = _mm512_set1_ps(sc1[idx]);
                                const __m512 a2 = _mm512_set1_ps(sc2[idx]);
                                for (int i = 0; i < 8; i += 2) {
                                    __m512 v0 = ink2_load_bf16_512(vrow + i * 16);
                                    __m512 v1 = ink2_load_bf16_512(vrow + (i + 1) * 16);
                                    c0[i]     = _mm512_fmadd_ps(a0, v0, c0[i]);
                                    c0[i + 1] = _mm512_fmadd_ps(a0, v1, c0[i + 1]);
                                    c1[i]     = _mm512_fmadd_ps(a1, v0, c1[i]);
                                    c1[i + 1] = _mm512_fmadd_ps(a1, v1, c1[i + 1]);
                                    c2[i]     = _mm512_fmadd_ps(a2, v0, c2[i]);
                                    c2[i + 1] = _mm512_fmadd_ps(a2, v1, c2[i + 1]);
                                }
                            }
                            __m512 *cs[3] = { c0, c1, c2 };
                            for (int hh = 0; hh < 3; hh++) {
                                const int h = g * 3 + hh;
                                float *cx = ctx + (int64_t)s * qdim + h * 128;
                                const float *gr = gt + (int64_t)s * qdim + h * 128;
                                const __m512 vinv = _mm512_set1_ps(1.f / den[hh]);
                                for (int i = 0; i < 8; i++)
                                    _mm512_storeu_ps(cx + i * 16,
                                        _mm512_mul_ps(_mm512_mul_ps(cs[hh][i], vinv),
                                                      ink2_sigmoid512(_mm512_loadu_ps(gr + i * 16))));
                            }
                        } else {
                            for (int hh = 0; hh < group; hh++) {
                                float *cx = ctx + (int64_t)s * qdim + (g * group + hh) * 128;
                                memset(cx, 0, 128 * sizeof(float));
                            }
                            for (int t = t0; t <= qpos; t++) {
                                const uint16_t *vrow = t < tb ? Vhb + (int64_t)(local ? t % stride : t) * 128
                                                              : Vbb + (int64_t)(t - pos0) * kvdim;
                                __m512 vv8[8];
                                for (int i = 0; i < 8; i++) vv8[i] = ink2_load_bf16_512(vrow + i * 16);
                                const int idx = t - t0;
                                for (int hh = 0; hh < group; hh++) {
                                    float *cx = ctx + (int64_t)s * qdim + (g * group + hh) * 128;
                                    __m512 va = _mm512_set1_ps(sc_all[(int64_t)hh * max_n + idx]);
                                    for (int i = 0; i < 8; i++)
                                        _mm512_storeu_ps(cx + i * 16,
                                            _mm512_fmadd_ps(va, vv8[i], _mm512_loadu_ps(cx + i * 16)));
                                }
                            }
                            for (int hh = 0; hh < group; hh++) {
                                const int h = g * group + hh;
                                float *cx = ctx + (int64_t)s * qdim + h * 128;
                                const float *gr = gt + (int64_t)s * qdim + h * 128;
                                const __m512 vinv = _mm512_set1_ps(1.f / den[hh]);
                                for (int i = 0; i < 8; i++)
                                    _mm512_storeu_ps(cx + i * 16,
                                        _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(cx + i * 16), vinv),
                                                      ink2_sigmoid512(_mm512_loadu_ps(gr + i * 16))));
                            }
                        }
                    } else {
                        const float *Kh = st->K + (int64_t)g * stride * 128;
                        const float *Vh = st->V + (int64_t)g * stride * 128;
                        const float *Kb = k  + (int64_t)g * 128;
                        const float *Vb = vv + (int64_t)g * 128;
                        /* Single pass over K shared across all query heads in this KV group */
                        for (int t = t0; t <= qpos; t++) {
                            const float *kv = t < tb ? Kh + (int64_t)(local ? t % stride : t) * 128
                                                     : Kb + (int64_t)(t - pos0) * kvdim;
                            const int dist = qpos - t;
                            const __m512 k0 = _mm512_loadu_ps(kv),       k1 = _mm512_loadu_ps(kv + 16);
                            const __m512 k2 = _mm512_loadu_ps(kv + 32),  k3 = _mm512_loadu_ps(kv + 48);
                            const __m512 k4 = _mm512_loadu_ps(kv + 64),  k5 = _mm512_loadu_ps(kv + 80);
                            const __m512 k6 = _mm512_loadu_ps(kv + 96),  k7 = _mm512_loadu_ps(kv + 112);
                            for (int hh = 0; hh < group; hh++) {
                                const float *qv = qvs[hh];
                                __m512 a0 = _mm512_mul_ps(_mm512_loadu_ps(qv),      k0);
                                __m512 a1 = _mm512_mul_ps(_mm512_loadu_ps(qv + 16), k1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 32),  k2, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 48),  k3, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 64),  k4, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 80),  k5, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 96),  k6, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qv + 112), k7, a1);
                                float dp = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
                                float rb = dist < ext ? rl_all[(int64_t)hh * ext + dist] : 0.f;
                                float lg = tau * (dp * scale + rb);
                                sc_all[(int64_t)hh * max_n + (t - t0)] = lg;
                                if (lg > mx[hh]) mx[hh] = lg;
                            }
                        }
                        for (int hh = 0; hh < group; hh++) {
                            float *sc = sc_all + (int64_t)hh * max_n;
                            const float mxh = mx[hh];
                            __m512 vmx = _mm512_set1_ps(mxh);
                            __m512 vsum = _mm512_setzero_ps();
                            int j = 0;
                            for (; j + 16 <= n; j += 16) {
                                __m512 e = ink2_exp512(_mm512_sub_ps(_mm512_loadu_ps(sc + j), vmx));
                                _mm512_storeu_ps(sc + j, e);
                                vsum = _mm512_add_ps(vsum, e);
                            }
                            float d_acc = expf(sink_h[hh] - mxh) + _mm512_reduce_add_ps(vsum);
                            for (; j < n; j++) { sc[j] = expf(sc[j] - mxh); d_acc += sc[j]; }
                            den[hh] = d_acc;
                        }
                        /* Single pass over V shared across all query heads in this KV group */
                        if (group == 3) {
                            __m512 c0[8], c1[8], c2[8];
                            for (int i = 0; i < 8; i++) c0[i] = c1[i] = c2[i] = _mm512_setzero_ps();
                            const float *sc0 = sc_all, *sc1 = sc_all + max_n, *sc2 = sc_all + (int64_t)2 * max_n;
                            for (int t = t0; t <= qpos; t++) {
                                const float *vrow = t < tb ? Vh + (int64_t)(local ? t % stride : t) * 128
                                                           : Vb + (int64_t)(t - pos0) * kvdim;
                                const int idx = t - t0;
                                const __m512 a0 = _mm512_set1_ps(sc0[idx]);
                                const __m512 a1 = _mm512_set1_ps(sc1[idx]);
                                const __m512 a2 = _mm512_set1_ps(sc2[idx]);
                                for (int i = 0; i < 8; i += 2) {
                                    __m512 v0 = _mm512_loadu_ps(vrow + i * 16);
                                    __m512 v1 = _mm512_loadu_ps(vrow + (i + 1) * 16);
                                    c0[i]     = _mm512_fmadd_ps(a0, v0, c0[i]);
                                    c0[i + 1] = _mm512_fmadd_ps(a0, v1, c0[i + 1]);
                                    c1[i]     = _mm512_fmadd_ps(a1, v0, c1[i]);
                                    c1[i + 1] = _mm512_fmadd_ps(a1, v1, c1[i + 1]);
                                    c2[i]     = _mm512_fmadd_ps(a2, v0, c2[i]);
                                    c2[i + 1] = _mm512_fmadd_ps(a2, v1, c2[i + 1]);
                                }
                            }
                            __m512 *cs[3] = { c0, c1, c2 };
                            for (int hh = 0; hh < 3; hh++) {
                                const int h = g * 3 + hh;
                                float *cx = ctx + (int64_t)s * qdim + h * 128;
                                const float *gr = gt + (int64_t)s * qdim + h * 128;
                                const __m512 vinv = _mm512_set1_ps(1.f / den[hh]);
                                for (int i = 0; i < 8; i++)
                                    _mm512_storeu_ps(cx + i * 16,
                                        _mm512_mul_ps(_mm512_mul_ps(cs[hh][i], vinv),
                                                      ink2_sigmoid512(_mm512_loadu_ps(gr + i * 16))));
                            }
                        } else {
                            for (int hh = 0; hh < group; hh++) {
                                float *cx = ctx + (int64_t)s * qdim + (g * group + hh) * 128;
                                memset(cx, 0, 128 * sizeof(float));
                            }
                            for (int t = t0; t <= qpos; t++) {
                                const float *vrow = t < tb ? Vh + (int64_t)(local ? t % stride : t) * 128
                                                           : Vb + (int64_t)(t - pos0) * kvdim;
                                const int idx = t - t0;
                                for (int hh = 0; hh < group; hh++) {
                                    float *cx = ctx + (int64_t)s * qdim + (g * group + hh) * 128;
                                    __m512 va = _mm512_set1_ps(sc_all[(int64_t)hh * max_n + idx]);
                                    for (int i = 0; i < 8; i++)
                                        _mm512_storeu_ps(cx + i * 16,
                                            _mm512_fmadd_ps(va, _mm512_loadu_ps(vrow + i * 16), _mm512_loadu_ps(cx + i * 16)));
                                }
                            }
                            for (int hh = 0; hh < group; hh++) {
                                const int h = g * group + hh;
                                float *cx = ctx + (int64_t)s * qdim + h * 128;
                                const float *gr = gt + (int64_t)s * qdim + h * 128;
                                const __m512 vinv = _mm512_set1_ps(1.f / den[hh]);
                                for (int i = 0; i < 8; i++)
                                    _mm512_storeu_ps(cx + i * 16,
                                        _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(cx + i * 16), vinv),
                                                      ink2_sigmoid512(_mm512_loadu_ps(gr + i * 16))));
                            }
                        }
                    }
                }
            }
            if (rl_all != rl_stk) free(rl_all);
            if (sc_all != sc_stk) free(sc_all);
        }
    } else
#elif defined(__AVX2__) && defined(__FMA__)
    if (!g_exact && hd == 128 && group <= 8) {
        const int64_t nrl_tot = (int64_t)group * ext;
        const int64_t nsc_tot = (int64_t)group * (max_n > 0 ? max_n : 1);
        #pragma omp parallel if (KV * S >= 4)
        {
            float rl_stk[4096], sc_stk[16384];
            float *rl_all = (nrl_tot <= 4096)  ? rl_stk : malloc((size_t)nrl_tot * sizeof(float));
            float *sc_all = (nsc_tot <= 16384) ? sc_stk : malloc((size_t)nsc_tot * sizeof(float));
            if (!rl_all || !sc_all) { fprintf(stderr, "OOM\n"); exit(1); }
            #pragma omp for collapse(2) schedule(static, 1)
            for (int g = 0; g < KV; g++) {
                for (int s = 0; s < S; s++) {
                    const int qpos = pos0 + s;
                    const int t0 = local && qpos - c->window + 1 > 0 ? qpos - c->window + 1 : 0;
                    const int tb = pos0 > t0 ? pos0 : t0;
                    const int n = qpos - t0 + 1;
                    const int n_rel = n < ext ? n : ext;
                    float tau = 1.f;
                    if (!local && c->log_floor > 0) {
                        double en = (double)(qpos + 1) / c->log_floor;
                        if (en > 1.0) tau = 1.f + c->log_alpha * (float)log(en);
                    }
                    const float *qvs[8];
                    float mx[8], den[8], sink_h[8];
                    for (int hh = 0; hh < group; hh++) {
                        const int h = g * group + hh;
                        qvs[hh] = q + (int64_t)s * qdim + h * 128;
                        sink_h[hh] = sk[(int64_t)s * H + h];
                        mx[hh] = sink_h[hh];
                        const float *rv = rr + (int64_t)s * H * dr + h * dr;
                        float *rl = rl_all + (int64_t)hh * ext;
                        const float rv0 = rv[0];
                        const float *rp0 = L->relp;
                        for (int e = 0; e < n_rel; e++) rl[e] = rv0 * rp0[e];
                        for (int d = 1; d < dr; d++) {
                            const float rvd = rv[d];
                            const float *rpd = L->relp + (int64_t)d * ext;
                            for (int e = 0; e < n_rel; e++) rl[e] += rvd * rpd[e];
                        }
                    }
                    if (kv_bf16) {
                        const uint16_t *Khb = st->Kb + (int64_t)g * stride * 128;
                        const uint16_t *Vhb = st->Vb + (int64_t)g * stride * 128;
                        const uint16_t *Kbb = k_bf16 + (int64_t)g * 128;
                        const uint16_t *Vbb = v_bf16 + (int64_t)g * 128;
                        for (int t = t0; t <= qpos; t++) {
                            const uint16_t *kv = t < tb ? Khb + (int64_t)(local ? t % stride : t) * 128
                                                        : Kbb + (int64_t)(t - pos0) * kvdim;
                            const int dist = qpos - t;
                            if (group == 3) {
                                const float *q0 = qvs[0], *q1 = qvs[1], *q2 = qvs[2];
                                __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
                                __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
                                __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
                                for (int i = 0; i < 128; i += 16) {
                                    __m256 k0 = ink2_load_bf16_256(kv + i);
                                    __m256 k1 = ink2_load_bf16_256(kv + i + 8);
                                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i),     k0, a0);
                                    b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i + 8), k1, b0);
                                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i),     k0, a1);
                                    b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i + 8), k1, b1);
                                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i),     k0, a2);
                                    b2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i + 8), k1, b2);
                                }
                                float lg0 = tau * (moe_hsum256(_mm256_add_ps(a0, b0)) * scale + (dist < ext ? rl_all[dist] : 0.f));
                                float lg1 = tau * (moe_hsum256(_mm256_add_ps(a1, b1)) * scale + (dist < ext ? rl_all[ext + dist] : 0.f));
                                float lg2 = tau * (moe_hsum256(_mm256_add_ps(a2, b2)) * scale + (dist < ext ? rl_all[(int64_t)2 * ext + dist] : 0.f));
                                const int idx = t - t0;
                                sc_all[idx] = lg0; if (lg0 > mx[0]) mx[0] = lg0;
                                sc_all[max_n + idx] = lg1; if (lg1 > mx[1]) mx[1] = lg1;
                                sc_all[(int64_t)2 * max_n + idx] = lg2; if (lg2 > mx[2]) mx[2] = lg2;
                            } else {
                                float kf[128];
                                for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(kf + i, ink2_load_bf16_256(kv + i));
                                for (int hh = 0; hh < group; hh++) {
                                    const float *qv = qvs[hh];
                                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                    for (int i = 0; i < 128; i += 16) {
                                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + i),     _mm256_loadu_ps(kf + i),     a0);
                                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + i + 8), _mm256_loadu_ps(kf + i + 8), a1);
                                    }
                                    float rb = dist < ext ? rl_all[(int64_t)hh * ext + dist] : 0.f;
                                    float lg = tau * (moe_hsum256(_mm256_add_ps(a0, a1)) * scale + rb);
                                    sc_all[(int64_t)hh * max_n + (t - t0)] = lg;
                                    if (lg > mx[hh]) mx[hh] = lg;
                                }
                            }
                        }
                        for (int hh = 0; hh < group; hh++) {
                            float *sc = sc_all + (int64_t)hh * max_n;
                            const float mxh = mx[hh];
                            __m256 vmx = _mm256_set1_ps(mxh), vsum = _mm256_setzero_ps();
                            int j = 0;
                            for (; j + 8 <= n; j += 8) {
                                __m256 e = ink2_exp256(_mm256_sub_ps(_mm256_loadu_ps(sc + j), vmx));
                                _mm256_storeu_ps(sc + j, e);
                                vsum = _mm256_add_ps(vsum, e);
                            }
                            float d_acc = expf(sink_h[hh] - mxh) + moe_hsum256(vsum);
                            for (; j < n; j++) { sc[j] = expf(sc[j] - mxh); d_acc += sc[j]; }
                            den[hh] = d_acc;
                        }
                        for (int hh = 0; hh < group; hh++)
                            memset(ctx + (int64_t)s * qdim + (g * group + hh) * 128, 0, 128 * sizeof(float));
                        if (group == 3) {
                            float *cx0 = ctx + (int64_t)s * qdim + (g * 3) * 128;
                            float *cx1 = cx0 + 128, *cx2 = cx0 + 256;
                            const float *sc0 = sc_all, *sc1 = sc_all + max_n, *sc2 = sc_all + (int64_t)2 * max_n;
                            for (int t = t0; t <= qpos; t++) {
                                const uint16_t *vrow = t < tb ? Vhb + (int64_t)(local ? t % stride : t) * 128
                                                              : Vbb + (int64_t)(t - pos0) * kvdim;
                                const int idx = t - t0;
                                __m256 a0 = _mm256_set1_ps(sc0[idx]), a1 = _mm256_set1_ps(sc1[idx]), a2 = _mm256_set1_ps(sc2[idx]);
                                for (int i = 0; i < 128; i += 8) {
                                    __m256 v0 = ink2_load_bf16_256(vrow + i);
                                    _mm256_storeu_ps(cx0 + i, _mm256_fmadd_ps(a0, v0, _mm256_loadu_ps(cx0 + i)));
                                    _mm256_storeu_ps(cx1 + i, _mm256_fmadd_ps(a1, v0, _mm256_loadu_ps(cx1 + i)));
                                    _mm256_storeu_ps(cx2 + i, _mm256_fmadd_ps(a2, v0, _mm256_loadu_ps(cx2 + i)));
                                }
                            }
                        } else {
                            for (int t = t0; t <= qpos; t++) {
                                const uint16_t *vrow = t < tb ? Vhb + (int64_t)(local ? t % stride : t) * 128
                                                              : Vbb + (int64_t)(t - pos0) * kvdim;
                                float vf[128];
                                for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(vf + i, ink2_load_bf16_256(vrow + i));
                                const int idx = t - t0;
                                for (int hh = 0; hh < group; hh++) {
                                    float *cx = ctx + (int64_t)s * qdim + (g * group + hh) * 128;
                                    __m256 va = _mm256_set1_ps(sc_all[(int64_t)hh * max_n + idx]);
                                    for (int i = 0; i < 128; i += 8)
                                        _mm256_storeu_ps(cx + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(vf + i), _mm256_loadu_ps(cx + i)));
                                }
                            }
                        }
                        for (int hh = 0; hh < group; hh++) {
                            const int h = g * group + hh;
                            float *cx = ctx + (int64_t)s * qdim + h * 128;
                            const float *gr = gt + (int64_t)s * qdim + h * 128;
                            const __m256 vinv = _mm256_set1_ps(1.f / den[hh]);
                            for (int i = 0; i < 128; i += 8)
                                _mm256_storeu_ps(cx + i,
                                    _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(cx + i), vinv),
                                                  ink2_sigmoid256(_mm256_loadu_ps(gr + i))));
                        }
                    } else {
                        const float *Kh = st->K + (int64_t)g * stride * 128;
                        const float *Vh = st->V + (int64_t)g * stride * 128;
                        const float *Kb = k  + (int64_t)g * 128;
                        const float *Vb = vv + (int64_t)g * 128;
                        for (int t = t0; t <= qpos; t++) {
                            const float *kv = t < tb ? Kh + (int64_t)(local ? t % stride : t) * 128
                                                     : Kb + (int64_t)(t - pos0) * kvdim;
                            const int dist = qpos - t;
                            if (group == 3) {
                                const float *q0 = qvs[0], *q1 = qvs[1], *q2 = qvs[2];
                                __m256 a0 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps();
                                __m256 a1 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
                                __m256 a2 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps();
                                for (int i = 0; i < 128; i += 16) {
                                    __m256 k0 = _mm256_loadu_ps(kv + i);
                                    __m256 k1 = _mm256_loadu_ps(kv + i + 8);
                                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i),     k0, a0);
                                    b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i + 8), k1, b0);
                                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i),     k0, a1);
                                    b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i + 8), k1, b1);
                                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i),     k0, a2);
                                    b2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i + 8), k1, b2);
                                }
                                float lg0 = tau * (moe_hsum256(_mm256_add_ps(a0, b0)) * scale + (dist < ext ? rl_all[dist] : 0.f));
                                float lg1 = tau * (moe_hsum256(_mm256_add_ps(a1, b1)) * scale + (dist < ext ? rl_all[ext + dist] : 0.f));
                                float lg2 = tau * (moe_hsum256(_mm256_add_ps(a2, b2)) * scale + (dist < ext ? rl_all[(int64_t)2 * ext + dist] : 0.f));
                                const int idx = t - t0;
                                sc_all[idx] = lg0; if (lg0 > mx[0]) mx[0] = lg0;
                                sc_all[max_n + idx] = lg1; if (lg1 > mx[1]) mx[1] = lg1;
                                sc_all[(int64_t)2 * max_n + idx] = lg2; if (lg2 > mx[2]) mx[2] = lg2;
                            } else {
                                for (int hh = 0; hh < group; hh++) {
                                    const float *qv = qvs[hh];
                                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                                    for (int i = 0; i < 128; i += 16) {
                                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + i),     _mm256_loadu_ps(kv + i),     a0);
                                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + i + 8), _mm256_loadu_ps(kv + i + 8), a1);
                                    }
                                    float rb = dist < ext ? rl_all[(int64_t)hh * ext + dist] : 0.f;
                                    float lg = tau * (moe_hsum256(_mm256_add_ps(a0, a1)) * scale + rb);
                                    sc_all[(int64_t)hh * max_n + (t - t0)] = lg;
                                    if (lg > mx[hh]) mx[hh] = lg;
                                }
                            }
                        }
                        for (int hh = 0; hh < group; hh++) {
                            float *sc = sc_all + (int64_t)hh * max_n;
                            const float mxh = mx[hh];
                            __m256 vmx = _mm256_set1_ps(mxh), vsum = _mm256_setzero_ps();
                            int j = 0;
                            for (; j + 8 <= n; j += 8) {
                                __m256 e = ink2_exp256(_mm256_sub_ps(_mm256_loadu_ps(sc + j), vmx));
                                _mm256_storeu_ps(sc + j, e);
                                vsum = _mm256_add_ps(vsum, e);
                            }
                            float d_acc = expf(sink_h[hh] - mxh) + moe_hsum256(vsum);
                            for (; j < n; j++) { sc[j] = expf(sc[j] - mxh); d_acc += sc[j]; }
                            den[hh] = d_acc;
                        }
                        for (int hh = 0; hh < group; hh++)
                            memset(ctx + (int64_t)s * qdim + (g * group + hh) * 128, 0, 128 * sizeof(float));
                        for (int t = t0; t <= qpos; t++) {
                            const float *vrow = t < tb ? Vh + (int64_t)(local ? t % stride : t) * 128
                                                       : Vb + (int64_t)(t - pos0) * kvdim;
                            const int idx = t - t0;
                            for (int hh = 0; hh < group; hh++) {
                                float *cx = ctx + (int64_t)s * qdim + (g * group + hh) * 128;
                                __m256 va = _mm256_set1_ps(sc_all[(int64_t)hh * max_n + idx]);
                                for (int i = 0; i < 128; i += 8)
                                    _mm256_storeu_ps(cx + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(vrow + i), _mm256_loadu_ps(cx + i)));
                            }
                        }
                        for (int hh = 0; hh < group; hh++) {
                            const int h = g * group + hh;
                            float *cx = ctx + (int64_t)s * qdim + h * 128;
                            const float *gr = gt + (int64_t)s * qdim + h * 128;
                            const __m256 vinv = _mm256_set1_ps(1.f / den[hh]);
                            for (int i = 0; i < 128; i += 8)
                                _mm256_storeu_ps(cx + i,
                                    _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(cx + i), vinv),
                                                  ink2_sigmoid256(_mm256_loadu_ps(gr + i))));
                        }
                    }
                }
            }
            if (rl_all != rl_stk) free(rl_all);
            if (sc_all != sc_stk) free(sc_all);
        }
    } else
#endif
    {
        #pragma omp parallel if (H * S >= 4)
        {
            float rl_stk[2048], sc_stk[4096];
            float *rl = (ext <= 2048) ? rl_stk : malloc((size_t)ext * sizeof(float));
            float *sc = (max_n <= 4096) ? sc_stk : malloc((size_t)(max_n > 0 ? max_n : 1) * sizeof(float));
            if (!rl || !sc) { fprintf(stderr, "OOM\n"); exit(1); }
            #pragma omp for collapse(2) schedule(static)
            for (int h = 0; h < H; h++) {
                for (int s = 0; s < S; s++) {
                    const int g = h / group;
                    const int qpos = pos0 + s;
                    const int t0 = local && qpos - c->window + 1 > 0 ? qpos - c->window + 1 : 0;
                    const int tb = pos0 > t0 ? pos0 : t0;
                    const int n = qpos - t0 + 1;
                    const int n_rel = n < ext ? n : ext;
                    float tau = 1.f;
                    if (!local && c->log_floor > 0) {
                        double en = (double)(qpos + 1) / c->log_floor;
                        if (en > 1.0) tau = 1.f + c->log_alpha * (float)log(en);
                    }
                    const float *rv = rr + (int64_t)s * H * dr + h * dr;
                    {
                        const float rv0 = rv[0];
                        const float *rp0 = L->relp;
                        for (int e = 0; e < n_rel; e++) rl[e] = rv0 * rp0[e];
                        for (int d = 1; d < dr; d++) {
                            const float rvd = rv[d];
                            const float *rpd = L->relp + (int64_t)d * ext;
                            for (int e = 0; e < n_rel; e++) rl[e] += rvd * rpd[e];
                        }
                    }
                    const float *qv = q + (int64_t)s * qdim + h * hd;
                    const float sink_h = sk[(int64_t)s * H + h];
                    float mx = sink_h;
                    if (kv_bf16) {
                        const uint16_t *Khb = st->Kb + (int64_t)g * stride * hd;
                        const uint16_t *Vhb = st->Vb + (int64_t)g * stride * hd;
                        const uint16_t *Kbb = k_bf16 + (int64_t)g * hd;
                        const uint16_t *Vbb = v_bf16 + (int64_t)g * hd;
                        for (int t = t0; t <= qpos; t++) {
                            const uint16_t *kv = t < tb ? Khb + (int64_t)(local ? t % stride : t) * hd
                                                        : Kbb + (int64_t)(t - pos0) * kvdim;
                            const int dist = qpos - t;
                            float dp = 0.f;
                            for (int d = 0; d < hd; d++) dp += qv[d] * bf16_f32(kv[d]);
                            float lg = tau * (dp * scale + (dist < ext ? rl[dist] : 0.f));
                            sc[t - t0] = lg;
                            if (lg > mx) mx = lg;
                        }
                        float den = expf(sink_h - mx);
                        for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
                        float *cx = ctx + (int64_t)s * qdim + h * hd;
                        for (int d = 0; d < hd; d++) cx[d] = 0.f;
                        for (int t = t0; t <= qpos; t++) {
                            const uint16_t *vrow = t < tb ? Vhb + (int64_t)(local ? t % stride : t) * hd
                                                          : Vbb + (int64_t)(t - pos0) * kvdim;
                            const float a = sc[t - t0] / den;
                            for (int d = 0; d < hd; d++) cx[d] += a * bf16_f32(vrow[d]);
                        }
                        const float *gr = gt + (int64_t)s * qdim + h * hd;
                        for (int d = 0; d < hd; d++) cx[d] *= sigmoidf(gr[d]);
                    } else {
                        const float *Kh = st->K + (int64_t)g * stride * hd;
                        const float *Vh = st->V + (int64_t)g * stride * hd;
                        const float *Kb = k  + (int64_t)g * hd;
                        const float *Vb = vv + (int64_t)g * hd;
                        for (int t = t0; t <= qpos; t++) {
                            const float *kv = t < tb ? Kh + (int64_t)(local ? t % stride : t) * hd
                                                     : Kb + (int64_t)(t - pos0) * kvdim;
                            const int dist = qpos - t;
                            float lg = tau * (dot_exact(qv, kv, hd) * scale + (dist < ext ? rl[dist] : 0.f));
                            sc[t - t0] = lg;
                            if (lg > mx) mx = lg;
                        }
                        float den = expf(sink_h - mx);
                        for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
                        float *cx = ctx + (int64_t)s * qdim + h * hd;
                        for (int d = 0; d < hd; d++) cx[d] = 0.f;
                        for (int t = t0; t <= qpos; t++) {
                            const float *vrow = t < tb ? Vh + (int64_t)(local ? t % stride : t) * hd
                                                       : Vb + (int64_t)(t - pos0) * kvdim;
                            const float a = sc[t - t0] / den;
                            for (int d = 0; d < hd; d++) cx[d] += a * vrow[d];
                        }
                        const float *gr = gt + (int64_t)s * qdim + h * hd;
                        for (int d = 0; d < hd; d++) cx[d] *= sigmoidf(gr[d]);
                    }
                }
            }
            if (rl != rl_stk) free(rl);
            if (sc != sc_stk) free(sc);
        }
    }

    const int s0 = local && S > stride ? S - stride : 0;
    if (kv_bf16) {
        for (int s = s0; s < S; s++) {
            const int t = pos0 + s;
            const int slot = local ? (t % stride) : t;
            for (int h = 0; h < KV; h++) {
                memcpy(st->Kb + ((int64_t)h * stride + slot) * hd, k_bf16 + (int64_t)s * kvdim + h * hd, (size_t)hd * sizeof(uint16_t));
                memcpy(st->Vb + ((int64_t)h * stride + slot) * hd, v_bf16 + (int64_t)s * kvdim + h * hd, (size_t)hd * sizeof(uint16_t));
            }
        }
    } else {
        for (int s = s0; s < S; s++) {
            const int t = pos0 + s;
            const int slot = local ? (t % stride) : t;
            for (int h = 0; h < KV; h++) {
                memcpy(st->K + ((int64_t)h * stride + slot) * hd, k  + (int64_t)s * kvdim + h * hd, (size_t)hd * sizeof(float));
                memcpy(st->V + ((int64_t)h * stride + slot) * hd, vv + (int64_t)s * kvdim + h * hd, (size_t)hd * sizeof(float));
            }
        }
    }
    if (g_prof) g_t_sdpa += now_s() - t_s0;
    double t_p1 = g_prof ? now_s() : 0.0;
    mmw(out, ctx, L->o, S, qdim, D);
    if (g_prof) g_t_aproj += now_s() - t_p1;
    if (k_bf16 && k_bf16 != kb_stk) free(k_bf16);
    if (v_bf16 && v_bf16 != vb_stk) free(v_bf16);
    if (q != q_stk) free(q);
    if (k != k_stk) free(k);
    if (vv != v_stk) free(vv);
    if (rr != r_stk) free(rr);
    if (gt != g_stk) free(gt);
    if (sk != sk_stk) free(sk);
    if (ctx != ctx_stk) free(ctx);
}

/* ---------- block attention residuals & loop message gates ---------- */
static void attn_res(const Cfg *c, const float *qs, int nq, float *const *blocks, int B,
                     const float *partial, int S, float **outs) {
    const int D = c->D, n = B + 1;
    const float scale = (float)(1.0 / sqrt((double)D));
    #pragma omp parallel if (S > 1)
    {
        float nrm_stk[16384], w_stk[64];
        float *nrm = ((int64_t)n * D <= 16384) ? nrm_stk : malloc((size_t)n * D * sizeof(float));
        float *w   = (n <= 64) ? w_stk : malloc((size_t)n * sizeof(float));
        if (!nrm || !w) { fprintf(stderr, "OOM\n"); exit(1); }
        #pragma omp for schedule(static)
        for (int s = 0; s < S; s++) {
            for (int b = 0; b < n; b++) {
                const float *src = b < B ? blocks[b] + (int64_t)s * D : partial + (int64_t)s * D;
                unorm_row(nrm + (int64_t)b * D, src, D, 1e-6f);
            }
            for (int j = 0; j < nq; j++) {
                const float *q = qs + (int64_t)j * D;
                float mx = -1e30f;
                for (int b = 0; b < n; b++) {
                    w[b] = dot_exact(q, nrm + (int64_t)b * D, D) * scale;
                    if (w[b] > mx) mx = w[b];
                }
                float sum = 0.f;
                for (int b = 0; b < n; b++) { w[b] = expf(w[b] - mx); sum += w[b]; }
                float *o = outs[j] + (int64_t)s * D;
#if defined(__AVX512F__)
                if (!g_exact) {
                    const float inv = 1.f / sum;
                    const float a0 = w[0] * inv;
                    __m512 va0 = _mm512_set1_ps(a0);
                    int d = 0;
                    for (; d + 16 <= D; d += 16)
                        _mm512_storeu_ps(o + d, _mm512_mul_ps(va0, _mm512_loadu_ps(nrm + d)));
                    for (; d < D; d++) o[d] = a0 * nrm[d];
                    for (int b = 1; b < n; b++) {
                        const float a = w[b] * inv, *nb = nrm + (int64_t)b * D;
                        __m512 va = _mm512_set1_ps(a);
                        d = 0;
                        for (; d + 16 <= D; d += 16)
                            _mm512_storeu_ps(o + d, _mm512_fmadd_ps(va, _mm512_loadu_ps(nb + d), _mm512_loadu_ps(o + d)));
                        for (; d < D; d++) o[d] += a * nb[d];
                    }
                    continue;
                }
#elif defined(__AVX2__) && defined(__FMA__)
                if (!g_exact) {
                    const float inv = 1.f / sum;
                    const float a0 = w[0] * inv;
                    __m256 va0 = _mm256_set1_ps(a0);
                    int d = 0;
                    for (; d + 8 <= D; d += 8)
                        _mm256_storeu_ps(o + d, _mm256_mul_ps(va0, _mm256_loadu_ps(nrm + d)));
                    for (; d < D; d++) o[d] = a0 * nrm[d];
                    for (int b = 1; b < n; b++) {
                        const float a = w[b] * inv, *nb = nrm + (int64_t)b * D;
                        __m256 va = _mm256_set1_ps(a);
                        d = 0;
                        for (; d + 8 <= D; d += 8)
                            _mm256_storeu_ps(o + d, _mm256_fmadd_ps(va, _mm256_loadu_ps(nb + d), _mm256_loadu_ps(o + d)));
                        for (; d < D; d++) o[d] += a * nb[d];
                    }
                    continue;
                }
#endif
                for (int d = 0; d < D; d++) o[d] = 0.f;
                for (int b = 0; b < n; b++) {
                    const float a = w[b] / sum, *nb = nrm + (int64_t)b * D;
                    for (int d = 0; d < D; d++) o[d] += a * nb[d];
                }
            }
        }
        if (nrm != nrm_stk) free(nrm);
        if (w != w_stk) free(w);
    }
}

static inline float wt_dot_row(Wt W, int64_t row, const float *x, int n) {
#if defined(__AVX512F__)
    if (!g_exact) {
        if (W.b) {
            const uint16_t *w = W.b + row * n;
            __m512 acc = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16) {
                __m512i we = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w + i))), 16);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_castsi512_ps(we), acc);
            }
            float s = _mm512_reduce_add_ps(acc);
            for (; i < n; i++) s += x[i] * bf16_f32(w[i]);
            return s;
        } else {
            const float *w = W.f + row * n;
            __m512 acc = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= n; i += 16)
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(w + i), acc);
            float s = _mm512_reduce_add_ps(acc);
            for (; i < n; i++) s += x[i] * w[i];
            return s;
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (!g_exact) {
        if (W.b) {
            const uint16_t *w = W.b + row * n;
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= n; i += 8) {
                __m256i we = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + i))), 16);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_castsi256_ps(we), acc);
            }
            float s = moe_hsum256(acc);
            for (; i < n; i++) s += x[i] * bf16_f32(w[i]);
            return s;
        } else {
            const float *w = W.f + row * n;
            __m256 acc = _mm256_setzero_ps();
            int i = 0;
            for (; i + 8 <= n; i += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(w + i), acc);
            float s = moe_hsum256(acc);
            for (; i < n; i++) s += x[i] * w[i];
            return s;
        }
    }
#endif
    if (W.b) {
        const uint16_t *w = W.b + row * n;
        if (g_exact) {
            double s = 0.0;
            for (int i = 0; i < n; i++) s += (double)x[i] * bf16_f32(w[i]);
            return (float)s;
        }
        float s = 0.f;
        for (int i = 0; i < n; i++) s += x[i] * bf16_f32(w[i]);
        return s;
    }
    return dot_exact(W.f + row * n, x, n);
}

static void loop_gate(const Cfg *c, Wt W, Wt F, Wt G,
                      float *out, const float *h, const float *msg, int S) {
    const int D = c->D, r = c->loop_r;
    if (S == 1) {
        float hn_stk[8192], z_stk[4096];
        float *hn = 2 * D <= 8192 ? hn_stk : falloc((int64_t)2 * D);
        float *z  = r <= 4096 ? z_stk : falloc(r);
        unorm_row(hn,     h,   D, c->eps);
        unorm_row(hn + D, msg, D, c->eps);
        #pragma omp parallel if (D >= 256)
        {
            #pragma omp for schedule(static)
            for (int k = 0; k < r; k++) z[k] = wt_dot_row(W, k, hn, 2 * D);
            #pragma omp for schedule(static)
            for (int d = 0; d < D; d++) {
                float fv = wt_dot_row(F, d, z, r);
                float gv = wt_dot_row(G, d, z, r);
                out[d] = (1.f - tanhf(fv)) * h[d] + tanhf(gv) * msg[d];
            }
        }
        if (hn != hn_stk) free(hn);
        if (z != z_stk) free(z);
        return;
    }
    float *hn = falloc((int64_t)S * 2 * D);
    float *z  = falloc((int64_t)S * r);
    float *fv = falloc((int64_t)S * D);
    float *gv = falloc((int64_t)S * D);
    #pragma omp parallel for schedule(static) if (S >= 4)
    for (int s = 0; s < S; s++) {
        unorm_row(hn + (int64_t)s * 2 * D,     h   + (int64_t)s * D, D, c->eps);
        unorm_row(hn + (int64_t)s * 2 * D + D, msg + (int64_t)s * D, D, c->eps);
    }
    mmw(z,  hn, W, S, 2 * D, r);
    mmw(fv, z,  F, S, r,     D);
    mmw(gv, z,  G, S, r,     D);
    const int64_t SD = (int64_t)S * D;
#if defined(__AVX512F__)
    if (!g_exact) {
        const __m512 v1 = _mm512_set1_ps(1.f);
        const int64_t nv = SD & ~(int64_t)15;
        #pragma omp parallel for schedule(static) if (SD >= 1024)
        for (int64_t j = 0; j < nv; j += 16) {
            __m512 tf = ink2_tanh512(_mm512_loadu_ps(fv + j));
            __m512 tg = ink2_tanh512(_mm512_loadu_ps(gv + j));
            __m512 r  = _mm512_fmadd_ps(_mm512_sub_ps(v1, tf), _mm512_loadu_ps(h + j),
                                        _mm512_mul_ps(tg, _mm512_loadu_ps(msg + j)));
            _mm512_storeu_ps(out + j, r);
        }
        for (int64_t j = nv; j < SD; j++)
            out[j] = (1.f - tanhf(fv[j])) * h[j] + tanhf(gv[j]) * msg[j];
    } else
#elif defined(__AVX2__) && defined(__FMA__)
    if (!g_exact) {
        const __m256 v1 = _mm256_set1_ps(1.f);
        const int64_t nv = SD & ~(int64_t)7;
        #pragma omp parallel for schedule(static) if (SD >= 1024)
        for (int64_t j = 0; j < nv; j += 8) {
            __m256 tf = ink2_tanh256(_mm256_loadu_ps(fv + j));
            __m256 tg = ink2_tanh256(_mm256_loadu_ps(gv + j));
            __m256 r  = _mm256_fmadd_ps(_mm256_sub_ps(v1, tf), _mm256_loadu_ps(h + j),
                                        _mm256_mul_ps(tg, _mm256_loadu_ps(msg + j)));
            _mm256_storeu_ps(out + j, r);
        }
        for (int64_t j = nv; j < SD; j++)
            out[j] = (1.f - tanhf(fv[j])) * h[j] + tanhf(gv[j]) * msg[j];
    } else
#endif
    {
        #pragma omp parallel for schedule(static) if (SD >= 1024)
        for (int64_t j = 0; j < SD; j++)
            out[j] = (1.f - tanhf(fv[j])) * h[j] + tanhf(gv[j]) * msg[j];
    }
    free(hn); free(z); free(fv); free(gv);
}

static void loop_gate_3(const Cfg *c, const Layer *L,
                        float *out_k, float *out_v, float *out_q,
                        const float *ik, const float *iv, const float *iq,
                        float *const *msg) {
    const int D = c->D, r = c->loop_r;
    float hn_stk[16384], z_stk[12288];
    float *hn = (6 * D <= 16384) ? hn_stk : falloc((int64_t)6 * D);
    float *z  = (3 * r <= 12288) ? z_stk  : falloc((int64_t)3 * r);
    const float *hs[3] = { ik, iv, iq };
    const float *ms[3] = { msg[1], msg[2], msg[0] };
    const Wt Ws[3]     = { L->lg_down[1], L->lg_down[2], L->lg_down[0] };
    for (int g = 0; g < 3; g++) {
        unorm_row(hn + (int64_t)g * 2 * D,     hs[g], D, c->eps);
        unorm_row(hn + (int64_t)g * 2 * D + D, ms[g], D, c->eps);
    }
    const Wt F1 = L->lg_fgt[1], G1 = L->lg_gain[1];
    const Wt F2 = L->lg_fgt[2], G2 = L->lg_gain[2];
    const Wt F0 = L->lg_fgt[0], G0 = L->lg_gain[0];
    const float *z1 = z, *z2 = z + r, *z0 = z + 2 * r;
    const float *m1 = msg[1], *m2 = msg[2], *m0 = msg[0];
    #pragma omp parallel if (D >= 256)
    {
        #pragma omp for schedule(static)
        for (int j = 0; j < 3 * r; j++) {
            const int g = j / r, k = j % r;
            z[j] = wt_dot_row(Ws[g], k, hn + (int64_t)g * 2 * D, 2 * D);
        }
        #pragma omp for schedule(static)
        for (int d = 0; d < D; d++) {
            const float hk_in = ik[d], hv_in = iv[d], hq_in = iq[d];
            float fk = wt_dot_row(F1, d, z1, r), gk = wt_dot_row(G1, d, z1, r);
            float fv = wt_dot_row(F2, d, z2, r), gv = wt_dot_row(G2, d, z2, r);
            float fq = wt_dot_row(F0, d, z0, r), gq = wt_dot_row(G0, d, z0, r);
            out_k[d] = (1.f - tanhf(fk)) * hk_in + tanhf(gk) * m1[d];
            out_v[d] = (1.f - tanhf(fv)) * hv_in + tanhf(gv) * m2[d];
            out_q[d] = (1.f - tanhf(fq)) * hq_in + tanhf(gq) * m0[d];
        }
    }
    if (hn != hn_stk) free(hn);
    if (z != z_stk) free(z);
}

/* ---------- MoE ---------- */
static void route_tok(const Cfg *c, int layer, const float *logits, const float *rbias, int *sel, float *w) {
    static int warned_nan = 0;
    const int E = c->E, K = c->K;
    float score[1024], choice[1024];
    for (int e = 0; e < E; e++) {
        score[e]  = sigmoidf(logits[e]);
        choice[e] = score[e] + rbias[e];
    }
    char used[1024] = {0};
    for (int a = 0; a < K; a++) {
        int best = -1;
        for (int e = 0; e < E; e++)
            if (!used[e] && (best < 0 || choice[e] > choice[best])) best = e;
        if (best < 0) {
            if (!warned_nan++) fprintf(stderr, "[inkling2] warning: non-finite router logits at layer %d\n", layer);
            for (int e = 0; e < E; e++) if (!used[e]) { best = e; break; }
        }
        used[best] = 1;
    }
    int k = 0;
    float sum = 0.f;
    for (int e = 0; e < E; e++) {
        if (used[e]) { sel[k] = e; w[k] = score[e]; sum += w[k]; k++; }
    }
    if (!(sum > 0.f)) sum = 1e-20f;
    const float sc = c->route_scale / sum;
    for (int a = 0; a < K; a++) w[a] *= sc;
}

/* ---------- layer & full forward ---------- */
typedef struct {
    float *hq, *hk, *hv, *nq, *nk, *nv, *a, *res, *moe_y;
    float *moe_tbuf;
    size_t moe_tbuf_cap;
    uint16_t *moe_xh;
    int8_t *moe_xi;
    float *moe_xsc;
    int32_t *moe_xsum;
} Scratch;

static void moe_forward(const Model *m, const Layer *L, int layer, const float *x, int S, float *out, Scratch *sc) {
    const Cfg *c = &m->c;
    const int E = c->E, K = c->K, D = c->D, I = c->moe_I;
    const int qmode = g_idot ? MOE_Q4_IDOT : MOE_Q4_F32;

    double t_mr = g_prof ? now_s() : 0.0;
    if (S == 1) {
        float logits[1024], w[64];
        int sel[64];
#if defined(MOE_HAS_TILED)
        int can_fuse = !g_exact && !(g_idot && (L->xfmt == XF_Q4 || L->xfmt == XF_Q4G64));
        if (L->xfmt == XF_NVFP4 || L->xfmt == XF_MXFP8) can_fuse &= (D % 32 == 0 && I % 32 == 0);
        if (L->xfmt == XF_Q4G64) can_fuse &= (D % 64 == 0 && I % 64 == 0);
        if (can_fuse) {
            float h_stk[32768];
            const int64_t nh = (int64_t)K * 2 * I;
            float *h_all = nh <= 32768 ? h_stk : falloc(nh);
            const int blk = 64;
            const int nb_i = (I + blk - 1) / blk;
            double t_me = 0.0;
            #pragma omp parallel if (D >= 256)
            {
                #pragma omp for schedule(static)
                for (int e = 0; e < E; e++) logits[e] = wt_dot_row(L->router, e, x, D);
                #pragma omp single
                {
                    route_tok(c, layer, logits, L->rbias, sel, w);
                    if (g_prof) { double now = now_s(); g_t_moer += now - t_mr; t_me = now; }
                }
                #pragma omp for schedule(static)
                for (int job = 0; job < K * nb_i; job++) {
                    const int k = job / nb_i, bi = job % nb_i, e = sel[k];
                    const int o0 = bi * blk, o1 = o0 + blk < I ? o0 + blk : I;
                    float *hk = h_all + (int64_t)k * 2 * I;
                    switch (L->xfmt) {
                    case XF_Q4:
                        moe_q4_gemv_range(hk, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->s_gu + (int64_t)e * 2 * I, D, o0, o1);
                        moe_q4_gemv_range(hk, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->s_gu + (int64_t)e * 2 * I, D, I + o0, I + o1);
                        break;
                    case XF_Q4G64:
                        moe_q4g64_gemv_range(hk, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->s_gu + (int64_t)e * 2 * I * (D / 64), D, o0, o1);
                        moe_q4g64_gemv_range(hk, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->s_gu + (int64_t)e * 2 * I * (D / 64), D, I + o0, I + o1);
                        break;
                    case XF_NVFP4:
                        moe_nvfp4_gemv_range(hk, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->bs_gu + (int64_t)e * 2 * I * (D / 16), L->al_gu[e], D, o0, o1);
                        moe_nvfp4_gemv_range(hk, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->bs_gu + (int64_t)e * 2 * I * (D / 16), L->al_gu[e], D, I + o0, I + o1);
                        break;
                    case XF_MXFP8:
                        moe_mxfp8_gemv_range(hk, x, L->q_gu + (int64_t)e * 2 * I * D, L->bs_gu + (int64_t)e * 2 * I * (D / 32), D, o0, o1);
                        moe_mxfp8_gemv_range(hk, x, L->q_gu + (int64_t)e * 2 * I * D, L->bs_gu + (int64_t)e * 2 * I * (D / 32), D, I + o0, I + o1);
                        break;
                    default:
                        moe_f32_gemv_range(hk, x, L->e_gu + (int64_t)e * 2 * I * D, D, o0, o1);
                        moe_f32_gemv_range(hk, x, L->e_gu + (int64_t)e * 2 * I * D, D, I + o0, I + o1);
                        break;
                    }
                    ink2_glu(c, hk + o0, hk + I + o0, o1 - o0);
                }
                {
                    const int nth = ink2_omp_nth(), tid = ink2_omp_tid();
                    const int o0 = (int)((int64_t)tid * D / nth);
                    const int o1 = (int)((int64_t)(tid + 1) * D / nth);
                    if (o0 < o1) {
                        float yt_stk[4096];
                        float *yt = D <= 4096 ? yt_stk : falloc(D);
                        for (int d = o0; d < o1; d++) out[d] = 0.f;
                        for (int k = 0; k < K; k++) {
                            const int e = sel[k];
                            const float *hk = h_all + (int64_t)k * 2 * I;
                            switch (L->xfmt) {
                            case XF_Q4:
                                moe_q4_gemv_range(yt, hk, L->q_dn + (int64_t)e * D * (I / 2), L->s_dn + (int64_t)e * D, I, o0, o1);
                                break;
                            case XF_Q4G64:
                                moe_q4g64_gemv_range(yt, hk, L->q_dn + (int64_t)e * D * (I / 2), L->s_dn + (int64_t)e * D * (I / 64), I, o0, o1);
                                break;
                            case XF_NVFP4:
                                moe_nvfp4_gemv_range(yt, hk, L->q_dn + (int64_t)e * D * (I / 2), L->bs_dn + (int64_t)e * D * (I / 16), L->al_dn[e], I, o0, o1);
                                break;
                            case XF_MXFP8:
                                moe_mxfp8_gemv_range(yt, hk, L->q_dn + (int64_t)e * D * I, L->bs_dn + (int64_t)e * D * (I / 32), I, o0, o1);
                                break;
                            default:
                                moe_f32_gemv_range(yt, hk, L->e_dn + (int64_t)e * D * I, I, o0, o1);
                                break;
                            }
                            const float wk = w[k];
                            for (int d = o0; d < o1; d++) out[d] += wk * yt[d];
                        }
                        if (yt != yt_stk) free(yt);
                    }
                }
            }
            if (h_all != h_stk) free(h_all);
            if (g_prof) g_t_moee += now_s() - t_me;
            return;
        }
#endif
        #pragma omp parallel for schedule(static) if (E >= 32)
        for (int e = 0; e < E; e++) logits[e] = wt_dot_row(L->router, e, x, D);
        route_tok(c, layer, logits, L->rbias, sel, w);
        if (g_prof) g_t_moer += now_s() - t_mr;

        double t_me = g_prof ? now_s() : 0.0;
        memset(out, 0, (size_t)D * sizeof(float));
        float *h = falloc((int64_t)2 * I), *yg = falloc(D);
        for (int k = 0; k < K; k++) {
            const int e = sel[k];
            switch (L->xfmt) {
            case XF_Q4:
                matmul_q4_k(h, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->s_gu + (int64_t)e * 2 * I, D, 2 * I, qmode, g_exact);
                break;
            case XF_Q4G64:
                matmul_q4g64_k(h, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->s_gu + (int64_t)e * 2 * I * (D / 64), D, 2 * I, qmode, g_exact);
                break;
            case XF_NVFP4:
                matmul_nvfp4_k(h, x, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->bs_gu + (int64_t)e * 2 * I * (D / 16), L->al_gu[e], D, 2 * I, g_exact);
                break;
            case XF_MXFP8:
                matmul_mxfp8_k(h, x, L->q_gu + (int64_t)e * 2 * I * D, L->bs_gu + (int64_t)e * 2 * I * (D / 32), D, 2 * I, g_exact);
                break;
            default:
                matmul_f32(h, x, L->e_gu + (int64_t)e * 2 * I * D, 1, D, 2 * I, g_exact);
                break;
            }
            ink2_glu(c, h, h + I, I);
            switch (L->xfmt) {
            case XF_Q4:
                matmul_q4_k(yg, h, L->q_dn + (int64_t)e * D * (I / 2), L->s_dn + (int64_t)e * D, I, D, qmode, g_exact);
                break;
            case XF_Q4G64:
                matmul_q4g64_k(yg, h, L->q_dn + (int64_t)e * D * (I / 2), L->s_dn + (int64_t)e * D * (I / 64), I, D, qmode, g_exact);
                break;
            case XF_NVFP4:
                matmul_nvfp4_k(yg, h, L->q_dn + (int64_t)e * D * (I / 2), L->bs_dn + (int64_t)e * D * (I / 16), L->al_dn[e], I, D, g_exact);
                break;
            case XF_MXFP8:
                matmul_mxfp8_k(yg, h, L->q_dn + (int64_t)e * D * I, L->bs_dn + (int64_t)e * D * (I / 32), I, D, g_exact);
                break;
            default:
                matmul_f32(yg, h, L->e_dn + (int64_t)e * D * I, 1, I, D, g_exact);
                break;
            }
            const float wt = w[k];
            for (int d = 0; d < D; d++) out[d] += wt * yg[d];
        }
        free(h); free(yg);
        if (g_prof) g_t_moee += now_s() - t_me;
        return;
    }

    float *logits = falloc((int64_t)S * E), *w = falloc((int64_t)S * K);
    int *sel = malloc((size_t)S * K * sizeof(int)), *rows = malloc((size_t)S * K * sizeof(int));
    int *cnt = calloc((size_t)E, sizeof(int)), *start = malloc((size_t)(E + 1) * sizeof(int));
    if (!sel || !rows || !cnt || !start) { fprintf(stderr, "OOM\n"); exit(1); }

    mmw(logits, x, L->router, S, D, E);
    for (int t = 0; t < S; t++) route_tok(c, layer, logits + (int64_t)t * E, L->rbias, sel + (int64_t)t * K, w + (int64_t)t * K);
    for (int i = 0; i < S * K; i++) cnt[sel[i]]++;
    start[0] = 0;
    for (int e = 0; e < E; e++) start[e + 1] = start[e] + cnt[e];
    memset(cnt, 0, (size_t)E * sizeof(int));
    for (int i = 0; i < S * K; i++) rows[start[sel[i]] + cnt[sel[i]]++] = i;
    if (g_prof) g_t_moer += now_s() - t_mr;

    double t_me = g_prof ? now_s() : 0.0;
#if defined(MOE_HAS_TILED)
    int act[1024], na = 0, max_ne = 0;
    for (int e = 0; e < E; e++) if (cnt[e] > 0) { act[na++] = e; if (cnt[e] > max_ne) max_ne = cnt[e]; }
    int can_par_e = !g_exact && na >= 12 && sc->moe_y != NULL && !(g_idot && (L->xfmt == XF_Q4 || L->xfmt == XF_Q4G64));
    if (L->xfmt == XF_Q4 || L->xfmt == XF_NVFP4 || L->xfmt == XF_MXFP8) can_par_e &= (D % 32 == 0 && I % 32 == 0);
    if (L->xfmt == XF_Q4G64) can_par_e &= (D % 64 == 0 && I % 64 == 0);
    if (can_par_e) {
        /* Sort active experts by descending token count so dynamic(1) starts largest first */
        for (int a = 1; a < na; a++) {
            int key = act[a], b = a - 1;
            while (b >= 0 && cnt[act[b]] < cnt[key]) { act[b + 1] = act[b]; b--; }
            act[b + 1] = key;
        }
        float *y_all = sc->moe_y;
        int use_vnni = 0;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
        use_vnni = !g_f32_act && !g_no_vnni && (L->xfmt == XF_Q4) && (D % 64 == 0) && (I % 64 == 0);
        int8_t *xi_all = NULL;
        float *xsc_all = NULL;
        int32_t *xsum_all = NULL;
        if (use_vnni) {
            if (!sc->moe_xi) {
                sc->moe_xi   = malloc((size_t)S * D);
                sc->moe_xsc  = falloc(S);
                sc->moe_xsum = malloc((size_t)S * sizeof(int32_t));
                if (!sc->moe_xi || !sc->moe_xsum) { fprintf(stderr, "OOM\n"); exit(1); }
            }
            xi_all = sc->moe_xi; xsc_all = sc->moe_xsc; xsum_all = sc->moe_xsum;
            #pragma omp parallel for schedule(static) if (S >= 8)
            for (int t = 0; t < S; t++)
                moe_quant_x_i8_rows(xi_all + (int64_t)t * D, xsc_all + t, xsum_all + t, x + (int64_t)t * D, 1, D);
        }
#endif
        int use_bf16 = 0;
#if defined(__AVX512BF16__)
        use_bf16 = !use_vnni && !g_f32_act && (D % 32 == 0) && (I % 32 == 0) && (L->xfmt != XF_F32);
        uint16_t *xh_all = NULL;
        if (use_bf16) {
            if (!sc->moe_xh) {
                sc->moe_xh = malloc((size_t)S * D * sizeof(uint16_t));
                if (!sc->moe_xh) { fprintf(stderr, "OOM\n"); exit(1); }
            }
            xh_all = sc->moe_xh;
            #pragma omp parallel for schedule(static) if (S >= 8)
            for (int t = 0; t < S; t++) moe_f32_to_bf16_rows(xh_all + (int64_t)t * D, x + (int64_t)t * D, 1, D);
        }
#endif
        const int nth = ink2_omp_maxt();
        const size_t n_h     = (size_t)max_ne * 2 * I;
        const size_t n_yg    = (size_t)max_ne * D;
        const size_t n_xg    = (size_t)max_ne * (D + I);
        const size_t n_vmeta = (size_t)4 * max_ne;
        const size_t per_t   = (n_h + n_yg + n_xg + n_vmeta + 15) & ~(size_t)15;
        const size_t need = (size_t)nth * per_t;
        if (need > sc->moe_tbuf_cap) {
            free(sc->moe_tbuf);
            sc->moe_tbuf = falloc((int64_t)need);
            sc->moe_tbuf_cap = need;
        }
        const int max_di = D > I ? D : I;
        #pragma omp parallel
        {
            const int tid = ink2_omp_tid();
            float *tb     = sc->moe_tbuf + (size_t)tid * per_t;
            float *h_buf  = tb;
            float *yg_buf = tb + n_h;
            float *xg_f   = tb + n_h + n_yg;
            float wf_stk[MOE_TO * 4096];
            float *wf = (!use_bf16 && !use_vnni) ? (max_di <= 4096 ? wf_stk : falloc((int64_t)MOE_TO * max_di)) : NULL;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
            uint8_t wu_stk[MOE_TO * 4096];
            uint8_t *wu     = use_vnni ? (max_di <= 4096 ? wu_stk : malloc((size_t)MOE_TO * max_di)) : NULL;
            int8_t *xg_i    = use_vnni ? (int8_t*)xg_f : NULL;
            int8_t *hi_buf  = use_vnni ? (xg_i + (size_t)max_ne * D) : NULL;
            float *vmeta    = xg_f + n_xg;
            float *xg_sc    = vmeta;
            float *hi_sc    = vmeta + max_ne;
            int32_t *xg_sum = (int32_t*)(vmeta + 2 * max_ne);
            int32_t *hi_sum = (int32_t*)(vmeta + 3 * max_ne);
            if (use_vnni && !wu) { fprintf(stderr, "OOM\n"); exit(1); }
#endif
#if defined(__AVX512BF16__)
            uint16_t wb_stk[MOE_TO * 4096];
            uint16_t *wb     = use_bf16 ? (max_di <= 4096 ? wb_stk : malloc((size_t)MOE_TO * max_di * sizeof(uint16_t))) : NULL;
            uint16_t *xg_h   = use_bf16 ? (uint16_t*)xg_f : NULL;
            uint16_t *hh_buf = use_bf16 ? (xg_h + (size_t)max_ne * D) : NULL;
            if (use_bf16 && !wb) { fprintf(stderr, "OOM\n"); exit(1); }
#endif
            #pragma omp for schedule(dynamic, 1)
            for (int ai = 0; ai < na; ai++) {
                const int e = act[ai], ne = cnt[e];
                const int *r = rows + start[e];
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
                if (use_vnni) {
                    for (int j = 0; j < ne; j++) {
                        int tok = r[j] / K;
                        memcpy(xg_i + (int64_t)j * D, xi_all + (int64_t)tok * D, (size_t)D);
                        xg_sc[j]  = xsc_all[tok];
                        xg_sum[j] = xsum_all[tok];
                    }
                    moe_gemm_vnni_q4_tiled_st(h_buf, xg_i, xg_sc, xg_sum, ne, D, 2 * I,
                                              L->q_gu + (int64_t)e * 2 * I * (D / 2),
                                              L->s_gu + (int64_t)e * 2 * I, wu);
                    for (int j = 0; j < ne; j++) {
                        float *g = h_buf + (int64_t)j * 2 * I;
                        ink2_glu(c, g, g + I, I);
                        moe_quant_x_i8_rows(hi_buf + (int64_t)j * I, hi_sc + j, hi_sum + j, g, 1, I);
                    }
                    moe_gemm_vnni_q4_tiled_st(yg_buf, hi_buf, hi_sc, hi_sum, ne, I, D,
                                              L->q_dn + (int64_t)e * D * (I / 2),
                                              L->s_dn + (int64_t)e * D, wu);
                } else
#endif
#if defined(__AVX512BF16__)
                if (use_bf16) {
                    for (int j = 0; j < ne; j++)
                        memcpy(xg_h + (int64_t)j * D, xh_all + (int64_t)(r[j] / K) * D, (size_t)D * sizeof(uint16_t));
                    switch (L->xfmt) {
                    case XF_Q4:
                        moe_gemm_bf16_tiled_st(h_buf, xg_h, ne, D, 2 * I, L->q_gu + (int64_t)e * 2 * I * (D / 2),
                                               moe_deq_q4_bf16, NULL, L->s_gu + (int64_t)e * 2 * I, wb);
                        break;
                    case XF_Q4G64:
                        moe_gemm_bf16_tiled_st(h_buf, xg_h, ne, D, 2 * I, L->q_gu + (int64_t)e * 2 * I * (D / 2),
                                               moe_deq_q4g64_bf16, L->s_gu + (int64_t)e * 2 * I * (D / 64), NULL, wb);
                        break;
                    case XF_NVFP4: {
                        moe_nvfp4_aux aux = { L->bs_gu + (int64_t)e * 2 * I * (D / 16), L->al_gu[e] };
                        moe_gemm_bf16_tiled_st(h_buf, xg_h, ne, D, 2 * I, L->q_gu + (int64_t)e * 2 * I * (D / 2),
                                               moe_deq_nvfp4_bf16, &aux, NULL, wb);
                        break;
                    }
                    case XF_MXFP8:
                        moe_gemm_bf16_tiled_st(h_buf, xg_h, ne, D, 2 * I, L->q_gu + (int64_t)e * 2 * I * D,
                                               moe_deq_mxfp8_bf16, L->bs_gu + (int64_t)e * 2 * I * (D / 32), NULL, wb);
                        break;
                    default: break;
                    }
                    for (int j = 0; j < ne; j++) {
                        float *g = h_buf + (int64_t)j * 2 * I;
                        ink2_glu(c, g, g + I, I);
                        moe_f32_to_bf16_rows(hh_buf + (int64_t)j * I, g, 1, I);
                    }
                    switch (L->xfmt) {
                    case XF_Q4:
                        moe_gemm_bf16_tiled_st(yg_buf, hh_buf, ne, I, D, L->q_dn + (int64_t)e * D * (I / 2),
                                               moe_deq_q4_bf16, NULL, L->s_dn + (int64_t)e * D, wb);
                        break;
                    case XF_Q4G64:
                        moe_gemm_bf16_tiled_st(yg_buf, hh_buf, ne, I, D, L->q_dn + (int64_t)e * D * (I / 2),
                                               moe_deq_q4g64_bf16, L->s_dn + (int64_t)e * D * (I / 64), NULL, wb);
                        break;
                    case XF_NVFP4: {
                        moe_nvfp4_aux aux = { L->bs_dn + (int64_t)e * D * (I / 16), L->al_dn[e] };
                        moe_gemm_bf16_tiled_st(yg_buf, hh_buf, ne, I, D, L->q_dn + (int64_t)e * D * (I / 2),
                                               moe_deq_nvfp4_bf16, &aux, NULL, wb);
                        break;
                    }
                    case XF_MXFP8:
                        moe_gemm_bf16_tiled_st(yg_buf, hh_buf, ne, I, D, L->q_dn + (int64_t)e * D * I,
                                               moe_deq_mxfp8_bf16, L->bs_dn + (int64_t)e * D * (I / 32), NULL, wb);
                        break;
                    default: break;
                    }
                } else
#endif
                {
                    for (int j = 0; j < ne; j++)
                        memcpy(xg_f + (int64_t)j * D, x + (int64_t)(r[j] / K) * D, (size_t)D * sizeof(float));
                    switch (L->xfmt) {
                    case XF_Q4:
                        moe_gemm_tiled_st(h_buf, xg_f, ne, D, 2 * I, L->q_gu + (int64_t)e * 2 * I * (D / 2),
                                          moe_deq_q4, NULL, L->s_gu + (int64_t)e * 2 * I, wf);
                        break;
                    case XF_Q4G64:
                        moe_gemm_tiled_st(h_buf, xg_f, ne, D, 2 * I, L->q_gu + (int64_t)e * 2 * I * (D / 2),
                                          moe_deq_q4g64, L->s_gu + (int64_t)e * 2 * I * (D / 64), NULL, wf);
                        break;
                    case XF_NVFP4: {
                        moe_nvfp4_aux aux = { L->bs_gu + (int64_t)e * 2 * I * (D / 16), L->al_gu[e] };
                        moe_gemm_tiled_st(h_buf, xg_f, ne, D, 2 * I, L->q_gu + (int64_t)e * 2 * I * (D / 2),
                                          moe_deq_nvfp4, &aux, NULL, wf);
                        break;
                    }
                    case XF_MXFP8:
                        moe_gemm_tiled_st(h_buf, xg_f, ne, D, 2 * I, L->q_gu + (int64_t)e * 2 * I * D,
                                          moe_deq_mxfp8, L->bs_gu + (int64_t)e * 2 * I * (D / 32), NULL, wf);
                        break;
                    default:
                        moe_gemm_tiled_st(h_buf, xg_f, ne, D, 2 * I, L->e_gu + (int64_t)e * 2 * I * D, NULL, NULL, NULL, NULL);
                        break;
                    }
                    for (int j = 0; j < ne; j++) {
                        float *g = h_buf + (int64_t)j * 2 * I, *a = h_buf + (int64_t)j * I;
                        ink2_glu(c, g, g + I, I);
                        if (a != g) memmove(a, g, (size_t)I * sizeof(float));
                    }
                    switch (L->xfmt) {
                    case XF_Q4:
                        moe_gemm_tiled_st(yg_buf, h_buf, ne, I, D, L->q_dn + (int64_t)e * D * (I / 2),
                                          moe_deq_q4, NULL, L->s_dn + (int64_t)e * D, wf);
                        break;
                    case XF_Q4G64:
                        moe_gemm_tiled_st(yg_buf, h_buf, ne, I, D, L->q_dn + (int64_t)e * D * (I / 2),
                                          moe_deq_q4g64, L->s_dn + (int64_t)e * D * (I / 64), NULL, wf);
                        break;
                    case XF_NVFP4: {
                        moe_nvfp4_aux aux = { L->bs_dn + (int64_t)e * D * (I / 16), L->al_dn[e] };
                        moe_gemm_tiled_st(yg_buf, h_buf, ne, I, D, L->q_dn + (int64_t)e * D * (I / 2),
                                          moe_deq_nvfp4, &aux, NULL, wf);
                        break;
                    }
                    case XF_MXFP8:
                        moe_gemm_tiled_st(yg_buf, h_buf, ne, I, D, L->q_dn + (int64_t)e * D * I,
                                          moe_deq_mxfp8, L->bs_dn + (int64_t)e * D * (I / 32), NULL, wf);
                        break;
                    default:
                        moe_gemm_tiled_st(yg_buf, h_buf, ne, I, D, L->e_dn + (int64_t)e * D * I, NULL, NULL, NULL, NULL);
                        break;
                    }
                }
                for (int j = 0; j < ne; j++)
                    memcpy(y_all + (int64_t)r[j] * D, yg_buf + (int64_t)j * D, (size_t)D * sizeof(float));
            }
            #pragma omp for schedule(static)
            for (int t = 0; t < S; t++) {
                float *ot = out + (int64_t)t * D;
                const float *wt = w + (int64_t)t * K;
                const float *yt = y_all + (int64_t)t * K * D;
                int d = 0;
#if defined(__AVX512F__)
                for (; d + 16 <= D; d += 16) {
                    __m512 acc = _mm512_setzero_ps();
                    for (int k = 0; k < K; k++)
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(wt[k]), _mm512_loadu_ps(yt + (int64_t)k * D + d), acc);
                    _mm512_storeu_ps(ot + d, acc);
                }
#elif defined(__AVX2__) && defined(__FMA__)
                for (; d + 8 <= D; d += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    for (int k = 0; k < K; k++)
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(wt[k]), _mm256_loadu_ps(yt + (int64_t)k * D + d), acc);
                    _mm256_storeu_ps(ot + d, acc);
                }
#endif
                for (; d < D; d++) {
                    float sum = 0.f;
                    for (int k = 0; k < K; k++) sum += wt[k] * yt[(int64_t)k * D + d];
                    ot[d] = sum;
                }
            }
            if (wf && wf != wf_stk) free(wf);
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
            if (wu && wu != wu_stk) free(wu);
#endif
#if defined(__AVX512BF16__)
            if (wb && wb != wb_stk) free(wb);
#endif
        }
        if (g_prof) g_t_moee += now_s() - t_me;
        free(logits); free(w); free(sel); free(rows); free(cnt); free(start);
        return;
    }
#endif
    memset(out, 0, (size_t)S * D * sizeof(float));
    float *xg = falloc((int64_t)S * D), *h = falloc((int64_t)S * 2 * I), *yg = falloc((int64_t)S * D);
    for (int e = 0; e < E; e++) {
        const int ne = cnt[e];
        if (!ne) continue;
        const int *r = rows + start[e];
        for (int j = 0; j < ne; j++)
            memcpy(xg + (int64_t)j * D, x + (int64_t)(r[j] / K) * D, (size_t)D * sizeof(float));
        switch (L->xfmt) {
        case XF_Q4:
            matmul_q4_kb(h, xg, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->s_gu + (int64_t)e * 2 * I,
                         ne, D, 2 * I, qmode, g_exact);
            break;
        case XF_Q4G64:
            matmul_q4g64_kb(h, xg, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->s_gu + (int64_t)e * 2 * I * (D / 64),
                            ne, D, 2 * I, qmode, g_exact);
            break;
        case XF_NVFP4:
            matmul_nvfp4_kb(h, xg, L->q_gu + (int64_t)e * 2 * I * (D / 2), L->bs_gu + (int64_t)e * 2 * I * (D / 16),
                            L->al_gu[e], ne, D, 2 * I, g_exact);
            break;
        case XF_MXFP8:
            matmul_mxfp8_kb(h, xg, L->q_gu + (int64_t)e * 2 * I * D, L->bs_gu + (int64_t)e * 2 * I * (D / 32),
                            ne, D, 2 * I, g_exact);
            break;
        default:
            matmul_f32(h, xg, L->e_gu + (int64_t)e * 2 * I * D, ne, D, 2 * I, g_exact);
            break;
        }
        for (int j = 0; j < ne; j++) {
            float *g = h + (int64_t)j * 2 * I, *u = g + I, *a = h + (int64_t)j * I;
            ink2_glu(c, g, u, I);
            if (a != g) memmove(a, g, (size_t)I * sizeof(float));
        }
        switch (L->xfmt) {
        case XF_Q4:
            matmul_q4_kb(yg, h, L->q_dn + (int64_t)e * D * (I / 2), L->s_dn + (int64_t)e * D,
                         ne, I, D, qmode, g_exact);
            break;
        case XF_Q4G64:
            matmul_q4g64_kb(yg, h, L->q_dn + (int64_t)e * D * (I / 2), L->s_dn + (int64_t)e * D * (I / 64),
                            ne, I, D, qmode, g_exact);
            break;
        case XF_NVFP4:
            matmul_nvfp4_kb(yg, h, L->q_dn + (int64_t)e * D * (I / 2), L->bs_dn + (int64_t)e * D * (I / 16),
                            L->al_dn[e], ne, I, D, g_exact);
            break;
        case XF_MXFP8:
            matmul_mxfp8_kb(yg, h, L->q_dn + (int64_t)e * D * I, L->bs_dn + (int64_t)e * D * (I / 32),
                            ne, I, D, g_exact);
            break;
        default:
            matmul_f32(yg, h, L->e_dn + (int64_t)e * D * I, ne, I, D, g_exact);
            break;
        }
        for (int j = 0; j < ne; j++) {
            float *o = out + (int64_t)(r[j] / K) * D, wt = w[r[j]];
            const float *y = yg + (int64_t)j * D;
            for (int d = 0; d < D; d++) o[d] += wt * y[d];
        }
    }
    if (g_prof) g_t_moee += now_s() - t_me;
    free(logits); free(w); free(xg); free(h); free(yg); free(sel); free(rows); free(cnt); free(start);
}

static void run_layer(const Model *m, State *s, int i, int v, float *x, int S, int pos0,
                      float **blocks, int *Bp, int maxb, float *const *msg, Scratch *w) {
    const Cfg *c = &m->c;
    const int D = c->D, blk = c->res_block;
    const int64_t SD = (int64_t)S * D;
    const Layer *L = &m->L[i];
    const int local = c->local[i];
    int B = *Bp;

    double t0 = g_prof ? now_s() : 0.0;
    const float *iq = x, *ik = x, *iv = x;
    if (L->aq) {
        float *outs[3] = { w->hq, w->hk, w->hv };
        attn_res(c, L->aq, L->naq, blocks, B, x, S, outs);
        iq = w->hq; ik = local ? w->hq : w->hk; iv = local ? w->hq : w->hv;
    }
    if (g_prof) g_t_res += now_s() - t0;
    if (msg) {
        double tl = g_prof ? now_s() : 0.0;
        /* Compute k and v before overwriting hq (which iq/ik/iv alias on local layers). */
        if (S == 1) {
            loop_gate_3(c, L, w->hk, w->hv, w->hq, ik, iv, iq, msg);
        } else {
            loop_gate(c, L->lg_down[1], L->lg_fgt[1], L->lg_gain[1], w->hk, ik, msg[1], S);
            loop_gate(c, L->lg_down[2], L->lg_fgt[2], L->lg_gain[2], w->hv, iv, msg[2], S);
            loop_gate(c, L->lg_down[0], L->lg_fgt[0], L->lg_gain[0], w->hq, iq, msg[0], S);
        }
        iq = w->hq; ik = w->hk; iv = w->hv;
        if (g_prof) g_t_lgate += now_s() - tl;
    }

    if (local && !msg) {
        for (int t = 0; t < S; t++) rmsnorm_row(w->nq + (int64_t)t * D, iq + (int64_t)t * D, L->in_ln, D, c->eps);
        attention(m, L, &s->l[v], i, w->nq, w->nq, w->nq, S, pos0, w->a);
    } else {
        const float *gq = local ? L->in_ln : L->qin_ln;
        const float *gk = local ? L->in_ln : L->kin_ln;
        const float *gv = local ? L->in_ln : L->vin_ln;
        for (int t = 0; t < S; t++) {
            rmsnorm_row(w->nq + (int64_t)t * D, iq + (int64_t)t * D, gq, D, c->eps);
            rmsnorm_row(w->nk + (int64_t)t * D, ik + (int64_t)t * D, gk, D, c->eps);
            rmsnorm_row(w->nv + (int64_t)t * D, iv + (int64_t)t * D, gv, D, c->eps);
        }
        attention(m, L, &s->l[v], i, w->nq, w->nk, w->nv, S, pos0, w->a);
    }

    double tc = g_prof ? now_s() : 0.0;
    sconv_static(w->a, S, D, L->a_cw, s->l[v].cs[2], c->conv_k);
    if (g_prof) g_t_conv += now_s() - tc;

    if (i % blk == 0) {
        if (B == maxb) { fprintf(stderr, "inkling2: exceeded %d attention-residual blocks\n", maxb); exit(1); }
        blocks[B] = falloc(SD);
        memcpy(blocks[B++], x, (size_t)SD * sizeof(float));
        memcpy(w->res, w->a, (size_t)SD * sizeof(float));
    } else {
        for (int64_t j = 0; j < SD; j++) w->res[j] = x[j] + w->a[j];
    }

    double tr2 = g_prof ? now_s() : 0.0;
    float *mo = w->hq;
    float *outs[1] = { mo };
    attn_res(c, L->mq, 1, blocks, B, w->res, S, outs);
    if (g_prof) g_t_res += now_s() - tr2;
    if (msg) {
        double tl = g_prof ? now_s() : 0.0;
        loop_gate(c, L->lg_down[3], L->lg_fgt[3], L->lg_gain[3], mo, mo, msg[3], S);
        if (g_prof) g_t_lgate += now_s() - tl;
    }

    for (int t = 0; t < S; t++) rmsnorm_row(w->nq + (int64_t)t * D, mo + (int64_t)t * D, L->post_ln, D, c->eps);
    moe_forward(m, L, i, w->nq, S, mo, w);

    double tc2 = g_prof ? now_s() : 0.0;
    sconv_static(mo, S, D, L->m_cw, s->l[v].cs[3], c->conv_k);
    if (g_prof) g_t_conv += now_s() - tc2;

    for (int64_t j = 0; j < SD; j++) x[j] = w->res[j] + mo[j];
    *Bp = B;
}

#ifdef COLI_CUDA
typedef struct {
    const Model *m;
} Ink2CpuMoeCtx;

static Scratch g_cpu_moe_sc;
static int64_t g_cpu_moe_ycap;

static void ink2_cpu_moe_cb(void *ctx, int layer, const float *x_host, int S, float *out_host) {
    const Model *m = ((const Ink2CpuMoeCtx *)ctx)->m;
    const Cfg *c = &m->c;
    if (S > 1 && S <= 1024 && !g_exact) {
        int64_t need = (int64_t)S * c->K * c->D;
        if (need > g_cpu_moe_ycap) {
            free(g_cpu_moe_sc.moe_y);
            g_cpu_moe_sc.moe_y = falloc(need);
            g_cpu_moe_ycap = need;
        }
    }
    moe_forward(m, &m->L[layer], layer, x_host, S, out_host, &g_cpu_moe_sc);
}
#endif

/* S tokens at positions pos0..; logits [S, unpad_vocab] if logits_all, else last row only. */
static void forward(const Model *m, State *s, const int *ids, int S, int pos0, float *logits, int logits_all) {
    const Cfg *c = &m->c;
    const int D = c->D, L = c->n_layers, blk = c->res_block, V = c->unpad_vocab;
    const int64_t SD = (int64_t)S * D;
    state_reserve(m, s, pos0 + S);

    float *x = falloc(SD), *erow = falloc(D);
    for (int t = 0; t < S; t++) {
        int id = ids[t];
        if (id < 0 || id >= c->vocab) { fprintf(stderr, "token id %d out of range [0, %d)\n", id, c->vocab); exit(1); }
        const float *e = wt_row(m->embed, (int64_t)id * D, erow, D);
        if (m->embed_norm) rmsnorm_row(x + (int64_t)t * D, e, m->embed_norm, D, c->eps);
        else memcpy(x + (int64_t)t * D, e, (size_t)D * sizeof(float));
    }
    free(erow);

#ifdef COLI_CUDA
    if (m->gm.active && !g_exact && s->gs.l) {
        Ink2CpuMoeCtx cb = { m };
        Ink2CudaProf cprof;
        memset(&cprof, 0, sizeof(cprof));
        int rc = ink2_cuda_forward(&m->gm, &s->gs, x, S, pos0, logits, logits_all,
                                   g_f32_act,
                                   m->gm.n_exp_gpu < L ? ink2_cpu_moe_cb : NULL,
                                   &cb, g_prof ? &cprof : NULL);
        free(x);
        if (rc != 0) { fprintf(stderr, "[inkling2] CUDA forward failed\n"); exit(1); }
        if (pos0 + S > s->len) s->len = pos0 + S;
        if (g_prof) {
            g_t_res += cprof.res; g_t_lgate += cprof.lgate; g_t_aproj += cprof.aproj;
            g_t_sdpa += cprof.sdpa; g_t_conv += cprof.conv; g_t_moer += cprof.moer;
            g_t_moee += cprof.moee; g_t_head += cprof.head;
        }
        return;
    }
#endif

    const int maxb = (L + blk - 1) / blk;
    const int loop = c->loop_p > 1, ls = loop ? c->loop_s : L, le = loop ? c->loop_e : L;
    float **blocks = calloc((size_t)maxb, sizeof(float *));
    float **prevb  = calloc((size_t)maxb, sizeof(float *));
    if (!blocks || !prevb) { fprintf(stderr, "OOM\n"); exit(1); }
    Scratch w = { falloc(SD), falloc(SD), falloc(SD), falloc(SD), falloc(SD), falloc(SD), falloc(SD), falloc(SD),
                  (S > 1 && S <= 1024 && !g_exact) ? falloc((int64_t)S * c->K * D) : NULL, NULL, 0, NULL, NULL, NULL, NULL };
    int B = 0;

    for (int i = 0; i < ls; i++) run_layer(m, s, i, i, x, S, pos0, blocks, &B, maxb, NULL, &w);
    if (loop) {
        float *pre = falloc(SD), *xprev = falloc(SD);
        float *mbuf[4] = { falloc(SD), falloc(SD), falloc(SD), falloc(SD) };
        memcpy(pre, x, (size_t)SD * sizeof(float));
        const int preB = B;
        int nprev = 0;
        for (int p = 0; p < c->loop_p; p++) {
            if (p > 0) {
                for (int b = 0; b < nprev; b++) free(prevb[b]);
                nprev = 0;
                for (int b = preB; b < B; b++) {
                    if (b == preB) free(blocks[b]);
                    else prevb[nprev++] = blocks[b];
                    blocks[b] = NULL;
                }
                B = preB;
                memcpy(xprev, x, (size_t)SD * sizeof(float));
                memcpy(x, pre, (size_t)SD * sizeof(float));
            }
            for (int i = ls; i < le; i++) {
                if (p > 0) {
                    double tr = g_prof ? now_s() : 0.0;
                    attn_res(c, m->loopq + (int64_t)(i - ls) * 4 * D, 4, prevb, nprev, xprev, S, mbuf);
                    if (g_prof) g_t_res += now_s() - tr;
                }
                run_layer(m, s, i, sl_of(c, p, i), x, S, pos0, blocks, &B, maxb, p > 0 ? mbuf : NULL, &w);
            }
        }
        for (int b = 0; b < nprev; b++) free(prevb[b]);
        free(pre); free(xprev);
        for (int j = 0; j < 4; j++) free(mbuf[j]);
    }
    for (int i = le; i < L; i++) run_layer(m, s, i, i, x, S, pos0, blocks, &B, maxb, NULL, &w);

    if (pos0 + S > s->len) s->len = pos0 + S;

    if (logits) {
        float *outs[1] = { w.hq };
        attn_res(c, m->out_query, 1, blocks, B, x, S, outs);
        memcpy(x, w.hq, (size_t)SD * sizeof(float));

        double th = g_prof ? now_s() : 0.0;
        if (logits_all) {
            for (int t = 0; t < S; t++) rmsnorm_row(w.nq + (int64_t)t * D, x + (int64_t)t * D, m->final_norm, D, c->eps);
            mmw(logits, w.nq, m->lm_head, S, D, V);
            ink2_head_post(c, logits, (int64_t)S * V);
        } else {
            rmsnorm_row(w.nq, x + (int64_t)(S - 1) * D, m->final_norm, D, c->eps);
            mmw(logits, w.nq, m->lm_head, 1, D, V);
            ink2_head_post(c, logits, V);
        }
        if (g_prof) g_t_head += now_s() - th;
    }

    for (int b = 0; b < B; b++) free(blocks[b]);
    free(blocks); free(prevb); free(x);
    free(w.hq); free(w.hk); free(w.hv); free(w.nq); free(w.nk); free(w.nv); free(w.a); free(w.res); free(w.moe_y); free(w.moe_tbuf); free(w.moe_xh); free(w.moe_xi); free(w.moe_xsc); free(w.moe_xsum);
}

/* ---------- oracle ---------- */
static char *read_file_all(const char *path, long *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)n + 1);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    b[n] = 0; fclose(f);
    if (len_out) *len_out = n;
    return b;
}

static int argmax_v(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

static int run_oracle(const Model *m, const char *ref_path) {
    const Cfg *c = &m->c;
    const int V = c->unpad_vocab;
    char *rbuf = read_file_all(ref_path, NULL);
    jval *r = json_parse_checked(rbuf);
    int np = 0, nf = 0, ntf = 0;
    int *prompt = read_int_array(r, "prompt_ids", &np);
    int *full   = read_int_array(r, "full_ids", &nf);
    int *tf     = read_int_array(r, "tf_pred", &ntf);
    jval *lj    = json_get(r, "prompt_last_logits");
    if (!lj) lj = json_get(r, "logits_last");
    double ppl_ref = jnum(r, "ppl_ref", 0.0);
    if (!prompt || !full || !tf || np < 1 || nf < np) {
        fprintf(stderr, "bad oracle json %s\n", ref_path); exit(1);
    }

    /* 1. Prompt last-position logits + greedy generation */
    State s1; state_init(m, &s1);
    float *l1 = falloc(V);
    forward(m, &s1, prompt, np, 0, l1, 0);
    int num_ok = 1;
    if (lj && lj->t == J_ARR && lj->len == V) {
        double md = 0.0, sc = 1e-6;
        for (int i = 0; i < V; i++) {
            double rv = lj->kids[i]->num, d = fabs((double)l1[i] - rv);
            if (fabs(rv) > sc) sc = fabs(rv);
            if (d > md) md = d;
        }
        num_ok = (md / sc) < 1e-3;
        printf("logits: max|diff| %.3e (rel %.2e) — %s\n", md, md / sc, num_ok ? "ok" : "DRIFT");
    }
    const int ngen = nf - np;
    int *got = malloc((size_t)(ngen > 0 ? ngen : 1) * sizeof(int));
    int gen_ok = 0;
    for (int i = 0; i < ngen; i++) {
        int tk = argmax_v(l1, V);
        got[i] = tk;
        if (tk == full[np + i]) gen_ok++;
        if (i + 1 < ngen) forward(m, &s1, &tk, 1, np + i, l1, 0);
    }
    state_free(m, &s1);

    /* 2. Teacher forcing + perplexity on full_ids */
    State s2; state_init(m, &s2);
    float *all_l = falloc((int64_t)nf * V);
    forward(m, &s2, full, nf, 0, all_l, 1);
    int tf_ok = 0;
    for (int t = 0; t < ntf && t < nf; t++)
        if (argmax_v(all_l + (int64_t)t * V, V) == tf[t]) tf_ok++;
    double nll = 0.0;
    for (int t = 0; t < nf - 1; t++) {
        const float *row = all_l + (int64_t)t * V;
        float mx = row[0];
        for (int i = 1; i < V; i++) if (row[i] > mx) mx = row[i];
        double se = 0.0;
        for (int i = 0; i < V; i++) se += exp((double)row[i] - mx);
        nll -= ((double)row[full[t + 1]] - mx - log(se));
    }
    double ppl = nf > 1 ? exp(nll / (nf - 1)) : 0.0;
    free(all_l);
    state_free(m, &s2);

    /* 3. Split prefill equivalence across conv, KV, and loop pass states */
    int split_ok = 1;
    if (np >= 4) {
        int cut = np / 2 + 1;
        State a, b; state_init(m, &a); state_init(m, &b);
        float *la = falloc(V), *lb = falloc(V);
        forward(m, &a, prompt, np, 0, la, 0);
        forward(m, &b, prompt, cut, 0, lb, 0);
        forward(m, &b, prompt + cut, np - cut, cut, lb, 0);
        double sc = 1e-6, md = 0.0;
        for (int i = 0; i < V; i++) { double v = fabs(la[i]); if (v > sc) sc = v; }
        for (int i = 0; i < V; i++) { double d = fabs((double)la[i] - lb[i]); if (d > md) md = d; }
        split_ok = (md / sc) < 1e-4;
        printf("split prefill (%d+%d): max|diff| %.3e — %s\n", cut, np - cut, md, split_ok ? "ok" : "DIVERGED");
        state_free(m, &a); state_free(m, &b); free(la); free(lb);
    }

    printf("teacher forcing: %d/%d   greedy: %d/%d   ppl %.4f (ref %.4f, %+.2f%%)\n",
           tf_ok, ntf, gen_ok, ngen, ppl, ppl_ref, ppl_ref > 0 ? (ppl - ppl_ref) / ppl_ref * 100.0 : 0.0);
    if (gen_ok != ngen) {
        printf("  ref: "); for (int i = 0; i < ngen; i++) printf("%d ", full[np + i]);
        printf("\n  got: "); for (int i = 0; i < ngen; i++) printf("%d ", got[i]);
        printf("\n");
    }
    int ok = (tf_ok == ntf) && (gen_ok == ngen) && num_ok && split_ok;
    printf("%s\n", ok ? "ORACLE PASS" : "ORACLE FAIL");
    json_free(r); free(rbuf); free(prompt); free(full); free(tf); free(l1); free(got);
    return !ok;
}

/* ---------- generation & serve ---------- */
static int is_eos(const Cfg *c, int t) {
    for (int e = 0; e < c->n_eos; e++) if (t == c->eos[e]) return 1;
    return 0;
}

/* Chunked prefill: keeps every chunk <= 768 (within moe_y's <= 1024 parallel-expert
 * AVX-512 vdpbf16ps path and bounded O(512) scratch RAM), skips intermediate lm_head
 * work, and polls CANCEL between chunks when cancel_id != NULL. Returns 1 if cancelled. */
#define INK2_PF_CHUNK 512
static int forward_chunked(const Model *m, State *s, const int *ids, int S, int pos0,
                           float *logits, const char *cancel_id) {
    for (int off = 0; off < S; ) {
        int rem = S - off;
        int ch = rem <= INK2_PF_CHUNK + INK2_PF_CHUNK / 2 ? rem : INK2_PF_CHUNK;
        int last = (off + ch == S);
        forward(m, s, ids + off, ch, pos0 + off, last ? logits : NULL, 0);
        off += ch;
        if (!last && cancel_id) {
            while (stdin_readable()) {
                if (serve_read_cmd(cancel_id) != 0) return 1;
            }
        }
    }
    return 0;
}

static void generate(const Model *m, Tok *T, const char *text, int n_gen, float temp, float top_p) {
    const Cfg *c = &m->c;
    const int V = c->unpad_vocab;
    int cap = (int)strlen(text) + 16, *ids = malloc((size_t)cap * sizeof(int));
    int np = tok_encode(T, text, (int)strlen(text), ids, cap);
    if (np <= 0) { fprintf(stderr, "empty prompt\n"); free(ids); return; }
    State s; state_init(m, &s);
    float *lg = falloc(V);
    if (g_prof) prof_reset();
    double t0 = now_s();
    forward_chunked(m, &s, ids, np, 0, lg, NULL);
    double pre = now_s() - t0;
    fprintf(stderr, "[inkling2] prefill %d tok in %.2fs (%.1f tok/s)\n", np, pre, pre > 0 ? np / pre : 0.0);
    if (g_prof) { prof_print("prefill"); prof_reset(); }
    double td = now_s();
    int ngen = 0;
    for (int i = 0; i < n_gen; i++) {
        int tk = temp > 0 ? sample_logits(lg, V, temp, top_p) : argmax_v(lg, V);
        if (is_eos(c, tk)) break;
        char buf[512];
        int bl = tok_decode(T, &tk, 1, buf, sizeof(buf) - 1);
        if (bl > 0) { fwrite(buf, 1, (size_t)bl, stdout); fflush(stdout); }
        ngen++;
        if (i + 1 < n_gen) forward(m, &s, &tk, 1, np + i, lg, 0);
    }
    double dec = now_s() - td;
    printf("\n");
    fprintf(stderr, "[inkling2] %d tok in %.2fs (%.2f tok/s), rss %.1f GB\n",
            ngen, dec, ngen > 0 && dec > 0 ? ngen / dec : 0.0, rss_gb());
    if (g_prof) prof_print("decode");
    state_free(m, &s); free(lg); free(ids);
}

/* 3-slot prefix cache for serve():
 *   PC_SYS    — static system+tools prefix ending before the first <|message_user|>
 *   PC_PROMPT — post-prefill state of the previous request (survives stripped thinking
 *               or re-serialized tool-call JSON on the next turn)
 *   PC_TURN   — post-decode state of the previous request (pure-extension fast path)
 * Every slot stores the exact token sequence and final logits; reuse is allowed only on
 * an exact prefix match (sconv and SWA ring buffers cannot be rewound arbitrarily). */
enum { PC_SYS = 0, PC_PROMPT = 1, PC_TURN = 2, PC_SLOTS = 3 };
typedef struct { State st; int *ids; float *lg; int len; } PCSlot;
typedef struct { PCSlot s[PC_SLOTS]; int enabled; int user_tok; } PrefixCache;

static void pc_slot_free(const Model *m, PCSlot *p) {
    state_free(m, &p->st);
    free(p->ids); p->ids = NULL;
    free(p->lg);  p->lg = NULL;
    p->len = 0;
}

static void pc_slot_save(const Model *m, PCSlot *p, const State *st, const int *ids, int len, const float *lg) {
    pc_slot_free(m, p);
    if (len <= 0) return;
    state_clone(m, &p->st, st);
    p->ids = malloc((size_t)len * sizeof(int));
    if (!p->ids) { fprintf(stderr, "OOM cache ids\n"); exit(1); }
    memcpy(p->ids, ids, (size_t)len * sizeof(int));
    p->lg = falloc(m->c.unpad_vocab);
    memcpy(p->lg, lg, (size_t)m->c.unpad_vocab * sizeof(float));
    p->len = len;
}

static void pc_slot_take(const Model *m, PCSlot *p, State *st, int *ids, int len, float *lg) {
    pc_slot_free(m, p);
    if (len <= 0) { state_free(m, st); free(ids); free(lg); return; }
#ifdef COLI_CUDA
    if (st->gs.l) {
        /* Snapshot GPU state to host RAM so PC_TURN pins 0 bytes of VRAM between turns. */
        state_clone(m, &p->st, st);
        state_free(m, st);
    } else {
        p->st = *st; memset(st, 0, sizeof(*st));
    }
#else
    p->st = *st; st->l = NULL; st->len = 0;
#endif
    p->ids = ids;
    p->lg = lg;
    p->len = len;
}

static int pc_match(const PrefixCache *pc, const int *ids, int np) {
    if (!pc->enabled) return -1;
    int best = -1, best_len = 0;
    for (int k = 0; k < PC_SLOTS; k++) {
        int l = pc->s[k].len;
        if (l > best_len && l <= np && memcmp(pc->s[k].ids, ids, (size_t)l * sizeof(int)) == 0) {
            best = k;
            best_len = l;
        }
    }
    return best;
}

static void serve_one(const Model *m, Tok *T, PrefixCache *pc, SReq *q) {
    const Cfg *c = &m->c;
    const int V = c->unpad_vocab;
    int cap = q->plen + 16, *ids = malloc((size_t)cap * sizeof(int));
    if (!ids) { fprintf(stderr, "OOM ids\n"); exit(1); }
    int np = tok_encode(T, q->payload, q->plen, ids, cap);
    const char *bad = np <= 0 ? "empty prompt" : serve_fit(np, &q->max_tok, c->ctx_max);
    if (bad) { printf("ERROR %s %s\n", q->id, bad); fflush(stdout); free(ids); return; }
    int *hist = malloc((size_t)(np + q->max_tok) * sizeof(int));
    if (!hist) { fprintf(stderr, "OOM hist\n"); exit(1); }
    memcpy(hist, ids, (size_t)np * sizeof(int));
    free(ids);

    double t0 = now_s();
    int best = pc_match(pc, hist, np);
    int reuse = best >= 0 ? pc->s[best].len : 0;
    State s; memset(&s, 0, sizeof(s));
    float *lg = falloc(V);
    if (best >= 0) {
        state_clone(m, &s, &pc->s[best].st);
        if (reuse == np) memcpy(lg, pc->s[best].lg, (size_t)V * sizeof(float));
    } else {
        state_init(m, &s);
    }

    int sys_end = 0;
    if (pc->enabled && pc->user_tok >= 0) {
        for (int k = 0; k < np; k++) {
            if (hist[k] == pc->user_tok) { sys_end = k; break; }
        }
    }
    int cancelled = 0;
    if (reuse < np) {
        if (pc->enabled && sys_end >= 32 && sys_end < np && reuse < sys_end) {
            cancelled = forward_chunked(m, &s, hist + reuse, sys_end - reuse, reuse, lg, q->id);
            if (!cancelled) {
                pc_slot_save(m, &pc->s[PC_SYS], &s, hist, sys_end, lg);
                cancelled = forward_chunked(m, &s, hist + sys_end, np - sys_end, sys_end, lg, q->id);
            }
        } else {
            cancelled = forward_chunked(m, &s, hist + reuse, np - reuse, reuse, lg, q->id);
        }
    }
    if (!cancelled && pc->enabled && !(best == PC_PROMPT && reuse == np)) {
        pc_slot_save(m, &pc->s[PC_PROMPT], &s, hist, np, lg);
    }
    double t1 = now_s(), t_pf = t1 - t0;

    int gen = 0, limited = cancelled ? 0 : 1, hist_len = np;
    for (int i = 0; i < q->max_tok && !cancelled; i++) {
        int tk = q->temp > 0 ? sample_logits(lg, V, q->temp, q->top_p) : argmax_v(lg, V);
        if (is_eos(c, tk)) { limited = 0; break; }
        char buf[512];
        int bl = tok_decode(T, &tk, 1, buf, sizeof(buf) - 1);
        printf("DATA %s %d\n", q->id, bl > 0 ? bl : 0);
        if (bl > 0) fwrite(buf, 1, (size_t)bl, stdout);
        printf("\n"); fflush(stdout);
        gen++;
        while (stdin_readable()) { int r = serve_read_cmd(q->id); if (r != 0) { cancelled = 1; limited = 0; break; } }
        if (i + 1 < q->max_tok && !cancelled) {
            forward(m, &s, &tk, 1, np + i, lg, 0);
            hist[hist_len++] = tk;
        }
    }
    double t_end = now_s(), t_dec = t_end - t1, dt = t_end - t0;
    printf("DONE %s STAT %d %.3f %.1f %.2f %d %d\n",
           q->id, gen, dt > 0 ? gen / dt : 0.0, 100.0, rss_gb(), np, limited);
    fflush(stdout);
    fprintf(stderr, "[inkling2] %s: reuse %d/%d tok, prefill %d in %.2fs, gen %d in %.2fs (%.2f tok/s), rss %.1f GB\n",
            q->id, reuse, np, np - reuse, t_pf, gen, t_dec, gen > 0 && t_dec > 0 ? gen / t_dec : 0.0, rss_gb());

    if (pc->enabled && hist_len > np) {
        pc_slot_take(m, &pc->s[PC_TURN], &s, hist, hist_len, lg);
    } else {
        state_free(m, &s); free(hist); free(lg);
    }
}

static int serve(const Model *m, Tok *T) {
    setvbuf(stdin, NULL, _IONBF, 0);
    const char *sd = getenv("SEED");
    g_rng ^= sd ? (uint64_t)strtoull(sd, NULL, 10) : (uint64_t)time(NULL) * 2654435761u;
    PrefixCache pc;
    memset(&pc, 0, sizeof(pc));
    const char *pce = getenv("INK2_PREFIX_CACHE");
    pc.enabled = (!pce || strcmp(pce, "0") != 0);
    pc.user_tok = -1;
    if (pc.enabled) {
        int ut[4];
        if (tok_encode(T, "<|message_user|>", 16, ut, 4) == 1) pc.user_tok = ut[0];
    }
    fputs("\x01\x01READY\x01\x01\n", stdout);
    printf("STAT 0 0.0 0.0 %.2f 0 0\n", rss_gb());
    fflush(stdout);
    for (;;) {
        if (!g_qn) { if (serve_read_cmd(NULL) < 0) break; continue; }
        SReq q = g_q[0];
        memmove(g_q, g_q + 1, (size_t)(--g_qn) * sizeof(SReq));
        if (serve_take_cancel(q.id)) {
            printf("DONE %s STAT 0 0.000 100.0 %.2f 0 0\n", q.id, rss_gb()); fflush(stdout);
        } else serve_one(m, T, &pc, &q);
        free(q.payload);
    }
    for (int k = 0; k < PC_SLOTS; k++) pc_slot_free(m, &pc.s[k]);
    return 0;
}

int main(int argc, char **argv) {
    moe_omp_autotune();
    if (getenv("INK2_CUDA_TEST")) {
#ifdef COLI_CUDA
        return ink2_cuda_selftest();
#else
        fprintf(stderr, "[inkling2] built without CUDA=1\n");
        return 1;
#endif
    }
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "set SNAP=<snapshot directory>\n"); return 1; }
    if (getenv("EXACT")) g_exact = 1;
    if (getenv("INK2_IDOT")) g_idot = 1;
    if (getenv("INK2_F32_ACT")) g_f32_act = 1;
    if (getenv("INK2_F32_KV")) g_f32_kv = 1;
    if (getenv("INK2_NO_VNNI")) g_no_vnni = 1;
    if (getenv("INK2_PROF")) g_prof = 1;
    if (getenv("INK2_GPU_LAYERS")) g_gpu_layers = atoi(getenv("INK2_GPU_LAYERS"));
    if (getenv("INK2_ORACLE_GPU")) g_oracle_gpu = 1;
    const char *ref = NULL, *pfile = NULL, *prompt = NULL;
    int n_gen = 64;
    float temp = 0.f, top_p = 0.95f;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-f") && i + 1 < argc) pfile = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strstr(argv[i], ".json")) ref = argv[i];
    }
    if (getenv("SEED")) g_rng = strtoull(getenv("SEED"), NULL, 10);
    if (ref && !g_oracle_gpu) g_exact = 1;

    Model m;
    double t0 = now_s();
    model_load(&m, snap);
    int nloc = 0;
    for (int i = 0; i < m.c.n_layers; i++) nloc += m.c.local[i];
    char xtag[64] = "";
    static const char *const xfn[5] = { "f32", "int4", "int4-g64", "nvfp4", "mxfp8" };
    for (int f = 1; f < 5; f++)
        if (m.xq_mask & (1 << f)) { strcat(xtag, xtag[0] ? "+" : " "); strcat(xtag, xfn[f]); }
    fprintf(stderr, "[inkling2] %d layers (%d local, %d global), loop %d..%d x%d (%d state), %d experts (top-%d)%s, loaded in %.1fs (rss %.1f GB)\n",
            m.c.n_layers, nloc, m.c.n_layers - nloc, m.c.loop_s, m.c.loop_e, m.c.loop_p, m.c.n_state,
            m.c.E, m.c.K, xtag, now_s() - t0, rss_gb());
    if (ref) return run_oracle(&m, ref);

    char tkp[1024]; snprintf(tkp, sizeof(tkp), "%s/tokenizer.json", snap);
    Tok T; tok_load(&T, tkp);
    if (getenv("SERVE")) return serve(&m, &T);
    char *txt = NULL;
    if (pfile) txt = read_file_all(pfile, NULL);
    else if (prompt) txt = strdup(prompt);
    else {
        fprintf(stderr, "usage: %s -p \"prompt\" | -f prompt.txt [-n N] [-t temp] | <ref.json> | SERVE=1\n", argv[0]);
        return 1;
    }
    generate(&m, &T, txt, n_gen, temp, top_p);
    free(txt);
    return 0;
}
