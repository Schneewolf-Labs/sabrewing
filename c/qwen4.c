/* qwen4.c — Qwen4-MoE engine (Hyper-Connections + PLE n-gram embeddings +
 * Gated DeltaNet linear attention + QSA sparse full attention + 256-expert MoE).
 *
 * Architecture (validated token-exact against transformers' modeling_qwen4_moe.py):
 *   - Multi-stream residual (hc_count=4, hc_lowrank=256):
 *       embed_tokens(id) replicated across hc_count streams -> [hc_count * D].
 *       Each attn / mlp block is wrapped in Qwen4MoeTextGatedResidual:
 *         hn = group_rmsnorm(hyper_in, group=D)         (1 + weight)
 *         w  = sigmoid(W_up @ silu((W_down @ hn) / hc_count))
 *         x  = mean_s(w[s] * hn[s])                     [D]
 *         inj = 2 * sigmoid((W_inj @ hn) / hc_count)    [hc_count]
 *         hyper_out[s] = hyper_in[s] + inj[s] * sublayer(x)
 *       Final hyper_connection_mixer (no W_inj) collapses [hc_count * D] -> [D]
 *       directly into lm_head (no separate input_layernorm / final norm).
 *   - Per-Layer N-gram Embedding (PLE) at ple_layer_ids (1-indexed, e.g. [2] -> layer 1):
 *       Hashed 2-gram & 3-gram lookup with EOS segment reset, pread on demand from
 *       safetensors (zero VRAM, OS page-cached), key/value proj, grouped RMSNorm,
 *       signed-sqrt gating, dilated depthwise conv1d (kernel=4, dilation=ngram_size),
 *       residual add into all hc_count streams.
 *   - Linear attention (30/40 layers): Gated DeltaNet (shared moe_linattn.h) with
 *     configurable output_gate_type ("sigmoid" in Qwen4 vs "silu" in Qwen3.5).
 *   - Full attention (10/40 layers): GQA + interleaved per-head output gate +
 *     QK-RMSNorm + partial RoPE + QSA compressed-block sparse indexer.
 *   - MoE: softmax(all E) -> top-K -> renormalize + sigmoid-gated shared expert.
 *
 * Validation: SNAP=tiny_qwen4 ./qwen4 tiny_qwen4/ref_qwen4.json must be token-exact
 * against transformers (tools/make_tiny_qwen4.py builds both).
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "compat.h"
#include "json.h"
#include "moe_math.h"
#include "moe_matmul.h"
#include "moe_quant.h"
#include "moe_attn.h"
#include "moe_linattn.h"
#include "moe_sample.h"
#include "moe_util.h"
#include "moe_serve.h"
#include "moe_oracle.h"
#include "st.h"
#include "tok.h"

#ifdef COLI_CUDA
#include "backend_cuda_qwen4.h"
#endif

#define MAXL 80
#define MAX_HC 16
#define MAX_PLE_SHARDS 512

static int g_exact = 0;          /* double accumulation, for the oracle */
static int g_cuda = 0;           /* 1 = GPU tier active */
static int g_q8 = 1;             /* 1 = quantize bf16 dense weights to Q8_0 (GPU & CPU) */
static int g_dense_q4 = 0;       /* Q4_DENSE_Q4=1: Q4_0 (group-32, BF16 scales) for CPU dense + lm_head */
static double g_vram_gb = 0;     /* what we actually uploaded */

/* ---------- config ---------- */
typedef struct {
    int n_layers, D, V;
    int hc_count, hc_lowrank, hc_D;            /* hyper-connections */
    int n_heads, n_kv, head_dim;               /* full attention */
    int idx_nh, idx_nkv, idx_hd;               /* QSA sparse indexer */
    int idx_budget, idx_ratio;
    int E, K, moe_I, shared_I, norm_topk_prob; /* MoE */
    int lin_kh, lin_vh, lin_kd, lin_vd, conv_k;/* gated delta net */
    int key_dim, value_dim, conv_dim;
    int lin_gate_sigmoid;                      /* 1 = sigmoid (Qwen4), 0 = silu */
    int is_linear[MAXL];
    int ple_layer[MAXL];                       /* 1 if layer has PLE */
    int ple_embed_dim, ple_conv_k;
    int ngram_size, heads_per_ngram, ngram_heads, ple_head_dim;
    int ple_eos_id;                            /* EOS id used by PLE segment reset */
    float eps;
    float inv[256];                            /* rotary inverse frequencies */
    int rdim;                                  /* rotated dims per head (<= head_dim) */
    int ctx_max;
    int eos[8], n_eos;                         /* stop tokens (generation_config.json) */
} Cfg;

typedef struct {
    float *norm;                               /* [hc_D], +1 folded */
    void *w_down, *w_up, *w_inj;               /* w_inj NULL for final mixer */
    void *d_w_down, *d_w_up, *d_w_inj;
} HC;

typedef struct {
    int64_t *mult;                             /* [ngram_size] */
    int64_t *vsizes;                           /* [ngram_heads] */
    int64_t *offsets;                          /* [ngram_heads] */
    st_tensor *shards[MAX_PLE_SHARDS];
    int64_t shard_off[MAX_PLE_SHARDS + 1];     /* cumulative row offsets */
    int n_shards;
    void *wk, *wv;                             /* [hc_D, ple_embed_dim], [D, ple_embed_dim] */
    void *d_wk, *d_wv;
    float *nk, *nq, *nc;                       /* [hc_D], +1 folded */
    float *conv_w;                             /* [hc_D, ple_conv_k] */
} PLE;

typedef struct {
    HC attn_hc, mlp_hc;
    int has_ple;
    PLE ple;
    /* full attention */
    void *wq, *wk, *wv, *wo;
    float *qn, *kn;
    void *w_idx_qk;                            /* [(idx_nh+idx_nkv)*idx_hd, D] */
    float *idx_qn, *idx_kn;                    /* [idx_hd], +1 folded */
    /* linear attention */
    void *w_qkv, *w_z, *w_b, *w_a, *w_out;
    float *conv_w, *dt_bias, *A_log, *gnorm;
    /* MoE */
    float *router, *sgate;
    int xq;                                    /* 0 = f32, 1 = int4, 2 = int8 */
    int xgs;                                   /* 0 = per-row f32 scales, 32/64 = group-xgs bf16 scales */
    int xs_bf16;                               /* 1 = gu_s/dn_s are uint16_t bf16, 0 = float32 */
    uint8_t *gu_q, *dn_q;                      /* int4 packed (u8) or int8 (i8) fused experts */
    void *gu_s, *dn_s;                         /* float* (xgs=0) or uint16_t* bf16 (xgs>0) */
    float **eg, **eu, **ed;                    /* f32 per-expert (tiny oracle) */
    void *sg, *su, *sd;                        /* shared expert */
    /* VRAM copies; NULL = CPU path */
    void *d_wq, *d_wk, *d_wv, *d_wo, *d_w_idx_qk;
    void *d_w_qkv, *d_w_z, *d_w_b, *d_w_a, *d_w_out;
    void *d_sg, *d_su, *d_sd;
    void *d_gu_q, *d_dn_q;
    void *d_gu_s, *d_dn_s;
} Layer;

typedef struct {
    shards S;
    Cfg c;
    Layer L[MAXL];
    HC final_hc;
    void *embed, *lm_head;
    void *d_lm_head;
    int xq;                                    /* 1 = int4 fused experts */
    int res_dt;                                /* 0 f32, 1 bf16 */
#ifdef COLI_CUDA
    Q4CudaModel gm;
#endif
} Model;

typedef struct {
    float **k, **v;                            /* [layer], [ctx][n_kv*head_dim] (CPU f32) */
    float **idx_k_comp;                        /* [layer], [max_groups][idx_hd] (CPU f32) */
    uint16_t **k_bf16, **v_bf16;               /* [layer], [ctx][n_kv*head_dim] (GPU BF16 snapshot) */
    uint16_t **idx_k_comp_bf16;                /* [layer], [max_groups][idx_hd] (GPU BF16 snapshot) */
    float **idx_k_tail;                        /* [layer], [idx_ratio][idx_hd] */
    int *idx_n_comp;                           /* [layer] */
    int *idx_tail_len;                         /* [layer] */
    LinAttnState *ls;                          /* [layer] */
    int64_t **ple_tok_ctx;                     /* [layer], [ngram_size - 1] */
    float **ple_conv_buf;                      /* [layer], [(ple_conv_k-1)*ngram_size][hc_D] */
    int cap;
    int len;
    int kv_bf16;
#ifdef COLI_CUDA
    Q4CudaState gs;
    int use_gpu;
#endif
} State;

/* ---------- loading ---------- */
static void cfg_load(Cfg *c, const char *dir) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    char *buf = moe_read_file(path, NULL);
    char *arena = NULL;
    jval *root = json_parse(buf, &arena);
    jval *o = json_get(root, "text_config");
    if (!o) o = root;

    c->n_layers = (int)jnum(o, "num_hidden_layers", 0);
    if (c->n_layers <= 0 || c->n_layers > MAXL) {
        fprintf(stderr, "unsupported num_hidden_layers %d\n", c->n_layers); exit(1); }
    c->D = (int)jnum(o, "hidden_size", 0);
    c->V = (int)jnum(o, "vocab_size", 0);
    c->hc_count = (int)jnum(o, "hc_count", 4);
    c->hc_lowrank = (int)jnum(o, "hc_lowrank", 256);
    if (c->hc_count <= 0 || c->hc_count > MAX_HC) {
        fprintf(stderr, "unsupported hc_count %d\n", c->hc_count); exit(1); }
    c->hc_D = c->hc_count * c->D;

    c->n_heads = (int)jnum(o, "num_attention_heads", 0);
    c->n_kv = (int)jnum(o, "num_key_value_heads", 0);
    c->head_dim = (int)jnum(o, "head_dim", c->D / (c->n_heads ? c->n_heads : 1));
    c->idx_nh = (int)jnum(o, "indexer_n_heads", 4);
    c->idx_nkv = (int)jnum(o, "indexer_kv_heads", 1);
    c->idx_hd = (int)jnum(o, "indexer_head_dim", 128);
    c->idx_budget = (int)jnum(o, "indexer_budget", 2048);
    c->idx_ratio = (int)jnum(o, "indexer_compress_ratio", 4);
    if (c->idx_nkv != 1) {
        fprintf(stderr, "unsupported indexer_kv_heads %d (expected 1)\n", c->idx_nkv); exit(1); }

    c->E = (int)jnum(o, "num_experts", 0);
    c->K = (int)jnum(o, "num_experts_per_tok", 0);
    c->moe_I = (int)jnum(o, "moe_intermediate_size", 0);
    c->shared_I = (int)jnum(o, "shared_expert_intermediate_size", 0);
    jval *ntp = json_get(o, "norm_topk_prob");
    c->norm_topk_prob = (ntp && ntp->t == J_BOOL) ? ntp->boolean : 1;

    c->lin_kh = (int)jnum(o, "linear_num_key_heads", 0);
    c->lin_vh = (int)jnum(o, "linear_num_value_heads", 0);
    c->lin_kd = (int)jnum(o, "linear_key_head_dim", 0);
    c->lin_vd = (int)jnum(o, "linear_value_head_dim", 0);
    c->conv_k = (int)jnum(o, "linear_conv_kernel_dim", 4);
    c->eps = (float)jnum(o, "rms_norm_eps", 1e-6);
    c->key_dim = c->lin_kh * c->lin_kd;
    c->value_dim = c->lin_vh * c->lin_vd;
    c->conv_dim = c->key_dim * 2 + c->value_dim;
    jval *ogt = json_get(o, "output_gate_type");
    c->lin_gate_sigmoid = (ogt && ogt->t == J_STR && !strcmp(ogt->str, "sigmoid")) ? 1 : 0;

    if (c->lin_kh && c->lin_vh % c->lin_kh) {
        fprintf(stderr, "value heads %d not a multiple of key heads %d\n", c->lin_vh, c->lin_kh);
        exit(1); }
    if (c->lin_kd > LINATTN_MAX_KDIM || c->lin_vd > LINATTN_MAX_VDIM) {
        fprintf(stderr, "linear head dim %d/%d exceeds LINATTN_MAX\n", c->lin_kd, c->lin_vd);
        exit(1); }

    /* layer_types */
    jval *lt = json_get(o, "layer_types");
    if (lt && lt->t == J_ARR) {
        if (lt->len != c->n_layers) {
            fprintf(stderr, "layer_types has %d entries, expected %d\n", lt->len, c->n_layers);
            exit(1); }
        for (int i = 0; i < c->n_layers; i++)
            c->is_linear[i] = lt->kids[i]->t == J_STR && !strcmp(lt->kids[i]->str, "linear_attention");
    } else {
        int iv = (int)jnum(o, "full_attention_interval", 4);
        for (int i = 0; i < c->n_layers; i++) c->is_linear[i] = ((i + 1) % iv) != 0;
    }

    /* PLE config: ple_layer_ids are 1-indexed (layer_idx + 1 in ple_layer_ids) */
    memset(c->ple_layer, 0, sizeof(c->ple_layer));
    jval *pl = json_get(o, "ple_layer_ids");
    if (pl && pl->t == J_ARR) {
        for (int i = 0; i < pl->len; i++) {
            int idx = (int)pl->kids[i]->num - 1;
            if (idx >= 0 && idx < c->n_layers) c->ple_layer[idx] = 1;
        }
    }
    c->ple_embed_dim = (int)jnum(o, "ple_embed_dim", c->D);
    c->ple_conv_k = (int)jnum(o, "ple_conv_kernel_size", 4);
    c->ngram_size = (int)jnum(o, "ngram_size", 3);
    c->heads_per_ngram = (int)jnum(o, "heads_per_ngram", 8);
    c->ngram_heads = (c->ngram_size - 1) * c->heads_per_ngram;
    c->ple_head_dim = c->ngram_heads > 0 ? c->ple_embed_dim / c->ngram_heads : 0;

    /* PLE eos_token_id comes from text_config.eos_token_id (scalar or first element) */
    jval *ce = json_get(o, "eos_token_id");
    if (ce && ce->t == J_NUM) c->ple_eos_id = (int)ce->num;
    else if (ce && ce->t == J_ARR && ce->len > 0 && ce->kids[0]->t == J_NUM)
        c->ple_eos_id = (int)ce->kids[0]->num;
    else c->ple_eos_id = 0;

    /* Rotary */
    jval *rp = json_get(o, "rope_parameters");
    float theta = (float)(rp ? jnum(rp, "rope_theta", 10000.0) : 10000.0);
    float prf = (float)(rp ? jnum(rp, "partial_rotary_factor", 1.0) : jnum(o, "partial_rotary_factor", 1.0));
    c->rdim = (int)(c->head_dim * prf) & ~1;
    if (c->rdim / 2 > (int)(sizeof(c->inv) / sizeof(c->inv[0]))) {
        fprintf(stderr, "rotary dim %d too large\n", c->rdim); exit(1); }
    for (int j = 0; j < c->rdim / 2; j++)
        c->inv[j] = 1.0f / powf(theta, (float)(2 * j) / (float)c->rdim);

    c->ctx_max = (int)jnum(o, "max_position_embeddings", 4096);

    /* Stop tokens (generation_config.json preferred) */
    c->n_eos = 0;
    for (int pass = 0; pass < 2 && !c->n_eos; pass++) {
        jval *src = NULL; char *gbuf = NULL; char *garena = NULL;
        if (pass == 0) {
            char gp[1024]; snprintf(gp, sizeof(gp), "%s/generation_config.json", dir);
            FILE *gf = fopen(gp, "rb");
            if (gf) {
                fseek(gf, 0, SEEK_END); long gn = ftell(gf); fseek(gf, 0, SEEK_SET);
                gbuf = malloc(gn + 1);
                if (fread(gbuf, 1, gn, gf) == (size_t)gn) { gbuf[gn] = 0; src = json_parse(gbuf, &garena); }
                fclose(gf);
            }
        } else src = o;
        jval *e = src ? json_get(src, "eos_token_id") : NULL;
        if (e && e->t == J_NUM) c->eos[c->n_eos++] = (int)e->num;
        else if (e && e->t == J_ARR)
            for (int i = 0; i < e->len && c->n_eos < 8; i++)
                if (e->kids[i]->t == J_NUM) c->eos[c->n_eos++] = (int)e->kids[i]->num;
        free(gbuf); free(garena);
    }
    free(buf); free(arena);
}

static float *load_t(Model *m, const char *name) {
    int64_t n = st_numel(&m->S, name);
    if (n < 0) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    float *p = falloc(n); st_read_f32(&m->S, name, p, 0); return p;
}
/* Qwen4MoeTextRMSNorm scales by (1 + weight); fold +1 at load. */
static float *load_norm(Model *m, const char *name) {
    int64_t n = st_numel(&m->S, name);
    if (n < 0) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    float *p = falloc(n); st_read_f32(&m->S, name, p, 0);
    for (int64_t i = 0; i < n; i++) p[i] += 1.f;
    return p;
}
static int64_t *load_i64(Model *m, const char *name) {
    st_tensor *t = st_find(&m->S, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    if (t->dtype != 4) { fprintf(stderr, "tensor %s dtype %d != I64\n", name, t->dtype); exit(1); }
    int64_t *p = malloc((size_t)t->nbytes);
    if (!p) { fprintf(stderr, "OOM %s\n", name); exit(1); }
    st_read_raw(&m->S, name, p, 0);
    return p;
}
static uint8_t *load_u8(Model *m, const char *name) {
    int64_t n = st_nbytes(&m->S, name);
    if (n < 0) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    uint8_t *p = malloc(n);
    if (!p) { fprintf(stderr, "OOM %lld\n", (long long)n); exit(1); }
    st_read_raw(&m->S, name, p, 0); return p;
}
static uint16_t *load_bf16_scales(Model *m, const char *name) {
    st_tensor *t = st_find(&m->S, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    if (t->dtype == 0) {
        uint16_t *p = malloc((size_t)t->numel * sizeof(uint16_t));
        if (!p) { fprintf(stderr, "OOM %s\n", name); exit(1); }
        st_read_raw(&m->S, name, p, 0);
        return p;
    }
    float *f = load_t(m, name);
    uint16_t *p = malloc((size_t)t->numel * sizeof(uint16_t));
    if (!p) { fprintf(stderr, "OOM %s\n", name); exit(1); }
    for (int64_t i = 0; i < t->numel; i++) {
        uint32_t u; memcpy(&u, &f[i], 4);
        p[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    free(f);
    return p;
}
static void *load_res(Model *m, const char *name) {
    st_tensor *t = st_find(&m->S, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); exit(1); }
    if (m->res_dt == 1 && t->dtype == 0) {
        uint16_t *p = malloc((size_t)t->numel * 2);
        if (!p) { fprintf(stderr, "OOM %s\n", name); exit(1); }
        st_read_raw(&m->S, name, p, 0); return p;
    }
    return load_t(m, name);
}
typedef struct {
    int8_t   *q8;
    float    *q8s;
    uint8_t  *q4;
    uint16_t *q4s;
} Q4CpuWt;

static inline float q4_bf16_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static void q4_quant_bf16_q8_g32(const uint16_t *w, int64_t O, int64_t I, int8_t **out_q, float **out_s) {
    const int64_t ng = I / 32;
    int8_t *q = malloc((size_t)(O * I));
    float *s = falloc(O * ng);
    if (!q) { fprintf(stderr, "OOM q8\n"); exit(1); }
    #pragma omp parallel for schedule(static) if (O >= 32)
    for (int64_t o = 0; o < O; o++) {
        const uint16_t *wr = w + o * I;
        int8_t *qr = q + o * I;
        float *sr = s + o * ng;
        for (int64_t g = 0; g < ng; g++) {
            float buf[32], am = 0.f;
            for (int c = 0; c < 32; c++) {
                float v = q4_bf16_f32(wr[g * 32 + c]);
                buf[c] = v;
                float a = fabsf(v);
                if (a > am) am = a;
            }
            float sc = am / 127.f;
            sr[g] = sc;
            float inv = sc > 0.f ? (1.f / sc) : 0.f;
            for (int c = 0; c < 32; c++) {
                int v = (int)lrintf(buf[c] * inv);
                if (v < -127) v = -127; else if (v > 127) v = 127;
                qr[g * 32 + c] = (int8_t)v;
            }
        }
    }
    *out_q = q; *out_s = s;
}

static void q4_quant_bf16_q4_g32(const uint16_t *w, int64_t O, int64_t I, uint8_t **out_q, uint16_t **out_s) {
    const int64_t ng = I / 32, rb = I / 2;
    uint8_t *q = malloc((size_t)(O * rb));
    uint16_t *s = malloc((size_t)(O * ng) * sizeof(uint16_t));
    if (!q || !s) { fprintf(stderr, "OOM q4\n"); exit(1); }
    #pragma omp parallel for schedule(static) if (O >= 32)
    for (int64_t o = 0; o < O; o++) {
        const uint16_t *wr = w + o * I;
        uint8_t *qr = q + o * rb;
        uint16_t *sr = s + o * ng;
        for (int64_t g = 0; g < ng; g++) {
            float buf[32], am = 0.f;
            for (int c = 0; c < 32; c++) {
                float v = q4_bf16_f32(wr[g * 32 + c]);
                buf[c] = v;
                float a = fabsf(v);
                if (a > am) am = a;
            }
            float sc = am / 7.f;
            uint32_t su; memcpy(&su, &sc, 4);
            uint16_t sh = (uint16_t)((su + 0x7FFFu + ((su >> 16) & 1u)) >> 16);
            sr[g] = sh;
            float sc2 = q4_bf16_f32(sh);
            float inv = sc2 > 0.f ? (1.f / sc2) : 0.f;
            for (int c = 0; c < 16; c++) {
                int v0 = (int)lrintf(buf[2 * c] * inv) + 8;
                int v1 = (int)lrintf(buf[2 * c + 1] * inv) + 8;
                if (v0 < 0) v0 = 0; else if (v0 > 15) v0 = 15;
                if (v1 < 0) v1 = 0; else if (v1 > 15) v1 = 15;
                qr[g * 16 + c] = (uint8_t)(v0 | (v1 << 4));
            }
        }
    }
    *out_q = q; *out_s = s;
}

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
static void q4_quant_x_q8_g32(int8_t *xs8, float *xsc, float *xcorr, const float *x, int I) {
    const int ng = I >> 5;
    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 vmin = _mm512_set1_ps(-127.f), vmax = _mm512_set1_ps(127.f);
    for (int g = 0; g < ng; g++) {
        __m512 v0 = _mm512_loadu_ps(x + g * 32);
        __m512 v1 = _mm512_loadu_ps(x + g * 32 + 16);
        float am = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(v0, absm), _mm512_and_ps(v1, absm)));
        float sc = am / 127.f;
        float inv = sc > 1e-12f ? (1.f / sc) : 0.f;
        __m512 vinv = _mm512_set1_ps(inv);
        __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, vinv), vmin), vmax));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, vinv), vmin), vmax));
        int32_t xsum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
        _mm_storeu_si128((__m128i *)(xs8 + g * 32),      _mm512_cvtsepi32_epi8(q0));
        _mm_storeu_si128((__m128i *)(xs8 + g * 32 + 16), _mm512_cvtsepi32_epi8(q1));
        xsc[g] = sc;
        xcorr[g] = -128.f * (float)xsum * sc;
    }
}

static void q4_q8_gemv_vnni_range(float *y, const int8_t *xs8, const float *xsc, const float *xcorr,
                                  const int8_t *q, const float *s, int I, int o0, int o1) {
    const int ng = I >> 5;
    const __m512i sign = _mm512_set1_epi8((char)0x80);
    const __m512i zero = _mm512_setzero_si512();
    for (int o = o0; o < o1; o++) {
        const int8_t *q0 = q + (int64_t)o * I;
        const float *s0 = s + (int64_t)o * ng;
        __m512 a0 = _mm512_setzero_ps();
        float c0 = 0.f;
        for (int g = 0; g < ng; g += 2) {
            const int k = g * 32;
            __m512i xv = _mm512_loadu_si512((const __m512i *)(xs8 + k));
            __m512i d0 = _mm512_dpbusd_epi32(zero, _mm512_xor_si512(_mm512_loadu_si512((const __m512i *)(q0 + k)), sign), xv);
            __m512 sc0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(s0[g] * xsc[g])), _mm256_set1_ps(s0[g + 1] * xsc[g + 1]), 1);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), sc0, a0);
            c0 += s0[g] * xcorr[g] + s0[g + 1] * xcorr[g + 1];
        }
        y[o] = _mm512_reduce_add_ps(a0) + c0;
    }
}

static void q4_q4_gemv_vnni_range(float *y, const int8_t *xs8, const float *xsc, const float *xcorr,
                                  const uint8_t *q, const uint16_t *s, int I, int o0, int o1) {
    const int ng = I >> 5, rb = I >> 1;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m512i zero = _mm512_setzero_si512();
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = q + (int64_t)o * rb;
        const uint16_t *s0 = s + (int64_t)o * ng;
        __m512 a0 = _mm512_setzero_ps();
        float c0 = 0.f;
        for (int g = 0; g < ng; g += 2) {
            const int k = g * 32;
            __m256i pk = _mm256_loadu_si256((const __m256i *)(p + (k >> 1)));
            __m256i lo = _mm256_and_si256(pk, m0f);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0f);
            __m256i g0_u8 = _mm256_permute2x128_si256(_mm256_unpacklo_epi8(lo, hi), _mm256_unpackhi_epi8(lo, hi), 0x20);
            __m256i g1_u8 = _mm256_permute2x128_si256(_mm256_unpacklo_epi8(lo, hi), _mm256_unpackhi_epi8(lo, hi), 0x31);
            __m512i wu = _mm512_inserti64x4(_mm512_castsi256_si512(g0_u8), g1_u8, 1);
            __m512i xv = _mm512_loadu_si512((const __m512i *)(xs8 + k));
            __m512i d0 = _mm512_dpbusd_epi32(zero, wu, xv);
            float sc_g0 = q4_bf16_f32(s0[g]), sc_g1 = q4_bf16_f32(s0[g + 1]);
            __m512 sc = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(sc_g0 * xsc[g])),
                                           _mm256_set1_ps(sc_g1 * xsc[g + 1]), 1);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), sc, a0);
            c0 += (sc_g0 * xcorr[g] + sc_g1 * xcorr[g + 1]) * 0.0625f;
        }
        y[o] = _mm512_reduce_add_ps(a0) + c0;
    }
}
#endif

static void q4_q8_gemv_range(float *y, const float *x, const int8_t *q, const float *s, int I, int o0, int o1) {
    const int ng = I >> 5;
    for (int o = o0; o < o1; o++) {
        const int8_t *qr = q + (int64_t)o * I;
        const float *sr = s + (int64_t)o * ng;
#if defined(__AVX512F__)
        __m512 acc = _mm512_setzero_ps();
        for (int g = 0; g < ng; g++) {
            __m512 t = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qr + g * 32)))), _mm512_loadu_ps(x + g * 32));
            t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qr + g * 32 + 16)))), _mm512_loadu_ps(x + g * 32 + 16), t);
            acc = _mm512_fmadd_ps(t, _mm512_set1_ps(sr[g]), acc);
        }
        y[o] = _mm512_reduce_add_ps(acc);
#else
        float acc = 0.f;
        for (int g = 0; g < ng; g++) {
            float t = 0.f;
            for (int c = 0; c < 32; c++) t += (float)qr[g * 32 + c] * x[g * 32 + c];
            acc += t * sr[g];
        }
        y[o] = acc;
#endif
    }
}

static void q4_q4_gemv_range(float *y, const float *x, const uint8_t *q, const uint16_t *s, int I, int o0, int o1) {
    const int ng = I >> 5, rb = I >> 1;
    for (int o = o0; o < o1; o++) {
        const uint8_t *p = q + (int64_t)o * rb;
        const uint16_t *sr = s + (int64_t)o * ng;
#if defined(__AVX512F__)
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m512 v8 = _mm512_set1_ps(8.f);
        __m512 acc = _mm512_setzero_ps();
        for (int g = 0; g < ng; g++) {
            __m128i b = _mm_loadu_si128((const __m128i *)(p + g * 16));
            __m128i lo = _mm_and_si128(b, m0f), hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
            __m512 t = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi))), v8), _mm512_loadu_ps(x + g * 32));
            t = _mm512_fmadd_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi))), v8), _mm512_loadu_ps(x + g * 32 + 16), t);
            acc = _mm512_fmadd_ps(t, _mm512_set1_ps(q4_bf16_f32(sr[g])), acc);
        }
        y[o] = _mm512_reduce_add_ps(acc);
#else
        float acc = 0.f;
        for (int g = 0; g < ng; g++) {
            float t = 0.f;
            for (int c = 0; c < 16; c++) {
                uint8_t b = p[g * 16 + c];
                t += ((int)(b & 0xF) - 8) * x[g * 32 + 2 * c] + ((int)(b >> 4) - 8) * x[g * 32 + 2 * c + 1];
            }
            acc += t * q4_bf16_f32(sr[g]);
        }
        y[o] = acc;
#endif
    }
}

#if defined(MOE_HAS_BF16)
static inline void q4_deq_q8_bf16(uint16_t *dst, const int8_t *q, const float *s, int o0, int mo, int I) {
    const int ng = I >> 5;
    for (int r = 0; r < mo; r++) {
        const int8_t *qr = q + (int64_t)(o0 + r) * I;
        const float *sr = s + (int64_t)(o0 + r) * ng;
        uint16_t *dr = dst + (int64_t)r * I;
        for (int g = 0; g < ng; g++) {
            __m512 sc = _mm512_set1_ps(sr[g]);
            __m512 v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qr + g * 32)))), sc);
            __m512 v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qr + g * 32 + 16)))), sc);
            _mm512_storeu_si512(dr + g * 32, (__m512i)_mm512_cvtne2ps_pbh(v1, v0));
        }
    }
}

static inline void q4_deq_q4_bf16(uint16_t *dst, const uint8_t *q, const uint16_t *s, int o0, int mo, int I) {
    const int ng = I >> 5, rb = I >> 1;
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m512 v8 = _mm512_set1_ps(8.f);
    for (int r = 0; r < mo; r++) {
        const uint8_t *qr = q + (int64_t)(o0 + r) * rb;
        const uint16_t *sr = s + (int64_t)(o0 + r) * ng;
        uint16_t *dr = dst + (int64_t)r * I;
        for (int g = 0; g < ng; g++) {
            __m512 sc = _mm512_set1_ps(q4_bf16_f32(sr[g]));
            __m128i b = _mm_loadu_si128((const __m128i *)(qr + g * 16));
            __m128i lo = _mm_and_si128(b, m0f), hi = _mm_and_si128(_mm_srli_epi16(b, 4), m0f);
            __m512 v0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi))), v8), sc);
            __m512 v1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi))), v8), sc);
            _mm512_storeu_si512(dr + g * 32, (__m512i)_mm512_cvtne2ps_pbh(v1, v0));
        }
    }
}
#endif

static void q4_matmul_cpu_wt(float *y, const float *x, const Q4CpuWt *cw, int S, int I, int O) {
    if (S == 1) {
        const int blk = 64, nt = (O + blk - 1) / blk;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
        if ((I % 64) == 0 && I <= 8192) {
            int8_t xs8[8192];
            float xsc[256], xcorr[256];
            q4_quant_x_q8_g32(xs8, xsc, xcorr, x, I);
            #pragma omp parallel for schedule(static) if (nt >= 4)
            for (int t = 0; t < nt; t++) {
                int o0 = t * blk, o1 = o0 + blk < O ? o0 + blk : O;
                if (cw->q4) q4_q4_gemv_vnni_range(y, xs8, xsc, xcorr, cw->q4, cw->q4s, I, o0, o1);
                else        q4_q8_gemv_vnni_range(y, xs8, xsc, xcorr, cw->q8, cw->q8s, I, o0, o1);
            }
            return;
        }
#endif
        #pragma omp parallel for schedule(static) if (nt >= 4)
        for (int t = 0; t < nt; t++) {
            int o0 = t * blk, o1 = o0 + blk < O ? o0 + blk : O;
            if (cw->q4) q4_q4_gemv_range(y, x, cw->q4, cw->q4s, I, o0, o1);
            else        q4_q8_gemv_range(y, x, cw->q8, cw->q8s, I, o0, o1);
        }
        return;
    }
#if defined(MOE_HAS_BF16)
    if ((I % 32) == 0) {
        uint16_t *xh = malloc((size_t)S * I * sizeof(uint16_t));
        if (!xh) { fprintf(stderr, "OOM xh\n"); exit(1); }
        #pragma omp parallel for schedule(static) if (S >= 8)
        for (int s0 = 0; s0 < S; s0++)
            moe_f32_to_bf16_rows(xh + (int64_t)s0 * I, x + (int64_t)s0 * I, 1, I);
        const int nt = (O + MOE_TO - 1) / MOE_TO;
        const int ch = S <= 128 ? S : 128;
        #pragma omp parallel if (MOE_MM_PAR(S, O))
        {
            uint16_t wb_stk[MOE_TO * 8192];
            uint16_t *wb = I <= 8192 ? wb_stk : malloc((size_t)MOE_TO * I * sizeof(uint16_t));
            for (int s0 = 0; s0 < S; s0 += ch) {
                const int sn = S - s0 < ch ? S - s0 : ch;
                #pragma omp for schedule(static) nowait
                for (int t = 0; t < nt; t++) {
                    int o = t * MOE_TO, mo = O - o < MOE_TO ? O - o : MOE_TO;
                    if (cw->q4) q4_deq_q4_bf16(wb, cw->q4, cw->q4s, o, mo, I);
                    else        q4_deq_q8_bf16(wb, cw->q8, cw->q8s, o, mo, I);
                    moe_tile_bf16(y + (int64_t)s0 * O + o, O,
                                  xh + (int64_t)s0 * I, I, sn, I, wb, I, mo, NULL);
                }
            }
            if (I > 8192) free(wb);
        }
        free(xh);
        return;
    }
#endif
    #pragma omp parallel for schedule(static) if (S * O >= 256)
    for (int s0 = 0; s0 < S; s0++) {
        if (cw->q4) q4_q4_gemv_range(y + (int64_t)s0 * O, x + (int64_t)s0 * I, cw->q4, cw->q4s, I, 0, O);
        else        q4_q8_gemv_range(y + (int64_t)s0 * O, x + (int64_t)s0 * I, cw->q8, cw->q8s, I, 0, O);
    }
}

static void q4_cpu_quant_wt(void **wp, void **dwp, int O, int I, int use_q4, int can_free) {
    if (!*wp || (I % 32) != 0) return;
    Q4CpuWt *cw = calloc(1, sizeof(*cw));
    if (!cw) { fprintf(stderr, "OOM Q4CpuWt\n"); exit(1); }
    if (use_q4) q4_quant_bf16_q4_g32((const uint16_t *)*wp, O, I, &cw->q4, &cw->q4s);
    else        q4_quant_bf16_q8_g32((const uint16_t *)*wp, O, I, &cw->q8, &cw->q8s);
    if (can_free) { free(*wp); *wp = NULL; }
    *dwp = cw;
}

static void quantize_cpu_model(Model *m) {
    if (g_cuda || m->res_dt != 1 || g_exact || !g_q8) return;
    Cfg *c = &m->c;
    const int q4 = g_dense_q4;
    q4_cpu_quant_wt(&m->final_hc.w_down, &m->final_hc.d_w_down, c->hc_lowrank, c->hc_D, q4, 1);
    q4_cpu_quant_wt(&m->final_hc.w_up,   &m->final_hc.d_w_up,   c->hc_D, c->hc_lowrank, q4, 1);
    q4_cpu_quant_wt(&m->lm_head, &m->d_lm_head, c->V, c->D, q4, m->lm_head != m->embed);
    for (int i = 0; i < c->n_layers; i++) {
        Layer *L = &m->L[i];
        q4_cpu_quant_wt(&L->attn_hc.w_down, &L->attn_hc.d_w_down, c->hc_lowrank, c->hc_D, q4, 1);
        q4_cpu_quant_wt(&L->attn_hc.w_up,   &L->attn_hc.d_w_up,   c->hc_D, c->hc_lowrank, q4, 1);
        q4_cpu_quant_wt(&L->mlp_hc.w_down,  &L->mlp_hc.d_w_down,  c->hc_lowrank, c->hc_D, q4, 1);
        q4_cpu_quant_wt(&L->mlp_hc.w_up,    &L->mlp_hc.d_w_up,    c->hc_D, c->hc_lowrank, q4, 1);
        if (c->is_linear[i]) {
            q4_cpu_quant_wt(&L->w_qkv, &L->d_w_qkv, c->conv_dim,  c->D, q4, 1);
            q4_cpu_quant_wt(&L->w_z,   &L->d_w_z,   c->value_dim, c->D, q4, 1);
            q4_cpu_quant_wt(&L->w_out, &L->d_w_out, c->D, c->value_dim, q4, 1);
        } else {
            q4_cpu_quant_wt(&L->wq,       &L->d_wq,       c->n_heads * c->head_dim * 2, c->D, q4, 1);
            q4_cpu_quant_wt(&L->wk,       &L->d_wk,       c->n_kv * c->head_dim,        c->D, q4, 1);
            q4_cpu_quant_wt(&L->wv,       &L->d_wv,       c->n_kv * c->head_dim,        c->D, q4, 1);
            q4_cpu_quant_wt(&L->wo,       &L->d_wo,       c->D, c->n_heads * c->head_dim, q4, 1);
            q4_cpu_quant_wt(&L->w_idx_qk, &L->d_w_idx_qk, (c->idx_nh + 1) * c->idx_hd,  c->D, q4, 1);
        }
        q4_cpu_quant_wt(&L->sg, &L->d_sg, c->shared_I, c->D, q4, 1);
        q4_cpu_quant_wt(&L->su, &L->d_su, c->shared_I, c->D, q4, 1);
        q4_cpu_quant_wt(&L->sd, &L->d_sd, c->D, c->shared_I, q4, 1);
    }
}

static void resmm(Model *m, float *y, const float *x, const void *W, const void *Wdev,
                  int S, int I, int O) {
    if (!g_cuda && Wdev) { q4_matmul_cpu_wt(y, x, (const Q4CpuWt *)Wdev, S, I, O); return; }
    if (m->res_dt == 1) matmul_bf16_k(y, x, (const uint16_t *)W, S, I, O, (!g_exact && S > 1), g_exact);
    else matmul_f32(y, x, (const float *)W, S, I, O, g_exact);
}
static void *dev_up(Model *m, const char *name, const void *host) {
    (void)m; (void)name; (void)host; return NULL;
}

static const char *g_pre = "model.";
static void detect_prefix(Model *m) {
    if (st_has(&m->S, "model.language_model.embed_tokens.weight")) g_pre = "model.language_model.";
    else if (st_has(&m->S, "model.embed_tokens.weight")) g_pre = "model.";
    else { fprintf(stderr, "no embed_tokens found\n"); exit(1); }
}
#define NM(buf, fmt, ...) (snprintf(buf, sizeof(buf), "%s" fmt, g_pre, ##__VA_ARGS__), buf)

static void load_hc(Model *m, HC *h, const char *prefix, int use_combine) {
    char nm[512];
    NM(nm, "%s.hc_norm.weight", prefix);
    h->norm = load_norm(m, nm);
    NM(nm, "%s.input_mix_weight_down.weight", prefix);
    h->w_down = load_res(m, nm); h->d_w_down = dev_up(m, nm, h->w_down);
    NM(nm, "%s.input_mix_weight_up.weight", prefix);
    h->w_up = load_res(m, nm); h->d_w_up = dev_up(m, nm, h->w_up);
    if (use_combine) {
        NM(nm, "%s.block_inject_weight.weight", prefix);
        h->w_inj = load_res(m, nm); h->d_w_inj = dev_up(m, nm, h->w_inj);
    } else {
        h->w_inj = NULL; h->d_w_inj = NULL;
    }
}

static void load_ple(Model *m, PLE *p, int li) {
    Cfg *c = &m->c;
    char nm[512];
    NM(nm, "layers.%d.ple.ple_embedding.layer_multipliers", li);
    p->mult = load_i64(m, nm);
    NM(nm, "layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", li);
    p->vsizes = load_i64(m, nm);
    NM(nm, "layers.%d.ple.ple_embedding.ngram_heads_offsets", li);
    p->offsets = load_i64(m, nm);

    /* N-gram embedding table: either single merged tensor (converted container) or
     * sharded shard_0..N (raw HF / tiny oracle). Kept on disk & pread on demand. */
    p->n_shards = 0;
    p->shard_off[0] = 0;
    NM(nm, "layers.%d.ple.ple_embedding.ngram_embedding.weight", li);
    st_tensor *single = st_find(&m->S, nm);
    if (single) {
        p->shards[0] = single;
        p->shard_off[1] = single->numel / c->ple_head_dim;
        p->n_shards = 1;
    } else {
        for (int s = 0; s < MAX_PLE_SHARDS; s++) {
            NM(nm, "layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight", li, s);
            st_tensor *t = st_find(&m->S, nm);
            if (!t) break;
            p->shards[s] = t;
            p->shard_off[s + 1] = p->shard_off[s] + t->numel / c->ple_head_dim;
            p->n_shards = s + 1;
        }
    }
    if (p->n_shards == 0) {
        fprintf(stderr, "layer %d: missing PLE ngram_embedding table\n", li); exit(1);
    }

    NM(nm, "layers.%d.ple.key_proj.weight", li);
    p->wk = load_res(m, nm); p->d_wk = dev_up(m, nm, p->wk);
    NM(nm, "layers.%d.ple.value_proj.weight", li);
    p->wv = load_res(m, nm); p->d_wv = dev_up(m, nm, p->wv);
    NM(nm, "layers.%d.ple.norm_key.weight", li);
    p->nk = load_norm(m, nm);
    NM(nm, "layers.%d.ple.norm_query.weight", li);
    p->nq = load_norm(m, nm);
    NM(nm, "layers.%d.ple.norm_conv.weight", li);
    p->nc = load_norm(m, nm);
    NM(nm, "layers.%d.ple.conv1d.weight", li);
    p->conv_w = load_t(m, nm);
}

static void model_load(Model *m, const char *snap);
#ifdef COLI_CUDA
static size_t up_wt(Model *m, Q4CudaWt *dst, const void *h, int O, int I) {
    if (m->res_dt == 1) return q4_cuda_upload_wt_bf16(dst, (const uint16_t *)h, O, I, g_q8);
    return q4_cuda_upload_wt_f32(dst, (const float *)h, O, I);
}
static float *up_f32(const float *h, size_t n, size_t *bytes) {
    size_t nb = n * sizeof(float);
    float *d = (float *)q4_cuda_upload(h, nb);
    if (d) *bytes += nb;
    return d;
}
static void upload_hc_gpu(Model *m, Q4CudaHC *dst, const HC *src, int use_inj, size_t *bytes) {
    Cfg *c = &m->c;
    dst->norm = up_f32(src->norm, (size_t)c->hc_D, bytes);
    *bytes += up_wt(m, &dst->w_down, src->w_down, c->hc_lowrank, c->hc_D);
    *bytes += up_wt(m, &dst->w_up,   src->w_up,   c->hc_D, c->hc_lowrank);
    if (use_inj && src->w_inj)
        *bytes += up_wt(m, &dst->w_inj, src->w_inj, c->hc_count, c->hc_D);
}
static size_t est_wt_bytes(const Model *m, int O, int I) {
    if (m->res_dt == 1 && g_q8 && (I % 32) == 0 && O >= 64)
        return (size_t)O * I + (size_t)O * (I / 32) * sizeof(float);
    if (m->res_dt == 1) return (size_t)O * I * 2;
    return (size_t)O * I * sizeof(float);
}
static size_t est_hc_bytes(const Model *m, int use_inj) {
    const Cfg *c = &m->c;
    size_t b = (size_t)c->hc_D * sizeof(float);
    b += est_wt_bytes(m, c->hc_lowrank, c->hc_D);
    b += est_wt_bytes(m, c->hc_D, c->hc_lowrank);
    if (use_inj) b += est_wt_bytes(m, c->hc_count, c->hc_D);
    return b;
}
static size_t est_layer_bytes(const Model *m, int i) {
    const Cfg *c = &m->c;
    size_t b = 2 * est_hc_bytes(m, 1);
    if (m->L[i].has_ple) {
        b += est_wt_bytes(m, c->hc_D, c->ple_embed_dim);
        b += est_wt_bytes(m, c->D, c->ple_embed_dim);
        b += (size_t)c->hc_D * (3 + c->ple_conv_k) * sizeof(float);
    }
    if (c->is_linear[i]) {
        b += est_wt_bytes(m, c->conv_dim, c->D);
        b += est_wt_bytes(m, c->value_dim, c->D);
        b += est_wt_bytes(m, c->lin_vh, c->D) * 2;
        b += est_wt_bytes(m, c->D, c->value_dim);
        b += ((size_t)c->conv_dim * c->conv_k + 2 * (size_t)c->lin_vh + c->lin_vd) * sizeof(float);
    } else {
        b += est_wt_bytes(m, c->n_heads * c->head_dim * 2, c->D);
        b += est_wt_bytes(m, c->n_kv * c->head_dim, c->D) * 2;
        b += est_wt_bytes(m, c->D, c->n_heads * c->head_dim);
        b += est_wt_bytes(m, (c->idx_nh + 1) * c->idx_hd, c->D);
        b += (size_t)(2 * c->head_dim + 2 * c->idx_hd) * sizeof(float);
    }
    b += (size_t)c->E * c->D * (m->res_dt == 1 ? 2 : 4);
    b += (size_t)c->D * sizeof(float);
    b += est_wt_bytes(m, c->shared_I, c->D) * 2 + est_wt_bytes(m, c->D, c->shared_I);
    const Layer *L = &m->L[i];
    if (L->xq == 1 || L->xq == 2) {
        size_t gub = (size_t)c->E * 2 * c->moe_I * (L->xq == 1 ? (size_t)(c->D / 2) : (size_t)c->D);
        size_t dnb = (size_t)c->E * c->D * (L->xq == 1 ? (size_t)(c->moe_I / 2) : (size_t)c->moe_I);
        size_t gus = (L->xgs > 0)
            ? (size_t)c->E * 2 * c->moe_I * (size_t)(c->D / L->xgs) * sizeof(uint16_t)
            : (size_t)c->E * 2 * c->moe_I * sizeof(float);
        size_t dns = (L->xgs > 0)
            ? (size_t)c->E * c->D * (size_t)(c->moe_I / L->xgs) * sizeof(uint16_t)
            : (size_t)c->E * c->D * sizeof(float);
        b += gub + gus + dnb + dns;
    } else {
        b += (size_t)c->E * 3 * c->moe_I * c->D * sizeof(float);
    }
    return b;
}
static int parse_csv_ints(const char *s, int *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (!*p) break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int)v;
        p = end;
    }
    return n;
}
static int parse_csv_doubles(const char *s, double *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (!*p) break;
        char *end = NULL;
        double v = strtod(p, &end);
        if (end == p) break;
        out[n++] = v;
        p = end;
    }
    return n;
}
static void upload_cuda_model(Model *m) {
    if (getenv("NOCUDA")) return;
    Cfg *c = &m->c;
    int n_vis = q4_cuda_device_count();
    if (n_vis <= 0) {
        fprintf(stderr, "[qwen4] no CUDA devices available; CPU only\n");
        return;
    }

    size_t layer_b[MAXL];
    size_t layers_tot_b = 0;
    for (int i = 0; i < c->n_layers; i++) {
        layer_b[i] = est_layer_bytes(m, i);
        layers_tot_b += layer_b[i];
    }
    size_t head_b = est_hc_bytes(m, 0) + est_wt_bytes(m, c->V, c->D);
    size_t est_tot_b = layers_tot_b + head_b;

    const char *env_devs  = getenv("Q4_CUDA_DEVS");
    const char *env_split = getenv("Q4_CUDA_SPLIT");
    const char *env_dev   = getenv("CUDA_DEV");
    int split_is_auto = (env_split && strcmp(env_split, "auto") == 0);
    double split_vals[Q4_CUDA_MAX_DEVS] = {0};
    int n_split_vals = (env_split && !split_is_auto) ? parse_csv_doubles(env_split, split_vals, Q4_CUDA_MAX_DEVS) : 0;

    int devs[Q4_CUDA_MAX_DEVS] = {0};
    int n_stages = 0;

    if (env_devs && env_devs[0]) {
        n_stages = parse_csv_ints(env_devs, devs, Q4_CUDA_MAX_DEVS);
        if (n_stages <= 0) { fprintf(stderr, "[qwen4] invalid Q4_CUDA_DEVS=%s\n", env_devs); exit(1); }
        for (int s = 0; s < n_stages; s++) {
            if (devs[s] < 0 || devs[s] >= n_vis) {
                fprintf(stderr, "[qwen4] Q4_CUDA_DEVS device %d out of range [0..%d)\n", devs[s], n_vis);
                exit(1);
            }
        }
    } else if (env_dev && env_dev[0] && (!env_split || n_split_vals <= 1)) {
        devs[0] = atoi(env_dev);
        n_stages = 1;
    } else if (n_split_vals > 1) {
        if (n_split_vals > n_vis) {
            fprintf(stderr, "[qwen4] Q4_CUDA_SPLIT requests %d stages, only %d CUDA devices visible\n",
                    n_split_vals, n_vis);
            exit(1);
        }
        n_stages = n_split_vals;
        for (int s = 0; s < n_stages; s++) devs[s] = s;
    } else {
        /* Auto mode: single GPU if 1 device or GPU 0 comfortably fits model (+ headroom),
         * else split across all visible GPUs proportional to free VRAM. */
        size_t fr0 = 0, tot0 = 0;
        q4_cuda_device_mem(0, &fr0, &tot0);
        double reserve = est_tot_b > 2e9 ? 2.0e9 : (double)est_tot_b * 0.25;
        if (!split_is_auto && (n_vis == 1 || (double)fr0 >= (double)est_tot_b + reserve)) {
            devs[0] = 0;
            n_stages = 1;
        } else {
            n_stages = n_vis < Q4_CUDA_MAX_DEVS ? n_vis : Q4_CUDA_MAX_DEVS;
            for (int s = 0; s < n_stages; s++) devs[s] = s;
        }
    }

    if (n_split_vals > 0 && n_split_vals != n_stages) {
        fprintf(stderr, "[qwen4] Q4_CUDA_SPLIT has %d entries but %d stages selected\n",
                n_split_vals, n_stages);
        exit(1);
    }

    if (q4_cuda_init_multi(devs, n_stages) != 0) {
        fprintf(stderr, "[qwen4] CUDA init failed; CPU only\n");
        return;
    }
    g_cuda = 1;

    size_t fr_st[Q4_CUDA_MAX_DEVS] = {0}, tot_st[Q4_CUDA_MAX_DEVS] = {0};
    for (int s = 0; s < n_stages; s++)
        q4_cuda_device_mem(devs[s], &fr_st[s], &tot_st[s]);

    Q4CudaModel *gm = &m->gm;
    memset(gm, 0, sizeof(*gm));
    Q4CudaCfg *gc = &gm->c;
    gc->n_layers = c->n_layers; gc->D = c->D; gc->V = c->V;
    gc->hc_count = c->hc_count; gc->hc_lowrank = c->hc_lowrank; gc->hc_D = c->hc_D;
    gc->n_heads = c->n_heads; gc->n_kv = c->n_kv; gc->head_dim = c->head_dim; gc->rdim = c->rdim;
    gc->idx_nh = c->idx_nh; gc->idx_nkv = c->idx_nkv; gc->idx_hd = c->idx_hd;
    gc->idx_budget = c->idx_budget; gc->idx_ratio = c->idx_ratio;
    gc->E = c->E; gc->K = c->K; gc->moe_I = c->moe_I; gc->shared_I = c->shared_I;
    gc->norm_topk_prob = c->norm_topk_prob;
    gc->lin_kh = c->lin_kh; gc->lin_vh = c->lin_vh; gc->lin_kd = c->lin_kd;
    gc->lin_vd = c->lin_vd; gc->conv_k = c->conv_k;
    gc->key_dim = c->key_dim; gc->value_dim = c->value_dim; gc->conv_dim = c->conv_dim;
    gc->lin_gate_sigmoid = c->lin_gate_sigmoid;
    gc->ple_embed_dim = c->ple_embed_dim; gc->ple_conv_k = c->ple_conv_k; gc->ngram_size = c->ngram_size;
    gc->eps = c->eps;
    for (int i = 0; i < c->n_layers; i++) {
        gc->is_linear[i] = c->is_linear[i];
        gc->has_ple[i] = c->ple_layer[i];
    }

    gm->n_stages = n_stages;
    if (n_stages == 1) {
        gm->stage_beg[0] = 0;
        gm->stage_end[0] = c->n_layers;
    } else if (n_split_vals == n_stages) {
        int all_int = 1, sum_int = 0;
        double sum_w = 0.0;
        for (int s = 0; s < n_stages; s++) {
            double v = split_vals[s];
            if (v < 0.0) { fprintf(stderr, "[qwen4] negative value in Q4_CUDA_SPLIT\n"); exit(1); }
            if (fabs(v - floor(v + 0.5)) > 1e-6) all_int = 0;
            sum_int += (int)floor(v + 0.5);
            sum_w += v;
        }
        int cur = 0;
        if (all_int && sum_int == c->n_layers) {
            for (int s = 0; s < n_stages; s++) {
                int cnt = (int)floor(split_vals[s] + 0.5);
                gm->stage_beg[s] = cur;
                cur += cnt;
                gm->stage_end[s] = cur;
            }
        } else {
            if (sum_w <= 0.0) { fprintf(stderr, "[qwen4] invalid zero Q4_CUDA_SPLIT\n"); exit(1); }
            double acc = 0.0;
            for (int s = 0; s < n_stages; s++) {
                gm->stage_beg[s] = cur;
                acc += split_vals[s];
                int target = (s == n_stages - 1) ? c->n_layers : (int)floor((acc / sum_w) * c->n_layers + 0.5);
                if (target < cur) target = cur;
                if (target > c->n_layers) target = c->n_layers;
                gm->stage_end[s] = target;
                cur = target;
            }
        }
    } else {
        /* Proportional to usable free VRAM (accounting for lm_head + final_hc on last stage) */
        double avail[Q4_CUDA_MAX_DEVS];
        double sum_av = 0.0;
        for (int s = 0; s < n_stages; s++) {
            double fr = (double)fr_st[s];
            double res = fr * 0.12;
            if (res > 1.5e9) res = 1.5e9;
            double a = fr - res - (s == n_stages - 1 ? (double)head_b : 0.0);
            if (a < fr * 0.05) a = fr * 0.05;
            avail[s] = a;
            sum_av += a;
        }
        int cur = 0;
        double cum_av = 0.0, cum_b = 0.0;
        for (int s = 0; s < n_stages; s++) {
            gm->stage_beg[s] = cur;
            if (s == n_stages - 1) {
                gm->stage_end[s] = c->n_layers;
                break;
            }
            cum_av += avail[s];
            double target_b = (cum_av / sum_av) * (double)layers_tot_b;
            while (cur < c->n_layers) {
                double next_b = cum_b + (double)layer_b[cur];
                if (next_b - target_b > target_b - cum_b && cur > gm->stage_beg[s]) break;
                cum_b = next_b;
                cur++;
            }
            gm->stage_end[s] = cur;
        }
    }

    size_t total_bytes = 0;
    size_t stage_bytes[Q4_CUDA_MAX_DEVS] = {0};

    for (int s = 0; s < n_stages; s++) {
        q4_cuda_set_stage(s);
        size_t *sb = &stage_bytes[s];
        gm->d_inv[s] = up_f32(c->inv, (size_t)(c->rdim / 2), sb);
        if (!gm->d_inv[s]) { fprintf(stderr, "[qwen4] CUDA OOM uploading inv_freq on stage %d (dev %d)\n", s, devs[s]); exit(1); }

        for (int i = gm->stage_beg[s]; i < gm->stage_end[s]; i++) {
            Layer *L = &m->L[i];
            Q4CudaLayer *gL = &gm->L[i];
            gL->stage = s;
            upload_hc_gpu(m, &gL->attn_hc, &L->attn_hc, 1, sb);
            upload_hc_gpu(m, &gL->mlp_hc,  &L->mlp_hc,  1, sb);
            gL->has_ple = L->has_ple;
            if (L->has_ple) {
                *sb += up_wt(m, &gL->ple.wk, L->ple.wk, c->hc_D, c->ple_embed_dim);
                *sb += up_wt(m, &gL->ple.wv, L->ple.wv, c->D,    c->ple_embed_dim);
                gL->ple.nk = up_f32(L->ple.nk, (size_t)c->hc_D, sb);
                gL->ple.nq = up_f32(L->ple.nq, (size_t)c->hc_D, sb);
                gL->ple.nc = up_f32(L->ple.nc, (size_t)c->hc_D, sb);
                gL->ple.conv_w = up_f32(L->ple.conv_w, (size_t)c->hc_D * c->ple_conv_k, sb);
            }
            if (c->is_linear[i]) {
                *sb += up_wt(m, &gL->w_qkv, L->w_qkv, c->conv_dim, c->D);
                *sb += up_wt(m, &gL->w_z,   L->w_z,   c->value_dim, c->D);
                *sb += up_wt(m, &gL->w_b,   L->w_b,   c->lin_vh, c->D);
                *sb += up_wt(m, &gL->w_a,   L->w_a,   c->lin_vh, c->D);
                *sb += up_wt(m, &gL->w_out, L->w_out, c->D, c->value_dim);
                gL->conv_w  = up_f32(L->conv_w,  (size_t)c->conv_dim * c->conv_k, sb);
                gL->dt_bias = up_f32(L->dt_bias, (size_t)c->lin_vh, sb);
                gL->A_log   = up_f32(L->A_log,   (size_t)c->lin_vh, sb);
                gL->gnorm   = up_f32(L->gnorm,   (size_t)c->lin_vd, sb);
            } else {
                *sb += up_wt(m, &gL->wq, L->wq, c->n_heads * c->head_dim * 2, c->D);
                *sb += up_wt(m, &gL->wk, L->wk, c->n_kv * c->head_dim, c->D);
                *sb += up_wt(m, &gL->wv, L->wv, c->n_kv * c->head_dim, c->D);
                *sb += up_wt(m, &gL->wo, L->wo, c->D, c->n_heads * c->head_dim);
                *sb += up_wt(m, &gL->w_idx_qk, L->w_idx_qk, (c->idx_nh + 1) * c->idx_hd, c->D);
                gL->qn = up_f32(L->qn, (size_t)c->head_dim, sb);
                gL->kn = up_f32(L->kn, (size_t)c->head_dim, sb);
                gL->idx_qn = up_f32(L->idx_qn, (size_t)c->idx_hd, sb);
                gL->idx_kn = up_f32(L->idx_kn, (size_t)c->idx_hd, sb);
            }
            if (m->res_dt == 1)
                *sb += q4_cuda_upload_wt_f32_as_bf16(&gL->router, L->router, c->E, c->D);
            else
                *sb += q4_cuda_upload_wt_f32(&gL->router, L->router, c->E, c->D);
            gL->sgate = up_f32(L->sgate, (size_t)c->D, sb);
            *sb += up_wt(m, &gL->sg, L->sg, c->shared_I, c->D);
            *sb += up_wt(m, &gL->su, L->su, c->shared_I, c->D);
            *sb += up_wt(m, &gL->sd, L->sd, c->D, c->shared_I);
            gL->xq = L->xq;
            gL->xgs = L->xgs;
            gL->xs_bf16 = L->xs_bf16;
            if (L->xq == 1 || L->xq == 2) {
                size_t gub = (size_t)c->E * 2 * c->moe_I * (L->xq == 1 ? (size_t)(c->D / 2) : (size_t)c->D);
                size_t dnb = (size_t)c->E * c->D * (L->xq == 1 ? (size_t)(c->moe_I / 2) : (size_t)c->moe_I);
                size_t gus = (L->xgs > 0)
                    ? (size_t)c->E * 2 * c->moe_I * (size_t)(c->D / L->xgs) * sizeof(uint16_t)
                    : (size_t)c->E * 2 * c->moe_I * sizeof(float);
                size_t dns = (L->xgs > 0)
                    ? (size_t)c->E * c->D * (size_t)(c->moe_I / L->xgs) * sizeof(uint16_t)
                    : (size_t)c->E * c->D * sizeof(float);
                gL->d_gu_q = q4_cuda_upload(L->gu_q, gub);
                gL->d_gu_s = q4_cuda_upload(L->gu_s, gus);
                gL->d_dn_q = q4_cuda_upload(L->dn_q, dnb);
                gL->d_dn_s = q4_cuda_upload(L->dn_s, dns);
                if (!gL->d_gu_q || !gL->d_gu_s || !gL->d_dn_q || !gL->d_dn_s) {
                    fprintf(stderr, "[qwen4] CUDA OOM uploading layer %d experts on stage %d (dev %d)\n", i, s, devs[s]);
                    exit(1);
                }
                *sb += gub + gus + dnb + dns;
            } else {
                size_t gun = (size_t)c->E * 2 * c->moe_I * c->D;
                size_t dnn = (size_t)c->E * c->D * c->moe_I;
                float *gu = falloc(gun), *dn = falloc(dnn);
                for (int e = 0; e < c->E; e++) {
                    memcpy(gu + (size_t)e * 2 * c->moe_I * c->D, L->eg[e], (size_t)c->moe_I * c->D * 4);
                    memcpy(gu + ((size_t)e * 2 + 1) * c->moe_I * c->D, L->eu[e], (size_t)c->moe_I * c->D * 4);
                    memcpy(dn + (size_t)e * c->D * c->moe_I, L->ed[e], (size_t)c->D * c->moe_I * 4);
                }
                gL->d_gu_q = q4_cuda_upload(gu, gun * 4);
                gL->d_dn_q = q4_cuda_upload(dn, dnn * 4);
                free(gu); free(dn);
                if (!gL->d_gu_q || !gL->d_dn_q) {
                    fprintf(stderr, "[qwen4] CUDA OOM uploading layer %d experts on stage %d (dev %d)\n", i, s, devs[s]);
                    exit(1);
                }
                *sb += (gun + dnn) * 4;
            }
        }
        if (s == n_stages - 1) {
            upload_hc_gpu(m, &gm->final_hc, &m->final_hc, 0, sb);
            *sb += up_wt(m, &gm->lm_head, m->lm_head, c->V, c->D);
            if (!gm->lm_head.d) {
                fprintf(stderr, "[qwen4] CUDA OOM uploading lm_head on stage %d (dev %d)\n", s, devs[s]);
                exit(1);
            }
        }
        total_bytes += *sb;
    }
    q4_cuda_set_stage(0);
    gm->active = 1;
    g_vram_gb = (double)total_bytes / 1e9;

    if (n_stages == 1) {
        fprintf(stderr, "[qwen4] CUDA device %d: %.2f GB uploaded (%.1f GB free of %.1f GB)\n",
                devs[0], (double)stage_bytes[0] / 1e9, fr_st[0] / 1e9, tot_st[0] / 1e9);
    } else {
        fprintf(stderr, "[qwen4] CUDA pipeline split (%d stages, %.2f GB total):\n",
                n_stages, g_vram_gb);
        for (int s = 0; s < n_stages; s++) {
            const char *hop = "";
            if (s + 1 < n_stages) {
                int pm = q4_cuda_p2p_mode(s, s + 1);
                hop = (pm == 1) ? " -> P2P" : (pm == 2) ? " -> D2D(same-dev)" : " -> pinned-host";
            }
            fprintf(stderr, "[qwen4]   stage %d (dev %d): layers %d..%d%s (%.2f GB / %.1f GB free)%s\n",
                    s, devs[s], gm->stage_beg[s], gm->stage_end[s] - 1,
                    s == n_stages - 1 ? " + head" : "",
                    (double)stage_bytes[s] / 1e9, fr_st[s] / 1e9, hop);
        }
    }
}
#endif

static void model_load(Model *m, const char *snap) {
    st_init(&m->S, snap);
    cfg_load(&m->c, snap);
    Cfg *c = &m->c;
    detect_prefix(m);
    char nm[512], base[256];

    NM(nm, "embed_tokens.weight");
    m->res_dt = (st_find(&m->S, nm)->dtype == 0) ? 1 : 0;

    snprintf(base, sizeof(base), "layers.0.mlp.experts.gate_up_proj.qs");
    m->xq = st_has(&m->S, NM(nm, "%s", base));

    m->embed = load_res(m, NM(nm, "embed_tokens.weight"));
    load_hc(m, &m->final_hc, "hyper_connection_mixer", 0);
    m->lm_head = st_has(&m->S, "lm_head.weight") ? load_res(m, "lm_head.weight") : m->embed;
    m->d_lm_head = dev_up(m, st_has(&m->S, "lm_head.weight") ? "lm_head.weight"
                                                             : "embed_tokens.weight", m->lm_head);

    int n_ple = 0;
    for (int i = 0; i < c->n_layers; i++) {
        Layer *L = &m->L[i];
        snprintf(base, sizeof(base), "layers.%d.attn_hyper_connection", i);
        load_hc(m, &L->attn_hc, base, 1);
        snprintf(base, sizeof(base), "layers.%d.mlp_hyper_connection", i);
        load_hc(m, &L->mlp_hc, base, 1);

        L->has_ple = c->ple_layer[i];
        if (L->has_ple) { load_ple(m, &L->ple, i); n_ple++; }

        if (c->is_linear[i]) {
            const char *sfx[] = {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"};
            void **dst[] = {&L->w_qkv, &L->w_z, &L->w_b, &L->w_a, &L->w_out};
            void **ddst[] = {&L->d_w_qkv, &L->d_w_z, &L->d_w_b, &L->d_w_a, &L->d_w_out};
            for (int j = 0; j < 5; j++) {
                snprintf(base, sizeof(base), "layers.%d.linear_attn.%s.weight", i, sfx[j]);
                *dst[j] = load_res(m, NM(nm, "%s", base));
                *ddst[j] = dev_up(m, nm, *dst[j]);
            }
            snprintf(base, sizeof(base), "layers.%d.linear_attn.conv1d.weight", i);
            L->conv_w = load_t(m, NM(nm, "%s", base));
            snprintf(base, sizeof(base), "layers.%d.linear_attn.dt_bias", i);
            L->dt_bias = load_t(m, NM(nm, "%s", base));
            snprintf(base, sizeof(base), "layers.%d.linear_attn.A_log", i);
            L->A_log = load_t(m, NM(nm, "%s", base));
            snprintf(base, sizeof(base), "layers.%d.linear_attn.norm.weight", i);
            L->gnorm = load_t(m, NM(nm, "%s", base));
        } else {
            const char *sfx[] = {"q_proj", "k_proj", "v_proj", "o_proj"};
            void **dst[] = {&L->wq, &L->wk, &L->wv, &L->wo};
            void **ddst[] = {&L->d_wq, &L->d_wk, &L->d_wv, &L->d_wo};
            for (int j = 0; j < 4; j++) {
                snprintf(base, sizeof(base), "layers.%d.self_attn.%s.weight", i, sfx[j]);
                *dst[j] = load_res(m, NM(nm, "%s", base));
                *ddst[j] = dev_up(m, nm, *dst[j]);
            }
            snprintf(base, sizeof(base), "layers.%d.self_attn.q_norm.weight", i);
            L->qn = load_norm(m, NM(nm, "%s", base));
            snprintf(base, sizeof(base), "layers.%d.self_attn.k_norm.weight", i);
            L->kn = load_norm(m, NM(nm, "%s", base));

            snprintf(base, sizeof(base), "layers.%d.self_attn.indexer.index_qk_proj.weight", i);
            L->w_idx_qk = load_res(m, NM(nm, "%s", base));
            L->d_w_idx_qk = dev_up(m, nm, L->w_idx_qk);
            snprintf(base, sizeof(base), "layers.%d.self_attn.indexer.q_layernorm.weight", i);
            L->idx_qn = load_norm(m, NM(nm, "%s", base));
            snprintf(base, sizeof(base), "layers.%d.self_attn.indexer.k_layernorm.weight", i);
            L->idx_kn = load_norm(m, NM(nm, "%s", base));
        }

        snprintf(base, sizeof(base), "layers.%d.mlp.gate.weight", i);
        L->router = load_t(m, NM(nm, "%s", base));
        snprintf(base, sizeof(base), "layers.%d.mlp.shared_expert_gate.weight", i);
        L->sgate = load_t(m, NM(nm, "%s", base));
        const char *ssfx[] = {"gate_proj", "up_proj", "down_proj"};
        void **sdst[] = {&L->sg, &L->su, &L->sd};
        void **sddst[] = {&L->d_sg, &L->d_su, &L->d_sd};
        for (int j = 0; j < 3; j++) {
            snprintf(base, sizeof(base), "layers.%d.mlp.shared_expert.%s.weight", i, ssfx[j]);
            *sdst[j] = load_res(m, NM(nm, "%s", base));
            *sddst[j] = dev_up(m, nm, *sdst[j]);
        }

        if (m->xq) {
            char nm_gu[512], nm_gus[512], nm_dn[512], nm_dns[512];
            snprintf(base, sizeof(base), "layers.%d.mlp.experts.gate_up_proj", i);
            NM(nm_gu, "%s", base);
            snprintf(base, sizeof(base), "layers.%d.mlp.experts.gate_up_proj.qs", i);
            NM(nm_gus, "%s", base);
            snprintf(base, sizeof(base), "layers.%d.mlp.experts.down_proj", i);
            NM(nm_dn, "%s", base);
            snprintf(base, sizeof(base), "layers.%d.mlp.experts.down_proj.qs", i);
            NM(nm_dns, "%s", base);

            st_tensor *t_gu = st_find(&m->S, nm_gu);
            st_tensor *t_gus = st_find(&m->S, nm_gus);
            st_tensor *t_dn = st_find(&m->S, nm_dn);
            st_tensor *t_dns = st_find(&m->S, nm_dns);
            if (!t_gu || !t_gus || !t_dn || !t_dns) {
                fprintf(stderr, "[qwen4] missing quantized expert tensor at layer %d\n", i);
                exit(1);
            }
            int64_t gu_rows = (int64_t)c->E * 2 * c->moe_I;
            int64_t dn_rows = (int64_t)c->E * c->D;
            if (t_gu->nbytes == gu_rows * (c->D / 2) && t_dn->nbytes == dn_rows * (c->moe_I / 2)) {
                L->xq = 1;
            } else if (t_gu->nbytes == gu_rows * c->D && t_dn->nbytes == dn_rows * c->moe_I) {
                L->xq = 2;
            } else {
                fprintf(stderr, "[qwen4] unexpected expert tensor size at layer %d (gu=%lld dn=%lld)\n",
                        i, (long long)t_gu->nbytes, (long long)t_dn->nbytes);
                exit(1);
            }
            int64_t n_sc_gu = t_gus->numel / gu_rows;
            int64_t n_sc_dn = t_dns->numel / dn_rows;
            if (n_sc_gu == 1 && n_sc_dn == 1) {
                L->xgs = 0;
                L->xs_bf16 = 0;
                L->gu_s = load_t(m, nm_gus);
                L->dn_s = load_t(m, nm_dns);
            } else if (n_sc_gu > 1 && (c->D % n_sc_gu) == 0 && (c->moe_I % n_sc_dn) == 0
                       && (c->D / n_sc_gu) == (c->moe_I / n_sc_dn)
                       && ((c->D / n_sc_gu) == 32 || (c->D / n_sc_gu) == 64)) {
                L->xgs = (int)(c->D / n_sc_gu);
                L->xs_bf16 = 1;
                L->gu_s = load_bf16_scales(m, nm_gus);
                L->dn_s = load_bf16_scales(m, nm_dns);
            } else {
                fprintf(stderr, "[qwen4] unsupported expert scale layout at layer %d (gu_sc=%lld dn_sc=%lld)\n",
                        i, (long long)n_sc_gu, (long long)n_sc_dn);
                exit(1);
            }
            L->gu_q = load_u8(m, nm_gu);
            L->dn_q = load_u8(m, nm_dn);
        } else {
            L->eg = malloc(sizeof(float *) * c->E);
            L->eu = malloc(sizeof(float *) * c->E);
            L->ed = malloc(sizeof(float *) * c->E);
            snprintf(base, sizeof(base), "layers.%d.mlp.experts.gate_up_proj", i);
            if (st_has(&m->S, NM(nm, "%s", base))) {
                float *gu = load_t(m, nm);
                snprintf(base, sizeof(base), "layers.%d.mlp.experts.down_proj", i);
                float *dn = load_t(m, NM(nm, "%s", base));
                int I = c->moe_I, D = c->D;
                for (int e = 0; e < c->E; e++) {
                    L->eg[e] = gu + (int64_t)e * 2 * I * D;
                    L->eu[e] = gu + (int64_t)e * 2 * I * D + (int64_t)I * D;
                    L->ed[e] = dn + (int64_t)e * D * I;
                }
            } else {
                for (int e = 0; e < c->E; e++) {
                    snprintf(base, sizeof(base), "layers.%d.mlp.experts.%d.gate_proj.weight", i, e);
                    L->eg[e] = load_t(m, NM(nm, "%s", base));
                    snprintf(base, sizeof(base), "layers.%d.mlp.experts.%d.up_proj.weight", i, e);
                    L->eu[e] = load_t(m, NM(nm, "%s", base));
                    snprintf(base, sizeof(base), "layers.%d.mlp.experts.%d.down_proj.weight", i, e);
                    L->ed[e] = load_t(m, NM(nm, "%s", base));
                }
            }
        }
    }
#ifdef COLI_CUDA
    upload_cuda_model(m);
    if (!g_cuda) quantize_cpu_model(m);
#else
    quantize_cpu_model(m);
#endif
    int n_lin = 0;
    for (int i = 0; i < c->n_layers; i++) n_lin += c->is_linear[i];
    const char *res_tag = "";
#ifdef COLI_CUDA
    if (g_cuda) res_tag = (m->res_dt == 1 && g_q8) ? " (GPU Q8_0)" : " (GPU)";
    else
#endif
    if (m->res_dt == 1 && !g_exact && g_q8) res_tag = g_dense_q4 ? " (CPU Q4_0)" : " (CPU Q8_0)";
    char exp_tag[64];
    if (!m->xq) {
        snprintf(exp_tag, sizeof(exp_tag), "f32");
    } else {
        int n_q4 = 0, n_q8 = 0, gs0 = m->L[0].xgs, same_gs = 1;
        for (int i = 0; i < c->n_layers; i++) {
            if (m->L[i].xq == 1) n_q4++;
            else if (m->L[i].xq == 2) n_q8++;
            if (m->L[i].xgs != gs0) same_gs = 0;
        }
        if (n_q8 == 0) {
            if (same_gs && gs0 > 0) snprintf(exp_tag, sizeof(exp_tag), "int4-g%d", gs0);
            else if (same_gs)       snprintf(exp_tag, sizeof(exp_tag), "int4");
            else                    snprintf(exp_tag, sizeof(exp_tag), "int4-mixed");
        } else if (n_q4 == 0) {
            if (same_gs && gs0 > 0) snprintf(exp_tag, sizeof(exp_tag), "int8-g%d", gs0);
            else if (same_gs)       snprintf(exp_tag, sizeof(exp_tag), "int8");
            else                    snprintf(exp_tag, sizeof(exp_tag), "int8-mixed");
        } else {
            snprintf(exp_tag, sizeof(exp_tag), "mixed(int8=%d,int4=%d)", n_q8, n_q4);
        }
    }
    fprintf(stderr, "[qwen4] %d layers (%d linear, %d full, %d PLE), hc=%d D=%d V=%d E=%d top-%d, "
            "qsa_budget=%d/%d, gate=%s, experts=%s residents=%s%s\n",
            c->n_layers, n_lin, c->n_layers - n_lin, n_ple, c->hc_count, c->D, c->V,
            c->E, c->K, c->idx_budget, c->idx_ratio,
            c->lin_gate_sigmoid ? "sigmoid" : "silu",
            exp_tag, m->res_dt ? "bf16" : "f32", res_tag);
}

/* ---------- state ---------- */
static void state_init(Model *m, State *s, int ctx) {
    memset(s, 0, sizeof(*s));
    Cfg *c = &m->c;
    s->cap = ctx;
    s->ple_tok_ctx = calloc(c->n_layers, sizeof(int64_t *));
    int ple_ctx_len = c->ngram_size - 1;
    for (int i = 0; i < c->n_layers; i++) {
        if (c->ple_layer[i]) {
            s->ple_tok_ctx[i] = malloc((size_t)ple_ctx_len * sizeof(int64_t));
            for (int j = 0; j < ple_ctx_len; j++) s->ple_tok_ctx[i][j] = c->ple_eos_id;
        }
    }
#ifdef COLI_CUDA
    if (m->gm.active && !g_exact) {
        if (q4_cuda_state_init(&m->gm, &s->gs, ctx) == 0) {
            s->use_gpu = 1;
            s->len = 0;
            return;
        }
        fprintf(stderr, "[qwen4] GPU state init failed; falling back to CPU\n");
    }
#endif
    s->k = calloc(c->n_layers, sizeof(float *));
    s->v = calloc(c->n_layers, sizeof(float *));
    s->idx_k_comp = calloc(c->n_layers, sizeof(float *));
    s->idx_k_tail = calloc(c->n_layers, sizeof(float *));
    s->idx_n_comp = calloc(c->n_layers, sizeof(int));
    s->idx_tail_len = calloc(c->n_layers, sizeof(int));
    s->ls = calloc(c->n_layers, sizeof(LinAttnState));
    s->ple_conv_buf = calloc(c->n_layers, sizeof(float *));

    int max_groups = ctx / c->idx_ratio + 2;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;

    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_linear[i]) {
            s->ls[i].state = calloc((size_t)c->lin_vh * c->lin_kd * c->lin_vd, sizeof(float));
            s->ls[i].conv = calloc((size_t)c->conv_dim * c->conv_k, sizeof(float));
            if (!s->ls[i].state || !s->ls[i].conv) { fprintf(stderr, "OOM lin state\n"); exit(1); }
        } else {
            s->k[i] = falloc((int64_t)ctx * c->n_kv * c->head_dim);
            s->v[i] = falloc((int64_t)ctx * c->n_kv * c->head_dim);
            s->idx_k_comp[i] = falloc((int64_t)max_groups * c->idx_hd);
            s->idx_k_tail[i] = falloc((int64_t)c->idx_ratio * c->idx_hd);
        }
        if (c->ple_layer[i]) {
            s->ple_conv_buf[i] = calloc((size_t)ple_slen * c->hc_D, sizeof(float));
        }
    }
    s->len = 0;
}

static double state_bytes(Model *m, int ctx) {
    Cfg *c = &m->c;
    size_t kv_elem = sizeof(float);
#ifdef COLI_CUDA
    if (m->gm.active && !g_exact) kv_elem = sizeof(uint16_t);
#endif
    double bytes = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_linear[i])
            bytes += (double)linattn_state_bytes(c->lin_vh, c->lin_kd, c->lin_vd,
                                                 c->conv_dim, c->conv_k);
        else {
            bytes += 2.0 * ctx * c->n_kv * c->head_dim * kv_elem;
            bytes += (double)(ctx / c->idx_ratio + 2) * c->idx_hd * kv_elem;
        }
        if (c->ple_layer[i])
            bytes += (double)(c->ple_conv_k - 1) * c->ngram_size * c->hc_D * sizeof(float);
    }
    return bytes;
}

static void state_free(Model *m, State *s) {
#ifdef COLI_CUDA
    if (s->use_gpu) q4_cuda_state_free(&s->gs);
#endif
    for (int i = 0; i < m->c.n_layers; i++) {
        if (s->k) { free(s->k[i]); free(s->v[i]); }
        if (s->idx_k_comp) free(s->idx_k_comp[i]);
        if (s->k_bf16) { free(s->k_bf16[i]); free(s->v_bf16[i]); }
        if (s->idx_k_comp_bf16) free(s->idx_k_comp_bf16[i]);
        if (s->idx_k_tail) free(s->idx_k_tail[i]);
        if (s->ls) { free(s->ls[i].state); free(s->ls[i].conv); }
        if (s->ple_tok_ctx) free(s->ple_tok_ctx[i]);
        if (s->ple_conv_buf) free(s->ple_conv_buf[i]);
    }
    free(s->k); free(s->v);
    free(s->k_bf16); free(s->v_bf16);
    free(s->idx_k_comp); free(s->idx_k_comp_bf16); free(s->idx_k_tail);
    free(s->idx_n_comp); free(s->idx_tail_len);
    free(s->ls);
    free(s->ple_tok_ctx); free(s->ple_conv_buf);
    memset(s, 0, sizeof(*s));
}

/* Snapshot live State (GPU or CPU) into a compact host-RAM State (0 bytes VRAM). */
static void state_snapshot_to_host(Model *m, State *dst, const State *src) {
    memset(dst, 0, sizeof(*dst));
    Cfg *c = &m->c;
    int len = src->len;
    int max_groups = len / c->idx_ratio + 2;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
    int ple_ctx_len = c->ngram_size - 1;
    int use_bf16 = 0;
#ifdef COLI_CUDA
    if (src->use_gpu) use_bf16 = 1;
#endif
    dst->kv_bf16 = use_bf16;

    if (use_bf16) {
        dst->k_bf16 = calloc(c->n_layers, sizeof(uint16_t *));
        dst->v_bf16 = calloc(c->n_layers, sizeof(uint16_t *));
        dst->idx_k_comp_bf16 = calloc(c->n_layers, sizeof(uint16_t *));
    } else {
        dst->k = calloc(c->n_layers, sizeof(float *));
        dst->v = calloc(c->n_layers, sizeof(float *));
        dst->idx_k_comp = calloc(c->n_layers, sizeof(float *));
    }
    dst->idx_k_tail = calloc(c->n_layers, sizeof(float *));
    dst->idx_n_comp = calloc(c->n_layers, sizeof(int));
    dst->idx_tail_len = calloc(c->n_layers, sizeof(int));
    dst->ls = calloc(c->n_layers, sizeof(LinAttnState));
    dst->ple_tok_ctx = calloc(c->n_layers, sizeof(int64_t *));
    dst->ple_conv_buf = calloc(c->n_layers, sizeof(float *));
    dst->len = len;

    for (int i = 0; i < c->n_layers; i++) {
        if (c->ple_layer[i]) {
            dst->ple_tok_ctx[i] = malloc((size_t)ple_ctx_len * sizeof(int64_t));
            memcpy(dst->ple_tok_ctx[i], src->ple_tok_ctx[i], (size_t)ple_ctx_len * sizeof(int64_t));
            dst->ple_conv_buf[i] = falloc((int64_t)ple_slen * c->hc_D);
        }
        if (c->is_linear[i]) {
            dst->ls[i].state = falloc((int64_t)c->lin_vh * c->lin_kd * c->lin_vd);
            dst->ls[i].conv = falloc((int64_t)c->conv_dim * c->conv_k);
        } else {
            if (use_bf16) {
                if (len > 0) {
                    size_t kvn = (size_t)len * c->n_kv * c->head_dim * sizeof(uint16_t);
                    dst->k_bf16[i] = malloc(kvn);
                    dst->v_bf16[i] = malloc(kvn);
                    if (!dst->k_bf16[i] || !dst->v_bf16[i]) { fprintf(stderr, "OOM bf16 kv\n"); exit(1); }
                }
                dst->idx_k_comp_bf16[i] = calloc((size_t)max_groups * c->idx_hd, sizeof(uint16_t));
                if (!dst->idx_k_comp_bf16[i]) { fprintf(stderr, "OOM bf16 idx\n"); exit(1); }
            } else {
                if (len > 0) {
                    dst->k[i] = falloc((int64_t)len * c->n_kv * c->head_dim);
                    dst->v[i] = falloc((int64_t)len * c->n_kv * c->head_dim);
                }
                dst->idx_k_comp[i] = falloc((int64_t)max_groups * c->idx_hd);
            }
            dst->idx_k_tail[i] = falloc((int64_t)c->idx_ratio * c->idx_hd);
        }
    }

#ifdef COLI_CUDA
    if (src->use_gpu) {
        float *ls_st[MAXL] = {0}, *ls_cv[MAXL] = {0};
        for (int i = 0; i < c->n_layers; i++) {
            if (c->is_linear[i]) { ls_st[i] = dst->ls[i].state; ls_cv[i] = dst->ls[i].conv; }
        }
        if (q4_cuda_state_download(&m->gm, &src->gs,
                                   dst->k_bf16, dst->v_bf16,
                                   dst->idx_k_comp_bf16, dst->idx_k_tail,
                                   dst->idx_n_comp, dst->idx_tail_len,
                                   ls_st, ls_cv, dst->ple_conv_buf) != 0) {
            fprintf(stderr, "[qwen4] CUDA state snapshot failed\n"); exit(1);
        }
        return;
    }
#endif
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_linear[i]) {
            memcpy(dst->ls[i].state, src->ls[i].state, (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float));
            memcpy(dst->ls[i].conv,  src->ls[i].conv,  (size_t)c->conv_dim * c->conv_k * sizeof(float));
        } else {
            dst->idx_n_comp[i] = src->idx_n_comp[i];
            dst->idx_tail_len[i] = src->idx_tail_len[i];
            if (len > 0) {
                size_t kvn = (size_t)len * c->n_kv * c->head_dim * sizeof(float);
                memcpy(dst->k[i], src->k[i], kvn);
                memcpy(dst->v[i], src->v[i], kvn);
            }
            if (src->idx_n_comp[i] > 0)
                memcpy(dst->idx_k_comp[i], src->idx_k_comp[i], (size_t)src->idx_n_comp[i] * c->idx_hd * sizeof(float));
            memcpy(dst->idx_k_tail[i], src->idx_k_tail[i], (size_t)c->idx_ratio * c->idx_hd * sizeof(float));
        }
        if (c->ple_layer[i])
            memcpy(dst->ple_conv_buf[i], src->ple_conv_buf[i], (size_t)ple_slen * c->hc_D * sizeof(float));
    }
}

/* Reset an already-allocated live State (GPU or CPU) to len=0 without reallocating buffers. */
static void state_reset_in_place(Model *m, State *s) {
    Cfg *c = &m->c;
    int ple_ctx_len = c->ngram_size - 1;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
    for (int i = 0; i < c->n_layers; i++) {
        if (c->ple_layer[i]) {
            for (int j = 0; j < ple_ctx_len; j++) s->ple_tok_ctx[i][j] = c->ple_eos_id;
        }
    }
    s->len = 0;
#ifdef COLI_CUDA
    if (s->use_gpu) {
        if (q4_cuda_state_reset(&m->gm, &s->gs) != 0) {
            fprintf(stderr, "[qwen4] CUDA state reset failed\n"); exit(1);
        }
        return;
    }
#endif
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_linear[i]) {
            memset(s->ls[i].state, 0, (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float));
            memset(s->ls[i].conv,  0, (size_t)c->conv_dim * c->conv_k * sizeof(float));
        } else {
            s->idx_n_comp[i] = 0;
            s->idx_tail_len[i] = 0;
            memset(s->idx_k_tail[i], 0, (size_t)c->idx_ratio * c->idx_hd * sizeof(float));
        }
        if (c->ple_layer[i])
            memset(s->ple_conv_buf[i], 0, (size_t)ple_slen * c->hc_D * sizeof(float));
    }
}

/* Restore a host-RAM snapshot into an already-allocated live State (dst->cap >= src_host->len). */
static void state_restore_into_existing(Model *m, State *dst, const State *src_host) {
    Cfg *c = &m->c;
    int len = src_host->len;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
    int ple_ctx_len = c->ngram_size - 1;
    for (int i = 0; i < c->n_layers; i++) {
        if (c->ple_layer[i])
            memcpy(dst->ple_tok_ctx[i], src_host->ple_tok_ctx[i], (size_t)ple_ctx_len * sizeof(int64_t));
    }
    dst->len = len;
#ifdef COLI_CUDA
    if (dst->use_gpu) {
        float *ls_st[MAXL] = {0}, *ls_cv[MAXL] = {0};
        for (int i = 0; i < c->n_layers; i++) {
            if (c->is_linear[i]) { ls_st[i] = src_host->ls[i].state; ls_cv[i] = src_host->ls[i].conv; }
        }
        if (q4_cuda_state_upload(&m->gm, &dst->gs, len,
                                 src_host->k_bf16, src_host->v_bf16,
                                 src_host->idx_k_comp_bf16, src_host->idx_k_tail,
                                 src_host->idx_n_comp, src_host->idx_tail_len,
                                 ls_st, ls_cv, src_host->ple_conv_buf) != 0) {
            fprintf(stderr, "[qwen4] CUDA state restore failed\n"); exit(1);
        }
        return;
    }
#endif
    for (int i = 0; i < c->n_layers; i++) {
        if (c->is_linear[i]) {
            memcpy(dst->ls[i].state, src_host->ls[i].state, (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float));
            memcpy(dst->ls[i].conv,  src_host->ls[i].conv,  (size_t)c->conv_dim * c->conv_k * sizeof(float));
        } else {
            dst->idx_n_comp[i] = src_host->idx_n_comp[i];
            dst->idx_tail_len[i] = src_host->idx_tail_len[i];
            if (len > 0) {
                size_t kvn = (size_t)len * c->n_kv * c->head_dim * sizeof(float);
                memcpy(dst->k[i], src_host->k[i], kvn);
                memcpy(dst->v[i], src_host->v[i], kvn);
            }
            if (src_host->idx_n_comp[i] > 0)
                memcpy(dst->idx_k_comp[i], src_host->idx_k_comp[i], (size_t)src_host->idx_n_comp[i] * c->idx_hd * sizeof(float));
            memcpy(dst->idx_k_tail[i], src_host->idx_k_tail[i], (size_t)c->idx_ratio * c->idx_hd * sizeof(float));
        }
        if (c->ple_layer[i])
            memcpy(dst->ple_conv_buf[i], src_host->ple_conv_buf[i], (size_t)ple_slen * c->hc_D * sizeof(float));
    }
}

/* Initialize a live State (GPU or CPU) sized for ctx and restore from a host-RAM snapshot. */
static void state_restore_from_host(Model *m, State *dst, const State *src_host, int ctx) {
    state_init(m, dst, ctx);
    state_restore_into_existing(m, dst, src_host);
}

/* ---------- helpers ---------- */
static inline float sigmoidf_q4(float x) { return 1.f / (1.f + expf(-x)); }

/* Grouped RMSNorm: S rows, each of hc_count groups of size D. weight has length hc_count*D (+1 folded). */
static void group_rmsnorm(float *out, const float *in, const float *w, int S, int hc, int D, float eps) {
    int hcD = hc * D;
    for (int s = 0; s < S; s++)
        for (int g = 0; g < hc; g++)
            rmsnorm_row(out + (int64_t)s * hcD + (int64_t)g * D,
                        in  + (int64_t)s * hcD + (int64_t)g * D,
                        w   + (int64_t)g * D, D, eps);
}

/* Qwen4MoeTextGatedResidual:
 *   hyper_in: [S, hc_D] -> mixed: [S, D], inj: [S, hc] (if h->w_inj != NULL) */
static void hc_forward(Model *m, const HC *h, const float *hyper_in, int S,
                       float *mixed, float *inj) {
    Cfg *c = &m->c;
    int D = c->D, hc = c->hc_count, hcD = c->hc_D, lr = c->hc_lowrank;
    float inv_hc = 1.f / (float)hc;

    float *hn = falloc((int64_t)S * hcD);
    float *dn = falloc((int64_t)S * lr);
    float *up = falloc((int64_t)S * hcD);

    group_rmsnorm(hn, hyper_in, h->norm, S, hc, D, c->eps);
    resmm(m, dn, hn, h->w_down, h->d_w_down, S, hcD, lr);
    for (int64_t i = 0; i < (int64_t)S * lr; i++) dn[i] = siluf(dn[i] * inv_hc);
    resmm(m, up, dn, h->w_up, h->d_w_up, S, lr, hcD);

    for (int s = 0; s < S; s++) {
        float *mo = mixed + (int64_t)s * D;
        const float *hs = hn + (int64_t)s * hcD;
        const float *us = up + (int64_t)s * hcD;
        for (int d = 0; d < D; d++) {
            float acc = 0.f;
            for (int g = 0; g < hc; g++)
                acc += sigmoidf_q4(us[(int64_t)g * D + d]) * hs[(int64_t)g * D + d];
            mo[d] = acc * inv_hc;
        }
    }

    if (h->w_inj && inj) {
        resmm(m, inj, hn, h->w_inj, h->d_w_inj, S, hcD, hc);
        for (int64_t i = 0; i < (int64_t)S * hc; i++)
            inj[i] = 2.f * sigmoidf_q4(inj[i] * inv_hc);
    }

    free(hn); free(dn); free(up);
}

static void hc_inject(float *hyper, const float *sub_out, const float *inj, int S, int hc, int D) {
    int hcD = hc * D;
    for (int s = 0; s < S; s++) {
        const float *so = sub_out + (int64_t)s * D;
        for (int g = 0; g < hc; g++) {
            float w = inj[(int64_t)s * hc + g];
            float *dst = hyper + (int64_t)s * hcD + (int64_t)g * D;
            for (int d = 0; d < D; d++) dst[d] += w * so[d];
        }
    }
}

/* ---------- PLE (Per-Layer N-gram Embedding) ---------- */
typedef struct {
    int fd;
    int dtype;
    int64_t off;
    size_t nbytes;
    float *dst;
} PleReadReq;

static void ple_resolve_row(const PLE *p, int64_t row, int head_dim, float *dst, PleReadReq *out) {
    int lo = 0, hi = p->n_shards - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (row < p->shard_off[mid + 1]) hi = mid;
        else lo = mid + 1;
    }
    const st_tensor *t = p->shards[lo];
    int64_t local_row = row - p->shard_off[lo];
    out->fd = t->fd;
    out->dtype = t->dtype;
    out->dst = dst;
    if (t->dtype == 0) {
        out->nbytes = (size_t)head_dim * 2;
        out->off = t->off + local_row * (int64_t)out->nbytes;
    } else if (t->dtype == 2) {
        out->nbytes = (size_t)head_dim * 4;
        out->off = t->off + local_row * (int64_t)out->nbytes;
    } else {
        fprintf(stderr, "PLE unsupported dtype %d\n", t->dtype); exit(1);
    }
}

static void ple_exec_reads(const PleReadReq *reqs, int nr, int head_dim) {
#ifdef POSIX_FADV_WILLNEED
    /* Queue all random 4 KB NVMe reads asynchronously in parallel (12x faster on cold PLE pages) */
    for (int i = 0; i < nr; i++)
        (void)posix_fadvise(reqs[i].fd, (off_t)reqs[i].off, (off_t)reqs[i].nbytes, POSIX_FADV_WILLNEED);
#endif
    uint16_t raw_stk[256];
    uint16_t *buf = head_dim <= 256 ? raw_stk : malloc((size_t)head_dim * 2);
    for (int i = 0; i < nr; i++) {
        const PleReadReq *r = &reqs[i];
        if (r->dtype == 0) { /* BF16 */
            ssize_t got = pread(r->fd, buf, r->nbytes, (off_t)r->off);
            if (got != (ssize_t)r->nbytes) { fprintf(stderr, "PLE pread failed\n"); exit(1); }
            for (int d = 0; d < head_dim; d++) r->dst[d] = bf16_to_f32(buf[d]);
        } else { /* F32 */
            ssize_t got = pread(r->fd, r->dst, r->nbytes, (off_t)r->off);
            if (got != (ssize_t)r->nbytes) { fprintf(stderr, "PLE pread f32 failed\n"); exit(1); }
        }
    }
    if (head_dim > 256) free(buf);
}

static void ple_gather_emb(Model *m, Layer *L, State *s, int li, const int *ids, int n, float *emb) {
    Cfg *c = &m->c;
    const PLE *p = &L->ple;
    int ns = c->ngram_size, ctx_len = ns - 1, hd = c->ple_head_dim;
    int edim = c->ple_embed_dim;
    int64_t eos = c->ple_eos_id;

    int Lh = ctx_len + n;
    int64_t hist_stk[64];
    int seg_stk[64];
    int64_t *hist = Lh <= 64 ? hist_stk : malloc((size_t)Lh * sizeof(int64_t));
    for (int i = 0; i < ctx_len; i++) hist[i] = s->ple_tok_ctx[li][i];
    for (int i = 0; i < n; i++) hist[ctx_len + i] = (int64_t)ids[i];
    for (int i = 0; i < ctx_len; i++) s->ple_tok_ctx[li][i] = hist[Lh - ctx_len + i];

    int *seg_start = Lh <= 64 ? seg_stk : malloc((size_t)Lh * sizeof(int));
    int last_eos = -1;
    for (int t = 0; t < Lh; t++) {
        seg_start[t] = last_eos + 1;
        if (hist[t] == eos) last_eos = t;
    }

    int nh = c->ngram_heads;
    int batch_tok = (n <= 16) ? n : 16;
    int max_reqs = batch_tok * nh;
    PleReadReq reqs_stk[256];
    PleReadReq *reqs = max_reqs <= 256 ? reqs_stk : malloc((size_t)max_reqs * sizeof(PleReadReq));

    for (int t0 = 0; t0 < n; t0 += batch_tok) {
        int t1 = t0 + batch_tok;
        if (t1 > n) t1 = n;
        int nr = 0;
        for (int t = t0; t < t1; t++) {
            int pos = ctx_len + t;
            int pos_in_seg = pos - seg_start[pos];
            int64_t tok[16];
            tok[0] = hist[pos];
            for (int sh = 1; sh < ns; sh++)
                tok[sh] = (pos_in_seg >= sh && pos - sh >= 0) ? hist[pos - sh] : eos;

            float *erow = emb + (int64_t)t * edim;
            for (int ng = 2; ng <= ns; ng++) {
                uint64_t mixed = (uint64_t)tok[0] * (uint64_t)p->mult[0];
                for (int k = 1; k < ng; k++)
                    mixed ^= (uint64_t)tok[k] * (uint64_t)p->mult[k];
                int64_t smixed = (int64_t)mixed;
                int h0 = (ng - 2) * c->heads_per_ngram;
                for (int h = h0; h < h0 + c->heads_per_ngram; h++) {
                    int64_t vs = p->vsizes[h];
                    int64_t rem = smixed % vs;
                    if (rem < 0) rem += vs;
                    int64_t row_id = rem + p->offsets[h];
                    ple_resolve_row(p, row_id, hd, erow + (int64_t)h * hd, &reqs[nr++]);
                }
            }
        }
        ple_exec_reads(reqs, nr, hd);
    }

    if (max_reqs > 256) free(reqs);
    if (Lh > 64) { free(hist); free(seg_start); }
}

static void ple_forward(Model *m, Layer *L, State *s, int li, float *hyper,
                        const int *ids, int n) {
    Cfg *c = &m->c;
    const PLE *p = &L->ple;
    int D = c->D, hc = c->hc_count, hcD = c->hc_D;
    int ns = c->ngram_size, edim = c->ple_embed_dim;

    float *emb = falloc((int64_t)n * edim);
    ple_gather_emb(m, L, s, li, ids, n, emb);

    /* 3. key_proj, value_proj, grouped norms, signed-sqrt gate */
    float *kp = falloc((int64_t)n * hcD), *kn = falloc((int64_t)n * hcD);
    float *vp = falloc((int64_t)n * D);
    float *qn = falloc((int64_t)n * hcD);
    float *gv = falloc((int64_t)n * hcD), *gvn = falloc((int64_t)n * hcD);

    resmm(m, kp, emb, p->wk, p->d_wk, n, edim, hcD);
    resmm(m, vp, emb, p->wv, p->d_wv, n, edim, D);
    group_rmsnorm(kn, kp, p->nk, n, hc, D, c->eps);
    group_rmsnorm(qn, hyper, p->nq, n, hc, D, c->eps);

    float inv_sqrt_D = 1.f / sqrtf((float)D);
    for (int t = 0; t < n; t++) {
        const float *vt = vp + (int64_t)t * D;
        for (int g = 0; g < hc; g++) {
            const float *kr = kn + (int64_t)t * hcD + (int64_t)g * D;
            const float *qr = qn + (int64_t)t * hcD + (int64_t)g * D;
            double dot = 0.0;
            for (int d = 0; d < D; d++) dot += (double)kr[d] * (double)qr[d];
            float gate = (float)dot * inv_sqrt_D;
            float sgn = (gate > 0.f) ? 1.f : ((gate < 0.f) ? -1.f : 0.f);
            float ag = fabsf(gate);
            if (ag < 1e-6f) ag = 1e-6f;
            float sg = sigmoidf_q4(sqrtf(ag) * sgn);
            float *dst = gv + (int64_t)t * hcD + (int64_t)g * D;
            for (int d = 0; d < D; d++) dst[d] = sg * vt[d];
        }
    }
    group_rmsnorm(gvn, gv, p->nc, n, hc, D, c->eps);

    /* 4. Dilated causal depthwise conv1d (kernel=ple_conv_k, dilation=ngram_size) + silu */
    int K = c->ple_conv_k, dil = ns, slen = (K - 1) * dil;
    float *win = falloc((int64_t)(slen + n) * hcD);
    memcpy(win, s->ple_conv_buf[li], (size_t)slen * hcD * sizeof(float));
    memcpy(win + (int64_t)slen * hcD, gvn, (size_t)n * hcD * sizeof(float));
    memcpy(s->ple_conv_buf[li], win + (int64_t)n * hcD, (size_t)slen * hcD * sizeof(float));

    for (int t = 0; t < n; t++) {
        int idx = slen + t;
        float *dst = hyper + (int64_t)t * hcD;
        const float *gvt = gv + (int64_t)t * hcD;
        for (int ch = 0; ch < hcD; ch++) {
            const float *kw = p->conv_w + (int64_t)ch * K;
            float acc = 0.f;
            for (int k = 0; k < K; k++)
                acc += win[(int64_t)(idx - (K - 1 - k) * dil) * hcD + ch] * kw[k];
            dst[ch] += gvt[ch] + siluf(acc);
        }
    }

    free(emb); free(kp); free(kn); free(vp); free(qn); free(gv); free(gvn); free(win);
}

/* ---------- MoE ---------- */
#define MOE_ROUTE_STACK_E 1024
static void moe_route(const float *logit, int E, int K, int norm_topk, int *sel, float *w) {
    float ps[MOE_ROUTE_STACK_E];
    unsigned char us[MOE_ROUTE_STACK_E];
    float *p = ps;
    unsigned char *used = us;
    void *heap = NULL;
    if (E > MOE_ROUTE_STACK_E) {
        heap = malloc((size_t)E * (sizeof(float) + 1));
        if (!heap) { fprintf(stderr, "OOM routing E=%d\n", E); exit(1); }
        p = (float *)heap;
        used = (unsigned char *)(p + E);
    }
    float mx = -INFINITY;
    for (int e = 0; e < E; e++) if (logit[e] > mx) mx = logit[e];
    double sum = 0;
    for (int e = 0; e < E; e++) { p[e] = expf(logit[e] - mx); sum += p[e]; }
    for (int e = 0; e < E; e++) p[e] = (float)(p[e] / sum);
    memset(used, 0, (size_t)E);
    for (int a = 0; a < K; a++) {
        int best = -1;
        for (int e = 0; e < E; e++) {
            if (used[e]) continue;
            if (best < 0 || p[e] > p[best]) best = e;
        }
        used[best] = 1;
        sel[a] = best; w[a] = p[best];
    }
    if (norm_topk) {
        double tot = 0;
        for (int a = 0; a < K; a++) tot += w[a];
        for (int a = 0; a < K; a++) w[a] = (float)(w[a] / tot);
    }
    free(heap);
}

static void matmul_moe_xq_g(float *y, const float *x, const uint8_t *q, const void *s,
                            int ng, int I, int O, int xq, int xgs) {
    const int ngrp = (xgs > 0) ? (I / xgs) : 1;
    const int rb = (xq == 1) ? (I >> 1) : I;
    #pragma omp parallel for schedule(static) if ((int64_t)ng * O >= 256)
    for (int t = 0; t < ng; t++) {
        const float *xt = x + (int64_t)t * I;
        float *yt = y + (int64_t)t * O;
        for (int o = 0; o < O; o++) {
            float acc = 0.f;
            if (xq == 1) {
                const uint8_t *wr = q + (int64_t)o * rb;
                const uint16_t *sr = (const uint16_t *)s + (int64_t)o * ngrp;
                for (int g = 0; g < ngrp; g++) {
                    float sc = q4_bf16_f32(sr[g]), sub = 0.f;
                    int base = g * xgs;
                    for (int i = 0; i < xgs; i += 2) {
                        uint8_t b = wr[(base + i) >> 1];
                        sub += (float)((int)(b & 0xF) - 8) * xt[base + i];
                        sub += (float)((int)(b >> 4) - 8) * xt[base + i + 1];
                    }
                    acc += sub * sc;
                }
            } else {
                const int8_t *wr = (const int8_t *)q + (int64_t)o * I;
                if (xgs == 0) {
                    const float *sf = (const float *)s;
                    for (int i = 0; i < I; i++) acc += (float)wr[i] * xt[i];
                    acc *= sf[o];
                } else {
                    const uint16_t *sr = (const uint16_t *)s + (int64_t)o * ngrp;
                    for (int g = 0; g < ngrp; g++) {
                        float sc = q4_bf16_f32(sr[g]), sub = 0.f;
                        int base = g * xgs;
                        for (int i = 0; i < xgs; i++) sub += (float)wr[base + i] * xt[base + i];
                        acc += sub * sc;
                    }
                }
            }
            yt[o] = acc;
        }
    }
}

static void moe_forward_rows(Model *m, Layer *L, const float *x, int S, float *out) {
    Cfg *c = &m->c;
    int D = c->D, I = c->moe_I, E = c->E, K = c->K, SI = c->shared_I;
    int64_t T = (int64_t)S * K;

#if defined(MOE_USE_AVX512) || (defined(__AVX2__) && defined(__FMA__))
    /* Fast S == 1 CPU decode: single OpenMP parallel region, zero heap allocs for routed experts! */
    if (S == 1 && L->xq == 1 && L->xgs == 0 && !g_exact && E <= 512 && K <= 16 && I <= 2048 && D <= 4096) {
        float logit[512], w[16];
        int sel[16];
        float h_all[16 * 2048 * 2];
        const int blk = 32, nb_i = (I + blk - 1) / blk;
        const int64_t gu_eb = (int64_t)2 * I * (D / 2), dn_eb = (int64_t)D * (I / 2);
        #pragma omp parallel
        {
            #pragma omp for schedule(static)
            for (int e = 0; e < E; e++) {
                const float *rw = L->router + (int64_t)e * D;
                float acc = 0.f;
                for (int d = 0; d < D; d++) acc += rw[d] * x[d];
                logit[e] = acc;
            }
            #pragma omp single
            moe_route(logit, E, K, c->norm_topk_prob, sel, w);

            #pragma omp for schedule(static)
            for (int job = 0; job < K * nb_i; job++) {
                int k = job / nb_i, bi = job % nb_i, e = sel[k];
                int o0 = bi * blk, o1 = o0 + blk < I ? o0 + blk : I;
                float *hk = h_all + (int64_t)k * 2 * I;
                const uint8_t *qp = L->gu_q + (int64_t)e * gu_eb;
                const float *sp = (const float *)L->gu_s + (int64_t)e * 2 * I;
                moe_q4_gemv_range(hk, x, qp, sp, D, o0, o1);
                moe_q4_gemv_range(hk, x, qp, sp, D, I + o0, I + o1);
                for (int i = o0; i < o1; i++) hk[i] = siluf(hk[i]) * hk[I + i];
            }
            const int nth = moe_omp_nth(), tid = moe_omp_tid();
            const int o0 = (int)((int64_t)tid * D / nth);
            const int o1 = (int)((int64_t)(tid + 1) * D / nth);
            if (o0 < o1) {
                float yt[4096];
                for (int d = o0; d < o1; d++) out[d] = 0.f;
                for (int k = 0; k < K; k++) {
                    int e = sel[k];
                    const float *hk = h_all + (int64_t)k * 2 * I;
                    moe_q4_gemv_range(yt, hk, L->dn_q + (int64_t)e * dn_eb,
                                      (const float *)L->dn_s + (int64_t)e * D, I, o0, o1);
                    float wk = w[k];
                    for (int d = o0; d < o1; d++) out[d] += wk * yt[d];
                }
            }
        }
        /* Shared expert (stack-allocated for S == 1) */
        float sg[2048], su[2048], so[4096], gv = 0.f;
        for (int d = 0; d < D; d++) gv += L->sgate[d] * x[d];
        resmm(m, sg, x, L->sg, L->d_sg, 1, D, SI);
        resmm(m, su, x, L->su, L->d_su, 1, D, SI);
        for (int i = 0; i < SI; i++) sg[i] = siluf(sg[i]) * su[i];
        resmm(m, so, sg, L->sd, L->d_sd, 1, SI, D);
        float gs = sigmoidf_q4(gv);
        for (int d = 0; d < D; d++) out[d] += gs * so[d];
        return;
    }
#endif

    float *logit = falloc((int64_t)S * E);
    matmul_f32(logit, x, L->router, S, D, E, g_exact);
    int *sel = malloc(sizeof(int) * T);
    float *w = falloc(T);
    for (int s = 0; s < S; s++)
        moe_route(logit + (int64_t)s * E, E, K, c->norm_topk_prob,
                  sel + (int64_t)s * K, w + (int64_t)s * K);

    int *cnt = calloc((size_t)E, sizeof(int));
    for (int64_t i = 0; i < T; i++) cnt[sel[i]]++;
    int *gexp = malloc((size_t)E * sizeof(int)), *gbeg = malloc((size_t)E * sizeof(int));
    int *gcnt = malloc((size_t)E * sizeof(int)), *pos = malloc((size_t)E * sizeof(int));
    int G = 0, off = 0, max_ng = 0;
    for (int e = 0; e < E; e++) {
        if (!cnt[e]) continue;
        gexp[G] = e; gbeg[G] = off; gcnt[G] = cnt[e]; pos[e] = off; off += cnt[e];
        if (cnt[e] > max_ng) max_ng = cnt[e];
        G++;
    }
    int *grow = malloc((size_t)T * sizeof(int));
    int *rowof = malloc((size_t)T * sizeof(int));
    for (int s = 0; s < S; s++)
        for (int a = 0; a < K; a++) {
            int slot = pos[sel[(int64_t)s * K + a]]++;
            grow[slot] = s; rowof[(int64_t)s * K + a] = slot;
        }

    int done = 0;
#if defined(MOE_HAS_VNNI)
    /* Expert-parallel AVX-512 VNNI prefill (1 expert/thread, sorted by descending ng, zero inner barriers!) */
    if (!done && L->xq == 1 && L->xgs == 0 && !g_exact && S > 1 && G >= 8 && (D % MOE_VNNI_KALIGN) == 0 && (I % MOE_VNNI_KALIGN) == 0) {
        int *ord = malloc((size_t)G * sizeof(int));
        for (int g = 0; g < G; g++) ord[g] = g;
        for (int a = 1; a < G; a++) {
            int key = ord[a], b = a - 1;
            while (b >= 0 && gcnt[ord[b]] < gcnt[key]) { ord[b + 1] = ord[b]; b--; }
            ord[b + 1] = key;
        }
        int8_t *xi_all = malloc((size_t)S * D);
        float *xsc_all = falloc(S);
        int32_t *xsum_all = malloc((size_t)S * sizeof(int32_t));
        float *slots = falloc(T * D);
        if (!xi_all || !xsum_all || !ord) { fprintf(stderr, "OOM moe vnni\n"); exit(1); }
        #pragma omp parallel for schedule(static) if (S >= 8)
        for (int s = 0; s < S; s++)
            moe_quant_x_i8_rows(xi_all + (int64_t)s * D, xsc_all + s, xsum_all + s, x + (int64_t)s * D, 1, D);

        const int max_di = D > I ? D : I;
        #pragma omp parallel
        {
            uint8_t wu_stk[MOE_TO * 4096];
            uint8_t *wu = max_di <= 4096 ? wu_stk : malloc((size_t)MOE_TO * max_di);
            int8_t *xg_i = malloc((size_t)max_ng * D);
            int8_t *hi_i = malloc((size_t)max_ng * I);
            float *xg_sc = falloc(max_ng), *hi_sc = falloc(max_ng);
            int32_t *xg_sum = malloc((size_t)max_ng * sizeof(int32_t));
            int32_t *hi_sum = malloc((size_t)max_ng * sizeof(int32_t));
            float *gu_buf = falloc((int64_t)max_ng * 2 * I);
            #pragma omp for schedule(dynamic, 1)
            for (int oi = 0; oi < G; oi++) {
                int g = ord[oi], e = gexp[g], ng = gcnt[g], beg = gbeg[g];
                for (int j = 0; j < ng; j++) {
                    int tok = grow[beg + j];
                    memcpy(xg_i + (int64_t)j * D, xi_all + (int64_t)tok * D, (size_t)D);
                    xg_sc[j] = xsc_all[tok]; xg_sum[j] = xsum_all[tok];
                }
                moe_gemm_vnni_q4_tiled_st(gu_buf, xg_i, xg_sc, xg_sum, ng, D, 2 * I,
                                          L->gu_q + (int64_t)(e * 2 * I) * (D / 2),
                                          (const float *)L->gu_s + (int64_t)e * 2 * I, wu);
                for (int j = 0; j < ng; j++) {
                    float *gr = gu_buf + (int64_t)j * 2 * I;
                    for (int i = 0; i < I; i++) gr[i] = siluf(gr[i]) * gr[I + i];
                    moe_quant_x_i8_rows(hi_i + (int64_t)j * I, hi_sc + j, hi_sum + j, gr, 1, I);
                }
                moe_gemm_vnni_q4_tiled_st(slots + (int64_t)beg * D, hi_i, hi_sc, hi_sum, ng, I, D,
                                          L->dn_q + (int64_t)(e * D) * (I / 2),
                                          (const float *)L->dn_s + (int64_t)e * D, wu);
            }
            if (max_di > 4096) free(wu);
            free(xg_i); free(hi_i); free(xg_sc); free(hi_sc); free(xg_sum); free(hi_sum); free(gu_buf);
        }
        #pragma omp parallel for schedule(static) if (S >= 8)
        for (int s = 0; s < S; s++) {
            float *o = out + (int64_t)s * D;
            for (int i = 0; i < D; i++) o[i] = 0.f;
            for (int a = 0; a < K; a++) {
                const float *v = slots + (int64_t)rowof[(int64_t)s * K + a] * D;
                float wa = w[(int64_t)s * K + a];
                for (int i = 0; i < D; i++) o[i] += wa * v[i];
            }
        }
        free(ord); free(xi_all); free(xsc_all); free(xsum_all); free(slots);
        done = 1;
    }
#endif
    if (!done) {
        float *slots = falloc(T * D);
        float *xg = falloc((int64_t)S * D), *gu = falloc((int64_t)S * 2 * I);
        float *glu = falloc((int64_t)S * I);
        for (int g = 0; g < G; g++) {
            int e = gexp[g], ng = gcnt[g], beg = gbeg[g];
            for (int j = 0; j < ng; j++)
                memcpy(xg + (int64_t)j * D, x + (int64_t)grow[beg + j] * D,
                       (size_t)D * sizeof(float));
            if (L->xq == 1 && L->xgs == 0) {
                matmul_q4_kb(gu, xg, L->gu_q + (int64_t)(e * 2 * I) * (D / 2),
                             (const float *)L->gu_s + (int64_t)e * 2 * I, ng, D, 2 * I, MOE_Q4_F32, g_exact);
                for (int j = 0; j < ng; j++) {
                    const float *gr = gu + (int64_t)j * 2 * I;
                    float *o = glu + (int64_t)j * I;
                    for (int i = 0; i < I; i++) o[i] = siluf(gr[i]) * gr[I + i];
                }
                matmul_q4_kb(slots + (int64_t)beg * D, glu,
                             L->dn_q + (int64_t)(e * D) * (I / 2), (const float *)L->dn_s + (int64_t)e * D,
                             ng, I, D, MOE_Q4_F32, g_exact);
            } else if (L->xq > 0) {
                int64_t gu_eb = (int64_t)2 * I * (L->xq == 1 ? (D / 2) : D);
                int64_t dn_eb = (int64_t)D * (L->xq == 1 ? (I / 2) : I);
                int64_t gu_sb = (L->xgs > 0) ? ((int64_t)2 * I * (D / L->xgs) * 2) : ((int64_t)2 * I * 4);
                int64_t dn_sb = (L->xgs > 0) ? ((int64_t)D * (I / L->xgs) * 2) : ((int64_t)D * 4);
                matmul_moe_xq_g(gu, xg, L->gu_q + (int64_t)e * gu_eb,
                                (const uint8_t *)L->gu_s + (int64_t)e * gu_sb,
                                ng, D, 2 * I, L->xq, L->xgs);
                for (int j = 0; j < ng; j++) {
                    const float *gr = gu + (int64_t)j * 2 * I;
                    float *o = glu + (int64_t)j * I;
                    for (int i = 0; i < I; i++) o[i] = siluf(gr[i]) * gr[I + i];
                }
                matmul_moe_xq_g(slots + (int64_t)beg * D, glu,
                                L->dn_q + (int64_t)e * dn_eb,
                                (const uint8_t *)L->dn_s + (int64_t)e * dn_sb,
                                ng, I, D, L->xq, L->xgs);
            } else {
                float *gg = gu, *uu = gu + (int64_t)ng * I;
                matmul_f32(gg, xg, L->eg[e], ng, D, I, g_exact);
                matmul_f32(uu, xg, L->eu[e], ng, D, I, g_exact);
                for (int64_t i = 0; i < (int64_t)ng * I; i++) glu[i] = siluf(gg[i]) * uu[i];
                matmul_f32(slots + (int64_t)beg * D, glu, L->ed[e], ng, I, D, g_exact);
            }
        }
        for (int s = 0; s < S; s++) {
            float *o = out + (int64_t)s * D;
            for (int i = 0; i < D; i++) o[i] = 0.f;
            for (int a = 0; a < K; a++) {
                const float *v = slots + (int64_t)rowof[(int64_t)s * K + a] * D;
                float wa = w[(int64_t)s * K + a];
                for (int i = 0; i < D; i++) o[i] += wa * v[i];
            }
        }
        free(slots); free(xg); free(gu); free(glu);
    }

    float *sg = falloc((int64_t)S * SI), *su = falloc((int64_t)S * SI);
    float *so = falloc((int64_t)S * D), *gv = falloc((int64_t)S);
    matmul_f32(gv, x, L->sgate, S, D, 1, g_exact);
    resmm(m, sg, x, L->sg, L->d_sg, S, D, SI);
    resmm(m, su, x, L->su, L->d_su, S, D, SI);
    for (int64_t i = 0; i < (int64_t)S * SI; i++) sg[i] = siluf(sg[i]) * su[i];
    resmm(m, so, sg, L->sd, L->d_sd, S, SI, D);
    for (int s = 0; s < S; s++) {
        float gs = sigmoidf_q4(gv[s]);
        float *o = out + (int64_t)s * D;
        const float *sr = so + (int64_t)s * D;
        for (int i = 0; i < D; i++) o[i] += gs * sr[i];
    }

    free(logit); free(sel); free(w); free(cnt);
    free(gexp); free(gbeg); free(gcnt); free(pos); free(grow); free(rowof);
    free(sg); free(su); free(so); free(gv);
}

/* ---------- mixers ---------- */
static void rope_apply(float *h, int pos, const float *inv, int rdim) {
    int half = rdim / 2;
    for (int j = 0; j < half; j++) {
        float ang = pos * inv[j];
        float cs = cosf(ang), sn = sinf(ang);
        float a = h[j], b = h[j + half];
        h[j] = a * cs - b * sn;
        h[j + half] = b * cs + a * sn;
    }
}

static int cmp_int_asc(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

/* Sparse SDPA for one query head over an explicit list of `n_sel` KV positions. */
static void sdpa_sparse_head(const float *q, const float *Kb, const float *Vb, int kvw,
                             int hd, const int *sel, int n_sel, float scale, float *out) {
    float *sc = falloc(n_sel);
    float mx = -INFINITY;
    for (int i = 0; i < n_sel; i++) {
        const float *kt = Kb + (int64_t)sel[i] * kvw;
        double dot = 0.0;
        for (int d = 0; d < hd; d++) dot += (double)q[d] * (double)kt[d];
        sc[i] = (float)(dot * scale);
        if (sc[i] > mx) mx = sc[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n_sel; i++) { sc[i] = expf(sc[i] - mx); sum += sc[i]; }
    float inv = (float)(1.0 / sum);
    for (int d = 0; d < hd; d++) out[d] = 0.f;
    for (int i = 0; i < n_sel; i++) {
        float w = sc[i] * inv;
        const float *vt = Vb + (int64_t)sel[i] * kvw;
        for (int d = 0; d < hd; d++) out[d] += w * vt[d];
    }
    free(sc);
}

/* Full attention + QSA sparse indexer over `n` tokens starting at `pos0`. */
static void attn_forward(Model *m, Layer *L, State *s, int li, const float *xn, int n,
                         int pos0, float *out) {
    Cfg *c = &m->c;
    int D = c->D, H = c->n_heads, hd = c->head_dim, nkv = c->n_kv;
    int qw = H * hd * 2, kvw = nkv * hd, grp = H / nkv;
    int inh = c->idx_nh, ihd = c->idx_hd, iratio = c->idx_ratio, ibudget = c->idx_budget;
    int idx_w = (inh + 1) * ihd;
    float scale = 1.f / sqrtf((float)hd);
    float inv_sqrt_ihd = 1.f / sqrtf((float)ihd);

    float *qp = falloc((int64_t)n * qw);
    float *kp = falloc((int64_t)n * kvw), *vp = falloc((int64_t)n * kvw);
    float *iqk = falloc((int64_t)n * idx_w);
    resmm(m, qp, xn, L->wq, L->d_wq, n, D, qw);
    resmm(m, kp, xn, L->wk, L->d_wk, n, D, kvw);
    resmm(m, vp, xn, L->wv, L->d_wv, n, D, kvw);
    resmm(m, iqk, xn, L->w_idx_qk, L->d_w_idx_qk, n, D, idx_w);

    /* Pass 1: write K/V cache and update QSA compressed key groups */
    for (int t = 0; t < n; t++) {
        int pos = pos0 + t;
        float *kdst = s->k[li] + (int64_t)pos * kvw;
        float *vdst = s->v[li] + (int64_t)pos * kvw;
        for (int h = 0; h < nkv; h++) {
            rmsnorm_row(kdst + h * hd, kp + (int64_t)t * kvw + h * hd, L->kn, hd, c->eps);
            rope_apply(kdst + h * hd, pos, c->inv, c->rdim);
        }
        memcpy(vdst, vp + (int64_t)t * kvw, (size_t)kvw * sizeof(float));

        /* QSA indexer key compression: accumulate iratio raw keys, then mean -> norm -> rope */
        const float *ki = iqk + (int64_t)t * idx_w + (int64_t)inh * ihd;
        memcpy(s->idx_k_tail[li] + (int64_t)s->idx_tail_len[li] * ihd, ki, (size_t)ihd * sizeof(float));
        s->idx_tail_len[li]++;
        if (s->idx_tail_len[li] == iratio) {
            int g = s->idx_n_comp[li];
            float kmean[512];
            for (int d = 0; d < ihd; d++) {
                double acc = 0.0;
                for (int r = 0; r < iratio; r++)
                    acc += (double)s->idx_k_tail[li][(int64_t)r * ihd + d];
                kmean[d] = (float)(acc / (double)iratio);
            }
            float *kcomp = s->idx_k_comp[li] + (int64_t)g * ihd;
            rmsnorm_row(kcomp, kmean, L->idx_kn, ihd, c->eps);
            rope_apply(kcomp, g * iratio, c->inv, c->rdim);
            s->idx_n_comp[li]++;
            s->idx_tail_len[li] = 0;
        }
    }

    /* Pass 2: attention (dense when all causal groups fit in budget, sparse QSA otherwise) */
    float *ao = falloc((int64_t)n * H * hd);
    int group_budget = ibudget / iratio;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n > 1)
#endif
    for (int t = 0; t < n; t++) {
        int pos = pos0 + t;
        int complete_groups = (pos + 1) / iratio;
        int use_sparse = (complete_groups > group_budget);
        int *sel_toks = NULL;
        int n_sel = 0;

        if (use_sparse) {
            /* Score complete groups with QSA indexer */
            float iq[16 * 256];
            for (int h = 0; h < inh; h++) {
                const float *qsrc = iqk + (int64_t)t * idx_w + (int64_t)h * ihd;
                rmsnorm_row(iq + (int64_t)h * ihd, qsrc, L->idx_qn, ihd, c->eps);
                rope_apply(iq + (int64_t)h * ihd, pos, c->inv, c->rdim);
            }
            float *gsc = falloc(complete_groups);
            unsigned char *used = calloc((size_t)(complete_groups > 0 ? complete_groups : 1), 1);
            for (int g = 0; g < complete_groups; g++) {
                const float *kc = s->idx_k_comp[li] + (int64_t)g * ihd;
                float tot = 0.f;
                for (int h = 0; h < inh; h++) {
                    const float *qh = iq + (int64_t)h * ihd;
                    double dot = 0.0;
                    for (int d = 0; d < ihd; d++) dot += (double)qh[d] * (double)kc[d];
                    if (dot > 0.0) tot += (float)dot;
                }
                gsc[g] = tot * inv_sqrt_ihd;
            }
            int tail_cnt = (pos + 1) - complete_groups * iratio;
            sel_toks = malloc((size_t)(group_budget * iratio + tail_cnt) * sizeof(int));
            for (int k = 0; k < group_budget; k++) {
                int best = -1;
                for (int g = 0; g < complete_groups; g++) {
                    if (used[g]) continue;
                    if (best < 0 || gsc[g] > gsc[best]) best = g;
                }
                used[best] = 1;
                for (int r = 0; r < iratio; r++) sel_toks[n_sel++] = best * iratio + r;
            }
            for (int r = 0; r < tail_cnt; r++)
                sel_toks[n_sel++] = complete_groups * iratio + r;
            qsort(sel_toks, (size_t)n_sel, sizeof(int), cmp_int_asc);
            free(gsc); free(used);
        }

        for (int kh = 0; kh < nkv; kh++) {
            float qg[SDPA_MAX_GROUP * 512];
            for (int j = 0; j < grp; j++) {
                int h = kh * grp + j;
                const float *qsrc = qp + (int64_t)t * qw + (int64_t)h * hd * 2;
                rmsnorm_row(qg + (int64_t)j * hd, qsrc, L->qn, hd, c->eps);
                rope_apply(qg + (int64_t)j * hd, pos, c->inv, c->rdim);
            }
            float *og = ao + (int64_t)t * H * hd + (int64_t)kh * grp * hd;
            const float *Kb = s->k[li] + (int64_t)kh * hd;
            const float *Vb = s->v[li] + (int64_t)kh * hd;
            if (use_sparse) {
                for (int j = 0; j < grp; j++)
                    sdpa_sparse_head(qg + (int64_t)j * hd, Kb, Vb, kvw, hd,
                                     sel_toks, n_sel, scale, og + (int64_t)j * hd);
            } else if (g_exact) {
                float *scl = falloc(pos + 1);
                for (int j = 0; j < grp; j++)
                    sdpa_head(qg + (int64_t)j * hd, Kb, Vb, kvw, hd, 0, pos, scale, 1.f,
                              NULL, 0, MOE_QK_DBL, og + (int64_t)j * hd, scl, 0);
                free(scl);
            } else {
                sdpa_group(qg, hd, Kb, Vb, kvw, hd, 0, pos, scale, 1.f, og, hd, grp, 0);
            }
            for (int j = 0; j < grp; j++) {
                const float *gate = qp + (int64_t)t * qw + (int64_t)(kh * grp + j) * hd * 2 + hd;
                float *o = og + (int64_t)j * hd;
                for (int d = 0; d < hd; d++) o[d] *= sigmoidf_q4(gate[d]);
            }
        }
        free(sel_toks);
    }

    resmm(m, out, ao, L->wo, L->d_wo, n, H * hd, D);
    free(qp); free(kp); free(vp); free(iqk); free(ao);
}

/* Gated RMSNorm with sigmoid (Qwen4) or silu (Qwen3.5) */
static void q4_linattn_gated_norm(float *x, const float *gate, const float *weight,
                                  int v_dim, float eps, int use_sigmoid) {
    float var = 0.f;
    for (int i = 0; i < v_dim; i++) var += x[i] * x[i];
    var /= (float)v_dim;
    float inv = 1.f / sqrtf(var + eps);
    if (use_sigmoid) {
        for (int i = 0; i < v_dim; i++)
            x[i] = (x[i] * inv) * weight[i] * sigmoidf_q4(gate[i]);
    } else {
        for (int i = 0; i < v_dim; i++) {
            float g = gate[i];
            x[i] = (x[i] * inv) * weight[i] * (g / (1.f + expf(-g)));
        }
    }
}

static void linattn_forward(Model *m, Layer *L, State *s, int li, const float *xn, int n,
                            float *out) {
    Cfg *c = &m->c;
    int D = c->D, cd = c->conv_dim, vdim = c->value_dim, kdim = c->key_dim, nv = c->lin_vh;

    float *mix = falloc((int64_t)n * cd);
    float *z = falloc((int64_t)n * vdim);
    float *bb = falloc((int64_t)n * nv), *aa = falloc((int64_t)n * nv);
    resmm(m, mix, xn, L->w_qkv, L->d_w_qkv, n, D, cd);
    resmm(m, z, xn, L->w_z, L->d_w_z, n, D, vdim);
    resmm(m, bb, xn, L->w_b, L->d_w_b, n, D, nv);
    resmm(m, aa, xn, L->w_a, L->d_w_a, n, D, nv);

    linattn_conv_span(s->ls[li].conv, mix, L->conv_w, NULL, mix, n, cd, c->conv_k);

    float *g = falloc((int64_t)n * nv);
    for (int t = 0; t < n; t++)
        for (int h = 0; h < nv; h++) {
            int64_t o = (int64_t)t * nv + h;
            g[o] = -expf(L->A_log[h]) * linattn_softplus(aa[o] + L->dt_bias[h]);
            bb[o] = sigmoidf_q4(bb[o]);
        }

    float *q = falloc((int64_t)n * kdim), *k = falloc((int64_t)n * kdim);
    float *v = falloc((int64_t)n * vdim);
    for (int t = 0; t < n; t++) {
        const float *r = mix + (int64_t)t * cd;
        memcpy(q + (int64_t)t * kdim, r, (size_t)kdim * sizeof(float));
        memcpy(k + (int64_t)t * kdim, r + kdim, (size_t)kdim * sizeof(float));
        memcpy(v + (int64_t)t * vdim, r + 2 * kdim, (size_t)vdim * sizeof(float));
    }
    float *core = falloc((int64_t)n * vdim);
    linattn_scan(&s->ls[li], q, k, v, g, bb, core, n, c->lin_kh, nv, c->lin_kd, c->lin_vd);

    #pragma omp parallel for schedule(static) if (n >= 8)
    for (int t = 0; t < n; t++)
        for (int h = 0; h < nv; h++)
            q4_linattn_gated_norm(core + (int64_t)t * vdim + h * c->lin_vd,
                                  z + (int64_t)t * vdim + h * c->lin_vd,
                                  L->gnorm, c->lin_vd, c->eps, c->lin_gate_sigmoid);
    resmm(m, out, core, L->w_out, L->d_w_out, n, vdim, D);

    free(mix); free(z); free(bb); free(aa); free(g);
    free(q); free(k); free(v); free(core);
}

/* ---------- forward ---------- */
static void forward(Model *m, State *s, const int *ids, int n, int pos0, float *logits,
                    int logits_all) {
    Cfg *c = &m->c;
    int D = c->D, V = c->V, hc = c->hc_count, hcD = c->hc_D;

#ifdef COLI_CUDA
    if (s->use_gpu) {
        float *emb = falloc((int64_t)n * D);
        for (int t = 0; t < n; t++) {
            float *dst0 = emb + (int64_t)t * D;
            if (m->res_dt == 1) {
                const uint16_t *e = (const uint16_t *)m->embed + (int64_t)ids[t] * D;
                for (int i = 0; i < D; i++) dst0[i] = bf16_f32(e[i]);
            } else {
                memcpy(dst0, (const float *)m->embed + (int64_t)ids[t] * D, (size_t)D * sizeof(float));
            }
        }
        float *ple_emb = NULL;
        for (int li = 0; li < c->n_layers; li++) {
            if (m->L[li].has_ple) {
                ple_emb = falloc((int64_t)n * c->ple_embed_dim);
                ple_gather_emb(m, &m->L[li], s, li, ids, n, ple_emb);
                break;
            }
        }
        if (q4_cuda_forward(&m->gm, &s->gs, emb, ple_emb, n, pos0, logits, logits_all) != 0) {
            fprintf(stderr, "[qwen4] CUDA forward failed\n"); exit(1);
        }
        s->len = pos0 + n;
        free(emb); free(ple_emb);
        return;
    }
#endif

    /* Embed tokens and replicate across hc_count hyper-connection streams */
    float *hyper = falloc((int64_t)n * hcD);
    for (int t = 0; t < n; t++) {
        float *dst0 = hyper + (int64_t)t * hcD;
        if (m->res_dt == 1) {
            const uint16_t *e = (const uint16_t *)m->embed + (int64_t)ids[t] * D;
            for (int i = 0; i < D; i++) dst0[i] = bf16_f32(e[i]);
        } else {
            memcpy(dst0, (const float *)m->embed + (int64_t)ids[t] * D, (size_t)D * sizeof(float));
        }
        for (int g = 1; g < hc; g++)
            memcpy(dst0 + (int64_t)g * D, dst0, (size_t)D * sizeof(float));
    }

    float *xn = falloc((int64_t)n * D);
    float *mo = falloc((int64_t)n * D);
    float *inj = falloc((int64_t)n * hc);

    int dbg = getenv("Q4_DUMP") ? 1 : 0;
    for (int li = 0; li < c->n_layers; li++) {
        Layer *L = &m->L[li];
        if (L->has_ple) ple_forward(m, L, s, li, hyper, ids, n);

        hc_forward(m, &L->attn_hc, hyper, n, xn, inj);
        if (c->is_linear[li]) linattn_forward(m, L, s, li, xn, n, mo);
        else                  attn_forward(m, L, s, li, xn, n, pos0, mo);
        hc_inject(hyper, mo, inj, n, hc, D);

        hc_forward(m, &L->mlp_hc, hyper, n, xn, inj);
        moe_forward_rows(m, L, xn, n, mo);
        hc_inject(hyper, mo, inj, n, hc, D);
        if (dbg && logits_all) {
            const float *v = hyper + (int64_t)(n - 1) * hcD;
            double s2 = 0; for (int i = 0; i < hcD; i++) s2 += (double)v[i] * v[i];
            fprintf(stderr, "layer%-2d L2=%.6f first3=[%.6f, %.6f, %.6f]\n",
                    li, sqrt(s2), v[0], v[1], v[2]);
        }
    }
    s->len = pos0 + n;

    if (logits) {
        int t0 = logits_all ? 0 : n - 1;
        int nt = n - t0;
        float *hn = falloc((int64_t)nt * D);
        hc_forward(m, &m->final_hc, hyper + (int64_t)t0 * hcD, nt, hn, NULL);
        resmm(m, logits, hn, m->lm_head, m->d_lm_head, nt, D, V);
        if (dbg && logits_all) {
            const float *v = logits + (int64_t)(nt - 1) * V;
            double s2 = 0; for (int i = 0; i < V; i++) s2 += (double)v[i] * v[i];
            fprintf(stderr, "logits  L2=%.6f first3=[%.6f, %.6f, %.6f]\n",
                    sqrt(s2), v[0], v[1], v[2]);
        }
        free(hn);
    }

    free(hyper); free(xn); free(mo); free(inj);
}

/* ---------- oracle ---------- */
static void *q4_ora_new(void *ctx, int max_ctx) {
    State *s = malloc(sizeof(State));
    if (!s) { fprintf(stderr, "OOM\n"); exit(1); }
    state_init((Model *)ctx, s, max_ctx);
    return s;
}
static void q4_ora_free(void *ctx, void *st) { state_free((Model *)ctx, (State *)st); free(st); }
static void q4_ora_fwd(void *ctx, void *st, const int *ids, int S, int pos0, float *logits, int all) {
    forward((Model *)ctx, (State *)st, ids, S, pos0, logits, all);
}

static int run_oracle(Model *m, const char *ref_path) {
    const MoeOracleOps ops = { m, m->c.V, 1, "Q4_TF", q4_ora_new, q4_ora_free, q4_ora_fwd };
    return moe_oracle_run(&ops, ref_path);
}

/* ---------- serve mode + 3-slot host-RAM prefix cache ---------- */
/* Fast S=1 forward + sampling: on CUDA, keeps logits on GPU and runs exact GPU
 * argmax / threshold-filtered top-p sampling, avoiding 1 MB D2H + 248k-vocab CPU scan.
 * Sets *out_tok to the sampled next token and *gpu_logits_dirty = 1 if host `lg` was
 * not updated (caller must call q4_cuda_fetch_logits before saving `lg` to prefix cache). */
static void forward_s1_sample(Model *m, State *s, int tok_id, int pos0,
                              float temp, float top_p, float *lg,
                              int *out_tok, int *gpu_logits_dirty) {
#ifdef COLI_CUDA
    static int gpu_smp_mode = -1;
    if (gpu_smp_mode < 0) {
        const char *e = getenv("Q4_NO_GPU_SAMPLE");
        gpu_smp_mode = (e && e[0] && e[0] != '0') ? 0 : 1;
    }
    if (s->use_gpu && gpu_smp_mode) {
        Cfg *c = &m->c;
        int D = c->D;
        float emb_stk[4096];
        float *emb = (D <= 4096) ? emb_stk : falloc((int64_t)D);
        if (m->res_dt == 1) {
            const uint16_t *e = (const uint16_t *)m->embed + (int64_t)tok_id * D;
            for (int i = 0; i < D; i++) emb[i] = bf16_f32(e[i]);
        } else {
            memcpy(emb, (const float *)m->embed + (int64_t)tok_id * D, (size_t)D * sizeof(float));
        }
        float ple_stk[1024];
        float *ple_emb = NULL;
        int ple_heap = 0;
        for (int li = 0; li < c->n_layers; li++) {
            if (m->L[li].has_ple) {
                if (c->ple_embed_dim <= 1024) {
                    ple_emb = ple_stk;
                } else {
                    ple_emb = falloc((int64_t)c->ple_embed_dim);
                    ple_heap = 1;
                }
                ple_gather_emb(m, &m->L[li], s, li, &tok_id, 1, ple_emb);
                break;
            }
        }
        double r_draw = (temp > 0.f) ? rng_next() : 0.0;
        int rc = q4_cuda_forward_sample(&m->gm, &s->gs, emb, ple_emb, pos0,
                                        temp, top_p, r_draw, out_tok, lg);
        if (D > 4096) free(emb);
        if (ple_heap) free(ple_emb);
        if (rc < 0) { fprintf(stderr, "[qwen4] CUDA forward_sample failed\n"); exit(1); }
        s->len = pos0 + 1;
        if (rc == 0) {
            *gpu_logits_dirty = 1;
            return;
        }
        /* Rare fallback: lg was populated on host; sample on CPU. */
        *out_tok = sample_logits(lg, c->V, temp, top_p);
        *gpu_logits_dirty = 0;
        return;
    }
#endif
    forward(m, s, &tok_id, 1, pos0, lg, 0);
    *out_tok = sample_logits(lg, m->c.V, temp, top_p);
    *gpu_logits_dirty = 0;
}

/* Chunked prefill keeps scratch bounded, skips intermediate lm_head work, and
 * polls CANCEL between chunks. Returns 0 on completion, 1 if cancelled, -1 on EOF. */
static int forward_chunked(Model *m, State *s, const int *ids, int S, int pos0,
                           float *logits, const char *cancel_id) {
    int pf_chunk = 512;
    const char *env_ch = getenv("Q4_PREFILL_CHUNK");
    if (env_ch && env_ch[0]) {
        pf_chunk = atoi(env_ch);
    } else {
#ifdef COLI_CUDA
        if (s->use_gpu) {
            static int auto_ch = 0;
            if (auto_ch == 0) {
                size_t fb = q4_cuda_free_bytes();
                auto_ch = (fb >= (size_t)6ULL << 30) ? 2048
                        : (fb >= (size_t)3ULL << 30) ? 1024 : 512;
            }
            pf_chunk = auto_ch;
        }
#endif
    }
    if (pf_chunk < 32) pf_chunk = 32;
    for (int off = 0; off < S; ) {
        int rem = S - off;
        int ch = rem <= pf_chunk + pf_chunk / 2 ? rem : pf_chunk;
        int last = (off + ch == S);
        forward(m, s, ids + off, ch, pos0 + off, last ? logits : NULL, 0);
        off += ch;
        if (!last && cancel_id) {
            while (stdin_readable()) {
                int r = serve_read_cmd(cancel_id);
                if (r < 0) return -1;
                if (r > 0) return 1;
            }
        }
    }
    return 0;
}

enum { Q4_PC_SYS = 0, Q4_PC_PROMPT = 1, Q4_PC_TURN = 2, Q4_PC_SLOTS = 3 };
typedef struct { State st; int *ids; float *lg; int len; } Q4PCSlot;
typedef struct {
    Q4PCSlot s[Q4_PC_SLOTS];
    int enabled;
    int user_pat[8];
    int user_pat_len;
    int asst_pat[8];
    int asst_pat_len;
    /* Persistent live State kept resident between requests so continuation turns do
     * zero cudaMalloc/cudaFree, zero H2D/D2H, and preserve captured CUDA Graphs. */
    State live_st;
    int live_inited;
    int live_cap;
    int *live_ids;
    int live_ids_cap;
    float *live_lg;
    int live_len;
#ifdef COLI_CUDA
    /* Fixed ~65 MB GPU rewind checkpoint captured at the last assistant header
     * (before <think>). Lets multi-turn chat rewind past stripped <think> tokens
     * in ~0.1 ms D2D without touching KV/PCIe or breaking CUDA Graphs. */
    Q4CudaRewind rw;
    int rw_inited;
    int64_t **rw_ple_tok_ctx;
#endif
    int rw_len;
    float *rw_lg;
} Q4PrefixCache;

#ifdef COLI_CUDA
static int q4_pc_rw_save(const Model *m, Q4PrefixCache *pc, int len, const float *lg) {
    if (!pc->rw_inited || !pc->live_st.use_gpu) return -1;
    if (q4_cuda_rewind_save(&m->gm, &pc->live_st.gs, &pc->rw) != 0) return -1;
    const Cfg *c = &m->c;
    int ple_ctx_len = c->ngram_size - 1;
    if (!pc->rw_ple_tok_ctx) {
        pc->rw_ple_tok_ctx = calloc(c->n_layers, sizeof(int64_t *));
        for (int i = 0; i < c->n_layers; i++)
            if (c->ple_layer[i])
                pc->rw_ple_tok_ctx[i] = malloc((size_t)ple_ctx_len * sizeof(int64_t));
    }
    for (int i = 0; i < c->n_layers; i++)
        if (c->ple_layer[i])
            memcpy(pc->rw_ple_tok_ctx[i], pc->live_st.ple_tok_ctx[i],
                   (size_t)ple_ctx_len * sizeof(int64_t));
    if (!pc->rw_lg) pc->rw_lg = falloc(c->V);
    memcpy(pc->rw_lg, lg, (size_t)c->V * sizeof(float));
    pc->rw_len = len;
    return 0;
}

static int q4_pc_rw_restore(const Model *m, Q4PrefixCache *pc) {
    if (!pc->rw_inited || !pc->live_st.use_gpu || pc->rw_len <= 0) return -1;
    if (q4_cuda_rewind_restore(&m->gm, &pc->live_st.gs, &pc->rw) != 0) return -1;
    const Cfg *c = &m->c;
    int ple_ctx_len = c->ngram_size - 1;
    for (int i = 0; i < c->n_layers; i++)
        if (c->ple_layer[i] && pc->rw_ple_tok_ctx && pc->rw_ple_tok_ctx[i])
            memcpy(pc->live_st.ple_tok_ctx[i], pc->rw_ple_tok_ctx[i],
                   (size_t)ple_ctx_len * sizeof(int64_t));
    pc->live_st.len = pc->rw_len;
    return 0;
}
#endif

static void q4_pc_slot_free(Model *m, Q4PCSlot *p) {
    state_free(m, &p->st);
    free(p->ids); p->ids = NULL;
    free(p->lg);  p->lg = NULL;
    p->len = 0;
}

static void q4_pc_slot_save(Model *m, Q4PCSlot *p, const State *st, const int *ids, int len, const float *lg) {
    q4_pc_slot_free(m, p);
    if (len <= 0) return;
    state_snapshot_to_host(m, &p->st, st);
    p->ids = malloc((size_t)len * sizeof(int));
    if (!p->ids) { fprintf(stderr, "OOM cache ids\n"); exit(1); }
    memcpy(p->ids, ids, (size_t)len * sizeof(int));
    p->lg = falloc(m->c.V);
    memcpy(p->lg, lg, (size_t)m->c.V * sizeof(float));
    p->len = len;
}

static int q4_pc_match(const Q4PrefixCache *pc, const int *ids, int np) {
    if (!pc->enabled) return -1;
    int best = -1, best_len = 0;
    for (int k = 0; k < Q4_PC_SLOTS; k++) {
        int l = pc->s[k].len;
        if (l > best_len && l <= np && memcmp(pc->s[k].ids, ids, (size_t)l * sizeof(int)) == 0) {
            best = k;
            best_len = l;
        }
    }
    return best;
}

static int q4_pc_has_exact(const Q4PrefixCache *pc, const int *ids, int len) {
    for (int k = 0; k < Q4_PC_SLOTS; k++) {
        if (pc->s[k].len == len && memcmp(pc->s[k].ids, ids, (size_t)len * sizeof(int)) == 0)
            return 1;
    }
    return 0;
}

static int q4_pc_alloc_cap(int ctx_need, int ctx_max) {
    int limit = ctx_max + 8;
    int cap = ((ctx_need + 16383) / 16384) * 16384;
    if (cap > limit) cap = limit;
    if (cap < ctx_need) cap = ctx_need;
    return cap;
}

static void q4_pc_set_live_meta(Q4PrefixCache *pc, const Model *m, const int *ids, int len, const float *lg) {
    if (len > pc->live_ids_cap) {
        int ncap = len + 4096;
        int *ni = realloc(pc->live_ids, (size_t)ncap * sizeof(int));
        if (!ni) { fprintf(stderr, "OOM live_ids\n"); exit(1); }
        pc->live_ids = ni;
        pc->live_ids_cap = ncap;
    }
    if (!pc->live_lg) pc->live_lg = falloc(m->c.V);
    memcpy(pc->live_ids, ids, (size_t)len * sizeof(int));
    memcpy(pc->live_lg, lg, (size_t)m->c.V * sizeof(float));
    pc->live_len = len;
}

static void serve_one(Model *m, Tok *T, Q4PrefixCache *pc, SReq *q) {
    Cfg *c = &m->c;
    int cap = q->plen + 16;
    int *ids = malloc((size_t)cap * sizeof(int));
    int np = tok_encode(T, q->payload, q->plen, ids, cap);
    if (np <= 0) { printf("ERROR %s empty prompt\n", q->id); fflush(stdout); free(ids); return; }
    int ctx_max = getenv("CTX_MAX") ? atoi(getenv("CTX_MAX")) : 8192;
    const char *bad = serve_fit(np, &q->max_tok, ctx_max);
    if (bad) { printf("ERROR %s %s\n", q->id, bad); fflush(stdout); free(ids); return; }

    int *hist = malloc((size_t)(np + q->max_tok + 1) * sizeof(int));
    if (!hist) { fprintf(stderr, "OOM hist\n"); exit(1); }
    memcpy(hist, ids, (size_t)np * sizeof(int));
    free(ids);

    double t0 = now_s();
    int ctx_need = np + q->max_tok + 8;
    float *lg = falloc(c->V);

    int live_match = (pc->enabled && pc->live_inited && pc->live_len > 0 && pc->live_len <= np &&
                      memcmp(pc->live_ids, hist, (size_t)pc->live_len * sizeof(int)) == 0)
                     ? pc->live_len : 0;
    int rw_match = 0;
#ifdef COLI_CUDA
    if (pc->enabled && pc->live_inited && pc->rw_inited && pc->rw_len > 0 &&
        pc->rw_len <= np && pc->rw_len <= pc->live_len &&
        memcmp(pc->live_ids, hist, (size_t)pc->rw_len * sizeof(int)) == 0) {
        rw_match = pc->rw_len;
    }
#endif
    int best_host = q4_pc_match(pc, hist, np);
    int host_match = best_host >= 0 ? pc->s[best_host].len : 0;
    int reuse = 0;

    if (live_match > 0 && live_match >= host_match && live_match >= rw_match) {
        /* Hot path: continue directly on the already-resident live GPU State. */
        reuse = live_match;
        if (ctx_need > pc->live_cap) {
            q4_pc_slot_save(m, &pc->s[Q4_PC_TURN], &pc->live_st, pc->live_ids, pc->live_len, pc->live_lg);
            state_free(m, &pc->live_st);
            int alloc_cap = q4_pc_alloc_cap(ctx_need, ctx_max);
            state_init(m, &pc->live_st, alloc_cap);
            pc->live_cap = alloc_cap;
            state_restore_into_existing(m, &pc->live_st, &pc->s[Q4_PC_TURN].st);
            pc->rw_len = 0;
        }
        if (reuse == np) memcpy(lg, pc->live_lg, (size_t)c->V * sizeof(float));
#ifdef COLI_CUDA
    } else if (rw_match > 0 && rw_match >= host_match) {
        /* Hot multi-turn rewind: restore ~65 MB mutable recurrent state in ~0.1 ms D2D,
         * keeping append-only KV & compressed indexer blocks [0..rw_len) intact in VRAM. */
        if (q4_pc_rw_restore(m, pc) != 0) {
            fprintf(stderr, "q4_pc_rw_restore failed\n");
            exit(1);
        }
        reuse = rw_match;
        if (ctx_need > pc->live_cap) {
            q4_pc_slot_save(m, &pc->s[Q4_PC_TURN], &pc->live_st, pc->live_ids, pc->rw_len, pc->rw_lg);
            state_free(m, &pc->live_st);
            int alloc_cap = q4_pc_alloc_cap(ctx_need, ctx_max);
            state_init(m, &pc->live_st, alloc_cap);
            pc->live_cap = alloc_cap;
            state_restore_into_existing(m, &pc->live_st, &pc->s[Q4_PC_TURN].st);
            if (q4_pc_rw_save(m, pc, pc->rw_len, pc->rw_lg) != 0) pc->rw_len = 0;
        }
        if (reuse == np) memcpy(lg, pc->rw_lg, (size_t)c->V * sizeof(float));
#endif
    } else {
        /* Prefix switch or cold start: lazily snapshot live_st to host RAM before overwriting it.
         * If a clean pre-<think> rewind checkpoint exists inside live_st, rewind to it first so
         * the host snapshot matches future turns of this conversation instead of <think> tokens. */
        if (pc->enabled && pc->live_inited && pc->live_len > 0) {
            int save_len = pc->live_len;
            const float *save_lg = pc->live_lg;
#ifdef COLI_CUDA
            if (pc->rw_inited && pc->rw_len > 0 && pc->rw_len <= pc->live_len &&
                q4_pc_rw_restore(m, pc) == 0) {
                save_len = pc->rw_len;
                save_lg = pc->rw_lg;
            }
#endif
            if (!q4_pc_has_exact(pc, pc->live_ids, save_len)) {
                int save_slot;
                if (best_host == Q4_PC_TURN) save_slot = Q4_PC_PROMPT;
                else if (best_host == Q4_PC_PROMPT) save_slot = Q4_PC_TURN;
                else save_slot = (pc->s[Q4_PC_PROMPT].len <= pc->s[Q4_PC_TURN].len) ? Q4_PC_PROMPT : Q4_PC_TURN;
                q4_pc_slot_save(m, &pc->s[save_slot], &pc->live_st, pc->live_ids, save_len, save_lg);
            }
        }
        pc->rw_len = 0;
        if (!pc->live_inited || ctx_need > pc->live_cap) {
            if (pc->live_inited) state_free(m, &pc->live_st);
            int alloc_cap = q4_pc_alloc_cap(ctx_need, ctx_max);
            state_init(m, &pc->live_st, alloc_cap);
            pc->live_inited = 1;
            pc->live_cap = alloc_cap;
            if (best_host >= 0) state_restore_into_existing(m, &pc->live_st, &pc->s[best_host].st);
        } else if (best_host >= 0) {
            state_restore_into_existing(m, &pc->live_st, &pc->s[best_host].st);
        } else {
            state_reset_in_place(m, &pc->live_st);
        }
        reuse = host_match;
        if (best_host >= 0 && reuse == np)
            memcpy(lg, pc->s[best_host].lg, (size_t)c->V * sizeof(float));
    }
    pc->live_len = 0;

    int sys_end = 0;
    if (pc->enabled && pc->user_pat_len > 0 && np > pc->user_pat_len) {
        int pl = pc->user_pat_len;
        for (int k = 0; k + pl <= np; k++) {
            if (memcmp(hist + k, pc->user_pat, (size_t)pl * sizeof(int)) == 0) {
                sys_end = k;
                break;
            }
        }
    }
#ifdef COLI_CUDA
    int asst_end = 0;
    if (pc->enabled && pc->rw_inited && pc->asst_pat_len > 0 && np >= pc->asst_pat_len) {
        int pl = pc->asst_pat_len;
        for (int k = np - pl; k >= 0; k--) {
            if (memcmp(hist + k, pc->asst_pat, (size_t)pl * sizeof(int)) == 0) {
                asst_end = k + pl;
                break;
            }
        }
    }
#endif

    int cancelled = 0, eof = 0;
    if (reuse < np) {
        int cur = reuse, rc = 0;
        if (pc->enabled && sys_end >= 32 && sys_end < np && cur < sys_end) {
            rc = forward_chunked(m, &pc->live_st, hist + cur, sys_end - cur, cur, lg, q->id);
            if (rc == 0) {
                q4_pc_slot_save(m, &pc->s[Q4_PC_SYS], &pc->live_st, hist, sys_end, lg);
                cur = sys_end;
            }
        }
#ifdef COLI_CUDA
        if (rc == 0 && pc->enabled && pc->rw_inited && asst_end >= 32 && asst_end <= np && cur < asst_end) {
            rc = forward_chunked(m, &pc->live_st, hist + cur, asst_end - cur, cur, lg, q->id);
            if (rc == 0) {
                q4_pc_rw_save(m, pc, asst_end, lg);
                cur = asst_end;
            }
        }
#endif
        if (rc == 0 && cur < np) {
            rc = forward_chunked(m, &pc->live_st, hist + cur, np - cur, cur, lg, q->id);
        }
        if (rc < 0) eof = 1;
        else if (rc > 0) cancelled = 1;
    }
    if (eof) { pc->live_len = 0; pc->rw_len = 0; free(hist); free(lg); return; }
    int pf_cancelled = cancelled;

    double t1 = now_s(), t_pf = t1 - t0;
    char buf[512];
    int gen = 0, limited = cancelled ? 0 : 1, pos = np, hist_len = np;
    int have_next = 0, next_tk = 0, gpu_lg_dirty = 0;
    for (int i = 0; i < q->max_tok && !cancelled; i++) {
        int tk = have_next ? next_tk : sample_logits(lg, c->V, q->temp, q->top_p);
        have_next = 0;
        if (moe_is_eos(c->eos, c->n_eos, tk)) { limited = 0; break; }
        int nb = tok_decode(T, &tk, 1, buf, sizeof(buf) - 1);
        moe_serve_emit_data(q->id, buf, nb);
        gen++;
        while (stdin_readable()) {
            int r = serve_read_cmd(q->id);
            if (r < 0) { pc->live_len = 0; pc->rw_len = 0; free(hist); free(lg); return; }
            if (r > 0) { cancelled = 1; limited = 0; }
        }
        if (i + 1 < q->max_tok && !cancelled) {
            forward_s1_sample(m, &pc->live_st, tk, pos, q->temp, q->top_p, lg, &next_tk, &gpu_lg_dirty);
            have_next = 1;
            pos++;
            hist[hist_len++] = tk;
        }
    }
    double t_end = now_s(), t_dec = t_end - t1, dt = t_end - t0;
    moe_serve_emit_done(q->id, gen, dt, 100.0, rss_gb(), np, limited);
    printf("PROF %.3f %d %d 0.000 0.000 %.3f 0.000 0.000 %d\n", dt, np, gen, dt, gen + 1);
    fflush(stdout);
    fprintf(stderr, "[qwen4] %s: reuse %d/%d tok, prefill %d in %.2fs, gen %d in %.2fs (%.2f tok/s), rss %.1f GB\n",
            q->id, reuse, np, np - reuse, t_pf, gen, t_dec,
            gen > 0 && t_dec > 0 ? gen / t_dec : 0.0, rss_gb());

    if (pc->enabled && !pf_cancelled && hist_len > 0) {
#ifdef COLI_CUDA
        if (gpu_lg_dirty && pc->live_st.use_gpu)
            q4_cuda_fetch_logits(&m->gm, lg);
#else
        (void)gpu_lg_dirty;
#endif
        q4_pc_set_live_meta(pc, m, hist, hist_len, lg);
        if (pc->rw_len > hist_len) pc->rw_len = 0;
    } else {
        pc->live_len = 0;
        pc->rw_len = 0;
    }

    free(hist); free(lg);
}

typedef struct { Model *m; Tok *T; Q4PrefixCache *pc; } Q4ServeCtx;
static void q4_serve_req(void *ctx, SReq *q) {
    Q4ServeCtx *sc = (Q4ServeCtx *)ctx;
    serve_one(sc->m, sc->T, sc->pc, q);
}

static void serve_loop(Model *m, Tok *T) {
    const char *sd = getenv("SEED");
    g_rng ^= sd ? (uint64_t)strtoull(sd, NULL, 10) : (uint64_t)time(NULL) * 2654435761u;
    Q4PrefixCache pc;
    memset(&pc, 0, sizeof(pc));
    const char *pce = getenv("Q4_PREFIX_CACHE");
    pc.enabled = !(pce && pce[0] == '0');
    pc.user_pat_len = tok_encode(T, "<|im_start|>user\n", 17, pc.user_pat, 8);
    if (pc.user_pat_len <= 0) pc.user_pat_len = 0;
    pc.asst_pat_len = tok_encode(T, "<|im_start|>assistant\n", 22, pc.asst_pat, 8);
    if (pc.asst_pat_len <= 0) pc.asst_pat_len = 0;
#ifdef COLI_CUDA
    if (pc.enabled && m->gm.active && !g_exact && q4_cuda_rewind_init(&m->gm, &pc.rw) == 0)
        pc.rw_inited = 1;
#endif
    fprintf(stderr, "[qwen4] prefix cache: %s (live GPU%s + 3 host-RAM slots, user_pat=%d asst_pat=%d tok)\n",
            pc.enabled ? "on" : "off",
#ifdef COLI_CUDA
            pc.rw_inited ? "+rewind" : "",
#else
            "",
#endif
            pc.user_pat_len, pc.asst_pat_len);
    Q4ServeCtx sctx = { m, T, &pc };
    moe_serve_loop(&sctx, rss_gb(), q4_serve_req);
#ifdef COLI_CUDA
    if (pc.rw_inited) q4_cuda_rewind_free(&pc.rw);
    if (pc.rw_ple_tok_ctx) {
        for (int i = 0; i < m->c.n_layers; i++) free(pc.rw_ple_tok_ctx[i]);
        free(pc.rw_ple_tok_ctx);
    }
#endif
    free(pc.rw_lg);
    if (pc.live_inited) state_free(m, &pc.live_st);
    free(pc.live_ids);
    free(pc.live_lg);
    for (int k = 0; k < Q4_PC_SLOTS; k++) q4_pc_slot_free(m, &pc.s[k]);
}

/* ---------- main ---------- */
int main(int argc, char **argv) {
    moe_omp_autotune();
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "set SNAP=<snapshot directory>\n"); return 1; }
    if (getenv("EXACT")) g_exact = 1;

    const char *ref = NULL, *pfile = NULL, *prompt = NULL;
    int n_gen = 64, do_ppl = 0;
    float temp = 0.f, top_p = 0.95f;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-f") && i + 1 < argc) pfile = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-P")) do_ppl = 1;
        else if (strstr(argv[i], ".json")) ref = argv[i];
    }

    Model m;
    memset(&m, 0, sizeof(m));
#ifdef COLI_CUDA
    if (getenv("Q4_Q8")) g_q8 = atoi(getenv("Q4_Q8"));
    if (getenv("Q4_DENSE_Q4") && atoi(getenv("Q4_DENSE_Q4")) != 0) g_dense_q4 = 1;
#endif
    double t0 = now_s();
    model_load(&m, snap);
    fprintf(stderr, "[qwen4] loaded in %.1fs (rss %.1f GB, VRAM %.1f GB)\n",
            now_s() - t0, rss_gb(), g_vram_gb);

#ifdef COLI_CUDA
    const char *cal_out = getenv("Q4_CAL_OUT");
    if (cal_out && cal_out[0] && g_cuda) {
        if (q4_cuda_cal_start(&m.gm) != 0) {
            fprintf(stderr, "[qwen4] failed to initialize calibration buffers\n");
            return 1;
        }
        fprintf(stderr, "[qwen4] calibration active -> %s\n", cal_out);
    }
#endif

    if (ref) {
        g_exact = getenv("Q4_CUDA_ORACLE") ? 0 : 1;
        return run_oracle(&m, ref);
    }

    if (getenv("SERVE") && getenv("SERVE")[0] == '1') {
        char tkp[2048]; snprintf(tkp, sizeof(tkp), "%s/tokenizer.json", snap);
        Tok Ts; tok_load(&Ts, tkp);
        int ctxm = getenv("CTX_MAX") ? atoi(getenv("CTX_MAX")) : 8192;
        fprintf(stderr, "[qwen4] serve: serial, %d stop tokens, state %.2f GB at %d ctx\n",
                m.c.n_eos, state_bytes(&m, ctxm) / 1e9, ctxm);
        printf("serve: serial (KV_SLOTS=1)\n");
        fflush(stdout);
        serve_loop(&m, &Ts);
#ifdef COLI_CUDA
        if (cal_out && cal_out[0] && g_cuda) q4_cuda_cal_save(&m.gm, cal_out);
#endif
        return 0;
    }

    Tok T;
    char tp[1024];
    snprintf(tp, sizeof(tp), "%s/tokenizer.json", snap);
    tok_load(&T, tp);
    char *text = NULL;
    long tn = 0;
    if (pfile) text = moe_read_file(pfile, &tn);
    else if (prompt) { text = strdup(prompt); tn = (long)strlen(text); }
    else { fprintf(stderr, "give -f <file> or -p <prompt>, or a ref .json for the oracle\n"); return 1; }

    if (do_ppl) {
        /* Perplexity mode: records split by '\x1e'; optional '\x1f' splits prompt vs scored target */
        Cfg *c = &m.c;
        const int ch_sz = 256;
        float *lg_all = falloc((int64_t)ch_sz * c->V);
        State s;
        int cur_cap = 0;
        memset(&s, 0, sizeof(s));
        double tot_nll = 0.0, tp0 = now_s();
        int64_t tot_toks = 0, tot_top1 = 0, n_docs = 0;
        char *cur = text, *end = text + tn;
        while (cur < end) {
            char *rec_end = memchr(cur, '\x1e', (size_t)(end - cur));
            if (!rec_end) rec_end = end;
            size_t rlen = (size_t)(rec_end - cur);
            if (rlen > 0) {
                char *sep = memchr(cur, '\x1f', rlen);
                int max_ids = (int)rlen + 32;
                int *dids = malloc((size_t)max_ids * sizeof(int));
                int n_prompt = 0, n_tot = 0;
                if (sep) {
                    n_prompt = tok_encode(&T, cur, (int)(sep - cur), dids, max_ids);
                    int n_tgt = tok_encode(&T, sep + 1, (int)(rec_end - (sep + 1)),
                                           dids + n_prompt, max_ids - n_prompt);
                    n_tot = n_prompt + n_tgt;
                } else {
                    n_tot = tok_encode(&T, cur, (int)rlen, dids, max_ids);
                }
                if (n_tot >= 2) {
                    if (n_tot + 8 > cur_cap) {
                        if (cur_cap > 0) state_free(&m, &s);
                        cur_cap = n_tot + 256;
                        state_init(&m, &s, cur_cap);
                    } else {
                        state_reset_in_place(&m, &s);
                    }
                    int score_from = (sep && n_prompt > 0) ? (n_prompt - 1) : 0;
                    /* Prefill unscored prefix in big chunks without allocating logits_all */
                    int off = 0;
                    if (score_from > 0) {
                        forward_chunked(&m, &s, dids, score_from, 0, NULL, NULL);
                        off = score_from;
                    }
                    while (off < n_tot - 1) {
                        int rem = (n_tot - 1) - off;
                        int len = rem < ch_sz ? rem : ch_sz;
                        forward(&m, &s, dids + off, len, off, lg_all, 1);
                        for (int k = 0; k < len; k++) {
                            const float *row = lg_all + (int64_t)k * c->V;
                            int tgt = dids[off + k + 1];
                            float mx = row[0];
                            int best = 0;
                            for (int v = 1; v < c->V; v++) {
                                if (row[v] > mx) { mx = row[v]; best = v; }
                            }
                            double se = 0.0;
                            for (int v = 0; v < c->V; v++) se += exp((double)(row[v] - mx));
                            tot_nll += (double)mx + log(se) - (double)row[tgt];
                            if (best == tgt) tot_top1++;
                            tot_toks++;
                        }
                        off += len;
                    }
                    n_docs++;
                }
                free(dids);
            }
            cur = (rec_end < end) ? rec_end + 1 : end;
        }
        double dt = now_s() - tp0;
        double mean_nll = tot_toks > 0 ? tot_nll / (double)tot_toks : 0.0;
        fprintf(stderr, "[qwen4] ppl docs=%lld scored_toks=%lld nll=%.6f ppl=%.6f top1=%.4f%% (%.1fs)\n",
                (long long)n_docs, (long long)tot_toks, mean_nll, exp(mean_nll),
                tot_toks > 0 ? 100.0 * (double)tot_top1 / (double)tot_toks : 0.0, dt);
        if (cur_cap > 0) state_free(&m, &s);
        free(lg_all); free(text);
        return 0;
    }

    int cap = (int)tn + 16;
    int *ids = malloc((size_t)cap * sizeof(int));
    int np = tok_encode(&T, text, (int)tn, ids, cap);
    fprintf(stderr, "[qwen4] prompt %d tokens\n", np);

    Cfg *c = &m.c;
    int ctx = np + n_gen + 8;
    State s; state_init(&m, &s, ctx);
    float *lg = falloc(c->V);

    double tp0 = now_s();
    forward_chunked(&m, &s, ids, np, 0, lg, NULL);
    double pre = now_s() - tp0;
    fprintf(stderr, "[qwen4] prefill %.2fs (%.1f tok/s)\n", pre, np / pre);

    double td0 = now_s();
    char buf[512];
    int n_out = 0, have_next = 0, next_tk = 0, gpu_lg_dirty = 0;
    for (int i = 0; i < n_gen; i++) {
        int nxt = have_next ? next_tk : sample_logits(lg, c->V, temp, top_p);
        have_next = 0;
        int stop = 0;
        for (int e = 0; e < c->n_eos; e++) if (nxt == c->eos[e]) stop = 1;
        if (stop) break;
        int one = nxt;
        if (tok_decode(&T, &one, 1, buf, sizeof(buf)) > 0) { fputs(buf, stdout); fflush(stdout); }
        n_out++;
        if (i + 1 < n_gen) {
            forward_s1_sample(&m, &s, nxt, np + i, temp, top_p, lg, &next_tk, &gpu_lg_dirty);
            have_next = 1;
        }
    }
    (void)gpu_lg_dirty;
    double dec = now_s() - td0;
    printf("\n");
    fprintf(stderr, "[qwen4] decode %d tok in %.2fs (%.2f tok/s)\n", n_out, dec, dec > 0 ? n_out / dec : 0.0);
#ifdef COLI_CUDA
    if (cal_out && cal_out[0] && g_cuda) q4_cuda_cal_save(&m.gm, cal_out);
#endif
    state_free(&m, &s);
    free(ids); free(lg); free(text);
    return 0;
}
