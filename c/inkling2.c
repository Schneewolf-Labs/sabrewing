/* inkling2.c — Inkling-2 & Inkling-2-Mini engine (thinkingmachines/Inkling-2-Mini,
 * transformers `inkling2_loop` and `inkling2`).
 *
 * Text-only CPU engine (with optional CUDA bf16 resident GEMM via backend_cuda_laguna)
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
#include "backend_cuda_laguna.h"
#endif
#include "st.h"
#include "tok.h"

#define MAXL 128

static int g_exact = 0;        /* double-accumulate GEMMs: the oracle contract */
static int g_idot = 0;         /* INK2_IDOT=1: int8-act VNNI for int4/int4-g64 experts */
static int g_prof = 0;
static double g_t_attn, g_t_moe, g_t_res, g_t_conv;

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
    float *sink;                          /* [H, D] */
    float *q_clip, *r_clip;               /* [H, hd], [H, d_rel] */
    float *relp;                          /* [d_rel, ext] */
    float *k_cw, *v_cw, *a_cw, *m_cw;     /* static sconv weights [C, K] */
    float *k_st, *v_st;                   /* global dynamic sconv static_w [K, kvdim] */
    float *k_wp, *v_wp;                   /* global dynamic sconv weight_proj [KV*K, D] */
    float *aq; int naq;                   /* attn_res.attn_queries.(i-1): [naq, D] */
    float *mq;                            /* attn_res.mlp_queries.i: [D] */
    float *lg_down[4], *lg_fgt[4], *lg_gain[4];  /* loop message gates: attn, k, v, mlp */
    float *router, *rbias;                /* [E, D], [E] */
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
} Model;

/* Per-state-layer KV and short-conv state. Sliding layers keep a fixed ring of
 * `window` KV rows; global layers grow dynamically to `cap` rows. */
typedef struct {
    float *K, *V;
    float *cs[4];                         /* k, v, attn, mlp conv states [C * (conv_k - 1)] */
    int cap;
} LState;
typedef struct { LState *l; int len; } State;

/* ---------- math helpers ---------- */
static inline float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }

static inline float dot_exact(const float *a, const float *b, int n) {
    if (g_exact) {
        double s = 0.0;
        for (int i = 0; i < n; i++) s += (double)a[i] * b[i];
        return (float)s;
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline void unorm_row(float *out, const float *x, int n, float eps) {
    double ms = 0.0;
    for (int i = 0; i < n; i++) ms += (double)x[i] * x[i];
    float r = 1.f / sqrtf((float)(ms / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * r;
}

static inline void l2clip_row(float *v, const float *s, int n, float thr) {
    if (s) for (int i = 0; i < n; i++) v[i] *= s[i];
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * v[i];
    float f = thr / ((float)sqrt(ss) + 1e-6f);
    if (f < 1.f) for (int i = 0; i < n; i++) v[i] *= f;
}

static inline void ink2_glu(const Cfg *c, float *g, const float *u, int64_t n) {
    const float gc = c->gate_cap, uc = c->up_cap;
    for (int64_t i = 0; i < n; i++) {
        const float gi = g[i], ui = u[i];
        g[i] = tanhf(gi / gc) * gc * (1.f / (1.f + expf(-gi))) * (tanhf(ui / uc) * uc);
    }
}

static inline void ink2_head_post(const Cfg *c, float *lo, int64_t n) {
    if (c->logit_cap <= 0.f) return;
    const float cap = c->logit_cap;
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

#ifdef COLI_CUDA
static size_t g_cuda_left, g_cuda_used;
static int g_cuda_on;
static void cuda_budget_init(void) {
    if (getenv("INK2_NOCUDA") || lag_cuda_init(0) != 0) return;
    size_t freeb = lag_cuda_free_bytes();
    double gb = getenv("INK2_CUDA_GB") ? atof(getenv("INK2_CUDA_GB")) : 0.0;
    g_cuda_left = gb > 0 ? (size_t)(gb * 1e9) : (freeb > (size_t)2e9 ? freeb - (size_t)2e9 : 0);
    g_cuda_on = g_cuda_left > 0;
}
#endif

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
#ifdef COLI_CUDA
        size_t nb = (size_t)t->numel * sizeof(uint16_t);
        if (g_cuda_on && nb <= g_cuda_left && (w.d = lag_cuda_upload(p, nb))) {
            g_cuda_left -= nb; g_cuda_used += nb;
        }
#endif
    } else w.f = load_f(m, name, -1);
    return w;
}

static void mmw(float *y, const float *x, Wt w, int S, int I, int O) {
#ifdef COLI_CUDA
    if (w.d && !g_exact && lag_cuda_matmul_bf16(y, x, w.d, S, I, O) == 0) return;
#endif
    if (w.b) matmul_bf16_k(y, x, w.b, S, I, O, 0, g_exact);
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

static void model_load(Model *m, const char *dir) {
    memset(m, 0, sizeof(*m));
    cfg_load(&m->c, dir);
    st_init(&m->S, dir);
#ifdef COLI_CUDA
    cuda_budget_init();
#endif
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
        L->sink   = load_f(m, P2("attn.attn_sink_proj.weight"), (int64_t)H * D);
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
        L->router = load_f(m, P2("mlp.gate.weight"), (int64_t)c->E * D);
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
                L->lg_down[j] = load_f(m, nm, r * 2 * D);
                snprintf(nm, sizeof(nm), "model.llm.layers.%d.controllers.%s.forget_weight", i, gn[j]);
                L->lg_fgt[j]  = load_f(m, nm, (int64_t)D * r);
                snprintf(nm, sizeof(nm), "model.llm.layers.%d.controllers.%s.gain_weight", i, gn[j]);
                L->lg_gain[j] = load_f(m, nm, (int64_t)D * r);
            }
        }
        load_experts(m, L, i);
    }
#ifdef COLI_CUDA
    if (g_cuda_used) fprintf(stderr, "[inkling2] cuda: %.2f GB bf16 residents in VRAM\n", g_cuda_used / 1e9);
#endif
}

/* ---------- sequence state ---------- */
static void state_init(const Model *m, State *s) {
    const Cfg *c = &m->c;
    const int P = c->conv_k - 1;
    s->l = calloc((size_t)c->n_state, sizeof(LState));
    if (!s->l) { fprintf(stderr, "OOM state\n"); exit(1); }
    s->len = 0;
    for (int v = 0; v < c->n_state; v++) {
        const int kvdim = L_KV(c, v) * L_HD(c, v);
        s->l[v].cs[0] = fzalloc((int64_t)kvdim * P);
        s->l[v].cs[1] = fzalloc((int64_t)kvdim * P);
        s->l[v].cs[2] = fzalloc((int64_t)c->D * P);
        s->l[v].cs[3] = fzalloc((int64_t)c->D * P);
        if (c->local[v]) {
            s->l[v].cap = c->window;
            s->l[v].K = fzalloc((int64_t)L_KV(c, v) * c->window * L_HD(c, v));
            s->l[v].V = fzalloc((int64_t)L_KV(c, v) * c->window * L_HD(c, v));
        }
    }
}

static void state_reserve(const Model *m, State *s, int need) {
    const Cfg *c = &m->c;
    for (int v = 0; v < c->n_state; v++) {
        if (c->local[v] || need <= s->l[v].cap) continue;
        int ncap = s->l[v].cap ? s->l[v].cap : 64;
        while (ncap < need) ncap *= 2;
        const int KV = L_KV(c, v), hd = L_HD(c, v), old = s->l[v].cap;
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

static void state_free(const Model *m, State *s) {
    for (int v = 0; v < m->c.n_state; v++) {
        free(s->l[v].K); free(s->l[v].V);
        for (int b = 0; b < 4; b++) free(s->l[v].cs[b]);
    }
    free(s->l); s->l = NULL; s->len = 0;
}

/* ---------- short convolutions ---------- */
static void sconv_static(float *seq, int S, int C, const float *w, float *state, int K) {
    const int P = K - 1;
    const float sc = (float)sqrt((double)(K + 1));
    #pragma omp parallel if (C >= 128)
    {
        float *col = malloc((size_t)(P + S) * sizeof(float));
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
        free(col);
    }
}

static void sconv_dynamic(float *seq, const float *xin, int S, int C, int hd,
                          const float *st, const float *wp, float *state, int K, int D) {
    const int KV = C / hd, P = K - 1;
    const float sc = (float)sqrt((double)(2 * K + 1));
    float *dyn = falloc((int64_t)S * KV * K);
    matmul_f32(dyn, xin, wp, S, D, KV * K, g_exact);
    #pragma omp parallel if (C >= 128)
    {
        float *col = malloc((size_t)(P + S) * sizeof(float));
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
        free(col);
    }
    free(dyn);
}

/* ---------- attention ---------- */
static void attention(const Model *m, const Layer *L, LState *st, int li,
                      const float *xq, const float *xk, const float *xv,
                      int S, int pos0, float *out) {
    const Cfg *c = &m->c;
    const int D = c->D, H = L_HEADS(c, li), KV = L_KV(c, li), hd = L_HD(c, li), ext = L_EXT(c, li);
    const int local = c->local[li], dr = c->d_rel, qdim = H * hd, kvdim = KV * hd, group = H / KV;
    float *q = falloc((int64_t)S * qdim), *k = falloc((int64_t)S * kvdim), *vv = falloc((int64_t)S * kvdim);
    float *rr = falloc((int64_t)S * H * dr), *gt = falloc((int64_t)S * qdim), *sk = falloc((int64_t)S * H);
    mmw(q,  xq, L->q,  S, D, qdim);
    mmw(k,  xk, L->k,  S, D, kvdim);
    mmw(vv, xv, L->v,  S, D, kvdim);
    mmw(rr, xq, L->r,  S, D, H * dr);
    mmw(gt, xq, L->ag, S, D, qdim);
    matmul_f32(sk, xq, L->sink, S, D, H, g_exact);

    if (local) {
        sconv_static(k,  S, kvdim, L->k_cw, st->cs[0], c->conv_k);
        sconv_static(vv, S, kvdim, L->v_cw, st->cs[1], c->conv_k);
    } else {
        sconv_dynamic(k,  xk, S, kvdim, hd, L->k_st, L->k_wp, st->cs[0], c->conv_k, D);
        sconv_dynamic(vv, xv, S, kvdim, hd, L->v_st, L->v_wp, st->cs[1], c->conv_k, D);
    }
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

    const int stride = st->cap;
    const float scale = (float)(1.0 / sqrt((double)hd));
    const int max_n = local ? c->window : (pos0 + S);
    float *ctx = falloc((int64_t)S * qdim);

    #pragma omp parallel if (KV * S >= 4)
    {
        float *rl = malloc((size_t)ext * sizeof(float));
        float *sc = malloc((size_t)(max_n > 0 ? max_n : 1) * sizeof(float));
        if (!rl || !sc) { fprintf(stderr, "OOM\n"); exit(1); }
        #pragma omp for collapse(2) schedule(static)
        for (int g = 0; g < KV; g++) {
            for (int s = 0; s < S; s++) {
                const int qpos = pos0 + s;
                const int t0 = local && qpos - c->window + 1 > 0 ? qpos - c->window + 1 : 0;
                const int tb = pos0 > t0 ? pos0 : t0;
                const float *Kh = st->K + (int64_t)g * stride * hd;
                const float *Vh = st->V + (int64_t)g * stride * hd;
                const float *Kb = k  + (int64_t)g * hd;
                const float *Vb = vv + (int64_t)g * hd;
                float tau = 1.f;
                if (!local && c->log_floor > 0) {
                    double en = (double)(qpos + 1) / c->log_floor;
                    if (en > 1.0) tau = 1.f + c->log_alpha * (float)log(en);
                }
                for (int hh = 0; hh < group; hh++) {
                    const int h = g * group + hh;
                    const float *rv = rr + (int64_t)s * H * dr + h * dr;
                    for (int e = 0; e < ext; e++) {
                        float acc = 0.f;
                        for (int d = 0; d < dr; d++) acc += rv[d] * L->relp[(int64_t)d * ext + e];
                        rl[e] = acc;
                    }
                    const float *qv = q + (int64_t)s * qdim + h * hd;
                    const float sink_h = sk[(int64_t)s * H + h];
                    float mx = sink_h;
                    for (int t = t0; t <= qpos; t++) {
                        const float *kv = t < tb ? Kh + (int64_t)(local ? t % stride : t) * hd
                                                 : Kb + (int64_t)(t - pos0) * kvdim;
                        const int dist = qpos - t;
                        float lg = tau * (dot_exact(qv, kv, hd) * scale + (dist < ext ? rl[dist] : 0.f));
                        sc[t - t0] = lg;
                        if (lg > mx) mx = lg;
                    }
                    const int n = qpos - t0 + 1;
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
        free(rl); free(sc);
    }

    const int s0 = local && S > stride ? S - stride : 0;
    for (int s = s0; s < S; s++) {
        const int t = pos0 + s;
        const int slot = local ? (t % stride) : t;
        for (int h = 0; h < KV; h++) {
            memcpy(st->K + ((int64_t)h * stride + slot) * hd, k  + (int64_t)s * kvdim + h * hd, (size_t)hd * sizeof(float));
            memcpy(st->V + ((int64_t)h * stride + slot) * hd, vv + (int64_t)s * kvdim + h * hd, (size_t)hd * sizeof(float));
        }
    }
    mmw(out, ctx, L->o, S, qdim, D);
    free(q); free(k); free(vv); free(rr); free(gt); free(sk); free(ctx);
}

/* ---------- block attention residuals & loop message gates ---------- */
static void attn_res(const Cfg *c, const float *qs, int nq, float *const *blocks, int B,
                     const float *partial, int S, float **outs) {
    const int D = c->D, n = B + 1;
    const float scale = (float)(1.0 / sqrt((double)D));
    #pragma omp parallel if (S > 1)
    {
        float *nrm = malloc((size_t)n * D * sizeof(float));
        float *w   = malloc((size_t)n * sizeof(float));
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
                for (int d = 0; d < D; d++) o[d] = 0.f;
                for (int b = 0; b < n; b++) {
                    const float a = w[b] / sum, *nb = nrm + (int64_t)b * D;
                    for (int d = 0; d < D; d++) o[d] += a * nb[d];
                }
            }
        }
        free(nrm); free(w);
    }
}

static void loop_gate(const Cfg *c, const float *W, const float *F, const float *G,
                      float *out, const float *h, const float *msg, int S) {
    const int D = c->D, r = c->loop_r;
    #pragma omp parallel if (S > 1)
    {
        float *hn = malloc((size_t)2 * D * sizeof(float));
        float *z  = malloc((size_t)r * sizeof(float));
        if (!hn || !z) { fprintf(stderr, "OOM\n"); exit(1); }
        #pragma omp for schedule(static)
        for (int s = 0; s < S; s++) {
            const float *hs = h + (int64_t)s * D, *ms = msg + (int64_t)s * D;
            float *os = out + (int64_t)s * D;
            unorm_row(hn,     hs, D, c->eps);
            unorm_row(hn + D, ms, D, c->eps);
            for (int k = 0; k < r; k++) z[k] = dot_exact(W + (int64_t)k * 2 * D, hn, 2 * D);
            for (int d = 0; d < D; d++) {
                const float *fr = F + (int64_t)d * r, *gr = G + (int64_t)d * r;
                float fv = 0.f, gv = 0.f;
                for (int k = 0; k < r; k++) { fv += fr[k] * z[k]; gv += gr[k] * z[k]; }
                os[d] = (1.f - tanhf(fv)) * hs[d] + tanhf(gv) * ms[d];
            }
        }
        free(hn); free(z);
    }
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

static void moe_forward(const Model *m, const Layer *L, int layer, const float *x, int S, float *out) {
    const Cfg *c = &m->c;
    const int E = c->E, K = c->K, D = c->D, I = c->moe_I;
    float *logits = falloc((int64_t)S * E), *w = falloc((int64_t)S * K);
    float *xg = falloc((int64_t)S * D), *h = falloc((int64_t)S * 2 * I), *yg = falloc((int64_t)S * D);
    int *sel = malloc((size_t)S * K * sizeof(int)), *rows = malloc((size_t)S * K * sizeof(int));
    int *cnt = calloc((size_t)E, sizeof(int)), *start = malloc((size_t)(E + 1) * sizeof(int));
    if (!sel || !rows || !cnt || !start) { fprintf(stderr, "OOM\n"); exit(1); }

    matmul_f32(logits, x, L->router, S, D, E, g_exact);
    for (int t = 0; t < S; t++) route_tok(c, layer, logits + (int64_t)t * E, L->rbias, sel + (int64_t)t * K, w + (int64_t)t * K);
    memset(out, 0, (size_t)S * D * sizeof(float));
    for (int i = 0; i < S * K; i++) cnt[sel[i]]++;
    start[0] = 0;
    for (int e = 0; e < E; e++) start[e + 1] = start[e] + cnt[e];
    memset(cnt, 0, (size_t)E * sizeof(int));
    for (int i = 0; i < S * K; i++) rows[start[sel[i]] + cnt[sel[i]]++] = i;

    for (int e = 0; e < E; e++) {
        const int ne = cnt[e];
        if (!ne) continue;
        const int *r = rows + start[e];
        for (int j = 0; j < ne; j++)
            memcpy(xg + (int64_t)j * D, x + (int64_t)(r[j] / K) * D, (size_t)D * sizeof(float));
        const int qmode = g_idot ? MOE_Q4_IDOT : MOE_Q4_F32;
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
    free(logits); free(w); free(xg); free(h); free(yg); free(sel); free(rows); free(cnt); free(start);
}

/* ---------- layer & full forward ---------- */
typedef struct { float *hq, *hk, *hv, *nq, *nk, *nv, *a, *res; } Scratch;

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
    if (msg) {
        /* Compute k and v before overwriting hq (which iq/ik/iv alias on local layers). */
        loop_gate(c, L->lg_down[1], L->lg_fgt[1], L->lg_gain[1], w->hk, ik, msg[1], S);
        loop_gate(c, L->lg_down[2], L->lg_fgt[2], L->lg_gain[2], w->hv, iv, msg[2], S);
        loop_gate(c, L->lg_down[0], L->lg_fgt[0], L->lg_gain[0], w->hq, iq, msg[0], S);
        iq = w->hq; ik = w->hk; iv = w->hv;
    }
    if (g_prof) g_t_res += now_s() - t0;

    double ta = g_prof ? now_s() : 0.0;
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
    if (g_prof) g_t_attn += now_s() - ta;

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
    if (msg) loop_gate(c, L->lg_down[3], L->lg_fgt[3], L->lg_gain[3], mo, mo, msg[3], S);
    if (g_prof) g_t_res += now_s() - tr2;

    double tm = g_prof ? now_s() : 0.0;
    for (int t = 0; t < S; t++) rmsnorm_row(w->nq + (int64_t)t * D, mo + (int64_t)t * D, L->post_ln, D, c->eps);
    moe_forward(m, L, i, w->nq, S, mo);
    if (g_prof) g_t_moe += now_s() - tm;

    double tc2 = g_prof ? now_s() : 0.0;
    sconv_static(mo, S, D, L->m_cw, s->l[v].cs[3], c->conv_k);
    if (g_prof) g_t_conv += now_s() - tc2;

    for (int64_t j = 0; j < SD; j++) x[j] = w->res[j] + mo[j];
    *Bp = B;
}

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

    const int maxb = (L + blk - 1) / blk;
    const int loop = c->loop_p > 1, ls = loop ? c->loop_s : L, le = loop ? c->loop_e : L;
    float **blocks = calloc((size_t)maxb, sizeof(float *));
    float **prevb  = calloc((size_t)maxb, sizeof(float *));
    if (!blocks || !prevb) { fprintf(stderr, "OOM\n"); exit(1); }
    Scratch w = { falloc(SD), falloc(SD), falloc(SD), falloc(SD), falloc(SD), falloc(SD), falloc(SD), falloc(SD) };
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
                if (p > 0) attn_res(c, m->loopq + (int64_t)(i - ls) * 4 * D, 4, prevb, nprev, xprev, S, mbuf);
                run_layer(m, s, i, sl_of(c, p, i), x, S, pos0, blocks, &B, maxb, p > 0 ? mbuf : NULL, &w);
            }
        }
        for (int b = 0; b < nprev; b++) free(prevb[b]);
        free(pre); free(xprev);
        for (int j = 0; j < 4; j++) free(mbuf[j]);
    }
    for (int i = le; i < L; i++) run_layer(m, s, i, i, x, S, pos0, blocks, &B, maxb, NULL, &w);

    float *outs[1] = { w.hq };
    attn_res(c, m->out_query, 1, blocks, B, x, S, outs);
    memcpy(x, w.hq, (size_t)SD * sizeof(float));

    if (pos0 + S > s->len) s->len = pos0 + S;

    if (logits_all) {
        for (int t = 0; t < S; t++) rmsnorm_row(w.nq + (int64_t)t * D, x + (int64_t)t * D, m->final_norm, D, c->eps);
        mmw(logits, w.nq, m->lm_head, S, D, V);
        ink2_head_post(c, logits, (int64_t)S * V);
    } else {
        rmsnorm_row(w.nq, x + (int64_t)(S - 1) * D, m->final_norm, D, c->eps);
        mmw(logits, w.nq, m->lm_head, 1, D, V);
        ink2_head_post(c, logits, V);
    }

    for (int b = 0; b < B; b++) free(blocks[b]);
    free(blocks); free(prevb); free(x);
    free(w.hq); free(w.hk); free(w.hv); free(w.nq); free(w.nk); free(w.nv); free(w.a); free(w.res);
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

static void generate(const Model *m, Tok *T, const char *text, int n_gen, float temp, float top_p) {
    const Cfg *c = &m->c;
    const int V = c->unpad_vocab;
    int cap = (int)strlen(text) + 16, *ids = malloc((size_t)cap * sizeof(int));
    int np = tok_encode(T, text, (int)strlen(text), ids, cap);
    if (np <= 0) { fprintf(stderr, "empty prompt\n"); free(ids); return; }
    State s; state_init(m, &s);
    float *lg = falloc(V);
    double t0 = now_s();
    forward(m, &s, ids, np, 0, lg, 0);
    double pre = now_s() - t0;
    fprintf(stderr, "[inkling2] prefill %d tok in %.2fs (%.1f tok/s)\n", np, pre, pre > 0 ? np / pre : 0.0);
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
    if (g_prof)
        fprintf(stderr, "[prof] res %.2fs attn %.2fs conv %.2fs moe %.2fs\n", g_t_res, g_t_attn, g_t_conv, g_t_moe);
    state_free(m, &s); free(lg); free(ids);
}

static void serve_one(const Model *m, Tok *T, SReq *q) {
    const Cfg *c = &m->c;
    const int V = c->unpad_vocab;
    int cap = q->plen + 16, *ids = malloc((size_t)cap * sizeof(int));
    int np = tok_encode(T, q->payload, q->plen, ids, cap);
    const char *bad = np <= 0 ? "empty prompt" : serve_fit(np, &q->max_tok, c->ctx_max);
    if (bad) { printf("ERROR %s %s\n", q->id, bad); fflush(stdout); free(ids); return; }
    State s; state_init(m, &s);
    float *lg = falloc(V);
    double t0 = now_s();
    forward(m, &s, ids, np, 0, lg, 0);
    int gen = 0, limited = 1, cancelled = 0;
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
        if (i + 1 < q->max_tok && !cancelled) forward(m, &s, &tk, 1, np + i, lg, 0);
    }
    double dt = now_s() - t0;
    printf("DONE %s STAT %d %.3f %.1f %.2f %d %d\n",
           q->id, gen, dt > 0 ? gen / dt : 0.0, 100.0, rss_gb(), np, limited);
    fflush(stdout);
    state_free(m, &s); free(lg); free(ids);
}

static int serve(const Model *m, Tok *T) {
    setvbuf(stdin, NULL, _IONBF, 0);
    const char *sd = getenv("SEED");
    g_rng ^= sd ? (uint64_t)strtoull(sd, NULL, 10) : (uint64_t)time(NULL) * 2654435761u;
    fputs("\x01\x01READY\x01\x01\n", stdout);
    printf("STAT 0 0.0 0.0 %.2f 0 0\n", rss_gb());
    fflush(stdout);
    for (;;) {
        if (!g_qn) { if (serve_read_cmd(NULL) < 0) break; continue; }
        SReq q = g_q[0];
        memmove(g_q, g_q + 1, (size_t)(--g_qn) * sizeof(SReq));
        if (serve_take_cancel(q.id)) {
            printf("DONE %s STAT 0 0.000 100.0 %.2f 0 0\n", q.id, rss_gb()); fflush(stdout);
        } else serve_one(m, T, &q);
        free(q.payload);
    }
    return 0;
}

int main(int argc, char **argv) {
    moe_omp_autotune();
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "set SNAP=<snapshot directory>\n"); return 1; }
    if (getenv("EXACT")) g_exact = 1;
    if (getenv("INK2_IDOT")) g_idot = 1;
    if (getenv("INK2_PROF")) g_prof = 1;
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
    if (ref) { g_exact = 1; return run_oracle(&m, ref); }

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
