/* CUDA backend for inkling2.c (Inkling-2-Mini & Inkling-2).
 *
 * Full-GPU and partial-layer-offload inference with zero external library
 * dependencies (pure CUDA C++ + sm_80+ BF16 WMMA Tensor Cores):
 *   - Dense residents (attention projections, loop controllers, router, norms,
 *     convs, AttnRes queries, lm_head) and KV/conv state live in VRAM (~2.3 GB
 *     for Inkling-2-Mini; embed.weight stays on host RAM to save ~0.93 GB VRAM).
 *   - Routed experts support all five Inkling-2 formats on GPU:
 *       XF_F32 (0), XF_Q4 (1), XF_Q4G64 (2), XF_NVFP4 (3), XF_MXFP8 (4).
 *   - Partial offload: layers whose experts stay on CPU invoke `cpu_moe` via a
 *     pinned staging buffer (9 KB at S=1) while keeping all dense ops, attention,
 *     loop gates, and GPU-resident experts on device.
 *   - Full-GPU mode executes the entire 48-state-layer forward pass + lm_head
 *     asynchronously on one stream with a single HtoD (embedded x) and a single
 *     DtoH + sync (logits).
 */
#ifndef BACKEND_CUDA_INK2_H
#define BACKEND_CUDA_INK2_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define INK2_CUDA_MAXL 128

enum {
    INK2_XF_F32   = 0,
    INK2_XF_Q4    = 1,
    INK2_XF_Q4G64 = 2,
    INK2_XF_NVFP4 = 3,
    INK2_XF_MXFP8 = 4
};

typedef struct {
    void *d;       /* device pointer: __nv_bfloat16* (is_bf16=1), int8_t* (is_q8=1), or float* */
    float *s;      /* device pointer: group-32 f32 scales [O * (I / 32)] when is_q8=1, else NULL */
    int is_bf16;
    int is_q8;
} Ink2CudaWt;

typedef struct {
    int n_layers, D, vocab, unpad_vocab;
    int n_heads, n_kv, head_dim;
    int swa_heads, swa_kv, swa_hd;
    int window, d_rel, rel_extent, conv_k;
    double log_floor;
    float log_alpha;
    int E, K, moe_I;
    float eps, route_scale;
    int res_block;
    float qk_clip, rel_clip;
    float gate_cap, up_cap, logit_cap;
    int loop_s, loop_e, loop_p, loop_r, n_state;
    unsigned char local[INK2_CUDA_MAXL];
} Ink2CudaCfg;

typedef struct {
    float *in_ln;
    float *qin_ln, *kin_ln, *vin_ln;
    float *post_ln;
    Ink2CudaWt q, k, v, r, o, ag, sink;
    float *q_clip, *r_clip, *relp;
    float *k_cw, *v_cw, *a_cw, *m_cw;
    float *k_st, *v_st, *k_wp, *v_wp;
    float *aq;
    int naq;
    float *mq;
    Ink2CudaWt lg_down[4], lg_fgt[4], lg_gain[4];
    Ink2CudaWt router;
    float *rbias;
    int exp_on_gpu;
    int xfmt;
    void *d_q_gu, *d_q_dn;     /* F32: float*; Q4/Q4G64/NVFP4/MXFP8: uint8_t* */
    void *d_s_gu, *d_s_dn;     /* Q4/Q4G64: float*; NVFP4/MXFP8: uint8_t* */
    float *d_al_gu, *d_al_dn;  /* NVFP4: per-expert f32 amax/den [E] */
} Ink2CudaLayer;

typedef struct {
    Ink2CudaCfg c;
    float *final_norm;
    float *out_query;
    float *loopq;
    Ink2CudaWt lm_head;
    Ink2CudaLayer L[INK2_CUDA_MAXL];
    int active;
    int n_exp_gpu;
} Ink2CudaModel;

typedef struct {
    void *d_K, *d_V;           /* uint16_t* if kv_bf16 else float* */
    float *d_cs[4];            /* k, v, attn, mlp conv state [C * (conv_k - 1)] */
    int cap;
    int kv_bf16;
    int KV, hd, kvdim, D, conv_k, local;
} Ink2CudaLState;

typedef struct {
    Ink2CudaLState *l;
    int n_state;
    int len;
} Ink2CudaState;

/* Lightweight GPU rewind checkpoint (~43 MB for Inkling-2-Mini: 40 local SWA rings + 48 conv states).
 * Global KV caches are append-only so rewinding to rw_len <= live_len requires zero global KV copy. */
typedef struct {
    void **d_K;      /* [n_state], allocated only for local SWA layers */
    void **d_V;      /* [n_state], allocated only for local SWA layers */
    float **d_cs;    /* [n_state * 4] */
    int n_state;
    int kv_bf16;
} Ink2CudaRewind;

typedef struct {
    double res, lgate, aproj, sdpa, conv, moer, moee, head;
} Ink2CudaProf;

typedef void (*ink2_cpu_moe_fn)(void *ctx, int layer, const float *x_host, int S, float *out_host);

/* Device lifecycle & memory helpers */
int    ink2_cuda_init(int dev);
size_t ink2_cuda_free_bytes(void);
size_t ink2_cuda_total_bytes(void);
void  *ink2_cuda_upload(const void *h, size_t n);
void   ink2_cuda_free(void *d);

/* Sequence KV + conv state lifecycle (lives in VRAM; snapshot/restore to host RAM for prefix cache) */
int  ink2_cuda_state_init(const Ink2CudaModel *gm, Ink2CudaState *gs, int kv_bf16);
int  ink2_cuda_state_reserve(const Ink2CudaModel *gm, Ink2CudaState *gs, int need);
void ink2_cuda_state_free(Ink2CudaState *gs);
int  ink2_cuda_state_reset(Ink2CudaState *gs);
int  ink2_cuda_state_rewind_save(const Ink2CudaModel *gm, Ink2CudaRewind *rw, const Ink2CudaState *gs);
int  ink2_cuda_state_rewind_restore(Ink2CudaState *gs, const Ink2CudaRewind *rw, int rw_len);
void ink2_cuda_state_rewind_free(Ink2CudaRewind *rw);
int  ink2_cuda_state_snapshot_layer(const Ink2CudaLState *src, void *h_K, void *h_V, int h_cap,
                                    float *const h_cs[4], int len);
int  ink2_cuda_state_restore_layer(Ink2CudaLState *dst, const void *h_K, const void *h_V, int h_cap,
                                   float *const h_cs[4], int len);

/* Full-GPU or partial-offload forward pass.
 * x_emb_host: [S, D] embedded (+ embed_norm) f32 input on host.
 * logits_host: if non-NULL, receives [S, unpad_vocab] (logits_all) or [1, unpad_vocab] (last row).
 * Returns 0 on success, -1 on CUDA error. */
int ink2_cuda_forward(const Ink2CudaModel *gm, Ink2CudaState *gs,
                      const float *x_emb_host, int S, int pos0,
                      float *logits_host, int logits_all,
                      int f32_act,
                      ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                      Ink2CudaProf *prof);

/* S=1 fused forward + GPU-side argmax/top-p sampling (avoids 800 KB/tok logits DtoH + CPU scan).
 * Returns 0 on success with sampled token in *out_tok. If candidate buffer overflows (rare high-temp
 * flat distribution), falls back by copying logits into fallback_logits (if non-NULL) and returning 1. */
int ink2_cuda_forward_sample(const Ink2CudaModel *gm, Ink2CudaState *gs,
                             const float *x_emb_host, int pos0,
                             float temp, float top_p, double r_draw,
                             int f32_act,
                             ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                             Ink2CudaProf *prof,
                             int *out_tok, float *fallback_logits);

/* Copy the most recently computed single-token logits [unpad_vocab] from GPU to host. */
int ink2_cuda_fetch_logits(const Ink2CudaModel *gm, float *logits_host);

/* Batched S=1 decode across B independent sequence states (1 token per slot).
 * x_emb_host: [B, D] embedded (+ embed_norm) f32 input on host.
 * pos_arr:    [B] per-slot token positions.
 * gs_arr:     [B] per-slot device KV/conv states.
 * logits_host: [B, unpad_vocab] output logits for all B slots.
 * Returns 0 on success, -1 on CUDA error. */
int ink2_cuda_forward_batch(const Ink2CudaModel *gm, Ink2CudaState *const *gs_arr,
                            const float *x_emb_host, const int *pos_arr, int B,
                            float *logits_host, int f32_act,
                            ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                            Ink2CudaProf *prof);

/* Built-in kernel unit self-test (no model needed; returns 0 on PASS). */
int ink2_cuda_selftest(void);

#ifdef __cplusplus
}
#endif
#endif
