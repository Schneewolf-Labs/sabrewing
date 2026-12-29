/* backend_cuda_qwen4.h — dedicated zero-dependency GPU-resident CUDA backend for qwen4.c.
 *
 * Keeps all 40 layers (Hyper-Connections, PLE projections/conv, Gated DeltaNet,
 * Full Attention + QSA sparse indexer, MoE routed+shared experts, final HC, lm_head)
 * and all per-sequence states (KV cache, QSA compressed keys, Gated DeltaNet recurrent
 * state + conv, PLE conv) resident in VRAM. Only the 41 GB PLE n-gram lookup table stays
 * on disk (4 KB/tok pread on host before the forward pass).
 */
#ifndef BACKEND_CUDA_QWEN4_H
#define BACKEND_CUDA_QWEN4_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_CUDA_MAXL 80
#define Q4_CUDA_MAX_DEVS 8

typedef struct {
    void *d;       /* __nv_bfloat16* (is_bf16=1), int8_t* (is_q8=1), or float* */
    float *s;      /* group-32 f32 scales [O * (I / 32)] when is_q8=1, else NULL */
    int is_bf16;
    int is_q8;
} Q4CudaWt;

typedef struct {
    float *norm;   /* [hc_D], +1 folded */
    Q4CudaWt w_down, w_up, w_inj;
} Q4CudaHC;

typedef struct {
    Q4CudaWt wk, wv;
    float *nk, *nq, *nc;       /* [hc_D], +1 folded */
    float *conv_w;             /* [hc_D, ple_conv_k] */
} Q4CudaPLE;

typedef struct {
    int n_layers, D, V;
    int hc_count, hc_lowrank, hc_D;
    int n_heads, n_kv, head_dim, rdim;
    int idx_nh, idx_nkv, idx_hd, idx_budget, idx_ratio;
    int E, K, moe_I, shared_I, norm_topk_prob;
    int lin_kh, lin_vh, lin_kd, lin_vd, conv_k;
    int key_dim, value_dim, conv_dim, lin_gate_sigmoid;
    int ple_embed_dim, ple_conv_k, ngram_size;
    float eps;
    int is_linear[Q4_CUDA_MAXL];
    int has_ple[Q4_CUDA_MAXL];
} Q4CudaCfg;

typedef struct {
    Q4CudaHC attn_hc, mlp_hc;
    int has_ple;
    Q4CudaPLE ple;
    /* full attention */
    Q4CudaWt wq, wk, wv, wo, w_idx_qk;
    float *qn, *kn, *idx_qn, *idx_kn;
    /* linear attention */
    Q4CudaWt w_qkv, w_z, w_b, w_a, w_out;
    float *conv_w, *dt_bias, *A_log, *gnorm;
    /* MoE */
    Q4CudaWt router;
    float *sgate;              /* [D] f32 */
    Q4CudaWt sg, su, sd;
    int xq;                    /* 0 = f32 fused, 1 = int4 fused, 2 = int8 fused */
    int xgs;                   /* 0 = per-row f32 scales, 32 or 64 = group-xgs scales */
    int xs_bf16;               /* 1 = d_gu_s/d_dn_s are __nv_bfloat16*, 0 = float* */
    void *d_gu_q, *d_dn_q;     /* u8* (xq=1), int8_t* (xq=2), or float* (xq=0) */
    void *d_gu_s, *d_dn_s;     /* scales (f32 or bf16 per xs_bf16), NULL when xq=0 */
    int stage;                 /* pipeline stage owning this layer (0..n_stages-1) */
} Q4CudaLayer;

typedef struct {
    Q4CudaCfg c;
    int n_stages;
    int stage_beg[Q4_CUDA_MAX_DEVS]; /* inclusive first layer of stage s */
    int stage_end[Q4_CUDA_MAX_DEVS]; /* exclusive last layer of stage s */
    float *d_inv[Q4_CUDA_MAX_DEVS];  /* [rdim / 2] rotary inv_freq per stage */
    Q4CudaHC final_hc;         /* lives on stage n_stages - 1 */
    Q4CudaWt lm_head;          /* lives on stage n_stages - 1 */
    Q4CudaLayer L[Q4_CUDA_MAXL];
    int active;
} Q4CudaModel;

typedef struct {
    uint16_t **d_K, **d_V;         /* [layer], [cap, n_kv * head_dim] BF16 */
    uint16_t **d_idx_k_comp;       /* [layer], [max_groups, idx_hd] BF16 */
    float **d_idx_k_tail;          /* [layer], [idx_ratio, idx_hd] */
    int *idx_n_comp, *idx_tail_len;
    float **d_lin_state;           /* [layer], [lin_vh, lin_kd, lin_vd] */
    float **d_lin_conv;            /* [layer], [conv_dim, conv_k] */
    float **d_ple_conv;            /* [layer], [(ple_conv_k-1)*ngram_size, hc_D] */
    int *d_pos[Q4_CUDA_MAX_DEVS];    /* [1] device pos per stage for S=1 CUDA Graph */
    int *d_idx_st[Q4_CUDA_MAX_DEVS]; /* [n_layers * 2] device (n_comp, tail_len) per stage */
    int *layer_stage;              /* [n_layers] stage index owning each layer */
    int n_stages;
    int n_layers;
    int cap;
    int len;
} Q4CudaState;

int    q4_cuda_device_count(void);
int    q4_cuda_device_mem(int dev, size_t *free_b, size_t *total_b);
int    q4_cuda_init(int dev);
int    q4_cuda_init_multi(const int *devs, int n_devs);
int    q4_cuda_set_stage(int stage);
int    q4_cuda_num_stages(void);
int    q4_cuda_stage_dev(int stage);
int    q4_cuda_p2p_mode(int stage_a, int stage_b);
size_t q4_cuda_free_bytes(void);
size_t q4_cuda_total_bytes(void);
void  *q4_cuda_upload(const void *h, size_t n);
void   q4_cuda_free(void *d);

/* Upload a BF16 [O, I] weight either as Q8_0 (group-32 symmetric int8 + f32 scales,
 * halving VRAM & memory bandwidth) or raw BF16. Returns bytes uploaded to VRAM. */
size_t q4_cuda_upload_wt_bf16(Q4CudaWt *dst, const uint16_t *h_bf16, int O, int I, int use_q8);
size_t q4_cuda_upload_wt_f32(Q4CudaWt *dst, const float *h_f32, int O, int I);
size_t q4_cuda_upload_wt_f32_as_bf16(Q4CudaWt *dst, const float *h_f32, int O, int I);

int  q4_cuda_state_init(const Q4CudaModel *gm, Q4CudaState *gs, int max_ctx);
int  q4_cuda_state_reset(const Q4CudaModel *gm, Q4CudaState *gs);
void q4_cuda_state_free(Q4CudaState *gs);

/* Lightweight GPU-resident rewind checkpoint (~65 MB fixed, O(1) in ctx length).
 * Snapshots only the mutable recurrent state (linear DeltaNet state/conv, QSA
 * indexer tail/counters, PLE conv) while full KV & compressed indexer entries
 * remain append-only in Q4CudaState. Rewinding back to a prefix boundary (e.g.
 * the last assistant header before <think>) takes ~0.1 ms D2D with zero PCIe
 * traffic and keeps CUDA Graphs warm. */
typedef struct {
    int len;
    int n_layers;
    int n_stages;
    int *d_idx_st[Q4_CUDA_MAX_DEVS];
    float **d_idx_k_tail;
    float **d_lin_state;
    float **d_lin_conv;
    float **d_ple_conv;
    int *layer_stage;
} Q4CudaRewind;

int  q4_cuda_rewind_init(const Q4CudaModel *gm, Q4CudaRewind *rw);
void q4_cuda_rewind_free(Q4CudaRewind *rw);
int  q4_cuda_rewind_save(const Q4CudaModel *gm, const Q4CudaState *gs, Q4CudaRewind *rw);
int  q4_cuda_rewind_restore(const Q4CudaModel *gm, Q4CudaState *gs, const Q4CudaRewind *rw);

/* Snapshot live GPU state [0..gs->len) into host arrays / restore from host arrays
 * (used by host-RAM prefix cache so cached slots pin 0 bytes of VRAM). */
int  q4_cuda_state_download(const Q4CudaModel *gm, const Q4CudaState *gs,
                            uint16_t **h_K, uint16_t **h_V,
                            uint16_t **h_idx_comp, float **h_idx_tail,
                            int *h_idx_n_comp, int *h_idx_tail_len,
                            float **h_lin_state, float **h_lin_conv,
                            float **h_ple_conv);
int  q4_cuda_state_upload(const Q4CudaModel *gm, Q4CudaState *gs, int len,
                          uint16_t *const *h_K, uint16_t *const *h_V,
                          uint16_t *const *h_idx_comp, float *const *h_idx_tail,
                          const int *h_idx_n_comp, const int *h_idx_tail_len,
                          float *const *h_lin_state, float *const *h_lin_conv,
                          float *const *h_ple_conv);

/* Full GPU-resident forward pass for S tokens starting at pos0.
 *   x_emb_host:   [S, D] f32 token embeddings
 *   ple_emb_host: [S, ple_embed_dim] f32 PLE n-gram embeddings (NULL if no PLE layers)
 *   logits_host:  [S, V] if logits_all else [1, V]; may be NULL to skip final HC/lm_head
 * Returns 0 on success, -1 on CUDA error. */
int q4_cuda_forward(const Q4CudaModel *gm, Q4CudaState *gs,
                    const float *x_emb_host, const float *ple_emb_host,
                    int S, int pos0, float *logits_host, int logits_all);

/* Fast S=1 decode step keeping logits on GPU + exact GPU argmax / threshold-filtered top-p sampling.
 * Avoids 1 MB D2H logits transfer and 248k-vocab CPU scan every token.
 * Returns 0 if *out_tok was sampled on GPU, 1 if fallback_logits was populated for CPU sampling, -1 on error. */
int q4_cuda_forward_sample(const Q4CudaModel *gm, Q4CudaState *gs,
                           const float *x_emb_host, const float *ple_emb_host,
                           int pos0, float temp, float top_p,
                           double r_draw, int *out_tok, float *fallback_logits);

/* Copy the last-computed GPU logits [V] to host (e.g. once at end of a serve request for prefix cache). */
int q4_cuda_fetch_logits(const Q4CudaModel *gm, float *logits_host);

/* Optional activation & routing calibration collector for workload-calibrated quantization (Q4_CAL_OUT). */
int q4_cuda_cal_start(const Q4CudaModel *gm);
int q4_cuda_cal_save(const Q4CudaModel *gm, const char *path);

#ifdef __cplusplus
}
#endif
#endif
