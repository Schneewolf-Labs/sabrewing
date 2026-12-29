/* backend_cuda_qwen4.cu — dedicated zero-dependency GPU-resident CUDA backend for qwen4.c.
 *
 * Pure CUDA C++ + sm_80+ BF16 WMMA Tensor Cores (<mma.h>), zero external libraries.
 * Keeps all 40 layers (Hyper-Connections, PLE projections/conv, Gated DeltaNet,
 * Full Attention + QSA sparse indexer, MoE routed+shared experts, final HC, lm_head)
 * and all per-sequence states resident in VRAM.
 */
#include "cuda_common.cuh"
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include "backend_cuda_qwen4.h"

using namespace nvcuda;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define Q4_HAS_BF16_WMMA 1
#endif

static constexpr int Q4_SMP_BLOCKS = 128;
static constexpr int Q4_SMP_MAX_CAND = 2048;

struct Q4SmpHdr {
    double sum_exp;
    float best_val;
    int best_idx;
    int cand_cnt;
    int has_nonfinite;
};

struct Q4SmpBuf {
    Q4SmpHdr hdr;
    float cand_val[Q4_SMP_MAX_CAND];
    int cand_idx[Q4_SMP_MAX_CAND];
};

struct Q4S1Pin {
    float *emb;
    size_t cap_emb;
    float *ple_emb;
    size_t cap_ple;
    int *pos;
    Q4SmpBuf *smp;
};

struct Q4Ws {
    float *emb, *ple_emb, *hyper, *hn, *dn, *up, *xn, *inj, *mo, *logits;
    float *a1, *a2, *a3, *a4, *a5, *a6, *a7;
    __nv_bfloat16 *xh;
    int *sel, *cnt, *beg, *cur, *grow, *rowof, *sel_toks, *sel_cnt;
    float *rw, *gsc;
    __nv_bfloat16 *gdn_qdec, *gdn_kdec, *gdn_kcum, *gdn_intra;
    float *gdn_newv, *gdn_cdec;
    Q4SmpBuf *smp_buf;
    float *smp_pval;
    int *smp_pidx;
    double *smp_psum;
    size_t cap_emb, cap_ple, cap_hyper, cap_dn, cap_xn, cap_inj, cap_logits;
    size_t cap_a1, cap_a2, cap_a3, cap_a4, cap_a5, cap_a6, cap_a7, cap_xh;
    size_t cap_sel, cap_cnt, cap_sel_toks, cap_gsc;
    size_t cap_gdn_bf, cap_gdn_nv, cap_gdn_in, cap_gdn_cd;
};

struct Q4DevCtx {
    int dev_id;
    cudaStream_t st;
    int sm_major;
    Q4Ws ws;
    cudaGraphExec_t dec_exec;
    cudaEvent_t hop_ev;
};

static Q4DevCtx g_devs[Q4_CUDA_MAX_DEVS] = {};
static int g_n_devs = 0;
static int g_p2p[Q4_CUDA_MAX_DEVS][Q4_CUDA_MAX_DEVS] = {};
static float *g_hop_host = nullptr;
static size_t g_hop_cap = 0;
static Q4S1Pin g_s1_pin = {};
static int g_cur_dev_id = -1;

static cudaStream_t g_st = nullptr;
static int g_ok = 0;
static int g_sm_major = 0;
static Q4Ws *g_cur_ws = nullptr;
#define g_ws (*g_cur_ws)

static inline void select_stage(int stage) {
    if (stage < 0 || stage >= g_n_devs) return;
    int dev = g_devs[stage].dev_id;
    if (g_cur_dev_id != dev) {
        cudaSetDevice(dev);
        g_cur_dev_id = dev;
    }
    g_st = g_devs[stage].st;
    g_sm_major = g_devs[stage].sm_major;
    g_cur_ws = &g_devs[stage].ws;
}

extern "C" int q4_cuda_device_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

extern "C" int q4_cuda_device_mem(int dev, size_t *free_b, size_t *total_b) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    g_cur_dev_id = dev;
    cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    cudaGetLastError();
    size_t fr = 0, to = 0;
    if (cudaMemGetInfo(&fr, &to) != cudaSuccess) return -1;
    if (free_b) *free_b = fr;
    if (total_b) *total_b = to;
    return 0;
}

extern "C" int q4_cuda_init_multi(const int *devs, int n_devs) {
    if (g_ok) return 0;
    if (!devs || n_devs <= 0 || n_devs > Q4_CUDA_MAX_DEVS) return -1;
    memset(g_devs, 0, sizeof(g_devs));
    memset(g_p2p, 0, sizeof(g_p2p));
    for (int s = 0; s < n_devs; s++) {
        int dev = devs[s];
        if (cudaSetDevice(dev) != cudaSuccess) return -1;
        g_cur_dev_id = dev;
        cudaSetDeviceFlags(cudaDeviceScheduleSpin);
        cudaGetLastError();
        if (cudaStreamCreate(&g_devs[s].st) != cudaSuccess) return -1;
        if (cudaEventCreateWithFlags(&g_devs[s].hop_ev, cudaEventDisableTiming) != cudaSuccess) return -1;
        void *probe = nullptr;
        if (cudaMalloc(&probe, 1 << 20) != cudaSuccess) return -1;
        cudaFree(probe);
        cudaDeviceProp prop;
        g_devs[s].sm_major = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) ? prop.major : 0;
        g_devs[s].dev_id = dev;
    }
    const char *no_p2p_env = getenv("Q4_CUDA_NO_P2P");
    int force_no_p2p = (no_p2p_env && no_p2p_env[0] && no_p2p_env[0] != '0');
    for (int s = 0; s + 1 < n_devs; s++) {
        int da = g_devs[s].dev_id, db = g_devs[s + 1].dev_id;
        if (force_no_p2p) {
            g_p2p[s][s + 1] = 0;
        } else if (da == db) {
            g_p2p[s][s + 1] = 2; /* same physical device (e.g. single-GPU split test) */
        } else {
            int can_ab = 0, can_ba = 0;
            cudaDeviceCanAccessPeer(&can_ab, da, db);
            cudaDeviceCanAccessPeer(&can_ba, db, da);
            if (can_ab && can_ba) {
                cudaSetDevice(da);
                cudaError_t e1 = cudaDeviceEnablePeerAccess(db, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; }
                cudaSetDevice(db);
                cudaError_t e2 = cudaDeviceEnablePeerAccess(da, 0);
                if (e2 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e2 = cudaSuccess; }
                g_cur_dev_id = db;
                if (e1 == cudaSuccess && e2 == cudaSuccess) g_p2p[s][s + 1] = 1;
            }
        }
    }
    g_n_devs = n_devs;
    g_ok = 1;
    select_stage(0);
    return 0;
}

extern "C" int q4_cuda_init(int dev) {
    return q4_cuda_init_multi(&dev, 1);
}
extern "C" int q4_cuda_set_stage(int stage) {
    if (!g_ok || stage < 0 || stage >= g_n_devs) return -1;
    select_stage(stage);
    return 0;
}
extern "C" int q4_cuda_num_stages(void) { return g_n_devs; }
extern "C" int q4_cuda_stage_dev(int stage) {
    return (stage >= 0 && stage < g_n_devs) ? g_devs[stage].dev_id : -1;
}
extern "C" int q4_cuda_p2p_mode(int stage_a, int stage_b) {
    if (stage_a < 0 || stage_a >= g_n_devs || stage_b < 0 || stage_b >= g_n_devs) return 0;
    return g_p2p[stage_a][stage_b];
}
extern "C" size_t q4_cuda_free_bytes(void) { return cuda_common_free_bytes(); }
extern "C" size_t q4_cuda_total_bytes(void) { return cuda_common_total_bytes(); }
extern "C" void *q4_cuda_upload(const void *h, size_t n) { return g_ok ? cuda_common_upload(h, n) : nullptr; }
extern "C" void q4_cuda_free(void *d) { cuda_common_free(d); }

static inline float h_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

extern "C" size_t q4_cuda_upload_wt_bf16(Q4CudaWt *dst, const uint16_t *h_bf16, int O, int I, int use_q8) {
    memset(dst, 0, sizeof(*dst));
    if (!g_ok || !h_bf16) return 0;
    if (use_q8 && (I % 32) == 0 && O >= 64) {
        int ng = I / 32;
        size_t nq = (size_t)O * I;
        size_t ns = (size_t)O * ng;
        int8_t *hq = (int8_t *)malloc(nq);
        float *hs = (float *)malloc(ns * sizeof(float));
        if (hq && hs) {
            for (int o = 0; o < O; o++) {
                const uint16_t *row = h_bf16 + (size_t)o * I;
                int8_t *qrow = hq + (size_t)o * I;
                float *srow = hs + (size_t)o * ng;
                for (int g = 0; g < ng; g++) {
                    float vals[32], amax = 0.f;
                    for (int j = 0; j < 32; j++) {
                        float v = h_bf16_to_f32(row[g * 32 + j]);
                        vals[j] = v;
                        float a = fabsf(v);
                        if (a > amax) amax = a;
                    }
                    float sc = amax > 1e-8f ? amax / 127.f : 1e-8f;
                    float inv = 1.f / sc;
                    srow[g] = sc;
                    for (int j = 0; j < 32; j++) {
                        int qi = (int)lrintf(vals[j] * inv);
                        if (qi < -127) qi = -127;
                        if (qi > 127) qi = 127;
                        qrow[g * 32 + j] = (int8_t)qi;
                    }
                }
            }
            dst->d = cuda_common_upload(hq, nq);
            dst->s = (float *)cuda_common_upload(hs, ns * sizeof(float));
            free(hq); free(hs);
            if (dst->d && dst->s) {
                dst->is_q8 = 1;
                return nq + ns * sizeof(float);
            }
            cuda_common_free(dst->d); cuda_common_free(dst->s);
            dst->d = nullptr; dst->s = nullptr;
        } else {
            free(hq); free(hs);
        }
    }
    size_t nb = (size_t)O * I * 2;
    dst->d = cuda_common_upload(h_bf16, nb);
    dst->is_bf16 = 1;
    return dst->d ? nb : 0;
}

extern "C" size_t q4_cuda_upload_wt_f32(Q4CudaWt *dst, const float *h_f32, int O, int I) {
    memset(dst, 0, sizeof(*dst));
    if (!g_ok || !h_f32) return 0;
    size_t nb = (size_t)O * I * sizeof(float);
    dst->d = cuda_common_upload(h_f32, nb);
    return dst->d ? nb : 0;
}

extern "C" size_t q4_cuda_upload_wt_f32_as_bf16(Q4CudaWt *dst, const float *h_f32, int O, int I) {
    memset(dst, 0, sizeof(*dst));
    if (!g_ok || !h_f32) return 0;
    size_t n = (size_t)O * I;
    uint16_t *hb = (uint16_t *)malloc(n * 2);
    if (!hb) return q4_cuda_upload_wt_f32(dst, h_f32, O, I);
    for (size_t i = 0; i < n; i++) {
        uint32_t u; memcpy(&u, &h_f32[i], 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        hb[i] = (uint16_t)(u >> 16);
    }
    dst->d = cuda_common_upload(hb, n * 2);
    free(hb);
    dst->is_bf16 = 1;
    return dst->d ? n * 2 : 0;
}

/* ---------------- device math helpers ---------------- */
__device__ __forceinline__ float q4_sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float q4_silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float q4_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float dot4_s8_f32(uint32_t w, float4 x) {
    return (float)(int8_t)(w & 0xFFu) * x.x
         + (float)(int8_t)((w >> 8) & 0xFFu) * x.y
         + (float)(int8_t)((w >> 16) & 0xFFu) * x.z
         + (float)(int8_t)((w >> 24) & 0xFFu) * x.w;
}
__device__ __forceinline__ float dot16_s8_f32(uint4 w, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot4_s8_f32(w.x, x0) + dot4_s8_f32(w.y, x1)
         + dot4_s8_f32(w.z, x2) + dot4_s8_f32(w.w, x3);
}

/* ---------------- dense GEMV & WMMA GEMM kernels ---------------- */
__global__ void q4_f32_to_bf16_kernel(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, size_t n) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 v = *reinterpret_cast<const float4 *>(src + idx);
        __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        memcpy(&out.x, &a, 4); memcpy(&out.y, &b, 4);
        *reinterpret_cast<uint2 *>(dst + idx) = out;
    } else {
        for (size_t i = idx; i < n && i < idx + 4; i++) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

/* High-occupancy 1-block-per-row Q8_0 GEMV for small O <= 512 (e.g. HC w_down 256x8192).
 * act_mode: 0=none, 1=silu(v*act_scale), 2=2*sigmoid(v*act_scale) */
__global__ void q4_gemv_q8_1row_blk_kernel(const int8_t * __restrict__ W,
                                           const float * __restrict__ S_ptr,
                                           const float * __restrict__ x,
                                           float * __restrict__ y, int I, int O,
                                           int act_mode, float act_scale) {
    int o = blockIdx.x;
    if (o >= O) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int ng = I >> 5, n16 = I >> 4;
    const uint4 *wr = reinterpret_cast<const uint4 *>(W + (size_t)o * I);
    const float *sr = S_ptr + (size_t)o * ng;
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    float acc = 0.f;
    for (int g = tid; g < n16; g += blockDim.x) {
        float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
        float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
        acc += dot16_s8_f32(__ldcs(wr + g), x0, x1, x2, x3) * __ldcs(sr + (g >> 1));
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    if (!lane) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
        if (!lane) {
            if (act_mode == 1) tot = q4_silu(tot * act_scale);
            else if (act_mode == 2) tot = 2.f * q4_sig(tot * act_scale);
            y[o] = tot;
        }
    }
}

/* High-occupancy 1-block-per-row BF16/F32 GEMV for small O <= 512 (w_inj, w_a, w_b, router, sgate) */
template<int MODE>
__global__ void q4_gemv_1row_blk_kernel(const void * __restrict__ W_raw,
                                        const float * __restrict__ x,
                                        float * __restrict__ y, int I, int O,
                                        int act_mode, float act_scale) {
    int o = blockIdx.x;
    if (o >= O) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float acc = 0.f;
    if constexpr (MODE == 1) {
        const __nv_bfloat16 *w = (const __nv_bfloat16 *)W_raw + (size_t)o * I;
        if ((I & 7) == 0) {
            int n8 = I >> 3;
            const uint4 *wv = reinterpret_cast<const uint4 *>(w);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = tid; i < n8; i += blockDim.x)
                acc += dot8_bf16_f32(__ldcs(wv + i), __ldg(xv + i * 2), __ldg(xv + i * 2 + 1));
        } else {
            for (int i = tid; i < I; i += blockDim.x) acc += __bfloat162float(w[i]) * __ldg(x + i);
        }
    } else {
        const float *w = (const float *)W_raw + (size_t)o * I;
        if ((I & 3) == 0) {
            int n4 = I >> 2;
            const float4 *wv = reinterpret_cast<const float4 *>(w);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 a = __ldcs(wv + i), b = __ldg(xv + i);
                acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int i = tid; i < I; i += blockDim.x) acc += w[i] * __ldg(x + i);
        }
    }
    acc = warp_sum(acc);
    __shared__ float sm[8];
    if (!lane) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
        if (!lane) {
            if (act_mode == 1) tot = q4_silu(tot * act_scale);
            else if (act_mode == 2) tot = 2.f * q4_sig(tot * act_scale);
            y[o] = tot;
        }
    }
}

/* Fused S=1 HC w_up (Q8_0, I=256) + sigmoid + mean across hc streams -> mixed[D].
 * Half-warp (16 lanes) per output dim d: 16 uint4 loads = 256 elements with ZERO idle lanes! */
__global__ void q4_hc_up_mix_s1_q8_kernel(const int8_t * __restrict__ W,
                                          const float * __restrict__ S_ptr,
                                          const float * __restrict__ dn,
                                          const float * __restrict__ hn,
                                          float * __restrict__ mixed,
                                          int hc, int D, int lr) {
    int hw = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    int hlane = threadIdx.x & 15;
    if (hw >= D) return;
    int ng = lr >> 5;
    int n16 = lr >> 4; /* 16 for lr=256 -> 1 iter/lane */
    const float4 *xv = reinterpret_cast<const float4 *>(dn);
    float acc_mix = 0.f;
    for (int g = 0; g < hc; g++) {
        int o = g * D + hw;
        const uint4 *wr = reinterpret_cast<const uint4 *>(W + (size_t)o * lr);
        const float *sr = S_ptr + (size_t)o * ng;
        float dot = 0.f;
        for (int k = hlane; k < n16; k += 16) {
            float4 x0 = __ldg(xv + k * 4), x1 = __ldg(xv + k * 4 + 1);
            float4 x2 = __ldg(xv + k * 4 + 2), x3 = __ldg(xv + k * 4 + 3);
            dot += dot16_s8_f32(__ldcs(wr + k), x0, x1, x2, x3) * __ldcs(sr + (k >> 1));
        }
        /* 16-lane half-warp reduction */
        for (int off = 8; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off, 16);
        if (hlane == 0) acc_mix += q4_sig(dot) * hn[o];
    }
    if (hlane == 0) mixed[hw] = acc_mix / (float)hc;
}

__device__ __forceinline__ float dot8_f32_bf16(const float *w, uint4 x) {
    __nv_bfloat162 h0, h1, h2, h3;
    memcpy(&h0, &x.x, 4); memcpy(&h1, &x.y, 4);
    memcpy(&h2, &x.z, 4); memcpy(&h3, &x.w, 4);
    float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
    float2 f2 = __bfloat1622float2(h2), f3 = __bfloat1622float2(h3);
    return w[0] * f0.x + w[1] * f0.y + w[2] * f1.x + w[3] * f1.y
         + w[4] * f2.x + w[5] * f2.y + w[6] * f3.x + w[7] * f3.y;
}

/* High-occupancy small-S (2 <= S <= MAX_S) 1-block-per-row Q8_0 GEMM reading W ONCE across all S tokens.
 * Saturates all SMs for small O (HC w_down O=256, sg/su/wk/wv/w_idx_qk O=512, sd/wo O=2048) where
 * 64-col TC tiles launch only 4-32 blocks! Optional fused silu(v * silu_scale) -> y_bf16. */
template<int MAX_S>
__global__ void q4_gemm_q8_smalls_1row_blk_kernel(const int8_t * __restrict__ W,
                                                  const float * __restrict__ S_ptr,
                                                  const __nv_bfloat16 * __restrict__ xh,
                                                  float * __restrict__ y,
                                                  __nv_bfloat16 * __restrict__ y_bf16,
                                                  float silu_scale, int S, int I, int O) {
    const int o = blockIdx.x;
    if (o >= O) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int nw = blockDim.x >> 5;
    const int ng = I >> 5, n16 = I >> 4;
    const uint4 *wr = reinterpret_cast<const uint4 *>(W + (size_t)o * I);
    const float *sr = S_ptr + (size_t)o * ng;

    float acc[MAX_S];
    #pragma unroll
    for (int s = 0; s < MAX_S; s++) acc[s] = 0.f;

    for (int g = tid; g < n16; g += blockDim.x) {
        uint4 wq = __ldcs(wr + g);
        float sc = __ldcs(sr + (g >> 1));
        float w[16];
        w[0]  = (float)(int8_t)(wq.x & 0xFFu) * sc;
        w[1]  = (float)(int8_t)((wq.x >> 8) & 0xFFu) * sc;
        w[2]  = (float)(int8_t)((wq.x >> 16) & 0xFFu) * sc;
        w[3]  = (float)(int8_t)((wq.x >> 24) & 0xFFu) * sc;
        w[4]  = (float)(int8_t)(wq.y & 0xFFu) * sc;
        w[5]  = (float)(int8_t)((wq.y >> 8) & 0xFFu) * sc;
        w[6]  = (float)(int8_t)((wq.y >> 16) & 0xFFu) * sc;
        w[7]  = (float)(int8_t)((wq.y >> 24) & 0xFFu) * sc;
        w[8]  = (float)(int8_t)(wq.z & 0xFFu) * sc;
        w[9]  = (float)(int8_t)((wq.z >> 8) & 0xFFu) * sc;
        w[10] = (float)(int8_t)((wq.z >> 16) & 0xFFu) * sc;
        w[11] = (float)(int8_t)((wq.z >> 24) & 0xFFu) * sc;
        w[12] = (float)(int8_t)(wq.w & 0xFFu) * sc;
        w[13] = (float)(int8_t)((wq.w >> 8) & 0xFFu) * sc;
        w[14] = (float)(int8_t)((wq.w >> 16) & 0xFFu) * sc;
        w[15] = (float)(int8_t)((wq.w >> 24) & 0xFFu) * sc;

        int col = g << 4;
        for (int s = 0; s < S; s++) {
            const uint4 *xv = reinterpret_cast<const uint4 *>(xh + (size_t)s * I + col);
            acc[s] += dot8_f32_bf16(w,     __ldg(xv))
                    + dot8_f32_bf16(w + 8, __ldg(xv + 1));
        }
    }

    if (nw == 1) {
        for (int s = 0; s < S; s++) {
            float tot = warp_sum(acc[s]);
            if (!lane) {
                if (y_bf16) y_bf16[(size_t)s * O + o] = __float2bfloat16_rn(q4_silu(tot * silu_scale));
                else y[(size_t)s * O + o] = tot;
            }
        }
        return;
    }

    __shared__ float sm[4][MAX_S];
    for (int s = 0; s < S; s++) {
        float v = warp_sum(acc[s]);
        if (!lane) sm[wid][s] = v;
    }
    __syncthreads();
    if (tid < S) {
        float tot = sm[0][tid] + sm[1][tid];
        if (nw > 2) tot += sm[2][tid] + sm[3][tid];
        if (y_bf16) y_bf16[(size_t)tid * O + o] = __float2bfloat16_rn(q4_silu(tot * silu_scale));
        else y[(size_t)tid * O + o] = tot;
    }
}

/* High-occupancy small-S (2 <= S <= MAX_S) 1-block-per-row BF16 GEMM reading F32 x directly (e.g. router O=256). */
template<int MAX_S>
__global__ void q4_gemm_bf16_smalls_1row_blk_kernel(const __nv_bfloat16 * __restrict__ W,
                                                    const float * __restrict__ x,
                                                    float * __restrict__ y, int S, int I, int O) {
    const int o = blockIdx.x;
    if (o >= O) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int nw = blockDim.x >> 5;
    const int n8 = I >> 3;
    const uint4 *wv = reinterpret_cast<const uint4 *>(W + (size_t)o * I);

    float acc[MAX_S];
    #pragma unroll
    for (int s = 0; s < MAX_S; s++) acc[s] = 0.f;

    for (int g = tid; g < n8; g += blockDim.x) {
        uint4 w8 = __ldcs(wv + g);
        __nv_bfloat162 h0, h1, h2, h3;
        memcpy(&h0, &w8.x, 4); memcpy(&h1, &w8.y, 4);
        memcpy(&h2, &w8.z, 4); memcpy(&h3, &w8.w, 4);
        float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
        float2 f2 = __bfloat1622float2(h2), f3 = __bfloat1622float2(h3);
        int col = g << 3;
        for (int s = 0; s < S; s++) {
            const float4 *xv = reinterpret_cast<const float4 *>(x + (size_t)s * I + col);
            float4 xa = __ldg(xv), xb = __ldg(xv + 1);
            acc[s] += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w
                    + f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
        }
    }

    if (nw == 1) {
        for (int s = 0; s < S; s++) {
            float tot = warp_sum(acc[s]);
            if (!lane) y[(size_t)s * O + o] = tot;
        }
        return;
    }

    __shared__ float sm[4][MAX_S];
    for (int s = 0; s < S; s++) {
        float v = warp_sum(acc[s]);
        if (!lane) sm[wid][s] = v;
    }
    __syncthreads();
    if (tid < S) {
        float tot = sm[0][tid] + sm[1][tid];
        if (nw > 2) tot += sm[2][tid] + sm[3][tid];
        y[(size_t)tid * O + o] = tot;
    }
}

/* High-occupancy small-S (2 <= S <= MAX_S) fused HC w_up + sigmoid + mean across hc streams -> mixed[S, D].
 * Grid = ceil(D/8) = 256 blocks, Block = 128 (8 half-warps of 16 lanes); reads W_up ONCE across all S tokens. */
template<int MAX_S>
__global__ void q4_hc_up_mix_smalls_q8_kernel(const int8_t * __restrict__ W,
                                              const float * __restrict__ S_ptr,
                                              const __nv_bfloat16 * __restrict__ dnh,
                                              const __nv_bfloat16 * __restrict__ xh,
                                              float * __restrict__ mixed,
                                              int S, int hc, int D, int lr) {
    const int hw_local = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const int d = blockIdx.x * 8 + hw_local;
    if (d >= D) return;
    const int ng = lr >> 5, n16 = lr >> 4, hcD = hc * D;
    const unsigned hmask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    __shared__ float s_mix[8][MAX_S];
    if (hlane == 0) {
        for (int s = 0; s < S; s++) s_mix[hw_local][s] = 0.f;
    }

    for (int g = 0; g < hc; g++) {
        int o = g * D + d;
        const uint4 *wr = reinterpret_cast<const uint4 *>(W + (size_t)o * lr);
        const float *sr = S_ptr + (size_t)o * ng;
        float dot[MAX_S];
        #pragma unroll
        for (int s = 0; s < MAX_S; s++) dot[s] = 0.f;

        for (int k = hlane; k < n16; k += 16) {
            uint4 wq = __ldcs(wr + k);
            float sc = __ldcs(sr + (k >> 1));
            float w[16];
            w[0]  = (float)(int8_t)(wq.x & 0xFFu) * sc;
            w[1]  = (float)(int8_t)((wq.x >> 8) & 0xFFu) * sc;
            w[2]  = (float)(int8_t)((wq.x >> 16) & 0xFFu) * sc;
            w[3]  = (float)(int8_t)((wq.x >> 24) & 0xFFu) * sc;
            w[4]  = (float)(int8_t)(wq.y & 0xFFu) * sc;
            w[5]  = (float)(int8_t)((wq.y >> 8) & 0xFFu) * sc;
            w[6]  = (float)(int8_t)((wq.y >> 16) & 0xFFu) * sc;
            w[7]  = (float)(int8_t)((wq.y >> 24) & 0xFFu) * sc;
            w[8]  = (float)(int8_t)(wq.z & 0xFFu) * sc;
            w[9]  = (float)(int8_t)((wq.z >> 8) & 0xFFu) * sc;
            w[10] = (float)(int8_t)((wq.z >> 16) & 0xFFu) * sc;
            w[11] = (float)(int8_t)((wq.z >> 24) & 0xFFu) * sc;
            w[12] = (float)(int8_t)(wq.w & 0xFFu) * sc;
            w[13] = (float)(int8_t)((wq.w >> 8) & 0xFFu) * sc;
            w[14] = (float)(int8_t)((wq.w >> 16) & 0xFFu) * sc;
            w[15] = (float)(int8_t)((wq.w >> 24) & 0xFFu) * sc;

            int col = k << 4;
            for (int s = 0; s < S; s++) {
                const uint4 *xv = reinterpret_cast<const uint4 *>(dnh + (size_t)s * lr + col);
                dot[s] += dot8_f32_bf16(w,     __ldg(xv))
                        + dot8_f32_bf16(w + 8, __ldg(xv + 1));
            }
        }
        for (int s = 0; s < S; s++) {
            float v = dot[s];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                v += __shfl_down_sync(hmask, v, off, 16);
            if (hlane == 0) {
                float hv = __bfloat162float(xh[(size_t)s * hcD + o]);
                s_mix[hw_local][s] += q4_sig(v) * hv;
            }
        }
    }
    if (hlane == 0) {
        float inv_hc = 1.f / (float)hc;
        for (int s = 0; s < S; s++)
            mixed[(size_t)s * D + d] = s_mix[hw_local][s] * inv_hc;
    }
}

/* 4-row/warp Q8_0 GEMV for S=1 decode (uint4 + __ldcs streaming loads) */
__global__ void q4_gemv_q8_4row_kernel(const int8_t * __restrict__ W,
                                       const float * __restrict__ S_ptr,
                                       const float * __restrict__ x,
                                       float * __restrict__ y, int I, int O) {
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int o0 = warp_id * 4;
    if (o0 >= O) return;
    int ng = I >> 5;
    int n16 = I >> 4;
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    if (o0 + 3 < O) {
        const uint4 *w0 = reinterpret_cast<const uint4 *>(W + (size_t)o0 * I);
        const uint4 *w1 = w0 + n16, *w2 = w1 + n16, *w3 = w2 + n16;
        const float *s0 = S_ptr + (size_t)o0 * ng;
        const float *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int g = lane; g < n16; g += 32) {
            float4 x0 = __ldg(xv + g * 4);
            float4 x1 = __ldg(xv + g * 4 + 1);
            float4 x2 = __ldg(xv + g * 4 + 2);
            float4 x3 = __ldg(xv + g * 4 + 3);
            int sg = g >> 1;
            a0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3) * __ldcs(s0 + sg);
            a1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3) * __ldcs(s1 + sg);
            a2 += dot16_s8_f32(__ldcs(w2 + g), x0, x1, x2, x3) * __ldcs(s2 + sg);
            a3 += dot16_s8_f32(__ldcs(w3 + g), x0, x1, x2, x3) * __ldcs(s3 + sg);
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
        if (!lane) { y[o0] = a0; y[o0 + 1] = a1; y[o0 + 2] = a2; y[o0 + 3] = a3; }
    } else {
        for (int r = 0; r < 4 && o0 + r < O; r++) {
            const uint4 *wr = reinterpret_cast<const uint4 *>(W + (size_t)(o0 + r) * I);
            const float *sr = S_ptr + (size_t)(o0 + r) * ng;
            float a = 0.f;
            for (int g = lane; g < n16; g += 32) {
                float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
                float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
                a += dot16_s8_f32(__ldcs(wr + g), x0, x1, x2, x3) * __ldcs(sr + (g >> 1));
            }
            a = warp_sum(a);
            if (!lane) y[o0 + r] = a;
        }
    }
}

/* 2-row/warp BF16 or F32 GEMV for S=1 decode */
template<int MODE>
__global__ void q4_gemv_2row_kernel(const void * __restrict__ W_raw,
                                    const float * __restrict__ x,
                                    float * __restrict__ y, int I, int O) {
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int o0 = warp_id * 2;
    if (o0 >= O) return;
    int o1 = o0 + 1, has1 = (o1 < O);
    float a0 = 0.f, a1 = 0.f;
    if constexpr (MODE == 1) { /* BF16 */
        const __nv_bfloat16 *W = (const __nv_bfloat16 *)W_raw;
        const __nv_bfloat16 *w0 = W + (size_t)o0 * I;
        const __nv_bfloat16 *w1 = has1 ? (W + (size_t)o1 * I) : nullptr;
        if ((I & 7) == 0) {
            int n8 = I >> 3;
            const uint4 *w0v = reinterpret_cast<const uint4 *>(w0);
            const uint4 *w1v = reinterpret_cast<const uint4 *>(w1);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = lane; i < n8; i += 32) {
                float4 x0 = __ldg(xv + i * 2), x1 = __ldg(xv + i * 2 + 1);
                a0 += dot8_bf16_f32(__ldcs(w0v + i), x0, x1);
                if (has1) a1 += dot8_bf16_f32(__ldcs(w1v + i), x0, x1);
            }
        } else {
            for (int i = lane; i < I; i += 32) {
                float xv = __ldg(x + i);
                a0 += __bfloat162float(w0[i]) * xv;
                if (has1) a1 += __bfloat162float(w1[i]) * xv;
            }
        }
    } else { /* F32 */
        const float *W = (const float *)W_raw;
        const float *w0 = W + (size_t)o0 * I;
        const float *w1 = has1 ? (W + (size_t)o1 * I) : nullptr;
        if ((I & 3) == 0) {
            int n4 = I >> 2;
            const float4 *w0v = reinterpret_cast<const float4 *>(w0);
            const float4 *w1v = reinterpret_cast<const float4 *>(w1);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = lane; i < n4; i += 32) {
                float4 x0 = __ldg(xv + i), u0 = w0v[i];
                a0 += u0.x * x0.x + u0.y * x0.y + u0.z * x0.z + u0.w * x0.w;
                if (has1) {
                    float4 u1 = w1v[i];
                    a1 += u1.x * x0.x + u1.y * x0.y + u1.z * x0.z + u1.w * x0.w;
                }
            }
        } else {
            for (int i = lane; i < I; i += 32) {
                float xv = x[i];
                a0 += w0[i] * xv;
                if (has1) a1 += w1[i] * xv;
            }
        }
    }
    a0 = warp_sum(a0);
    if (has1) a1 = warp_sum(a1);
    if (!lane) { y[o0] = a0; if (has1) y[o1] = a1; }
}

/* General multi-row GEMM fallback (small S < 8 or F32 tiny oracle): 1 warp per (s, o) */
template<int MODE>
__global__ void q4_gemm_warp_kernel(const void * __restrict__ W_raw,
                                    const float * __restrict__ S_ptr,
                                    const float * __restrict__ x,
                                    float * __restrict__ y, int S, int I, int O) {
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int s = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (o >= O || s >= S) return;
    const float *xs = x + (size_t)s * I;
    float acc = 0.f;
    if constexpr (MODE == 2) {
        int ng = I >> 5, n16 = I >> 4;
        const uint4 *wv = reinterpret_cast<const uint4 *>((const int8_t *)W_raw + (size_t)o * I);
        const float *sr = S_ptr + (size_t)o * ng;
        const float4 *xv = reinterpret_cast<const float4 *>(xs);
        for (int g = lane; g < n16; g += 32) {
            float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
            float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
            acc += dot16_s8_f32(wv[g], x0, x1, x2, x3) * sr[g >> 1];
        }
    } else if constexpr (MODE == 1) {
        const __nv_bfloat16 *w = (const __nv_bfloat16 *)W_raw + (size_t)o * I;
        if ((I & 7) == 0) {
            int n8 = I >> 3;
            const uint4 *wv = reinterpret_cast<const uint4 *>(w);
            const float4 *xv = reinterpret_cast<const float4 *>(xs);
            for (int i = lane; i < n8; i += 32)
                acc += dot8_bf16_f32(__ldcs(wv + i), __ldg(xv + i * 2), __ldg(xv + i * 2 + 1));
        } else {
            for (int i = lane; i < I; i += 32) acc += __bfloat162float(w[i]) * xs[i];
        }
    } else {
        const float *w = (const float *)W_raw + (size_t)o * I;
        for (int i = lane; i < I; i += 32) acc += w[i] * xs[i];
    }
    acc = warp_sum(acc);
    if (!lane) y[(size_t)s * O + o] = acc;
}

/* Small-O Q8_0 WMMA Tensor Core GEMM (BM=16, BN=64, BK=128, 128 threads):
 * Maximizes grid blocks for small-O, large-I GEMMs (e.g. HC w_down 256x8192: 148 blocks, 64 K-steps).
 * When y_bf16 != nullptr, fuses silu(v * silu_scale) and writes BF16 directly (skipping F32 y). */
__global__ void q4_gemm_q8_tc_bm32_kernel(const int8_t * __restrict__ W,
                                          const float * __restrict__ S_ptr,
                                          const __nv_bfloat16 * __restrict__ xh,
                                          float * __restrict__ y,
                                          __nv_bfloat16 * __restrict__ y_bf16,
                                          float silu_scale, int S, int I, int O) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BM = 16, BN = 64, BK = 128, LD = 136;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5; /* 0..3 -> 1x4 warps of 16x16 */
    const int wn = wid * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.f);

    const int full_m = (m0 + BM <= S), full_n = (n0 + BN <= O), ng = I >> 5;
    auto unpack4_bf16 = [](uint32_t w, float sc, __nv_bfloat162 *dst) {
        dst[0] = __floats2bfloat162_rn((float)(int8_t)(w & 0xFF) * sc, (float)(int8_t)((w >> 8) & 0xFF) * sc);
        dst[1] = __floats2bfloat162_rn((float)(int8_t)((w >> 16) & 0xFF) * sc, (float)(int8_t)((w >> 24) & 0xFF) * sc);
    };

    uint4 va_cur[2], qw_cur[4];
    float sc_cur[4];
    auto load_k = [&](int k0, uint4 va_out[2], uint4 qw_out[4], float sc_out[4]) {
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            int q = tid + e * 128, r = q >> 4, c8 = (q & 15) << 3;
            va_out[e] = (full_m || m0 + r < S)
                ? *reinterpret_cast<const uint4 *>(xh + (size_t)(m0 + r) * I + k0 + c8)
                : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int q = tid + e * 128, r = q >> 3, c16 = (q & 7) << 4, gn = n0 + r;
            if (full_n || gn < O) {
                qw_out[e] = *reinterpret_cast<const uint4 *>(W + (size_t)gn * I + k0 + c16);
                sc_out[e] = S_ptr[(size_t)gn * ng + ((k0 + c16) >> 5)];
            } else {
                qw_out[e] = make_uint4(0, 0, 0, 0);
                sc_out[e] = 0.f;
            }
        }
    };

    if (I > 0) load_k(0, va_cur, qw_cur, sc_cur);
    for (int k0 = 0; k0 < I; k0 += BK) {
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            int q = tid + e * 128, r = q >> 4, c8 = (q & 15) << 3;
            *reinterpret_cast<uint4 *>(&smem.ab.sA[r][c8]) = va_cur[e];
        }
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int q = tid + e * 128, r = q >> 3, c16 = (q & 7) << 4;
            __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(&smem.ab.sB[r][c16]);
            unpack4_bf16(qw_cur[e].x, sc_cur[e], dst + 0);
            unpack4_bf16(qw_cur[e].y, sc_cur[e], dst + 2);
            unpack4_bf16(qw_cur[e].z, sc_cur[e], dst + 4);
            unpack4_bf16(qw_cur[e].w, sc_cur[e], dst + 6);
        }
        __syncthreads();
        uint4 va_nxt[2], qw_nxt[4];
        float sc_nxt[4];
        if (k0 + BK < I) load_k(k0 + BK, va_nxt, qw_nxt, sc_nxt);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
            wmma::load_matrix_sync(af, &smem.ab.sA[0][kk], LD);
            wmma::load_matrix_sync(bf, &smem.ab.sB[wn][kk], LD);
            wmma::mma_sync(acc, af, bf, acc);
        }
        __syncthreads();
        if (k0 + BK < I) {
            va_cur[0] = va_nxt[0]; va_cur[1] = va_nxt[1];
            #pragma unroll
            for (int e = 0; e < 4; e++) { qw_cur[e] = qw_nxt[e]; sc_cur[e] = sc_nxt[e]; }
        }
    }
    if (y_bf16) {
        wmma::store_matrix_sync(&smem.sC[0][wn], acc, BN, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += 128) {
            int r = idx >> 6, c = idx & 63;
            if (m0 + r < S && n0 + c < O)
                y_bf16[(size_t)(m0 + r) * O + n0 + c] = __float2bfloat16_rn(q4_silu(smem.sC[r][c] * silu_scale));
        }
    } else if (full_m && full_n) {
        wmma::store_matrix_sync(y + (size_t)m0 * O + n0 + wn, acc, O, wmma::mem_row_major);
    } else {
        wmma::store_matrix_sync(&smem.sC[0][wn], acc, BN, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += 128) {
            int r = idx >> 6, c = idx & 63;
            if (m0 + r < S && n0 + c < O) y[(size_t)(m0 + r) * O + n0 + c] = smem.sC[r][c];
        }
    }
#else
    (void)W; (void)S_ptr; (void)xh; (void)y; (void)y_bf16; (void)silu_scale; (void)S; (void)I; (void)O;
#endif
}

/* Small-O, large-S Q8_0 WMMA Tensor Core GEMM (BM=64, BN=32, BK=64, 128 threads, 13.8 KB smem):
 * For S >= 64 and small O (e.g. HC w_down O=256, I=8192): 4x fewer W loads & int8->bf16 unpacks than BM=16! */
__global__ void q4_gemm_q8_tc_bm64n32_kernel(const int8_t * __restrict__ W,
                                             const float * __restrict__ S_ptr,
                                             const __nv_bfloat16 * __restrict__ xh,
                                             float * __restrict__ y,
                                             __nv_bfloat16 * __restrict__ y_bf16,
                                             float silu_scale, int S, int I, int O) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BM = 64, BN = 32, BK = 64, LD = 72;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5; /* 0..3 -> 4 M-warps x 1 N-warp (16x32 each) */
    const int wm = wid * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.f); wmma::fill_fragment(acc1, 0.f);

    const int full_m = (m0 + BM <= S), full_n = (n0 + BN <= O), ng = I >> 5;
    auto unpack4_bf16 = [](uint32_t w, float sc, __nv_bfloat162 *dst) {
        dst[0] = __floats2bfloat162_rn((float)(int8_t)(w & 0xFF) * sc, (float)(int8_t)((w >> 8) & 0xFF) * sc);
        dst[1] = __floats2bfloat162_rn((float)(int8_t)((w >> 16) & 0xFF) * sc, (float)(int8_t)((w >> 24) & 0xFF) * sc);
    };

    const int br = tid >> 2, bc16 = (tid & 3) << 4, gn = n0 + br;
    auto load_k = [&](int k0, uint4 va_out[4], uint4 &qw_out, float &sc_out) {
        const int full_k = (k0 + BK <= I);
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int q = tid + e * 128, r = q >> 3, c8 = (q & 7) << 3;
            va_out[e] = ((full_m || m0 + r < S) && (full_k || k0 + c8 < I))
                ? *reinterpret_cast<const uint4 *>(xh + (size_t)(m0 + r) * I + k0 + c8)
                : make_uint4(0, 0, 0, 0);
        }
        if ((full_n || gn < O) && (full_k || k0 + bc16 < I)) {
            qw_out = *reinterpret_cast<const uint4 *>(W + (size_t)gn * I + k0 + bc16);
            sc_out = S_ptr[(size_t)gn * ng + ((k0 + bc16) >> 5)];
        } else {
            qw_out = make_uint4(0, 0, 0, 0);
            sc_out = 0.f;
        }
    };

    uint4 va_cur[4], qw_cur;
    float sc_cur;
    if (I > 0) load_k(0, va_cur, qw_cur, sc_cur);
    for (int k0 = 0; k0 < I; k0 += BK) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int q = tid + e * 128, r = q >> 3, c8 = (q & 7) << 3;
            *reinterpret_cast<uint4 *>(&smem.ab.sA[r][c8]) = va_cur[e];
        }
        __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(&smem.ab.sB[br][bc16]);
        unpack4_bf16(qw_cur.x, sc_cur, dst + 0);
        unpack4_bf16(qw_cur.y, sc_cur, dst + 2);
        unpack4_bf16(qw_cur.z, sc_cur, dst + 4);
        unpack4_bf16(qw_cur.w, sc_cur, dst + 6);
        __syncthreads();

        uint4 va_nxt[4], qw_nxt;
        float sc_nxt;
        if (k0 + BK < I) load_k(k0 + BK, va_nxt, qw_nxt, sc_nxt);

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf0, bf1;
            wmma::load_matrix_sync(af,  &smem.ab.sA[wm][kk], LD);
            wmma::load_matrix_sync(bf0, &smem.ab.sB[0][kk],  LD);
            wmma::load_matrix_sync(bf1, &smem.ab.sB[16][kk], LD);
            wmma::mma_sync(acc0, af, bf0, acc0);
            wmma::mma_sync(acc1, af, bf1, acc1);
        }
        __syncthreads();
        if (k0 + BK < I) {
            #pragma unroll
            for (int e = 0; e < 4; e++) va_cur[e] = va_nxt[e];
            qw_cur = qw_nxt; sc_cur = sc_nxt;
        }
    }
    if (y_bf16) {
        wmma::store_matrix_sync(&smem.sC[wm][0],  acc0, BN, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.sC[wm][16], acc1, BN, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            if (m0 + r < S && n0 + c < O)
                y_bf16[(size_t)(m0 + r) * O + n0 + c] = __float2bfloat16_rn(q4_silu(smem.sC[r][c] * silu_scale));
        }
    } else if (full_m && full_n) {
        wmma::store_matrix_sync(y + (size_t)(m0 + wm) * O + n0,      acc0, O, wmma::mem_row_major);
        wmma::store_matrix_sync(y + (size_t)(m0 + wm) * O + n0 + 16, acc1, O, wmma::mem_row_major);
    } else {
        wmma::store_matrix_sync(&smem.sC[wm][0],  acc0, BN, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.sC[wm][16], acc1, BN, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            if (m0 + r < S && n0 + c < O) y[(size_t)(m0 + r) * O + n0 + c] = smem.sC[r][c];
        }
    }
#else
    (void)W; (void)S_ptr; (void)xh; (void)y; (void)y_bf16; (void)silu_scale; (void)S; (void)I; (void)O;
#endif
}

/* Fused prefill HC w_up (Q8_0 WMMA, BM=64, BN=64, BK=64, 256 threads, 2-stage prefetch) + sigmoid * xh mix:
 * 2x fewer W_up reads & int8->bf16 unpacks than BM=32, vectorized uint2 xh loads and float4 mixed stores! */
__global__ void q4_hc_up_mix_prefill_q8_tc_kernel(const int8_t * __restrict__ W,
                                                  const float * __restrict__ S_ptr,
                                                  const __nv_bfloat16 * __restrict__ dnh,
                                                  const __nv_bfloat16 * __restrict__ xh,
                                                  float * __restrict__ mixed,
                                                  int S, int hc, int D, int lr) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;
    __shared__ float sM[BM][BN];
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5; /* 0..7 -> 4x2 warps of 16x32 */
    const int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;
    const int full_m = (m0 + BM <= S), full_n = (n0 + BN <= D);
    const int ng = lr >> 5, hcD = hc * D;

    auto unpack4_bf16 = [](uint32_t w, float sc, __nv_bfloat162 *dst) {
        dst[0] = __floats2bfloat162_rn((float)(int8_t)(w & 0xFF) * sc, (float)(int8_t)((w >> 8) & 0xFF) * sc);
        dst[1] = __floats2bfloat162_rn((float)(int8_t)((w >> 16) & 0xFF) * sc, (float)(int8_t)((w >> 24) & 0xFF) * sc);
    };

    for (int idx4 = tid; idx4 < (BM * BN) / 4; idx4 += 256)
        *reinterpret_cast<float4 *>(&sM[idx4 >> 4][(idx4 & 15) << 2]) = make_float4(0.f, 0.f, 0.f, 0.f);

    const int br = tid >> 2, bc16 = (tid & 3) << 4;

    for (int g = 0; g < hc; g++) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.f); wmma::fill_fragment(acc1, 0.f);
        const int gn = g * D + n0 + br;

        auto load_k = [&](int k0, uint4 va_out[2], uint4 &qw_out, float &sc_out) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                int q = tid + e * 256, r = q >> 3, c8 = (q & 7) << 3;
                va_out[e] = (full_m || m0 + r < S)
                    ? *reinterpret_cast<const uint4 *>(dnh + (size_t)(m0 + r) * lr + k0 + c8)
                    : make_uint4(0, 0, 0, 0);
            }
            if (full_n || n0 + br < D) {
                qw_out = *reinterpret_cast<const uint4 *>(W + (size_t)gn * lr + k0 + bc16);
                sc_out = S_ptr[(size_t)gn * ng + ((k0 + bc16) >> 5)];
            } else {
                qw_out = make_uint4(0, 0, 0, 0);
                sc_out = 0.f;
            }
        };

        uint4 va_cur[2], qw_cur;
        float sc_cur;
        if (lr > 0) load_k(0, va_cur, qw_cur, sc_cur);

        for (int k0 = 0; k0 < lr; k0 += BK) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                int q = tid + e * 256, r = q >> 3, c8 = (q & 7) << 3;
                *reinterpret_cast<uint4 *>(&smem.ab.sA[r][c8]) = va_cur[e];
            }
            __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(&smem.ab.sB[br][bc16]);
            unpack4_bf16(qw_cur.x, sc_cur, dst + 0);
            unpack4_bf16(qw_cur.y, sc_cur, dst + 2);
            unpack4_bf16(qw_cur.z, sc_cur, dst + 4);
            unpack4_bf16(qw_cur.w, sc_cur, dst + 6);
            __syncthreads();

            uint4 va_nxt[2], qw_nxt;
            float sc_nxt;
            if (k0 + BK < lr) load_k(k0 + BK, va_nxt, qw_nxt, sc_nxt);

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf0, bf1;
                wmma::load_matrix_sync(af,  &smem.ab.sA[wm][kk], LD);
                wmma::load_matrix_sync(bf0, &smem.ab.sB[wn][kk], LD);
                wmma::load_matrix_sync(bf1, &smem.ab.sB[wn + 16][kk], LD);
                wmma::mma_sync(acc0, af, bf0, acc0);
                wmma::mma_sync(acc1, af, bf1, acc1);
            }
            __syncthreads();
            if (k0 + BK < lr) {
                va_cur[0] = va_nxt[0]; va_cur[1] = va_nxt[1];
                qw_cur = qw_nxt; sc_cur = sc_nxt;
            }
        }
        wmma::store_matrix_sync(&smem.sC[wm][wn],      acc0, BN, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.sC[wm][wn + 16], acc1, BN, wmma::mem_row_major);
        __syncthreads();
        for (int idx4 = tid; idx4 < (BM * BN) / 4; idx4 += 256) {
            int r = idx4 >> 4, c4 = (idx4 & 15) << 2;
            if ((full_m || m0 + r < S) && (full_n || n0 + c4 < D)) {
                uint2 xh4 = *reinterpret_cast<const uint2 *>(xh + (size_t)(m0 + r) * hcD + (size_t)g * D + n0 + c4);
                __nv_bfloat162 h0, h1;
                memcpy(&h0, &xh4.x, 4); memcpy(&h1, &xh4.y, 4);
                float2 f0 = __bfloat1622float2(h0), f1 = __bfloat1622float2(h1);
                float4 cv = *reinterpret_cast<const float4 *>(&smem.sC[r][c4]);
                float4 mv = *reinterpret_cast<const float4 *>(&sM[r][c4]);
                *reinterpret_cast<float4 *>(&sM[r][c4]) = make_float4(
                    mv.x + q4_sig(cv.x) * f0.x, mv.y + q4_sig(cv.y) * f0.y,
                    mv.z + q4_sig(cv.z) * f1.x, mv.w + q4_sig(cv.w) * f1.y);
            }
        }
        __syncthreads();
    }
    float inv_hc = 1.f / (float)hc;
    for (int idx4 = tid; idx4 < (BM * BN) / 4; idx4 += 256) {
        int r = idx4 >> 4, c4 = (idx4 & 15) << 2;
        if ((full_m || m0 + r < S) && (full_n || n0 + c4 < D)) {
            float4 mv = *reinterpret_cast<const float4 *>(&sM[r][c4]);
            *reinterpret_cast<float4 *>(mixed + (size_t)(m0 + r) * D + n0 + c4) = make_float4(
                mv.x * inv_hc, mv.y * inv_hc, mv.z * inv_hc, mv.w * inv_hc);
        }
    }
#else
    (void)W; (void)S_ptr; (void)dnh; (void)xh; (void)mixed; (void)S; (void)hc; (void)D; (void)lr;
#endif
}

/* Fused prefill linear-attention w_b + w_a + gdn_ab (BF16 weights, nv=32):
 * Loads xh[s, D] BF16 once into shared memory per block (8 warps = 8 output heads),
 * computes both b_h and a_h, and writes gg = -exp(A_log)*softplus(a + dt_bias), bt = sigmoid(b). */
__global__ void q4_lin_ab_prefill_bf16_kernel(const __nv_bfloat16 * __restrict__ Wb,
                                              const __nv_bfloat16 * __restrict__ Wa,
                                              const __nv_bfloat16 * __restrict__ xh,
                                              const float * __restrict__ A_log,
                                              const float * __restrict__ dt_bias,
                                              float * __restrict__ gg,
                                              float * __restrict__ bt,
                                              int S, int D, int nv) {
    int s = blockIdx.y;
    int h0 = blockIdx.x * 8;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int h = h0 + wid;
    int n8 = D >> 3;
    extern __shared__ uint4 sx8[];
    const uint4 *xv = reinterpret_cast<const uint4 *>(xh + (size_t)s * D);
    for (int i = tid; i < n8; i += blockDim.x) sx8[i] = xv[i];
    __syncthreads();
    if (h >= nv) return;
    const uint4 *wbv = reinterpret_cast<const uint4 *>(Wb + (size_t)h * D);
    const uint4 *wav = reinterpret_cast<const uint4 *>(Wa + (size_t)h * D);
    float acc_b = 0.f, acc_a = 0.f;
    for (int i = lane; i < n8; i += 32) {
        uint4 x8 = sx8[i];
        __nv_bfloat162 x0, x1, x2, x3;
        memcpy(&x0, &x8.x, 4); memcpy(&x1, &x8.y, 4); memcpy(&x2, &x8.z, 4); memcpy(&x3, &x8.w, 4);
        float2 f0 = __bfloat1622float2(x0), f1 = __bfloat1622float2(x1);
        float2 f2 = __bfloat1622float2(x2), f3 = __bfloat1622float2(x3);
        float4 xa = {f0.x, f0.y, f1.x, f1.y}, xb = {f2.x, f2.y, f3.x, f3.y};
        acc_b += dot8_bf16_f32(wbv[i], xa, xb);
        acc_a += dot8_bf16_f32(wav[i], xa, xb);
    }
    acc_b = warp_sum(acc_b);
    acc_a = warp_sum(acc_a);
    if (!lane) {
        float x = acc_a + dt_bias[h];
        float sp = x > 20.f ? x : log1pf(expf(x));
        gg[(size_t)s * nv + h] = -expf(A_log[h]) * sp;
        bt[(size_t)s * nv + h] = q4_sig(acc_b);
    }
}

/* Fused prefill HC w_inj (BF16, hc <= 8 rows): reads xh[s, hcD] BF16 ONCE across all hc rows
 * (8x less HBM traffic than 4-warp F32 GEMM) and fuses 2*sigmoid(dot * inv_hc). */
__global__ void q4_hc_inj_prefill_bf16_kernel(const __nv_bfloat16 * __restrict__ Wi,
                                              const __nv_bfloat16 * __restrict__ xh,
                                              float * __restrict__ inj,
                                              int S, int hcD, int hc, float inv_hc) {
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n8 = hcD >> 3;
    const uint4 *xv = reinterpret_cast<const uint4 *>(xh + (size_t)s * hcD);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = tid; i < n8; i += blockDim.x) {
        uint4 x8 = xv[i];
        __nv_bfloat162 x0, x1, x2, x3;
        memcpy(&x0, &x8.x, 4); memcpy(&x1, &x8.y, 4); memcpy(&x2, &x8.z, 4); memcpy(&x3, &x8.w, 4);
        float2 f0 = __bfloat1622float2(x0), f1 = __bfloat1622float2(x1);
        float2 f2 = __bfloat1622float2(x2), f3 = __bfloat1622float2(x3);
        float4 xa = {f0.x, f0.y, f1.x, f1.y}, xb = {f2.x, f2.y, f3.x, f3.y};
        for (int g = 0; g < hc; g++) {
            uint4 w8 = reinterpret_cast<const uint4 *>(Wi + (size_t)g * hcD)[i];
            acc[g] += dot8_bf16_f32(w8, xa, xb);
        }
    }
    __shared__ float sm[8][8];
    for (int g = 0; g < hc; g++) {
        float v = warp_sum(acc[g]);
        if (!lane) sm[g][wid] = v;
    }
    __syncthreads();
    if (wid == 0 && lane < hc) {
        float tot = 0.f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; w++) tot += sm[lane][w];
        inj[(size_t)s * hc + lane] = 2.f * q4_sig(tot * inv_hc);
    }
}

/* WMMA BF16 Tensor Core GEMM for Q8_0 weights (64x64x64 tile, 256 threads = 8 warps, sm_80+)
 * Lean 2-stage register prefetch (only va[2], qw, sc -> ~56 regs, 4 blocks/SM = 1024 thr/SM!). */
__global__ void q4_gemm_q8_tc_kernel(const int8_t * __restrict__ W,
                                     const float * __restrict__ S_ptr,
                                     const __nv_bfloat16 * __restrict__ xh,
                                     float * __restrict__ y, int S, int I, int O) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5; /* 0..7 -> 4 M-warps x 2 N-warps (16x32 each) */
    const int wm = (wid >> 1) * 16, wn = (wid & 1) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.f); wmma::fill_fragment(acc1, 0.f);

    const int full_m = (m0 + BM <= S), full_n = (n0 + BN <= O), ng = I >> 5;
    auto unpack4_bf16 = [](uint32_t w, float sc, __nv_bfloat162 *dst) {
        dst[0] = __floats2bfloat162_rn((float)(int8_t)(w & 0xFF) * sc, (float)(int8_t)((w >> 8) & 0xFF) * sc);
        dst[1] = __floats2bfloat162_rn((float)(int8_t)((w >> 16) & 0xFF) * sc, (float)(int8_t)((w >> 24) & 0xFF) * sc);
    };

    const int br = tid >> 2, bc16 = (tid & 3) << 4, gn = n0 + br;
    auto load_k = [&](int k0, uint4 va_out[2], uint4 &qw_out, float &sc_out) {
        const int full_k = (k0 + BK <= I);
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            int q = tid + e * 256, r = q >> 3, c8 = (q & 7) << 3;
            va_out[e] = ((full_m || m0 + r < S) && (full_k || k0 + c8 < I))
                ? *reinterpret_cast<const uint4 *>(xh + (size_t)(m0 + r) * I + k0 + c8)
                : make_uint4(0, 0, 0, 0);
        }
        if ((full_n || gn < O) && (full_k || k0 + bc16 < I)) {
            qw_out = *reinterpret_cast<const uint4 *>(W + (size_t)gn * I + k0 + bc16);
            sc_out = S_ptr[(size_t)gn * ng + ((k0 + bc16) >> 5)];
        } else {
            qw_out = make_uint4(0, 0, 0, 0);
            sc_out = 0.f;
        }
    };

    uint4 va_cur[2], qw_cur;
    float sc_cur;
    if (I > 0) load_k(0, va_cur, qw_cur, sc_cur);
    for (int k0 = 0; k0 < I; k0 += BK) {
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            int q = tid + e * 256, r = q >> 3, c8 = (q & 7) << 3;
            *reinterpret_cast<uint4 *>(&smem.ab.sA[r][c8]) = va_cur[e];
        }
        __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(&smem.ab.sB[br][bc16]);
        unpack4_bf16(qw_cur.x, sc_cur, dst + 0);
        unpack4_bf16(qw_cur.y, sc_cur, dst + 2);
        unpack4_bf16(qw_cur.z, sc_cur, dst + 4);
        unpack4_bf16(qw_cur.w, sc_cur, dst + 6);
        __syncthreads();
        uint4 va_nxt[2], qw_nxt;
        float sc_nxt;
        if (k0 + BK < I) load_k(k0 + BK, va_nxt, qw_nxt, sc_nxt);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf0, bf1;
            wmma::load_matrix_sync(af,  &smem.ab.sA[wm][kk], LD);
            wmma::load_matrix_sync(bf0, &smem.ab.sB[wn][kk], LD);
            wmma::load_matrix_sync(bf1, &smem.ab.sB[wn + 16][kk], LD);
            wmma::mma_sync(acc0, af, bf0, acc0);
            wmma::mma_sync(acc1, af, bf1, acc1);
        }
        __syncthreads();
        if (k0 + BK < I) {
            va_cur[0] = va_nxt[0]; va_cur[1] = va_nxt[1];
            qw_cur = qw_nxt; sc_cur = sc_nxt;
        }
    }
    if (full_m && full_n) {
        wmma::store_matrix_sync(y + (size_t)(m0 + wm) * O + n0 + wn,      acc0, O, wmma::mem_row_major);
        wmma::store_matrix_sync(y + (size_t)(m0 + wm) * O + n0 + wn + 16, acc1, O, wmma::mem_row_major);
    } else {
        wmma::store_matrix_sync(&smem.sC[wm][wn],      acc0, BN, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.sC[wm][wn + 16], acc1, BN, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            if (m0 + r < S && n0 + c < O) y[(size_t)(m0 + r) * O + n0 + c] = smem.sC[r][c];
        }
    }
#else
    (void)W; (void)S_ptr; (void)xh; (void)y; (void)S; (void)I; (void)O;
#endif
}

/* WMMA BF16 Tensor Core GEMM for BF16 weights (64x64x32 tile, 128 threads, sm_80+) */
__global__ void q4_gemm_bf16_tc_kernel(const __nv_bfloat16 * __restrict__ W,
                                       const __nv_bfloat16 * __restrict__ xh,
                                       float * __restrict__ y, int S, int I, int O) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5;
    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.f);

    const int aligned8 = ((I & 7) == 0), full_m = (m0 + BM <= S), full_n = (n0 + BN <= O);
    const __nv_bfloat16 z_bf16 = __float2bfloat16_rn(0.f);

    for (int k0 = 0; k0 < I; k0 += BK) {
        const int full_k = (k0 + BK <= I);
        if (aligned8 && full_k) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                int q = tid + e * 128, r = q >> 2, c8 = (q & 3) << 3;
                uint4 va = (full_m || m0 + r < S)
                    ? *reinterpret_cast<const uint4 *>(xh + (size_t)(m0 + r) * I + k0 + c8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&smem.ab.sA[r][c8]) = va;
                uint4 vb = (full_n || n0 + r < O)
                    ? *reinterpret_cast<const uint4 *>(W + (size_t)(n0 + r) * I + k0 + c8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&smem.ab.sB[r][c8]) = vb;
            }
        } else {
            for (int e = 0; e < 16; e++) {
                int idx = tid + e * 128, r = idx >> 5, c = idx & 31;
                smem.ab.sA[r][c] = (m0 + r < S && k0 + c < I) ? xh[(size_t)(m0 + r) * I + k0 + c] : z_bf16;
                smem.ab.sB[r][c] = (n0 + r < O && k0 + c < I) ? W[(size_t)(n0 + r) * I + k0 + c] : z_bf16;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf[2];
            wmma::load_matrix_sync(af[0], &smem.ab.sA[wm][kk], LD);
            wmma::load_matrix_sync(af[1], &smem.ab.sA[wm + 16][kk], LD);
            wmma::load_matrix_sync(bf[0], &smem.ab.sB[wn][kk], LD);
            wmma::load_matrix_sync(bf[1], &smem.ab.sB[wn + 16][kk], LD);
            wmma::mma_sync(acc[0][0], af[0], bf[0], acc[0][0]);
            wmma::mma_sync(acc[0][1], af[0], bf[1], acc[0][1]);
            wmma::mma_sync(acc[1][0], af[1], bf[0], acc[1][0]);
            wmma::mma_sync(acc[1][1], af[1], bf[1], acc[1][1]);
        }
        __syncthreads();
    }
    if (full_m && full_n) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++)
                wmma::store_matrix_sync(y + (size_t)(m0 + wm + i * 16) * O + n0 + wn + j * 16,
                                        acc[i][j], O, wmma::mem_row_major);
    } else {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++)
                wmma::store_matrix_sync(&smem.sC[wm + i * 16][wn + j * 16], acc[i][j], BN, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < BM * BN; idx += 128) {
            int r = idx >> 6, c = idx & 63;
            if (m0 + r < S && n0 + c < O) y[(size_t)(m0 + r) * O + n0 + c] = smem.sC[r][c];
        }
    }
#else
    (void)W; (void)xh; (void)y; (void)S; (void)I; (void)O;
#endif
}

/* Fused S=1 HC w_down (Q8_0, lr rows) + w_inj (BF16, hc rows) in ONE launch!
 * Blocks 0..lr-1 compute dn[o] = silu((W_down[o] . hn) * inv_hc).
 * Blocks lr..lr+hc-1 compute inj[g] = 2 * sigmoid((W_inj[g] . hn) * inv_hc). */
__global__ void q4_hc_down_inj_s1_q8_kernel(const int8_t * __restrict__ Wd,
                                            const float * __restrict__ Sd,
                                            const __nv_bfloat16 * __restrict__ Wi,
                                            const float * __restrict__ hn,
                                            float * __restrict__ dn,
                                            float * __restrict__ inj,
                                            int hcD, int lr, int hc, float inv_hc) {
    int b = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ float sm[8];
    const float4 *xv = reinterpret_cast<const float4 *>(hn);
    float acc = 0.f;
    if (b < lr) {
        int ng = hcD >> 5, n16 = hcD >> 4;
        const uint4 *wr = reinterpret_cast<const uint4 *>(Wd + (size_t)b * hcD);
        const float *sr = Sd + (size_t)b * ng;
        for (int g = tid; g < n16; g += blockDim.x) {
            float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
            float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
            acc += dot16_s8_f32(__ldcs(wr + g), x0, x1, x2, x3) * __ldcs(sr + (g >> 1));
        }
        acc = warp_sum(acc);
        if (!lane) sm[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
            if (!lane) dn[b] = q4_silu(tot * inv_hc);
        }
    } else if (Wi && inj) {
        int g = b - lr;
        if (g >= hc) return;
        int n8 = hcD >> 3;
        const uint4 *wv = reinterpret_cast<const uint4 *>(Wi + (size_t)g * hcD);
        for (int i = tid; i < n8; i += blockDim.x)
            acc += dot8_bf16_f32(__ldcs(wv + i), __ldg(xv + i * 2), __ldg(xv + i * 2 + 1));
        acc = warp_sum(acc);
        if (!lane) sm[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
            if (!lane) inj[g] = 2.f * q4_sig(tot * inv_hc);
        }
    }
}

/* Fused S=1 Linear-Attention 4-projection kernel: w_qkv (Q8) + w_z (Q8) + w_b (BF16) + w_a (BF16)
 * in ONE launch so all 4 projections run concurrently with zero under-occupancy! */
__global__ void q4_linattn_proj4_s1_kernel(const int8_t * __restrict__ W_qkv, const float * __restrict__ S_qkv,
                                           const int8_t * __restrict__ W_z,   const float * __restrict__ S_z,
                                           const __nv_bfloat16 * __restrict__ W_b,
                                           const __nv_bfloat16 * __restrict__ W_a,
                                           const float * __restrict__ x,
                                           float * __restrict__ out_qkv, float * __restrict__ out_z,
                                           float * __restrict__ out_b,   float * __restrict__ out_a,
                                           int D, int cd, int vdim, int nv,
                                           int b_z, int b_b, int b_a) {
    int blk = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int ng = D >> 5, n16 = D >> 4;
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    if (blk < b_z) {
        int o0 = (blk * 4 + wid) * 4;
        if (o0 >= cd) return;
        const uint4 *w0 = reinterpret_cast<const uint4 *>(W_qkv + (size_t)o0 * D);
        const uint4 *w1 = w0 + n16, *w2 = w1 + n16, *w3 = w2 + n16;
        const float *s0 = S_qkv + (size_t)o0 * ng;
        const float *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int g = lane; g < n16; g += 32) {
            float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
            float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
            int sg = g >> 1;
            a0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3) * __ldcs(s0 + sg);
            a1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3) * __ldcs(s1 + sg);
            a2 += dot16_s8_f32(__ldcs(w2 + g), x0, x1, x2, x3) * __ldcs(s2 + sg);
            a3 += dot16_s8_f32(__ldcs(w3 + g), x0, x1, x2, x3) * __ldcs(s3 + sg);
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
        if (!lane) { out_qkv[o0] = a0; out_qkv[o0 + 1] = a1; out_qkv[o0 + 2] = a2; out_qkv[o0 + 3] = a3; }
    } else if (blk < b_b) {
        int o0 = ((blk - b_z) * 4 + wid) * 4;
        if (o0 >= vdim) return;
        const uint4 *w0 = reinterpret_cast<const uint4 *>(W_z + (size_t)o0 * D);
        const uint4 *w1 = w0 + n16, *w2 = w1 + n16, *w3 = w2 + n16;
        const float *s0 = S_z + (size_t)o0 * ng;
        const float *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int g = lane; g < n16; g += 32) {
            float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
            float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
            int sg = g >> 1;
            a0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3) * __ldcs(s0 + sg);
            a1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3) * __ldcs(s1 + sg);
            a2 += dot16_s8_f32(__ldcs(w2 + g), x0, x1, x2, x3) * __ldcs(s2 + sg);
            a3 += dot16_s8_f32(__ldcs(w3 + g), x0, x1, x2, x3) * __ldcs(s3 + sg);
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
        if (!lane) { out_z[o0] = a0; out_z[o0 + 1] = a1; out_z[o0 + 2] = a2; out_z[o0 + 3] = a3; }
    } else {
        int is_a = (blk >= b_a);
        int o = is_a ? ((blk - b_a) * 4 + wid) : ((blk - b_b) * 4 + wid);
        if (o >= nv) return;
        const __nv_bfloat16 *W = is_a ? W_a : W_b;
        float *out = is_a ? out_a : out_b;
        int n8 = D >> 3;
        const uint4 *wv = reinterpret_cast<const uint4 *>(W + (size_t)o * D);
        float a = 0.f;
        for (int i = lane; i < n8; i += 32)
            a += dot8_bf16_f32(__ldcs(wv + i), __ldg(xv + i * 2), __ldg(xv + i * 2 + 1));
        a = warp_sum(a);
        if (!lane) out[o] = a;
    }
}

/* Fused S=1 Full Attention 4-projection kernel: wq (Q8) + wk (Q8) + wv (Q8) + w_idx_qk (Q8)
 * in ONE launch so all 4 projections share L1/L2 reads of x[D] with zero under-occupancy! */
__global__ void q4_attn_proj4_s1_kernel(const int8_t * __restrict__ Wq, const float * __restrict__ Sq,
                                        const int8_t * __restrict__ Wk, const float * __restrict__ Sk,
                                        const int8_t * __restrict__ Wv, const float * __restrict__ Sv,
                                        const int8_t * __restrict__ Wi, const float * __restrict__ Si,
                                        const float * __restrict__ x,
                                        float * __restrict__ out_q, float * __restrict__ out_k,
                                        float * __restrict__ out_v, float * __restrict__ out_i,
                                        int D, int qw, int kvw, int idx_w,
                                        int b_k, int b_v, int b_i) {
    int blk = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int ng = D >> 5, n16 = D >> 4;
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    const int8_t *W;
    const float *S_ptr;
    float *out;
    int o0, O;
    if (blk < b_k) {
        W = Wq; S_ptr = Sq; out = out_q; O = qw; o0 = (blk * 4 + wid) * 4;
    } else if (blk < b_v) {
        W = Wk; S_ptr = Sk; out = out_k; O = kvw; o0 = ((blk - b_k) * 4 + wid) * 4;
    } else if (blk < b_i) {
        W = Wv; S_ptr = Sv; out = out_v; O = kvw; o0 = ((blk - b_v) * 4 + wid) * 4;
    } else {
        W = Wi; S_ptr = Si; out = out_i; O = idx_w; o0 = ((blk - b_i) * 4 + wid) * 4;
    }
    if (o0 >= O) return;
    const uint4 *w0 = reinterpret_cast<const uint4 *>(W + (size_t)o0 * D);
    const uint4 *w1 = w0 + n16, *w2 = w1 + n16, *w3 = w2 + n16;
    const float *s0 = S_ptr + (size_t)o0 * ng;
    const float *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int g = lane; g < n16; g += 32) {
        float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
        float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
        int sg = g >> 1;
        a0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3) * __ldcs(s0 + sg);
        a1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3) * __ldcs(s1 + sg);
        a2 += dot16_s8_f32(__ldcs(w2 + g), x0, x1, x2, x3) * __ldcs(s2 + sg);
        a3 += dot16_s8_f32(__ldcs(w3 + g), x0, x1, x2, x3) * __ldcs(s3 + sg);
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (!lane) { out[o0] = a0; out[o0 + 1] = a1; out[o0 + 2] = a2; out[o0 + 3] = a3; }
}

/* Fused S=1 Shared Expert Launch 1: sg (Q8) + su (Q8) + silu(g)*u + sgate dot in ONE launch! */
__global__ void q4_shared_gu_silu_s1_q8_kernel(const int8_t * __restrict__ Wg, const float * __restrict__ Sg,
                                               const int8_t * __restrict__ Wu, const float * __restrict__ Su,
                                               const float * __restrict__ sgate,
                                               const float * __restrict__ x,
                                               float * __restrict__ glu, float * __restrict__ gv_out,
                                               int D, int SI) {
    int blk = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    if (blk == SI) {
        /* Last block computes sigmoid(sgate . x) */
        int n4 = D >> 2;
        const float4 *wv = reinterpret_cast<const float4 *>(sgate);
        float a = 0.f;
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 u = wv[i], v = __ldg(xv + i);
            a += u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w;
        }
        a = warp_sum(a);
        __shared__ float sm[4];
        if (!lane) sm[wid] = a;
        __syncthreads();
        if (wid == 0) {
            float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
            if (!lane) gv_out[0] = q4_sig(tot);
        }
        return;
    }
    int o = blk;
    int ng = D >> 5, n16 = D >> 4;
    const uint4 *wg = reinterpret_cast<const uint4 *>(Wg + (size_t)o * D);
    const uint4 *wu = reinterpret_cast<const uint4 *>(Wu + (size_t)o * D);
    const float *sg = Sg + (size_t)o * ng;
    const float *su = Su + (size_t)o * ng;
    float ag = 0.f, au = 0.f;
    for (int g = tid; g < n16; g += blockDim.x) {
        float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
        float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
        int sidx = g >> 1;
        ag += dot16_s8_f32(__ldcs(wg + g), x0, x1, x2, x3) * __ldcs(sg + sidx);
        au += dot16_s8_f32(__ldcs(wu + g), x0, x1, x2, x3) * __ldcs(su + sidx);
    }
    ag = warp_sum(ag); au = warp_sum(au);
    __shared__ float smg[4], smu[4];
    if (!lane) { smg[wid] = ag; smu[wid] = au; }
    __syncthreads();
    if (wid == 0) {
        float tg = warp_sum((lane < (blockDim.x >> 5)) ? smg[lane] : 0.f);
        float tu = warp_sum((lane < (blockDim.x >> 5)) ? smu[lane] : 0.f);
        if (!lane) glu[o] = q4_silu(tg) * tu;
    }
}

/* Fused S=1 Shared Expert Launch 2: mo[o] += gv[0] * (W_sd[o] . glu) */
__global__ void q4_shared_dn_add_s1_q8_kernel(const int8_t * __restrict__ Wd, const float * __restrict__ Sd,
                                              const float * __restrict__ glu, const float * __restrict__ gv,
                                              float * __restrict__ mo, int SI, int D) {
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int o0 = warp_id * 4;
    if (o0 >= D) return;
    int ng = SI >> 5, n16 = SI >> 4;
    const float4 *xv = reinterpret_cast<const float4 *>(glu);
    const uint4 *w0 = reinterpret_cast<const uint4 *>(Wd + (size_t)o0 * SI);
    const uint4 *w1 = w0 + n16, *w2 = w1 + n16, *w3 = w2 + n16;
    const float *s0 = Sd + (size_t)o0 * ng;
    const float *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int g = lane; g < n16; g += 32) {
        float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
        float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
        int sg = g >> 1;
        a0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3) * __ldcs(s0 + sg);
        a1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3) * __ldcs(s1 + sg);
        a2 += dot16_s8_f32(__ldcs(w2 + g), x0, x1, x2, x3) * __ldcs(s2 + sg);
        a3 += dot16_s8_f32(__ldcs(w3 + g), x0, x1, x2, x3) * __ldcs(s3 + sg);
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (!lane) {
        float gval = gv[0];
        mo[o0] += gval * a0; mo[o0 + 1] += gval * a1; mo[o0 + 2] += gval * a2; mo[o0 + 3] += gval * a3;
    }
}

/* ---------------- Hyper-Connections & PLE kernels ---------------- */
__global__ void q4_replicate_hc_kernel(float * __restrict__ hyper, const float * __restrict__ emb,
                                       int S, int hc, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * hc * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    int s = (int)(idx / ((size_t)hc * D));
    hyper[idx] = emb[(size_t)s * D + d];
}

__global__ void q4_group_rmsnorm_kernel(float * __restrict__ out, __nv_bfloat16 * __restrict__ out_bf16,
                                        const float * __restrict__ in,
                                        const float * __restrict__ w, int S, int hc, int D, float eps) {
    int s = blockIdx.x, g = blockIdx.y;
    const float *xs = in + ((size_t)s * hc + g) * D;
    float *os = out ? (out + ((size_t)s * hc + g) * D) : nullptr;
    __nv_bfloat16 *ob = out_bf16 ? (out_bf16 + ((size_t)s * hc + g) * D) : nullptr;
    const float *wg = w + (size_t)g * D;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ float sm[8];
    if ((D & 3) == 0 && D <= 4096 && blockDim.x == 256) {
        int n4 = D >> 2;
        const float4 *xv = reinterpret_cast<const float4 *>(xs);
        const float4 *wv = reinterpret_cast<const float4 *>(wg);
        float4 *ov = reinterpret_cast<float4 *>(os);
        uint2 *obv = reinterpret_cast<uint2 *>(ob);
        float4 r[4];
        float ss = 0.f;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int i = tid + u * 256;
            if (i < n4) {
                float4 v = xv[i];
                r[u] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        ss = warp_sum(ss);
        if (!lane) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float t = warp_sum((lane < 8) ? sm[lane] : 0.f);
            if (!lane) sm[0] = rsqrtf(t / (float)D + eps);
        }
        __syncthreads();
        float inv = sm[0];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int i = tid + u * 256;
            if (i < n4) {
                float4 gw = __ldg(wv + i);
                float4 y = { r[u].x * inv * gw.x, r[u].y * inv * gw.y, r[u].z * inv * gw.z, r[u].w * inv * gw.w };
                if (ov) ov[i] = y;
                if (obv) {
                    __nv_bfloat162 a = __floats2bfloat162_rn(y.x, y.y);
                    __nv_bfloat162 b = __floats2bfloat162_rn(y.z, y.w);
                    uint2 q; memcpy(&q.x, &a, 4); memcpy(&q.y, &b, 4);
                    obv[i] = q;
                }
            }
        }
        return;
    }
    float ss = 0.f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = xs[d];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (!lane) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
        if (!lane) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int d = tid; d < D; d += blockDim.x) {
        float y = xs[d] * inv * wg[d];
        if (os) os[d] = y;
        if (ob) ob[d] = __float2bfloat16_rn(y);
    }
}

__global__ void q4_scale_silu_kernel(float * __restrict__ x, float scale, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = q4_silu(x[i] * scale);
}

__global__ void q4_hc_mix_kernel(float * __restrict__ mixed, const float * __restrict__ up,
                                 const float * __restrict__ hn, int S, int hc, int D) {
    if ((D & 3) == 0) {
        int n4 = D >> 2;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (size_t)S * n4) return;
        int s = (int)(idx / n4), d4 = (int)(idx % n4);
        const float4 *up4 = reinterpret_cast<const float4 *>(up);
        const float4 *hn4 = reinterpret_cast<const float4 *>(hn);
        float4 acc = {0.f, 0.f, 0.f, 0.f};
        for (int g = 0; g < hc; g++) {
            size_t o = ((size_t)s * hc + g) * n4 + d4;
            float4 u = up4[o], h = hn4[o];
            acc.x += q4_sig(u.x) * h.x; acc.y += q4_sig(u.y) * h.y;
            acc.z += q4_sig(u.z) * h.z; acc.w += q4_sig(u.w) * h.w;
        }
        float inv = 1.f / (float)hc;
        reinterpret_cast<float4 *>(mixed)[idx] = { acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv };
        return;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)S * D) return;
    int s = (int)(idx / D), d = (int)(idx % D);
    float acc = 0.f;
    for (int g = 0; g < hc; g++) {
        size_t o = ((size_t)s * hc + g) * D + d;
        acc += q4_sig(up[o]) * hn[o];
    }
    mixed[idx] = acc / (float)hc;
}

__global__ void q4_hc_inj_act_kernel(float * __restrict__ inj, float inv_hc, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) inj[i] = 2.f * q4_sig(inj[i] * inv_hc);
}

__global__ void q4_hc_inject_kernel(float * __restrict__ hyper, const float * __restrict__ sub,
                                    const float * __restrict__ inj, int S, int hc, int D) {
    if ((D & 3) == 0) {
        int n4 = D >> 2;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (size_t)S * hc * n4) return;
        int d4 = (int)(idx % n4);
        int sg = (int)(idx / n4);
        int s = sg / hc;
        float w = inj[sg];
        float4 sv = reinterpret_cast<const float4 *>(sub)[(size_t)s * n4 + d4];
        float4 hv = reinterpret_cast<float4 *>(hyper)[idx];
        reinterpret_cast<float4 *>(hyper)[idx] = { hv.x + w * sv.x, hv.y + w * sv.y, hv.z + w * sv.z, hv.w + w * sv.w };
        return;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * hc * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    int sg = (int)(idx / D);
    int s = sg / hc;
    hyper[idx] += inj[sg] * sub[(size_t)s * D + d];
}

__global__ void q4_ple_gate_kernel(float * __restrict__ gv, const float * __restrict__ kn,
                                   const float * __restrict__ qn, const float * __restrict__ vp,
                                   int S, int hc, int D) {
    int s = blockIdx.x, g = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float *kr = kn + ((size_t)s * hc + g) * D;
    const float *qr = qn + ((size_t)s * hc + g) * D;
    const float *vr = vp + (size_t)s * D;
    float *dst = gv + ((size_t)s * hc + g) * D;
    __shared__ float sm[8];
    float dot = 0.f;
    for (int d = tid; d < D; d += blockDim.x) dot += kr[d] * qr[d];
    dot = warp_sum(dot);
    if (!lane) sm[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float t = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
        if (!lane) {
            float gate = t * rsqrtf((float)D);
            float sgn = (gate > 0.f) ? 1.f : ((gate < 0.f) ? -1.f : 0.f);
            float ag = fmaxf(fabsf(gate), 1e-6f);
            sm[0] = q4_sig(sqrtf(ag) * sgn);
        }
    }
    __syncthreads();
    float sg = sm[0];
    for (int d = tid; d < D; d += blockDim.x) dst[d] = sg * vr[d];
}

__global__ void q4_ple_dilated_conv_add_kernel(float * __restrict__ hyper,
                                               const float * __restrict__ gv,
                                               const float * __restrict__ gvn,
                                               const float * __restrict__ conv_w,
                                               float * __restrict__ conv_buf,
                                               int S, int hcD, int K, int dil) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hcD) return;
    int slen = (K - 1) * dil;
    float ring[16]; /* slen <= 12 (K=4, dil=3 -> 9) */
    for (int i = 0; i < slen; i++) ring[i] = conv_buf[(size_t)i * hcD + ch];
    float kw[8];
    for (int k = 0; k < K; k++) kw[k] = conv_w[(size_t)ch * K + k];

    for (int t = 0; t < S; t++) {
        float x_cur = gvn[(size_t)t * hcD + ch];
        float acc = x_cur * kw[K - 1];
        for (int k = 0; k < K - 1; k++) {
            int lag = (K - 1 - k) * dil; /* 1..slen */
            acc += ring[slen - lag] * kw[k];
        }
        hyper[(size_t)t * hcD + ch] += gv[(size_t)t * hcD + ch] + q4_silu(acc);
        for (int i = 0; i < slen - 1; i++) ring[i] = ring[i + 1];
        if (slen > 0) ring[slen - 1] = x_cur;
    }
    for (int i = 0; i < slen; i++) conv_buf[(size_t)i * hcD + ch] = ring[i];
}

/* Parallel 2D prefill PLE dilated conv1d + add (S >= slen): Grid=(ceil(hcD/256), ceil(S/16)) */
__global__ void q4_ple_dilated_conv_add_prefill_kernel(float * __restrict__ hyper,
                                                       const float * __restrict__ gv,
                                                       const float * __restrict__ gvn,
                                                       const float * __restrict__ conv_w,
                                                       const float * __restrict__ conv_buf,
                                                       int S, int hcD, int K, int dil) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hcD) return;
    int t0 = blockIdx.y * 16;
    int t1 = min(S, t0 + 16);
    int slen = (K - 1) * dil;
    float kw[8];
    for (int k = 0; k < K; k++) kw[k] = conv_w[(size_t)ch * K + k];
    for (int t = t0; t < t1; t++) {
        float acc = gvn[(size_t)t * hcD + ch] * kw[K - 1];
        for (int k = 0; k < K - 1; k++) {
            int lag = (K - 1 - k) * dil;
            float prev = (t >= lag) ? gvn[(size_t)(t - lag) * hcD + ch]
                                    : conv_buf[(size_t)(slen - (lag - t)) * hcD + ch];
            acc += prev * kw[k];
        }
        hyper[(size_t)t * hcD + ch] += gv[(size_t)t * hcD + ch] + q4_silu(acc);
    }
}

__global__ void q4_ple_conv_buf_update_kernel(float * __restrict__ conv_buf,
                                              const float * __restrict__ gvn,
                                              int S, int hcD, int slen) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hcD) return;
    for (int i = 0; i < slen; i++)
        conv_buf[(size_t)i * hcD + ch] = gvn[(size_t)(S - slen + i) * hcD + ch];
}

/* ---------------- Gated DeltaNet (Linear Attention) kernels ---------------- */
/* Parallel 2D prefill depthwise conv1d (K == 4, S >= 4) + SiLU:
 * Grid = (ceil(cd/256), ceil(S/16)) -> 1184 blocks vs 32 blocks (37x more parallelism!). */
__global__ void q4_gdn_conv_silu_prefill_k4_kernel(float * __restrict__ out,
                                                   const float * __restrict__ mix,
                                                   const float * __restrict__ conv_st,
                                                   const float * __restrict__ conv_w,
                                                   int S, int cd) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    int t0 = blockIdx.y * 16;
    int t1 = min(S, t0 + 16);
    const float *kw = conv_w + (size_t)ch * 4;
    float w0 = kw[0], w1 = kw[1], w2 = kw[2], w3 = kw[3];
    const float *wc = conv_st + (size_t)ch * 4;
    float x0 = (t0 >= 3) ? mix[(size_t)(t0 - 3) * cd + ch] : wc[1 + t0];
    float x1 = (t0 >= 2) ? mix[(size_t)(t0 - 2) * cd + ch] : wc[2 + t0];
    float x2 = (t0 >= 1) ? mix[(size_t)(t0 - 1) * cd + ch] : wc[3];
    for (int t = t0; t < t1; t++) {
        float x3 = mix[(size_t)t * cd + ch];
        out[(size_t)t * cd + ch] = q4_silu(x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3);
        x0 = x1; x1 = x2; x2 = x3;
    }
}

__global__ void q4_gdn_conv_st_update_k4_kernel(float * __restrict__ conv_st,
                                                const float * __restrict__ mix,
                                                int S, int cd) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    float *wc = conv_st + (size_t)ch * 4;
    wc[0] = mix[(size_t)(S - 4) * cd + ch];
    wc[1] = mix[(size_t)(S - 3) * cd + ch];
    wc[2] = mix[(size_t)(S - 2) * cd + ch];
    wc[3] = mix[(size_t)(S - 1) * cd + ch];
}

__global__ void q4_gdn_conv_silu_kernel(float * __restrict__ mix,
                                        float * __restrict__ conv_st,
                                        const float * __restrict__ conv_w,
                                        int S, int cd, int K) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= cd) return;
    float *wc = conv_st + (size_t)ch * K;
    const float *kw = conv_w + (size_t)ch * K;
    float w0 = kw[0], w1 = kw[1], w2 = kw[2], w3 = (K > 3 ? kw[3] : 0.f);
    float s0 = wc[0], s1 = wc[1], s2 = wc[2], s3 = (K > 3 ? wc[3] : 0.f);
    for (int t = 0; t < S; t++) {
        float x = mix[(size_t)t * cd + ch];
        if (K == 4) {
            s0 = s1; s1 = s2; s2 = s3; s3 = x;
            float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            mix[(size_t)t * cd + ch] = q4_silu(acc);
        } else {
            for (int j = 0; j < K - 1; j++) wc[j] = wc[j + 1];
            wc[K - 1] = x;
            float acc = 0.f;
            for (int j = 0; j < K; j++) acc += wc[j] * kw[j];
            mix[(size_t)t * cd + ch] = q4_silu(acc);
        }
    }
    if (K == 4) { wc[0] = s0; wc[1] = s1; wc[2] = s2; wc[3] = s3; }
}

__global__ void q4_gdn_ab_kernel(float * __restrict__ g, float * __restrict__ beta,
                                 const float * __restrict__ aa, const float * __restrict__ bb,
                                 const float * __restrict__ A_log, const float * __restrict__ dt_bias,
                                 int S, int nv) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)S * nv) return;
    int h = (int)(idx % nv);
    g[idx] = -expf(A_log[h]) * q4_softplus(aa[idx] + dt_bias[h]);
    beta[idx] = q4_sig(bb[idx]);
}

/* ---------------- Chunked WY-Transform Tensor-Core Gated DeltaNet (C=32, kd=128, vd=128) ----------------
 * Kernel 1: 100% parallel across all (nv, n_chunks) blocks.
 * Normalizes q/k, computes cum_decay, pairwise_decay, ut_system, intra_chunk_attn,
 * solves (I + ut) @ new_v = v_beta and (I + ut) @ k_cum = decayed_k_beta in shared memory,
 * and emits BF16 q_dec, k_dec, k_cum, intra + F32 new_v, chunk_decay. */
__global__ void q4_gdn_chunk_prep_kernel(const float * __restrict__ mix,
                                         const float * __restrict__ g_arr,
                                         const float * __restrict__ beta_arr,
                                         __nv_bfloat16 * __restrict__ q_dec_out,
                                         __nv_bfloat16 * __restrict__ k_dec_out,
                                         __nv_bfloat16 * __restrict__ k_cum_out,
                                         float * __restrict__ new_v_out,
                                         __nv_bfloat16 * __restrict__ intra_out,
                                         float * __restrict__ cdec_out,
                                         int S, int n_chunks, int n_kh, int n_vh, int cd) {
    const int h = blockIdx.x;
    const int ci = blockIdx.y;
    const int tid = threadIdx.x; /* 0..127 -> 1 thread per dim d */
    const int wid = tid >> 5, lane = tid & 31;
    const int t0 = ci * 32;
    const int L = min(32, S - t0);
    const int rep = n_vh / n_kh;
    const int kh = h / rep;
    const int kdim = n_kh * 128;
    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */

    __shared__ __nv_bfloat16 sm_q[32][136];
    __shared__ __nv_bfloat16 sm_k[32][136];
    __shared__ float sm_solve[32][128];
    __shared__ float sm_cum[32];
    __shared__ float sm_beta[32];
    __shared__ float sm_ut[32][32];
    __shared__ float sm_intra[32][32];
    __shared__ float sm_red[2][4];

    /* 1. Load & L2-normalize q[32][128], k[32][128], and prefix-sum cum_decay */
    if (tid == 0) {
        float c = 0.f;
        for (int i = 0; i < 32; i++) {
            if (i < L) {
                c += g_arr[(size_t)(t0 + i) * n_vh + h];
                sm_beta[i] = beta_arr[(size_t)(t0 + i) * n_vh + h];
            } else {
                sm_beta[i] = 0.f;
            }
            sm_cum[i] = c;
        }
    }
    for (int i = 0; i < 32; i++) {
        float qv = 0.f, kv = 0.f;
        if (i < L) {
            const float *row = mix + (size_t)(t0 + i) * cd;
            qv = row[(size_t)kh * 128 + tid];
            kv = row[kdim + (size_t)kh * 128 + tid];
        }
        float q2 = warp_sum(qv * qv);
        float k2 = warp_sum(kv * kv);
        if (!lane) { sm_red[0][wid] = q2; sm_red[1][wid] = k2; }
        __syncthreads();
        if (wid == 0) {
            float tq = warp_sum((lane < 4) ? sm_red[0][lane] : 0.f);
            if (!lane) sm_red[0][0] = rsqrtf(tq + 1e-6f) * scale;
        } else if (wid == 1) {
            float tk = warp_sum((lane < 4) ? sm_red[1][lane] : 0.f);
            if (!lane) sm_red[1][0] = rsqrtf(tk + 1e-6f);
        }
        __syncthreads();
        float iq = sm_red[0][0];
        float ik = sm_red[1][0];
        sm_q[i][tid] = __float2bfloat16_rn((i < L) ? (qv * iq) : 0.f);
        sm_k[i][tid] = __float2bfloat16_rn((i < L) ? (kv * ik) : 0.f);
    }
    __syncthreads();

    /* 2. Compute intra = q @ k^T and ut = k @ k^T on BF16 WMMA Tensor Cores! */
#if defined(Q4_HAS_BF16_WMMA)
    {
        const int wm = (wid >> 1) * 16, wn = (wid & 1) * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_qk, acc_kk;
        wmma::fill_fragment(acc_qk, 0.f);
        wmma::fill_fragment(acc_kk, 0.f);
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> qf, kf_a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> kf_b;
            wmma::load_matrix_sync(qf,   &sm_q[wm][kk], 136);
            wmma::load_matrix_sync(kf_a, &sm_k[wm][kk], 136);
            wmma::load_matrix_sync(kf_b, &sm_k[wn][kk], 136);
            wmma::mma_sync(acc_qk, qf,   kf_b, acc_qk);
            wmma::mma_sync(acc_kk, kf_a, kf_b, acc_kk);
        }
        wmma::store_matrix_sync(&sm_intra[wm][wn], acc_qk, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm_ut[wm][wn],    acc_kk, 32, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < 1024; idx += 128) {
        int i = idx >> 5, j = idx & 31;
        if (j > i || i >= L) {
            sm_ut[i][j] = 0.f;
            sm_intra[i][j] = 0.f;
        } else {
            float pd = expf(sm_cum[i] - sm_cum[j]);
            sm_intra[i][j] = sm_intra[i][j] * pd;
            sm_ut[i][j] = (j < i) ? (sm_ut[i][j] * sm_beta[i] * pd) : 0.f;
        }
    }
#else
    for (int idx = tid; idx < 1024; idx += 128) {
        int i = idx >> 5, j = idx & 31;
        if (j > i || i >= L) {
            sm_ut[i][j] = 0.f;
            sm_intra[i][j] = 0.f;
        } else {
            float pd = expf(sm_cum[i] - sm_cum[j]);
            float dq = 0.f, dk = 0.f;
            for (int d = 0; d < 128; d++) {
                float kj = __bfloat162float(sm_k[j][d]);
                dq += __bfloat162float(sm_q[i][d]) * kj;
                if (j < i) dk += __bfloat162float(sm_k[i][d]) * kj;
            }
            sm_intra[i][j] = dq * pd;
            sm_ut[i][j] = (j < i) ? (dk * sm_beta[i] * pd) : 0.f;
        }
    }
#endif
    __syncthreads();

    /* Write intra[32][32] BF16 + chunk_decay */
    size_t intra_base = ((size_t)h * n_chunks + ci) * 1024;
    for (int idx = tid; idx < 1024; idx += 128)
        intra_out[intra_base + idx] = __float2bfloat16_rn(sm_intra[idx >> 5][idx & 31]);
    if (tid == 0) cdec_out[(size_t)h * n_chunks + ci] = expf(sm_cum[31]);

    /* 3. Write q_dec and k_dec BF16, and solve (I + ut) @ k_cum = k_beta * exp(cum) in sm_solve! */
    size_t cbase = ((size_t)h * n_chunks + ci) * 32 * 128;
    float cum_last = sm_cum[31];
    for (int i = 0; i < 32; i++) {
        float ec = expf(sm_cum[i]);
        float qv = __bfloat162float(sm_q[i][tid]);
        float kv = __bfloat162float(sm_k[i][tid]);
        q_dec_out[cbase + (size_t)i * 128 + tid] = __float2bfloat16_rn(qv * ec);
        k_dec_out[cbase + (size_t)i * 128 + tid] = __float2bfloat16_rn((i < L) ? (kv * expf(cum_last - sm_cum[i])) : 0.f);
        float rhs = (i < L) ? (kv * sm_beta[i] * ec) : 0.f;
        for (int j = 0; j < i; j++) rhs -= sm_ut[i][j] * sm_solve[j][tid];
        sm_solve[i][tid] = rhs;
        k_cum_out[cbase + (size_t)i * 128 + tid] = __float2bfloat16_rn(rhs);
    }

    /* 4. Solve (I + ut) @ new_v = v_beta in sm_solve! */
    for (int i = 0; i < 32; i++) {
        float rhs = 0.f;
        if (i < L) {
            const float *row = mix + (size_t)(t0 + i) * cd;
            rhs = row[2 * kdim + (size_t)h * 128 + tid] * sm_beta[i];
        }
        for (int j = 0; j < i; j++) rhs -= sm_ut[i][j] * sm_solve[j][tid];
        sm_solve[i][tid] = rhs;
        new_v_out[cbase + (size_t)i * 128 + tid] = rhs;
    }
}

/* Kernel 2: Sequential chunk scan using BF16 WMMA Tensor Cores.
 * Grid = (nv, 4) = 128 blocks, Block = 128 (4 warps = 2x2 WMMA tiles covering 32x32).
 * Each block owns head h and a 32-col V-slice v0 = blockIdx.y * 32 of S_h[128][32]. */
__global__ void q4_gdn_chunk_scan_tc_kernel(float * __restrict__ state_all,
                                            const __nv_bfloat16 * __restrict__ q_dec_all,
                                            const __nv_bfloat16 * __restrict__ k_dec_all,
                                            const __nv_bfloat16 * __restrict__ k_cum_all,
                                            const float * __restrict__ new_v_all,
                                            const __nv_bfloat16 * __restrict__ intra_all,
                                            const float * __restrict__ cdec_all,
                                            float * __restrict__ core,
                                            int S, int n_chunks, int n_vh) {
#if defined(Q4_HAS_BF16_WMMA)
    const int h = blockIdx.x;
    const int v0 = blockIdx.y * 32;
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 -> 2x2 tiles of 16x16 */
    const int wm = (wid >> 1) * 16;
    const int wn = (wid & 1) * 16;
    const int vdim = n_vh * 128;

    float *S_h = state_all + (size_t)h * 128 * 128;

    __shared__ float sm_S[128][32];         /* 16 KB: authoritative FP32 state slice */
    __shared__ __nv_bfloat16 sm_S_bf[128][40]; /* 10 KB: BF16 copy for WMMA */
    __shared__ __nv_bfloat16 sm_A[32][136]; /* 8.7 KB: k_cum / q_dec / k_dec / intra */
    __shared__ __nv_bfloat16 sm_vn[32][40]; /* 2.5 KB: v_new BF16 */
    __shared__ float sm_C[32][32];          /* 4 KB: WMMA output tile */

    /* Load S_h[128][v0..v0+31] ONCE */
    for (int idx = tid; idx < 128 * 32; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        sm_S[r][c] = S_h[(size_t)r * 128 + v0 + c];
    }
    __syncthreads();

    for (int ci = 0; ci < n_chunks; ci++) {
        const size_t cbase = ((size_t)h * n_chunks + ci) * 32 * 128;
        const size_t ibase = ((size_t)h * n_chunks + ci) * 1024;
        const int t0 = ci * 32;
        const int L = min(32, S - t0);

        /* Convert sm_S -> sm_S_bf */
        for (int idx = tid; idx < 128 * 32; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            sm_S_bf[r][c] = __float2bfloat16_rn(sm_S[r][c]);
        }
        /* Load k_cum[32][128] -> sm_A (512 uint4s -> 4 uint4s/thread) */
        const __nv_bfloat16 *kc_ptr = k_cum_all + cbase;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int q = tid + u * 128, r = q >> 4, c8 = (q & 15) << 3;
            *reinterpret_cast<uint4 *>(&sm_A[r][c8]) = *reinterpret_cast<const uint4 *>(kc_ptr + (size_t)r * 128 + c8);
        }
        __syncthreads();

        /* 1. v_new[32][32] = new_v[32][v0..v0+31] - k_cum[32][128] @ sm_S_bf[128][32] */
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
            wmma::load_matrix_sync(af, &sm_A[wm][kk], 136);
            wmma::load_matrix_sync(bf, &sm_S_bf[kk][wn], 40);
            wmma::mma_sync(acc, af, bf, acc);
        }
        wmma::store_matrix_sync(&sm_C[wm][wn], acc, 32, wmma::mem_row_major);
        __syncthreads();

        const float *nv_ptr = new_v_all + cbase;
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            float vn = (r < L) ? (nv_ptr[(size_t)r * 128 + v0 + c] - sm_C[r][c]) : 0.f;
            sm_vn[r][c] = __float2bfloat16_rn(vn);
        }

        /* Load q_dec[32][128] -> sm_A */
        const __nv_bfloat16 *qd_ptr = q_dec_all + cbase;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int q = tid + u * 128, r = q >> 4, c8 = (q & 15) << 3;
            *reinterpret_cast<uint4 *>(&sm_A[r][c8]) = *reinterpret_cast<const uint4 *>(qd_ptr + (size_t)r * 128 + c8);
        }
        __syncthreads();

        /* 2. out[32][32] = q_dec[32][128] @ sm_S_bf[128][32] + intra[32][32] @ sm_vn[32][32] */
        wmma::fill_fragment(acc, 0.f);
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
            wmma::load_matrix_sync(af, &sm_A[wm][kk], 136);
            wmma::load_matrix_sync(bf, &sm_S_bf[kk][wn], 40);
            wmma::mma_sync(acc, af, bf, acc);
        }
        __syncthreads();
        /* Load intra[32][32] -> sm_A[0..31][0..31] */
        const __nv_bfloat16 *in_ptr = intra_all + ibase;
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            sm_A[r][c] = in_ptr[idx];
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
            wmma::load_matrix_sync(af, &sm_A[wm][kk], 136);
            wmma::load_matrix_sync(bf, &sm_vn[kk][wn], 40);
            wmma::mma_sync(acc, af, bf, acc);
        }
        wmma::store_matrix_sync(&sm_C[wm][wn], acc, 32, wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < L * 32; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            core[(size_t)(t0 + r) * vdim + (size_t)h * 128 + v0 + c] = sm_C[r][c];
        }

        /* 3. sm_S[128][32] = sm_S[128][32] * chunk_decay + k_dec^T[128][32] @ sm_vn[32][32] */
        const __nv_bfloat16 *kd_ptr = k_dec_all + cbase;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int q = tid + u * 128, r = q >> 4, c8 = (q & 15) << 3;
            *reinterpret_cast<uint4 *>(&sm_A[r][c8]) = *reinterpret_cast<const uint4 *>(kd_ptr + (size_t)r * 128 + c8);
        }
        __syncthreads();
        float cdec = cdec_all[(size_t)h * n_chunks + ci];
        #pragma unroll
        for (int kblk = 0; kblk < 128; kblk += 32) {
            wmma::fill_fragment(acc, 0.f);
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> af;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
                wmma::load_matrix_sync(af, &sm_A[kk][kblk + wm], 136);
                wmma::load_matrix_sync(bf, &sm_vn[kk][wn], 40);
                wmma::mma_sync(acc, af, bf, acc);
            }
            wmma::store_matrix_sync(&sm_C[wm][wn], acc, 32, wmma::mem_row_major);
            __syncthreads();
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                int r = idx >> 5, c = idx & 31;
                sm_S[kblk + r][c] = sm_S[kblk + r][c] * cdec + sm_C[r][c];
            }
            __syncthreads();
        }
    }

    /* Store S_h[128][v0..v0+31] ONCE */
    for (int idx = tid; idx < 128 * 32; idx += 128) {
        int r = idx >> 5, c = idx & 31;
        S_h[(size_t)r * 128 + v0 + c] = sm_S[r][c];
    }
#else
    (void)state_all; (void)q_dec_all; (void)k_dec_all; (void)k_cum_all;
    (void)new_v_all; (void)intra_all; (void)cdec_all; (void)core; (void)S; (void)n_chunks; (void)n_vh;
#endif
}

/* Register-resident 4-warp Gated DeltaNet scan for kd=128, vd=128:
 * Grid = (lin_vh, 4) = 128 blocks, Block = 128 threads (4 warps x 32 V columns).
 * Each warp owns 32 K rows (float s_col[32] -> zero register spills, 512 warps across 84 SMs).
 * Loads S_h ONCE, runs ALL S tokens in registers + 2 KB smem, then writes S_h back ONCE. */
__global__ void q4_gdn_scan_reg128_kernel(float * __restrict__ state_all,
                                          const float * __restrict__ mix,
                                          const float * __restrict__ g_arr,
                                          const float * __restrict__ beta_arr,
                                          float * __restrict__ core,
                                          int S, int n_kh, int n_vh, int cd) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;   /* 0..3: K-row quarter */
    const int lane = tid & 31;  /* 0..31: V column within block */
    const int a0 = wid * 32;
    const int v_col = blockIdx.y * 32 + lane;
    const int rep = n_vh / n_kh;
    const int kh = h / rep;
    const int kdim = n_kh * 128;
    const int vdim = n_vh * 128;
    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */

    float *S_h = state_all + (size_t)h * 128 * 128;
    float s_col[32];
    #pragma unroll 4
    for (int i = 0; i < 32; i++) s_col[i] = S_h[(size_t)(a0 + i) * 128 + v_col];

    __shared__ float sq[128], sk[128], sm_q[4], sm_k[4];
    __shared__ float sm_mem[4][32], sm_ov[4][32];

    for (int t = 0; t < S; t++) {
        const float *row = mix + (size_t)t * cd;
        const float *qs = row + (size_t)kh * 128;
        const float *ks = row + kdim + (size_t)kh * 128;
        const float *vs = row + 2 * kdim + (size_t)h * 128;
        float *os = core + (size_t)t * vdim + (size_t)h * 128;

        float qv = qs[tid], kv = ks[tid];
        float q2 = warp_sum(qv * qv);
        float k2 = warp_sum(kv * kv);
        if (!lane) { sm_q[wid] = q2; sm_k[wid] = k2; }
        __syncthreads();
        float iq = rsqrtf(sm_q[0] + sm_q[1] + sm_q[2] + sm_q[3] + 1e-6f) * scale;
        float ik = rsqrtf(sm_k[0] + sm_k[1] + sm_k[2] + sm_k[3] + 1e-6f);
        sq[tid] = qv * iq;
        sk[tid] = kv * ik;
        __syncthreads();

        float decay = expf(g_arr[(size_t)t * n_vh + h]);
        float bt = beta_arr[(size_t)t * n_vh + h];
        float p_mem = 0.f;
        #pragma unroll 8
        for (int i = 0; i < 32; i++) {
            float sv = s_col[i] * decay;
            s_col[i] = sv;
            p_mem += sv * sk[a0 + i];
        }
        sm_mem[wid][lane] = p_mem;
        __syncthreads();
        float mem = sm_mem[0][lane] + sm_mem[1][lane] + sm_mem[2][lane] + sm_mem[3][lane];
        float delta = (vs[v_col] - mem) * bt;
        float p_ov = 0.f;
        #pragma unroll 8
        for (int i = 0; i < 32; i++) {
            float sv = s_col[i] + sk[a0 + i] * delta;
            s_col[i] = sv;
            p_ov += sv * sq[a0 + i];
        }
        sm_ov[wid][lane] = p_ov;
        __syncthreads();
        if (wid == 0)
            os[v_col] = sm_ov[0][lane] + sm_ov[1][lane] + sm_ov[2][lane] + sm_ov[3][lane];
    }
    #pragma unroll 4
    for (int i = 0; i < 32; i++) S_h[(size_t)(a0 + i) * 128 + v_col] = s_col[i];
}

/* 1 block per value head (lin_vh blocks), blockDim.x = max(32, lin_vd).
 * Thread tid < lin_vd owns column `tid` of S_h[lin_kd][lin_vd]. */
__global__ void q4_gdn_scan_kernel(float * __restrict__ state_all,
                                   const float * __restrict__ mix,
                                   const float * __restrict__ g_arr,
                                   const float * __restrict__ beta_arr,
                                   float * __restrict__ core,
                                   int S, int n_kh, int n_vh, int kd, int vd, int cd) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int rep = n_vh / n_kh;
    int kh = h / rep;
    int kdim = n_kh * kd;
    int vdim = n_vh * vd;
    float scale = rsqrtf((float)kd);

    float *S_h = state_all + (size_t)h * kd * vd;
    __shared__ float sq[256], sk[256], sm_q[8], sm_k[8];

    for (int t = 0; t < S; t++) {
        const float *row = mix + (size_t)t * cd;
        const float *qs = row + (size_t)kh * kd;
        const float *ks = row + kdim + (size_t)kh * kd;
        const float *vs = row + 2 * kdim + (size_t)h * vd;
        float *os = core + (size_t)t * vdim + (size_t)h * vd;

        /* Cooperative L2-norm of q and k into shared memory */
        float q2 = 0.f, k2 = 0.f;
        for (int a = tid; a < kd; a += blockDim.x) {
            float qv = qs[a], kv = ks[a];
            sq[a] = qv; sk[a] = kv;
            q2 += qv * qv; k2 += kv * kv;
        }
        q2 = warp_sum(q2); k2 = warp_sum(k2);
        if (!lane) { sm_q[wid] = q2; sm_k[wid] = k2; }
        __syncthreads();
        if (wid == 0) {
            int nw = blockDim.x >> 5;
            float tq = warp_sum((lane < nw) ? sm_q[lane] : 0.f);
            float tk = warp_sum((lane < nw) ? sm_k[lane] : 0.f);
            if (!lane) { sm_q[0] = rsqrtf(tq + 1e-6f) * scale; sm_k[0] = rsqrtf(tk + 1e-6f); }
        }
        __syncthreads();
        float iq = sm_q[0], ik = sm_k[0];
        for (int a = tid; a < kd; a += blockDim.x) { sq[a] *= iq; sk[a] *= ik; }
        __syncthreads();

        if (tid < vd) {
            float decay = expf(g_arr[(size_t)t * n_vh + h]);
            float bt = beta_arr[(size_t)t * n_vh + h];
            float mem = 0.f;
            for (int a = 0; a < kd; a++)
                mem += (S_h[(size_t)a * vd + tid] * decay) * sk[a];
            float delta = (vs[tid] - mem) * bt;
            float ov = 0.f;
            for (int a = 0; a < kd; a++) {
                float sv = S_h[(size_t)a * vd + tid] * decay + sk[a] * delta;
                S_h[(size_t)a * vd + tid] = sv;
                ov += sv * sq[a];
            }
            os[tid] = ov;
        }
        __syncthreads();
    }
}

__global__ void q4_gdn_gated_norm_kernel(float * __restrict__ core,
                                         const float * __restrict__ z,
                                         const float * __restrict__ w,
                                         int S, int nv, int vd, float eps, int use_sig) {
    int s = blockIdx.x, h = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int vdim = nv * vd;
    float *xs = core + (size_t)s * vdim + (size_t)h * vd;
    const float *zs = z + (size_t)s * vdim + (size_t)h * vd;
    __shared__ float sm[8];
    float ss = 0.f;
    for (int d = tid; d < vd; d += blockDim.x) { float v = xs[d]; ss += v * v; }
    ss = warp_sum(ss);
    if (!lane) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
        if (!lane) sm[0] = rsqrtf(t / (float)vd + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int d = tid; d < vd; d += blockDim.x) {
        float gv = zs[d];
        float act = use_sig ? q4_sig(gv) : q4_silu(gv);
        xs[d] = (xs[d] * inv) * w[d] * act;
    }
}

/* ---------------- Full Attention + QSA Indexer kernels ---------------- */
__device__ __forceinline__ void dev_rope_apply(float *h, int pos, const float *inv, int rdim, int tid, int bdim) {
    int half = rdim >> 1;
    for (int j = tid; j < half; j += bdim) {
        float ang = (float)pos * inv[j];
        float cs, sn;
        sincosf(ang, &sn, &cs);
        float a = h[j], b = h[j + half];
        h[j] = a * cs - b * sn;
        h[j + half] = b * cs + a * sn;
    }
}

/* Write K (norm + rope in FP32 smem -> BF16) and V (BF16) into KV cache for tokens pos0..pos0+S-1 */
__global__ void q4_attn_kv_prep_kernel(__nv_bfloat16 * __restrict__ K_cache, __nv_bfloat16 * __restrict__ V_cache,
                                       const float * __restrict__ kp, const float * __restrict__ vp,
                                       const float * __restrict__ kn, const float * __restrict__ inv,
                                       int S, int pos0, const int * __restrict__ d_pos,
                                       int nkv, int hd, int rdim, float eps) {
    int t = blockIdx.x, h = blockIdx.y;
    int pos = (d_pos ? *d_pos : pos0) + t;
    int kvw = nkv * hd;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float *ksrc = kp + (size_t)t * kvw + (size_t)h * hd;
    const float *vsrc = vp + (size_t)t * kvw + (size_t)h * hd;
    __nv_bfloat16 *kdst = K_cache + (size_t)pos * kvw + (size_t)h * hd;
    __nv_bfloat16 *vdst = V_cache + (size_t)pos * kvw + (size_t)h * hd;
    extern __shared__ float sk[];
    __shared__ float sm[8];
    float ss = 0.f;
    for (int d = tid; d < hd; d += blockDim.x) {
        float v = ksrc[d];
        ss += v * v;
        vdst[d] = __float2bfloat16_rn(vsrc[d]);
    }
    ss = warp_sum(ss);
    if (!lane) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
        if (!lane) sm[0] = rsqrtf(tot / (float)hd + eps);
    }
    __syncthreads();
    float invn = sm[0];
    for (int d = tid; d < hd; d += blockDim.x) sk[d] = ksrc[d] * invn * kn[d];
    __syncthreads();
    dev_rope_apply(sk, pos, inv, rdim, tid, blockDim.x);
    __syncthreads();
    for (int d = tid; d < hd; d += blockDim.x) kdst[d] = __float2bfloat16_rn(sk[d]);
}

/* Update QSA compressed key groups (1 block, sequential over S tokens; writes BF16 k_comp) */
__global__ void q4_qsa_compress_k_kernel(__nv_bfloat16 * __restrict__ k_comp, float * __restrict__ k_tail,
                                         const float * __restrict__ iqk,
                                         const float * __restrict__ idx_kn,
                                         const float * __restrict__ inv,
                                         int S, int inh, int ihd, int iratio, int rdim, float eps,
                                         int init_n_comp, int init_tail_len,
                                         int * __restrict__ d_idx_st) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int idx_w = (inh + 1) * ihd;
    int n_comp = d_idx_st ? d_idx_st[0] : init_n_comp;
    int tail_len = d_idx_st ? d_idx_st[1] : init_tail_len;
    extern __shared__ float sc[];
    __shared__ float sm[8];
    for (int t = 0; t < S; t++) {
        const float *ki = iqk + (size_t)t * idx_w + (size_t)inh * ihd;
        for (int d = tid; d < ihd; d += blockDim.x) k_tail[(size_t)tail_len * ihd + d] = ki[d];
        __syncthreads();
        tail_len++;
        if (tail_len == iratio) {
            __nv_bfloat16 *dst = k_comp + (size_t)n_comp * ihd;
            float ss = 0.f;
            for (int d = tid; d < ihd; d += blockDim.x) {
                float acc = 0.f;
                for (int r = 0; r < iratio; r++) acc += k_tail[(size_t)r * ihd + d];
                float m = acc / (float)iratio;
                sc[d] = m;
                ss += m * m;
            }
            ss = warp_sum(ss);
            if (!lane) sm[wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
                if (!lane) sm[0] = rsqrtf(tot / (float)ihd + eps);
            }
            __syncthreads();
            float invn = sm[0];
            for (int d = tid; d < ihd; d += blockDim.x) sc[d] = sc[d] * invn * idx_kn[d];
            __syncthreads();
            dev_rope_apply(sc, n_comp * iratio, inv, rdim, tid, blockDim.x);
            __syncthreads();
            for (int d = tid; d < ihd; d += blockDim.x) dst[d] = __float2bfloat16_rn(sc[d]);
            __syncthreads();
            n_comp++;
            tail_len = 0;
        }
    }
    if (d_idx_st && tid == 0) { d_idx_st[0] = n_comp; d_idx_st[1] = tail_len; }
}

/* Parallel QSA compressed key groups for prefill (S > 1): 1 block per newly completed group! */
__global__ void q4_qsa_compress_k_prefill_kernel(__nv_bfloat16 * __restrict__ k_comp,
                                                 const float * __restrict__ k_tail,
                                                 const float * __restrict__ iqk,
                                                 const float * __restrict__ idx_kn,
                                                 const float * __restrict__ inv,
                                                 int inh, int ihd, int iratio, int rdim, float eps,
                                                 int init_n_comp, int init_tail_len) {
    int g = blockIdx.x;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int idx_w = (inh + 1) * ihd;
    extern __shared__ float sc[];
    __shared__ float sm[8];

    float ss = 0.f;
    float inv_r = 1.f / (float)iratio;
    for (int d = tid; d < ihd; d += blockDim.x) {
        float acc = 0.f;
        for (int r = 0; r < iratio; r++) {
            int src_t = g * iratio + r - init_tail_len;
            acc += (src_t < 0)
                ? k_tail[(size_t)(init_tail_len + src_t) * ihd + d]
                : iqk[(size_t)src_t * idx_w + (size_t)inh * ihd + d];
        }
        float m = acc * inv_r;
        sc[d] = m;
        ss += m * m;
    }
    ss = warp_sum(ss);
    if (!lane) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
        if (!lane) sm[0] = rsqrtf(tot / (float)ihd + eps);
    }
    __syncthreads();
    float invn = sm[0];
    for (int d = tid; d < ihd; d += blockDim.x) sc[d] = sc[d] * invn * idx_kn[d];
    __syncthreads();
    dev_rope_apply(sc, (init_n_comp + g) * iratio, inv, rdim, tid, blockDim.x);
    __syncthreads();
    __nv_bfloat16 *dst = k_comp + (size_t)(init_n_comp + g) * ihd;
    for (int d = tid; d < ihd; d += blockDim.x) dst[d] = __float2bfloat16_rn(sc[d]);
}

__global__ void q4_qsa_tail_update_kernel(float * __restrict__ k_tail,
                                          const float * __restrict__ iqk,
                                          int S, int inh, int ihd,
                                          int init_n_comp, int init_tail_len,
                                          int new_groups, int new_tail_len,
                                          int * __restrict__ d_idx_st) {
    int tid = threadIdx.x;
    int idx_w = (inh + 1) * ihd;
    if (new_groups > 0) {
        int t_beg = S - new_tail_len;
        for (int r = 0; r < new_tail_len; r++)
            for (int d = tid; d < ihd; d += blockDim.x)
                k_tail[(size_t)r * ihd + d] = iqk[(size_t)(t_beg + r) * idx_w + (size_t)inh * ihd + d];
    } else {
        for (int r = 0; r < S; r++)
            for (int d = tid; d < ihd; d += blockDim.x)
                k_tail[(size_t)(init_tail_len + r) * ihd + d] = iqk[(size_t)r * idx_w + (size_t)inh * ihd + d];
    }
    if (d_idx_st && tid == 0) {
        d_idx_st[0] = init_n_comp + new_groups;
        d_idx_st[1] = new_tail_len;
    }
}

/* Prepare Q (from interleaved q_proj [q | gate]): q_norm + rope -> q_prep[S, H, hd] */
__global__ void q4_attn_q_prep_kernel(float * __restrict__ q_prep, const float * __restrict__ qp,
                                      const float * __restrict__ qn, const float * __restrict__ inv,
                                      int S, int pos0, const int * __restrict__ d_pos,
                                      int H, int hd, int rdim, float eps) {
    int t = blockIdx.x, h = blockIdx.y;
    int pos = (d_pos ? *d_pos : pos0) + t;
    int qw = H * hd * 2;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float *qsrc = qp + (size_t)t * qw + (size_t)h * hd * 2;
    float *qdst = q_prep + ((size_t)t * H + h) * hd;
    __shared__ float sm[8];
    float ss = 0.f;
    for (int d = tid; d < hd; d += blockDim.x) { float v = qsrc[d]; ss += v * v; }
    ss = warp_sum(ss);
    if (!lane) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = warp_sum((lane < (blockDim.x >> 5)) ? sm[lane] : 0.f);
        if (!lane) sm[0] = rsqrtf(tot / (float)hd + eps);
    }
    __syncthreads();
    float invn = sm[0];
    for (int d = tid; d < hd; d += blockDim.x) qdst[d] = qsrc[d] * invn * qn[d];
    __syncthreads();
    dev_rope_apply(qdst, pos, inv, rdim, tid, blockDim.x);
}

/* GQA-grouped Split-K S=1 dense or sparse SDPA (BF16 KV, BKV=8, 8 KB smem for hd=256):
 * Grid = (nkv, SPLIT), Block = 256 (8 warps = 1 warp/query head).
 * Reads 8 BF16 KV pairs per barrier with 128-bit coalesced uint4 loads & bfloat162 smem reads! */
__global__ void q4_attn_sdpa_s1_gqa_splitk_kernel(float * __restrict__ part_buf,
                                                  const float * __restrict__ q_prep,
                                                  const __nv_bfloat16 * __restrict__ K_cache,
                                                  const __nv_bfloat16 * __restrict__ V_cache,
                                                  int pos0, const int * __restrict__ d_pos,
                                                  const int * __restrict__ sel_toks,
                                                  const int * __restrict__ sel_cnt,
                                                  int H, int nkv, int hd, int SPLIT, float scale) {
    int kh = blockIdx.x, sp = blockIdx.y;
    int grp = H / nkv;
    int n_tok = sel_toks ? sel_cnt[0] : ((d_pos ? *d_pos : pos0) + 1);
    int chunk = (n_tok + SPLIT - 1) / SPLIT;
    int p0 = sp * chunk;
    int p1 = min(n_tok, p0 + chunk);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int kvw = nkv * hd;
    int n8 = hd >> 3, n2 = hd >> 1;
    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * hd;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * hd;

    extern __shared__ uint4 sm4[];
    __nv_bfloat16 *sk = reinterpret_cast<__nv_bfloat16 *>(sm4);
    __nv_bfloat16 *sv = sk + 8 * hd;

    int active = (wid < grp);
    int h = kh * grp + wid;
    float2 qr[4], acc[4];
    const float2 *qh2 = active ? reinterpret_cast<const float2 *>(q_prep + (size_t)h * hd) : nullptr;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int p2 = lane + u * 32;
        qr[u] = (active && p2 < n2) ? qh2[p2] : make_float2(0.f, 0.f);
        acc[u] = make_float2(0.f, 0.f);
    }
    float m = -1e30f, l = 0.f;

    for (int base = p0; base < p1; base += 8) {
        int cnt = p1 - base;
        if (cnt > 8) cnt = 8;
        if (hd == 256) {
            int r = wid, c8 = lane;
            if (r < cnt) {
                int p = sel_toks ? sel_toks[base + r] : (base + r);
                reinterpret_cast<uint4 *>(sk + r * 256)[c8] = reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw)[c8];
                reinterpret_cast<uint4 *>(sv + r * 256)[c8] = reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw)[c8];
            }
        } else {
            for (int idx = tid; idx < cnt * n8; idx += blockDim.x) {
                int r = idx / n8, c8 = idx - r * n8;
                int p = sel_toks ? sel_toks[base + r] : (base + r);
                reinterpret_cast<uint4 *>(sk + r * hd)[c8] = reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw)[c8];
                reinterpret_cast<uint4 *>(sv + r * hd)[c8] = reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw)[c8];
            }
        }
        __syncthreads();

        if (active) {
            for (int r = 0; r < cnt; r++) {
                const __nv_bfloat162 *kr2 = reinterpret_cast<const __nv_bfloat162 *>(sk + r * hd);
                const __nv_bfloat162 *vr2 = reinterpret_cast<const __nv_bfloat162 *>(sv + r * hd);
                float dot = 0.f;
                if (hd == 256) {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        float2 kv = __bfloat1622float2(kr2[lane + u * 32]);
                        dot += qr[u].x * kv.x + qr[u].y * kv.y;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        int p2 = lane + u * 32;
                        if (p2 < n2) {
                            float2 kv = __bfloat1622float2(kr2[p2]);
                            dot += qr[u].x * kv.x + qr[u].y * kv.y;
                        }
                    }
                }
                dot = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
                float m_new = fmaxf(m, dot);
                float alpha = (m > -1e29f) ? expf(m - m_new) : 0.f;
                float beta = expf(dot - m_new);
                l = l * alpha + beta;
                m = m_new;
                if (hd == 256) {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        float2 vv = __bfloat1622float2(vr2[lane + u * 32]);
                        acc[u].x = acc[u].x * alpha + beta * vv.x;
                        acc[u].y = acc[u].y * alpha + beta * vv.y;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        int p2 = lane + u * 32;
                        if (p2 < n2) {
                            float2 vv = __bfloat1622float2(vr2[p2]);
                            acc[u].x = acc[u].x * alpha + beta * vv.x;
                            acc[u].y = acc[u].y * alpha + beta * vv.y;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        size_t stride = (size_t)(hd + 2);
        float *dst = part_buf + ((size_t)h * SPLIT + sp) * stride;
        if (lane == 0) { dst[0] = m; dst[1] = l; }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int p2 = lane + u * 32;
            if (p2 < n2) {
                dst[2 + p2 * 2]     = acc[u].x;
                dst[2 + p2 * 2 + 1] = acc[u].y;
            }
        }
    }
}

__global__ void q4_attn_sdpa_s1_reduce_kernel(float * __restrict__ ao,
                                              const float * __restrict__ part_buf,
                                              const float * __restrict__ qp,
                                              int H, int hd, int SPLIT) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (d >= hd) return;
    size_t stride = (size_t)(hd + 2);
    const float *base = part_buf + (size_t)h * SPLIT * stride;
    float gm = -1e30f;
    for (int sp = 0; sp < SPLIT; sp++) {
        float l = base[(size_t)sp * stride + 1];
        if (l > 0.f) gm = fmaxf(gm, base[(size_t)sp * stride + 0]);
    }
    float sum_l = 0.f, sum_v = 0.f;
    for (int sp = 0; sp < SPLIT; sp++) {
        float l = base[(size_t)sp * stride + 1];
        if (l > 0.f) {
            float c = expf(base[(size_t)sp * stride + 0] - gm);
            sum_l += l * c;
            sum_v += base[(size_t)sp * stride + 2 + d] * c;
        }
    }
    const float *gate = qp + (size_t)h * hd * 2 + hd;
    ao[(size_t)h * hd + d] = (sum_v / sum_l) * q4_sig(gate[d]);
}

/* FlashAttention-2 WMMA BF16 prefill SDPA for hd == 256 (BQ=16, BKV=32, 128 threads = 4 warps).
 * Fits in 46.3 KB static smem (2 blocks/SM on sm_86); replaces scalar KV loop with BF16 Tensor Cores! */
__global__ void q4_attn_sdpa_prefill_tc256_kernel(float * __restrict__ ao,
                                                  const float * __restrict__ q_prep,
                                                  const float * __restrict__ qp,
                                                  const __nv_bfloat16 * __restrict__ K_cache,
                                                  const __nv_bfloat16 * __restrict__ V_cache,
                                                  int S, int pos0, int H, int nkv, float scale) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BQ = 16, BKV = 32, HD = 256;
    __shared__ __nv_bfloat16 sQ[BQ][HD];
    __shared__ __nv_bfloat16 sKV[BKV][HD];
    __shared__ float sO[BQ][HD];
    __shared__ float sS[2][BQ][BKV];
    __shared__ __nv_bfloat16 sP[BQ][BKV];
    __shared__ float sM[BQ], sL[BQ], sAl[BQ];

    const int h = blockIdx.x;
    const int q0 = blockIdx.y * BQ;
    const int grp = H / nkv, kh = h / grp;
    const int kvw = nkv * HD, qw = H * (2 * HD);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int idx = tid + u * 128;
        int r = idx >> 6, c4 = (idx & 63) << 2;
        uint2 q2 = make_uint2(0, 0);
        if (q0 + r < S) {
            float4 fv = *reinterpret_cast<const float4 *>(q_prep + ((size_t)(q0 + r) * H + h) * HD + c4);
            __nv_bfloat162 a = __floats2bfloat162_rn(fv.x, fv.y);
            __nv_bfloat162 b = __floats2bfloat162_rn(fv.z, fv.w);
            memcpy(&q2.x, &a, 4); memcpy(&q2.y, &b, 4);
        }
        *reinterpret_cast<uint2 *>(&sQ[r][c4]) = q2;
        *reinterpret_cast<float4 *>(&sO[r][c4]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (tid < BQ) { sM[tid] = -1e30f; sL[tid] = 0.f; }
    __syncthreads();

    const int p_max = pos0 + min(q0 + BQ - 1, S - 1);
    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * HD;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * HD;
    const int n_tile = (wid >> 1) * 16;  /* 0 or 16 */
    const int k_half = wid & 1;          /* 0 or 1 */
    const int wn = wid * 64;             /* 0, 64, 128, 192 */

    for (int p0 = 0; p0 <= p_max; p0 += BKV) {
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int idx = tid + u * 128;
            int r = idx >> 5, c8 = (idx & 31) << 3;
            uint4 k8 = (p0 + r <= p_max)
                ? *reinterpret_cast<const uint4 *>(Kb + (size_t)(p0 + r) * kvw + c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][c8]) = k8;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> accS;
        wmma::fill_fragment(accS, 0.f);
        #pragma unroll
        for (int kk = k_half * 128; kk < (k_half + 1) * 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
            wmma::load_matrix_sync(af, &sQ[0][kk], HD);
            wmma::load_matrix_sync(bf, &sKV[n_tile][kk], HD);
            wmma::mma_sync(accS, af, bf, accS);
        }
        wmma::store_matrix_sync(&sS[k_half][0][n_tile], accS, BKV, wmma::mem_row_major);
        __syncthreads();

        for (int r = wid; r < BQ; r += 4) {
            int pos_r = pos0 + q0 + r;
            float v = (q0 + r < S && p0 + lane <= pos_r)
                ? (sS[0][r][lane] + sS[1][r][lane]) * scale
                : -1e30f;
            float mb = v;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
            float m_old = sM[r];
            float m_new = fmaxf(m_old, mb);
            float al = (m_old > -1e29f && m_new > -1e29f) ? expf(m_old - m_new) : 0.f;
            float p = (v > -1e29f) ? expf(v - m_new) : 0.f;
            float ps = __shfl_sync(0xffffffffu, warp_sum(p), 0);
            sP[r][lane] = __float2bfloat16_rn(p);
            if (!lane) { sM[r] = m_new; sL[r] = sL[r] * al + ps; sAl[r] = al; }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int idx = tid + u * 128;
            int r = idx >> 6, c4 = (idx & 63) << 2;
            float al = sAl[r];
            float4 ov = *reinterpret_cast<const float4 *>(&sO[r][c4]);
            *reinterpret_cast<float4 *>(&sO[r][c4]) = make_float4(ov.x * al, ov.y * al, ov.z * al, ov.w * al);
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int idx = tid + u * 128;
            int r = idx >> 5, c8 = (idx & 31) << 3;
            uint4 v8 = (p0 + r <= p_max)
                ? *reinterpret_cast<const uint4 *>(Vb + (size_t)(p0 + r) * kvw + c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][c8]) = v8;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> pf0, pf1;
        wmma::load_matrix_sync(pf0, &sP[0][0],  BKV);
        wmma::load_matrix_sync(pf1, &sP[0][16], BKV);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO;
            wmma::load_matrix_sync(accO, &sO[0][wn + j * 16], HD, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> vf0, vf1;
            wmma::load_matrix_sync(vf0, &sKV[0][wn + j * 16],  HD);
            wmma::load_matrix_sync(vf1, &sKV[16][wn + j * 16], HD);
            wmma::mma_sync(accO, pf0, vf0, accO);
            wmma::mma_sync(accO, pf1, vf1, accO);
            wmma::store_matrix_sync(&sO[0][wn + j * 16], accO, HD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int idx = tid + u * 128;
        int r = idx >> 6, c4 = (idx & 63) << 2;
        if (q0 + r < S) {
            float invl = (sL[r] > 0.f) ? (1.f / sL[r]) : 0.f;
            float4 ov = *reinterpret_cast<const float4 *>(&sO[r][c4]);
            float4 gv = *reinterpret_cast<const float4 *>(qp + (size_t)(q0 + r) * qw + (size_t)h * (2 * HD) + HD + c4);
            *reinterpret_cast<float4 *>(ao + ((size_t)(q0 + r) * H + h) * HD + c4) = make_float4(
                ov.x * invl * q4_sig(gv.x), ov.y * invl * q4_sig(gv.y),
                ov.z * invl * q4_sig(gv.z), ov.w * invl * q4_sig(gv.w));
        }
    }
#else
    (void)ao; (void)q_prep; (void)qp; (void)K_cache; (void)V_cache; (void)S; (void)pos0; (void)H; (void)nkv; (void)scale;
#endif
}

/* 2-token-per-block GQA-grouped BF16 prefill SDPA + fused sigmoid gate:
 * Grid = (nkv, ceil(S/2)), Block = 256 (8 warps = 1 warp per query head).
 * Reads each KV head ONCE for 2 query tokens x 8 GQA heads (16x less KV HBM traffic!). */
__global__ void q4_attn_sdpa_prefill_gqa_kernel(float * __restrict__ ao,
                                                const float * __restrict__ q_prep,
                                                const float * __restrict__ qp,
                                                const __nv_bfloat16 * __restrict__ K_cache,
                                                const __nv_bfloat16 * __restrict__ V_cache,
                                                int S, int pos0, int H, int nkv, int hd, float scale) {
    int kh = blockIdx.x;
    int t0 = blockIdx.y * 2;
    int t1 = t0 + 1;
    int has1 = (t1 < S);
    int pos0_t = pos0 + t0;
    int pos1_t = pos0 + t1;
    int p_end = has1 ? pos1_t : pos0_t;
    int grp = H / nkv, kvw = nkv * hd, qw = H * hd * 2;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n8 = hd >> 3;
    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * hd;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * hd;

    extern __shared__ uint4 sm4[];
    __nv_bfloat16 *sk = reinterpret_cast<__nv_bfloat16 *>(sm4);
    __nv_bfloat16 *sv = sk + hd;

    int active = (wid < grp);
    int h = kh * grp + wid;
    float qr0[8], qr1[8], acc0[8], acc1[8];
    const float *qh0 = active ? (q_prep + ((size_t)t0 * H + h) * hd) : nullptr;
    const float *qh1 = (active && has1) ? (q_prep + ((size_t)t1 * H + h) * hd) : nullptr;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int d = lane + u * 32;
        qr0[u] = (active && d < hd) ? qh0[d] : 0.f;
        qr1[u] = (active && has1 && d < hd) ? qh1[d] : 0.f;
        acc0[u] = 0.f;
        acc1[u] = 0.f;
    }
    float m0 = -1e30f, l0 = 0.f;
    float m1 = -1e30f, l1 = 0.f;

    for (int p = 0; p <= p_end; p++) {
        const uint4 *kp8 = reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw);
        const uint4 *vp8 = reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw);
        for (int i = tid; i < n8; i += blockDim.x) {
            reinterpret_cast<uint4 *>(sk)[i] = kp8[i];
            reinterpret_cast<uint4 *>(sv)[i] = vp8[i];
        }
        __syncthreads();
        if (active) {
            if (p <= pos0_t) {
                float dot = 0.f;
                #pragma unroll
                for (int u = 0; u < 8; u++) { int d = lane + u * 32; if (d < hd) dot += qr0[u] * __bfloat162float(sk[d]); }
                dot = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
                float mn = fmaxf(m0, dot);
                float al = (m0 > -1e29f) ? expf(m0 - mn) : 0.f;
                float bt = expf(dot - mn);
                l0 = l0 * al + bt; m0 = mn;
                #pragma unroll
                for (int u = 0; u < 8; u++) { int d = lane + u * 32; if (d < hd) acc0[u] = acc0[u] * al + bt * __bfloat162float(sv[d]); }
            }
            if (has1) {
                float dot = 0.f;
                #pragma unroll
                for (int u = 0; u < 8; u++) { int d = lane + u * 32; if (d < hd) dot += qr1[u] * __bfloat162float(sk[d]); }
                dot = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
                float mn = fmaxf(m1, dot);
                float al = (m1 > -1e29f) ? expf(m1 - mn) : 0.f;
                float bt = expf(dot - mn);
                l1 = l1 * al + bt; m1 = mn;
                #pragma unroll
                for (int u = 0; u < 8; u++) { int d = lane + u * 32; if (d < hd) acc1[u] = acc1[u] * al + bt * __bfloat162float(sv[d]); }
            }
        }
        __syncthreads();
    }
    if (active) {
        float inv0 = 1.f / l0;
        const float *gate0 = qp + (size_t)t0 * qw + (size_t)h * hd * 2 + hd;
        float *out0 = ao + ((size_t)t0 * H + h) * hd;
        #pragma unroll
        for (int u = 0; u < 8; u++) { int d = lane + u * 32; if (d < hd) out0[d] = (acc0[u] * inv0) * q4_sig(gate0[d]); }
        if (has1) {
            float inv1 = 1.f / l1;
            const float *gate1 = qp + (size_t)t1 * qw + (size_t)h * hd * 2 + hd;
            float *out1 = ao + ((size_t)t1 * H + h) * hd;
            #pragma unroll
            for (int u = 0; u < 8; u++) { int d = lane + u * 32; if (d < hd) out1[d] = (acc1[u] * inv1) * q4_sig(gate1[d]); }
        }
    }
}

/* Online-softmax SDPA + fused sigmoid output gate (dense when complete_groups <= group_budget).
 * Grid: (H, S), Block: 128 (4 warps split KV positions, merge in smem). */
__global__ void q4_attn_sdpa_dense_kernel(float * __restrict__ ao,
                                          const float * __restrict__ q_prep,
                                          const float * __restrict__ qp,
                                          const __nv_bfloat16 * __restrict__ K_cache,
                                          const __nv_bfloat16 * __restrict__ V_cache,
                                          int S, int pos0, const int * __restrict__ d_pos,
                                          int H, int nkv, int hd, float scale) {
    int h = blockIdx.x, t = blockIdx.y;
    int pos = (d_pos ? *d_pos : pos0) + t;
    int grp = H / nkv, kh = h / grp, kvw = nkv * hd, qw = H * hd * 2;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const float *q = q_prep + ((size_t)t * H + h) * hd;
    const float *gate = qp + (size_t)t * qw + (size_t)h * hd * 2 + hd;
    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * hd;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * hd;
    float *out = ao + ((size_t)t * H + h) * hd;

    extern __shared__ float smem[]; /* [4 * hd + 8] */
    float *w_out = smem + wid * hd;
    float *w_m = smem + 4 * hd;
    float *w_l = w_m + 4;

    /* Each warp maintains online softmax over its strided slice of p in [0..pos] */
    float m = -1e30f, l = 0.f;
    for (int d = lane; d < hd; d += 32) w_out[d] = 0.f;
    for (int p = wid; p <= pos; p += 4) {
        const __nv_bfloat16 *kp = Kb + (size_t)p * kvw;
        float dot = 0.f;
        for (int d = lane; d < hd; d += 32) dot += q[d] * __bfloat162float(kp[d]);
        dot = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m, dot);
        float alpha = (m > -1e29f) ? expf(m - m_new) : 0.f;
        float beta = expf(dot - m_new);
        l = l * alpha + beta;
        m = m_new;
        const __nv_bfloat16 *vp = Vb + (size_t)p * kvw;
        for (int d = lane; d < hd; d += 32) w_out[d] = w_out[d] * alpha + beta * __bfloat162float(vp[d]);
    }
    if (!lane) { w_m[wid] = m; w_l[wid] = l; }
    __syncthreads();

    /* Merge 4 warps across hd threads */
    float gm = fmaxf(fmaxf(w_m[0], w_m[1]), fmaxf(w_m[2], w_m[3]));
    float c0 = (w_l[0] > 0.f) ? expf(w_m[0] - gm) : 0.f;
    float c1 = (w_l[1] > 0.f) ? expf(w_m[1] - gm) : 0.f;
    float c2 = (w_l[2] > 0.f) ? expf(w_m[2] - gm) : 0.f;
    float c3 = (w_l[3] > 0.f) ? expf(w_m[3] - gm) : 0.f;
    float invl = 1.f / (w_l[0] * c0 + w_l[1] * c1 + w_l[2] * c2 + w_l[3] * c3);
    for (int d = tid; d < hd; d += blockDim.x) {
        float v = (smem[0 * hd + d] * c0 + smem[1 * hd + d] * c1
                 + smem[2 * hd + d] * c2 + smem[3 * hd + d] * c3) * invl;
        out[d] = v * q4_sig(gate[d]);
    }
}

static __device__ __forceinline__ uint32_t q4_f32_to_ordered_u32(float f) {
    if (!(f == f) || f == 0.f) f = 0.f; /* canonicalize NaN and -0.0f -> +0.0f */
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

/* QSA sparse selection kernel (launched when pos0+S-1 exceeds indexer_budget).
 * 1 block of 256 threads (8 warps) per token t:
 *   1. Prep indexer Q (RMSNorm + RoPE) in shared memory.
 *   2. Score all complete_groups with 1 warp/group coalesced float4 loads.
 *   3. 4-pass 8-bit parallel radix-select for exact top group_budget threshold + tie quota.
 *   4. Chunked ascending ballot-emit of top group_budget*iratio + tail into sel_toks.
 * Matches CPU qwen4.c selection + tie-breaking (lowest group index) and ascending order. */
__global__ void q4_qsa_select_kernel(int * __restrict__ sel_toks, int * __restrict__ sel_cnt,
                                     const float * __restrict__ iqk,
                                     const __nv_bfloat16 * __restrict__ k_comp,
                                     const float * __restrict__ idx_qn,
                                     const float * __restrict__ inv,
                                     float * __restrict__ gsc_buf,
                                     int S, int pos0, const int * __restrict__ d_pos,
                                     int inh, int ihd, int iratio, int ibudget,
                                     int rdim, float eps, int max_groups, int max_sel) {
    int t = blockIdx.x;
    int pos = (d_pos ? *d_pos : pos0) + t;
    int complete_groups = (pos + 1) / iratio;
    int group_budget = ibudget / iratio;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    int *dst = sel_toks + (size_t)t * max_sel;

    if (complete_groups <= group_budget) {
        for (int p = tid; p <= pos; p += blockDim.x) dst[p] = p;
        if (!tid) sel_cnt[t] = pos + 1;
        return;
    }
    if (group_budget <= 0) {
        if (!tid) {
            int tail_cnt = (pos + 1) - complete_groups * iratio;
            for (int r = 0; r < tail_cnt; r++) dst[r] = complete_groups * iratio + r;
            sel_cnt[t] = tail_cnt;
        }
        return;
    }

    int idx_w = (inh + 1) * ihd;
    __shared__ __align__(16) float iq[16 * 128];
    __shared__ float sm[8];
    __shared__ int hist[256];
    __shared__ int s_warp_cnt[8];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem, s_out, s_eq_rem;

    for (int h = 0; h < inh; h++) {
        const float *qsrc = iqk + (size_t)t * idx_w + (size_t)h * ihd;
        float *qdst = iq + h * ihd;
        float ss = 0.f;
        for (int d = tid; d < ihd; d += blockDim.x) { float v = qsrc[d]; ss += v * v; }
        ss = warp_sum(ss);
        if (!lane) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = warp_sum((lane < nwarps) ? sm[lane] : 0.f);
            if (!lane) sm[0] = rsqrtf(tot / (float)ihd + eps);
        }
        __syncthreads();
        float invn = sm[0];
        for (int d = tid; d < ihd; d += blockDim.x) qdst[d] = qsrc[d] * invn * idx_qn[d];
        __syncthreads();
        dev_rope_apply(qdst, pos, inv, rdim, tid, blockDim.x);
        __syncthreads();
    }

    uint32_t *gkey = reinterpret_cast<uint32_t *>(gsc_buf + (size_t)t * max_groups);
    float inv_sqrt = rsqrtf((float)ihd);
    if ((ihd & 3) == 0 && ihd <= 128) {
        int n4 = ihd >> 2;
        for (int g = wid; g < complete_groups; g += nwarps) {
            const uint2 *kc2 = reinterpret_cast<const uint2 *>(k_comp + (size_t)g * ihd);
            uint2 raw = (lane < n4) ? kc2[lane] : make_uint2(0, 0);
            __nv_bfloat162 b0, b1;
            memcpy(&b0, &raw.x, 4); memcpy(&b1, &raw.y, 4);
            float2 k0 = __bfloat1622float2(b0), k1 = __bfloat1622float2(b1);
            float tot = 0.f;
            for (int h = 0; h < inh; h++) {
                const float4 *qh4 = reinterpret_cast<const float4 *>(iq + h * ihd);
                float4 qv = (lane < n4) ? qh4[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
                float dot = warp_sum(qv.x * k0.x + qv.y * k0.y + qv.z * k1.x + qv.w * k1.y);
                if (!lane && dot > 0.f) tot += dot;
            }
            if (!lane) gkey[g] = q4_f32_to_ordered_u32(tot * inv_sqrt);
        }
    } else {
        for (int g = wid; g < complete_groups; g += nwarps) {
            const __nv_bfloat16 *kc = k_comp + (size_t)g * ihd;
            float tot = 0.f;
            for (int h = 0; h < inh; h++) {
                const float *qh = iq + h * ihd;
                float dot = 0.f;
                for (int d = lane; d < ihd; d += 32) dot += qh[d] * __bfloat162float(kc[d]);
                dot = warp_sum(dot);
                if (!lane && dot > 0.f) tot += dot;
            }
            if (!lane) gkey[g] = q4_f32_to_ordered_u32(tot * inv_sqrt);
        }
    }
    if (!tid) {
        s_prefix = 0u;
        s_rem = group_budget;
    }
    __syncthreads();

    /* 4-pass 8-bit parallel radix-select for the group_budget-th largest key */
    for (int pass = 0; pass < 4; pass++) {
        int shift = 24 - pass * 8;
        uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        uint32_t pref = s_prefix;
        hist[tid] = 0;
        __syncthreads();

        for (int g = tid; g < complete_groups; g += blockDim.x) {
            uint32_t k = gkey[g];
            if ((k & mask) == pref) atomicAdd(&hist[(k >> shift) & 0xffu], 1);
        }
        __syncthreads();

        if (!tid) {
            int rem = s_rem;
            for (int b = 255; b >= 0; b--) {
                int c = hist[b];
                if (c >= rem) {
                    s_prefix = pref | ((uint32_t)b << shift);
                    s_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    /* Chunked ascending emit: take all key > thresh, and first s_rem occurrences of key == thresh */
    if (!tid) {
        s_out = 0;
        s_eq_rem = s_rem;
    }
    __syncthreads();
    uint32_t thresh = s_prefix;
    uint32_t lane_mask_lt = (1u << lane) - 1u;

    for (int base = 0; base < complete_groups; base += blockDim.x) {
        int eq_rem_now = s_eq_rem;
        int out_base = s_out;
        int g = base + tid;
        int valid = (g < complete_groups);
        uint32_t k = valid ? gkey[g] : 0u;
        int is_gt = valid && (k > thresh);
        int is_eq = valid && (k == thresh);

        unsigned eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        int eq_rank_in_warp = __popc(eq_ballot & lane_mask_lt);
        if (!lane) s_warp_cnt[wid] = __popc(eq_ballot);
        __syncthreads();

        int take_eq = 0;
        if (is_eq && eq_rem_now > 0) {
            int eq_before = 0;
            for (int w = 0; w < wid; w++) eq_before += s_warp_cnt[w];
            if (eq_before + eq_rank_in_warp < eq_rem_now) take_eq = 1;
        }
        if (!tid && eq_rem_now > 0) {
            int chunk_eq = 0;
            for (int w = 0; w < nwarps; w++) chunk_eq += s_warp_cnt[w];
            s_eq_rem = (chunk_eq >= eq_rem_now) ? 0 : (eq_rem_now - chunk_eq);
        }
        __syncthreads();

        int take = is_gt || take_eq;
        unsigned tk_ballot = __ballot_sync(0xffffffffu, take);
        int tk_rank_in_warp = __popc(tk_ballot & lane_mask_lt);
        if (!lane) s_warp_cnt[wid] = __popc(tk_ballot);
        __syncthreads();

        if (take) {
            int tk_before = 0;
            for (int w = 0; w < wid; w++) tk_before += s_warp_cnt[w];
            int slot = out_base + tk_before + tk_rank_in_warp;
            int tok0 = g * iratio;
            int dst0 = slot * iratio;
            for (int r = 0; r < iratio; r++) dst[dst0 + r] = tok0 + r;
        }
        if (!tid) {
            int chunk_tk = 0;
            for (int w = 0; w < nwarps; w++) chunk_tk += s_warp_cnt[w];
            s_out = out_base + chunk_tk;
        }
        __syncthreads();
    }

    if (!tid) {
        int n_sel = s_out * iratio;
        int tail_cnt = (pos + 1) - complete_groups * iratio;
        for (int r = 0; r < tail_cnt; r++) dst[n_sel++] = complete_groups * iratio + r;
        sel_cnt[t] = n_sel;
    }
}

/* S=1 multi-block QSA group scorer: saturates all SMs reading k_comp[complete_groups, ihd] at full HBM BW.
 * Grid = (64), Block = 256 (8 warps/block = 512 warps total, 1 warp/group coalesced float4 loads). */
__global__ void q4_qsa_score_s1_kernel(const float * __restrict__ iqk,
                                       const __nv_bfloat16 * __restrict__ k_comp,
                                       const float * __restrict__ idx_qn,
                                       const float * __restrict__ inv,
                                       float * __restrict__ gsc_buf,
                                       int pos0, const int * __restrict__ d_pos,
                                       int inh, int ihd, int iratio, int ibudget,
                                       int rdim, float eps) {
    int pos = d_pos ? *d_pos : pos0;
    int complete_groups = (pos + 1) / iratio;
    int group_budget = ibudget / iratio;
    if (complete_groups <= group_budget || group_budget <= 0) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    int gwid = blockIdx.x * nwarps + wid;
    int gstride = gridDim.x * nwarps;

    __shared__ __align__(16) float iq[16 * 128];
    __shared__ float sm[8];
    for (int h = 0; h < inh; h++) {
        const float *qsrc = iqk + (size_t)h * ihd;
        float *qdst = iq + h * ihd;
        float ss = 0.f;
        for (int d = tid; d < ihd; d += blockDim.x) { float v = qsrc[d]; ss += v * v; }
        ss = warp_sum(ss);
        if (!lane) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = warp_sum((lane < nwarps) ? sm[lane] : 0.f);
            if (!lane) sm[0] = rsqrtf(tot / (float)ihd + eps);
        }
        __syncthreads();
        float invn = sm[0];
        for (int d = tid; d < ihd; d += blockDim.x) qdst[d] = qsrc[d] * invn * idx_qn[d];
        __syncthreads();
        dev_rope_apply(qdst, pos, inv, rdim, tid, blockDim.x);
        __syncthreads();
    }

    uint32_t *gkey = reinterpret_cast<uint32_t *>(gsc_buf);
    float inv_sqrt = rsqrtf((float)ihd);
    if ((ihd & 3) == 0 && ihd <= 128) {
        int n4 = ihd >> 2;
        for (int g = gwid; g < complete_groups; g += gstride) {
            const uint2 *kc2 = reinterpret_cast<const uint2 *>(k_comp + (size_t)g * ihd);
            uint2 raw = (lane < n4) ? kc2[lane] : make_uint2(0, 0);
            __nv_bfloat162 b0, b1;
            memcpy(&b0, &raw.x, 4); memcpy(&b1, &raw.y, 4);
            float2 k0 = __bfloat1622float2(b0), k1 = __bfloat1622float2(b1);
            float tot = 0.f;
            for (int h = 0; h < inh; h++) {
                const float4 *qh4 = reinterpret_cast<const float4 *>(iq + h * ihd);
                float4 qv = (lane < n4) ? qh4[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
                float dot = warp_sum(qv.x * k0.x + qv.y * k0.y + qv.z * k1.x + qv.w * k1.y);
                if (!lane && dot > 0.f) tot += dot;
            }
            if (!lane) gkey[g] = q4_f32_to_ordered_u32(tot * inv_sqrt);
        }
    } else {
        for (int g = gwid; g < complete_groups; g += gstride) {
            const __nv_bfloat16 *kc = k_comp + (size_t)g * ihd;
            float tot = 0.f;
            for (int h = 0; h < inh; h++) {
                const float *qh = iq + h * ihd;
                float dot = 0.f;
                for (int d = lane; d < ihd; d += 32) dot += qh[d] * __bfloat162float(kc[d]);
                dot = warp_sum(dot);
                if (!lane && dot > 0.f) tot += dot;
            }
            if (!lane) gkey[g] = q4_f32_to_ordered_u32(tot * inv_sqrt);
        }
    }
}

/* S=1 1024-thread (32-warp) parallel radix-select + ascending ballot-emit over pre-scored gkey[]. */
__global__ void q4_qsa_topk_s1_kernel(int * __restrict__ sel_toks, int * __restrict__ sel_cnt,
                                      const float * __restrict__ gsc_buf,
                                      int pos0, const int * __restrict__ d_pos,
                                      int iratio, int ibudget) {
    int pos = d_pos ? *d_pos : pos0;
    int complete_groups = (pos + 1) / iratio;
    int group_budget = ibudget / iratio;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    if (complete_groups <= group_budget) {
        for (int p = tid; p <= pos; p += blockDim.x) sel_toks[p] = p;
        if (!tid) sel_cnt[0] = pos + 1;
        return;
    }
    if (group_budget <= 0) {
        if (!tid) {
            int tail_cnt = (pos + 1) - complete_groups * iratio;
            for (int r = 0; r < tail_cnt; r++) sel_toks[r] = complete_groups * iratio + r;
            sel_cnt[0] = tail_cnt;
        }
        return;
    }

    const uint32_t *gkey = reinterpret_cast<const uint32_t *>(gsc_buf);
    __shared__ int hist[256];
    __shared__ int s_warp_cnt[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem, s_out, s_eq_rem, s_chunk_tot;

    if (!tid) {
        s_prefix = 0u;
        s_rem = group_budget;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; pass++) {
        int shift = 24 - pass * 8;
        uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        uint32_t pref = s_prefix;
        if (tid < 256) hist[tid] = 0;
        __syncthreads();

        for (int g = tid; g < complete_groups; g += blockDim.x) {
            uint32_t k = gkey[g];
            if ((k & mask) == pref) atomicAdd(&hist[(k >> shift) & 0xffu], 1);
        }
        __syncthreads();

        if (!tid) {
            int rem = s_rem;
            for (int b = 255; b >= 0; b--) {
                int c = hist[b];
                if (c >= rem) {
                    s_prefix = pref | ((uint32_t)b << shift);
                    s_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    if (!tid) {
        s_out = 0;
        s_eq_rem = s_rem;
    }
    __syncthreads();
    uint32_t thresh = s_prefix;
    uint32_t lane_mask_lt = (1u << lane) - 1u;

    for (int base = 0; base < complete_groups; base += blockDim.x) {
        int eq_rem_now = s_eq_rem;
        int out_base = s_out;
        int g = base + tid;
        int valid = (g < complete_groups);
        uint32_t k = valid ? gkey[g] : 0u;
        int is_gt = valid && (k > thresh);
        int is_eq = valid && (k == thresh);

        unsigned eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        int eq_rank_in_warp = __popc(eq_ballot & lane_mask_lt);
        if (!lane) s_warp_cnt[wid] = __popc(eq_ballot);
        __syncthreads();

        if (wid == 0) {
            int v = s_warp_cnt[lane];
            int x = v;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, x, off);
                if (lane >= off) x += n;
            }
            s_warp_cnt[lane] = x - v;
            if (lane == 31) s_chunk_tot = x;
        }
        __syncthreads();

        int take_eq = (is_eq && eq_rem_now > 0 && (s_warp_cnt[wid] + eq_rank_in_warp < eq_rem_now));
        if (!tid && eq_rem_now > 0) {
            int chunk_eq = s_chunk_tot;
            s_eq_rem = (chunk_eq >= eq_rem_now) ? 0 : (eq_rem_now - chunk_eq);
        }
        __syncthreads();

        int take = is_gt || take_eq;
        unsigned tk_ballot = __ballot_sync(0xffffffffu, take);
        int tk_rank_in_warp = __popc(tk_ballot & lane_mask_lt);
        if (!lane) s_warp_cnt[wid] = __popc(tk_ballot);
        __syncthreads();

        if (wid == 0) {
            int v = s_warp_cnt[lane];
            int x = v;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, x, off);
                if (lane >= off) x += n;
            }
            s_warp_cnt[lane] = x - v;
            if (lane == 31) s_chunk_tot = x;
        }
        __syncthreads();

        if (take) {
            int slot = out_base + s_warp_cnt[wid] + tk_rank_in_warp;
            int tok0 = g * iratio;
            int dst0 = slot * iratio;
            for (int r = 0; r < iratio; r++) sel_toks[dst0 + r] = tok0 + r;
        }
        if (!tid) s_out = out_base + s_chunk_tot;
        __syncthreads();
    }

    if (!tid) {
        int n_sel = s_out * iratio;
        int tail_cnt = (pos + 1) - complete_groups * iratio;
        for (int r = 0; r < tail_cnt; r++) sel_toks[n_sel++] = complete_groups * iratio + r;
        sel_cnt[0] = n_sel;
    }
}

__global__ void q4_attn_sdpa_sparse_kernel(float * __restrict__ ao,
                                           const float * __restrict__ q_prep,
                                           const float * __restrict__ qp,
                                           const __nv_bfloat16 * __restrict__ K_cache,
                                           const __nv_bfloat16 * __restrict__ V_cache,
                                           const int * __restrict__ sel_toks,
                                           const int * __restrict__ sel_cnt,
                                           int S, int H, int nkv, int hd, float scale, int max_sel) {
    int h = blockIdx.x, t = blockIdx.y;
    int n_sel = sel_cnt[t];
    const int *stoks = sel_toks + (size_t)t * max_sel;
    int grp = H / nkv, kh = h / grp, kvw = nkv * hd, qw = H * hd * 2;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const float *q = q_prep + ((size_t)t * H + h) * hd;
    const float *gate = qp + (size_t)t * qw + (size_t)h * hd * 2 + hd;
    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * hd;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * hd;
    float *out = ao + ((size_t)t * H + h) * hd;

    extern __shared__ float smem[];
    float *w_out = smem + wid * hd;
    float *w_m = smem + 4 * hd;
    float *w_l = w_m + 4;

    float m = -1e30f, l = 0.f;
    for (int d = lane; d < hd; d += 32) w_out[d] = 0.f;
    for (int i = wid; i < n_sel; i += 4) {
        int p = stoks[i];
        const __nv_bfloat16 *kp = Kb + (size_t)p * kvw;
        float dot = 0.f;
        for (int d = lane; d < hd; d += 32) dot += q[d] * __bfloat162float(kp[d]);
        dot = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m, dot);
        float alpha = (m > -1e29f) ? expf(m - m_new) : 0.f;
        float beta = expf(dot - m_new);
        l = l * alpha + beta;
        m = m_new;
        const __nv_bfloat16 *vp = Vb + (size_t)p * kvw;
        for (int d = lane; d < hd; d += 32) w_out[d] = w_out[d] * alpha + beta * __bfloat162float(vp[d]);
    }
    if (!lane) { w_m[wid] = m; w_l[wid] = l; }
    __syncthreads();

    float gm = fmaxf(fmaxf(w_m[0], w_m[1]), fmaxf(w_m[2], w_m[3]));
    float c0 = (w_l[0] > 0.f) ? expf(w_m[0] - gm) : 0.f;
    float c1 = (w_l[1] > 0.f) ? expf(w_m[1] - gm) : 0.f;
    float c2 = (w_l[2] > 0.f) ? expf(w_m[2] - gm) : 0.f;
    float c3 = (w_l[3] > 0.f) ? expf(w_m[3] - gm) : 0.f;
    float invl = 1.f / (w_l[0] * c0 + w_l[1] * c1 + w_l[2] * c2 + w_l[3] * c3);
    for (int d = tid; d < hd; d += blockDim.x) {
        float v = (smem[0 * hd + d] * c0 + smem[1 * hd + d] * c1
                 + smem[2 * hd + d] * c2 + smem[3 * hd + d] * c3) * invl;
        out[d] = v * q4_sig(gate[d]);
    }
}

/* GQA-grouped tiled sparse prefill SDPA (BF16 KV, BKV=8, 8 KB smem for hd=256) + fused sigmoid gate:
 * Grid = (nkv, S), Block = 256 (8 warps = 1 warp/query head).
 * Reads 8 BF16 KV pairs per barrier with 128-bit coalesced uint4 loads (1 warp/row for hd=256)
 * and bank-conflict-free bfloat162 smem reads across all GQA query heads! */
__global__ void q4_attn_sdpa_sparse_gqa_kernel(float * __restrict__ ao,
                                               const float * __restrict__ q_prep,
                                               const float * __restrict__ qp,
                                               const __nv_bfloat16 * __restrict__ K_cache,
                                               const __nv_bfloat16 * __restrict__ V_cache,
                                               const int * __restrict__ sel_toks,
                                               const int * __restrict__ sel_cnt,
                                               int S, int H, int nkv, int hd, float scale, int max_sel) {
    int kh = blockIdx.x, t = blockIdx.y;
    int n_sel = sel_cnt[t];
    const int *stoks = sel_toks + (size_t)t * max_sel;
    int grp = H / nkv, kvw = nkv * hd, qw = H * hd * 2;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n8 = hd >> 3, n2 = hd >> 1;
    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * hd;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * hd;

    extern __shared__ uint4 sm4[];
    __nv_bfloat16 *sk = reinterpret_cast<__nv_bfloat16 *>(sm4);
    __nv_bfloat16 *sv = sk + 8 * hd;

    int active = (wid < grp);
    int h = kh * grp + wid;
    float2 qr[4], acc[4];
    const float2 *qh2 = active ? reinterpret_cast<const float2 *>(q_prep + ((size_t)t * H + h) * hd) : nullptr;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int p2 = lane + u * 32;
        qr[u] = (active && p2 < n2) ? qh2[p2] : make_float2(0.f, 0.f);
        acc[u] = make_float2(0.f, 0.f);
    }
    float m = -1e30f, l = 0.f;

    for (int base = 0; base < n_sel; base += 8) {
        int cnt = n_sel - base;
        if (cnt > 8) cnt = 8;
        if (hd == 256) {
            int r = wid, c8 = lane;
            if (r < cnt) {
                int p = stoks[base + r];
                reinterpret_cast<uint4 *>(sk + r * 256)[c8] = reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw)[c8];
                reinterpret_cast<uint4 *>(sv + r * 256)[c8] = reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw)[c8];
            }
        } else {
            for (int idx = tid; idx < cnt * n8; idx += blockDim.x) {
                int r = idx / n8, c8 = idx - r * n8;
                int p = stoks[base + r];
                reinterpret_cast<uint4 *>(sk + r * hd)[c8] = reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw)[c8];
                reinterpret_cast<uint4 *>(sv + r * hd)[c8] = reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw)[c8];
            }
        }
        __syncthreads();
        if (active) {
            for (int r = 0; r < cnt; r++) {
                const __nv_bfloat162 *kr2 = reinterpret_cast<const __nv_bfloat162 *>(sk + r * hd);
                const __nv_bfloat162 *vr2 = reinterpret_cast<const __nv_bfloat162 *>(sv + r * hd);
                float dot = 0.f;
                if (hd == 256) {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        float2 kv = __bfloat1622float2(kr2[lane + u * 32]);
                        dot += qr[u].x * kv.x + qr[u].y * kv.y;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        int p2 = lane + u * 32;
                        if (p2 < n2) {
                            float2 kv = __bfloat1622float2(kr2[p2]);
                            dot += qr[u].x * kv.x + qr[u].y * kv.y;
                        }
                    }
                }
                dot = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
                float mn = fmaxf(m, dot);
                float al = (m > -1e29f) ? expf(m - mn) : 0.f;
                float bt = expf(dot - mn);
                l = l * al + bt;
                m = mn;
                if (hd == 256) {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        float2 vv = __bfloat1622float2(vr2[lane + u * 32]);
                        acc[u].x = acc[u].x * al + bt * vv.x;
                        acc[u].y = acc[u].y * al + bt * vv.y;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        int p2 = lane + u * 32;
                        if (p2 < n2) {
                            float2 vv = __bfloat1622float2(vr2[p2]);
                            acc[u].x = acc[u].x * al + bt * vv.x;
                            acc[u].y = acc[u].y * al + bt * vv.y;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        float inv = (l > 0.f) ? (1.f / l) : 0.f;
        const float2 *gate2 = reinterpret_cast<const float2 *>(qp + (size_t)t * qw + (size_t)h * hd * 2 + hd);
        float2 *out2 = reinterpret_cast<float2 *>(ao + ((size_t)t * H + h) * hd);
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int p2 = lane + u * 32;
            if (p2 < n2) {
                float2 g = gate2[p2];
                out2[p2] = make_float2((acc[u].x * inv) * q4_sig(g.x),
                                       (acc[u].y * inv) * q4_sig(g.y));
            }
        }
    }
}

/* Split-K GQA-grouped tiled sparse prefill SDPA (BF16 KV, BKV=8) for small S (2..48) to saturate all SMs.
 * Grid = (nkv, S, SPLIT), Block = 256 (8 warps = 1 warp/query head), BKV = 8. */
__global__ void q4_attn_sdpa_sparse_gqa_splitk_kernel(float * __restrict__ part_buf,
                                                      const float * __restrict__ q_prep,
                                                      const __nv_bfloat16 * __restrict__ K_cache,
                                                      const __nv_bfloat16 * __restrict__ V_cache,
                                                      const int * __restrict__ sel_toks,
                                                      const int * __restrict__ sel_cnt,
                                                      int S, int H, int nkv, int hd, int SPLIT,
                                                      float scale, int max_sel) {
    int kh = blockIdx.x, t = blockIdx.y, sp = blockIdx.z;
    int n_sel = sel_cnt[t];
    const int *stoks = sel_toks + (size_t)t * max_sel;
    int chunk = (n_sel + SPLIT - 1) / SPLIT;
    int beg = sp * chunk;
    int end = beg + chunk;
    if (end > n_sel) end = n_sel;

    int grp = H / nkv, kvw = nkv * hd;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n8 = hd >> 3, n2 = hd >> 1;
    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * hd;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * hd;

    extern __shared__ uint4 sm4[];
    __nv_bfloat16 *sk = reinterpret_cast<__nv_bfloat16 *>(sm4);
    __nv_bfloat16 *sv = sk + 8 * hd;

    int active = (wid < grp);
    int h = kh * grp + wid;
    float2 qr[4], acc[4];
    const float2 *qh2 = active ? reinterpret_cast<const float2 *>(q_prep + ((size_t)t * H + h) * hd) : nullptr;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int p2 = lane + u * 32;
        qr[u] = (active && p2 < n2) ? qh2[p2] : make_float2(0.f, 0.f);
        acc[u] = make_float2(0.f, 0.f);
    }
    float m = -1e30f, l = 0.f;

    for (int base = beg; base < end; base += 8) {
        int cnt = end - base;
        if (cnt > 8) cnt = 8;
        if (hd == 256) {
            int r = wid, c8 = lane;
            if (r < cnt) {
                int p = stoks[base + r];
                reinterpret_cast<uint4 *>(sk + r * 256)[c8] = reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw)[c8];
                reinterpret_cast<uint4 *>(sv + r * 256)[c8] = reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw)[c8];
            }
        } else {
            for (int idx = tid; idx < cnt * n8; idx += blockDim.x) {
                int r = idx / n8, c8 = idx - r * n8;
                int p = stoks[base + r];
                reinterpret_cast<uint4 *>(sk + r * hd)[c8] = reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw)[c8];
                reinterpret_cast<uint4 *>(sv + r * hd)[c8] = reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw)[c8];
            }
        }
        __syncthreads();
        if (active) {
            for (int r = 0; r < cnt; r++) {
                const __nv_bfloat162 *kr2 = reinterpret_cast<const __nv_bfloat162 *>(sk + r * hd);
                const __nv_bfloat162 *vr2 = reinterpret_cast<const __nv_bfloat162 *>(sv + r * hd);
                float dot = 0.f;
                if (hd == 256) {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        float2 kv = __bfloat1622float2(kr2[lane + u * 32]);
                        dot += qr[u].x * kv.x + qr[u].y * kv.y;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        int p2 = lane + u * 32;
                        if (p2 < n2) {
                            float2 kv = __bfloat1622float2(kr2[p2]);
                            dot += qr[u].x * kv.x + qr[u].y * kv.y;
                        }
                    }
                }
                dot = __shfl_sync(0xffffffffu, warp_sum(dot), 0) * scale;
                float mn = fmaxf(m, dot);
                float al = (m > -1e29f) ? expf(m - mn) : 0.f;
                float bt = expf(dot - mn);
                l = l * al + bt;
                m = mn;
                if (hd == 256) {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        float2 vv = __bfloat1622float2(vr2[lane + u * 32]);
                        acc[u].x = acc[u].x * al + bt * vv.x;
                        acc[u].y = acc[u].y * al + bt * vv.y;
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; u++) {
                        int p2 = lane + u * 32;
                        if (p2 < n2) {
                            float2 vv = __bfloat1622float2(vr2[p2]);
                            acc[u].x = acc[u].x * al + bt * vv.x;
                            acc[u].y = acc[u].y * al + bt * vv.y;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        size_t stride = (size_t)(hd + 2);
        float *dst = part_buf + ((((size_t)t * H + h) * SPLIT) + sp) * stride;
        if (!lane) { dst[0] = m; dst[1] = l; }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int p2 = lane + u * 32;
            if (p2 < n2) {
                dst[2 + p2 * 2]     = acc[u].x;
                dst[2 + p2 * 2 + 1] = acc[u].y;
            }
        }
    }
}

__global__ void q4_attn_sdpa_sparse_reduce_kernel(float * __restrict__ ao,
                                                  const float * __restrict__ part_buf,
                                                  const float * __restrict__ qp,
                                                  int H, int hd, int SPLIT) {
    int h = blockIdx.x, t = blockIdx.y;
    int d = threadIdx.x;
    if (d >= hd) return;
    int qw = H * hd * 2;
    size_t stride = (size_t)(hd + 2);
    const float *base = part_buf + ((size_t)t * H + h) * SPLIT * stride;
    float gm = -1e30f;
    for (int sp = 0; sp < SPLIT; sp++) {
        float l = base[(size_t)sp * stride + 1];
        if (l > 0.f) gm = fmaxf(gm, base[(size_t)sp * stride + 0]);
    }
    float sum_l = 0.f, sum_v = 0.f;
    for (int sp = 0; sp < SPLIT; sp++) {
        float l = base[(size_t)sp * stride + 1];
        if (l > 0.f) {
            float c = expf(base[(size_t)sp * stride + 0] - gm);
            sum_l += l * c;
            sum_v += base[(size_t)sp * stride + 2 + d] * c;
        }
    }
    const float *gate = qp + (size_t)t * qw + (size_t)h * hd * 2 + hd;
    float v = (sum_l > 0.f) ? (sum_v / sum_l) : 0.f;
    ao[((size_t)t * H + h) * hd + d] = v * q4_sig(gate[d]);
}

/* FlashAttention-2 WMMA BF16 sparse prefill SDPA for hd == 256, GQA grp = H/nkv <= 16.
 * Grid = (nkv, S), Block = 128 (4 warps), BKV = 32, 46.3 KB static smem (2 blocks/SM on sm_86).
 * All GQA heads of (kh, t) share the exact same selected KV tokens -> Tensor Core Q*K^T & P*V
 * with 32x fewer expf/rescaling steps and 4x fewer barriers than scalar GQA! */
__global__ void q4_attn_sdpa_sparse_tc256_kernel(float * __restrict__ ao,
                                                 const float * __restrict__ q_prep,
                                                 const float * __restrict__ qp,
                                                 const __nv_bfloat16 * __restrict__ K_cache,
                                                 const __nv_bfloat16 * __restrict__ V_cache,
                                                 const int * __restrict__ sel_toks,
                                                 const int * __restrict__ sel_cnt,
                                                 int S, int H, int nkv, float scale, int max_sel) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BQ = 16, BKV = 32, HD = 256;
    __shared__ __nv_bfloat16 sQ[BQ][HD];
    __shared__ __nv_bfloat16 sKV[BKV][HD];
    __shared__ float sO[BQ][HD];
    __shared__ float sS[2][BQ][BKV];
    __shared__ __nv_bfloat16 sP[BQ][BKV];
    __shared__ float sM[BQ], sL[BQ], sAl[BQ];

    const int kh = blockIdx.x, t = blockIdx.y;
    const int grp = H / nkv;
    const int kvw = nkv * HD, qw = H * (2 * HD);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_sel = sel_cnt[t];
    const int *stoks = sel_toks + (size_t)t * max_sel;

    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int idx = tid + u * 128;
        int r = idx >> 6, c4 = (idx & 63) << 2;
        uint2 q2 = make_uint2(0, 0);
        if (r < grp) {
            int h = kh * grp + r;
            float4 fv = *reinterpret_cast<const float4 *>(q_prep + ((size_t)t * H + h) * HD + c4);
            __nv_bfloat162 a = __floats2bfloat162_rn(fv.x, fv.y);
            __nv_bfloat162 b = __floats2bfloat162_rn(fv.z, fv.w);
            memcpy(&q2.x, &a, 4); memcpy(&q2.y, &b, 4);
        }
        *reinterpret_cast<uint2 *>(&sQ[r][c4]) = q2;
        *reinterpret_cast<float4 *>(&sO[r][c4]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (tid < BQ) { sM[tid] = -1e30f; sL[tid] = 0.f; }
    __syncthreads();

    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * HD;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * HD;
    const int n_tile = (wid >> 1) * 16;
    const int k_half = wid & 1;
    const int wn = wid * 64;

    for (int base = 0; base < n_sel; base += BKV) {
        int cnt = n_sel - base;
        if (cnt > BKV) cnt = BKV;
        int p_row[8];
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int r = wid + (u << 2);
            int p = (r < cnt) ? __ldg(stoks + base + r) : -1;
            p_row[u] = p;
            uint4 k8 = (p >= 0)
                ? *reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw + (lane << 3))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][lane << 3]) = k8;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> accS;
        wmma::fill_fragment(accS, 0.f);
        #pragma unroll
        for (int kk = k_half * 128; kk < (k_half + 1) * 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
            wmma::load_matrix_sync(af, &sQ[0][kk], HD);
            wmma::load_matrix_sync(bf, &sKV[n_tile][kk], HD);
            wmma::mma_sync(accS, af, bf, accS);
        }
        wmma::store_matrix_sync(&sS[k_half][0][n_tile], accS, BKV, wmma::mem_row_major);
        __syncthreads();

        for (int r = wid; r < BQ; r += 4) {
            if (r < grp) {
                float v = (lane < cnt) ? (sS[0][r][lane] + sS[1][r][lane]) * scale : -1e30f;
                float mb = v;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
                float m_old = sM[r];
                float m_new = fmaxf(m_old, mb);
                float al = (m_old > -1e29f && m_new > -1e29f) ? expf(m_old - m_new) : 0.f;
                float p = (v > -1e29f) ? expf(v - m_new) : 0.f;
                float ps = __shfl_sync(0xffffffffu, warp_sum(p), 0);
                sP[r][lane] = __float2bfloat16_rn(p);
                if (!lane) { sM[r] = m_new; sL[r] = sL[r] * al + ps; sAl[r] = al; }
            } else {
                sP[r][lane] = __float2bfloat16_rn(0.f);
                if (!lane) sAl[r] = 0.f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int idx = tid + u * 128;
            int r = idx >> 6, c4 = (idx & 63) << 2;
            if (r < grp) {
                float al = sAl[r];
                float4 ov = *reinterpret_cast<const float4 *>(&sO[r][c4]);
                *reinterpret_cast<float4 *>(&sO[r][c4]) = make_float4(ov.x * al, ov.y * al, ov.z * al, ov.w * al);
            }
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int r = wid + (u << 2);
            int p = p_row[u];
            uint4 v8 = (p >= 0)
                ? *reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw + (lane << 3))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][lane << 3]) = v8;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> pf0, pf1;
        wmma::load_matrix_sync(pf0, &sP[0][0],  BKV);
        wmma::load_matrix_sync(pf1, &sP[0][16], BKV);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO;
            wmma::load_matrix_sync(accO, &sO[0][wn + j * 16], HD, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> vf0, vf1;
            wmma::load_matrix_sync(vf0, &sKV[0][wn + j * 16],  HD);
            wmma::load_matrix_sync(vf1, &sKV[16][wn + j * 16], HD);
            wmma::mma_sync(accO, pf0, vf0, accO);
            wmma::mma_sync(accO, pf1, vf1, accO);
            wmma::store_matrix_sync(&sO[0][wn + j * 16], accO, HD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int idx = tid + u * 128;
        int r = idx >> 6, c4 = (idx & 63) << 2;
        if (r < grp) {
            int h = kh * grp + r;
            float invl = (sL[r] > 0.f) ? (1.f / sL[r]) : 0.f;
            float4 ov = *reinterpret_cast<const float4 *>(&sO[r][c4]);
            float4 gv = *reinterpret_cast<const float4 *>(qp + (size_t)t * qw + (size_t)h * (2 * HD) + HD + c4);
            *reinterpret_cast<float4 *>(ao + ((size_t)t * H + h) * HD + c4) = make_float4(
                ov.x * invl * q4_sig(gv.x), ov.y * invl * q4_sig(gv.y),
                ov.z * invl * q4_sig(gv.z), ov.w * invl * q4_sig(gv.w));
        }
    }
#else
    (void)ao; (void)q_prep; (void)qp; (void)K_cache; (void)V_cache; (void)sel_toks; (void)sel_cnt;
    (void)S; (void)H; (void)nkv; (void)scale; (void)max_sel;
#endif
}

/* Split-K WMMA BF16 sparse prefill SDPA for small S (2..48), hd == 256, grp <= 16.
 * Grid = (nkv, S, SPLIT), Block = 128 -> feeds q4_attn_sdpa_sparse_reduce_kernel. */
__global__ void q4_attn_sdpa_sparse_tc256_splitk_kernel(float * __restrict__ part_buf,
                                                        const float * __restrict__ q_prep,
                                                        const __nv_bfloat16 * __restrict__ K_cache,
                                                        const __nv_bfloat16 * __restrict__ V_cache,
                                                        const int * __restrict__ sel_toks,
                                                        const int * __restrict__ sel_cnt,
                                                        int S, int H, int nkv, int SPLIT,
                                                        float scale, int max_sel) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BQ = 16, BKV = 32, HD = 256;
    __shared__ __nv_bfloat16 sQ[BQ][HD];
    __shared__ __nv_bfloat16 sKV[BKV][HD];
    __shared__ float sO[BQ][HD];
    __shared__ float sS[2][BQ][BKV];
    __shared__ __nv_bfloat16 sP[BQ][BKV];
    __shared__ float sM[BQ], sL[BQ], sAl[BQ];

    const int kh = blockIdx.x, t = blockIdx.y, sp = blockIdx.z;
    const int grp = H / nkv;
    const int kvw = nkv * HD;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_sel = sel_cnt[t];
    const int *stoks = sel_toks + (size_t)t * max_sel;
    const int chunk = (n_sel + SPLIT - 1) / SPLIT;
    const int beg = sp * chunk;
    int end = beg + chunk;
    if (end > n_sel) end = n_sel;

    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int idx = tid + u * 128;
        int r = idx >> 6, c4 = (idx & 63) << 2;
        uint2 q2 = make_uint2(0, 0);
        if (r < grp && beg < end) {
            int h = kh * grp + r;
            float4 fv = *reinterpret_cast<const float4 *>(q_prep + ((size_t)t * H + h) * HD + c4);
            __nv_bfloat162 a = __floats2bfloat162_rn(fv.x, fv.y);
            __nv_bfloat162 b = __floats2bfloat162_rn(fv.z, fv.w);
            memcpy(&q2.x, &a, 4); memcpy(&q2.y, &b, 4);
        }
        *reinterpret_cast<uint2 *>(&sQ[r][c4]) = q2;
        *reinterpret_cast<float4 *>(&sO[r][c4]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (tid < BQ) { sM[tid] = -1e30f; sL[tid] = 0.f; }
    __syncthreads();

    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * HD;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * HD;
    const int n_tile = (wid >> 1) * 16;
    const int k_half = wid & 1;
    const int wn = wid * 64;

    for (int base = beg; base < end; base += BKV) {
        int cnt = end - base;
        if (cnt > BKV) cnt = BKV;
        int p_row[8];
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int r = wid + (u << 2);
            int p = (r < cnt) ? __ldg(stoks + base + r) : -1;
            p_row[u] = p;
            uint4 k8 = (p >= 0)
                ? *reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw + (lane << 3))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][lane << 3]) = k8;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> accS;
        wmma::fill_fragment(accS, 0.f);
        #pragma unroll
        for (int kk = k_half * 128; kk < (k_half + 1) * 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
            wmma::load_matrix_sync(af, &sQ[0][kk], HD);
            wmma::load_matrix_sync(bf, &sKV[n_tile][kk], HD);
            wmma::mma_sync(accS, af, bf, accS);
        }
        wmma::store_matrix_sync(&sS[k_half][0][n_tile], accS, BKV, wmma::mem_row_major);
        __syncthreads();

        for (int r = wid; r < BQ; r += 4) {
            if (r < grp) {
                float v = (lane < cnt) ? (sS[0][r][lane] + sS[1][r][lane]) * scale : -1e30f;
                float mb = v;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
                float m_old = sM[r];
                float m_new = fmaxf(m_old, mb);
                float al = (m_old > -1e29f && m_new > -1e29f) ? expf(m_old - m_new) : 0.f;
                float p = (v > -1e29f) ? expf(v - m_new) : 0.f;
                float ps = __shfl_sync(0xffffffffu, warp_sum(p), 0);
                sP[r][lane] = __float2bfloat16_rn(p);
                if (!lane) { sM[r] = m_new; sL[r] = sL[r] * al + ps; sAl[r] = al; }
            } else {
                sP[r][lane] = __float2bfloat16_rn(0.f);
                if (!lane) sAl[r] = 0.f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int idx = tid + u * 128;
            int r = idx >> 6, c4 = (idx & 63) << 2;
            if (r < grp) {
                float al = sAl[r];
                float4 ov = *reinterpret_cast<const float4 *>(&sO[r][c4]);
                *reinterpret_cast<float4 *>(&sO[r][c4]) = make_float4(ov.x * al, ov.y * al, ov.z * al, ov.w * al);
            }
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int r = wid + (u << 2);
            int p = p_row[u];
            uint4 v8 = (p >= 0)
                ? *reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw + (lane << 3))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][lane << 3]) = v8;
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> pf0, pf1;
        wmma::load_matrix_sync(pf0, &sP[0][0],  BKV);
        wmma::load_matrix_sync(pf1, &sP[0][16], BKV);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO;
            wmma::load_matrix_sync(accO, &sO[0][wn + j * 16], HD, wmma::mem_row_major);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> vf0, vf1;
            wmma::load_matrix_sync(vf0, &sKV[0][wn + j * 16],  HD);
            wmma::load_matrix_sync(vf1, &sKV[16][wn + j * 16], HD);
            wmma::mma_sync(accO, pf0, vf0, accO);
            wmma::mma_sync(accO, pf1, vf1, accO);
            wmma::store_matrix_sync(&sO[0][wn + j * 16], accO, HD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    const size_t stride = (size_t)(HD + 2);
    if (tid < grp) {
        int h = kh * grp + tid;
        float *dst = part_buf + ((((size_t)t * H + h) * SPLIT) + sp) * stride;
        dst[0] = sM[tid];
        dst[1] = sL[tid];
    }
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int idx = tid + u * 128;
        int r = idx >> 6, c4 = (idx & 63) << 2;
        if (r < grp) {
            int h = kh * grp + r;
            float4 ov = *reinterpret_cast<const float4 *>(&sO[r][c4]);
            float *dst = part_buf + ((((size_t)t * H + h) * SPLIT) + sp) * stride + 2 + c4;
            dst[0] = ov.x; dst[1] = ov.y; dst[2] = ov.z; dst[3] = ov.w;
        }
    }
#else
    (void)part_buf; (void)q_prep; (void)K_cache; (void)V_cache; (void)sel_toks; (void)sel_cnt;
    (void)S; (void)H; (void)nkv; (void)SPLIT; (void)scale; (void)max_sel;
#endif
}

__device__ __forceinline__ void q4_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

/* Ampere mma.sync.m16n8k16 register-O sparse prefill SDPA (hd == 256, GQA grp <= 8).
 * Keeps O[8][256] entirely in registers (16 floats/thread) -> eliminates sO (16 KB smem) and all
 * per-tile sO load/store/rescale traffic! Total smem = 22.2 KB -> 4 blocks/SM on sm_86 (2x occupancy)! */
__global__ void q4_attn_sdpa_sparse_mma256_kernel(float * __restrict__ ao,
                                                  const float * __restrict__ q_prep,
                                                  const float * __restrict__ qp,
                                                  const __nv_bfloat16 * __restrict__ K_cache,
                                                  const __nv_bfloat16 * __restrict__ V_cache,
                                                  const int * __restrict__ sel_toks,
                                                  const int * __restrict__ sel_cnt,
                                                  int S, int H, int nkv, float scale, int max_sel) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BKV = 32, HD = 256, LD = 264;
    __shared__ __nv_bfloat16 sQ[8][LD];
    __shared__ __nv_bfloat16 sKV[BKV][LD];
    __shared__ float sS[8][BKV];
    __shared__ __nv_bfloat16 sP[8][BKV];
    __shared__ float sM[8], sL[8], sAl[8];

    const int kh = blockIdx.x, t_tok = blockIdx.y;
    const int grp = H / nkv;
    const int kvw = nkv * HD, qw = H * (2 * HD);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_sel = sel_cnt[t_tok];
    const int *stoks = sel_toks + (size_t)t_tok * max_sel;

    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int idx = tid + u * 128;
        int r = idx >> 6, c4 = (idx & 63) << 2;
        uint2 q2 = make_uint2(0, 0);
        if (r < grp) {
            int h = kh * grp + r;
            float4 fv = *reinterpret_cast<const float4 *>(q_prep + ((size_t)t_tok * H + h) * HD + c4);
            __nv_bfloat162 a = __floats2bfloat162_rn(fv.x, fv.y);
            __nv_bfloat162 b = __floats2bfloat162_rn(fv.z, fv.w);
            memcpy(&q2.x, &a, 4); memcpy(&q2.y, &b, 4);
        }
        *reinterpret_cast<uint2 *>(&sQ[r][c4]) = q2;
    }
    if (tid < 8) { sM[tid] = -1e30f; sL[tid] = 0.f; }
    __syncthreads();

    float o0[8], o1[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) { o0[j] = 0.f; o1[j] = 0.f; }

    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * HD;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * HD;
    const int n0 = wid * 8;
    const int wn = wid * 64;

    for (int base = 0; base < n_sel; base += BKV) {
        int cnt = n_sel - base;
        if (cnt > BKV) cnt = BKV;
        int p_row[8];
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int r = wid + (u << 2);
            int p = (r < cnt) ? __ldg(stoks + base + r) : -1;
            p_row[u] = p;
            uint4 k8 = (p >= 0)
                ? *reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw + (lane << 3))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][lane << 3]) = k8;
        }
        __syncthreads();

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        #pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sQ[g][kk + (t << 1)]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sQ[g][kk + (t << 1) + 8]);
            uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sKV[n0 + g][kk + (t << 1)]);
            uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sKV[n0 + g][kk + (t << 1) + 8]);
            q4_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, 0u, a2, 0u, b0, b1, s0, s1, s2, s3);
        }
        sS[g][n0 + (t << 1)]     = s0;
        sS[g][n0 + (t << 1) + 1] = s1;
        __syncthreads();

        for (int r = wid; r < 8; r += 4) {
            if (r < grp) {
                float v = (lane < cnt) ? sS[r][lane] * scale : -1e30f;
                float mb = v;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
                float m_old = sM[r];
                float m_new = fmaxf(m_old, mb);
                float al = (m_old > -1e29f && m_new > -1e29f) ? expf(m_old - m_new) : 0.f;
                float p = (v > -1e29f) ? expf(v - m_new) : 0.f;
                float ps = __shfl_sync(0xffffffffu, warp_sum(p), 0);
                sP[r][lane] = __float2bfloat16_rn(p);
                if (!lane) { sM[r] = m_new; sL[r] = sL[r] * al + ps; sAl[r] = al; }
            } else {
                sP[r][lane] = __float2bfloat16_rn(0.f);
                if (!lane) sAl[r] = 0.f;
            }
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int r = wid + (u << 2);
            int p = p_row[u];
            uint4 v8 = (p >= 0)
                ? *reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw + (lane << 3))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][lane << 3]) = v8;
        }
        __syncthreads();

        float al = sAl[g];
        #pragma unroll
        for (int j = 0; j < 8; j++) { o0[j] *= al; o1[j] *= al; }

        #pragma unroll
        for (int k0 = 0; k0 < BKV; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sP[g][k0 + (t << 1)]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sP[g][k0 + (t << 1) + 8]);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int c = wn + j * 8 + g;
                __nv_bfloat162 bh0 = __halves2bfloat162(sKV[k0 + (t << 1)][c],     sKV[k0 + (t << 1) + 1][c]);
                __nv_bfloat162 bh1 = __halves2bfloat162(sKV[k0 + (t << 1) + 8][c], sKV[k0 + (t << 1) + 9][c]);
                uint32_t b0, b1;
                memcpy(&b0, &bh0, 4); memcpy(&b1, &bh1, 4);
                float d2 = 0.f, d3 = 0.f;
                q4_mma_m16n8k16_bf16(o0[j], o1[j], d2, d3, a0, 0u, a2, 0u, b0, b1, o0[j], o1[j], 0.f, 0.f);
            }
        }
        __syncthreads();
    }

    if (g < grp) {
        int h = kh * grp + g;
        float invl = (sL[g] > 0.f) ? (1.f / sL[g]) : 0.f;
        const float *gate_base = qp + (size_t)t_tok * qw + (size_t)h * (2 * HD) + HD;
        float *ao_base = ao + ((size_t)t_tok * H + h) * HD;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int col = wn + j * 8 + (t << 1);
            float2 gv = *reinterpret_cast<const float2 *>(gate_base + col);
            *reinterpret_cast<float2 *>(ao_base + col) = make_float2(
                o0[j] * invl * q4_sig(gv.x), o1[j] * invl * q4_sig(gv.y));
        }
    }
#else
    (void)ao; (void)q_prep; (void)qp; (void)K_cache; (void)V_cache; (void)sel_toks; (void)sel_cnt;
    (void)S; (void)H; (void)nkv; (void)scale; (void)max_sel;
#endif
}

/* Split-K Ampere mma.sync.m16n8k16 register-O sparse prefill SDPA (small S=2..48, hd=256, grp<=8). */
__global__ void q4_attn_sdpa_sparse_mma256_splitk_kernel(float * __restrict__ part_buf,
                                                         const float * __restrict__ q_prep,
                                                         const __nv_bfloat16 * __restrict__ K_cache,
                                                         const __nv_bfloat16 * __restrict__ V_cache,
                                                         const int * __restrict__ sel_toks,
                                                         const int * __restrict__ sel_cnt,
                                                         int S, int H, int nkv, int SPLIT,
                                                         float scale, int max_sel) {
#if defined(Q4_HAS_BF16_WMMA)
    constexpr int BKV = 32, HD = 256, LD = 264;
    __shared__ __nv_bfloat16 sQ[8][LD];
    __shared__ __nv_bfloat16 sKV[BKV][LD];
    __shared__ float sS[8][BKV];
    __shared__ __nv_bfloat16 sP[8][BKV];
    __shared__ float sM[8], sL[8], sAl[8];

    const int kh = blockIdx.x, t_tok = blockIdx.y, sp = blockIdx.z;
    const int grp = H / nkv;
    const int kvw = nkv * HD;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n_sel = sel_cnt[t_tok];
    const int *stoks = sel_toks + (size_t)t_tok * max_sel;
    const int chunk = (n_sel + SPLIT - 1) / SPLIT;
    const int beg = sp * chunk;
    int end = beg + chunk;
    if (end > n_sel) end = n_sel;

    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int idx = tid + u * 128;
        int r = idx >> 6, c4 = (idx & 63) << 2;
        uint2 q2 = make_uint2(0, 0);
        if (r < grp && beg < end) {
            int h = kh * grp + r;
            float4 fv = *reinterpret_cast<const float4 *>(q_prep + ((size_t)t_tok * H + h) * HD + c4);
            __nv_bfloat162 a = __floats2bfloat162_rn(fv.x, fv.y);
            __nv_bfloat162 b = __floats2bfloat162_rn(fv.z, fv.w);
            memcpy(&q2.x, &a, 4); memcpy(&q2.y, &b, 4);
        }
        *reinterpret_cast<uint2 *>(&sQ[r][c4]) = q2;
    }
    if (tid < 8) { sM[tid] = -1e30f; sL[tid] = 0.f; }
    __syncthreads();

    float o0[8], o1[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) { o0[j] = 0.f; o1[j] = 0.f; }

    const __nv_bfloat16 *Kb = K_cache + (size_t)kh * HD;
    const __nv_bfloat16 *Vb = V_cache + (size_t)kh * HD;
    const int n0 = wid * 8;
    const int wn = wid * 64;

    for (int base = beg; base < end; base += BKV) {
        int cnt = end - base;
        if (cnt > BKV) cnt = BKV;
        int p_row[8];
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int r = wid + (u << 2);
            int p = (r < cnt) ? __ldg(stoks + base + r) : -1;
            p_row[u] = p;
            uint4 k8 = (p >= 0)
                ? *reinterpret_cast<const uint4 *>(Kb + (size_t)p * kvw + (lane << 3))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][lane << 3]) = k8;
        }
        __syncthreads();

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        #pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sQ[g][kk + (t << 1)]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sQ[g][kk + (t << 1) + 8]);
            uint32_t b0 = *reinterpret_cast<const uint32_t *>(&sKV[n0 + g][kk + (t << 1)]);
            uint32_t b1 = *reinterpret_cast<const uint32_t *>(&sKV[n0 + g][kk + (t << 1) + 8]);
            q4_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, 0u, a2, 0u, b0, b1, s0, s1, s2, s3);
        }
        sS[g][n0 + (t << 1)]     = s0;
        sS[g][n0 + (t << 1) + 1] = s1;
        __syncthreads();

        for (int r = wid; r < 8; r += 4) {
            if (r < grp) {
                float v = (lane < cnt) ? sS[r][lane] * scale : -1e30f;
                float mb = v;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
                float m_old = sM[r];
                float m_new = fmaxf(m_old, mb);
                float al = (m_old > -1e29f && m_new > -1e29f) ? expf(m_old - m_new) : 0.f;
                float p = (v > -1e29f) ? expf(v - m_new) : 0.f;
                float ps = __shfl_sync(0xffffffffu, warp_sum(p), 0);
                sP[r][lane] = __float2bfloat16_rn(p);
                if (!lane) { sM[r] = m_new; sL[r] = sL[r] * al + ps; sAl[r] = al; }
            } else {
                sP[r][lane] = __float2bfloat16_rn(0.f);
                if (!lane) sAl[r] = 0.f;
            }
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int r = wid + (u << 2);
            int p = p_row[u];
            uint4 v8 = (p >= 0)
                ? *reinterpret_cast<const uint4 *>(Vb + (size_t)p * kvw + (lane << 3))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sKV[r][lane << 3]) = v8;
        }
        __syncthreads();

        float al = sAl[g];
        #pragma unroll
        for (int j = 0; j < 8; j++) { o0[j] *= al; o1[j] *= al; }

        #pragma unroll
        for (int k0 = 0; k0 < BKV; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sP[g][k0 + (t << 1)]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sP[g][k0 + (t << 1) + 8]);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int c = wn + j * 8 + g;
                __nv_bfloat162 bh0 = __halves2bfloat162(sKV[k0 + (t << 1)][c],     sKV[k0 + (t << 1) + 1][c]);
                __nv_bfloat162 bh1 = __halves2bfloat162(sKV[k0 + (t << 1) + 8][c], sKV[k0 + (t << 1) + 9][c]);
                uint32_t b0, b1;
                memcpy(&b0, &bh0, 4); memcpy(&b1, &bh1, 4);
                float d2 = 0.f, d3 = 0.f;
                q4_mma_m16n8k16_bf16(o0[j], o1[j], d2, d3, a0, 0u, a2, 0u, b0, b1, o0[j], o1[j], 0.f, 0.f);
            }
        }
        __syncthreads();
    }

    if (g < grp) {
        const size_t stride = (size_t)(HD + 2);
        int h = kh * grp + g;
        float *dst = part_buf + ((((size_t)t_tok * H + h) * SPLIT) + sp) * stride;
        if (wid == 0 && t == 0) { dst[0] = sM[g]; dst[1] = sL[g]; }
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int col = wn + j * 8 + (t << 1);
            dst[2 + col]     = o0[j];
            dst[2 + col + 1] = o1[j];
        }
    }
#else
    (void)part_buf; (void)q_prep; (void)K_cache; (void)V_cache; (void)sel_toks; (void)sel_cnt;
    (void)S; (void)H; (void)nkv; (void)SPLIT; (void)scale; (void)max_sel;
#endif
}

/* ---------------- MoE routing & expert kernels ---------------- */
/* Warp-parallel softmax + top-K router (256 threads/token, zero serial E-loops) */
__global__ void q4_route_topk_kernel(const float * __restrict__ logits,
                                     int * __restrict__ sel, float * __restrict__ w,
                                     int S, int E, int K, int norm_topk) {
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nw = blockDim.x >> 5;
    const float *lg = logits + (size_t)s * E;
    __shared__ float sp[512];
    __shared__ float sm[8];
    __shared__ int sm_idx[8];

    float lmax = -1e30f;
    for (int e = tid; e < E; e += blockDim.x) {
        float v = lg[e];
        sp[e] = v;
        if (v > lmax) lmax = v;
    }
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    if (!lane) sm[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < nw) ? sm[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (!lane) sm[0] = m;
    }
    __syncthreads();
    float mx = sm[0];

    float lsum = 0.f;
    for (int e = tid; e < E; e += blockDim.x) {
        float v = expf(sp[e] - mx);
        sp[e] = v;
        lsum += v;
    }
    lsum = warp_sum(lsum);
    if (!lane) sm[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float tot = warp_sum((lane < nw) ? sm[lane] : 0.f);
        if (!lane) sm[0] = 1.f / tot;
    }
    __syncthreads();
    float inv = sm[0];
    for (int e = tid; e < E; e += blockDim.x) sp[e] *= inv;
    __syncthreads();

    float top_sum = 0.f;
    for (int k = 0; k < K; k++) {
        float bv = -1.f;
        int bi = E;
        for (int e = tid; e < E; e += blockDim.x) {
            float v = sp[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (!lane) { sm[wid] = bv; sm_idx[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float fv = (lane < nw) ? sm[lane] : -1.f;
            int fi = (lane < nw) ? sm_idx[lane] : E;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, fv, off);
                int oi = __shfl_down_sync(0xffffffffu, fi, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (!lane) {
                sel[(size_t)s * K + k] = fi;
                w[(size_t)s * K + k] = fv;
                sp[fi] = -2.f;
                sm[0] = fv;
            }
        }
        __syncthreads();
        top_sum += sm[0];
    }
    if (norm_topk && top_sum > 0.f && tid < K) {
        w[(size_t)s * K + tid] /= top_sum;
    }
}

/* S=1 Launch 1: gate+up + SiLU(gate)*up for K active experts */
template<int XQ>
__global__ void q4_moe_gu_silu_s1_kernel(const void * __restrict__ Q_gu,
                                         const float * __restrict__ S_gu,
                                         const float * __restrict__ x,
                                         const int * __restrict__ sel,
                                         float * __restrict__ glu, int D, int I) {
    int k = blockIdx.y;
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= I) return;
    int e = sel[k];
    float gv = 0.f, uv = 0.f;
    if constexpr (XQ == 1) {
        int nb = D >> 1, n4 = nb >> 2;
        const uint32_t *wg = reinterpret_cast<const uint32_t *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + o) * nb);
        const uint32_t *wu = reinterpret_cast<const uint32_t *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + I + o) * nb);
        for (int g = lane; g < n4; g += 32) {
            const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 3));
            float4 x0 = __ldg(xv), x1 = __ldg(xv + 1);
            gv += dot_u32_q4(__ldcs(wg + g), x0, x1);
            uv += dot_u32_q4(__ldcs(wu + g), x0, x1);
        }
        gv = warp_sum(gv) * S_gu[(size_t)e * 2 * I + o];
        uv = warp_sum(uv) * S_gu[(size_t)e * 2 * I + I + o];
    } else {
        const float *wg = (const float *)Q_gu + ((size_t)e * 2 * I + o) * D;
        const float *wu = (const float *)Q_gu + ((size_t)e * 2 * I + I + o) * D;
        for (int i = lane; i < D; i += 32) {
            float xv = x[i];
            gv += wg[i] * xv;
            uv += wu[i] * xv;
        }
        gv = warp_sum(gv); uv = warp_sum(uv);
    }
    if (!lane) glu[(size_t)k * I + o] = q4_silu(gv) * uv;
}

/* S=1 Launch 2: down GEMV + weighted reduce across K active experts (2 rows/block, 4-way K-split) */
template<int XQ>
__global__ void q4_moe_dn_reduce_s1_kernel(const void * __restrict__ Q_dn,
                                           const float * __restrict__ S_dn,
                                           const float * __restrict__ glu,
                                           const int * __restrict__ sel,
                                           const float * __restrict__ w,
                                           float * __restrict__ out, int K, int I, int D) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int d0 = blockIdx.x * 2, d1 = d0 + 1;
    const int has0 = (d0 < D), has1 = (d1 < D);
    __shared__ int s_sel[32];
    __shared__ float s_w[32], s_pair[4][2];
    if (tid < K) { s_sel[tid] = sel[tid]; s_w[tid] = w[tid]; }
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f;
    if (has0) {
        if constexpr (XQ == 1) {
            const int nb = I >> 1, n8 = nb >> 3;
            for (int k = wid; k < K; k += 4) {
                int e = s_sel[k];
                float wk = s_w[k];
                const float *xk = glu + (size_t)k * I;
                const uint2 *w0 = reinterpret_cast<const uint2 *>((const unsigned char *)Q_dn + ((size_t)e * D + d0) * nb);
                const uint2 *w1 = has1 ? reinterpret_cast<const uint2 *>((const unsigned char *)Q_dn + ((size_t)e * D + d1) * nb) : nullptr;
                float sc0 = S_dn[(size_t)e * D + d0] * wk;
                float sc1 = has1 ? (S_dn[(size_t)e * D + d1] * wk) : 0.f;
                float sub0 = 0.f, sub1 = 0.f;
                for (int g = lane; g < n8; g += 32) {
                    const float4 *xv = reinterpret_cast<const float4 *>(xk + (g << 4));
                    float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                    uint2 v0 = __ldcs(w0 + g);
                    sub0 += dot_u32_q4(v0.x, x0, x1) + dot_u32_q4(v0.y, x2, x3);
                    if (has1) {
                        uint2 v1 = __ldcs(w1 + g);
                        sub1 += dot_u32_q4(v1.x, x0, x1) + dot_u32_q4(v1.y, x2, x3);
                    }
                }
                acc0 += sub0 * sc0;
                if (has1) acc1 += sub1 * sc1;
            }
        } else {
            for (int k = wid; k < K; k += 4) {
                int e = s_sel[k];
                float wk = s_w[k];
                const float *xk = glu + (size_t)k * I;
                const float *w0 = (const float *)Q_dn + ((size_t)e * D + d0) * I;
                const float *w1 = has1 ? ((const float *)Q_dn + ((size_t)e * D + d1) * I) : nullptr;
                float sub0 = 0.f, sub1 = 0.f;
                for (int i = lane; i < I; i += 32) {
                    float xv = xk[i];
                    sub0 += w0[i] * xv;
                    if (has1) sub1 += w1[i] * xv;
                }
                acc0 += sub0 * wk;
                if (has1) acc1 += sub1 * wk;
            }
        }
    }
    acc0 = warp_sum(acc0); acc1 = warp_sum(acc1);
    if (!lane) { s_pair[wid][0] = acc0; s_pair[wid][1] = acc1; }
    __syncthreads();
    if (tid == 0 && has0) out[d0] = s_pair[0][0] + s_pair[1][0] + s_pair[2][0] + s_pair[3][0];
    if (tid == 1 && has1) out[d1] = s_pair[0][1] + s_pair[1][1] + s_pair[2][1] + s_pair[3][1];
}

/* S=1 Launch 1 (Grouped INT4 GS=32/64, or INT8 GS=0/32/64): gate+up+SiLU */
template<int BITS, int GS>
__global__ void q4_moe_gu_silu_s1_g_kernel(const void * __restrict__ Q_gu,
                                           const void * __restrict__ S_gu,
                                           const float * __restrict__ x,
                                           const int * __restrict__ sel,
                                           float * __restrict__ glu, int D, int I) {
    int k = blockIdx.y;
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= I) return;
    int e = sel[k];
    float gv = 0.f, uv = 0.f;
    if constexpr (BITS == 4) {
        int nb = D >> 1, n4 = nb >> 2;
        int ng = D / GS;
        const uint32_t *wg = reinterpret_cast<const uint32_t *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + o) * nb);
        const uint32_t *wu = reinterpret_cast<const uint32_t *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + I + o) * nb);
        const __nv_bfloat16 *sg = reinterpret_cast<const __nv_bfloat16 *>(S_gu) + ((size_t)e * 2 * I + o) * ng;
        const __nv_bfloat16 *su = reinterpret_cast<const __nv_bfloat16 *>(S_gu) + ((size_t)e * 2 * I + I + o) * ng;
        constexpr int SH = (GS == 32) ? 2 : 3; /* 8 weights per uint32 -> 4 or 8 uint32s per group */
        for (int g = lane; g < n4; g += 32) {
            const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 3));
            float4 x0 = __ldg(xv), x1 = __ldg(xv + 1);
            int gi = g >> SH;
            gv += dot_u32_q4(__ldcs(wg + g), x0, x1) * __bfloat162float(__ldcs(sg + gi));
            uv += dot_u32_q4(__ldcs(wu + g), x0, x1) * __bfloat162float(__ldcs(su + gi));
        }
        gv = warp_sum(gv);
        uv = warp_sum(uv);
    } else {
        int n16 = D >> 4;
        const uint4 *wg = reinterpret_cast<const uint4 *>((const int8_t *)Q_gu + ((size_t)e * 2 * I + o) * D);
        const uint4 *wu = reinterpret_cast<const uint4 *>((const int8_t *)Q_gu + ((size_t)e * 2 * I + I + o) * D);
        if constexpr (GS == 0) {
            const float *sf = reinterpret_cast<const float *>(S_gu);
            for (int g = lane; g < n16; g += 32) {
                const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                gv += dot16_s8_f32(__ldcs(wg + g), x0, x1, x2, x3);
                uv += dot16_s8_f32(__ldcs(wu + g), x0, x1, x2, x3);
            }
            gv = warp_sum(gv) * sf[(size_t)e * 2 * I + o];
            uv = warp_sum(uv) * sf[(size_t)e * 2 * I + I + o];
        } else {
            int ng = D / GS;
            const __nv_bfloat16 *sg = reinterpret_cast<const __nv_bfloat16 *>(S_gu) + ((size_t)e * 2 * I + o) * ng;
            const __nv_bfloat16 *su = reinterpret_cast<const __nv_bfloat16 *>(S_gu) + ((size_t)e * 2 * I + I + o) * ng;
            constexpr int SH = (GS == 32) ? 1 : 2; /* 16 weights per uint4 -> 2 or 4 uint4s per group */
            for (int g = lane; g < n16; g += 32) {
                const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                int gi = g >> SH;
                gv += dot16_s8_f32(__ldcs(wg + g), x0, x1, x2, x3) * __bfloat162float(__ldcs(sg + gi));
                uv += dot16_s8_f32(__ldcs(wu + g), x0, x1, x2, x3) * __bfloat162float(__ldcs(su + gi));
            }
            gv = warp_sum(gv);
            uv = warp_sum(uv);
        }
    }
    if (!lane) glu[(size_t)k * I + o] = q4_silu(gv) * uv;
}

/* S=1 Launch 2 (Grouped INT4 GS=32/64, or INT8 GS=0/32/64): down GEMV + weighted reduce */
template<int BITS, int GS>
__global__ void q4_moe_dn_reduce_s1_g_kernel(const void * __restrict__ Q_dn,
                                             const void * __restrict__ S_dn,
                                             const float * __restrict__ glu,
                                             const int * __restrict__ sel,
                                             const float * __restrict__ w,
                                             float * __restrict__ out, int K, int I, int D) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int d0 = blockIdx.x * 2, d1 = d0 + 1;
    const int has0 = (d0 < D), has1 = (d1 < D);
    __shared__ int s_sel[32];
    __shared__ float s_w[32], s_pair[4][2];
    if (tid < K) { s_sel[tid] = sel[tid]; s_w[tid] = w[tid]; }
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f;
    if (has0) {
        if constexpr (BITS == 4) {
            const int nb = I >> 1, n8 = nb >> 3, ng = I / GS;
            constexpr int SH = (GS == 32) ? 1 : 2; /* 16 weights per uint2 -> 2 or 4 uint2s per group */
            for (int k = wid; k < K; k += 4) {
                int e = s_sel[k];
                float wk = s_w[k];
                const float *xk = glu + (size_t)k * I;
                const uint2 *w0 = reinterpret_cast<const uint2 *>((const unsigned char *)Q_dn + ((size_t)e * D + d0) * nb);
                const uint2 *w1 = has1 ? reinterpret_cast<const uint2 *>((const unsigned char *)Q_dn + ((size_t)e * D + d1) * nb) : nullptr;
                const __nv_bfloat16 *s0 = reinterpret_cast<const __nv_bfloat16 *>(S_dn) + ((size_t)e * D + d0) * ng;
                const __nv_bfloat16 *s1 = has1 ? (reinterpret_cast<const __nv_bfloat16 *>(S_dn) + ((size_t)e * D + d1) * ng) : nullptr;
                float sub0 = 0.f, sub1 = 0.f;
                for (int g = lane; g < n8; g += 32) {
                    const float4 *xv = reinterpret_cast<const float4 *>(xk + (g << 4));
                    float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                    int gi = g >> SH;
                    uint2 v0 = __ldcs(w0 + g);
                    sub0 += (dot_u32_q4(v0.x, x0, x1) + dot_u32_q4(v0.y, x2, x3)) * __bfloat162float(__ldcs(s0 + gi));
                    if (has1) {
                        uint2 v1 = __ldcs(w1 + g);
                        sub1 += (dot_u32_q4(v1.x, x0, x1) + dot_u32_q4(v1.y, x2, x3)) * __bfloat162float(__ldcs(s1 + gi));
                    }
                }
                acc0 += sub0 * wk;
                if (has1) acc1 += sub1 * wk;
            }
        } else {
            const int n16 = I >> 4;
            for (int k = wid; k < K; k += 4) {
                int e = s_sel[k];
                float wk = s_w[k];
                const float *xk = glu + (size_t)k * I;
                const uint4 *w0 = reinterpret_cast<const uint4 *>((const int8_t *)Q_dn + ((size_t)e * D + d0) * I);
                const uint4 *w1 = has1 ? reinterpret_cast<const uint4 *>((const int8_t *)Q_dn + ((size_t)e * D + d1) * I) : nullptr;
                float sub0 = 0.f, sub1 = 0.f;
                if constexpr (GS == 0) {
                    const float *sf = reinterpret_cast<const float *>(S_dn);
                    float sc0 = sf[(size_t)e * D + d0] * wk;
                    float sc1 = has1 ? (sf[(size_t)e * D + d1] * wk) : 0.f;
                    for (int g = lane; g < n16; g += 32) {
                        const float4 *xv = reinterpret_cast<const float4 *>(xk + (g << 4));
                        float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                        sub0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3);
                        if (has1) sub1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3);
                    }
                    acc0 += sub0 * sc0;
                    if (has1) acc1 += sub1 * sc1;
                } else {
                    const int ng = I / GS;
                    constexpr int SH = (GS == 32) ? 1 : 2;
                    const __nv_bfloat16 *s0 = reinterpret_cast<const __nv_bfloat16 *>(S_dn) + ((size_t)e * D + d0) * ng;
                    const __nv_bfloat16 *s1 = has1 ? (reinterpret_cast<const __nv_bfloat16 *>(S_dn) + ((size_t)e * D + d1) * ng) : nullptr;
                    for (int g = lane; g < n16; g += 32) {
                        const float4 *xv = reinterpret_cast<const float4 *>(xk + (g << 4));
                        float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                        int gi = g >> SH;
                        sub0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3) * __bfloat162float(__ldcs(s0 + gi));
                        if (has1) sub1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3) * __bfloat162float(__ldcs(s1 + gi));
                    }
                    acc0 += sub0 * wk;
                    if (has1) acc1 += sub1 * wk;
                }
            }
        }
    }
    acc0 = warp_sum(acc0); acc1 = warp_sum(acc1);
    if (!lane) { s_pair[wid][0] = acc0; s_pair[wid][1] = acc1; }
    __syncthreads();
    if (tid == 0 && has0) out[d0] = s_pair[0][0] + s_pair[1][0] + s_pair[2][0] + s_pair[3][0];
    if (tid == 1 && has1) out[d1] = s_pair[0][1] + s_pair[1][1] + s_pair[2][1] + s_pair[3][1];
}

/* S > 1 MoE: GPU counting sort + grouped Q4/F32 GEMM + rank combine */
__global__ void q4_moe_count_kernel(const int * __restrict__ sel, int * __restrict__ cnt, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) atomicAdd(&cnt[sel[i]], 1);
}
__global__ void q4_moe_prefix_kernel(const int * __restrict__ cnt, int * __restrict__ beg,
                                     int * __restrict__ cur, int E) {
    if (threadIdx.x == 0) {
        int off = 0;
        for (int e = 0; e < E; e++) { beg[e] = off; cur[e] = off; off += cnt[e]; }
        beg[E] = off;
    }
}
__global__ void q4_moe_scatter_kernel(const int * __restrict__ sel, int * __restrict__ cur,
                                      int * __restrict__ grow, int * __restrict__ rowof,
                                      int S, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < S * K) {
        int slot = atomicAdd(&cur[sel[i]], 1);
        grow[slot] = i / K;
        rowof[i] = slot;
    }
}
__global__ void q4_moe_gather_kernel(float * __restrict__ xg, __nv_bfloat16 * __restrict__ xgh,
                                     const float * __restrict__ x, const int * __restrict__ grow,
                                     int T, int D) {
    if ((D & 3) == 0) {
        int n4 = D >> 2;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (size_t)T * n4) return;
        int t = (int)(idx / n4), d4 = (int)(idx % n4);
        float4 v = reinterpret_cast<const float4 *>(x)[(size_t)grow[t] * n4 + d4];
        if (xg) reinterpret_cast<float4 *>(xg)[idx] = v;
        if (xgh) {
            __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
            __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
            uint2 out; memcpy(&out.x, &a, 4); memcpy(&out.y, &b, 4);
            reinterpret_cast<uint2 *>(xgh)[idx] = out;
        }
        return;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * D) return;
    int t = (int)(idx / D), d = (int)(idx % D);
    float v = x[(size_t)grow[t] * D + d];
    if (xg) xg[idx] = v;
    if (xgh) xgh[idx] = __float2bfloat16_rn(v);
}

/* Grouped WMMA Tensor Core Q4 MoE GEMM: grid=(ceil(O/64), E), block=256 (8 warps = 4x2 of 16x32).
 * BM=64, BN=64, BK=64 (18.7 KB smem -> 4 blocks/SM on sm_86); 2x fewer weight passes on hot experts
 * and cached __ldg when ng > BM so 16-64 KB expert tiles stay L2-resident across m_off tiles! */
__global__ void q4_moe_group_q4_tc_kernel(const unsigned char * __restrict__ Q,
                                          const float * __restrict__ S_ptr,
                                          const __nv_bfloat16 * __restrict__ xh,
                                          float * __restrict__ y,
                                          const int * __restrict__ beg,
                                          int I, int O) {
#if defined(Q4_HAS_BF16_WMMA)
    const int e = blockIdx.y;
    const int b0 = beg[e], b1 = beg[e + 1];
    const int ng = b1 - b0;
    if (ng <= 0) return;

    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;
    __shared__ float s_sc[BN];

    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5; /* 0..7 -> 4 M-warps x 2 N-warps (16x32 each) */
    const int wm = (wid >> 1) * 16;              /* 0, 16, 32, 48 */
    const int wn = (wid & 1) * 32;               /* 0 or 32 */
    const int nb = I >> 1;
    const int reuse_q = (ng > BM);

    if (tid < BN) s_sc[tid] = (n0 + tid < O) ? S_ptr[(size_t)e * O + n0 + tid] : 0.f;

    /* Exact BF16 bit-trick for (q - 8) where q in 0..15:
     * 0x4300 + q = exact BF16(128 + q); __hsub2(..., 136.f) = exact BF16(q - 8).
     * Per-row scale s_sc[c] is applied ONCE in the epilogue! */
    const __nv_bfloat162 c136 = __floats2bfloat162_rn(136.f, 136.f);
    auto unpack8 = [c136](uint32_t w, __nv_bfloat162 *dst) {
        uint32_t p0 = (w & 0x000Fu) | ((w & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p1 = ((w >> 8) & 0x000Fu) | (((w >> 8) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p2 = ((w >> 16) & 0x000Fu) | (((w >> 16) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p3 = ((w >> 24) & 0x000Fu) | (((w >> 24) & 0x00F0u) << 12) | 0x43004300u;
        __nv_bfloat162 h0, h1, h2, h3;
        memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
        dst[0] = __hsub2(h0, c136);
        dst[1] = __hsub2(h1, c136);
        dst[2] = __hsub2(h2, c136);
        dst[3] = __hsub2(h3, c136);
    };

    const int br = tid >> 2;          /* 0..63 */
    const int bc16 = (tid & 3) << 4;  /* 0, 16, 32, 48 */
    const int gn = n0 + br;

    for (int m_off = 0; m_off < ng; m_off += BM) {
        int m_cur = min(BM, ng - m_off);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.f);
        wmma::fill_fragment(acc1, 0.f);

        auto load_k = [&](int k0, uint4 va_out[2], uint2 &qw_out) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int q = tid + u * 256;
                int ar = q >> 3, ac8 = (q & 7) << 3;
                va_out[u] = (ar < m_cur)
                    ? *reinterpret_cast<const uint4 *>(xh + (size_t)(b0 + m_off + ar) * I + k0 + ac8)
                    : make_uint4(0, 0, 0, 0);
            }
            if (gn < O) {
                const uint2 *qp = reinterpret_cast<const uint2 *>(Q + ((size_t)e * O + gn) * nb + ((k0 + bc16) >> 1));
                qw_out = reuse_q ? __ldg(qp) : __ldcs(qp);
            } else {
                qw_out = make_uint2(0, 0);
            }
        };

        uint4 va_cur[2];
        uint2 qw_cur;
        if (I > 0) load_k(0, va_cur, qw_cur);

        for (int k0 = 0; k0 < I; k0 += BK) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int q = tid + u * 256;
                int ar = q >> 3, ac8 = (q & 7) << 3;
                *reinterpret_cast<uint4 *>(&smem.ab.sA[ar][ac8]) = va_cur[u];
            }
            if (gn < O) {
                __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(&smem.ab.sB[br][bc16]);
                unpack8(qw_cur.x, dst + 0);
                unpack8(qw_cur.y, dst + 4);
            } else {
                uint4 z4 = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc16 + 0]) = z4;
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc16 + 8]) = z4;
            }
            __syncthreads();

            uint4 va_nxt[2];
            uint2 qw_nxt;
            if (k0 + BK < I) load_k(k0 + BK, va_nxt, qw_nxt);

            if (wm < m_cur) {
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf0, bf1;
                    wmma::load_matrix_sync(af,  &smem.ab.sA[wm][kk], LD);
                    wmma::load_matrix_sync(bf0, &smem.ab.sB[wn][kk], LD);
                    wmma::load_matrix_sync(bf1, &smem.ab.sB[wn + 16][kk], LD);
                    wmma::mma_sync(acc0, af, bf0, acc0);
                    wmma::mma_sync(acc1, af, bf1, acc1);
                }
            }
            __syncthreads();
            if (k0 + BK < I) {
                va_cur[0] = va_nxt[0]; va_cur[1] = va_nxt[1];
                qw_cur = qw_nxt;
            }
        }
        if (wm < m_cur) {
            wmma::store_matrix_sync(&smem.sC[wm][wn],      acc0, BN, wmma::mem_row_major);
            wmma::store_matrix_sync(&smem.sC[wm][wn + 16], acc1, BN, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < m_cur * BN; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            if (n0 + c < O) y[(size_t)(b0 + m_off + r) * O + n0 + c] = smem.sC[r][c] * s_sc[c];
        }
        __syncthreads();
    }
#else
    (void)Q; (void)S_ptr; (void)xh; (void)y; (void)beg; (void)I; (void)O;
#endif
}

/* Grouped INT4 WMMA BF16 Tensor Core GEMM (GS=32 or 64, BF16 scales, BM=64 BN=64 BK=64) */
template<int GS>
__global__ void q4_moe_group_q4_g_tc_kernel(const unsigned char * __restrict__ Q,
                                            const __nv_bfloat16 * __restrict__ S_ptr,
                                            const __nv_bfloat16 * __restrict__ xh,
                                            float * __restrict__ y,
                                            const int * __restrict__ beg,
                                            int I, int O) {
#if defined(Q4_HAS_BF16_WMMA)
    const int e = blockIdx.y;
    const int b0 = beg[e], b1 = beg[e + 1];
    const int ng = b1 - b0;
    if (ng <= 0) return;

    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;

    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5;
    const int wm = (wid >> 1) * 16;
    const int wn = (wid & 1) * 32;
    const int nb = I >> 1;
    const int ngrp = I / GS;
    const int reuse_q = (ng > BM);

    const __nv_bfloat162 c136 = __floats2bfloat162_rn(136.f, 136.f);
    auto unpack8_sc = [c136](uint32_t w, __nv_bfloat162 sc2, __nv_bfloat162 *dst) {
        uint32_t p0 = (w & 0x000Fu) | ((w & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p1 = ((w >> 8) & 0x000Fu) | (((w >> 8) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p2 = ((w >> 16) & 0x000Fu) | (((w >> 16) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p3 = ((w >> 24) & 0x000Fu) | (((w >> 24) & 0x00F0u) << 12) | 0x43004300u;
        __nv_bfloat162 h0, h1, h2, h3;
        memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
        dst[0] = __hmul2(__hsub2(h0, c136), sc2);
        dst[1] = __hmul2(__hsub2(h1, c136), sc2);
        dst[2] = __hmul2(__hsub2(h2, c136), sc2);
        dst[3] = __hmul2(__hsub2(h3, c136), sc2);
    };

    const int br = tid >> 2;
    const int bc16 = (tid & 3) << 4;
    const int gn = n0 + br;

    for (int m_off = 0; m_off < ng; m_off += BM) {
        int m_cur = min(BM, ng - m_off);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.f);
        wmma::fill_fragment(acc1, 0.f);

        auto load_k = [&](int k0, uint4 va_out[2], uint2 &qw_out, __nv_bfloat16 &sc_out) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int q = tid + u * 256;
                int ar = q >> 3, ac8 = (q & 7) << 3;
                va_out[u] = (ar < m_cur)
                    ? *reinterpret_cast<const uint4 *>(xh + (size_t)(b0 + m_off + ar) * I + k0 + ac8)
                    : make_uint4(0, 0, 0, 0);
            }
            if (gn < O) {
                const uint2 *qp = reinterpret_cast<const uint2 *>(Q + ((size_t)e * O + gn) * nb + ((k0 + bc16) >> 1));
                const __nv_bfloat16 *sp = S_ptr + ((size_t)e * O + gn) * ngrp + ((k0 + bc16) / GS);
                qw_out = reuse_q ? __ldg(qp) : __ldcs(qp);
                sc_out = reuse_q ? __ldg(sp) : __ldcs(sp);
            } else {
                qw_out = make_uint2(0, 0);
                sc_out = __float2bfloat16_rn(0.f);
            }
        };

        uint4 va_cur[2];
        uint2 qw_cur;
        __nv_bfloat16 sc_cur;
        if (I > 0) load_k(0, va_cur, qw_cur, sc_cur);

        for (int k0 = 0; k0 < I; k0 += BK) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int q = tid + u * 256;
                int ar = q >> 3, ac8 = (q & 7) << 3;
                *reinterpret_cast<uint4 *>(&smem.ab.sA[ar][ac8]) = va_cur[u];
            }
            if (gn < O) {
                __nv_bfloat162 sc2 = __bfloat162bfloat162(sc_cur);
                __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(&smem.ab.sB[br][bc16]);
                unpack8_sc(qw_cur.x, sc2, dst + 0);
                unpack8_sc(qw_cur.y, sc2, dst + 4);
            } else {
                uint4 z4 = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc16 + 0]) = z4;
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc16 + 8]) = z4;
            }
            __syncthreads();

            uint4 va_nxt[2];
            uint2 qw_nxt;
            __nv_bfloat16 sc_nxt;
            if (k0 + BK < I) load_k(k0 + BK, va_nxt, qw_nxt, sc_nxt);

            if (wm < m_cur) {
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf0, bf1;
                    wmma::load_matrix_sync(af,  &smem.ab.sA[wm][kk], LD);
                    wmma::load_matrix_sync(bf0, &smem.ab.sB[wn][kk], LD);
                    wmma::load_matrix_sync(bf1, &smem.ab.sB[wn + 16][kk], LD);
                    wmma::mma_sync(acc0, af, bf0, acc0);
                    wmma::mma_sync(acc1, af, bf1, acc1);
                }
            }
            __syncthreads();
            if (k0 + BK < I) {
                va_cur[0] = va_nxt[0]; va_cur[1] = va_nxt[1];
                qw_cur = qw_nxt;
                sc_cur = sc_nxt;
            }
        }
        if (wm < m_cur) {
            wmma::store_matrix_sync(&smem.sC[wm][wn],      acc0, BN, wmma::mem_row_major);
            wmma::store_matrix_sync(&smem.sC[wm][wn + 16], acc1, BN, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < m_cur * BN; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            if (n0 + c < O) y[(size_t)(b0 + m_off + r) * O + n0 + c] = smem.sC[r][c];
        }
        __syncthreads();
    }
#else
    (void)Q; (void)S_ptr; (void)xh; (void)y; (void)beg; (void)I; (void)O;
#endif
}

/* Grouped INT8 WMMA BF16 Tensor Core GEMM (GS=0 per-row F32, or GS=32/64 BF16 scales, BM=64 BN=64 BK=64) */
template<int GS>
__global__ void q4_moe_group_q8_tc_kernel(const int8_t * __restrict__ Q,
                                          const void * __restrict__ S_ptr,
                                          const __nv_bfloat16 * __restrict__ xh,
                                          float * __restrict__ y,
                                          const int * __restrict__ beg,
                                          int I, int O) {
#if defined(Q4_HAS_BF16_WMMA)
    const int e = blockIdx.y;
    const int b0 = beg[e], b1 = beg[e + 1];
    const int ng = b1 - b0;
    if (ng <= 0) return;

    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;
    __shared__ float s_sc[BN];

    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5;
    const int wm = (wid >> 1) * 16;
    const int wn = (wid & 1) * 32;
    const int reuse_q = (ng > BM);

    if constexpr (GS == 0) {
        if (tid < BN) {
            const float *sf = reinterpret_cast<const float *>(S_ptr);
            s_sc[tid] = (n0 + tid < O) ? sf[(size_t)e * O + n0 + tid] : 0.f;
        }
    }

    auto unpack4_bf16 = [](uint32_t w, float sc, __nv_bfloat162 *dst) {
        dst[0] = __floats2bfloat162_rn((float)(int8_t)(w & 0xFF) * sc, (float)(int8_t)((w >> 8) & 0xFF) * sc);
        dst[1] = __floats2bfloat162_rn((float)(int8_t)((w >> 16) & 0xFF) * sc, (float)(int8_t)((w >> 24) & 0xFF) * sc);
    };

    const int br = tid >> 2;
    const int bc16 = (tid & 3) << 4;
    const int gn = n0 + br;
    const int ngrp = (GS > 0) ? (I / GS) : 1;

    for (int m_off = 0; m_off < ng; m_off += BM) {
        int m_cur = min(BM, ng - m_off);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.f);
        wmma::fill_fragment(acc1, 0.f);

        auto load_k = [&](int k0, uint4 va_out[2], uint4 &qw_out, float &sc_out) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int q = tid + u * 256;
                int ar = q >> 3, ac8 = (q & 7) << 3;
                va_out[u] = (ar < m_cur)
                    ? *reinterpret_cast<const uint4 *>(xh + (size_t)(b0 + m_off + ar) * I + k0 + ac8)
                    : make_uint4(0, 0, 0, 0);
            }
            if (gn < O) {
                const uint4 *qp = reinterpret_cast<const uint4 *>(Q + ((size_t)e * O + gn) * I + k0 + bc16);
                qw_out = reuse_q ? __ldg(qp) : __ldcs(qp);
                if constexpr (GS > 0) {
                    const __nv_bfloat16 *sp = reinterpret_cast<const __nv_bfloat16 *>(S_ptr)
                        + ((size_t)e * O + gn) * ngrp + ((k0 + bc16) / GS);
                    sc_out = __bfloat162float(reuse_q ? __ldg(sp) : __ldcs(sp));
                } else {
                    sc_out = 1.f;
                }
            } else {
                qw_out = make_uint4(0, 0, 0, 0);
                sc_out = 0.f;
            }
        };

        uint4 va_cur[2], qw_cur;
        float sc_cur;
        if (I > 0) load_k(0, va_cur, qw_cur, sc_cur);

        for (int k0 = 0; k0 < I; k0 += BK) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int q = tid + u * 256;
                int ar = q >> 3, ac8 = (q & 7) << 3;
                *reinterpret_cast<uint4 *>(&smem.ab.sA[ar][ac8]) = va_cur[u];
            }
            if (gn < O) {
                __nv_bfloat162 *dst = reinterpret_cast<__nv_bfloat162 *>(&smem.ab.sB[br][bc16]);
                unpack4_bf16(qw_cur.x, sc_cur, dst + 0);
                unpack4_bf16(qw_cur.y, sc_cur, dst + 2);
                unpack4_bf16(qw_cur.z, sc_cur, dst + 4);
                unpack4_bf16(qw_cur.w, sc_cur, dst + 6);
            } else {
                uint4 z4 = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc16 + 0]) = z4;
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc16 + 8]) = z4;
            }
            __syncthreads();

            uint4 va_nxt[2], qw_nxt;
            float sc_nxt;
            if (k0 + BK < I) load_k(k0 + BK, va_nxt, qw_nxt, sc_nxt);

            if (wm < m_cur) {
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf0, bf1;
                    wmma::load_matrix_sync(af,  &smem.ab.sA[wm][kk], LD);
                    wmma::load_matrix_sync(bf0, &smem.ab.sB[wn][kk], LD);
                    wmma::load_matrix_sync(bf1, &smem.ab.sB[wn + 16][kk], LD);
                    wmma::mma_sync(acc0, af, bf0, acc0);
                    wmma::mma_sync(acc1, af, bf1, acc1);
                }
            }
            __syncthreads();
            if (k0 + BK < I) {
                va_cur[0] = va_nxt[0]; va_cur[1] = va_nxt[1];
                qw_cur = qw_nxt;
                sc_cur = sc_nxt;
            }
        }
        if (wm < m_cur) {
            wmma::store_matrix_sync(&smem.sC[wm][wn],      acc0, BN, wmma::mem_row_major);
            wmma::store_matrix_sync(&smem.sC[wm][wn + 16], acc1, BN, wmma::mem_row_major);
        }
        __syncthreads();
        for (int idx = tid; idx < m_cur * BN; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            if (n0 + c < O) {
                float v = smem.sC[r][c];
                if constexpr (GS == 0) v *= s_sc[c];
                y[(size_t)(b0 + m_off + r) * O + n0 + c] = v;
            }
        }
        __syncthreads();
    }
#else
    (void)Q; (void)S_ptr; (void)xh; (void)y; (void)beg; (void)I; (void)O;
#endif
}

/* ---------- Workload activation & routing calibration collector (Q4_CAL_OUT) ---------- */
struct Q4CalState {
    int active;
    int n_layers, D, E, moe_I;
    uint64_t total_toks;
    float *d_x2[Q4_CUDA_MAX_DEVS];   /* [stage_layers, D] */
    float *d_h2[Q4_CUDA_MAX_DEVS];   /* [stage_layers, E, moe_I] */
    uint32_t *d_ecnt[Q4_CUDA_MAX_DEVS]; /* [stage_layers, E] */
    float *d_ewt[Q4_CUDA_MAX_DEVS];  /* [stage_layers, E] */
};
static Q4CalState g_cal = {};

__global__ static void q4_cal_accum_x2_kernel(const float * __restrict__ xn, int S, int D, float * __restrict__ out_x2) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.f;
    for (int s = 0; s < S; s++) {
        float v = xn[(size_t)s * D + d];
        acc += v * v;
    }
    atomicAdd(out_x2 + d, acc);
}

__global__ static void q4_cal_accum_route_kernel(const int * __restrict__ sel, const float * __restrict__ rw,
                                                 int T, uint32_t * __restrict__ ecnt, float * __restrict__ ewt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) {
        int e = sel[i];
        atomicAdd(ecnt + e, 1u);
        atomicAdd(ewt + e, rw[i]);
    }
}

__global__ static void q4_cal_accum_h2_bf16_kernel(const __nv_bfloat16 * __restrict__ xh,
                                                   const int * __restrict__ beg,
                                                   int I, float * __restrict__ out_h2) {
    int e = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;
    int b0 = beg[e], b1 = beg[e + 1];
    if (b0 >= b1) return;
    float acc = 0.f;
    for (int r = b0; r < b1; r++) {
        float v = __bfloat162float(xh[(size_t)r * I + i]);
        acc += v * v;
    }
    atomicAdd(out_h2 + (size_t)e * I + i, acc);
}

__global__ static void q4_cal_accum_h2_s1_kernel(const float * __restrict__ glu,
                                                 const int * __restrict__ sel,
                                                 int K, int I, float * __restrict__ out_h2) {
    int k = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K || i >= I) return;
    int e = sel[k];
    float v = glu[(size_t)k * I + i];
    atomicAdd(out_h2 + (size_t)e * I + i, v * v);
}

extern "C" int q4_cuda_cal_start(const Q4CudaModel *gm) {
    if (!g_ok || !gm || !gm->active) return -1;
    if (g_cal.active) return 0;
    const Q4CudaCfg *c = &gm->c;
    memset(&g_cal, 0, sizeof(g_cal));
    g_cal.n_layers = c->n_layers;
    g_cal.D = c->D;
    g_cal.E = c->E;
    g_cal.moe_I = c->moe_I;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;
    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        int nl = gm->stage_end[s] - gm->stage_beg[s];
        if (nl <= 0) continue;
        size_t bx2 = (size_t)nl * c->D * sizeof(float);
        size_t bh2 = (size_t)nl * c->E * c->moe_I * sizeof(float);
        size_t bec = (size_t)nl * c->E * sizeof(uint32_t);
        size_t bew = (size_t)nl * c->E * sizeof(float);
        if (cudaMalloc(&g_cal.d_x2[s], bx2) != cudaSuccess ||
            cudaMalloc(&g_cal.d_h2[s], bh2) != cudaSuccess ||
            cudaMalloc(&g_cal.d_ecnt[s], bec) != cudaSuccess ||
            cudaMalloc(&g_cal.d_ewt[s], bew) != cudaSuccess) return -1;
        cudaMemset(g_cal.d_x2[s], 0, bx2);
        cudaMemset(g_cal.d_h2[s], 0, bh2);
        cudaMemset(g_cal.d_ecnt[s], 0, bec);
        cudaMemset(g_cal.d_ewt[s], 0, bew);
    }
    select_stage(0);
    g_cal.active = 1;
    return 0;
}

extern "C" int q4_cuda_cal_save(const Q4CudaModel *gm, const char *path) {
    if (!g_cal.active || !gm || !path) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const Q4CudaCfg *c = &gm->c;
    int nl_tot = c->n_layers, D = c->D, E = c->E, I = c->moe_I;
    float *h_x2 = (float *)calloc((size_t)nl_tot * D, sizeof(float));
    float *h_h2 = (float *)calloc((size_t)nl_tot * E * I, sizeof(float));
    uint32_t *h_ecnt = (uint32_t *)calloc((size_t)nl_tot * E, sizeof(uint32_t));
    float *h_ewt = (float *)calloc((size_t)nl_tot * E, sizeof(float));
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;
    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        cudaStreamSynchronize(g_st);
        int b = gm->stage_beg[s], nl = gm->stage_end[s] - b;
        if (nl <= 0) continue;
        cudaMemcpy(h_x2 + (size_t)b * D, g_cal.d_x2[s], (size_t)nl * D * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_h2 + (size_t)b * E * I, g_cal.d_h2[s], (size_t)nl * E * I * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ecnt + (size_t)b * E, g_cal.d_ecnt[s], (size_t)nl * E * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ewt + (size_t)b * E, g_cal.d_ewt[s], (size_t)nl * E * sizeof(float), cudaMemcpyDeviceToHost);
    }
    select_stage(0);
    /* Header: magic "Q4CL" + version(1) + n_layers + D + E + moe_I + total_toks(u64) */
    const char magic[4] = {'Q', '4', 'C', 'L'};
    uint32_t hdr[5] = {1u, (uint32_t)nl_tot, (uint32_t)D, (uint32_t)E, (uint32_t)I};
    fwrite(magic, 1, 4, f);
    fwrite(hdr, sizeof(uint32_t), 5, f);
    fwrite(&g_cal.total_toks, sizeof(uint64_t), 1, f);
    fwrite(h_x2, sizeof(float), (size_t)nl_tot * D, f);
    fwrite(h_h2, sizeof(float), (size_t)nl_tot * E * I, f);
    fwrite(h_ecnt, sizeof(uint32_t), (size_t)nl_tot * E, f);
    fwrite(h_ewt, sizeof(float), (size_t)nl_tot * E, f);
    fclose(f);
    free(h_x2); free(h_h2); free(h_ecnt); free(h_ewt);
    fprintf(stderr, "[q4-cal] saved calibration (%llu tokens, L=%d D=%d E=%d I=%d) -> %s\n",
            (unsigned long long)g_cal.total_toks, nl_tot, D, E, I, path);
    return 0;
}

/* Fallback grouped F32/Q4 MoE kernel for tiny oracle or non-WMMA */
template<int XQ>
__global__ void q4_moe_group_warp_kernel(const void * __restrict__ Q,
                                         const float * __restrict__ S_ptr,
                                         const float * __restrict__ x,
                                         float * __restrict__ y,
                                         const int * __restrict__ beg,
                                         int I, int O) {
    int e = blockIdx.y;
    int b0 = beg[e], b1 = beg[e + 1];
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b0 >= b1 || o >= O) return;
    for (int t = b0; t < b1; t++) {
        const float *xt = x + (size_t)t * I;
        float acc = 0.f;
        if constexpr (XQ == 1) {
            int nb = I >> 1, n4 = nb >> 2;
            const uint32_t *w = reinterpret_cast<const uint32_t *>((const unsigned char *)Q + ((size_t)e * O + o) * nb);
            for (int g = lane; g < n4; g += 32) {
                const float4 *xv = reinterpret_cast<const float4 *>(xt + (g << 3));
                acc += dot_u32_q4(w[g], xv[0], xv[1]);
            }
            acc = warp_sum(acc) * S_ptr[(size_t)e * O + o];
        } else {
            const float *w = (const float *)Q + ((size_t)e * O + o) * I;
            for (int i = lane; i < I; i += 32) acc += w[i] * xt[i];
            acc = warp_sum(acc);
        }
        if (!lane) y[(size_t)t * O + o] = acc;
    }
}

/* Fallback grouped INT4(GS>0)/INT8(GS>=0) MoE kernel for tiny oracle or non-WMMA */
__global__ void q4_moe_group_warp_g_kernel(const void * __restrict__ Q,
                                           const void * __restrict__ S_ptr,
                                           const float * __restrict__ x,
                                           float * __restrict__ y,
                                           const int * __restrict__ beg,
                                           int I, int O, int xq, int xgs) {
    int e = blockIdx.y;
    int b0 = beg[e], b1 = beg[e + 1];
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b0 >= b1 || o >= O) return;
    int ngrp = (xgs > 0) ? (I / xgs) : 1;
    for (int t = b0; t < b1; t++) {
        const float *xt = x + (size_t)t * I;
        float acc = 0.f;
        if (xq == 1) {
            int nb = I >> 1;
            const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O + o) * nb;
            const __nv_bfloat16 *sc = (const __nv_bfloat16 *)S_ptr + ((size_t)e * O + o) * ngrp;
            for (int i = lane; i < I; i += 32) {
                unsigned char b = w[i >> 1];
                int q = (i & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
                acc += (float)(q - 8) * __bfloat162float(sc[i / xgs]) * xt[i];
            }
            acc = warp_sum(acc);
        } else {
            const int8_t *w = (const int8_t *)Q + ((size_t)e * O + o) * I;
            if (xgs == 0) {
                const float *sf = (const float *)S_ptr;
                for (int i = lane; i < I; i += 32) acc += (float)w[i] * xt[i];
                acc = warp_sum(acc) * sf[(size_t)e * O + o];
            } else {
                const __nv_bfloat16 *sc = (const __nv_bfloat16 *)S_ptr + ((size_t)e * O + o) * ngrp;
                for (int i = lane; i < I; i += 32)
                    acc += (float)w[i] * __bfloat162float(sc[i / xgs]) * xt[i];
                acc = warp_sum(acc);
            }
        }
        if (!lane) y[(size_t)t * O + o] = acc;
    }
}

__global__ void q4_silu_mul_gu_kernel(float * __restrict__ glu, __nv_bfloat16 * __restrict__ gluh,
                                      const float * __restrict__ gu, int T, int I) {
    if ((I & 3) == 0) {
        int n4 = I >> 2;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (size_t)T * n4) return;
        int t = (int)(idx / n4), i4 = (int)(idx % n4);
        const float4 *gu4 = reinterpret_cast<const float4 *>(gu);
        float4 g = gu4[(size_t)t * (2 * n4) + i4];
        float4 u = gu4[(size_t)t * (2 * n4) + n4 + i4];
        float4 v = { q4_silu(g.x) * u.x, q4_silu(g.y) * u.y, q4_silu(g.z) * u.z, q4_silu(g.w) * u.w };
        if (glu) reinterpret_cast<float4 *>(glu)[idx] = v;
        if (gluh) {
            __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
            __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
            uint2 u2;
            memcpy(&u2.x, &h0, 4);
            memcpy(&u2.y, &h1, 4);
            reinterpret_cast<uint2 *>(gluh)[idx] = u2;
        }
        return;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * I) return;
    int t = (int)(idx / I), i = (int)(idx % I);
    float g = gu[(size_t)t * 2 * I + i];
    float u = gu[(size_t)t * 2 * I + I + i];
    float v = q4_silu(g) * u;
    if (glu) glu[idx] = v;
    if (gluh) gluh[idx] = __float2bfloat16_rn(v);
}

__global__ void q4_moe_combine_kernel(float * __restrict__ out, const float * __restrict__ slots,
                                      const int * __restrict__ rowof, const float * __restrict__ w,
                                      int S, int K, int D) {
    if ((D & 3) == 0) {
        int n4 = D >> 2;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (size_t)S * n4) return;
        int s = (int)(idx / n4), d4 = (int)(idx % n4);
        const float4 *s4 = reinterpret_cast<const float4 *>(slots);
        float4 acc = {0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < K; k++) {
            int slot = rowof[(size_t)s * K + k];
            float wk = w[(size_t)s * K + k];
            float4 v = s4[(size_t)slot * n4 + d4];
            acc.x += wk * v.x; acc.y += wk * v.y; acc.z += wk * v.z; acc.w += wk * v.w;
        }
        reinterpret_cast<float4 *>(out)[idx] = acc;
        return;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)S * D) return;
    int s = (int)(idx / D), d = (int)(idx % D);
    float acc = 0.f;
    for (int k = 0; k < K; k++) {
        int slot = rowof[(size_t)s * K + k];
        acc += w[(size_t)s * K + k] * slots[(size_t)slot * D + d];
    }
    out[idx] = acc;
}

__global__ void q4_silu_mul_vec_kernel(float * __restrict__ a, const float * __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = q4_silu(a[i]) * b[i];
}

__global__ void q4_sgate_add_kernel(float * __restrict__ out, const float * __restrict__ so,
                                    const float * __restrict__ gv, int S, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)S * D) return;
    int s = (int)(idx / D);
    out[idx] += q4_sig(gv[s]) * so[idx];
}

/* ---------------- workspace arena ---------------- */
static int grow(void **p, size_t *cap, size_t need) {
    return cuda_common_grow_dev(p, cap, need, nullptr);
}

static inline void launch_q8_tc(Q4CudaWt W, const __nv_bfloat16 *xh, float *y, int S, int I, int O) {
    if (S >= 2 && S <= 8 && O <= 4096 && I >= 512 && (I % 32) == 0) {
        int nt = I >= 2048 ? 128 : (I >= 1024 ? 64 : 32);
        q4_gemm_q8_smalls_1row_blk_kernel<8><<<O, nt, 0, g_st>>>(
            (const int8_t *)W.d, W.s, xh, y, nullptr, 0.f, S, I, O);
    } else if (S >= 9 && S <= 24 && O <= 2048 && I >= 512 && (I % 32) == 0) {
        int nt = I >= 2048 ? 128 : (I >= 1024 ? 64 : 32);
        q4_gemm_q8_smalls_1row_blk_kernel<24><<<O, nt, 0, g_st>>>(
            (const int8_t *)W.d, W.s, xh, y, nullptr, 0.f, S, I, O);
    } else if (S <= 32 && (I % 128) == 0 && (S <= 16 || O <= 4096)) {
        q4_gemm_q8_tc_bm32_kernel<<<dim3((O + 63) / 64, (S + 15) / 16), 128, 0, g_st>>>(
            (const int8_t *)W.d, W.s, xh, y, nullptr, 0.f, S, I, O);
    } else {
        q4_gemm_q8_tc_kernel<<<dim3((O + 63) / 64, (S + 63) / 64), 256, 0, g_st>>>(
            (const int8_t *)W.d, W.s, xh, y, S, I, O);
    }
}

static void launch_mm_act(float *y, const float *x, Q4CudaWt W, int S, int I, int O,
                          int act_mode, float act_scale) {
    if (S == 1) {
        if (O <= 512 && I >= 1024) {
            if (W.is_q8)
                q4_gemv_q8_1row_blk_kernel<<<O, 256, 0, g_st>>>((const int8_t *)W.d, W.s, x, y, I, O, act_mode, act_scale);
            else if (W.is_bf16)
                q4_gemv_1row_blk_kernel<1><<<O, 256, 0, g_st>>>(W.d, x, y, I, O, act_mode, act_scale);
            else
                q4_gemv_1row_blk_kernel<0><<<O, 256, 0, g_st>>>(W.d, x, y, I, O, act_mode, act_scale);
            return;
        }
        if (W.is_q8) {
            int warps = (O + 3) / 4;
            if (O <= 2048 && I >= 1024) {
                /* 2 warps/block (256 blocks for O=2048 -> 3.05 waves on 84 SMs vs 1.52 waves) */
                int blks = (warps + 1) / 2;
                q4_gemv_q8_4row_kernel<<<blks, 64, 0, g_st>>>((const int8_t *)W.d, W.s, x, y, I, O);
            } else {
                int blks = (warps + 3) / 4;
                q4_gemv_q8_4row_kernel<<<blks, 128, 0, g_st>>>((const int8_t *)W.d, W.s, x, y, I, O);
            }
        } else if (W.is_bf16) {
            int warps = (O + 1) / 2;
            int blks = (warps + 3) / 4;
            q4_gemv_2row_kernel<1><<<blks, 128, 0, g_st>>>(W.d, x, y, I, O);
        } else {
            int warps = (O + 1) / 2;
            int blks = (warps + 3) / 4;
            q4_gemv_2row_kernel<0><<<blks, 128, 0, g_st>>>(W.d, x, y, I, O);
        }
        return;
    }
    if (S >= 2 && S <= 24 && W.is_bf16 && act_mode == 0 && O <= 2048 && I >= 256 && (I % 8) == 0) {
        int nt = I >= 1024 ? 128 : (I >= 512 ? 64 : 32);
        if (S <= 8)
            q4_gemm_bf16_smalls_1row_blk_kernel<8><<<O, nt, 0, g_st>>>((const __nv_bfloat16 *)W.d, x, y, S, I, O);
        else
            q4_gemm_bf16_smalls_1row_blk_kernel<24><<<O, nt, 0, g_st>>>((const __nv_bfloat16 *)W.d, x, y, S, I, O);
        return;
    }
    if (g_sm_major >= 8 && S >= 2 && (W.is_q8 || W.is_bf16) && (I % 32) == 0 && O >= 16) {
        grow((void **)&g_ws.xh, &g_ws.cap_xh, (size_t)S * I * sizeof(__nv_bfloat16));
        size_t n = (size_t)S * I;
        int blks = (int)((n + 1023) / 1024);
        q4_f32_to_bf16_kernel<<<blks, 256, 0, g_st>>>(x, g_ws.xh, n);
        if (W.is_q8)
            launch_q8_tc(W, g_ws.xh, y, S, I, O);
        else
            q4_gemm_bf16_tc_kernel<<<dim3((O + 63) / 64, (S + 63) / 64), 128, 0, g_st>>>((const __nv_bfloat16 *)W.d, g_ws.xh, y, S, I, O);
        return;
    }
    dim3 grid((O + 3) / 4, S);
    if (W.is_q8) q4_gemm_warp_kernel<2><<<grid, 128, 0, g_st>>>(W.d, W.s, x, y, S, I, O);
    else if (W.is_bf16) q4_gemm_warp_kernel<1><<<grid, 128, 0, g_st>>>(W.d, nullptr, x, y, S, I, O);
    else q4_gemm_warp_kernel<0><<<grid, 128, 0, g_st>>>(W.d, nullptr, x, y, S, I, O);
}
static void launch_mm(float *y, const float *x, Q4CudaWt W, int S, int I, int O) {
    launch_mm_act(y, x, W, S, I, O, 0, 1.f);
}

/* ---------------- S=1 CUDA Graph cache ---------------- */
static const Q4CudaModel *g_dec_gm = nullptr;
static const Q4CudaState *g_dec_gs = nullptr;
static int g_dec_has_ple = 0;
static int g_dec_sparse = 0;

static void invalidate_dec_graph(void) {
    for (int s = 0; s < g_n_devs; s++) {
        if (g_devs[s].dec_exec) {
            select_stage(s);
            cudaGraphExecDestroy(g_devs[s].dec_exec);
            g_devs[s].dec_exec = nullptr;
        }
    }
    g_dec_gm = nullptr; g_dec_gs = nullptr; g_dec_has_ple = 0; g_dec_sparse = 0;
}

/* ---------------- state lifecycle ---------------- */
extern "C" int q4_cuda_state_init(const Q4CudaModel *gm, Q4CudaState *gs, int max_ctx) {
    memset(gs, 0, sizeof(*gs));
    const Q4CudaCfg *c = &gm->c;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;
    gs->n_stages = n_stages;
    gs->n_layers = c->n_layers;
    gs->cap = max_ctx;
    gs->d_K = (uint16_t **)calloc(c->n_layers, sizeof(uint16_t *));
    gs->d_V = (uint16_t **)calloc(c->n_layers, sizeof(uint16_t *));
    gs->d_idx_k_comp = (uint16_t **)calloc(c->n_layers, sizeof(uint16_t *));
    gs->d_idx_k_tail = (float **)calloc(c->n_layers, sizeof(float *));
    gs->idx_n_comp = (int *)calloc(c->n_layers, sizeof(int));
    gs->idx_tail_len = (int *)calloc(c->n_layers, sizeof(int));
    gs->d_lin_state = (float **)calloc(c->n_layers, sizeof(float *));
    gs->d_lin_conv = (float **)calloc(c->n_layers, sizeof(float *));
    gs->d_ple_conv = (float **)calloc(c->n_layers, sizeof(float *));
    gs->layer_stage = (int *)calloc(c->n_layers, sizeof(int));
    if (!gs->d_K || !gs->d_V || !gs->d_idx_k_comp || !gs->d_idx_k_tail ||
        !gs->idx_n_comp || !gs->idx_tail_len || !gs->d_lin_state ||
        !gs->d_lin_conv || !gs->d_ple_conv || !gs->layer_stage) {
        q4_cuda_state_free(gs);
        return -1;
    }

    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        if (cudaMalloc(&gs->d_pos[s], sizeof(int)) != cudaSuccess ||
            cudaMalloc(&gs->d_idx_st[s], (size_t)c->n_layers * 2 * sizeof(int)) != cudaSuccess) {
            q4_cuda_state_free(gs);
            return -1;
        }
        cudaMemset(gs->d_pos[s], 0, sizeof(int));
        cudaMemset(gs->d_idx_st[s], 0, (size_t)c->n_layers * 2 * sizeof(int));
    }

    int max_groups = max_ctx / c->idx_ratio + 2;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;

    for (int i = 0; i < c->n_layers; i++) {
        int s = gm->L[i].stage;
        gs->layer_stage[i] = s;
        select_stage(s);
        if (c->is_linear[i]) {
            size_t sn = (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float);
            size_t cn = (size_t)c->conv_dim * c->conv_k * sizeof(float);
            if (cudaMalloc(&gs->d_lin_state[i], sn) != cudaSuccess ||
                cudaMalloc(&gs->d_lin_conv[i], cn) != cudaSuccess) {
                q4_cuda_state_free(gs);
                return -1;
            }
            cudaMemset(gs->d_lin_state[i], 0, sn);
            cudaMemset(gs->d_lin_conv[i], 0, cn);
        } else {
            size_t kvn = (size_t)max_ctx * c->n_kv * c->head_dim * sizeof(uint16_t);
            size_t gcn = (size_t)max_groups * c->idx_hd * sizeof(uint16_t);
            size_t gtn = (size_t)c->idx_ratio * c->idx_hd * sizeof(float);
            if (cudaMalloc(&gs->d_K[i], kvn) != cudaSuccess ||
                cudaMalloc(&gs->d_V[i], kvn) != cudaSuccess ||
                cudaMalloc(&gs->d_idx_k_comp[i], gcn) != cudaSuccess ||
                cudaMalloc(&gs->d_idx_k_tail[i], gtn) != cudaSuccess) {
                q4_cuda_state_free(gs);
                return -1;
            }
            cudaMemset(gs->d_idx_k_comp[i], 0, gcn);
            cudaMemset(gs->d_idx_k_tail[i], 0, gtn);
        }
        if (c->has_ple[i]) {
            size_t pn = (size_t)ple_slen * c->hc_D * sizeof(float);
            if (cudaMalloc(&gs->d_ple_conv[i], pn) != cudaSuccess) {
                q4_cuda_state_free(gs);
                return -1;
            }
            cudaMemset(gs->d_ple_conv[i], 0, pn);
        }
    }
    select_stage(0);
    return 0;
}

extern "C" int q4_cuda_state_reset(const Q4CudaModel *gm, Q4CudaState *gs) {
    if (!g_ok || !gm || !gs) return -1;
    const Q4CudaCfg *c = &gm->c;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;

    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        if (cudaMemsetAsync(gs->d_pos[s], 0, sizeof(int), g_st) != cudaSuccess ||
            cudaMemsetAsync(gs->d_idx_st[s], 0, (size_t)c->n_layers * 2 * sizeof(int), g_st) != cudaSuccess)
            return -1;
        for (int i = gm->stage_beg[s]; i < gm->stage_end[s]; i++) {
            if (c->is_linear[i]) {
                size_t sn = (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float);
                size_t cn = (size_t)c->conv_dim * c->conv_k * sizeof(float);
                if (cudaMemsetAsync(gs->d_lin_state[i], 0, sn, g_st) != cudaSuccess ||
                    cudaMemsetAsync(gs->d_lin_conv[i], 0, cn, g_st) != cudaSuccess)
                    return -1;
            } else {
                gs->idx_n_comp[i] = 0;
                gs->idx_tail_len[i] = 0;
                size_t gtn = (size_t)c->idx_ratio * c->idx_hd * sizeof(float);
                if (cudaMemsetAsync(gs->d_idx_k_tail[i], 0, gtn, g_st) != cudaSuccess)
                    return -1;
            }
            if (c->has_ple[i]) {
                size_t pn = (size_t)ple_slen * c->hc_D * sizeof(float);
                if (cudaMemsetAsync(gs->d_ple_conv[i], 0, pn, g_st) != cudaSuccess)
                    return -1;
            }
        }
        if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    }
    gs->len = 0;
    select_stage(0);
    return 0;
}

extern "C" void q4_cuda_state_free(Q4CudaState *gs) {
    if (gs == g_dec_gs) invalidate_dec_graph();
    for (int s = 0; s < gs->n_stages && s < Q4_CUDA_MAX_DEVS; s++) {
        select_stage(s);
        cudaFree(gs->d_pos[s]);
        cudaFree(gs->d_idx_st[s]);
    }
    for (int i = 0; i < gs->n_layers; i++) {
        if (gs->layer_stage) select_stage(gs->layer_stage[i]);
        if (gs->d_K) cudaFree(gs->d_K[i]);
        if (gs->d_V) cudaFree(gs->d_V[i]);
        if (gs->d_idx_k_comp) cudaFree(gs->d_idx_k_comp[i]);
        if (gs->d_idx_k_tail) cudaFree(gs->d_idx_k_tail[i]);
        if (gs->d_lin_state) cudaFree(gs->d_lin_state[i]);
        if (gs->d_lin_conv) cudaFree(gs->d_lin_conv[i]);
        if (gs->d_ple_conv) cudaFree(gs->d_ple_conv[i]);
    }
    free(gs->d_K); free(gs->d_V);
    free(gs->d_idx_k_comp); free(gs->d_idx_k_tail);
    free(gs->idx_n_comp); free(gs->idx_tail_len);
    free(gs->d_lin_state); free(gs->d_lin_conv); free(gs->d_ple_conv);
    free(gs->layer_stage);
    memset(gs, 0, sizeof(*gs));
    if (g_ok) select_stage(0);
}

extern "C" int q4_cuda_rewind_init(const Q4CudaModel *gm, Q4CudaRewind *rw) {
    memset(rw, 0, sizeof(*rw));
    if (!g_ok || !gm) return -1;
    const Q4CudaCfg *c = &gm->c;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;
    rw->n_layers = c->n_layers;
    rw->n_stages = n_stages;
    rw->d_idx_k_tail = (float **)calloc(c->n_layers, sizeof(float *));
    rw->d_lin_state = (float **)calloc(c->n_layers, sizeof(float *));
    rw->d_lin_conv = (float **)calloc(c->n_layers, sizeof(float *));
    rw->d_ple_conv = (float **)calloc(c->n_layers, sizeof(float *));
    rw->layer_stage = (int *)calloc(c->n_layers, sizeof(int));
    if (!rw->d_idx_k_tail || !rw->d_lin_state || !rw->d_lin_conv ||
        !rw->d_ple_conv || !rw->layer_stage) {
        q4_cuda_rewind_free(rw);
        return -1;
    }
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        if (cudaMalloc(&rw->d_idx_st[s], (size_t)c->n_layers * 2 * sizeof(int)) != cudaSuccess) {
            q4_cuda_rewind_free(rw);
            return -1;
        }
        for (int i = gm->stage_beg[s]; i < gm->stage_end[s]; i++) {
            rw->layer_stage[i] = s;
            if (c->is_linear[i]) {
                size_t sn = (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float);
                size_t cn = (size_t)c->conv_dim * c->conv_k * sizeof(float);
                if (cudaMalloc(&rw->d_lin_state[i], sn) != cudaSuccess ||
                    cudaMalloc(&rw->d_lin_conv[i], cn) != cudaSuccess) {
                    q4_cuda_rewind_free(rw);
                    return -1;
                }
            } else {
                size_t gtn = (size_t)c->idx_ratio * c->idx_hd * sizeof(float);
                if (cudaMalloc(&rw->d_idx_k_tail[i], gtn) != cudaSuccess) {
                    q4_cuda_rewind_free(rw);
                    return -1;
                }
            }
            if (c->has_ple[i]) {
                size_t pn = (size_t)ple_slen * c->hc_D * sizeof(float);
                if (cudaMalloc(&rw->d_ple_conv[i], pn) != cudaSuccess) {
                    q4_cuda_rewind_free(rw);
                    return -1;
                }
            }
        }
    }
    select_stage(0);
    return 0;
}

extern "C" void q4_cuda_rewind_free(Q4CudaRewind *rw) {
    if (!rw) return;
    for (int s = 0; s < rw->n_stages && s < Q4_CUDA_MAX_DEVS; s++) {
        select_stage(s);
        if (rw->d_idx_st[s]) cudaFree(rw->d_idx_st[s]);
    }
    for (int i = 0; i < rw->n_layers; i++) {
        if (rw->layer_stage) select_stage(rw->layer_stage[i]);
        if (rw->d_idx_k_tail && rw->d_idx_k_tail[i]) cudaFree(rw->d_idx_k_tail[i]);
        if (rw->d_lin_state && rw->d_lin_state[i]) cudaFree(rw->d_lin_state[i]);
        if (rw->d_lin_conv && rw->d_lin_conv[i]) cudaFree(rw->d_lin_conv[i]);
        if (rw->d_ple_conv && rw->d_ple_conv[i]) cudaFree(rw->d_ple_conv[i]);
    }
    free(rw->d_idx_k_tail);
    free(rw->d_lin_state); free(rw->d_lin_conv); free(rw->d_ple_conv);
    free(rw->layer_stage);
    memset(rw, 0, sizeof(*rw));
    if (g_ok) select_stage(0);
}

static int q4_cuda_rewind_copy(const Q4CudaModel *gm, const Q4CudaState *gs, Q4CudaRewind *rw, int to_rw) {
    if (!g_ok || !gm || !gs || !rw) return -1;
    const Q4CudaCfg *c = &gm->c;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;
    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        size_t idx_bytes = (size_t)c->n_layers * 2 * sizeof(int);
        void *dst_st = to_rw ? (void *)rw->d_idx_st[s] : (void *)gs->d_idx_st[s];
        const void *src_st = to_rw ? (const void *)gs->d_idx_st[s] : (const void *)rw->d_idx_st[s];
        if (cudaMemcpyAsync(dst_st, src_st, idx_bytes, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
            return -1;
        for (int i = gm->stage_beg[s]; i < gm->stage_end[s]; i++) {
            if (c->is_linear[i]) {
                size_t sn = (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float);
                size_t cn = (size_t)c->conv_dim * c->conv_k * sizeof(float);
                if (to_rw) {
                    if (cudaMemcpyAsync(rw->d_lin_state[i], gs->d_lin_state[i], sn, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess ||
                        cudaMemcpyAsync(rw->d_lin_conv[i], gs->d_lin_conv[i], cn, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
                        return -1;
                } else {
                    if (cudaMemcpyAsync(gs->d_lin_state[i], rw->d_lin_state[i], sn, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess ||
                        cudaMemcpyAsync(gs->d_lin_conv[i], rw->d_lin_conv[i], cn, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
                        return -1;
                }
            } else {
                size_t gtn = (size_t)c->idx_ratio * c->idx_hd * sizeof(float);
                void *dt = to_rw ? (void *)rw->d_idx_k_tail[i] : (void *)gs->d_idx_k_tail[i];
                const void *st_p = to_rw ? (const void *)gs->d_idx_k_tail[i] : (const void *)rw->d_idx_k_tail[i];
                if (cudaMemcpyAsync(dt, st_p, gtn, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
                    return -1;
            }
            if (c->has_ple[i]) {
                size_t pn = (size_t)ple_slen * c->hc_D * sizeof(float);
                void *dp = to_rw ? (void *)rw->d_ple_conv[i] : (void *)gs->d_ple_conv[i];
                const void *sp = to_rw ? (const void *)gs->d_ple_conv[i] : (const void *)rw->d_ple_conv[i];
                if (cudaMemcpyAsync(dp, sp, pn, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
                    return -1;
            }
        }
        if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    }
    select_stage(0);
    return 0;
}

extern "C" int q4_cuda_rewind_save(const Q4CudaModel *gm, const Q4CudaState *gs, Q4CudaRewind *rw) {
    if (!gm || !gs || !rw) return -1;
    if (q4_cuda_rewind_copy(gm, gs, rw, 1) != 0) return -1;
    rw->len = gs->len;
    return 0;
}

extern "C" int q4_cuda_rewind_restore(const Q4CudaModel *gm, Q4CudaState *gs, const Q4CudaRewind *rw) {
    if (!gm || !gs || !rw || rw->len < 0 || rw->len > gs->len || rw->len > gs->cap) return -1;
    if (q4_cuda_rewind_copy(gm, gs, (Q4CudaRewind *)rw, 0) != 0) return -1;
    gs->len = rw->len;
    return 0;
}

extern "C" int q4_cuda_state_download(const Q4CudaModel *gm, const Q4CudaState *gs,
                                      uint16_t **h_K, uint16_t **h_V,
                                      uint16_t **h_idx_comp, float **h_idx_tail,
                                      int *h_idx_n_comp, int *h_idx_tail_len,
                                      float **h_lin_state, float **h_lin_conv,
                                      float **h_ple_conv) {
    if (!g_ok || !gm || !gs) return -1;
    const Q4CudaCfg *c = &gm->c;
    int len = gs->len;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;

    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        int idx_st_host[Q4_CUDA_MAXL * 2];
        if (cudaMemcpyAsync(idx_st_host, gs->d_idx_st[s],
                            (size_t)c->n_layers * 2 * sizeof(int),
                            cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
            return -1;
        if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;

        for (int i = gm->stage_beg[s]; i < gm->stage_end[s]; i++) {
            if (c->is_linear[i]) {
                size_t sn = (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float);
                size_t cn = (size_t)c->conv_dim * c->conv_k * sizeof(float);
                if (cudaMemcpyAsync(h_lin_state[i], gs->d_lin_state[i], sn, cudaMemcpyDeviceToHost, g_st) != cudaSuccess ||
                    cudaMemcpyAsync(h_lin_conv[i], gs->d_lin_conv[i], cn, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
                    return -1;
            } else {
                int nc = idx_st_host[i * 2 + 0];
                int tl = idx_st_host[i * 2 + 1];
                h_idx_n_comp[i] = nc;
                h_idx_tail_len[i] = tl;
                if (len > 0) {
                    size_t kvn = (size_t)len * c->n_kv * c->head_dim * sizeof(uint16_t);
                    if (cudaMemcpyAsync(h_K[i], gs->d_K[i], kvn, cudaMemcpyDeviceToHost, g_st) != cudaSuccess ||
                        cudaMemcpyAsync(h_V[i], gs->d_V[i], kvn, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
                        return -1;
                }
                if (nc > 0) {
                    size_t gcn = (size_t)nc * c->idx_hd * sizeof(uint16_t);
                    if (cudaMemcpyAsync(h_idx_comp[i], gs->d_idx_k_comp[i], gcn, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
                        return -1;
                }
                size_t gtn = (size_t)c->idx_ratio * c->idx_hd * sizeof(float);
                if (cudaMemcpyAsync(h_idx_tail[i], gs->d_idx_k_tail[i], gtn, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
                    return -1;
            }
            if (c->has_ple[i]) {
                size_t pn = (size_t)ple_slen * c->hc_D * sizeof(float);
                if (cudaMemcpyAsync(h_ple_conv[i], gs->d_ple_conv[i], pn, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
                    return -1;
            }
        }
        if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    }
    select_stage(0);
    return 0;
}

extern "C" int q4_cuda_state_upload(const Q4CudaModel *gm, Q4CudaState *gs, int len,
                                    uint16_t *const *h_K, uint16_t *const *h_V,
                                    uint16_t *const *h_idx_comp, float *const *h_idx_tail,
                                    const int *h_idx_n_comp, const int *h_idx_tail_len,
                                    float *const *h_lin_state, float *const *h_lin_conv,
                                    float *const *h_ple_conv) {
    if (!g_ok || !gm || !gs || len < 0 || len > gs->cap) return -1;
    const Q4CudaCfg *c = &gm->c;
    int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;

    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        int idx_st_host[Q4_CUDA_MAXL * 2];
        memset(idx_st_host, 0, sizeof(idx_st_host));

        for (int i = gm->stage_beg[s]; i < gm->stage_end[s]; i++) {
            if (c->is_linear[i]) {
                size_t sn = (size_t)c->lin_vh * c->lin_kd * c->lin_vd * sizeof(float);
                size_t cn = (size_t)c->conv_dim * c->conv_k * sizeof(float);
                if (cudaMemcpyAsync(gs->d_lin_state[i], h_lin_state[i], sn, cudaMemcpyHostToDevice, g_st) != cudaSuccess ||
                    cudaMemcpyAsync(gs->d_lin_conv[i], h_lin_conv[i], cn, cudaMemcpyHostToDevice, g_st) != cudaSuccess)
                    return -1;
            } else {
                int nc = h_idx_n_comp[i];
                int tl = h_idx_tail_len[i];
                idx_st_host[i * 2 + 0] = nc;
                idx_st_host[i * 2 + 1] = tl;
                gs->idx_n_comp[i] = nc;
                gs->idx_tail_len[i] = tl;
                if (len > 0) {
                    size_t kvn = (size_t)len * c->n_kv * c->head_dim * sizeof(uint16_t);
                    if (cudaMemcpyAsync(gs->d_K[i], h_K[i], kvn, cudaMemcpyHostToDevice, g_st) != cudaSuccess ||
                        cudaMemcpyAsync(gs->d_V[i], h_V[i], kvn, cudaMemcpyHostToDevice, g_st) != cudaSuccess)
                        return -1;
                }
                if (nc > 0) {
                    size_t gcn = (size_t)nc * c->idx_hd * sizeof(uint16_t);
                    if (cudaMemcpyAsync(gs->d_idx_k_comp[i], h_idx_comp[i], gcn, cudaMemcpyHostToDevice, g_st) != cudaSuccess)
                        return -1;
                }
                size_t gtn = (size_t)c->idx_ratio * c->idx_hd * sizeof(float);
                if (cudaMemcpyAsync(gs->d_idx_k_tail[i], h_idx_tail[i], gtn, cudaMemcpyHostToDevice, g_st) != cudaSuccess)
                    return -1;
            }
            if (c->has_ple[i]) {
                size_t pn = (size_t)ple_slen * c->hc_D * sizeof(float);
                if (cudaMemcpyAsync(gs->d_ple_conv[i], h_ple_conv[i], pn, cudaMemcpyHostToDevice, g_st) != cudaSuccess)
                    return -1;
            }
        }
        if (cudaMemcpyAsync(gs->d_idx_st[s], idx_st_host,
                            (size_t)c->n_layers * 2 * sizeof(int),
                            cudaMemcpyHostToDevice, g_st) != cudaSuccess)
            return -1;
        if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    }
    gs->len = len;
    select_stage(0);
    return 0;
}

/* ---------------- full GPU forward pass ---------------- */
static void launch_hc(const Q4CudaCfg *c, const Q4CudaHC *h, const float *hyper, int S,
                      float *mixed, float *inj) {
    int D = c->D, hc = c->hc_count, hcD = c->hc_D, lr = c->hc_lowrank;
    float inv_hc = 1.f / (float)hc;
    int nt = D >= 256 ? 256 : 64;
    int prefill_tc = (S >= 2 && h->w_down.is_q8 && h->w_up.is_q8 && g_sm_major >= 8
                      && (hcD % 128) == 0 && (lr % 64) == 0 && (D % 32) == 0);
    if (prefill_tc) grow((void **)&g_ws.xh, &g_ws.cap_xh, (size_t)S * hcD * sizeof(__nv_bfloat16));
    int fused_up_mix = (prefill_tc && (!h->w_inj.d || !inj || (h->w_inj.is_bf16 && (hcD & 7) == 0 && hc <= 8)));
    q4_group_rmsnorm_kernel<<<dim3(S, hc), nt, 0, g_st>>>(
        fused_up_mix ? nullptr : g_ws.hn, prefill_tc ? g_ws.xh : nullptr, hyper, h->norm, S, hc, D, c->eps);
    int fused_down_inj = (S == 1 && h->w_down.is_q8 && (hcD % 32) == 0 && (!h->w_inj.d || h->w_inj.is_bf16));
    if (fused_down_inj) {
        int nblks = lr + ((h->w_inj.d && inj) ? hc : 0);
        q4_hc_down_inj_s1_q8_kernel<<<nblks, 256, 0, g_st>>>(
            (const int8_t *)h->w_down.d, h->w_down.s,
            (h->w_inj.d && inj) ? (const __nv_bfloat16 *)h->w_inj.d : nullptr,
            g_ws.hn, g_ws.dn, inj, hcD, lr, hc, inv_hc);
    } else if (S == 1 && lr <= 512 && hcD >= 1024) {
        launch_mm_act(g_ws.dn, g_ws.hn, h->w_down, 1, hcD, lr, 1, inv_hc);
    } else if (fused_up_mix) {
        __nv_bfloat16 *dnh = reinterpret_cast<__nv_bfloat16 *>(g_ws.dn);
        if (S >= 2 && S <= 8 && lr <= 1024 && (hcD % 32) == 0) {
            int nt_d = hcD >= 2048 ? 128 : (hcD >= 1024 ? 64 : 32);
            q4_gemm_q8_smalls_1row_blk_kernel<8><<<lr, nt_d, 0, g_st>>>(
                (const int8_t *)h->w_down.d, h->w_down.s, g_ws.xh, nullptr, dnh, inv_hc, S, hcD, lr);
        } else if (S >= 9 && S <= 24 && lr <= 1024 && (hcD % 32) == 0) {
            int nt_d = hcD >= 2048 ? 128 : (hcD >= 1024 ? 64 : 32);
            q4_gemm_q8_smalls_1row_blk_kernel<24><<<lr, nt_d, 0, g_st>>>(
                (const int8_t *)h->w_down.d, h->w_down.s, g_ws.xh, nullptr, dnh, inv_hc, S, hcD, lr);
        } else if (S >= 64 && (hcD % 64) == 0 && (lr % 32) == 0) {
            q4_gemm_q8_tc_bm64n32_kernel<<<dim3((lr + 31) / 32, (S + 63) / 64), 128, 0, g_st>>>(
                (const int8_t *)h->w_down.d, h->w_down.s, g_ws.xh, nullptr, dnh, inv_hc, S, hcD, lr);
        } else {
            q4_gemm_q8_tc_bm32_kernel<<<dim3((lr + 63) / 64, (S + 15) / 16), 128, 0, g_st>>>(
                (const int8_t *)h->w_down.d, h->w_down.s, g_ws.xh, nullptr, dnh, inv_hc, S, hcD, lr);
        }
    } else if (prefill_tc) {
        if (S >= 64 && (hcD % 64) == 0 && (lr % 32) == 0) {
            q4_gemm_q8_tc_bm64n32_kernel<<<dim3((lr + 31) / 32, (S + 63) / 64), 128, 0, g_st>>>(
                (const int8_t *)h->w_down.d, h->w_down.s, g_ws.xh, g_ws.dn, nullptr, 0.f, S, hcD, lr);
        } else {
            q4_gemm_q8_tc_bm32_kernel<<<dim3((lr + 63) / 64, (S + 15) / 16), 128, 0, g_st>>>(
                (const int8_t *)h->w_down.d, h->w_down.s, g_ws.xh, g_ws.dn, nullptr, 0.f, S, hcD, lr);
        }
        q4_scale_silu_kernel<<<((size_t)S * lr + 255) / 256, 256, 0, g_st>>>(g_ws.dn, inv_hc, (size_t)S * lr);
    } else {
        launch_mm(g_ws.dn, g_ws.hn, h->w_down, S, hcD, lr);
        q4_scale_silu_kernel<<<((size_t)S * lr + 255) / 256, 256, 0, g_st>>>(g_ws.dn, inv_hc, (size_t)S * lr);
    }
    if (!fused_down_inj && h->w_inj.d && inj) {
        if (S == 1 && hc <= 512 && hcD >= 1024) {
            launch_mm_act(inj, g_ws.hn, h->w_inj, 1, hcD, hc, 2, inv_hc);
        } else if (prefill_tc && h->w_inj.is_bf16 && (hcD & 7) == 0 && hc <= 8) {
            q4_hc_inj_prefill_bf16_kernel<<<S, 256, 0, g_st>>>(
                (const __nv_bfloat16 *)h->w_inj.d, g_ws.xh, inj, S, hcD, hc, inv_hc);
        } else {
            launch_mm(inj, g_ws.hn, h->w_inj, S, hcD, hc);
            q4_hc_inj_act_kernel<<<((size_t)S * hc + 255) / 256, 256, 0, g_st>>>(inj, inv_hc, (size_t)S * hc);
        }
    }
    if (S == 1 && h->w_up.is_q8 && (lr % 32) == 0) {
        int blks = (D + 7) / 8;
        q4_hc_up_mix_s1_q8_kernel<<<blks, 128, 0, g_st>>>(
            (const int8_t *)h->w_up.d, h->w_up.s, g_ws.dn, g_ws.hn, mixed, hc, D, lr);
    } else if (fused_up_mix) {
        const __nv_bfloat16 *dnh = reinterpret_cast<const __nv_bfloat16 *>(g_ws.dn);
        if (S >= 2 && S <= 8 && (lr % 32) == 0) {
            q4_hc_up_mix_smalls_q8_kernel<8><<<(D + 7) / 8, 128, 0, g_st>>>(
                (const int8_t *)h->w_up.d, h->w_up.s, dnh, g_ws.xh, mixed, S, hc, D, lr);
        } else if (S >= 9 && S <= 24 && (lr % 32) == 0) {
            q4_hc_up_mix_smalls_q8_kernel<24><<<(D + 7) / 8, 128, 0, g_st>>>(
                (const int8_t *)h->w_up.d, h->w_up.s, dnh, g_ws.xh, mixed, S, hc, D, lr);
        } else {
            q4_hc_up_mix_prefill_q8_tc_kernel<<<dim3((D + 63) / 64, (S + 63) / 64), 256, 0, g_st>>>(
                (const int8_t *)h->w_up.d, h->w_up.s, dnh, g_ws.xh, mixed, S, hc, D, lr);
        }
    } else {
        launch_mm(g_ws.up, g_ws.dn, h->w_up, S, lr, hcD);
        size_t mix_n = (D & 3) == 0 ? (size_t)S * (D >> 2) : (size_t)S * D;
        q4_hc_mix_kernel<<<(mix_n + 255) / 256, 256, 0, g_st>>>(mixed, g_ws.up, g_ws.hn, S, hc, D);
    }
}

static inline int q4_sparse_prefill_split(int S) {
    if (S <= 8) return 16;
    if (S <= 24) return 8;
    if (S <= 48) return 4;
    return 1;
}

static void enqueue_forward_stage(const Q4CudaModel *gm, Q4CudaState *gs, int stage,
                                  int has_ple, int S, int pos0, const int *d_pos,
                                  int want_logits, int logits_all, int prof_on,
                                  int is_sparse, int max_g) {
    const Q4CudaCfg *c = &gm->c;
    int D = c->D, V = c->V, hc = c->hc_count, hcD = c->hc_D;
    int T = S * c->K;
    int qw = c->n_heads * c->head_dim * 2, kvw = c->n_kv * c->head_dim;
    int idx_w = (c->idx_nh + 1) * c->idx_hd;
    int nt_l = logits_all ? S : 1;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;

    double p_ple = 0, p_hc = 0, p_linp = 0, p_lins = 0, p_attn = 0, p_moer = 0, p_moex = 0, p_sh = 0, p_head = 0;
    auto pt0 = [&]() -> double { if (!prof_on) return 0.0; cudaStreamSynchronize(g_st); return cuda_common_now_s(); };
    auto padd = [&](double &acc, double t0) { if (!prof_on) return; cudaStreamSynchronize(g_st); acc += (cuda_common_now_s() - t0) * 1e3; };

    if (stage == 0)
        q4_replicate_hc_kernel<<<((size_t)S * hcD + 255) / 256, 256, 0, g_st>>>(g_ws.hyper, g_ws.emb, S, hc, D);

    int ntD = D >= 256 ? 256 : 64;
    for (int li = gm->stage_beg[stage]; li < gm->stage_end[stage]; li++) {
        const Q4CudaLayer *L = &gm->L[li];

        /* PLE */
        if (L->has_ple && has_ple) {
            double t0 = pt0();
            const Q4CudaPLE *p = &L->ple;
            float *kp = g_ws.hn, *kn = g_ws.up, *qn = g_ws.mo, *vp = g_ws.xn;
            float *gv = g_ws.a6, *gvn = g_ws.a7;
            launch_mm(kp, g_ws.ple_emb, p->wk, S, c->ple_embed_dim, hcD);
            launch_mm(vp, g_ws.ple_emb, p->wv, S, c->ple_embed_dim, D);
            q4_group_rmsnorm_kernel<<<dim3(S, hc), ntD, 0, g_st>>>(kn, nullptr, kp, p->nk, S, hc, D, c->eps);
            q4_group_rmsnorm_kernel<<<dim3(S, hc), ntD, 0, g_st>>>(qn, nullptr, g_ws.hyper, p->nq, S, hc, D, c->eps);
            q4_ple_gate_kernel<<<dim3(S, hc), ntD, 0, g_st>>>(gv, kn, qn, vp, S, hc, D);
            q4_group_rmsnorm_kernel<<<dim3(S, hc), ntD, 0, g_st>>>(gvn, nullptr, gv, p->nc, S, hc, D, c->eps);
            int ple_slen = (c->ple_conv_k - 1) * c->ngram_size;
            if (S >= 16 && S >= ple_slen && ple_slen > 0 && c->ple_conv_k <= 8) {
                q4_ple_dilated_conv_add_prefill_kernel<<<dim3((hcD + 255) / 256, (S + 15) / 16), 256, 0, g_st>>>(
                    g_ws.hyper, gv, gvn, p->conv_w, gs->d_ple_conv[li], S, hcD, c->ple_conv_k, c->ngram_size);
                q4_ple_conv_buf_update_kernel<<<(hcD + 255) / 256, 256, 0, g_st>>>(
                    gs->d_ple_conv[li], gvn, S, hcD, ple_slen);
            } else {
                q4_ple_dilated_conv_add_kernel<<<(hcD + 255) / 256, 256, 0, g_st>>>(
                    g_ws.hyper, gv, gvn, p->conv_w, gs->d_ple_conv[li], S, hcD, c->ple_conv_k, c->ngram_size);
            }
            padd(p_ple, t0);
        }

        /* Attention / Linear-Attention HC pre-mix */
        { double t0 = pt0(); launch_hc(c, &L->attn_hc, g_ws.hyper, S, g_ws.xn, g_ws.inj); padd(p_hc, t0); }

        if (c->is_linear[li]) {
            int cd = c->conv_dim, vdim = c->value_dim, nv = c->lin_vh;
            float *mix = g_ws.hn, *z = g_ws.up, *core = g_ws.a6;
            float *bb = g_ws.a7, *aa = bb + (size_t)S * nv, *gg = aa + (size_t)S * nv, *bt = gg + (size_t)S * nv;
            double t0 = pt0();
            int fused_lin_ab = 0;
            if (S == 1 && L->w_qkv.is_q8 && L->w_z.is_q8 && L->w_b.is_bf16 && L->w_a.is_bf16
                && (cd % 16) == 0 && (vdim % 16) == 0 && (D % 32) == 0) {
                int b_qkv = cd / 16, b_z = b_qkv + vdim / 16;
                int b_b = b_z + (nv + 3) / 4, b_tot = b_b + (nv + 3) / 4;
                q4_linattn_proj4_s1_kernel<<<b_tot, 128, 0, g_st>>>(
                    (const int8_t *)L->w_qkv.d, L->w_qkv.s,
                    (const int8_t *)L->w_z.d,   L->w_z.s,
                    (const __nv_bfloat16 *)L->w_b.d, (const __nv_bfloat16 *)L->w_a.d,
                    g_ws.xn, mix, z, bb, aa, D, cd, vdim, nv, b_qkv, b_z, b_b);
            } else if (S >= 2 && g_sm_major >= 8 && L->w_qkv.is_q8 && L->w_z.is_q8
                       && L->w_b.is_bf16 && L->w_a.is_bf16 && (D % 32) == 0 && D <= 4096) {
                grow((void **)&g_ws.xh, &g_ws.cap_xh, (size_t)S * D * sizeof(__nv_bfloat16));
                size_t n = (size_t)S * D;
                q4_f32_to_bf16_kernel<<<(n + 1023) / 1024, 256, 0, g_st>>>(g_ws.xn, g_ws.xh, n);
                launch_q8_tc(L->w_qkv, g_ws.xh, mix, S, D, cd);
                launch_q8_tc(L->w_z,   g_ws.xh, z,   S, D, vdim);
                q4_lin_ab_prefill_bf16_kernel<<<dim3((nv + 7) / 8, S), 256, (size_t)D * sizeof(__nv_bfloat16), g_st>>>(
                    (const __nv_bfloat16 *)L->w_b.d, (const __nv_bfloat16 *)L->w_a.d,
                    g_ws.xh, L->A_log, L->dt_bias, gg, bt, S, D, nv);
                fused_lin_ab = 1;
            } else {
                launch_mm(mix, g_ws.xn, L->w_qkv, S, D, cd);
                launch_mm(z,   g_ws.xn, L->w_z,   S, D, vdim);
                launch_mm(bb,  g_ws.xn, L->w_b,   S, D, nv);
                launch_mm(aa,  g_ws.xn, L->w_a,   S, D, nv);
            }
            padd(p_linp, t0);
            t0 = pt0();
            float *conv_out = mix;
            if (S >= 16 && c->conv_k == 4) {
                grow((void **)&g_ws.a4, &g_ws.cap_a4, (size_t)S * cd * sizeof(float));
                conv_out = g_ws.a4;
                q4_gdn_conv_silu_prefill_k4_kernel<<<dim3((cd + 255) / 256, (S + 15) / 16), 256, 0, g_st>>>(
                    conv_out, mix, gs->d_lin_conv[li], L->conv_w, S, cd);
                q4_gdn_conv_st_update_k4_kernel<<<(cd + 255) / 256, 256, 0, g_st>>>(
                    gs->d_lin_conv[li], mix, S, cd);
            } else {
                q4_gdn_conv_silu_kernel<<<(cd + 255) / 256, 256, 0, g_st>>>(mix, gs->d_lin_conv[li], L->conv_w, S, cd, c->conv_k);
            }
            if (!fused_lin_ab)
                q4_gdn_ab_kernel<<<((size_t)S * nv + 255) / 256, 256, 0, g_st>>>(gg, bt, aa, bb, L->A_log, L->dt_bias, S, nv);
            if (c->lin_kd == 128 && c->lin_vd == 128 && S >= 32 && g_sm_major >= 8 && !getenv("Q4_NO_CHUNK_GDN")) {
                int n_chunks = (S + 31) / 32;
                int S_pad = n_chunks * 32;
                size_t bf_n = (size_t)nv * S_pad * 128 * sizeof(__nv_bfloat16);
                grow((void **)&g_ws.gdn_qdec, &g_ws.cap_gdn_bf, bf_n * 3);
                g_ws.gdn_kdec = g_ws.gdn_qdec + (size_t)nv * S_pad * 128;
                g_ws.gdn_kcum = g_ws.gdn_kdec + (size_t)nv * S_pad * 128;
                grow((void **)&g_ws.gdn_newv,  &g_ws.cap_gdn_nv, (size_t)nv * S_pad * 128 * sizeof(float));
                grow((void **)&g_ws.gdn_intra, &g_ws.cap_gdn_in, (size_t)nv * n_chunks * 1024 * sizeof(__nv_bfloat16));
                grow((void **)&g_ws.gdn_cdec,  &g_ws.cap_gdn_cd, (size_t)nv * n_chunks * sizeof(float));
                q4_gdn_chunk_prep_kernel<<<dim3(nv, n_chunks), 128, 0, g_st>>>(
                    conv_out, gg, bt, g_ws.gdn_qdec, g_ws.gdn_kdec, g_ws.gdn_kcum,
                    g_ws.gdn_newv, g_ws.gdn_intra, g_ws.gdn_cdec, S, n_chunks, c->lin_kh, nv, cd);
                q4_gdn_chunk_scan_tc_kernel<<<dim3(nv, 4), 128, 0, g_st>>>(
                    gs->d_lin_state[li], g_ws.gdn_qdec, g_ws.gdn_kdec, g_ws.gdn_kcum,
                    g_ws.gdn_newv, g_ws.gdn_intra, g_ws.gdn_cdec, core, S, n_chunks, nv);
            } else if (c->lin_kd == 128 && c->lin_vd == 128) {
                q4_gdn_scan_reg128_kernel<<<dim3(nv, 4), 128, 0, g_st>>>(
                    gs->d_lin_state[li], conv_out, gg, bt, core, S, c->lin_kh, nv, cd);
            } else {
                int scan_nt = c->lin_vd >= 32 ? c->lin_vd : 32;
                q4_gdn_scan_kernel<<<nv, scan_nt, 0, g_st>>>(
                    gs->d_lin_state[li], conv_out, gg, bt, core, S, c->lin_kh, nv, c->lin_kd, c->lin_vd, cd);
            }
            int gn_nt = c->lin_vd >= 128 ? 128 : 32;
            q4_gdn_gated_norm_kernel<<<dim3(S, nv), gn_nt, 0, g_st>>>(
                core, z, L->gnorm, S, nv, c->lin_vd, c->eps, c->lin_gate_sigmoid);
            padd(p_lins, t0);
            t0 = pt0();
            launch_mm(g_ws.mo, core, L->w_out, S, vdim, D);
            padd(p_linp, t0);
        } else {
            double t0 = pt0();
            int H = c->n_heads, nkv = c->n_kv, hd = c->head_dim;
            float scale = 1.f / sqrtf((float)hd);
            float *qp = g_ws.hn, *kp = g_ws.a7, *vp = kp + (size_t)S * kvw;
            float *iqk = g_ws.a6, *q_prep = g_ws.up, *ao = g_ws.dn;
            if (S == 1 && L->wq.is_q8 && L->wk.is_q8 && L->wv.is_q8 && L->w_idx_qk.is_q8
                && (qw % 16) == 0 && (kvw % 16) == 0 && (idx_w % 16) == 0 && (D % 32) == 0) {
                int b_k = qw / 16, b_v = b_k + kvw / 16, b_i = b_v + kvw / 16, b_tot = b_i + idx_w / 16;
                q4_attn_proj4_s1_kernel<<<b_tot, 128, 0, g_st>>>(
                    (const int8_t *)L->wq.d, L->wq.s,
                    (const int8_t *)L->wk.d, L->wk.s,
                    (const int8_t *)L->wv.d, L->wv.s,
                    (const int8_t *)L->w_idx_qk.d, L->w_idx_qk.s,
                    g_ws.xn, qp, kp, vp, iqk, D, qw, kvw, idx_w, b_k, b_v, b_i);
            } else if (S >= 2 && g_sm_major >= 8 && L->wq.is_q8 && L->wk.is_q8 && L->wv.is_q8 && L->w_idx_qk.is_q8 && (D % 32) == 0) {
                grow((void **)&g_ws.xh, &g_ws.cap_xh, (size_t)S * D * sizeof(__nv_bfloat16));
                size_t n = (size_t)S * D;
                q4_f32_to_bf16_kernel<<<(n + 1023) / 1024, 256, 0, g_st>>>(g_ws.xn, g_ws.xh, n);
                launch_q8_tc(L->wq,       g_ws.xh, qp,  S, D, qw);
                launch_q8_tc(L->wk,       g_ws.xh, kp,  S, D, kvw);
                launch_q8_tc(L->wv,       g_ws.xh, vp,  S, D, kvw);
                launch_q8_tc(L->w_idx_qk, g_ws.xh, iqk, S, D, idx_w);
            } else {
                launch_mm(qp,  g_ws.xn, L->wq, S, D, qw);
                launch_mm(kp,  g_ws.xn, L->wk, S, D, kvw);
                launch_mm(vp,  g_ws.xn, L->wv, S, D, kvw);
                launch_mm(iqk, g_ws.xn, L->w_idx_qk, S, D, idx_w);
            }

            __nv_bfloat16 *dK = reinterpret_cast<__nv_bfloat16 *>(gs->d_K[li]);
            __nv_bfloat16 *dV = reinterpret_cast<__nv_bfloat16 *>(gs->d_V[li]);
            __nv_bfloat16 *dKc = reinterpret_cast<__nv_bfloat16 *>(gs->d_idx_k_comp[li]);

            int nt_hd = hd >= 128 ? 128 : 32;
            q4_attn_kv_prep_kernel<<<dim3(S, nkv), nt_hd, (size_t)hd * sizeof(float), g_st>>>(
                dK, dV, kp, vp, L->kn, gm->d_inv[stage], S, pos0, d_pos, nkv, hd, c->rdim, c->eps);
            int nt_ihd = c->idx_hd >= 128 ? 128 : 32;
            if (S > 1 && !d_pos && c->idx_ratio > 0) {
                int init_n_comp = pos0 / c->idx_ratio;
                int init_tail = pos0 % c->idx_ratio;
                int new_groups = (init_tail + S) / c->idx_ratio;
                int new_tail = (init_tail + S) % c->idx_ratio;
                if (new_groups > 0) {
                    q4_qsa_compress_k_prefill_kernel<<<new_groups, nt_ihd, (size_t)c->idx_hd * sizeof(float), g_st>>>(
                        dKc, gs->d_idx_k_tail[li], iqk, L->idx_kn, gm->d_inv[stage],
                        c->idx_nh, c->idx_hd, c->idx_ratio, c->rdim, c->eps, init_n_comp, init_tail);
                }
                q4_qsa_tail_update_kernel<<<1, nt_ihd, 0, g_st>>>(
                    gs->d_idx_k_tail[li], iqk, S, c->idx_nh, c->idx_hd,
                    init_n_comp, init_tail, new_groups, new_tail, gs->d_idx_st[stage] + li * 2);
            } else {
                q4_qsa_compress_k_kernel<<<1, nt_ihd, (size_t)c->idx_hd * sizeof(float), g_st>>>(
                    dKc, gs->d_idx_k_tail[li], iqk, L->idx_kn, gm->d_inv[stage],
                    S, c->idx_nh, c->idx_hd, c->idx_ratio, c->rdim, c->eps,
                    0, 0, gs->d_idx_st[stage] + li * 2);
            }

            q4_attn_q_prep_kernel<<<dim3(S, H), nt_hd, 0, g_st>>>(
                q_prep, qp, L->qn, gm->d_inv[stage], S, pos0, d_pos, H, hd, c->rdim, c->eps);

            size_t sm_bytes = (size_t)(4 * hd + 8) * sizeof(float);
            size_t gqa_sm8 = (size_t)(16 * hd) * sizeof(__nv_bfloat16);

            if (!is_sparse) {
                if (S == 1 && (hd & 7) == 0 && hd <= 256 && (H / nkv) <= 8) {
                    const int SPLIT = 32;
                    q4_attn_sdpa_s1_gqa_splitk_kernel<<<dim3(nkv, SPLIT), 256, gqa_sm8, g_st>>>(
                        g_ws.a4, q_prep, dK, dV, pos0, d_pos, nullptr, nullptr, H, nkv, hd, SPLIT, scale);
                    q4_attn_sdpa_s1_reduce_kernel<<<H, hd, 0, g_st>>>(ao, g_ws.a4, qp, H, hd, SPLIT);
                } else if (S >= 16 && hd == 256 && g_sm_major >= 8 && !getenv("Q4_NO_TC_SDPA")) {
                    q4_attn_sdpa_prefill_tc256_kernel<<<dim3(H, (S + 15) / 16), 128, 0, g_st>>>(
                        ao, q_prep, qp, dK, dV, S, pos0, H, nkv, scale);
                } else if (S > 1 && (hd & 7) == 0 && hd <= 256 && (H / nkv) <= 8) {
                    q4_attn_sdpa_prefill_gqa_kernel<<<dim3(nkv, (S + 1) / 2), 256, (size_t)(2 * hd) * sizeof(__nv_bfloat16), g_st>>>(
                        ao, q_prep, qp, dK, dV, S, pos0, H, nkv, hd, scale);
                } else {
                    q4_attn_sdpa_dense_kernel<<<dim3(H, S), 128, sm_bytes, g_st>>>(
                        ao, q_prep, qp, dK, dV, S, pos0, d_pos, H, nkv, hd, scale);
                }
            } else {
                int max_sel = c->idx_budget + c->idx_ratio;
                if (S == 1) {
                    q4_qsa_score_s1_kernel<<<64, 256, 0, g_st>>>(
                        iqk, dKc, L->idx_qn, gm->d_inv[stage],
                        g_ws.gsc, pos0, d_pos, c->idx_nh, c->idx_hd, c->idx_ratio, c->idx_budget,
                        c->rdim, c->eps);
                    q4_qsa_topk_s1_kernel<<<1, 1024, 0, g_st>>>(
                        g_ws.sel_toks, g_ws.sel_cnt, g_ws.gsc, pos0, d_pos, c->idx_ratio, c->idx_budget);
                } else {
                    q4_qsa_select_kernel<<<S, 256, 0, g_st>>>(
                        g_ws.sel_toks, g_ws.sel_cnt, iqk, dKc, L->idx_qn, gm->d_inv[stage],
                        g_ws.gsc, S, pos0, d_pos, c->idx_nh, c->idx_hd, c->idx_ratio, c->idx_budget,
                        c->rdim, c->eps, max_g, max_sel);
                }
                if (S == 1 && (hd & 7) == 0 && hd <= 256 && (H / nkv) <= 8) {
                    const int SPLIT = 32;
                    q4_attn_sdpa_s1_gqa_splitk_kernel<<<dim3(nkv, SPLIT), 256, gqa_sm8, g_st>>>(
                        g_ws.a4, q_prep, dK, dV, pos0, d_pos, g_ws.sel_toks, g_ws.sel_cnt,
                        H, nkv, hd, SPLIT, scale);
                    q4_attn_sdpa_s1_reduce_kernel<<<H, hd, 0, g_st>>>(ao, g_ws.a4, qp, H, hd, SPLIT);
                } else if (S > 1 && hd == 256 && (H / nkv) <= 8 && g_sm_major >= 8 && !getenv("Q4_NO_TC_SDPA")) {
                    int sp_split = q4_sparse_prefill_split(S);
                    if (sp_split > 1) {
                        q4_attn_sdpa_sparse_mma256_splitk_kernel<<<dim3(nkv, S, sp_split), 128, 0, g_st>>>(
                            g_ws.a4, q_prep, dK, dV, g_ws.sel_toks, g_ws.sel_cnt,
                            S, H, nkv, sp_split, scale, max_sel);
                        q4_attn_sdpa_sparse_reduce_kernel<<<dim3(H, S), hd, 0, g_st>>>(
                            ao, g_ws.a4, qp, H, hd, sp_split);
                    } else {
                        q4_attn_sdpa_sparse_mma256_kernel<<<dim3(nkv, S), 128, 0, g_st>>>(
                            ao, q_prep, qp, dK, dV, g_ws.sel_toks, g_ws.sel_cnt,
                            S, H, nkv, scale, max_sel);
                    }
                } else if (S > 1 && hd == 256 && (H / nkv) <= 16 && g_sm_major >= 8 && !getenv("Q4_NO_TC_SDPA")) {
                    int sp_split = q4_sparse_prefill_split(S);
                    if (sp_split > 1) {
                        q4_attn_sdpa_sparse_tc256_splitk_kernel<<<dim3(nkv, S, sp_split), 128, 0, g_st>>>(
                            g_ws.a4, q_prep, dK, dV, g_ws.sel_toks, g_ws.sel_cnt,
                            S, H, nkv, sp_split, scale, max_sel);
                        q4_attn_sdpa_sparse_reduce_kernel<<<dim3(H, S), hd, 0, g_st>>>(
                            ao, g_ws.a4, qp, H, hd, sp_split);
                    } else {
                        q4_attn_sdpa_sparse_tc256_kernel<<<dim3(nkv, S), 128, 0, g_st>>>(
                            ao, q_prep, qp, dK, dV, g_ws.sel_toks, g_ws.sel_cnt,
                            S, H, nkv, scale, max_sel);
                    }
                } else if (S > 1 && (hd & 7) == 0 && hd <= 256 && (H / nkv) <= 8) {
                    int sp_split = q4_sparse_prefill_split(S);
                    if (sp_split > 1) {
                        q4_attn_sdpa_sparse_gqa_splitk_kernel<<<dim3(nkv, S, sp_split), 256, gqa_sm8, g_st>>>(
                            g_ws.a4, q_prep, dK, dV, g_ws.sel_toks, g_ws.sel_cnt,
                            S, H, nkv, hd, sp_split, scale, max_sel);
                        q4_attn_sdpa_sparse_reduce_kernel<<<dim3(H, S), hd, 0, g_st>>>(
                            ao, g_ws.a4, qp, H, hd, sp_split);
                    } else {
                        q4_attn_sdpa_sparse_gqa_kernel<<<dim3(nkv, S), 256, gqa_sm8, g_st>>>(
                            ao, q_prep, qp, dK, dV, g_ws.sel_toks, g_ws.sel_cnt,
                            S, H, nkv, hd, scale, max_sel);
                    }
                } else {
                    q4_attn_sdpa_sparse_kernel<<<dim3(H, S), 128, sm_bytes, g_st>>>(
                        ao, q_prep, qp, dK, dV, g_ws.sel_toks, g_ws.sel_cnt,
                        S, H, nkv, hd, scale, max_sel);
                }
            }
            launch_mm(g_ws.mo, ao, L->wo, S, H * hd, D);
            padd(p_attn, t0);
        }
        { double t0 = pt0(); size_t inj_n = (D & 3) == 0 ? (size_t)S * hc * (D >> 2) : (size_t)S * hcD; q4_hc_inject_kernel<<<(inj_n + 255) / 256, 256, 0, g_st>>>(g_ws.hyper, g_ws.mo, g_ws.inj, S, hc, D); padd(p_hc, t0); }

        /* MLP HC pre-mix */
        { double t0 = pt0(); launch_hc(c, &L->mlp_hc, g_ws.hyper, S, g_ws.xn, g_ws.inj); padd(p_hc, t0); }

        /* MoE routed experts */
        {
            double t0 = pt0();
            launch_mm(g_ws.a6, g_ws.xn, L->router, S, D, c->E);
            q4_route_topk_kernel<<<S, 256, 0, g_st>>>(g_ws.a6, g_ws.sel, g_ws.rw, S, c->E, c->K, c->norm_topk_prob);
            if (g_cal.active) {
                int sl = li - gm->stage_beg[stage];
                q4_cal_accum_x2_kernel<<<(D + 255) / 256, 256, 0, g_st>>>(
                    g_ws.xn, S, D, g_cal.d_x2[stage] + (size_t)sl * D);
                q4_cal_accum_route_kernel<<<(T + 255) / 256, 256, 0, g_st>>>(
                    g_ws.sel, g_ws.rw, T,
                    g_cal.d_ecnt[stage] + (size_t)sl * c->E,
                    g_cal.d_ewt[stage] + (size_t)sl * c->E);
            }
            padd(p_moer, t0);
        }
        {
            double t0 = pt0();
            if (S == 1) {
                if (L->xq == 1 && L->xgs == 0) {
                    q4_moe_gu_silu_s1_kernel<1><<<dim3((c->moe_I + 3) / 4, c->K), 128, 0, g_st>>>(
                        L->d_gu_q, (const float *)L->d_gu_s, g_ws.xn, g_ws.sel, g_ws.a5, D, c->moe_I);
                    if (g_cal.active) {
                        int sl = li - gm->stage_beg[stage];
                        q4_cal_accum_h2_s1_kernel<<<dim3((c->moe_I + 255) / 256, c->K), 256, 0, g_st>>>(
                            g_ws.a5, g_ws.sel, c->K, c->moe_I,
                            g_cal.d_h2[stage] + (size_t)sl * c->E * c->moe_I);
                    }
                    q4_moe_dn_reduce_s1_kernel<1><<<(D + 1) / 2, 128, 0, g_st>>>(
                        L->d_dn_q, (const float *)L->d_dn_s, g_ws.a5, g_ws.sel, g_ws.rw, g_ws.mo, c->K, c->moe_I, D);
                } else if (L->xq == 1 && L->xgs == 32) {
                    q4_moe_gu_silu_s1_g_kernel<4, 32><<<dim3((c->moe_I + 3) / 4, c->K), 128, 0, g_st>>>(
                        L->d_gu_q, L->d_gu_s, g_ws.xn, g_ws.sel, g_ws.a5, D, c->moe_I);
                    if (g_cal.active) {
                        int sl = li - gm->stage_beg[stage];
                        q4_cal_accum_h2_s1_kernel<<<dim3((c->moe_I + 255) / 256, c->K), 256, 0, g_st>>>(
                            g_ws.a5, g_ws.sel, c->K, c->moe_I,
                            g_cal.d_h2[stage] + (size_t)sl * c->E * c->moe_I);
                    }
                    q4_moe_dn_reduce_s1_g_kernel<4, 32><<<(D + 1) / 2, 128, 0, g_st>>>(
                        L->d_dn_q, L->d_dn_s, g_ws.a5, g_ws.sel, g_ws.rw, g_ws.mo, c->K, c->moe_I, D);
                } else if (L->xq == 1 && L->xgs == 64) {
                    q4_moe_gu_silu_s1_g_kernel<4, 64><<<dim3((c->moe_I + 3) / 4, c->K), 128, 0, g_st>>>(
                        L->d_gu_q, L->d_gu_s, g_ws.xn, g_ws.sel, g_ws.a5, D, c->moe_I);
                    if (g_cal.active) {
                        int sl = li - gm->stage_beg[stage];
                        q4_cal_accum_h2_s1_kernel<<<dim3((c->moe_I + 255) / 256, c->K), 256, 0, g_st>>>(
                            g_ws.a5, g_ws.sel, c->K, c->moe_I,
                            g_cal.d_h2[stage] + (size_t)sl * c->E * c->moe_I);
                    }
                    q4_moe_dn_reduce_s1_g_kernel<4, 64><<<(D + 1) / 2, 128, 0, g_st>>>(
                        L->d_dn_q, L->d_dn_s, g_ws.a5, g_ws.sel, g_ws.rw, g_ws.mo, c->K, c->moe_I, D);
                } else if (L->xq == 2 && L->xgs == 0) {
                    q4_moe_gu_silu_s1_g_kernel<8, 0><<<dim3((c->moe_I + 3) / 4, c->K), 128, 0, g_st>>>(
                        L->d_gu_q, L->d_gu_s, g_ws.xn, g_ws.sel, g_ws.a5, D, c->moe_I);
                    if (g_cal.active) {
                        int sl = li - gm->stage_beg[stage];
                        q4_cal_accum_h2_s1_kernel<<<dim3((c->moe_I + 255) / 256, c->K), 256, 0, g_st>>>(
                            g_ws.a5, g_ws.sel, c->K, c->moe_I,
                            g_cal.d_h2[stage] + (size_t)sl * c->E * c->moe_I);
                    }
                    q4_moe_dn_reduce_s1_g_kernel<8, 0><<<(D + 1) / 2, 128, 0, g_st>>>(
                        L->d_dn_q, L->d_dn_s, g_ws.a5, g_ws.sel, g_ws.rw, g_ws.mo, c->K, c->moe_I, D);
                } else if (L->xq == 2 && L->xgs == 32) {
                    q4_moe_gu_silu_s1_g_kernel<8, 32><<<dim3((c->moe_I + 3) / 4, c->K), 128, 0, g_st>>>(
                        L->d_gu_q, L->d_gu_s, g_ws.xn, g_ws.sel, g_ws.a5, D, c->moe_I);
                    if (g_cal.active) {
                        int sl = li - gm->stage_beg[stage];
                        q4_cal_accum_h2_s1_kernel<<<dim3((c->moe_I + 255) / 256, c->K), 256, 0, g_st>>>(
                            g_ws.a5, g_ws.sel, c->K, c->moe_I,
                            g_cal.d_h2[stage] + (size_t)sl * c->E * c->moe_I);
                    }
                    q4_moe_dn_reduce_s1_g_kernel<8, 32><<<(D + 1) / 2, 128, 0, g_st>>>(
                        L->d_dn_q, L->d_dn_s, g_ws.a5, g_ws.sel, g_ws.rw, g_ws.mo, c->K, c->moe_I, D);
                } else if (L->xq == 2 && L->xgs == 64) {
                    q4_moe_gu_silu_s1_g_kernel<8, 64><<<dim3((c->moe_I + 3) / 4, c->K), 128, 0, g_st>>>(
                        L->d_gu_q, L->d_gu_s, g_ws.xn, g_ws.sel, g_ws.a5, D, c->moe_I);
                    if (g_cal.active) {
                        int sl = li - gm->stage_beg[stage];
                        q4_cal_accum_h2_s1_kernel<<<dim3((c->moe_I + 255) / 256, c->K), 256, 0, g_st>>>(
                            g_ws.a5, g_ws.sel, c->K, c->moe_I,
                            g_cal.d_h2[stage] + (size_t)sl * c->E * c->moe_I);
                    }
                    q4_moe_dn_reduce_s1_g_kernel<8, 64><<<(D + 1) / 2, 128, 0, g_st>>>(
                        L->d_dn_q, L->d_dn_s, g_ws.a5, g_ws.sel, g_ws.rw, g_ws.mo, c->K, c->moe_I, D);
                } else {
                    q4_moe_gu_silu_s1_kernel<0><<<dim3((c->moe_I + 3) / 4, c->K), 128, 0, g_st>>>(
                        L->d_gu_q, nullptr, g_ws.xn, g_ws.sel, g_ws.a5, D, c->moe_I);
                    if (g_cal.active) {
                        int sl = li - gm->stage_beg[stage];
                        q4_cal_accum_h2_s1_kernel<<<dim3((c->moe_I + 255) / 256, c->K), 256, 0, g_st>>>(
                            g_ws.a5, g_ws.sel, c->K, c->moe_I,
                            g_cal.d_h2[stage] + (size_t)sl * c->E * c->moe_I);
                    }
                    q4_moe_dn_reduce_s1_kernel<0><<<(D + 1) / 2, 128, 0, g_st>>>(
                        L->d_dn_q, nullptr, g_ws.a5, g_ws.sel, g_ws.rw, g_ws.mo, c->K, c->moe_I, D);
                }
            } else {
                cudaMemsetAsync(g_ws.cnt, 0, (size_t)c->E * sizeof(int), g_st);
                q4_moe_count_kernel<<<(T + 255) / 256, 256, 0, g_st>>>(g_ws.sel, g_ws.cnt, T);
                q4_moe_prefix_kernel<<<1, 1, 0, g_st>>>(g_ws.cnt, g_ws.beg, g_ws.cur, c->E);
                q4_moe_scatter_kernel<<<(T + 255) / 256, 256, 0, g_st>>>(g_ws.sel, g_ws.cur, g_ws.grow, g_ws.rowof, S, c->K);
                int use_tc = (L->xq && g_sm_major >= 8 && (D % 128) == 0 && (c->moe_I % 128) == 0);
                if (use_tc) grow((void **)&g_ws.xh, &g_ws.cap_xh, (size_t)T * (D > c->moe_I ? D : c->moe_I) * sizeof(__nv_bfloat16));
                size_t gn = (D & 3) == 0 ? (size_t)T * (D >> 2) : (size_t)T * D;
                q4_moe_gather_kernel<<<(gn + 255) / 256, 256, 0, g_st>>>(
                    use_tc ? nullptr : g_ws.a5, use_tc ? g_ws.xh : nullptr, g_ws.xn, g_ws.grow, T, D);
                size_t sn = (c->moe_I & 3) == 0 ? (size_t)T * (c->moe_I >> 2) : (size_t)T * c->moe_I;
                if (use_tc) {
                    dim3 g_gu((c->moe_I * 2 + 63) / 64, c->E);
                    dim3 g_dn((D + 63) / 64, c->E);
                    if (L->xq == 1 && L->xgs == 0) {
                        q4_moe_group_q4_tc_kernel<<<g_gu, 256, 0, g_st>>>(
                            (const unsigned char *)L->d_gu_q, (const float *)L->d_gu_s, g_ws.xh, g_ws.a4, g_ws.beg, D, c->moe_I * 2);
                    } else if (L->xq == 1 && L->xgs == 32) {
                        q4_moe_group_q4_g_tc_kernel<32><<<g_gu, 256, 0, g_st>>>(
                            (const unsigned char *)L->d_gu_q, (const __nv_bfloat16 *)L->d_gu_s, g_ws.xh, g_ws.a4, g_ws.beg, D, c->moe_I * 2);
                    } else if (L->xq == 1 && L->xgs == 64) {
                        q4_moe_group_q4_g_tc_kernel<64><<<g_gu, 256, 0, g_st>>>(
                            (const unsigned char *)L->d_gu_q, (const __nv_bfloat16 *)L->d_gu_s, g_ws.xh, g_ws.a4, g_ws.beg, D, c->moe_I * 2);
                    } else if (L->xq == 2 && L->xgs == 0) {
                        q4_moe_group_q8_tc_kernel<0><<<g_gu, 256, 0, g_st>>>(
                            (const int8_t *)L->d_gu_q, L->d_gu_s, g_ws.xh, g_ws.a4, g_ws.beg, D, c->moe_I * 2);
                    } else if (L->xq == 2 && L->xgs == 32) {
                        q4_moe_group_q8_tc_kernel<32><<<g_gu, 256, 0, g_st>>>(
                            (const int8_t *)L->d_gu_q, L->d_gu_s, g_ws.xh, g_ws.a4, g_ws.beg, D, c->moe_I * 2);
                    } else if (L->xq == 2 && L->xgs == 64) {
                        q4_moe_group_q8_tc_kernel<64><<<g_gu, 256, 0, g_st>>>(
                            (const int8_t *)L->d_gu_q, L->d_gu_s, g_ws.xh, g_ws.a4, g_ws.beg, D, c->moe_I * 2);
                    }
                    q4_silu_mul_gu_kernel<<<(sn + 255) / 256, 256, 0, g_st>>>(
                        nullptr, g_ws.xh, g_ws.a4, T, c->moe_I);
                    if (g_cal.active) {
                        int sl = li - gm->stage_beg[stage];
                        q4_cal_accum_h2_bf16_kernel<<<dim3((c->moe_I + 255) / 256, c->E), 256, 0, g_st>>>(
                            g_ws.xh, g_ws.beg, c->moe_I,
                            g_cal.d_h2[stage] + (size_t)sl * c->E * c->moe_I);
                    }
                    if (L->xq == 1 && L->xgs == 0) {
                        q4_moe_group_q4_tc_kernel<<<g_dn, 256, 0, g_st>>>(
                            (const unsigned char *)L->d_dn_q, (const float *)L->d_dn_s, g_ws.xh, g_ws.a4, g_ws.beg, c->moe_I, D);
                    } else if (L->xq == 1 && L->xgs == 32) {
                        q4_moe_group_q4_g_tc_kernel<32><<<g_dn, 256, 0, g_st>>>(
                            (const unsigned char *)L->d_dn_q, (const __nv_bfloat16 *)L->d_dn_s, g_ws.xh, g_ws.a4, g_ws.beg, c->moe_I, D);
                    } else if (L->xq == 1 && L->xgs == 64) {
                        q4_moe_group_q4_g_tc_kernel<64><<<g_dn, 256, 0, g_st>>>(
                            (const unsigned char *)L->d_dn_q, (const __nv_bfloat16 *)L->d_dn_s, g_ws.xh, g_ws.a4, g_ws.beg, c->moe_I, D);
                    } else if (L->xq == 2 && L->xgs == 0) {
                        q4_moe_group_q8_tc_kernel<0><<<g_dn, 256, 0, g_st>>>(
                            (const int8_t *)L->d_dn_q, L->d_dn_s, g_ws.xh, g_ws.a4, g_ws.beg, c->moe_I, D);
                    } else if (L->xq == 2 && L->xgs == 32) {
                        q4_moe_group_q8_tc_kernel<32><<<g_dn, 256, 0, g_st>>>(
                            (const int8_t *)L->d_dn_q, L->d_dn_s, g_ws.xh, g_ws.a4, g_ws.beg, c->moe_I, D);
                    } else if (L->xq == 2 && L->xgs == 64) {
                        q4_moe_group_q8_tc_kernel<64><<<g_dn, 256, 0, g_st>>>(
                            (const int8_t *)L->d_dn_q, L->d_dn_s, g_ws.xh, g_ws.a4, g_ws.beg, c->moe_I, D);
                    }
                } else if (L->xq == 1 && L->xgs == 0) {
                    q4_moe_group_warp_kernel<1><<<dim3((c->moe_I * 2 + 3) / 4, c->E), 128, 0, g_st>>>(
                        L->d_gu_q, (const float *)L->d_gu_s, g_ws.a5, g_ws.a4, g_ws.beg, D, c->moe_I * 2);
                    q4_silu_mul_gu_kernel<<<(sn + 255) / 256, 256, 0, g_st>>>(
                        g_ws.a5, nullptr, g_ws.a4, T, c->moe_I);
                    q4_moe_group_warp_kernel<1><<<dim3((D + 3) / 4, c->E), 128, 0, g_st>>>(
                        L->d_dn_q, (const float *)L->d_dn_s, g_ws.a5, g_ws.a4, g_ws.beg, c->moe_I, D);
                } else if (L->xq > 0) {
                    q4_moe_group_warp_g_kernel<<<dim3((c->moe_I * 2 + 3) / 4, c->E), 128, 0, g_st>>>(
                        L->d_gu_q, L->d_gu_s, g_ws.a5, g_ws.a4, g_ws.beg, D, c->moe_I * 2, L->xq, L->xgs);
                    q4_silu_mul_gu_kernel<<<(sn + 255) / 256, 256, 0, g_st>>>(
                        g_ws.a5, nullptr, g_ws.a4, T, c->moe_I);
                    q4_moe_group_warp_g_kernel<<<dim3((D + 3) / 4, c->E), 128, 0, g_st>>>(
                        L->d_dn_q, L->d_dn_s, g_ws.a5, g_ws.a4, g_ws.beg, c->moe_I, D, L->xq, L->xgs);
                } else {
                    q4_moe_group_warp_kernel<0><<<dim3((c->moe_I * 2 + 3) / 4, c->E), 128, 0, g_st>>>(
                        L->d_gu_q, nullptr, g_ws.a5, g_ws.a4, g_ws.beg, D, c->moe_I * 2);
                    q4_silu_mul_gu_kernel<<<(sn + 255) / 256, 256, 0, g_st>>>(
                        g_ws.a5, nullptr, g_ws.a4, T, c->moe_I);
                    q4_moe_group_warp_kernel<0><<<dim3((D + 3) / 4, c->E), 128, 0, g_st>>>(
                        L->d_dn_q, nullptr, g_ws.a5, g_ws.a4, g_ws.beg, c->moe_I, D);
                }
                size_t cn = (D & 3) == 0 ? (size_t)S * (D >> 2) : (size_t)S * D;
                q4_moe_combine_kernel<<<(cn + 255) / 256, 256, 0, g_st>>>(
                    g_ws.mo, g_ws.a4, g_ws.rowof, g_ws.rw, S, c->K, D);
            }
            padd(p_moex, t0);
        }

        /* Shared expert */
        {
            double t0 = pt0();
            if (S == 1 && L->sg.is_q8 && L->su.is_q8 && L->sd.is_q8 && (D % 32) == 0 && (c->shared_I % 32) == 0) {
                float *glu = g_ws.hn, *gv = g_ws.a7;
                q4_shared_gu_silu_s1_q8_kernel<<<c->shared_I + 1, 128, 0, g_st>>>(
                    (const int8_t *)L->sg.d, L->sg.s, (const int8_t *)L->su.d, L->su.s,
                    L->sgate, g_ws.xn, glu, gv, D, c->shared_I);
                int warps = (D + 3) / 4, blks = (warps + 3) / 4;
                q4_shared_dn_add_s1_q8_kernel<<<blks, 128, 0, g_st>>>(
                    (const int8_t *)L->sd.d, L->sd.s, glu, gv, g_ws.mo, c->shared_I, D);
            } else if (S >= 2 && g_sm_major >= 8 && L->sg.is_q8 && L->su.is_q8 && L->sd.is_q8
                       && (D % 32) == 0 && (c->shared_I % 32) == 0) {
                Q4CudaWt sgate_wt = { (void *)L->sgate, nullptr, 0, 0 };
                float *sg = g_ws.hn, *su = g_ws.up, *so = g_ws.a6, *gv = g_ws.a7;
                launch_mm(gv, g_ws.xn, sgate_wt, S, D, 1);
                grow((void **)&g_ws.xh, &g_ws.cap_xh, (size_t)S * (D > c->shared_I ? D : c->shared_I) * sizeof(__nv_bfloat16));
                size_t nD = (size_t)S * D;
                q4_f32_to_bf16_kernel<<<(nD + 1023) / 1024, 256, 0, g_st>>>(g_ws.xn, g_ws.xh, nD);
                launch_q8_tc(L->sg, g_ws.xh, sg, S, D, c->shared_I);
                launch_q8_tc(L->su, g_ws.xh, su, S, D, c->shared_I);
                q4_silu_mul_vec_kernel<<<((size_t)S * c->shared_I + 255) / 256, 256, 0, g_st>>>(sg, su, (size_t)S * c->shared_I);
                size_t nI = (size_t)S * c->shared_I;
                q4_f32_to_bf16_kernel<<<(nI + 1023) / 1024, 256, 0, g_st>>>(sg, g_ws.xh, nI);
                launch_q8_tc(L->sd, g_ws.xh, so, S, c->shared_I, D);
                q4_sgate_add_kernel<<<((size_t)S * D + 255) / 256, 256, 0, g_st>>>(g_ws.mo, so, gv, S, D);
            } else {
                Q4CudaWt sgate_wt = { (void *)L->sgate, nullptr, 0, 0 };
                float *sg = g_ws.hn, *su = g_ws.up, *so = g_ws.a6, *gv = g_ws.a7;
                launch_mm(gv, g_ws.xn, sgate_wt, S, D, 1);
                launch_mm(sg, g_ws.xn, L->sg, S, D, c->shared_I);
                launch_mm(su, g_ws.xn, L->su, S, D, c->shared_I);
                q4_silu_mul_vec_kernel<<<((size_t)S * c->shared_I + 255) / 256, 256, 0, g_st>>>(sg, su, (size_t)S * c->shared_I);
                launch_mm(so, sg, L->sd, S, c->shared_I, D);
                q4_sgate_add_kernel<<<((size_t)S * D + 255) / 256, 256, 0, g_st>>>(g_ws.mo, so, gv, S, D);
            }
            padd(p_sh, t0);
        }

        { double t0 = pt0(); size_t inj_n = (D & 3) == 0 ? (size_t)S * hc * (D >> 2) : (size_t)S * hcD; q4_hc_inject_kernel<<<(inj_n + 255) / 256, 256, 0, g_st>>>(g_ws.hyper, g_ws.mo, g_ws.inj, S, hc, D); padd(p_hc, t0); }
    }

    /* Final HC mixer -> lm_head (on last stage) */
    if (stage == n_stages - 1 && want_logits) {
        double t0 = pt0();
        int t0_idx = logits_all ? 0 : S - 1;
        launch_hc(c, &gm->final_hc, g_ws.hyper + (size_t)t0_idx * hcD, nt_l, g_ws.xn, nullptr);
        launch_mm(g_ws.logits, g_ws.xn, gm->lm_head, nt_l, D, V);
        padd(p_head, t0);
    }
    if (prof_on) {
        double tot = p_ple + p_hc + p_linp + p_lins + p_attn + p_moer + p_moex + p_sh + p_head;
        fprintf(stderr, "[q4-prof st=%d dev=%d S=%d pos=%d] tot=%.2fms | hc=%.2f linp=%.2f lins=%.2f attn=%.2f moer=%.2f moex=%.2f sh=%.2f ple=%.2f head=%.2f\n",
                stage, g_devs[stage].dev_id, S, pos0, tot, p_hc, p_linp, p_lins, p_attn, p_moer, p_moex, p_sh, p_ple, p_head);
    }
}

/* ---------- GPU S=1 sampling kernels (exact finite argmax + threshold-filtered exact top-p) ---------- */
__global__ static void q4_argmax_stage1_kernel(const float * __restrict__ logits, int V,
                                               float * __restrict__ part_val,
                                               int * __restrict__ part_idx) {
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    float bv = 0.0f;
    int bi = -1;
    for (int i = blockIdx.x * 256 + tid; i < V; i += gridDim.x * 256) {
        float v = logits[i];
        if (isfinite(v) && (bi < 0 || v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : 0.0f;
        bi = (lane < 8) ? si[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            part_val[blockIdx.x] = bv;
            part_idx[blockIdx.x] = bi;
        }
    }
}

__global__ static void q4_argmax_stage2_kernel(const float * __restrict__ part_val,
                                               const int * __restrict__ part_idx,
                                               Q4SmpBuf * __restrict__ d_smp) {
    int tid = threadIdx.x;
    int lane = tid & 31, warp = tid >> 5;
    float bv = part_val[tid];
    int bi = part_idx[tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[4];
    __shared__ int si[4];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 4) ? sv[lane] : 0.0f;
        bi = (lane < 4) ? si[lane] : -1;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            d_smp->hdr.best_val = bv;
            d_smp->hdr.best_idx = bi;
            d_smp->hdr.sum_exp = 0.0;
            d_smp->hdr.cand_cnt = 0;
            d_smp->hdr.has_nonfinite = 0;
        }
    }
}

__global__ static void q4_sample_filter_kernel(const float * __restrict__ logits, int V,
                                               float temp, Q4SmpBuf * __restrict__ d_smp,
                                               double * __restrict__ part_sum) {
    int best_idx = d_smp->hdr.best_idx;
    if (best_idx < 0) {
        if (threadIdx.x == 0) part_sum[blockIdx.x] = 0.0;
        return;
    }
    float best_val = d_smp->hdr.best_val;
    float thresh = best_val - 12.0f * temp;
    double local_sum = 0.0;
    int local_nf = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < V; i += gridDim.x * 256) {
        float v = logits[i];
        float p = expf((v - best_val) / temp);
        if (!isfinite(p)) {
            local_nf = 1;
        } else {
            local_sum += (double)p;
            if (isfinite(v) && v >= thresh) {
                int slot = atomicAdd(&d_smp->hdr.cand_cnt, 1);
                if (slot < Q4_SMP_MAX_CAND) {
                    d_smp->cand_val[slot] = v;
                    d_smp->cand_idx[slot] = i;
                }
            }
        }
    }
    if (local_nf) atomicExch(&d_smp->hdr.has_nonfinite, 1);
    __shared__ double s_sum[256];
    s_sum[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) part_sum[blockIdx.x] = s_sum[0];
}

__global__ static void q4_sample_finalize_kernel(const double * __restrict__ part_sum,
                                                 Q4SmpBuf * __restrict__ d_smp) {
    __shared__ double s_sum[Q4_SMP_BLOCKS];
    s_sum[threadIdx.x] = part_sum[threadIdx.x];
    __syncthreads();
    for (int s = Q4_SMP_BLOCKS >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) d_smp->hdr.sum_exp = s_sum[0];
}

static int ensure_s1_pin(int D, int ple_dim) {
    if (cuda_common_grow_pinned((void **)&g_s1_pin.emb, &g_s1_pin.cap_emb, (size_t)D * sizeof(float), nullptr))
        return -1;
    if (ple_dim > 0 &&
        cuda_common_grow_pinned((void **)&g_s1_pin.ple_emb, &g_s1_pin.cap_ple, (size_t)ple_dim * sizeof(float), nullptr))
        return -1;
    if (!g_s1_pin.pos && cudaMallocHost((void **)&g_s1_pin.pos, sizeof(int)) != cudaSuccess)
        return -1;
    if (!g_s1_pin.smp && cudaMallocHost((void **)&g_s1_pin.smp, sizeof(Q4SmpBuf)) != cudaSuccess)
        return -1;
    return 0;
}

static int ensure_smp_dev(void) {
    if (!g_ws.smp_buf && cudaMalloc(&g_ws.smp_buf, sizeof(Q4SmpBuf)) != cudaSuccess) return -1;
    if (!g_ws.smp_pval && cudaMalloc(&g_ws.smp_pval, Q4_SMP_BLOCKS * sizeof(float)) != cudaSuccess) return -1;
    if (!g_ws.smp_pidx && cudaMalloc(&g_ws.smp_pidx, Q4_SMP_BLOCKS * sizeof(int)) != cudaSuccess) return -1;
    if (!g_ws.smp_psum && cudaMalloc(&g_ws.smp_psum, Q4_SMP_BLOCKS * sizeof(double)) != cudaSuccess) return -1;
    return 0;
}

struct Q4SmpPair {
    float v;
    int i;
};

static int q4_smp_pair_desc(const void *a, const void *b) {
    const Q4SmpPair *pa = (const Q4SmpPair *)a;
    const Q4SmpPair *pb = (const Q4SmpPair *)b;
    if (pb->v != pa->v) return pb->v > pa->v ? 1 : -1;
    return pa->i < pb->i ? -1 : (pa->i > pb->i ? 1 : 0);
}

/* Shared forward launcher: enqueues all stages onto their streams and leaves last_stage selected
 * (without copying logits to host or synchronizing). */
static int q4_cuda_forward_launch(const Q4CudaModel *gm, Q4CudaState *gs,
                                  const float *x_emb_host, const float *ple_emb_host,
                                  int S, int pos0, int want_logits, int logits_all) {
    if (!g_ok || !gm->active) return -1;
    const Q4CudaCfg *c = &gm->c;
    int n_stages = gm->n_stages > 0 ? gm->n_stages : 1;
    int last_stage = n_stages - 1;
    int D = c->D, V = c->V, hc = c->hc_count, hcD = c->hc_D;
    int T = S * c->K;
    int qw = c->n_heads * c->head_dim * 2, kvw = c->n_kv * c->head_dim;
    int idx_w = (c->idx_nh + 1) * c->idx_hd;
    int max_w = c->conv_dim;
    if (qw > max_w) max_w = qw;
    if (hcD > max_w) max_w = hcD;
    if (c->moe_I * 2 > max_w) max_w = c->moe_I * 2;
    int dn_w = c->hc_lowrank + c->value_dim + D;
    if (c->n_heads * c->head_dim > dn_w) dn_w = c->n_heads * c->head_dim;
    int a7_w = c->value_dim + kvw + c->lin_vh * 4;
    if (hcD > a7_w) a7_w = hcD;
    int nt_l = logits_all ? S : 1;

    int has_ple = (ple_emb_host != nullptr);
    int stage_has_ple[Q4_CUDA_MAX_DEVS] = {};
    if (has_ple) {
        for (int s = 0; s < n_stages; s++)
            for (int li = gm->stage_beg[s]; li < gm->stage_end[s]; li++)
                if (gm->L[li].has_ple) stage_has_ple[s] = 1;
    }

    /* Ensure scratch buffers on every stage BEFORE any CUDA Graph capture */
    int max_pos = pos0 + S - 1;
    int complete_groups = (max_pos + 1) / c->idx_ratio;
    int group_budget = c->idx_budget / c->idx_ratio;
    int is_sparse = (complete_groups > group_budget);
    int max_sel = c->idx_budget + c->idx_ratio;
    int max_g = (S == 1) ? (gs->cap / c->idx_ratio + 2) : (complete_groups + 1);
    if (complete_groups + 1 > max_g) max_g = complete_groups + 1;

    size_t a4_need = (size_t)T * (c->moe_I * 2 > D ? c->moe_I * 2 : D) * 4;
    size_t sdpa_part_need = (size_t)c->n_heads * 32 * (c->head_dim + 2) * 4;
    if (sdpa_part_need > a4_need) a4_need = sdpa_part_need;
    if (is_sparse && S > 1) {
        int sp_split = q4_sparse_prefill_split(S);
        if (sp_split > 1) {
            size_t sp_need = (size_t)S * c->n_heads * sp_split * (c->head_dim + 2) * 4;
            if (sp_need > a4_need) a4_need = sp_need;
        }
    }
    int caps_changed = 0;
    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        size_t old_caps = g_ws.cap_emb + g_ws.cap_hyper + g_ws.cap_a1 + g_ws.cap_a2 + g_ws.cap_dn
                        + g_ws.cap_xn + g_ws.cap_a3 + g_ws.cap_inj + g_ws.cap_a4 + g_ws.cap_a5
                        + g_ws.cap_a6 + g_ws.cap_a7 + g_ws.cap_logits + g_ws.cap_sel + g_ws.cap_cnt + g_ws.cap_ple
                        + g_ws.cap_sel_toks + g_ws.cap_gsc;
        if ((s == 0 && grow((void **)&g_ws.emb, &g_ws.cap_emb, (size_t)S * D * 4)) ||
            grow((void **)&g_ws.hyper, &g_ws.cap_hyper, (size_t)S * hcD * 4) ||
            grow((void **)&g_ws.hn, &g_ws.cap_a1, (size_t)S * max_w * 4) ||
            grow((void **)&g_ws.up, &g_ws.cap_a2, (size_t)S * max_w * 4) ||
            grow((void **)&g_ws.dn, &g_ws.cap_dn, (size_t)S * dn_w * 4) ||
            grow((void **)&g_ws.xn, &g_ws.cap_xn, (size_t)S * D * 4) ||
            grow((void **)&g_ws.mo, &g_ws.cap_a3, (size_t)S * max_w * 4) ||
            grow((void **)&g_ws.inj, &g_ws.cap_inj, (size_t)S * hc * 4) ||
            grow((void **)&g_ws.a4, &g_ws.cap_a4, a4_need) ||
            grow((void **)&g_ws.a5, &g_ws.cap_a5, (size_t)T * (c->moe_I > D ? c->moe_I : D) * 4) ||
            grow((void **)&g_ws.a6, &g_ws.cap_a6, (size_t)S * (max_w + idx_w + c->E) * 4) ||
            grow((void **)&g_ws.a7, &g_ws.cap_a7, (size_t)S * a7_w * 4) ||
            (s == last_stage && want_logits && grow((void **)&g_ws.logits, &g_ws.cap_logits, (size_t)nt_l * V * 4)) ||
            grow((void **)&g_ws.sel, &g_ws.cap_sel, (size_t)T * 4 * 4) ||
            grow((void **)&g_ws.cnt, &g_ws.cap_cnt, (size_t)(c->E + 2) * 3 * 4))
            return -1;
        if (is_sparse) {
            if (grow((void **)&g_ws.sel_toks, &g_ws.cap_sel_toks, (size_t)S * (max_sel + 1) * sizeof(int)) ||
                grow((void **)&g_ws.gsc, &g_ws.cap_gsc, (size_t)S * max_g * sizeof(float)))
                return -1;
            g_ws.sel_cnt = g_ws.sel_toks + (size_t)S * max_sel;
        }
        g_ws.rw = (float *)(g_ws.sel + T);
        g_ws.grow = g_ws.sel + 2 * T;
        g_ws.rowof = g_ws.sel + 3 * T;
        g_ws.beg = g_ws.cnt + (c->E + 2);
        g_ws.cur = g_ws.beg + (c->E + 2);
        if (stage_has_ple[s]) {
            if (grow((void **)&g_ws.ple_emb, &g_ws.cap_ple, (size_t)S * c->ple_embed_dim * 4)) return -1;
        }
        size_t new_caps = g_ws.cap_emb + g_ws.cap_hyper + g_ws.cap_a1 + g_ws.cap_a2 + g_ws.cap_dn
                        + g_ws.cap_xn + g_ws.cap_a3 + g_ws.cap_inj + g_ws.cap_a4 + g_ws.cap_a5
                        + g_ws.cap_a6 + g_ws.cap_a7 + g_ws.cap_logits + g_ws.cap_sel + g_ws.cap_cnt + g_ws.cap_ple
                        + g_ws.cap_sel_toks + g_ws.cap_gsc;
        if (new_caps != old_caps) caps_changed = 1;
    }
    if (caps_changed) invalidate_dec_graph();

    /* Ensure pinned host bounce buffer if any stage boundary lacks P2P */
    size_t hop_bytes = (size_t)S * hcD * sizeof(float);
    for (int s = 0; s + 1 < n_stages; s++) {
        if (g_p2p[s][s + 1] == 0) {
            if (cuda_common_grow_pinned((void **)&g_hop_host, &g_hop_cap, hop_bytes, nullptr)) return -1;
            break;
        }
    }

    /* For S=1 decode, copy tiny inputs through pinned host memory for zero-sync async H2D DMA */
    const float *emb_src = x_emb_host;
    const float *ple_src = ple_emb_host;
    const int *pos_src = &pos0;
    if (S == 1 && ensure_s1_pin(D, has_ple ? c->ple_embed_dim : 0) == 0) {
        memcpy(g_s1_pin.emb, x_emb_host, (size_t)D * sizeof(float));
        emb_src = g_s1_pin.emb;
        if (has_ple) {
            memcpy(g_s1_pin.ple_emb, ple_emb_host, (size_t)c->ple_embed_dim * sizeof(float));
            ple_src = g_s1_pin.ple_emb;
        }
        *g_s1_pin.pos = pos0;
        pos_src = g_s1_pin.pos;
    }

    select_stage(0);
    cudaMemcpyAsync(g_ws.emb, emb_src, (size_t)S * D * 4, cudaMemcpyHostToDevice, g_st);
    for (int s = 0; s < n_stages; s++) {
        if (stage_has_ple[s]) {
            select_stage(s);
            cudaMemcpyAsync(g_ws.ple_emb, ple_src, (size_t)S * c->ple_embed_dim * 4, cudaMemcpyHostToDevice, g_st);
        }
    }

    /* Use per-stage CUDA Graphs for S=1 decode (both dense and sparse QSA; eliminates ~1,000 launches/tok) */
    int prof_on = getenv("Q4_PROF") != nullptr;
    if (g_cal.active) g_cal.total_toks += (uint64_t)S;
    int use_graph = (!prof_on && !g_cal.active && want_logits && S == 1 && !logits_all);
    int need_capture = 0;
    if (use_graph) {
        if (g_dec_gm != gm || g_dec_gs != gs || g_dec_has_ple != has_ple || g_dec_sparse != is_sparse) {
            invalidate_dec_graph();
            need_capture = 1;
        } else {
            for (int s = 0; s < n_stages; s++)
                if (!g_devs[s].dec_exec) need_capture = 1;
        }
    }

    for (int s = 0; s < n_stages; s++) {
        select_stage(s);
        if (use_graph) {
            cudaMemcpyAsync(gs->d_pos[s], pos_src, sizeof(int), cudaMemcpyHostToDevice, g_st);
            if (need_capture && !g_devs[s].dec_exec) {
                cudaGraph_t graph = nullptr;
                if (cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    enqueue_forward_stage(gm, gs, s, has_ple, 1, 0, gs->d_pos[s], 1, 0, 0, is_sparse, max_g);
                    if (cudaStreamEndCapture(g_st, &graph) == cudaSuccess && graph) {
                        cudaGraphInstantiate(&g_devs[s].dec_exec, graph, nullptr, nullptr, 0);
                        cudaGraphDestroy(graph);
                    }
                }
            }
            if (g_devs[s].dec_exec) {
                cudaGraphLaunch(g_devs[s].dec_exec, g_st);
            } else {
                enqueue_forward_stage(gm, gs, s, has_ple, 1, pos0, nullptr, 1, 0, 0, is_sparse, max_g);
            }
        } else {
            enqueue_forward_stage(gm, gs, s, has_ple, S, pos0, nullptr, want_logits, logits_all, prof_on, is_sparse, max_g);
        }

        /* Pipeline activation handoff: [S, hcD] f32 (32 KB for S=1) from stage s -> s+1 */
        if (s + 1 < n_stages) {
            int mode = g_p2p[s][s + 1];
            if (mode == 2) {
                cudaEventRecord(g_devs[s].hop_ev, g_devs[s].st);
                select_stage(s + 1);
                cudaStreamWaitEvent(g_devs[s + 1].st, g_devs[s].hop_ev, 0);
                cudaMemcpyAsync(g_devs[s + 1].ws.hyper, g_devs[s].ws.hyper, hop_bytes,
                                cudaMemcpyDeviceToDevice, g_devs[s + 1].st);
            } else if (mode == 1) {
                cudaEventRecord(g_devs[s].hop_ev, g_devs[s].st);
                select_stage(s + 1);
                cudaStreamWaitEvent(g_devs[s + 1].st, g_devs[s].hop_ev, 0);
                cudaMemcpyPeerAsync(g_devs[s + 1].ws.hyper, g_devs[s + 1].dev_id,
                                    g_devs[s].ws.hyper, g_devs[s].dev_id,
                                    hop_bytes, g_devs[s + 1].st);
            } else {
                cudaMemcpyAsync(g_hop_host, g_devs[s].ws.hyper, hop_bytes,
                                cudaMemcpyDeviceToHost, g_devs[s].st);
                if (cudaStreamSynchronize(g_devs[s].st) != cudaSuccess) return -1;
                select_stage(s + 1);
                cudaMemcpyAsync(g_devs[s + 1].ws.hyper, g_hop_host, hop_bytes,
                                cudaMemcpyHostToDevice, g_devs[s + 1].st);
            }
        }
    }

    if (use_graph && need_capture) {
        int all_ok = 1;
        for (int s = 0; s < n_stages; s++)
            if (!g_devs[s].dec_exec) all_ok = 0;
        if (all_ok) { g_dec_gm = gm; g_dec_gs = gs; g_dec_has_ple = has_ple; g_dec_sparse = is_sparse; }
        else invalidate_dec_graph();
    }

    select_stage(last_stage);
    return 0;
}

extern "C" int q4_cuda_forward(const Q4CudaModel *gm, Q4CudaState *gs,
                               const float *x_emb_host, const float *ple_emb_host,
                               int S, int pos0, float *logits_host, int logits_all) {
    int want_logits = (logits_host != nullptr);
    if (q4_cuda_forward_launch(gm, gs, x_emb_host, ple_emb_host, S, pos0, want_logits, logits_all) != 0)
        return -1;
    int nt_l = logits_all ? S : 1;
    if (want_logits)
        cudaMemcpyAsync(logits_host, g_ws.logits, (size_t)nt_l * gm->c.V * sizeof(float), cudaMemcpyDeviceToHost, g_st);
    cudaError_t err = cudaStreamSynchronize(g_st);
    gs->len = pos0 + S;
    select_stage(0);
    return err == cudaSuccess ? 0 : -1;
}

extern "C" int q4_cuda_fetch_logits(const Q4CudaModel *gm, float *logits_host) {
    if (!g_ok || !gm || !gm->active || !logits_host) return -1;
    int last_stage = gm->n_stages > 0 ? gm->n_stages - 1 : 0;
    select_stage(last_stage);
    if (!g_ws.logits) { select_stage(0); return -1; }
    cudaMemcpyAsync(logits_host, g_ws.logits, (size_t)gm->c.V * sizeof(float), cudaMemcpyDeviceToHost, g_st);
    cudaError_t err = cudaStreamSynchronize(g_st);
    select_stage(0);
    return err == cudaSuccess ? 0 : -1;
}

extern "C" int q4_cuda_forward_sample(const Q4CudaModel *gm, Q4CudaState *gs,
                                      const float *x_emb_host, const float *ple_emb_host,
                                      int pos0, float temp, float top_p,
                                      double r_draw, int *out_tok, float *fallback_logits) {
    if (!g_ok || !gm || !gm->active || !out_tok) return -1;
    if (ensure_s1_pin(gm->c.D, ple_emb_host ? gm->c.ple_embed_dim : 0) != 0) return -1;
    if (q4_cuda_forward_launch(gm, gs, x_emb_host, ple_emb_host, 1, pos0, 1, 0) != 0)
        return -1;
    /* last_stage is currently selected by q4_cuda_forward_launch */
    if (ensure_smp_dev() != 0) { select_stage(0); return -1; }

    int V = gm->c.V;
    q4_argmax_stage1_kernel<<<Q4_SMP_BLOCKS, 256, 0, g_st>>>(g_ws.logits, V, g_ws.smp_pval, g_ws.smp_pidx);
    q4_argmax_stage2_kernel<<<1, Q4_SMP_BLOCKS, 0, g_st>>>(g_ws.smp_pval, g_ws.smp_pidx, g_ws.smp_buf);
    if (temp > 0.0f) {
        q4_sample_filter_kernel<<<Q4_SMP_BLOCKS, 256, 0, g_st>>>(g_ws.logits, V, temp, g_ws.smp_buf, g_ws.smp_psum);
        q4_sample_finalize_kernel<<<1, Q4_SMP_BLOCKS, 0, g_st>>>(g_ws.smp_psum, g_ws.smp_buf);
        cudaMemcpyAsync(g_s1_pin.smp, g_ws.smp_buf, sizeof(Q4SmpBuf), cudaMemcpyDeviceToHost, g_st);
    } else {
        cudaMemcpyAsync(&g_s1_pin.smp->hdr, &g_ws.smp_buf->hdr, sizeof(Q4SmpHdr), cudaMemcpyDeviceToHost, g_st);
    }
    cudaError_t err = cudaStreamSynchronize(g_st);
    gs->len = pos0 + 1;
    select_stage(0);
    if (err != cudaSuccess) return -1;

    const Q4SmpHdr *h = &g_s1_pin.smp->hdr;
    if (h->best_idx < 0) {
        static int warned_all_nf = 0;
        if (!warned_all_nf) {
            warned_all_nf = 1;
            fprintf(stderr, "[sample] all logits non-finite; emitting token 0\n");
        }
        *out_tok = 0;
        return 0;
    }
    if (temp <= 0.0f) {
        *out_tok = h->best_idx;
        return 0;
    }
    double sum = h->sum_exp;
    if (h->has_nonfinite || !isfinite(sum) || sum <= 0.0) {
        static int warned_nf = 0;
        if (!warned_nf) {
            warned_nf = 1;
            fprintf(stderr, "[sample] non-finite logits; emitting argmax of the finite entries\n");
        }
        *out_tok = h->best_idx;
        return 0;
    }
    double cut = (top_p > 0.0f && top_p < 1.0f) ? (double)top_p * sum : sum;
    int nc = h->cand_cnt;
    if (nc > 0 && nc <= Q4_SMP_MAX_CAND) {
        Q4SmpPair pairs[Q4_SMP_MAX_CAND];
        for (int i = 0; i < nc; i++) {
            pairs[i].v = g_s1_pin.smp->cand_val[i];
            pairs[i].i = g_s1_pin.smp->cand_idx[i];
        }
        qsort(pairs, (size_t)nc, sizeof(Q4SmpPair), q4_smp_pair_desc);
        double acc = 0.0;
        int m = 0;
        float pv[Q4_SMP_MAX_CAND];
        while (m < nc && acc < cut) {
            pv[m] = expf((pairs[m].v - h->best_val) / temp);
            acc += (double)pv[m];
            m++;
        }
        if (acc >= cut) {
            double r = r_draw * acc, run = 0.0;
            for (int a = 0; a < m; a++) {
                run += (double)pv[a];
                if (run >= r) {
                    *out_tok = pairs[a].i;
                    return 0;
                }
            }
            *out_tok = pairs[0].i;
            return 0;
        }
    }
    if (!fallback_logits) return -1;
    if (q4_cuda_fetch_logits(gm, fallback_logits) != 0) return -1;
    return 1;
}
