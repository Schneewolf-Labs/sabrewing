/* CUDA backend for inkling2.c — full-GPU and partial-layer-offload inference.
 *
 * Zero external library dependencies: pure CUDA C++ + sm_80+ BF16 WMMA Tensor
 * Cores (<mma.h>), with an FP32 tiled/warp fallback for < sm_80 or INK2_F32_ACT=1.
 * Supports all 5 Inkling-2 expert formats (F32, Q4, Q4G64, NVFP4, MXFP8),
 * hybrid sliding/global GQA with learned relative-position bias + sink logit +
 * log-length scaling + sigmoid output gate, static/dynamic causal short-convs,
 * Block AttnRes, and looped cross-pass rank-r message controllers. */
#include "cuda_common.cuh"
#include <mma.h>
#include <stdio.h>
#include <stdlib.h>
#include "backend_cuda_ink2.h"

using namespace nvcuda;

/* ---------------- device state & scratch arena helpers ---------------- */
static cudaStream_t g_st = nullptr;
static int g_ok = 0;
static uint64_t g_ws_gen = 1;

static inline double host_now_s(void) { return cuda_common_now_s(); }

extern "C" int ink2_cuda_init(int dev) { return cuda_common_init(dev, &g_st, &g_ok); }
extern "C" size_t ink2_cuda_free_bytes(void) { return cuda_common_free_bytes(); }
extern "C" size_t ink2_cuda_total_bytes(void) { return cuda_common_total_bytes(); }
extern "C" void *ink2_cuda_upload(const void *h, size_t n) { return g_ok ? cuda_common_upload(h, n) : nullptr; }
extern "C" void ink2_cuda_free(void *d) { cuda_common_free(d); }

static int grow_dev(void **p, size_t *cap, size_t need) {
    return cuda_common_grow_dev(p, cap, need, &g_ws_gen);
}

static int grow_pinned(void **p, size_t *cap, size_t need) {
    return cuda_common_grow_pinned(p, cap, need, &g_ws_gen);
}

/* ---------------- Inkling-2 device activation helpers ---------------- */
__device__ __forceinline__ float ink2_sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float ink2_glu_scalar(float g, float u, float gc, float uc) {
    return tanhf(g / gc) * gc * ink2_sigmoid(g) * (tanhf(u / uc) * uc);
}

/* Group-32 symmetric int8 (Q8_0) vectorized dot products (zero activation quantization loss) */
__device__ __forceinline__ float dot4_s8_f32(uint32_t w, float4 x) {
    int w0 = (int)(int8_t)(w & 0xFFu);
    int w1 = (int)(int8_t)((w >> 8) & 0xFFu);
    int w2 = (int)(int8_t)((w >> 16) & 0xFFu);
    int w3 = (int)(int8_t)(w >> 24);
    return (float)w0 * x.x + (float)w1 * x.y + (float)w2 * x.z + (float)w3 * x.w;
}

__device__ __forceinline__ float dot8_s8_f32(uint2 w, float4 x0, float4 x1) {
    return dot4_s8_f32(w.x, x0) + dot4_s8_f32(w.y, x1);
}

__device__ __forceinline__ float dot16_s8_f32(uint4 w, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot4_s8_f32(w.x, x0) + dot4_s8_f32(w.y, x1)
         + dot4_s8_f32(w.z, x2) + dot4_s8_f32(w.w, x3);
}

/* ---------------- elementwise / norm / conv / attn_res kernels ---------------- */
__global__ void f32_to_bf16_kernel(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, size_t n) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 v = *reinterpret_cast<const float4 *>(src + idx);
        __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        memcpy(&out.x, &a, 4);
        memcpy(&out.y, &b, 4);
        *reinterpret_cast<uint2 *>(dst + idx) = out;
    } else {
        for (size_t i = idx; i < n && i < idx + 4; i++) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void add_vec_kernel(float * __restrict__ dst, const float * __restrict__ a,
                               const float * __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

__global__ void rmsnorm_kernel(float * __restrict__ out, const float * __restrict__ x,
                               const float * __restrict__ g, int D, float eps) {
    int s = blockIdx.x;
    const float *xs = x + (size_t)s * D;
    float *os = out + (size_t)s * D;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ float sm[8];
    if ((D & 3) == 0 && D <= 4096 && blockDim.x == 256) {
        int n4 = D >> 2;
        const float4 *xv = reinterpret_cast<const float4 *>(xs);
        float4 *ov = reinterpret_cast<float4 *>(os);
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
        if (g) {
            const float4 *gv = reinterpret_cast<const float4 *>(g);
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int i = tid + u * 256;
                if (i < n4) {
                    float4 gw = gv[i];
                    ov[i] = { r[u].x * inv * gw.x, r[u].y * inv * gw.y, r[u].z * inv * gw.z, r[u].w * inv * gw.w };
                }
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int i = tid + u * 256;
                if (i < n4) ov[i] = { r[u].x * inv, r[u].y * inv, r[u].z * inv, r[u].w * inv };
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
        float t = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
        t = warp_sum(t);
        if (!lane) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    if (g) {
        for (int d = tid; d < D; d += blockDim.x) os[d] = xs[d] * inv * g[d];
    } else {
        for (int d = tid; d < D; d += blockDim.x) os[d] = xs[d] * inv;
    }
}

__global__ void rmsnorm3_kernel(float * __restrict__ oq, float * __restrict__ ok, float * __restrict__ ov,
                                const float * __restrict__ xq, const float * __restrict__ xk, const float * __restrict__ xv,
                                const float * __restrict__ gq, const float * __restrict__ gk, const float * __restrict__ gv,
                                int D, float eps) {
    int s = blockIdx.x;
    int which = blockIdx.y;
    const float *xs = (which == 0 ? xq : (which == 1 ? xk : xv)) + (size_t)s * D;
    const float *gs = (which == 0 ? gq : (which == 1 ? gk : gv));
    float *os = (which == 0 ? oq : (which == 1 ? ok : ov)) + (size_t)s * D;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ float sm[8];
    if ((D & 3) == 0 && D <= 4096 && blockDim.x == 256) {
        int n4 = D >> 2;
        const float4 *x4 = reinterpret_cast<const float4 *>(xs);
        const float4 *g4 = reinterpret_cast<const float4 *>(gs);
        float4 *o4 = reinterpret_cast<float4 *>(os);
        float4 r[4];
        float ss = 0.f;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int i = tid + u * 256;
            if (i < n4) {
                float4 v = x4[i];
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
                float4 gw = g4[i];
                o4[i] = { r[u].x * inv * gw.x, r[u].y * inv * gw.y, r[u].z * inv * gw.z, r[u].w * inv * gw.w };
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
        float t = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
        t = warp_sum(t);
        if (!lane) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int d = tid; d < D; d += blockDim.x) os[d] = xs[d] * inv * gs[d];
}

/* Block AttnRes on GPU: supports up to 32 blocks + partial, nq in {1, 3, 4},
 * with optional fused RMSNorm (DO_NORM=1, requires D % 4 == 0 && D <= 4096).
 * Warp-parallel over blocks b (1 warp per block, zero cross-warp reduction of b). */
struct AttnResArgs {
    const float *srcs[32];
    float *outs[4];
    const float *gn[3];
};

template<int NQ, int DO_NORM>
__global__ void attn_res_impl_kernel(AttnResArgs args, const float * __restrict__ qs,
                                     int n, int D, float eps) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x; /* 0..255 or 0..511 */
    const int nw = blockDim.x >> 5;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_lg[NQ][32];
    __shared__ float s_inv[32];
    __shared__ float s_w[NQ][32];

    const float scale = rsqrtf((float)D);
    const int vec4 = ((D & 3) == 0);
    const int n4 = D >> 2;
    const float4 *q0v = reinterpret_cast<const float4 *>(qs);
    const float4 *q1v = (NQ > 1) ? reinterpret_cast<const float4 *>(qs + D) : nullptr;
    const float4 *q2v = (NQ > 2) ? reinterpret_cast<const float4 *>(qs + 2 * D) : nullptr;
    const float4 *q3v = (NQ > 3) ? reinterpret_cast<const float4 *>(qs + 3 * D) : nullptr;

    /* Pass 1: 1 warp per block b in parallel -> zero cross-warp reduction */
    for (int b = wid; b < n; b += nw) {
        const float *src = args.srcs[b] + (size_t)s * D;
        float ss = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        if (vec4) {
            const float4 *sv = reinterpret_cast<const float4 *>(src);
            for (int i = lane; i < n4; i += 32) {
                float4 v = sv[i];
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                float4 a0 = __ldg(q0v + i);
                d0 += a0.x * v.x + a0.y * v.y + a0.z * v.z + a0.w * v.w;
                if constexpr (NQ > 1) { float4 a1 = __ldg(q1v + i); d1 += a1.x * v.x + a1.y * v.y + a1.z * v.z + a1.w * v.w; }
                if constexpr (NQ > 2) { float4 a2 = __ldg(q2v + i); d2 += a2.x * v.x + a2.y * v.y + a2.z * v.z + a2.w * v.w; }
                if constexpr (NQ > 3) { float4 a3 = __ldg(q3v + i); d3 += a3.x * v.x + a3.y * v.y + a3.z * v.z + a3.w * v.w; }
            }
        } else {
            for (int d = lane; d < D; d += 32) {
                float v = src[d];
                ss += v * v;
                d0 += qs[d] * v;
                if constexpr (NQ > 1) d1 += qs[D + d] * v;
                if constexpr (NQ > 2) d2 += qs[2 * D + d] * v;
                if constexpr (NQ > 3) d3 += qs[3 * D + d] * v;
            }
        }
        ss = warp_sum(ss);
        d0 = warp_sum(d0);
        if constexpr (NQ > 1) d1 = warp_sum(d1);
        if constexpr (NQ > 2) d2 = warp_sum(d2);
        if constexpr (NQ > 3) d3 = warp_sum(d3);
        if (!lane) {
            float inv = rsqrtf(ss / (float)D + 1e-6f);
            s_inv[b] = inv;
            s_lg[0][b] = d0 * inv * scale;
            if constexpr (NQ > 1) s_lg[1][b] = d1 * inv * scale;
            if constexpr (NQ > 2) s_lg[2][b] = d2 * inv * scale;
            if constexpr (NQ > 3) s_lg[3][b] = d3 * inv * scale;
        }
    }
    __syncthreads();

    if (tid < NQ) {
        int j = tid;
        float mx = -1e30f;
        for (int b = 0; b < n; b++) mx = fmaxf(mx, s_lg[j][b]);
        float sum = 0.f;
        for (int b = 0; b < n; b++) {
            float e = expf(s_lg[j][b] - mx);
            s_w[j][b] = e;
            sum += e;
        }
        float invs = 1.f / sum;
        for (int b = 0; b < n; b++) s_w[j][b] = s_w[j][b] * invs * s_inv[b];
    }
    __syncthreads();

    if constexpr (DO_NORM) {
        /* Fused weighted sum + RMSNorm (D % 4 == 0 && D <= 4096 -> <= 4 float4s/thread) */
        float4 r0[4], r1[4], r2[4];
        float ss0 = 0.f, ss1 = 0.f, ss2 = 0.f;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int i = tid + u * blockDim.x;
            if (i < n4) {
                float4 o0 = {0.f, 0.f, 0.f, 0.f}, o1 = {0.f, 0.f, 0.f, 0.f}, o2 = {0.f, 0.f, 0.f, 0.f};
                for (int b = 0; b < n; b++) {
                    float4 v = reinterpret_cast<const float4 *>(args.srcs[b] + (size_t)s * D)[i];
                    float w0 = s_w[0][b];
                    o0.x += w0 * v.x; o0.y += w0 * v.y; o0.z += w0 * v.z; o0.w += w0 * v.w;
                    if constexpr (NQ > 1) { float w1 = s_w[1][b]; o1.x += w1 * v.x; o1.y += w1 * v.y; o1.z += w1 * v.z; o1.w += w1 * v.w; }
                    if constexpr (NQ > 2) { float w2 = s_w[2][b]; o2.x += w2 * v.x; o2.y += w2 * v.y; o2.z += w2 * v.z; o2.w += w2 * v.w; }
                }
                r0[u] = o0;
                ss0 += o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w;
                if constexpr (NQ > 1) { r1[u] = o1; ss1 += o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w; }
                if constexpr (NQ > 2) { r2[u] = o2; ss2 += o2.x * o2.x + o2.y * o2.y + o2.z * o2.z + o2.w * o2.w; }
            }
        }
        ss0 = warp_sum(ss0);
        if constexpr (NQ > 1) ss1 = warp_sum(ss1);
        if constexpr (NQ > 2) ss2 = warp_sum(ss2);
        __shared__ float s_rn[3][16];
        if (!lane) {
            s_rn[0][wid] = ss0;
            if constexpr (NQ > 1) s_rn[1][wid] = ss1;
            if constexpr (NQ > 2) s_rn[2][wid] = ss2;
        }
        __syncthreads();
        if (wid < NQ) {
            float t = (lane < nw) ? s_rn[wid][lane] : 0.f;
            t = warp_sum(t);
            if (!lane) s_rn[wid][0] = rsqrtf(t / (float)D + eps);
        }
        __syncthreads();
        float inv0 = s_rn[0][0];
        float inv1 = (NQ > 1) ? s_rn[1][0] : 0.f;
        float inv2 = (NQ > 2) ? s_rn[2][0] : 0.f;
        const float4 *g0v = reinterpret_cast<const float4 *>(args.gn[0]);
        const float4 *g1v = (NQ > 1) ? reinterpret_cast<const float4 *>(args.gn[1]) : nullptr;
        const float4 *g2v = (NQ > 2) ? reinterpret_cast<const float4 *>(args.gn[2]) : nullptr;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int i = tid + u * blockDim.x;
            if (i < n4) {
                float4 g0 = g0v[i];
                float4 o0 = { r0[u].x * inv0 * g0.x, r0[u].y * inv0 * g0.y, r0[u].z * inv0 * g0.z, r0[u].w * inv0 * g0.w };
                reinterpret_cast<float4 *>(args.outs[0] + (size_t)s * D)[i] = o0;
                if constexpr (NQ > 1) {
                    float4 g1 = g1v[i];
                    float4 o1 = { r1[u].x * inv1 * g1.x, r1[u].y * inv1 * g1.y, r1[u].z * inv1 * g1.z, r1[u].w * inv1 * g1.w };
                    reinterpret_cast<float4 *>(args.outs[1] + (size_t)s * D)[i] = o1;
                }
                if constexpr (NQ > 2) {
                    float4 g2 = g2v[i];
                    float4 o2 = { r2[u].x * inv2 * g2.x, r2[u].y * inv2 * g2.y, r2[u].z * inv2 * g2.z, r2[u].w * inv2 * g2.w };
                    reinterpret_cast<float4 *>(args.outs[2] + (size_t)s * D)[i] = o2;
                }
            }
        }
    } else if (vec4) {
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 o0 = {0.f, 0.f, 0.f, 0.f}, o1 = {0.f, 0.f, 0.f, 0.f};
            float4 o2 = {0.f, 0.f, 0.f, 0.f}, o3 = {0.f, 0.f, 0.f, 0.f};
            for (int b = 0; b < n; b++) {
                float4 v = reinterpret_cast<const float4 *>(args.srcs[b] + (size_t)s * D)[i];
                float w0 = s_w[0][b];
                o0.x += w0 * v.x; o0.y += w0 * v.y; o0.z += w0 * v.z; o0.w += w0 * v.w;
                if constexpr (NQ > 1) { float w1 = s_w[1][b]; o1.x += w1 * v.x; o1.y += w1 * v.y; o1.z += w1 * v.z; o1.w += w1 * v.w; }
                if constexpr (NQ > 2) { float w2 = s_w[2][b]; o2.x += w2 * v.x; o2.y += w2 * v.y; o2.z += w2 * v.z; o2.w += w2 * v.w; }
                if constexpr (NQ > 3) { float w3 = s_w[3][b]; o3.x += w3 * v.x; o3.y += w3 * v.y; o3.z += w3 * v.z; o3.w += w3 * v.w; }
            }
            reinterpret_cast<float4 *>(args.outs[0] + (size_t)s * D)[i] = o0;
            if constexpr (NQ > 1) reinterpret_cast<float4 *>(args.outs[1] + (size_t)s * D)[i] = o1;
            if constexpr (NQ > 2) reinterpret_cast<float4 *>(args.outs[2] + (size_t)s * D)[i] = o2;
            if constexpr (NQ > 3) reinterpret_cast<float4 *>(args.outs[3] + (size_t)s * D)[i] = o3;
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
            for (int b = 0; b < n; b++) {
                float v = args.srcs[b][(size_t)s * D + d];
                o0 += s_w[0][b] * v;
                if constexpr (NQ > 1) o1 += s_w[1][b] * v;
                if constexpr (NQ > 2) o2 += s_w[2][b] * v;
                if constexpr (NQ > 3) o3 += s_w[3][b] * v;
            }
            args.outs[0][(size_t)s * D + d] = o0;
            if constexpr (NQ > 1) args.outs[1][(size_t)s * D + d] = o1;
            if constexpr (NQ > 2) args.outs[2][(size_t)s * D + d] = o2;
            if constexpr (NQ > 3) args.outs[3][(size_t)s * D + d] = o3;
        }
    }
}

/* Multi-SM S=1 AttnRes Pass 1: grid = (n), block = 256 (8 warps).
 * Each block b computes inv[b] and lg[0..NQ-1][b] across 8 warps on its own SM -> writes meta[160]. */
template<int NQ>
__global__ void attn_res_s1_p1_kernel(AttnResArgs args, const float * __restrict__ qs,
                                      float * __restrict__ meta, int n, int D) {
    const int b = blockIdx.x;
    if (b >= n) return;
    const int tid = threadIdx.x; /* 0..255 */
    const int wid = tid >> 5, lane = tid & 31;
    const int n4 = D >> 2;
    const float4 *sv = reinterpret_cast<const float4 *>(args.srcs[b]);
    const float4 *q0v = reinterpret_cast<const float4 *>(qs);
    const float4 *q1v = (NQ > 1) ? reinterpret_cast<const float4 *>(qs + D) : nullptr;
    const float4 *q2v = (NQ > 2) ? reinterpret_cast<const float4 *>(qs + 2 * D) : nullptr;
    const float4 *q3v = (NQ > 3) ? reinterpret_cast<const float4 *>(qs + 3 * D) : nullptr;

    float ss = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = sv[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        float4 a0 = __ldg(q0v + i);
        d0 += a0.x * v.x + a0.y * v.y + a0.z * v.z + a0.w * v.w;
        if constexpr (NQ > 1) { float4 a1 = __ldg(q1v + i); d1 += a1.x * v.x + a1.y * v.y + a1.z * v.z + a1.w * v.w; }
        if constexpr (NQ > 2) { float4 a2 = __ldg(q2v + i); d2 += a2.x * v.x + a2.y * v.y + a2.z * v.z + a2.w * v.w; }
        if constexpr (NQ > 3) { float4 a3 = __ldg(q3v + i); d3 += a3.x * v.x + a3.y * v.y + a3.z * v.z + a3.w * v.w; }
    }
    ss = warp_sum(ss);
    d0 = warp_sum(d0);
    if constexpr (NQ > 1) d1 = warp_sum(d1);
    if constexpr (NQ > 2) d2 = warp_sum(d2);
    if constexpr (NQ > 3) d3 = warp_sum(d3);

    __shared__ float sm[5][8];
    if (!lane) {
        sm[0][wid] = ss;
        sm[1][wid] = d0;
        if constexpr (NQ > 1) sm[2][wid] = d1;
        if constexpr (NQ > 2) sm[3][wid] = d2;
        if constexpr (NQ > 3) sm[4][wid] = d3;
    }
    __syncthreads();
    if (wid == 0) {
        float tss = warp_sum((lane < 8) ? sm[0][lane] : 0.f);
        float td0 = warp_sum((lane < 8) ? sm[1][lane] : 0.f);
        float td1 = (NQ > 1) ? warp_sum((lane < 8) ? sm[2][lane] : 0.f) : 0.f;
        float td2 = (NQ > 2) ? warp_sum((lane < 8) ? sm[3][lane] : 0.f) : 0.f;
        float td3 = (NQ > 3) ? warp_sum((lane < 8) ? sm[4][lane] : 0.f) : 0.f;
        if (!lane) {
            float inv = rsqrtf(tss / (float)D + 1e-6f);
            float sc = inv * rsqrtf((float)D);
            meta[b] = inv;
            meta[32 + b] = td0 * sc;
            if constexpr (NQ > 1) meta[64 + b] = td1 * sc;
            if constexpr (NQ > 2) meta[96 + b] = td2 * sc;
            if constexpr (NQ > 3) meta[128 + b] = td3 * sc;
        }
    }
}

/* Multi-SM S=1 AttnRes Pass 2 (DO_NORM=0): grid = ((D/4 + 63) / 64), block = 64. */
template<int NQ>
__global__ void attn_res_s1_p2_kernel(AttnResArgs args, const float * __restrict__ meta, int n, int D) {
    __shared__ float s_w[NQ][32];
    const int tid = threadIdx.x;
    if (tid < NQ) {
        int j = tid;
        const float *lg = meta + (j + 1) * 32;
        float mx = -1e30f;
        for (int b = 0; b < n; b++) mx = fmaxf(mx, lg[b]);
        float sum = 0.f;
        for (int b = 0; b < n; b++) {
            float e = expf(lg[b] - mx);
            s_w[j][b] = e;
            sum += e;
        }
        float invs = 1.f / sum;
        for (int b = 0; b < n; b++) s_w[j][b] = s_w[j][b] * invs * meta[b];
    }
    __syncthreads();
    int i = blockIdx.x * blockDim.x + tid;
    if (i >= (D >> 2)) return;
    float4 o0 = {0.f, 0.f, 0.f, 0.f}, o1 = {0.f, 0.f, 0.f, 0.f};
    float4 o2 = {0.f, 0.f, 0.f, 0.f}, o3 = {0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < n; b++) {
        float4 v = reinterpret_cast<const float4 *>(args.srcs[b])[i];
        float w0 = s_w[0][b];
        o0.x += w0 * v.x; o0.y += w0 * v.y; o0.z += w0 * v.z; o0.w += w0 * v.w;
        if constexpr (NQ > 1) { float w1 = s_w[1][b]; o1.x += w1 * v.x; o1.y += w1 * v.y; o1.z += w1 * v.z; o1.w += w1 * v.w; }
        if constexpr (NQ > 2) { float w2 = s_w[2][b]; o2.x += w2 * v.x; o2.y += w2 * v.y; o2.z += w2 * v.z; o2.w += w2 * v.w; }
        if constexpr (NQ > 3) { float w3 = s_w[3][b]; o3.x += w3 * v.x; o3.y += w3 * v.y; o3.z += w3 * v.z; o3.w += w3 * v.w; }
    }
    reinterpret_cast<float4 *>(args.outs[0])[i] = o0;
    if constexpr (NQ > 1) reinterpret_cast<float4 *>(args.outs[1])[i] = o1;
    if constexpr (NQ > 2) reinterpret_cast<float4 *>(args.outs[2])[i] = o2;
    if constexpr (NQ > 3) reinterpret_cast<float4 *>(args.outs[3])[i] = o3;
}

/* S=1 AttnRes Pass 2 + fused RMSNorm (reads srcs[0..n-1] ONCE instead of twice): grid = 1, block = 512. */
template<int NQ>
__global__ void attn_res_s1_p2_norm_kernel(AttnResArgs args, const float * __restrict__ meta,
                                           int n, int D, float eps) {
    __shared__ float s_w[NQ][32];
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    if (tid < NQ) {
        int j = tid;
        const float *lg = meta + (j + 1) * 32;
        float mx = -1e30f;
        for (int b = 0; b < n; b++) mx = fmaxf(mx, lg[b]);
        float sum = 0.f;
        for (int b = 0; b < n; b++) {
            float e = expf(lg[b] - mx);
            s_w[j][b] = e;
            sum += e;
        }
        float invs = 1.f / sum;
        for (int b = 0; b < n; b++) s_w[j][b] = s_w[j][b] * invs * meta[b];
    }
    __syncthreads();
    const int n4 = D >> 2;
    float4 r0[2], r1[2], r2[2];
    float ss0 = 0.f, ss1 = 0.f, ss2 = 0.f;
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int i = tid + u * 512;
        if (i < n4) {
            float4 o0 = {0.f, 0.f, 0.f, 0.f}, o1 = {0.f, 0.f, 0.f, 0.f}, o2 = {0.f, 0.f, 0.f, 0.f};
            for (int b = 0; b < n; b++) {
                float4 v = reinterpret_cast<const float4 *>(args.srcs[b])[i];
                float w0 = s_w[0][b];
                o0.x += w0 * v.x; o0.y += w0 * v.y; o0.z += w0 * v.z; o0.w += w0 * v.w;
                if constexpr (NQ > 1) { float w1 = s_w[1][b]; o1.x += w1 * v.x; o1.y += w1 * v.y; o1.z += w1 * v.z; o1.w += w1 * v.w; }
                if constexpr (NQ > 2) { float w2 = s_w[2][b]; o2.x += w2 * v.x; o2.y += w2 * v.y; o2.z += w2 * v.z; o2.w += w2 * v.w; }
            }
            r0[u] = o0;
            ss0 += o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w;
            if constexpr (NQ > 1) { r1[u] = o1; ss1 += o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w; }
            if constexpr (NQ > 2) { r2[u] = o2; ss2 += o2.x * o2.x + o2.y * o2.y + o2.z * o2.z + o2.w * o2.w; }
        }
    }
    ss0 = warp_sum(ss0);
    if constexpr (NQ > 1) ss1 = warp_sum(ss1);
    if constexpr (NQ > 2) ss2 = warp_sum(ss2);
    __shared__ float s_rn[3][16];
    if (!lane) {
        s_rn[0][wid] = ss0;
        if constexpr (NQ > 1) s_rn[1][wid] = ss1;
        if constexpr (NQ > 2) s_rn[2][wid] = ss2;
    }
    __syncthreads();
    if (wid < NQ) {
        float t = (lane < nw) ? s_rn[wid][lane] : 0.f;
        t = warp_sum(t);
        if (!lane) s_rn[wid][0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv0 = s_rn[0][0];
    float inv1 = (NQ > 1) ? s_rn[1][0] : 0.f;
    float inv2 = (NQ > 2) ? s_rn[2][0] : 0.f;
    const float4 *g0v = reinterpret_cast<const float4 *>(args.gn[0]);
    const float4 *g1v = (NQ > 1) ? reinterpret_cast<const float4 *>(args.gn[1]) : nullptr;
    const float4 *g2v = (NQ > 2) ? reinterpret_cast<const float4 *>(args.gn[2]) : nullptr;
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        int i = tid + u * 512;
        if (i < n4) {
            float4 g0 = g0v[i];
            reinterpret_cast<float4 *>(args.outs[0])[i] = { r0[u].x * inv0 * g0.x, r0[u].y * inv0 * g0.y, r0[u].z * inv0 * g0.z, r0[u].w * inv0 * g0.w };
            if constexpr (NQ > 1) {
                float4 g1 = g1v[i];
                reinterpret_cast<float4 *>(args.outs[1])[i] = { r1[u].x * inv1 * g1.x, r1[u].y * inv1 * g1.y, r1[u].z * inv1 * g1.z, r1[u].w * inv1 * g1.w };
            }
            if constexpr (NQ > 2) {
                float4 g2 = g2v[i];
                reinterpret_cast<float4 *>(args.outs[2])[i] = { r2[u].x * inv2 * g2.x, r2[u].y * inv2 * g2.y, r2[u].z * inv2 * g2.z, r2[u].w * inv2 * g2.w };
            }
        }
    }
}

/* Loop gate helpers: unorm_concat([h, msg]) -> hn[S, 2D], then blend */
__global__ void unorm_concat_kernel(float * __restrict__ hn,
                                    const float * __restrict__ h,
                                    const float * __restrict__ msg,
                                    int D, float eps) {
    int s = blockIdx.x;
    int which = blockIdx.y; /* 0 = h -> hn[s, 0..D), 1 = msg -> hn[s, D..2D) */
    const float *src = (which == 0 ? h : msg) + (size_t)s * D;
    float *dst = hn + (size_t)s * (2 * D) + which * D;
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = src[d];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float sm[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (!lane) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
        t = warp_sum(t);
        if (!lane) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d] * inv;
}

__global__ void loop_blend_kernel(float * __restrict__ out,
                                  const float * __restrict__ h,
                                  const float * __restrict__ msg,
                                  const float * __restrict__ fv,
                                  const float * __restrict__ gv,
                                  size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (1.f - tanhf(fv[i])) * h[i] + tanhf(gv[i]) * msg[i];
}

/* Fused S=1 unorm_concat + loop_gate down-proj (eliminates unorm_concat_kernel completely).
 * Supports batching G in {1, 3} gates via blockIdx.y.
 * Identity: dot(W_o, [h/rms(h), m/rms(m)]) = inv_h * dot(W_o0, h) + inv_m * dot(W_o1, m). */
struct LoopDown3 {
    const void *W[3];
    const float *S[3];
    const float *h[3];
    const float *msg[3];
    int is_bf16[3];
    int is_q8[3];
};

__global__ void loop_down_unorm_s1_kernel(LoopDown3 args, float * __restrict__ z,
                                          int D, int r, float eps) {
    const int o = blockIdx.x;
    const int g = blockIdx.y;
    if (o >= r) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const float *h = args.h[g];
    const float *m = args.msg[g];
    float ah = 0.f, am = 0.f, ssh = 0.f, ssm = 0.f;

    if (args.is_q8[g]) {
        const int8_t *w0 = (const int8_t *)args.W[g] + (size_t)o * (2 * D);
        const int8_t *w1 = w0 + D;
        int ng = D >> 5;
        const float *s0 = args.S[g] + (size_t)o * (2 * ng);
        const float *s1 = s0 + ng;
        int n16 = D >> 4;
        const uint4 *w0v = reinterpret_cast<const uint4 *>(w0);
        const uint4 *w1v = reinterpret_cast<const uint4 *>(w1);
        const float4 *hv = reinterpret_cast<const float4 *>(h);
        const float4 *mv = reinterpret_cast<const float4 *>(m);
        for (int i = tid; i < n16; i += blockDim.x) {
            float4 h0 = __ldg(hv + i * 4),     h1 = __ldg(hv + i * 4 + 1);
            float4 h2 = __ldg(hv + i * 4 + 2), h3 = __ldg(hv + i * 4 + 3);
            float4 m0 = __ldg(mv + i * 4),     m1 = __ldg(mv + i * 4 + 1);
            float4 m2 = __ldg(mv + i * 4 + 2), m3 = __ldg(mv + i * 4 + 3);
            ssh += h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w
                 + h1.x * h1.x + h1.y * h1.y + h1.z * h1.z + h1.w * h1.w
                 + h2.x * h2.x + h2.y * h2.y + h2.z * h2.z + h2.w * h2.w
                 + h3.x * h3.x + h3.y * h3.y + h3.z * h3.z + h3.w * h3.w;
            ssm += m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w
                 + m1.x * m1.x + m1.y * m1.y + m1.z * m1.z + m1.w * m1.w
                 + m2.x * m2.x + m2.y * m2.y + m2.z * m2.z + m2.w * m2.w
                 + m3.x * m3.x + m3.y * m3.y + m3.z * m3.z + m3.w * m3.w;
            ah += dot16_s8_f32(w0v[i], h0, h1, h2, h3) * s0[i >> 1];
            am += dot16_s8_f32(w1v[i], m0, m1, m2, m3) * s1[i >> 1];
        }
    } else if (args.is_bf16[g]) {
        const __nv_bfloat16 *w0 = (const __nv_bfloat16 *)args.W[g] + (size_t)o * (2 * D);
        const __nv_bfloat16 *w1 = w0 + D;
        if ((D & 7) == 0) {
            int n8 = D >> 3;
            const uint4 *w0v = reinterpret_cast<const uint4 *>(w0);
            const uint4 *w1v = reinterpret_cast<const uint4 *>(w1);
            const float4 *hv = reinterpret_cast<const float4 *>(h);
            const float4 *mv = reinterpret_cast<const float4 *>(m);
            for (int i = tid; i < n8; i += blockDim.x) {
                float4 h0 = __ldg(hv + i * 2), h1 = __ldg(hv + i * 2 + 1);
                float4 m0 = __ldg(mv + i * 2), m1 = __ldg(mv + i * 2 + 1);
                ssh += h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w
                     + h1.x * h1.x + h1.y * h1.y + h1.z * h1.z + h1.w * h1.w;
                ssm += m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w
                     + m1.x * m1.x + m1.y * m1.y + m1.z * m1.z + m1.w * m1.w;
                ah += dot8_bf16_f32(w0v[i], h0, h1);
                am += dot8_bf16_f32(w1v[i], m0, m1);
            }
        } else {
            for (int i = tid; i < D; i += blockDim.x) {
                float hv0 = h[i], mv0 = m[i];
                ssh += hv0 * hv0; ssm += mv0 * mv0;
                ah += __bfloat162float(w0[i]) * hv0;
                am += __bfloat162float(w1[i]) * mv0;
            }
        }
    } else {
        const float *w0 = (const float *)args.W[g] + (size_t)o * (2 * D);
        const float *w1 = w0 + D;
        if ((D & 3) == 0) {
            int n4 = D >> 2;
            const float4 *w0v = reinterpret_cast<const float4 *>(w0);
            const float4 *w1v = reinterpret_cast<const float4 *>(w1);
            const float4 *hv = reinterpret_cast<const float4 *>(h);
            const float4 *mv = reinterpret_cast<const float4 *>(m);
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 h0 = __ldg(hv + i), m0 = __ldg(mv + i);
                float4 a0 = w0v[i], a1 = w1v[i];
                ssh += h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w;
                ssm += m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w;
                ah += a0.x * h0.x + a0.y * h0.y + a0.z * h0.z + a0.w * h0.w;
                am += a1.x * m0.x + a1.y * m0.y + a1.z * m0.z + a1.w * m0.w;
            }
        } else {
            for (int i = tid; i < D; i += blockDim.x) {
                float hv0 = h[i], mv0 = m[i];
                ssh += hv0 * hv0; ssm += mv0 * mv0;
                ah += w0[i] * hv0;
                am += w1[i] * mv0;
            }
        }
    }

    ah = warp_sum(ah); am = warp_sum(am);
    ssh = warp_sum(ssh); ssm = warp_sum(ssm);
    __shared__ float sm[4][4];
    if (!lane) { sm[0][wid] = ah; sm[1][wid] = am; sm[2][wid] = ssh; sm[3][wid] = ssm; }
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        float tah = (lane < nw) ? sm[0][lane] : 0.f;
        float tam = (lane < nw) ? sm[1][lane] : 0.f;
        float tsh = (lane < nw) ? sm[2][lane] : 0.f;
        float tsm = (lane < nw) ? sm[3][lane] : 0.f;
        tah = warp_sum(tah); tam = warp_sum(tam);
        tsh = warp_sum(tsh); tsm = warp_sum(tsm);
        if (!lane) {
            float invh = rsqrtf(tsh / (float)D + eps);
            float invm = rsqrtf(tsm / (float)D + eps);
            z[g * r + o] = tah * invh + tam * invm;
        }
    }
}

/* Fused 3-gate S=1 loop_gate up-proj + blend (handles iq == ik == iv aliasing safely!) */
struct LoopUp3 {
    const void *Wf[3], *Wg[3];
    const float *Sf[3], *Sg[3];
    int f_bf16[3], g_bf16[3];
    int f_q8[3], g_q8[3];
    const float *h[3], *msg[3];
    float *out[3];
};

__global__ void loop_up_blend3_s1_kernel(LoopUp3 args, const float * __restrict__ z, int r, int D) {
    __shared__ float s_z[3][256];
    if (r <= 256) {
        for (int k = threadIdx.x; k < 3 * r; k += blockDim.x) s_z[k / r][k % r] = z[k];
        __syncthreads();
    }
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int d0 = warp_id * 2;
    if (d0 >= D) return;
    int d1 = d0 + 1;
    int has1 = (d1 < D);

    /* Read all 3 inputs before writing any output (safe when h[0]==h[1]==h[2]==out[0]) */
    float h0_0 = 0.f, h0_1 = 0.f, h1_0 = 0.f, h1_1 = 0.f, h2_0 = 0.f, h2_1 = 0.f;
    if (!lane) {
        h0_0 = args.h[0][d0]; h1_0 = args.h[1][d0]; h2_0 = args.h[2][d0];
        if (has1) { h0_1 = args.h[0][d1]; h1_1 = args.h[1][d1]; h2_1 = args.h[2][d1]; }
    }

    float res0[3], res1[3];
    #pragma unroll
    for (int g = 0; g < 3; g++) {
        const float *zp = (r <= 256) ? s_z[g] : (z + g * r);
        float af0 = 0.f, ag0 = 0.f, af1 = 0.f, ag1 = 0.f;
        if (args.f_q8[g] && args.g_q8[g]) {
            const int8_t *wf0 = (const int8_t *)args.Wf[g] + (size_t)d0 * r;
            const int8_t *wg0 = (const int8_t *)args.Wg[g] + (size_t)d0 * r;
            const int8_t *wf1 = has1 ? (wf0 + r) : nullptr;
            const int8_t *wg1 = has1 ? (wg0 + r) : nullptr;
            int ng = r >> 5;
            const float *sf0 = args.Sf[g] + (size_t)d0 * ng;
            const float *sg0 = args.Sg[g] + (size_t)d0 * ng;
            const float *sf1 = has1 ? (sf0 + ng) : nullptr;
            const float *sg1 = has1 ? (sg0 + ng) : nullptr;
            for (int k = lane; k < r; k += 32) {
                float zk = zp[k];
                int gi = k >> 5;
                af0 += (float)wf0[k] * sf0[gi] * zk;
                ag0 += (float)wg0[k] * sg0[gi] * zk;
                if (has1) {
                    af1 += (float)wf1[k] * sf1[gi] * zk;
                    ag1 += (float)wg1[k] * sg1[gi] * zk;
                }
            }
        } else if (args.f_bf16[g] && args.g_bf16[g]) {
            const __nv_bfloat16 *wf0 = (const __nv_bfloat16 *)args.Wf[g] + (size_t)d0 * r;
            const __nv_bfloat16 *wg0 = (const __nv_bfloat16 *)args.Wg[g] + (size_t)d0 * r;
            const __nv_bfloat16 *wf1 = has1 ? (wf0 + r) : nullptr;
            const __nv_bfloat16 *wg1 = has1 ? (wg0 + r) : nullptr;
            for (int k = lane; k < r; k += 32) {
                float zk = zp[k];
                af0 += __bfloat162float(wf0[k]) * zk;
                ag0 += __bfloat162float(wg0[k]) * zk;
                if (has1) {
                    af1 += __bfloat162float(wf1[k]) * zk;
                    ag1 += __bfloat162float(wg1[k]) * zk;
                }
            }
        } else {
            int ng = r >> 5;
            for (int k = lane; k < r; k += 32) {
                float zk = zp[k];
                float vf0 = args.f_q8[g] ? ((float)((const int8_t *)args.Wf[g])[(size_t)d0 * r + k] * args.Sf[g][(size_t)d0 * ng + (k >> 5)])
                          : (args.f_bf16[g] ? __bfloat162float(((const __nv_bfloat16 *)args.Wf[g])[(size_t)d0 * r + k])
                                            : ((const float *)args.Wf[g])[(size_t)d0 * r + k]);
                float vg0 = args.g_q8[g] ? ((float)((const int8_t *)args.Wg[g])[(size_t)d0 * r + k] * args.Sg[g][(size_t)d0 * ng + (k >> 5)])
                          : (args.g_bf16[g] ? __bfloat162float(((const __nv_bfloat16 *)args.Wg[g])[(size_t)d0 * r + k])
                                            : ((const float *)args.Wg[g])[(size_t)d0 * r + k]);
                af0 += vf0 * zk; ag0 += vg0 * zk;
                if (has1) {
                    float vf1 = args.f_q8[g] ? ((float)((const int8_t *)args.Wf[g])[(size_t)d1 * r + k] * args.Sf[g][(size_t)d1 * ng + (k >> 5)])
                              : (args.f_bf16[g] ? __bfloat162float(((const __nv_bfloat16 *)args.Wf[g])[(size_t)d1 * r + k])
                                                : ((const float *)args.Wf[g])[(size_t)d1 * r + k]);
                    float vg1 = args.g_q8[g] ? ((float)((const int8_t *)args.Wg[g])[(size_t)d1 * r + k] * args.Sg[g][(size_t)d1 * ng + (k >> 5)])
                              : (args.g_bf16[g] ? __bfloat162float(((const __nv_bfloat16 *)args.Wg[g])[(size_t)d1 * r + k])
                                                : ((const float *)args.Wg[g])[(size_t)d1 * r + k]);
                    af1 += vf1 * zk; ag1 += vg1 * zk;
                }
            }
        }
        af0 = warp_sum(af0); ag0 = warp_sum(ag0);
        if (has1) { af1 = warp_sum(af1); ag1 = warp_sum(ag1); }
        if (!lane) {
            float hg0 = (g == 0) ? h0_0 : ((g == 1) ? h1_0 : h2_0);
            res0[g] = (1.f - tanhf(af0)) * hg0 + tanhf(ag0) * args.msg[g][d0];
            if (has1) {
                float hg1 = (g == 0) ? h0_1 : ((g == 1) ? h1_1 : h2_1);
                res1[g] = (1.f - tanhf(af1)) * hg1 + tanhf(ag1) * args.msg[g][d1];
            }
        }
    }
    if (!lane) {
        args.out[0][d0] = res0[0]; args.out[1][d0] = res0[1]; args.out[2][d0] = res0[2];
        if (has1) {
            args.out[0][d1] = res1[0]; args.out[1][d1] = res1[1]; args.out[2][d1] = res1[2];
        }
    }
}

/* Fused S=1 loop_gate up-proj (fgt + gain) + blend in one launch (s_z + 2 rows/warp) */
__global__ void loop_up_blend_s1_kernel(float * __restrict__ out,
                                        const float * __restrict__ h,
                                        const float * __restrict__ msg,
                                        const float * __restrict__ z,
                                        const void * __restrict__ Wf, const float * __restrict__ Sf, int f_bf16, int f_q8,
                                        const void * __restrict__ Wg, const float * __restrict__ Sg, int g_bf16, int g_q8,
                                        int r, int D) {
    __shared__ float s_z[256];
    const float *zp = z;
    if (r <= 256) {
        for (int k = threadIdx.x; k < r; k += blockDim.x) s_z[k] = z[k];
        __syncthreads();
        zp = s_z;
    }
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int d0 = warp_id * 2;
    if (d0 >= D) return;
    int d1 = d0 + 1;
    int has1 = (d1 < D);
    float af0 = 0.f, ag0 = 0.f, af1 = 0.f, ag1 = 0.f;
    if (f_q8 && g_q8) {
        const int8_t *wf0 = (const int8_t *)Wf + (size_t)d0 * r;
        const int8_t *wg0 = (const int8_t *)Wg + (size_t)d0 * r;
        const int8_t *wf1 = has1 ? (wf0 + r) : nullptr;
        const int8_t *wg1 = has1 ? (wg0 + r) : nullptr;
        int ng = r >> 5;
        const float *sf0 = Sf + (size_t)d0 * ng;
        const float *sg0 = Sg + (size_t)d0 * ng;
        const float *sf1 = has1 ? (sf0 + ng) : nullptr;
        const float *sg1 = has1 ? (sg0 + ng) : nullptr;
        for (int k = lane; k < r; k += 32) {
            float zk = zp[k];
            int gi = k >> 5;
            af0 += (float)wf0[k] * sf0[gi] * zk;
            ag0 += (float)wg0[k] * sg0[gi] * zk;
            if (has1) {
                af1 += (float)wf1[k] * sf1[gi] * zk;
                ag1 += (float)wg1[k] * sg1[gi] * zk;
            }
        }
    } else if (f_bf16 && g_bf16) {
        const __nv_bfloat16 *wf0 = (const __nv_bfloat16 *)Wf + (size_t)d0 * r;
        const __nv_bfloat16 *wg0 = (const __nv_bfloat16 *)Wg + (size_t)d0 * r;
        const __nv_bfloat16 *wf1 = has1 ? (wf0 + r) : nullptr;
        const __nv_bfloat16 *wg1 = has1 ? (wg0 + r) : nullptr;
        for (int k = lane; k < r; k += 32) {
            float zk = zp[k];
            af0 += __bfloat162float(wf0[k]) * zk;
            ag0 += __bfloat162float(wg0[k]) * zk;
            if (has1) {
                af1 += __bfloat162float(wf1[k]) * zk;
                ag1 += __bfloat162float(wg1[k]) * zk;
            }
        }
    } else {
        int ng = r >> 5;
        for (int k = lane; k < r; k += 32) {
            float zk = zp[k];
            float vf0 = f_q8 ? ((float)((const int8_t *)Wf)[(size_t)d0 * r + k] * Sf[(size_t)d0 * ng + (k >> 5)])
                      : (f_bf16 ? __bfloat162float(((const __nv_bfloat16 *)Wf)[(size_t)d0 * r + k])
                                : ((const float *)Wf)[(size_t)d0 * r + k]);
            float vg0 = g_q8 ? ((float)((const int8_t *)Wg)[(size_t)d0 * r + k] * Sg[(size_t)d0 * ng + (k >> 5)])
                      : (g_bf16 ? __bfloat162float(((const __nv_bfloat16 *)Wg)[(size_t)d0 * r + k])
                                : ((const float *)Wg)[(size_t)d0 * r + k]);
            af0 += vf0 * zk; ag0 += vg0 * zk;
            if (has1) {
                float vf1 = f_q8 ? ((float)((const int8_t *)Wf)[(size_t)d1 * r + k] * Sf[(size_t)d1 * ng + (k >> 5)])
                          : (f_bf16 ? __bfloat162float(((const __nv_bfloat16 *)Wf)[(size_t)d1 * r + k])
                                    : ((const float *)Wf)[(size_t)d1 * r + k]);
                float vg1 = g_q8 ? ((float)((const int8_t *)Wg)[(size_t)d1 * r + k] * Sg[(size_t)d1 * ng + (k >> 5)])
                          : (g_bf16 ? __bfloat162float(((const __nv_bfloat16 *)Wg)[(size_t)d1 * r + k])
                                    : ((const float *)Wg)[(size_t)d1 * r + k]);
                af1 += vf1 * zk; ag1 += vg1 * zk;
            }
        }
    }
    af0 = warp_sum(af0); ag0 = warp_sum(ag0);
    if (has1) { af1 = warp_sum(af1); ag1 = warp_sum(ag1); }
    if (!lane) {
        out[d0] = (1.f - tanhf(af0)) * h[d0] + tanhf(ag0) * msg[d0];
        if (has1) out[d1] = (1.f - tanhf(af1)) * h[d1] + tanhf(ag1) * msg[d1];
    }
}

/* Causal static short-conv (S=1 in-place; S>1 reads saved input `in_seq`) */
__global__ void sconv_static_s1_kernel(float * __restrict__ seq, const float * __restrict__ w,
                                       float * __restrict__ state, int C, int K) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    int P = K - 1;
    float *st = state + (size_t)ch * P;
    const float *wc = w + (size_t)ch * K;
    float cur = seq[ch];
    float acc = 0.f;
    for (int j = 0; j < P; j++) acc += wc[j] * st[j];
    acc += wc[P] * cur;
    seq[ch] = (acc + cur) * rsqrtf((float)(K + 1));
    for (int j = 0; j < P - 1; j++) st[j] = st[j + 1];
    if (P > 0) st[P - 1] = cur;
}

/* Fused S=1 k+v static short-conv in 1 launch (blockIdx.y = 0 -> k, 1 -> v) */
__global__ void sconv_static_kv_s1_kernel(float * __restrict__ dk, float * __restrict__ dv,
                                          const float * __restrict__ wk, const float * __restrict__ wv,
                                          float * __restrict__ stk, float * __restrict__ stv,
                                          int C, int K) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float *seq = (blockIdx.y == 0) ? dk : dv;
    const float *w = (blockIdx.y == 0) ? wk : wv;
    float *state = (blockIdx.y == 0) ? stk : stv;
    int P = K - 1;
    float *st = state + (size_t)ch * P;
    const float *wc = w + (size_t)ch * K;
    float cur = seq[ch];
    float acc = 0.f;
    for (int j = 0; j < P; j++) acc += wc[j] * st[j];
    acc += wc[P] * cur;
    seq[ch] = (acc + cur) * rsqrtf((float)(K + 1));
    for (int j = 0; j < P - 1; j++) st[j] = st[j + 1];
    if (P > 0) st[P - 1] = cur;
}

/* Fused S=1 static short-conv + residual add (or block boundary save):
 * If bptr == nullptr: dst[ch] = add_src[ch] + conv_out
 * If bptr != nullptr: bptr[ch] = add_src[ch]; dst[ch] = conv_out (block boundary!) */
__global__ void sconv_static_res_s1_kernel(const float * __restrict__ in_seq,
                                           const float * __restrict__ w,
                                           float * __restrict__ state,
                                           const float * __restrict__ add_src,
                                           float * __restrict__ dst,
                                           float * __restrict__ bptr,
                                           int C, int K) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    int P = K - 1;
    float *st = state + (size_t)ch * P;
    const float *wc = w + (size_t)ch * K;
    float cur = in_seq[ch];
    float acc = 0.f;
    for (int j = 0; j < P; j++) acc += wc[j] * st[j];
    acc += wc[P] * cur;
    float out_v = (acc + cur) * rsqrtf((float)(K + 1));
    for (int j = 0; j < P - 1; j++) st[j] = st[j + 1];
    if (P > 0) st[P - 1] = cur;
    if (bptr) {
        bptr[ch] = add_src[ch];
        dst[ch] = out_v;
    } else {
        dst[ch] = add_src[ch] + out_v;
    }
}

__global__ void sconv_static_multi_kernel(float * __restrict__ out, const float * __restrict__ in_seq,
                                          const float * __restrict__ w, const float * __restrict__ state,
                                          int S, int C, int K) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * C;
    if (idx >= tot) return;
    int t = (int)(idx / C);
    int ch = (int)(idx % C);
    int P = K - 1;
    const float *st = state + (size_t)ch * P;
    const float *wc = w + (size_t)ch * K;
    float acc = 0.f;
    for (int j = 0; j < K; j++) {
        int pos = t + j - P;
        float v = (pos < 0) ? st[pos + P] : in_seq[(size_t)pos * C + ch];
        acc += wc[j] * v;
    }
    float cur = in_seq[idx];
    out[idx] = (acc + cur) * rsqrtf((float)(K + 1));
}

__global__ void sconv_update_state_kernel(float * __restrict__ state, const float * __restrict__ in_seq,
                                          int S, int C, int K) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    int P = K - 1;
    float *st = state + (size_t)ch * P;
    float next_st[8];
    for (int j = 0; j < P; j++) {
        int pos = S + j - P;
        next_st[j] = (pos < 0) ? st[pos + P] : in_seq[(size_t)pos * C + ch];
    }
    for (int j = 0; j < P; j++) st[j] = next_st[j];
}

__global__ void sconv_dynamic_s1_kernel(float * __restrict__ seq, const float * __restrict__ dyn,
                                        const float * __restrict__ stw, float * __restrict__ state,
                                        int C, int hd, int K) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    int h = ch / hd;
    int P = K - 1;
    float *st = state + (size_t)ch * P;
    const float *dw = dyn + (size_t)h * K;
    float cur = seq[ch];
    float acc = cur * (stw[ch] + dw[0]);
    for (int lag = 1; lag < K; lag++) {
        float v = st[P - lag];
        acc += v * (stw[(size_t)lag * C + ch] + dw[lag]);
    }
    seq[ch] = (acc + cur) * rsqrtf((float)(2 * K + 1));
    for (int j = 0; j < P - 1; j++) st[j] = st[j + 1];
    if (P > 0) st[P - 1] = cur;
}

__global__ void sconv_dynamic_multi_kernel(float * __restrict__ out, const float * __restrict__ in_seq,
                                           const float * __restrict__ dyn, const float * __restrict__ stw,
                                           const float * __restrict__ state,
                                           int S, int C, int hd, int KV, int K) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * C;
    if (idx >= tot) return;
    int t = (int)(idx / C);
    int ch = (int)(idx % C);
    int h = ch / hd;
    int P = K - 1;
    const float *st = state + (size_t)ch * P;
    const float *dw = dyn + ((size_t)t * KV + h) * K;
    float acc = 0.f;
    for (int lag = 0; lag < K; lag++) {
        int pos = t - lag;
        float v = (pos < 0) ? st[pos + P] : in_seq[(size_t)pos * C + ch];
        acc += v * (stw[(size_t)lag * C + ch] + dw[lag]);
    }
    float cur = in_seq[idx];
    out[idx] = (acc + cur) * rsqrtf((float)(2 * K + 1));
}

/* ---------------- dense GEMV (S=1, small S) & Tensor Core GEMM (S>1) ---------------- */
/* Small-O S=1 GEMV (O <= 256: router O=128, loop_gate down O=64): 1 row/block (4 warps).
 * MODE: 0=F32, 1=BF16, 2=Q8_0 (group-32 int8 + f32 scale, I % 32 == 0). */
template<int MODE>
__global__ void gemv_smallo_s1_kernel(const void * __restrict__ W_raw,
                                      const float * __restrict__ S_ptr,
                                      const float * __restrict__ x,
                                      float * __restrict__ y, int I, int O,
                                      float logit_cap) {
    int o = blockIdx.x;
    if (o >= O) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    float acc = 0.f;
    if constexpr (MODE == 2) {
        int n16 = I >> 4, ng = I >> 5;
        const uint4 *wv = reinterpret_cast<const uint4 *>((const int8_t *)W_raw + (size_t)o * I);
        const float *sr = S_ptr + (size_t)o * ng;
        const float4 *xv = reinterpret_cast<const float4 *>(x);
        for (int g = tid; g < n16; g += blockDim.x) {
            float4 x0 = __ldg(xv + g * 4);
            float4 x1 = __ldg(xv + g * 4 + 1);
            float4 x2 = __ldg(xv + g * 4 + 2);
            float4 x3 = __ldg(xv + g * 4 + 3);
            acc += dot16_s8_f32(wv[g], x0, x1, x2, x3) * sr[g >> 1];
        }
    } else if constexpr (MODE == 1) {
        const __nv_bfloat16 *w = (const __nv_bfloat16 *)W_raw + (size_t)o * I;
        if ((I & 7) == 0) {
            int n8 = I >> 3;
            const uint4 *wv = reinterpret_cast<const uint4 *>(w);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = tid; i < n8; i += blockDim.x)
                acc += dot8_bf16_f32(wv[i], xv[i * 2], xv[i * 2 + 1]);
        } else {
            for (int i = tid; i < I; i += blockDim.x) acc += __bfloat162float(w[i]) * x[i];
        }
    } else {
        const float *w = (const float *)W_raw + (size_t)o * I;
        if ((I & 3) == 0) {
            int n4 = I >> 2;
            const float4 *wv = reinterpret_cast<const float4 *>(w);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = tid; i < n4; i += blockDim.x) {
                float4 a = wv[i], b = __ldg(xv + i);
                acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int i = tid; i < I; i += blockDim.x) acc += w[i] * __ldg(x + i);
        }
    }
    acc = warp_sum(acc);
    __shared__ float sm[4];
    if (!lane) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.f;
        t = warp_sum(t);
        if (!lane) {
            if (logit_cap > 0.f) t = tanhf(t / logit_cap) * logit_cap;
            y[o] = t;
        }
    }
}

template<int MODE>
__global__ void gemv_vec_kernel(const void * __restrict__ W_raw,
                                const float * __restrict__ S_ptr,
                                const float * __restrict__ x,
                                float * __restrict__ y, int I, int O,
                                float logit_cap) {
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int o0 = warp_id * 2;
    if (o0 >= O) return;
    int o1 = o0 + 1;
    int has1 = (o1 < O);
    float acc0 = 0.f, acc1 = 0.f;
    if constexpr (MODE == 2) {
        int ng = I >> 5;
        const int8_t *W = (const int8_t *)W_raw;
        const float *s0 = S_ptr + (size_t)o0 * ng;
        const float *s1 = has1 ? (S_ptr + (size_t)o1 * ng) : nullptr;
        const float4 *xv = reinterpret_cast<const float4 *>(x);
        if (((I >> 3) & 31) == 0 && ((I >> 4) & 31) != 0) {
            int n8 = I >> 3;
            const uint2 *w0v = reinterpret_cast<const uint2 *>(W + (size_t)o0 * I);
            const uint2 *w1v = has1 ? reinterpret_cast<const uint2 *>(W + (size_t)o1 * I) : nullptr;
            for (int g = lane; g < n8; g += 32) {
                float4 x0 = __ldg(xv + g * 2);
                float4 x1 = __ldg(xv + g * 2 + 1);
                acc0 += dot8_s8_f32(__ldcs(w0v + g), x0, x1) * __ldcs(s0 + (g >> 2));
                if (has1) acc1 += dot8_s8_f32(__ldcs(w1v + g), x0, x1) * __ldcs(s1 + (g >> 2));
            }
        } else {
            int n16 = I >> 4;
            const uint4 *w0v = reinterpret_cast<const uint4 *>(W + (size_t)o0 * I);
            const uint4 *w1v = has1 ? reinterpret_cast<const uint4 *>(W + (size_t)o1 * I) : nullptr;
            for (int g = lane; g < n16; g += 32) {
                float4 x0 = __ldg(xv + g * 4);
                float4 x1 = __ldg(xv + g * 4 + 1);
                float4 x2 = __ldg(xv + g * 4 + 2);
                float4 x3 = __ldg(xv + g * 4 + 3);
                acc0 += dot16_s8_f32(__ldcs(w0v + g), x0, x1, x2, x3) * __ldcs(s0 + (g >> 1));
                if (has1) acc1 += dot16_s8_f32(__ldcs(w1v + g), x0, x1, x2, x3) * __ldcs(s1 + (g >> 1));
            }
        }
    } else if constexpr (MODE == 1) {
        const __nv_bfloat16 *W = (const __nv_bfloat16 *)W_raw;
        const __nv_bfloat16 *w0 = W + (size_t)o0 * I;
        const __nv_bfloat16 *w1 = has1 ? (W + (size_t)o1 * I) : nullptr;
        if ((I & 7) == 0) {
            int n8 = I >> 3;
            const uint4 *w0v = reinterpret_cast<const uint4 *>(w0);
            const uint4 *w1v = reinterpret_cast<const uint4 *>(w1);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = lane; i < n8; i += 32) {
                float4 x0 = __ldg(xv + i * 2);
                float4 x1 = __ldg(xv + i * 2 + 1);
                acc0 += dot8_bf16_f32(w0v[i], x0, x1);
                if (has1) acc1 += dot8_bf16_f32(w1v[i], x0, x1);
            }
        } else {
            for (int i = lane; i < I; i += 32) {
                float xv = __ldg(x + i);
                acc0 += __bfloat162float(w0[i]) * xv;
                if (has1) acc1 += __bfloat162float(w1[i]) * xv;
            }
        }
    } else {
        const float *W = (const float *)W_raw;
        const float *w0 = W + (size_t)o0 * I;
        const float *w1 = has1 ? (W + (size_t)o1 * I) : nullptr;
        if ((I & 3) == 0) {
            int n4 = I >> 2;
            const float4 *w0v = reinterpret_cast<const float4 *>(w0);
            const float4 *w1v = reinterpret_cast<const float4 *>(w1);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = lane; i < n4; i += 32) {
                float4 x0 = xv[i], a = w0v[i];
                acc0 += a.x * x0.x + a.y * x0.y + a.z * x0.z + a.w * x0.w;
                if (has1) {
                    float4 b = w1v[i];
                    acc1 += b.x * x0.x + b.y * x0.y + b.z * x0.z + b.w * x0.w;
                }
            }
        } else {
            for (int i = lane; i < I; i += 32) {
                float xv = x[i];
                acc0 += w0[i] * xv;
                if (has1) acc1 += w1[i] * xv;
            }
        }
    }
    acc0 = warp_sum(acc0);
    if (has1) acc1 = warp_sum(acc1);
    if (!lane) {
        if (logit_cap > 0.f) {
            acc0 = tanhf(acc0 / logit_cap) * logit_cap;
            if (has1) acc1 = tanhf(acc1 / logit_cap) * logit_cap;
        }
        y[o0] = acc0;
        if (has1) y[o1] = acc1;
    }
}

/* Large-O Q8_0 GEMV (4 rows/warp, uint2+__ldcs for I=2304 zero-tail, uint4+__ldcs otherwise). */
__global__ void gemv_q8_4row_kernel(const int8_t * __restrict__ W,
                                    const float * __restrict__ S_ptr,
                                    const float * __restrict__ x,
                                    float * __restrict__ y, int I, int O,
                                    float logit_cap) {
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int o0 = warp_id * 4;
    if (o0 >= O) return;
    int ng = I >> 5;
    const float4 *xv = reinterpret_cast<const float4 *>(x);
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    int full4 = (o0 + 3 < O);
    if (full4) {
        const float *s0 = S_ptr + (size_t)o0 * ng;
        const float *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
        if (((I >> 3) & 31) == 0 && ((I >> 4) & 31) != 0) {
            int n8 = I >> 3;
            const uint2 *w0 = reinterpret_cast<const uint2 *>(W + (size_t)o0 * I);
            const uint2 *w1 = w0 + n8, *w2 = w1 + n8, *w3 = w2 + n8;
            for (int g = lane; g < n8; g += 32) {
                float4 x0 = __ldg(xv + g * 2);
                float4 x1 = __ldg(xv + g * 2 + 1);
                int sg = g >> 2;
                acc0 += dot8_s8_f32(__ldcs(w0 + g), x0, x1) * __ldcs(s0 + sg);
                acc1 += dot8_s8_f32(__ldcs(w1 + g), x0, x1) * __ldcs(s1 + sg);
                acc2 += dot8_s8_f32(__ldcs(w2 + g), x0, x1) * __ldcs(s2 + sg);
                acc3 += dot8_s8_f32(__ldcs(w3 + g), x0, x1) * __ldcs(s3 + sg);
            }
        } else {
            int n16 = I >> 4;
            const uint4 *w0 = reinterpret_cast<const uint4 *>(W + (size_t)o0 * I);
            const uint4 *w1 = w0 + n16, *w2 = w1 + n16, *w3 = w2 + n16;
            for (int g = lane; g < n16; g += 32) {
                float4 x0 = __ldg(xv + g * 4);
                float4 x1 = __ldg(xv + g * 4 + 1);
                float4 x2 = __ldg(xv + g * 4 + 2);
                float4 x3 = __ldg(xv + g * 4 + 3);
                int sg = g >> 1;
                acc0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3) * __ldcs(s0 + sg);
                acc1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3) * __ldcs(s1 + sg);
                acc2 += dot16_s8_f32(__ldcs(w2 + g), x0, x1, x2, x3) * __ldcs(s2 + sg);
                acc3 += dot16_s8_f32(__ldcs(w3 + g), x0, x1, x2, x3) * __ldcs(s3 + sg);
            }
        }
        acc0 = warp_sum(acc0); acc1 = warp_sum(acc1);
        acc2 = warp_sum(acc2); acc3 = warp_sum(acc3);
        if (!lane) {
            if (logit_cap > 0.f) {
                acc0 = tanhf(acc0 / logit_cap) * logit_cap;
                acc1 = tanhf(acc1 / logit_cap) * logit_cap;
                acc2 = tanhf(acc2 / logit_cap) * logit_cap;
                acc3 = tanhf(acc3 / logit_cap) * logit_cap;
            }
            y[o0] = acc0; y[o0 + 1] = acc1; y[o0 + 2] = acc2; y[o0 + 3] = acc3;
        }
    } else {
        int n16 = I >> 4;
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
            if (!lane) y[o0 + r] = (logit_cap > 0.f) ? tanhf(a / logit_cap) * logit_cap : a;
        }
    }
}

/* Fused 6-projection attention S=1 kernel (q, k, v, r, ag, sink in ONE launch) */
struct Proj6 {
    const void *W[6];
    const float *S[6];
    const float *x[6];
    float *y[6];
    int O[6];
    int is_bf16[6];
    int is_q8[6];
    int blk_off[7];
};

/* Specialized Q8_0 6-projection S=1 kernel: 4 rows/warp, uint2+__ldcs for I=2304 (zero tail). */
__global__ void attn_proj6_s1_q8_kernel(Proj6 P, int I) {
    int b = blockIdx.x;
    int p = 0;
    while (p < 5 && b >= P.blk_off[p + 1]) p++;
    int local_b = b - P.blk_off[p];
    int warp_id = local_b * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int O = P.O[p];
    int o0 = warp_id * 4;
    if (o0 >= O) return;
    int ng = I >> 5;
    const int8_t *W = (const int8_t *)P.W[p];
    const float *S_ptr = P.S[p];
    const float4 *xv = reinterpret_cast<const float4 *>(P.x[p]);
    float *y = P.y[p];
    if (o0 + 3 < O) {
        const float *s0 = S_ptr + (size_t)o0 * ng;
        const float *s1 = s0 + ng, *s2 = s1 + ng, *s3 = s2 + ng;
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        if (((I >> 3) & 31) == 0 && ((I >> 4) & 31) != 0) {
            int n8 = I >> 3;
            const uint2 *w0 = reinterpret_cast<const uint2 *>(W + (size_t)o0 * I);
            const uint2 *w1 = w0 + n8, *w2 = w1 + n8, *w3 = w2 + n8;
            for (int g = lane; g < n8; g += 32) {
                float4 x0 = __ldg(xv + g * 2);
                float4 x1 = __ldg(xv + g * 2 + 1);
                int sg = g >> 2;
                acc0 += dot8_s8_f32(__ldcs(w0 + g), x0, x1) * __ldcs(s0 + sg);
                acc1 += dot8_s8_f32(__ldcs(w1 + g), x0, x1) * __ldcs(s1 + sg);
                acc2 += dot8_s8_f32(__ldcs(w2 + g), x0, x1) * __ldcs(s2 + sg);
                acc3 += dot8_s8_f32(__ldcs(w3 + g), x0, x1) * __ldcs(s3 + sg);
            }
        } else {
            int n16 = I >> 4;
            const uint4 *w0 = reinterpret_cast<const uint4 *>(W + (size_t)o0 * I);
            const uint4 *w1 = w0 + n16, *w2 = w1 + n16, *w3 = w2 + n16;
            for (int g = lane; g < n16; g += 32) {
                float4 x0 = __ldg(xv + g * 4), x1 = __ldg(xv + g * 4 + 1);
                float4 x2 = __ldg(xv + g * 4 + 2), x3 = __ldg(xv + g * 4 + 3);
                int sg = g >> 1;
                acc0 += dot16_s8_f32(__ldcs(w0 + g), x0, x1, x2, x3) * __ldcs(s0 + sg);
                acc1 += dot16_s8_f32(__ldcs(w1 + g), x0, x1, x2, x3) * __ldcs(s1 + sg);
                acc2 += dot16_s8_f32(__ldcs(w2 + g), x0, x1, x2, x3) * __ldcs(s2 + sg);
                acc3 += dot16_s8_f32(__ldcs(w3 + g), x0, x1, x2, x3) * __ldcs(s3 + sg);
            }
        }
        acc0 = warp_sum(acc0); acc1 = warp_sum(acc1);
        acc2 = warp_sum(acc2); acc3 = warp_sum(acc3);
        if (!lane) { y[o0] = acc0; y[o0 + 1] = acc1; y[o0 + 2] = acc2; y[o0 + 3] = acc3; }
    } else {
        int n16 = I >> 4;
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

__global__ void attn_proj6_s1_kernel(Proj6 P, int I) {
    int b = blockIdx.x;
    int p = 0;
    while (p < 5 && b >= P.blk_off[p + 1]) p++;
    int local_b = b - P.blk_off[p];
    int warp_id = local_b * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int O = P.O[p];
    int o0 = warp_id * 2;
    if (o0 >= O) return;
    int o1 = o0 + 1;
    int has1 = (o1 < O);
    const float *x = P.x[p];
    float *y = P.y[p];
    float acc0 = 0.f, acc1 = 0.f;

    if (P.is_q8[p]) {
        int n16 = I >> 4, ng = I >> 5;
        const int8_t *W = (const int8_t *)P.W[p];
        const uint4 *w0v = reinterpret_cast<const uint4 *>(W + (size_t)o0 * I);
        const uint4 *w1v = has1 ? reinterpret_cast<const uint4 *>(W + (size_t)o1 * I) : nullptr;
        const float *s0 = P.S[p] + (size_t)o0 * ng;
        const float *s1 = has1 ? (P.S[p] + (size_t)o1 * ng) : nullptr;
        const float4 *xv = reinterpret_cast<const float4 *>(x);
        for (int g = lane; g < n16; g += 32) {
            float4 x0 = __ldg(xv + g * 4);
            float4 x1 = __ldg(xv + g * 4 + 1);
            float4 x2 = __ldg(xv + g * 4 + 2);
            float4 x3 = __ldg(xv + g * 4 + 3);
            acc0 += dot16_s8_f32(w0v[g], x0, x1, x2, x3) * s0[g >> 1];
            if (has1) acc1 += dot16_s8_f32(w1v[g], x0, x1, x2, x3) * s1[g >> 1];
        }
    } else if (P.is_bf16[p]) {
        const __nv_bfloat16 *W = (const __nv_bfloat16 *)P.W[p];
        const __nv_bfloat16 *w0 = W + (size_t)o0 * I;
        const __nv_bfloat16 *w1 = has1 ? (W + (size_t)o1 * I) : nullptr;
        if ((I & 7) == 0) {
            int n8 = I >> 3;
            const uint4 *w0v = reinterpret_cast<const uint4 *>(w0);
            const uint4 *w1v = reinterpret_cast<const uint4 *>(w1);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = lane; i < n8; i += 32) {
                float4 x0 = xv[i * 2];
                float4 x1 = xv[i * 2 + 1];
                acc0 += dot8_bf16_f32(w0v[i], x0, x1);
                if (has1) acc1 += dot8_bf16_f32(w1v[i], x0, x1);
            }
        } else {
            for (int i = lane; i < I; i += 32) {
                float xv = x[i];
                acc0 += __bfloat162float(w0[i]) * xv;
                if (has1) acc1 += __bfloat162float(w1[i]) * xv;
            }
        }
    } else {
        const float *W = (const float *)P.W[p];
        const float *w0 = W + (size_t)o0 * I;
        const float *w1 = has1 ? (W + (size_t)o1 * I) : nullptr;
        if ((I & 3) == 0) {
            int n4 = I >> 2;
            const float4 *w0v = reinterpret_cast<const float4 *>(w0);
            const float4 *w1v = reinterpret_cast<const float4 *>(w1);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = lane; i < n4; i += 32) {
                float4 x0 = xv[i];
                float4 a = w0v[i];
                acc0 += a.x * x0.x + a.y * x0.y + a.z * x0.z + a.w * x0.w;
                if (has1) {
                    float4 b = w1v[i];
                    acc1 += b.x * x0.x + b.y * x0.y + b.z * x0.z + b.w * x0.w;
                }
            }
        } else {
            for (int i = lane; i < I; i += 32) {
                float xv = x[i];
                acc0 += w0[i] * xv;
                if (has1) acc1 += w1[i] * xv;
            }
        }
    }
    acc0 = warp_sum(acc0);
    if (has1) acc1 = warp_sum(acc1);
    if (!lane) {
        y[o0] = acc0;
        if (has1) y[o1] = acc1;
    }
}

/* Small-S (2..8) templated multi-row warp GEMMs: load weights ONCE across NS tokens with __ldcs.
 * 8 warps/block (256 threads), optional fused logit_cap to skip separate softcap launch. */
template<int NS>
__global__ void gemm_bf16_smalls_kernel(const __nv_bfloat16 * __restrict__ W,
                                        const float * __restrict__ x,
                                        float * __restrict__ y, int I, int O, float logit_cap) {
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= O) return;
    const __nv_bfloat16 *w = W + (size_t)o * I;
    float acc[NS];
    #pragma unroll
    for (int s = 0; s < NS; s++) acc[s] = 0.f;
    if ((I & 3) == 0) {
        int n4 = I >> 2;
        const uint2 *wv = reinterpret_cast<const uint2 *>(w);
        for (int g = lane; g < n4; g += 32) {
            uint2 wp = __ldcs(wv + g);
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wp.x));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wp.y));
            int k = g << 2;
            #pragma unroll
            for (int s = 0; s < NS; s++) {
                float4 xv = __ldg(reinterpret_cast<const float4 *>(x + (size_t)s * I + k));
                acc[s] += w0.x * xv.x + w0.y * xv.y + w1.x * xv.z + w1.y * xv.w;
            }
        }
    } else {
        for (int i = lane; i < I; i += 32) {
            float wv = __bfloat162float(w[i]);
            #pragma unroll
            for (int s = 0; s < NS; s++) acc[s] += wv * __ldg(x + (size_t)s * I + i);
        }
    }
    #pragma unroll
    for (int s = 0; s < NS; s++) {
        float v = warp_sum(acc[s]);
        if (!lane) y[(size_t)s * O + o] = (logit_cap > 0.f) ? tanhf(v / logit_cap) * logit_cap : v;
    }
}

template<int NS>
__global__ void gemm_f32_smalls_kernel(const float * __restrict__ W,
                                       const float * __restrict__ x,
                                       float * __restrict__ y, int I, int O, float logit_cap) {
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= O) return;
    const float *w = W + (size_t)o * I;
    float acc[NS];
    #pragma unroll
    for (int s = 0; s < NS; s++) acc[s] = 0.f;
    if ((I & 3) == 0) {
        int n4 = I >> 2;
        const float4 *wv = reinterpret_cast<const float4 *>(w);
        for (int g = lane; g < n4; g += 32) {
            float4 wp = __ldcs(wv + g);
            int k = g << 2;
            #pragma unroll
            for (int s = 0; s < NS; s++) {
                float4 xv = __ldg(reinterpret_cast<const float4 *>(x + (size_t)s * I + k));
                acc[s] += wp.x * xv.x + wp.y * xv.y + wp.z * xv.z + wp.w * xv.w;
            }
        }
    } else {
        for (int i = lane; i < I; i += 32) {
            float wp = __ldcs(w + i);
            #pragma unroll
            for (int s = 0; s < NS; s++) acc[s] += wp * __ldg(x + (size_t)s * I + i);
        }
    }
    #pragma unroll
    for (int s = 0; s < NS; s++) {
        float v = warp_sum(acc[s]);
        if (!lane) y[(size_t)s * O + o] = (logit_cap > 0.f) ? tanhf(v / logit_cap) * logit_cap : v;
    }
}

/* Small-S (2..8) templated multi-row warp Q8_0 GEMM: uint2+__ldcs for zero-tail I=2304, else uint4+__ldcs. */
template<int NS>
__global__ void gemm_q8_smalls_kernel(const int8_t * __restrict__ W,
                                      const float * __restrict__ S_ptr,
                                      const float * __restrict__ x,
                                      float * __restrict__ y, int I, int O, float logit_cap) {
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= O) return;
    int ng = I >> 5;
    const float *sr = S_ptr + (size_t)o * ng;
    float acc[NS];
    #pragma unroll
    for (int s = 0; s < NS; s++) acc[s] = 0.f;
    if (((I >> 3) & 31) == 0 && ((I >> 4) & 31) != 0) {
        int n8 = I >> 3;
        const uint2 *wv = reinterpret_cast<const uint2 *>(W + (size_t)o * I);
        for (int g = lane; g < n8; g += 32) {
            uint2 w = __ldcs(wv + g);
            float sc = __ldcs(sr + (g >> 2));
            int k = g << 3;
            #pragma unroll
            for (int s = 0; s < NS; s++) {
                const float4 *xs = reinterpret_cast<const float4 *>(x + (size_t)s * I + k);
                acc[s] += dot8_s8_f32(w, __ldg(xs), __ldg(xs + 1)) * sc;
            }
        }
    } else {
        int n16 = I >> 4;
        const uint4 *wv = reinterpret_cast<const uint4 *>(W + (size_t)o * I);
        for (int g = lane; g < n16; g += 32) {
            uint4 w = __ldcs(wv + g);
            float sc = __ldcs(sr + (g >> 1));
            int k = g << 4;
            #pragma unroll
            for (int s = 0; s < NS; s++) {
                const float4 *xs = reinterpret_cast<const float4 *>(x + (size_t)s * I + k);
                acc[s] += dot16_s8_f32(w, __ldg(xs), __ldg(xs + 1), __ldg(xs + 2), __ldg(xs + 3)) * sc;
            }
        }
    }
    #pragma unroll
    for (int s = 0; s < NS; s++) {
        float v = warp_sum(acc[s]);
        if (!lane) y[(size_t)s * O + o] = (logit_cap > 0.f) ? tanhf(v / logit_cap) * logit_cap : v;
    }
}

template<int NS>
static void dispatch_gemm_smalls_n(Ink2CudaWt W, const float *x, float *y, int I, int O, float logit_cap) {
    unsigned grid = (unsigned)((O + 7) / 8);
    if (W.is_q8)
        gemm_q8_smalls_kernel<NS><<<grid, 256, 0, g_st>>>((const int8_t *)W.d, W.s, x, y, I, O, logit_cap);
    else if (W.is_bf16)
        gemm_bf16_smalls_kernel<NS><<<grid, 256, 0, g_st>>>((const __nv_bfloat16 *)W.d, x, y, I, O, logit_cap);
    else
        gemm_f32_smalls_kernel<NS><<<grid, 256, 0, g_st>>>((const float *)W.d, x, y, I, O, logit_cap);
}

static void dispatch_gemm_smalls(Ink2CudaWt W, const float *x, float *y, int S, int I, int O, float logit_cap) {
    switch (S) {
    case 2: dispatch_gemm_smalls_n<2>(W, x, y, I, O, logit_cap); break;
    case 3: dispatch_gemm_smalls_n<3>(W, x, y, I, O, logit_cap); break;
    case 4: dispatch_gemm_smalls_n<4>(W, x, y, I, O, logit_cap); break;
    case 5: dispatch_gemm_smalls_n<5>(W, x, y, I, O, logit_cap); break;
    case 6: dispatch_gemm_smalls_n<6>(W, x, y, I, O, logit_cap); break;
    case 7: dispatch_gemm_smalls_n<7>(W, x, y, I, O, logit_cap); break;
    case 8: dispatch_gemm_smalls_n<8>(W, x, y, I, O, logit_cap); break;
    default: break;
    }
}

/* Shared-memory tiled FP32 GEMM (for F32 weights or INK2_F32_ACT=1 or < sm_80) */
__global__ void gemm_f32_tiled_kernel(const void * __restrict__ W, const float * __restrict__ S_ptr,
                                      int is_bf16, int is_q8,
                                      const float * __restrict__ x,
                                      float * __restrict__ y, int S, int I, int O) {
    constexpr int BM = 32, BN = 32, BK = 16;
    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BN][BK + 1];
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    int tx = threadIdx.x; /* 0..15 */
    int ty = threadIdx.y; /* 0..15 */
    /* Each thread computes a 2x2 sub-tile: (ty*2 + 0..1, tx*2 + 0..1) */
    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    int tid = ty * 16 + tx; /* 0..255 */
    int ng = I >> 5;

    for (int k0 = 0; k0 < I; k0 += BK) {
        /* 256 threads load 32x16 = 512 elements -> 2 loads each */
        for (int e = 0; e < 2; e++) {
            int idx = tid + e * 256;
            int r = idx >> 4, c = idx & 15;
            int gm = m0 + r, gk = k0 + c;
            sA[r][c] = (gm < S && gk < I) ? x[(size_t)gm * I + gk] : 0.f;
            int gn = n0 + r;
            float wv = 0.f;
            if (gn < O && gk < I) {
                if (is_q8)        wv = (float)((const int8_t *)W)[(size_t)gn * I + gk] * S_ptr[(size_t)gn * ng + (gk >> 5)];
                else if (is_bf16) wv = __bfloat162float(((const __nv_bfloat16 *)W)[(size_t)gn * I + gk]);
                else              wv = ((const float *)W)[(size_t)gn * I + gk];
            }
            sB[r][c] = wv;
        }
        __syncthreads();
        int r0 = ty * 2, c0 = tx * 2;
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a0 = sA[r0][k], a1 = sA[r0 + 1][k];
            float b0 = sB[c0][k], b1 = sB[c0 + 1][k];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }
    int r0 = m0 + ty * 2, c0 = n0 + tx * 2;
    if (r0 < S && c0 < O)         y[(size_t)r0 * O + c0]         = c00;
    if (r0 < S && c0 + 1 < O)     y[(size_t)r0 * O + c0 + 1]     = c01;
    if (r0 + 1 < S && c0 < O)     y[(size_t)(r0 + 1) * O + c0]   = c10;
    if (r0 + 1 < S && c0 + 1 < O) y[(size_t)(r0 + 1) * O + c0 + 1] = c11;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define INK2_HAS_BF16_WMMA 1

__device__ __forceinline__ void ink2_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void ink2_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ink2_ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
#endif

__device__ __forceinline__ uint32_t ink2_pack_bf162(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

/* Q8_0 Ampere PTX mma.sync.m16n8k16 GEMM (BM=128, BN=64, BK=64, 256 threads, XOR-swizzled smem,
 * direct register epilogue). 2x less Q8 weight traffic & dequant vs BM=64 WMMA, 24 KB smem. */
__global__ void __launch_bounds__(256, 2)
gemm_q8_mma_kernel(const int8_t * __restrict__ W,
                   const float * __restrict__ S_ptr,
                   const __nv_bfloat16 * __restrict__ xh,
                   float * __restrict__ y, int S, int I, int O) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 128, BN = 64, BK = 64;
    __shared__ __nv_bfloat16 sA[BM][BK];
    __shared__ __nv_bfloat16 sB[BN][BK];

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x; /* 0..255 (8 warps) */
    const int wid = tid >> 5;    /* 0..7 -> 4 M-warps x 2 N-warps (32x32 each) */
    const int lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = (wid >> 1) * 32;
    const int wn = (wid & 1) * 32;

    float c[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int nj = 0; nj < 4; nj++) {
            c[mi][nj][0] = 0.f; c[mi][nj][1] = 0.f;
            c[mi][nj][2] = 0.f; c[mi][nj][3] = 0.f;
        }

    const int full_m = (m0 + BM <= S);
    const int full_n = (n0 + BN <= O);
    const int ng = I >> 5;
    const int br = tid >> 2, bc16 = (tid & 3) << 4, gn = n0 + br;
    const int b_c8_0 = (tid & 3) * 2;
    const int b_c8_1 = b_c8_0 + 1;

    auto load_k = [&](int k0, uint4 va_out[4], uint4 &qw_out, float &sc_out) {
        const int full_k = (k0 + BK <= I);
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int q = tid + u * 256, r = q >> 3, c8 = q & 7;
            va_out[u] = ((full_m || m0 + r < S) && (full_k || k0 + (c8 << 3) < I))
                ? *reinterpret_cast<const uint4 *>(xh + (size_t)(m0 + r) * I + k0 + (c8 << 3))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if ((full_n || gn < O) && (full_k || k0 + bc16 < I)) {
            qw_out = *reinterpret_cast<const uint4 *>(W + (size_t)gn * I + k0 + bc16);
            sc_out = S_ptr[(size_t)gn * ng + ((k0 + bc16) >> 5)];
        } else {
            qw_out = make_uint4(0u, 0u, 0u, 0u);
            sc_out = 0.f;
        }
    };

    auto pack8_s8 = [](uint32_t w0, uint32_t w1, float sc) -> uint4 {
        uint4 out;
        out.x = ink2_pack_bf162((float)(int8_t)(w0 & 0xFF) * sc, (float)(int8_t)((w0 >> 8) & 0xFF) * sc);
        out.y = ink2_pack_bf162((float)(int8_t)((w0 >> 16) & 0xFF) * sc, (float)(int8_t)((w0 >> 24) & 0xFF) * sc);
        out.z = ink2_pack_bf162((float)(int8_t)(w1 & 0xFF) * sc, (float)(int8_t)((w1 >> 8) & 0xFF) * sc);
        out.w = ink2_pack_bf162((float)(int8_t)((w1 >> 16) & 0xFF) * sc, (float)(int8_t)((w1 >> 24) & 0xFF) * sc);
        return out;
    };

    const int a_r_off = lane & 15;
    const int a_c8_off = lane >> 4;
    const int b_r_off = ((lane >> 4) << 3) + (lane & 7);
    const int b_c8_off = (lane >> 3) & 1;

    uint4 va_cur[4], qw_cur;
    float sc_cur = 0.f;
    if (I > 0) load_k(0, va_cur, qw_cur, sc_cur);
    for (int k0 = 0; k0 < I; k0 += BK) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int q = tid + u * 256, r = q >> 3, c8 = q & 7;
            *reinterpret_cast<uint4 *>(&sA[r][(c8 ^ (r & 7)) << 3]) = va_cur[u];
        }
        *reinterpret_cast<uint4 *>(&sB[br][(b_c8_0 ^ (br & 7)) << 3]) = pack8_s8(qw_cur.x, qw_cur.y, sc_cur);
        *reinterpret_cast<uint4 *>(&sB[br][(b_c8_1 ^ (br & 7)) << 3]) = pack8_s8(qw_cur.z, qw_cur.w, sc_cur);
        __syncthreads();

        uint4 va_nxt[4], qw_nxt;
        float sc_nxt = 0.f;
        if (k0 + BK < I) load_k(k0 + BK, va_nxt, qw_nxt, sc_nxt);

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
            int ar0 = wm + a_r_off;
            int ar1 = wm + 16 + a_r_off;
            int ac8 = (kk >> 3) + a_c8_off;
            ink2_ldmatrix_x4(a00, a01, a02, a03, &sA[ar0][(ac8 ^ (ar0 & 7)) << 3]);
            ink2_ldmatrix_x4(a10, a11, a12, a13, &sA[ar1][(ac8 ^ (ar1 & 7)) << 3]);
            #pragma unroll
            for (int j2 = 0; j2 < 2; j2++) {
                uint32_t b0, b1, b2, b3;
                int br_ld = wn + j2 * 16 + b_r_off;
                int bc8 = (kk >> 3) + b_c8_off;
                ink2_ldmatrix_x4(b0, b1, b2, b3, &sB[br_ld][(bc8 ^ (br_ld & 7)) << 3]);
                int n_a = j2 * 2, n_b = j2 * 2 + 1;
                ink2_mma_m16n8k16_bf16(c[0][n_a][0], c[0][n_a][1], c[0][n_a][2], c[0][n_a][3],
                                       a00, a01, a02, a03, b0, b1,
                                       c[0][n_a][0], c[0][n_a][1], c[0][n_a][2], c[0][n_a][3]);
                ink2_mma_m16n8k16_bf16(c[0][n_b][0], c[0][n_b][1], c[0][n_b][2], c[0][n_b][3],
                                       a00, a01, a02, a03, b2, b3,
                                       c[0][n_b][0], c[0][n_b][1], c[0][n_b][2], c[0][n_b][3]);
                ink2_mma_m16n8k16_bf16(c[1][n_a][0], c[1][n_a][1], c[1][n_a][2], c[1][n_a][3],
                                       a10, a11, a12, a13, b0, b1,
                                       c[1][n_a][0], c[1][n_a][1], c[1][n_a][2], c[1][n_a][3]);
                ink2_mma_m16n8k16_bf16(c[1][n_b][0], c[1][n_b][1], c[1][n_b][2], c[1][n_b][3],
                                       a10, a11, a12, a13, b2, b3,
                                       c[1][n_b][0], c[1][n_b][1], c[1][n_b][2], c[1][n_b][3]);
            }
        }
        __syncthreads();
        if (k0 + BK < I) {
            va_cur[0] = va_nxt[0]; va_cur[1] = va_nxt[1];
            va_cur[2] = va_nxt[2]; va_cur[3] = va_nxt[3];
            qw_cur = qw_nxt; sc_cur = sc_nxt;
        }
    }

    /* Direct register epilogue (zero smem) */
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        int r0 = m0 + wm + mi * 16 + g;
        int r1 = r0 + 8;
        if (r0 < S) {
            float *y0 = y + (size_t)r0 * O;
            #pragma unroll
            for (int nj = 0; nj < 4; nj++) {
                int col = n0 + wn + nj * 8 + (t << 1);
                if (col + 1 < O) {
                    if ((O & 1) == 0) *reinterpret_cast<float2 *>(y0 + col) = make_float2(c[mi][nj][0], c[mi][nj][1]);
                    else { y0[col] = c[mi][nj][0]; y0[col + 1] = c[mi][nj][1]; }
                } else if (col < O) {
                    y0[col] = c[mi][nj][0];
                }
            }
        }
        if (r1 < S) {
            float *y1 = y + (size_t)r1 * O;
            #pragma unroll
            for (int nj = 0; nj < 4; nj++) {
                int col = n0 + wn + nj * 8 + (t << 1);
                if (col + 1 < O) {
                    if ((O & 1) == 0) *reinterpret_cast<float2 *>(y1 + col) = make_float2(c[mi][nj][2], c[mi][nj][3]);
                    else { y1[col] = c[mi][nj][2]; y1[col + 1] = c[mi][nj][3]; }
                } else if (col < O) {
                    y1[col] = c[mi][nj][2];
                }
            }
        }
    }
#else
    (void)W; (void)S_ptr; (void)xh; (void)y; (void)S; (void)I; (void)O;
#endif
}

/* Q8_0 (group-32 int8 + f32 scale) WMMA Tensor Core GEMM: y[S,O] = xh[S,I] @ dequant(W)[O,I]^T
 * (sm_80+, 128 threads, 64x64x64 tile, I % 32 == 0). Dequantizes int8->bf16 into smem on the fly. */
__global__ void gemm_q8_tc_kernel(const int8_t * __restrict__ W,
                                  const float * __restrict__ S_ptr,
                                  const __nv_bfloat16 * __restrict__ xh,
                                  float * __restrict__ y, int S, int I, int O) {
#if defined(INK2_HAS_BF16_WMMA)
    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    __shared__ union {
        struct {
            __nv_bfloat16 sA[BM][LD];
            __nv_bfloat16 sB[BN][LD];
        } ab;
        float sC[BM][BN];
    } smem;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x; /* 0..255 */
    const int wid = tid >> 5;    /* 0..7 -> 4 M-warps x 2 N-warps (16x32 each) */
    const int wm = (wid >> 1) * 16;
    const int wn = (wid & 1) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.f);
    wmma::fill_fragment(acc1, 0.f);

    const int full_m = (m0 + BM <= S);
    const int full_n = (n0 + BN <= O);
    const int ng = I >> 5;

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

/* BF16 WMMA Tensor Core GEMM: y[S,O] = xh[S,I] @ W[O,I]^T (sm_80+, 128 threads, 64x64x32 tile) */
__global__ void gemm_bf16_tc_kernel(const __nv_bfloat16 * __restrict__ W,
                                    const __nv_bfloat16 * __restrict__ xh,
                                    float * __restrict__ y, int S, int I, int O) {
#if defined(INK2_HAS_BF16_WMMA)
    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    __shared__ union {
        struct {
            __nv_bfloat16 sA[BM][LD];
            __nv_bfloat16 sB[BN][LD];
        } ab;
        float sC[BM][BN];
    } smem;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 */
    const int wm = (wid >> 1) * 32;
    const int wn = (wid & 1) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            wmma::fill_fragment(acc[i][j], 0.f);

    const int aligned8 = ((I & 7) == 0);
    const int full_m = (m0 + BM <= S);
    const int full_n = (n0 + BN <= O);
    const __nv_bfloat16 z_bf16 = __float2bfloat16_rn(0.f);

    for (int k0 = 0; k0 < I; k0 += BK) {
        const int full_k = (k0 + BK <= I);
        /* 128 threads load 64x32 = 2048 bf16 = 256 uint4s -> 2 uint4s per thread */
        if (aligned8 && full_k) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                int q = tid + e * 128; /* 0..255 */
                int r = q >> 2;        /* 0..63 */
                int c8 = (q & 3) << 3; /* 0,8,16,24 */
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
                int idx = tid + e * 128; /* 0..2047 */
                int r = idx >> 5;
                int c = idx & 31;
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
                wmma::store_matrix_sync(&smem.sC[wm + i * 16][wn + j * 16],
                                        acc[i][j], BN, wmma::mem_row_major);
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

__global__ void logit_softcap_kernel(float * __restrict__ lo, size_t n, float cap) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) lo[i] = tanhf(lo[i] / cap) * cap;
}

/* ---------------- attention prep, online-softmax SDPA, KV commit ---------------- */
__global__ void attn_prep_kernel(float * __restrict__ q, float * __restrict__ k,
                                 float * __restrict__ vv, float * __restrict__ rr,
                                 __nv_bfloat16 * __restrict__ k_bf16, __nv_bfloat16 * __restrict__ v_bf16,
                                 const float * __restrict__ q_clip, const float * __restrict__ r_clip,
                                 int S, int H, int KV, int hd, int dr,
                                 float qk_clip, float rel_clip, float eps, int kv_bf16) {
    int s = blockIdx.y;
    int item = blockIdx.x;
    int lane = threadIdx.x; /* 32 threads (1 warp) */
    int qdim = H * hd, kvdim = KV * hd;

    if (item < H) {
        /* l2clip q[s, h, 0..hd) with scale q_clip[h, 0..hd) */
        int h = item;
        float *qv = q + (size_t)s * qdim + h * hd;
        const float *qs = q_clip + (size_t)h * hd;
        float ss = 0.f;
        for (int d = lane; d < hd; d += 32) {
            float v = qv[d] * qs[d];
            qv[d] = v;
            ss += v * v;
        }
        ss = warp_all_sum(ss);
        float f = qk_clip / (sqrtf(ss) + 1e-6f);
        if (f < 1.f) {
            for (int d = lane; d < hd; d += 32) qv[d] *= f;
        }
        /* l2clip rr[s, h, 0..dr) with scale r_clip[h, 0..dr) */
        float *rv = rr + (size_t)s * H * dr + h * dr;
        const float *rs = r_clip + (size_t)h * dr;
        float rss = 0.f;
        for (int d = lane; d < dr; d += 32) {
            float v = rv[d] * rs[d];
            rv[d] = v;
            rss += v * v;
        }
        rss = warp_all_sum(rss);
        float rf = rel_clip / (sqrtf(rss) + 1e-6f);
        if (rf < 1.f) {
            for (int d = lane; d < dr; d += 32) rv[d] *= rf;
        }
    } else if (item < H + KV) {
        /* l2clip k[s, g, 0..hd) without scale, and unorm v[s, g, 0..hd) */
        int g = item - H;
        float *kv = k + (size_t)s * kvdim + g * hd;
        float *vvp = vv + (size_t)s * kvdim + g * hd;
        float kss = 0.f, vss = 0.f;
        for (int d = lane; d < hd; d += 32) {
            float kv0 = kv[d], vv0 = vvp[d];
            kss += kv0 * kv0;
            vss += vv0 * vv0;
        }
        kss = warp_all_sum(kss);
        vss = warp_all_sum(vss);
        float kf = qk_clip / (sqrtf(kss) + 1e-6f);
        if (kf > 1.f) kf = 1.f;
        float vinv = rsqrtf(vss / (float)hd + eps);
        __nv_bfloat16 *kb = kv_bf16 ? (k_bf16 + (size_t)s * kvdim + g * hd) : nullptr;
        __nv_bfloat16 *vb = kv_bf16 ? (v_bf16 + (size_t)s * kvdim + g * hd) : nullptr;
        for (int d = lane; d < hd; d += 32) {
            float kn = kv[d] * kf;
            float vn = vvp[d] * vinv;
            kv[d] = kn;
            vvp[d] = vn;
            if (kv_bf16) {
                kb[d] = __float2bfloat16_rn(kn);
                vb[d] = __float2bfloat16_rn(vn);
            }
        }
    }
}

/* S=1 fused attention prep + direct KV cache commit: writes normalized K and V
 * straight to K_cache/V_cache at slot = local ? (*d_pos % stride) : *d_pos,
 * eliminating separate kv_commit_s1_kernel launches and S=1 k_cur/v_cur branches.
 * Safe whenever !local || stride >= window (overwrites strictly expired slot pos0 - stride). */
template<int KV_BF16>
__global__ void attn_prep_commit_s1_kernel(float * __restrict__ q, const float * __restrict__ k,
                                           const float * __restrict__ vv, float * __restrict__ rr,
                                           void * __restrict__ K_cache, void * __restrict__ V_cache,
                                           const float * __restrict__ q_clip, const float * __restrict__ r_clip,
                                           const int * __restrict__ d_pos,
                                           int H, int KV, int hd, int dr,
                                           int stride, int local,
                                           float qk_clip, float rel_clip, float eps) {
    int item = blockIdx.x;
    int lane = threadIdx.x; /* 32 threads (1 warp) */

    if (item < H) {
        int h = item;
        float *qv = q + (size_t)h * hd;
        const float *qs = q_clip + (size_t)h * hd;
        float ss = 0.f;
        for (int d = lane; d < hd; d += 32) {
            float v = qv[d] * qs[d];
            qv[d] = v;
            ss += v * v;
        }
        ss = warp_all_sum(ss);
        float f = qk_clip / (sqrtf(ss) + 1e-6f);
        if (f < 1.f) {
            for (int d = lane; d < hd; d += 32) qv[d] *= f;
        }
        float *rv = rr + (size_t)h * dr;
        const float *rs = r_clip + (size_t)h * dr;
        float rss = 0.f;
        for (int d = lane; d < dr; d += 32) {
            float v = rv[d] * rs[d];
            rv[d] = v;
            rss += v * v;
        }
        rss = warp_all_sum(rss);
        float rf = rel_clip / (sqrtf(rss) + 1e-6f);
        if (rf < 1.f) {
            for (int d = lane; d < dr; d += 32) rv[d] *= rf;
        }
    } else if (item < H + KV) {
        int g = item - H;
        const float *kv = k + (size_t)g * hd;
        const float *vvp = vv + (size_t)g * hd;
        float kss = 0.f, vss = 0.f;
        for (int d = lane; d < hd; d += 32) {
            float kv0 = kv[d], vv0 = vvp[d];
            kss += kv0 * kv0;
            vss += vv0 * vv0;
        }
        kss = warp_all_sum(kss);
        vss = warp_all_sum(vss);
        float kf = qk_clip / (sqrtf(kss) + 1e-6f);
        if (kf > 1.f) kf = 1.f;
        float vinv = rsqrtf(vss / (float)hd + eps);
        int t = *d_pos;
        int slot = local ? (t % stride) : t;
        size_t dst_base = ((size_t)g * stride + slot) * hd;
        if constexpr (KV_BF16) {
            __nv_bfloat16 *Kd = (__nv_bfloat16 *)K_cache + dst_base;
            __nv_bfloat16 *Vd = (__nv_bfloat16 *)V_cache + dst_base;
            for (int d = lane; d < hd; d += 32) {
                Kd[d] = __float2bfloat16_rn(kv[d] * kf);
                Vd[d] = __float2bfloat16_rn(vvp[d] * vinv);
            }
        } else {
            float *Kd = (float *)K_cache + dst_base;
            float *Vd = (float *)V_cache + dst_base;
            for (int d = lane; d < hd; d += 32) {
                Kd[d] = kv[d] * kf;
                Vd[d] = vvp[d] * vinv;
            }
        }
    }
}

/* Online-softmax multi-warp SDPA kernel:
 * grid = (H, S), block = 128 (4 warps). Works for any hd <= 256 and any context length.
 * Reads t < tb from KV cache, t >= tb from current chunk's k/v, computes learned
 * relative bias via smem_rl (when ext <= 2048) or direct dot, includes sink logit
 * and global log-length scaling tau, and applies sigmoid(gt) output gate. */
/* ---------------- shared SDPA device helpers ---------------- */
__device__ __forceinline__ float sdpa_tau(int local, int qpos, double log_floor, float log_alpha) {
    if (!local && log_floor > 0.0) {
        double en = (double)(qpos + 1) / log_floor;
        if (en > 1.0) return 1.f + log_alpha * (float)log(en);
    }
    return 1.f;
}

__device__ __forceinline__ void sdpa_load_q_regs(const float * __restrict__ qv,
                                                 float qr[8], float orv[8],
                                                 int hd, int lane, int vec4, int R) {
    if (vec4) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            int d = (lane + r * 32) * 4;
            if (r < R && d < hd) {
                float4 q4 = *reinterpret_cast<const float4 *>(qv + d);
                qr[r * 4 + 0] = q4.x; qr[r * 4 + 1] = q4.y; qr[r * 4 + 2] = q4.z; qr[r * 4 + 3] = q4.w;
            } else {
                qr[r * 4 + 0] = qr[r * 4 + 1] = qr[r * 4 + 2] = qr[r * 4 + 3] = 0.f;
            }
            orv[r * 4 + 0] = orv[r * 4 + 1] = orv[r * 4 + 2] = orv[r * 4 + 3] = 0.f;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int d = lane + r * 32;
            qr[r] = (r < R && d < hd) ? qv[d] : 0.f;
            orv[r] = 0.f;
        }
    }
}

template<int KV_BF16>
__device__ __forceinline__ float sdpa_kv_dot_load(const void *kp_raw, const void *vp_raw,
                                                  const float qr[8], float vr[8],
                                                  int hd, int lane, int vec4, int R) {
    float dp = 0.f;
    if (vec4) {
        if constexpr (KV_BF16) {
            const __nv_bfloat16 *kp = (const __nv_bfloat16 *)kp_raw;
            const __nv_bfloat16 *vp = (const __nv_bfloat16 *)vp_raw;
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                int d = (lane + r * 32) * 4;
                if (r < R && d < hd) {
                    uint2 ku = *reinterpret_cast<const uint2 *>(kp + d);
                    uint2 vu = *reinterpret_cast<const uint2 *>(vp + d);
                    __nv_bfloat162 k0, k1, v0, v1;
                    memcpy(&k0, &ku.x, 4); memcpy(&k1, &ku.y, 4);
                    memcpy(&v0, &vu.x, 4); memcpy(&v1, &vu.y, 4);
                    float2 kf0 = __bfloat1622float2(k0), kf1 = __bfloat1622float2(k1);
                    float2 vf0 = __bfloat1622float2(v0), vf1 = __bfloat1622float2(v1);
                    dp += qr[r * 4 + 0] * kf0.x + qr[r * 4 + 1] * kf0.y
                        + qr[r * 4 + 2] * kf1.x + qr[r * 4 + 3] * kf1.y;
                    vr[r * 4 + 0] = vf0.x; vr[r * 4 + 1] = vf0.y;
                    vr[r * 4 + 2] = vf1.x; vr[r * 4 + 3] = vf1.y;
                } else {
                    vr[r * 4 + 0] = vr[r * 4 + 1] = vr[r * 4 + 2] = vr[r * 4 + 3] = 0.f;
                }
            }
        } else {
            const float *kp = (const float *)kp_raw;
            const float *vp = (const float *)vp_raw;
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                int d = (lane + r * 32) * 4;
                if (r < R && d < hd) {
                    float4 k4 = *reinterpret_cast<const float4 *>(kp + d);
                    float4 v4 = *reinterpret_cast<const float4 *>(vp + d);
                    dp += qr[r * 4 + 0] * k4.x + qr[r * 4 + 1] * k4.y
                        + qr[r * 4 + 2] * k4.z + qr[r * 4 + 3] * k4.w;
                    vr[r * 4 + 0] = v4.x; vr[r * 4 + 1] = v4.y;
                    vr[r * 4 + 2] = v4.z; vr[r * 4 + 3] = v4.w;
                } else {
                    vr[r * 4 + 0] = vr[r * 4 + 1] = vr[r * 4 + 2] = vr[r * 4 + 3] = 0.f;
                }
            }
        }
    } else {
        if constexpr (KV_BF16) {
            const __nv_bfloat16 *kp = (const __nv_bfloat16 *)kp_raw;
            const __nv_bfloat16 *vp = (const __nv_bfloat16 *)vp_raw;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int d = lane + r * 32;
                if (r < R && d < hd) {
                    dp += qr[r] * __bfloat162float(kp[d]);
                    vr[r] = __bfloat162float(vp[d]);
                } else {
                    vr[r] = 0.f;
                }
            }
        } else {
            const float *kp = (const float *)kp_raw;
            const float *vp = (const float *)vp_raw;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int d = lane + r * 32;
                if (r < R && d < hd) {
                    dp += qr[r] * kp[d];
                    vr[r] = vp[d];
                } else {
                    vr[r] = 0.f;
                }
            }
        }
    }
    return warp_all_sum(dp);
}

__device__ __forceinline__ void sdpa_online_update(float lg, float &mw, float &lw,
                                                   float orv[8], const float vr[8],
                                                   int vec4, int R) {
    float m_new = fmaxf(mw, lg);
    float alpha = (lw > 0.f) ? expf(mw - m_new) : 0.f;
    float p = expf(lg - m_new);
    lw = lw * alpha + p;
    if (vec4) {
        #pragma unroll
        for (int r = 0; r < 8; r++) orv[r] = orv[r] * alpha + p * vr[r];
    } else {
        #pragma unroll
        for (int r = 0; r < 8; r++) if (r < R) orv[r] = orv[r] * alpha + p * vr[r];
    }
    mw = m_new;
}

__device__ __forceinline__ void sdpa_store_warp_smem(float s_o_row[256], const float orv[8],
                                                     int hd, int lane, int vec4, int R) {
    if (vec4) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            int d = (lane + r * 32) * 4;
            if (r < R && d < hd) {
                s_o_row[d + 0] = orv[r * 4 + 0]; s_o_row[d + 1] = orv[r * 4 + 1];
                s_o_row[d + 2] = orv[r * 4 + 2]; s_o_row[d + 3] = orv[r * 4 + 3];
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int d = lane + r * 32;
            if (r < R && d < hd) s_o_row[d] = orv[r];
        }
    }
}

template<int KV_BF16>
__global__ void sdpa_kernel(const float * __restrict__ q,
                            const void * __restrict__ k_cur, const void * __restrict__ v_cur,
                            const void * __restrict__ K_cache, const void * __restrict__ V_cache,
                            const float * __restrict__ rr, const float * __restrict__ relp,
                            const float * __restrict__ sk, const float * __restrict__ gt,
                            float * __restrict__ ctx,
                            int S, int pos0, int H, int KV, int hd, int dr, int ext,
                            int stride, int local, int window,
                            double log_floor, float log_alpha) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 */
    const int lane = tid & 31;

    const int group = H / KV;
    const int g = h / group;
    const int qdim = H * hd;
    const int kvdim = KV * hd;
    const int qpos = pos0 + s;
    const int t0 = (local && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
    const int tb = pos0 > t0 ? pos0 : t0;
    const int n = qpos - t0 + 1;
    const int n_rel = n < ext ? n : ext;

    const float tau = sdpa_tau(local, qpos, log_floor, log_alpha);
    const float scale = rsqrtf((float)hd);

    /* Cache rv[dr] and precompute rel_logits[0..n_rel) in shared memory (up to 1024) */
    __shared__ float s_rv[64];
    __shared__ float s_rl[1024];
    const float *rv = rr + ((size_t)s * H + h) * dr;
    if (tid < dr && tid < 64) s_rv[tid] = rv[tid];
    __syncthreads();

    const int use_srl = (ext <= 1024 && dr <= 64);
    if (use_srl) {
        for (int e = tid; e < n_rel; e += 128) {
            float acc = 0.f;
            for (int d = 0; d < dr; d++) acc += s_rv[d] * relp[(size_t)d * ext + e];
            s_rl[e] = acc;
        }
        __syncthreads();
    }

    const float *qv = q + (size_t)s * qdim + h * hd;
    float qr[8], orv[8];
    const int vec4 = ((hd & 3) == 0 && (hd >> 2) <= 64);
    const int R = vec4 ? ((hd + 127) >> 7) : ((hd + 31) >> 5);
    sdpa_load_q_regs(qv, qr, orv, hd, lane, vec4, R);

    float mw = -1e30f;
    float lw = 0.f;
    const size_t elem_sz = KV_BF16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const char *Kh = (const char *)K_cache + (size_t)g * stride * hd * elem_sz;
    const char *Vh = (const char *)V_cache + (size_t)g * stride * hd * elem_sz;
    const char *Kb = (const char *)k_cur + (size_t)g * hd * elem_sz;
    const char *Vb = (const char *)v_cur + (size_t)g * hd * elem_sz;

    for (int t = t0 + wid; t <= qpos; t += 4) {
        const int dist = qpos - t;
        const size_t slot = (size_t)(local ? (t % stride) : t);
        const void *kp = (t < tb) ? (const void *)(Kh + slot * hd * elem_sz)
                                  : (const void *)(Kb + (size_t)(t - pos0) * kvdim * elem_sz);
        const void *vp = (t < tb) ? (const void *)(Vh + slot * hd * elem_sz)
                                  : (const void *)(Vb + (size_t)(t - pos0) * kvdim * elem_sz);
        float vr[8];
        float dp = sdpa_kv_dot_load<KV_BF16>(kp, vp, qr, vr, hd, lane, vec4, R);

        float rel = 0.f;
        if (dist < ext) {
            if (use_srl) {
                rel = s_rl[dist];
            } else {
                for (int d = 0; d < dr; d++) rel += rv[d] * relp[(size_t)d * ext + dist];
            }
        }
        sdpa_online_update(tau * (dp * scale + rel), mw, lw, orv, vr, vec4, R);
    }

    /* Merge 4 warps + sink_h in shared memory */
    __shared__ float s_m[4], s_l[4], s_o[4][256];
    if (!lane) { s_m[wid] = mw; s_l[wid] = lw; }
    sdpa_store_warp_smem(s_o[wid], orv, hd, lane, vec4, R);
    __syncthreads();

    if (wid == 0) {
        float sink_h = sk[(size_t)s * H + h];
        float m_all = sink_h;
        for (int w = 0; w < 4; w++) if (s_l[w] > 0.f) m_all = fmaxf(m_all, s_m[w]);
        float den = expf(sink_h - m_all);
        float cw[4];
        for (int w = 0; w < 4; w++) {
            cw[w] = (s_l[w] > 0.f) ? expf(s_m[w] - m_all) : 0.f;
            den += s_l[w] * cw[w];
        }
        float invd = 1.f / den;
        float *cx = ctx + (size_t)s * qdim + h * hd;
        const float *gr = gt + (size_t)s * qdim + h * hd;
        for (int d = lane; d < hd; d += 32) {
            float sum = s_o[0][d] * cw[0] + s_o[1][d] * cw[1]
                      + s_o[2][d] * cw[2] + s_o[3][d] * cw[3];
            cx[d] = (sum * invd) * ink2_sigmoid(gr[d]);
        }
    }
}

/* Pure-CUDA WMMA BF16 FlashAttention-2 prefill kernel (sm_80+, hd == 128, dr <= 32).
 * grid = (H, ceil(S / 32)), block = 128 (4 warps). Br = 32, Bc = 64, HD = 128.
 * Handles causal mask, sliding window, learned relative-position bias, global log-length
 * scaling tau, per-head sink logit, and sigmoid output gate. */
template<int KV_BF16>
__global__ void sdpa_tc_kernel(const float * __restrict__ q,
                               const void * __restrict__ k_cur, const void * __restrict__ v_cur,
                               const void * __restrict__ K_cache, const void * __restrict__ V_cache,
                               const float * __restrict__ rr, const float * __restrict__ relp,
                               const float * __restrict__ sk, const float * __restrict__ gt,
                               float * __restrict__ ctx,
                               int S, int pos0, int H, int KV, int dr, int ext,
                               int stride, int local, int window,
                               double log_floor, float log_alpha) {
#if defined(INK2_HAS_BF16_WMMA)
    constexpr int Br = 32, Bc = 64, HD = 128;
    constexpr int LD_Q = 136, LD_KV = 136, LD_P = 72;

    const int h = blockIdx.x;
    const int s_base = blockIdx.y * Br;
    if (s_base >= S) return;

    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 */
    const int lane = tid & 31;

    const int group = H / KV;
    const int g = h / group;
    const int qdim = H * HD;
    const int kvdim = KV * HD;
    const float scale = rsqrtf((float)HD);

    __shared__ __nv_bfloat16 sQ[Br][LD_Q];
    __shared__ union {
        __nv_bfloat16 sKV[Bc][LD_KV];
        float         sO_tmp[Br][HD];
        float         sRel[32][96];
    } kv_o;
    __shared__ union {
        float         sS[Br][Bc];
        __nv_bfloat16 sP[Br][LD_P];
    } sp;
    __shared__ float s_rv[Br][32];
    __shared__ float s_tau[Br];
    __shared__ float s_alpha[Br];
    __shared__ float s_m[Br];
    __shared__ float s_l[Br];
    __shared__ int s_need_rescale;

    /* Load Q[Br, 128] -> BF16 in sQ (128 threads * 4 uint4s = 512 chunks of 8 = 4096 elems) */
    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int qidx = tid + u * 128; /* 0..511 */
        int r = qidx >> 4;        /* 0..31 */
        int c = (qidx & 15) << 3; /* 0,8,..,120 */
        if (s_base + r < S) {
            const float *qp = q + (size_t)(s_base + r) * qdim + h * HD + c;
            float4 a = *reinterpret_cast<const float4 *>(qp);
            float4 b = *reinterpret_cast<const float4 *>(qp + 4);
            __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y);
            __nv_bfloat162 h1 = __floats2bfloat162_rn(a.z, a.w);
            __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y);
            __nv_bfloat162 h3 = __floats2bfloat162_rn(b.z, b.w);
            uint4 pack;
            memcpy(&pack.x, &h0, 4); memcpy(&pack.y, &h1, 4);
            memcpy(&pack.z, &h2, 4); memcpy(&pack.w, &h3, 4);
            *reinterpret_cast<uint4 *>(&sQ[r][c]) = pack;
        } else {
            *reinterpret_cast<uint4 *>(&sQ[r][c]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    /* Load rv[Br, dr] and precompute tau[Br] */
    for (int idx = tid; idx < Br * dr; idx += 128) {
        int r = idx / dr;
        int d = idx % dr;
        s_rv[r][d] = (s_base + r < S) ? rr[((size_t)(s_base + r) * H + h) * dr + d] : 0.f;
    }
    if (tid < Br) {
        int s = s_base + tid;
        s_tau[tid] = (s < S) ? sdpa_tau(local, pos0 + s, log_floor, log_alpha) : 1.f;
    }
    if (tid == 0) s_need_rescale = 0;
    __syncthreads();

    /* Per-warp O accumulators: 2x2 warp grid over [32, 128] -> each warp owns [16, 64] = 4 frags */
    const int wm = (wid >> 1) * 16;  /* 0 or 16 */
    const int wn_s = (wid & 1) * 32; /* 0 or 32 for S[32, 64] */
    const int wn_o = (wid & 1) * 64; /* 0 or 64 for O[32, 128] */
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) wmma::fill_fragment(o_acc[j], 0.f);

    /* Per-warp online softmax state for 8 rows: r = wid*8 + k */
    float m_row[8], l_row[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) { m_row[k] = -1e30f; l_row[k] = 0.f; }

    const int s_end = (s_base + Br < S) ? (s_base + Br - 1) : (S - 1);
    const int qpos_min = pos0 + s_base;
    const int qpos_max = pos0 + s_end;
    const int t_start = (local && qpos_min - window + 1 > 0) ? (qpos_min - window + 1) : 0;
    const int t_end = qpos_max;

    const size_t elem_sz = KV_BF16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const char *Kh = (const char *)K_cache + (size_t)g * stride * HD * elem_sz;
    const char *Vh = (const char *)V_cache + (size_t)g * stride * HD * elem_sz;
    const char *Kb = (const char *)k_cur + (size_t)g * HD * elem_sz;
    const char *Vb = (const char *)v_cur + (size_t)g * HD * elem_sz;

    for (int tc = t_start; tc <= t_end; tc += Bc) {
        /* 1. Load K[Bc, 128] into kv_o.sKV (128 threads * 8 chunks of 8 = 1024 chunks) */
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int qidx = tid + u * 128;
            int kr = qidx >> 4;
            int kc = (qidx & 15) << 3;
            int t = tc + kr;
            if (t <= t_end) {
                const char *kp = (t < pos0)
                    ? (Kh + (size_t)(local ? (t % stride) : t) * HD * elem_sz + kc * elem_sz)
                    : (Kb + (size_t)(t - pos0) * kvdim * elem_sz + kc * elem_sz);
                if constexpr (KV_BF16) {
                    *reinterpret_cast<uint4 *>(&kv_o.sKV[kr][kc]) = *reinterpret_cast<const uint4 *>(kp);
                } else {
                    const float *fp = (const float *)kp;
                    float4 a = *reinterpret_cast<const float4 *>(fp);
                    float4 b = *reinterpret_cast<const float4 *>(fp + 4);
                    __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y);
                    __nv_bfloat162 h1 = __floats2bfloat162_rn(a.z, a.w);
                    __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y);
                    __nv_bfloat162 h3 = __floats2bfloat162_rn(b.z, b.w);
                    uint4 pack;
                    memcpy(&pack.x, &h0, 4); memcpy(&pack.y, &h1, 4);
                    memcpy(&pack.z, &h2, 4); memcpy(&pack.w, &h3, 4);
                    *reinterpret_cast<uint4 *>(&kv_o.sKV[kr][kc]) = pack;
                }
            } else {
                *reinterpret_cast<uint4 *>(&kv_o.sKV[kr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        /* 2. S[32, 64] = Q[32, 128] @ K[64, 128]^T via WMMA */
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc[2];
        wmma::fill_fragment(s_acc[0], 0.f);
        wmma::fill_fragment(s_acc[1], 0.f);
        #pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf0, bf1;
            wmma::load_matrix_sync(af,  &sQ[wm][kk], LD_Q);
            wmma::load_matrix_sync(bf0, &kv_o.sKV[wn_s][kk], LD_KV);
            wmma::load_matrix_sync(bf1, &kv_o.sKV[wn_s + 16][kk], LD_KV);
            wmma::mma_sync(s_acc[0], af, bf0, s_acc[0]);
            wmma::mma_sync(s_acc[1], af, bf1, s_acc[1]);
        }
        wmma::store_matrix_sync(&sp.sS[wm][wn_s],      s_acc[0], Bc, wmma::mem_row_major);
        wmma::store_matrix_sync(&sp.sS[wm][wn_s + 16], s_acc[1], Bc, wmma::mem_row_major);
        __syncthreads();

        /* 2b. Cooperatively cache needed relp[dr, d_lo..d_hi] in kv_o.sRel (<= 95 cols, 21x fewer loads) */
        int d_lo = qpos_min - (tc + Bc - 1);
        if (d_lo < 0) d_lo = 0;
        int d_hi = qpos_max - tc;
        if (d_hi >= ext) d_hi = ext - 1;
        int n_d = (d_lo <= d_hi) ? (d_hi - d_lo + 1) : 0;
        if (n_d > 0) {
            int tot_rel = dr * n_d;
            for (int idx = tid; idx < tot_rel; idx += 128) {
                int d = idx / n_d;
                int j = idx % n_d;
                kv_o.sRel[d][j] = __ldg(relp + (size_t)d * ext + d_lo + j);
            }
            __syncthreads();
        }

        /* 3. Relative bias + causal/window mask + row-wise online softmax (8 rows/warp) */
        float p0[8], p1[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int r = wid * 8 + k;
            int s = s_base + r;
            int qpos = pos0 + s;
            int t0_r = (local && qpos - window + 1 > 0) ? (qpos - window + 1) : 0;
            float tau_r = s_tau[r];

            int t0 = tc + lane;
            int t1 = tc + lane + 32;
            int ok0 = (s < S) && (t0 >= t0_r) && (t0 <= qpos);
            int ok1 = (s < S) && (t1 >= t0_r) && (t1 <= qpos);

            float v0 = -1e30f, v1 = -1e30f;
            if (ok0) {
                int dist0 = qpos - t0;
                float rel0 = 0.f;
                if (dist0 < ext) {
                    int j0 = dist0 - d_lo;
                    if (dr == 16) {
                        #pragma unroll
                        for (int d = 0; d < 16; d++) rel0 += s_rv[r][d] * kv_o.sRel[d][j0];
                    } else {
                        for (int d = 0; d < dr; d++) rel0 += s_rv[r][d] * kv_o.sRel[d][j0];
                    }
                }
                v0 = tau_r * (sp.sS[r][lane] * scale + rel0);
            }
            if (ok1) {
                int dist1 = qpos - t1;
                float rel1 = 0.f;
                if (dist1 < ext) {
                    int j1 = dist1 - d_lo;
                    if (dr == 16) {
                        #pragma unroll
                        for (int d = 0; d < 16; d++) rel1 += s_rv[r][d] * kv_o.sRel[d][j1];
                    } else {
                        for (int d = 0; d < dr; d++) rel1 += s_rv[r][d] * kv_o.sRel[d][j1];
                    }
                }
                v1 = tau_r * (sp.sS[r][lane + 32] * scale + rel1);
            }

            float m_tile = fmaxf(v0, v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));

            float alpha_k = 1.f;
            if (m_tile > -1e29f) {
                float m_old = m_row[k];
                float l_old = l_row[k];
                float m_new = (l_old > 0.f) ? fmaxf(m_old, m_tile) : m_tile;
                alpha_k = (l_old > 0.f) ? expf(m_old - m_new) : 0.f;
                float e0 = ok0 ? expf(v0 - m_new) : 0.f;
                float e1 = ok1 ? expf(v1 - m_new) : 0.f;
                float l_tile = warp_all_sum(e0 + e1);
                m_row[k] = m_new;
                l_row[k] = l_old * alpha_k + l_tile;
                p0[k] = e0;
                p1[k] = e1;
            } else {
                p0[k] = 0.f;
                p1[k] = 0.f;
            }
            if (!lane) {
                s_alpha[r] = alpha_k;
                if (alpha_k != 1.f) s_need_rescale = 1;
            }
        }
        __syncthreads();

        /* Write P[32, 64] BF16 into sp.sP */
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int r = wid * 8 + k;
            sp.sP[r][lane]      = __float2bfloat16_rn(p0[k]);
            sp.sP[r][lane + 32] = __float2bfloat16_rn(p1[k]);
        }

        /* 4. Rescale running O accumulator via kv_o.sO_tmp if any row's max grew */
        if (tc > t_start && s_need_rescale) {
            #pragma unroll
            for (int j = 0; j < 4; j++)
                wmma::store_matrix_sync(&kv_o.sO_tmp[wm][wn_o + j * 16], o_acc[j], HD, wmma::mem_row_major);
            __syncthreads();
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                int qidx = tid + u * 128;
                int r = qidx >> 5;
                int c4 = qidx & 31;
                float a = s_alpha[r];
                if (a != 1.f) {
                    float4 *op = reinterpret_cast<float4 *>(kv_o.sO_tmp[r]) + c4;
                    float4 v = *op;
                    v.x *= a; v.y *= a; v.z *= a; v.w *= a;
                    *op = v;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 4; j++)
                wmma::load_matrix_sync(o_acc[j], &kv_o.sO_tmp[wm][wn_o + j * 16], HD, wmma::mem_row_major);
            __syncthreads();
        }

        /* 5. Load V[Bc, 128] into kv_o.sKV */
        #pragma unroll
        for (int u = 0; u < 8; u++) {
            int qidx = tid + u * 128;
            int kr = qidx >> 4;
            int kc = (qidx & 15) << 3;
            int t = tc + kr;
            if (t <= t_end) {
                const char *vp = (t < pos0)
                    ? (Vh + (size_t)(local ? (t % stride) : t) * HD * elem_sz + kc * elem_sz)
                    : (Vb + (size_t)(t - pos0) * kvdim * elem_sz + kc * elem_sz);
                if constexpr (KV_BF16) {
                    *reinterpret_cast<uint4 *>(&kv_o.sKV[kr][kc]) = *reinterpret_cast<const uint4 *>(vp);
                } else {
                    const float *fp = (const float *)vp;
                    float4 a = *reinterpret_cast<const float4 *>(fp);
                    float4 b = *reinterpret_cast<const float4 *>(fp + 4);
                    __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y);
                    __nv_bfloat162 h1 = __floats2bfloat162_rn(a.z, a.w);
                    __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y);
                    __nv_bfloat162 h3 = __floats2bfloat162_rn(b.z, b.w);
                    uint4 pack;
                    memcpy(&pack.x, &h0, 4); memcpy(&pack.y, &h1, 4);
                    memcpy(&pack.z, &h2, 4); memcpy(&pack.w, &h3, 4);
                    *reinterpret_cast<uint4 *>(&kv_o.sKV[kr][kc]) = pack;
                }
            } else {
                *reinterpret_cast<uint4 *>(&kv_o.sKV[kr][kc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        /* 6. O[32, 128] += P[32, 64] @ V[64, 128] via WMMA */
        #pragma unroll
        for (int kk = 0; kk < Bc; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
            wmma::load_matrix_sync(af, &sp.sP[wm][kk], LD_P);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;
                wmma::load_matrix_sync(bf, &kv_o.sKV[kk][wn_o + j * 16], LD_KV);
                wmma::mma_sync(o_acc[j], af, bf, o_acc[j]);
            }
        }
        if (tid == 0) s_need_rescale = 0;
        __syncthreads();
    }

    /* Epilogue: store O -> kv_o.sO_tmp, merge sink_h, apply sigmoid(gt), write ctx */
    #pragma unroll
    for (int j = 0; j < 4; j++)
        wmma::store_matrix_sync(&kv_o.sO_tmp[wm][wn_o + j * 16], o_acc[j], HD, wmma::mem_row_major);
    if (!lane) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            s_m[wid * 8 + k] = m_row[k];
            s_l[wid * 8 + k] = l_row[k];
        }
    }
    __syncthreads();

    if (tid < Br) {
        int s = s_base + tid;
        if (s < S) {
            float sink_h = sk[(size_t)s * H + h];
            float ml = s_m[tid], ll = s_l[tid];
            float m_all = (ll > 0.f) ? fmaxf(sink_h, ml) : sink_h;
            float cw = (ll > 0.f) ? expf(ml - m_all) : 0.f;
            float den = expf(sink_h - m_all) + ll * cw;
            s_alpha[tid] = cw / den;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int qidx = tid + u * 128;
        int r = qidx >> 5;
        int c4 = qidx & 31;
        int s = s_base + r;
        if (s < S) {
            float sc = s_alpha[r];
            float4 ov = reinterpret_cast<const float4 *>(kv_o.sO_tmp[r])[c4];
            float4 gv = reinterpret_cast<const float4 *>(gt + (size_t)s * qdim + h * HD)[c4];
            ov.x = (ov.x * sc) * ink2_sigmoid(gv.x);
            ov.y = (ov.y * sc) * ink2_sigmoid(gv.y);
            ov.z = (ov.z * sc) * ink2_sigmoid(gv.z);
            ov.w = (ov.w * sc) * ink2_sigmoid(gv.w);
            reinterpret_cast<float4 *>(ctx + (size_t)s * qdim + h * HD)[c4] = ov;
        }
    }
#else
    (void)q; (void)k_cur; (void)v_cur; (void)K_cache; (void)V_cache; (void)rr; (void)relp;
    (void)sk; (void)gt; (void)ctx; (void)S; (void)pos0; (void)H; (void)KV; (void)dr;
    (void)ext; (void)stride; (void)local; (void)window; (void)log_floor; (void)log_alpha;
#endif
}

/* Ampere PTX mma.sync.aligned.m16n8k16 FlashAttention-2 GQA-3 prefill kernel (hd == 128, GRP == 3, dr <= 16).
 * Shares each K/V tile across all 3 query heads of a KV head (3x less KV + relp traffic), keeps S and O
 * 100% in registers with zero sS/sP/sO_tmp smem round-trips, packs P 1:1 from S registers with zero shuffles,
 * and uses XOR-swizzled sQ/sKV with ldmatrix.x4 / ldmatrix.x4.trans. Total static smem = 48,640 B (< 48 KB)
 * -> 2 blocks/SM on sm_86. Grid = (KV, ceil(S / 32)), block = 192 (6 warps). */
template<int KV_BF16>
__global__ void __launch_bounds__(192, 2)
sdpa_mma_gqa3_kernel(const float * __restrict__ q,
                     const void * __restrict__ k_cur, const void * __restrict__ v_cur,
                     const void * __restrict__ K_cache, const void * __restrict__ V_cache,
                     const float * __restrict__ rr, const float * __restrict__ relp,
                     const float * __restrict__ sk, const float * __restrict__ gt,
                     float * __restrict__ ctx,
                     int S, int pos0, int H, int KV, int dr, int ext,
                     int stride, int local, int window,
                     double log_floor, float log_alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int Br = 32, Bc = 64, HD = 128, GRP = 3;
    const int g_kv = blockIdx.x;
    const int s_base = blockIdx.y * Br;
    if (s_base >= S) return;

    const int tid = threadIdx.x; /* 0..191 */
    const int wid = tid >> 5;    /* 0..5 */
    const int lane = tid & 31;
    const int qh = wid >> 1;     /* 0..2 */
    const int r0 = (wid & 1) << 4; /* 0 or 16 */
    const int h = g_kv * GRP + qh;
    const int g = lane >> 2;     /* 0..7 */
    const int t = lane & 3;      /* 0..3 */

    const int qdim = H * HD;
    const int kvdim = KV * HD;
    const float scale = rsqrtf((float)HD);

    __shared__ __nv_bfloat16 sQ[GRP][Br][HD];
    __shared__ __nv_bfloat16 sKV[Bc][HD];
    __shared__ float sRelP[96][20];

    /* Cooperatively load Q[GRP, Br, 128] -> XOR-swizzled BF16 in sQ */
    #pragma unroll
    for (int u = 0; u < 8; u++) {
        int idx = tid + u * 192; /* 0..1535 */
        int c8 = idx & 15;
        int qr_tot = idx >> 4;
        int qh_l = qr_tot >> 5;
        int r = qr_tot & 31;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (s_base + r < S) {
            const float *qp = q + (size_t)(s_base + r) * qdim + (g_kv * GRP + qh_l) * HD + (c8 << 3);
            float4 a = *reinterpret_cast<const float4 *>(qp);
            float4 b = *reinterpret_cast<const float4 *>(qp + 4);
            v.x = ink2_pack_bf162(a.x, a.y);
            v.y = ink2_pack_bf162(a.z, a.w);
            v.z = ink2_pack_bf162(b.x, b.y);
            v.w = ink2_pack_bf162(b.z, b.w);
        }
        *reinterpret_cast<uint4 *>(&sQ[qh_l][r][(c8 ^ (r & 7)) << 3]) = v;
    }
    __syncthreads();

    const int s_lo_i = s_base + r0 + g;
    const int s_hi_i = s_base + r0 + g + 8;
    const int qpos_lo = pos0 + s_lo_i;
    const int qpos_hi = pos0 + s_hi_i;
    const float tau_lo = (s_lo_i < S) ? sdpa_tau(local, qpos_lo, log_floor, log_alpha) : 0.f;
    const float tau_hi = (s_hi_i < S) ? sdpa_tau(local, qpos_hi, log_floor, log_alpha) : 0.f;
    const float sc_lo = tau_lo * scale;
    const float sc_hi = tau_hi * scale;

    /* Seed (m, l) with (sink_h, 1.0) so sink logit is folded seamlessly into online softmax */
    float m_lo = (s_lo_i < S) ? sk[(size_t)s_lo_i * H + h] : 0.f;
    float m_hi = (s_hi_i < S) ? sk[(size_t)s_hi_i * H + h] : 0.f;
    float l_lo = 1.f, l_hi = 1.f;
    float o_lo[16][2], o_hi[16][2];
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        o_lo[j][0] = 0.f; o_lo[j][1] = 0.f;
        o_hi[j][0] = 0.f; o_hi[j][1] = 0.f;
    }

    const size_t elem_sz = KV_BF16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const char *K_ch = (const char *)K_cache + (size_t)g_kv * stride * HD * elem_sz;
    const char *V_ch = (const char *)V_cache + (size_t)g_kv * stride * HD * elem_sz;
    const char *K_cu = (const char *)k_cur + (size_t)g_kv * HD * elem_sz;
    const char *V_cu = (const char *)v_cur + (size_t)g_kv * HD * elem_sz;

    const int s_max = (s_base + Br - 1 < S) ? (s_base + Br - 1) : (S - 1);
    const int t_min = (local && (pos0 + s_base - window + 1 > 0)) ? (pos0 + s_base - window + 1) : 0;
    const int t_end = pos0 + s_max + 1;

    const int q_ld_r = r0 + (lane & 15);
    const int q_ld_c8_off = lane >> 4;
    const int k_ld_r_off = ((lane >> 4) << 3) + (lane & 7);
    const int k_ld_c8_off = (lane >> 3) & 1;
    const int v_ld_r_off = lane & 15;
    const int v_ld_c8_off = lane >> 4;

    for (int kb = t_min; kb < t_end; kb += Bc) {
        const int cnt = (t_end - kb < Bc) ? (t_end - kb) : Bc;

        /* 1. Cooperatively load K[kb .. kb+cnt) into XOR-swizzled sKV */
        for (int idx = tid; idx < 1024; idx += 192) {
            int c8 = idx & 15;
            int r = idx >> 4;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (r < cnt) {
                int tk = kb + r;
                const char *src;
                if (tk < pos0) {
                    int slot = local ? (tk % stride) : tk;
                    src = K_ch + (size_t)slot * HD * elem_sz;
                } else {
                    src = K_cu + (size_t)(tk - pos0) * kvdim * elem_sz;
                }
                if constexpr (KV_BF16) {
                    kv = *reinterpret_cast<const uint4 *>((const __nv_bfloat16 *)src + (c8 << 3));
                } else {
                    const float *fp = (const float *)src + (c8 << 3);
                    float4 a = *reinterpret_cast<const float4 *>(fp);
                    float4 b = *reinterpret_cast<const float4 *>(fp + 4);
                    kv.x = ink2_pack_bf162(a.x, a.y);
                    kv.y = ink2_pack_bf162(a.z, a.w);
                    kv.z = ink2_pack_bf162(b.x, b.y);
                    kv.w = ink2_pack_bf162(b.z, b.w);
                }
            }
            *reinterpret_cast<uint4 *>(&sKV[r][(c8 ^ (r & 7)) << 3]) = kv;
        }

        /* 2. Stage shared relp vectors for distances overlapping [0, ext) */
        const int d_min_raw = (pos0 + s_base) - (kb + cnt - 1);
        const int d_lo = d_min_raw > 0 ? d_min_raw : 0;
        int d_hi = (pos0 + s_max) - kb;
        if (d_hi >= ext) d_hi = ext - 1;
        const int n_dist = (ext > 0 && d_min_raw < ext && d_lo <= d_hi) ? (d_hi - d_lo + 1) : 0;
        if (n_dist > 0) {
            const int tot_r = n_dist * 16;
            for (int idx = tid; idx < tot_r; idx += 192) {
                int i = idx >> 4;
                int d = idx & 15;
                sRelP[i][d] = (d < dr) ? __ldg(&relp[(size_t)d * ext + (d_lo + i)]) : 0.f;
            }
        }
        __syncthreads();

        /* 3. Q * K^T via mma.sync.m16n8k16 into s_lo[8][2], s_hi[8][2] */
        float s_lo[8][2], s_hi[8][2];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            s_lo[j][0] = 0.f; s_lo[j][1] = 0.f;
            s_hi[j][0] = 0.f; s_hi[j][1] = 0.f;
        }
        #pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            uint32_t a0, a1, a2, a3;
            int qc8 = (kk >> 3) + q_ld_c8_off;
            ink2_ldmatrix_x4(a0, a1, a2, a3, &sQ[qh][q_ld_r][(qc8 ^ (q_ld_r & 7)) << 3]);
            #pragma unroll
            for (int j2 = 0; j2 < 4; j2++) {
                uint32_t b0, b1, b2, b3;
                int kr = j2 * 16 + k_ld_r_off;
                int kc8 = (kk >> 3) + k_ld_c8_off;
                ink2_ldmatrix_x4(b0, b1, b2, b3, &sKV[kr][(kc8 ^ (kr & 7)) << 3]);
                ink2_mma_m16n8k16_bf16(s_lo[j2 * 2][0], s_lo[j2 * 2][1], s_hi[j2 * 2][0], s_hi[j2 * 2][1],
                                       a0, a1, a2, a3, b0, b1,
                                       s_lo[j2 * 2][0], s_lo[j2 * 2][1], s_hi[j2 * 2][0], s_hi[j2 * 2][1]);
                ink2_mma_m16n8k16_bf16(s_lo[j2 * 2 + 1][0], s_lo[j2 * 2 + 1][1], s_hi[j2 * 2 + 1][0], s_hi[j2 * 2 + 1][1],
                                       a0, a1, a2, a3, b2, b3,
                                       s_lo[j2 * 2 + 1][0], s_lo[j2 * 2 + 1][1], s_hi[j2 * 2 + 1][0], s_hi[j2 * 2 + 1][1]);
            }
        }

        /* 4. Add relative bias, apply causal/SWA mask, online softmax, rescale O, pack P 1:1 */
        const int full_valid = (cnt == Bc) && (kb + Bc - 1 <= pos0 + s_base) &&
                               (!local || kb >= pos0 + s_max - window + 1);

        if (n_dist > 0) {
            float4 r0v = {0, 0, 0, 0}, r1v = {0, 0, 0, 0}, r2v = {0, 0, 0, 0}, r3v = {0, 0, 0, 0};
            if (s_lo_i < S) {
                const float *rv = rr + ((size_t)s_lo_i * H + h) * dr;
                if (dr == 16) {
                    r0v = __ldg(reinterpret_cast<const float4 *>(rv));
                    r1v = __ldg(reinterpret_cast<const float4 *>(rv + 4));
                    r2v = __ldg(reinterpret_cast<const float4 *>(rv + 8));
                    r3v = __ldg(reinterpret_cast<const float4 *>(rv + 12));
                } else {
                    float tmp[16] = {};
                    for (int d = 0; d < dr; d++) tmp[d] = __ldg(rv + d);
                    r0v = { tmp[0], tmp[1], tmp[2], tmp[3] };
                    r1v = { tmp[4], tmp[5], tmp[6], tmp[7] };
                    r2v = { tmp[8], tmp[9], tmp[10], tmp[11] };
                    r3v = { tmp[12], tmp[13], tmp[14], tmp[15] };
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int c0 = j * 8 + (t << 1);
                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    int col = c0 + sub;
                    int tk = kb + col;
                    int dist = qpos_lo - tk;
                    bool ok = (s_lo_i < S) && (full_valid || (col < cnt && dist >= 0 && (!local || dist < window)));
                    if (ok) {
                        float rel = 0.f;
                        if (dist < ext) {
                            const float4 *rp = reinterpret_cast<const float4 *>(sRelP[dist - d_lo]);
                            float4 p0 = rp[0], p1 = rp[1], p2 = rp[2], p3 = rp[3];
                            rel = (r0v.x * p0.x + r0v.y * p0.y + r0v.z * p0.z + r0v.w * p0.w)
                                + (r1v.x * p1.x + r1v.y * p1.y + r1v.z * p1.z + r1v.w * p1.w)
                                + (r2v.x * p2.x + r2v.y * p2.y + r2v.z * p2.z + r2v.w * p2.w)
                                + (r3v.x * p3.x + r3v.y * p3.y + r3v.z * p3.z + r3v.w * p3.w);
                        }
                        s_lo[j][sub] = s_lo[j][sub] * sc_lo + tau_lo * rel;
                    } else {
                        s_lo[j][sub] = -1e30f;
                    }
                }
            }

            r0v = {0, 0, 0, 0}; r1v = {0, 0, 0, 0}; r2v = {0, 0, 0, 0}; r3v = {0, 0, 0, 0};
            if (s_hi_i < S) {
                const float *rv = rr + ((size_t)s_hi_i * H + h) * dr;
                if (dr == 16) {
                    r0v = __ldg(reinterpret_cast<const float4 *>(rv));
                    r1v = __ldg(reinterpret_cast<const float4 *>(rv + 4));
                    r2v = __ldg(reinterpret_cast<const float4 *>(rv + 8));
                    r3v = __ldg(reinterpret_cast<const float4 *>(rv + 12));
                } else {
                    float tmp[16] = {};
                    for (int d = 0; d < dr; d++) tmp[d] = __ldg(rv + d);
                    r0v = { tmp[0], tmp[1], tmp[2], tmp[3] };
                    r1v = { tmp[4], tmp[5], tmp[6], tmp[7] };
                    r2v = { tmp[8], tmp[9], tmp[10], tmp[11] };
                    r3v = { tmp[12], tmp[13], tmp[14], tmp[15] };
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int c0 = j * 8 + (t << 1);
                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    int col = c0 + sub;
                    int tk = kb + col;
                    int dist = qpos_hi - tk;
                    bool ok = (s_hi_i < S) && (full_valid || (col < cnt && dist >= 0 && (!local || dist < window)));
                    if (ok) {
                        float rel = 0.f;
                        if (dist < ext) {
                            const float4 *rp = reinterpret_cast<const float4 *>(sRelP[dist - d_lo]);
                            float4 p0 = rp[0], p1 = rp[1], p2 = rp[2], p3 = rp[3];
                            rel = (r0v.x * p0.x + r0v.y * p0.y + r0v.z * p0.z + r0v.w * p0.w)
                                + (r1v.x * p1.x + r1v.y * p1.y + r1v.z * p1.z + r1v.w * p1.w)
                                + (r2v.x * p2.x + r2v.y * p2.y + r2v.z * p2.z + r2v.w * p2.w)
                                + (r3v.x * p3.x + r3v.y * p3.y + r3v.z * p3.z + r3v.w * p3.w);
                        }
                        s_hi[j][sub] = s_hi[j][sub] * sc_hi + tau_hi * rel;
                    } else {
                        s_hi[j][sub] = -1e30f;
                    }
                }
            }
        } else if (full_valid) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                s_lo[j][0] = (s_lo_i < S) ? (s_lo[j][0] * sc_lo) : -1e30f;
                s_lo[j][1] = (s_lo_i < S) ? (s_lo[j][1] * sc_lo) : -1e30f;
                s_hi[j][0] = (s_hi_i < S) ? (s_hi[j][0] * sc_hi) : -1e30f;
                s_hi[j][1] = (s_hi_i < S) ? (s_hi[j][1] * sc_hi) : -1e30f;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int c0 = j * 8 + (t << 1);
                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    int col = c0 + sub;
                    int tk = kb + col;
                    int dist_lo = qpos_lo - tk;
                    int dist_hi = qpos_hi - tk;
                    bool ok_lo = (s_lo_i < S) && (col < cnt) && (dist_lo >= 0) && (!local || dist_lo < window);
                    bool ok_hi = (s_hi_i < S) && (col < cnt) && (dist_hi >= 0) && (!local || dist_hi < window);
                    s_lo[j][sub] = ok_lo ? (s_lo[j][sub] * sc_lo) : -1e30f;
                    s_hi[j][sub] = ok_hi ? (s_hi[j][sub] * sc_hi) : -1e30f;
                }
            }
        }

        /* Row-wise online softmax across t = 0..3 (only 2 XOR shuffles per row!) */
        float mb_lo = -1e30f, mb_hi = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            mb_lo = fmaxf(mb_lo, fmaxf(s_lo[j][0], s_lo[j][1]));
            mb_hi = fmaxf(mb_hi, fmaxf(s_hi[j][0], s_hi[j][1]));
        }
        mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 1));
        mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 2));
        mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 1));
        mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 2));

        float m_new_lo = fmaxf(m_lo, mb_lo);
        float m_new_hi = fmaxf(m_hi, mb_hi);
        float al_lo = __expf(m_lo - m_new_lo);
        float al_hi = __expf(m_hi - m_new_hi);

        float ps_lo = 0.f, ps_hi = 0.f;
        uint32_t pA[4][4];
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            int j0 = kt * 2, j1 = kt * 2 + 1;
            float p00 = (s_lo[j0][0] > -1e29f) ? __expf(s_lo[j0][0] - m_new_lo) : 0.f;
            float p01 = (s_lo[j0][1] > -1e29f) ? __expf(s_lo[j0][1] - m_new_lo) : 0.f;
            float p10 = (s_hi[j0][0] > -1e29f) ? __expf(s_hi[j0][0] - m_new_hi) : 0.f;
            float p11 = (s_hi[j0][1] > -1e29f) ? __expf(s_hi[j0][1] - m_new_hi) : 0.f;
            float p20 = (s_lo[j1][0] > -1e29f) ? __expf(s_lo[j1][0] - m_new_lo) : 0.f;
            float p21 = (s_lo[j1][1] > -1e29f) ? __expf(s_lo[j1][1] - m_new_lo) : 0.f;
            float p30 = (s_hi[j1][0] > -1e29f) ? __expf(s_hi[j1][0] - m_new_hi) : 0.f;
            float p31 = (s_hi[j1][1] > -1e29f) ? __expf(s_hi[j1][1] - m_new_hi) : 0.f;
            ps_lo += (p00 + p01) + (p20 + p21);
            ps_hi += (p10 + p11) + (p30 + p31);
            pA[kt][0] = ink2_pack_bf162(p00, p01);
            pA[kt][1] = ink2_pack_bf162(p10, p11);
            pA[kt][2] = ink2_pack_bf162(p20, p21);
            pA[kt][3] = ink2_pack_bf162(p30, p31);
        }
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 1);
        ps_lo += __shfl_xor_sync(0xffffffffu, ps_lo, 2);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 1);
        ps_hi += __shfl_xor_sync(0xffffffffu, ps_hi, 2);

        m_lo = m_new_lo; l_lo = l_lo * al_lo + ps_lo;
        m_hi = m_new_hi; l_hi = l_hi * al_hi + ps_hi;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            o_lo[j][0] *= al_lo; o_lo[j][1] *= al_lo;
            o_hi[j][0] *= al_hi; o_hi[j][1] *= al_hi;
        }
        __syncthreads();

        /* 5. Cooperatively load V[kb .. kb+cnt) into XOR-swizzled sKV */
        for (int idx = tid; idx < 1024; idx += 192) {
            int c8 = idx & 15;
            int r = idx >> 4;
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (r < cnt) {
                int tk = kb + r;
                const char *src;
                if (tk < pos0) {
                    int slot = local ? (tk % stride) : tk;
                    src = V_ch + (size_t)slot * HD * elem_sz;
                } else {
                    src = V_cu + (size_t)(tk - pos0) * kvdim * elem_sz;
                }
                if constexpr (KV_BF16) {
                    vv = *reinterpret_cast<const uint4 *>((const __nv_bfloat16 *)src + (c8 << 3));
                } else {
                    const float *fp = (const float *)src + (c8 << 3);
                    float4 a = *reinterpret_cast<const float4 *>(fp);
                    float4 b = *reinterpret_cast<const float4 *>(fp + 4);
                    vv.x = ink2_pack_bf162(a.x, a.y);
                    vv.y = ink2_pack_bf162(a.z, a.w);
                    vv.z = ink2_pack_bf162(b.x, b.y);
                    vv.w = ink2_pack_bf162(b.z, b.w);
                }
            }
            *reinterpret_cast<uint4 *>(&sKV[r][(c8 ^ (r & 7)) << 3]) = vv;
        }
        __syncthreads();

        /* 6. P * V via mma.sync.m16n8k16 with ldmatrix.x4.trans directly into o_lo/o_hi */
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            uint32_t a0 = pA[kt][0], a1 = pA[kt][1], a2 = pA[kt][2], a3 = pA[kt][3];
            int vr = kt * 16 + v_ld_r_off;
            #pragma unroll
            for (int dd = 0; dd < 8; dd++) {
                uint32_t b0, b1, b2, b3;
                int vc8 = dd * 2 + v_ld_c8_off;
                ink2_ldmatrix_x4_trans(b0, b1, b2, b3, &sKV[vr][(vc8 ^ (vr & 7)) << 3]);
                ink2_mma_m16n8k16_bf16(o_lo[dd * 2][0], o_lo[dd * 2][1], o_hi[dd * 2][0], o_hi[dd * 2][1],
                                       a0, a1, a2, a3, b0, b1,
                                       o_lo[dd * 2][0], o_lo[dd * 2][1], o_hi[dd * 2][0], o_hi[dd * 2][1]);
                ink2_mma_m16n8k16_bf16(o_lo[dd * 2 + 1][0], o_lo[dd * 2 + 1][1], o_hi[dd * 2 + 1][0], o_hi[dd * 2 + 1][1],
                                       a0, a1, a2, a3, b2, b3,
                                       o_lo[dd * 2 + 1][0], o_lo[dd * 2 + 1][1], o_hi[dd * 2 + 1][0], o_hi[dd * 2 + 1][1]);
            }
        }
        __syncthreads();
    }

    /* Direct register epilogue: normalize by 1/l, apply sigmoid(gt), write ctx via float2 (zero smem!) */
    if (s_lo_i < S) {
        float inv_lo = 1.f / l_lo;
        const float *gt_lo = gt + (size_t)s_lo_i * qdim + h * HD;
        float *cx_lo = ctx + (size_t)s_lo_i * qdim + h * HD;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int col = j * 8 + (t << 1);
            float2 gv = *reinterpret_cast<const float2 *>(gt_lo + col);
            *reinterpret_cast<float2 *>(cx_lo + col) = make_float2(
                (o_lo[j][0] * inv_lo) * ink2_sigmoid(gv.x),
                (o_lo[j][1] * inv_lo) * ink2_sigmoid(gv.y));
        }
    }
    if (s_hi_i < S) {
        float inv_hi = 1.f / l_hi;
        const float *gt_hi = gt + (size_t)s_hi_i * qdim + h * HD;
        float *cx_hi = ctx + (size_t)s_hi_i * qdim + h * HD;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            int col = j * 8 + (t << 1);
            float2 gv = *reinterpret_cast<const float2 *>(gt_hi + col);
            *reinterpret_cast<float2 *>(cx_hi + col) = make_float2(
                (o_hi[j][0] * inv_hi) * ink2_sigmoid(gv.x),
                (o_hi[j][1] * inv_hi) * ink2_sigmoid(gv.y));
        }
    }
#else
    (void)q; (void)k_cur; (void)v_cur; (void)K_cache; (void)V_cache; (void)rr; (void)relp;
    (void)sk; (void)gt; (void)ctx; (void)S; (void)pos0; (void)H; (void)KV; (void)dr;
    (void)ext; (void)stride; (void)local; (void)window; (void)log_floor; (void)log_alpha;
#endif
}

template<int KV_BF16>
__global__ void kv_commit_kernel(void * __restrict__ K_cache, void * __restrict__ V_cache,
                                 const void * __restrict__ k_cur, const void * __restrict__ v_cur,
                                 int s0, int S, int pos0, int KV, int hd, int stride, int local) {
    int n_rows = S - s0;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t kvdim = (size_t)KV * hd;
    size_t tot = (size_t)n_rows * kvdim;
    if (idx >= tot) return;
    int s = s0 + (int)(idx / kvdim);
    int rem = (int)(idx % kvdim);
    int g = rem / hd;
    int d = rem % hd;
    int t = pos0 + s;
    int slot = local ? (t % stride) : t;
    size_t dst_i = ((size_t)g * stride + slot) * hd + d;
    size_t src_i = (size_t)s * kvdim + rem;
    if (KV_BF16) {
        ((__nv_bfloat16 *)K_cache)[dst_i] = ((const __nv_bfloat16 *)k_cur)[src_i];
        ((__nv_bfloat16 *)V_cache)[dst_i] = ((const __nv_bfloat16 *)v_cur)[src_i];
    } else {
        ((float *)K_cache)[dst_i] = ((const float *)k_cur)[src_i];
        ((float *)V_cache)[dst_i] = ((const float *)v_cur)[src_i];
    }
}

/* S=1 Split-K SDPA: grid = (H, n_splits) or GQA-grouped (KV, n_splits), block = 128 (4 warps).
 * Local SWA (<=1024 tok) uses 10 splits (80 blocks = 1 wave on 84 SMs); global uses 32 splits
 * (256 blocks = 3 waves). Splits [ts, te) into a zero-branch rel=0 prefix [ts, t_mid) and a
 * 256-token tiled rel suffix [t_mid, te) so long contexts (>=8k) never fall back to uncoalesced
 * warp relp dots. When k_cur == nullptr, t == pos0 was already committed by attn_prep_commit_s1.
 * Reads pos0 from device scalar *d_pos so the entire decode pass can be captured in a CUDA Graph. */
static constexpr int INK2_SDPA_SPLITS_LOC = 10;
static constexpr int INK2_SDPA_SPLITS_GLB = 32;
static constexpr int INK2_SDPA_SPLITS_MAX = 32;

/* GQA-grouped S=1 Split-K SDPA (hd == 128, GRP in {3, 4, 6}): loads K[t] and V[t] ONCE across all GRP query heads
 * sharing KV head g (3x-6x less KV cache bandwidth + 3x-6x less relp bandwidth). */
template<int KV_BF16, int GRP>
__global__ void sdpa_s1_gqa_splitk_kernel(const float * __restrict__ q,
                                          const void * __restrict__ k_cur, const void * __restrict__ v_cur,
                                          const void * __restrict__ K_cache, const void * __restrict__ V_cache,
                                          const float * __restrict__ rr, const float * __restrict__ relp,
                                          float * __restrict__ part,
                                          const int * __restrict__ d_pos,
                                          int KV, int dr, int ext,
                                          int stride, int local, int window,
                                          double log_floor, float log_alpha) {
    const int g = blockIdx.x;
    const int sp = blockIdx.y;
    const int n_splits = gridDim.y;
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 */
    const int lane = tid & 31;
    const int pos0 = *d_pos;
    const int t0 = (local && pos0 - window + 1 > 0) ? (pos0 - window + 1) : 0;
    const int n = pos0 - t0 + 1;
    const int chunk = (n + n_splits - 1) / n_splits;
    const int ts = t0 + sp * chunk;
    const int te = (ts + chunk < pos0 + 1) ? (ts + chunk) : (pos0 + 1);

    if (ts >= te) {
        if (tid < GRP) {
            int h = g * GRP + tid;
            float *pout = part + (size_t)(h * n_splits + sp) * 130;
            pout[0] = -1e30f; pout[1] = 0.f;
        }
        return;
    }

    const float tau = sdpa_tau(local, pos0, log_floor, log_alpha);
    const float sc_dp = tau * rsqrtf(128.f);

    float4 qv[GRP], ov[GRP];
    float mw[GRP], lw[GRP];
    #pragma unroll
    for (int qh = 0; qh < GRP; qh++) {
        qv[qh] = *reinterpret_cast<const float4 *>(q + (size_t)(g * GRP + qh) * 128 + lane * 4);
        ov[qh] = { 0.f, 0.f, 0.f, 0.f };
        mw[qh] = -1e30f;
        lw[qh] = 0.f;
    }

    const size_t elem_sz = KV_BF16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const char *Kh = (const char *)K_cache + (size_t)g * stride * 128 * elem_sz;
    const char *Vh = (const char *)V_cache + (size_t)g * stride * 128 * elem_sz;
    const void *Kb = k_cur ? (const void *)((const char *)k_cur + (size_t)g * 128 * elem_sz) : nullptr;
    const void *Vb = v_cur ? (const void *)((const char *)v_cur + (size_t)g * 128 * elem_sz) : nullptr;
    (void)KV;

    const int t_rel_raw = (ext > 0) ? (pos0 - ext + 1) : (pos0 + 1);
    int t_mid = (t_rel_raw > ts) ? t_rel_raw : ts;
    if (Kb != nullptr && t_mid > pos0) t_mid = pos0;
    if (t_mid > te) t_mid = te;

    /* Loop 1: pure KV scan where dist >= ext (rel == 0 statically) and always in K/V cache */
    if (ts < t_mid) {
        int slot_i = ts + wid;
        if (local) slot_i %= stride;
        for (int t = ts + wid; t < t_mid; t += 4) {
            const void *kp = (const void *)(Kh + (size_t)slot_i * 128 * elem_sz);
            const void *vp = (const void *)(Vh + (size_t)slot_i * 128 * elem_sz);
            if (local) {
                slot_i += 4;
                while (slot_i >= stride) slot_i -= stride;
            } else {
                slot_i += 4;
            }
            float4 kr, vr;
            if constexpr (KV_BF16) {
                uint2 kb = __ldcs(reinterpret_cast<const uint2 *>((const __nv_bfloat16 *)kp + lane * 4));
                uint2 vb = __ldcs(reinterpret_cast<const uint2 *>((const __nv_bfloat16 *)vp + lane * 4));
                float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&kb.x));
                float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&kb.y));
                float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&vb.x));
                float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&vb.y));
                kr = { k01.x, k01.y, k23.x, k23.y };
                vr = { v01.x, v01.y, v23.x, v23.y };
            } else {
                kr = __ldcs(reinterpret_cast<const float4 *>((const float *)kp + lane * 4));
                vr = __ldcs(reinterpret_cast<const float4 *>((const float *)vp + lane * 4));
            }
            #pragma unroll
            for (int qh = 0; qh < GRP; qh++) {
                float dp = qv[qh].x * kr.x + qv[qh].y * kr.y + qv[qh].z * kr.z + qv[qh].w * kr.w;
                dp = warp_all_sum(dp);
                float sc = dp * sc_dp;
                float nm = fmaxf(mw[qh], sc);
                float a = (lw[qh] > 0.f) ? __expf(mw[qh] - nm) : 0.f;
                float b = __expf(sc - nm);
                mw[qh] = nm;
                lw[qh] = lw[qh] * a + b;
                ov[qh].x = ov[qh].x * a + vr.x * b;
                ov[qh].y = ov[qh].y * a + vr.y * b;
                ov[qh].z = ov[qh].z * a + vr.z * b;
                ov[qh].w = ov[qh].w * a + vr.w * b;
            }
        }
    }

    /* Loop 2: relative-bias window [t_mid, te) tiled in 256-token chunks for coalesced relp loads */
    __shared__ float s_rv[GRP][64];
    __shared__ float s_rl[GRP][256];
    if (t_mid < te) {
        const int use_srl = (dr <= 64 && ext > 0);
        for (int idx = tid; idx < GRP * dr; idx += 128) {
            int qh = idx / dr, d = idx - qh * dr;
            if (d < 64) s_rv[qh][d] = rr[(size_t)(g * GRP + qh) * dr + d];
        }
        __syncthreads();

        for (int tb = t_mid; tb < te; tb += 256) {
            const int tb_end = (tb + 256 < te) ? (tb + 256) : te;
            const int tn = tb_end - tb;
            const int dist_lo = pos0 - (tb_end - 1);
            if (use_srl) {
                for (int i = tid; i < tn; i += 128) {
                    int dist = dist_lo + i;
                    if (dist < ext) {
                        float acc[GRP];
                        #pragma unroll
                        for (int qh = 0; qh < GRP; qh++) acc[qh] = 0.f;
                        for (int d = 0; d < dr; d++) {
                            float rp = relp[(size_t)d * ext + dist];
                            #pragma unroll
                            for (int qh = 0; qh < GRP; qh++) acc[qh] += s_rv[qh][d] * rp;
                        }
                        #pragma unroll
                        for (int qh = 0; qh < GRP; qh++) s_rl[qh][i] = acc[qh];
                    } else {
                        #pragma unroll
                        for (int qh = 0; qh < GRP; qh++) s_rl[qh][i] = 0.f;
                    }
                }
                __syncthreads();
            }

            int slot_i = tb + wid;
            if (local) slot_i %= stride;
            for (int t = tb + wid; t < tb_end; t += 4) {
                const int dist = pos0 - t;
                const int is_cache = (Kb == nullptr || t < pos0);
                const void *kp = is_cache ? (const void *)(Kh + (size_t)slot_i * 128 * elem_sz) : Kb;
                const void *vp = is_cache ? (const void *)(Vh + (size_t)slot_i * 128 * elem_sz) : Vb;
                if (local) {
                    slot_i += 4;
                    while (slot_i >= stride) slot_i -= stride;
                } else {
                    slot_i += 4;
                }
                float4 kr, vr;
                if constexpr (KV_BF16) {
                    const uint2 *kp2 = reinterpret_cast<const uint2 *>((const __nv_bfloat16 *)kp + lane * 4);
                    const uint2 *vp2 = reinterpret_cast<const uint2 *>((const __nv_bfloat16 *)vp + lane * 4);
                    uint2 kb = is_cache ? __ldcs(kp2) : *kp2;
                    uint2 vb = is_cache ? __ldcs(vp2) : *vp2;
                    float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&kb.x));
                    float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&kb.y));
                    float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&vb.x));
                    float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&vb.y));
                    kr = { k01.x, k01.y, k23.x, k23.y };
                    vr = { v01.x, v01.y, v23.x, v23.y };
                } else {
                    const float4 *kp4 = reinterpret_cast<const float4 *>((const float *)kp + lane * 4);
                    const float4 *vp4 = reinterpret_cast<const float4 *>((const float *)vp + lane * 4);
                    kr = is_cache ? __ldcs(kp4) : *kp4;
                    vr = is_cache ? __ldcs(vp4) : *vp4;
                }

                #pragma unroll
                for (int qh = 0; qh < GRP; qh++) {
                    float dp = qv[qh].x * kr.x + qv[qh].y * kr.y + qv[qh].z * kr.z + qv[qh].w * kr.w;
                    dp = warp_all_sum(dp);
                    float rel = 0.f;
                    if (use_srl) {
                        rel = s_rl[qh][dist - dist_lo];
                    } else if (dist < ext) {
                        float rpart = 0.f;
                        const float *rv = rr + (size_t)(g * GRP + qh) * dr;
                        for (int d = lane; d < dr; d += 32) {
                            float rvd = (d < 64) ? s_rv[qh][d] : rv[d];
                            rpart += rvd * relp[(size_t)d * ext + dist];
                        }
                        rel = warp_all_sum(rpart);
                    }
                    float sc = dp * sc_dp + tau * rel;
                    float nm = fmaxf(mw[qh], sc);
                    float a = (lw[qh] > 0.f) ? __expf(mw[qh] - nm) : 0.f;
                    float b = __expf(sc - nm);
                    mw[qh] = nm;
                    lw[qh] = lw[qh] * a + b;
                    ov[qh].x = ov[qh].x * a + vr.x * b;
                    ov[qh].y = ov[qh].y * a + vr.y * b;
                    ov[qh].z = ov[qh].z * a + vr.z * b;
                    ov[qh].w = ov[qh].w * a + vr.w * b;
                }
            }
            if (use_srl && tb + 256 < te) __syncthreads();
        }
    }

    __shared__ float s_m[4], s_l[4], s_o[4][128];
    for (int qh = 0; qh < GRP; qh++) {
        if (!lane) { s_m[wid] = mw[qh]; s_l[wid] = lw[qh]; }
        *reinterpret_cast<float4 *>(&s_o[wid][lane * 4]) = ov[qh];
        __syncthreads();
        if (wid == 0) {
            float m_blk = -1e30f;
            for (int w = 0; w < 4; w++) if (s_l[w] > 0.f) m_blk = fmaxf(m_blk, s_m[w]);
            float l_blk = 0.f, cw[4];
            for (int w = 0; w < 4; w++) {
                cw[w] = (s_l[w] > 0.f) ? expf(s_m[w] - m_blk) : 0.f;
                l_blk += s_l[w] * cw[w];
            }
            int h = g * GRP + qh;
            float *pout = part + (size_t)(h * n_splits + sp) * 130;
            if (!lane) { pout[0] = m_blk; pout[1] = l_blk; }
            float4 o0 = *reinterpret_cast<const float4 *>(&s_o[0][lane * 4]);
            float4 o1 = *reinterpret_cast<const float4 *>(&s_o[1][lane * 4]);
            float4 o2 = *reinterpret_cast<const float4 *>(&s_o[2][lane * 4]);
            float4 o3 = *reinterpret_cast<const float4 *>(&s_o[3][lane * 4]);
            int d0 = lane * 4;
            pout[2 + d0]     = o0.x * cw[0] + o1.x * cw[1] + o2.x * cw[2] + o3.x * cw[3];
            pout[2 + d0 + 1] = o0.y * cw[0] + o1.y * cw[1] + o2.y * cw[2] + o3.y * cw[3];
            pout[2 + d0 + 2] = o0.z * cw[0] + o1.z * cw[1] + o2.z * cw[2] + o3.z * cw[3];
            pout[2 + d0 + 3] = o0.w * cw[0] + o1.w * cw[1] + o2.w * cw[2] + o3.w * cw[3];
        }
        __syncthreads();
    }
}

template<int KV_BF16>
__global__ void sdpa_s1_splitk_kernel(const float * __restrict__ q,
                                      const void * __restrict__ k_cur, const void * __restrict__ v_cur,
                                      const void * __restrict__ K_cache, const void * __restrict__ V_cache,
                                      const float * __restrict__ rr, const float * __restrict__ relp,
                                      float * __restrict__ part,
                                      const int * __restrict__ d_pos,
                                      int H, int KV, int hd, int dr, int ext,
                                      int stride, int local, int window,
                                      double log_floor, float log_alpha) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int n_splits = gridDim.y;
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 */
    const int lane = tid & 31;
    const int pos0 = *d_pos;
    const int t0 = (local && pos0 - window + 1 > 0) ? (pos0 - window + 1) : 0;
    const int n = pos0 - t0 + 1;
    const int chunk = (n + n_splits - 1) / n_splits;
    const int ts = t0 + sp * chunk;
    const int te = (ts + chunk < pos0 + 1) ? (ts + chunk) : (pos0 + 1);

    float *pout = part + (size_t)(h * n_splits + sp) * (hd + 2);
    if (ts >= te) {
        if (tid == 0) { pout[0] = -1e30f; pout[1] = 0.f; }
        return;
    }

    const int group = H / KV;
    const int g = h / group;
    const float tau = sdpa_tau(local, pos0, log_floor, log_alpha);
    const float scale = rsqrtf((float)hd);

    const float *qv = q + (size_t)h * hd;
    float qr[8], orv[8];
    const int vec4 = ((hd & 3) == 0 && (hd >> 2) <= 64);
    const int R = vec4 ? ((hd + 127) >> 7) : ((hd + 31) >> 5);
    sdpa_load_q_regs(qv, qr, orv, hd, lane, vec4, R);

    float mw = -1e30f;
    float lw = 0.f;
    const size_t elem_sz = KV_BF16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const char *Kh = (const char *)K_cache + (size_t)g * stride * hd * elem_sz;
    const char *Vh = (const char *)V_cache + (size_t)g * stride * hd * elem_sz;
    const void *Kb = k_cur ? (const void *)((const char *)k_cur + (size_t)g * hd * elem_sz) : nullptr;
    const void *Vb = v_cur ? (const void *)((const char *)v_cur + (size_t)g * hd * elem_sz) : nullptr;

    const int t_rel_raw = (ext > 0) ? (pos0 - ext + 1) : (pos0 + 1);
    int t_mid = (t_rel_raw > ts) ? t_rel_raw : ts;
    if (Kb != nullptr && t_mid > pos0) t_mid = pos0;
    if (t_mid > te) t_mid = te;

    if (ts < t_mid) {
        for (int t = ts + wid; t < t_mid; t += 4) {
            const size_t slot = (size_t)(local ? (t % stride) : t);
            const void *kp = (const void *)(Kh + slot * hd * elem_sz);
            const void *vp = (const void *)(Vh + slot * hd * elem_sz);
            float vr[8];
            float dp = sdpa_kv_dot_load<KV_BF16>(kp, vp, qr, vr, hd, lane, vec4, R);
            sdpa_online_update(tau * (dp * scale), mw, lw, orv, vr, vec4, R);
        }
    }

    __shared__ float s_rv[64];
    __shared__ float s_rl[256];
    if (t_mid < te) {
        const int use_srl = (dr <= 64 && ext > 0);
        const float *rv = rr + (size_t)h * dr;
        if (tid < dr && tid < 64) s_rv[tid] = rv[tid];
        __syncthreads();

        for (int tb = t_mid; tb < te; tb += 256) {
            const int tb_end = (tb + 256 < te) ? (tb + 256) : te;
            const int tn = tb_end - tb;
            const int dist_lo = pos0 - (tb_end - 1);
            if (use_srl) {
                for (int i = tid; i < tn; i += 128) {
                    int dist = dist_lo + i;
                    float acc = 0.f;
                    if (dist < ext) {
                        for (int d = 0; d < dr; d++) acc += s_rv[d] * relp[(size_t)d * ext + dist];
                    }
                    s_rl[i] = acc;
                }
                __syncthreads();
            }

            for (int t = tb + wid; t < tb_end; t += 4) {
                const int dist = pos0 - t;
                const size_t slot = (size_t)(local ? (t % stride) : t);
                const int is_cache = (Kb == nullptr || t < pos0);
                const void *kp = is_cache ? (const void *)(Kh + slot * hd * elem_sz) : Kb;
                const void *vp = is_cache ? (const void *)(Vh + slot * hd * elem_sz) : Vb;
                float vr[8];
                float dp = sdpa_kv_dot_load<KV_BF16>(kp, vp, qr, vr, hd, lane, vec4, R);
                float rel = 0.f;
                if (use_srl) {
                    rel = s_rl[dist - dist_lo];
                } else if (dist < ext) {
                    float rpart = 0.f;
                    for (int d = lane; d < dr; d += 32) {
                        float rvd = (d < 64) ? s_rv[d] : rv[d];
                        rpart += rvd * relp[(size_t)d * ext + dist];
                    }
                    rel = warp_all_sum(rpart);
                }
                sdpa_online_update(tau * (dp * scale + rel), mw, lw, orv, vr, vec4, R);
            }
            if (use_srl && tb + 256 < te) __syncthreads();
        }
    }

    __shared__ float s_m[4], s_l[4], s_o[4][256];
    if (!lane) { s_m[wid] = mw; s_l[wid] = lw; }
    sdpa_store_warp_smem(s_o[wid], orv, hd, lane, vec4, R);
    __syncthreads();

    if (wid == 0) {
        float m_blk = -1e30f;
        for (int w = 0; w < 4; w++) if (s_l[w] > 0.f) m_blk = fmaxf(m_blk, s_m[w]);
        float l_blk = 0.f, cw[4];
        for (int w = 0; w < 4; w++) {
            cw[w] = (s_l[w] > 0.f) ? expf(s_m[w] - m_blk) : 0.f;
            l_blk += s_l[w] * cw[w];
        }
        if (!lane) { pout[0] = m_blk; pout[1] = l_blk; }
        for (int d = lane; d < hd; d += 32) {
            pout[2 + d] = s_o[0][d] * cw[0] + s_o[1][d] * cw[1]
                        + s_o[2][d] * cw[2] + s_o[3][d] * cw[3];
        }
    }
}

__global__ void sdpa_s1_reduce_kernel(const float * __restrict__ part,
                                      const float * __restrict__ sk,
                                      const float * __restrict__ gt,
                                      float * __restrict__ ctx,
                                      int H, int hd, int n_splits) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    const float *base = part + (size_t)h * n_splits * (hd + 2);
    __shared__ float s_cw[INK2_SDPA_SPLITS_MAX];
    __shared__ float s_invd;
    if (tid == 0) {
        float sink_h = sk[h];
        float m_all = sink_h;
        for (int sp = 0; sp < n_splits; sp++) {
            float l = base[sp * (hd + 2) + 1];
            if (l > 0.f) m_all = fmaxf(m_all, base[sp * (hd + 2)]);
        }
        float den = expf(sink_h - m_all);
        for (int sp = 0; sp < n_splits; sp++) {
            float l = base[sp * (hd + 2) + 1];
            float cw = (l > 0.f) ? expf(base[sp * (hd + 2)] - m_all) : 0.f;
            s_cw[sp] = cw;
            den += l * cw;
        }
        s_invd = 1.f / den;
    }
    __syncthreads();
    float invd = s_invd;
    float *cx = ctx + (size_t)h * hd;
    const float *gr = gt + (size_t)h * hd;
    for (int d = tid; d < hd; d += blockDim.x) {
        float sum = 0.f;
        for (int sp = 0; sp < n_splits; sp++) {
            float cw = s_cw[sp];
            if (cw != 0.f) sum += base[sp * (hd + 2) + 2 + d] * cw;
        }
        cx[d] = (sum * invd) * ink2_sigmoid(gr[d]);
    }
}

template<int KV_BF16>
__global__ void kv_commit_s1_kernel(void * __restrict__ K_cache, void * __restrict__ V_cache,
                                    const void * __restrict__ k_cur, const void * __restrict__ v_cur,
                                    const int * __restrict__ d_pos, int KV, int hd, int stride, int local) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int kvdim = KV * hd;
    if (idx >= kvdim) return;
    int g = idx / hd;
    int d = idx % hd;
    int t = *d_pos;
    int slot = local ? (t % stride) : t;
    size_t dst_i = ((size_t)g * stride + slot) * hd + d;
    if (KV_BF16) {
        ((__nv_bfloat16 *)K_cache)[dst_i] = ((const __nv_bfloat16 *)k_cur)[idx];
        ((__nv_bfloat16 *)V_cache)[dst_i] = ((const __nv_bfloat16 *)v_cur)[idx];
    } else {
        ((float *)K_cache)[dst_i] = ((const float *)k_cur)[idx];
        ((float *)V_cache)[dst_i] = ((const float *)v_cur)[idx];
    }
}

/* Fused S=1 router GEMV (2 rows/block = 1 wave on 84 SMs!) + 128-thread 1-thread/expert top-K.
 * Grid = (E + 1) / 2, block = 128. Last block resets *rcnt = 0 (CUDA Graph replay-safe). */
template<int MODE>
__global__ void router_fused_s1_kernel(const void * __restrict__ W_raw,
                                       const float * __restrict__ S_ptr,
                                       const float * __restrict__ x,
                                       const float * __restrict__ rbias,
                                       float * __restrict__ logits,
                                       int * __restrict__ rcnt,
                                       int * __restrict__ sel,
                                       float * __restrict__ w,
                                       int I, int E, int K, float route_scale) {
    const int e0 = blockIdx.x * 2;
    if (e0 >= E) return;
    const int e1 = e0 + 1;
    const int has1 = (e1 < E);
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float acc0 = 0.f, acc1 = 0.f;

    if constexpr (MODE == 2) {
        int n16 = I >> 4, ng = I >> 5;
        const uint4 *w0 = reinterpret_cast<const uint4 *>((const int8_t *)W_raw + (size_t)e0 * I);
        const uint4 *w1 = has1 ? reinterpret_cast<const uint4 *>((const int8_t *)W_raw + (size_t)e1 * I) : nullptr;
        const float *s0 = S_ptr + (size_t)e0 * ng;
        const float *s1 = has1 ? (S_ptr + (size_t)e1 * ng) : nullptr;
        const float4 *xv = reinterpret_cast<const float4 *>(x);
        for (int g = tid; g < n16; g += 128) {
            float4 x0 = __ldg(xv + g * 4);
            float4 x1 = __ldg(xv + g * 4 + 1);
            float4 x2 = __ldg(xv + g * 4 + 2);
            float4 x3 = __ldg(xv + g * 4 + 3);
            acc0 += dot16_s8_f32(w0[g], x0, x1, x2, x3) * s0[g >> 1];
            if (has1) acc1 += dot16_s8_f32(w1[g], x0, x1, x2, x3) * s1[g >> 1];
        }
    } else if constexpr (MODE == 1) {
        const __nv_bfloat16 *w0 = (const __nv_bfloat16 *)W_raw + (size_t)e0 * I;
        const __nv_bfloat16 *w1 = has1 ? ((const __nv_bfloat16 *)W_raw + (size_t)e1 * I) : nullptr;
        if ((I & 7) == 0) {
            int n8 = I >> 3;
            const uint4 *w0v = reinterpret_cast<const uint4 *>(w0);
            const uint4 *w1v = reinterpret_cast<const uint4 *>(w1);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = tid; i < n8; i += 128) {
                float4 x0 = __ldg(xv + i * 2);
                float4 x1 = __ldg(xv + i * 2 + 1);
                acc0 += dot8_bf16_f32(w0v[i], x0, x1);
                if (has1) acc1 += dot8_bf16_f32(w1v[i], x0, x1);
            }
        } else {
            for (int i = tid; i < I; i += 128) {
                float xv = __ldg(x + i);
                acc0 += __bfloat162float(w0[i]) * xv;
                if (has1) acc1 += __bfloat162float(w1[i]) * xv;
            }
        }
    } else {
        const float *w0 = (const float *)W_raw + (size_t)e0 * I;
        const float *w1 = has1 ? ((const float *)W_raw + (size_t)e1 * I) : nullptr;
        if ((I & 3) == 0) {
            int n4 = I >> 2;
            const float4 *w0v = reinterpret_cast<const float4 *>(w0);
            const float4 *w1v = reinterpret_cast<const float4 *>(w1);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            for (int i = tid; i < n4; i += 128) {
                float4 a = w0v[i], b = __ldg(xv + i);
                acc0 += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                if (has1) {
                    float4 c = w1v[i];
                    acc1 += c.x * b.x + c.y * b.y + c.z * b.z + c.w * b.w;
                }
            }
        } else {
            for (int i = tid; i < I; i += 128) {
                float xv = __ldg(x + i);
                acc0 += w0[i] * xv;
                if (has1) acc1 += w1[i] * xv;
            }
        }
    }

    acc0 = warp_sum(acc0);
    if (has1) acc1 = warp_sum(acc1);
    __shared__ float sm[2][4];
    __shared__ int s_last;
    if (!lane) { sm[0][wid] = acc0; sm[1][wid] = acc1; }
    __syncthreads();
    if (wid == 0) {
        float t0 = warp_sum((lane < 4) ? sm[0][lane] : 0.f);
        float t1 = has1 ? warp_sum((lane < 4) ? sm[1][lane] : 0.f) : 0.f;
        if (!lane) {
            logits[e0] = t0;
            if (has1) logits[e1] = t1;
            __threadfence();
            int done = atomicAdd(rcnt, 1) + 1;
            s_last = (done == (int)gridDim.x) ? 1 : 0;
        }
    }
    __syncthreads();
    if (!s_last) return;

    if (tid == 0) *rcnt = 0;

    /* 128 threads, 1 thread per expert (E <= 128): 1-element registers, 4-warp parallel top-K */
    float sc = 0.f, ch = -1e30f;
    int used = 1;
    if (tid < E) {
        sc = ink2_sigmoid(__ldcg(&logits[tid]));
        ch = sc + rbias[tid];
        used = 0;
    }

    __shared__ float s_wv[4];
    __shared__ int s_we[4];
    __shared__ int s_wcnt[4];
    for (int a = 0; a < K; a++) {
        int best = used ? -1 : tid;
        float bestv = used ? -1e30f : ch;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bestv, off);
            int oe = __shfl_xor_sync(0xffffffffu, best, off);
            if (oe >= 0 && (best < 0 || ov > bestv || (ov == bestv && oe < best))) {
                bestv = ov;
                best = oe;
            }
        }
        if (!lane) { s_wv[wid] = bestv; s_we[wid] = best; }
        __syncthreads();
        int gbest = s_we[0];
        float gbestv = s_wv[0];
        #pragma unroll
        for (int j = 1; j < 4; j++) {
            int oe = s_we[j];
            float ov = s_wv[j];
            if (oe >= 0 && (gbest < 0 || ov > gbestv || (ov == gbestv && oe < gbest))) {
                gbestv = ov;
                gbest = oe;
            }
        }
        if (gbest < 0) {
            /* Fallback: lowest unused expert across 4 warps */
            uint32_t av = __ballot_sync(0xffffffffu, !used);
            if (!lane) s_we[wid] = av ? (wid * 32 + (__ffs((int)av) - 1)) : -1;
            __syncthreads();
            for (int j = 0; j < 4; j++) {
                if (s_we[j] >= 0) { gbest = s_we[j]; break; }
            }
        }
        if (tid == gbest) used = 1;
        __syncthreads();
    }

    int picked = (tid < E && used);
    float wsum = warp_sum(picked ? sc : 0.f);
    uint32_t pm = __ballot_sync(0xffffffffu, picked);
    if (!lane) {
        s_wv[wid] = wsum;
        s_wcnt[wid] = __popc(pm);
    }
    __syncthreads();

    float sum = s_wv[0] + s_wv[1] + s_wv[2] + s_wv[3];
    if (!(sum > 0.f)) sum = 1e-20f;
    if (picked) {
        int base = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) if (j < wid) base += s_wcnt[j];
        const uint32_t lmask = (lane == 0) ? 0u : ((1u << lane) - 1u);
        int pos = base + __popc(pm & lmask);
        sel[pos] = tid;
        w[pos] = sc * (route_scale / sum);
    }
}

/* ---------------- MoE routing & grouping on GPU ---------------- */
__global__ void route_topk_kernel(const float * __restrict__ logits, const float * __restrict__ rbias,
                                  int * __restrict__ sel, float * __restrict__ w,
                                  int * __restrict__ cnt,
                                  int S, int E, int K, float route_scale) {
    int s = blockIdx.x;
    if (s >= S) return;
    __shared__ float s_score[1024];
    __shared__ float s_choice[1024];
    __shared__ unsigned char s_used[1024];
    const float *lg = logits + (size_t)s * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float sc = ink2_sigmoid(lg[e]);
        s_score[e] = sc;
        s_choice[e] = sc + rbias[e];
        s_used[e] = 0;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        for (int a = 0; a < K; a++) {
            int best = -1;
            float bestv = -1e30f;
            for (int e = lane; e < E; e += 32) {
                if (!s_used[e]) {
                    float v = s_choice[e];
                    if (best < 0 || v > bestv) { best = e; bestv = v; }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bestv, off);
                int oe = __shfl_xor_sync(0xffffffffu, best, off);
                if (oe >= 0 && (best < 0 || ov > bestv || (ov == bestv && oe < best))) {
                    bestv = ov;
                    best = oe;
                }
            }
            if (lane == 0) {
                if (best < 0) {
                    for (int e = 0; e < E; e++) if (!s_used[e]) { best = e; break; }
                }
                s_used[best] = 1;
            }
            __syncwarp();
        }
        if (lane == 0) {
            int k = 0;
            float sum = 0.f;
            int *sel_s = sel + (size_t)s * K;
            float *w_s = w + (size_t)s * K;
            for (int e = 0; e < E; e++) {
                if (s_used[e]) {
                    sel_s[k] = e;
                    w_s[k] = s_score[e];
                    sum += s_score[e];
                    if (cnt) atomicAdd(&cnt[e], 1);
                    k++;
                }
            }
            if (!(sum > 0.f)) sum = 1e-20f;
            float sc = route_scale / sum;
            for (int a = 0; a < K; a++) w_s[a] *= sc;
        }
    }
}

__global__ void prefix_sum_experts_kernel(const int * __restrict__ cnt, int * __restrict__ beg,
                                          int * __restrict__ act_e,
                                          int * __restrict__ tile_e, int * __restrict__ tile_m0,
                                          int * __restrict__ ntiles, int E) {
    if (threadIdx.x == 0) {
        int acc = 0, nact = 0, nt = 0;
        for (int e = 0; e < E; e++) {
            int c = cnt[e];
            beg[e] = acc;
            acc += c;
            if (c > 0) {
                act_e[1 + nact++] = e;
                if (tile_e) {
                    for (int m0 = 0; m0 < c; m0 += 128) {
                        tile_e[nt] = e;
                        tile_m0[nt] = m0;
                        nt++;
                    }
                }
            }
        }
        act_e[0] = nact;
        if (ntiles) *ntiles = nt;
    }
}

__global__ void build_scatter_idx_kernel(const int * __restrict__ sel, const int * __restrict__ beg,
                                         const int * __restrict__ cnt,
                                         int * __restrict__ grow, int * __restrict__ rowof,
                                         int S, int K) {
    /* 1 block (128 threads = 4 warps) per expert e = blockIdx.x:
     * ballot+popc scan across all SMs gives 100% bit-identical ascending-i order in ~5 us. */
    const int e = blockIdx.x;
    if (cnt[e] == 0) return;
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 */
    const int lane = tid & 31;
    const int T = S * K;
    int base = beg[e];
    __shared__ int s_wcnt[4];
    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

    for (int t0 = 0; t0 < T; t0 += 128) {
        int i = t0 + tid;
        int match = (i < T) && (sel[i] == e);
        uint32_t m = __ballot_sync(0xffffffffu, match);
        if (!lane) s_wcnt[wid] = __popc(m);
        __syncthreads();
        int w_off = 0;
        #pragma unroll
        for (int w = 0; w < 4; w++) if (w < wid) w_off += s_wcnt[w];
        if (match) {
            int pos = base + w_off + __popc(m & lane_mask);
            grow[pos] = i / K;
            rowof[i] = pos;
        }
        base += s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3];
        __syncthreads();
    }
}

__global__ void gather_rows_f32_and_bf16_kernel(float * __restrict__ xg_f32,
                                                __nv_bfloat16 * __restrict__ xg_bf16,
                                                const float * __restrict__ x,
                                                const int * __restrict__ grow,
                                                int T, int D, int write_bf16) {
    if ((D & 3) == 0) {
        int n4 = D >> 2;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (size_t)T * n4) return;
        int r = (int)(idx / n4), d4 = (int)(idx % n4);
        float4 v = reinterpret_cast<const float4 *>(x)[(size_t)grow[r] * n4 + d4];
        if (xg_f32) reinterpret_cast<float4 *>(xg_f32)[idx] = v;
        if (write_bf16) {
            __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
            __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
            uint2 q; memcpy(&q.x, &a, 4); memcpy(&q.y, &b, 4);
            reinterpret_cast<uint2 *>(xg_bf16)[idx] = q;
        }
        return;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * D;
    if (idx >= tot) return;
    int r = (int)(idx / D);
    int d = (int)(idx % D);
    float v = x[(size_t)grow[r] * D + d];
    if (xg_f32) xg_f32[idx] = v;
    if (write_bf16) xg_bf16[idx] = __float2bfloat16_rn(v);
}

/* ---------------- MoE S=1 fused kernels (ALL 5 expert formats, pure ALU + __ldg) ---------------- */
template<int FMT>
__device__ __forceinline__ float dot_expert_row(const void * __restrict__ Q,
                                                const void * __restrict__ S_ptr,
                                                float alpha,
                                                const float * __restrict__ x,
                                                int e, int row, int O_rows, int Ic, int lane) {
    float acc = 0.f;
    if constexpr (FMT == INK2_XF_Q4) {
        int nb = Ic >> 1;
        const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O_rows + row) * nb;
        float sc = ((const float *)S_ptr)[(size_t)e * O_rows + row];
        if ((nb & 7) == 0) {
            /* uint2 = 8 bytes = 16 weights = 4 float4s (256B coalesced per warp, all 32 lanes active at I=768) */
            const uint2 *wv = reinterpret_cast<const uint2 *>(w);
            int n8 = nb >> 3;
            for (int g = lane; g < n8; g += 32) {
                uint2 v = wv[g];
                const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                acc += dot_u32_q4(v.x, xv[0], xv[1]) + dot_u32_q4(v.y, xv[2], xv[3]);
            }
        } else {
            for (int b = lane; b < nb; b += 32) {
                unsigned char by = w[b];
                acc += x[2 * b] * (float)((int)(by & 0xF) - 8)
                     + x[2 * b + 1] * (float)((int)(by >> 4) - 8);
            }
        }
        return warp_sum(acc) * sc;
    } else if constexpr (FMT == INK2_XF_Q4G64) {
        int nb = Ic >> 1, ng = Ic >> 6;
        const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O_rows + row) * nb;
        const float *sc = (const float *)S_ptr + ((size_t)e * O_rows + row) * ng;
        if ((nb & 15) == 0) {
            const uint4 *wv = reinterpret_cast<const uint4 *>(w);
            int n16 = nb >> 4;
            for (int g = lane; g < n16; g += 32) {
                uint4 v = wv[g];
                const float4 *x0 = reinterpret_cast<const float4 *>(x + ((g >> 1) << 6) + ((g & 1) << 4));
                const float4 *x1 = x0 + 8; /* +32 floats */
                float sub = dot_u32_q4g64(v.x, x0[0], x1[0]) + dot_u32_q4g64(v.y, x0[1], x1[1])
                          + dot_u32_q4g64(v.z, x0[2], x1[2]) + dot_u32_q4g64(v.w, x0[3], x1[3]);
                acc += sub * sc[g >> 1];
            }
        } else {
            for (int b = lane; b < nb; b += 32) {
                unsigned char by = w[b];
                int blk = b >> 5, off = b & 31;
                acc += (x[(blk << 6) + off]      * (float)((int)(by & 0xF) - 8)
                      + x[(blk << 6) + 32 + off] * (float)((int)(by >> 4)  - 8)) * sc[blk];
            }
        }
        return warp_sum(acc);
    } else if constexpr (FMT == INK2_XF_NVFP4) {
        int nb = Ic >> 1, ns = Ic >> 4;
        const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O_rows + row) * nb;
        const unsigned char *bs = (const unsigned char *)S_ptr + ((size_t)e * O_rows + row) * ns;
        if ((nb & 7) == 0) {
            const float fp4_lut = dev_fp4((uint32_t)(lane & 15));
            const uint2 *wv = reinterpret_cast<const uint2 *>(w);
            int n8 = nb >> 3;
            const float4 z4 = {0.f, 0.f, 0.f, 0.f};
            for (int g0 = 0; g0 < n8; g0 += 32) {
                int g = g0 + lane, ok = (g < n8);
                uint2 v = ok ? wv[g] : make_uint2(0u, 0u);
                float4 x0 = z4, x1 = z4, x2 = z4, x3 = z4;
                float s = 0.f;
                if (ok) {
                    const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                    x0 = __ldg(xv); x1 = __ldg(xv + 1); x2 = __ldg(xv + 2); x3 = __ldg(xv + 3);
                    s = dev_e4m3(bs[g]);
                }
                acc += (dot_u32_fp4_shfl(v.x, x0, x1, fp4_lut) + dot_u32_fp4_shfl(v.y, x2, x3, fp4_lut)) * s;
            }
        } else {
            for (int b = lane; b < nb; b += 32) {
                unsigned char by = w[b];
                float s = dev_e4m3(bs[b >> 3]);
                acc += (x[2 * b] * dev_fp4(by & 0xF) + x[2 * b + 1] * dev_fp4(by >> 4)) * s;
            }
        }
        return warp_sum(acc) * alpha;
    } else if constexpr (FMT == INK2_XF_MXFP8) {
        int ns = Ic >> 5;
        const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O_rows + row) * Ic;
        const unsigned char *bs = (const unsigned char *)S_ptr + ((size_t)e * O_rows + row) * ns;
        if ((Ic & 15) == 0) {
            const uint4 *wv = reinterpret_cast<const uint4 *>(w);
            int n16 = Ic >> 4;
            for (int g = lane; g < n16; g += 32) {
                uint4 v = wv[g];
                const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                float s = dev_ue8m0(bs[g >> 1]);
                float sub = dot_u32_e4m3(v.x, xv[0]) + dot_u32_e4m3(v.y, xv[1])
                          + dot_u32_e4m3(v.z, xv[2]) + dot_u32_e4m3(v.w, xv[3]);
                acc += sub * s;
            }
        } else {
            for (int c = lane; c < Ic; c += 32)
                acc += x[c] * dev_e4m3(w[c]) * dev_ue8m0(bs[c >> 5]);
        }
        return warp_sum(acc);
    } else { /* INK2_XF_F32 */
        const float *w = (const float *)Q + ((size_t)e * O_rows + row) * Ic;
        if ((Ic & 3) == 0) {
            const float4 *wv = reinterpret_cast<const float4 *>(w);
            const float4 *xv = reinterpret_cast<const float4 *>(x);
            int n4 = Ic >> 2;
            for (int i = lane; i < n4; i += 32) {
                float4 a = wv[i], b = xv[i];
                acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int c = lane; c < Ic; c += 32) acc += w[c] * x[c];
        }
        return warp_sum(acc);
    }
}

/* S=1 Launch 1: zero-smem, zero-barrier fused gate+up GEMV (L1/L2 __ldg x broadcast, 100% occupancy) + SwiGLU */
template<int FMT>
__global__ void moe_gu_glu_s1_kernel(const void * __restrict__ Q_gu, const void * __restrict__ S_gu,
                                     const float * __restrict__ al_gu,
                                     const float * __restrict__ x,
                                     const int * __restrict__ sel,
                                     float * __restrict__ glu,
                                     int D, int I, float gc, float uc) {
    int k = blockIdx.y;
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= I) return;
    int e = sel[k];
    float alpha = (FMT == INK2_XF_NVFP4) ? al_gu[e] : 1.f;
    float gv = 0.f, uv = 0.f;

    if constexpr (FMT == INK2_XF_Q4) {
        int nb = D >> 1;
        if ((nb & 7) == 0) {
            const uint2 *wg = reinterpret_cast<const uint2 *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + o) * nb);
            const uint2 *wu = reinterpret_cast<const uint2 *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + I + o) * nb);
            int n8 = nb >> 3;
            for (int g = lane; g < n8; g += 32) {
                const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                uint2 vg = __ldcs(wg + g), vu = __ldcs(wu + g);
                gv += dot_u32_q4(vg.x, x0, x1) + dot_u32_q4(vg.y, x2, x3);
                uv += dot_u32_q4(vu.x, x0, x1) + dot_u32_q4(vu.y, x2, x3);
            }
            gv = warp_sum(gv) * ((const float *)S_gu)[(size_t)e * 2 * I + o];
            uv = warp_sum(uv) * ((const float *)S_gu)[(size_t)e * 2 * I + I + o];
        } else {
            gv = dot_expert_row<FMT>(Q_gu, S_gu, alpha, x, e, o, 2 * I, D, lane);
            uv = dot_expert_row<FMT>(Q_gu, S_gu, alpha, x, e, I + o, 2 * I, D, lane);
        }
    } else if constexpr (FMT == INK2_XF_NVFP4) {
        int nb = D >> 1, ns = D >> 4;
        if ((nb & 7) == 0) {
            const float fp4_lut = dev_fp4((uint32_t)(lane & 15));
            const uint2 *wg = reinterpret_cast<const uint2 *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + o) * nb);
            const uint2 *wu = reinterpret_cast<const uint2 *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + I + o) * nb);
            const unsigned char *sg = (const unsigned char *)S_gu + ((size_t)e * 2 * I + o) * ns;
            const unsigned char *su = (const unsigned char *)S_gu + ((size_t)e * 2 * I + I + o) * ns;
            int n8 = nb >> 3;
            const float4 z4 = {0.f, 0.f, 0.f, 0.f};
            for (int g0 = 0; g0 < n8; g0 += 32) {
                int g = g0 + lane, ok = (g < n8);
                uint2 vg = ok ? __ldcs(wg + g) : make_uint2(0u, 0u);
                uint2 vu = ok ? __ldcs(wu + g) : make_uint2(0u, 0u);
                float4 x0 = z4, x1 = z4, x2 = z4, x3 = z4;
                float s_g = 0.f, s_u = 0.f;
                if (ok) {
                    const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                    x0 = __ldg(xv); x1 = __ldg(xv + 1); x2 = __ldg(xv + 2); x3 = __ldg(xv + 3);
                    s_g = dev_e4m3(__ldcs(sg + g));
                    s_u = dev_e4m3(__ldcs(su + g));
                }
                gv += (dot_u32_fp4_shfl(vg.x, x0, x1, fp4_lut) + dot_u32_fp4_shfl(vg.y, x2, x3, fp4_lut)) * s_g;
                uv += (dot_u32_fp4_shfl(vu.x, x0, x1, fp4_lut) + dot_u32_fp4_shfl(vu.y, x2, x3, fp4_lut)) * s_u;
            }
            gv = warp_sum(gv) * alpha;
            uv = warp_sum(uv) * alpha;
        } else {
            gv = dot_expert_row<FMT>(Q_gu, S_gu, alpha, x, e, o, 2 * I, D, lane);
            uv = dot_expert_row<FMT>(Q_gu, S_gu, alpha, x, e, I + o, 2 * I, D, lane);
        }
    } else if constexpr (FMT == INK2_XF_MXFP8) {
        int ns = D >> 5;
        if ((D & 15) == 0) {
            const uint4 *wg = reinterpret_cast<const uint4 *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + o) * D);
            const uint4 *wu = reinterpret_cast<const uint4 *>((const unsigned char *)Q_gu + ((size_t)e * 2 * I + I + o) * D);
            const unsigned char *sg = (const unsigned char *)S_gu + ((size_t)e * 2 * I + o) * ns;
            const unsigned char *su = (const unsigned char *)S_gu + ((size_t)e * 2 * I + I + o) * ns;
            int n16 = D >> 4;
            for (int g = lane; g < n16; g += 32) {
                const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                uint4 vg = __ldcs(wg + g), vu = __ldcs(wu + g);
                float s_g = dev_ue8m0(__ldcs(sg + (g >> 1)));
                float s_u = dev_ue8m0(__ldcs(su + (g >> 1)));
                gv += (dot_u32_e4m3(vg.x, x0) + dot_u32_e4m3(vg.y, x1) +
                       dot_u32_e4m3(vg.z, x2) + dot_u32_e4m3(vg.w, x3)) * s_g;
                uv += (dot_u32_e4m3(vu.x, x0) + dot_u32_e4m3(vu.y, x1) +
                       dot_u32_e4m3(vu.z, x2) + dot_u32_e4m3(vu.w, x3)) * s_u;
            }
            gv = warp_sum(gv);
            uv = warp_sum(uv);
        } else {
            gv = dot_expert_row<FMT>(Q_gu, S_gu, alpha, x, e, o, 2 * I, D, lane);
            uv = dot_expert_row<FMT>(Q_gu, S_gu, alpha, x, e, I + o, 2 * I, D, lane);
        }
    } else {
        gv = dot_expert_row<FMT>(Q_gu, S_gu, alpha, x, e, o, 2 * I, D, lane);
        uv = dot_expert_row<FMT>(Q_gu, S_gu, alpha, x, e, I + o, 2 * I, D, lane);
    }
    if (!lane) glu[(size_t)k * I + o] = ink2_glu_scalar(gv, uv, gc, uc);
}

/* S=1 Launch 2: down GEMV + weighted reduce (2 rows/block + 4-way K-split + 8 weights/lane = 0 idle lanes).
 * Grid = (D + 1) / 2, block = 128 (4 warps cooperate on 2 output rows across 4 K-splits). */
template<int FMT>
__global__ void moe_dn_reduce_s1_kernel(const void * __restrict__ Q_dn, const void * __restrict__ S_dn,
                                        const float * __restrict__ al_dn,
                                        const float * __restrict__ glu,
                                        const int * __restrict__ sel, const float * __restrict__ w,
                                        float * __restrict__ out,
                                        int K, int I, int D) {
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 -> 4-way K-split */
    const int lane = tid & 31;
    const int d0 = blockIdx.x * 2;
    const int d1 = d0 + 1;
    const int has0 = (d0 < D);
    const int has1 = (d1 < D);

    __shared__ int s_sel[32];
    __shared__ float s_w[32];
    __shared__ float s_al[32];
    __shared__ float s_pair[4][2];

    const int use_smem_k = (K <= 32);
    if (use_smem_k && tid < K) {
        int e = sel[tid];
        s_sel[tid] = e;
        s_w[tid] = w[tid];
        s_al[tid] = (FMT == INK2_XF_NVFP4) ? al_dn[e] : 1.f;
    }
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f;
    int did_fast = 0;

    if (has0) {
        if constexpr (FMT == INK2_XF_NVFP4) {
            if ((I & 15) == 0) {
                did_fast = 1;
                const int nb = I >> 1, ns = I >> 4, n8 = nb >> 3;
                const float fp4_lut = dev_fp4((uint32_t)(lane & 15));
                const float4 z4 = {0.f, 0.f, 0.f, 0.f};
                for (int k = wid; k < K; k += 4) {
                    int e = use_smem_k ? s_sel[k] : sel[k];
                    float wk = use_smem_k ? (s_w[k] * s_al[k]) : (w[k] * al_dn[e]);
                    const float *xk = glu + (size_t)k * I;
                    const uint2 *w0 = reinterpret_cast<const uint2 *>((const unsigned char *)Q_dn + ((size_t)e * D + d0) * nb);
                    const uint2 *w1 = has1 ? reinterpret_cast<const uint2 *>((const unsigned char *)Q_dn + ((size_t)e * D + d1) * nb) : nullptr;
                    const unsigned char *s0 = (const unsigned char *)S_dn + ((size_t)e * D + d0) * ns;
                    const unsigned char *s1 = has1 ? ((const unsigned char *)S_dn + ((size_t)e * D + d1) * ns) : nullptr;
                    float sub0 = 0.f, sub1 = 0.f;
                    for (int g0 = 0; g0 < n8; g0 += 32) {
                        int g = g0 + lane, ok = (g < n8);
                        float4 x0 = z4, x1 = z4, x2 = z4, x3 = z4;
                        uint2 v0 = make_uint2(0u, 0u), v1 = make_uint2(0u, 0u);
                        float sc0 = 0.f, sc1 = 0.f;
                        if (ok) {
                            const float4 *xv = reinterpret_cast<const float4 *>(xk + (g << 4));
                            x0 = __ldg(xv); x1 = __ldg(xv + 1); x2 = __ldg(xv + 2); x3 = __ldg(xv + 3);
                            v0 = __ldcs(w0 + g); sc0 = dev_e4m3(__ldcs(s0 + g));
                            if (has1) { v1 = __ldcs(w1 + g); sc1 = dev_e4m3(__ldcs(s1 + g)); }
                        }
                        sub0 += (dot_u32_fp4_shfl(v0.x, x0, x1, fp4_lut) + dot_u32_fp4_shfl(v0.y, x2, x3, fp4_lut)) * sc0;
                        if (has1)
                            sub1 += (dot_u32_fp4_shfl(v1.x, x0, x1, fp4_lut) + dot_u32_fp4_shfl(v1.y, x2, x3, fp4_lut)) * sc1;
                    }
                    acc0 += sub0 * wk;
                    if (has1) acc1 += sub1 * wk;
                }
            }
        } else if constexpr (FMT == INK2_XF_Q4) {
            if ((I & 15) == 0) {
                did_fast = 1;
                const int nb = I >> 1, n8 = nb >> 3;
                for (int k = wid; k < K; k += 4) {
                    int e = use_smem_k ? s_sel[k] : sel[k];
                    float wk = use_smem_k ? s_w[k] : w[k];
                    const float *xk = glu + (size_t)k * I;
                    const uint2 *w0 = reinterpret_cast<const uint2 *>((const unsigned char *)Q_dn + ((size_t)e * D + d0) * nb);
                    const uint2 *w1 = has1 ? reinterpret_cast<const uint2 *>((const unsigned char *)Q_dn + ((size_t)e * D + d1) * nb) : nullptr;
                    float sc0 = ((const float *)S_dn)[(size_t)e * D + d0] * wk;
                    float sc1 = has1 ? (((const float *)S_dn)[(size_t)e * D + d1] * wk) : 0.f;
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
            }
        } else if constexpr (FMT == INK2_XF_MXFP8) {
            if ((I & 15) == 0) {
                did_fast = 1;
                const int ns = I >> 5, n16 = I >> 4;
                for (int k = wid; k < K; k += 4) {
                    int e = use_smem_k ? s_sel[k] : sel[k];
                    float wk = use_smem_k ? s_w[k] : w[k];
                    const float *xk = glu + (size_t)k * I;
                    const uint4 *w0 = reinterpret_cast<const uint4 *>((const unsigned char *)Q_dn + ((size_t)e * D + d0) * I);
                    const uint4 *w1 = has1 ? reinterpret_cast<const uint4 *>((const unsigned char *)Q_dn + ((size_t)e * D + d1) * I) : nullptr;
                    const unsigned char *s0 = (const unsigned char *)S_dn + ((size_t)e * D + d0) * ns;
                    const unsigned char *s1 = has1 ? ((const unsigned char *)S_dn + ((size_t)e * D + d1) * ns) : nullptr;
                    float sub0 = 0.f, sub1 = 0.f;
                    for (int g = lane; g < n16; g += 32) {
                        const float4 *xv = reinterpret_cast<const float4 *>(xk + (g << 4));
                        float4 x0 = __ldg(xv), x1 = __ldg(xv + 1), x2 = __ldg(xv + 2), x3 = __ldg(xv + 3);
                        uint4 v0 = __ldcs(w0 + g);
                        sub0 += (dot_u32_e4m3(v0.x, x0) + dot_u32_e4m3(v0.y, x1) +
                                 dot_u32_e4m3(v0.z, x2) + dot_u32_e4m3(v0.w, x3)) * dev_ue8m0(__ldcs(s0 + (g >> 1)));
                        if (has1) {
                            uint4 v1 = __ldcs(w1 + g);
                            sub1 += (dot_u32_e4m3(v1.x, x0) + dot_u32_e4m3(v1.y, x1) +
                                     dot_u32_e4m3(v1.z, x2) + dot_u32_e4m3(v1.w, x3)) * dev_ue8m0(__ldcs(s1 + (g >> 1)));
                        }
                    }
                    acc0 += sub0 * wk;
                    if (has1) acc1 += sub1 * wk;
                }
            }
        }

        if (did_fast) {
            acc0 = warp_sum(acc0);
            if (has1) acc1 = warp_sum(acc1);
        } else {
            for (int k = wid; k < K; k += 4) {
                int e = use_smem_k ? s_sel[k] : sel[k];
                float wk = use_smem_k ? s_w[k] : w[k];
                float alpha = (FMT == INK2_XF_NVFP4) ? (use_smem_k ? s_al[k] : al_dn[e]) : 1.f;
                float v0 = dot_expert_row<FMT>(Q_dn, S_dn, alpha, glu + (size_t)k * I, e, d0, D, I, lane);
                if (!lane) acc0 += wk * v0;
                if (has1) {
                    float v1 = dot_expert_row<FMT>(Q_dn, S_dn, alpha, glu + (size_t)k * I, e, d1, D, I, lane);
                    if (!lane) acc1 += wk * v1;
                }
            }
        }
    }

    if (!lane) {
        s_pair[wid][0] = acc0;
        s_pair[wid][1] = acc1;
    }
    __syncthreads();
    if (wid == 0 && !lane && has0) {
        out[d0] = s_pair[0][0] + s_pair[1][0] + s_pair[2][0] + s_pair[3][0];
        if (has1) out[d1] = s_pair[0][1] + s_pair[1][1] + s_pair[2][1] + s_pair[3][1];
    }
}

/* ---------------- MoE S>1 grouped kernels (Tensor Core + 2x2 micro-tile warp) ---------------- */
/* 2 output rows/warp (o0, o1) x 1 or 2 tokens per step, active-expert-indexed via act_e:
 * - Zero idle lanes on both Ic=2304 (9x32) and Ic=768 (3x32) with 8 weights/lane (uint32 FP4/Q4, uint2 MXFP8).
 * - Only 4 float accumulators (c00, c01, c10, c11) -> high SM occupancy with __launch_bounds__(128).
 * - Shares X loads across 2 rows AND shares W loads across 2 tokens! */
template<int FMT>
__global__ __launch_bounds__(128)
void moe_group_warp_kernel(const void * __restrict__ Q, const void * __restrict__ S_ptr,
                           const float * __restrict__ al,
                           const float * __restrict__ X, float * __restrict__ Y,
                           const int * __restrict__ beg_arr, const int * __restrict__ cnt_arr,
                           const int * __restrict__ act_e,
                           int Ic, int O) {
    int nact = act_e[0];
    if ((int)blockIdx.y >= nact) return;
    int e = act_e[1 + blockIdx.y];
    int n = cnt_arr[e];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o0 = (blockIdx.x * 4 + wid) * 2;
    if (o0 >= O) return;
    int o1 = o0 + 1;
    int has1 = (o1 < O);
    int beg = beg_arr[e];
    float alpha = (FMT == INK2_XF_NVFP4) ? al[e] : 1.f;

    if constexpr (FMT == INK2_XF_NVFP4) {
        if ((Ic & 15) == 0) {
            const int nb = Ic >> 1, ns = Ic >> 4, n4 = Ic >> 3;
            const uint32_t *w0 = reinterpret_cast<const uint32_t *>((const unsigned char *)Q + ((size_t)e * O + o0) * nb);
            const uint32_t *w1 = has1 ? reinterpret_cast<const uint32_t *>((const unsigned char *)Q + ((size_t)e * O + o1) * nb) : nullptr;
            const unsigned char *s0 = (const unsigned char *)S_ptr + ((size_t)e * O + o0) * ns;
            const unsigned char *s1 = has1 ? ((const unsigned char *)S_ptr + ((size_t)e * O + o1) * ns) : nullptr;
            const float fp4_lut = dev_fp4((uint32_t)(lane & 15));
            const float4 z4 = {0.f, 0.f, 0.f, 0.f};
            for (int j0 = 0; j0 < n; j0 += 2) {
                int has_t1 = (j0 + 1 < n);
                const float *xa = X + (size_t)(beg + j0) * Ic;
                const float *xb = has_t1 ? (xa + Ic) : nullptr;
                float c00 = 0.f, c10 = 0.f, c01 = 0.f, c11 = 0.f;
                if ((n4 & 31) == 0) {
                    for (int g = lane; g < n4; g += 32) {
                        uint32_t v0 = __ldcs(w0 + g);
                        float sc0 = dev_e4m3(__ldcs(s0 + (g >> 1)));
                        uint32_t v1 = has1 ? __ldcs(w1 + g) : 0u;
                        float sc1 = has1 ? dev_e4m3(__ldcs(s1 + (g >> 1))) : 0.f;
                        const float4 *xav = reinterpret_cast<const float4 *>(xa + (g << 3));
                        float4 a0 = __ldg(xav), a1 = __ldg(xav + 1);
                        c00 += dot_u32_fp4_shfl(v0, a0, a1, fp4_lut) * sc0;
                        if (has1) c10 += dot_u32_fp4_shfl(v1, a0, a1, fp4_lut) * sc1;
                        if (has_t1) {
                            const float4 *xbv = reinterpret_cast<const float4 *>(xb + (g << 3));
                            float4 b0 = __ldg(xbv), b1 = __ldg(xbv + 1);
                            c01 += dot_u32_fp4_shfl(v0, b0, b1, fp4_lut) * sc0;
                            if (has1) c11 += dot_u32_fp4_shfl(v1, b0, b1, fp4_lut) * sc1;
                        }
                    }
                } else {
                    for (int g0 = 0; g0 < n4; g0 += 32) {
                        int g = g0 + lane, ok = (g < n4);
                        uint32_t v0 = ok ? __ldcs(w0 + g) : 0u;
                        float sc0 = ok ? dev_e4m3(__ldcs(s0 + (g >> 1))) : 0.f;
                        uint32_t v1 = (ok && has1) ? __ldcs(w1 + g) : 0u;
                        float sc1 = (ok && has1) ? dev_e4m3(__ldcs(s1 + (g >> 1))) : 0.f;
                        float4 a0 = z4, a1 = z4;
                        if (ok) {
                            const float4 *xav = reinterpret_cast<const float4 *>(xa + (g << 3));
                            a0 = __ldg(xav); a1 = __ldg(xav + 1);
                        }
                        c00 += dot_u32_fp4_shfl(v0, a0, a1, fp4_lut) * sc0;
                        if (has1) c10 += dot_u32_fp4_shfl(v1, a0, a1, fp4_lut) * sc1;
                        if (has_t1) {
                            float4 b0 = z4, b1 = z4;
                            if (ok) {
                                const float4 *xbv = reinterpret_cast<const float4 *>(xb + (g << 3));
                                b0 = __ldg(xbv); b1 = __ldg(xbv + 1);
                            }
                            c01 += dot_u32_fp4_shfl(v0, b0, b1, fp4_lut) * sc0;
                            if (has1) c11 += dot_u32_fp4_shfl(v1, b0, b1, fp4_lut) * sc1;
                        }
                    }
                }
                c00 = warp_sum(c00) * alpha;
                if (has1) c10 = warp_sum(c10) * alpha;
                if (!lane) {
                    Y[(size_t)(beg + j0) * O + o0] = c00;
                    if (has1) Y[(size_t)(beg + j0) * O + o1] = c10;
                }
                if (has_t1) {
                    c01 = warp_sum(c01) * alpha;
                    if (has1) c11 = warp_sum(c11) * alpha;
                    if (!lane) {
                        Y[(size_t)(beg + j0 + 1) * O + o0] = c01;
                        if (has1) Y[(size_t)(beg + j0 + 1) * O + o1] = c11;
                    }
                }
            }
            return;
        }
    } else if constexpr (FMT == INK2_XF_Q4) {
        if ((Ic & 7) == 0) {
            const int nb = Ic >> 1, n4 = Ic >> 3;
            const uint32_t *w0 = reinterpret_cast<const uint32_t *>((const unsigned char *)Q + ((size_t)e * O + o0) * nb);
            const uint32_t *w1 = has1 ? reinterpret_cast<const uint32_t *>((const unsigned char *)Q + ((size_t)e * O + o1) * nb) : nullptr;
            const float sc0 = ((const float *)S_ptr)[(size_t)e * O + o0];
            const float sc1 = has1 ? ((const float *)S_ptr)[(size_t)e * O + o1] : 0.f;
            for (int j0 = 0; j0 < n; j0 += 2) {
                int has_t1 = (j0 + 1 < n);
                const float *xa = X + (size_t)(beg + j0) * Ic;
                const float *xb = has_t1 ? (xa + Ic) : nullptr;
                float c00 = 0.f, c10 = 0.f, c01 = 0.f, c11 = 0.f;
                for (int g = lane; g < n4; g += 32) {
                    uint32_t v0 = __ldcs(w0 + g);
                    uint32_t v1 = has1 ? __ldcs(w1 + g) : 0u;
                    const float4 *xav = reinterpret_cast<const float4 *>(xa + (g << 3));
                    float4 a0 = __ldg(xav), a1 = __ldg(xav + 1);
                    c00 += dot_u32_q4(v0, a0, a1);
                    if (has1) c10 += dot_u32_q4(v1, a0, a1);
                    if (has_t1) {
                        const float4 *xbv = reinterpret_cast<const float4 *>(xb + (g << 3));
                        float4 b0 = __ldg(xbv), b1 = __ldg(xbv + 1);
                        c01 += dot_u32_q4(v0, b0, b1);
                        if (has1) c11 += dot_u32_q4(v1, b0, b1);
                    }
                }
                c00 = warp_sum(c00) * sc0;
                if (has1) c10 = warp_sum(c10) * sc1;
                if (!lane) {
                    Y[(size_t)(beg + j0) * O + o0] = c00;
                    if (has1) Y[(size_t)(beg + j0) * O + o1] = c10;
                }
                if (has_t1) {
                    c01 = warp_sum(c01) * sc0;
                    if (has1) c11 = warp_sum(c11) * sc1;
                    if (!lane) {
                        Y[(size_t)(beg + j0 + 1) * O + o0] = c01;
                        if (has1) Y[(size_t)(beg + j0 + 1) * O + o1] = c11;
                    }
                }
            }
            return;
        }
    } else if constexpr (FMT == INK2_XF_MXFP8) {
        if ((Ic & 7) == 0) {
            const int n8 = Ic >> 3, ns = Ic >> 5;
            const uint2 *w0 = reinterpret_cast<const uint2 *>((const unsigned char *)Q + ((size_t)e * O + o0) * Ic);
            const uint2 *w1 = has1 ? reinterpret_cast<const uint2 *>((const unsigned char *)Q + ((size_t)e * O + o1) * Ic) : nullptr;
            const unsigned char *s0 = (const unsigned char *)S_ptr + ((size_t)e * O + o0) * ns;
            const unsigned char *s1 = has1 ? ((const unsigned char *)S_ptr + ((size_t)e * O + o1) * ns) : nullptr;
            for (int j0 = 0; j0 < n; j0 += 2) {
                int has_t1 = (j0 + 1 < n);
                const float *xa = X + (size_t)(beg + j0) * Ic;
                const float *xb = has_t1 ? (xa + Ic) : nullptr;
                float c00 = 0.f, c10 = 0.f, c01 = 0.f, c11 = 0.f;
                for (int g = lane; g < n8; g += 32) {
                    uint2 v0 = __ldcs(w0 + g);
                    float sc0 = dev_ue8m0(__ldcs(s0 + (g >> 2)));
                    uint2 v1 = has1 ? __ldcs(w1 + g) : make_uint2(0u, 0u);
                    float sc1 = has1 ? dev_ue8m0(__ldcs(s1 + (g >> 2))) : 0.f;
                    const float4 *xav = reinterpret_cast<const float4 *>(xa + (g << 3));
                    float4 a0 = __ldg(xav), a1 = __ldg(xav + 1);
                    c00 += (dot_u32_e4m3(v0.x, a0) + dot_u32_e4m3(v0.y, a1)) * sc0;
                    if (has1) c10 += (dot_u32_e4m3(v1.x, a0) + dot_u32_e4m3(v1.y, a1)) * sc1;
                    if (has_t1) {
                        const float4 *xbv = reinterpret_cast<const float4 *>(xb + (g << 3));
                        float4 b0 = __ldg(xbv), b1 = __ldg(xbv + 1);
                        c01 += (dot_u32_e4m3(v0.x, b0) + dot_u32_e4m3(v0.y, b1)) * sc0;
                        if (has1) c11 += (dot_u32_e4m3(v1.x, b0) + dot_u32_e4m3(v1.y, b1)) * sc1;
                    }
                }
                c00 = warp_sum(c00);
                if (has1) c10 = warp_sum(c10);
                if (!lane) {
                    Y[(size_t)(beg + j0) * O + o0] = c00;
                    if (has1) Y[(size_t)(beg + j0) * O + o1] = c10;
                }
                if (has_t1) {
                    c01 = warp_sum(c01);
                    if (has1) c11 = warp_sum(c11);
                    if (!lane) {
                        Y[(size_t)(beg + j0 + 1) * O + o0] = c01;
                        if (has1) Y[(size_t)(beg + j0 + 1) * O + o1] = c11;
                    }
                }
            }
            return;
        }
    }

    for (int j = 0; j < n; j++) {
        float v0 = dot_expert_row<FMT>(Q, S_ptr, alpha, X + (size_t)(beg + j) * Ic, e, o0, O, Ic, lane);
        if (!lane) Y[(size_t)(beg + j) * O + o0] = v0;
        if (has1) {
            float v1 = dot_expert_row<FMT>(Q, S_ptr, alpha, X + (size_t)(beg + j) * Ic, e, o1, O, Ic, lane);
            if (!lane) Y[(size_t)(beg + j) * O + o1] = v1;
        }
    }
}

/* Grouped quantized -> BF16 WMMA Tensor Core GEMM (sm_80+, BM=64, BN=64, BK=64, 128 threads).
 * BK=64 reads 32 contiguous bytes/row (full L2 sector for FP4/Q4) and 64B/row (MXFP8) with
 * 4 threads/row coalescing, SHFL.IDX FP4 LUT, and a half_m (<=32 rows) fast path that cuts
 * sA traffic and WMMA ops in half when an expert receives <=32 tokens. */
template<int FMT>
__global__ void moe_group_tc_kernel(const void * __restrict__ Q, const void * __restrict__ S_ptr,
                                    const float * __restrict__ al,
                                    const __nv_bfloat16 * __restrict__ X, float * __restrict__ Y,
                                    const int * __restrict__ beg_arr, const int * __restrict__ cnt_arr,
                                    int Ic, int O) {
#if defined(INK2_HAS_BF16_WMMA)
    const int e = blockIdx.y;
    const int n = cnt_arr[e];
    if (n == 0) return;
    const int beg = beg_arr[e];
    const int n0 = blockIdx.x * 64;
    if (n0 >= O) return;

    constexpr int BM = 64, BN = 64, BK = 64, LD = 72;
    __shared__ union {
        struct {
            __nv_bfloat16 sA[BM][LD];
            __nv_bfloat16 sB[BN][LD];
        } ab;
        float sC[BM][BN];
    } smem;
    __shared__ float s_sc[BN];

    const int tid = threadIdx.x; /* 0..255 (8 warps) */
    const int wid = tid >> 5;    /* 0..7 */
    const int lane = tid & 31;
    const float alpha = (FMT == INK2_XF_NVFP4) ? al[e] : 1.f;
    const __nv_bfloat16 z_bf16 = __float2bfloat16_rn(0.f);
    const float fp4_lut = (FMT == INK2_XF_NVFP4) ? dev_fp4((uint32_t)(lane & 15)) : 0.f;
    const __nv_bfloat162 c136 = __floats2bfloat162_rn(136.f, 136.f);

    if constexpr (FMT == INK2_XF_Q4) {
        if (tid < BN) s_sc[tid] = (n0 + tid < O) ? ((const float *)S_ptr)[(size_t)e * O + n0 + tid] : 0.f;
    }

    /* 256 threads = 64 rows x 4 threads/row: 1 single weight load per thread! */
    const int b_row = tid >> 2;      /* 0..63 */
    const int b_col4 = tid & 3;      /* 0..3 -> cols 0,16,32,48 */
    const int gn = n0 + b_row;
    const int aligned8 = ((Ic & 7) == 0);

    auto unpack8_q4 = [c136](uint32_t w, __nv_bfloat162 *dst) {
        uint32_t p0 = (w & 0x000Fu) | ((w & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p1 = ((w >> 8) & 0x000Fu) | (((w >> 8) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p2 = ((w >> 16) & 0x000Fu) | (((w >> 16) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p3 = ((w >> 24) & 0x000Fu) | (((w >> 24) & 0x00F0u) << 12) | 0x43004300u;
        __nv_bfloat162 h0, h1, h2, h3;
        memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
        dst[0] = __hsub2(h0, c136); dst[1] = __hsub2(h1, c136);
        dst[2] = __hsub2(h2, c136); dst[3] = __hsub2(h3, c136);
    };

    for (int m0 = 0; m0 < n; m0 += BM) {
        const int half_m = (n - m0 <= 32);
        /* half_m: 2 M-warps x 4 N-warps (16x16 each, 1 acc); full: 4 M-warps x 2 N-warps (16x32 each, 2 accs) */
        const int wm = half_m ? ((wid >> 2) * 16) : ((wid >> 1) * 16);
        const int wn = half_m ? ((wid & 3) * 16)  : ((wid & 1) * 32);

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.f);
        if (!half_m) wmma::fill_fragment(acc1, 0.f);

        auto load_w = [&](int k0, uint4 &w4_out, uint2 &w2_out, unsigned char &s8_out, float &sf_out) {
            const int kc = k0 + b_col4 * 16;
            const int valid = (gn < O && kc + 16 <= Ic);
            w4_out = make_uint4(0u, 0u, 0u, 0u);
            w2_out = make_uint2(0u, 0u);
            s8_out = 0;
            sf_out = 0.f;
            if (!valid) return;
            if constexpr (FMT == INK2_XF_NVFP4) {
                w2_out = __ldcs(reinterpret_cast<const uint2 *>((const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (kc >> 1)));
                s8_out = __ldcs((const unsigned char *)S_ptr + ((size_t)e * O + gn) * (Ic >> 4) + (kc >> 4));
            } else if constexpr (FMT == INK2_XF_Q4) {
                w2_out = __ldcs(reinterpret_cast<const uint2 *>((const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (kc >> 1)));
            } else if constexpr (FMT == INK2_XF_Q4G64) {
                int blk = kc >> 6, off = kc & 63;
                w4_out = __ldcs(reinterpret_cast<const uint4 *>((const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (blk << 5) + (off & 31)));
                sf_out = ((const float *)S_ptr)[((size_t)e * O + gn) * (Ic >> 6) + blk];
            } else if constexpr (FMT == INK2_XF_MXFP8) {
                w4_out = __ldcs(reinterpret_cast<const uint4 *>((const unsigned char *)Q + ((size_t)e * O + gn) * Ic + kc));
                s8_out = __ldcs((const unsigned char *)S_ptr + ((size_t)e * O + gn) * (Ic >> 5) + (kc >> 5));
            }
        };

        uint4 w4_cur, w4_nxt;
        uint2 w2_cur, w2_nxt;
        unsigned char s8_cur = 0, s8_nxt = 0;
        float sf_cur = 0.f, sf_nxt = 0.f;
        if (Ic > 0) load_w(0, w4_cur, w2_cur, s8_cur, sf_cur);

        for (int k0 = 0; k0 < Ic; k0 += BK) {
            /* Load sA[64][64] (or sA[32][64] if half_m): 256 threads * (1 or 2) uint4s */
            if (aligned8 && k0 + BK <= Ic) {
                int n_u = half_m ? 1 : 2;
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    if (u < n_u) {
                        int q = tid + u * 256;
                        int ar = q >> 3, ac = (q & 7) << 3;
                        uint4 va = (m0 + ar < n)
                            ? *reinterpret_cast<const uint4 *>(X + (size_t)(beg + m0 + ar) * Ic + k0 + ac)
                            : make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4 *>(&smem.ab.sA[ar][ac]) = va;
                    }
                }
            } else {
                int n_rows = half_m ? 32 : 64;
                int tot_a = n_rows * BK;
                for (int idx = tid; idx < tot_a; idx += 256) {
                    int ar = idx >> 6, ac = idx & 63;
                    smem.ab.sA[ar][ac] = (m0 + ar < n && k0 + ac < Ic)
                        ? X[(size_t)(beg + m0 + ar) * Ic + k0 + ac] : z_bf16;
                }
            }

            /* Unpack prefetched sB[64][64] (16 weights/thread) */
            const int kc = k0 + b_col4 * 16;
            __nv_bfloat16 *dst = &smem.ab.sB[b_row][b_col4 * 16];
            __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(dst);
            const int valid = (gn < O && kc + 16 <= Ic);
            if constexpr (FMT == INK2_XF_NVFP4) {
                float sc = valid ? (dev_e4m3(s8_cur) * alpha) : 0.f;
                uint32_t ws[2] = { w2_cur.x, w2_cur.y };
                #pragma unroll
                for (int t = 0; t < 2; t++) {
                    uint32_t ww = ws[t];
                    dst2[t * 4 + 0] = __floats2bfloat162_rn(__shfl_sync(0xffffffffu, fp4_lut, (int)(ww & 0xFu)) * sc,
                                                             __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 4) & 0xFu)) * sc);
                    dst2[t * 4 + 1] = __floats2bfloat162_rn(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 8) & 0xFu)) * sc,
                                                             __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 12) & 0xFu)) * sc);
                    dst2[t * 4 + 2] = __floats2bfloat162_rn(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 16) & 0xFu)) * sc,
                                                             __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 20) & 0xFu)) * sc);
                    dst2[t * 4 + 3] = __floats2bfloat162_rn(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 24) & 0xFu)) * sc,
                                                             __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 28) & 0xFu)) * sc);
                }
            } else if (valid) {
                if constexpr (FMT == INK2_XF_Q4) {
                    unpack8_q4(w2_cur.x, dst2 + 0);
                    unpack8_q4(w2_cur.y, dst2 + 4);
                } else if constexpr (FMT == INK2_XF_Q4G64) {
                    uint32_t ws[4] = { w4_cur.x, w4_cur.y, w4_cur.z, w4_cur.w };
                    if (kc & 32) {
                        #pragma unroll
                        for (int t = 0; t < 4; t++) {
                            uint32_t ww = ws[t];
                            dst2[t * 2 + 0] = __floats2bfloat162_rn((float)((int)((ww >> 4) & 0xFu) - 8) * sf_cur, (float)((int)((ww >> 12) & 0xFu) - 8) * sf_cur);
                            dst2[t * 2 + 1] = __floats2bfloat162_rn((float)((int)((ww >> 20) & 0xFu) - 8) * sf_cur, (float)((int)((ww >> 28) & 0xFu) - 8) * sf_cur);
                        }
                    } else {
                        #pragma unroll
                        for (int t = 0; t < 4; t++) {
                            uint32_t ww = ws[t];
                            dst2[t * 2 + 0] = __floats2bfloat162_rn((float)((int)(ww & 0xFu) - 8) * sf_cur, (float)((int)((ww >> 8) & 0xFu) - 8) * sf_cur);
                            dst2[t * 2 + 1] = __floats2bfloat162_rn((float)((int)((ww >> 16) & 0xFu) - 8) * sf_cur, (float)((int)((ww >> 24) & 0xFu) - 8) * sf_cur);
                        }
                    }
                } else if constexpr (FMT == INK2_XF_MXFP8) {
                    float sc = dev_ue8m0(s8_cur);
                    uint32_t ws[4] = { w4_cur.x, w4_cur.y, w4_cur.z, w4_cur.w };
                    #pragma unroll
                    for (int t = 0; t < 4; t++) {
                        uint32_t ww = ws[t];
                        dst2[t * 2 + 0] = __floats2bfloat162_rn(dev_e4m3(ww & 0xFFu) * sc, dev_e4m3((ww >> 8) & 0xFFu) * sc);
                        dst2[t * 2 + 1] = __floats2bfloat162_rn(dev_e4m3((ww >> 16) & 0xFFu) * sc, dev_e4m3((ww >> 24) & 0xFFu) * sc);
                    }
                } else { /* INK2_XF_F32 */
                    const float4 *w4 = reinterpret_cast<const float4 *>((const float *)Q + ((size_t)e * O + gn) * Ic + kc);
                    #pragma unroll
                    for (int t = 0; t < 4; t++) {
                        float4 f = w4[t];
                        dst2[t * 2 + 0] = __floats2bfloat162_rn(f.x, f.y);
                        dst2[t * 2 + 1] = __floats2bfloat162_rn(f.z, f.w);
                    }
                }
            } else {
                *reinterpret_cast<uint4 *>(dst + 0) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(dst + 8) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            /* Prefetch next K-tile weights from HBM while Tensor Cores run! */
            if (k0 + BK < Ic) load_w(k0 + BK, w4_nxt, w2_nxt, s8_nxt, sf_nxt);

            if (half_m) {
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(af, &smem.ab.sA[wm][kk], LD);
                    wmma::load_matrix_sync(bf, &smem.ab.sB[wn][kk], LD);
                    wmma::mma_sync(acc0, af, bf, acc0);
                }
            } else {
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
            if (k0 + BK < Ic) {
                w4_cur = w4_nxt; w2_cur = w2_nxt; s8_cur = s8_nxt; sf_cur = sf_nxt;
            }
        }

        if constexpr (FMT == INK2_XF_Q4) {
            wmma::store_matrix_sync(&smem.sC[wm][wn], acc0, BN, wmma::mem_row_major);
            if (!half_m)
                wmma::store_matrix_sync(&smem.sC[wm][wn + 16], acc1, BN, wmma::mem_row_major);
            __syncthreads();
            int tot_c = (half_m ? 32 : BM) * BN;
            for (int idx = tid; idx < tot_c; idx += 256) {
                int r = idx >> 6, c = idx & 63;
                if (m0 + r < n && n0 + c < O) Y[(size_t)(beg + m0 + r) * O + n0 + c] = smem.sC[r][c] * s_sc[c];
            }
            __syncthreads();
        } else if (!half_m && m0 + BM <= n && n0 + BN <= O) {
            wmma::store_matrix_sync(Y + (size_t)(beg + m0 + wm) * O + n0 + wn,      acc0, O, wmma::mem_row_major);
            wmma::store_matrix_sync(Y + (size_t)(beg + m0 + wm) * O + n0 + wn + 16, acc1, O, wmma::mem_row_major);
        } else {
            wmma::store_matrix_sync(&smem.sC[wm][wn], acc0, BN, wmma::mem_row_major);
            if (!half_m)
                wmma::store_matrix_sync(&smem.sC[wm][wn + 16], acc1, BN, wmma::mem_row_major);
            __syncthreads();
            int tot_c = (half_m ? 32 : BM) * BN;
            for (int idx = tid; idx < tot_c; idx += 256) {
                int r = idx >> 6, c = idx & 63;
                if (m0 + r < n && n0 + c < O) Y[(size_t)(beg + m0 + r) * O + n0 + c] = smem.sC[r][c];
            }
            __syncthreads();
        }
    }
#else
    (void)Q; (void)S_ptr; (void)al; (void)X; (void)Y; (void)beg_arr; (void)cnt_arr; (void)Ic; (void)O;
#endif
}

/* High-throughput BK=128 grouped MoE WMMA kernel for Q4 & NVFP4 when (Ic % 128) == 0:
 * BM=32, BN=64, BK=128, LD=136 (25.5 KB smem -> 3 blocks/SM), 256 threads (2 M x 4 N warps).
 * 4 consecutive lanes read 64 contiguous bytes (4x uint4) per row, 2x fewer K-loop barriers,
 * 2-stage register prefetch overlapping HBM fetches with WMMA! */
template<int FMT>
__global__ void moe_group_tc_bk128_kernel(const void * __restrict__ Q, const void * __restrict__ S_ptr,
                                          const float * __restrict__ al,
                                          const __nv_bfloat16 * __restrict__ X, float * __restrict__ Y,
                                          const int * __restrict__ beg_arr, const int * __restrict__ cnt_arr,
                                          int Ic, int O) {
#if defined(INK2_HAS_BF16_WMMA)
    const int e = blockIdx.y;
    const int n = cnt_arr[e];
    if (n == 0) return;
    const int beg = beg_arr[e];
    const int n0 = blockIdx.x * 64;
    if (n0 >= O) return;

    constexpr int BM = 32, BN = 64, BK = 128, LD = 136;
    __shared__ union {
        struct { __nv_bfloat16 sA[BM][LD]; __nv_bfloat16 sB[BN][LD]; } ab;
        float sC[BM][BN];
    } smem;
    __shared__ float s_sc[BN];

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wm = (wid >> 2) * 16; /* 0 or 16 */
    const int wn = (wid & 3) * 16;  /* 0, 16, 32, 48 */
    const int nb = Ic >> 1;
    const float alpha = (FMT == INK2_XF_NVFP4) ? al[e] : 1.f;
    const float fp4_lut = (FMT == INK2_XF_NVFP4) ? dev_fp4((uint32_t)(lane & 15)) : 0.f;
    const __nv_bfloat162 c136 = __floats2bfloat162_rn(136.f, 136.f);

    if constexpr (FMT == INK2_XF_Q4) {
        if (tid < BN) s_sc[tid] = (n0 + tid < O) ? ((const float *)S_ptr)[(size_t)e * O + n0 + tid] : 0.f;
    }

    const int br = tid >> 2;          /* 0..63 */
    const int bc32 = (tid & 3) << 5;  /* 0, 32, 64, 96 */
    const int gn = n0 + br;

    auto unpack8_q4 = [c136](uint32_t w, __nv_bfloat162 *dst) {
        uint32_t p0 = (w & 0x000Fu) | ((w & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p1 = ((w >> 8) & 0x000Fu) | (((w >> 8) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p2 = ((w >> 16) & 0x000Fu) | (((w >> 16) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p3 = ((w >> 24) & 0x000Fu) | (((w >> 24) & 0x00F0u) << 12) | 0x43004300u;
        __nv_bfloat162 h0, h1, h2, h3;
        memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
        dst[0] = __hsub2(h0, c136); dst[1] = __hsub2(h1, c136);
        dst[2] = __hsub2(h2, c136); dst[3] = __hsub2(h3, c136);
    };

    for (int m0 = 0; m0 < n; m0 += BM) {
        int m_cur = min(BM, n - m0);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.f);

        auto load_k = [&](int k0, uint4 va_out[2], uint4 &qw_out, uint16_t &s16_out) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int q = tid + u * 256, ar = q >> 4, ac8 = (q & 15) << 3;
                va_out[u] = (ar < m_cur)
                    ? *reinterpret_cast<const uint4 *>(X + (size_t)(beg + m0 + ar) * Ic + k0 + ac8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn < O) {
                qw_out = __ldcs(reinterpret_cast<const uint4 *>((const unsigned char *)Q + ((size_t)e * O + gn) * nb + ((k0 + bc32) >> 1)));
                if constexpr (FMT == INK2_XF_NVFP4) {
                    const unsigned char *sp = (const unsigned char *)S_ptr + ((size_t)e * O + gn) * (Ic >> 4) + ((k0 + bc32) >> 4);
                    s16_out = (uint16_t)__ldcs(sp) | ((uint16_t)__ldcs(sp + 1) << 8);
                } else {
                    s16_out = 0;
                }
            } else {
                qw_out = make_uint4(0u, 0u, 0u, 0u);
                s16_out = 0;
            }
        };

        uint4 va_cur[2], qw_cur;
        uint16_t s16_cur = 0;
        if (Ic > 0) load_k(0, va_cur, qw_cur, s16_cur);

        for (int k0 = 0; k0 < Ic; k0 += BK) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int q = tid + u * 256, ar = q >> 4, ac8 = (q & 15) << 3;
                *reinterpret_cast<uint4 *>(&smem.ab.sA[ar][ac8]) = va_cur[u];
            }
            __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(&smem.ab.sB[br][bc32]);
            if constexpr (FMT == INK2_XF_NVFP4) {
                float sc0 = (gn < O) ? (dev_e4m3((unsigned char)(s16_cur & 0xFFu)) * alpha) : 0.f;
                float sc1 = (gn < O) ? (dev_e4m3((unsigned char)(s16_cur >> 8)) * alpha) : 0.f;
                uint32_t ws[4] = { qw_cur.x, qw_cur.y, qw_cur.z, qw_cur.w };
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    float sc = (t < 2) ? sc0 : sc1;
                    uint32_t ww = ws[t];
                    dst2[t * 4 + 0] = __floats2bfloat162_rn(__shfl_sync(0xffffffffu, fp4_lut, (int)(ww & 0xFu)) * sc,
                                                             __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 4) & 0xFu)) * sc);
                    dst2[t * 4 + 1] = __floats2bfloat162_rn(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 8) & 0xFu)) * sc,
                                                             __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 12) & 0xFu)) * sc);
                    dst2[t * 4 + 2] = __floats2bfloat162_rn(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 16) & 0xFu)) * sc,
                                                             __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 20) & 0xFu)) * sc);
                    dst2[t * 4 + 3] = __floats2bfloat162_rn(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 24) & 0xFu)) * sc,
                                                             __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 28) & 0xFu)) * sc);
                }
            } else if (gn < O) {
                unpack8_q4(qw_cur.x, dst2 + 0);
                unpack8_q4(qw_cur.y, dst2 + 4);
                unpack8_q4(qw_cur.z, dst2 + 8);
                unpack8_q4(qw_cur.w, dst2 + 12);
            } else {
                uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc32 + 0])  = z4;
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc32 + 8])  = z4;
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc32 + 16]) = z4;
                *reinterpret_cast<uint4 *>(&smem.ab.sB[br][bc32 + 24]) = z4;
            }
            __syncthreads();

            uint4 va_nxt[2], qw_nxt;
            uint16_t s16_nxt = 0;
            if (k0 + BK < Ic) load_k(k0 + BK, va_nxt, qw_nxt, s16_nxt);

            if (wm < m_cur) {
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> af;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;
                    wmma::load_matrix_sync(af, &smem.ab.sA[wm][kk], LD);
                    wmma::load_matrix_sync(bf, &smem.ab.sB[wn][kk], LD);
                    wmma::mma_sync(acc, af, bf, acc);
                }
            }
            __syncthreads();
            if (k0 + BK < Ic) {
                va_cur[0] = va_nxt[0]; va_cur[1] = va_nxt[1];
                qw_cur = qw_nxt; s16_cur = s16_nxt;
            }
        }
        if (wm < m_cur)
            wmma::store_matrix_sync(&smem.sC[wm][wn], acc, BN, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < m_cur * BN; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            if (n0 + c < O) {
                float v = smem.sC[r][c];
                if constexpr (FMT == INK2_XF_Q4) v *= s_sc[c];
                Y[(size_t)(beg + m0 + r) * O + n0 + c] = v;
            }
        }
        __syncthreads();
    }
#else
    (void)Q; (void)S_ptr; (void)al; (void)X; (void)Y; (void)beg_arr; (void)cnt_arr; (void)Ic; (void)O;
#endif
}

/* Ampere PTX mma.sync.m16n8k16 grouped MoE GEMM (BM=128, BN=64, BK=64, 256 threads, XOR-swizzled smem,
 * direct register epilogue, flat (e, m0) worklist, adaptive half_m <= 64 fast path).
 * Eliminates hot-expert CTA tail imbalance, cuts expert weight HBM traffic & dequant 2x at avg n=128,
 * and doubles Tensor Core MMA-to-smem ratio (8 MMAs per 4 ldmatrix.x4). Static smem = 24.8 KB -> 3 blk/SM. */
template<int FMT>
__global__ void __launch_bounds__(256, 3)
moe_group_mma_kernel(const void * __restrict__ Q, const void * __restrict__ S_ptr,
                     const float * __restrict__ al,
                     const __nv_bfloat16 * __restrict__ X, float * __restrict__ Y,
                     const int * __restrict__ beg_arr, const int * __restrict__ cnt_arr,
                     const int * __restrict__ tile_e, const int * __restrict__ tile_m0,
                     const int * __restrict__ d_ntiles,
                     int Ic, int O) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tidx = blockIdx.y;
    if (tidx >= *d_ntiles) return;
    const int e = tile_e[tidx];
    const int m0 = tile_m0[tidx];
    const int n = cnt_arr[e];
    const int beg = beg_arr[e];
    const int n0 = blockIdx.x * 64;
    if (n0 >= O || m0 >= n) return;

    constexpr int BM = 128, BN = 64, BK = 64;
    __shared__ __nv_bfloat16 sA[BM][BK];
    __shared__ __nv_bfloat16 sB[BN][BK];
    __shared__ float s_sc[BN];

    const int m_cur = (n - m0 < BM) ? (n - m0) : BM;
    const int half_m = (m_cur <= 64);

    const int tid = threadIdx.x; /* 0..255 (8 warps) */
    const int wid = tid >> 5;    /* 0..7 */
    const int lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = (wid >> 1) * (half_m ? 16 : 32);
    const int wn = (wid & 1) * 32;

    const float alpha = (FMT == INK2_XF_NVFP4) ? al[e] : 1.f;
    const float fp4_lut = (FMT == INK2_XF_NVFP4) ? dev_fp4((uint32_t)(lane & 15)) : 0.f;
    const __nv_bfloat162 c136 = __floats2bfloat162_rn(136.f, 136.f);

    if constexpr (FMT == INK2_XF_Q4) {
        if (tid < BN) s_sc[tid] = (n0 + tid < O) ? ((const float *)S_ptr)[(size_t)e * O + n0 + tid] : 0.f;
    }

    float c[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int nj = 0; nj < 4; nj++) {
            c[mi][nj][0] = 0.f; c[mi][nj][1] = 0.f;
            c[mi][nj][2] = 0.f; c[mi][nj][3] = 0.f;
        }

    const int b_row = tid >> 2;          /* 0..63 */
    const int b_col4 = tid & 3;          /* 0..3 -> cols 0,16,32,48 */
    const int b_c8_0 = b_col4 * 2;
    const int b_c8_1 = b_c8_0 + 1;
    const int gn = n0 + b_row;

    auto unpack8_q4_u4 = [c136](uint32_t w) -> uint4 {
        uint32_t p0 = (w & 0x000Fu) | ((w & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p1 = ((w >> 8) & 0x000Fu) | (((w >> 8) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p2 = ((w >> 16) & 0x000Fu) | (((w >> 16) & 0x00F0u) << 12) | 0x43004300u;
        uint32_t p3 = ((w >> 24) & 0x000Fu) | (((w >> 24) & 0x00F0u) << 12) | 0x43004300u;
        __nv_bfloat162 h0, h1, h2, h3;
        memcpy(&h0, &p0, 4); memcpy(&h1, &p1, 4); memcpy(&h2, &p2, 4); memcpy(&h3, &p3, 4);
        h0 = __hsub2(h0, c136); h1 = __hsub2(h1, c136);
        h2 = __hsub2(h2, c136); h3 = __hsub2(h3, c136);
        uint4 out;
        memcpy(&out.x, &h0, 4); memcpy(&out.y, &h1, 4);
        memcpy(&out.z, &h2, 4); memcpy(&out.w, &h3, 4);
        return out;
    };

    auto load_w = [&](int k0, uint4 &w4_out, uint2 &w2_out, unsigned char &s8_out, float &sf_out) {
        const int kc = k0 + b_col4 * 16;
        const int valid = (gn < O && kc + 16 <= Ic);
        w4_out = make_uint4(0u, 0u, 0u, 0u);
        w2_out = make_uint2(0u, 0u);
        s8_out = 0;
        sf_out = 0.f;
        if (!valid) return;
        if constexpr (FMT == INK2_XF_NVFP4) {
            w2_out = __ldcs(reinterpret_cast<const uint2 *>((const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (kc >> 1)));
            s8_out = __ldcs((const unsigned char *)S_ptr + ((size_t)e * O + gn) * (Ic >> 4) + (kc >> 4));
        } else if constexpr (FMT == INK2_XF_Q4) {
            w2_out = __ldcs(reinterpret_cast<const uint2 *>((const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (kc >> 1)));
        } else if constexpr (FMT == INK2_XF_Q4G64) {
            int blk = kc >> 6, off = kc & 63;
            w4_out = __ldcs(reinterpret_cast<const uint4 *>((const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (blk << 5) + (off & 31)));
            sf_out = ((const float *)S_ptr)[((size_t)e * O + gn) * (Ic >> 6) + blk];
        } else if constexpr (FMT == INK2_XF_MXFP8) {
            w4_out = __ldcs(reinterpret_cast<const uint4 *>((const unsigned char *)Q + ((size_t)e * O + gn) * Ic + kc));
            s8_out = __ldcs((const unsigned char *)S_ptr + ((size_t)e * O + gn) * (Ic >> 5) + (kc >> 5));
        }
    };

    const int a_r_off = lane & 15;
    const int a_c8_off = lane >> 4;
    const int b_r_off = ((lane >> 4) << 3) + (lane & 7);
    const int b_c8_off = (lane >> 3) & 1;

    uint4 w4_cur, w4_nxt;
    uint2 w2_cur, w2_nxt;
    unsigned char s8_cur = 0, s8_nxt = 0;
    float sf_cur = 0.f, sf_nxt = 0.f;
    if (Ic > 0) load_w(0, w4_cur, w2_cur, s8_cur, sf_cur);

    for (int k0 = 0; k0 < Ic; k0 += BK) {
        /* 1. Cooperatively load sA[128][64] (or sA[64][64] if half_m) into XOR-swizzled smem */
        const int n_u = half_m ? 2 : 4;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            if (u < n_u) {
                int q = tid + u * 256;
                int ar = q >> 3, c8 = q & 7;
                uint4 va = (ar < m_cur && k0 + (c8 << 3) < Ic)
                    ? *reinterpret_cast<const uint4 *>(X + (size_t)(beg + m0 + ar) * Ic + k0 + (c8 << 3))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&sA[ar][(c8 ^ (ar & 7)) << 3]) = va;
            }
        }

        /* 2. Dequantize prefetched 16 weights/thread -> XOR-swizzled sB[64][64] */
        const int kc = k0 + b_col4 * 16;
        const int valid = (gn < O && kc + 16 <= Ic);
        uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (FMT == INK2_XF_NVFP4) {
            float sc = valid ? (dev_e4m3(s8_cur) * alpha) : 0.f;
            uint32_t ww = w2_cur.x;
            out0.x = ink2_pack_bf162(__shfl_sync(0xffffffffu, fp4_lut, (int)(ww & 0xFu)) * sc,
                                     __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 4) & 0xFu)) * sc);
            out0.y = ink2_pack_bf162(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 8) & 0xFu)) * sc,
                                     __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 12) & 0xFu)) * sc);
            out0.z = ink2_pack_bf162(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 16) & 0xFu)) * sc,
                                     __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 20) & 0xFu)) * sc);
            out0.w = ink2_pack_bf162(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 24) & 0xFu)) * sc,
                                     __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 28) & 0xFu)) * sc);
            ww = w2_cur.y;
            out1.x = ink2_pack_bf162(__shfl_sync(0xffffffffu, fp4_lut, (int)(ww & 0xFu)) * sc,
                                     __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 4) & 0xFu)) * sc);
            out1.y = ink2_pack_bf162(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 8) & 0xFu)) * sc,
                                     __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 12) & 0xFu)) * sc);
            out1.z = ink2_pack_bf162(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 16) & 0xFu)) * sc,
                                     __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 20) & 0xFu)) * sc);
            out1.w = ink2_pack_bf162(__shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 24) & 0xFu)) * sc,
                                     __shfl_sync(0xffffffffu, fp4_lut, (int)((ww >> 28) & 0xFu)) * sc);
        } else if (valid) {
            if constexpr (FMT == INK2_XF_Q4) {
                out0 = unpack8_q4_u4(w2_cur.x);
                out1 = unpack8_q4_u4(w2_cur.y);
            } else if constexpr (FMT == INK2_XF_Q4G64) {
                uint32_t w0 = w4_cur.x, w1 = w4_cur.y, w2 = w4_cur.z, w3 = w4_cur.w;
                if (kc & 32) {
                    out0.x = ink2_pack_bf162((float)((int)((w0 >> 4) & 0xFu) - 8) * sf_cur, (float)((int)((w0 >> 12) & 0xFu) - 8) * sf_cur);
                    out0.y = ink2_pack_bf162((float)((int)((w0 >> 20) & 0xFu) - 8) * sf_cur, (float)((int)((w0 >> 28) & 0xFu) - 8) * sf_cur);
                    out0.z = ink2_pack_bf162((float)((int)((w1 >> 4) & 0xFu) - 8) * sf_cur, (float)((int)((w1 >> 12) & 0xFu) - 8) * sf_cur);
                    out0.w = ink2_pack_bf162((float)((int)((w1 >> 20) & 0xFu) - 8) * sf_cur, (float)((int)((w1 >> 28) & 0xFu) - 8) * sf_cur);
                    out1.x = ink2_pack_bf162((float)((int)((w2 >> 4) & 0xFu) - 8) * sf_cur, (float)((int)((w2 >> 12) & 0xFu) - 8) * sf_cur);
                    out1.y = ink2_pack_bf162((float)((int)((w2 >> 20) & 0xFu) - 8) * sf_cur, (float)((int)((w2 >> 28) & 0xFu) - 8) * sf_cur);
                    out1.z = ink2_pack_bf162((float)((int)((w3 >> 4) & 0xFu) - 8) * sf_cur, (float)((int)((w3 >> 12) & 0xFu) - 8) * sf_cur);
                    out1.w = ink2_pack_bf162((float)((int)((w3 >> 20) & 0xFu) - 8) * sf_cur, (float)((int)((w3 >> 28) & 0xFu) - 8) * sf_cur);
                } else {
                    out0.x = ink2_pack_bf162((float)((int)(w0 & 0xFu) - 8) * sf_cur, (float)((int)((w0 >> 8) & 0xFu) - 8) * sf_cur);
                    out0.y = ink2_pack_bf162((float)((int)((w0 >> 16) & 0xFu) - 8) * sf_cur, (float)((int)((w0 >> 24) & 0xFu) - 8) * sf_cur);
                    out0.z = ink2_pack_bf162((float)((int)(w1 & 0xFu) - 8) * sf_cur, (float)((int)((w1 >> 8) & 0xFu) - 8) * sf_cur);
                    out0.w = ink2_pack_bf162((float)((int)((w1 >> 16) & 0xFu) - 8) * sf_cur, (float)((int)((w1 >> 24) & 0xFu) - 8) * sf_cur);
                    out1.x = ink2_pack_bf162((float)((int)(w2 & 0xFu) - 8) * sf_cur, (float)((int)((w2 >> 8) & 0xFu) - 8) * sf_cur);
                    out1.y = ink2_pack_bf162((float)((int)((w2 >> 16) & 0xFu) - 8) * sf_cur, (float)((int)((w2 >> 24) & 0xFu) - 8) * sf_cur);
                    out1.z = ink2_pack_bf162((float)((int)(w3 & 0xFu) - 8) * sf_cur, (float)((int)((w3 >> 8) & 0xFu) - 8) * sf_cur);
                    out1.w = ink2_pack_bf162((float)((int)((w3 >> 16) & 0xFu) - 8) * sf_cur, (float)((int)((w3 >> 24) & 0xFu) - 8) * sf_cur);
                }
            } else if constexpr (FMT == INK2_XF_MXFP8) {
                float sc = dev_ue8m0(s8_cur);
                uint32_t w0 = w4_cur.x, w1 = w4_cur.y, w2 = w4_cur.z, w3 = w4_cur.w;
                out0.x = ink2_pack_bf162(dev_e4m3(w0 & 0xFFu) * sc, dev_e4m3((w0 >> 8) & 0xFFu) * sc);
                out0.y = ink2_pack_bf162(dev_e4m3((w0 >> 16) & 0xFFu) * sc, dev_e4m3((w0 >> 24) & 0xFFu) * sc);
                out0.z = ink2_pack_bf162(dev_e4m3(w1 & 0xFFu) * sc, dev_e4m3((w1 >> 8) & 0xFFu) * sc);
                out0.w = ink2_pack_bf162(dev_e4m3((w1 >> 16) & 0xFFu) * sc, dev_e4m3((w1 >> 24) & 0xFFu) * sc);
                out1.x = ink2_pack_bf162(dev_e4m3(w2 & 0xFFu) * sc, dev_e4m3((w2 >> 8) & 0xFFu) * sc);
                out1.y = ink2_pack_bf162(dev_e4m3((w2 >> 16) & 0xFFu) * sc, dev_e4m3((w2 >> 24) & 0xFFu) * sc);
                out1.z = ink2_pack_bf162(dev_e4m3(w3 & 0xFFu) * sc, dev_e4m3((w3 >> 8) & 0xFFu) * sc);
                out1.w = ink2_pack_bf162(dev_e4m3((w3 >> 16) & 0xFFu) * sc, dev_e4m3((w3 >> 24) & 0xFFu) * sc);
            } else { /* INK2_XF_F32 */
                const float4 *w4 = reinterpret_cast<const float4 *>((const float *)Q + ((size_t)e * O + gn) * Ic + kc);
                float4 f0 = w4[0], f1 = w4[1], f2 = w4[2], f3 = w4[3];
                out0.x = ink2_pack_bf162(f0.x, f0.y); out0.y = ink2_pack_bf162(f0.z, f0.w);
                out0.z = ink2_pack_bf162(f1.x, f1.y); out0.w = ink2_pack_bf162(f1.z, f1.w);
                out1.x = ink2_pack_bf162(f2.x, f2.y); out1.y = ink2_pack_bf162(f2.z, f2.w);
                out1.z = ink2_pack_bf162(f3.x, f3.y); out1.w = ink2_pack_bf162(f3.z, f3.w);
            }
        }
        *reinterpret_cast<uint4 *>(&sB[b_row][(b_c8_0 ^ (b_row & 7)) << 3]) = out0;
        *reinterpret_cast<uint4 *>(&sB[b_row][(b_c8_1 ^ (b_row & 7)) << 3]) = out1;
        __syncthreads();

        /* 3. Prefetch next K-tile weights while Tensor Cores run */
        if (k0 + BK < Ic) load_w(k0 + BK, w4_nxt, w2_nxt, s8_nxt, sf_nxt);

        /* 4. Tensor Core MMA loop (ldmatrix.x4 + mma.sync.m16n8k16) */
        if (half_m) {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a00, a01, a02, a03;
                int ar0 = wm + a_r_off;
                int ac8 = (kk >> 3) + a_c8_off;
                ink2_ldmatrix_x4(a00, a01, a02, a03, &sA[ar0][(ac8 ^ (ar0 & 7)) << 3]);
                #pragma unroll
                for (int j2 = 0; j2 < 2; j2++) {
                    uint32_t b0, b1, b2, b3;
                    int br_ld = wn + j2 * 16 + b_r_off;
                    int bc8 = (kk >> 3) + b_c8_off;
                    ink2_ldmatrix_x4(b0, b1, b2, b3, &sB[br_ld][(bc8 ^ (br_ld & 7)) << 3]);
                    int n_a = j2 * 2, n_b = j2 * 2 + 1;
                    ink2_mma_m16n8k16_bf16(c[0][n_a][0], c[0][n_a][1], c[0][n_a][2], c[0][n_a][3],
                                           a00, a01, a02, a03, b0, b1,
                                           c[0][n_a][0], c[0][n_a][1], c[0][n_a][2], c[0][n_a][3]);
                    ink2_mma_m16n8k16_bf16(c[0][n_b][0], c[0][n_b][1], c[0][n_b][2], c[0][n_b][3],
                                           a00, a01, a02, a03, b2, b3,
                                           c[0][n_b][0], c[0][n_b][1], c[0][n_b][2], c[0][n_b][3]);
                }
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                int ar0 = wm + a_r_off;
                int ar1 = wm + 16 + a_r_off;
                int ac8 = (kk >> 3) + a_c8_off;
                ink2_ldmatrix_x4(a00, a01, a02, a03, &sA[ar0][(ac8 ^ (ar0 & 7)) << 3]);
                ink2_ldmatrix_x4(a10, a11, a12, a13, &sA[ar1][(ac8 ^ (ar1 & 7)) << 3]);
                #pragma unroll
                for (int j2 = 0; j2 < 2; j2++) {
                    uint32_t b0, b1, b2, b3;
                    int br_ld = wn + j2 * 16 + b_r_off;
                    int bc8 = (kk >> 3) + b_c8_off;
                    ink2_ldmatrix_x4(b0, b1, b2, b3, &sB[br_ld][(bc8 ^ (br_ld & 7)) << 3]);
                    int n_a = j2 * 2, n_b = j2 * 2 + 1;
                    ink2_mma_m16n8k16_bf16(c[0][n_a][0], c[0][n_a][1], c[0][n_a][2], c[0][n_a][3],
                                           a00, a01, a02, a03, b0, b1,
                                           c[0][n_a][0], c[0][n_a][1], c[0][n_a][2], c[0][n_a][3]);
                    ink2_mma_m16n8k16_bf16(c[0][n_b][0], c[0][n_b][1], c[0][n_b][2], c[0][n_b][3],
                                           a00, a01, a02, a03, b2, b3,
                                           c[0][n_b][0], c[0][n_b][1], c[0][n_b][2], c[0][n_b][3]);
                    ink2_mma_m16n8k16_bf16(c[1][n_a][0], c[1][n_a][1], c[1][n_a][2], c[1][n_a][3],
                                           a10, a11, a12, a13, b0, b1,
                                           c[1][n_a][0], c[1][n_a][1], c[1][n_a][2], c[1][n_a][3]);
                    ink2_mma_m16n8k16_bf16(c[1][n_b][0], c[1][n_b][1], c[1][n_b][2], c[1][n_b][3],
                                           a10, a11, a12, a13, b2, b3,
                                           c[1][n_b][0], c[1][n_b][1], c[1][n_b][2], c[1][n_b][3]);
                }
            }
        }
        __syncthreads();
        if (k0 + BK < Ic) {
            w4_cur = w4_nxt; w2_cur = w2_nxt; s8_cur = s8_nxt; sf_cur = sf_nxt;
        }
    }

    /* 5. Direct register epilogue (zero smem!) */
    const int n_mi = half_m ? 1 : 2;
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        if (mi >= n_mi) break;
        int r0 = wm + mi * 16 + g;
        int r1 = r0 + 8;
        if (r0 < m_cur) {
            float *y0 = Y + (size_t)(beg + m0 + r0) * O;
            #pragma unroll
            for (int nj = 0; nj < 4; nj++) {
                int c_loc = wn + nj * 8 + (t << 1);
                int col = n0 + c_loc;
                float v0 = c[mi][nj][0], v1 = c[mi][nj][1];
                if constexpr (FMT == INK2_XF_Q4) { v0 *= s_sc[c_loc]; v1 *= s_sc[c_loc + 1]; }
                if (col + 1 < O) {
                    if ((O & 1) == 0) *reinterpret_cast<float2 *>(y0 + col) = make_float2(v0, v1);
                    else { y0[col] = v0; y0[col + 1] = v1; }
                } else if (col < O) {
                    y0[col] = v0;
                }
            }
        }
        if (r1 < m_cur) {
            float *y1 = Y + (size_t)(beg + m0 + r1) * O;
            #pragma unroll
            for (int nj = 0; nj < 4; nj++) {
                int c_loc = wn + nj * 8 + (t << 1);
                int col = n0 + c_loc;
                float v0 = c[mi][nj][2], v1 = c[mi][nj][3];
                if constexpr (FMT == INK2_XF_Q4) { v0 *= s_sc[c_loc]; v1 *= s_sc[c_loc + 1]; }
                if (col + 1 < O) {
                    if ((O & 1) == 0) *reinterpret_cast<float2 *>(y1 + col) = make_float2(v0, v1);
                    else { y1[col] = v0; y1[col + 1] = v1; }
                } else if (col < O) {
                    y1[col] = v0;
                }
            }
        }
    }
#else
    (void)Q; (void)S_ptr; (void)al; (void)X; (void)Y; (void)beg_arr; (void)cnt_arr;
    (void)tile_e; (void)tile_m0; (void)d_ntiles; (void)Ic; (void)O;
#endif
}

__global__ void ink2_glu_rows_kernel(const float * __restrict__ gu,
                                     float * __restrict__ glu_f32,
                                     __nv_bfloat16 * __restrict__ glu_bf16,
                                     int T, int I, float gc, float uc, int write_bf16) {
    if ((I & 3) == 0) {
        int n4 = I >> 2;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (size_t)T * n4) return;
        int r = (int)(idx / n4), i4 = (int)(idx % n4);
        const float4 *gu4 = reinterpret_cast<const float4 *>(gu);
        float4 g = gu4[(size_t)r * (2 * n4) + i4];
        float4 u = gu4[(size_t)r * (2 * n4) + n4 + i4];
        float4 v = {
            ink2_glu_scalar(g.x, u.x, gc, uc), ink2_glu_scalar(g.y, u.y, gc, uc),
            ink2_glu_scalar(g.z, u.z, gc, uc), ink2_glu_scalar(g.w, u.w, gc, uc)
        };
        if (glu_f32) reinterpret_cast<float4 *>(glu_f32)[idx] = v;
        if (write_bf16) {
            __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
            __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
            uint2 q; memcpy(&q.x, &a, 4); memcpy(&q.y, &b, 4);
            reinterpret_cast<uint2 *>(glu_bf16)[idx] = q;
        }
        return;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * I;
    if (idx >= tot) return;
    int r = (int)(idx / I);
    int i = (int)(idx % I);
    float g = gu[(size_t)r * (2 * I) + i];
    float u = gu[(size_t)r * (2 * I) + I + i];
    float v = ink2_glu_scalar(g, u, gc, uc);
    if (glu_f32) glu_f32[idx] = v;
    if (write_bf16) glu_bf16[idx] = __float2bfloat16_rn(v);
}

__global__ void combine_rank_kernel(float * __restrict__ out, const float * __restrict__ slots,
                                    const int * __restrict__ rowof, const float * __restrict__ w,
                                    int S, int K, int D) {
    if ((D & 3) == 0) {
        int n4 = D >> 2;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (size_t)S * n4) return;
        int s = (int)(idx / n4), d4 = (int)(idx % n4);
        const float4 *s4 = reinterpret_cast<const float4 *>(slots);
        float4 acc = {0.f, 0.f, 0.f, 0.f};
        for (int a = 0; a < K; a++) {
            float wk = w[s * K + a];
            float4 v = s4[(size_t)rowof[s * K + a] * n4 + d4];
            acc.x += wk * v.x; acc.y += wk * v.y; acc.z += wk * v.z; acc.w += wk * v.w;
        }
        reinterpret_cast<float4 *>(out)[idx] = acc;
        return;
    }
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * D;
    if (idx >= tot) return;
    int s = (int)(idx / D);
    int d = (int)(idx % D);
    float sum = 0.f;
    for (int a = 0; a < K; a++) {
        sum += w[s * K + a] * slots[(size_t)rowof[s * K + a] * D + d];
    }
    out[idx] = sum;
}

/* ---------------- KV + conv state lifecycle ---------------- */
static inline int cfg_l_kv(const Ink2CudaCfg *c, int i) { return c->local[i] ? c->swa_kv : c->n_kv; }
static inline int cfg_l_hd(const Ink2CudaCfg *c, int i) { return c->local[i] ? c->swa_hd : c->head_dim; }
static inline int cfg_l_heads(const Ink2CudaCfg *c, int i) { return c->local[i] ? c->swa_heads : c->n_heads; }
static inline int cfg_l_ext(const Ink2CudaCfg *c, int i) { return c->local[i] ? c->window : c->rel_extent; }
static inline int cfg_sl_of(const Ink2CudaCfg *c, int p, int i) {
    return p == 0 ? i : c->n_layers + (p - 1) * (c->loop_e - c->loop_s) + (i - c->loop_s);
}

extern "C" int ink2_cuda_state_init(const Ink2CudaModel *gm, Ink2CudaState *gs, int kv_bf16) {
    memset(gs, 0, sizeof(*gs));
    if (!g_ok || !gm->active) return -1;
    const Ink2CudaCfg *c = &gm->c;
    const int P = c->conv_k - 1;
    gs->n_state = c->n_state;
    gs->l = (Ink2CudaLState *)calloc((size_t)c->n_state, sizeof(Ink2CudaLState));
    if (!gs->l) return -1;
    size_t esz = kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    for (int v = 0; v < c->n_state; v++) {
        Ink2CudaLState *st = &gs->l[v];
        int KV = cfg_l_kv(c, v), hd = cfg_l_hd(c, v);
        int kvdim = KV * hd;
        st->KV = KV;
        st->hd = hd;
        st->kvdim = kvdim;
        st->D = c->D;
        st->conv_k = c->conv_k;
        st->local = c->local[v];
        st->kv_bf16 = kv_bf16;
        if (st->local) {
            st->cap = c->window;
            size_t nb = (size_t)st->cap * kvdim * esz;
            if (cudaMalloc(&st->d_K, nb) != cudaSuccess || cudaMalloc(&st->d_V, nb) != cudaSuccess)
                goto fail;
            cudaMemset(st->d_K, 0, nb);
            cudaMemset(st->d_V, 0, nb);
        }
        if (P > 0) {
            for (int k = 0; k < 4; k++) {
                size_t cn = (size_t)(k < 2 ? kvdim : c->D) * P * sizeof(float);
                if (cudaMalloc(&st->d_cs[k], cn) != cudaSuccess) goto fail;
                cudaMemset(st->d_cs[k], 0, cn);
            }
        }
    }
    return 0;
fail:
    ink2_cuda_state_free(gs);
    return -1;
}

static cudaGraphExec_t g_dec_exec = nullptr;
static const Ink2CudaModel *g_dec_gm = nullptr;
static const Ink2CudaState *g_dec_gs = nullptr;
static uint64_t g_dec_sig = 0;

static cudaGraphExec_t g_batch_exec = nullptr;
static const Ink2CudaModel *g_batch_gm = nullptr;
static int g_batch_B = 0;
static uint64_t g_batch_sig = 0;

static void invalidate_dec_graph(void) {
    if (g_dec_exec) {
        cudaGraphExecDestroy(g_dec_exec);
        g_dec_exec = nullptr;
    }
    g_dec_gm = nullptr;
    g_dec_gs = nullptr;
    g_dec_sig = 0;
}

static void invalidate_batch_graph(void) {
    if (g_batch_exec) {
        cudaGraphExecDestroy(g_batch_exec);
        g_batch_exec = nullptr;
    }
    g_batch_gm = nullptr;
    g_batch_B = 0;
    g_batch_sig = 0;
}

extern "C" int ink2_cuda_state_reserve(const Ink2CudaModel *gm, Ink2CudaState *gs, int need) {
    const Ink2CudaCfg *c = &gm->c;
    int reallocated = 0;
    for (int v = 0; v < gs->n_state; v++) {
        Ink2CudaLState *st = &gs->l[v];
        if (st->local || need <= st->cap) continue;
        int ncap = st->cap ? st->cap : 64;
        while (ncap < need) ncap *= 2;
        int KV = cfg_l_kv(c, v), hd = cfg_l_hd(c, v);
        size_t esz = st->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
        size_t nb = (size_t)KV * ncap * hd * esz;
        void *nK = nullptr, *nV = nullptr;
        if (cudaMalloc(&nK, nb) != cudaSuccess || cudaMalloc(&nV, nb) != cudaSuccess) {
            cudaFree(nK); cudaFree(nV);
            return -1;
        }
        cudaMemsetAsync(nK, 0, nb, g_st);
        cudaMemsetAsync(nV, 0, nb, g_st);
        if (st->cap && gs->len > 0) {
            size_t copy_bytes = (size_t)gs->len * hd * esz;
            for (int h = 0; h < KV; h++) {
                cudaMemcpyAsync((char *)nK + (size_t)h * ncap * hd * esz,
                                (char *)st->d_K + (size_t)h * st->cap * hd * esz,
                                copy_bytes, cudaMemcpyDeviceToDevice, g_st);
                cudaMemcpyAsync((char *)nV + (size_t)h * ncap * hd * esz,
                                (char *)st->d_V + (size_t)h * st->cap * hd * esz,
                                copy_bytes, cudaMemcpyDeviceToDevice, g_st);
            }
        }
        cudaStreamSynchronize(g_st);
        cudaFree(st->d_K);
        cudaFree(st->d_V);
        st->d_K = nK;
        st->d_V = nV;
        st->cap = ncap;
        reallocated = 1;
    }
    if (reallocated) {
        if (gs == g_dec_gs) invalidate_dec_graph();
        invalidate_batch_graph();
    }
    return 0;
}

extern "C" void ink2_cuda_state_free(Ink2CudaState *gs) {
    if (!gs) return;
    if (gs == g_dec_gs) invalidate_dec_graph();
    invalidate_batch_graph();
    if (!gs->l) return;
    for (int v = 0; v < gs->n_state; v++) {
        cudaFree(gs->l[v].d_K);
        cudaFree(gs->l[v].d_V);
        for (int k = 0; k < 4; k++) cudaFree(gs->l[v].d_cs[k]);
    }
    free(gs->l);
    gs->l = nullptr;
    gs->n_state = 0;
    gs->len = 0;
}

extern "C" int ink2_cuda_state_snapshot_layer(const Ink2CudaLState *src, void *h_K, void *h_V, int h_cap,
                                              float *const h_cs[4], int len) {
    if (!g_ok) return -1;
    cudaStreamSynchronize(g_st);
    size_t esz = src->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    if (src->cap > 0 && h_cap > 0 && h_K && h_V) {
        int rows = src->local ? (len >= src->cap ? src->cap : len) : (len < src->cap ? len : src->cap);
        if (rows > h_cap) rows = h_cap;
        if (src->local && rows == src->cap && h_cap == src->cap) {
            size_t nb = (size_t)src->cap * src->kvdim * esz;
            if (cudaMemcpy(h_K, src->d_K, nb, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
            if (cudaMemcpy(h_V, src->d_V, nb, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        } else if (rows > 0) {
            size_t rbytes = (size_t)rows * src->hd * esz;
            for (int h = 0; h < src->KV; h++) {
                if (cudaMemcpy((char *)h_K + (size_t)h * h_cap * src->hd * esz,
                               (const char *)src->d_K + (size_t)h * src->cap * src->hd * esz,
                               rbytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
                if (cudaMemcpy((char *)h_V + (size_t)h * h_cap * src->hd * esz,
                               (const char *)src->d_V + (size_t)h * src->cap * src->hd * esz,
                               rbytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
            }
        }
    }
    int P = src->conv_k - 1;
    if (P > 0) {
        for (int k = 0; k < 4; k++) {
            if (!h_cs[k] || !src->d_cs[k]) continue;
            size_t cn = (size_t)(k < 2 ? src->kvdim : src->D) * P * sizeof(float);
            if (cudaMemcpy(h_cs[k], src->d_cs[k], cn, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        }
    }
    return 0;
}

extern "C" int ink2_cuda_state_restore_layer(Ink2CudaLState *dst, const void *h_K, const void *h_V, int h_cap,
                                             float *const h_cs[4], int len) {
    if (!g_ok) return -1;
    size_t esz = dst->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    if (dst->cap > 0 && h_cap > 0 && h_K && h_V) {
        int rows = dst->local ? (len >= dst->cap ? dst->cap : len) : (len < dst->cap ? len : dst->cap);
        if (rows > h_cap) rows = h_cap;
        if (dst->local && rows == dst->cap && h_cap == dst->cap) {
            size_t nb = (size_t)dst->cap * dst->kvdim * esz;
            if (cudaMemcpyAsync(dst->d_K, h_K, nb, cudaMemcpyHostToDevice, g_st) != cudaSuccess) return -1;
            if (cudaMemcpyAsync(dst->d_V, h_V, nb, cudaMemcpyHostToDevice, g_st) != cudaSuccess) return -1;
        } else if (rows > 0) {
            size_t rbytes = (size_t)rows * dst->hd * esz;
            for (int h = 0; h < dst->KV; h++) {
                if (cudaMemcpyAsync((char *)dst->d_K + (size_t)h * dst->cap * dst->hd * esz,
                                    (const char *)h_K + (size_t)h * h_cap * dst->hd * esz,
                                    rbytes, cudaMemcpyHostToDevice, g_st) != cudaSuccess) return -1;
                if (cudaMemcpyAsync((char *)dst->d_V + (size_t)h * dst->cap * dst->hd * esz,
                                    (const char *)h_V + (size_t)h * h_cap * dst->hd * esz,
                                    rbytes, cudaMemcpyHostToDevice, g_st) != cudaSuccess) return -1;
            }
        }
    }
    int P = dst->conv_k - 1;
    if (P > 0) {
        for (int k = 0; k < 4; k++) {
            if (!h_cs[k] || !dst->d_cs[k]) continue;
            size_t cn = (size_t)(k < 2 ? dst->kvdim : dst->D) * P * sizeof(float);
            if (cudaMemcpyAsync(dst->d_cs[k], h_cs[k], cn, cudaMemcpyHostToDevice, g_st) != cudaSuccess) return -1;
        }
    }
    cudaStreamSynchronize(g_st);
    return 0;
}

extern "C" int ink2_cuda_state_reset(Ink2CudaState *gs) {
    if (!g_ok || !gs || !gs->l) return -1;
    for (int v = 0; v < gs->n_state; v++) {
        Ink2CudaLState *st = &gs->l[v];
        size_t esz = st->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
        if (st->local && st->cap > 0 && st->d_K && st->d_V) {
            size_t nb = (size_t)st->cap * st->kvdim * esz;
            if (cudaMemsetAsync(st->d_K, 0, nb, g_st) != cudaSuccess ||
                cudaMemsetAsync(st->d_V, 0, nb, g_st) != cudaSuccess)
                return -1;
        }
        int P = st->conv_k - 1;
        if (P > 0) {
            for (int k = 0; k < 4; k++) {
                if (!st->d_cs[k]) continue;
                size_t cn = (size_t)(k < 2 ? st->kvdim : st->D) * P * sizeof(float);
                if (cudaMemsetAsync(st->d_cs[k], 0, cn, g_st) != cudaSuccess) return -1;
            }
        }
    }
    gs->len = 0;
    return cudaStreamSynchronize(g_st) == cudaSuccess ? 0 : -1;
}

extern "C" void ink2_cuda_state_rewind_free(Ink2CudaRewind *rw) {
    if (!rw) return;
    if (rw->d_K) {
        for (int v = 0; v < rw->n_state; v++) if (rw->d_K[v]) cudaFree(rw->d_K[v]);
        free(rw->d_K);
    }
    if (rw->d_V) {
        for (int v = 0; v < rw->n_state; v++) if (rw->d_V[v]) cudaFree(rw->d_V[v]);
        free(rw->d_V);
    }
    if (rw->d_cs) {
        for (int i = 0; i < rw->n_state * 4; i++) if (rw->d_cs[i]) cudaFree(rw->d_cs[i]);
        free(rw->d_cs);
    }
    memset(rw, 0, sizeof(*rw));
}

extern "C" int ink2_cuda_state_rewind_save(const Ink2CudaModel *gm, Ink2CudaRewind *rw,
                                           const Ink2CudaState *gs) {
    if (!g_ok || !gm || !rw || !gs || !gs->l) return -1;
    const int n_state = gs->n_state;
    const int kv_bf16 = gs->l[0].kv_bf16;
    if (!rw->d_cs || rw->n_state != n_state || rw->kv_bf16 != kv_bf16) {
        ink2_cuda_state_rewind_free(rw);
        rw->n_state = n_state;
        rw->kv_bf16 = kv_bf16;
        rw->d_K = (void **)calloc((size_t)n_state, sizeof(void *));
        rw->d_V = (void **)calloc((size_t)n_state, sizeof(void *));
        rw->d_cs = (float **)calloc((size_t)n_state * 4, sizeof(float *));
        if (!rw->d_K || !rw->d_V || !rw->d_cs) { ink2_cuda_state_rewind_free(rw); return -1; }
        size_t esz = kv_bf16 ? sizeof(uint16_t) : sizeof(float);
        for (int v = 0; v < n_state; v++) {
            const Ink2CudaLState *st = &gs->l[v];
            if (st->local && st->cap > 0) {
                size_t nb = (size_t)st->cap * st->kvdim * esz;
                if (cudaMalloc(&rw->d_K[v], nb) != cudaSuccess ||
                    cudaMalloc(&rw->d_V[v], nb) != cudaSuccess) {
                    ink2_cuda_state_rewind_free(rw);
                    return -1;
                }
            }
            int P = st->conv_k - 1;
            if (P > 0) {
                for (int k = 0; k < 4; k++) {
                    size_t cn = (size_t)(k < 2 ? st->kvdim : st->D) * P * sizeof(float);
                    if (cudaMalloc(&rw->d_cs[v * 4 + k], cn) != cudaSuccess) {
                        ink2_cuda_state_rewind_free(rw);
                        return -1;
                    }
                }
            }
        }
    }
    size_t esz = kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    for (int v = 0; v < n_state; v++) {
        const Ink2CudaLState *st = &gs->l[v];
        if (st->local && st->cap > 0 && st->d_K && st->d_V && rw->d_K[v] && rw->d_V[v]) {
            size_t nb = (size_t)st->cap * st->kvdim * esz;
            if (cudaMemcpyAsync(rw->d_K[v], st->d_K, nb, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess ||
                cudaMemcpyAsync(rw->d_V[v], st->d_V, nb, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
                return -1;
        }
        int P = st->conv_k - 1;
        if (P > 0) {
            for (int k = 0; k < 4; k++) {
                if (!st->d_cs[k] || !rw->d_cs[v * 4 + k]) continue;
                size_t cn = (size_t)(k < 2 ? st->kvdim : st->D) * P * sizeof(float);
                if (cudaMemcpyAsync(rw->d_cs[v * 4 + k], st->d_cs[k], cn, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
                    return -1;
            }
        }
    }
    return cudaStreamSynchronize(g_st) == cudaSuccess ? 0 : -1;
}

extern "C" int ink2_cuda_state_rewind_restore(Ink2CudaState *gs, const Ink2CudaRewind *rw, int rw_len) {
    if (!g_ok || !gs || !gs->l || !rw || !rw->d_cs || rw->n_state != gs->n_state) return -1;
    size_t esz = rw->kv_bf16 ? sizeof(uint16_t) : sizeof(float);
    for (int v = 0; v < gs->n_state; v++) {
        Ink2CudaLState *st = &gs->l[v];
        if (st->local && st->cap > 0 && st->d_K && st->d_V && rw->d_K[v] && rw->d_V[v]) {
            size_t nb = (size_t)st->cap * st->kvdim * esz;
            if (cudaMemcpyAsync(st->d_K, rw->d_K[v], nb, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess ||
                cudaMemcpyAsync(st->d_V, rw->d_V[v], nb, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
                return -1;
        }
        int P = st->conv_k - 1;
        if (P > 0) {
            for (int k = 0; k < 4; k++) {
                if (!st->d_cs[k] || !rw->d_cs[v * 4 + k]) continue;
                size_t cn = (size_t)(k < 2 ? st->kvdim : st->D) * P * sizeof(float);
                if (cudaMemcpyAsync(st->d_cs[k], rw->d_cs[v * 4 + k], cn, cudaMemcpyDeviceToDevice, g_st) != cudaSuccess)
                    return -1;
            }
        }
    }
    gs->len = rw_len;
    return cudaStreamSynchronize(g_st) == cudaSuccess ? 0 : -1;
}

/* ---------------- GPU S=1 sampling structs & kernels ---------------- */
static constexpr int INK2_SMP_BLOCKS = 128;
static constexpr int INK2_SMP_MAX_CAND = 2048;

struct Ink2SmpHdr {
    double sum_exp;
    float best_val;
    int best_idx;
    int cand_cnt;
    int has_nonfinite;
};

struct Ink2SmpBuf {
    Ink2SmpHdr hdr;
    float cand_val[INK2_SMP_MAX_CAND];
    int cand_idx[INK2_SMP_MAX_CAND];
};

struct Ink2SmpPair {
    float v;
    int i;
};

static int ink2_smp_pair_desc(const void *a, const void *b) {
    const Ink2SmpPair *pa = (const Ink2SmpPair *)a;
    const Ink2SmpPair *pb = (const Ink2SmpPair *)b;
    if (pb->v != pa->v) return pb->v > pa->v ? 1 : -1;
    return pa->i < pb->i ? -1 : (pa->i > pb->i ? 1 : 0);
}

__global__ static void ink2_argmax_stage1_kernel(const float * __restrict__ logits, int V,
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

__global__ static void ink2_argmax_stage2_kernel(const float * __restrict__ part_val,
                                                 const int * __restrict__ part_idx,
                                                 Ink2SmpBuf * __restrict__ d_smp) {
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

__global__ static void ink2_sample_filter_kernel(const float * __restrict__ logits, int V,
                                                 float temp, Ink2SmpBuf * __restrict__ d_smp,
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
                if (slot < INK2_SMP_MAX_CAND) {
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

__global__ static void ink2_sample_finalize_kernel(const double * __restrict__ part_sum,
                                                   Ink2SmpBuf * __restrict__ d_smp) {
    __shared__ double s_sum[INK2_SMP_BLOCKS];
    s_sum[threadIdx.x] = part_sum[threadIdx.x];
    __syncthreads();
    for (int s = INK2_SMP_BLOCKS >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) d_smp->hdr.sum_exp = s_sum[0];
}

/* ---------------- persistent device scratch workspace ---------------- */
struct DevWS {
    void *d_x = nullptr, *d_hq = nullptr, *d_hk = nullptr, *d_hv = nullptr;
    void *d_nq = nullptr, *d_nk = nullptr, *d_nv = nullptr, *d_a = nullptr, *d_res = nullptr;
    void *d_pre = nullptr, *d_xprev = nullptr, *d_mbuf = nullptr;
    void *d_blocks = nullptr, *d_prevb = nullptr;
    void *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_rr = nullptr, *d_gt = nullptr;
    void *d_sk = nullptr, *d_ctx = nullptr, *d_conv_tmp = nullptr, *d_dyn = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_xh = nullptr; /* BF16 activation scratch for TC GEMM */
    void *d_lg_hn = nullptr, *d_lg_z = nullptr, *d_lg_fv = nullptr, *d_lg_gv = nullptr;
    void *d_rlogits = nullptr, *d_sel = nullptr, *d_w = nullptr;
    void *d_cnt = nullptr, *d_beg = nullptr, *d_cur = nullptr, *d_grow = nullptr, *d_rowof = nullptr;
    void *d_tile_e = nullptr, *d_tile_m0 = nullptr, *d_ntiles = nullptr;
    void *d_xg = nullptr, *d_xg_bf16 = nullptr, *d_gu = nullptr, *d_glu = nullptr, *d_glu_bf16 = nullptr, *d_slot = nullptr;
    void *d_logits = nullptr, *d_pos = nullptr, *d_sdpa_part = nullptr;
    void *d_res_meta = nullptr, *d_rcnt = nullptr;
    Ink2SmpBuf *d_smp_buf = nullptr;
    float *d_smp_pval = nullptr;
    int *d_smp_pidx = nullptr;
    double *d_smp_psum = nullptr;
    Ink2SmpBuf *h_smp = nullptr;
    void *h_emb = nullptr, *h_logits = nullptr, *h_moex = nullptr, *h_moeo = nullptr, *h_pos = nullptr;

    size_t c_x = 0, c_hq = 0, c_hk = 0, c_hv = 0, c_nq = 0, c_nk = 0, c_nv = 0, c_a = 0, c_res = 0;
    size_t c_pre = 0, c_xprev = 0, c_mbuf = 0, c_blocks = 0, c_prevb = 0;
    size_t c_q = 0, c_k = 0, c_v = 0, c_rr = 0, c_gt = 0, c_sk = 0, c_ctx = 0, c_conv = 0, c_dyn = 0;
    size_t c_kbf = 0, c_vbf = 0, c_xh = 0;
    size_t c_lghn = 0, c_lgz = 0, c_lgfv = 0, c_lggv = 0;
    size_t c_rlog = 0, c_sel = 0, c_w = 0, c_cnt = 0, c_beg = 0, c_cur = 0, c_grow = 0, c_rowof = 0;
    size_t c_tile_e = 0, c_tile_m0 = 0, c_ntiles = 0;
    size_t c_xg = 0, c_xgbf = 0, c_gu = 0, c_glu = 0, c_glubf = 0, c_slot = 0, c_logits = 0;
    size_t c_pos = 0, c_sdpa_part = 0, c_res_meta = 0, c_rcnt = 0;
    size_t ch_emb = 0, ch_logits = 0, ch_moex = 0, ch_moeo = 0, ch_pos = 0;
};
static DevWS g_ws;

static int ensure_ws(const Ink2CudaCfg *c, int S, int logits_all, int has_logits) {
    const size_t SD = (size_t)S * c->D * sizeof(float);
    const int maxb = (c->n_layers + c->res_block - 1) / c->res_block;
    const int maxH = c->n_heads > c->swa_heads ? c->n_heads : c->swa_heads;
    const int maxKV = c->n_kv > c->swa_kv ? c->n_kv : c->swa_kv;
    const int maxHD = c->head_dim > c->swa_hd ? c->head_dim : c->swa_hd;
    const int max_qdim = maxH * maxHD;
    const int max_kvdim = maxKV * maxHD;
    const int max_I = c->D > max_qdim ? c->D : max_qdim;
    const int r = c->loop_r > 0 ? c->loop_r : 1;
    const int T = S * c->K;

    if (grow_dev(&g_ws.d_x, &g_ws.c_x, SD) ||
        grow_dev(&g_ws.d_hq, &g_ws.c_hq, SD) ||
        grow_dev(&g_ws.d_hk, &g_ws.c_hk, SD) ||
        grow_dev(&g_ws.d_hv, &g_ws.c_hv, SD) ||
        grow_dev(&g_ws.d_nq, &g_ws.c_nq, SD) ||
        grow_dev(&g_ws.d_nk, &g_ws.c_nk, SD) ||
        grow_dev(&g_ws.d_nv, &g_ws.c_nv, SD) ||
        grow_dev(&g_ws.d_a, &g_ws.c_a, SD) ||
        grow_dev(&g_ws.d_res, &g_ws.c_res, SD) ||
        grow_dev(&g_ws.d_blocks, &g_ws.c_blocks, (size_t)maxb * SD) ||
        grow_dev(&g_ws.d_prevb, &g_ws.c_prevb, (size_t)maxb * SD) ||
        grow_dev(&g_ws.d_pre, &g_ws.c_pre, SD) ||
        grow_dev(&g_ws.d_xprev, &g_ws.c_xprev, SD) ||
        grow_dev(&g_ws.d_mbuf, &g_ws.c_mbuf, 4 * SD) ||
        grow_dev(&g_ws.d_q, &g_ws.c_q, (size_t)S * max_qdim * sizeof(float)) ||
        grow_dev(&g_ws.d_k, &g_ws.c_k, (size_t)S * max_kvdim * sizeof(float)) ||
        grow_dev(&g_ws.d_v, &g_ws.c_v, (size_t)S * max_kvdim * sizeof(float)) ||
        grow_dev(&g_ws.d_rr, &g_ws.c_rr, (size_t)S * maxH * c->d_rel * sizeof(float)) ||
        grow_dev(&g_ws.d_gt, &g_ws.c_gt, (size_t)S * max_qdim * sizeof(float)) ||
        grow_dev(&g_ws.d_sk, &g_ws.c_sk, (size_t)S * maxH * sizeof(float)) ||
        grow_dev(&g_ws.d_ctx, &g_ws.c_ctx, (size_t)S * max_qdim * sizeof(float)) ||
        grow_dev(&g_ws.d_conv_tmp, &g_ws.c_conv, (size_t)S * (c->D > max_kvdim ? c->D : max_kvdim) * sizeof(float)) ||
        grow_dev(&g_ws.d_dyn, &g_ws.c_dyn, (size_t)S * maxKV * c->conv_k * sizeof(float)) ||
        grow_dev(&g_ws.d_k_bf16, &g_ws.c_kbf, (size_t)S * max_kvdim * sizeof(uint16_t)) ||
        grow_dev(&g_ws.d_v_bf16, &g_ws.c_vbf, (size_t)S * max_kvdim * sizeof(uint16_t)) ||
        grow_dev(&g_ws.d_xh, &g_ws.c_xh, (size_t)S * (2 * c->D > max_I ? 2 * c->D : max_I) * sizeof(uint16_t)) ||
        grow_dev(&g_ws.d_lg_hn, &g_ws.c_lghn, 2 * SD) ||
        grow_dev(&g_ws.d_lg_z, &g_ws.c_lgz, (size_t)(S > 3 ? S : 3) * r * sizeof(float)) ||
        grow_dev(&g_ws.d_lg_fv, &g_ws.c_lgfv, SD) ||
        grow_dev(&g_ws.d_lg_gv, &g_ws.c_lggv, SD) ||
        grow_dev(&g_ws.d_rlogits, &g_ws.c_rlog, (size_t)S * c->E * sizeof(float)) ||
        grow_dev(&g_ws.d_sel, &g_ws.c_sel, (size_t)T * sizeof(int)) ||
        grow_dev(&g_ws.d_w, &g_ws.c_w, (size_t)T * sizeof(float)) ||
        grow_dev(&g_ws.d_cnt, &g_ws.c_cnt, (size_t)c->E * sizeof(int)) ||
        grow_dev(&g_ws.d_beg, &g_ws.c_beg, (size_t)c->E * sizeof(int)) ||
        grow_dev(&g_ws.d_cur, &g_ws.c_cur, (size_t)(c->E + 1) * sizeof(int)) ||
        grow_dev(&g_ws.d_grow, &g_ws.c_grow, (size_t)T * sizeof(int)) ||
        grow_dev(&g_ws.d_rowof, &g_ws.c_rowof, (size_t)T * sizeof(int)) ||
        grow_dev(&g_ws.d_glu, &g_ws.c_glu, (size_t)T * c->moe_I * sizeof(float)) ||
        grow_dev(&g_ws.d_pos, &g_ws.c_pos, (size_t)S * sizeof(int)) ||
        grow_dev(&g_ws.d_sdpa_part, &g_ws.c_sdpa_part, (size_t)maxH * INK2_SDPA_SPLITS_MAX * (maxHD + 2) * sizeof(float)) ||
        grow_dev(&g_ws.d_res_meta, &g_ws.c_res_meta, 256 * sizeof(float)) ||
        grow_pinned(&g_ws.h_emb, &g_ws.ch_emb, SD) ||
        grow_pinned(&g_ws.h_pos, &g_ws.ch_pos, (size_t)S * sizeof(int)) ||
        grow_pinned(&g_ws.h_moex, &g_ws.ch_moex, SD) ||
        grow_pinned(&g_ws.h_moeo, &g_ws.ch_moeo, SD))
        return -1;
    if (g_ws.c_rcnt < sizeof(int)) {
        if (grow_dev(&g_ws.d_rcnt, &g_ws.c_rcnt, sizeof(int))) return -1;
        cudaMemset(g_ws.d_rcnt, 0, sizeof(int));
    }

    if (S > 1) {
        size_t max_tiles = (size_t)((T + 127) / 128 + c->E);
        if (grow_dev(&g_ws.d_xg, &g_ws.c_xg, (size_t)T * c->D * sizeof(float)) ||
            grow_dev(&g_ws.d_xg_bf16, &g_ws.c_xgbf, (size_t)T * c->D * sizeof(uint16_t)) ||
            grow_dev(&g_ws.d_gu, &g_ws.c_gu, (size_t)T * 2 * c->moe_I * sizeof(float)) ||
            grow_dev(&g_ws.d_glu_bf16, &g_ws.c_glubf, (size_t)T * c->moe_I * sizeof(uint16_t)) ||
            grow_dev(&g_ws.d_slot, &g_ws.c_slot, (size_t)T * c->D * sizeof(float)) ||
            grow_dev(&g_ws.d_tile_e, &g_ws.c_tile_e, max_tiles * sizeof(int)) ||
            grow_dev(&g_ws.d_tile_m0, &g_ws.c_tile_m0, max_tiles * sizeof(int)) ||
            grow_dev(&g_ws.d_ntiles, &g_ws.c_ntiles, sizeof(int)))
            return -1;
    }
    if (has_logits) {
        size_t ln = (size_t)(logits_all ? S : 1) * c->unpad_vocab * sizeof(float);
        if (grow_dev(&g_ws.d_logits, &g_ws.c_logits, ln) ||
            grow_pinned(&g_ws.h_logits, &g_ws.ch_logits, ln))
            return -1;
    }
    return 0;
}

static int ensure_smp_ws(void) {
    if (g_ws.d_smp_buf) return 0;
    if (cudaMalloc(&g_ws.d_smp_buf, sizeof(Ink2SmpBuf)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_ws.d_smp_pval, (size_t)INK2_SMP_BLOCKS * sizeof(float)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_ws.d_smp_pidx, (size_t)INK2_SMP_BLOCKS * sizeof(int)) != cudaSuccess) return -1;
    if (cudaMalloc(&g_ws.d_smp_psum, (size_t)INK2_SMP_BLOCKS * sizeof(double)) != cudaSuccess) return -1;
    if (cudaHostAlloc(&g_ws.h_smp, sizeof(Ink2SmpBuf), cudaHostAllocDefault) != cudaSuccess) return -1;
    return 0;
}

/* ---------------- dispatch helpers ---------------- */
static int g_sm_major = 0;

static void check_sm_arch(void) {
    if (g_sm_major) return;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_sm_major, cudaDevAttrComputeCapabilityMajor, dev);
}

static void launch_mmw(float *y, const float *x, Ink2CudaWt W, int S, int I, int O,
                       int f32_act, float logit_cap, const __nv_bfloat16 *xh_preconv) {
    if (S == 1) {
        if (W.is_q8) {
            if (O <= 256)
                gemv_smallo_s1_kernel<2><<<(unsigned)O, 128, 0, g_st>>>(W.d, W.s, x, y, I, O, logit_cap);
            else if (O >= 4096)
                gemv_q8_4row_kernel<<<(unsigned)((O + 31) / 32), 256, 0, g_st>>>(
                    (const int8_t *)W.d, W.s, x, y, I, O, logit_cap);
            else
                gemv_vec_kernel<2><<<(unsigned)((O + 15) / 16), 256, 0, g_st>>>(W.d, W.s, x, y, I, O, logit_cap);
        } else if (W.is_bf16) {
            if (O <= 256)
                gemv_smallo_s1_kernel<1><<<(unsigned)O, 128, 0, g_st>>>(W.d, nullptr, x, y, I, O, logit_cap);
            else
                gemv_vec_kernel<1><<<(unsigned)((O + 15) / 16), 256, 0, g_st>>>(W.d, nullptr, x, y, I, O, logit_cap);
        } else {
            if (O <= 256)
                gemv_smallo_s1_kernel<0><<<(unsigned)O, 128, 0, g_st>>>(W.d, nullptr, x, y, I, O, logit_cap);
            else
                gemv_vec_kernel<0><<<(unsigned)((O + 7) / 8), 128, 0, g_st>>>(W.d, nullptr, x, y, I, O, logit_cap);
        }
        return;
    }
    if (S <= 8) {
        dispatch_gemm_smalls(W, x, y, S, I, O, logit_cap);
        return;
    }
    if ((W.is_q8 || W.is_bf16) && !f32_act && g_sm_major >= 8) {
        const __nv_bfloat16 *xh = xh_preconv;
        if (!xh) {
            size_t n = (size_t)S * I;
            f32_to_bf16_kernel<<<(unsigned)((n + 1023) / 1024), 256, 0, g_st>>>(x, (__nv_bfloat16 *)g_ws.d_xh, n);
            xh = (const __nv_bfloat16 *)g_ws.d_xh;
        }
        if (W.is_q8 && S >= 64) {
            dim3 grid((unsigned)((O + 63) / 64), (unsigned)((S + 127) / 128));
            gemm_q8_mma_kernel<<<grid, 256, 0, g_st>>>((const int8_t *)W.d, W.s, xh, y, S, I, O);
        } else if (W.is_q8) {
            dim3 grid((unsigned)((O + 63) / 64), (unsigned)((S + 63) / 64));
            gemm_q8_tc_kernel<<<grid, 256, 0, g_st>>>((const int8_t *)W.d, W.s, xh, y, S, I, O);
        } else {
            dim3 grid((unsigned)((O + 63) / 64), (unsigned)((S + 63) / 64));
            gemm_bf16_tc_kernel<<<grid, 128, 0, g_st>>>((const __nv_bfloat16 *)W.d, xh, y, S, I, O);
        }
    } else {
        dim3 grid((unsigned)((O + 31) / 32), (unsigned)((S + 31) / 32));
        gemm_f32_tiled_kernel<<<grid, dim3(16, 16), 0, g_st>>>(W.d, W.s, W.is_bf16, W.is_q8, x, y, S, I, O);
    }
    if (logit_cap > 0.f) {
        size_t n = (size_t)S * O;
        logit_softcap_kernel<<<(unsigned)((n + 255) / 256), 256, 0, g_st>>>(y, n, logit_cap);
    }
}

static void launch_sconv_static(float *seq, int S, int C, const float *w, float *state, int K) {
    if (S == 1) {
        sconv_static_s1_kernel<<<(unsigned)((C + 255) / 256), 256, 0, g_st>>>(seq, w, state, C, K);
    } else {
        size_t tot = (size_t)S * C;
        cudaMemcpyAsync(g_ws.d_conv_tmp, seq, tot * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
        sconv_static_multi_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, g_st>>>(
            seq, (const float *)g_ws.d_conv_tmp, w, state, S, C, K);
        sconv_update_state_kernel<<<(unsigned)((C + 255) / 256), 256, 0, g_st>>>(
            state, (const float *)g_ws.d_conv_tmp, S, C, K);
    }
}

static void launch_sconv_dynamic(float *seq, const float *xin, int S, int C, int hd, int KV,
                                 const float *stw, const float *wp, float *state, int K, int D, int f32_act) {
    Ink2CudaWt Wp = { (void *)wp, nullptr, 0, 0 };
    launch_mmw((float *)g_ws.d_dyn, xin, Wp, S, D, KV * K, f32_act, 0.f, nullptr);
    if (S == 1) {
        sconv_dynamic_s1_kernel<<<(unsigned)((C + 255) / 256), 256, 0, g_st>>>(
            seq, (const float *)g_ws.d_dyn, stw, state, C, hd, K);
    } else {
        size_t tot = (size_t)S * C;
        cudaMemcpyAsync(g_ws.d_conv_tmp, seq, tot * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
        sconv_dynamic_multi_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, g_st>>>(
            seq, (const float *)g_ws.d_conv_tmp, (const float *)g_ws.d_dyn, stw, state, S, C, hd, KV, K);
        sconv_update_state_kernel<<<(unsigned)((C + 255) / 256), 256, 0, g_st>>>(
            state, (const float *)g_ws.d_conv_tmp, S, C, K);
    }
}

static void launch_loop_gate(const Ink2CudaCfg *c, Ink2CudaWt W, Ink2CudaWt F, Ink2CudaWt G,
                             float *out, const float *h, const float *msg, int S, int f32_act) {
    const int D = c->D, r = c->loop_r;
    if (S == 1) {
        LoopDown3 ld = {};
        ld.W[0] = W.d; ld.S[0] = W.s; ld.h[0] = h; ld.msg[0] = msg;
        ld.is_bf16[0] = W.is_bf16; ld.is_q8[0] = W.is_q8;
        loop_down_unorm_s1_kernel<<<dim3((unsigned)r, 1), 128, 0, g_st>>>(ld, (float *)g_ws.d_lg_z, D, r, c->eps);
        loop_up_blend_s1_kernel<<<(unsigned)((D + 15) / 16), 256, 0, g_st>>>(
            out, h, msg, (const float *)g_ws.d_lg_z,
            F.d, F.s, F.is_bf16, F.is_q8,
            G.d, G.s, G.is_bf16, G.is_q8, r, D);
    } else {
        unorm_concat_kernel<<<dim3((unsigned)S, 2), 256, 0, g_st>>>((float *)g_ws.d_lg_hn, h, msg, D, c->eps);
        launch_mmw((float *)g_ws.d_lg_z, (const float *)g_ws.d_lg_hn, W, S, 2 * D, r, f32_act, 0.f, nullptr);
        const __nv_bfloat16 *xh_z = nullptr;
        if (!f32_act && g_sm_major >= 8 && S > 8) {
            size_t nz = (size_t)S * r;
            f32_to_bf16_kernel<<<(unsigned)((nz + 1023) / 1024), 256, 0, g_st>>>(
                (const float *)g_ws.d_lg_z, (__nv_bfloat16 *)g_ws.d_xh, nz);
            xh_z = (const __nv_bfloat16 *)g_ws.d_xh;
        }
        launch_mmw((float *)g_ws.d_lg_fv, (const float *)g_ws.d_lg_z, F, S, r, D, f32_act, 0.f, xh_z);
        launch_mmw((float *)g_ws.d_lg_gv, (const float *)g_ws.d_lg_z, G, S, r, D, f32_act, 0.f, xh_z);
        size_t sd = (size_t)S * D;
        loop_blend_kernel<<<(unsigned)((sd + 255) / 256), 256, 0, g_st>>>(
            out, h, msg, (const float *)g_ws.d_lg_fv, (const float *)g_ws.d_lg_gv, sd);
    }
}

static void launch_loop_gate3_s1(const Ink2CudaCfg *c, const Ink2CudaLayer *L,
                                 float *d_hq, float *d_hk, float *d_hv,
                                 const float *iq, const float *ik, const float *iv,
                                 float *const *msg) {
    const int D = c->D, r = c->loop_r;
    LoopDown3 ld;
    ld.W[0] = L->lg_down[0].d; ld.S[0] = L->lg_down[0].s; ld.h[0] = iq; ld.msg[0] = msg[0]; ld.is_bf16[0] = L->lg_down[0].is_bf16; ld.is_q8[0] = L->lg_down[0].is_q8;
    ld.W[1] = L->lg_down[1].d; ld.S[1] = L->lg_down[1].s; ld.h[1] = ik; ld.msg[1] = msg[1]; ld.is_bf16[1] = L->lg_down[1].is_bf16; ld.is_q8[1] = L->lg_down[1].is_q8;
    ld.W[2] = L->lg_down[2].d; ld.S[2] = L->lg_down[2].s; ld.h[2] = iv; ld.msg[2] = msg[2]; ld.is_bf16[2] = L->lg_down[2].is_bf16; ld.is_q8[2] = L->lg_down[2].is_q8;
    loop_down_unorm_s1_kernel<<<dim3((unsigned)r, 3), 128, 0, g_st>>>(ld, (float *)g_ws.d_lg_z, D, r, c->eps);

    LoopUp3 lu;
    for (int g = 0; g < 3; g++) {
        lu.Wf[g] = L->lg_fgt[g].d;   lu.Sf[g] = L->lg_fgt[g].s;   lu.f_bf16[g] = L->lg_fgt[g].is_bf16;   lu.f_q8[g] = L->lg_fgt[g].is_q8;
        lu.Wg[g] = L->lg_gain[g].d;  lu.Sg[g] = L->lg_gain[g].s;  lu.g_bf16[g] = L->lg_gain[g].is_bf16;  lu.g_q8[g] = L->lg_gain[g].is_q8;
    }
    lu.h[0] = iq; lu.h[1] = ik; lu.h[2] = iv;
    lu.msg[0] = msg[0]; lu.msg[1] = msg[1]; lu.msg[2] = msg[2];
    lu.out[0] = d_hq; lu.out[1] = d_hk; lu.out[2] = d_hv;
    loop_up_blend3_s1_kernel<<<(unsigned)((D + 15) / 16), 256, 0, g_st>>>(lu, (const float *)g_ws.d_lg_z, r, D);
}

template<int FMT>
static void dispatch_moe_gpu_fmt(const Ink2CudaCfg *c, const Ink2CudaLayer *L,
                                 const float *d_x, float *d_out, int S, int f32_act,
                                 Ink2CudaProf *prof) {
    const int E = c->E, K = c->K, D = c->D, I = c->moe_I;
    double t0 = 0.0;
    if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }

    if (S == 1) {
        if (E <= 128) {
            unsigned rgrid = (unsigned)((E + 1) / 2);
            if (L->router.is_q8) {
                router_fused_s1_kernel<2><<<rgrid, 128, 0, g_st>>>(
                    L->router.d, L->router.s, d_x, L->rbias,
                    (float *)g_ws.d_rlogits, (int *)g_ws.d_rcnt,
                    (int *)g_ws.d_sel, (float *)g_ws.d_w, D, E, K, c->route_scale);
            } else if (L->router.is_bf16) {
                router_fused_s1_kernel<1><<<rgrid, 128, 0, g_st>>>(
                    L->router.d, nullptr, d_x, L->rbias,
                    (float *)g_ws.d_rlogits, (int *)g_ws.d_rcnt,
                    (int *)g_ws.d_sel, (float *)g_ws.d_w, D, E, K, c->route_scale);
            } else {
                router_fused_s1_kernel<0><<<rgrid, 128, 0, g_st>>>(
                    L->router.d, nullptr, d_x, L->rbias,
                    (float *)g_ws.d_rlogits, (int *)g_ws.d_rcnt,
                    (int *)g_ws.d_sel, (float *)g_ws.d_w, D, E, K, c->route_scale);
            }
        } else {
            launch_mmw((float *)g_ws.d_rlogits, d_x, L->router, 1, D, E, f32_act, 0.f, nullptr);
            route_topk_kernel<<<1, 128, 0, g_st>>>((const float *)g_ws.d_rlogits, L->rbias,
                                                   (int *)g_ws.d_sel, (float *)g_ws.d_w, nullptr,
                                                   1, E, K, c->route_scale);
        }
        if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->moer += now - t0; t0 = now; }
        moe_gu_glu_s1_kernel<FMT><<<dim3((unsigned)((I + 3) / 4), (unsigned)K), 128, 0, g_st>>>(
            L->d_q_gu, L->d_s_gu, L->d_al_gu, d_x, (const int *)g_ws.d_sel,
            (float *)g_ws.d_glu, D, I, c->gate_cap, c->up_cap);
        moe_dn_reduce_s1_kernel<FMT><<<(unsigned)((D + 1) / 2), 128, 0, g_st>>>(
            L->d_q_dn, L->d_s_dn, L->d_al_dn, (const float *)g_ws.d_glu,
            (const int *)g_ws.d_sel, (const float *)g_ws.d_w, d_out, K, I, D);
        if (prof) { cudaStreamSynchronize(g_st); prof->moee += host_now_s() - t0; }
        return;
    }

    launch_mmw((float *)g_ws.d_rlogits, d_x, L->router, S, D, E, f32_act, 0.f, nullptr);
    int T = S * K;
    cudaMemsetAsync(g_ws.d_cnt, 0, (size_t)E * sizeof(int), g_st);
    route_topk_kernel<<<S, 128, 0, g_st>>>((const float *)g_ws.d_rlogits, L->rbias,
                                           (int *)g_ws.d_sel, (float *)g_ws.d_w, (int *)g_ws.d_cnt,
                                           S, E, K, c->route_scale);
    prefix_sum_experts_kernel<<<1, 1, 0, g_st>>>((const int *)g_ws.d_cnt, (int *)g_ws.d_beg, (int *)g_ws.d_cur,
                                                 (int *)g_ws.d_tile_e, (int *)g_ws.d_tile_m0,
                                                 (int *)g_ws.d_ntiles, E);
    build_scatter_idx_kernel<<<(unsigned)E, 128, 0, g_st>>>((const int *)g_ws.d_sel, (const int *)g_ws.d_beg,
                                                            (const int *)g_ws.d_cnt,
                                                            (int *)g_ws.d_grow, (int *)g_ws.d_rowof, S, K);
    if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->moer += now - t0; t0 = now; }

    int use_tc = (!f32_act && g_sm_major >= 8 && S > 8 && (D % 32 == 0) && (I % 32 == 0));
    size_t tot_td = (D & 3) == 0 ? (size_t)T * (D >> 2) : (size_t)T * D;
    gather_rows_f32_and_bf16_kernel<<<(unsigned)((tot_td + 255) / 256), 256, 0, g_st>>>(
        use_tc ? nullptr : (float *)g_ws.d_xg,
        use_tc ? (__nv_bfloat16 *)g_ws.d_xg_bf16 : nullptr,
        d_x, (const int *)g_ws.d_grow, T, D, use_tc);

    size_t tot_ti = (I & 3) == 0 ? (size_t)T * (I >> 2) : (size_t)T * I;
    if (use_tc) {
        int max_tiles = (T + 127) / 128 + E;
        moe_group_mma_kernel<FMT><<<dim3((unsigned)((2 * I + 63) / 64), (unsigned)max_tiles), 256, 0, g_st>>>(
            L->d_q_gu, L->d_s_gu, L->d_al_gu, (const __nv_bfloat16 *)g_ws.d_xg_bf16,
            (float *)g_ws.d_gu, (const int *)g_ws.d_beg, (const int *)g_ws.d_cnt,
            (const int *)g_ws.d_tile_e, (const int *)g_ws.d_tile_m0, (const int *)g_ws.d_ntiles, D, 2 * I);
        ink2_glu_rows_kernel<<<(unsigned)((tot_ti + 255) / 256), 256, 0, g_st>>>(
            (const float *)g_ws.d_gu, nullptr, (__nv_bfloat16 *)g_ws.d_glu_bf16,
            T, I, c->gate_cap, c->up_cap, 1);
        moe_group_mma_kernel<FMT><<<dim3((unsigned)((D + 63) / 64), (unsigned)max_tiles), 256, 0, g_st>>>(
            L->d_q_dn, L->d_s_dn, L->d_al_dn, (const __nv_bfloat16 *)g_ws.d_glu_bf16,
            (float *)g_ws.d_slot, (const int *)g_ws.d_beg, (const int *)g_ws.d_cnt,
            (const int *)g_ws.d_tile_e, (const int *)g_ws.d_tile_m0, (const int *)g_ws.d_ntiles, I, D);
    } else {
        int max_act = T < E ? T : E;
        moe_group_warp_kernel<FMT><<<dim3((unsigned)((2 * I + 7) / 8), (unsigned)max_act), 128, 0, g_st>>>(
            L->d_q_gu, L->d_s_gu, L->d_al_gu, (const float *)g_ws.d_xg,
            (float *)g_ws.d_gu, (const int *)g_ws.d_beg, (const int *)g_ws.d_cnt,
            (const int *)g_ws.d_cur, D, 2 * I);
        ink2_glu_rows_kernel<<<(unsigned)((tot_ti + 255) / 256), 256, 0, g_st>>>(
            (const float *)g_ws.d_gu, (float *)g_ws.d_glu, nullptr,
            T, I, c->gate_cap, c->up_cap, 0);
        moe_group_warp_kernel<FMT><<<dim3((unsigned)((D + 7) / 8), (unsigned)max_act), 128, 0, g_st>>>(
            L->d_q_dn, L->d_s_dn, L->d_al_dn, (const float *)g_ws.d_glu,
            (float *)g_ws.d_slot, (const int *)g_ws.d_beg, (const int *)g_ws.d_cnt,
            (const int *)g_ws.d_cur, I, D);
    }
    size_t tot_sd = (D & 3) == 0 ? (size_t)S * (D >> 2) : (size_t)S * D;
    combine_rank_kernel<<<(unsigned)((tot_sd + 255) / 256), 256, 0, g_st>>>(
        d_out, (const float *)g_ws.d_slot, (const int *)g_ws.d_rowof, (const float *)g_ws.d_w, S, K, D);
    if (prof) { cudaStreamSynchronize(g_st); prof->moee += host_now_s() - t0; }
}

static void launch_moe(const Ink2CudaCfg *c, const Ink2CudaLayer *L, int li,
                       const float *d_x, float *d_out, int S, int f32_act,
                       ink2_cpu_moe_fn cpu_moe, void *cpu_ctx, Ink2CudaProf *prof) {
    if (!L->exp_on_gpu) {
        size_t nb = (size_t)S * c->D * sizeof(float);
        cudaMemcpyAsync(g_ws.h_moex, d_x, nb, cudaMemcpyDeviceToHost, g_st);
        cudaStreamSynchronize(g_st);
        cpu_moe(cpu_ctx, li, (const float *)g_ws.h_moex, S, (float *)g_ws.h_moeo);
        cudaMemcpyAsync(d_out, g_ws.h_moeo, nb, cudaMemcpyHostToDevice, g_st);
        return;
    }
    switch (L->xfmt) {
    case INK2_XF_Q4:    dispatch_moe_gpu_fmt<INK2_XF_Q4>(c, L, d_x, d_out, S, f32_act, prof); break;
    case INK2_XF_Q4G64: dispatch_moe_gpu_fmt<INK2_XF_Q4G64>(c, L, d_x, d_out, S, f32_act, prof); break;
    case INK2_XF_NVFP4: dispatch_moe_gpu_fmt<INK2_XF_NVFP4>(c, L, d_x, d_out, S, f32_act, prof); break;
    case INK2_XF_MXFP8: dispatch_moe_gpu_fmt<INK2_XF_MXFP8>(c, L, d_x, d_out, S, f32_act, prof); break;
    default:            dispatch_moe_gpu_fmt<INK2_XF_F32>(c, L, d_x, d_out, S, f32_act, prof); break;
    }
}

static void launch_sdpa_s1_slot(const Ink2CudaCfg *c, const Ink2CudaLayer *L, const Ink2CudaLState *st,
                                const float *dq, const void *dk_cur, const void *dv_cur,
                                const float *drr, const float *dsk, const float *dgt, float *dctx,
                                const int *d_pos, int H, int KV, int hd, int dr, int ext, int local) {
    const int kvdim = KV * hd;
    const int stride = st->cap;
    const int grp = H / KV;
    const int n_splits = local ? INK2_SDPA_SPLITS_LOC : INK2_SDPA_SPLITS_GLB;
    float *d_part = (float *)g_ws.d_sdpa_part;
    if (st->kv_bf16) {
        if (hd == 128 && grp == 3) {
            sdpa_s1_gqa_splitk_kernel<1, 3><<<dim3((unsigned)KV, (unsigned)n_splits), 128, 0, g_st>>>(
                dq, dk_cur, dv_cur, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
        } else if (hd == 128 && grp == 4) {
            sdpa_s1_gqa_splitk_kernel<1, 4><<<dim3((unsigned)KV, (unsigned)n_splits), 128, 0, g_st>>>(
                dq, dk_cur, dv_cur, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
        } else if (hd == 128 && grp == 6) {
            sdpa_s1_gqa_splitk_kernel<1, 6><<<dim3((unsigned)KV, (unsigned)n_splits), 128, 0, g_st>>>(
                dq, dk_cur, dv_cur, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
        } else {
            sdpa_s1_splitk_kernel<1><<<dim3((unsigned)H, (unsigned)n_splits), 128, 0, g_st>>>(
                dq, dk_cur, dv_cur, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                H, KV, hd, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
        }
        sdpa_s1_reduce_kernel<<<(unsigned)H, 128, 0, g_st>>>(d_part, dsk, dgt, dctx, H, hd, n_splits);
        if (dk_cur != nullptr) {
            kv_commit_s1_kernel<1><<<(unsigned)((kvdim + 255) / 256), 256, 0, g_st>>>(
                st->d_K, st->d_V, dk_cur, dv_cur, d_pos, KV, hd, stride, local);
        }
    } else {
        if (hd == 128 && grp == 3) {
            sdpa_s1_gqa_splitk_kernel<0, 3><<<dim3((unsigned)KV, (unsigned)n_splits), 128, 0, g_st>>>(
                dq, dk_cur, dv_cur, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
        } else if (hd == 128 && grp == 4) {
            sdpa_s1_gqa_splitk_kernel<0, 4><<<dim3((unsigned)KV, (unsigned)n_splits), 128, 0, g_st>>>(
                dq, dk_cur, dv_cur, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
        } else if (hd == 128 && grp == 6) {
            sdpa_s1_gqa_splitk_kernel<0, 6><<<dim3((unsigned)KV, (unsigned)n_splits), 128, 0, g_st>>>(
                dq, dk_cur, dv_cur, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
        } else {
            sdpa_s1_splitk_kernel<0><<<dim3((unsigned)H, (unsigned)n_splits), 128, 0, g_st>>>(
                dq, dk_cur, dv_cur, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                H, KV, hd, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
        }
        sdpa_s1_reduce_kernel<<<(unsigned)H, 128, 0, g_st>>>(d_part, dsk, dgt, dctx, H, hd, n_splits);
        if (dk_cur != nullptr) {
            kv_commit_s1_kernel<0><<<(unsigned)((kvdim + 255) / 256), 256, 0, g_st>>>(
                st->d_K, st->d_V, dk_cur, dv_cur, d_pos, KV, hd, stride, local);
        }
    }
}

static void launch_attention(const Ink2CudaCfg *c, const Ink2CudaLayer *L, Ink2CudaLState *st, int li,
                             const float *d_xq, const float *d_xk, const float *d_xv,
                             int S, int pos0, float *d_out, int f32_act, Ink2CudaProf *prof,
                             Ink2CudaState *const *gs_arr = nullptr, int v_sl = 0) {
    const int D = c->D, H = cfg_l_heads(c, li), KV = cfg_l_kv(c, li), hd = cfg_l_hd(c, li), ext = cfg_l_ext(c, li);
    const int local = c->local[li], dr = c->d_rel, qdim = H * hd, kvdim = KV * hd;
    float *dq = (float *)g_ws.d_q, *dk = (float *)g_ws.d_k, *dv = (float *)g_ws.d_v;
    float *drr = (float *)g_ws.d_rr, *dgt = (float *)g_ws.d_gt, *dsk = (float *)g_ws.d_sk;
    float *dctx = (float *)g_ws.d_ctx;

    double t0 = 0.0;
    if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }

    if (S == 1 && !gs_arr) {
        Proj6 P;
        const Ink2CudaWt ws[6] = { L->q, L->k, L->v, L->r, L->ag, L->sink };
        const float *xs[6] = { d_xq, d_xk, d_xv, d_xq, d_xq, d_xq };
        float *ys[6] = { dq, dk, dv, drr, dgt, dsk };
        const int Os[6] = { qdim, kvdim, kvdim, H * dr, qdim, H };
        P.blk_off[0] = 0;
        int all_q8 = 1;
        for (int p = 0; p < 6; p++) if (!ws[p].is_q8) all_q8 = 0;
        int rows_per_blk = all_q8 ? 32 : 16;
        for (int p = 0; p < 6; p++) {
            P.W[p] = ws[p].d;
            P.S[p] = ws[p].s;
            P.x[p] = xs[p];
            P.y[p] = ys[p];
            P.O[p] = Os[p];
            P.is_bf16[p] = ws[p].is_bf16;
            P.is_q8[p] = ws[p].is_q8;
            P.blk_off[p + 1] = P.blk_off[p] + (Os[p] + rows_per_blk - 1) / rows_per_blk;
        }
        if (all_q8) attn_proj6_s1_q8_kernel<<<P.blk_off[6], 256, 0, g_st>>>(P, D);
        else attn_proj6_s1_kernel<<<P.blk_off[6], 256, 0, g_st>>>(P, D);
    } else {
        /* Pre-convert d_xq -> d_xh once when TC path is active (reused by q, r, ag, sink, and k/v if aliased!) */
        const __nv_bfloat16 *xh_q = nullptr;
        if (!f32_act && g_sm_major >= 8 && S > 8) {
            size_t n = (size_t)S * D;
            f32_to_bf16_kernel<<<(unsigned)((n + 1023) / 1024), 256, 0, g_st>>>(d_xq, (__nv_bfloat16 *)g_ws.d_xh, n);
            xh_q = (const __nv_bfloat16 *)g_ws.d_xh;
        }
        launch_mmw(dq,  d_xq, L->q,    S, D, qdim,   f32_act, 0.f, xh_q);
        launch_mmw(drr, d_xq, L->r,    S, D, H * dr, f32_act, 0.f, xh_q);
        launch_mmw(dgt, d_xq, L->ag,   S, D, qdim,   f32_act, 0.f, xh_q);
        launch_mmw(dsk, d_xq, L->sink, S, D, H,      f32_act, 0.f, xh_q);
        launch_mmw(dk,  d_xk, L->k,    S, D, kvdim,  f32_act, 0.f, d_xk == d_xq ? xh_q : nullptr);
        launch_mmw(dv,  d_xv, L->v,    S, D, kvdim,  f32_act, 0.f, d_xv == d_xq ? xh_q : nullptr);
    }
    if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->aproj += now - t0; t0 = now; }

    if (gs_arr) {
        if (local) {
            for (int b = 0; b < S; b++) {
                Ink2CudaLState *stb = &gs_arr[b]->l[v_sl];
                sconv_static_kv_s1_kernel<<<dim3((unsigned)((kvdim + 255) / 256), 2), 256, 0, g_st>>>(
                    dk + (size_t)b * kvdim, dv + (size_t)b * kvdim,
                    L->k_cw, L->v_cw, stb->d_cs[0], stb->d_cs[1], kvdim, c->conv_k);
            }
        } else {
            Ink2CudaWt Wk = { (void *)L->k_wp, nullptr, 0, 0 };
            launch_mmw((float *)g_ws.d_dyn, d_xk, Wk, S, D, KV * c->conv_k, f32_act, 0.f, nullptr);
            for (int b = 0; b < S; b++) {
                sconv_dynamic_s1_kernel<<<(unsigned)((kvdim + 255) / 256), 256, 0, g_st>>>(
                    dk + (size_t)b * kvdim, (const float *)g_ws.d_dyn + (size_t)b * KV * c->conv_k,
                    L->k_st, gs_arr[b]->l[v_sl].d_cs[0], kvdim, hd, c->conv_k);
            }
            Ink2CudaWt Wv = { (void *)L->v_wp, nullptr, 0, 0 };
            launch_mmw((float *)g_ws.d_dyn, d_xv, Wv, S, D, KV * c->conv_k, f32_act, 0.f, nullptr);
            for (int b = 0; b < S; b++) {
                sconv_dynamic_s1_kernel<<<(unsigned)((kvdim + 255) / 256), 256, 0, g_st>>>(
                    dv + (size_t)b * kvdim, (const float *)g_ws.d_dyn + (size_t)b * KV * c->conv_k,
                    L->v_st, gs_arr[b]->l[v_sl].d_cs[1], kvdim, hd, c->conv_k);
            }
        }
    } else if (local) {
        if (S == 1) {
            sconv_static_kv_s1_kernel<<<dim3((unsigned)((kvdim + 255) / 256), 2), 256, 0, g_st>>>(
                dk, dv, L->k_cw, L->v_cw, st->d_cs[0], st->d_cs[1], kvdim, c->conv_k);
        } else {
            launch_sconv_static(dk, S, kvdim, L->k_cw, st->d_cs[0], c->conv_k);
            launch_sconv_static(dv, S, kvdim, L->v_cw, st->d_cs[1], c->conv_k);
        }
    } else {
        launch_sconv_dynamic(dk, d_xk, S, kvdim, hd, KV, L->k_st, L->k_wp, st->d_cs[0], c->conv_k, D, f32_act);
        launch_sconv_dynamic(dv, d_xv, S, kvdim, hd, KV, L->v_st, L->v_wp, st->d_cs[1], c->conv_k, D, f32_act);
    }
    if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->conv += now - t0; t0 = now; }

    const int kv_bf16 = gs_arr ? gs_arr[0]->l[v_sl].kv_bf16 : st->kv_bf16;
    const int fused_s1_commit = (!gs_arr && S == 1 && (!local || st->cap >= c->window));
    if (fused_s1_commit) {
        if (st->kv_bf16) {
            attn_prep_commit_s1_kernel<1><<<(unsigned)(H + KV), 32, 0, g_st>>>(
                dq, dk, dv, drr, st->d_K, st->d_V,
                L->q_clip, L->r_clip, (const int *)g_ws.d_pos,
                H, KV, hd, dr, st->cap, local, c->qk_clip, c->rel_clip, c->eps);
        } else {
            attn_prep_commit_s1_kernel<0><<<(unsigned)(H + KV), 32, 0, g_st>>>(
                dq, dk, dv, drr, st->d_K, st->d_V,
                L->q_clip, L->r_clip, (const int *)g_ws.d_pos,
                H, KV, hd, dr, st->cap, local, c->qk_clip, c->rel_clip, c->eps);
        }
        launch_sdpa_s1_slot(c, L, st, dq, nullptr, nullptr, drr, dsk, dgt, dctx,
                            (const int *)g_ws.d_pos, H, KV, hd, dr, ext, local);
    } else {
        attn_prep_kernel<<<dim3((unsigned)(H + KV), (unsigned)S), 32, 0, g_st>>>(
            dq, dk, dv, drr, (__nv_bfloat16 *)g_ws.d_k_bf16, (__nv_bfloat16 *)g_ws.d_v_bf16,
            L->q_clip, L->r_clip, S, H, KV, hd, dr, c->qk_clip, c->rel_clip, c->eps, kv_bf16);

        if (gs_arr) {
            const int *d_pos_base = (const int *)g_ws.d_pos;
            const __nv_bfloat16 *dkb = (const __nv_bfloat16 *)g_ws.d_k_bf16;
            const __nv_bfloat16 *dvb = (const __nv_bfloat16 *)g_ws.d_v_bf16;
            for (int b = 0; b < S; b++) {
                const Ink2CudaLState *stb = &gs_arr[b]->l[v_sl];
                const void *kc = stb->kv_bf16 ? (const void *)(dkb + (size_t)b * kvdim) : (const void *)(dk + (size_t)b * kvdim);
                const void *vc = stb->kv_bf16 ? (const void *)(dvb + (size_t)b * kvdim) : (const void *)(dv + (size_t)b * kvdim);
                launch_sdpa_s1_slot(c, L, stb,
                                    dq + (size_t)b * qdim, kc, vc,
                                    drr + (size_t)b * H * dr, dsk + (size_t)b * H,
                                    dgt + (size_t)b * qdim, dctx + (size_t)b * qdim,
                                    d_pos_base + b, H, KV, hd, dr, ext, local);
            }
        } else if (S == 1) {
            const void *kc = st->kv_bf16 ? g_ws.d_k_bf16 : (const void *)dk;
            const void *vc = st->kv_bf16 ? g_ws.d_v_bf16 : (const void *)dv;
            launch_sdpa_s1_slot(c, L, st, dq, kc, vc, drr, dsk, dgt, dctx,
                                (const int *)g_ws.d_pos, H, KV, hd, dr, ext, local);
        } else {
            const int stride = st->cap;
            const int s0 = (local && S > stride) ? (S - stride) : 0;
            size_t commit_n = (size_t)(S - s0) * kvdim;
            const int use_sdpa_mma_gqa3 = (!f32_act && g_sm_major >= 8 && S >= 16 && hd == 128 && H == KV * 3 && dr <= 16);
            const int use_sdpa_tc = (!f32_act && g_sm_major >= 8 && S >= 16 && hd == 128 && dr <= 32);
            if (st->kv_bf16) {
                if (use_sdpa_mma_gqa3) {
                    sdpa_mma_gqa3_kernel<1><<<dim3((unsigned)KV, (unsigned)((S + 31) / 32)), 192, 0, g_st>>>(
                        dq, g_ws.d_k_bf16, g_ws.d_v_bf16, st->d_K, st->d_V,
                        drr, L->relp, dsk, dgt, dctx,
                        S, pos0, H, KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
                } else if (use_sdpa_tc) {
                    sdpa_tc_kernel<1><<<dim3((unsigned)H, (unsigned)((S + 31) / 32)), 128, 0, g_st>>>(
                        dq, g_ws.d_k_bf16, g_ws.d_v_bf16, st->d_K, st->d_V,
                        drr, L->relp, dsk, dgt, dctx,
                        S, pos0, H, KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
                } else {
                    sdpa_kernel<1><<<dim3((unsigned)H, (unsigned)S), 128, 0, g_st>>>(
                        dq, g_ws.d_k_bf16, g_ws.d_v_bf16, st->d_K, st->d_V,
                        drr, L->relp, dsk, dgt, dctx,
                        S, pos0, H, KV, hd, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
                }
                kv_commit_kernel<1><<<(unsigned)((commit_n + 255) / 256), 256, 0, g_st>>>(
                    st->d_K, st->d_V, g_ws.d_k_bf16, g_ws.d_v_bf16, s0, S, pos0, KV, hd, stride, local);
            } else {
                if (use_sdpa_mma_gqa3) {
                    sdpa_mma_gqa3_kernel<0><<<dim3((unsigned)KV, (unsigned)((S + 31) / 32)), 192, 0, g_st>>>(
                        dq, dk, dv, st->d_K, st->d_V,
                        drr, L->relp, dsk, dgt, dctx,
                        S, pos0, H, KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
                } else if (use_sdpa_tc) {
                    sdpa_tc_kernel<0><<<dim3((unsigned)H, (unsigned)((S + 31) / 32)), 128, 0, g_st>>>(
                        dq, dk, dv, st->d_K, st->d_V,
                        drr, L->relp, dsk, dgt, dctx,
                        S, pos0, H, KV, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
                } else {
                    sdpa_kernel<0><<<dim3((unsigned)H, (unsigned)S), 128, 0, g_st>>>(
                        dq, dk, dv, st->d_K, st->d_V,
                        drr, L->relp, dsk, dgt, dctx,
                        S, pos0, H, KV, hd, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
                }
                kv_commit_kernel<0><<<(unsigned)((commit_n + 255) / 256), 256, 0, g_st>>>(
                    st->d_K, st->d_V, dk, dv, s0, S, pos0, KV, hd, stride, local);
            }
        }
    }
    if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->sdpa += now - t0; t0 = now; }

    launch_mmw(d_out, dctx, L->o, S, qdim, D, f32_act, 0.f, nullptr);
    if (prof) { cudaStreamSynchronize(g_st); prof->aproj += host_now_s() - t0; }
}

static void launch_attn_res(const Ink2CudaCfg *c, const float *qs, int nq,
                            float *const *blocks, int B, const float *partial,
                            int S, float *const *outs) {
    AttnResArgs args = {};
    for (int b = 0; b < B; b++) args.srcs[b] = blocks[b];
    args.srcs[B] = partial;
    for (int j = 0; j < nq; j++) args.outs[j] = outs[j];
    const int n = B + 1;
    if (S == 1 && n >= 2 && (c->D & 3) == 0) {
        float *meta = (float *)g_ws.d_res_meta;
        unsigned p2_grid = (unsigned)(((c->D >> 2) + 63) / 64);
        if (nq == 1) {
            attn_res_s1_p1_kernel<1><<<(unsigned)n, 256, 0, g_st>>>(args, qs, meta, n, c->D);
            attn_res_s1_p2_kernel<1><<<p2_grid, 64, 0, g_st>>>(args, meta, n, c->D);
        } else if (nq == 3) {
            attn_res_s1_p1_kernel<3><<<(unsigned)n, 256, 0, g_st>>>(args, qs, meta, n, c->D);
            attn_res_s1_p2_kernel<3><<<p2_grid, 64, 0, g_st>>>(args, meta, n, c->D);
        } else {
            attn_res_s1_p1_kernel<4><<<(unsigned)n, 256, 0, g_st>>>(args, qs, meta, n, c->D);
            attn_res_s1_p2_kernel<4><<<p2_grid, 64, 0, g_st>>>(args, meta, n, c->D);
        }
        return;
    }
    unsigned blk = (S == 1) ? 512u : 256u;
    if (nq == 1)      attn_res_impl_kernel<1, 0><<<S, blk, 0, g_st>>>(args, qs, n, c->D, c->eps);
    else if (nq == 3) attn_res_impl_kernel<3, 0><<<S, blk, 0, g_st>>>(args, qs, n, c->D, c->eps);
    else              attn_res_impl_kernel<4, 0><<<S, blk, 0, g_st>>>(args, qs, n, c->D, c->eps);
}

static void launch_attn_res_norm(const Ink2CudaCfg *c, const float *qs, int nq,
                                 float *const *blocks, int B, const float *partial,
                                 int S, float *const *outs, const float *const *gn) {
    AttnResArgs args = {};
    for (int b = 0; b < B; b++) args.srcs[b] = blocks[b];
    args.srcs[B] = partial;
    for (int j = 0; j < nq; j++) { args.outs[j] = outs[j]; args.gn[j] = gn[j]; }
    const int n = B + 1;
    if (S == 1 && n >= 2 && (c->D & 3) == 0 && c->D <= 4096) {
        float *meta = (float *)g_ws.d_res_meta;
        if (nq == 1) {
            attn_res_s1_p1_kernel<1><<<(unsigned)n, 256, 0, g_st>>>(args, qs, meta, n, c->D);
            attn_res_s1_p2_norm_kernel<1><<<1, 512, 0, g_st>>>(args, meta, n, c->D, c->eps);
        } else {
            attn_res_s1_p1_kernel<3><<<(unsigned)n, 256, 0, g_st>>>(args, qs, meta, n, c->D);
            attn_res_s1_p2_norm_kernel<3><<<1, 512, 0, g_st>>>(args, meta, n, c->D, c->eps);
        }
        return;
    }
    unsigned blk = (S == 1) ? 512u : 256u;
    if (nq == 1) attn_res_impl_kernel<1, 1><<<S, blk, 0, g_st>>>(args, qs, n, c->D, c->eps);
    else         attn_res_impl_kernel<3, 1><<<S, blk, 0, g_st>>>(args, qs, n, c->D, c->eps);
}

static void run_layer_gpu(const Ink2CudaModel *gm, Ink2CudaState *gs, int i, int v,
                          float *d_x, int S, int pos0,
                          float **blocks, int *Bp, int maxb, float *const *msg,
                          int f32_act, ink2_cpu_moe_fn cpu_moe, void *cpu_ctx, Ink2CudaProf *prof,
                          Ink2CudaState *const *gs_arr = nullptr) {
    const Ink2CudaCfg *c = &gm->c;
    const int D = c->D, blk = c->res_block;
    const size_t SD = (size_t)S * D;
    const Ink2CudaLayer *L = &gm->L[i];
    const int local = c->local[i];
    const int can_fuse_rn = ((D & 3) == 0 && D <= 4096);
    int B = *Bp;
    float *d_hq = (float *)g_ws.d_hq, *d_hk = (float *)g_ws.d_hk, *d_hv = (float *)g_ws.d_hv;
    float *d_nq = (float *)g_ws.d_nq, *d_nk = (float *)g_ws.d_nk, *d_nv = (float *)g_ws.d_nv;
    float *d_a = (float *)g_ws.d_a, *d_res = (float *)g_ws.d_res;
    Ink2CudaLState *st_single = gs ? &gs->l[v] : nullptr;

    double t0 = 0.0;
    if (L->aq && !msg && can_fuse_rn) {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        if (local) {
            float *outs1[1] = { d_nq };
            const float *gn1[1] = { L->in_ln };
            launch_attn_res_norm(c, L->aq, 1, blocks, B, d_x, S, outs1, gn1);
            if (prof) { cudaStreamSynchronize(g_st); prof->res += host_now_s() - t0; }
            launch_attention(c, L, st_single, i, d_nq, d_nq, d_nq, S, pos0, d_a, f32_act, prof, gs_arr, v);
        } else {
            float *outs3[3] = { d_nq, d_nk, d_nv };
            const float *gn3[3] = { L->qin_ln, L->kin_ln, L->vin_ln };
            launch_attn_res_norm(c, L->aq, 3, blocks, B, d_x, S, outs3, gn3);
            if (prof) { cudaStreamSynchronize(g_st); prof->res += host_now_s() - t0; }
            launch_attention(c, L, st_single, i, d_nq, d_nk, d_nv, S, pos0, d_a, f32_act, prof, gs_arr, v);
        }
    } else {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        const float *iq = d_x, *ik = d_x, *iv = d_x;
        if (L->aq) {
            float *outs[3] = { d_hq, d_hk, d_hv };
            launch_attn_res(c, L->aq, L->naq, blocks, B, d_x, S, outs);
            iq = d_hq; ik = local ? d_hq : d_hk; iv = local ? d_hq : d_hv;
        }
        if (prof) { cudaStreamSynchronize(g_st); prof->res += host_now_s() - t0; }

        if (msg) {
            if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
            if (S == 1 && !gs_arr) {
                launch_loop_gate3_s1(c, L, d_hq, d_hk, d_hv, iq, ik, iv, msg);
            } else {
                launch_loop_gate(c, L->lg_down[1], L->lg_fgt[1], L->lg_gain[1], d_hk, ik, msg[1], S, f32_act);
                launch_loop_gate(c, L->lg_down[2], L->lg_fgt[2], L->lg_gain[2], d_hv, iv, msg[2], S, f32_act);
                launch_loop_gate(c, L->lg_down[0], L->lg_fgt[0], L->lg_gain[0], d_hq, iq, msg[0], S, f32_act);
            }
            iq = d_hq; ik = d_hk; iv = d_hv;
            if (prof) { cudaStreamSynchronize(g_st); prof->lgate += host_now_s() - t0; }
        }

        if (local && !msg) {
            rmsnorm_kernel<<<S, 256, 0, g_st>>>(d_nq, iq, L->in_ln, D, c->eps);
            launch_attention(c, L, st_single, i, d_nq, d_nq, d_nq, S, pos0, d_a, f32_act, prof, gs_arr, v);
        } else {
            const float *gq = local ? L->in_ln : L->qin_ln;
            const float *gk = local ? L->in_ln : L->kin_ln;
            const float *gv = local ? L->in_ln : L->vin_ln;
            rmsnorm3_kernel<<<dim3((unsigned)S, 3), 256, 0, g_st>>>(d_nq, d_nk, d_nv, iq, ik, iv, gq, gk, gv, D, c->eps);
            launch_attention(c, L, st_single, i, d_nq, d_nk, d_nv, S, pos0, d_a, f32_act, prof, gs_arr, v);
        }
    }

    if (S == 1 && !gs_arr) {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        float *bptr = nullptr;
        if (i % blk == 0) {
            if (B >= maxb) return;
            bptr = (float *)g_ws.d_blocks + (size_t)B * SD;
            blocks[B++] = bptr;
        }
        sconv_static_res_s1_kernel<<<(unsigned)((D + 255) / 256), 256, 0, g_st>>>(
            d_a, L->a_cw, gs->l[v].d_cs[2], d_x, d_res, bptr, D, c->conv_k);
        if (prof) { cudaStreamSynchronize(g_st); prof->conv += host_now_s() - t0; }
    } else {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        if (gs_arr) {
            for (int b = 0; b < S; b++)
                sconv_static_s1_kernel<<<(unsigned)((D + 255) / 256), 256, 0, g_st>>>(
                    d_a + (size_t)b * D, L->a_cw, gs_arr[b]->l[v].d_cs[2], D, c->conv_k);
        } else {
            launch_sconv_static(d_a, S, D, L->a_cw, gs->l[v].d_cs[2], c->conv_k);
        }
        if (prof) { cudaStreamSynchronize(g_st); prof->conv += host_now_s() - t0; }

        if (i % blk == 0) {
            if (B >= maxb) return;
            float *bptr = (float *)g_ws.d_blocks + (size_t)B * SD;
            cudaMemcpyAsync(bptr, d_x, SD * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
            blocks[B++] = bptr;
            cudaMemcpyAsync(d_res, d_a, SD * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
        } else {
            add_vec_kernel<<<(unsigned)((SD + 255) / 256), 256, 0, g_st>>>(d_res, d_x, d_a, SD);
        }
    }

    float *mo = d_hq;
    if (!msg && can_fuse_rn) {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        float *outs1[1] = { d_nq };
        const float *gn1[1] = { L->post_ln };
        launch_attn_res_norm(c, L->mq, 1, blocks, B, d_res, S, outs1, gn1);
        if (prof) { cudaStreamSynchronize(g_st); prof->res += host_now_s() - t0; }
    } else {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        float *outs1[1] = { mo };
        launch_attn_res(c, L->mq, 1, blocks, B, d_res, S, outs1);
        if (prof) { cudaStreamSynchronize(g_st); prof->res += host_now_s() - t0; }

        if (msg) {
            if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
            launch_loop_gate(c, L->lg_down[3], L->lg_fgt[3], L->lg_gain[3], mo, mo, msg[3], S, f32_act);
            if (prof) { cudaStreamSynchronize(g_st); prof->lgate += host_now_s() - t0; }
        }
        rmsnorm_kernel<<<S, 256, 0, g_st>>>(d_nq, mo, L->post_ln, D, c->eps);
    }
    launch_moe(c, L, i, d_nq, mo, S, f32_act, cpu_moe, cpu_ctx, prof);

    if (S == 1 && !gs_arr) {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        sconv_static_res_s1_kernel<<<(unsigned)((D + 255) / 256), 256, 0, g_st>>>(
            mo, L->m_cw, gs->l[v].d_cs[3], d_res, d_x, nullptr, D, c->conv_k);
        if (prof) { cudaStreamSynchronize(g_st); prof->conv += host_now_s() - t0; }
    } else {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        if (gs_arr) {
            for (int b = 0; b < S; b++)
                sconv_static_s1_kernel<<<(unsigned)((D + 255) / 256), 256, 0, g_st>>>(
                    mo + (size_t)b * D, L->m_cw, gs_arr[b]->l[v].d_cs[3], D, c->conv_k);
        } else {
            launch_sconv_static(mo, S, D, L->m_cw, gs->l[v].d_cs[3], c->conv_k);
        }
        if (prof) { cudaStreamSynchronize(g_st); prof->conv += host_now_s() - t0; }

        add_vec_kernel<<<(unsigned)((SD + 255) / 256), 256, 0, g_st>>>(d_x, d_res, mo, SD);
    }
    *Bp = B;
}

static inline uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static uint64_t compute_dec_sig(const Ink2CudaModel *gm, const Ink2CudaState *gs, int f32_act) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gm);
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gm->L);
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gm->lm_head.d);
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gm->final_norm);
    h = fnv1a_u64(h, (uint64_t)gm->c.n_layers);
    h = fnv1a_u64(h, (uint64_t)gm->c.D);
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gs);
    h = fnv1a_u64(h, (uint64_t)gs->n_state);
    h = fnv1a_u64(h, (uint64_t)f32_act);
    h = fnv1a_u64(h, g_ws_gen);
    for (int v = 0; v < gs->n_state; v++) {
        h = fnv1a_u64(h, (uint64_t)(uintptr_t)gs->l[v].d_K);
        h = fnv1a_u64(h, (uint64_t)(uintptr_t)gs->l[v].d_V);
        h = fnv1a_u64(h, (uint64_t)gs->l[v].cap);
        h = fnv1a_u64(h, (uint64_t)gs->l[v].kv_bf16);
        h = fnv1a_u64(h, (uint64_t)(uintptr_t)gs->l[v].d_cs[0]);
    }
    return h;
}

static uint64_t compute_batch_sig(const Ink2CudaModel *gm, Ink2CudaState *const *gs_arr, int B, int f32_act) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gm);
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gm->L);
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gm->lm_head.d);
    h = fnv1a_u64(h, (uint64_t)(uintptr_t)gm->final_norm);
    h = fnv1a_u64(h, (uint64_t)B);
    h = fnv1a_u64(h, (uint64_t)f32_act);
    h = fnv1a_u64(h, g_ws_gen);
    for (int b = 0; b < B; b++) {
        const Ink2CudaState *gs = gs_arr[b];
        h = fnv1a_u64(h, (uint64_t)(uintptr_t)gs);
        h = fnv1a_u64(h, (uint64_t)gs->n_state);
        for (int v = 0; v < gs->n_state; v++) {
            h = fnv1a_u64(h, (uint64_t)(uintptr_t)gs->l[v].d_K);
            h = fnv1a_u64(h, (uint64_t)(uintptr_t)gs->l[v].d_V);
            h = fnv1a_u64(h, (uint64_t)gs->l[v].cap);
            h = fnv1a_u64(h, (uint64_t)gs->l[v].kv_bf16);
            h = fnv1a_u64(h, (uint64_t)(uintptr_t)gs->l[v].d_cs[0]);
        }
    }
    return h;
}

static void enqueue_forward_body(const Ink2CudaModel *gm, Ink2CudaState *gs,
                                 int S, int pos0, int has_logits, int logits_all,
                                 int f32_act, ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                                 Ink2CudaProf *prof, double *t_head0,
                                 Ink2CudaState *const *gs_arr = nullptr) {
    const Ink2CudaCfg *c = &gm->c;
    const int D = c->D, L = c->n_layers, blk = c->res_block, V = c->unpad_vocab;
    const size_t SD = (size_t)S * D;
    const int maxb = (L + blk - 1) / blk;

    cudaMemcpyAsync(g_ws.d_x, g_ws.h_emb, SD * sizeof(float), cudaMemcpyHostToDevice, g_st);
    if (gs_arr)
        cudaMemcpyAsync(g_ws.d_pos, g_ws.h_pos, (size_t)S * sizeof(int), cudaMemcpyHostToDevice, g_st);
    else if (S == 1)
        cudaMemcpyAsync(g_ws.d_pos, g_ws.h_pos, sizeof(int), cudaMemcpyHostToDevice, g_st);

    float *d_x = (float *)g_ws.d_x;
    float *blocks[32] = { nullptr };
    float *prevb[32] = { nullptr };
    int B = 0;

    const int loop = c->loop_p > 1;
    const int ls = loop ? c->loop_s : L;
    const int le = loop ? c->loop_e : L;

    for (int i = 0; i < ls; i++)
        run_layer_gpu(gm, gs, i, i, d_x, S, pos0, blocks, &B, maxb, nullptr, f32_act, cpu_moe, cpu_ctx, prof, gs_arr);

    if (loop) {
        float *d_pre = (float *)g_ws.d_pre;
        float *d_xprev = (float *)g_ws.d_xprev;
        float *mbuf[4] = {
            (float *)g_ws.d_mbuf,
            (float *)g_ws.d_mbuf + SD,
            (float *)g_ws.d_mbuf + 2 * SD,
            (float *)g_ws.d_mbuf + 3 * SD
        };
        cudaMemcpyAsync(d_pre, d_x, SD * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
        const int preB = B;
        int nprev = 0;
        for (int p = 0; p < c->loop_p; p++) {
            if (p > 0) {
                nprev = 0;
                for (int b = preB + 1; b < B; b++) {
                    float *dst = (float *)g_ws.d_prevb + (size_t)nprev * SD;
                    cudaMemcpyAsync(dst, blocks[b], SD * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
                    prevb[nprev++] = dst;
                }
                B = preB;
                cudaMemcpyAsync(d_xprev, d_x, SD * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
                cudaMemcpyAsync(d_x, d_pre, SD * sizeof(float), cudaMemcpyDeviceToDevice, g_st);
            }
            for (int i = ls; i < le; i++) {
                if (p > 0) {
                    double t0 = 0.0;
                    if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
                    launch_attn_res(c, gm->loopq + (size_t)(i - ls) * 4 * D, 4, prevb, nprev, d_xprev, S, mbuf);
                    if (prof) { cudaStreamSynchronize(g_st); prof->res += host_now_s() - t0; }
                }
                run_layer_gpu(gm, gs, i, cfg_sl_of(c, p, i), d_x, S, pos0, blocks, &B, maxb,
                              p > 0 ? mbuf : nullptr, f32_act, cpu_moe, cpu_ctx, prof, gs_arr);
            }
        }
    }

    for (int i = le; i < L; i++)
        run_layer_gpu(gm, gs, i, i, d_x, S, pos0, blocks, &B, maxb, nullptr, f32_act, cpu_moe, cpu_ctx, prof, gs_arr);

    if (has_logits) {
        const int can_fuse_rn = ((D & 3) == 0 && D <= 4096);
        if ((logits_all || S == 1) && can_fuse_rn) {
            float *outs1[1] = { (float *)g_ws.d_nq };
            const float *gn1[1] = { gm->final_norm };
            launch_attn_res_norm(c, gm->out_query, 1, blocks, B, d_x, S, outs1, gn1);
            if (prof && t_head0) { cudaStreamSynchronize(g_st); *t_head0 = host_now_s(); }
            int lS = logits_all ? S : 1;
            launch_mmw((float *)g_ws.d_logits, (const float *)g_ws.d_nq, gm->lm_head, lS, D, V, f32_act, c->logit_cap, nullptr);
        } else {
            float *outs1[1] = { (float *)g_ws.d_hq };
            launch_attn_res(c, gm->out_query, 1, blocks, B, d_x, S, outs1);
            if (prof && t_head0) { cudaStreamSynchronize(g_st); *t_head0 = host_now_s(); }
            if (logits_all) {
                rmsnorm_kernel<<<S, 256, 0, g_st>>>((float *)g_ws.d_nq, (const float *)g_ws.d_hq, gm->final_norm, D, c->eps);
                launch_mmw((float *)g_ws.d_logits, (const float *)g_ws.d_nq, gm->lm_head, S, D, V, f32_act, c->logit_cap, nullptr);
            } else {
                rmsnorm_kernel<<<1, 256, 0, g_st>>>((float *)g_ws.d_nq, (const float *)g_ws.d_hq + (size_t)(S - 1) * D, gm->final_norm, D, c->eps);
                launch_mmw((float *)g_ws.d_logits, (const float *)g_ws.d_nq, gm->lm_head, 1, D, V, f32_act, c->logit_cap, nullptr);
            }
        }
    }
}

static int launch_s1_dec_graph_or_body(const Ink2CudaModel *gm, Ink2CudaState *gs,
                                       int pos0, int f32_act,
                                       ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                                       Ink2CudaProf *prof, double *t_head0) {
    static int no_graph = -1;
    if (no_graph < 0) no_graph = (getenv("INK2_NOGRAPH") && atoi(getenv("INK2_NOGRAPH")) != 0) ? 1 : 0;
    const int use_graph = (!no_graph && !prof && gm->n_exp_gpu == gm->c.n_layers);
    if (use_graph) {
        uint64_t sig = compute_dec_sig(gm, gs, f32_act);
        if (!g_dec_exec || g_dec_gm != gm || g_dec_gs != gs || g_dec_sig != sig) {
            invalidate_dec_graph();
            cudaStreamSynchronize(g_st);
            if (cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                enqueue_forward_body(gm, gs, 1, pos0, 1, 0, f32_act, nullptr, nullptr, nullptr, nullptr);
                cudaGraph_t graph = nullptr;
                cudaError_t cerr = cudaStreamEndCapture(g_st, &graph);
                if (cerr == cudaSuccess && graph) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
                    cudaError_t ierr = cudaGraphInstantiate(&g_dec_exec, graph, 0);
#else
                    cudaError_t ierr = cudaGraphInstantiate(&g_dec_exec, graph, nullptr, nullptr, 0);
#endif
                    cudaGraphDestroy(graph);
                    if (ierr == cudaSuccess && g_dec_exec) {
                        g_dec_gm = gm;
                        g_dec_gs = gs;
                        g_dec_sig = sig;
                    } else {
                        g_dec_exec = nullptr;
                    }
                } else if (graph) {
                    cudaGraphDestroy(graph);
                }
            }
        }
        if (g_dec_exec) {
            if (cudaGraphLaunch(g_dec_exec, g_st) != cudaSuccess) return -1;
            return 0;
        }
    }
    enqueue_forward_body(gm, gs, 1, pos0, 1, 0, f32_act, cpu_moe, cpu_ctx, prof, t_head0);
    return 0;
}

extern "C" int ink2_cuda_forward(const Ink2CudaModel *gm, Ink2CudaState *gs,
                                 const float *x_emb_host, int S, int pos0,
                                 float *logits_host, int logits_all,
                                 int f32_act,
                                 ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                                 Ink2CudaProf *prof) {
    if (!g_ok || !gm->active || S <= 0) return -1;
    check_sm_arch();
    const Ink2CudaCfg *c = &gm->c;
    const int D = c->D, L = c->n_layers, blk = c->res_block, V = c->unpad_vocab;
    const size_t SD = (size_t)S * D;
    const int maxb = (L + blk - 1) / blk;
    if (maxb > 31) return -1;

    if (ink2_cuda_state_reserve(gm, gs, pos0 + S) != 0) return -1;
    if (ensure_ws(c, S, logits_all, logits_host != nullptr) != 0) return -1;

    memcpy(g_ws.h_emb, x_emb_host, SD * sizeof(float));
    if (S == 1) *(int *)g_ws.h_pos = pos0;

    double t_head0 = 0.0;
    if (S == 1 && !logits_all && logits_host != nullptr) {
        if (launch_s1_dec_graph_or_body(gm, gs, pos0, f32_act, cpu_moe, cpu_ctx, prof, &t_head0) != 0)
            return -1;
    } else {
        enqueue_forward_body(gm, gs, S, pos0, logits_host != nullptr, logits_all,
                             f32_act, cpu_moe, cpu_ctx, prof, &t_head0);
    }

    size_t ln = 0;
    if (logits_host) {
        ln = (size_t)(logits_all ? S : 1) * V * sizeof(float);
        if (cudaMemcpyAsync(g_ws.h_logits, g_ws.d_logits, ln, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
            return -1;
    }
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    if (pos0 + S > gs->len) gs->len = pos0 + S;
    if (logits_host) {
        memcpy(logits_host, g_ws.h_logits, ln);
        if (prof) prof->head += host_now_s() - t_head0;
    }
    return 0;
}

extern "C" int ink2_cuda_fetch_logits(const Ink2CudaModel *gm, float *logits_host) {
    if (!g_ok || !gm || !gm->active || !logits_host || !g_ws.d_logits) return -1;
    size_t ln = (size_t)gm->c.unpad_vocab * sizeof(float);
    if (grow_pinned(&g_ws.h_logits, &g_ws.ch_logits, ln) != 0) return -1;
    if (cudaMemcpyAsync(g_ws.h_logits, g_ws.d_logits, ln, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
        return -1;
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    memcpy(logits_host, g_ws.h_logits, ln);
    return 0;
}

extern "C" int ink2_cuda_forward_sample(const Ink2CudaModel *gm, Ink2CudaState *gs,
                                        const float *x_emb_host, int pos0,
                                        float temp, float top_p, double r_draw,
                                        int f32_act,
                                        ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                                        Ink2CudaProf *prof,
                                        int *out_tok, float *fallback_logits) {
    if (!g_ok || !gm->active || !out_tok) return -1;
    check_sm_arch();
    const Ink2CudaCfg *c = &gm->c;
    const int D = c->D, L = c->n_layers, blk = c->res_block, V = c->unpad_vocab;
    const int maxb = (L + blk - 1) / blk;
    if (maxb > 31) return -1;

    if (ink2_cuda_state_reserve(gm, gs, pos0 + 1) != 0) return -1;
    if (ensure_ws(c, 1, 0, 1) != 0) return -1;
    if (ensure_smp_ws() != 0) return -1;

    memcpy(g_ws.h_emb, x_emb_host, (size_t)D * sizeof(float));
    *(int *)g_ws.h_pos = pos0;

    double t_head0 = 0.0;
    if (launch_s1_dec_graph_or_body(gm, gs, pos0, f32_act, cpu_moe, cpu_ctx, prof, &t_head0) != 0)
        return -1;

    ink2_argmax_stage1_kernel<<<INK2_SMP_BLOCKS, 256, 0, g_st>>>(
        (const float *)g_ws.d_logits, V, g_ws.d_smp_pval, g_ws.d_smp_pidx);
    ink2_argmax_stage2_kernel<<<1, INK2_SMP_BLOCKS, 0, g_st>>>(
        g_ws.d_smp_pval, g_ws.d_smp_pidx, g_ws.d_smp_buf);
    if (temp > 0.f) {
        ink2_sample_filter_kernel<<<INK2_SMP_BLOCKS, 256, 0, g_st>>>(
            (const float *)g_ws.d_logits, V, temp, g_ws.d_smp_buf, g_ws.d_smp_psum);
        ink2_sample_finalize_kernel<<<1, INK2_SMP_BLOCKS, 0, g_st>>>(
            g_ws.d_smp_psum, g_ws.d_smp_buf);
        if (cudaMemcpyAsync(g_ws.h_smp, g_ws.d_smp_buf, sizeof(Ink2SmpBuf),
                            cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
            return -1;
    } else {
        if (cudaMemcpyAsync(&g_ws.h_smp->hdr, &g_ws.d_smp_buf->hdr, sizeof(Ink2SmpHdr),
                            cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
            return -1;
    }
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    if (pos0 + 1 > gs->len) gs->len = pos0 + 1;
    if (prof) prof->head += host_now_s() - t_head0;

    const Ink2SmpHdr *hdr = &g_ws.h_smp->hdr;
    if (hdr->best_idx < 0) {
        static int warned_all_nf = 0;
        if (!warned_all_nf) {
            warned_all_nf = 1;
            fprintf(stderr, "[sample] all logits non-finite; emitting token 0\n");
        }
        *out_tok = 0;
        return 0;
    }
    if (temp <= 0.f) {
        *out_tok = hdr->best_idx;
        return 0;
    }
    if (hdr->has_nonfinite || !isfinite(hdr->sum_exp) || hdr->sum_exp <= 0.0) {
        static int warned_nf = 0;
        if (!warned_nf) {
            warned_nf = 1;
            fprintf(stderr, "[sample] non-finite logits; emitting argmax of the finite entries\n");
        }
        *out_tok = hdr->best_idx;
        return 0;
    }
    double cut = (top_p > 0.f && top_p < 1.f) ? (double)top_p * hdr->sum_exp : hdr->sum_exp;
    int cnt = hdr->cand_cnt;
    if (cnt > 0 && cnt <= INK2_SMP_MAX_CAND) {
        Ink2SmpPair pairs[INK2_SMP_MAX_CAND];
        for (int i = 0; i < cnt; i++) {
            pairs[i].v = g_ws.h_smp->cand_val[i];
            pairs[i].i = g_ws.h_smp->cand_idx[i];
        }
        qsort(pairs, (size_t)cnt, sizeof(Ink2SmpPair), ink2_smp_pair_desc);
        float pv[INK2_SMP_MAX_CAND];
        double acc = 0.0;
        int m = 0;
        while (m < cnt && acc < cut) {
            pv[m] = expf((pairs[m].v - hdr->best_val) / temp);
            acc += (double)pv[m];
            m++;
        }
        if (acc >= cut || cnt == V) {
            double r = r_draw * acc, run = 0.0;
            int pick = pairs[0].i;
            for (int a = 0; a < m; a++) {
                run += (double)pv[a];
                if (run >= r) { pick = pairs[a].i; break; }
            }
            *out_tok = pick;
            return 0;
        }
    }
    if (fallback_logits && ink2_cuda_fetch_logits(gm, fallback_logits) != 0)
        return -1;
    return 1;
}

extern "C" int ink2_cuda_forward_batch(const Ink2CudaModel *gm, Ink2CudaState *const *gs_arr,
                                       const float *x_emb_host, const int *pos_arr, int B,
                                       float *logits_host, int f32_act,
                                       ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                                       Ink2CudaProf *prof) {
    if (!g_ok || !gm->active || B <= 0 || !gs_arr || !pos_arr || !logits_host) return -1;
    if (B == 1) {
        return ink2_cuda_forward(gm, gs_arr[0], x_emb_host, 1, pos_arr[0],
                                 logits_host, 0, f32_act, cpu_moe, cpu_ctx, prof);
    }
    check_sm_arch();
    const Ink2CudaCfg *c = &gm->c;
    const int D = c->D, L = c->n_layers, blk = c->res_block, V = c->unpad_vocab;
    const size_t BD = (size_t)B * D;
    const int maxb = (L + blk - 1) / blk;
    if (maxb > 31) return -1;

    for (int b = 0; b < B; b++) {
        if (ink2_cuda_state_reserve(gm, gs_arr[b], pos_arr[b] + 1) != 0) return -1;
    }
    if (ensure_ws(c, B, 1, 1) != 0) return -1;

    memcpy(g_ws.h_emb, x_emb_host, BD * sizeof(float));
    memcpy(g_ws.h_pos, pos_arr, (size_t)B * sizeof(int));

    static int no_graph = -1;
    if (no_graph < 0) no_graph = (getenv("INK2_NOGRAPH") && atoi(getenv("INK2_NOGRAPH")) != 0) ? 1 : 0;
    const int use_graph = (!no_graph && !prof && gm->n_exp_gpu == L);

    if (use_graph) {
        uint64_t sig = compute_batch_sig(gm, gs_arr, B, f32_act);
        if (!g_batch_exec || g_batch_gm != gm || g_batch_B != B || g_batch_sig != sig) {
            invalidate_batch_graph();
            cudaStreamSynchronize(g_st);
            if (cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                enqueue_forward_body(gm, nullptr, B, 0, 1, 1, f32_act, nullptr, nullptr, nullptr, nullptr, gs_arr);
                cudaGraph_t graph = nullptr;
                cudaError_t cerr = cudaStreamEndCapture(g_st, &graph);
                if (cerr == cudaSuccess && graph) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
                    cudaError_t ierr = cudaGraphInstantiate(&g_batch_exec, graph, 0);
#else
                    cudaError_t ierr = cudaGraphInstantiate(&g_batch_exec, graph, nullptr, nullptr, 0);
#endif
                    cudaGraphDestroy(graph);
                    if (ierr == cudaSuccess && g_batch_exec) {
                        g_batch_gm = gm;
                        g_batch_B = B;
                        g_batch_sig = sig;
                    } else {
                        g_batch_exec = nullptr;
                    }
                } else if (graph) {
                    cudaGraphDestroy(graph);
                }
            }
        }
        if (g_batch_exec) {
            size_t ln = (size_t)B * V * sizeof(float);
            if (cudaGraphLaunch(g_batch_exec, g_st) != cudaSuccess) return -1;
            if (cudaMemcpyAsync(g_ws.h_logits, g_ws.d_logits, ln, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
                return -1;
            if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
            for (int b = 0; b < B; b++) {
                if (pos_arr[b] + 1 > gs_arr[b]->len) gs_arr[b]->len = pos_arr[b] + 1;
            }
            memcpy(logits_host, g_ws.h_logits, ln);
            return 0;
        }
    }

    double t_head0 = 0.0;
    size_t ln = (size_t)B * V * sizeof(float);
    enqueue_forward_body(gm, nullptr, B, 0, 1, 1, f32_act, cpu_moe, cpu_ctx, prof, &t_head0, gs_arr);
    if (cudaMemcpyAsync(g_ws.h_logits, g_ws.d_logits, ln, cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
        return -1;

    for (int b = 0; b < B; b++) {
        if (pos_arr[b] + 1 > gs_arr[b]->len) gs_arr[b]->len = pos_arr[b] + 1;
    }
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    memcpy(logits_host, g_ws.h_logits, ln);
    if (prof) prof->head += host_now_s() - t_head0;
    return 0;
}

/* ---------------- standalone GPU kernel self-test ---------------- */
extern "C" int ink2_cuda_selftest(void) {
    if (ink2_cuda_init(0) != 0) {
        fprintf(stderr, "[ink2_cuda_selftest] CUDA init failed\n");
        return -1;
    }
    check_sm_arch();

    /* Test BF16 GEMV (S=1) and BF16 TC GEMM (S=37) vs CPU double reference */
    const int S = 37, I = 128, O = 96;
    float *hx = (float *)malloc((size_t)S * I * sizeof(float));
    uint16_t *hw = (uint16_t *)malloc((size_t)O * I * sizeof(uint16_t));
    float *href = (float *)malloc((size_t)S * O * sizeof(float));
    float *hgpu = (float *)malloc((size_t)S * O * sizeof(float));
    uint64_t rng = 0x123456789abcdef0ULL;
    auto rnd = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float)((int64_t)(rng >> 40) - (1 << 23)) / (float)(1 << 23)) * 0.5f;
    };
    for (int i = 0; i < S * I; i++) hx[i] = rnd();
    for (int i = 0; i < O * I; i++) {
        float v = rnd();
        uint32_t u; memcpy(&u, &v, 4);
        u += 0x7FFF + ((u >> 16) & 1);
        hw[i] = (uint16_t)(u >> 16);
    }
    for (int s = 0; s < S; s++) {
        for (int o = 0; o < O; o++) {
            double acc = 0.0;
            for (int i = 0; i < I; i++) {
                uint32_t u = (uint32_t)hw[o * I + i] << 16;
                float wf; memcpy(&wf, &u, 4);
                acc += (double)hx[s * I + i] * wf;
            }
            href[s * O + o] = (float)acc;
        }
    }

    void *dx = ink2_cuda_upload(hx, (size_t)S * I * sizeof(float));
    void *dw = ink2_cuda_upload(hw, (size_t)O * I * sizeof(uint16_t));
    void *dy = nullptr;
    cudaMalloc(&dy, (size_t)S * O * sizeof(float));
    grow_dev(&g_ws.d_xh, &g_ws.c_xh, (size_t)S * I * sizeof(uint16_t));
    Ink2CudaWt W = { dw, nullptr, 1, 0 };

    /* S=1 GEMV */
    launch_mmw((float *)dy, (const float *)dx, W, 1, I, O, 0, 0.f, nullptr);
    cudaStreamSynchronize(g_st);
    cudaMemcpy(hgpu, dy, (size_t)O * sizeof(float), cudaMemcpyDeviceToHost);
    float max_err_s1 = 0.f;
    for (int o = 0; o < O; o++) {
        float e = fabsf(hgpu[o] - href[o]);
        if (e > max_err_s1) max_err_s1 = e;
    }

    /* S=37 TC GEMM */
    launch_mmw((float *)dy, (const float *)dx, W, S, I, O, 0, 0.f, nullptr);
    cudaStreamSynchronize(g_st);
    cudaMemcpy(hgpu, dy, (size_t)S * O * sizeof(float), cudaMemcpyDeviceToHost);
    float max_err_tc = 0.f;
    for (int i = 0; i < S * O; i++) {
        float e = fabsf(hgpu[i] - href[i]);
        if (e > max_err_tc) max_err_tc = e;
    }

    cudaFree(dx); cudaFree(dw); cudaFree(dy);
    free(hx); free(hw); free(href); free(hgpu);

    fprintf(stderr, "[ink2_cuda_selftest] sm_%d0 bf16 GEMV max_err=%.2e, TC GEMM(S=%d) max_err=%.2e\n",
            g_sm_major, max_err_s1, S, max_err_tc);
    if (max_err_s1 > 1e-4f || max_err_tc > 2e-2f) return -1;

    /* Test Q8_0 (group-32 int8 + f32 scale) dense GEMV (small-O & vec), small-S (S=4), TC GEMM (S=37),
     * and MMA GEMM (S=137) with I=160 (I % 64 == 32 tail) and O=300 (O % 64 == 44 tail). */
    {
        const int qS = 137, qS_tc = 37, qI = 160, qO_small = 96, qO = 300;
        float *qx = (float *)malloc((size_t)qS * qI * sizeof(float));
        int8_t *qw = (int8_t *)malloc((size_t)qO * qI);
        float *qs = (float *)malloc((size_t)qO * (qI / 32) * sizeof(float));
        float *qref = (float *)malloc((size_t)qS * qO * sizeof(float));
        float *qgpu = (float *)malloc((size_t)qS * qO * sizeof(float));
        for (int i = 0; i < qS * qI; i++) qx[i] = rnd();
        for (int o = 0; o < qO; o++) {
            for (int g = 0; g < qI / 32; g++) {
                float sc = 0.002f + 0.004f * fabsf(rnd());
                qs[o * (qI / 32) + g] = sc;
                for (int k = 0; k < 32; k++) {
                    int v = (int)((rng = rng * 6364136223846793005ULL + 1) >> 56) - 128;
                    if (v < -127) v = -127;
                    qw[o * qI + g * 32 + k] = (int8_t)v;
                }
            }
        }
        for (int s = 0; s < qS; s++) {
            for (int o = 0; o < qO; o++) {
                double acc = 0.0;
                for (int k = 0; k < qI; k++)
                    acc += (double)qx[s * qI + k] * (double)qw[o * qI + k] * (double)qs[o * (qI / 32) + (k >> 5)];
                qref[s * qO + o] = (float)acc;
            }
        }
        void *dqx = ink2_cuda_upload(qx, (size_t)qS * qI * sizeof(float));
        void *dqw = ink2_cuda_upload(qw, (size_t)qO * qI);
        void *dqs = ink2_cuda_upload(qs, (size_t)qO * (qI / 32) * sizeof(float));
        void *dqy = nullptr;
        cudaMalloc(&dqy, (size_t)qS * qO * sizeof(float));
        grow_dev(&g_ws.d_xh, &g_ws.c_xh, (size_t)qS * qI * sizeof(uint16_t));
        Ink2CudaWt Wq = { dqw, (float *)dqs, 0, 1 };

        /* S=1 small-O (O=96 <= 256) */
        launch_mmw((float *)dqy, (const float *)dqx, Wq, 1, qI, qO_small, 0, 0.f, nullptr);
        cudaStreamSynchronize(g_st);
        cudaMemcpy(qgpu, dqy, (size_t)qO_small * sizeof(float), cudaMemcpyDeviceToHost);
        float err_q8_sm = 0.f;
        for (int o = 0; o < qO_small; o++) {
            float e = fabsf(qgpu[o] - qref[o]);
            if (e > err_q8_sm) err_q8_sm = e;
        }
        /* S=1 vec (O=300 > 256) */
        launch_mmw((float *)dqy, (const float *)dqx, Wq, 1, qI, qO, 0, 0.f, nullptr);
        cudaStreamSynchronize(g_st);
        cudaMemcpy(qgpu, dqy, (size_t)qO * sizeof(float), cudaMemcpyDeviceToHost);
        float err_q8_vec = 0.f;
        for (int o = 0; o < qO; o++) {
            float e = fabsf(qgpu[o] - qref[o]);
            if (e > err_q8_vec) err_q8_vec = e;
        }
        /* S=1 4-row Q8 GEMV (exercises full4 + tail<4) */
        gemv_q8_4row_kernel<<<(unsigned)((qO + 31) / 32), 256, 0, g_st>>>(
            (const int8_t *)dqw, (const float *)dqs, (const float *)dqx, (float *)dqy, qI, qO, 0.f);
        cudaStreamSynchronize(g_st);
        cudaMemcpy(qgpu, dqy, (size_t)qO * sizeof(float), cudaMemcpyDeviceToHost);
        for (int o = 0; o < qO; o++) {
            float e = fabsf(qgpu[o] - qref[o]);
            if (e > err_q8_vec) err_q8_vec = e;
        }
        /* S=4 small-S */
        launch_mmw((float *)dqy, (const float *)dqx, Wq, 4, qI, qO, 0, 0.f, nullptr);
        cudaStreamSynchronize(g_st);
        cudaMemcpy(qgpu, dqy, (size_t)4 * qO * sizeof(float), cudaMemcpyDeviceToHost);
        float err_q8_s4 = 0.f;
        for (int i = 0; i < 4 * qO; i++) {
            float e = fabsf(qgpu[i] - qref[i]);
            if (e > err_q8_s4) err_q8_s4 = e;
        }
        /* S=37 TC GEMM */
        launch_mmw((float *)dqy, (const float *)dqx, Wq, qS_tc, qI, qO, 0, 0.f, nullptr);
        cudaStreamSynchronize(g_st);
        cudaMemcpy(qgpu, dqy, (size_t)qS_tc * qO * sizeof(float), cudaMemcpyDeviceToHost);
        float err_q8_tc = 0.f;
        for (int i = 0; i < qS_tc * qO; i++) {
            float e = fabsf(qgpu[i] - qref[i]);
            if (e > err_q8_tc) err_q8_tc = e;
        }
        /* S=137 MMA GEMM */
        launch_mmw((float *)dqy, (const float *)dqx, Wq, qS, qI, qO, 0, 0.f, nullptr);
        cudaStreamSynchronize(g_st);
        cudaMemcpy(qgpu, dqy, (size_t)qS * qO * sizeof(float), cudaMemcpyDeviceToHost);
        float err_q8_mma = 0.f;
        for (int i = 0; i < qS * qO; i++) {
            float e = fabsf(qgpu[i] - qref[i]);
            if (e > err_q8_mma) err_q8_mma = e;
        }
        cudaFree(dqx); cudaFree(dqw); cudaFree(dqs); cudaFree(dqy);
        free(qx); free(qw); free(qs); free(qref); free(qgpu);
        fprintf(stderr, "[ink2_cuda_selftest] Q8_0 GEMV(sm/vec)=%.2e/%.2e, smallS(4)=%.2e, TC(S=%d)=%.2e, MMA(S=%d,I=%d)=%.2e\n",
                err_q8_sm, err_q8_vec, err_q8_s4, qS_tc, err_q8_tc, qS, qI, err_q8_mma);
        if (err_q8_sm > 1e-4f || err_q8_vec > 1e-4f || err_q8_s4 > 1e-4f || err_q8_tc > 2e-2f || err_q8_mma > 2e-2f) return -1;
    }

    /* Test moe_group_tc_kernel and moe_group_mma_kernel vs CPU reference across all 5 expert formats.
     * h_cnt = { 137, 0, 41, 7 } exercises >128 split tiles, full 128-row, and <=64 half_m paths. */
    const int mE = 4, mIc = 128, mO = 128, mT = 185;
    int h_cnt[4] = { 137, 0, 41, 7 };
    int h_beg[4] = { 0, 137, 137, 178 };
    float *mx_f = (float *)malloc((size_t)mT * mIc * sizeof(float));
    uint16_t *mx_b = (uint16_t *)malloc((size_t)mT * mIc * sizeof(uint16_t));
    for (int i = 0; i < mT * mIc; i++) {
        mx_f[i] = rnd();
        uint32_t u; memcpy(&u, &mx_f[i], 4);
        u += 0x7FFF + ((u >> 16) & 1);
        mx_b[i] = (uint16_t)(u >> 16);
    }
    void *d_mxb = ink2_cuda_upload(mx_b, (size_t)mT * mIc * sizeof(uint16_t));
    void *d_beg = ink2_cuda_upload(h_beg, sizeof(h_beg));
    void *d_cnt = ink2_cuda_upload(h_cnt, sizeof(h_cnt));
    int max_mtiles = (mT + 127) / 128 + mE;
    int *d_mact = nullptr, *d_mte = nullptr, *d_mtm = nullptr, *d_mnt = nullptr;
    cudaMalloc(&d_mact, (size_t)(mE + 1) * sizeof(int));
    cudaMalloc(&d_mte, (size_t)max_mtiles * sizeof(int));
    cudaMalloc(&d_mtm, (size_t)max_mtiles * sizeof(int));
    cudaMalloc(&d_mnt, sizeof(int));
    prefix_sum_experts_kernel<<<1, 1, 0, g_st>>>((const int *)d_cnt, (int *)d_beg, d_mact, d_mte, d_mtm, d_mnt, mE);
    cudaStreamSynchronize(g_st);
    float *d_my = nullptr;
    cudaMalloc(&d_my, (size_t)mT * mO * sizeof(float));
    float *my_gpu = (float *)malloc((size_t)mT * mO * sizeof(float));
    float *my_ref = (float *)malloc((size_t)mT * mO * sizeof(float));

    auto check_moe = [&](const char *tag, const char *name, const float *Wref, auto launch_fn) -> int {
        for (int e = 0; e < mE; e++) {
            for (int r = 0; r < h_cnt[e]; r++) {
                int row = h_beg[e] + r;
                for (int o = 0; o < mO; o++) {
                    double acc = 0.0;
                    for (int k = 0; k < mIc; k++) {
                        uint32_t u = (uint32_t)mx_b[row * mIc + k] << 16;
                        float xv; memcpy(&xv, &u, 4);
                        acc += (double)xv * (double)Wref[((size_t)e * mO + o) * mIc + k];
                    }
                    my_ref[row * mO + o] = (float)acc;
                }
            }
        }
        cudaMemsetAsync(d_my, 0, (size_t)mT * mO * sizeof(float), g_st);
        launch_fn();
        cudaStreamSynchronize(g_st);
        cudaMemcpy(my_gpu, d_my, (size_t)mT * mO * sizeof(float), cudaMemcpyDeviceToHost);
        float merr = 0.f;
        for (int i = 0; i < mT * mO; i++) {
            float d = fabsf(my_gpu[i] - my_ref[i]);
            if (d > merr) merr = d;
        }
        fprintf(stderr, "[ink2_cuda_selftest] %-13s %-6s max_err=%.2e\n", tag, name, merr);
        return merr > 3e-2f ? -1 : 0;
    };

    float *w_ref = (float *)malloc((size_t)mE * mO * mIc * sizeof(float));
    int mfail = 0;
    /* 1. F32 */
    for (int i = 0; i < mE * mO * mIc; i++) w_ref[i] = rnd();
    void *dq = ink2_cuda_upload(w_ref, (size_t)mE * mO * mIc * sizeof(float));
    mfail |= check_moe("moe_group_tc", "F32", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_F32><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 256, 0, g_st>>>(
            dq, nullptr, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
    });
    mfail |= check_moe("moe_group_mma", "F32", w_ref, [&]() {
        moe_group_mma_kernel<INK2_XF_F32><<<dim3((unsigned)((mO + 63) / 64), (unsigned)max_mtiles), 256, 0, g_st>>>(
            dq, nullptr, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt,
            d_mte, d_mtm, d_mnt, mIc, mO);
    });
    cudaFree(dq);

    /* 2. Q4 */
    uint8_t *q4 = (uint8_t *)malloc((size_t)mE * mO * (mIc / 2));
    float *s4 = (float *)malloc((size_t)mE * mO * sizeof(float));
    for (int i = 0; i < mE * mO; i++) s4[i] = 0.05f + 0.05f * fabsf(rnd());
    for (int e = 0; e < mE; e++) for (int o = 0; o < mO; o++) {
        float sc = s4[e * mO + o];
        for (int b = 0; b < mIc / 2; b++) {
            int lo = (int)((rng = rng * 6364136223846793005ULL + 1) >> 60);
            int hi = (int)((rng = rng * 6364136223846793005ULL + 1) >> 60);
            q4[((size_t)e * mO + o) * (mIc / 2) + b] = (uint8_t)(lo | (hi << 4));
            w_ref[((size_t)e * mO + o) * mIc + 2 * b]     = (float)(lo - 8) * sc;
            w_ref[((size_t)e * mO + o) * mIc + 2 * b + 1] = (float)(hi - 8) * sc;
        }
    }
    dq = ink2_cuda_upload(q4, (size_t)mE * mO * (mIc / 2));
    void *ds = ink2_cuda_upload(s4, (size_t)mE * mO * sizeof(float));
    mfail |= check_moe("moe_group_tc", "Q4", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_Q4><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 256, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
    });
    mfail |= check_moe("moe_group_mma", "Q4", w_ref, [&]() {
        moe_group_mma_kernel<INK2_XF_Q4><<<dim3((unsigned)((mO + 63) / 64), (unsigned)max_mtiles), 256, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt,
            d_mte, d_mtm, d_mnt, mIc, mO);
    });
    cudaFree(dq); cudaFree(ds); free(s4);

    /* 3. Q4G64 (planar) */
    float *sg = (float *)malloc((size_t)mE * mO * (mIc / 64) * sizeof(float));
    for (int i = 0; i < mE * mO * (mIc / 64); i++) sg[i] = 0.05f + 0.05f * fabsf(rnd());
    for (int e = 0; e < mE; e++) for (int o = 0; o < mO; o++) {
        for (int blk = 0; blk < mIc / 64; blk++) {
            float sc = sg[((size_t)e * mO + o) * (mIc / 64) + blk];
            for (int j = 0; j < 32; j++) {
                uint8_t by = q4[((size_t)e * mO + o) * (mIc / 2) + blk * 32 + j];
                w_ref[((size_t)e * mO + o) * mIc + blk * 64 + j]      = (float)((int)(by & 0xF) - 8) * sc;
                w_ref[((size_t)e * mO + o) * mIc + blk * 64 + 32 + j] = (float)((int)(by >> 4)  - 8) * sc;
            }
        }
    }
    dq = ink2_cuda_upload(q4, (size_t)mE * mO * (mIc / 2));
    ds = ink2_cuda_upload(sg, (size_t)mE * mO * (mIc / 64) * sizeof(float));
    mfail |= check_moe("moe_group_tc", "Q4G64", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_Q4G64><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 256, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
    });
    mfail |= check_moe("moe_group_mma", "Q4G64", w_ref, [&]() {
        moe_group_mma_kernel<INK2_XF_Q4G64><<<dim3((unsigned)((mO + 63) / 64), (unsigned)max_mtiles), 256, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt,
            d_mte, d_mtm, d_mnt, mIc, mO);
    });
    cudaFree(dq); cudaFree(ds); free(sg);

    /* 4. NVFP4 */
    static const float fp4_h[16] = { 0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f, -0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f };
    uint8_t *snv = (uint8_t *)malloc((size_t)mE * mO * (mIc / 16));
    float h_al[4] = { 0.08f, 0.11f, 0.07f, 0.09f };
    for (int i = 0; i < mE * mO * (mIc / 16); i++) snv[i] = (uint8_t)(0x28 + (i % 24));
    for (int e = 0; e < mE; e++) for (int o = 0; o < mO; o++) {
        for (int b = 0; b < mIc / 2; b++) {
            uint8_t by = q4[((size_t)e * mO + o) * (mIc / 2) + b];
            float sc = host_e4m3(snv[((size_t)e * mO + o) * (mIc / 16) + (b >> 3)]) * h_al[e];
            w_ref[((size_t)e * mO + o) * mIc + 2 * b]     = fp4_h[by & 0xF] * sc;
            w_ref[((size_t)e * mO + o) * mIc + 2 * b + 1] = fp4_h[by >> 4]  * sc;
        }
    }
    dq = ink2_cuda_upload(q4, (size_t)mE * mO * (mIc / 2));
    ds = ink2_cuda_upload(snv, (size_t)mE * mO * (mIc / 16));
    void *dal = ink2_cuda_upload(h_al, sizeof(h_al));
    mfail |= check_moe("moe_group_tc", "NVFP4", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_NVFP4><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 256, 0, g_st>>>(
            dq, ds, (const float *)dal, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
    });
    mfail |= check_moe("moe_group_mma", "NVFP4", w_ref, [&]() {
        moe_group_mma_kernel<INK2_XF_NVFP4><<<dim3((unsigned)((mO + 63) / 64), (unsigned)max_mtiles), 256, 0, g_st>>>(
            dq, ds, (const float *)dal, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt,
            d_mte, d_mtm, d_mnt, mIc, mO);
    });
    cudaFree(dq); cudaFree(ds); cudaFree(dal); free(snv); free(q4);

    /* 5. MXFP8 */
    uint8_t *q8 = (uint8_t *)malloc((size_t)mE * mO * mIc);
    uint8_t *s8 = (uint8_t *)malloc((size_t)mE * mO * (mIc / 32));
    for (int i = 0; i < mE * mO * mIc; i++) q8[i] = (uint8_t)(0x10 + (i % 48));
    for (int i = 0; i < mE * mO * (mIc / 32); i++) s8[i] = (uint8_t)(124 + (i % 5));
    for (int e = 0; e < mE; e++) for (int o = 0; o < mO; o++) {
        for (int k = 0; k < mIc; k++) {
            float sc = host_ue8m0(s8[((size_t)e * mO + o) * (mIc / 32) + (k >> 5)]);
            w_ref[((size_t)e * mO + o) * mIc + k] = host_e4m3(q8[((size_t)e * mO + o) * mIc + k]) * sc;
        }
    }
    dq = ink2_cuda_upload(q8, (size_t)mE * mO * mIc);
    ds = ink2_cuda_upload(s8, (size_t)mE * mO * (mIc / 32));
    mfail |= check_moe("moe_group_tc", "MXFP8", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_MXFP8><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 256, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
    });
    mfail |= check_moe("moe_group_mma", "MXFP8", w_ref, [&]() {
        moe_group_mma_kernel<INK2_XF_MXFP8><<<dim3((unsigned)((mO + 63) / 64), (unsigned)max_mtiles), 256, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt,
            d_mte, d_mtm, d_mnt, mIc, mO);
    });
    cudaFree(dq); cudaFree(ds); free(q8); free(s8);
    cudaFree(d_mxb); cudaFree(d_beg); cudaFree(d_cnt); cudaFree(d_my);
    cudaFree(d_mact); cudaFree(d_mte); cudaFree(d_mtm); cudaFree(d_mnt);
    free(mx_f); free(mx_b); free(my_gpu); free(my_ref); free(w_ref);
    if (mfail) return -1;

    /* Test sdpa_tc_kernel<1> and sdpa_mma_gqa3_kernel<1> vs sdpa_kernel<1> (local SWA wrap + global log-length scaling) */
    if (g_sm_major >= 8) {
        const int aS = 137, aH = 6, aKV = 2, aHD = 128, aDR = 16, aPos0 = 150, aStride = 512, aExt = 128;
        const size_t nQ = (size_t)aS * aH * aHD;
        const size_t nKVc = (size_t)aS * aKV * aHD;
        const size_t nKVcache = (size_t)aKV * aStride * aHD;
        const size_t nRR = (size_t)aS * aH * aDR;
        const size_t nRel = (size_t)aDR * aExt;
        const size_t nSK = (size_t)aS * aH;

        float *hq = (float *)malloc(nQ * sizeof(float));
        uint16_t *hkc = (uint16_t *)malloc(nKVc * sizeof(uint16_t));
        uint16_t *hvc = (uint16_t *)malloc(nKVc * sizeof(uint16_t));
        uint16_t *hKc = (uint16_t *)malloc(nKVcache * sizeof(uint16_t));
        uint16_t *hVc = (uint16_t *)malloc(nKVcache * sizeof(uint16_t));
        float *hrr = (float *)malloc(nRR * sizeof(float));
        float *hrel = (float *)malloc(nRel * sizeof(float));
        float *hsk = (float *)malloc(nSK * sizeof(float));
        float *hgt = (float *)malloc(nQ * sizeof(float));
        float *href_ctx = (float *)malloc(nQ * sizeof(float));
        float *htc_ctx = (float *)malloc(nQ * sizeof(float));

        auto to_bf16 = [](float v) -> uint16_t {
            uint32_t u; memcpy(&u, &v, 4);
            u += 0x7FFF + ((u >> 16) & 1);
            return (uint16_t)(u >> 16);
        };
        for (size_t i = 0; i < nQ; i++) { hq[i] = rnd(); hgt[i] = rnd(); }
        for (size_t i = 0; i < nKVc; i++) { hkc[i] = to_bf16(rnd()); hvc[i] = to_bf16(rnd()); }
        for (size_t i = 0; i < nKVcache; i++) { hKc[i] = to_bf16(rnd()); hVc[i] = to_bf16(rnd()); }
        for (size_t i = 0; i < nRR; i++) hrr[i] = rnd();
        for (size_t i = 0; i < nRel; i++) hrel[i] = rnd() * 0.25f;
        for (size_t i = 0; i < nSK; i++) hsk[i] = rnd() * 0.5f;

        void *dq_s = ink2_cuda_upload(hq, nQ * sizeof(float));
        void *dkc = ink2_cuda_upload(hkc, nKVc * sizeof(uint16_t));
        void *dvc = ink2_cuda_upload(hvc, nKVc * sizeof(uint16_t));
        void *dKc = ink2_cuda_upload(hKc, nKVcache * sizeof(uint16_t));
        void *dVc = ink2_cuda_upload(hVc, nKVcache * sizeof(uint16_t));
        void *drr_s = ink2_cuda_upload(hrr, nRR * sizeof(float));
        void *drel_s = ink2_cuda_upload(hrel, nRel * sizeof(float));
        void *dsk_s = ink2_cuda_upload(hsk, nSK * sizeof(float));
        void *dgt_s = ink2_cuda_upload(hgt, nQ * sizeof(float));
        float *dctx_ref = nullptr, *dctx_tc = nullptr;
        cudaMalloc(&dctx_ref, nQ * sizeof(float));
        cudaMalloc(&dctx_tc, nQ * sizeof(float));

        int sfail = 0;
        for (int mode = 0; mode < 2; mode++) {
            int loc = (mode == 0) ? 1 : 0;
            int win = (mode == 0) ? 96 : 512;
            int str = (mode == 0) ? 96 : aStride;
            int ext = (mode == 0) ? 96 : aExt;
            double lf = (mode == 0) ? 0.0 : 64.0;
            float la = (mode == 0) ? 0.f : 0.15f;
            sdpa_kernel<1><<<dim3((unsigned)aH, (unsigned)aS), 128, 0, g_st>>>(
                (const float *)dq_s, dkc, dvc, dKc, dVc,
                (const float *)drr_s, (const float *)drel_s, (const float *)dsk_s, (const float *)dgt_s, dctx_ref,
                aS, aPos0, aH, aKV, aHD, aDR, ext, str, loc, win, lf, la);
            sdpa_tc_kernel<1><<<dim3((unsigned)aH, (unsigned)((aS + 31) / 32)), 128, 0, g_st>>>(
                (const float *)dq_s, dkc, dvc, dKc, dVc,
                (const float *)drr_s, (const float *)drel_s, (const float *)dsk_s, (const float *)dgt_s, dctx_tc,
                aS, aPos0, aH, aKV, aDR, ext, str, loc, win, lf, la);
            cudaStreamSynchronize(g_st);
            cudaMemcpy(href_ctx, dctx_ref, nQ * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(htc_ctx, dctx_tc, nQ * sizeof(float), cudaMemcpyDeviceToHost);
            float merr = 0.f;
            for (size_t i = 0; i < nQ; i++) {
                float e = fabsf(htc_ctx[i] - href_ctx[i]);
                if (e > merr) merr = e;
            }
            fprintf(stderr, "[ink2_cuda_selftest] sdpa_tc(%s) max_err=%.2e\n", loc ? "local" : "global", merr);
            if (!(merr < 5e-3f)) sfail = 1;

            sdpa_mma_gqa3_kernel<1><<<dim3((unsigned)aKV, (unsigned)((aS + 31) / 32)), 192, 0, g_st>>>(
                (const float *)dq_s, dkc, dvc, dKc, dVc,
                (const float *)drr_s, (const float *)drel_s, (const float *)dsk_s, (const float *)dgt_s, dctx_tc,
                aS, aPos0, aH, aKV, aDR, ext, str, loc, win, lf, la);
            cudaStreamSynchronize(g_st);
            cudaMemcpy(htc_ctx, dctx_tc, nQ * sizeof(float), cudaMemcpyDeviceToHost);
            float merr_mma = 0.f;
            for (size_t i = 0; i < nQ; i++) {
                float e = fabsf(htc_ctx[i] - href_ctx[i]);
                if (e > merr_mma) merr_mma = e;
            }
            fprintf(stderr, "[ink2_cuda_selftest] sdpa_mma_gqa3(%s) max_err=%.2e\n", loc ? "local" : "global", merr_mma);
            if (!(merr_mma < 5e-3f)) sfail = 1;
        }
        cudaFree(dq_s); cudaFree(dkc); cudaFree(dvc); cudaFree(dKc); cudaFree(dVc);
        cudaFree(drr_s); cudaFree(drel_s); cudaFree(dsk_s); cudaFree(dgt_s);
        cudaFree(dctx_ref); cudaFree(dctx_tc);
        free(hq); free(hkc); free(hvc); free(hKc); free(hVc);
        free(hrr); free(hrel); free(hsk); free(hgt); free(href_ctx); free(htc_ctx);
        if (sfail) return -1;
    }

    /* Test sdpa_s1_gqa_splitk_kernel<1, 3> vs sdpa_s1_splitk_kernel<1> (local + global + long ctx + precommitted) */
    {
        const int gH = 6, gKV = 2, gHD = 128, gDR = 16, gStride = 2048, gExt = 128;
        float *hq = (float *)malloc((size_t)gH * gHD * sizeof(float));
        uint16_t *hkc = (uint16_t *)malloc((size_t)gKV * gHD * sizeof(uint16_t));
        uint16_t *hvc = (uint16_t *)malloc((size_t)gKV * gHD * sizeof(uint16_t));
        uint16_t *hKc = (uint16_t *)malloc((size_t)gKV * gStride * gHD * sizeof(uint16_t));
        uint16_t *hVc = (uint16_t *)malloc((size_t)gKV * gStride * gHD * sizeof(uint16_t));
        float *hrr = (float *)malloc((size_t)gH * gDR * sizeof(float));
        float *hrel = (float *)malloc((size_t)gDR * gExt * sizeof(float));
        float *hsk = (float *)malloc((size_t)gH * sizeof(float));
        float *hgt = (float *)malloc((size_t)gH * gHD * sizeof(float));
        float *href_c = (float *)malloc((size_t)gH * gHD * sizeof(float));
        float *hgqa_c = (float *)malloc((size_t)gH * gHD * sizeof(float));
        auto to_bf16 = [](float v) -> uint16_t {
            uint32_t u; memcpy(&u, &v, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16);
        };
        for (int i = 0; i < gH * gHD; i++) { hq[i] = rnd(); hgt[i] = rnd(); }
        for (int i = 0; i < gKV * gHD; i++) { hkc[i] = to_bf16(rnd()); hvc[i] = to_bf16(rnd()); }
        for (int i = 0; i < gKV * gStride * gHD; i++) { hKc[i] = to_bf16(rnd()); hVc[i] = to_bf16(rnd()); }
        for (int i = 0; i < gH * gDR; i++) hrr[i] = rnd();
        for (int i = 0; i < gDR * gExt; i++) hrel[i] = rnd() * 0.25f;
        for (int i = 0; i < gH; i++) hsk[i] = rnd() * 0.5f;

        void *dq_s = ink2_cuda_upload(hq, (size_t)gH * gHD * sizeof(float));
        void *dkc = ink2_cuda_upload(hkc, (size_t)gKV * gHD * sizeof(uint16_t));
        void *dvc = ink2_cuda_upload(hvc, (size_t)gKV * gHD * sizeof(uint16_t));
        void *dKc = ink2_cuda_upload(hKc, (size_t)gKV * gStride * gHD * sizeof(uint16_t));
        void *dVc = ink2_cuda_upload(hVc, (size_t)gKV * gStride * gHD * sizeof(uint16_t));
        void *drr_s = ink2_cuda_upload(hrr, (size_t)gH * gDR * sizeof(float));
        void *drel_s = ink2_cuda_upload(hrel, (size_t)gDR * gExt * sizeof(float));
        void *dsk_s = ink2_cuda_upload(hsk, (size_t)gH * sizeof(float));
        void *dgt_s = ink2_cuda_upload(hgt, (size_t)gH * gHD * sizeof(float));
        int *dpos = nullptr;
        float *dpart = nullptr, *dctx_ref = nullptr, *dctx_gqa = nullptr;
        cudaMalloc(&dpos, sizeof(int));
        cudaMalloc(&dpart, (size_t)gH * INK2_SDPA_SPLITS_MAX * (gHD + 2) * sizeof(float));
        cudaMalloc(&dctx_ref, (size_t)gH * gHD * sizeof(float));
        cudaMalloc(&dctx_gqa, (size_t)gH * gHD * sizeof(float));

        int gfail = 0;
        for (int mode = 0; mode < 3; mode++) {
            int loc = (mode == 0) ? 1 : 0;
            int pos0 = (mode == 2) ? 2000 : 150;
            int win = (mode == 0) ? 96 : gStride;
            int str = (mode == 0) ? 96 : gStride;
            int ext = (mode == 0) ? 96 : gExt;
            int nsp = loc ? INK2_SDPA_SPLITS_LOC : INK2_SDPA_SPLITS_GLB;
            double lf = (mode == 0) ? 0.0 : 64.0;
            float la = (mode == 0) ? 0.f : 0.15f;
            cudaMemcpy(dpos, &pos0, sizeof(int), cudaMemcpyHostToDevice);
            /* For mode == 2, pre-commit slot pos0 into dKc/dVc and test k_cur == nullptr path */
            if (mode == 2) {
                kv_commit_s1_kernel<1><<<(unsigned)((gKV * gHD + 255) / 256), 256, 0, g_st>>>(
                    dKc, dVc, dkc, dvc, dpos, gKV, gHD, str, loc);
            }
            const void *kc_arg = (mode == 2) ? nullptr : dkc;
            const void *vc_arg = (mode == 2) ? nullptr : dvc;
            sdpa_s1_splitk_kernel<1><<<dim3((unsigned)gH, (unsigned)nsp), 128, 0, g_st>>>(
                (const float *)dq_s, dkc, dvc, dKc, dVc, (const float *)drr_s, (const float *)drel_s,
                dpart, dpos, gH, gKV, gHD, gDR, ext, str, loc, win, lf, la);
            sdpa_s1_reduce_kernel<<<(unsigned)gH, 128, 0, g_st>>>(dpart, (const float *)dsk_s, (const float *)dgt_s, dctx_ref, gH, gHD, nsp);
            sdpa_s1_gqa_splitk_kernel<1, 3><<<dim3((unsigned)gKV, (unsigned)nsp), 128, 0, g_st>>>(
                (const float *)dq_s, kc_arg, vc_arg, dKc, dVc, (const float *)drr_s, (const float *)drel_s,
                dpart, dpos, gKV, gDR, ext, str, loc, win, lf, la);
            sdpa_s1_reduce_kernel<<<(unsigned)gH, 128, 0, g_st>>>(dpart, (const float *)dsk_s, (const float *)dgt_s, dctx_gqa, gH, gHD, nsp);
            cudaStreamSynchronize(g_st);
            cudaMemcpy(href_c, dctx_ref, (size_t)gH * gHD * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hgqa_c, dctx_gqa, (size_t)gH * gHD * sizeof(float), cudaMemcpyDeviceToHost);
            float merr = 0.f;
            for (int i = 0; i < gH * gHD; i++) {
                float e = fabsf(hgqa_c[i] - href_c[i]);
                if (e > merr) merr = e;
            }
            const char *tag = (mode == 0) ? "local" : (mode == 1 ? "global" : "global_2k_precommit");
            fprintf(stderr, "[ink2_cuda_selftest] sdpa_s1_gqa3(%s) max_err=%.2e\n", tag, merr);
            if (!(merr < 1e-5f)) gfail = 1;
        }
        cudaFree(dq_s); cudaFree(dkc); cudaFree(dvc); cudaFree(dKc); cudaFree(dVc);
        cudaFree(drr_s); cudaFree(drel_s); cudaFree(dsk_s); cudaFree(dgt_s); cudaFree(dpos);
        cudaFree(dpart); cudaFree(dctx_ref); cudaFree(dctx_gqa);
        free(hq); free(hkc); free(hvc); free(hKc); free(hVc);
        free(hrr); free(hrel); free(hsk); free(hgt); free(href_c); free(hgqa_c);
        if (gfail) return -1;
    }

    fprintf(stderr, "INK2_CUDA_SELFTEST PASS\n");
    return 0;
}
