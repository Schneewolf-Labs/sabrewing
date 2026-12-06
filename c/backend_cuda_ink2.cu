/* CUDA backend for inkling2.c — full-GPU and partial-layer-offload inference.
 *
 * Zero external library dependencies: pure CUDA C++ + sm_80+ BF16 WMMA Tensor
 * Cores (<mma.h>), with an FP32 tiled/warp fallback for < sm_80 or INK2_F32_ACT=1.
 * Supports all 5 Inkling-2 expert formats (F32, Q4, Q4G64, NVFP4, MXFP8),
 * hybrid sliding/global GQA with learned relative-position bias + sink logit +
 * log-length scaling + sigmoid output gate, static/dynamic causal short-convs,
 * Block AttnRes, and looped cross-pass rank-r message controllers. */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "backend_cuda_ink2.h"

using namespace nvcuda;

/* ---------------- device state & branchless FP4/FP8 decoders ---------------- */
static cudaStream_t g_st = nullptr;
static int g_ok = 0;

static float host_e4m3(uint8_t b) {
    float sign = (b & 0x80) ? -1.f : 1.f;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.f;
    if (exp == 0) return sign * ldexpf((float)mant, -9);
    return sign * ldexpf((float)(8 + mant), exp - 10);
}

static float host_ue8m0(uint8_t e) {
    if (e == 0xFF) return 0.f;
    if (e == 0) return 5.8774717541114375e-39f;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Zero-serialization ALU decoders (eliminates __constant__ broadcast cache replay). */
__device__ __forceinline__ float dev_fp4(uint32_t nib) {
    uint32_t s = (nib & 8u) << 28;
    uint32_t e = (nib >> 1) & 3u;
    uint32_t m = nib & 1u;
    uint32_t u = e ? (((e + 126u) << 23) | (m << 22)) : (m ? 0x3F000000u : 0u);
    return __uint_as_float(s | u);
}

__device__ __forceinline__ float dev_e4m3(uint32_t b) {
    uint32_t s = (b & 0x80u) << 24;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.f;
    if (e == 0u) return m ? __uint_as_float(s | __float_as_uint((float)m * (1.f / 512.f))) : 0.f;
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float dev_ue8m0(uint32_t e) {
    if (e == 0xFFu) return 0.f;
    if (e == 0u) return 5.8774717541114375e-39f;
    return __uint_as_float(e << 23);
}

static double host_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

extern "C" int ink2_cuda_init(int dev) {
    if (g_ok) return 0;
    cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (cudaStreamCreate(&g_st) != cudaSuccess) return -1;
    void *probe = nullptr;
    if (cudaMalloc(&probe, 1 << 20) != cudaSuccess) return -1;
    cudaFree(probe);
    g_ok = 1;
    return 0;
}

extern "C" size_t ink2_cuda_free_bytes(void) {
    size_t fr = 0, to = 0;
    if (cudaMemGetInfo(&fr, &to) != cudaSuccess) return 0;
    return fr;
}

extern "C" size_t ink2_cuda_total_bytes(void) {
    size_t fr = 0, to = 0;
    if (cudaMemGetInfo(&fr, &to) != cudaSuccess) return 0;
    return to;
}

extern "C" void *ink2_cuda_upload(const void *h, size_t n) {
    if (!g_ok || n == 0) return nullptr;
    void *d = nullptr;
    if (cudaMalloc(&d, n) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, h, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

extern "C" void ink2_cuda_free(void *d) {
    if (d) cudaFree(d);
}

/* ---------------- scratch arena helpers ---------------- */
static uint64_t g_ws_gen = 1;

static int grow_dev(void **p, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    cudaFree(*p);
    *p = nullptr;
    *cap = 0;
    size_t alloc_n = need + (need >> 2) + 4096;
    if (cudaMalloc(p, alloc_n) != cudaSuccess) {
        *p = nullptr;
        return -1;
    }
    *cap = alloc_n;
    g_ws_gen++;
    return 0;
}

static int grow_pinned(void **p, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    cudaFreeHost(*p);
    *p = nullptr;
    *cap = 0;
    size_t alloc_n = need + (need >> 2) + 4096;
    if (cudaMallocHost(p, alloc_n) != cudaSuccess) {
        *p = nullptr;
        return -1;
    }
    *cap = alloc_n;
    g_ws_gen++;
    return 0;
}

/* ---------------- common device helpers ---------------- */
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_all_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float ink2_sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float ink2_glu_scalar(float g, float u, float gc, float uc) {
    return tanhf(g / gc) * gc * ink2_sigmoid(g) * (tanhf(u / uc) * uc);
}

/* 8 bf16 values packed in uint4 dotted with 8 f32 values in two float4s */
__device__ __forceinline__ float dot8_bf16_f32(uint4 w, float4 x0, float4 x1) {
    const __nv_bfloat162 *wb = reinterpret_cast<const __nv_bfloat162 *>(&w);
    float2 f0 = __bfloat1622float2(wb[0]);
    float2 f1 = __bfloat1622float2(wb[1]);
    float2 f2 = __bfloat1622float2(wb[2]);
    float2 f3 = __bfloat1622float2(wb[3]);
    float s = f0.x * x0.x + f0.y * x0.y + f1.x * x0.z + f1.y * x0.w;
    s += f2.x * x1.x + f2.y * x1.y + f3.x * x1.z + f3.y * x1.w;
    return s;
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
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xs[d];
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
    if (g) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) os[d] = xs[d] * inv * g[d];
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) os[d] = xs[d] * inv;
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
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xs[d];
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
    for (int d = threadIdx.x; d < D; d += blockDim.x) os[d] = xs[d] * inv * gs[d];
}

/* Block AttnRes on GPU: supports up to 32 blocks + partial, nq in {1, 3, 4}.
 * Matches CPU attn_res: unorm(src_b, 1e-6) -> dot(q_j, nrm_b) * (1/sqrt(D))
 * -> softmax -> weighted sum of nrm_b. */
struct AttnResArgs {
    const float *srcs[32];
    float *outs[4];
};

__global__ void attn_res_kernel(AttnResArgs args, const float * __restrict__ qs,
                                int n, int nq, int D) {
    int s = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    __shared__ float sm_ss[32][8];
    __shared__ float sm_d[32][4][8];
    __shared__ float s_w[4][32];

    const float scale = rsqrtf((float)D);
    const int vec4 = ((D & 3) == 0);
    const int n4 = D >> 2;
    const float4 *q0v = reinterpret_cast<const float4 *>(qs);
    const float4 *q1v = reinterpret_cast<const float4 *>(qs + D);
    const float4 *q2v = reinterpret_cast<const float4 *>(qs + 2 * D);
    const float4 *q3v = reinterpret_cast<const float4 *>(qs + 3 * D);

    for (int b = 0; b < n; b++) {
        const float *src = args.srcs[b] + (size_t)s * D;
        float ss = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        if (vec4) {
            const float4 *sv = reinterpret_cast<const float4 *>(src);
            for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                float4 v = sv[i];
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                float4 a = q0v[i];
                d0 += a.x * v.x + a.y * v.y + a.z * v.z + a.w * v.w;
                if (nq > 1) { float4 a1 = q1v[i]; d1 += a1.x * v.x + a1.y * v.y + a1.z * v.z + a1.w * v.w; }
                if (nq > 2) { float4 a2 = q2v[i]; d2 += a2.x * v.x + a2.y * v.y + a2.z * v.z + a2.w * v.w; }
                if (nq > 3) { float4 a3 = q3v[i]; d3 += a3.x * v.x + a3.y * v.y + a3.z * v.z + a3.w * v.w; }
            }
        } else {
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float v = src[d];
                ss += v * v;
                d0 += qs[d] * v;
                if (nq > 1) d1 += qs[D + d] * v;
                if (nq > 2) d2 += qs[2 * D + d] * v;
                if (nq > 3) d3 += qs[3 * D + d] * v;
            }
        }
        ss = warp_sum(ss);
        d0 = warp_sum(d0);
        if (nq > 1) d1 = warp_sum(d1);
        if (nq > 2) d2 = warp_sum(d2);
        if (nq > 3) d3 = warp_sum(d3);
        if (!lane) {
            sm_ss[b][wid] = ss;
            sm_d[b][0][wid] = d0;
            if (nq > 1) sm_d[b][1][wid] = d1;
            if (nq > 2) sm_d[b][2][wid] = d2;
            if (nq > 3) sm_d[b][3][wid] = d3;
        }
    }
    __syncthreads();

    /* Thread 0..nq-1 reduce across warps & compute softmax weights (n <= 32, nw <= 8) */
    if (threadIdx.x < nq) {
        int j = threadIdx.x;
        float invs_b[32];
        float mx = -1e30f;
        for (int b = 0; b < n; b++) {
            float tss = 0.f, td = 0.f;
            for (int w = 0; w < nw; w++) {
                tss += sm_ss[b][w];
                td += sm_d[b][j][w];
            }
            float inv = rsqrtf(tss / (float)D + 1e-6f);
            invs_b[b] = inv;
            float lg = td * inv * scale;
            s_w[j][b] = lg;
            mx = fmaxf(mx, lg);
        }
        float sum = 0.f;
        for (int b = 0; b < n; b++) {
            float e = expf(s_w[j][b] - mx);
            s_w[j][b] = e;
            sum += e;
        }
        float invs = 1.f / sum;
        for (int b = 0; b < n; b++) s_w[j][b] = s_w[j][b] * invs * invs_b[b];
    }
    __syncthreads();

    if (vec4) {
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 o0 = {0.f, 0.f, 0.f, 0.f}, o1 = {0.f, 0.f, 0.f, 0.f};
            float4 o2 = {0.f, 0.f, 0.f, 0.f}, o3 = {0.f, 0.f, 0.f, 0.f};
            for (int b = 0; b < n; b++) {
                float4 v = reinterpret_cast<const float4 *>(args.srcs[b] + (size_t)s * D)[i];
                float w0 = s_w[0][b];
                o0.x += w0 * v.x; o0.y += w0 * v.y; o0.z += w0 * v.z; o0.w += w0 * v.w;
                if (nq > 1) { float w1 = s_w[1][b]; o1.x += w1 * v.x; o1.y += w1 * v.y; o1.z += w1 * v.z; o1.w += w1 * v.w; }
                if (nq > 2) { float w2 = s_w[2][b]; o2.x += w2 * v.x; o2.y += w2 * v.y; o2.z += w2 * v.z; o2.w += w2 * v.w; }
                if (nq > 3) { float w3 = s_w[3][b]; o3.x += w3 * v.x; o3.y += w3 * v.y; o3.z += w3 * v.z; o3.w += w3 * v.w; }
            }
            reinterpret_cast<float4 *>(args.outs[0] + (size_t)s * D)[i] = o0;
            if (nq > 1) reinterpret_cast<float4 *>(args.outs[1] + (size_t)s * D)[i] = o1;
            if (nq > 2) reinterpret_cast<float4 *>(args.outs[2] + (size_t)s * D)[i] = o2;
            if (nq > 3) reinterpret_cast<float4 *>(args.outs[3] + (size_t)s * D)[i] = o3;
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
            for (int b = 0; b < n; b++) {
                float v = args.srcs[b][(size_t)s * D + d];
                o0 += s_w[0][b] * v;
                if (nq > 1) o1 += s_w[1][b] * v;
                if (nq > 2) o2 += s_w[2][b] * v;
                if (nq > 3) o3 += s_w[3][b] * v;
            }
            args.outs[0][(size_t)s * D + d] = o0;
            if (nq > 1) args.outs[1][(size_t)s * D + d] = o1;
            if (nq > 2) args.outs[2][(size_t)s * D + d] = o2;
            if (nq > 3) args.outs[3][(size_t)s * D + d] = o3;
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

/* Fused S=1 loop_gate up-proj (fgt + gain) + blend in one launch (s_z + 2 rows/warp) */
__global__ void loop_up_blend_s1_kernel(float * __restrict__ out,
                                        const float * __restrict__ h,
                                        const float * __restrict__ msg,
                                        const float * __restrict__ z,
                                        const void * __restrict__ Wf, int f_bf16,
                                        const void * __restrict__ Wg, int g_bf16,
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
    if (f_bf16 && g_bf16) {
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
        for (int k = lane; k < r; k += 32) {
            float zk = zp[k];
            float vf0 = f_bf16 ? __bfloat162float(((const __nv_bfloat16 *)Wf)[(size_t)d0 * r + k])
                               : ((const float *)Wf)[(size_t)d0 * r + k];
            float vg0 = g_bf16 ? __bfloat162float(((const __nv_bfloat16 *)Wg)[(size_t)d0 * r + k])
                               : ((const float *)Wg)[(size_t)d0 * r + k];
            af0 += vf0 * zk; ag0 += vg0 * zk;
            if (has1) {
                float vf1 = f_bf16 ? __bfloat162float(((const __nv_bfloat16 *)Wf)[(size_t)d1 * r + k])
                                   : ((const float *)Wf)[(size_t)d1 * r + k];
                float vg1 = g_bf16 ? __bfloat162float(((const __nv_bfloat16 *)Wg)[(size_t)d1 * r + k])
                                   : ((const float *)Wg)[(size_t)d1 * r + k];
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
/* Small-O S=1 BF16 GEMV (O <= 256: router O=128, loop_gate down O=64): 1 row/block (4 warps) */
__global__ void gemv_bf16_smallo_s1_kernel(const __nv_bfloat16 * __restrict__ W,
                                           const float * __restrict__ x,
                                           float * __restrict__ y, int I, int O,
                                           float logit_cap) {
    int o = blockIdx.x;
    if (o >= O) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const __nv_bfloat16 *w = W + (size_t)o * I;
    float acc = 0.f;
    if ((I & 7) == 0) {
        int n8 = I >> 3;
        const uint4 *wv = reinterpret_cast<const uint4 *>(w);
        const float4 *xv = reinterpret_cast<const float4 *>(x);
        for (int i = tid; i < n8; i += blockDim.x) {
            acc += dot8_bf16_f32(wv[i], xv[i * 2], xv[i * 2 + 1]);
        }
    } else {
        for (int i = tid; i < I; i += blockDim.x) acc += __bfloat162float(w[i]) * x[i];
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

__global__ void gemv_bf16_vec_kernel(const __nv_bfloat16 * __restrict__ W,
                                     const float * __restrict__ x,
                                     float * __restrict__ y, int I, int O,
                                     float logit_cap) {
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int o0 = warp_id * 2;
    if (o0 >= O) return;
    int o1 = o0 + 1;
    int has1 = (o1 < O);
    const __nv_bfloat16 *w0 = W + (size_t)o0 * I;
    const __nv_bfloat16 *w1 = has1 ? (W + (size_t)o1 * I) : nullptr;
    float acc0 = 0.f, acc1 = 0.f;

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

__global__ void gemv_f32_smallo_s1_kernel(const float * __restrict__ W,
                                          const float * __restrict__ x,
                                          float * __restrict__ y, int I, int O,
                                          float logit_cap) {
    int o = blockIdx.x;
    if (o >= O) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float *w = W + (size_t)o * I;
    float acc = 0.f;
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

__global__ void gemv_f32_vec_kernel(const float * __restrict__ W,
                                    const float * __restrict__ x,
                                    float * __restrict__ y, int I, int O,
                                    float logit_cap) {
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int o0 = warp_id * 2;
    if (o0 >= O) return;
    int o1 = o0 + 1;
    int has1 = (o1 < O);
    const float *w0 = W + (size_t)o0 * I;
    const float *w1 = has1 ? (W + (size_t)o1 * I) : nullptr;
    float acc0 = 0.f, acc1 = 0.f;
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

/* Fused 6-projection attention S=1 kernel (q, k, v, r, ag, sink in ONE launch) */
struct Proj6 {
    const void *W[6];
    const float *x[6];
    float *y[6];
    int O[6];
    int is_bf16[6];
    int blk_off[7];
};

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

    if (P.is_bf16[p]) {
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

/* Small-S (2..8) multi-row warp GEMM: loads W once across up to 8 tokens */
__global__ void gemm_bf16_smalls_kernel(const __nv_bfloat16 * __restrict__ W,
                                        const float * __restrict__ x,
                                        float * __restrict__ y, int S, int I, int O) {
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= O) return;
    const __nv_bfloat16 *w = W + (size_t)o * I;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = lane * 2; i < I; i += 64) {
        if (i + 1 < I) {
            float2 wv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(w + i));
            for (int s = 0; s < S; s++) {
                const float *xs = x + (size_t)s * I + i;
                acc[s] += wv.x * xs[0] + wv.y * xs[1];
            }
        } else {
            float wv = __bfloat162float(w[i]);
            for (int s = 0; s < S; s++) acc[s] += wv * x[(size_t)s * I + i];
        }
    }
    for (int s = 0; s < S; s++) {
        float v = warp_sum(acc[s]);
        if (!lane) y[(size_t)s * O + o] = v;
    }
}

/* Shared-memory tiled FP32 GEMM (for F32 weights or INK2_F32_ACT=1 or < sm_80) */
__global__ void gemm_f32_tiled_kernel(const void * __restrict__ W, int is_bf16,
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
                if (is_bf16) wv = __bfloat162float(((const __nv_bfloat16 *)W)[(size_t)gn * I + gk]);
                else         wv = ((const float *)W)[(size_t)gn * I + gk];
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
#endif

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

/* Online-softmax multi-warp SDPA kernel:
 * grid = (H, S), block = 128 (4 warps). Works for any hd <= 256 and any context length.
 * Reads t < tb from KV cache, t >= tb from current chunk's k/v, computes learned
 * relative bias via smem_rl (when ext <= 2048) or direct dot, includes sink logit
 * and global log-length scaling tau, and applies sigmoid(gt) output gate. */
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

    float tau = 1.f;
    if (!local && log_floor > 0.0) {
        double en = (double)(qpos + 1) / log_floor;
        if (en > 1.0) tau = 1.f + log_alpha * (float)log(en);
    }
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

    /* Each lane holds up to 8 elements of q and output accumulator (supports hd <= 256).
     * When hd is a multiple of 4, pack 4 contiguous elements per lane (uint2/float4 loads). */
    const float *qv = q + (size_t)s * qdim + h * hd;
    float qr[8], orv[8];
    const int vec4 = ((hd & 3) == 0 && (hd >> 2) <= 64);
    const int R = vec4 ? ((hd + 127) >> 7) : ((hd + 31) >> 5);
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

    float mw = -1e30f;
    float lw = 0.f;

    const __nv_bfloat16 *Khb = KV_BF16 ? ((const __nv_bfloat16 *)K_cache + (size_t)g * stride * hd) : nullptr;
    const __nv_bfloat16 *Vhb = KV_BF16 ? ((const __nv_bfloat16 *)V_cache + (size_t)g * stride * hd) : nullptr;
    const __nv_bfloat16 *Kbb = KV_BF16 ? ((const __nv_bfloat16 *)k_cur + (size_t)g * hd) : nullptr;
    const __nv_bfloat16 *Vbb = KV_BF16 ? ((const __nv_bfloat16 *)v_cur + (size_t)g * hd) : nullptr;

    const float *Khf = !KV_BF16 ? ((const float *)K_cache + (size_t)g * stride * hd) : nullptr;
    const float *Vhf = !KV_BF16 ? ((const float *)V_cache + (size_t)g * stride * hd) : nullptr;
    const float *Kbf = !KV_BF16 ? ((const float *)k_cur + (size_t)g * hd) : nullptr;
    const float *Vbf = !KV_BF16 ? ((const float *)v_cur + (size_t)g * hd) : nullptr;

    for (int t = t0 + wid; t <= qpos; t += 4) {
        const int dist = qpos - t;
        float dp = 0.f;
        float vr[8];
        if (vec4) {
            if (KV_BF16) {
                const __nv_bfloat16 *kp = (t < tb)
                    ? (Khb + (size_t)(local ? (t % stride) : t) * hd)
                    : (Kbb + (size_t)(t - pos0) * kvdim);
                const __nv_bfloat16 *vp = (t < tb)
                    ? (Vhb + (size_t)(local ? (t % stride) : t) * hd)
                    : (Vbb + (size_t)(t - pos0) * kvdim);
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
                const float *kp = (t < tb)
                    ? (Khf + (size_t)(local ? (t % stride) : t) * hd)
                    : (Kbf + (size_t)(t - pos0) * kvdim);
                const float *vp = (t < tb)
                    ? (Vhf + (size_t)(local ? (t % stride) : t) * hd)
                    : (Vbf + (size_t)(t - pos0) * kvdim);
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
            if (KV_BF16) {
                const __nv_bfloat16 *kp = (t < tb)
                    ? (Khb + (size_t)(local ? (t % stride) : t) * hd)
                    : (Kbb + (size_t)(t - pos0) * kvdim);
                const __nv_bfloat16 *vp = (t < tb)
                    ? (Vhb + (size_t)(local ? (t % stride) : t) * hd)
                    : (Vbb + (size_t)(t - pos0) * kvdim);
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
                const float *kp = (t < tb)
                    ? (Khf + (size_t)(local ? (t % stride) : t) * hd)
                    : (Kbf + (size_t)(t - pos0) * kvdim);
                const float *vp = (t < tb)
                    ? (Vhf + (size_t)(local ? (t % stride) : t) * hd)
                    : (Vbf + (size_t)(t - pos0) * kvdim);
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
        dp = warp_all_sum(dp);

        float rel = 0.f;
        if (dist < ext) {
            if (use_srl) {
                rel = s_rl[dist];
            } else {
                for (int d = 0; d < dr; d++) rel += rv[d] * relp[(size_t)d * ext + dist];
            }
        }
        float lg = tau * (dp * scale + rel);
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

    /* Merge 4 warps + sink_h in shared memory */
    __shared__ float s_m[4], s_l[4], s_o[4][256];
    if (!lane) { s_m[wid] = mw; s_l[wid] = lw; }
    if (vec4) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            int d = (lane + r * 32) * 4;
            if (r < R && d < hd) {
                s_o[wid][d + 0] = orv[r * 4 + 0]; s_o[wid][d + 1] = orv[r * 4 + 1];
                s_o[wid][d + 2] = orv[r * 4 + 2]; s_o[wid][d + 3] = orv[r * 4 + 3];
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int d = lane + r * 32;
            if (r < R && d < hd) s_o[wid][d] = orv[r];
        }
    }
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

/* S=1 Split-K SDPA: grid = (H, INK2_SDPA_SPLITS), block = 128 (4 warps).
 * Reads pos0 from device scalar *d_pos so the entire decode pass can be captured in a CUDA Graph. */
static constexpr int INK2_SDPA_SPLITS = 8;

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
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 */
    const int lane = tid & 31;
    const int pos0 = *d_pos;
    const int t0 = (local && pos0 - window + 1 > 0) ? (pos0 - window + 1) : 0;
    const int n = pos0 - t0 + 1;
    const int chunk = (n + INK2_SDPA_SPLITS - 1) / INK2_SDPA_SPLITS;
    const int ts = t0 + sp * chunk;
    const int te = (ts + chunk < pos0 + 1) ? (ts + chunk) : (pos0 + 1);

    float *pout = part + (size_t)(h * INK2_SDPA_SPLITS + sp) * (hd + 2);
    if (ts >= te) {
        if (tid == 0) { pout[0] = -1e30f; pout[1] = 0.f; }
        return;
    }

    const int group = H / KV;
    const int g = h / group;
    float tau = 1.f;
    if (!local && log_floor > 0.0) {
        double en = (double)(pos0 + 1) / log_floor;
        if (en > 1.0) tau = 1.f + log_alpha * (float)log(en);
    }
    const float scale = rsqrtf((float)hd);

    __shared__ float s_rv[64];
    __shared__ float s_rl[512];
    const float *rv = rr + (size_t)h * dr;
    if (tid < dr && tid < 64) s_rv[tid] = rv[tid];
    __syncthreads();

    const int dist_lo = pos0 - (te - 1);
    const int dist_hi = (pos0 - ts < ext - 1) ? (pos0 - ts) : (ext - 1);
    const int n_rl = (dist_lo <= dist_hi) ? (dist_hi - dist_lo + 1) : 0;
    const int use_srl = (n_rl > 0 && n_rl <= 512 && dr <= 64);
    if (use_srl) {
        for (int i = tid; i < n_rl; i += 128) {
            int dist = dist_lo + i;
            float acc = 0.f;
            for (int d = 0; d < dr; d++) acc += s_rv[d] * relp[(size_t)d * ext + dist];
            s_rl[i] = acc;
        }
        __syncthreads();
    }

    const float *qv = q + (size_t)h * hd;
    float qr[8], orv[8];
    const int vec4 = ((hd & 3) == 0 && (hd >> 2) <= 64);
    const int R = vec4 ? ((hd + 127) >> 7) : ((hd + 31) >> 5);

    if (vec4) {
        /* 32 lanes x 4 floats = 128 floats per R-step (1 step for hd=128, 2 steps for hd=256!) */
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

    float mw = -1e30f;
    float lw = 0.f;

    const __nv_bfloat16 *Khb = KV_BF16 ? ((const __nv_bfloat16 *)K_cache + (size_t)g * stride * hd) : nullptr;
    const __nv_bfloat16 *Vhb = KV_BF16 ? ((const __nv_bfloat16 *)V_cache + (size_t)g * stride * hd) : nullptr;
    const __nv_bfloat16 *Kbb = KV_BF16 ? ((const __nv_bfloat16 *)k_cur + (size_t)g * hd) : nullptr;
    const __nv_bfloat16 *Vbb = KV_BF16 ? ((const __nv_bfloat16 *)v_cur + (size_t)g * hd) : nullptr;

    const float *Khf = !KV_BF16 ? ((const float *)K_cache + (size_t)g * stride * hd) : nullptr;
    const float *Vhf = !KV_BF16 ? ((const float *)V_cache + (size_t)g * stride * hd) : nullptr;
    const float *Kbf = !KV_BF16 ? ((const float *)k_cur + (size_t)g * hd) : nullptr;
    const float *Vbf = !KV_BF16 ? ((const float *)v_cur + (size_t)g * hd) : nullptr;

    for (int t = ts + wid; t < te; t += 4) {
        const int dist = pos0 - t;
        float dp = 0.f;
        float vr[8];
        if (vec4) {
            if (KV_BF16) {
                const __nv_bfloat16 *kp = (t < pos0) ? (Khb + (size_t)(local ? (t % stride) : t) * hd) : Kbb;
                const __nv_bfloat16 *vp = (t < pos0) ? (Vhb + (size_t)(local ? (t % stride) : t) * hd) : Vbb;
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
                const float *kp = (t < pos0) ? (Khf + (size_t)(local ? (t % stride) : t) * hd) : Kbf;
                const float *vp = (t < pos0) ? (Vhf + (size_t)(local ? (t % stride) : t) * hd) : Vbf;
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
            if (KV_BF16) {
                const __nv_bfloat16 *kp = (t < pos0) ? (Khb + (size_t)(local ? (t % stride) : t) * hd) : Kbb;
                const __nv_bfloat16 *vp = (t < pos0) ? (Vhb + (size_t)(local ? (t % stride) : t) * hd) : Vbb;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int d = lane + r * 32;
                    if (r < R && d < hd) { dp += qr[r] * __bfloat162float(kp[d]); vr[r] = __bfloat162float(vp[d]); }
                    else vr[r] = 0.f;
                }
            } else {
                const float *kp = (t < pos0) ? (Khf + (size_t)(local ? (t % stride) : t) * hd) : Kbf;
                const float *vp = (t < pos0) ? (Vhf + (size_t)(local ? (t % stride) : t) * hd) : Vbf;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int d = lane + r * 32;
                    if (r < R && d < hd) { dp += qr[r] * kp[d]; vr[r] = vp[d]; }
                    else vr[r] = 0.f;
                }
            }
        }
        dp = warp_all_sum(dp);

        /* Use coalesced precomputed s_rl when active; fallback to warp dot for huge splits */
        float rel = 0.f;
        if (dist < ext) {
            if (use_srl) {
                rel = s_rl[dist - dist_lo];
            } else {
                float rpart = 0.f;
                for (int d = lane; d < dr; d += 32) {
                    float rvd = (d < 64) ? s_rv[d] : rv[d];
                    rpart += rvd * relp[(size_t)d * ext + dist];
                }
                rel = warp_all_sum(rpart);
            }
        }
        float lg = tau * (dp * scale + rel);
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

    __shared__ float s_m[4], s_l[4], s_o[4][256];
    if (!lane) { s_m[wid] = mw; s_l[wid] = lw; }
    if (vec4) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            int d = (lane + r * 32) * 4;
            if (r < R && d < hd) {
                s_o[wid][d + 0] = orv[r * 4 + 0]; s_o[wid][d + 1] = orv[r * 4 + 1];
                s_o[wid][d + 2] = orv[r * 4 + 2]; s_o[wid][d + 3] = orv[r * 4 + 3];
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int d = lane + r * 32;
            if (r < R && d < hd) s_o[wid][d] = orv[r];
        }
    }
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
                                      int H, int hd) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    const float *base = part + (size_t)h * INK2_SDPA_SPLITS * (hd + 2);
    __shared__ float s_cw[INK2_SDPA_SPLITS];
    __shared__ float s_invd;
    if (tid == 0) {
        float sink_h = sk[h];
        float m_all = sink_h;
        for (int sp = 0; sp < INK2_SDPA_SPLITS; sp++) {
            float l = base[sp * (hd + 2) + 1];
            if (l > 0.f) m_all = fmaxf(m_all, base[sp * (hd + 2)]);
        }
        float den = expf(sink_h - m_all);
        for (int sp = 0; sp < INK2_SDPA_SPLITS; sp++) {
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
        #pragma unroll
        for (int sp = 0; sp < INK2_SDPA_SPLITS; sp++) {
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
                                          int * __restrict__ cur, int E) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < E; e++) {
            beg[e] = acc;
            cur[e] = acc;
            acc += cnt[e];
        }
    }
}

__global__ void build_scatter_idx_kernel(const int * __restrict__ sel, int * __restrict__ cur,
                                         int * __restrict__ grow, int * __restrict__ rowof,
                                         int S, int K) {
    /* Serial over T = S*K <= 4096 (single thread, deterministic order matching CPU!) */
    if (threadIdx.x != 0) return;
    int T = S * K;
    for (int i = 0; i < T; i++) {
        int e = sel[i];
        int pos = cur[e]++;
        grow[pos] = i / K;
        rowof[i] = pos;
    }
}

__global__ void gather_rows_f32_and_bf16_kernel(float * __restrict__ xg_f32,
                                                __nv_bfloat16 * __restrict__ xg_bf16,
                                                const float * __restrict__ x,
                                                const int * __restrict__ grow,
                                                int T, int D, int write_bf16) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * D;
    if (idx >= tot) return;
    int r = (int)(idx / D);
    int d = (int)(idx % D);
    float v = x[(size_t)grow[r] * D + d];
    if (xg_f32) xg_f32[idx] = v;
    if (write_bf16) xg_bf16[idx] = __float2bfloat16_rn(v);
}

/* ---------------- MoE S=1 fused kernels (ALL 5 expert formats, pure ALU + smem x) ---------------- */
__device__ __forceinline__ float dot_u32_q4(uint32_t w, float4 x0, float4 x1) {
    return x0.x * (float)((int)(w & 0xFu) - 8)
         + x0.y * (float)((int)((w >> 4) & 0xFu) - 8)
         + x0.z * (float)((int)((w >> 8) & 0xFu) - 8)
         + x0.w * (float)((int)((w >> 12) & 0xFu) - 8)
         + x1.x * (float)((int)((w >> 16) & 0xFu) - 8)
         + x1.y * (float)((int)((w >> 20) & 0xFu) - 8)
         + x1.z * (float)((int)((w >> 24) & 0xFu) - 8)
         + x1.w * (float)((int)((w >> 28) & 0xFu) - 8);
}

__device__ __forceinline__ float dot_u32_q4g64(uint32_t w, float4 xlo, float4 xhi) {
    return xlo.x * (float)((int)(w & 0xFu) - 8)
         + xhi.x * (float)((int)((w >> 4) & 0xFu) - 8)
         + xlo.y * (float)((int)((w >> 8) & 0xFu) - 8)
         + xhi.y * (float)((int)((w >> 12) & 0xFu) - 8)
         + xlo.z * (float)((int)((w >> 16) & 0xFu) - 8)
         + xhi.z * (float)((int)((w >> 20) & 0xFu) - 8)
         + xlo.w * (float)((int)((w >> 24) & 0xFu) - 8)
         + xhi.w * (float)((int)((w >> 28) & 0xFu) - 8);
}

__device__ __forceinline__ float dot_u32_fp4(uint32_t w, float4 x0, float4 x1) {
    return x0.x * dev_fp4(w & 0xFu)
         + x0.y * dev_fp4((w >> 4) & 0xFu)
         + x0.z * dev_fp4((w >> 8) & 0xFu)
         + x0.w * dev_fp4((w >> 12) & 0xFu)
         + x1.x * dev_fp4((w >> 16) & 0xFu)
         + x1.y * dev_fp4((w >> 20) & 0xFu)
         + x1.z * dev_fp4((w >> 24) & 0xFu)
         + x1.w * dev_fp4((w >> 28) & 0xFu);
}

__device__ __forceinline__ float dot_u32_fp4_shfl(uint32_t w, float4 x0, float4 x1, float lut) {
    return x0.x * __shfl_sync(0xffffffffu, lut, (int)(w & 0xFu))
         + x0.y * __shfl_sync(0xffffffffu, lut, (int)((w >> 4) & 0xFu))
         + x0.z * __shfl_sync(0xffffffffu, lut, (int)((w >> 8) & 0xFu))
         + x0.w * __shfl_sync(0xffffffffu, lut, (int)((w >> 12) & 0xFu))
         + x1.x * __shfl_sync(0xffffffffu, lut, (int)((w >> 16) & 0xFu))
         + x1.y * __shfl_sync(0xffffffffu, lut, (int)((w >> 20) & 0xFu))
         + x1.z * __shfl_sync(0xffffffffu, lut, (int)((w >> 24) & 0xFu))
         + x1.w * __shfl_sync(0xffffffffu, lut, (int)((w >> 28) & 0xFu));
}

__device__ __forceinline__ float dot_u32_e4m3(uint32_t w, float4 x0) {
    return x0.x * dev_e4m3(w & 0xFFu)
         + x0.y * dev_e4m3((w >> 8) & 0xFFu)
         + x0.z * dev_e4m3((w >> 16) & 0xFFu)
         + x0.w * dev_e4m3((w >> 24) & 0xFFu);
}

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
            /* 1 uint2 = 8 bytes = 16 weights = EXACTLY 1 NVFP4 block-16 scale; SHFL.IDX register LUT! */
            const float fp4_lut = dev_fp4((uint32_t)(lane & 15));
            const uint2 *wv = reinterpret_cast<const uint2 *>(w);
            int n8 = nb >> 3;
            const float4 z4 = {0.f, 0.f, 0.f, 0.f};
            for (int g0 = 0; g0 < n8; g0 += 32) {
                int g = g0 + lane;
                int ok = (g < n8);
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
                uint2 vg = wg[g], vu = wu[g];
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
                int g = g0 + lane;
                int ok = (g < n8);
                uint2 vg = ok ? wg[g] : make_uint2(0u, 0u);
                uint2 vu = ok ? wu[g] : make_uint2(0u, 0u);
                float4 x0 = z4, x1 = z4, x2 = z4, x3 = z4;
                float s_g = 0.f, s_u = 0.f;
                if (ok) {
                    const float4 *xv = reinterpret_cast<const float4 *>(x + (g << 4));
                    x0 = __ldg(xv); x1 = __ldg(xv + 1); x2 = __ldg(xv + 2); x3 = __ldg(xv + 3);
                    s_g = dev_e4m3(sg[g]);
                    s_u = dev_e4m3(su[g]);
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
                uint4 vg = wg[g], vu = wu[g];
                gv += (dot_u32_e4m3(vg.x, x0) + dot_u32_e4m3(vg.y, x1) + dot_u32_e4m3(vg.z, x2) + dot_u32_e4m3(vg.w, x3)) * dev_ue8m0(sg[g >> 1]);
                uv += (dot_u32_e4m3(vu.x, x0) + dot_u32_e4m3(vu.y, x1) + dot_u32_e4m3(vu.z, x2) + dot_u32_e4m3(vu.w, x3)) * dev_ue8m0(su[g >> 1]);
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

/* S=1 Launch 2: zero-smem, zero-barrier down GEMV + deterministic rank-order weighted reduce (L1/L2 __ldg glu) */
template<int FMT>
__global__ void moe_dn_reduce_s1_kernel(const void * __restrict__ Q_dn, const void * __restrict__ S_dn,
                                        const float * __restrict__ al_dn,
                                        const float * __restrict__ glu,
                                        const int * __restrict__ sel, const float * __restrict__ w,
                                        float * __restrict__ out,
                                        int K, int I, int D) {
    int d = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (d >= D) return;
    float sum = 0.f;
    for (int k = 0; k < K; k++) {
        int e = sel[k];
        float alpha = (FMT == INK2_XF_NVFP4) ? al_dn[e] : 1.f;
        float v = dot_expert_row<FMT>(Q_dn, S_dn, alpha, glu + (size_t)k * I, e, d, D, I, lane);
        if (!lane) sum += w[k] * v;
    }
    if (!lane) out[d] = sum;
}

/* ---------------- MoE S>1 grouped kernels (Tensor Core + warp fallback) ---------------- */
template<int FMT>
__global__ void moe_group_warp_kernel(const void * __restrict__ Q, const void * __restrict__ S_ptr,
                                      const float * __restrict__ al,
                                      const float * __restrict__ X, float * __restrict__ Y,
                                      const int * __restrict__ beg_arr, const int * __restrict__ cnt_arr,
                                      int Ic, int O) {
    int e = blockIdx.y;
    int n = cnt_arr[e];
    if (n == 0) return;
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (o >= O) return;
    int beg = beg_arr[e];
    float alpha = (FMT == INK2_XF_NVFP4) ? al[e] : 1.f;
    for (int j = 0; j < n; j++) {
        float v = dot_expert_row<FMT>(Q, S_ptr, alpha, X + (size_t)(beg + j) * Ic, e, o, O, Ic, lane);
        if (!lane) Y[(size_t)(beg + j) * O + o] = v;
    }
}

/* Grouped quantized -> BF16 WMMA Tensor Core GEMM (sm_80+, BM=64, BN=64, BK=32, 128 threads).
 * BM=64 lets ~90% of Inkling-2-Mini prefill experts finish in ONE pass over weights (avg n~46 <= 64).
 * Uses zero-serialization ALU decoders (dev_fp4/dev_e4m3/dev_ue8m0) and packed bf162 stores. */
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

    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    __shared__ union {
        struct {
            __nv_bfloat16 sA[BM][LD];
            __nv_bfloat16 sB[BN][LD];
        } ab;
        float sC[BM][BN];
    } smem;

    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;    /* 0..3 */
    const int wm = (wid >> 1) * 32; /* 0 or 32 */
    const int wn = (wid & 1) * 32;  /* 0 or 32 */
    const float alpha = (FMT == INK2_XF_NVFP4) ? al[e] : 1.f;
    const __nv_bfloat16 z_bf16 = __float2bfloat16_rn(0.f);

    const int b_row = tid >> 1;      /* 0..63 */
    const int b_half = tid & 1;      /* 0 or 1 (cols 0..15 or 16..31) */
    const int gn = n0 + b_row;
    const int aligned8 = ((Ic & 7) == 0);

    for (int m0 = 0; m0 < n; m0 += BM) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++)
                wmma::fill_fragment(acc[i][j], 0.f);

        for (int k0 = 0; k0 < Ic; k0 += BK) {
            /* Load sA[64][32]: 128 threads * 2 uint4s = 256 uint4s = 2048 bf16 */
            if (aligned8 && k0 + BK <= Ic) {
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    int q = tid + u * 128; /* 0..255 */
                    int ar = q >> 2;       /* 0..63 */
                    int ac = (q & 3) << 3; /* 0,8,16,24 */
                    uint4 va = (m0 + ar < n)
                        ? *reinterpret_cast<const uint4 *>(X + (size_t)(beg + m0 + ar) * Ic + k0 + ac)
                        : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(&smem.ab.sA[ar][ac]) = va;
                }
            } else {
                for (int u = 0; u < 16; u++) {
                    int idx = tid + u * 128;
                    int ar = idx >> 5, ac = idx & 31;
                    smem.ab.sA[ar][ac] = (m0 + ar < n && k0 + ac < Ic)
                        ? X[(size_t)(beg + m0 + ar) * Ic + k0 + ac] : z_bf16;
                }
            }

            /* Load & dequantize sB[64][32]: 128 threads * 16 weights = 2048 bf16 */
            __nv_bfloat16 *dst = &smem.ab.sB[b_row][b_half * 16];
            __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(dst);
            int kc = k0 + b_half * 16;
            if (gn < O && kc + 16 <= Ic) {
                if constexpr (FMT == INK2_XF_Q4) {
                    const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (kc >> 1);
                    float sc = ((const float *)S_ptr)[(size_t)e * O + gn];
                    uint2 v = *reinterpret_cast<const uint2 *>(w);
                    uint32_t ws[2] = { v.x, v.y };
                    #pragma unroll
                    for (int t = 0; t < 2; t++) {
                        uint32_t ww = ws[t];
                        dst2[t * 4 + 0] = __floats2bfloat162_rn((float)((int)(ww & 0xFu) - 8) * sc, (float)((int)((ww >> 4) & 0xFu) - 8) * sc);
                        dst2[t * 4 + 1] = __floats2bfloat162_rn((float)((int)((ww >> 8) & 0xFu) - 8) * sc, (float)((int)((ww >> 12) & 0xFu) - 8) * sc);
                        dst2[t * 4 + 2] = __floats2bfloat162_rn((float)((int)((ww >> 16) & 0xFu) - 8) * sc, (float)((int)((ww >> 20) & 0xFu) - 8) * sc);
                        dst2[t * 4 + 3] = __floats2bfloat162_rn((float)((int)((ww >> 24) & 0xFu) - 8) * sc, (float)((int)((ww >> 28) & 0xFu) - 8) * sc);
                    }
                } else if constexpr (FMT == INK2_XF_Q4G64) {
                    int blk = kc >> 6, off = kc & 63;
                    const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (blk << 5) + (off & 31);
                    float sc = ((const float *)S_ptr)[((size_t)e * O + gn) * (Ic >> 6) + blk];
                    uint4 v = *reinterpret_cast<const uint4 *>(w);
                    uint32_t ws[4] = { v.x, v.y, v.z, v.w };
                    if (off & 32) {
                        #pragma unroll
                        for (int t = 0; t < 4; t++) {
                            uint32_t ww = ws[t];
                            dst2[t * 2 + 0] = __floats2bfloat162_rn((float)((int)((ww >> 4) & 0xFu) - 8) * sc, (float)((int)((ww >> 12) & 0xFu) - 8) * sc);
                            dst2[t * 2 + 1] = __floats2bfloat162_rn((float)((int)((ww >> 20) & 0xFu) - 8) * sc, (float)((int)((ww >> 28) & 0xFu) - 8) * sc);
                        }
                    } else {
                        #pragma unroll
                        for (int t = 0; t < 4; t++) {
                            uint32_t ww = ws[t];
                            dst2[t * 2 + 0] = __floats2bfloat162_rn((float)((int)(ww & 0xFu) - 8) * sc, (float)((int)((ww >> 8) & 0xFu) - 8) * sc);
                            dst2[t * 2 + 1] = __floats2bfloat162_rn((float)((int)((ww >> 16) & 0xFu) - 8) * sc, (float)((int)((ww >> 24) & 0xFu) - 8) * sc);
                        }
                    }
                } else if constexpr (FMT == INK2_XF_NVFP4) {
                    const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O + gn) * (Ic >> 1) + (kc >> 1);
                    unsigned char s8 = ((const unsigned char *)S_ptr)[((size_t)e * O + gn) * (Ic >> 4) + (kc >> 4)];
                    float sc = dev_e4m3(s8) * alpha;
                    uint2 v = *reinterpret_cast<const uint2 *>(w);
                    uint32_t ws[2] = { v.x, v.y };
                    #pragma unroll
                    for (int t = 0; t < 2; t++) {
                        uint32_t ww = ws[t];
                        dst2[t * 4 + 0] = __floats2bfloat162_rn(dev_fp4(ww & 0xFu) * sc, dev_fp4((ww >> 4) & 0xFu) * sc);
                        dst2[t * 4 + 1] = __floats2bfloat162_rn(dev_fp4((ww >> 8) & 0xFu) * sc, dev_fp4((ww >> 12) & 0xFu) * sc);
                        dst2[t * 4 + 2] = __floats2bfloat162_rn(dev_fp4((ww >> 16) & 0xFu) * sc, dev_fp4((ww >> 20) & 0xFu) * sc);
                        dst2[t * 4 + 3] = __floats2bfloat162_rn(dev_fp4((ww >> 24) & 0xFu) * sc, dev_fp4((ww >> 28) & 0xFu) * sc);
                    }
                } else if constexpr (FMT == INK2_XF_MXFP8) {
                    const unsigned char *w = (const unsigned char *)Q + ((size_t)e * O + gn) * Ic + kc;
                    unsigned char s8 = ((const unsigned char *)S_ptr)[((size_t)e * O + gn) * (Ic >> 5) + (kc >> 5)];
                    float sc = dev_ue8m0(s8);
                    uint4 v = *reinterpret_cast<const uint4 *>(w);
                    uint32_t ws[4] = { v.x, v.y, v.z, v.w };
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
                #pragma unroll
                for (int j = 0; j < 16; j++) dst[j] = z_bf16;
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

        if (m0 + BM <= n && n0 + BN <= O) {
            #pragma unroll
            for (int i = 0; i < 2; i++)
                #pragma unroll
                for (int j = 0; j < 2; j++)
                    wmma::store_matrix_sync(Y + (size_t)(beg + m0 + wm + i * 16) * O + n0 + wn + j * 16,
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
                if (m0 + r < n && n0 + c < O) Y[(size_t)(beg + m0 + r) * O + n0 + c] = smem.sC[r][c];
            }
            __syncthreads();
        }
    }
#else
    (void)Q; (void)S_ptr; (void)al; (void)X; (void)Y; (void)beg_arr; (void)cnt_arr; (void)Ic; (void)O;
#endif
}

__global__ void ink2_glu_rows_kernel(const float * __restrict__ gu,
                                     float * __restrict__ glu_f32,
                                     __nv_bfloat16 * __restrict__ glu_bf16,
                                     int T, int I, float gc, float uc, int write_bf16) {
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

static void invalidate_dec_graph(void) {
    if (g_dec_exec) {
        cudaGraphExecDestroy(g_dec_exec);
        g_dec_exec = nullptr;
    }
    g_dec_gm = nullptr;
    g_dec_gs = nullptr;
    g_dec_sig = 0;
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
    if (reallocated && gs == g_dec_gs) invalidate_dec_graph();
    return 0;
}

extern "C" void ink2_cuda_state_free(Ink2CudaState *gs) {
    if (!gs) return;
    if (gs == g_dec_gs) invalidate_dec_graph();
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
    void *d_xg = nullptr, *d_xg_bf16 = nullptr, *d_gu = nullptr, *d_glu = nullptr, *d_glu_bf16 = nullptr, *d_slot = nullptr;
    void *d_logits = nullptr, *d_pos = nullptr, *d_sdpa_part = nullptr;
    void *h_emb = nullptr, *h_logits = nullptr, *h_moex = nullptr, *h_moeo = nullptr, *h_pos = nullptr;

    size_t c_x = 0, c_hq = 0, c_hk = 0, c_hv = 0, c_nq = 0, c_nk = 0, c_nv = 0, c_a = 0, c_res = 0;
    size_t c_pre = 0, c_xprev = 0, c_mbuf = 0, c_blocks = 0, c_prevb = 0;
    size_t c_q = 0, c_k = 0, c_v = 0, c_rr = 0, c_gt = 0, c_sk = 0, c_ctx = 0, c_conv = 0, c_dyn = 0;
    size_t c_kbf = 0, c_vbf = 0, c_xh = 0;
    size_t c_lghn = 0, c_lgz = 0, c_lgfv = 0, c_lggv = 0;
    size_t c_rlog = 0, c_sel = 0, c_w = 0, c_cnt = 0, c_beg = 0, c_cur = 0, c_grow = 0, c_rowof = 0;
    size_t c_xg = 0, c_xgbf = 0, c_gu = 0, c_glu = 0, c_glubf = 0, c_slot = 0, c_logits = 0;
    size_t c_pos = 0, c_sdpa_part = 0;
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
        grow_dev(&g_ws.d_lg_z, &g_ws.c_lgz, (size_t)S * r * sizeof(float)) ||
        grow_dev(&g_ws.d_lg_fv, &g_ws.c_lgfv, SD) ||
        grow_dev(&g_ws.d_lg_gv, &g_ws.c_lggv, SD) ||
        grow_dev(&g_ws.d_rlogits, &g_ws.c_rlog, (size_t)S * c->E * sizeof(float)) ||
        grow_dev(&g_ws.d_sel, &g_ws.c_sel, (size_t)T * sizeof(int)) ||
        grow_dev(&g_ws.d_w, &g_ws.c_w, (size_t)T * sizeof(float)) ||
        grow_dev(&g_ws.d_cnt, &g_ws.c_cnt, (size_t)c->E * sizeof(int)) ||
        grow_dev(&g_ws.d_beg, &g_ws.c_beg, (size_t)c->E * sizeof(int)) ||
        grow_dev(&g_ws.d_cur, &g_ws.c_cur, (size_t)c->E * sizeof(int)) ||
        grow_dev(&g_ws.d_grow, &g_ws.c_grow, (size_t)T * sizeof(int)) ||
        grow_dev(&g_ws.d_rowof, &g_ws.c_rowof, (size_t)T * sizeof(int)) ||
        grow_dev(&g_ws.d_glu, &g_ws.c_glu, (size_t)T * c->moe_I * sizeof(float)) ||
        grow_dev(&g_ws.d_pos, &g_ws.c_pos, sizeof(int)) ||
        grow_dev(&g_ws.d_sdpa_part, &g_ws.c_sdpa_part, (size_t)maxH * INK2_SDPA_SPLITS * (maxHD + 2) * sizeof(float)) ||
        grow_pinned(&g_ws.h_emb, &g_ws.ch_emb, SD) ||
        grow_pinned(&g_ws.h_pos, &g_ws.ch_pos, sizeof(int)) ||
        grow_pinned(&g_ws.h_moex, &g_ws.ch_moex, SD) ||
        grow_pinned(&g_ws.h_moeo, &g_ws.ch_moeo, SD))
        return -1;

    if (S > 1) {
        if (grow_dev(&g_ws.d_xg, &g_ws.c_xg, (size_t)T * c->D * sizeof(float)) ||
            grow_dev(&g_ws.d_xg_bf16, &g_ws.c_xgbf, (size_t)T * c->D * sizeof(uint16_t)) ||
            grow_dev(&g_ws.d_gu, &g_ws.c_gu, (size_t)T * 2 * c->moe_I * sizeof(float)) ||
            grow_dev(&g_ws.d_glu_bf16, &g_ws.c_glubf, (size_t)T * c->moe_I * sizeof(uint16_t)) ||
            grow_dev(&g_ws.d_slot, &g_ws.c_slot, (size_t)T * c->D * sizeof(float)))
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
        if (W.is_bf16) {
            if (O <= 256) {
                gemv_bf16_smallo_s1_kernel<<<(unsigned)O, 128, 0, g_st>>>((const __nv_bfloat16 *)W.d, x, y, I, O, logit_cap);
            } else {
                /* 8 warps/block, 2 rows/warp = 16 rows/block (reuses s_x across 16 rows) */
                gemv_bf16_vec_kernel<<<(unsigned)((O + 15) / 16), 256, 0, g_st>>>((const __nv_bfloat16 *)W.d, x, y, I, O, logit_cap);
            }
        } else {
            if (O <= 256) {
                gemv_f32_smallo_s1_kernel<<<(unsigned)O, 128, 0, g_st>>>((const float *)W.d, x, y, I, O, logit_cap);
            } else {
                gemv_f32_vec_kernel<<<(unsigned)((O + 7) / 8), 128, 0, g_st>>>((const float *)W.d, x, y, I, O, logit_cap);
            }
        }
        return;
    }
    if (W.is_bf16 && S <= 8) {
        int grid = (O + 3) / 4;
        gemm_bf16_smalls_kernel<<<grid, 128, 0, g_st>>>((const __nv_bfloat16 *)W.d, x, y, S, I, O);
    } else if (W.is_bf16 && !f32_act && g_sm_major >= 8) {
        const __nv_bfloat16 *xh = xh_preconv;
        if (!xh) {
            size_t n = (size_t)S * I;
            f32_to_bf16_kernel<<<(unsigned)((n + 1023) / 1024), 256, 0, g_st>>>(x, (__nv_bfloat16 *)g_ws.d_xh, n);
            xh = (const __nv_bfloat16 *)g_ws.d_xh;
        }
        dim3 grid((unsigned)((O + 63) / 64), (unsigned)((S + 63) / 64));
        gemm_bf16_tc_kernel<<<grid, 128, 0, g_st>>>((const __nv_bfloat16 *)W.d, xh, y, S, I, O);
    } else {
        dim3 grid((unsigned)((O + 31) / 32), (unsigned)((S + 31) / 32));
        gemm_f32_tiled_kernel<<<grid, dim3(16, 16), 0, g_st>>>(W.d, W.is_bf16, x, y, S, I, O);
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
    Ink2CudaWt Wp = { (void *)wp, 0 };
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
    unorm_concat_kernel<<<dim3((unsigned)S, 2), 256, 0, g_st>>>((float *)g_ws.d_lg_hn, h, msg, D, c->eps);
    launch_mmw((float *)g_ws.d_lg_z, (const float *)g_ws.d_lg_hn, W, S, 2 * D, r, f32_act, 0.f, nullptr);
    if (S == 1) {
        loop_up_blend_s1_kernel<<<(unsigned)((D + 15) / 16), 256, 0, g_st>>>(
            out, h, msg, (const float *)g_ws.d_lg_z, F.d, F.is_bf16, G.d, G.is_bf16, r, D);
    } else {
        launch_mmw((float *)g_ws.d_lg_fv, (const float *)g_ws.d_lg_z, F, S, r, D, f32_act, 0.f, nullptr);
        launch_mmw((float *)g_ws.d_lg_gv, (const float *)g_ws.d_lg_z, G, S, r, D, f32_act, 0.f, nullptr);
        size_t sd = (size_t)S * D;
        loop_blend_kernel<<<(unsigned)((sd + 255) / 256), 256, 0, g_st>>>(
            out, h, msg, (const float *)g_ws.d_lg_fv, (const float *)g_ws.d_lg_gv, sd);
    }
}

template<int FMT>
static void dispatch_moe_gpu_fmt(const Ink2CudaCfg *c, const Ink2CudaLayer *L,
                                 const float *d_x, float *d_out, int S, int f32_act,
                                 Ink2CudaProf *prof) {
    const int E = c->E, K = c->K, D = c->D, I = c->moe_I;
    double t0 = 0.0;
    if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }

    launch_mmw((float *)g_ws.d_rlogits, d_x, L->router, S, D, E, f32_act, 0.f, nullptr);
    if (S == 1) {
        route_topk_kernel<<<1, 128, 0, g_st>>>((const float *)g_ws.d_rlogits, L->rbias,
                                               (int *)g_ws.d_sel, (float *)g_ws.d_w, nullptr,
                                               1, E, K, c->route_scale);
        if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->moer += now - t0; t0 = now; }
        moe_gu_glu_s1_kernel<FMT><<<dim3((unsigned)((I + 3) / 4), (unsigned)K), 128, 0, g_st>>>(
            L->d_q_gu, L->d_s_gu, L->d_al_gu, d_x, (const int *)g_ws.d_sel,
            (float *)g_ws.d_glu, D, I, c->gate_cap, c->up_cap);
        moe_dn_reduce_s1_kernel<FMT><<<(unsigned)((D + 3) / 4), 128, 0, g_st>>>(
            L->d_q_dn, L->d_s_dn, L->d_al_dn, (const float *)g_ws.d_glu,
            (const int *)g_ws.d_sel, (const float *)g_ws.d_w, d_out, K, I, D);
        if (prof) { cudaStreamSynchronize(g_st); prof->moee += host_now_s() - t0; }
        return;
    }

    int T = S * K;
    cudaMemsetAsync(g_ws.d_cnt, 0, (size_t)E * sizeof(int), g_st);
    route_topk_kernel<<<S, 128, 0, g_st>>>((const float *)g_ws.d_rlogits, L->rbias,
                                           (int *)g_ws.d_sel, (float *)g_ws.d_w, (int *)g_ws.d_cnt,
                                           S, E, K, c->route_scale);
    prefix_sum_experts_kernel<<<1, 1, 0, g_st>>>((const int *)g_ws.d_cnt, (int *)g_ws.d_beg, (int *)g_ws.d_cur, E);
    build_scatter_idx_kernel<<<1, 1, 0, g_st>>>((const int *)g_ws.d_sel, (int *)g_ws.d_cur,
                                                (int *)g_ws.d_grow, (int *)g_ws.d_rowof, S, K);
    if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->moer += now - t0; t0 = now; }

    int use_tc = (!f32_act && g_sm_major >= 8 && S > 8 && (D % 32 == 0) && (I % 32 == 0));
    size_t tot_td = (size_t)T * D;
    gather_rows_f32_and_bf16_kernel<<<(unsigned)((tot_td + 255) / 256), 256, 0, g_st>>>(
        use_tc ? nullptr : (float *)g_ws.d_xg,
        use_tc ? (__nv_bfloat16 *)g_ws.d_xg_bf16 : nullptr,
        d_x, (const int *)g_ws.d_grow, T, D, use_tc);

    if (use_tc) {
        moe_group_tc_kernel<FMT><<<dim3((unsigned)((2 * I + 63) / 64), (unsigned)E), 128, 0, g_st>>>(
            L->d_q_gu, L->d_s_gu, L->d_al_gu, (const __nv_bfloat16 *)g_ws.d_xg_bf16,
            (float *)g_ws.d_gu, (const int *)g_ws.d_beg, (const int *)g_ws.d_cnt, D, 2 * I);
        size_t tot_ti = (size_t)T * I;
        ink2_glu_rows_kernel<<<(unsigned)((tot_ti + 255) / 256), 256, 0, g_st>>>(
            (const float *)g_ws.d_gu, nullptr, (__nv_bfloat16 *)g_ws.d_glu_bf16,
            T, I, c->gate_cap, c->up_cap, 1);
        moe_group_tc_kernel<FMT><<<dim3((unsigned)((D + 63) / 64), (unsigned)E), 128, 0, g_st>>>(
            L->d_q_dn, L->d_s_dn, L->d_al_dn, (const __nv_bfloat16 *)g_ws.d_glu_bf16,
            (float *)g_ws.d_slot, (const int *)g_ws.d_beg, (const int *)g_ws.d_cnt, I, D);
    } else {
        moe_group_warp_kernel<FMT><<<dim3((unsigned)((2 * I + 3) / 4), (unsigned)E), 128, 0, g_st>>>(
            L->d_q_gu, L->d_s_gu, L->d_al_gu, (const float *)g_ws.d_xg,
            (float *)g_ws.d_gu, (const int *)g_ws.d_beg, (const int *)g_ws.d_cnt, D, 2 * I);
        size_t tot_ti = (size_t)T * I;
        ink2_glu_rows_kernel<<<(unsigned)((tot_ti + 255) / 256), 256, 0, g_st>>>(
            (const float *)g_ws.d_gu, (float *)g_ws.d_glu, nullptr,
            T, I, c->gate_cap, c->up_cap, 0);
        moe_group_warp_kernel<FMT><<<dim3((unsigned)((D + 3) / 4), (unsigned)E), 128, 0, g_st>>>(
            L->d_q_dn, L->d_s_dn, L->d_al_dn, (const float *)g_ws.d_glu,
            (float *)g_ws.d_slot, (const int *)g_ws.d_beg, (const int *)g_ws.d_cnt, I, D);
    }
    size_t tot_sd = (size_t)S * D;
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

static void launch_attention(const Ink2CudaCfg *c, const Ink2CudaLayer *L, Ink2CudaLState *st, int li,
                             const float *d_xq, const float *d_xk, const float *d_xv,
                             int S, int pos0, float *d_out, int f32_act, Ink2CudaProf *prof) {
    const int D = c->D, H = cfg_l_heads(c, li), KV = cfg_l_kv(c, li), hd = cfg_l_hd(c, li), ext = cfg_l_ext(c, li);
    const int local = c->local[li], dr = c->d_rel, qdim = H * hd, kvdim = KV * hd;
    float *dq = (float *)g_ws.d_q, *dk = (float *)g_ws.d_k, *dv = (float *)g_ws.d_v;
    float *drr = (float *)g_ws.d_rr, *dgt = (float *)g_ws.d_gt, *dsk = (float *)g_ws.d_sk;
    float *dctx = (float *)g_ws.d_ctx;

    double t0 = 0.0;
    if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }

    if (S == 1) {
        Proj6 P;
        const Ink2CudaWt ws[6] = { L->q, L->k, L->v, L->r, L->ag, L->sink };
        const float *xs[6] = { d_xq, d_xk, d_xv, d_xq, d_xq, d_xq };
        float *ys[6] = { dq, dk, dv, drr, dgt, dsk };
        const int Os[6] = { qdim, kvdim, kvdim, H * dr, qdim, H };
        P.blk_off[0] = 0;
        for (int p = 0; p < 6; p++) {
            P.W[p] = ws[p].d;
            P.x[p] = xs[p];
            P.y[p] = ys[p];
            P.O[p] = Os[p];
            P.is_bf16[p] = ws[p].is_bf16;
            P.blk_off[p + 1] = P.blk_off[p] + (Os[p] + 15) / 16;
        }
        attn_proj6_s1_kernel<<<P.blk_off[6], 256, 0, g_st>>>(P, D);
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

    if (local) {
        launch_sconv_static(dk, S, kvdim, L->k_cw, st->d_cs[0], c->conv_k);
        launch_sconv_static(dv, S, kvdim, L->v_cw, st->d_cs[1], c->conv_k);
    } else {
        launch_sconv_dynamic(dk, d_xk, S, kvdim, hd, KV, L->k_st, L->k_wp, st->d_cs[0], c->conv_k, D, f32_act);
        launch_sconv_dynamic(dv, d_xv, S, kvdim, hd, KV, L->v_st, L->v_wp, st->d_cs[1], c->conv_k, D, f32_act);
    }
    if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->conv += now - t0; t0 = now; }

    attn_prep_kernel<<<dim3((unsigned)(H + KV), (unsigned)S), 32, 0, g_st>>>(
        dq, dk, dv, drr, (__nv_bfloat16 *)g_ws.d_k_bf16, (__nv_bfloat16 *)g_ws.d_v_bf16,
        L->q_clip, L->r_clip, S, H, KV, hd, dr, c->qk_clip, c->rel_clip, c->eps, st->kv_bf16);

    const int stride = st->cap;
    if (S == 1) {
        const int *d_pos = (const int *)g_ws.d_pos;
        float *d_part = (float *)g_ws.d_sdpa_part;
        if (st->kv_bf16) {
            sdpa_s1_splitk_kernel<1><<<dim3((unsigned)H, (unsigned)INK2_SDPA_SPLITS), 128, 0, g_st>>>(
                dq, g_ws.d_k_bf16, g_ws.d_v_bf16, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                H, KV, hd, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
            sdpa_s1_reduce_kernel<<<(unsigned)H, 128, 0, g_st>>>(d_part, dsk, dgt, dctx, H, hd);
            kv_commit_s1_kernel<1><<<(unsigned)((kvdim + 255) / 256), 256, 0, g_st>>>(
                st->d_K, st->d_V, g_ws.d_k_bf16, g_ws.d_v_bf16, d_pos, KV, hd, stride, local);
        } else {
            sdpa_s1_splitk_kernel<0><<<dim3((unsigned)H, (unsigned)INK2_SDPA_SPLITS), 128, 0, g_st>>>(
                dq, dk, dv, st->d_K, st->d_V,
                drr, L->relp, d_part, d_pos,
                H, KV, hd, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
            sdpa_s1_reduce_kernel<<<(unsigned)H, 128, 0, g_st>>>(d_part, dsk, dgt, dctx, H, hd);
            kv_commit_s1_kernel<0><<<(unsigned)((kvdim + 255) / 256), 256, 0, g_st>>>(
                st->d_K, st->d_V, dk, dv, d_pos, KV, hd, stride, local);
        }
    } else {
        const int s0 = (local && S > stride) ? (S - stride) : 0;
        size_t commit_n = (size_t)(S - s0) * kvdim;
        if (st->kv_bf16) {
            sdpa_kernel<1><<<dim3((unsigned)H, (unsigned)S), 128, 0, g_st>>>(
                dq, g_ws.d_k_bf16, g_ws.d_v_bf16, st->d_K, st->d_V,
                drr, L->relp, dsk, dgt, dctx,
                S, pos0, H, KV, hd, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
            kv_commit_kernel<1><<<(unsigned)((commit_n + 255) / 256), 256, 0, g_st>>>(
                st->d_K, st->d_V, g_ws.d_k_bf16, g_ws.d_v_bf16, s0, S, pos0, KV, hd, stride, local);
        } else {
            sdpa_kernel<0><<<dim3((unsigned)H, (unsigned)S), 128, 0, g_st>>>(
                dq, dk, dv, st->d_K, st->d_V,
                drr, L->relp, dsk, dgt, dctx,
                S, pos0, H, KV, hd, dr, ext, stride, local, c->window, c->log_floor, c->log_alpha);
            kv_commit_kernel<0><<<(unsigned)((commit_n + 255) / 256), 256, 0, g_st>>>(
                st->d_K, st->d_V, dk, dv, s0, S, pos0, KV, hd, stride, local);
        }
    }
    if (prof) { cudaStreamSynchronize(g_st); double now = host_now_s(); prof->sdpa += now - t0; t0 = now; }

    launch_mmw(d_out, dctx, L->o, S, qdim, D, f32_act, 0.f, nullptr);
    if (prof) { cudaStreamSynchronize(g_st); prof->aproj += host_now_s() - t0; }
}

static void launch_attn_res(const Ink2CudaCfg *c, const float *qs, int nq,
                            float *const *blocks, int B, const float *partial,
                            int S, float *const *outs) {
    AttnResArgs args;
    for (int b = 0; b < B; b++) args.srcs[b] = blocks[b];
    args.srcs[B] = partial;
    for (int j = 0; j < nq; j++) args.outs[j] = outs[j];
    attn_res_kernel<<<S, 256, 0, g_st>>>(args, qs, B + 1, nq, c->D);
}

static void run_layer_gpu(const Ink2CudaModel *gm, Ink2CudaState *gs, int i, int v,
                          float *d_x, int S, int pos0,
                          float **blocks, int *Bp, int maxb, float *const *msg,
                          int f32_act, ink2_cpu_moe_fn cpu_moe, void *cpu_ctx, Ink2CudaProf *prof) {
    const Ink2CudaCfg *c = &gm->c;
    const int D = c->D, blk = c->res_block;
    const size_t SD = (size_t)S * D;
    const Ink2CudaLayer *L = &gm->L[i];
    const int local = c->local[i];
    int B = *Bp;
    float *d_hq = (float *)g_ws.d_hq, *d_hk = (float *)g_ws.d_hk, *d_hv = (float *)g_ws.d_hv;
    float *d_nq = (float *)g_ws.d_nq, *d_nk = (float *)g_ws.d_nk, *d_nv = (float *)g_ws.d_nv;
    float *d_a = (float *)g_ws.d_a, *d_res = (float *)g_ws.d_res;

    double t0 = 0.0;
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
        launch_loop_gate(c, L->lg_down[1], L->lg_fgt[1], L->lg_gain[1], d_hk, ik, msg[1], S, f32_act);
        launch_loop_gate(c, L->lg_down[2], L->lg_fgt[2], L->lg_gain[2], d_hv, iv, msg[2], S, f32_act);
        launch_loop_gate(c, L->lg_down[0], L->lg_fgt[0], L->lg_gain[0], d_hq, iq, msg[0], S, f32_act);
        iq = d_hq; ik = d_hk; iv = d_hv;
        if (prof) { cudaStreamSynchronize(g_st); prof->lgate += host_now_s() - t0; }
    }

    if (local && !msg) {
        rmsnorm_kernel<<<S, 256, 0, g_st>>>(d_nq, iq, L->in_ln, D, c->eps);
        launch_attention(c, L, &gs->l[v], i, d_nq, d_nq, d_nq, S, pos0, d_a, f32_act, prof);
    } else {
        const float *gq = local ? L->in_ln : L->qin_ln;
        const float *gk = local ? L->in_ln : L->kin_ln;
        const float *gv = local ? L->in_ln : L->vin_ln;
        rmsnorm3_kernel<<<dim3((unsigned)S, 3), 256, 0, g_st>>>(d_nq, d_nk, d_nv, iq, ik, iv, gq, gk, gv, D, c->eps);
        launch_attention(c, L, &gs->l[v], i, d_nq, d_nk, d_nv, S, pos0, d_a, f32_act, prof);
    }

    if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
    launch_sconv_static(d_a, S, D, L->a_cw, gs->l[v].d_cs[2], c->conv_k);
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

    if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
    float *mo = d_hq;
    float *outs1[1] = { mo };
    launch_attn_res(c, L->mq, 1, blocks, B, d_res, S, outs1);
    if (prof) { cudaStreamSynchronize(g_st); prof->res += host_now_s() - t0; }

    if (msg) {
        if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
        launch_loop_gate(c, L->lg_down[3], L->lg_fgt[3], L->lg_gain[3], mo, mo, msg[3], S, f32_act);
        if (prof) { cudaStreamSynchronize(g_st); prof->lgate += host_now_s() - t0; }
    }

    rmsnorm_kernel<<<S, 256, 0, g_st>>>(d_nq, mo, L->post_ln, D, c->eps);
    launch_moe(c, L, i, d_nq, mo, S, f32_act, cpu_moe, cpu_ctx, prof);

    if (prof) { cudaStreamSynchronize(g_st); t0 = host_now_s(); }
    launch_sconv_static(mo, S, D, L->m_cw, gs->l[v].d_cs[3], c->conv_k);
    if (prof) { cudaStreamSynchronize(g_st); prof->conv += host_now_s() - t0; }

    add_vec_kernel<<<(unsigned)((SD + 255) / 256), 256, 0, g_st>>>(d_x, d_res, mo, SD);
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

static void enqueue_forward_body(const Ink2CudaModel *gm, Ink2CudaState *gs,
                                 int S, int pos0, int has_logits, int logits_all,
                                 int f32_act, ink2_cpu_moe_fn cpu_moe, void *cpu_ctx,
                                 Ink2CudaProf *prof, double *t_head0) {
    const Ink2CudaCfg *c = &gm->c;
    const int D = c->D, L = c->n_layers, blk = c->res_block, V = c->unpad_vocab;
    const size_t SD = (size_t)S * D;
    const int maxb = (L + blk - 1) / blk;

    cudaMemcpyAsync(g_ws.d_x, g_ws.h_emb, SD * sizeof(float), cudaMemcpyHostToDevice, g_st);
    if (S == 1)
        cudaMemcpyAsync(g_ws.d_pos, g_ws.h_pos, sizeof(int), cudaMemcpyHostToDevice, g_st);

    float *d_x = (float *)g_ws.d_x;
    float *blocks[32] = { nullptr };
    float *prevb[32] = { nullptr };
    int B = 0;

    const int loop = c->loop_p > 1;
    const int ls = loop ? c->loop_s : L;
    const int le = loop ? c->loop_e : L;

    for (int i = 0; i < ls; i++)
        run_layer_gpu(gm, gs, i, i, d_x, S, pos0, blocks, &B, maxb, nullptr, f32_act, cpu_moe, cpu_ctx, prof);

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
                              p > 0 ? mbuf : nullptr, f32_act, cpu_moe, cpu_ctx, prof);
            }
        }
    }

    for (int i = le; i < L; i++)
        run_layer_gpu(gm, gs, i, i, d_x, S, pos0, blocks, &B, maxb, nullptr, f32_act, cpu_moe, cpu_ctx, prof);

    if (has_logits) {
        float *outs1[1] = { (float *)g_ws.d_hq };
        launch_attn_res(c, gm->out_query, 1, blocks, B, d_x, S, outs1);
        if (prof && t_head0) { cudaStreamSynchronize(g_st); *t_head0 = host_now_s(); }
        if (logits_all) {
            rmsnorm_kernel<<<S, 256, 0, g_st>>>((float *)g_ws.d_nq, (const float *)g_ws.d_hq, gm->final_norm, D, c->eps);
            launch_mmw((float *)g_ws.d_logits, (const float *)g_ws.d_nq, gm->lm_head, S, D, V, f32_act, c->logit_cap, nullptr);
            size_t ln = (size_t)S * V * sizeof(float);
            cudaMemcpyAsync(g_ws.h_logits, g_ws.d_logits, ln, cudaMemcpyDeviceToHost, g_st);
        } else {
            rmsnorm_kernel<<<1, 256, 0, g_st>>>((float *)g_ws.d_nq, (const float *)g_ws.d_hq + (size_t)(S - 1) * D, gm->final_norm, D, c->eps);
            launch_mmw((float *)g_ws.d_logits, (const float *)g_ws.d_nq, gm->lm_head, 1, D, V, f32_act, c->logit_cap, nullptr);
            size_t ln = (size_t)V * sizeof(float);
            cudaMemcpyAsync(g_ws.h_logits, g_ws.d_logits, ln, cudaMemcpyDeviceToHost, g_st);
        }
    }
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

    static int no_graph = -1;
    if (no_graph < 0) no_graph = (getenv("INK2_NOGRAPH") && atoi(getenv("INK2_NOGRAPH")) != 0) ? 1 : 0;
    const int use_graph = (!no_graph && S == 1 && !prof && !logits_all && logits_host != nullptr
                           && gm->n_exp_gpu == L);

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
            if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
            if (pos0 + 1 > gs->len) gs->len = pos0 + 1;
            memcpy(logits_host, g_ws.h_logits, (size_t)V * sizeof(float));
            return 0;
        }
    }

    double t_head0 = 0.0;
    enqueue_forward_body(gm, gs, S, pos0, logits_host != nullptr, logits_all,
                         f32_act, cpu_moe, cpu_ctx, prof, &t_head0);

    if (pos0 + S > gs->len) gs->len = pos0 + S;
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    if (logits_host) {
        size_t ln = (size_t)(logits_all ? S : 1) * V * sizeof(float);
        memcpy(logits_host, g_ws.h_logits, ln);
        if (prof) prof->head += host_now_s() - t_head0;
    }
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
    Ink2CudaWt W = { dw, 1 };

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

    /* Test moe_group_tc_kernel vs CPU reference across all 5 expert formats (F32, Q4, Q4G64, NVFP4, MXFP8). */
    const int mE = 4, mIc = 128, mO = 128, mT = 37;
    int h_cnt[4] = { 13, 0, 17, 7 };
    int h_beg[4] = { 0, 13, 13, 30 };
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
    float *d_my = nullptr;
    cudaMalloc(&d_my, (size_t)mT * mO * sizeof(float));
    float *my_gpu = (float *)malloc((size_t)mT * mO * sizeof(float));
    float *my_ref = (float *)malloc((size_t)mT * mO * sizeof(float));

    auto check_moe = [&](const char *name, const float *Wref, auto launch_fn) -> int {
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
        fprintf(stderr, "[ink2_cuda_selftest] moe_group_tc %-6s max_err=%.2e\n", name, merr);
        return merr > 3e-2f ? -1 : 0;
    };

    float *w_ref = (float *)malloc((size_t)mE * mO * mIc * sizeof(float));
    int mfail = 0;
    /* 1. F32 */
    for (int i = 0; i < mE * mO * mIc; i++) w_ref[i] = rnd();
    void *dq = ink2_cuda_upload(w_ref, (size_t)mE * mO * mIc * sizeof(float));
    mfail |= check_moe("F32", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_F32><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 128, 0, g_st>>>(
            dq, nullptr, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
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
    mfail |= check_moe("Q4", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_Q4><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 128, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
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
    mfail |= check_moe("Q4G64", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_Q4G64><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 128, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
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
    mfail |= check_moe("NVFP4", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_NVFP4><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 128, 0, g_st>>>(
            dq, ds, (const float *)dal, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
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
    mfail |= check_moe("MXFP8", w_ref, [&]() {
        moe_group_tc_kernel<INK2_XF_MXFP8><<<dim3((unsigned)((mO + 63) / 64), (unsigned)mE), 128, 0, g_st>>>(
            dq, ds, nullptr, (const __nv_bfloat16 *)d_mxb, d_my, (const int *)d_beg, (const int *)d_cnt, mIc, mO);
    });
    cudaFree(dq); cudaFree(ds); free(q8); free(s8);
    cudaFree(d_mxb); cudaFree(d_beg); cudaFree(d_cnt); cudaFree(d_my);
    free(mx_f); free(mx_b); free(my_gpu); free(my_ref); free(w_ref);
    if (mfail) return -1;

    fprintf(stderr, "INK2_CUDA_SELFTEST PASS\n");
    return 0;
}
