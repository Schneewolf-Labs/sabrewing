/* cuda_common.cuh — shared pure-CUDA C++ primitives across backend_cuda_ink2.cu,
 * backend_cuda_ink.cu, and backend_cuda_laguna.cu.
 *
 * Zero external CUDA library dependencies: pure CUDA runtime + cuda_bf16.h. */
#ifndef CUDA_COMMON_CUH
#define CUDA_COMMON_CUH

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/* ---------------- host lifecycle & memory helpers ---------------- */
static inline double cuda_common_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int cuda_common_init(int dev, cudaStream_t *st, int *ok) {
    if (*ok) return 0;
    /* Spin-sync avoids OS yield wakeup latency across many small kernel launches. */
    cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    if (cudaStreamCreate(st) != cudaSuccess) return -1;
    void *probe = nullptr;
    if (cudaMalloc(&probe, 1 << 20) != cudaSuccess) return -1;
    cudaFree(probe);
    *ok = 1;
    return 0;
}

static inline size_t cuda_common_free_bytes(void) {
    size_t fr = 0, to = 0;
    if (cudaMemGetInfo(&fr, &to) != cudaSuccess) return 0;
    return fr;
}

static inline size_t cuda_common_total_bytes(void) {
    size_t fr = 0, to = 0;
    if (cudaMemGetInfo(&fr, &to) != cudaSuccess) return 0;
    return to;
}

static inline void *cuda_common_upload(const void *h, size_t n) {
    if (n == 0) return nullptr;
    void *d = nullptr;
    if (cudaMalloc(&d, n) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, h, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

static inline void cuda_common_free(void *d) {
    if (d) cudaFree(d);
}

static inline int cuda_common_grow_dev(void **p, size_t *cap, size_t need, uint64_t *gen_opt) {
    if (need <= *cap) return 0;
    cudaFree(*p);
    *p = nullptr;
    *cap = 0;
    size_t alloc_n = gen_opt ? (need + (need >> 2) + 4096) : (need * 2);
    if (cudaMalloc(p, alloc_n) != cudaSuccess) {
        *p = nullptr;
        return -1;
    }
    *cap = alloc_n;
    if (gen_opt) (*gen_opt)++;
    return 0;
}

static inline int cuda_common_grow_pinned(void **p, size_t *cap, size_t need, uint64_t *gen_opt) {
    if (need <= *cap) return 0;
    cudaFreeHost(*p);
    *p = nullptr;
    *cap = 0;
    size_t alloc_n = gen_opt ? (need + (need >> 2) + 4096) : (need * 2);
    if (cudaMallocHost(p, alloc_n) != cudaSuccess) {
        *p = nullptr;
        return -1;
    }
    *cap = alloc_n;
    if (gen_opt) (*gen_opt)++;
    return 0;
}

/* Paired device + pinned host staging buffers for per-op offload backends. */
struct CudaXYStage {
    float *dx, *dy, *hx, *hy;
    size_t xcap, ycap;
};

static inline int cuda_xy_ensure_x(CudaXYStage *s, size_t xn) {
    if (xn <= s->xcap) return 0;
    cudaFree(s->dx); cudaFreeHost(s->hx);
    if (cudaMalloc(&s->dx, xn * 2) != cudaSuccess ||
        cudaMallocHost(&s->hx, xn * 2) != cudaSuccess) {
        s->dx = s->hx = nullptr; s->xcap = 0; return -1;
    }
    s->xcap = xn * 2;
    return 0;
}

static inline int cuda_xy_ensure(CudaXYStage *s, size_t xn, size_t yn) {
    if (cuda_xy_ensure_x(s, xn) != 0) return -1;
    if (yn <= s->ycap) return 0;
    cudaFree(s->dy); cudaFreeHost(s->hy);
    if (cudaMalloc(&s->dy, yn * 2) != cudaSuccess ||
        cudaMallocHost(&s->hy, yn * 2) != cudaSuccess) {
        s->dy = s->hy = nullptr; s->ycap = 0; return -1;
    }
    s->ycap = yn * 2;
    return 0;
}

/* ---------------- host & device FP4/FP8 decoders ---------------- */
static inline float host_e4m3(uint8_t b) {
    float sign = (b & 0x80) ? -1.f : 1.f;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.f;
    if (exp == 0) return sign * ldexpf((float)mant, -9);
    return sign * ldexpf((float)(8 + mant), exp - 10);
}

static inline float host_ue8m0(uint8_t e) {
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

/* ---------------- warp reductions & vectorized dots ---------------- */
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_all_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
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

/* ---------------- shared warp GEMV & activation kernels ---------------- */
#ifdef CUDA_COMMON_WARP_KERNELS

/* Per-row packed int4 GEMM: low nibble = even col, high nibble = odd col, val = nib - 8. */
static __global__ void cuda_mm_q4_kernel(const unsigned char * __restrict__ P,
                                         const float * __restrict__ scale,
                                         const float * __restrict__ x,
                                         float * __restrict__ y, int I, int O) {
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int s = blockIdx.y;
    if (o >= O) return;
    const unsigned char *w = P + (size_t)o * (I >> 1);
    const float *xs = x + (size_t)s * I;
    int nb = I >> 1;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        unsigned char byte = w[b];
        acc += xs[2 * b]     * (float)((int)(byte & 0xF) - 8)
             + xs[2 * b + 1] * (float)((int)(byte >> 4)  - 8);
    }
    acc = warp_sum(acc);
    if (!lane) y[(size_t)s * O + o] = acc * scale[o];
}

/* Per-row signed int8 GEMM with per-row f32 scale. */
static __global__ void cuda_mm_q8_kernel(const signed char * __restrict__ W,
                                         const float * __restrict__ scale,
                                         const float * __restrict__ x,
                                         float * __restrict__ y, int I, int O) {
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int s = blockIdx.y;
    if (o >= O) return;
    const signed char *w = W + (size_t)o * I;
    const float *xs = x + (size_t)s * I;
    float acc = 0.f;
    for (int i = lane; i < I; i += 32) acc += xs[i] * (float)w[i];
    acc = warp_sum(acc);
    if (!lane) y[(size_t)s * O + o] = acc * scale[o];
}

/* SiLU-GLU gate: gg[i] = silu(g[i]) * g[I+i], using expf to match host siluf. */
static __global__ void cuda_silu_glu_kernel(const float * __restrict__ g,
                                            float * __restrict__ gg, int I) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;
    float a = g[i];
    gg[i] = (a / (1.f + expf(-a))) * g[I + i];
}

#endif /* CUDA_COMMON_WARP_KERNELS */
#endif /* CUDA_COMMON_CUH */
