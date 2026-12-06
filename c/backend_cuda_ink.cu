/* CUDA backend for inkling.c — see backend_cuda_ink.h for scope.
 * One warp per output row, both operands rounded to bf16, f32 accumulate:
 * the same numeric contract as the CPU vdpbf16ps path (matmul_h), so GPU
 * and CPU runs stay closely comparable. */
#define CUDA_COMMON_WARP_KERNELS
#include "cuda_common.cuh"
#include <stdio.h>
#include "backend_cuda_ink.h"

static cudaStream_t g_st;
static CudaXYStage g_xy = {};
static int g_ok = 0;

extern "C" int ink_cuda_init(int dev) { return cuda_common_init(dev, &g_st, &g_ok); }
extern "C" size_t ink_cuda_free_bytes(void) { return cuda_common_free_bytes(); }
extern "C" size_t ink_cuda_total_bytes(void) { return cuda_common_total_bytes(); }
extern "C" void *ink_cuda_upload(const void *h, size_t n) { return cuda_common_upload(h, n); }

/* 4 warps per block, one output row per warp; lanes stride the contraction
 * dim two bf16 at a time (4-byte coalesced loads of the weight row). */
__global__ void mm_bf16_kernel(const __nv_bfloat16 * __restrict__ W,
                               const float * __restrict__ x,
                               float * __restrict__ y, int I, int O) {
    int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int s = blockIdx.y;
    if (o >= O) return;
    const __nv_bfloat16 *w = W + (size_t)o * I;
    const float *xs = x + (size_t)s * I;
    float acc = 0.f;
    for (int i = lane * 2; i < I; i += 64) {
        __nv_bfloat162 wv = *(const __nv_bfloat162 *)(w + i);
        float xa = __bfloat162float(__float2bfloat16(xs[i]));
        float xb = __bfloat162float(__float2bfloat16(xs[i + 1]));
        acc += __bfloat162float(wv.x) * xa + __bfloat162float(wv.y) * xb;
    }
    acc = warp_sum(acc);
    if (!lane) y[(size_t)s * O + o] = acc;
}

extern "C" int ink_cuda_matmul_bf16(float *y, const float *x, const void *W, int S, int I, int O) {
    if (!g_ok || (I & 1)) return -1;
    size_t xn = (size_t)S * I * 4, yn = (size_t)S * O * 4;
    if (cuda_xy_ensure(&g_xy, xn, yn) != 0) return -1;
    memcpy(g_xy.hx, x, xn);
    cudaMemcpyAsync(g_xy.dx, g_xy.hx, xn, cudaMemcpyHostToDevice, g_st);
    mm_bf16_kernel<<<dim3((unsigned)((O + 3) / 4), (unsigned)S), 128, 0, g_st>>>(
        (const __nv_bfloat16 *)W, g_xy.dx, g_xy.dy, I, O);
    cudaMemcpyAsync(g_xy.hy, g_xy.dy, yn, cudaMemcpyDeviceToHost, g_st);
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    memcpy(y, g_xy.hy, yn);
    return 0;
}

extern "C" int ink_cuda_matmul_q8(float *y, const float *x, const void *q8,
                                  const void *scale, int S, int I, int O) {
    if (!g_ok) return -1;
    size_t xn = (size_t)S * I * 4, yn = (size_t)S * O * 4;
    if (cuda_xy_ensure(&g_xy, xn, yn) != 0) return -1;
    memcpy(g_xy.hx, x, xn);
    cudaMemcpyAsync(g_xy.dx, g_xy.hx, xn, cudaMemcpyHostToDevice, g_st);
    cuda_mm_q8_kernel<<<dim3((unsigned)((O + 3) / 4), (unsigned)S), 128, 0, g_st>>>(
        (const signed char *)q8, (const float *)scale, g_xy.dx, g_xy.dy, I, O);
    cudaMemcpyAsync(g_xy.hy, g_xy.dy, yn, cudaMemcpyDeviceToHost, g_st);
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    memcpy(y, g_xy.hy, yn);
    return 0;
}

extern "C" int ink_cuda_matmul_q4(float *y, const float *x, const void *packed,
                                  const void *scale, int S, int I, int O) {
    if (!g_ok || (I & 1)) return -1;
    size_t xn = (size_t)S * I * 4, yn = (size_t)S * O * 4;
    if (cuda_xy_ensure(&g_xy, xn, yn) != 0) return -1;
    memcpy(g_xy.hx, x, xn);
    cudaMemcpyAsync(g_xy.dx, g_xy.hx, xn, cudaMemcpyHostToDevice, g_st);
    cuda_mm_q4_kernel<<<dim3((unsigned)((O + 3) / 4), (unsigned)S), 128, 0, g_st>>>(
        (const unsigned char *)packed, (const float *)scale, g_xy.dx, g_xy.dy, I, O);
    cudaMemcpyAsync(g_xy.hy, g_xy.dy, yn, cudaMemcpyDeviceToHost, g_st);
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    memcpy(y, g_xy.hy, yn);
    return 0;
}

/* device scratch for the fused single-expert path (S=1 decode): gate+up[2I],
 * silu-glu[I], out[D]; x reuses g_xy.dx. Grown on demand. */
static float *e_dg = nullptr, *e_dgg = nullptr, *e_dout = nullptr, *e_hout = nullptr;
static int e_I = 0, e_D = 0;

/* Fused routed expert (int4, S=1): out[D] = W2 @ siluglu(W13 @ x), all on device. */
extern "C" int ink_cuda_expert_q4(float *out, const float *x,
                                  const void *p13, const void *s13,
                                  const void *p2, const void *s2, int I, int D) {
    if (!g_ok || (D & 1) || (I & 1)) return -1;
    size_t xn = (size_t)D * 4;
    if (cuda_xy_ensure_x(&g_xy, xn) != 0) return -1;
    if (I > e_I) {
        cudaFree(e_dg); cudaFree(e_dgg);
        if (cudaMalloc(&e_dg, (size_t)2 * I * 4) != cudaSuccess ||
            cudaMalloc(&e_dgg, (size_t)I * 4) != cudaSuccess) { e_dg = e_dgg = nullptr; e_I = 0; return -1; }
        e_I = I;
    }
    if (D > e_D) {
        cudaFree(e_dout); cudaFreeHost(e_hout);
        if (cudaMalloc(&e_dout, (size_t)D * 4) != cudaSuccess ||
            cudaMallocHost(&e_hout, (size_t)D * 4) != cudaSuccess) { e_dout = e_hout = nullptr; e_D = 0; return -1; }
        e_D = D;
    }
    memcpy(g_xy.hx, x, xn);
    cudaMemcpyAsync(g_xy.dx, g_xy.hx, xn, cudaMemcpyHostToDevice, g_st);
    cuda_mm_q4_kernel<<<dim3((unsigned)((2 * I + 3) / 4), 1), 128, 0, g_st>>>(
        (const unsigned char *)p13, (const float *)s13, g_xy.dx, e_dg, D, 2 * I);
    cuda_silu_glu_kernel<<<(unsigned)((I + 255) / 256), 256, 0, g_st>>>(e_dg, e_dgg, I);
    cuda_mm_q4_kernel<<<dim3((unsigned)((D + 3) / 4), 1), 128, 0, g_st>>>(
        (const unsigned char *)p2, (const float *)s2, e_dgg, e_dout, I, D);
    cudaMemcpyAsync(e_hout, e_dout, (size_t)D * 4, cudaMemcpyDeviceToHost, g_st);
    if (cudaStreamSynchronize(g_st) != cudaSuccess) return -1;
    memcpy(out, e_hout, (size_t)D * 4);
    return 0;
}
