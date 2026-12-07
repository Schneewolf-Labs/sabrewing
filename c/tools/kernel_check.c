/* kernel_check.c — validation harness for the shared quant kernels (moe_quant.h)
 * that the token-exact oracle can't reach (it runs f32 only). Generates random
 * weights, quantizes them to the int4 container, and checks each kernel path
 * against a double-precision dequant reference.
 *
 *   cc -O3 -march=native -fopenmp tools/kernel_check.c -o kernel_check && ./kernel_check
 *
 * Expectations: MOE_Q4_F32 exact=1 is bit-identical to the reference (both are the
 * double-accumulate dequant dot); MOE_Q4_F32 exact=0 (AVX-512 FMA) agrees to
 * float-noise (~1e-6 rel); MOE_Q4_IDOT (int8 activation quant) is deliberately
 * lossy but bounded (~1e-2 rel — activation quantization, not a bug). */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include "../moe_quant.h"
#include "../moe_matmul.h"
#include "../moe_sample.h"   /* sample_logits: head path vs exhaustive sort */
#include "../moe_attn.h"     /* sdpa_head: SIMD generation path vs the exact contract */

/* round f32 -> bf16 (round-to-nearest-even), as bf16 weights are stored */
static uint16_t f2bf16(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

/* quantize one row to int4 (nibble-8, per-row scale) — matches the converter's
 * quant_int4_rows (convert_laguna_int4.py). */
static void quant_row_i4(const float *w, int I, uint8_t *packed, float *scale) {
    float mx = 0; for (int i = 0; i < I; i++) { float a = fabsf(w[i]); if (a > mx) mx = a; }
    float s = mx / 7.f; if (s < 1e-12f) s = 1e-12f; *scale = s;
    for (int c = 0; c < I / 2; c++) {
        int lo = (int)lrintf(w[2 * c] / s);     if (lo < -8) lo = -8; if (lo > 7) lo = 7;
        int hi = (int)lrintf(w[2 * c + 1] / s); if (hi < -8) hi = -8; if (hi > 7) hi = 7;
        packed[c] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
    }
}

/* L2-relative error ||y-ref|| / ||ref|| — robust to near-zero outputs (unlike a
 * per-element max-rel, which explodes when an output happens to be ~0). This is
 * the right measure of whole-vector kernel fidelity. */
static int report(const char *name, const float *y, const float *ref, int O, double tol) {
    double num = 0, den = 0, md = 0; for (int o = 0; o < O; o++) {
        double d = (double)y[o] - ref[o]; num += d * d; den += (double)ref[o] * ref[o];
        if (fabs(d) > md) md = fabs(d);
    }
    double l2 = sqrt(num / (den + 1e-30));
    int ok = l2 < tol;
    printf("  %-22s max|abs|=%.3e  L2rel=%.3e  %s\n", name, md, l2, ok ? "OK" : "FAIL");
    return ok;
}


/* The batched (S>1) paths run a register-blocked core (moe_gemm_tiled) that
 * interleaves independent reductions; every row must stay BIT-identical to the S=1
 * kernel for every format. Odd O exercises the ragged last tile, odd S the 1..3-row
 * tails and the MOE_SCHUNK boundary, I%16 != 0 the scalar tail (f32/bf16 only — the
 * quantized formats need I%32 == 0). */
static int check_batched_bitexact(void) {
    int ok = 1;
    int Is[] = {96, 128, 1000, 3072}, Os[] = {1, 5, 258}, Ss[] = {2, 3, 4, 5, 7, 33, 70};
    for (size_t ii = 0; ii < 4; ii++) for (size_t oi = 0; oi < 3; oi++) {
        int I = Is[ii], O = Os[oi];
        float *W = malloc((size_t)O * I * 4), *sc = malloc((size_t)O * 4);
        float *sc64 = malloc((size_t)O * (I / 64 + 1) * 4);
        uint16_t *Wb = malloc((size_t)O * I * 2);
        uint8_t *pk = malloc((size_t)O * I / 2), *es = malloc((size_t)O * I / 32 + 1);
        uint8_t *nvsc = malloc((size_t)O * (I / 16 + 1)), *fp8w = malloc((size_t)O * I);
        for (int64_t i = 0; i < (int64_t)O * I; i++) {
            W[i] = rand() / (float)RAND_MAX - .5f; Wb[i] = f2bf16(W[i]);
            uint8_t b = rand() & 0xFF; if ((b & 0x7F) == 0x7F) b = 0x38; fp8w[i] = b;
        }
        for (int64_t i = 0; i < (int64_t)O * I / 2; i++) pk[i] = rand() & 0xFF;
        for (int64_t i = 0; i < (int64_t)O * I / 32; i++) es[i] = 118 + rand() % 10;
        for (int64_t i = 0; i < (int64_t)O * (I / 16); i++) nvsc[i] = (uint8_t)(0x20 + rand() % 0x30);
        for (int64_t i = 0; i < (int64_t)O * (I / 64); i++) sc64[i] = 0.01f + rand() / (float)RAND_MAX * 0.03f;
        for (int o = 0; o < O; o++) sc[o] = 0.01f + rand() / (float)RAND_MAX * 0.03f;
        for (size_t si = 0; si < sizeof(Ss) / sizeof(Ss[0]); si++) {
            int S = Ss[si];
            float *x = malloc((size_t)S * I * 4), *yb = malloc((size_t)S * O * 4), *y1 = malloc((size_t)O * 4);
            for (int64_t i = 0; i < (int64_t)S * I; i++) x[i] = rand() / (float)RAND_MAX * 2.f - 1.f;
            for (int f = 0; f < 8; f++) {
                if (f >= 2 && I % 32) continue;
                if (f == 4 && I % 64) continue;
                if (f == 0) matmul_f32(yb, x, W, S, I, O, 0);
                if (f == 1) matmul_bf16_k(yb, x, Wb, S, I, O, 0, 0);
                if (f == 2) matmul_q4_kb(yb, x, pk, sc, S, I, O, MOE_Q4_F32, 0);
                if (f == 3) matmul_fp4_kb(yb, x, pk, es, S, I, O, 0);
                if (f == 4) matmul_q4g64_kb(yb, x, pk, sc64, S, I, O, MOE_Q4_F32, 0);
                if (f == 5) matmul_nvfp4_kb(yb, x, pk, nvsc, 0.0037f, S, I, O, 0);
                if (f == 6) matmul_mxfp8_kb(yb, x, fp8w, es, S, I, O, 0);
                if (f == 7) matmul_bf16_k(yb, x, Wb, S, I, O, 1, 0);
                int bad = 0;
                for (int s = 0; s < S && !bad; s++) {
                    const float *xs = x + (size_t)s * I;
                    if (f == 0) matmul_f32(y1, xs, W, 1, I, O, 0);
                    if (f == 1) matmul_bf16_k(y1, xs, Wb, 1, I, O, 0, 0);
                    if (f == 2) matmul_q4_k(y1, xs, pk, sc, I, O, MOE_Q4_F32, 0);
                    if (f == 3) matmul_fp4_k(y1, xs, pk, es, I, O, 0);
                    if (f == 4) matmul_q4g64_k(y1, xs, pk, sc64, I, O, MOE_Q4_F32, 0);
                    if (f == 5) matmul_nvfp4_k(y1, xs, pk, nvsc, 0.0037f, I, O, 0);
                    if (f == 6) matmul_mxfp8_k(y1, xs, fp8w, es, I, O, 0);
                    if (f == 7) matmul_bf16_k(y1, xs, Wb, 1, I, O, 1, 0);
                    if (memcmp(y1, yb + (size_t)s * O, (size_t)O * 4)) bad = 1;
                }
                if (bad) {
                    static const char *nm[] = {"f32", "bf16", "q4", "fp4", "q4g64", "nvfp4", "mxfp8", "bf16_rx1"};
                    printf("  FAIL: batched %s I=%d O=%d S=%d differs from S=1\n", nm[f], I, O, S);
                    ok = 0;
                }
            }
#if defined(MOE_HAS_BF16)
            if (I % 64 == 0 && S == 7 && O == 258) {
                uint16_t *xh = malloc((size_t)S * I * 2), *wb = malloc((size_t)MOE_TO * I * 2);
                float *yr = malloc((size_t)S * O * 4);
                moe_f32_to_bf16_rows(xh, x, S, I);
                moe_nvfp4_aux nvaux = { nvsc, 0.0037f };
                for (int q = 0; q < 4; q++) {
                    if (q == 0) { matmul_q4_kb(yr, x, pk, sc, S, I, O, MOE_Q4_F32, 0); moe_gemm_bf16_tiled_st(yb, xh, S, I, O, pk, moe_deq_q4_bf16, NULL, sc, wb); }
                    if (q == 1) { matmul_q4g64_kb(yr, x, pk, sc64, S, I, O, MOE_Q4_F32, 0); moe_gemm_bf16_tiled_st(yb, xh, S, I, O, pk, moe_deq_q4g64_bf16, sc64, NULL, wb); }
                    if (q == 2) { matmul_nvfp4_kb(yr, x, pk, nvsc, 0.0037f, S, I, O, 0); moe_gemm_bf16_tiled_st(yb, xh, S, I, O, pk, moe_deq_nvfp4_bf16, &nvaux, NULL, wb); }
                    if (q == 3) { matmul_mxfp8_kb(yr, x, fp8w, es, S, I, O, 0); moe_gemm_bf16_tiled_st(yb, xh, S, I, O, fp8w, moe_deq_mxfp8_bf16, es, NULL, wb); }
                    double num = 0, den = 0;
                    for (int64_t j = 0; j < (int64_t)S * O; j++) { double d = (double)yb[j] - yr[j]; num += d * d; den += (double)yr[j] * yr[j]; }
                    if (sqrt(num / (den + 1e-30)) >= 5e-3) {
                        static const char *qnm[] = {"q4_bf16", "q4g64_bf16", "nvfp4_bf16", "mxfp8_bf16"};
                        printf("  FAIL: %s I=%d O=%d S=%d L2rel=%.3e\n", qnm[q], I, O, S, sqrt(num / (den + 1e-30)));
                        ok = 0;
                    }
                }
                free(xh); free(wb); free(yr);
            }
#endif
#if defined(MOE_HAS_VNNI)
            if (I % MOE_VNNI_KALIGN == 0 && S == 7 && O == 258) {
                int8_t *xi = malloc((size_t)S * I);
                float *xsc = malloc((size_t)S * 4), *yr = malloc((size_t)S * O * 4);
                int32_t *xsum = malloc((size_t)S * 4);
                uint8_t *wu = malloc((size_t)MOE_TO * I);
                moe_quant_x_i8_rows(xi, xsc, xsum, x, S, I);
                for (int s = 0; s < S; s++) {
                    int32_t ref_sum = 0;
                    const float inv = 1.f / xsc[s];
                    for (int k = 0; k < I; k++) {
                        int q = (int)lrintf(x[(size_t)s * I + k] * inv);
                        if (q < -127) q = -127; else if (q > 127) q = 127;
                        if (xi[(size_t)s * I + k] != (int8_t)q) {
                            printf("  FAIL: q4_vnni quant mismatch I=%d s=%d k=%d got=%d exp=%d\n",
                                   I, s, k, (int)xi[(size_t)s * I + k], q);
                            ok = 0; break;
                        }
                        ref_sum += q;
                    }
                    if (ref_sum != xsum[s]) {
                        printf("  FAIL: q4_vnni xsum mismatch I=%d s=%d got=%d exp=%d\n", I, s, xsum[s], ref_sum);
                        ok = 0;
                    }
                }
                matmul_q4_kb(yr, x, pk, sc, S, I, O, MOE_Q4_F32, 0);
                moe_gemm_vnni_q4_tiled_st(yb, xi, xsc, xsum, S, I, O, pk, sc, wu);
                double num = 0, den = 0;
                for (int64_t j = 0; j < (int64_t)S * O; j++) { double d = (double)yb[j] - yr[j]; num += d * d; den += (double)yr[j] * yr[j]; }
                if (sqrt(num / (den + 1e-30)) >= 3e-2) {
                    printf("  FAIL: q4_vnni I=%d O=%d S=%d L2rel=%.3e\n", I, O, S, sqrt(num / (den + 1e-30)));
                    ok = 0;
                }
                for (int s = 0; s < S; s++) {
                    moe_gemm_vnni_q4_tiled_st(y1, xi + (size_t)s * I, xsc + s, xsum + s, 1, I, O, pk, sc, wu);
                    if (memcmp(y1, yb + (size_t)s * O, (size_t)O * 4)) {
                        printf("  FAIL: q4_vnni I=%d O=%d S=%d row %d differs from S=1\n", I, O, S, s);
                        ok = 0;
                        break;
                    }
                }
#if !defined(MOE_HAS_BF16) && !defined(MOE_USE_AVX512)
                {
                    float *wf = malloc((size_t)MOE_TO * I * 4);
                    moe_nvfp4_aux nvaux = { nvsc, 0.0037f };
                    /* verify moe_quant_w_u8_rows exact parity against scalar reference */
                    float wsc[MOE_TO];
                    moe_quant_w_u8_rows(wu, wsc, W, MOE_TO, I);
                    for (int r = 0; r < MOE_TO; r++) {
                        const float inv = 1.f / wsc[r];
                        for (int k = 0; k < I; k++) {
                            int q = (int)lrintf(W[(size_t)r * I + k] * inv);
                            if (q < -127) q = -127; else if (q > 127) q = 127;
                            if (wu[(size_t)r * I + k] != (uint8_t)(q + 128)) {
                                printf("  FAIL: vnni_w quant mismatch I=%d r=%d k=%d got=%u exp=%d\n",
                                       I, r, k, (unsigned)wu[(size_t)r * I + k], q + 128);
                                ok = 0; break;
                            }
                        }
                    }
                    static const char *vnm[] = {"f32_vnni", "q4g64_vnni", "nvfp4_vnni", "mxfp8_vnni"};
                    for (int q = 0; q < 4; q++) {
                        if (q == 1 && (I % 64 != 0)) continue;
                        if (q == 0) { matmul_f32(yr, x, W, S, I, O, 0); moe_gemm_vnni_f32w_tiled_st(yb, xi, xsc, xsum, S, I, O, W, NULL, NULL, wf, wu); }
                        if (q == 1) { matmul_q4g64_kb(yr, x, pk, sc64, S, I, O, MOE_Q4_F32, 0); moe_gemm_vnni_f32w_tiled_st(yb, xi, xsc, xsum, S, I, O, pk, moe_deq_q4g64, sc64, wf, wu); }
                        if (q == 2) { matmul_nvfp4_kb(yr, x, pk, nvsc, 0.0037f, S, I, O, 0); moe_gemm_vnni_f32w_tiled_st(yb, xi, xsc, xsum, S, I, O, pk, moe_deq_nvfp4, &nvaux, wf, wu); }
                        if (q == 3) { matmul_mxfp8_kb(yr, x, fp8w, es, S, I, O, 0); moe_gemm_vnni_f32w_tiled_st(yb, xi, xsc, xsum, S, I, O, fp8w, moe_deq_mxfp8, es, wf, wu); }
                        double vn = 0, vd = 0;
                        for (int64_t j = 0; j < (int64_t)S * O; j++) { double d = (double)yb[j] - yr[j]; vn += d * d; vd += (double)yr[j] * yr[j]; }
                        if (sqrt(vn / (vd + 1e-30)) >= 3e-2) {
                            printf("  FAIL: %s I=%d O=%d S=%d L2rel=%.3e\n", vnm[q], I, O, S, sqrt(vn / (vd + 1e-30)));
                            ok = 0;
                        }
                        for (int s = 0; s < S; s++) {
                            if (q == 0) moe_gemm_vnni_f32w_tiled_st(y1, xi + (size_t)s * I, xsc + s, xsum + s, 1, I, O, W, NULL, NULL, wf, wu);
                            if (q == 1) moe_gemm_vnni_f32w_tiled_st(y1, xi + (size_t)s * I, xsc + s, xsum + s, 1, I, O, pk, moe_deq_q4g64, sc64, wf, wu);
                            if (q == 2) moe_gemm_vnni_f32w_tiled_st(y1, xi + (size_t)s * I, xsc + s, xsum + s, 1, I, O, pk, moe_deq_nvfp4, &nvaux, wf, wu);
                            if (q == 3) moe_gemm_vnni_f32w_tiled_st(y1, xi + (size_t)s * I, xsc + s, xsum + s, 1, I, O, fp8w, moe_deq_mxfp8, es, wf, wu);
                            if (memcmp(y1, yb + (size_t)s * O, (size_t)O * 4)) {
                                printf("  FAIL: %s I=%d O=%d S=%d row %d differs from S=1\n", vnm[q], I, O, S, s);
                                ok = 0; break;
                            }
                        }
                    }
                    free(wf);
                }
#endif
                free(xi); free(xsc); free(xsum); free(wu); free(yr);
            }
#endif
            free(x); free(yb); free(y1);
        }
        free(W); free(sc); free(sc64); free(Wb); free(pk); free(es); free(nvsc); free(fp8w);
    }
    printf("  f32/bf16/bf16_rx1/q4/fp4/q4g64/nvfp4/mxfp8 batched vs S=1 over I{96,128,1000,3072} O{1,5,258} S{2..70}: %s\n",
           ok ? "bit-identical OK" : "FAIL");
    return ok;
}

/* sdpa_group_split must agree with sdpa_group for every chunk count: the merge is exact
 * algebra, so only float reassociation should differ. nchunk=1 must be BIT-identical
 * (it delegates), and a chunk count that does not divide the window evenly is the case
 * where an off-by-one in the last chunk would hide. */
static int check_sdpa_split(void) {
    const int hd = 128, nq = 8, n = 501;      /* 501: prime-ish, divides evenly by nothing */
    float *K = malloc((size_t)n * nq * hd * 4), *V = malloc((size_t)n * nq * hd * 4);
    float *q = malloc((size_t)nq * hd * 4);
    float *ref = malloc((size_t)nq * hd * 4), *got = malloc((size_t)nq * hd * 4);
    unsigned r = 7;
#define RR (((r = r * 1664525u + 1013904223u) >> 8) * (1.f / 8388608.f) - 1.f)
    int kvs = hd;                              /* one KV head, contiguous */
    for (long i = 0; i < (long)n * hd; i++) { K[i] = RR; V[i] = RR; }
    for (int i = 0; i < nq * hd; i++) q[i] = RR;
#undef RR
    float scale = 1.f / sqrtf((float)hd);
    sdpa_group(q, hd, K, V, kvs, hd, 0, n - 1, scale, 1.f, ref, hd, nq, 0);
    int ok = 1;
    int chunks[] = {1, 2, 3, 5, 8, 12, 17, 64};
    for (unsigned c = 0; c < sizeof(chunks) / sizeof(chunks[0]); c++) {
        sdpa_group_split(q, hd, K, V, kvs, hd, 0, n - 1, scale, 1.f, got, hd, nq, 0,
                         chunks[c], NULL);
        double md = 0, den = 0;
        for (int i = 0; i < nq * hd; i++) {
            double d = fabs((double)got[i] - ref[i]);
            if (d > md) md = d;
            if (fabs(ref[i]) > den) den = fabs(ref[i]);
        }
        int exact = (chunks[c] == 1) ? (memcmp(got, ref, (size_t)nq * hd * 4) == 0) : 1;
        int pass = (md / (den + 1e-30) < 1e-5) && exact;
        ok &= pass;
        printf("  sdpa_group_split nchunk=%-3d max|abs|=%.3e %s%s\n", chunks[c], md,
               pass ? "OK" : "FAIL", chunks[c] == 1 ? (exact ? " (bit-identical)" : " (NOT bit-identical)") : "");
    }
    free(K); free(V); free(q); free(ref); free(got);
    return ok;
}

int main(void) {
    srand(1234);
    int I = 2048, O = 1024;
    float *W = malloc((size_t)O * I * 4), *x = malloc((size_t)I * 4);
    uint8_t *packed = malloc((size_t)O * (I / 2)); float *scale = malloc((size_t)O * 4);
    float *yref = malloc((size_t)O * 4), *yf = malloc((size_t)O * 4);
    float *yi = malloc((size_t)O * 4), *ye = malloc((size_t)O * 4);
    for (int i = 0; i < I; i++) x[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
    for (int o = 0; o < O; o++) {
        for (int i = 0; i < I; i++) W[(size_t)o * I + i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
        quant_row_i4(W + (size_t)o * I, I, packed + (size_t)o * (I / 2), scale + o);
    }
    /* double-precision reference over the DEQUANTIZED weights */
    for (int o = 0; o < O; o++) {
        const uint8_t *p = packed + (size_t)o * (I / 2);
        double s = 0;
        for (int c = 0; c < I / 2; c++) { uint8_t b = p[c]; s += (double)x[2*c]*((int)(b&0xF)-8) + (double)x[2*c+1]*((int)(b>>4)-8); }
        yref[o] = (float)(s * scale[o]);
    }
    matmul_q4_k(ye, x, packed, scale, I, O, MOE_Q4_F32, 1);   /* exact double */
    matmul_q4_k(yf, x, packed, scale, I, O, MOE_Q4_F32, 0);   /* AVX-512 f32 FMA (laguna) */
    matmul_q4_k(yi, x, packed, scale, I, O, MOE_Q4_IDOT, 0);  /* int8-act VNNI (inkling) */
    printf("int4 matmul_q4_k [%d->%d] vs double dequant reference:\n", I, O);
    int ok = 1;
    ok &= report("MOE_Q4_F32 exact",   ye, yref, O, 1e-9);   /* bit-identical: double vs double */
    ok &= report("MOE_Q4_F32 simd",    yf, yref, O, 1e-3);   /* AVX-512 FMA float noise */
    ok &= report("MOE_Q4_IDOT (int8a)", yi, yref, O, 3e-2);  /* int8 activation quant loss */
    int bitexact = 1;
    for (int o = 0; o < O; o++) if (ye[o] != yref[o]) { bitexact = 0; break; }
    if (!bitexact) { printf("  FAIL: exact path not bit-identical to reference\n"); ok = 0; }

    /* --- bf16 matmul_bf16_k: same random weights rounded to bf16 --- */
    uint16_t *Wb = malloc((size_t)O * I * sizeof(uint16_t));
    for (int o = 0; o < O; o++) for (int i = 0; i < I; i++) Wb[(size_t)o * I + i] = f2bf16(W[(size_t)o * I + i]);
    float *br = malloc((size_t)O * 4), *b0 = malloc((size_t)O * 4), *b1 = malloc((size_t)O * 4);
    for (int o = 0; o < O; o++) {   /* reference: x(f32) . dequant(bf16 W), double accum */
        const uint16_t *w = Wb + (size_t)o * I;
        double s = 0; for (int i = 0; i < I; i++) { uint32_t u = (uint32_t)w[i] << 16; float wf; memcpy(&wf, &u, 4); s += (double)x[i] * wf; }
        br[o] = (float)s;
    }
    matmul_bf16_k(b0, x, Wb, 1, I, O, 0, 0);   /* round_x=0: activations f32 (laguna) */
    matmul_bf16_k(b1, x, Wb, 1, I, O, 1, 0);   /* round_x=1: activations bf16 (inkling) */
    printf("bf16 matmul_bf16_k [%d->%d] vs double dequant reference:\n", I, O);
    ok &= report("round_x=0 (f32 act)",  b0, br, O, 1e-3);   /* weight-only bf16, f32 acts */
    ok &= report("round_x=1 (bf16 act)", b1, br, O, 1e-2);   /* + activation bf16 rounding */

    /* --- int8 matmul_q8_k: per-row int8 quant of the same weights --- */
    int8_t *q8 = malloc((size_t)O * I); float *q8s = malloc((size_t)O * 4);
    for (int o = 0; o < O; o++) {
        const float *w = W + (size_t)o * I;
        float mx = 0; for (int i = 0; i < I; i++) { float a = fabsf(w[i]); if (a > mx) mx = a; }
        float s = mx / 127.f; if (s < 1e-12f) s = 1e-12f; q8s[o] = s;
        for (int i = 0; i < I; i++) { int v = (int)lrintf(w[i] / s); q8[(size_t)o*I+i] = (int8_t)(v < -127 ? -127 : v > 127 ? 127 : v); }
    }
    float *q8r = malloc((size_t)O * 4), *q8f = malloc((size_t)O * 4), *q8i = malloc((size_t)O * 4);
    for (int o = 0; o < O; o++) {   /* reference: x(f32) . dequant(int8), double accum */
        const int8_t *w = q8 + (size_t)o * I;
        double s = 0; for (int i = 0; i < I; i++) s += (double)x[i] * w[i];
        q8r[o] = (float)(s * q8s[o]);
    }
    matmul_q8_k(q8f, x, q8, q8s, I, O, MOE_Q8_F32, 0);   /* f32 act (laguna) */
    matmul_q8_k(q8i, x, q8, q8s, I, O, MOE_Q8_IDOT, 0);  /* int8 act (inkling) */
    printf("int8 matmul_q8_k [%d->%d] vs double dequant reference:\n", I, O);
    ok &= report("MOE_Q8_F32 simd",    q8f, q8r, O, 1e-3);
    ok &= report("MOE_Q8_IDOT (int8a)", q8i, q8r, O, 3e-2);

    /* --- fp4 matmul_fp4_k: e2m1 codes + per-32-block ue8m0 scales (DeepSeek-V4) ---
     * The container stores the checkpoint's own fp4 bytes verbatim, so this checks
     * the DECODE (LUT + 2^(e-127) block scale), not a quantizer. Weights are built
     * here the way the reference quantizer does: power-of-2 block scale from amax,
     * then round-to-nearest onto the e2m1 ladder. */
    {
        uint8_t *fp = malloc((size_t)O * (I / 2));
        uint8_t *fes = malloc((size_t)O * (I / 32));
        float *fr = malloc((size_t)O * 4), *ff = malloc((size_t)O * 4), *fe = malloc((size_t)O * 4);
        for (int o = 0; o < O; o++) {
            const float *w = W + (size_t)o * I;
            for (int b = 0; b < I / 32; b++) {
                float am = 0.f;
                for (int i = 0; i < 32; i++) { float a = fabsf(w[b * 32 + i]); if (a > am) am = a; }
                int e = (am > 0.f) ? (int)ceilf(log2f(am / 6.f)) + 127 : 127;
                if (e < 1) e = 1; if (e > 254) e = 254;
                fes[(size_t)o * (I / 32) + b] = (uint8_t)e;
                float s = moe_ue8m0((uint8_t)e);
                for (int i = 0; i < 32; i++) {
                    int col = b * 32 + i;
                    float v = w[col] / s;
                    /* nearest e2m1 code by exhaustive search over the 16-entry ladder */
                    int best = 0; float bd = 1e30f;
                    for (int k = 0; k < 16; k++) {
                        float d = fabsf(v - moe_fp4_lut[k]);
                        if (d < bd) { bd = d; best = k; }
                    }
                    size_t byte = (size_t)o * (I / 2) + col / 2;
                    if (col & 1) fp[byte] = (uint8_t)((fp[byte] & 0x0F) | (best << 4));
                    else         fp[byte] = (uint8_t)((fp[byte] & 0xF0) | best);
                }
            }
        }
        for (int o = 0; o < O; o++) {   /* double reference over the decoded weights */
            const uint8_t *p = fp + (size_t)o * (I / 2);
            const uint8_t *es = fes + (size_t)o * (I / 32);
            double s = 0;
            for (int c = 0; c < I / 2; c++) {
                double sc = moe_ue8m0(es[(2 * c) / 32]);
                s += ((double)x[2*c] * moe_fp4_lut[p[c] & 0xF]
                    + (double)x[2*c+1] * moe_fp4_lut[p[c] >> 4]) * sc;
            }
            fr[o] = (float)s;
        }
        matmul_fp4_k(fe, x, fp, fes, I, O, 1);   /* exact double path */
        matmul_fp4_k(ff, x, fp, fes, I, O, 0);   /* AVX-512 LUT-permute + FMA */
        printf("fp4 matmul_fp4_k [%d->%d] vs double dequant reference:\n", I, O);
        ok &= report("exact (double)", fe, fr, O, 1e-9);
        ok &= report("simd (avx512)",  ff, fr, O, 1e-3);
        for (int o = 0; o < O; o++) if (fe[o] != fr[o]) { printf("  FAIL: fp4 exact path not bit-identical\n"); ok = 0; break; }
        /* batched path must agree row-for-row with the S=1 kernel */
        {
            int S = 3;
            float *xb = malloc((size_t)S * I * 4), *yb = malloc((size_t)S * O * 4);
            for (int s = 0; s < S; s++) for (int i = 0; i < I; i++) xb[(size_t)s*I+i] = x[i];
            matmul_fp4_kb(yb, xb, fp, fes, S, I, O, 0);
            int same = 1;
            for (int s = 0; s < S; s++) for (int o = 0; o < O; o++)
                if (yb[(size_t)s*O+o] != ff[o]) { same = 0; break; }
            printf("  batched matmul_fp4_kb S=%d vs S=1: %s\n", S, same ? "bit-identical OK" : "FAIL");
            if (!same) ok = 0;
            free(xb); free(yb);
        }
        free(fp); free(fes); free(fr); free(ff); free(fe);
    }

    /* --- e4m3 decode + planar int4 g64 + native NVFP4 + native MXFP8 --- */
    {
        int bad_e4 = 0;
        for (int b = 0; b < 256; b++) {
            int e = (b >> 3) & 15, m = b & 7;
            double ref = (e == 15 && m == 7) ? 0.0
                       : (e ? ldexp(1.0 + m / 8.0, e - 7) : ldexp(m / 8.0, -6));
            if (b & 0x80) ref = -ref;
            if (moe_e4m3((uint8_t)b) != (float)ref) bad_e4++;
        }
#if defined(MOE_USE_AVX512)
        for (int b = 0; b < 256; b += 16) {
            uint8_t raw[16]; float got[16];
            for (int k = 0; k < 16; k++) raw[k] = (uint8_t)(b + k);
            _mm512_storeu_ps(got, moe_e4m3_avx512(_mm_loadu_si128((const __m128i*)raw)));
            for (int k = 0; k < 16; k++) if (got[k] != moe_e4m3(raw[k])) bad_e4++;
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (int b = 0; b < 256; b += 8) {
            uint8_t raw[8]; float got[8];
            for (int k = 0; k < 8; k++) raw[k] = (uint8_t)(b + k);
            _mm256_storeu_ps(got, moe_e4m3_avx2(_mm_loadl_epi64((const __m128i*)raw)));
            for (int k = 0; k < 8; k++) if (got[k] != moe_e4m3(raw[k])) bad_e4++;
        }
#endif
        printf("fp8 e4m3 decode (all 256 bytes): %s\n", bad_e4 ? "FAIL" : "OK");
        if (bad_e4) ok = 0;
    }
    {
        /* planar int4 g64 */
        const int ng = I / 64;
        uint8_t *pk = malloc((size_t)O * (I / 2));
        float *sc = malloc((size_t)O * ng * 4);
        float *gr = malloc((size_t)O * 4), *ge = malloc((size_t)O * 4), *gf = malloc((size_t)O * 4), *gi = malloc((size_t)O * 4);
        for (int o = 0; o < O; o++) {
            const float *w = W + (size_t)o * I;
            for (int b = 0; b < ng; b++) {
                float mx = 0.f;
                for (int i = 0; i < 64; i++) { float a = fabsf(w[b * 64 + i]); if (a > mx) mx = a; }
                float s = mx / 7.f; if (s < 1e-12f) s = 1e-12f;
                sc[(size_t)o * ng + b] = s;
                uint8_t *pb = pk + (size_t)o * (I / 2) + b * 32;
                for (int k = 0; k < 32; k++) {
                    int lo = (int)lrintf(w[b * 64 + k] / s);      if (lo < -8) lo = -8; if (lo > 7) lo = 7;
                    int hi = (int)lrintf(w[b * 64 + 32 + k] / s); if (hi < -8) hi = -8; if (hi > 7) hi = 7;
                    pb[k] = (uint8_t)((lo + 8) | ((hi + 8) << 4));
                }
            }
            double sum = 0;
            for (int b = 0; b < ng; b++) {
                const uint8_t *pb = pk + (size_t)o * (I / 2) + b * 32;
                double sb = 0;
                for (int k = 0; k < 32; k++)
                    sb += (double)x[b * 64 + k] * ((int)(pb[k] & 0xF) - 8)
                        + (double)x[b * 64 + 32 + k] * ((int)(pb[k] >> 4) - 8);
                sum += sb * (double)sc[(size_t)o * ng + b];
            }
            gr[o] = (float)sum;
        }
        matmul_q4g64_k(ge, x, pk, sc, I, O, MOE_Q4_F32, 1);
        matmul_q4g64_k(gf, x, pk, sc, I, O, MOE_Q4_F32, 0);
        matmul_q4g64_k(gi, x, pk, sc, I, O, MOE_Q4_IDOT, 0);
        printf("int4-g64 matmul_q4g64_k [%d->%d] vs double dequant reference:\n", I, O);
        ok &= report("exact (double)",      ge, gr, O, 1e-9);
        ok &= report("MOE_Q4_F32 simd",     gf, gr, O, 1e-3);
        ok &= report("MOE_Q4_IDOT (int8a)", gi, gr, O, 3e-2);
        for (int o = 0; o < O; o++) if (ge[o] != gr[o]) { printf("  FAIL: q4g64 exact not bit-identical\n"); ok = 0; break; }
        free(pk); free(sc); free(gr); free(ge); free(gf); free(gi);
    }
    {
        /* native NVFP4 + native MXFP8 */
        uint8_t *npk = malloc((size_t)O * (I / 2)), *nsc = malloc((size_t)O * (I / 16));
        uint8_t *mw  = malloc((size_t)O * I),       *mes = malloc((size_t)O * (I / 32));
        float *nr = malloc((size_t)O * 4), *ne = malloc((size_t)O * 4), *nf = malloc((size_t)O * 4);
        float *mr = malloc((size_t)O * 4), *me = malloc((size_t)O * 4), *mf = malloc((size_t)O * 4);
        const float alpha = 0.0042f;
        for (int64_t i = 0; i < (int64_t)O * (I / 2); i++) npk[i] = (uint8_t)(rand() & 0xFF);
        for (int64_t i = 0; i < (int64_t)O * (I / 16); i++) nsc[i] = (uint8_t)(0x20 + rand() % 0x30);
        for (int64_t i = 0; i < (int64_t)O * I; i++) { uint8_t b = rand() & 0xFF; if ((b & 0x7F) == 0x7F) b = 0x38; mw[i] = b; }
        for (int64_t i = 0; i < (int64_t)O * (I / 32); i++) mes[i] = (uint8_t)(118 + rand() % 10);
        for (int o = 0; o < O; o++) {
            double sn = 0, sm = 0;
            const uint8_t *p = npk + (size_t)o * (I / 2), *s = nsc + (size_t)o * (I / 16);
            for (int c = 0; c < I / 2; c++) {
                double bs = (double)moe_e4m3(s[(2 * c) / 16]) * (double)alpha;
                sn += ((double)x[2 * c] * moe_fp4_lut[p[c] & 0xF] + (double)x[2 * c + 1] * moe_fp4_lut[p[c] >> 4]) * bs;
            }
            nr[o] = (float)sn;
            const uint8_t *pw = mw + (size_t)o * I, *pe = mes + (size_t)o * (I / 32);
            for (int b = 0; b < I / 32; b++) {
                double sb = 0;
                for (int i = 0; i < 32; i++) sb += (double)x[b * 32 + i] * moe_e4m3(pw[b * 32 + i]);
                sm += sb * moe_ue8m0(pe[b]);
            }
            mr[o] = (float)sm;
        }
        matmul_nvfp4_k(ne, x, npk, nsc, alpha, I, O, 1);
        matmul_nvfp4_k(nf, x, npk, nsc, alpha, I, O, 0);
        matmul_mxfp8_k(me, x, mw, mes, I, O, 1);
        matmul_mxfp8_k(mf, x, mw, mes, I, O, 0);
        printf("nvfp4 matmul_nvfp4_k [%d->%d] vs double dequant reference:\n", I, O);
        ok &= report("exact (double)", ne, nr, O, 1e-9);
        ok &= report("simd",           nf, nr, O, 1e-3);
        printf("mxfp8 matmul_mxfp8_k [%d->%d] vs double dequant reference:\n", I, O);
        ok &= report("exact (double)", me, mr, O, 1e-9);
        ok &= report("simd",           mf, mr, O, 1e-3);
        for (int o = 0; o < O; o++) if (ne[o] != nr[o] || me[o] != mr[o]) { printf("  FAIL: nvfp4/mxfp8 exact mismatch\n"); ok = 0; break; }
        free(npk); free(nsc); free(mw); free(mes);
        free(nr); free(ne); free(nf); free(mr); free(me); free(mf);
    }

    /* ---- attention: the SIMD generation path vs the double-accumulate contract ----
     * laguna's oracle runs MOE_QK_DBL, so the fast path used for generation needs its
     * own check: same scores, same weighted sum, to float noise. Long windows are the
     * interesting case (more accumulation), so sweep the window length. */
    {
        int hd = 128, kvs_stride = 8 * 128;
        int wins[] = {1, 17, 512, 2187};
        printf("attention sdpa_head [hd=%d] MOE_QK_SIMD vs MOE_QK_DBL:\n", hd);
        for (size_t wi = 0; wi < sizeof(wins) / sizeof(wins[0]); wi++) {
            int npos = wins[wi];
            float *q = malloc((size_t)hd * 4);
            float *K = malloc((size_t)npos * kvs_stride * 4), *V = malloc((size_t)npos * kvs_stride * 4);
            float *o1 = malloc((size_t)hd * 4), *o2 = malloc((size_t)hd * 4);
            float *sc = malloc((size_t)npos * 4);
            for (int i = 0; i < hd; i++) q[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
            for (int64_t i = 0; i < (int64_t)npos * kvs_stride; i++) {
                K[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
                V[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
            }
            sdpa_head(q, K, V, kvs_stride, hd, 0, npos - 1, 1.f / sqrtf((float)hd), 1.f,
                      NULL, 0, MOE_QK_DBL, o1, sc, 0);
            sdpa_head(q, K, V, kvs_stride, hd, 0, npos - 1, 1.f / sqrtf((float)hd), 1.f,
                      NULL, 0, MOE_QK_SIMD, o2, sc, 0);
            char name[64]; snprintf(name, sizeof(name), "window %-5d simd", npos);
            ok &= report(name, o2, o1, hd, 1e-5);
            /* online softmax: one pass, rescaled accumulator — same softmax, different
             * rounding, so it gets its own (slightly looser) tolerance */
            float *o3 = malloc((size_t)hd * 4);
            sdpa_head(q, K, V, kvs_stride, hd, 0, npos - 1, 1.f / sqrtf((float)hd), 1.f,
                      NULL, 0, MOE_QK_ONLINE, o3, sc, 0);
            snprintf(name, sizeof(name), "window %-5d online", npos);
            ok &= report(name, o3, o1, hd, 1e-4);
            free(o3);
            free(q); free(K); free(V); free(o1); free(o2); free(sc);
        }
    }

    /* ---- GQA-grouped attention vs per-head, same math one pass instead of `group` ---- */
    {
        int hd = 128, nkvh = 8, stride = nkvh * hd, group = 6;
        int wins[] = {17, 512, 2187};
        printf("attention sdpa_group [hd=%d, group=%d] vs per-head MOE_QK_DBL:\n", hd, group);
        for (size_t wi = 0; wi < sizeof(wins) / sizeof(wins[0]); wi++) {
            int npos = wins[wi];
            float *q = malloc((size_t)group * hd * 4);
            float *K = malloc((size_t)npos * stride * 4), *V = malloc((size_t)npos * stride * 4);
            float *o1 = malloc((size_t)group * hd * 4), *o2 = malloc((size_t)group * hd * 4);
            float *sc = malloc((size_t)npos * 4);
            for (int i = 0; i < group * hd; i++) q[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
            for (int64_t i = 0; i < (int64_t)npos * stride; i++) {
                K[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
                V[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
            }
            for (int j = 0; j < group; j++)      /* reference: one head at a time */
                sdpa_head(q + (size_t)j * hd, K, V, stride, hd, 0, npos - 1,
                          1.f / sqrtf((float)hd), 1.f, NULL, 0, MOE_QK_DBL,
                          o1 + (size_t)j * hd, sc, 0);
            sdpa_group(q, hd, K, V, stride, hd, 0, npos - 1, 1.f / sqrtf((float)hd), 1.f,
                       o2, hd, group, 0);
            char name[64]; snprintf(name, sizeof(name), "window %-5d grouped", npos);
            ok &= report(name, o2, o1, group * hd, 1e-4);
            free(q); free(K); free(V); free(o1); free(o2); free(sc);
        }
    }

    /* ---- int8 KV cache: quantization error of the whole attention output ----
     * Storing K/V at 1.03 bytes/value instead of 4 is lossy, so bound the damage: the
     * attention output from an int8 cache vs the same data in f32 with the exact
     * double-accumulate contract. Per-row symmetric int8 over hd=128 should land near
     * 1e-3 relative; the real gate is model perplexity, this just catches a broken
     * scale or a layout mistake. */
    {
        int hd = 128, nkvh = 8, stride = nkvh * hd;
        int wins[] = {17, 512, 2187};
        printf("int8 KV sdpa_head_q8 [hd=%d] vs f32 cache + MOE_QK_DBL:\n", hd);
        for (size_t wi = 0; wi < sizeof(wins) / sizeof(wins[0]); wi++) {
            int npos = wins[wi];
            float *q = malloc((size_t)hd * 4);
            float *K = malloc((size_t)npos * stride * 4), *V = malloc((size_t)npos * stride * 4);
            int8_t *Kq = malloc((size_t)npos * stride), *Vq = malloc((size_t)npos * stride);
            int nblk = kv_q8_blocks(hd);
            float *Ks = malloc((size_t)npos * nkvh * nblk * 4);
            float *Vs = malloc((size_t)npos * nkvh * nblk * 4);
            float *o1 = malloc((size_t)hd * 4), *o2 = malloc((size_t)hd * 4), *sc = malloc((size_t)npos * 4);
            for (int i = 0; i < hd; i++) q[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
            for (int64_t i = 0; i < (int64_t)npos * stride; i++) {
                K[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
                V[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
            }
            for (int t = 0; t < npos; t++) for (int h = 0; h < nkvh; h++) {  /* quantize as the engine does */
                int64_t off = (int64_t)t * nkvh + h;
                kv_quant_row(K + (int64_t)t * stride + h * hd, hd, Kq + off * hd, Ks + off * nblk);
                kv_quant_row(V + (int64_t)t * stride + h * hd, hd, Vq + off * hd, Vs + off * nblk);
            }
            sdpa_head(q, K, V, stride, hd, 0, npos - 1, 1.f / sqrtf((float)hd), 1.f,
                      NULL, 0, MOE_QK_DBL, o1, sc, 0);
            sdpa_head_q8(q, Kq, Ks, Vq, Vs, stride, nkvh * nblk, hd, 0, npos - 1,
                         1.f / sqrtf((float)hd), 1.f, o2, sc, 0);
            char name[64]; snprintf(name, sizeof(name), "window %-5d int8 KV", npos);
            ok &= report(name, o2, o1, hd, 2e-2);

            /* The case per-row scales broke on: V carries outlier channels (real LLM
             * activations do), so one scale per 128 values buries everything else. */
            for (int t = 0; t < npos; t++) for (int h = 0; h < nkvh; h++) {
                float *vrow = V + (int64_t)t * stride + h * hd;
                vrow[(t + h) % hd] *= 60.f;                  /* one big channel per row */
                int64_t off = (int64_t)t * nkvh + h;
                kv_quant_row(vrow, hd, Vq + off * hd, Vs + off * nblk);
            }
            sdpa_head(q, K, V, stride, hd, 0, npos - 1, 1.f / sqrtf((float)hd), 1.f,
                      NULL, 0, MOE_QK_DBL, o1, sc, 0);
            sdpa_head_q8(q, Kq, Ks, Vq, Vs, stride, nkvh * nblk, hd, 0, npos - 1,
                         1.f / sqrtf((float)hd), 1.f, o2, sc, 0);
            snprintf(name, sizeof(name), "window %-5d int8 KV +outliers", npos);
            ok &= report(name, o2, o1, hd, 4e-2);
            free(q); free(K); free(V); free(Kq); free(Vq); free(Ks); free(Vs); free(o1); free(o2); free(sc);
        }
    }

    /* ---- sampler: the top-k head path must pick EXACTLY what the full sort picks ----
     * Same RNG state in, same token out, across distribution shapes: peaked (the head
     * covers top_p immediately), realistic, near-uniform (forces the head to widen),
     * and dead-flat (forces the exhaustive fallback). Also checks top_p=1 (the whole
     * distribution is the nucleus) and that ties don't crash the selection. */
    {
        int V = 100352, trials = 60, bad = 0, nflat = 0;
        float *lg = malloc((size_t)V * 4);
        const float spread[] = {8.f, 2.f, 0.35f, 0.0f};    /* logit scale: peaked -> flat */
        const float tps[] = {0.95f, 0.5f, 1.0f};
        for (int t = 0; t < trials; t++) {
            float sp = spread[t % 4], tp = tps[(t / 4) % 3], temp = 0.4f + 0.3f * (t % 3);
            for (int i = 0; i < V; i++)
                lg[i] = sp * ((rand() / (float)RAND_MAX) * 2.f - 1.f);
            if (sp == 0.f) { nflat++; for (int i = 0; i < V; i++) lg[i] = 1.25f; }  /* all tied */
            /* the two paths must consume the same RNG state, so replay it */
            uint64_t saved = g_rng;
            int a = sample_logits(lg, V, temp, tp);
            g_rng = saved;
            int best = 0; for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
            double sum = 0;
            for (int i = 0; i < V; i++) sum += expf((lg[i] - lg[best]) / temp);
            double cut = (tp > 0.f && tp < 1.f) ? tp * sum : sum;
            int b = sample_logits_full(lg, V, temp, cut, best);
            if (a != b && !(sp == 0.f)) bad++;   /* flat = every logit tied, order is arbitrary */
        }
        printf("sampler sample_logits [V=%d, %d trials incl. %d flat] head-path vs full sort:\n",
               V, trials, nflat);
        printf("  %-22s %d/%d picks differ  %s\n", "top-k head", bad, trials - nflat,
               bad ? "FAIL" : "OK");
        if (bad) ok = 0;
        free(lg);
    }

    /* ---- int4 expert GEMM: which activation contract wins at which group size? ----
     * Group-by-expert changed this question. The f32 path dequantizes a weight row
     * ONCE per call and reuses it across the group's rows (dequant costs several times
     * the multiply), while MOE_Q4_IDOT pays a horizontal reduction per 32-element
     * block but skips dequant entirely. So the answer depends on rows-per-group, and
     * guessing it from end-to-end runs on a 57 GB model produced two wrong claims —
     * hence this direct measurement. Timing only; it does not gate PASS. */
    {
        struct { int I, O; const char *what; } shapes[] = {
            {3072, 2048, "gate_up (D->2I)"}, {1024, 3072, "down (I->D)"},
        };
        int rows[] = {1, 2, 4, 8, 16};
        printf("int4 expert GEMM throughput (GMAC/s), f32 vs idot by rows-per-group:\n");
        for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
            int I = shapes[si].I, O = shapes[si].O;
            uint8_t *pk = malloc((size_t)O * (I / 2));
            float *scl = malloc((size_t)O * 4);
            for (int64_t i = 0; i < (int64_t)O * (I / 2); i++) pk[i] = rand() & 0xFF;
            for (int o = 0; o < O; o++) scl[o] = 0.01f + (rand() / (float)RAND_MAX) * 0.03f;
            printf("  %-16s", shapes[si].what);
            for (size_t ri = 0; ri < sizeof(rows) / sizeof(rows[0]); ri++) {
                int S = rows[ri];
                float *xb = malloc((size_t)S * I * 4), *yb = malloc((size_t)S * O * 4);
                for (int64_t i = 0; i < (int64_t)S * I; i++) xb[i] = (rand() / (float)RAND_MAX) * 2.f - 1.f;
                /* MIN of several timed batches, not one batch: a single measurement
                 * of this kernel swings ~2x with clock/thread state, which is enough
                 * to invert the f32-vs-idot ranking run to run. The minimum is the
                 * least-contended sample, so it is the stable comparator. */
                double mac = (double)S * I * O, best[2] = {0, 0};
                for (int mode = 0; mode < 2; mode++) {
                    int m = mode ? MOE_Q4_IDOT : MOE_Q4_F32;
                    matmul_q4_kb(yb, xb, pk, scl, S, I, O, m, 0);          /* warm */
                    int reps = (int)(4e9 / mac); if (reps < 5) reps = 5;
                    double tbest = 1e30;
                    for (int trial = 0; trial < 5; trial++) {
                        double t0 = now_s();
                        for (int r = 0; r < reps; r++) matmul_q4_kb(yb, xb, pk, scl, S, I, O, m, 0);
                        double dt = now_s() - t0;
                        if (dt < tbest) tbest = dt;
                    }
                    best[mode] = mac * reps / tbest / 1e9;
                }
                printf("  S=%-2d f32 %5.1f idot %5.1f", S, best[0], best[1]);
                free(xb); free(yb);
            }
            printf("\n");
            free(pk); free(scl);
        }
    }

    printf("batched GEMM core (moe_gemm_tiled):\n");
    ok &= check_batched_bitexact();

    printf("sdpa_group_split (flash-decoding split-K):\n");
    ok &= check_sdpa_split();

    printf("%s\n", ok ? "KERNEL-CHECK PASS" : "KERNEL-CHECK FAIL");
    return !ok;
}
