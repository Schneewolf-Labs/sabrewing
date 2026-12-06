/* moe_util.h — small shared utilities for the MoE engines.
 * Phase 1 of the MoE-runtime refactor (docs/moe-runtime-plan.md): the last of the
 * byte-identical copy-paste helpers — a float allocator that aborts on OOM, and
 * two config/reference JSON accessors (need json.h's jval). */
#ifndef MOE_UTIL_H
#define MOE_UTIL_H
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "json.h"

static float *falloc(int64_t n) { float *p = malloc((size_t)(n > 0 ? n : 1) * sizeof(float)); if (!p) { fprintf(stderr, "OOM %lld\n", (long long)n); exit(1); } return p; }
static float *fzalloc(int64_t n) { float *p = calloc((size_t)(n > 0 ? n : 1), sizeof(float)); if (!p) { fprintf(stderr, "OOM %lld floats\n", (long long)n); exit(1); } return p; }
static uint16_t *u16alloc(int64_t n) { uint16_t *p = malloc((size_t)(n > 0 ? n : 1) * sizeof(uint16_t)); if (!p) { fprintf(stderr, "OOM %lld bf16\n", (long long)n); exit(1); } return p; }
static uint16_t *u16zalloc(int64_t n) { uint16_t *p = calloc((size_t)(n > 0 ? n : 1), sizeof(uint16_t)); if (!p) { fprintf(stderr, "OOM %lld bf16\n", (long long)n); exit(1); } return p; }

/* Read an entire binary/text file into a NUL-terminated malloc'd buffer. */
static char *moe_read_file(const char *path, long *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)(n > 0 ? n : 0) + 1);
    if (!b || (n > 0 && fread(b, 1, (size_t)n, f) != (size_t)n)) {
        fprintf(stderr, "short read %s\n", path);
        exit(1);
    }
    b[n > 0 ? n : 0] = 0;
    fclose(f);
    if (len_out) *len_out = n;
    return b;
}

static int moe_argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

static int moe_is_eos(const int *eos, int n_eos, int tok) {
    for (int e = 0; e < n_eos; e++) if (tok == eos[e]) return 1;
    return 0;
}

#ifdef _OPENMP
static inline int moe_omp_tid(void)  { return omp_get_thread_num(); }
static inline int moe_omp_nth(void)  { return omp_get_num_threads(); }
static inline int moe_omp_maxt(void) { return omp_get_max_threads(); }
#else
static inline int moe_omp_tid(void)  { return 0; }
static inline int moe_omp_nth(void)  { return 1; }
static inline int moe_omp_maxt(void) { return 1; }
#endif

/* config number with default: jnum(cfg, "key", fallback) */
static double jnum(jval *o, const char *k, double d) { jval *v = json_get(o, k); return (v && v->t == J_NUM) ? v->num : d; }

/* i-th element of a JSON array as a string; "" when absent, out of range or not a
 * string. Config arrays (layer_types, mlp_layer_types) are untrusted input: indexing
 * kids[i]->str directly read past short arrays and fed NULL to strcmp. */
static const char *jstr_at(jval *a, int i) {
    if (!a || a->t != J_ARR || i < 0 || i >= a->len || a->kids[i]->t != J_STR) return "";
    return a->kids[i]->str;
}

/* parse a JSON int array into a malloc'd int[] (n written to *n_out; NULL if absent) */
static int *read_int_array(jval *o, const char *key, int *n_out) {
    jval *a = json_get(o, key);
    if (!a || a->t != J_ARR) { *n_out = 0; return NULL; }
    int *r = malloc(a->len * sizeof(int));
    for (int i = 0; i < a->len; i++) r[i] = (int)a->kids[i]->num;
    *n_out = a->len; return r;
}

/* Count PHYSICAL cores, not logical CPUs.
 *
 * Why this needs its own helper: OpenMP defaults to nproc, so on an SMT machine
 * every physical core runs two threads that contend for the same core's vector
 * units. On the int4 kernels that is not a small tax — it is a cliff.
 *
 * Counts distinct thread_siblings_list entries. Returns 0 when the topology is
 * unreadable (non-Linux, restricted /sys) so callers fall back to the OpenMP
 * default. */
static int moe_physical_cores(void) {
#ifdef __linux__
    static char seen[512][64];
    int n = 0;
    for (int c = 0; c < 512; c++) {
        char p[128];
        snprintf(p, sizeof p,
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
        FILE *f = fopen(p, "r");
        if (!f) break;
        char line[64] = {0};
        if (!fgets(line, sizeof line, f)) { fclose(f); break; }
        fclose(f);
        char *nl = strchr(line, '\n'); if (nl) *nl = 0;
        int dup = 0;
        for (int i = 0; i < n; i++) if (!strcmp(seen[i], line)) { dup = 1; break; }
        if (!dup) { snprintf(seen[n], sizeof seen[0], "%s", line); n++; }
    }
    return n;
#else
    return 0;
#endif
}

/* Clamp the OpenMP team to one thread per physical core, unless the user asked
 * for a specific count. Call early in main(); OpenMP reads the ICV at each
 * parallel-region entry, so this takes effect for everything after it.
 *
 * Measured cost of NOT doing this, Ryzen 9 7900 (12c/24t), one binary per arm,
 * A/B alternated so each slow run sits between two fast ones:
 *   laguna 118B int4    24 thr 0.14 tok/s    12 thr 3.99-4.04 tok/s   (~28x)
 *   inkling-small int4  24 thr 0.26-0.29     12 thr 2.74-3.02         (~10x)
 * Prefill moves with it (laguna 43.3s -> 1.1s; inkling 8-15s -> 1.1s).
 *
 * This is not a page-cache artifact: every run above reported fill 0.0s and
 * cache hit 100.0%, i.e. zero disk reads in BOTH arms, and all three compute
 * phases scale together (expert-mm 13-18x, shared 7-9x, attn 10-13x). The
 * 24-thread arm also degrades across repeats while the 12-thread arm stays
 * flat — the opposite of a warming curve. */
static void moe_omp_autotune(void) {
    if (getenv("OMP_NUM_THREADS")) return;          /* user knows better */
    if (getenv("MOE_NO_OMP_AUTOTUNE")) return;      /* escape hatch */
    int phys = moe_physical_cores();
#ifdef _OPENMP
    /* only ever LOWER the team: omp_get_max_threads() already honors the cpuset
     * (taskset, a container's CPU quota), and the machine's core count can exceed it */
    if (phys > 0 && phys < omp_get_max_threads()) omp_set_num_threads(phys);
#else
    (void)phys;
#endif
}

#endif
