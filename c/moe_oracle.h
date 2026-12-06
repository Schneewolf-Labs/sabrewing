/* moe_oracle.h — unified 3-gate transformers oracle runner shared across
 * inkling2.c, glm53.c, deepseek.c, and qwen35.c.
 *
 * Gates:
 *   1. Teacher forcing argmax + perplexity over full_ids (and optional numeric
 *      max|diff| check on last logits — either prompt-last or full-last).
 *   2. Incremental greedy rollout from prompt_ids -> full_ids[np..nf).
 *   3. Split prefill equivalence across KV/conv/linear-attn/loop states.
 *
 * Preserves the exact stdout format expected by Makefile container checks
 * (`logits:`, `split prefill`, `teacher forcing:`, `  got:`, `ORACLE PASS`). */
#ifndef MOE_ORACLE_H
#define MOE_ORACLE_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "json.h"
#include "moe_util.h"

typedef struct {
    void *ctx;
    int vocab;
    /* 0 = compare prompt_last_logits / logits_last against prompt-last logits (inkling2)
     * 1 = compare logits_last against full-pass last logits (glm53/deepseek/qwen35) */
    int logits_on_full;
    const char *tf_env;    /* optional env var to log per-step tf mismatches */
    void *(*state_new)(void *ctx, int max_ctx);
    void  (*state_free)(void *ctx, void *st);
    void  (*forward)(void *ctx, void *st, const int *ids, int S, int pos0,
                     float *logits, int logits_all);
} MoeOracleOps;

static int moe_oracle_check_logits(const float *got, const jval *lj, int V, int verbose) {
    if (!lj || lj->t != J_ARR || lj->len != V) return 1;
    double md = 0.0, sc = 1e-6;
    for (int i = 0; i < V; i++) {
        double rv = lj->kids[i]->num, d = fabs((double)got[i] - rv);
        if (fabs(rv) > sc) sc = fabs(rv);
        if (d > md) md = d;
    }
    int ok = (md / sc) < 1e-3;
    if (verbose) {
        printf("logits: max|diff| %.3e over %d (rel %.2e vs ref scale %.3f) — %s\n",
               md, V, md / sc, sc, ok ? "ok" : "TOO LARGE");
    } else {
        printf("logits: max|diff| %.3e (rel %.2e) — %s\n", md, md / sc, ok ? "ok" : "DRIFT");
    }
    return ok;
}

static int moe_oracle_run(const MoeOracleOps *ops, const char *ref_path) {
    const int V = ops->vocab;
    char *rbuf = moe_read_file(ref_path, NULL);
    jval *r = json_parse_checked(rbuf);
    int np = 0, nf = 0, ntf = 0;
    int *prompt = r ? read_int_array(r, "prompt_ids", &np) : NULL;
    int *full   = r ? read_int_array(r, "full_ids",   &nf) : NULL;
    int *tf     = r ? read_int_array(r, "tf_pred",    &ntf) : NULL;
    if (!prompt || !full || !tf || np < 1 || nf < np) {
        fprintf(stderr, "bad oracle json %s\n", ref_path);
        exit(1);
    }
    double ppl_ref = jnum(r, "ppl_ref", 0.0);
    jval *lj = json_get(r, "prompt_last_logits");
    if (!lj) lj = json_get(r, "logits_last");
    int tf_log = ops->tf_env && getenv(ops->tf_env) != NULL;

    /* 1. Prompt prefill + greedy generation */
    void *s1 = ops->state_new(ops->ctx, nf + 8);
    float *l1 = falloc(V);
    ops->forward(ops->ctx, s1, prompt, np, 0, l1, 0);
    int num_ok = 1;
    if (!ops->logits_on_full) num_ok = moe_oracle_check_logits(l1, lj, V, 0);
    const int ngen = nf - np;
    int *got = malloc((size_t)(ngen > 0 ? ngen : 1) * sizeof(int));
    if (!got) { fprintf(stderr, "OOM oracle\n"); exit(1); }
    int gen_ok = 0;
    for (int i = 0; i < ngen; i++) {
        int tk = moe_argmax(l1, V);
        got[i] = tk;
        if (tk == full[np + i]) gen_ok++;
        if (i + 1 < ngen) ops->forward(ops->ctx, s1, &tk, 1, np + i, l1, 0);
    }
    ops->state_free(ops->ctx, s1);

    /* 2. Teacher forcing + perplexity on full_ids */
    void *s2 = ops->state_new(ops->ctx, nf + 8);
    float *all_l = falloc((int64_t)nf * V);
    ops->forward(ops->ctx, s2, full, nf, 0, all_l, 1);
    int tf_ok = 0;
    for (int t = 0; t < ntf && t < nf; t++) {
        int arg = moe_argmax(all_l + (int64_t)t * V, V);
        if (arg == tf[t]) tf_ok++;
        else if (tf_log) fprintf(stderr, "  tf mismatch at %d: ref %d got %d\n", t, tf[t], arg);
    }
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
    if (ops->logits_on_full)
        num_ok = moe_oracle_check_logits(all_l + (int64_t)(nf - 1) * V, json_get(r, "logits_last"), V, 1);
    free(all_l);
    ops->state_free(ops->ctx, s2);

    /* 3. Split prefill equivalence across KV, conv, linear-attn, and loop states */
    int split_ok = 1;
    if (np >= 4) {
        int cut = np / 2 + 1;
        void *sa = ops->state_new(ops->ctx, np + 8), *sb = ops->state_new(ops->ctx, np + 8);
        float *la = falloc(V), *lb = falloc(V);
        ops->forward(ops->ctx, sa, prompt, np, 0, la, 0);
        ops->forward(ops->ctx, sb, prompt, cut, 0, lb, 0);
        ops->forward(ops->ctx, sb, prompt + cut, np - cut, cut, lb, 0);
        double sc = 1e-6, md = 0.0;
        for (int i = 0; i < V; i++) { double v = fabs(la[i]); if (v > sc) sc = v; }
        for (int i = 0; i < V; i++) { double d = fabs((double)la[i] - lb[i]); if (d > md) md = d; }
        split_ok = (md / sc) < 1e-4;
        printf("split prefill (%d+%d): max|diff| %.3e — %s\n", cut, np - cut, md, split_ok ? "ok" : "DIVERGED");
        ops->state_free(ops->ctx, sa);
        ops->state_free(ops->ctx, sb);
        free(la);
        free(lb);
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

#endif
