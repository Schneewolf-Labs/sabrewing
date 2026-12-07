/* moe_serve.h — shared serve-protocol front end for the MoE engines.
 * Phase 1 of the MoE-runtime refactor (docs/moe-runtime-plan.md).
 *
 * The openai_server.py gateway drives every engine over the same stdin/stdout
 * protocol, so the request struct, the bounded submit queue, the non-blocking
 * stdin poll, and the SUBMIT/CANCEL line parser are identical across engines and
 * live here. The per-request generation loop (serve_one) and the READY/STAT
 * banner loop (serve_loop) stay per-engine — they touch the engine's Model,
 * forward() and KV cache. Oracle-neutral (pure I/O).
 *
 * Protocol:
 *   stdin:  SUBMIT <id> <slot> <len> <max_tokens> <temp> <top_p>\n<payload>\n
 *           CANCEL <id>\n
 *   stdout: READY sentinel once loaded, then per request DATA <id> <n>\n<bytes>\n
 *           frames and a final DONE <id> ... line. */
#ifndef MOE_SERVE_H
#define MOE_SERVE_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>              /* isfinite: SUBMIT header validation */
#include <sys/select.h>

/* `slot` is the gateway's cache_slot: which persistent KV cache this request should
 * attach to, so a conversation that re-sends a growing context can reuse the prefix it
 * already prefilled instead of paying for it again. Engines that keep no cross-request
 * state can ignore it. */
typedef struct { char id[64]; int slot; int max_tok; float temp, top_p; char *payload; int plen; } SReq;
#define SRV_QMAX 16
static SReq g_q[SRV_QMAX]; static int g_qn = 0;

/* Every CANCEL id is also recorded here. serve_read_cmd's return value can only
 * answer "was this a cancel for cur_id", which is enough for a one-request-at-a-time
 * engine; an engine that keeps SEVERAL requests in flight (continuous batching) needs
 * to know WHICH id was cancelled, so it drains this ring instead. Bounded, and full
 * means the OLDEST is dropped: entries only linger when they name a request that
 * never runs (a cancel that raced its own DONE), and evicting the stale end keeps a
 * long-lived server from wedging the ring shut against real cancels. */
#define SRV_CANCELS 32
static char g_cancels[SRV_CANCELS][64]; static int g_ncancel = 0;
/* consume a pending cancel for `id` (1 = it was cancelled) */
static int serve_take_cancel(const char *id) {
    for (int i = 0; i < g_ncancel; i++) {
        if (strcmp(g_cancels[i], id)) continue;
        memmove(g_cancels + i, g_cancels + i + 1, (size_t)(--g_ncancel - i) * sizeof(g_cancels[0]));
        return 1;
    }
    return 0;
}

/* non-blocking: is a full line waiting on stdin? (drives mid-generation CANCEL) */
static int stdin_readable(void) {
    fd_set r; struct timeval tv = {0, 0};
    FD_ZERO(&r); FD_SET(0, &r);
    return select(1, &r, NULL, NULL, &tv) > 0;
}

/* Read one protocol line. Returns -1 on EOF/short read, 1 if it is a CANCEL for
 * cur_id (the request being generated), 0 otherwise (SUBMIT enqueued, or a line
 * to ignore). SUBMIT reads its <len>-byte payload and queues an SReq. */
static int serve_read_cmd(const char *cur_id) {
    char ln[512];
    if (!fgets(ln, sizeof(ln), stdin)) return -1;
    char cmd[16], id[64];
    if (sscanf(ln, "%15s %63s", cmd, id) < 2) return 0;
    if (!strcmp(cmd, "CANCEL")) {
        int mine = cur_id && !strcmp(id, cur_id);      /* the caller acts on it itself */
        if (!mine) {
            if (g_ncancel == SRV_CANCELS)              /* full: drop the oldest */
                memmove(g_cancels, g_cancels + 1, (size_t)(--g_ncancel) * sizeof(g_cancels[0]));
            snprintf(g_cancels[g_ncancel++], sizeof(g_cancels[0]), "%s", id);
        }
        return mine;
    }
    if (!strcmp(cmd, "SUBMIT")) {
        int slot, plen, max_tok; float temp, top_p;
        /* every field is untrusted (the stdin protocol is public): a negative max_tok
         * used to pass the context check and size the KV cache SMALLER than the prompt */
        if (sscanf(ln, "%*s %*s %d %d %d %f %f", &slot, &plen, &max_tok, &temp, &top_p) != 5 ||
            plen < 0 || plen > (1 << 22) || max_tok < 1 || max_tok > (1 << 24) ||
            !isfinite(temp) || !isfinite(top_p)) {
            printf("ERROR %s bad submit header\n", id); fflush(stdout); return 0; }

        char *pl = malloc((size_t)plen + 1);
        if (fread(pl, 1, (size_t)plen, stdin) != (size_t)plen) { free(pl); return -1; }
        int nl = fgetc(stdin); (void)nl; pl[plen] = 0;
        if (g_qn < SRV_QMAX) {
            SReq *q = &g_q[g_qn++];
            snprintf(q->id, sizeof(q->id), "%s", id);
            q->slot = slot; q->max_tok = max_tok; q->temp = temp; q->top_p = top_p;
            q->payload = pl; q->plen = plen;
        } else { printf("ERROR %s queue full\n", id); fflush(stdout); free(pl); }
    }
    return 0;
}

/* Fit a request to the context window: refuse a prompt that leaves no room to
 * generate, otherwise clamp max_tok to what remains — max_tokens is a ceiling, not a
 * demand (OpenAI semantics), so a long agent prompt gets a shorter answer instead of an
 * error. Returns the error text, or NULL with *max_tok possibly lowered. */
static const char *serve_fit(int np, int *max_tok, int ctx_max) {
    if (np >= ctx_max) {
        static char msg[64];
        snprintf(msg, sizeof(msg), "CONTEXT_EXCEEDED %d %d", np, ctx_max);
        return msg;
    }
    if (*max_tok > ctx_max - np) *max_tok = ctx_max - np;
    return NULL;
}

static void moe_serve_emit_data(const char *id, const char *buf, int len) {
    printf("DATA %s %d\n", id, len > 0 ? len : 0);
    if (len > 0) fwrite(buf, 1, (size_t)len, stdout);
    printf("\n");
    fflush(stdout);
}

static void moe_serve_emit_done(const char *id, int gen, double dt, double hit_pct,
                                double rss, int np, int limited) {
    printf("DONE %s STAT %d %.3f %.1f %.2f %d %d\n",
           id, gen, dt > 0 ? gen / dt : 0.0, hit_pct, rss, np, limited);
    fflush(stdout);
}

/* Shared serial serve loop: unbuffers stdin, emits READY + initial STAT, drains
 * SUBMIT/CANCEL requests, and dispatches each non-cancelled request to `on_req`. */
static void moe_serve_loop(void *ctx, double init_rss, void (*on_req)(void *ctx, SReq *q)) {
    setvbuf(stdin, NULL, _IONBF, 0);
    fputs("\x01\x01READY\x01\x01\n", stdout);
    printf("STAT 0 0.0 0.0 %.2f 0 0\n", init_rss);
    fflush(stdout);
    for (;;) {
        if (!g_qn) {
            if (serve_read_cmd(NULL) < 0) break;
            continue;
        }
        SReq q = g_q[0];
        memmove(g_q, g_q + 1, (size_t)(--g_qn) * sizeof(SReq));
        if (serve_take_cancel(q.id)) {
            moe_serve_emit_done(q.id, 0, 0.0, 100.0, init_rss, 0, 0);
        } else {
            on_req(ctx, &q);
        }
        free(q.payload);
    }
}

#endif
