// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * llm_decode_replay_probe.c — what the matmuls of one LLM decode token cost on the NPU, with
 * every weight resident, at the M=1 a decode step has (padded to 4).
 *
 * A probe, not a gate. It replays the token's matmul sequence only: per layer Q, K, V, O,
 * gate, up and down (or, fused, QKV, O, gate|up and down), then the LM head, each a
 * resident-weight call through the library's own entry, N fanned across the worker fds.
 * Attention, the norms and the sampling are not run, so the token wall it reports is the
 * NPU side's floor for a decode step, not a decode step.
 *
 * Before the timed tokens, the first layer's calls and the LM head are each scored once
 * against a host reference: int8 exactly (int32 out), fp16 by cosine (fp16 out).
 *
 * Per token it reports the wall, the process CPU time (every thread), and the weight bytes
 * read. Per distinct call shape it reports the median call time inside the sequence, and a
 * least-squares fit of call time against weight bytes over those shapes: the intercept is
 * what a call costs beyond its weight stream, the slope the stream's rate.
 *
 * The weights are random; timing does not depend on the values. Every weight of one shape
 * is packed from the same host buffer, but each is its own resident copy, so the device
 * reads every byte of every weight a token.
 *
 * Usage: llm_decode_replay_probe fp16|int8 [model [tokens]]     (llama32-3b, 16)
 *   DEC_WORKERS=n  worker fds (default 3)
 *   DEC_FUSE=1     QKV and gate|up as one call each (4 calls a layer, not 7)
 *   DEC_CANON=1    fp16: ROCKET_CTX_TILING_CANONICAL (the tiling a prefill-M pack keeps)
 *
 *   sudo -E ./llm_decode_replay_probe int8 llama32-3b 16
 *
 * Exit: 0 every scored call within its bar, 1 not (or a call failed), 2 no NPU.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rocket_npu.h"
#include "rocket_matmul.h"

typedef _Float16 f16;

#define M_PAD 4
#define MAXC  8   /* call shapes a layer */

typedef struct { const char *name; int d, kv, ffn, vocab, L; } model_t;
static const model_t MODELS[] = {
    { "llama32-3b", 3072, 1024, 8192, 128256, 28 },
    { "llama32-1b", 2048,  512, 8192, 128256, 16 },
};

typedef struct { int K, N; const char *tag; } shape_t;

static double now_ms(clockid_t c)
{
    struct timespec t;
    clock_gettime(c, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
#define WALL() now_ms(CLOCK_MONOTONIC)
#define CPU()  now_ms(CLOCK_PROCESS_CPUTIME_ID)

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n)
{
    qsort(v, n, sizeof *v, cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static uint32_t g_seed = 0x5eed;
static float urand(void)   /* uniform in [-1, 1) */
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)(g_seed >> 8) / 8388608.0f - 1.0f;
}

static int layer_shapes(const model_t *m, int fuse, shape_t *s)
{
    int n = 0;
    if (fuse) {
        s[n++] = (shape_t){ m->d, m->d + 2 * m->kv, "qkv" };
        s[n++] = (shape_t){ m->d, m->d, "o" };
        s[n++] = (shape_t){ m->d, 2 * m->ffn, "gate|up" };
        s[n++] = (shape_t){ m->ffn, m->d, "down" };
    } else {
        s[n++] = (shape_t){ m->d, m->d, "q" };
        s[n++] = (shape_t){ m->d, m->kv, "k" };
        s[n++] = (shape_t){ m->d, m->kv, "v" };
        s[n++] = (shape_t){ m->d, m->d, "o" };
        s[n++] = (shape_t){ m->d, m->ffn, "gate" };
        s[n++] = (shape_t){ m->d, m->ffn, "up" };
        s[n++] = (shape_t){ m->ffn, m->d, "down" };
    }
    return n;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s fp16|int8 [model [tokens]]\n", argv[0]);
        return 1;
    }
    const int i8 = !strcmp(argv[1], "int8");
    if (!i8 && strcmp(argv[1], "fp16")) { fprintf(stderr, "dtype %s?\n", argv[1]); return 1; }
    const model_t *m = &MODELS[0];
    if (argc > 2) {
        m = NULL;
        for (size_t i = 0; i < sizeof MODELS / sizeof MODELS[0]; i++)
            if (!strcmp(argv[2], MODELS[i].name)) m = &MODELS[i];
        if (!m) { fprintf(stderr, "model %s?\n", argv[2]); return 1; }
    }
    const int T = argc > 3 && atoi(argv[3]) > 0 ? atoi(argv[3]) : 16;
    const char *e;
    const int W = (e = getenv("DEC_WORKERS")) ? atoi(e) : 3;
    const int fuse = (e = getenv("DEC_FUSE")) ? atoi(e) > 0 : 0;
    const int canon = (e = getenv("DEC_CANON")) ? atoi(e) > 0 : 0;

    int fd = rocket_open();
    if (fd < 0) { fprintf(stderr, "no NPU (%d) -> SKIP\n", fd); return 2; }
    rocket_close(fd);

    shape_t ls[MAXC];
    const int nl = layer_shapes(m, fuse, ls);
    const int nc = nl + 1;                         /* distinct shapes: the layer's, the head */
    shape_t sh[MAXC + 1];
    memcpy(sh, ls, nl * sizeof *sh);
    sh[nl] = (shape_t){ m->d, m->vocab, "lm_head" };
    const int ncalls = m->L * nl + 1;
    const int es = i8 ? 1 : 2;

    size_t maxkn = 0, maxk = 0, maxn = 0;
    double tok_bytes = 0;
    for (int i = 0; i < nc; i++) {
        size_t kn = (size_t)sh[i].K * sh[i].N;
        if (kn > maxkn) maxkn = kn;
        if ((size_t)sh[i].K > maxk) maxk = sh[i].K;
        if ((size_t)sh[i].N > maxn) maxn = sh[i].N;
        tok_bytes += (double)kn * es * (i < nl ? m->L : 1);
    }
    printf("model %s dtype %s workers %d fuse %d canon %d calls/token %d weight %.1f MB/token\n",
           m->name, argv[1], W, fuse, canon, ncalls, tok_bytes / 1e6);

    /* host source buffers: one weight buffer of the largest shape, one input, one output */
    void *Bsrc = malloc(maxkn * es);
    void *A = calloc((size_t)M_PAD * maxk, es);
    void *C = malloc((size_t)M_PAD * maxn * (i8 ? 4 : 2));
    if (!Bsrc || !A || !C) { fprintf(stderr, "host alloc\n"); return 1; }
    if (i8) {
        int8_t *b = Bsrc, *a = A;
        for (size_t i = 0; i < maxkn; i++) b[i] = (int8_t)lrintf(urand() * 127.0f);
        for (size_t k = 0; k < maxk; k++) a[k] = (int8_t)lrintf(urand() * 127.0f);
    } else {
        f16 *b = Bsrc, *a = A;
        for (size_t i = 0; i < maxkn; i++) b[i] = (f16)(urand() * 0.05f);
        for (size_t k = 0; k < maxk; k++) a[k] = (f16)urand();
    }

    /* contexts and resident weights: w[l*nl + c] for the layers, w[L*nl] the head */
    rocket_ctx *fctx = NULL;
    rocket_i8_ctx *ictx = NULL;
    if (i8) ictx = rocket_i8_ctx_create(W);
    else    fctx = canon ? rocket_ctx_create_ex(W, ROCKET_CTX_TILING_CANONICAL) : rocket_ctx_create(W);
    if (!ictx && !fctx) { fprintf(stderr, "ctx\n"); return 1; }
    void **w = calloc(ncalls, sizeof *w);
    int *wshape = calloc(ncalls, sizeof *wshape);
    double tp = WALL();
    for (int j = 0; j < ncalls; j++) {
        const int c = j < m->L * nl ? j % nl : nl;
        wshape[j] = c;
        const int K = sh[c].K, N = sh[c].N;
        w[j] = i8 ? (void *)rocket_i8_weights_pack(ictx, M_PAD, K, N, Bsrc)
                  : (void *)rocket_weights_pack(fctx, M_PAD, K, N, Bsrc);
        if (!w[j]) { fprintf(stderr, "pack %d (%s K %d N %d) failed\n", j, sh[c].tag, K, N); return 1; }
    }
    printf("packed %d weights in %.1f s\n", ncalls, (WALL() - tp) / 1e3);

#define CALL(j) (i8 ? rocket_matmul_int8_prepacked(ictx, M_PAD, sh[wshape[j]].K, sh[wshape[j]].N, \
                                                   A, C, (rocket_i8_weights *)w[j])          \
                    : rocket_matmul_fp16_prepacked(fctx, M_PAD, sh[wshape[j]].K, sh[wshape[j]].N, \
                                                   A, C, (rocket_weights *)w[j]))

    /* score each distinct shape once: layer 0's calls and the head */
    int fail = 0;
    for (int c = 0; c < nc; c++) {
        const int j = c < nl ? c : m->L * nl;
        const int K = sh[c].K, N = sh[c].N;
        int r = CALL(j);
        if (r) { fprintf(stderr, "%s: call %d\n", sh[c].tag, r); fail = 1; continue; }
        long nbad = 0;
        double dot = 0, na = 0, nb = 0;
        for (int n = 0; n < N; n++) {
            if (i8) {
                const int8_t *b = (const int8_t *)Bsrc + (size_t)n * K, *a = A;
                int64_t s = 0;
                for (int k = 0; k < K; k++) s += (int32_t)a[k] * b[k];
                if ((int32_t)s != ((const int32_t *)C)[n]) nbad++;
            } else {
                const f16 *b = (const f16 *)Bsrc + (size_t)n * K, *a = A;
                double s = 0;
                for (int k = 0; k < K; k++) s += (double)a[k] * (double)b[k];
                double g = (double)((const f16 *)C)[n];
                dot += s * g; na += s * s; nb += g * g;
            }
        }
        if (i8) {
            printf("score %-8s K %-5d N %-6d exact %s (%ld wrong)\n", sh[c].tag, K, N,
                   nbad ? "NO" : "yes", nbad);
            if (nbad) fail = 1;
        } else {
            const double cos = dot / sqrt(na * nb);
            printf("score %-8s K %-5d N %-6d cos %.6f\n", sh[c].tag, K, N, cos);
            if (!(cos >= 0.9999)) fail = 1;
        }
    }
    if (fail) { printf("RESULT FAIL scoring\n"); return 1; }

    /* timing: 3 warm tokens, then T */
    double *tw = malloc(T * sizeof *tw), *tc = malloc(T * sizeof *tc);
    double **pc = malloc(nc * sizeof *pc);
    int *npc = calloc(nc, sizeof *npc);
    for (int c = 0; c < nc; c++) pc[c] = malloc((size_t)T * (c < nl ? m->L : 1) * sizeof **pc);
    for (int t = -3; t < T; t++) {
        const double w0 = WALL(), c0 = CPU();
        for (int j = 0; j < ncalls; j++) {
            const double t0 = WALL();
            int r = CALL(j);
            const double dt = WALL() - t0;
            if (r) { fprintf(stderr, "token %d call %d: %d\n", t, j, r); return 1; }
            if (t >= 0) { const int c = wshape[j]; pc[c][npc[c]++] = dt; }
        }
        if (t >= 0) { tw[t] = WALL() - w0; tc[t] = CPU() - c0; }
    }

    double sx = 0, sy = 0, sxx = 0, sxy = 0, sum_med = 0;
    for (int c = 0; c < nc; c++) {
        const double mb = (double)sh[c].K * sh[c].N * es / 1e6, ms = median(pc[c], npc[c]);
        const int per_tok = c < nl ? m->L : 1;
        sum_med += ms * per_tok;
        printf("  %-8s K %-5d N %-6d %8.2f MB  x%-3d %8.3f ms  %6.2f GB/s\n", sh[c].tag, sh[c].K,
               sh[c].N, mb, per_tok, ms, mb / ms);
        sx += mb; sy += ms; sxx += mb * mb; sxy += mb * ms;
    }
    const double slope = (nc * sxy - sx * sy) / (nc * sxx - sx * sx), icpt = (sy - slope * sx) / nc;
    double tmin = tw[0];
    for (int t = 1; t < T; t++) if (tw[t] < tmin) tmin = tw[t];
    const double tmed = median(tw, T), cmed = median(tc, T);
    printf("RESULT %s %s workers %d fuse %d canon %d tokens %d calls %d MB %.1f tok_med_ms %.2f "
           "tok_min_ms %.2f tok_per_s %.2f eff_GBps %.2f sum_call_med_ms %.2f cpu_core_ms %.2f "
           "fixed_ms %.4f stream_GBps %.2f\n",
           m->name, argv[1], W, fuse, canon, T, ncalls, tok_bytes / 1e6, tmed, tmin, 1e3 / tmed,
           tok_bytes / 1e6 / tmed, sum_med, cmed, icpt, 1.0 / slope);

    for (int j = 0; j < ncalls; j++) {
        if (i8) rocket_i8_weights_free(ictx, w[j]);
        else    rocket_weights_free(fctx, w[j]);
    }
    if (i8) rocket_i8_ctx_free(ictx); else rocket_ctx_free(fctx);
    return 0;
}
