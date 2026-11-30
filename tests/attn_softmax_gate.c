// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * attn_softmax_gate.c — the attention paths' host softmax (rkt_host_softmax_rows) against an
 * fp64 softmax of the same fp16 scores. Host only, no device; on an AArch64 host it runs the
 * NEON form.
 *
 * Every output must be within one fp16 step of the correctly rounded fp64 result, at every row
 * length the vector loops and their tails split differently, in place and not, with masked
 * (-30000), -inf, all-equal and far-spread scores. A row holding a NaN, or only -inf, must give
 * what the scalar expf loop gives: a NaN score does not become the row's maximum.
 *
 * Exit 0 when every case matches, 1 otherwise.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocket_attn_internal.h"

static uint32_t rng = 20261130u;
static uint32_t next(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static int fails;

static int32_t order(_Float16 x)   /* monotonic integer of an fp16, for a step distance */
{
    uint16_t b; memcpy(&b, &x, 2);
    return (b & 0x8000) ? -(int32_t)(b & 0x7fff) : (int32_t)b;
}

static void check(const char *what, int M, int N, const _Float16 *in, int place)
{
    _Float16 *buf = malloc((size_t)M * N * sizeof *buf);
    double *ref = malloc((size_t)N * sizeof *ref);
    memcpy(buf, in, (size_t)M * N * sizeof *buf);
    _Float16 *out = place ? buf : malloc((size_t)M * N * sizeof *out);
    rkt_host_softmax_rows(M, N, buf, out);
    for (int m = 0; m < M; m++) {
        double mx = -INFINITY, s = 0;
        for (int n = 0; n < N; n++) { double v = in[(size_t)m * N + n]; if (v > mx) mx = v; }
        for (int n = 0; n < N; n++) s += ref[n] = exp((double)in[(size_t)m * N + n] - mx);
        for (int n = 0; n < N; n++) {
            const _Float16 want = (_Float16)(ref[n] / s), got = out[(size_t)m * N + n];
            if (abs(order(want) - order(got)) > 1 && fails++ < 20)
                fprintf(stderr, "FAIL %s M=%d N=%d place=%d (%d,%d): %g, want %g\n", what, M, N, place,
                        m, n, (double)got, (double)want);
        }
    }
    if (out != buf) free(out);
    free(buf); free(ref);
}

/* What the scalar loop gives for a row the softmax has no value for. */
static void check_special(const char *what, int N, const _Float16 *in, int want_all_nan)
{
    _Float16 *out = malloc((size_t)N * sizeof *out);
    rkt_host_softmax_rows(1, N, in, out);
    int nan = 0, zero = 0;
    for (int n = 0; n < N; n++) { if (isnan((float)out[n])) nan++; else if ((float)out[n] == 0.f) zero++; }
    const int in_nan = (int)isnan((float)in[N / 2]);
    if ((want_all_nan ? nan != N : (nan != in_nan || zero != N - in_nan)) && fails++ < 20)
        fprintf(stderr, "FAIL %s N=%d: %d NaN, %d zero\n", what, N, nan, zero);
    free(out);
}

int main(void)
{
    static const int NS[] = { 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 64, 100, 511, 512, 1504, 2048, 2049, 4096 };
    for (size_t t = 0; t < sizeof NS / sizeof *NS; t++) {
        const int N = NS[t], M = 5;
        _Float16 *x = malloc((size_t)M * N * sizeof *x);
        for (int kind = 0; kind < 5; kind++) {
            for (int i = 0; i < M * N; i++) {
                const float u = (float)(int)(next() & 0xFFFF) / 65536.f;
                x[i] = (_Float16)(kind == 0 ? 8.f * u - 4.f
                                : kind == 1 ? ((next() & 3) ? -30000.f : 3.f * u)
                                : kind == 2 ? ((next() & 3) ? 2.f * u : -INFINITY)
                                : kind == 3 ? 1.25f
                                            : 60.f * u - 30.f);
            }
            if (kind == 2) for (int m = 0; m < M; m++) x[(size_t)m * N] = (_Float16)0.5f;
            check("softmax", M, N, x, 0);
            check("softmax", M, N, x, 1);
        }
        for (int i = 0; i < N; i++) x[i] = (_Float16)1.f;
        x[N / 2] = (_Float16)NAN;
        if (N > 1) check_special("one NaN", N, x, 0);
        for (int i = 0; i < N; i++) x[i] = (_Float16)-INFINITY;
        check_special("all -inf", N, x, 1);
        free(x);
    }
    if (fails) { fprintf(stderr, "attn_softmax_gate: %d mismatch(es)\n", fails); return 1; }
    printf("attn_softmax_gate: every row within one fp16 step of the fp64 softmax\n");
    return 0;
}
