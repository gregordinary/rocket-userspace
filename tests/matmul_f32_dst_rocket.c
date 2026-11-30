// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * matmul_f32_dst_rocket.c — the fp32-destination matmuls (rocket_matmul_fp16_prepacked_f32,
 * rocket_matmul_fp16_stream_f32) against the fp16 entries.
 *
 * Every element must be exactly (float)C[m][n] * row_scale[m] of the fp16 entry's C, over one
 * and several destinations (a fused weight's members), destination strides wider than the
 * columns, and a live row count below M. Rows past it and the gaps between rows must keep the
 * caller's bytes. The float cores differ on output lane 0 (n % 16 == 0), and the driver places
 * a job by load, so an element there may differ by one fp16 step and is compared that way.
 *
 * The caller's environment picks the submit form (ROCKET_KACC, ROCKET_KACC_CHAIN, ROCKET_MM_PIPE,
 * ROCKET_BATCH_SUBMIT); the twins in CMakeLists.txt run the host-summed and chained ones.
 *
 * Exit 0 when every case matches, 1 otherwise, 2 without a device.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocket_matmul.h"
#include "rocket_npu.h"

static uint32_t rng = 1130u;
static float frand(void) { rng = rng * 1664525u + 1013904223u; return (float)((rng >> 8) & 0xFFFF) / 32768.f - 1.f; }
static int fails, cases;

static int32_t step(_Float16 x)
{
    uint16_t b; memcpy(&b, &x, 2);
    return (b & 0x8000) ? -(int32_t)(b & 0x7fff) : (int32_t)b;
}

/* dst against C16 * scale. Members' columns are `Ns`, in order. */
static void compare(const char *what, int M, int live, const _Float16 *C16, int Ntot, int nd,
                    const int *Ns, float *const *C, const size_t *ldc, const float *scale)
{
    int base = 0, bad = 0;
    for (int i = 0; i < nd; i++) {
        for (int m = 0; m < M; m++)
            for (size_t j = 0; j < ldc[i]; j++) {
                const float got = C[i][(size_t)m * ldc[i] + j];
                int ok;
                if (m >= live || j >= (size_t)Ns[i]) {
                    ok = got == -77.f;                      /* the caller's fill, untouched */
                } else {
                    const _Float16 want = C16[(size_t)m * Ntot + base + (int)j];
                    ok = got == (float)want * scale[m];
                    if (!ok && (base + (int)j) % 16 == 0)
                        ok = abs(step((_Float16)(got / scale[m])) - step(want)) <= 1;
                }
                if (!ok && bad++ < 3)
                    fprintf(stderr, "  %s: dst %d row %d col %zu: %g\n", what, i, m, j, (double)got);
            }
        base += Ns[i];
    }
    cases++;
    if (bad) { fails++; fprintf(stderr, "FAIL %s: %d wrong\n", what, bad); }
}

static void run(rocket_ctx *ctx, rocket_stream *st, int M, int live, int K, int nd, const int *Ns)
{
    int N = 0;
    for (int i = 0; i < nd; i++) N += Ns[i];
    _Float16 *A = malloc((size_t)M * K * 2), *B = malloc((size_t)N * K * 2), *C16 = malloc((size_t)M * N * 2);
    float *scale = malloc((size_t)M * 4);
    for (size_t i = 0; i < (size_t)M * K; i++) A[i] = (_Float16)frand();
    for (size_t i = 0; i < (size_t)N * K; i++) B[i] = (_Float16)(frand() * 0.1f);
    for (int m = 0; m < M; m++) scale[m] = 0.37f + 1.9f * fabsf(frand());
    const _Float16 *Bs[ROCKET_MAX_FUSE];
    float *C[ROCKET_MAX_FUSE]; size_t ldc[ROCKET_MAX_FUSE]; rocket_f32_dst d[ROCKET_MAX_FUSE];
    for (int i = 0, b = 0; i < nd; b += Ns[i], i++) {
        Bs[i] = B + (size_t)b * K;
        ldc[i] = (size_t)Ns[i] + (i % 2 ? 24 : 0);
        C[i] = malloc((size_t)M * ldc[i] * 4);
    }
    char what[160];
    for (int route = 0; route < 2; route++) {
        for (int i = 0; i < nd; i++) {
            for (size_t j = 0; j < (size_t)M * ldc[i]; j++) C[i][j] = -77.f;
            d[i] = (rocket_f32_dst){ C[i], Ns[i], ldc[i] };
        }
        snprintf(what, sizeof what, "%s M=%d live=%d K=%d N=%d nd=%d", route ? "stream" : "resident",
                 M, live, K, N, nd);
        int rc, rc2;
        if (route == 0) {
            rocket_weights *w = rocket_weights_pack_seg(ctx, M, K, N, Bs, Ns, nd);
            if (!w) { fprintf(stderr, "FAIL %s: pack\n", what); fails++; break; }
            rc  = rocket_matmul_fp16_prepacked(ctx, M, K, N, A, C16, w);
            rc2 = rocket_matmul_fp16_prepacked_f32(ctx, M, K, N, A, d, nd, live, scale, w);
            /* Destinations that do not cover N, or a live count past M, are refused. */
            if (rocket_matmul_fp16_prepacked_f32(ctx, M, K, N, A, d, nd, M + 1, scale, w) == 0) { fails++; fprintf(stderr, "FAIL %s: live past M accepted\n", what); }
            rocket_f32_dst bad = { C[0], N - 16 > 0 ? N - 16 : N + 16, (size_t)N + 16 };
            if (rocket_matmul_fp16_prepacked_f32(ctx, M, K, N, A, &bad, 1, live, scale, w) == 0) { fails++; fprintf(stderr, "FAIL %s: short destinations accepted\n", what); }
            rocket_weights_free(ctx, w);
        } else {
            rc  = rocket_matmul_fp16_stream_fused(st, M, K, Bs, Ns, nd, A, C16);
            rc2 = rocket_matmul_fp16_stream_f32(st, M, K, Bs, Ns, nd, A, d, nd, live, scale);
        }
        if (rc || rc2) { fprintf(stderr, "FAIL %s: rc %d / %d\n", what, rc, rc2); fails++; continue; }
        compare(what, M, live, C16, N, nd, Ns, C, ldc, scale);
    }
    for (int i = 0; i < nd; i++) free(C[i]);
    free(A); free(B); free(C16); free(scale);
}

int main(void)
{
    int fd = rocket_open();
    if (fd < 0) { printf("SKIP: no NPU\n"); return 2; }
    rocket_close(fd);
    rocket_ctx *ctx = rocket_ctx_create(5);
    rocket_stream *st = rocket_stream_create(5);
    if (!ctx || !st) { printf("SKIP: no context\n"); return 2; }
    run(ctx, st, 512, 512, 3072, 1, (const int[]){ 1024 });
    run(ctx, st, 512, 511, 3072, 3, (const int[]){ 3072, 1024, 1024 });
    run(ctx, st, 256, 253, 1024, 2, (const int[]){ 2048, 64 });
    run(ctx, st, 160, 160, 4096, 2, (const int[]){ 80, 4096 });
    run(ctx, st, 64, 61, 2048, 4, (const int[]){ 64, 112, 64, 512 });
    run(ctx, st, 4, 2, 512, 2, (const int[]){ 64, 128 });
    run(ctx, st, 320, 318, 8192, 1, (const int[]){ 2048 });
    rocket_stream_free(st);
    rocket_ctx_free(ctx);
    printf("matmul_f32_dst_rocket: %d cases, %d failed\n", cases, fails);
    return fails ? 1 : 0;
}
