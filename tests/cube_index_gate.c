// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * cube_index_gate.c — rocket_cube.h's inline index helpers and blocked weight scatters
 * against the out-of-line layout helpers in npu_regcmd.c. Host only, no device.
 *
 * regcmd_golden_gate pins feature_index() and weight_*() to recorded hashes; this holds
 * every inline wrapper the pack and readback loops use to the out-of-line helper for the
 * same cube, element by element, so the two cannot drift apart without a host failure.
 * It then runs the blocked weight scatters (MM_WT_SCATTER at each granule that uses it,
 * and the int4 nibble scatter) against a per-element scatter through the index helper,
 * which is what checks the row-base and block-stride arithmetic the blocked forms add.
 * The feature scatters (four rows together) and the output readbacks run the same way, on
 * a host with NEON through their vector forms, tails included.
 *
 * The contraction lengths cover one block, several, and every remainder class a tail
 * takes; the kernel counts cross each kernel-group boundary.
 *
 * Exit 0 when every case matches, 1 otherwise.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "npu_matmul.h"
#include "rocket_cube.h"

static const int KLEN[] = { 1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 100, 128, 160, 257 };
static const int NCNT[] = { 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129 };
#define NKL (int)(sizeof KLEN / sizeof KLEN[0])
#define NNC (int)(sizeof NCNT / sizeof NCNT[0])

static int fails;

static void report(const char *what, int a, int b, int c, size_t got, size_t want)
{
    if (fails++ < 20)
        fprintf(stderr, "FAIL %s (%d, %d, %d): %zu, want %zu\n", what, a, b, c, got, want);
}

/* ---- the feature cubes against feature_index() at W = 1 ---------------------------- */

static void check_cubes(void)
{
    static const struct {
        const char *name;
        size_t (*fn)(int, int, int);
        int g;
    } C[] = {
        { "feat_idx", feat_idx, 8 },          { "feat_idx_i8", feat_idx_i8, 16 },
        { "feat_idx_i4", feat_idx_i4, 32 },   { "feat_idx_i16", feat_idx_i16, 8 },
        { "feat_idx_tf32", feat_idx_tf32, 4 }, { "out_idx_i8", out_idx_i8, 4 },
        { "out_idx_i4", out_idx_i4, 8 },      { "out_idx_i16", out_idx_i16, 4 },
    };
    static const int HS[] = { 1, 3, 4, 5, 17, 64 };
    for (size_t f = 0; f < sizeof C / sizeof C[0]; f++)
        for (size_t t = 0; t < sizeof HS / sizeof HS[0]; t++)
            for (int ci = 0; ci < NKL; ci++) {
                int H = HS[t], CH = KLEN[ci];
                for (int n = 1; n <= CH; n++)
                    for (int h = 1; h <= H; h++) {
                        size_t want = (size_t)feature_index(CH, H, 1, C[f].g, n, h, 1);
                        size_t got = C[f].fn(H, n, h);
                        if (got != want) report(C[f].name, H, n, h, got, want);
                    }
            }
}

/* ---- the weight cubes against weight_*() ------------------------------------------- */

static void check_weights(void)
{
    static const struct {
        const char *name;
        size_t (*fn)(int, int, int);
        int (*ref)(int, int, int);
    } W[] = {
        { "wt_idx", wt_idx, gemm_weight_index_fp16 },
        { "wt_idx_i8", wt_idx_i8, gemm_weight_index_int8 },
        { "wt_idx_i4", wt_idx_i4, gemm_weight_index_int4 },
        { "wt_idx_i16", wt_idx_i16, gemm_weight_index_int16 },
        { "wt_idx_tf32", wt_idx_tf32, gemm_weight_index_tf32 },
    };
    for (size_t f = 0; f < sizeof W / sizeof W[0]; f++)
        for (int ki = 0; ki < NKL; ki++)
            for (int ni = 0; ni < NNC; ni++) {
                int K = KLEN[ki], N = NCNT[ni];
                for (int n = 1; n <= N; n++)
                    for (int k = 1; k <= K; k++) {
                        size_t want = (size_t)W[f].ref(K, n, k);
                        size_t got = W[f].fn(K, n, k);
                        if (got != want) report(W[f].name, K, n, k, got, want);
                    }
            }
}

/* ---- the blocked weight scatters against a per-element scatter ---------------------- */

static uint32_t rng = 20261108u;
static uint32_t next(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

/* The cube's extent: N rounded up to its kernel group, K to its contraction group. */
static size_t cube_elems(int N, int K, int ng, int kg)
{
    return (size_t)((N + ng - 1) / ng * ng) * (size_t)((K + kg - 1) / kg * kg);
}

#define CHECK_WT_SCATTER(T, KG, NG, IDX, NAME)                                            \
    do {                                                                                  \
        for (int ki = 0; ki < NKL; ki++)                                                  \
            for (int ni = 0; ni < NNC; ni++) {                                            \
                int K = KLEN[ki], N = NCNT[ni];                                           \
                size_t ne = cube_elems(N, K, NG, KG);                                     \
                T *src = malloc((size_t)N * K * sizeof(T));                               \
                T *got = malloc(ne * sizeof(T)), *ref = malloc(ne * sizeof(T));           \
                for (size_t i = 0; i < (size_t)N * K; i++) src[i] = (T)(next() & 0x7f);   \
                memset(got, 0xA5, ne * sizeof(T));                                        \
                memset(ref, 0xA5, ne * sizeof(T));                                       \
                for (int n = 1; n <= N; n++)                                              \
                    for (int k = 1; k <= K; k++)                                          \
                        ref[IDX(K, n, k)] = src[(size_t)(n - 1) * K + (k - 1)];           \
                MM_WT_SCATTER(T, T, KG, NG, IDX, got, src, K, 0, 0, N, K, MM_ID);         \
                if (memcmp(got, ref, ne * sizeof(T))) report(NAME, K, N, 0, 1, 0);        \
                free(src); free(got); free(ref);                                          \
            }                                                                             \
    } while (0)

static void check_i4_scatter(void)
{
    for (int ki = 0; ki < NKL; ki++)
        for (int ni = 0; ni < NNC; ni++) {
            int K = KLEN[ki], N = NCNT[ni];
            size_t bytes = cube_elems(N, K, 64, 32) / 2;
            int8_t *src = malloc((size_t)N * K);
            uint8_t *got = malloc(bytes), *ref = malloc(bytes);
            for (size_t i = 0; i < (size_t)N * K; i++) src[i] = (int8_t)((int)(next() & 0xf) - 8);
            memset(got, 0, bytes);
            memset(ref, 0, bytes);
            for (int n = 1; n <= N; n++)
                for (int k = 1; k <= K; k++)
                    put_nib(ref, wt_idx_i4(K, n, k), src[(size_t)(n - 1) * K + (k - 1)]);
            i4_wt_scatter(got, src, (size_t)K, 0, 0, N, K);
            if (memcmp(got, ref, bytes)) report("i4_wt_scatter", K, N, 0, 1, 0);
            free(src); free(got); free(ref);
        }
}

/* ---- the feature scatters and the readbacks against a per-element loop --------------- */

static const int HROWS[] = { 1, 2, 3, 4, 5, 7, 8, 12, 13, 36, 72 };
#define NHR (int)(sizeof HROWS / sizeof HROWS[0])
static const int COLS[] = { 1, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 40, 64, 65, 100 };
#define NCO (int)(sizeof COLS / sizeof COLS[0])

#define CHECK_FEAT_SCATTER(T, G, IDX, NAME, CALL)                                         \
    do {                                                                                  \
        for (int hi = 0; hi < NHR; hi++)                                                  \
            for (int ci = 0; ci < NCO; ci++) {                                            \
                const int H = HROWS[hi], W = COLS[ci], S = W + 11, m0 = 2, k0 = 3;        \
                const size_t ns = (size_t)(H + m0) * S, nc = (size_t)((W + G - 1) / G * G) * H; \
                T *src = malloc(ns * sizeof(T)), *got = calloc(nc, sizeof(T)), *want = calloc(nc, sizeof(T)); \
                for (size_t z = 0; z < ns; z++) src[z] = (T)((next() & 0xFF) - 128);      \
                for (int h = 1; h <= H; h++)                                              \
                    for (int c = 1; c <= W; c++)                                          \
                        want[IDX(H, c, h)] = src[(size_t)(m0 + h - 1) * S + k0 + c - 1];  \
                CALL;                                                                     \
                if (memcmp(got, want, nc * sizeof(T))) report(NAME, H, W, S, 0, 1);       \
                free(src); free(got); free(want);                                         \
            }                                                                             \
    } while (0)

static void check_feat_scatters(void)
{
    CHECK_FEAT_SCATTER(_Float16, 8, feat_idx, "cube_feat_scatter_f16",
                       cube_feat_scatter_f16(got, src, (size_t)S, m0, k0, H, W));
    CHECK_FEAT_SCATTER(int8_t, 16, feat_idx_i8, "MM_CUBE_SCATTER i8",
                       MM_CUBE_SCATTER(int8_t, int8_t, 16, feat_idx_i8, got, src, S, m0, k0, H, W, MM_ID));
    CHECK_FEAT_SCATTER(int16_t, 8, feat_idx_i16, "MM_CUBE_SCATTER i16",
                       MM_CUBE_SCATTER(int16_t, int16_t, 8, feat_idx_i16, got, src, S, m0, k0, H, W, MM_ID));
    CHECK_FEAT_SCATTER(float, 4, feat_idx_tf32, "MM_CUBE_SCATTER tf32",
                       MM_CUBE_SCATTER(float, float, 4, feat_idx_tf32, got, src, S, m0, k0, H, W, MM_ID));
    /* int4: nibble positions, K a multiple of 32 plus a tail. */
    for (int hi = 0; hi < NHR; hi++)
        for (int W = 1; W <= 130; W += (W % 32 == 31 || W % 32 == 0) ? 1 : 10) {
            const int H = HROWS[hi], S = W + 5;
            const size_t ns = (size_t)(H + 1) * S, nc = ((size_t)((W + 31) / 32 * 32) * H + 1) / 2;
            int8_t *src = malloc(ns); uint8_t *got = calloc(nc, 1), *want = calloc(nc, 1);
            for (size_t z = 0; z < ns; z++) src[z] = (int8_t)((int)(next() % 15) - 7);
            for (int h = 1; h <= H; h++)
                for (int c = 1; c <= W; c++) put_nib(want, feat_idx_i4(H, c, h), src[(size_t)h * S + 2 + c - 1]);
            i4_feat_scatter(got, src, (size_t)S, 1, 2, H, W);
            if (memcmp(got, want, nc)) report("i4_feat_scatter", H, W, S, 0, 1);
            free(src); free(got); free(want);
        }
}

static void check_readbacks(void)
{
    for (int hi = 0; hi < NHR; hi++)
        for (int ci = 0; ci < NCO; ci++) {
            const int H = HROWS[hi], W = COLS[ci], L = W + 9, nG = 3, g = 1, m0 = 1, c0 = 4;
            const size_t no = (size_t)(H + m0) * L, nc = (size_t)((W + 15) / 16 * 16) * H;
            int32_t *q = malloc(nc * 4); int16_t *hq = malloc(nc * 2); float *fq = malloc(nc * 4);
            for (size_t z = 0; z < nc; z++) {
                q[z] = (int32_t)(next() * 2654435761u); hq[z] = (int16_t)next();
                fq[z] = ((float)(int)(next() & 0xFFFFF) - 5e5f) * 1.7e-3f;
            }
            float *as = malloc((size_t)(H + m0) * nG * 4), *bs = malloc((size_t)(W + c0) * 4);
            for (int z = 0; z < (H + m0) * nG; z++) as[z] = (float)(1 + (next() & 0xFFFF)) * 3.1e-5f;
            for (int z = 0; z < W + c0; z++) bs[z] = (float)(1 + (next() & 0xFFFF)) * 2.3e-6f;
            int32_t *a0 = malloc(no * 4), *a1 = malloc(no * 4);
            int64_t *l0 = malloc(no * 8), *l1 = malloc(no * 8);
            double *d0 = malloc(no * 8), *d1 = malloc(no * 8);
            float *f0 = malloc(no * 4), *f1 = malloc(no * 4);
            for (int add = 0; add < 2; add++) {
                for (size_t z = 0; z < no; z++) a0[z] = a1[z] = (int32_t)(next() * 2654435761u);
                for (int h = 0; h < H; h++)
                    for (int c = 0; c < W; c++) {
                        uint32_t v = (uint32_t)q[out_idx_i8(H, c + 1, h + 1)], *o = (uint32_t *)a0 + (size_t)h * L + c;
                        *o = add ? *o + v : v;
                    }
                cube_gather_i32(a1, (size_t)L, q, H, W, add);
                if (memcmp(a0, a1, no * 4)) report("cube_gather_i32", H, W, add, 0, 1);
            }
            for (size_t z = 0; z < no; z++) {
                l0[z] = l1[z] = (int64_t)next() * 1000003 - 5; d0[z] = d1[z] = (double)(int)next() * 1.3e-3;
                f0[z] = f1[z] = (float)(int)next() * 1.1e-4f;
            }
            for (int h = 0; h < H; h++)
                for (int c = 0; c < W; c++) {
                    l0[(size_t)h * L + c] += hq[out_idx_i4(H, c + 1, h + 1)];
                    d0[(size_t)h * L + c] += (double)fq[out_idx_i16(H, c + 1, h + 1)];
                }
            cube_gather_acc_i16(l1, (size_t)L, hq, H, W);
            if (memcmp(l0, l1, no * 8)) report("cube_gather_acc_i16", H, W, 0, 0, 1);
            cube_gather_acc_f32(d1, (size_t)L, fq, H, W);
            if (memcmp(d0, d1, no * 8)) report("cube_gather_acc_f32", H, W, 0, 0, 1);
            /* Group-wise: a*b rounded, then one fused multiply-add. */
            for (int kind = 0; kind < 2; kind++) {
                for (size_t z = 0; z < no; z++) f0[z] = f1[z] = (float)(int)next() * 1.1e-4f;
                float big = 0.f;   /* the largest term, which bounds an uncontracted sum's error */
                for (int h = 0; h < H; h++)
                    for (int c = 0; c < W; c++) {
                        const float v = kind ? (float)hq[out_idx_i4(H, c + 1, h + 1)]
                                             : (float)q[out_idx_i8(H, c + 1, h + 1)];
                        volatile float ab = as[(size_t)(m0 + h) * nG + g] * bs[c0 + c];
                        float *o = f0 + (size_t)(m0 + h) * L + c0 + c;
                        if (fabsf(ab * v) > big) big = fabsf(ab * v);
                        if (fabsf(*o) > big) big = fabsf(*o);
                        *o = fmaf(ab, v, *o);
                    }
                if (kind) cube_gather_acc_gw_i16(f1, L, hq, H, W, m0, c0, as, nG, g, bs + c0);
                else      cube_gather_acc_gw_i32(f1, L, q, H, W, m0, c0, as, nG, g, bs + c0);
#if defined(__aarch64__)   /* elsewhere the scalar form may not contract */
                if (memcmp(f0, f1, no * 4)) report(kind ? "cube_gather_acc_gw_i16" : "cube_gather_acc_gw_i32", H, W, 0, 0, 1);
#else
                for (size_t z = 0; z < no; z++)
                    if (fabsf(f0[z] - f1[z]) > 1e-6f * big) {
                        report(kind ? "cube_gather_acc_gw_i16" : "cube_gather_acc_gw_i32", H, W, 0, 0, 1); break; }
#endif
            }
            free(q); free(hq); free(fq); free(as); free(bs); free(a0); free(a1);
            free(l0); free(l1); free(d0); free(d1); free(f0); free(f1);
        }
}

int main(void)
{
    check_cubes();
    check_weights();
    if (fails) {   /* the scatter checks index through these helpers; a wrong one can write past the cube */
        fprintf(stderr, "cube_index_gate: %d index mismatch(es); scatters not run\n", fails);
        return 1;
    }
    CHECK_WT_SCATTER(int8_t, 32, 32, wt_idx_i8, "MM_WT_SCATTER int8");
    CHECK_WT_SCATTER(uint16_t, 32, 16, wt_idx_i16, "MM_WT_SCATTER int16");
    CHECK_WT_SCATTER(float, 16, 16, wt_idx_tf32, "MM_WT_SCATTER tf32");
    check_i4_scatter();
    check_feat_scatters();
    check_readbacks();
    if (fails) {
        fprintf(stderr, "cube_index_gate: %d mismatch(es)\n", fails);
        return 1;
    }
    printf("cube_index_gate: every inline index, scatter and readback matches\n");
    return 0;
}
