// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * arg_guard_gate.c — host-only GATE: the library refuses an argument it cannot serve before it
 * acts on it, and an environment variable set to the empty string reads as unset.
 *
 * Every check runs in a child process, so an unguarded argument that crashes is a failed check
 * rather than the end of the gate. The device is mock_seam.h's. The checks cover
 *
 *   - NULL operands and zero, negative or oversized dimensions at the matmul entries, the
 *     resident packs and the streamed and fan-out forms
 *   - a weight of one kind handed to the entry of the other
 *   - the int4 K-tile cap at M == 1, and the group-wise int4 plan under a tile override
 *   - the extent arithmetic of the conv, pool, transpose and resize helpers
 *   - the emitter's own field bounds and the requant scales it takes
 *   - the model-blob loaders, on headers no encoder should index with
 *   - the scratch arena's overflow and out-of-memory paths, and the fan-out past its pool
 *   - a padded average's divisor-lag check with the allocator failing
 *
 * No NPU and no device file. Exit 0 or 1, never skips.
 */
#undef NDEBUG                       /* the scratch arena's frame count is a debug-build field */
#define _GNU_SOURCE
#include <limits.h>
#include <sys/wait.h>

#include "mock_seam.h"
#include "npu_matmul.h"
#include "npu_requant.h"
#include "rocket_matmul.h"
#include "rocket_matmul_internal.h"
#include "rocket_conv.h"
#include "rocket_fanout.h"
#include "rocket_log.h"
#include "rocket_pool.h"
#include "rocket_reduce.h"
#include "rocket_resize.h"
#include "rocket_sam.h"
#include "rocket_scratch.h"
#include "rocket_siglip.h"

/* Linked with --wrap=malloc: while this is set, every allocation in the library fails. */
static int g_malloc_fails;
void *__real_malloc(size_t n);
void *__wrap_malloc(size_t n);
void *__wrap_malloc(size_t n) { return g_malloc_fails ? NULL : __real_malloc(n); }

static void quiet(rocket_log_level l, const char *t, void *u) { (void)l; (void)t; (void)u; }

/* Run fn in a child. 0 when it returned 1. */
static int g_bad, g_n;
static void check(const char *what, int (*fn)(void))
{
    fflush(stdout);
    g_n++;
    pid_t p = fork();
    if (p == 0) {
        alarm(60);
        if (!getenv("ARG_GUARD_VERBOSE")) rocket_log_set_callback(quiet, NULL);
        _exit(fn() ? 0 : 1);
    }
    int st = 0;
    waitpid(p, &st, 0);
    if (WIFEXITED(st) && WEXITSTATUS(st) == 0) return;
    g_bad++;
    if (WIFSIGNALED(st)) printf("FAIL %s: died on signal %d\n", what, WTERMSIG(st));
    else                 printf("FAIL %s\n", what);
}

/* A failing expectation names itself and fails the check. */
#define T(expr_) do { if (!(expr_)) { printf("    %s:%d: %s\n", __func__, __LINE__, #expr_); fflush(stdout); return 0; } } while (0)

enum { M = 8, K = 192, N = 192 };
static _Float16 f16[N * K];
static float    f32[N * K], f32out[N * K];
static int8_t   i8[N * K];
static int16_t  i16[N * K];
static int32_t  i32[N * K];
static int64_t  i64[N * K];

/* ============================================================================
 * SECTION — matmul
 * ==========================================================================*/

static int oneshot_args(void)
{
    int fd = rocket_open();
    const int ms[] = { 1, M }, dims[] = { 0, -32, 1 << 25 };
    for (int i = 0; i < 2; i++) {
        const int m = ms[i];
        T(rocket_matmul_fp16(fd, m, K, N, NULL, f16, f16) < 0);
        T(rocket_matmul_fp16(fd, m, K, N, f16, NULL, f16) < 0);
        T(rocket_matmul_fp16(fd, m, K, N, f16, f16, NULL) < 0);
        T(rocket_matmul_fp16_f32out(fd, m, K, N, NULL, f16, f32out) < 0);
        T(rocket_matmul_int8(fd, m, K, N, i8, NULL, i32) < 0);
        T(rocket_matmul_int4(fd, m, K, N, i8, i8, NULL) < 0);
        T(rocket_matmul_int4_ex(fd, m, K, N, NULL, i8, i32, 64) < 0);
        T(rocket_matmul_int16_exact(fd, m, K, N, i16, NULL, i64) < 0);
        T(rocket_matmul_bf16(fd, m, K, N, f32, NULL, f32out) < 0);
        T(rocket_matmul_tf32(fd, m, K, N, NULL, f32, f32out) < 0);
        for (int d = 0; d < 3; d++) {
            T(rocket_matmul_fp16(fd, m, dims[d], N, f16, f16, f16) < 0);
            T(rocket_matmul_fp16(fd, m, K, dims[d], f16, f16, f16) < 0);
            T(rocket_matmul_fp16_f32out(fd, m, dims[d], N, f16, f16, f32out) < 0);
            T(rocket_matmul_int8(fd, m, K, dims[d], i8, i8, i32) < 0);
            T(rocket_matmul_int4_ex(fd, m, dims[d], N, i8, i8, i32, 0) < 0);
            T(rocket_matmul_int16_exact(fd, m, K, dims[d], i16, i16, i64) < 0);
            T(rocket_matmul_bf16(fd, m, dims[d], N, f32, f32, f32out) < 0);
            T(rocket_matmul_tf32(fd, m, K, dims[d], f32, f32, f32out) < 0);
        }
    }
    T(rocket_matmul_fp16(fd, 0, K, N, f16, f16, f16) < 0);
    T(rocket_matmul_int8_groupwise(fd, M, K, N, i8, i8, NULL, f32, f32out, 64) < 0);
    T(rocket_matmul_int8_groupwise(fd, M, K, N, i8, i8, f32, f32, NULL, 64) < 0);
    T(rocket_matmul_int4_groupwise(fd, M, K, N, i8, i8, f32, NULL, f32out, 64) < 0);
    T(mock_submits == 0);
    return 1;
}
static int fanout_args(void)
{
    T(rocket_matmul_fp16_mt(M, K, 0, f16, f16, f16, 3) < 0);
    T(rocket_matmul_fp16_mt(M, K, -16, f16, f16, f16, 3) < 0);
    T(rocket_matmul_fp16_mt(M, K, N, f16, f16, NULL, 3) < 0);
    T(rocket_matmul_bf16_mt(M, K, 0, f32, f32, f32out, 3) < 0);
    T(rocket_matmul_bf16_mt(0, K, N, f32, f32, f32out, 3) < 0);
    T(rocket_matmul_bf16_mt(M, K, N, NULL, f32, f32out, 3) < 0);
    return 1;
}
static int stream_args(void)
{
    rocket_stream *s = rocket_stream_create(2);
    rocket_bf16_stream *b = rocket_bf16_stream_create(2);
    T(s && b);
    T(rocket_matmul_fp16_stream(s, M, K, 0, f16, f16, f16) < 0);
    T(rocket_matmul_fp16_stream(s, M, K, -16, f16, f16, f16) < 0);
    T(rocket_matmul_fp16_stream(s, M, K, N, f16, NULL, f16) < 0);
    T(rocket_matmul_fp16_stream(s, M, K, N, NULL, f16, f16) < 0);
    const _Float16 *Bs[2] = { f16, f16 };
    const int Ns[2] = { INT_MAX, 64 };
    T(rocket_matmul_fp16_stream_fused(s, M, K, Bs, Ns, 2, f16, f16) < 0);
    T(rocket_matmul_fp16_stream_fused(s, M, K, NULL, Ns, 2, f16, f16) < 0);
    T(rocket_matmul_bf16_stream(b, M, K, 0, f32, f32, f32out) < 0);
    T(rocket_matmul_bf16_stream(b, M, K, N, f32, f32, NULL) < 0);
    rocket_stream_free(s);
    rocket_bf16_stream_free(b);
    return 1;
}
static int resident_args(void)
{
    rocket_ctx *c = rocket_ctx_create(2);
    T(c);
    T(!rocket_weights_pack(c, M, K, 0, f16));
    T(!rocket_weights_pack(c, M, K, -64, f16));
    T(!rocket_weights_pack(c, -4, K, N, f16));
    const _Float16 *Bs[2] = { f16, f16 };
    const int Ns[2] = { INT_MAX, 64 };
    T(!rocket_weights_pack_seg(c, M, K, 48, Bs, Ns, 2));
    rocket_weights *w = rocket_weights_pack(c, M, K, N, f16);
    T(w);
    T(rocket_matmul_fp16_prepacked(c, M, K, N, NULL, f16, w) < 0);
    T(rocket_matmul_fp16_prepacked(c, M, K, N, f16, NULL, w) < 0);
    rocket_weights_free(c, w);
    rocket_ctx_free(c);

    rocket_i8_ctx *x = rocket_i8_ctx_create(2);
    T(x);
    T(!rocket_i8_weights_pack(x, M, K, 0, i8));
    T(!rocket_i8_weights_pack(x, M, K, -64, i8));
    T(!rocket_i8_weights_pack(x, M, 0, N, i8));
    T(!rocket_i8_weights_pack(x, 0, K, N, i8));
    T(!rocket_i8_weights_pack(x, M, K, N, NULL));
    T(!rocket_i8_weights_pack_gw(x, M, K, -64, i8, 64));
    T(!rocket_i8_weights_pack_gw(x, M, K, N, NULL, 64));
    rocket_i8_ctx_free(x);

    rocket_i4_ctx *y = rocket_i4_ctx_create(2);
    T(y);
    T(!rocket_i4_weights_pack(y, M, K, 0, i8));
    T(!rocket_i4_weights_pack(y, M, K, -64, i8));
    T(!rocket_i4_weights_pack(y, M, -32, N, i8));
    T(!rocket_i4_weights_pack(y, M, K, N, NULL));
    T(!rocket_i4_weights_pack_gw(y, M, K, -64, i8, 64));
    T(!rocket_i4_weights_pack_gw(y, M, K, N, NULL, 64));
    rocket_i4_ctx_free(y);
    return 1;
}
/* A group-wise weight at the per-channel int4 entry, whose scratch holds no accumulator. */
static int int4_weight_kind(void)
{
    rocket_i4_ctx *x = rocket_i4_ctx_create(2);
    T(x);
    rocket_i4_weights *g = rocket_i4_weights_pack_gw(x, M, K, N, i8, 64);
    rocket_i4_weights *w = rocket_i4_weights_pack(x, M, K, N, i8);
    T(g && w);
    T(rocket_matmul_int4_prepacked(x, M, K, N, i8, i32, g) < 0);
    T(rocket_matmul_int4_prepacked_gw(x, M, K, N, i8, f32, f32, f32out, w) < 0);
    T(rocket_matmul_int4_prepacked(x, M, K, N, NULL, i32, w) < 0);
    T(rocket_matmul_int4_prepacked(x, M, K, N, i8, NULL, w) < 0);
    T(rocket_matmul_int4_prepacked_gw(x, M, K, N, i8, NULL, f32, f32out, g) < 0);
    T(rocket_matmul_int4_prepacked_gw(x, M, K, N, i8, f32, f32, NULL, g) < 0);
    T(rocket_matmul_int4_prepacked(x, M, K, N, i8, i32, w) == 0);
    rocket_i4_weights_free(x, g); rocket_i4_weights_free(x, w);
    rocket_i4_ctx_free(x);
    return 1;
}
/* The K-tile cap holds at every M: a capped call makes K/cap tasks where an uncapped one makes
 * one, at M == 1 as at M == 4. */
static int int4_cap_at_m1(void)
{
    int fd = rocket_open();
    mock_fill = MOCK_FILL_INT;
    uint64_t tasks[4];
    const int cs[4][2] = { { 4, 0 }, { 4, 64 }, { 1, 0 }, { 1, 64 } };
    for (int i = 0; i < 4; i++) {
        rocket_submit_counters_reset();
        T(rocket_matmul_int4_ex(fd, cs[i][0], K, N, i8, i8, i32, cs[i][1]) == 0);
        tasks[i] = rocket_submit_task_count();
    }
    T(tasks[1] == 3 * tasks[0]);
    T(tasks[2] == tasks[0]);
    T(tasks[3] == tasks[1]);
    return 1;
}
/* Under a tile override that leaves the group no room in the CBUF, a K-tile is a divisor of the
 * group: at 4096 columns a 640-wide tile is 40 banks of weights against the 12 there are, and
 * the widest divisor that fits is 160. */
static int int4_group_fit(void)
{
    enum { GK = 640, GN = 4096, GM = 4 };
    setenv("ROCKET_MM_NT", "4096", 1);
    mock_fill = MOCK_FILL_INT;
    int fd = rocket_open();
    int8_t *A = calloc(GM, GK), *B = calloc(GN, GK);
    float *as = calloc(GM, sizeof *as), *bs = calloc(GN, sizeof *bs), *C = calloc(GM * GN, sizeof *C);
    T(A && B && as && bs && C);
    T(rocket_matmul_int4_groupwise(fd, GM, GK, GN, A, B, as, bs, C, GK) == 0);
    T(rocket_submit_task_count() == 4);
    rocket_i4_ctx *x = rocket_i4_ctx_create(1);
    rocket_i4_weights *w = rocket_i4_weights_pack_gw(x, GM, GK, GN, B, GK);
    T(w);
    rocket_submit_counters_reset();
    T(rocket_matmul_int4_prepacked_gw(x, GM, GK, GN, A, as, bs, C, w) == 0);
    T(rocket_submit_task_count() == 4);
    return 1;
}
static int fanout_count;
static pthread_mutex_t fanout_mu = PTHREAD_MUTEX_INITIALIZER;
static void *fanout_one(void *a)
{
    pthread_mutex_lock(&fanout_mu);
    fanout_count += *(int *)a;
    pthread_mutex_unlock(&fanout_mu);
    return NULL;
}
static int fanout_past_pool(void)
{
    int v[ROCKET_FANOUT_MAX_WORKERS + 5];
    const int n = (int)(sizeof v / sizeof v[0]);
    for (int i = 0; i < n; i++) v[i] = 1 << i;
    rocket_fanout_run(n, v, sizeof v[0], fanout_one);
    T(fanout_count == (1 << n) - 1);
    return 1;
}

/* ============================================================================
 * SECTION — extents
 * ==========================================================================*/

static int out_dims(void)
{
    T(rocket_conv_out_dim(224, 3, 2, 1, 1) == 112);
    T(rocket_conv_out_dim(INT_MAX, 1, 1, 255, 1) == INT_MAX);
    T(rocket_conv_out_dim(16, INT_MAX, 1, 0, INT_MAX) == INT_MIN);
    T(rocket_conv_out_dim(16, 3, 0, 0, 1) == 0);
    T(rocket_pool_out_dim(17, 3, 2, 1, 0) == 8);
    T(rocket_pool_out_dim(INT_MAX, 1, 1, INT_MAX, INT_MAX) == INT_MAX);
    T(rocket_pool_out_dim(16, 2, 0, 0, 0) == 0);
    rocket_conv_transpose2d_desc t = { .ih = INT_MAX, .iw = INT_MAX, .kh = 3, .kw = 3,
                                       .stride_y = 4, .stride_x = 4, .dil_y = 1, .dil_x = 1 };
    T(rocket_conv_transpose2d_oh(&t) == INT_MAX && rocket_conv_transpose2d_ow(&t) == INT_MAX);
    rocket_conv2d_desc c = { .ih = 16, .iw = 16, .kh = 3, .kw = 3, .stride_y = INT_MAX,
                             .stride_x = INT_MAX, .dil_y = 1, .dil_x = 1, .oh = INT_MAX,
                             .ow = INT_MAX };
    T(rocket_conv2d_trail_y(&c) == INT_MAX && rocket_conv2d_trail_x(&c) == INT_MAX);
    return 1;
}
static int huge_extents(void)
{
    rocket_pool_desc p = { .c = 8, .ih = INT_MAX, .iw = INT_MAX, .kh = 2, .kw = 2, .stride_y = 2,
                           .stride_x = 2, .method = POOL_METHOD_MAX };
    T(rocket_pool_fp16_plan(&p) < 0);
    T(rocket_pool_int8_rk3576_plan(&p) < 0);
    T(rocket_reduce_feature_fp16(1000, 4, INT_MAX, f16, f32out, 0) < 0);
    T(rocket_cumsum_fp16(1000, INT_MAX, 4, f16, f16, 0, 0) < 0);
    return 1;
}
static int resize_args(void)
{
    const int sc[] = { 0, -2, INT_MAX };
    for (int i = 0; i < 3; i++) {
        T(rocket_upsample_nearest_fp16(-1, f16, f16, 1, 4, 4, sc[i], 2) < 0);
        T(rocket_upsample_nearest_fp16(-1, f16, f16, 1, 4, 4, 2, sc[i]) < 0);
        T(rocket_upsample_bilinear_fp16(-1, f16, f16, 1, 4, 4, sc[i], 2) < 0);
        T(rocket_upsample_bilinear_fp16(-1, f16, f16, 1, 4, 4, 2, sc[i]) < 0);
        T(rocket_upsample_bilinear_fp16(rocket_open(), f16, f16, 1, 4, 4, 2, sc[i]) < 0);
    }
    T(rocket_upsample_nearest_fp16(-1, f16, f16, 0, 4, 4, 2, 2) < 0);
    T(rocket_upsample_nearest_fp16(-1, f16, f16, 1, 4, INT_MAX, 2, 2) < 0);
    static _Float16 out[64];
    T(rocket_upsample_nearest_fp16(-1, f16, out, 1, 4, 4, 2, 2) == 0);
    T(rocket_upsample_bilinear_fp16(-1, f16, out, 1, 4, 4, 2, 2) == 0);
    return 1;
}

/* ============================================================================
 * SECTION — the emitter
 * ==========================================================================*/

static conv_params_t conv_ok(uint64_t *regs)
{
    conv_params_t p = { .ic = 32, .ih = 14, .iw = 14, .oc = 32, .oh = 14, .ow = 14, .kh = 3,
                        .kw = 3, .stride_y = 1, .stride_x = 1, .dil_y = 1, .dil_x = 1,
                        .pad_top = 1, .pad_left = 1, .input_iova = 0x10000000u,
                        .weights_iova = 0x11000000u, .output_iova = 0x12000000u,
                        .bias_iova = 0x13000000u, .tasks = regs, .int8_out = 1,
                        .in_scale = 0.05f, .w_scale = 0.01f, .out_scale = 0.1f,
                        .input_zero_point = 0x80, .output_zero_point = 0x80,
                        .weight_zero_point = 0x80 };
    return p;
}
static int emitter_fields(void)
{
    uint64_t regs[2048];
    conv_params_t p = conv_ok(regs);
    T(gen_conv2d_int8(&p) == 0);
    p = conv_ok(regs); p.dw_group = 64;
    T(gen_conv2d_dw_int8(&p) == 0);
    p = conv_ok(regs); p.kw = 40; p.iw = 64;
    T(gen_conv2d_int8(&p) != 0);
    p = conv_ok(regs); p.kh = 40; p.ih = 64;
    T(gen_conv2d_int8(&p) != 0);
    p = conv_ok(regs); p.ih = 0;
    T(gen_conv2d_int8(&p) != 0);
    p = conv_ok(regs); p.iw = 0;
    T(gen_conv2d_int8(&p) != 0);
    p = conv_ok(regs); p.ic = 0;
    T(gen_conv2d_int8(&p) != 0);
    return 1;
}
static int emitter_scales(void)
{
    uint64_t regs[2048];
    const float outs[] = { 0.0f, -0.1f, 1e-30f };
    for (size_t i = 0; i < sizeof outs / sizeof outs[0]; i++) {
        conv_params_t p = conv_ok(regs);
        p.out_scale = outs[i];
        T(gen_conv2d_int8(&p) != 0);
        p = conv_ok(regs); p.dw_group = 64; p.out_scale = outs[i];
        T(gen_conv2d_dw_int8(&p) != 0);
    }
    conv_params_t p = conv_ok(regs);
    p.in_scale = 1e-30f;                          /* a shift past the 63 the converter takes */
    T(gen_conv2d_int8(&p) != 0);
    p = conv_ok(regs);
    p.w_scale = 0.0f;
    T(gen_conv2d_int8(&p) != 0);
    return 1;
}

/* ============================================================================
 * SECTION — the model-blob loaders
 * ==========================================================================*/

static char blob_path[64];
static void blob_write(const int32_t *h, size_t words, size_t size)
{
    strcpy(blob_path, "/tmp/arg_guard_XXXXXX");
    int fd = mkstemp(blob_path);
    if (fd < 0 || write(fd, h, words * 4) != (ssize_t)(words * 4) || ftruncate(fd, (off_t)size) != 0)
        _exit(1);
    close(fd);
}
/* 2 layers of d 32: small, and valid. */
static const int32_t SIGLIP_H[16] = { 0x53474C50, 1, 32, 2, 4, 64, 4, 48, 3, 4, 4, 4, 8, 0x358637bd };
static size_t siglip_size(void)
{
    const size_t d = 32, ff = 64;
    const size_t layer = 2 * d + 4 * (d * d + d) + 2 * d + (ff * d + ff) + (d * ff + d);
    return 64 + 2 * (d * 48 + d + 4 * d + 2 * layer + 2 * d);
}
static int siglip_try(const int32_t *h, size_t size, int want)
{
    rocket_siglip_model m;
    blob_write(h, 16, size);
    int rc = rocket_siglip_load(blob_path, &m);
    unlink(blob_path);
    /* A failed load leaves nothing to free: a second unmap would hit whatever is there now. */
    void *probe = mmap(NULL, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memset(probe, 0x5A, 1 << 20);
    rocket_siglip_free(&m);
    for (int i = 0; i < (1 << 20); i += 4096) if (((unsigned char *)probe)[i] != 0x5A) return 0;
    munmap(probe, 1 << 20);
    return want ? rc == 0 : rc < 0;
}
static int siglip_blob(void)
{
    int32_t h[16];
    memcpy(h, SIGLIP_H, sizeof h);
    T(siglip_try(h, siglip_size(), 1));
    T(siglip_try(h, siglip_size() - 2, 0));
    static const struct { int at; int32_t v; } bad[] = {
        { 2, 0 }, { 2, -32 }, { 3, INT_MAX }, { 4, 0 }, { 4, 5 }, { 5, INT_MAX }, { 6, INT_MAX },
        { 6, 1 }, { 7, INT_MAX }, { 7, 47 }, { 8, 0 }, { 9, -1 }, { 10, 100 }, { 11, 0 },
        { 12, INT_MAX }, { 12, 3 } };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        memcpy(h, SIGLIP_H, sizeof h);
        h[bad[i].at] = bad[i].v;
        T(siglip_try(h, siglip_size(), 0));
    }
    return 1;
}
static const int32_t SAM_H[18] = { 0x53414D42, 1, 32, 2, 4, 64, 4, 2, 4, 3, 16, 0x358637bd, 16, 8, 48, 0, 1, 0 };
static size_t sam_size(void)
{
    const size_t d = 32, ff = 64, dh = 8, no = 16, gg = 16;
    size_t e = d * 48 + d + gg * d;
    for (int l = 0; l < 2; l++) {
        const size_t S = l == 0 ? 2 : 4;
        e += 2 * d + 3 * d * d + 3 * d + d * d + d + 2 * d + ff * d + ff + d * ff + d + 2 * S * S * dh;
    }
    return 64 + 8 + 2 * (e + no * d + 2 * no + no * no * 9 + 2 * no);
}
static int sam_try(const int32_t *h, size_t size, int want)
{
    rocket_sam_model m;
    blob_write(h, 18, size);
    int rc = rocket_sam_load(blob_path, &m);
    unlink(blob_path);
    void *probe = mmap(NULL, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memset(probe, 0x5A, 1 << 20);
    rocket_sam_free(&m);
    for (int i = 0; i < (1 << 20); i += 4096) if (((unsigned char *)probe)[i] != 0x5A) return 0;
    munmap(probe, 1 << 20);
    return want ? rc == 0 : rc < 0;
}
static int sam_blob(void)
{
    int32_t h[18];
    memcpy(h, SAM_H, sizeof h);
    T(sam_try(h, sam_size(), 1));
    T(sam_try(h, sam_size() + 2, 0));
    T(sam_try(h, 72, 0));
    static const struct { int at; int32_t v; } bad[] = {
        { 2, 0 }, { 3, INT_MAX }, { 3, -1 }, { 4, 0 }, { 5, INT_MAX }, { 6, 46341 }, { 6, 5 },
        { 7, 0 }, { 8, 46341 }, { 8, 0 }, { 9, -3 }, { 10, 0 }, { 10, INT_MAX }, { 12, 4 },
        { 13, 7 }, { 14, 49 } };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        memcpy(h, SAM_H, sizeof h);
        h[bad[i].at] = bad[i].v;
        T(sam_try(h, sam_size(), 0));
    }
    return 1;
}

/* ============================================================================
 * SECTION — scratch, environment, the lag check
 * ==========================================================================*/

/* Called through a pointer the compiler cannot see into: inlined here, the block is never used,
 * and a compiler may elide an allocation that is never used and take it to have succeeded. */
static int (*volatile arena_open)(rocket_arena *, rocket_scratch_pool *, size_t) = rocket_arena_open;

static int arena(void)
{
    rocket_scratch_pool pool = { 0 };
    rocket_arena a = { 0 };
    T(arena_open(&a, &pool, SIZE_MAX / 2) == -1);
    T(pool.open_frames == 0);                     /* no close: the open failed */
    T(arena_open(&a, &pool, 64) == 0);     /* asserts if the failed open still counts */
    T(rocket_arena_push(&a, 16) != NULL);
    T(rocket_arena_push(&a, SIZE_MAX - 8) == NULL);
    T(rocket_arena_push(&a, SIZE_MAX) == NULL);
    T(rocket_arena_push(&a, 48) != NULL);
    rocket_arena_close(&a);
    rocket_scratch_pool_free(&pool);
    const size_t one[] = { SIZE_MAX }, two[] = { SIZE_MAX / 2, SIZE_MAX / 2, SIZE_MAX / 2 };
    const size_t fine[] = { 1, 16, 17 };
    T(rocket_arena_reserve(one, 1) == SIZE_MAX);
    T(rocket_arena_reserve(two, 3) == SIZE_MAX);
    T(rocket_arena_reserve(fine, 3) == 64);
    return 1;
}
/* A variable set to "" plans what an unset one does. The variables are read once or per call;
 * either way a child per variable sees its own value first. */
static const char *env_name;
static int env_empty_plan(void)
{
    const int shapes[][3] = { { 512, 3840, 4096 }, { 128, 2560, 1024 }, { 512, 1536, 8192 } };
    int got[3][3], want[3][3], gi[3][3], wi[3][3];
    int fds[2];
    /* The streamed plan is taken before the asymmetric one is considered. */
    if (!strcmp(env_name, "ROCKET_MM_ASYM")) setenv("ROCKET_MM_STREAM", "0", 1);
    T(pipe(fds) == 0);
    pid_t p = fork();
    if (p == 0) {
        for (int i = 0; i < 3; i++) {
            rocket_matmul_plan(shapes[i][0], shapes[i][1], shapes[i][2], &want[i][0], &want[i][1], &want[i][2]);
            rocket_matmul_plan_int8(shapes[i][0], shapes[i][1], shapes[i][2], &wi[i][0], &wi[i][1], &wi[i][2]);
        }
        _exit(write(fds[1], want, sizeof want) == sizeof want &&
              write(fds[1], wi, sizeof wi) == sizeof wi ? 0 : 1);
    }
    T(read(fds[0], want, sizeof want) == sizeof want && read(fds[0], wi, sizeof wi) == sizeof wi);
    waitpid(p, NULL, 0);
    setenv(env_name, "", 1);
    for (int i = 0; i < 3; i++) {
        rocket_matmul_plan(shapes[i][0], shapes[i][1], shapes[i][2], &got[i][0], &got[i][1], &got[i][2]);
        rocket_matmul_plan_int8(shapes[i][0], shapes[i][1], shapes[i][2], &gi[i][0], &gi[i][1], &gi[i][2]);
    }
    T(memcmp(got, want, sizeof got) == 0);
    T(memcmp(gi, wi, sizeof gi) == 0);
    return 1;
}
static int env_empty_kacc(void)
{
    setenv("ROCKET_KACC", "", 1);
    mm_plan pl;
    mm_bos b;
    T(mm_plan_init(&pl, M, K, N) == 0);
    T(mm_bos_alloc(rocket_open(), &pl, &b) == 0);
    T(b.has_pong == 1);
    return 1;
}
static int env_wait(void)
{
    T(rocket_fanout_wait_ns() > 0);
    return 1;
}
static int env_wait_huge(void)  { setenv("ROCKET_WAIT_MS", "9223372036854775807", 1); return env_wait(); }
static int env_wait_empty(void) { setenv("ROCKET_WAIT_MS", "", 1); return rocket_fanout_wait_ns() == 8000 * 1000000L; }

/* The divisor-lag check of a padded average runs whatever the allocator is doing. */
static int lag_check_without_memory(void)
{
    setenv("ROCKET_CHIP", "rk3576", 1);
    rocket_pool_desc d = { .c = 16, .ih = 12, .iw = 12, .kh = 3, .kw = 3, .stride_y = 1,
                           .stride_x = 1, .pad_top = 1, .pad_left = 1, .pad_bottom = 1,
                           .pad_right = 1, .method = POOL_METHOD_AVG, .avg_exclude_pad = 1 };
    int fd = rocket_open();
    mock_fill = MOCK_FILL_INT;
    rocket_pool_int8_rk3576_handle *h = rocket_pool_int8_pack_rk3576(fd, &d, 0);
    T(h);
    static int8_t in[16 * 144], out[16 * 144];
    unsigned fires = 0, calls = 0;
    g_malloc_fails = 1;
    /* The mock's surface is not a pool of anything, so what the entry returns for it is not
     * under test; that the check ran is. */
    (void)rocket_pool_int8_prepacked_rk3576(fd, h, in, out);
    g_malloc_fails = 0;
    rocket_pool_int8_rk3576_lag_counts(h, &fires, &calls);
    T(calls > 0);
    rocket_pool_int8_free_rk3576(fd, h);
    return 1;
}

int main(void)
{
    setenv("ROCKET_CHIP", "rk3588", 1);
    for (int i = 0; i < N * K; i++) { f16[i] = 1; f32[i] = 1; i8[i] = 1; i16[i] = 1; }

    check("one-shot matmul arguments", oneshot_args);
    check("fan-out matmul arguments", fanout_args);
    check("streamed matmul arguments", stream_args);
    check("resident weight arguments", resident_args);
    check("int4 weight of the other kind", int4_weight_kind);
    check("int4 K-tile cap at M=1", int4_cap_at_m1);
    check("int4 group-wise plan under a tile override", int4_group_fit);
    check("fan-out past its pool", fanout_past_pool);
    check("output extents", out_dims);
    check("extents past the int range", huge_extents);
    check("resize arguments", resize_args);
    check("emitter field bounds", emitter_fields);
    check("emitter requant scales", emitter_scales);
    check("SigLIP blob", siglip_blob);
    check("SAM blob", sam_blob);
    check("scratch arena", arena);
    static const char *const names[] = { "ROCKET_MM_STREAM", "ROCKET_MM_STREAM_INT8",
                                         "ROCKET_MM_ASYM", "ROCKET_MM_MT", "ROCKET_MM_NT",
                                         "ROCKET_MM_KT", "ROCKET_MM_STREAM_KT" };
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        env_name = names[i];
        check(names[i], env_empty_plan);
    }
    check("ROCKET_KACC", env_empty_kacc);
    check("ROCKET_WAIT_MS past the range", env_wait_huge);
    check("ROCKET_WAIT_MS empty", env_wait_empty);
    check("divisor-lag check without memory", lag_check_without_memory);

    printf("%d checks, %d failed\n%s\n", g_n, g_bad, g_bad ? "FAIL" : "PASS");
    return g_bad != 0;
}
