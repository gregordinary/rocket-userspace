// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * sync_fault_gate.c — host-only GATE: a call that returns 0 returned the right answer, whatever
 * failed underneath it.
 *
 * The device is mock_seam.h's: it reads the copy of each BO the last cache sync gave it, so a
 * job run over memory that was never flushed, or an output read without a sync, is a wrong
 * answer. Each case makes a short sequence of library calls. The sequence runs once with
 * nothing failing, which gives the reference, and then once per seam call it made, with that
 * one call failing:
 *
 *   prep, fini   a cache sync or a fence wait fails and moves no bytes
 *   alloc        a BO allocation fails
 *   iova         a BO lands across 4 GiB, which a 32-bit address field cannot encode
 *   submit       the submit ioctl fails
 *
 * Under every fault, each call of the sequence must either return an error or return the
 * reference output, no BO may outlive its context, and no job may name a BO that crosses
 * 4 GiB. The calls after the failed one
 * are held to the same rule, so a failed call must leave its context usable. A sync whose
 * failure moves nothing that matters (the fini after a read-back) may go unreported, because
 * the output is then the reference's.
 *
 * The bit-exact device gates cannot see any of this: on a healthy kernel no sync fails.
 *
 * `sync_fault_gate dump` prints every case's outputs as hashes instead, one line per call.
 * Two builds of the library that print the same lines computed the same programs over the
 * same bytes. No NPU and no device file. Exit 0 or 1, never skips.
 */
#define _GNU_SOURCE
#include <sys/wait.h>

#include "mock_seam.h"
#include "rocket_matmul.h"
#include "rocket_conv.h"
#include "rocket_pool.h"
#include "rocket_reduce.h"
#include "rocket_ffn.h"
#include "rocket_hw_profile.h"
#include "rocket_activation.h"
#include "rocket_log.h"
#include "rocket_matmul_internal.h"

/* ============================================================================
 * SECTION — operands and the record of a run
 * ==========================================================================*/

#define MAXC 12
struct run { int n; int rc[MAXC]; uint64_t h[MAXC]; };

static void quiet(rocket_log_level l, const char *t, void *u) { (void)l; (void)t; (void)u; }

static uint32_t g_seed;
static uint32_t rnd(void) { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }

#define MK(name_, type_, args_, expr_)                                         \
static type_ *name_ args_                                                     \
{                                                                             \
    type_ *p = malloc(n * sizeof *p);                                         \
    for (size_t i = 0; i < n; i++) p[i] = (type_)(expr_);                     \
    return p;                                                                 \
}
MK(mk_f16, _Float16, (size_t n), (float)((int)(rnd() % 2001) - 1000) / 512)
MK(mk_f32, float, (size_t n), (float)((int)(rnd() % 2001) - 1000) / 512)
MK(mk_i8, int8_t, (size_t n, int lim), (int)(rnd() % (uint32_t)(2 * lim + 1)) - lim)
MK(mk_i16, int16_t, (size_t n), (int)(rnd() % 4001) - 2000)

/* Run one library call into a zeroed output and record its status and its bytes' hash. */
#define CALL(out_, bytes_, expr_) do {                                        \
    memset((out_), 0, (bytes_));                                              \
    int rc_ = (expr_);                                                        \
    if (r->n < MAXC) {                                                        \
        r->rc[r->n] = rc_;                                                    \
        r->h[r->n] = rc_ ? 0 : mock_hash(7, (const uint8_t *)(out_), (bytes_)); \
        r->n++;                                                               \
    }                                                                         \
} while (0)
/* A step with no output of its own (a create or a pack): record failure and stop. */
#define NEED(p_) do { if (!(p_)) { if (r->n < MAXC) { r->rc[r->n] = -1; r->h[r->n++] = 0; } goto out; } } while (0)

enum { M = 16, K = 192, N = 192 };

/* ============================================================================
 * SECTION — RK3588 matmul cases
 * ==========================================================================*/

static void c_fp16(struct run *r)
{
    int fd = rocket_open();
    _Float16 *A = mk_f16(M * K), *B = mk_f16(N * K), *C = malloc(M * N * 2);
    CALL(C, M * N * 2, rocket_matmul_fp16(fd, M, K, N, A, B, C));
    CALL(C, 4 * N * 2, rocket_matmul_fp16(fd, 4, K, N, A, B, C));
    CALL(C, N * 2, rocket_matmul_fp16(fd, 1, K, N, A, B, C));
    free(A); free(B); free(C);
}
static void c_fp16_mt(struct run *r)
{
    _Float16 *A = mk_f16(M * K), *B = mk_f16(N * K), *C = malloc(M * N * 2);
    CALL(C, M * N * 2, rocket_matmul_fp16_mt(M, K, N, A, B, C, 3));
    free(A); free(B); free(C);
}
static void c_batch(struct run *r)
{
    int fd = rocket_open();
    rocket_mm_batch *b = rocket_mm_batch_create(fd);
    _Float16 *A = mk_f16(3 * M * K), *B = mk_f16(3 * N * K), *C = malloc(3 * M * N * 2);
    const _Float16 *Ap[3] = { A, A + M * K, A + 2 * M * K };
    const _Float16 *Bp[3] = { B, B + N * K, B + 2 * N * K };
    _Float16 *Cp[3] = { C, C + M * N, C + 2 * M * N };
    NEED(b);
    /* Two layouts in alternation: the second one's lanes are padding in the first. */
    CALL(C, 3 * M * N * 2, rocket_mm_batch_run(b, M, K, N, 3, Ap, Bp, Cp));
    _Float16 *Cq[2] = { C, C + 12 * 176 };
    CALL(C, 2 * 12 * 176 * 2, rocket_mm_batch_run(b, 12, 160, 176, 2, Ap, Bp, Cq));
    CALL(C, 3 * M * N * 2, rocket_mm_batch_run(b, M, K, N, 3, Ap, Bp, Cp));
    CALL(C, 2 * 12 * 176 * 2, rocket_mm_batch_run(b, 12, 160, 176, 2, Ap, Bp, Cq));
    CALL(C, 3 * M * N * 2, rocket_mm_batch_run(b, M, K, N, 3, Ap, Bp, Cp));
out:
    rocket_mm_batch_free(b);
    free(A); free(B); free(C);
}
static void c_stream_t(struct run *r, int nt)
{
    rocket_stream *s = rocket_stream_create(nt);
    _Float16 *A = mk_f16(M * K), *B = mk_f16(N * K), *B2 = mk_f16(64 * K), *C = malloc(M * 256 * 2);
    NEED(s);
    CALL(C, M * N * 2, rocket_matmul_fp16_stream(s, M, K, N, A, B, C));
    CALL(C, 8 * 96 * 2, rocket_matmul_fp16_stream(s, 8, 128, 96, A, B, C));
    const _Float16 *Bs[2] = { B, B2 }; const int Ns[2] = { N, 64 };
    CALL(C, M * 256 * 2, rocket_matmul_fp16_stream_fused(s, M, K, Bs, Ns, 2, A, C));
    CALL(C, M * N * 2, rocket_matmul_fp16_stream(s, M, K, N, A, B, C));
    float scale[M], *F = malloc(M * 256 * 4);
    for (int m = 0; m < M; m++) scale[m] = 0.5f + 0.25f * (float)m;
    const rocket_f32_dst d2[2] = { { F, 96, 96 }, { F + M * 96, 160, 160 } }, d1 = { F, N, N };
    CALL(F, M * 256 * 4, rocket_matmul_fp16_stream_f32(s, M, K, Bs, Ns, 2, A, d2, 2, M, scale));
    CALL(F, M * N * 4, rocket_matmul_fp16_stream_f32(s, M, K, Bs, Ns, 1, A, &d1, 1, M - 3, scale));
    free(F);
out:
    rocket_stream_free(s);
    free(A); free(B); free(B2); free(C);
}
static void c_stream1(struct run *r) { c_stream_t(r, 1); }
static void c_stream3(struct run *r) { c_stream_t(r, 3); }
static void c_prepacked_t(struct run *r, int nt, unsigned flags)
{
    rocket_ctx *x = rocket_ctx_create_ex(nt, flags);
    rocket_weights *w = NULL, *v = NULL;
    _Float16 *A = mk_f16(M * K), *B = mk_f16(N * K), *B2 = mk_f16(64 * K), *C = malloc(M * 256 * 2);
    NEED(x);
    NEED(w = rocket_weights_pack(x, M, K, N, B));
    CALL(C, M * N * 2, rocket_matmul_fp16_prepacked(x, M, K, N, A, C, w));
    CALL(C, 8 * N * 2, rocket_matmul_fp16_prepacked(x, 8, K, N, A, C, w));
    const _Float16 *Bs[2] = { B, B2 }; const int Ns[2] = { N, 64 };
    NEED(v = rocket_weights_pack_seg(x, M, K, 256, Bs, Ns, 2));
    CALL(C, M * 256 * 2, rocket_matmul_fp16_prepacked(x, M, K, 256, A, C, v));
    CALL(C, M * N * 2, rocket_matmul_fp16_prepacked(x, M, K, N, A, C, w));
    float scale[M], *F = malloc(M * 256 * 4);
    for (int m = 0; m < M; m++) scale[m] = 0.5f + 0.25f * (float)m;
    const rocket_f32_dst d2[2] = { { F, 96, 96 }, { F + M * 96, 160, 160 } };
    CALL(F, M * 256 * 4, rocket_matmul_fp16_prepacked_f32(x, M, K, 256, A, d2, 2, M - 1, scale, v));
    free(F);
out:
    rocket_weights_free(x, w); rocket_weights_free(x, v); rocket_ctx_free(x);
    free(A); free(B); free(B2); free(C);
}
static void c_prepacked1(struct run *r) { c_prepacked_t(r, 1, 0); }
static void c_prepacked3(struct run *r) { c_prepacked_t(r, 3, 0); }
static void c_prepacked3c(struct run *r) { c_prepacked_t(r, 3, ROCKET_CTX_TILING_CANONICAL); }
static void c_planes(struct run *r)
{
    rocket_ctx *x = rocket_ctx_create(2);
    rocket_weights *w = NULL, *v = NULL;
    _Float16 *At = mk_f16(K * M), *B = mk_f16(N * K), *Ct = malloc(N * M * 2);
    NEED(x);
    NEED(w = rocket_weights_pack(x, M, K, N, B));
    NEED(v = rocket_weights_pack_split(x, M, K, N, B, 1));
    CALL(Ct, N * M * 2, rocket_matmul_fp16_prepacked_planes(x, M, K, N, At, M, 13, 189, Ct, w));
    CALL(Ct, N * M * 2, rocket_matmul_fp16_prepacked_planes(x, M, K, N, At, M, M, K, Ct, v));
    CALL(Ct, N * M * 2, rocket_matmul_fp16_prepacked_planes(x, M, K, N, At, M, 13, 189, Ct, w));
out:
    rocket_weights_free(x, w); rocket_weights_free(x, v); rocket_ctx_free(x);
    free(At); free(B); free(Ct);
}
static void c_f32out(struct run *r)
{
    int fd = rocket_open();
    _Float16 *A = mk_f16(M * K), *B = mk_f16(N * K); float *C = malloc(M * N * 4);
    CALL(C, M * N * 4, rocket_matmul_fp16_f32out(fd, M, K, N, A, B, C));
    CALL(C, N * 4, rocket_matmul_fp16_f32out(fd, 1, K, N, A, B, C));
    free(A); free(B); free(C);
}
static void c_bf16(struct run *r)
{
    int fd = rocket_open();
    float *A = mk_f32(M * K), *B = mk_f32(N * K), *C = malloc(M * N * 4);
    CALL(C, M * N * 4, rocket_matmul_bf16(fd, M, K, N, A, B, C));
    CALL(C, N * 4, rocket_matmul_bf16(fd, 1, K, N, A, B, C));
    CALL(C, M * N * 4, rocket_matmul_bf16_mt(M, K, N, A, B, C, 3));
    CALL(C, M * N * 4, rocket_matmul_tf32(fd, M, K, N, A, B, C));
    free(A); free(B); free(C);
}
static void c_bf16_stream_t(struct run *r, int nt)
{
    rocket_bf16_stream *s = rocket_bf16_stream_create(nt);
    float *A = mk_f32(M * K), *B = mk_f32(N * K), *C = malloc(M * N * 4);
    NEED(s);
    CALL(C, M * N * 4, rocket_matmul_bf16_stream(s, M, K, N, A, B, C));
    CALL(C, 8 * 96 * 4, rocket_matmul_bf16_stream(s, 8, 128, 96, A, B, C));
    CALL(C, M * N * 4, rocket_matmul_bf16_stream(s, M, K, N, A, B, C));
out:
    rocket_bf16_stream_free(s);
    free(A); free(B); free(C);
}
static void c_bf16_stream1(struct run *r) { c_bf16_stream_t(r, 1); }
static void c_bf16_stream3(struct run *r) { c_bf16_stream_t(r, 3); }
static void c_int8(struct run *r)
{
    int fd = rocket_open();
    int8_t *A = mk_i8(M * K, 127), *B = mk_i8(N * K, 127); int32_t *C = malloc(M * N * 8);
    CALL(C, M * N * 4, rocket_matmul_int8(fd, M, K, N, A, B, C));
    CALL(C, N * 4, rocket_matmul_int8(fd, 1, K, N, A, B, C));
    int16_t *a = mk_i16(M * K), *b = mk_i16(N * K);
    CALL(C, M * N * 8, rocket_matmul_int16_exact(fd, M, K, N, a, b, (int64_t *)C));
    free(A); free(B); free(C); free(a); free(b);
}
static void c_int8_gw(struct run *r)
{
    int fd = rocket_open();
    int8_t *A = mk_i8(M * K, 127), *B = mk_i8(N * K, 127);
    float *as = mk_f32(M * (K / 64)), *bs = mk_f32(N * (K / 64)), *C = malloc(M * N * 4);
    CALL(C, M * N * 4, rocket_matmul_int8_groupwise(fd, M, K, N, A, B, as, bs, C, 64));
    free(A); free(B); free(C); free(as); free(bs);
}
static void c_int4(struct run *r)
{
    int fd = rocket_open();
    int8_t *A = mk_i8(M * K, 7), *B = mk_i8(N * K, 7); int32_t *C = malloc(M * N * 4);
    float *as = mk_f32(M * (K / 64)), *bs = mk_f32(N * (K / 64)), *Cf = malloc(M * N * 4);
    CALL(C, M * N * 4, rocket_matmul_int4(fd, M, K, N, A, B, C));
    CALL(C, N * 4, rocket_matmul_int4(fd, 1, K, N, A, B, C));
    CALL(C, M * N * 4, rocket_matmul_int4_ex(fd, M, K, N, A, B, C, 64));
    CALL(Cf, M * N * 4, rocket_matmul_int4_groupwise(fd, M, K, N, A, B, as, bs, Cf, 64));
    free(A); free(B); free(C); free(as); free(bs); free(Cf);
}
static void c_i8_pre_t(struct run *r, int nt)
{
    rocket_i8_ctx *x = rocket_i8_ctx_create(nt);
    rocket_i8_weights *w = NULL, *g = NULL;
    int8_t *A = mk_i8(M * K, 127), *B = mk_i8(N * K, 127); int32_t *C = malloc(M * N * 4);
    float *as = mk_f32(M * (K / 64)), *bs = mk_f32(N * (K / 64)), *Cf = malloc(M * N * 4);
    NEED(x);
    NEED(w = rocket_i8_weights_pack(x, M, K, N, B));
    NEED(g = rocket_i8_weights_pack_gw(x, M, K, N, B, 64));
    CALL(C, M * N * 4, rocket_matmul_int8_prepacked(x, M, K, N, A, C, w));
    CALL(Cf, M * N * 4, rocket_matmul_int8_prepacked_gw(x, M, K, N, A, as, bs, Cf, g));
    CALL(C, 8 * N * 4, rocket_matmul_int8_prepacked(x, 8, K, N, A, C, w));
    CALL(Cf, 8 * N * 4, rocket_matmul_int8_prepacked_gw(x, 8, K, N, A, as, bs, Cf, g));
    CALL(Cf, M * N * 4, rocket_matmul_int8_prepacked_gw(x, M, K, N, A, as, bs, Cf, g));
out:
    rocket_i8_weights_free(x, w); rocket_i8_weights_free(x, g); rocket_i8_ctx_free(x);
    free(A); free(B); free(C); free(as); free(bs); free(Cf);
}
static void c_i8_pre1(struct run *r) { c_i8_pre_t(r, 1); }
static void c_i8_pre3(struct run *r) { c_i8_pre_t(r, 3); }
static void c_i4_pre_t(struct run *r, int nt)
{
    rocket_i4_ctx *x = rocket_i4_ctx_create(nt);
    rocket_i4_weights *w = NULL, *g = NULL;
    int8_t *A = mk_i8(M * K, 7), *B = mk_i8(N * K, 7); int32_t *C = malloc(M * N * 4);
    float *as = mk_f32(M * (K / 64)), *bs = mk_f32(N * (K / 64)), *Cf = malloc(M * N * 4);
    NEED(x);
    NEED(w = rocket_i4_weights_pack(x, M, K, N, B));
    NEED(g = rocket_i4_weights_pack_gw(x, M, K, N, B, 64));
    CALL(C, M * N * 4, rocket_matmul_int4_prepacked(x, M, K, N, A, C, w));
    CALL(Cf, M * N * 4, rocket_matmul_int4_prepacked_gw(x, M, K, N, A, as, bs, Cf, g));
    CALL(C, 8 * N * 4, rocket_matmul_int4_prepacked(x, 8, K, N, A, C, w));
    CALL(Cf, M * N * 4, rocket_matmul_int4_prepacked_gw(x, M, K, N, A, as, bs, Cf, g));
out:
    rocket_i4_weights_free(x, w); rocket_i4_weights_free(x, g); rocket_i4_ctx_free(x);
    free(A); free(B); free(C); free(as); free(bs); free(Cf);
}
static void c_i4_pre1(struct run *r) { c_i4_pre_t(r, 1); }
static void c_i4_pre3(struct run *r) { c_i4_pre_t(r, 3); }

/* ============================================================================
 * SECTION — the RK3588 op library
 * ==========================================================================*/

/* I = 256: the fused entries tile the intermediate in 256s and fall back below that. */
static void c_ffn_kind(struct run *r, int kind)
{
    enum { I = 256 };
    int fd = rocket_open();
    _Float16 *x = mk_f16(M * 64), *wg = mk_f16(I * 64), *wu = mk_f16(I * 64),
             *wd = mk_f16(64 * I), *b1 = mk_f16(I), *o = malloc(M * 64 * 2);
    if (kind == 0)
        CALL(o, M * 64 * 2, rocket_ffn_fp16_fused(fd, M, 64, I, x, wg, wu, wd, ROCKET_ACTIVATION_SILU, o));
    else if (kind == 1)
        CALL(o, M * 64 * 2, rocket_mlp_fp16_fused(fd, M, 64, I, 64, x, wg, b1, wd, ROCKET_ACTIVATION_GELU, o));
    else
        CALL(o, M * 64 * 2, rocket_ffn_fp16(fd, M, 64, I, x, wg, wu, wd, ROCKET_ACTIVATION_SILU, o));
    free(x); free(wg); free(wu); free(wd); free(b1); free(o);
}
static void c_ffn_fused(struct run *r) { c_ffn_kind(r, 0); }
static void c_mlp_fused(struct run *r) { c_ffn_kind(r, 1); }
static void c_ffn(struct run *r) { c_ffn_kind(r, 2); }
static void c_reduce(struct run *r)
{
    int fd = rocket_open();
    _Float16 *in = mk_f16(24 * 14 * 14), *o = malloc(24 * 2);
    float *of = malloc(M * 4);
    CALL(o, 24 * 2, rocket_global_avgpool_fp16(fd, 24, 14, 14, in, o));
    CALL(o, 24 * 2, rocket_global_maxpool_fp16(fd, 24, 14, 14, in, o));
    CALL(o, 24 * 2, rocket_global_minpool_fp16(fd, 24, 14, 14, in, o));
    CALL(of, M * 4, rocket_reduce_feature_fp16(fd, M, 64, in, of, 1));
    free(in); free(o); free(of);
}
static void c_pool(struct run *r)
{
    int fd = rocket_open();
    rocket_pool_desc d = { .c = 20, .ih = 17, .iw = 15, .kh = 3, .kw = 3, .stride_y = 2,
                           .stride_x = 2, .pad_top = 1, .pad_left = 1, .method = POOL_METHOD_MAX };
    const int oh = rocket_pool_out_dim(17, 3, 2, 1, 0), ow = rocket_pool_out_dim(15, 3, 2, 1, 0);
    _Float16 *in = mk_f16(20 * 17 * 15), *o = malloc((size_t)20 * oh * ow * 2);
    CALL(o, (size_t)20 * oh * ow * 2, rocket_pool_fp16(fd, &d, in, o));
    d.method = POOL_METHOD_AVG; d.pad_top = d.pad_left = 0;
    const int ph = rocket_pool_out_dim(17, 3, 2, 0, 0), pw = rocket_pool_out_dim(15, 3, 2, 0, 0);
    CALL(o, (size_t)20 * ph * pw * 2, rocket_pool_fp16(fd, &d, in, o));
    /* A plane past the PPU's output-width allowance runs as column bands. */
    rocket_pool_desc w = { .c = 12, .ih = 9, .iw = 200, .kh = 3, .kw = 3, .stride_y = 1,
                           .stride_x = 1, .method = POOL_METHOD_MAX };
    _Float16 *wi = mk_f16(12 * 9 * 200), *wo = malloc(12 * 7 * 198 * 2);
    CALL(wo, 12 * 7 * 198 * 2, rocket_pool_fp16(fd, &w, wi, wo));
    /* And one whose every band is a single row of output, and of input. */
    w.ih = 3;
    CALL(wo, 12 * 1 * 198 * 2, rocket_pool_fp16(fd, &w, wi, wo));
    w.ih = 1; w.kh = 1;
    CALL(wo, 12 * 1 * 198 * 2, rocket_pool_fp16(fd, &w, wi, wo));
    free(in); free(o); free(wi); free(wo);
}
static void c_conv(struct run *r)
{
    int fd = rocket_open();
    rocket_conv2d_desc d = { .ic = 32, .ih = 14, .iw = 14, .oc = 48, .kh = 3, .kw = 3,
                             .stride_y = 1, .stride_x = 1, .pad_top = 1, .pad_left = 1,
                             .dil_y = 1, .dil_x = 1 };
    _Float16 *in = mk_f16(32 * 14 * 14), *W = mk_f16(48 * 32 * 9), *o = malloc(48 * 14 * 14 * 4);
    int8_t *in8 = mk_i8(32 * 14 * 14, 127), *W8 = mk_i8(48 * 32 * 9, 127);
    CALL(o, 48 * 14 * 14 * 2, rocket_conv2d_fp16(fd, &d, in, W, o));
    CALL(o, 48 * 14 * 14 * 4, rocket_conv2d_int8(fd, &d, in8, W8, (int32_t *)o));
    rocket_conv_ctx *x = rocket_conv_ctx_create(fd);
    NEED(x);
    CALL(o, 48 * 14 * 14 * 2, rocket_conv2d_fp16_ctx(x, &d, in, W, o));
    CALL(o, 48 * 14 * 14 * 2, rocket_conv2d_fp16_ctx(x, &d, in, W, o));
    CALL(o, 48 * 14 * 14 * 4, rocket_conv2d_int8_ctx(x, &d, in8, W8, (int32_t *)o));
out:
    if (x) rocket_conv_ctx_free(x);
    free(in); free(W); free(o); free(in8); free(W8);
}

/* ============================================================================
 * SECTION — RK3576
 * ==========================================================================*/

static void c76_mm(struct run *r)
{
    int fd = rocket_open();
    int8_t *A = mk_i8(M * K, 127), *B = mk_i8(N * K, 127), *C = malloc(M * N * 4);
    int32_t *bias = calloc(N, 4);
    float *sc = malloc(N * 4);
    for (int n = 0; n < N; n++) sc[n] = 0.0005f;
    CALL(C, M * N, rocket_matmul_int8_rk3576(fd, M, K, N, A, B, bias, 0.0005f, C));
    CALL(C, M * N, rocket_matmul_int8_rk3576_perc(fd, M, K, N, A, B, bias, sc, C, NULL));
    free(A); free(B); free(C); free(bias); free(sc);
}
static void c76_mmf(struct run *r)
{
    int fd = rocket_open();
    _Float16 *A = mk_f16(M * K), *B = mk_f16(N * K); float *C = malloc(M * N * 4);
    CALL(C, M * N * 4, rocket_matmul_fp16_rk3576(fd, M, K, N, A, B, C));
    free(A); free(B); free(C);
}
static void c76_conv(struct run *r)
{
    int fd = rocket_open();
    rocket_conv2d_desc d = { .ic = 32, .ih = 14, .iw = 14, .oc = 48, .kh = 3, .kw = 3,
                             .stride_y = 1, .stride_x = 1, .pad_top = 1, .pad_left = 1,
                             .dil_y = 1, .dil_x = 1 };
    int8_t *in = mk_i8(32 * 14 * 14, 127), *W = mk_i8(48 * 32 * 9, 127), *o = malloc(48 * 14 * 14 * 4);
    int32_t *bias = calloc(48, 4);
    CALL(o, 48 * 14 * 14, rocket_conv2d_int8_rk3576(fd, &d, in, W, bias, 0.05f, 0.01f, 0.1f, 3, 0, -5, o));
    d.oc = 32; d.depthwise = 1;
    CALL(o, 32 * 14 * 14, rocket_conv2d_dw_int8_rk3576(fd, &d, in, W, bias, 0.05f, 0.01f, 0.1f, 3, 0, -5, o));
    free(in); free(W); free(o); free(bias);
}
static void c76_convf(struct run *r)
{
    int fd = rocket_open();
    rocket_conv2d_desc d = { .ic = 32, .ih = 8, .iw = 8, .oc = 16, .kh = 1, .kw = 1,
                             .stride_y = 1, .stride_x = 1, .dil_y = 1, .dil_x = 1 };
    _Float16 *in = mk_f16(32 * 64), *W = mk_f16(16 * 32), *o = malloc(16 * 64 * 2);
    CALL(o, 16 * 64 * 2, rocket_conv2d_fp16_rk3576(fd, &d, in, W, o));
    free(in); free(W); free(o);
}
static void c76_pool(struct run *r)
{
    int fd = rocket_open();
    rocket_pool_desc d = { .c = 20, .ih = 16, .iw = 14, .kh = 2, .kw = 2, .stride_y = 2,
                           .stride_x = 2, .method = POOL_METHOD_MAX };
    int8_t *in = mk_i8(20 * 16 * 14, 127), *o = malloc(20 * 8 * 7);
    CALL(o, 20 * 8 * 7, rocket_pool_int8_rk3576(fd, &d, 3, in, o));
    d.method = POOL_METHOD_AVG;
    CALL(o, 20 * 8 * 7, rocket_pool_int8_rk3576(fd, &d, 3, in, o));
    free(in); free(o);
}

/* ============================================================================
 * SECTION — the sweep
 * ==========================================================================*/

/* `fallback`: the entry answers a failure of its fused path with a host-handoff path of its own,
 * whose output is equally right and not the same bits. The gate accepts either. */
struct cas { const char *name; void (*fn)(struct run *); int fill, fallback, fp16; };
static const struct cas cases88[] = {
    { "fp16", c_fp16, MOCK_FILL_FLOAT, 0, 1 },          { "fp16_mt", c_fp16_mt, MOCK_FILL_FLOAT, 0, 0 },
    { "batch", c_batch, MOCK_FILL_FLOAT, 0, 1 },        { "stream1", c_stream1, MOCK_FILL_FLOAT, 0, 1 },
    { "stream3", c_stream3, MOCK_FILL_FLOAT, 0, 1 },    { "prepacked1", c_prepacked1, MOCK_FILL_FLOAT, 0, 1 },
    { "prepacked3", c_prepacked3, MOCK_FILL_FLOAT, 0, 1 },
    { "prepacked3c", c_prepacked3c, MOCK_FILL_FLOAT, 0, 0 },
    { "planes", c_planes, MOCK_FILL_FLOAT, 0, 1 },      { "f32out", c_f32out, MOCK_FILL_FLOAT, 0, 0 },
    { "bf16", c_bf16, MOCK_FILL_FLOAT, 0, 0 },          { "bf16_stream1", c_bf16_stream1, MOCK_FILL_FLOAT, 0, 0 },
    { "bf16_stream3", c_bf16_stream3, MOCK_FILL_FLOAT, 0, 0 },
    { "int8", c_int8, MOCK_FILL_INT, 0, 0 },            { "int8_gw", c_int8_gw, MOCK_FILL_INT, 0, 0 },
    { "int4", c_int4, MOCK_FILL_INT, 0, 0 },            { "i8_pre1", c_i8_pre1, MOCK_FILL_INT, 0, 0 },
    { "i8_pre3", c_i8_pre3, MOCK_FILL_INT, 0, 0 },      { "i4_pre1", c_i4_pre1, MOCK_FILL_INT, 0, 0 },
    { "i4_pre3", c_i4_pre3, MOCK_FILL_INT, 0, 0 },      { "ffn_fused", c_ffn_fused, MOCK_FILL_FLOAT, 1, 1 },
    { "mlp_fused", c_mlp_fused, MOCK_FILL_FLOAT, 1, 1 }, { "ffn", c_ffn, MOCK_FILL_FLOAT, 0, 0 },
    { "reduce", c_reduce, MOCK_FILL_FLOAT, 0, 0 },      { "pool", c_pool, MOCK_FILL_FLOAT, 0, 0 },
    { "conv", c_conv, MOCK_FILL_INT, 0, 0 },
};
static const struct cas cases76[] = {
    { "rk3576_mm", c76_mm, MOCK_FILL_INT, 0, 0 },       { "rk3576_mm_fp16", c76_mmf, MOCK_FILL_FLOAT, 0, 0 },
    { "rk3576_conv", c76_conv, MOCK_FILL_INT, 0, 0 },   { "rk3576_conv_fp16", c76_convf, MOCK_FILL_FLOAT, 0, 0 },
    { "rk3576_pool", c76_pool, MOCK_FILL_INT, 0, 0 },
};

/* One process per configuration: the library reads most of its environment once. `fp16`: the
 * variables reach only the fp16 matmul, so only its cases run. */
static const struct { const char *name; const char *env[6]; int batched, rk3576, fp16; } configs[] = {
    { "default",   { "ROCKET_CHIP=rk3588" }, 0, 0, 0 },
    { "tiles",     { "ROCKET_CHIP=rk3588", "ROCKET_MM_MT=8", "ROCKET_MM_NT=64", "ROCKET_MM_KT=64" }, 0, 0, 0 },
    { "nokacc",    { "ROCKET_CHIP=rk3588", "ROCKET_MM_MT=8", "ROCKET_MM_NT=64", "ROCKET_MM_KT=64", "ROCKET_KACC=0" }, 0, 0, 1 },
    { "reuse1",    { "ROCKET_CHIP=rk3588", "ROCKET_MM_MT=8", "ROCKET_MM_NT=64", "ROCKET_MM_KT=64", "ROCKET_KACC=0", "ROCKET_REUSE=1" }, 0, 0, 1 },
    { "pipe",      { "ROCKET_CHIP=rk3588", "ROCKET_MM_MT=8", "ROCKET_MM_NT=64", "ROCKET_MM_KT=64", "ROCKET_KACC=0", "ROCKET_MM_PIPE=1" }, 0, 0, 1 },
    { "noshared",  { "ROCKET_CHIP=rk3588", "ROCKET_MM_MT=8", "ROCKET_MM_NT=64", "ROCKET_MM_KT=64", "ROCKET_NO_SHARED_PACK=1" }, 0, 0, 0 },
    { "chained",   { "ROCKET_CHIP=rk3588", "ROCKET_MM_MT=8", "ROCKET_MM_NT=64", "ROCKET_MM_KT=64", "ROCKET_BATCH_SUBMIT=1", "ROCKET_KACC_CHAIN=2" }, 1, 0, 1 },
    { "rk3576",    { "ROCKET_CHIP=rk3576" }, 0, 1, 0 },
};
#define NCONF ((int)(sizeof configs / sizeof configs[0]))
static const char *kind_name[] = { "none", "prep", "fini", "alloc", "iova", "submit" };

/* One run of a case. Returns the BOs it leaked. */
static int one(const struct cas *c, struct run *r)
{
    memset(r, 0, sizeof *r);
    g_seed = 12345;
    mock_fill = c->fill;
    c->fn(r);
    return mock_restart();
}

static int sweep(int conf, int dump, const char *only)
{
    const struct cas *cs = configs[conf].rk3576 ? cases76 : cases88;
    const int ncs = configs[conf].rk3576 ? (int)(sizeof cases76 / sizeof *cases76)
                                         : (int)(sizeof cases88 / sizeof *cases88);
    int bad = 0;
    long points = 0, hit = 0;
    for (int i = 0; i < ncs; i++) {
        if ((only && strcmp(only, cs[i].name)) || (configs[conf].fp16 && !cs[i].fp16)) continue;
        struct run ref, got;
        one(&cs[i], &got);              /* settles the once-read state (arenas, LUT tables) */
        mock_reset_calls();
        one(&cs[i], &ref);
        if (dump) {
            for (int k = 0; k < ref.n; k++)
                printf("%s %s call %d rc %d %016llx\n", configs[conf].name, cs[i].name, k,
                       ref.rc[k], (unsigned long long)ref.h[k]);
            continue;
        }
        if (mock_lost) {
            printf("FAIL %s %s: %llu byte(s) the CPU wrote were discarded by a prep\n",
                   configs[conf].name, cs[i].name, (unsigned long long)mock_lost);
            bad++;
        }
        uint64_t count[MOCK_FAULT_KINDS];
        memcpy(count, mock_calls, sizeof count);
        for (int k = 0; k < ref.n; k++)
            if (ref.rc[k]) {
                printf("FAIL %s %s: call %d returned %d with nothing failing\n",
                       configs[conf].name, cs[i].name, k, ref.rc[k]);
                bad++;
            }
        struct run alt = ref;
        if (cs[i].fallback) {           /* the fused path's first allocation refused */
            mock_fault_arm(MOCK_FAULT_ALLOC, 0);
            one(&cs[i], &alt);
            mock_reset_calls();
            if (alt.rc[0]) { printf("FAIL %s %s: no fallback\n", configs[conf].name, cs[i].name); bad++; }
        }
        for (int kind = MOCK_FAULT_PREP; kind < MOCK_FAULT_KINDS; kind++) {
            int shown = 0;
            for (uint64_t nth = 0; nth < count[kind]; nth++) {
                mock_fault_arm(kind, nth);
                const int leaked = one(&cs[i], &got);
                points++;
                hit += mock_faulted;
                const int high = mock_highiova_submits;
                mock_reset_calls();
                if (leaked) {
                    bad++;
                    if (shown++ < 3)
                        printf("FAIL %s %s: %s fault %llu: %d BO(s) leaked\n",
                               configs[conf].name, cs[i].name, kind_name[kind],
                               (unsigned long long)nth, leaked);
                }
                if (high) {
                    bad++;
                    if (shown++ < 3)
                        printf("FAIL %s %s: %s fault %llu: a job named a BO past 4 GiB\n",
                               configs[conf].name, cs[i].name, kind_name[kind],
                               (unsigned long long)nth);
                }
                for (int k = 0; k < got.n; k++) {
                    /* A create or a pack that fails ends its sequence with a nonzero rc, so
                     * a zero-rc record always lines up with the reference's. */
                    if (got.rc[k] == 0 &&
                        (k >= ref.n || (got.h[k] != ref.h[k] && got.h[k] != alt.h[k]))) {
                        bad++;
                        if (shown++ < 3)
                            printf("FAIL %s %s: %s fault %llu: call %d returned 0 with a wrong "
                                   "output\n", configs[conf].name, cs[i].name, kind_name[kind],
                                   (unsigned long long)nth, k);
                    }
                }
            }
        }
    }
    if (!dump)
        printf("%-9s %s: %ld fault points, %ld reached, %d failures\n", configs[conf].name,
               bad ? "FAIL" : "ok", points, hit, bad);
    fflush(stdout);
    return bad != 0;
}

int main(int argc, char **argv)
{
    const int dump = argc > 1 && !strcmp(argv[1], "dump");
    const char *only = getenv("SYNC_FAULT_CASE"), *conf = getenv("SYNC_FAULT_CONFIG");
    int bad = 0;
    for (int c = 0; c < NCONF; c++) {
        if (conf && strcmp(conf, configs[c].name)) continue;
        fflush(stdout);
        pid_t p = fork();
        if (p < 0) { perror("fork"); return 1; }
        if (p == 0) {
            /* The library reports each injected failure; the gate's own lines are the output. */
            if (!getenv("SYNC_FAULT_VERBOSE")) rocket_log_set_callback(quiet, NULL);
            for (int e = 0; e < 6 && configs[c].env[e]; e++) putenv((char *)configs[c].env[e]);
            mock_batched = configs[c].batched;
            _exit(sweep(c, dump, only));
        }
        int st = 0;
        waitpid(p, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st)) {
            if (!WIFEXITED(st)) printf("FAIL %s: the sweep died (status 0x%x)\n", configs[c].name, st);
            bad = 1;
        }
    }
    if (!dump) printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}
