// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * rocket_prepacked_int4.c — resident-weight int4 (W4A4) matmul path.
 *
 * The int4 sibling of rocket_prepacked_int8.c: a pre-quantized int4 weight B[N,K]
 * (values one-per-int8_t in [-7,7]) is scattered into resident per-worker NPU BOs
 * ONCE, every matmul reuses them and only packs A. N fanned across worker fds.
 * Built to MEASURE int4's raw multicore throughput against the resident fp16/int8
 * bars at matched shapes (no model) — in particular whether int4's single-pass-K
 * (nKt=1, achievable by shrinking the tiles, ROCKET_MM_MT/NT) + 4x MAC beats the
 * readback-bound int8 path.
 *
 * int4 deltas vs rocket_prepacked_int8.c: in/wt NIBBLE-packed (2 int4/byte, BO
 * bytes = nibbles/2); feature cube C2=32; weight layout (N/64,K/32,64,32)
 * [gemm_weight_index_int4]; output int16 (cube C2=8), host-summed in int64 -> int32 C; Nt%64
 * (int4 N-group is 64). Host int64 K-accum (DPU-EW int16 K-accum is a later lever).
 * Self-contained (fp16/int8 paths untouched). Index helpers duplicated from
 * rocket_matmul.c, pinned by the bit-exact test (matmul_int4_tiled_rocket).
 */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocket_npu.h"
#include "rocket_hw_profile.h"
#include "npu_matmul.h"
#include "rocket_matmul.h"
#include "rocket_matmul_internal.h"   /* the group-wise tiling */
#include "rocket_cube.h"       /* the NPU cube index math + blocked moves */
#include "rocket_affinity.h"
#include "rocket_fanout.h"
#include "rocket_op.h"   /* rocket_op_iova_overflow — one 32-bit IOVA rule */
#include "rocket_log.h"     // centralized log channel
#include "rocket_chain.h"   // contiguous self-chaining regcmd layout (batched submit)

#define RK4_MAX_WORKERS ROCKET_FANOUT_MAX_WORKERS
#define I4_BATCH        ROCKET_FANOUT_BATCH
#define I4_RC_STRIDE    ROCKET_FANOUT_RC_STRIDE
#define I4_CBUF_BANK    RK3588_CBUF_BANK_BYTES

/* ============================================================================
 * SECTION — int4 tile-layout index math and small helpers
 * ==========================================================================*/

typedef struct {
    int n0, nsub;
    int Mt, Kt, Nt, nMt, nNt, nKt;
    int kt_per_group;                        /* K-tiles inside one quant group (group-wise; 0 else) */
    size_t in_slot, wt_slot, out_slot;       /* in/wt nibbles, out int16 elems */
    rocket_bo guard, regcmd, in_all, out_all;
    rocket_task_desc *tasks;
    void   *submit_dt;                       /* resident drm_rocket_task[] submit scratch */
    int64_t *acc;                            /* M*nsub (per-channel/raw-int32 path) */
    float   *facc;                           /* M*nsub (group-wise fp32 path) */
    int *bm0, *bn0, *bMtile, *bNtile, *bki;  /* bki = a tile's K-group index (group-wise) */
    size_t *boff;
} rk4_worker;

/* group: 0 = per-channel (raw int32 out); >0 = group-wise (Kt forced to group,
 * fp32 per-group-scaled out). A scratch is keyed on (M,K,N,group) — the two modes
 * use different K-tiling so they cannot share scratch. */
typedef struct { int M, K, N, nt, group; rk4_worker w[RK4_MAX_WORKERS]; } rk4_scratch;

/* A SIGNATURE, not a pointer to the scratch it was packed against: the slot cache
 * recycles its least recently used shape, so a held pointer would be one unrelated
 * shape away from dereferencing freed memory. See rocket_fanout.h. */
struct rocket_i4_weights {
    int M, K, N, nt, group;
    rocket_bo   wt[RK4_MAX_WORKERS];
    rocket_wsig sig[RK4_MAX_WORKERS];
};

struct rocket_i4_ctx {
    int nthreads;
    const struct rocket_hw_profile *hw; /* active machine-parameter profile (the multi-chip profile seam) */
    int fd[RK4_MAX_WORKERS];
    rocket_slot_cache scache;
};

/* ============================================================================
 * SECTION — Context lifecycle (worker fds) and shared per-shape scratch
 * ==========================================================================*/

/* N over nthreads, rounded up to a multiple of 64 (int4 N-group). */
static int rk4_nstep(int N, int nthreads) {
    return rocket_fanout_nstep(N, nthreads, 64);
}

rocket_i4_ctx *rocket_i4_ctx_create(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > RK4_MAX_WORKERS) nthreads = RK4_MAX_WORKERS;
    rocket_i4_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->nthreads = nthreads;
    ctx->hw = rocket_hw_current();
    for (int t = 0; t < nthreads; t++) ctx->fd[t] = -1;
    for (int t = 0; t < nthreads; t++) {
        ctx->fd[t] = rocket_open();
        if (ctx->fd[t] < 0) {
            ROCKET_LOGE("rocket_i4_ctx_create: rocket_open worker %d failed (%d)\n", t, ctx->fd[t]);
            for (int u = 0; u < t; u++) rocket_close(ctx->fd[u]);
            free(ctx); return NULL;
        }
    }
    return ctx;
}

static void rk4_worker_free(int fd, rk4_worker *w) {
    rocket_bo_free(fd, &w->guard);  rocket_bo_free(fd, &w->regcmd);
    rocket_bo_free(fd, &w->in_all); rocket_bo_free(fd, &w->out_all);
    free(w->tasks); free(w->submit_dt); free(w->acc); free(w->facc);
    free(w->bm0); free(w->bn0); free(w->bMtile); free(w->bNtile); free(w->bki); free(w->boff);
}

static void rk4_scratch_free(rocket_i4_ctx *ctx, rk4_scratch *sc) {
    if (!sc) return;
    for (int t = 0; t < sc->nt; t++) rk4_worker_free(ctx->fd[t], &sc->w[t]);
    free(sc);
}

static rk4_scratch *rk4_scratch_alloc(rocket_i4_ctx *ctx, int M, int K, int N, int group);

/* How the shared slot cache builds and releases one of our per-shape scratches. */
static void *rk4_slot_alloc(void *owner, const rocket_shape_key *k) {
    return rk4_scratch_alloc((rocket_i4_ctx *)owner, k->M, k->K, k->N, k->group);
}
static void rk4_slot_release(void *owner, void *slot) {
    rk4_scratch_free((rocket_i4_ctx *)owner, (rk4_scratch *)slot);
}
static const rocket_slot_ops rk4_slot_ops = { rk4_slot_alloc, rk4_slot_release };

void rocket_i4_ctx_free(rocket_i4_ctx *ctx) {
    if (!ctx) return;
    rocket_slot_cache_clear(&ctx->scache, ctx, &rk4_slot_ops);
    for (int t = 0; t < ctx->nthreads; t++)
        if (ctx->fd[t] >= 0) rocket_close(ctx->fd[t]);
    free(ctx);
}

static int rk4_worker_alloc(int fd, rk4_worker *w, int M, int tileM, int K, int nsub, int n0, int group) {
    w->n0 = n0; w->nsub = nsub;
    /* Plan the tiling at the CANONICAL tileM (= MAX_TILE), not the actual row count M,
     * so Mt/Kt/Nt — and hence the resident weight scatter layout (wt_slot/nNt/nKt) — are
     * M-INDEPENDENT. A weight packed at one M is then valid to compute against at ANY
     * other M, killing the short-prompt re-pack stall (warmup M=512 → small-M prefill
     * re-packed the whole model). The actual M sets only nMt and the host/BO sizing. */
    /* Group-wise plans K inside one quant group (int16-saturation-safe too): one K-tile is
     * one group wherever that fits the CBUF. */
    int rc = group > 0 ? mm_plan_int4_gw(tileM, K, nsub, group, &w->Mt, &w->Kt, &w->Nt)
                       : rocket_matmul_plan_int4(tileM, K, nsub, &w->Mt, &w->Kt, &w->Nt);
    if (rc < 0) {
        ROCKET_LOGE("rk4_worker_alloc: unsupported slice tileM=%d K=%d N=%d group=%d\n",
                tileM, K, nsub, group);
        return -1;
    }
    w->kt_per_group = group > 0 ? group / w->Kt : 0;
    w->nMt = (M + w->Mt - 1) / w->Mt;
    w->nNt = (nsub + w->Nt - 1) / w->Nt;
    w->nKt = (K + w->Kt - 1) / w->Kt;
    /* The tiling is canonical, the scratch is not: a call with fewer rows than Mt fills
     * only its own rows of each input and output slot, so those two slots are sized from
     * min(M, Mt). Each task programs its own Mtile, and the slots are only strides between
     * tiles. The weight slot keeps the canonical Nt and Kt. tests/prepacked_cost_gate holds
     * this path and its int8 and fp16 siblings to it. */
    const int slot_M = M < w->Mt ? M : w->Mt;
    w->in_slot  = (size_t)rocket_rup_sz(slot_M, 4) * rocket_rup_sz(w->Kt, 32);   /* int4 nibbles */
    w->wt_slot  = (size_t)rocket_rup_sz(w->Nt, 64) * rocket_rup_sz(w->Kt, 32);   /* int4 nibbles */
    w->out_slot = (size_t)rocket_rup_sz(slot_M, 4) * rocket_rup_sz(w->Nt, 16);   /* int16 elems  */

    size_t in_sz  = (size_t)w->nMt * w->nKt * (w->in_slot / 2) + I4_CBUF_BANK;
    size_t rc_sz  = (size_t)I4_BATCH * I4_RC_STRIDE * sizeof(uint64_t);
    /* NB: the output BO is intentionally left at I4_BATCH (NOT right-sized to the
     * live tile count). The fp16-KACC right-size wins because that
     * path syncs its output BO nKt times per matmul (sync-bound). int4 host-
     * accumulates and syncs its output BO only ONCE per job, so the sync term is
     * already negligible — right-sizing it is bit-exact but buys nothing measurable
     * (int4 resident throughput is noisy ~410-580 GOP/s across box state; the change
     * sat inside that band). The lever is specific to multi-sync paths. */
    size_t out_sz = (size_t)I4_BATCH * w->out_slot * sizeof(int16_t) + I4_CBUF_BANK;

    int ret = 0;
    ret |= rocket_bo_alloc(fd, 4096,  &w->guard);
    ret |= rocket_bo_alloc(fd, rc_sz,  &w->regcmd);
    ret |= rocket_bo_alloc(fd, in_sz,  &w->in_all);
    ret |= rocket_bo_alloc(fd, out_sz, &w->out_all);
    if (ret) { ROCKET_LOGE("rk4_worker_alloc: scratch BO alloc failed\n"); goto fail; }
    {
        rocket_bo *const chk[] = { &w->in_all, &w->out_all, &w->regcmd };
        if (rocket_op_iova_overflow("rk4_worker_alloc", chk, 3)) goto fail;
    }
    /* Zero the input once. The tiling is fixed for this scratch's life, so every call's scatter
     * writes the same lanes and no other: padding zeroed here stays zero. */
    if (rocket_bo_prep(fd, &w->in_all, 1, 0) != 0) goto fail;
    memset(w->in_all.ptr, 0, w->in_all.size);
    if (rocket_bo_fini(fd, &w->in_all) != 0) goto fail;
    w->tasks  = malloc(I4_BATCH * sizeof(*w->tasks));
    w->submit_dt = malloc(rocket_submit_scratch_size(I4_BATCH));  /* reused every submit; no per-job calloc */
    if (group > 0) { w->facc = malloc((size_t)M * nsub * sizeof(float));   w->bki = malloc(I4_BATCH * sizeof(int)); }
    else             w->acc  = malloc((size_t)M * nsub * sizeof(int64_t));
    w->bm0    = malloc(I4_BATCH * sizeof(int));   w->bn0    = malloc(I4_BATCH * sizeof(int));
    w->bMtile = malloc(I4_BATCH * sizeof(int));   w->bNtile = malloc(I4_BATCH * sizeof(int));
    w->boff   = malloc(I4_BATCH * sizeof(size_t));
    if (!w->tasks || !w->submit_dt || (group > 0 ? (!w->facc || !w->bki) : !w->acc) ||
        !w->bm0 || !w->bn0 || !w->bMtile || !w->bNtile || !w->boff) {
        ROCKET_LOGE("rk4_worker_alloc: host scratch alloc failed\n"); goto fail;
    }
    return 0;
fail:
    rk4_worker_free(fd, w); memset(w, 0, sizeof(*w)); return -1;
}

static rk4_scratch *rk4_scratch_alloc(rocket_i4_ctx *ctx, int M, int K, int N, int group) {
    if (M <= 0 || K <= 0 || N <= 0) return NULL;   /* else the N split yields no worker at all */
    rk4_scratch *sc = calloc(1, sizeof(*sc));
    if (!sc) return NULL;
    sc->M = M; sc->K = K; sc->N = N; sc->group = group;
    int Nstep = rk4_nstep(N, ctx->nthreads);
    int t = 0;
    for (; t < ctx->nthreads; t++) {
        int n0 = t * Nstep;
        if (n0 >= N) break;
        int nsub = (n0 + Nstep > N) ? (N - n0) : Nstep;
        if (rk4_worker_alloc(ctx->fd[t], &sc->w[t], M, ctx->hw->max_tile, K, nsub, n0, group) < 0) goto fail;
    }
    sc->nt = t;
    return sc;
fail:
    for (int u = 0; u < t; u++) rk4_worker_free(ctx->fd[u], &sc->w[u]);
    free(sc); return NULL;
}

/* Find (or build + cache) the per-shape scratch. NULL only on an alloc failure: a full
 * cache recycles its least recently used shape rather than refusing. */
static rk4_scratch *rk4_ctx_scratch(rocket_i4_ctx *ctx, int M, int K, int N, int group) {
    const rocket_shape_key k = { M, K, N, group, 0 };
    return rocket_slot_get(&ctx->scache, ctx, &k, &rk4_slot_ops);
}

/* This scratch's per-worker weight layout, as a signature a resident weight can hold.
 * wt_bytes is exactly what rk4_scatter_weights allocates (nibbles -> bytes). */
static rocket_wsig rk4_wsig(const rk4_scratch *sc, int t) {
    const rk4_worker *w = &sc->w[t];
    return (rocket_wsig){ w->n0, w->nsub, w->Kt, w->Nt, w->nKt, w->nNt, w->wt_slot,
                          (size_t)w->nNt * w->nKt * (w->wt_slot / 2) + I4_CBUF_BANK };
}

/* The CALL's M must satisfy M%4, and nothing upstream checks it: the pack-time shape
 * check only saw the PACK's M, and rk4_worker_alloc plans at the canonical tileM (=
 * MAX_TILE), so rocket_matmul_plan_int4's own M%4 guard never sees the call's M either.
 * M-independence is what makes the gap reachable — varying M against one packed weight is
 * the feature. The int8 twin's sweep once returned garbage at M = 1/2/3/5/6 with rc=0, before
 * the packed feature-surface stride (cna_feature_surf_stride) made a task exact at any M; this
 * path has not been run unaligned since, so the planners' M%4 rule is enforced here. Reject
 * rather than pad: padding M would need a matching pad of a_scale, which only the caller can
 * supply. */
static int rk4_call_m_ok(const char *who, int M) {
    if (M % 4 != 0 || M <= 0) {
        ROCKET_LOGE("%s: M=%d must be a positive multiple of 4 (the resident tiling takes "
                "rows in fours) — pad rows caller-side\n", who, M);
        return 0;
    }
    return 1;
}

/* True iff a weight scattered for the `packed` scratch's per-worker tile layout is valid
 * to compute against the `sc` scratch (a different call-M). The weight bytes depend only
 * on the N-split + Nt/Kt/nNt/nKt/wt_slot; canonical tiling makes these M-independent, so
 * this holds for every M — but check defensively (e.g. a ROCKET_MM_* env override between
 * pack and compute) so a genuine mismatch returns -2 instead of miscomputing. */
static int rk4_weight_fits(const rocket_i4_weights *w, const rk4_scratch *sc) {
    if (!w || !sc) return 0;
    if (w->K != sc->K || w->N != sc->N || w->group != sc->group || w->nt != sc->nt)
        return 0;
    for (int t = 0; t < sc->nt; t++) {
        const rocket_wsig now = rk4_wsig(sc, t);
        if (!rocket_wsig_eq(&w->sig[t], &now)) return 0;
    }
    return 1;
}

/* ============================================================================
 * SECTION — Resident int4 weight packing (per-channel and group-wise variants)
 * ==========================================================================*/

/* Scatter a pre-quantized int4 weight B[N,K] into the resident per-worker NPU BOs
 * (nibble-packed, (N/64,K/32,64,32) layout per K-tile). Shared by both pack
 * variants; the worker's Kt/nKt tiling (CBUF-max or =group) is already fixed. */
static int rk4_scatter_weights(rocket_i4_ctx *ctx, rk4_scratch *sc, rocket_i4_weights *w,
                               const int8_t *B, int K) {
    int t = 0;
    for (; t < sc->nt; t++) {
        rk4_worker *ww = &sc->w[t];
        size_t wt_sz = (size_t)ww->nNt * ww->nKt * (ww->wt_slot / 2) + I4_CBUF_BANK;
        rocket_bo *const chk[] = { &w->wt[t] };
        if (rocket_bo_alloc(ctx->fd[t], wt_sz, &w->wt[t]) != 0 ||
            rocket_op_iova_overflow("rocket_i4_weights_pack", chk, 1)) {
            ROCKET_LOGE("rocket_i4_weights_pack: wt BO alloc/IOVA failed (worker %d, %zuMB)\n", t, wt_sz >> 20);
            if (w->wt[t].handle) rocket_bo_free(ctx->fd[t], &w->wt[t]);
            goto fail;
        }
        if (rocket_bo_prep(ctx->fd[t], &w->wt[t], 1, 0) != 0) {  /* sync failed (logged) */
            rocket_bo_free(ctx->fd[t], &w->wt[t]); goto fail;    /* fail frees [0,t); free t here */
        }
        memset(w->wt[t].ptr, 0, w->wt[t].size);
        const int8_t *Bslice = B + (size_t)ww->n0 * K;
        for (int ni = 0; ni < ww->nNt; ni++) {
            int n0 = ni * ww->Nt, Ntile = (ww->nsub - n0 < ww->Nt) ? (ww->nsub - n0) : ww->Nt;
            for (int ki = 0; ki < ww->nKt; ki++) {
                int k0 = ki * ww->Kt, Ktile = (K - k0 < ww->Kt) ? (K - k0) : ww->Kt;
                uint8_t *slot = (uint8_t *)w->wt[t].ptr + (size_t)(ni * ww->nKt + ki) * (ww->wt_slot / 2);
                i4_wt_scatter(slot, Bslice, (size_t)K, n0, k0, Ntile, Ktile);
            }
        }
        if (rocket_bo_fini(ctx->fd[t], &w->wt[t]) != 0) {
            rocket_bo_free(ctx->fd[t], &w->wt[t]); goto fail;
        }
    }
    return 0;
fail:
    for (int u = 0; u < t; u++) rocket_bo_free(ctx->fd[u], &w->wt[u]);
    return -1;
}

/* Up-front shape contract — else rk4_worker_alloc fails deep inside with an opaque
 * "unsupported slice". N%64 (the int4 weight N-group) keeps every N-slice aligned; K%32 the
 * K-group; M%4 the planner's row unit (pad caller-side). Positive, because a negative multiple
 * passes every remainder test and then splits into no worker at all. */
static int rk4_shape_ok(const char *who, int M, int K, int N) {
    if (M <= 0 || K <= 0 || N <= 0 || N % 64 != 0 || K % 32 != 0 || M % 4 != 0) {
        ROCKET_LOGE("%s: unsupported shape M=%d K=%d N=%d (need positive, N%%64, K%%32, M%%4)\n",
                who, M, K, N);
        return 0;
    }
    return 1;
}

rocket_i4_weights *rocket_i4_weights_pack(rocket_i4_ctx *ctx, int M, int K, int N, const int8_t *B) {
    if (!ctx || !B) return NULL;
    if (!rk4_shape_ok("rocket_i4_weights_pack", M, K, N)) return NULL;
    rk4_scratch *sc = rk4_ctx_scratch(ctx, M, K, N, 0);
    if (!sc) return NULL;
    rocket_i4_weights *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->M = M; w->K = K; w->N = N; w->nt = sc->nt; w->group = 0;
    for (int t = 0; t < sc->nt; t++) w->sig[t] = rk4_wsig(sc, t);
    if (rk4_scatter_weights(ctx, sc, w, B, K) < 0) { free(w); return NULL; }
    return w;
}

/* Group-wise resident pack: like rocket_i4_weights_pack but with the K-tile forced
 * to `group` (so each tile is one quant group). The matmul partner is
 * rocket_matmul_int4_prepacked_gw (per-group fp32 dequant). Hadamard, when used,
 * is baked into B by the caller (the rotation is product-preserving). */
rocket_i4_weights *rocket_i4_weights_pack_gw(rocket_i4_ctx *ctx, int M, int K, int N,
                                             const int8_t *B, int group) {
    if (!ctx || !B) return NULL;
    if (!rk4_shape_ok("rocket_i4_weights_pack_gw", M, K, N)) return NULL;
    if (group < 32 || group % 32 || K % group || 49 * group >= 32767) {
        ROCKET_LOGE("rocket_i4_weights_pack_gw: bad group=%d (need %%32, |K, 49*group<32767) K=%d\n",
                group, K);
        return NULL;
    }
    rk4_scratch *sc = rk4_ctx_scratch(ctx, M, K, N, group);
    if (!sc) return NULL;
    rocket_i4_weights *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->M = M; w->K = K; w->N = N; w->nt = sc->nt; w->group = group;
    for (int t = 0; t < sc->nt; t++) w->sig[t] = rk4_wsig(sc, t);
    if (rk4_scatter_weights(ctx, sc, w, B, K) < 0) { free(w); return NULL; }
    return w;
}

void rocket_i4_weights_free(rocket_i4_ctx *ctx, rocket_i4_weights *w) {
    if (!ctx || !w) return;
    for (int t = 0; t < w->nt; t++) rocket_bo_free(ctx->fd[t], &w->wt[t]);
    free(w);
}

size_t rocket_i4_weights_bytes(const rocket_i4_weights *w) {
    if (!w) return 0;
    /* Resident NPU-BO footprint = the per-worker nibble-packed weight tiles (the
     * shared scratch is cached across weights and not counted here). */
    size_t bytes = 0;
    for (int t = 0; t < w->nt; t++) bytes += w->wt[t].size;
    return bytes;
}

/* ============================================================================
 * SECTION — Per-channel compute thread and public API (raw int32 output)
 * ==========================================================================*/

typedef struct {
    int fd; rk4_worker *ww; const rocket_bo *wt;
    const int8_t *A; int32_t *C;
    int M, K, N, idx, core_base, ret;
} rk4_arg;

static void *rk4_thread(void *a) {
    rk4_arg *t = (rk4_arg *)a;
    /* _based, not rocket_pin_worker: the rotation base is __thread, so a freshly created
     * worker always reads 0 and two in-process pools would collide on the same A76s. */
    rocket_pin_worker_based(t->idx, t->core_base);
    rk4_worker *w = t->ww;
    int fd = t->fd, M = t->M, K = t->K, N = t->N, nsub = w->nsub;
    int Mt = w->Mt, Kt = w->Kt, Nt = w->Nt, nMt = w->nMt, nNt = w->nNt, nKt = w->nKt;
    t->ret = 0;

    /* pack A[M,K] -> (K/32,M,32) int4 nibble feature cube */
    if (rocket_bo_prep(fd, &w->in_all, 1, 0) != 0) { t->ret = -1; return NULL; }  /* sync failed (logged) */
    for (int mi = 0; mi < nMt; mi++) {
        int m0 = mi * Mt, Mtile = (M - m0 < Mt) ? (M - m0) : Mt;
        for (int ki = 0; ki < nKt; ki++) {
            int k0 = ki * Kt, Ktile = (K - k0 < Kt) ? (K - k0) : Kt;
            uint8_t *slot = (uint8_t *)w->in_all.ptr + (size_t)(mi * nKt + ki) * (w->in_slot / 2);
            i4_feat_scatter(slot, t->A, (size_t)K, m0, k0, Mtile, Ktile);
        }
    }
    /* Flush the packed input before the NPU reads it (propagate sync failure). */
    if ((t->ret = rocket_bo_fini(fd, &w->in_all)) != 0) return NULL;

    int64_t *acc = w->acc;
    memset(acc, 0, (size_t)M * nsub * sizeof(int64_t));
    uint64_t npu_regs[256] = {0};
    rocket_task_desc *tasks = w->tasks;
    /* Contiguous chaining stays off. The int8 matmul chains bit-exactly
     * (tests/int8_chain_probe), but this path writes int16 through its own output
     * stage, and no int4 chain has been scored against a CPU model. Gapped still
     * batches into one ioctl (lever 1). See rocket_prepacked_int8.c. */
    int chained = 0;
    (void)rkt_chain_enabled;
    int total = nMt * nNt * nKt, done_tiles = 0, nb = 0;
    for (int mi = 0; mi < nMt; mi++) {
        int m0 = mi * Mt, Mtile = (M - m0 < Mt) ? (M - m0) : Mt;
        for (int ni = 0; ni < nNt; ni++) {
            int n0 = ni * Nt, Ntile = (nsub - n0 < Nt) ? (nsub - n0) : Nt;
            for (int ki = 0; ki < nKt; ki++) {
                int Ktile = (K - ki * Kt < Kt) ? (K - ki * Kt) : Kt;
                if (nb == 0 && (t->ret = rocket_bo_prep(fd, &w->regcmd, 1, 0)) != 0) return NULL;
                size_t out_off = (size_t)nb * w->out_slot;
                gemm_params_t p = {
                    .m = (uint16_t)Mtile, .k = (uint16_t)Ktile, .n = (uint16_t)Ntile,
                    .input_iova   = (uint32_t)(w->in_all.dma_address + (size_t)(mi*nKt+ki) * (w->in_slot / 2)),
                    .weights_iova = (uint32_t)(t->wt->dma_address     + (size_t)(ni*nKt+ki) * (w->wt_slot / 2)),
                    .output_iova  = (uint32_t)(w->out_all.dma_address + out_off * sizeof(int16_t)),
                    .tasks = npu_regs,
                };
                if ((t->ret = gen_gemm_int4(&p)) != 0) {
                    ROCKET_LOGE("rocket_matmul_int4_prepacked: gen failed (%d)\n", t->ret); return NULL;
                }
                if (p.task_count > I4_RC_STRIDE) {  /* unconditional: -DNDEBUG strips asserts */
                    ROCKET_LOGE("rocket_matmul_int4_prepacked: regcmd slot overflow "
                            "(task_count %u > %d words)\n", p.task_count, I4_RC_STRIDE);
                    t->ret = -1; return NULL;
                }
                if (rkt_chain_pack(chained, &w->regcmd, tasks, nb, npu_regs,
                                   p.task_count, I4_RC_STRIDE) != 0) {
                    t->ret = -1; return NULL;
                }
                w->bm0[nb] = m0; w->bn0[nb] = n0; w->bMtile[nb] = Mtile; w->bNtile[nb] = Ntile; w->boff[nb] = out_off;
                nb++; done_tiles++;
                if (nb == I4_BATCH || done_tiles == total) {
                    /* Seal the chain then flush regcmd + ready output before submit. */
                    rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);
                    if ((t->ret = rocket_bo_fini(fd, &w->regcmd))   != 0) return NULL;
                    if ((t->ret = rocket_bo_prep(fd, &w->out_all, 1, 0)) != 0) return NULL;
                    if ((t->ret = rocket_bo_fini(fd, &w->out_all))  != 0) return NULL;
                    uint32_t in_h[]  = { w->in_all.handle, t->wt->handle, w->regcmd.handle };
                    uint32_t out_h[] = { w->out_all.handle };
                    if ((t->ret = rocket_submit_tasks_pre(fd, w->submit_dt, tasks, nb, in_h, 3, out_h, 1, 0)) != 0) return NULL;
                    if ((t->ret = rocket_bo_prep(fd, &w->out_all, 0, rocket_fanout_wait_ns())) != 0) {
                        ROCKET_LOGE("rocket_matmul_int4_prepacked: WAIT TIMEOUT (%d) M=%d K=%d N=%d slice=%d\n",
                                t->ret, M, K, nsub, w->n0);
                        return NULL;
                    }
                    int16_t *ob = (int16_t *)w->out_all.ptr;
                    for (int j = 0; j < nb; j++) {
                        int16_t *slot = ob + w->boff[j];
#define MM_ACC_(h_, nn_, v_) \
    (acc[(size_t)(w->bm0[j] + (h_) - 1) * nsub + (w->bn0[j] + (nn_) - 1)] += (int64_t)(v_))
                        MM_CUBE_GATHER(int16_t, 8, out_idx_i4, slot,
                                       w->bMtile[j], w->bNtile[j], MM_ACC_);
#undef MM_ACC_
                    }
                    if ((t->ret = rocket_bo_fini(fd, &w->out_all)) != 0) return NULL;
                    nb = 0;
                }
            }
        }
    }
    for (int m = 0; m < M; m++)
        for (int n = 0; n < nsub; n++)
            t->C[(size_t)m * N + (w->n0 + n)] = (int32_t)acc[(size_t)m * nsub + n];
    return NULL;
}

int rocket_matmul_int4_prepacked(rocket_i4_ctx *ctx, int M, int K, int N,
                                 const int8_t *A, int32_t *C, rocket_i4_weights *w) {
    if (!ctx || !w || !A || !C) return -1;
    if (w->group != 0) {   /* a group-wise scratch has no int64 accumulator to write into */
        ROCKET_LOGE("rocket_matmul_int4_prepacked: weight is group-wise (group=%d) — "
                "use rocket_matmul_int4_prepacked_gw\n", w->group);
        return -1;
    }
    if (!rk4_call_m_ok("rocket_matmul_int4_prepacked", M)) return -1;
    if (K != w->K || N != w->N) {
        ROCKET_LOGE("rocket_matmul_int4_prepacked: shape K=%d N=%d != packed %d/%d\n",
                K, N, w->K, w->N);
        return -1;
    }
    /* Use the scratch for the CALL's M (not the pack-time M): the resident weight is
     * M-independent (canonical tiling), so it is reused across M with no re-pack. Reject
     * only a genuine tiling mismatch (-2) so the caller re-packs. */
    rk4_scratch *sc = rk4_ctx_scratch(ctx, M, K, N, w->group);
    if (!sc) return -1;
    if (!rk4_weight_fits(w, sc)) {
        ROCKET_LOGE("rocket_matmul_int4_prepacked: weight tiling (packed M=%d) "
                "incompatible with M=%d — re-pack needed\n", w->M, M);
        return -2;
    }
    rk4_arg args[RK4_MAX_WORKERS];
    const int core_base = rocket_affinity_get_base();  /* read on the CALLING thread */
    for (int t = 0; t < sc->nt; t++) {
        args[t] = (rk4_arg){ ctx->fd[t], &sc->w[t], &w->wt[t], A, C, M, K, N, t, core_base, 0 };
    }
    rocket_fanout_run(sc->nt, args, sizeof args[0], rk4_thread);
    int ret = 0;
    for (int t = 0; t < sc->nt; t++) {
        if (args[t].ret) ret = args[t].ret;
    }
    return ret;
}

/* ============================================================================
 * SECTION — Group-wise int4 (W4A4): per-group fp32 dequant compute and API
 * ==========================================================================*/

/* ===========================================================================
 * Group-wise resident int4: the int4-resident sibling of rocket_matmul_int4_groupwise.
 * Each worker tiles K at Kt=group, so a tile's int16 partial is exactly one quant
 * group's contribution; it is dequantized in fp32 by a_scale[m,g]*b_scale[n,g] and
 * accumulated across groups on the host. Weight resident (rocket_i4_weights_pack_gw);
 * only A is packed per call. This is the in-model W4A4 path: the ggml-rocket backend
 * bakes Hadamard into the resident B once and rotates A per call (product-preserving).
 * ===========================================================================*/
typedef struct {
    int fd; rk4_worker *ww; const rocket_bo *wt;
    const int8_t *A; const float *a_scale; const float *b_scale; float *Cf;
    int M, K, N, group, idx, core_base, ret;
} rk4_arg_gw;

static void *rk4_thread_gw(void *a) {
    rk4_arg_gw *t = (rk4_arg_gw *)a;
    /* _based, not rocket_pin_worker: the rotation base is __thread, so a freshly created
     * worker always reads 0 and two in-process pools would collide on the same A76s. */
    rocket_pin_worker_based(t->idx, t->core_base);
    rk4_worker *w = t->ww;
    int fd = t->fd, M = t->M, K = t->K, nsub = w->nsub, group = t->group;
    int Mt = w->Mt, Kt = w->Kt, Nt = w->Nt, nMt = w->nMt, nNt = w->nNt, nKt = w->nKt;
    int nG = K / group;                          /* quant groups along K */
    t->ret = 0;

    /* pack A[M,K] -> (group/32,M,32) int4 nibble feature cube (Kt=group tiling) */
    if (rocket_bo_prep(fd, &w->in_all, 1, 0) != 0) { t->ret = -1; return NULL; }  /* sync failed (logged) */
    for (int mi = 0; mi < nMt; mi++) {
        int m0 = mi * Mt, Mtile = (M - m0 < Mt) ? (M - m0) : Mt;
        for (int ki = 0; ki < nKt; ki++) {
            int k0 = ki * Kt, Ktile = (K - k0 < Kt) ? (K - k0) : Kt;
            uint8_t *slot = (uint8_t *)w->in_all.ptr + (size_t)(mi * nKt + ki) * (w->in_slot / 2);
            i4_feat_scatter(slot, t->A, (size_t)K, m0, k0, Mtile, Ktile);
        }
    }
    if ((t->ret = rocket_bo_fini(fd, &w->in_all)) != 0) return NULL;

    float *facc = w->facc;
    memset(facc, 0, (size_t)M * nsub * sizeof(float));
    uint64_t npu_regs[256] = {0};
    rocket_task_desc *tasks = w->tasks;
    /* Contiguous chaining stays off. The int8 matmul chains bit-exactly
     * (tests/int8_chain_probe), but this path writes int16 through its own output
     * stage, and no int4 chain has been scored against a CPU model. Gapped still
     * batches into one ioctl (lever 1). See rocket_prepacked_int8.c. */
    int chained = 0;
    (void)rkt_chain_enabled;
    int total = nMt * nNt * nKt, done_tiles = 0, nb = 0;
    for (int mi = 0; mi < nMt; mi++) {
        int m0 = mi * Mt, Mtile = (M - m0 < Mt) ? (M - m0) : Mt;
        for (int ni = 0; ni < nNt; ni++) {
            int n0 = ni * Nt, Ntile = (nsub - n0 < Nt) ? (nsub - n0) : Nt;
            for (int ki = 0; ki < nKt; ki++) {
                int Ktile = (K - ki * Kt < Kt) ? (K - ki * Kt) : Kt;
                if (nb == 0 && (t->ret = rocket_bo_prep(fd, &w->regcmd, 1, 0)) != 0) return NULL;
                size_t out_off = (size_t)nb * w->out_slot;
                gemm_params_t p = {
                    .m = (uint16_t)Mtile, .k = (uint16_t)Ktile, .n = (uint16_t)Ntile,
                    .input_iova   = (uint32_t)(w->in_all.dma_address + (size_t)(mi*nKt+ki) * (w->in_slot / 2)),
                    .weights_iova = (uint32_t)(t->wt->dma_address     + (size_t)(ni*nKt+ki) * (w->wt_slot / 2)),
                    .output_iova  = (uint32_t)(w->out_all.dma_address + out_off * sizeof(int16_t)),
                    .tasks = npu_regs,
                };
                if ((t->ret = gen_gemm_int4(&p)) != 0) {
                    ROCKET_LOGE("rocket_matmul_int4_prepacked_gw: gen failed (%d)\n", t->ret); return NULL;
                }
                if (p.task_count > I4_RC_STRIDE) {  /* unconditional: -DNDEBUG strips asserts */
                    ROCKET_LOGE("rocket_matmul_int4_prepacked_gw: regcmd slot overflow "
                            "(task_count %u > %d words)\n", p.task_count, I4_RC_STRIDE);
                    t->ret = -1; return NULL;
                }
                if (rkt_chain_pack(chained, &w->regcmd, tasks, nb, npu_regs,
                                   p.task_count, I4_RC_STRIDE) != 0) {
                    t->ret = -1; return NULL;
                }
                w->bm0[nb] = m0; w->bn0[nb] = n0; w->bMtile[nb] = Mtile; w->bNtile[nb] = Ntile;
                w->bki[nb] = ki / w->kt_per_group; w->boff[nb] = out_off;
                nb++; done_tiles++;
                if (nb == I4_BATCH || done_tiles == total) {
                    /* Seal the chain then flush regcmd + ready output before submit. */
                    rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);
                    if ((t->ret = rocket_bo_fini(fd, &w->regcmd))   != 0) return NULL;
                    if ((t->ret = rocket_bo_prep(fd, &w->out_all, 1, 0)) != 0) return NULL;
                    if ((t->ret = rocket_bo_fini(fd, &w->out_all))  != 0) return NULL;
                    uint32_t in_h[]  = { w->in_all.handle, t->wt->handle, w->regcmd.handle };
                    uint32_t out_h[] = { w->out_all.handle };
                    if ((t->ret = rocket_submit_tasks_pre(fd, w->submit_dt, tasks, nb, in_h, 3, out_h, 1, 0)) != 0) return NULL;
                    if ((t->ret = rocket_bo_prep(fd, &w->out_all, 0, rocket_fanout_wait_ns())) != 0) {
                        ROCKET_LOGE("rocket_matmul_int4_prepacked_gw: WAIT TIMEOUT (%d) M=%d K=%d N=%d slice=%d\n",
                                t->ret, M, K, nsub, w->n0);
                        return NULL;
                    }
                    int16_t *ob = (int16_t *)w->out_all.ptr;
                    for (int j = 0; j < nb; j++) {
                        int16_t *slot = ob + w->boff[j];
                        int g = w->bki[j];                       /* this tile's K-group */
#define MM_ACC_(h_, nn_, v_) do {                                                  \
    size_t mrow_ = (size_t)(w->bm0[j] + (h_) - 1);                                 \
    int ncol_loc_ = w->bn0[j] + (nn_) - 1;   /* within this worker's N-slice */    \
    int ncol_ = w->n0 + ncol_loc_;           /* global N index (b_scale)     */    \
    facc[mrow_ * nsub + ncol_loc_] += t->a_scale[mrow_ * nG + g] *                 \
        t->b_scale[(size_t)ncol_ * nG + g] * (float)(v_);                          \
} while (0)
                        MM_CUBE_GATHER(int16_t, 8, out_idx_i4, slot,
                                       w->bMtile[j], w->bNtile[j], MM_ACC_);
#undef MM_ACC_
                    }
                    if ((t->ret = rocket_bo_fini(fd, &w->out_all)) != 0) return NULL;
                    nb = 0;
                }
            }
        }
    }
    for (int m = 0; m < M; m++)
        for (int n = 0; n < nsub; n++)
            t->Cf[(size_t)m * t->N + (w->n0 + n)] = facc[(size_t)m * nsub + n];
    return NULL;
}

int rocket_matmul_int4_prepacked_gw(rocket_i4_ctx *ctx, int M, int K, int N,
                                    const int8_t *A, const float *a_scale,
                                    const float *b_scale, float *Cf, rocket_i4_weights *w) {
    if (!ctx || !w || !A || !a_scale || !b_scale || !Cf || w->group <= 0) return -1;
    if (!rk4_call_m_ok("rocket_matmul_int4_prepacked_gw", M)) return -1;
    if (K != w->K || N != w->N) {
        ROCKET_LOGE("rocket_matmul_int4_prepacked_gw: shape K=%d N=%d != packed %d/%d\n",
                K, N, w->K, w->N);
        return -1;
    }
    /* Scratch for the CALL's M; the resident weight is M-independent (canonical tiling),
     * so reuse it across M with no re-pack. Reject a genuine tiling mismatch (-2). */
    rk4_scratch *sc = rk4_ctx_scratch(ctx, M, K, N, w->group);
    if (!sc) return -1;
    if (!rk4_weight_fits(w, sc)) {
        ROCKET_LOGE("rocket_matmul_int4_prepacked_gw: weight tiling (packed M=%d) "
                "incompatible with M=%d — re-pack needed\n", w->M, M);
        return -2;
    }
    rk4_arg_gw args[RK4_MAX_WORKERS];
    const int core_base = rocket_affinity_get_base();  /* read on the CALLING thread */
    for (int t = 0; t < sc->nt; t++) {
        args[t] = (rk4_arg_gw){ ctx->fd[t], &sc->w[t], &w->wt[t], A, a_scale, b_scale, Cf,
                                M, K, N, w->group, t, core_base, 0 };
    }
    rocket_fanout_run(sc->nt, args, sizeof args[0], rk4_thread_gw);
    int ret = 0;
    for (int t = 0; t < sc->nt; t++) {
        if (args[t].ret) ret = args[t].ret;
    }
    return ret;
}
