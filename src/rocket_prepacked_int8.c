// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * rocket_prepacked_int8.c — resident-weight int8 (W8A8) matmul path.
 *
 * The int8 sibling of rocket_prepacked.c's fp16 pack-weights-once path. A
 * pre-quantized int8 weight B[N,K] is scattered into resident per-worker NPU BOs
 * ONCE (rocket_i8_weights_pack); every later matmul reuses them and only packs A
 * (rocket_matmul_int8_prepacked). This removes the per-call int8 weight scatter
 * ("packB") that the one-shot rocket_matmul_int8 pays every call — the same lever
 * proved for fp16 (~9% of per-matmul wall), now on the int8 path whose
 * 11GB whole-model footprint fits across the 5 worker fds' 4GB IOVA windows.
 *
 * The COMPUTE core is int8's own (it is not fp16's rkw_run wearing a cast: the operand
 * types, the BO geometry and the accumulator all differ, and int8 has no NPU-side
 * K-accum ping-pong at all, since no integer EW add is implemented). Everything AROUND it
 * — the pool shape, the slot cache, the fence deadline, the column split and the
 * spawn/join — is rocket_fanout.h's, shared with fp16/int4/bf16. The compute mirrors
 * rocket_matmul_int8's host K-accum (no int8 NPU K-accum is implemented: each K tile's
 * int32 partial is read back and summed on the host). The per-channel mode sums straight
 * into C in wrapping 32-bit arithmetic, which equals the int64 sum truncated to int32, so it
 * is bit-identical to the one-shot path's int64 accumulator and exact while |sum| < 2^31.
 *
 * TWO MODES, one compute core (rki_thread), selected by the weight's `group`:
 *
 *   group == 0  PER-CHANNEL. Raw int32 C[M,N], host K-accum into C itself. The W8A8
 *               in-model path; the backend owns the per-row/per-channel dequant.
 *   group  > 0  GROUP-WISE. Each K-tile is kept inside ONE quant group, so its
 *               int32 partial can be scaled by that group's a_scale[m,g]*b_scale[n,g]
 *               as it is read back, and fp32-accumulated into Cf[M,N]. This is what a
 *               NATIVELY quantized weight needs — a GGUF MXFP4/Q8_0/Q4_K block carries
 *               one scale per K-block, and the NPU cannot apply a K-blocked scale
 *               on-chip (at the output stage K is fully contracted). The integer partials
 *               are already read back to the host at every K-tile boundary (no on-device
 *               integer K-accum is implemented), so the block scale rides along a readback
 *               that is being paid for regardless: it fuses into the accumulate loop, and
 *               on the NEON readback the group-wise call reads 0.97-0.99x the per-channel
 *               one at M 64 and 0.81-0.90x at M 256 (moe_gw_bench, gpt-oss's expert, HW
 *               sweep 2026-10-09, RK1). Resident-int8 + group-wise is
 *               the combination that deletes the per-micro-batch host dequant for a
 *               GGUF-quant weight: the int8 codes never leave the NPU.
 *
 * Both modes share the A-pack, regcmd, batching and submit; they differ only in the
 * readback accumulate and the final scatter. Each is bit-exact against its one-shot oracle
 * (matmul_int8_prepacked_rocket, matmul_int8_prepacked_gw_rocket).
 *
 * Layout: weights resident per-NAME (the per-worker int8 wt BOs, the only
 * per-weight alloc); input/output/regcmd/host-accum scratch is shared per-(M,K,N,group)
 * shape on the ctx (reused every call — the two modes tile K differently, so they
 * cannot share a scratch). N is fanned across worker fds (one
 * drm_sched entity per fd -> the 3 NPU cores run in parallel). Each worker owns
 * its scratch and runs serially, so the shared scratch is race-free.
 *
 * int8 tile layout: input feature cube C2=16, weight blocks 32 x 32 (== gemm_weight_index_int8()),
 * int32-output cube C2=4. The index helpers (feat_idx_i8/wt_idx_i8/out_idx_i8) are
 * rocket_cube.h's, shared with rocket_matmul.c, and the standalone test pins this path
 * bit-exact against the one-shot oracle.
 */
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocket_npu.h"
#include "rocket_hw_profile.h"
#include "npu_matmul.h"
#include "rocket_matmul.h"
#include "rocket_cube.h"                /* the NPU cube index math + blocked moves */
#include "rocket_matmul_internal.h"  /* the ROCKET_MM_PROFILE buckets */
#include "rocket_affinity.h"
#include "rocket_fanout.h"
#include "rocket_op.h"   /* rocket_op_iova_overflow — one 32-bit IOVA rule */
#include "rocket_log.h"     // centralized log channel
#include "rocket_chain.h"   // contiguous self-chaining regcmd layout (batched submit)

#define RKI_MAX_WORKERS ROCKET_FANOUT_MAX_WORKERS
#define I8_BATCH        ROCKET_FANOUT_BATCH
#define I8_RC_STRIDE    ROCKET_FANOUT_RC_STRIDE
#define I8_CBUF_BANK    RK3588_CBUF_BANK_BYTES /* tail pad so a tile's DMA never runs off the BO end */

/* ============================================================================
 * SECTION — int8 tile-layout index math and small helpers
 * ==========================================================================*/

/* One worker's N-slice: its column range, resolved int8 tiling plan, slot sizes,
 * and its shared per-shape scratch BOs + host-accum arrays. */
typedef struct {
    int n0, nsub;                 /* output-column slice C[:, n0:n0+nsub)            */
    int Mt, Kt, Nt;
    int nMt, nNt, nKt;
    int kt_per_group;             /* K-tiles inside one quant group (group-wise; 0 else) */
    size_t in_slot, wt_slot, out_slot;   /* int8 / int8 / int32 elems per tile       */

    rocket_bo guard, regcmd, in_all, out_all;   /* shared scratch (NOT the weight)   */
    rocket_task_desc *tasks;                     /* I8_BATCH descriptors              */
    void   *submit_dt;                           /* resident drm_rocket_task[] submit scratch */
    float   *facc;                               /* M*nsub fp32 K-accum (group-wise)  */
    float   *bsT;                                /* nG*nsub: the call's b_scale slice, group-major */
    int    *bm0, *bn0, *bMtile, *bNtile, *bg;    /* I8_BATCH each; bg = tile's K-group,
                                                  * or (per-channel) its K-tile index */
    size_t *boff;                                /* I8_BATCH                          */
} rki_worker;

/* Per-(M,K,N,group) compute scratch, cached on the ctx, shared by every same-shape
 * resident weight (the resident wt BO is the only per-weight alloc). group is part of
 * the key: the two modes tile K differently (group-wise pins a K-tile inside a quant
 * group), so their tile geometry — and hence every slot size here — differs. */
typedef struct {
    int M, K, N, nt, group;
    rki_worker w[RKI_MAX_WORKERS];
} rki_scratch;

/* Per-NAME resident int8 weight: the scattered per-worker int8 wt BOs plus the layout
 * that fixed where their bytes went. group == 0 is per-channel.
 *
 * A SIGNATURE, not a pointer to the scratch it was packed against: the slot cache
 * recycles its least recently used shape, so a weight that held such a pointer would
 * be one unrelated shape away from dereferencing freed memory. The determinants are
 * M-independent, which is also what lets a weight packed at one M compute at another. */
struct rocket_i8_weights {
    int M, K, N, nt, group;
    rocket_bo   wt[RKI_MAX_WORKERS];
    rocket_wsig sig[RKI_MAX_WORKERS];
};

struct rocket_i8_ctx {
    int nthreads;
    const struct rocket_hw_profile *hw; /* active machine-parameter profile (the multi-chip profile seam) */
    int fd[RKI_MAX_WORKERS];
    rocket_slot_cache scache;
};

/* ============================================================================
 * SECTION — Context lifecycle (worker fds) and shared per-shape scratch
 * ==========================================================================*/

/* N over nthreads, rounded up to a multiple of 32 (int8 weight k-group / N-align;
 * rocket_matmul_plan_int8 requires N%32). The last slice = N - n0 is a multiple
 * of 32 when N%32==0. */
static int rki_nstep(int N, int nthreads)
{
    return rocket_fanout_nstep(N, nthreads, 32);
}

rocket_i8_ctx *rocket_i8_ctx_create(int nthreads)
{
    if (nthreads < 1) nthreads = 1;
    if (nthreads > RKI_MAX_WORKERS) nthreads = RKI_MAX_WORKERS;

    rocket_i8_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->nthreads = nthreads;
    ctx->hw = rocket_hw_current();
    for (int t = 0; t < nthreads; t++) ctx->fd[t] = -1;

    for (int t = 0; t < nthreads; t++) {
        ctx->fd[t] = rocket_open();
        if (ctx->fd[t] < 0) {
            ROCKET_LOGE("rocket_i8_ctx_create: rocket_open worker %d failed (%d)\n", t, ctx->fd[t]);
            for (int u = 0; u < t; u++) rocket_close(ctx->fd[u]);
            free(ctx);
            return NULL;
        }
    }
    return ctx;
}

static void rki_worker_free(int fd, rki_worker *w)
{
    rocket_bo_free(fd, &w->guard);
    rocket_bo_free(fd, &w->regcmd);
    rocket_bo_free(fd, &w->in_all);
    rocket_bo_free(fd, &w->out_all);
    free(w->tasks);  free(w->submit_dt); free(w->facc);  free(w->bsT);
    free(w->bm0);    free(w->bn0);
    free(w->bMtile); free(w->bNtile); free(w->bg); free(w->boff);
}

static void rki_scratch_free(rocket_i8_ctx *ctx, rki_scratch *sc)
{
    if (!sc) return;
    for (int t = 0; t < sc->nt; t++) rki_worker_free(ctx->fd[t], &sc->w[t]);
    free(sc);
}

static rki_scratch *rki_scratch_alloc(rocket_i8_ctx *ctx, int M, int K, int N, int group);

/* How the shared slot cache builds and releases one of our per-shape scratches. */
static void *rki_slot_alloc(void *owner, const rocket_shape_key *k)
{
    return rki_scratch_alloc((rocket_i8_ctx *)owner, k->M, k->K, k->N, k->group);
}
static void rki_slot_release(void *owner, void *slot)
{
    rki_scratch_free((rocket_i8_ctx *)owner, (rki_scratch *)slot);
}
static const rocket_slot_ops rki_slot_ops = { rki_slot_alloc, rki_slot_release };

void rocket_i8_ctx_free(rocket_i8_ctx *ctx)
{
    if (!ctx) return;
    rocket_slot_cache_clear(&ctx->scache, ctx, &rki_slot_ops);
    for (int t = 0; t < ctx->nthreads; t++)
        if (ctx->fd[t] >= 0) rocket_close(ctx->fd[t]);
    free(ctx);
}

/* Allocate one worker's N-slice plan + shared scratch BOs (NOT the weight BO).
 * group == 0 per-channel, > 0 group-wise (see the file header). */
static int rki_worker_alloc(int fd, rki_worker *w, int M, int tileM, int K, int nsub,
                            int n0, int group)
{
    w->n0 = n0; w->nsub = nsub;
    /* Plan the tiling at the CANONICAL tileM (= MAX_TILE), not the actual row count M,
     * so Mt/Kt/Nt — and hence the resident weight scatter layout (wt_slot/nNt/nKt) — are
     * M-INDEPENDENT. A weight packed at one M is then valid to compute against at ANY
     * other M (the warmup-M-serves-prefill-M reuse: no short-prompt re-pack). int8's host
     * int32 K-accum is exact regardless of K-tiling, so cross-M reuse stays bit-exact.
     * The actual M sets only nMt and the host/BO sizing.
     *
     * Group-wise plans through rocket_matmul_plan_int8_gw, which re-fits the CBUF around
     * the "a K-tile lies inside one quant group" constraint. Do NOT instead overwrite Kt
     * with `group` the way the int4 twin does: int4 gets away with an un-rechecked Kt only
     * because its int16-saturation bound already caps group at 668 AND its nibble packing
     * halves the bytes. int8 has neither, so a wide group would silently overflow the CBUF. */
    int rc = group > 0 ? rocket_matmul_plan_int8_gw(tileM, K, nsub, group, &w->Mt, &w->Kt, &w->Nt)
                       : rocket_matmul_plan_int8(tileM, K, nsub, &w->Mt, &w->Kt, &w->Nt);
    if (rc < 0) {
        ROCKET_LOGE("rki_worker_alloc: unsupported slice tileM=%d K=%d N=%d group=%d\n",
                tileM, K, nsub, group);
        return -1;
    }
    w->kt_per_group = group > 0 ? group / w->Kt : 0;   /* plan_int8_gw guarantees Kt | group */
    w->nMt = (M + w->Mt - 1) / w->Mt;
    w->nNt = (nsub + w->Nt - 1) / w->Nt;
    w->nKt = (K + w->Kt - 1) / w->Kt;
    /* The input and output slots hold the call's rows, at most Mt. The weight slot keeps
     * the canonical tiling. tests/prepacked_cost_gate checks the sizing. */
    const int slot_M = M < w->Mt ? M : w->Mt;
    w->in_slot  = (size_t)rocket_rup_sz(slot_M, 4) * rocket_rup_sz(w->Kt, 32);   /* int8  */
    w->wt_slot  = (size_t)rocket_rup_sz(w->Nt, 32) * rocket_rup_sz(w->Kt, 32);   /* int8  */
    w->out_slot = (size_t)rocket_rup_sz(slot_M, 4) * rocket_rup_sz(w->Nt, 16);   /* int32 */

    /* A job batches at most I8_BATCH tiles and never more than the call has, and PREP/FINI
     * sync a BO's whole allocation on every batch, so the output and regcmd BOs hold
     * exactly the slots a batch can use. At I8_BATCH slots a detector 1x1 layer, a few
     * tiles per worker, synced tens of times the bytes it wrote. */
    const int tiles = w->nMt * w->nNt * w->nKt;
    const size_t slots = (size_t)(tiles < I8_BATCH ? tiles : I8_BATCH);
    size_t in_sz  = (size_t)w->nMt * w->nKt * w->in_slot + I8_CBUF_BANK;
    size_t rc_sz  = slots * I8_RC_STRIDE * sizeof(uint64_t);
    size_t out_sz = slots * w->out_slot * sizeof(int32_t) + I8_CBUF_BANK;

    int ret = 0;
    ret |= rocket_bo_alloc(fd, 4096,  &w->guard);    /* push allocs off IOVA 0 */
    ret |= rocket_bo_alloc(fd, rc_sz,  &w->regcmd);
    ret |= rocket_bo_alloc(fd, in_sz,  &w->in_all);
    ret |= rocket_bo_alloc(fd, out_sz, &w->out_all);
    if (ret) { ROCKET_LOGE("rki_worker_alloc: scratch BO alloc failed\n"); goto fail; }
    {
        rocket_bo *const chk[] = { &w->in_all, &w->out_all, &w->regcmd };
        if (rocket_op_iova_overflow("rki_worker_alloc", chk, 3)) goto fail;
    }
    /* Zero the input once. The tiling is fixed for this scratch's life, so every call's scatter
     * writes the same lanes and no other: padding zeroed here stays zero. */
    if (rocket_bo_prep(fd, &w->in_all, 1, 0) != 0) goto fail;
    memset(w->in_all.ptr, 0, w->in_all.size);
    if (rocket_bo_fini(fd, &w->in_all) != 0) goto fail;

    w->tasks  = malloc(I8_BATCH * sizeof(*w->tasks));
    w->submit_dt = malloc(rocket_submit_scratch_size(I8_BATCH));  /* reused every submit; no per-job calloc */
    if (group > 0) { w->facc = malloc((size_t)M * nsub * sizeof(float));
                     w->bsT  = malloc((size_t)(K / group) * nsub * sizeof(float)); }
    w->bg     = malloc(I8_BATCH * sizeof(int));
    w->bm0    = malloc(I8_BATCH * sizeof(int));
    w->bn0    = malloc(I8_BATCH * sizeof(int));
    w->bMtile = malloc(I8_BATCH * sizeof(int));
    w->bNtile = malloc(I8_BATCH * sizeof(int));
    w->boff   = malloc(I8_BATCH * sizeof(size_t));
    if (!w->tasks || !w->submit_dt || (group > 0 && (!w->facc || !w->bsT)) || !w->bg ||
        !w->bm0 || !w->bn0 || !w->bMtile || !w->bNtile || !w->boff) {
        ROCKET_LOGE("rki_worker_alloc: host scratch alloc failed\n");
        goto fail;
    }
    return 0;

fail:
    rki_worker_free(fd, w);
    memset(w, 0, sizeof(*w));
    return -1;
}

static rki_scratch *rki_scratch_alloc(rocket_i8_ctx *ctx, int M, int K, int N, int group)
{
    if (M <= 0 || K <= 0 || N <= 0) return NULL;   /* else the N split yields no worker at all */
    rki_scratch *sc = calloc(1, sizeof(*sc));
    if (!sc) return NULL;
    sc->M = M; sc->K = K; sc->N = N; sc->group = group;

    int Nstep = rki_nstep(N, ctx->nthreads);
    int t = 0;
    for (; t < ctx->nthreads; t++) {
        int n0 = t * Nstep;
        if (n0 >= N) break;                          /* fewer slices than fds */
        int nsub = (n0 + Nstep > N) ? (N - n0) : Nstep;
        if (rki_worker_alloc(ctx->fd[t], &sc->w[t], M, ctx->hw->max_tile, K, nsub, n0, group) < 0)
            goto fail;
    }
    sc->nt = t;
    return sc;

fail:
    for (int u = 0; u < t; u++) rki_worker_free(ctx->fd[u], &sc->w[u]);
    free(sc);
    return NULL;
}

/* Find (or build + cache) the per-shape scratch. NULL only on an alloc failure: a full
 * cache recycles its least recently used shape rather than refusing. `group` is part of
 * the key because the two modes tile K differently and cannot share a slot. */
static rki_scratch *rki_ctx_scratch(rocket_i8_ctx *ctx, int M, int K, int N, int group)
{
    const rocket_shape_key k = { M, K, N, group, 0 };
    return rocket_slot_get(&ctx->scache, ctx, &k, &rki_slot_ops);
}

/* This scratch's per-worker weight layout, as a signature a resident weight can hold.
 * wt_bytes is exactly what rki_scatter_weights allocates for that worker's weight BO. */
static rocket_wsig rki_wsig(const rki_scratch *sc, int t)
{
    const rki_worker *w = &sc->w[t];
    return (rocket_wsig){ w->n0, w->nsub, w->Kt, w->Nt, w->nKt, w->nNt, w->wt_slot,
                          (size_t)w->nNt * w->nKt * w->wt_slot + I8_CBUF_BANK };
}

/* True iff a weight scattered for the `packed` scratch's per-worker tile layout is valid
 * to compute against the `sc` scratch (a different call-M). The weight bytes depend only
 * on the N-split + Nt/Kt/nNt/nKt/wt_slot; canonical tiling makes these M-independent, so
 * this holds for every M — but check defensively (e.g. a ROCKET_MM_* env override between
 * pack and compute) so a genuine mismatch returns -2 instead of miscomputing. */
static int rki_weight_fits(const rocket_i8_weights *w, const rki_scratch *sc)
{
    if (!w || !sc) return 0;
    if (w->K != sc->K || w->N != sc->N || w->group != sc->group || w->nt != sc->nt)
        return 0;
    for (int t = 0; t < sc->nt; t++) {
        const rocket_wsig now = rki_wsig(sc, t);
        if (!rocket_wsig_eq(&w->sig[t], &now)) return 0;
    }
    return 1;
}

/* ============================================================================
 * SECTION — Resident int8 weight packing (scatter B into per-worker BOs once)
 * ==========================================================================*/

/* Scatter one worker's column slice of a pre-quantized int8 weight B[N,K] into its own
 * resident BO, (Nslice/32, K/32, 32, 32) tile layout per K-tile. The worker's Kt/nKt
 * tiling (CBUF-max, or group-constrained) is already fixed by the plan, and the scatter
 * is identical either way: only the K-tile boundaries move. On failure the BO is freed
 * and left zeroed. */
static int rki_scatter_one(const char *who, int fd, const rki_worker *ww, rocket_bo *wt,
                           const int8_t *B, int K, int t)
{
    size_t wt_sz = (size_t)ww->nNt * ww->nKt * ww->wt_slot + I8_CBUF_BANK;
    if (rocket_bo_alloc(fd, wt_sz, wt) != 0) {
        ROCKET_LOGE("%s: wt BO alloc failed (worker %d, %zuMB)\n", who, t, wt_sz >> 20);
        return -1;
    }
    {
        rocket_bo *const chk[] = { wt };
        if (rocket_op_iova_overflow(who, chk, 1)) { rocket_bo_free(fd, wt); return -1; }
    }
    if (rocket_bo_prep(fd, wt, 1, 0) != 0) {   /* sync failed (logged) */
        rocket_bo_free(fd, wt);
        return -1;
    }
    memset(wt->ptr, 0, wt->size);
    /* Rows outermost, each row's K-tiles inside it: a source row is read once, front to
     * back, and each Kt-wide piece goes to its tile's slot. Do not walk the K-tiles
     * outermost. That order reads one Kt-wide column of every row before the next, and a
     * group-wise Kt can be as narrow as 32, where each read is 32 bytes at a K-byte stride
     * and the scatter waits on DRAM: 22.2 ms an expert of the pack's 29.1 at gpt-oss's
     * 2880x2880, group 32, five workers, against 3.45 ms in this order [HW sweep 2026-10-09,
     * RK1]. The MoE route ingests at the widest group the planner keeps whole (512-576),
     * where the order is worth 3%. The bytes and their positions are MM_WT_SCATTER's: it is
     * the same row body over the same rows. */
    const int8_t *restrict Bslice = B + (size_t)ww->n0 * K;
    int8_t *const wbase = (int8_t *)wt->ptr;
    for (int ni = 0; ni < ww->nNt; ni++) {
        int n0 = ni * ww->Nt, Ntile = (ww->nsub - n0 < ww->Nt) ? (ww->nsub - n0) : ww->Nt;
        for (int r = 1; r <= Ntile; r++) {
            const int8_t *restrict srow = Bslice + (size_t)(n0 + r - 1) * K;
            for (int ki = 0; ki < ww->nKt; ki++) {
                int k0 = ki * ww->Kt, Ktile = (K - k0 < ww->Kt) ? (K - k0) : ww->Kt;
                int8_t *restrict slot = wbase + (size_t)(ni * ww->nKt + ki) * ww->wt_slot;
                MM_WT_SCATTER_ROW(int8_t, int8_t, 32, 32, wt_idx_i8,
                                  slot, srow + k0, r, Ktile, MM_ID);
            }
        }
    }
    if (rocket_bo_fini(fd, wt) != 0) {         /* unflushed weights must not be used */
        rocket_bo_free(fd, wt);
        return -1;
    }
    return 0;
}

typedef struct {
    const char       *who;
    int               fd, idx, core_base;
    const rki_worker *ww;
    rocket_bo        *wt;
    const int8_t     *B;
    int               K;
    int               ret;
} rki_pack_arg;

static void *rki_pack_thread(void *a)
{
    rki_pack_arg *p = (rki_pack_arg *)a;
    rocket_pin_worker_based(p->idx, p->core_base);
    p->ret = rki_scatter_one(p->who, p->fd, p->ww, p->wt, p->B, p->K, p->idx);
    return NULL;
}

/* ROCKET_I8_PACK_FANOUT=0 packs the worker slices one after another on the calling
 * thread, the A/B baseline for the fan-out below. */
static int rki_pack_fanout_on(void)
{
    static _Atomic int on = -1;
    int v = atomic_load_explicit(&on, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("ROCKET_I8_PACK_FANOUT");
        v = !(e && *e == '0');
        atomic_store_explicit(&on, v, memory_order_relaxed);
    }
    return v;
}

/* Below this many weight bytes the five spawns cost more than the scatter they split. */
#define RKI_PACK_FANOUT_MIN_BYTES (1u << 20)

/* Scatter B into the resident per-worker BOs, shared by both pack variants. Each slice
 * goes to its own BO on its own worker fd, so the slices pack on parallel threads, one per
 * worker, pinned as the compute workers are. Most of a slice's time is the BO's life
 * rather than the copy (CREATE_BO's zeroed pages and IOVA map, the first-touch faults, two
 * cache syncs), and that kernel work runs 1012 MB/s on one thread and 2898 MB/s on four,
 * one fd each [HW sweep 2026-10-09, RK1]. On any failure every slice's BO is freed. */
static int rki_scatter_weights(const char *who, rocket_i8_ctx *ctx, rki_scratch *sc,
                               rocket_i8_weights *w, const int8_t *B, int K)
{
    size_t total = 0;
    for (int t = 0; t < sc->nt; t++)
        total += (size_t)sc->w[t].nNt * sc->w[t].nKt * sc->w[t].wt_slot;

    int ret = 0;
    if (sc->nt > 1 && total >= RKI_PACK_FANOUT_MIN_BYTES && rki_pack_fanout_on()) {
        rki_pack_arg args[RKI_MAX_WORKERS];
        const int base = rocket_affinity_get_base();
        for (int t = 0; t < sc->nt; t++)
            args[t] = (rki_pack_arg){ .who = who, .fd = ctx->fd[t], .idx = t,
                                      .core_base = base, .ww = &sc->w[t], .wt = &w->wt[t],
                                      .B = B, .K = K, .ret = 0 };
        rocket_fanout_run(sc->nt, args, sizeof args[0], rki_pack_thread);
        for (int t = 0; t < sc->nt; t++)
            if (args[t].ret) ret = -1;
    } else {
        for (int t = 0; t < sc->nt && !ret; t++)
            ret = rki_scatter_one(who, ctx->fd[t], &sc->w[t], &w->wt[t], B, K, t);
    }
    if (ret) {
        for (int t = 0; t < sc->nt; t++)
            if (w->wt[t].handle) rocket_bo_free(ctx->fd[t], &w->wt[t]);
        return -1;
    }
    return 0;
}

/* Shape contract shared by both pack variants — checked here rather than left to fail
 * deep inside rki_worker_alloc with an opaque "unsupported slice". N%32 (the int8 weight
 * N-group) keeps every N-slice aligned; K%32 the K-group; M%4 (the planner's row
 * unit; the resident path can't pad — pad M to 4 caller-side). */
static int rki_shape_ok(const char *who, int M, int K, int N)
{
    if (M <= 0 || K <= 0 || N <= 0 || N % 32 != 0 || K % 32 != 0 || M % 4 != 0) {
        ROCKET_LOGE("%s: unsupported shape M=%d K=%d N=%d (need positive, N%%32, K%%32, M%%4)\n",
                who, M, K, N);
        return 0;
    }
    return 1;
}

rocket_i8_weights *rocket_i8_weights_pack(rocket_i8_ctx *ctx, int M, int K, int N,
                                          const int8_t *B)
{
    if (!ctx || !B) return NULL;
    if (!rki_shape_ok("rocket_i8_weights_pack", M, K, N)) return NULL;

    rki_scratch *sc = rki_ctx_scratch(ctx, M, K, N, 0);
    if (!sc) return NULL;

    rocket_i8_weights *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->M = M; w->K = K; w->N = N; w->nt = sc->nt; w->group = 0;
    for (int t = 0; t < sc->nt; t++) w->sig[t] = rki_wsig(sc, t);
    if (rki_scatter_weights("rocket_i8_weights_pack", ctx, sc, w, B, K) < 0) { free(w); return NULL; }
    return w;
}

/* Group-wise resident pack: like rocket_i8_weights_pack, but the K-tiling is
 * constrained so no K-tile straddles a quant group (see rocket_matmul_plan_int8_gw).
 * The scattered BYTES are the same int8 codes either way — only the tile boundaries
 * differ — so this is a re-tiling, not a requantization. Partner:
 * rocket_matmul_int8_prepacked_gw. Unlike the int4 twin there is no saturation bound
 * on `group` (int8's NPU output is int32, not int16), and a group wider than the CBUF
 * cap is legal: the planner then uses the largest divisor of it that fits. */
rocket_i8_weights *rocket_i8_weights_pack_gw(rocket_i8_ctx *ctx, int M, int K, int N,
                                             const int8_t *B, int group)
{
    if (!ctx || !B) return NULL;
    if (!rki_shape_ok("rocket_i8_weights_pack_gw", M, K, N)) return NULL;
    if (group < 32 || group % 32 || K % group) {
        ROCKET_LOGE("rocket_i8_weights_pack_gw: bad group=%d (need >=32, %%32, |K) K=%d\n",
                group, K);
        return NULL;
    }
    rki_scratch *sc = rki_ctx_scratch(ctx, M, K, N, group);
    if (!sc) return NULL;

    rocket_i8_weights *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->M = M; w->K = K; w->N = N; w->nt = sc->nt; w->group = group;
    for (int t = 0; t < sc->nt; t++) w->sig[t] = rki_wsig(sc, t);
    if (rki_scatter_weights("rocket_i8_weights_pack_gw", ctx, sc, w, B, K) < 0) { free(w); return NULL; }
    return w;
}

size_t rocket_i8_weights_bytes(const rocket_i8_weights *w)
{
    if (!w) return 0;
    /* Resident NPU-BO footprint = the per-worker weight tiles (the shared scratch
     * is cached across weights and not counted here). */
    size_t bytes = 0;
    for (int t = 0; t < w->nt; t++) bytes += w->wt[t].size;
    return bytes;
}

void rocket_i8_weights_free(rocket_i8_ctx *ctx, rocket_i8_weights *w)
{
    if (!ctx || !w) return;
    for (int t = 0; t < w->nt; t++) rocket_bo_free(ctx->fd[t], &w->wt[t]);
    free(w);                                /* sc is shared, owned by the ctx */
}

/* ============================================================================
 * SECTION — Per-worker compute thread (pack A, batched tile submit, host K-accum)
 * ==========================================================================*/

typedef struct {
    int fd;
    rki_worker *ww;
    const rocket_bo *wt;     /* resident int8 weight for this worker's N-slice */
    const int8_t *A;         /* full int8 A[M,K] */
    int32_t *C;              /* full int32 C[M,N]  (per-channel; this worker's columns) */
    float   *Cf;             /* full fp32  Cf[M,N] (group-wise;  this worker's columns) */
    const float *a_scale;    /* [M*nG]  (group-wise only) */
    const float *b_scale;    /* [N*nG]  (group-wise only, GLOBAL column index) */
    int M, K, N;
    int group;               /* 0 = per-channel, > 0 = group-wise */
    int idx;
    int ret;
    int core_base;           /* big-core rotation base inherited from the caller thread */
} rki_arg;

/* Monotonic ms. Only called behind mm_prof_on(), so an unprofiled run pays nothing. */
static double rki_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* One group-wise tile's readback into the fp32 accumulator: facc[m][c] += a*b*(float)v for
 * every element of an Mtile x Ntile int32 output cube (C2=4: element (h, c) at
 * (c/4)*H*4 + 4h + c%4). `bsg` is this tile's columns of the worker's group-major b_scale,
 * so four adjacent columns are four adjacent floats. Per element it is the scalar loop's
 * own arithmetic, a*b rounded and then one fused multiply-add of that into the accumulator,
 * so the vector form writes the same bits. */
static inline void rki_acc_gw_tile(float *restrict facc, int nsub, const int32_t *restrict cube,
                                   int H, int W, int m0, int c0, const float *restrict a_scale,
                                   int nG, int g, const float *restrict bsg)
{
    const int nq = W / 4;
    for (int h = 0; h < H; h++) {
        const float as = a_scale[(size_t)(m0 + h) * nG + g];
        float *restrict frow = facc + (size_t)(m0 + h) * nsub + c0;
        const int32_t *crow = cube + 4 * (size_t)h;
#if defined(__aarch64__)
        const float32x4_t va = vdupq_n_f32(as);
        for (int q = 0; q < nq; q++) {
            const float32x4_t ab = vmulq_f32(va, vld1q_f32(bsg + 4 * q));
            const float32x4_t v  = vcvtq_f32_s32(vld1q_s32(crow + (size_t)q * H * 4));
            vst1q_f32(frow + 4 * q, vfmaq_f32(vld1q_f32(frow + 4 * q), ab, v));
        }
#else
        for (int q = 0; q < nq; q++)
            for (int j = 0; j < 4; j++)
                frow[4 * q + j] += as * bsg[4 * q + j] * (float)crow[(size_t)q * H * 4 + j];
#endif
        for (int c = nq * 4; c < W; c++)                       /* W%4 tail */
            frow[c] += as * bsg[c] * (float)cube[out_idx_i8(H, c + 1, h + 1)];
    }
}

static void *rki_thread(void *a)
{
    rki_arg *t = (rki_arg *)a;
    rocket_pin_worker_based(t->idx, t->core_base);
    /* ROCKET_MM_PROFILE buckets. This path runs its own compute core rather than
     * mm_compute*, so until these it reported nothing at all — on the route an LLM's
     * prefill actually takes. `prof` is read once: a mid-call change cannot leave a
     * bucket half-timed. */
    const int prof = mm_prof_on();
    double t0 = 0, t_packA = 0, t_gen = 0, t_sync = 0, t_submit = 0, t_wait = 0, t_read = 0;
    rki_worker *w = t->ww;
    int fd = t->fd;
    int M = t->M, K = t->K, N = t->N;
    int nsub = w->nsub;
    int Mt = w->Mt, Kt = w->Kt, Nt = w->Nt;
    int nMt = w->nMt, nNt = w->nNt, nKt = w->nKt;
    const int gw = t->group > 0;              /* group-wise: fp32 scaled K-accum */
    const int nG = gw ? K / t->group : 0;     /* quant groups along K */
    t->ret = 0;

    /* ---- pack input A[M,K] -> (M,K) int8 feature cube (C2=16) into in_all.
     * A is N-independent, so every worker scatters the full A into its own
     * scratch (cheap int8 scatter; the shared-A optimization is a later lever). */
    if (prof) t0 = rki_now_ms();
    if (rocket_bo_prep(fd, &w->in_all, 1, 0) != 0) { t->ret = -1; return NULL; }  /* sync failed (logged) */
    for (int mi = 0; mi < nMt; mi++) {
        int m0 = mi * Mt, Mtile = (M - m0 < Mt) ? (M - m0) : Mt;
        for (int ki = 0; ki < nKt; ki++) {
            int k0 = ki * Kt, Ktile = (K - k0 < Kt) ? (K - k0) : Kt;
            int8_t *restrict slot = (int8_t *)w->in_all.ptr + (size_t)(mi * nKt + ki) * w->in_slot;
            MM_CUBE_SCATTER(int8_t, int8_t, 16, feat_idx_i8,
                            slot, t->A, K, m0, k0, Mtile, Ktile, MM_ID);
        }
    }
    /* Flush the packed input to the device before it is read by the NPU. An
     * un-propagated sync failure would let a tile run on stale/un-synced data. */
    if ((t->ret = rocket_bo_fini(fd, &w->in_all)) != 0) return NULL;
    if (prof) t_packA = rki_now_ms() - t0;

    /* ---- batched tile compute: host K-accumulation (no int8 NPU K-accum is implemented).
     * Accumulate over this worker's N-slice into C itself (per-channel: wrapping int32,
     * see below) or facc[M, nsub] (group-wise: fp32, each tile's int32 partial
     * pre-scaled by its quant group's a_scale*b_scale). */
    float   *restrict facc = w->facc;
    /* Per-channel: every K tile is gathered straight into C at this worker's columns. The
     * first K tile assigns and each later one adds, in wrapping 32-bit arithmetic: that is
     * the int64 sum truncated to int32, what an int64 accumulator returns, so the result is
     * bit-identical to it at any K and exact while |sum| < 2^31. An int64 accumulator would
     * zero M*nsub*8 bytes, read-modify-write 16 bytes an output per K tile and copy itself
     * into C at the end: ~60 bytes an output at two K tiles against ~20 here. */
    const int direct = !gw;
    if (gw) memset(facc, 0, (size_t)M * nsub * sizeof(float));
    if (gw)                                   /* b_scale is [N][nG]; the readback wants [nG][nsub] */
        for (int g = 0; g < nG; g++)
            for (int n = 0; n < nsub; n++)
                w->bsT[(size_t)g * nsub + n] = t->b_scale[(size_t)(w->n0 + n) * nG + g];
    uint64_t npu_regs[256] = {0};
    rocket_task_desc *tasks = w->tasks;
    /* Submit layout. The resident int8 path batches a job's tiles into ONE ioctl
     * (lever 1, the submit-overhead win), and each gapped task is a separate HW kick.
     *
     * Contiguous CHAINING (lever 2: one kick and one IRQ for the whole batch) stays off
     * here, and the reason is not a hardware bound. Independent int8 x int8 -> int32
     * tasks self-chained into one kick compute bit-exactly against a CPU model, one NPU
     * interrupt per kick (tests/int8_chain_probe: 4 tasks of 64x256x64 and 8 of
     * 128x1024x128, RK3588, rocket 1.3.0, 2026-09-25). The first-tile-exact,
     * rest-garbage result this path once cited was scored against a device oracle whose
     * gapped multi-task jobs ran under the kernel's old global batching parameter, which
     * garbled exactly those jobs. Chaining this path is a lever to gate on its own tiles
     * and price, not a correctness fix. */
    int chained = 0;   /* not gated on this path yet; gapped batch = lever 1 only */
    (void)rkt_chain_enabled;

    int total = nMt * nNt * nKt, done_tiles = 0, nb = 0;
    for (int mi = 0; mi < nMt; mi++) {
        int m0 = mi * Mt, Mtile = (M - m0 < Mt) ? (M - m0) : Mt;
        for (int ni = 0; ni < nNt; ni++) {
            int n0 = ni * Nt, Ntile = (nsub - n0 < Nt) ? (nsub - n0) : Nt;
            for (int ki = 0; ki < nKt; ki++) {
                int k0 = ki * Kt, Ktile = (K - k0 < Kt) ? (K - k0) : Kt;

                if (nb == 0 && (t->ret = rocket_bo_prep(fd, &w->regcmd, 1, 0)) != 0) return NULL;

                size_t out_off = (size_t)nb * w->out_slot;
                double tg0 = prof ? rki_now_ms() : 0;
                gemm_params_t p = {
                    .m = (uint16_t)Mtile, .k = (uint16_t)Ktile, .n = (uint16_t)Ntile,
                    .input_iova   = (uint32_t)(w->in_all.dma_address + (size_t)(mi*nKt+ki) * w->in_slot),
                    .weights_iova = (uint32_t)(t->wt->dma_address     + (size_t)(ni*nKt+ki) * w->wt_slot),
                    .output_iova  = (uint32_t)(w->out_all.dma_address + out_off * sizeof(int32_t)),
                    .tasks = npu_regs,
                };
                if ((t->ret = gen_gemm_int8(&p)) != 0) {
                    ROCKET_LOGE("rocket_matmul_int8_prepacked: gen failed (%d)\n", t->ret);
                    return NULL;
                }
                if (p.task_count > I8_RC_STRIDE) {  /* unconditional: -DNDEBUG strips asserts */
                    ROCKET_LOGE("rocket_matmul_int8_prepacked: regcmd slot overflow "
                            "(task_count %u > %d words)\n", p.task_count, I8_RC_STRIDE);
                    t->ret = -1; return NULL;
                }
                if (rkt_chain_pack(chained, &w->regcmd, tasks, nb, npu_regs,
                                   p.task_count, I8_RC_STRIDE) != 0) {
                    t->ret = -1; return NULL;
                }
                if (prof) t_gen += rki_now_ms() - tg0;
                w->bm0[nb] = m0; w->bn0[nb] = n0; w->bMtile[nb] = Mtile; w->bNtile[nb] = Ntile;
                w->boff[nb] = out_off;
                /* Kt divides the group, so this K-tile lies wholly inside ONE group —
                 * its partial takes that group's single scale. */
                w->bg[nb] = gw ? ki / w->kt_per_group : ki;
                nb++; done_tiles++;

                if (nb == I8_BATCH || done_tiles == total) {
                    /* Seal the chain (last task's link -> 0) then flush the regcmd
                     * batch + ready the output BO before submit. Propagate
                     * staging-sync failures (un-synced regcmd / a not-yet-
                     * invalidated output BO would silently corrupt the result). */
                    rkt_chain_seal(chained, &w->regcmd, nb, tasks[0].regcmd_count);
                    if (prof) t0 = rki_now_ms();
                    if ((t->ret = rocket_bo_fini(fd, &w->regcmd))   != 0) return NULL;
                    if ((t->ret = rocket_bo_prep(fd, &w->out_all, 1, 0)) != 0) return NULL;
                    if ((t->ret = rocket_bo_fini(fd, &w->out_all))  != 0) return NULL;
                    if (prof) t_sync += rki_now_ms() - t0;

                    uint32_t in_h[]  = { w->in_all.handle, t->wt->handle, w->regcmd.handle };
                    uint32_t out_h[] = { w->out_all.handle };
                    /* Resident submit scratch (w->submit_dt), no per-job calloc/free; batched=0
                     * keeps the gapped per-task layout (chaining is not gated on this path yet). */
                    if (prof) t0 = rki_now_ms();
                    if ((t->ret = rocket_submit_tasks_pre(fd, w->submit_dt, tasks, nb,
                                                          in_h, 3, out_h, 1, 0)) != 0)
                        return NULL;
                    if (prof) { t_submit += rki_now_ms() - t0; t0 = rki_now_ms(); }

                    if ((t->ret = rocket_bo_prep(fd, &w->out_all, 0, rocket_fanout_wait_ns())) != 0) {
                        ROCKET_LOGE("rocket_matmul_int8_prepacked: WAIT TIMEOUT (%d) "
                                "M=%d K=%d N=%d slice=%d batch=%d tiles=%d/%d\n",
                                t->ret, M, K, nsub, w->n0, nb, done_tiles, total);
                        return NULL;
                    }

                    if (prof) { t_wait += rki_now_ms() - t0; t0 = rki_now_ms(); }
                    int32_t *restrict ob = (int32_t *)w->out_all.ptr;
                    for (int j = 0; j < nb; j++) {
                        int32_t *restrict slot = ob + w->boff[j];
                        if (gw) {
                            int g = w->bg[j];                    /* this tile's K-group */
                            rki_acc_gw_tile(facc, nsub, slot, w->bMtile[j], w->bNtile[j],
                                            w->bm0[j], w->bn0[j], t->a_scale, nG, g,
                                            w->bsT + (size_t)g * nsub + w->bn0[j]);
                        } else if (w->bg[j] == 0) {         /* first K tile: assign */
                            int32_t *restrict cj = t->C + (size_t)w->bm0[j] * N
                                                 + (size_t)(w->n0 + w->bn0[j]);
#define MM_ACC_(h_, nn_, v_) (cj[(size_t)((h_) - 1) * N + ((nn_) - 1)] = (v_))
                            MM_CUBE_GATHER(int32_t, 4, out_idx_i8, slot,
                                           w->bMtile[j], w->bNtile[j], MM_ACC_);
#undef MM_ACC_
                        } else {                              /* later K tiles: wrapping add */
                            uint32_t *restrict cj = (uint32_t *)t->C + (size_t)w->bm0[j] * N
                                                  + (size_t)(w->n0 + w->bn0[j]);
#define MM_ACC_(h_, nn_, v_) (cj[(size_t)((h_) - 1) * N + ((nn_) - 1)] += (uint32_t)(v_))
                            MM_CUBE_GATHER(int32_t, 4, out_idx_i8, slot,
                                           w->bMtile[j], w->bNtile[j], MM_ACC_);
#undef MM_ACC_
                        }
                    }
                    if ((t->ret = rocket_bo_fini(fd, &w->out_all)) != 0) return NULL;
                    if (prof) t_read += rki_now_ms() - t0;
                    nb = 0;
                }
            }
        }
    }

    /* scatter this worker's column slice into the full output (the direct path wrote it). */
    if (prof) t0 = rki_now_ms();
    for (int m = 0; !direct && m < M; m++)
        for (int n = 0; n < nsub; n++)
            t->Cf[(size_t)m * N + (w->n0 + n)] = facc[(size_t)m * nsub + n];

    if (prof) {
        t_read += rki_now_ms() - t0;      /* the de-scatter is part of the readback */
        mm_prof_add_pack(t_packA);
        mm_prof_add_phase('g', t_gen);
        mm_prof_add_phase('s', t_sync);
        mm_prof_add_phase('u', t_submit);
        mm_prof_add_phase('w', t_wait);
        mm_prof_add_phase('r', t_read);
        mm_prof_add_call();
    }
    return NULL;
}

/* ============================================================================
 * SECTION — Public API: prepacked int8 (W8A8) matmul, per-channel and group-wise
 * ==========================================================================*/

/* Resolve the scratch a call will run against, and check the resident weight is valid
 * for it. Uses the scratch for the CALL's M (not the pack-time M): the resident weight
 * is M-independent (canonical tiling), so it is reused across M with no re-pack. Returns
 * 0, -1 (bad shape / OOM), or -2 = genuine tiling mismatch, meaning "re-pack" rather
 * than a wrong answer. */
static int rki_resolve(rocket_i8_ctx *ctx, const char *who, int M, int K, int N,
                       const rocket_i8_weights *w, rki_scratch **psc)
{
    /* The CALL's M must satisfy M%4, and nothing upstream checks it. The pack-time
     * shape check only saw the PACK's M, and rki_worker_alloc plans at the canonical
     * tileM (= MAX_TILE), so rocket_matmul_plan_int8's own M%4 guard never sees this M
     * either. M-independence is exactly what makes that gap reachable: the whole point
     * is that callers vary M freely against one packed weight. M = 1/2/3/5/6 once returned
     * garbage with rc=0 here [HW sweep]. That sweep predates the packed feature-surface
     * stride (cna_feature_surf_stride), which made an int8 task exact at any M, and this
     * path has not been run unaligned since; so the rule stays the planners' M%4, enforced
     * here. It is rejected, not padded: padding M would need a matching pad of a_scale,
     * which only the caller can supply. Callers with a ragged row count pad to 4 (see
     * rocket_pad_m). */
    if (M % 4 != 0 || M <= 0) {
        ROCKET_LOGE("%s: M=%d must be a positive multiple of 4 (the resident tiling takes "
                "rows in fours) — pad rows caller-side\n", who, M);
        return -1;
    }
    if (K != w->K || N != w->N) {
        ROCKET_LOGE("%s: shape K=%d N=%d != packed %d/%d\n", who, K, N, w->K, w->N);
        return -1;
    }
    rki_scratch *sc = rki_ctx_scratch(ctx, M, K, N, w->group);
    if (!sc) return -1;
    if (!rki_weight_fits(w, sc)) {
        ROCKET_LOGE("%s: weight tiling (packed M=%d) incompatible with M=%d — "
                "re-pack needed\n", who, w->M, M);
        return -2;
    }
    *psc = sc;
    return 0;
}

/* One thread per worker (N-slice); `proto` carries the call-invariant fields and the
 * per-worker ones are filled in here. Shared by both entry points. */
static int rki_run(rocket_i8_ctx *ctx, rki_scratch *sc, rocket_i8_weights *w,
                   const rki_arg *proto)
{
    rki_arg args[RKI_MAX_WORKERS];
    int base = rocket_affinity_get_base();      /* spread in-process pools across the cluster */

    for (int t = 0; t < sc->nt; t++) {
        args[t] = *proto;
        args[t].fd  = ctx->fd[t];
        args[t].ww  = &sc->w[t];
        args[t].wt  = &w->wt[t];
        args[t].idx = t;
        args[t].ret = 0;
        args[t].core_base = base;
    }
    rocket_fanout_run(sc->nt, args, sizeof args[0], rki_thread);

    int ret = 0;
    for (int t = 0; t < sc->nt; t++)
        if (args[t].ret) ret = args[t].ret;
    return ret;
}

int rocket_matmul_int8_prepacked(rocket_i8_ctx *ctx, int M, int K, int N,
                                 const int8_t *A, int32_t *C, rocket_i8_weights *w)
{
    if (!ctx || !w || !A || !C) return -1;
    if (w->group != 0) {
        ROCKET_LOGE("rocket_matmul_int8_prepacked: weight is group-wise (group=%d) — "
                "use rocket_matmul_int8_prepacked_gw\n", w->group);
        return -1;
    }
    rki_scratch *sc;
    int rc = rki_resolve(ctx, "rocket_matmul_int8_prepacked", M, K, N, w, &sc);
    if (rc) return rc;

    rki_arg proto = { .A = A, .C = C, .M = M, .K = K, .N = N, .group = 0 };
    return rki_run(ctx, sc, w, &proto);
}

int rocket_matmul_int8_prepacked_gw(rocket_i8_ctx *ctx, int M, int K, int N,
                                    const int8_t *A, const float *a_scale,
                                    const float *b_scale, float *Cf, rocket_i8_weights *w)
{
    if (!ctx || !w || !A || !a_scale || !b_scale || !Cf) return -1;
    if (w->group <= 0) {
        ROCKET_LOGE("rocket_matmul_int8_prepacked_gw: weight is per-channel — "
                "use rocket_matmul_int8_prepacked\n");
        return -1;
    }
    rki_scratch *sc;
    int rc = rki_resolve(ctx, "rocket_matmul_int8_prepacked_gw", M, K, N, w, &sc);
    if (rc) return rc;

    rki_arg proto = { .A = A, .Cf = Cf, .a_scale = a_scale, .b_scale = b_scale,
                      .M = M, .K = K, .N = N, .group = w->group };
    return rki_run(ctx, sc, w, &proto);
}
