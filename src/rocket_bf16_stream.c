// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * rocket_bf16_stream.c — fast bf16 x bf16 -> fp32 matmul: multicore fan-out plus a
 * streaming (persistent-fd, resident-scratch) context. The single-fd
 * rocket_matmul_bf16 (rocket_matmul.c) opens nothing persistent and allocates +
 * frees all BOs every call, so an in-model bf16 prefill paid the fd-serialised one
 * core plus a full BO alloc/free per matmul. These paths hoist both out of the loop:
 *
 *   - rocket_matmul_bf16_mt   : split the output columns N across `nthreads` worker
 *                               fds (one scheduling entity per fd => the 3 NPU cores
 *                               run in parallel), each running the UNCHANGED single-fd
 *                               rocket_matmul_bf16 on its slice. No resident state.
 *   - rocket_matmul_bf16_stream: the same N-split, but a persistent context keeps the
 *                               worker fds AND the per-(M,K,N) scratch BOs (input/
 *                               weight/output/regcmd) resident, re-packing only A and
 *                               B per call. The bf16 sibling of rocket_matmul_fp16_stream
 *                               (rocket_prepacked.c); bf16 weights are used once per
 *                               prefill token batch, so there is no resident-weight
 *                               (prepacked) variant — streaming is the right shape.
 *
 * bf16 reuses int16's NPU geometry exactly (2-byte input cube C2=8, weight
 * (N/16,K/32,16,32), 4-byte fp32 output cube C2=4) — identical index math to the fp16
 * input path, differing only in the bf16 truncation on the scatter, the fp32 output
 * cube, and gen_gemm_bf16 (precision 3). K-partials accumulate on the HOST in double
 * (no NPU K-accum: the bf16 output is fp32, and an fp32 EW add is validated only for
 * the fp16 KACC variant).
 *
 * The streaming output is bit-identical to single-fd rocket_matmul_bf16 at nthreads=1
 * (one worker, nsub==N => identical tiling and host-accum order); at nthreads>1 it is
 * the same valid bf16 product within float-accum reassociation (gated against an exact
 * double reference). matmul_bf16_stream_rocket is the HW gate.
 */
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "rocket_npu.h"
#include "rocket_hw_profile.h"
#include "rocket_matmul.h"
#include "rocket_matmul_internal.h"  /* mm_plan + mm_plan_derive (bf16 shares the geometry) */
#include "npu_matmul.h"        // gemm_params_t + gen_gemm_bf16
#include "rocket_affinity.h"
#include "rocket_cube.h"       /* the NPU cube index math + blocked moves */
#include "rocket_fanout.h"
#include "rocket_log.h"
#include "rocket_op.h"   /* rocket_op_iova_overflow — one 32-bit IOVA rule */

#define BFS_MAX_WORKERS ROCKET_FANOUT_MAX_WORKERS
#define BFS_BATCH       ROCKET_FANOUT_BATCH
#define BFS_RC_STRIDE   ROCKET_FANOUT_RC_STRIDE
#define BFS_CBUF_BANK   RK3588_CBUF_BANK_BYTES

/* ============================================================================
 * SECTION — bf16 tile-layout index math and small helpers
 * ==========================================================================*/


/* ============================================================================
 * SECTION — Tiling plan, BO scratch, and pack/compute primitives
 * ==========================================================================*/

/* Resolved tiling plan + per-tile slot sizes (input/weight in bf16 elems, output in
 * fp32 elems) for one worker's (M,K,nsub). Field-for-field the fp16 path's mm_plan,
 * because it IS that plan: bf16 shares the 2-byte input geometry and the C2=4 output
 * cube exactly, and rocket_matmul_plan_bf16 delegates to the int16 planner. Declaring a
 * structurally identical twin only made mm_plan_derive a thing that had to be written
 * twice. */
typedef mm_plan bfs_plan;

static int bfs_plan_init(bfs_plan *pl, int M, int K, int N)
{
    int Mt, Kt, Nt;
    if (rocket_matmul_plan_bf16(M, K, N, &Mt, &Kt, &Nt) < 0) return -1;
    mm_plan_derive(pl, M, K, N, Mt, Kt, Nt);
    return 0;
}

/* The five BOs a tiled bf16 matmul drives + the resident host-side compute scratch. */
typedef struct {
    rocket_bo guard, regcmd, in_all, wt_all, out_all;
    int prezeroed;                       /* in_all/wt_all zeroed once at alloc */
    rocket_task_desc *tasks;             /* BATCH                              */
    void   *submit_dt;                   /* resident drm_rocket_task[] submit scratch */
    int    *bm0, *bn0, *bMtile, *bNtile; /* BATCH each                         */
    size_t *boff;                        /* BATCH                              */
    double *acc;                         /* M*N fp32 (double) accumulator      */
} bfs_bos;

static void bfs_bos_free(int fd, bfs_bos *b)
{
    rocket_bo_free(fd, &b->guard);
    rocket_bo_free(fd, &b->regcmd);
    rocket_bo_free(fd, &b->in_all);
    rocket_bo_free(fd, &b->wt_all);
    rocket_bo_free(fd, &b->out_all);
    free(b->tasks); free(b->submit_dt); free(b->bm0); free(b->bn0); free(b->bMtile);
    free(b->bNtile); free(b->boff); free(b->acc);
    memset(b, 0, sizeof(*b));
}

static int bfs_bos_alloc(int fd, const bfs_plan *pl, bfs_bos *b)
{
    memset(b, 0, sizeof(*b));
    size_t in_sz  = (size_t)pl->nMt * pl->nKt * pl->in_slot * sizeof(uint16_t) + BFS_CBUF_BANK;
    size_t wt_sz  = (size_t)pl->nNt * pl->nKt * pl->wt_slot * sizeof(uint16_t) + BFS_CBUF_BANK;
    size_t rc_sz  = (size_t)BFS_BATCH * BFS_RC_STRIDE * sizeof(uint64_t);
    /* A job batches at most BFS_BATCH tiles and never more than the plan has, and PREP/FINI
     * walk a BO's whole allocation, so the output holds the slots a batch can use. */
    size_t tiles  = (size_t)pl->nMt * pl->nNt * pl->nKt;
    size_t slots  = tiles < BFS_BATCH ? tiles : BFS_BATCH;
    size_t out_sz = slots * pl->out_slot * sizeof(float) + BFS_CBUF_BANK;

    int ret = 0;
    ret |= rocket_bo_alloc(fd, 4096,   &b->guard);
    ret |= rocket_bo_alloc(fd, rc_sz,  &b->regcmd);
    ret |= rocket_bo_alloc(fd, in_sz,  &b->in_all);
    ret |= rocket_bo_alloc(fd, wt_sz,  &b->wt_all);
    ret |= rocket_bo_alloc(fd, out_sz, &b->out_all);
    if (ret) { ROCKET_LOGE("bf16_stream: BO alloc failed\n"); goto fail; }
    {
        rocket_bo *const chk[] = { &b->in_all, &b->wt_all, &b->out_all, &b->regcmd };
        if (rocket_op_iova_overflow("bf16_stream", chk, 4)) { ret = -1; goto fail; }
    }

    /* Prezero the input/weight BOs ONCE so the per-call pack writes only live tile
     * lanes (the padding stays zero across calls — same trick as mm_bos_alloc). */
    if (rocket_bo_prep(fd, &b->in_all, 1, 0) != 0) { ret = -1; goto fail; }
    memset(b->in_all.ptr, 0, b->in_all.size);
    if (rocket_bo_fini(fd, &b->in_all) != 0) { ret = -1; goto fail; }
    if (rocket_bo_prep(fd, &b->wt_all, 1, 0) != 0) { ret = -1; goto fail; }
    memset(b->wt_all.ptr, 0, b->wt_all.size);
    if (rocket_bo_fini(fd, &b->wt_all) != 0) { ret = -1; goto fail; }
    b->prezeroed = 1;

    b->tasks  = malloc(BFS_BATCH * sizeof(*b->tasks));
    b->submit_dt = malloc(rocket_submit_scratch_size(BFS_BATCH));  /* reused every submit; no per-job calloc */
    b->bm0    = malloc(BFS_BATCH * sizeof(int));
    b->bn0    = malloc(BFS_BATCH * sizeof(int));
    b->bMtile = malloc(BFS_BATCH * sizeof(int));
    b->bNtile = malloc(BFS_BATCH * sizeof(int));
    b->boff   = malloc(BFS_BATCH * sizeof(size_t));
    b->acc    = calloc((size_t)pl->M * pl->N, sizeof(double));
    if (!b->tasks || !b->submit_dt || !b->bm0 || !b->bn0 || !b->bMtile || !b->bNtile || !b->boff || !b->acc) {
        ret = -1; goto fail;
    }
    return 0;
fail:
    bfs_bos_free(fd, b);
    return ret;
}

/* Scatter A[M,K] -> bf16 feature cube into a host buffer `dst` (truncate). dst must
 * hold nMt*nKt*in_slot uint16 and have its padding pre-zeroed (caller calloc's it). */
static void bfs_scatter_A(const bfs_plan *pl, uint16_t *dst, const float *A)
{
    for (int mi = 0; mi < pl->nMt; mi++) {
        int m0 = mi * pl->Mt, Mtile = (pl->M - m0 < pl->Mt) ? (pl->M - m0) : pl->Mt;
        for (int ki = 0; ki < pl->nKt; ki++) {
            int k0 = ki * pl->Kt, Ktile = (pl->K - k0 < pl->Kt) ? (pl->K - k0) : pl->Kt;
            uint16_t *slot = dst + (size_t)(mi * pl->nKt + ki) * pl->in_slot;
            MM_CUBE_SCATTER(uint16_t, float, 8, feat_idx_i16,
                            slot, A, pl->K, m0, k0, Mtile, Ktile, f32_to_bf16);
        }
    }
}

/* memcpy a shared pre-scattered A buffer into this worker's resident in_all BO. */
static int bfs_load_A(int fd, const bfs_plan *pl, bfs_bos *b, const uint16_t *packed)
{
    if (rocket_bo_prep(fd, &b->in_all, 1, 0) != 0) return -1;
    memcpy(b->in_all.ptr, packed,
           (size_t)pl->nMt * pl->nKt * pl->in_slot * sizeof(uint16_t));
    return rocket_bo_fini(fd, &b->in_all) == 0 ? 0 : -1;
}

/* Pack A[M,K] directly into this worker's resident in_all BO (per-worker fallback when
 * the shared A-pack is disabled or workers have heterogeneous input tiling). */
static int bfs_pack_A(int fd, const bfs_plan *pl, bfs_bos *b, const float *A)
{
    if (rocket_bo_prep(fd, &b->in_all, 1, 0) != 0) return -1;
    if (!b->prezeroed) memset(b->in_all.ptr, 0, b->in_all.size);
    bfs_scatter_A(pl, (uint16_t *)b->in_all.ptr, A);
    return rocket_bo_fini(fd, &b->in_all) == 0 ? 0 : -1;
}

/* Pack this worker's weight slice Bslice[N,K] (row-major, N==pl->N) into wt_all. */
static int bfs_pack_B(int fd, const bfs_plan *pl, bfs_bos *b, const float *Bslice)
{
    if (rocket_bo_prep(fd, &b->wt_all, 1, 0) != 0) return -1;
    if (!b->prezeroed) memset(b->wt_all.ptr, 0, b->wt_all.size);
    for (int ni = 0; ni < pl->nNt; ni++) {
        int n0 = ni * pl->Nt, Ntile = (pl->N - n0 < pl->Nt) ? (pl->N - n0) : pl->Nt;
        for (int ki = 0; ki < pl->nKt; ki++) {
            int k0 = ki * pl->Kt, Ktile = (pl->K - k0 < pl->Kt) ? (pl->K - k0) : pl->Kt;
            uint16_t *slot = (uint16_t *)b->wt_all.ptr + (size_t)(ni * pl->nKt + ki) * pl->wt_slot;
            MM_WT_SCATTER(uint16_t, float, 32, 16, wt_idx_i16,
                          slot, Bslice, pl->K, n0, k0, Ntile, Ktile, f32_to_bf16);
        }
    }
    return rocket_bo_fini(fd, &b->wt_all) == 0 ? 0 : -1;
}

/* Batched tile compute over already-packed in_all/wt_all: host double K-accum into
 * acc, then narrow to fp32 in the caller's C, whose rows are `ldc` apart. Mirrors
 * rocket_matmul_bf16's loop. */
static int bfs_compute(int fd, const bfs_plan *pl, bfs_bos *b, float *C, size_t ldc)
{
    int M = pl->M, N = pl->N;
    /* DOUBLE, not the fp32 the fp16 path K-accumulates in, and deliberately: bf16 has
     * EIGHT mantissa bits against fp16's ten, so a K-partial sum carries visibly more
     * rounding and this path's only claim is that it matches its fp64 oracle. It costs
     * twice the accumulator traffic on a term that is not the wall here (the readback
     * is), so it stays until something measures it. */
    memset(b->acc, 0, (size_t)M * N * sizeof(double));
    uint64_t npu_regs[256] = {0};
    int total = pl->nMt * pl->nNt * pl->nKt, done = 0, nb = 0, ret = 0;

    for (int mi = 0; mi < pl->nMt; mi++) {
        int m0 = mi * pl->Mt, Mtile = (M - m0 < pl->Mt) ? (M - m0) : pl->Mt;
        for (int ni = 0; ni < pl->nNt; ni++) {
            int n0 = ni * pl->Nt, Ntile = (N - n0 < pl->Nt) ? (N - n0) : pl->Nt;
            for (int ki = 0; ki < pl->nKt; ki++) {
                int k0 = ki * pl->Kt, Ktile = (pl->K - k0 < pl->Kt) ? (pl->K - k0) : pl->Kt;

                if (nb == 0 && rocket_bo_prep(fd, &b->regcmd, 1, 0) != 0) return ROCKET_E_DEVICE;

                size_t out_off = (size_t)nb * pl->out_slot;
                gemm_params_t p = {
                    .m = (uint16_t)Mtile, .k = (uint16_t)Ktile, .n = (uint16_t)Ntile,
                    .input_iova   = (uint32_t)(b->in_all.dma_address  + (size_t)(mi*pl->nKt+ki) * pl->in_slot * sizeof(uint16_t)),
                    .weights_iova = (uint32_t)(b->wt_all.dma_address  + (size_t)(ni*pl->nKt+ki) * pl->wt_slot * sizeof(uint16_t)),
                    .output_iova  = (uint32_t)(b->out_all.dma_address + out_off * sizeof(float)),
                    .tasks = npu_regs,
                };
                if ((ret = gen_gemm_bf16(&p)) != 0) {
                    ROCKET_LOGE("bf16_stream: gen failed (%d)\n", ret); return ret;
                }
                if ((size_t)p.task_count > (size_t)BFS_RC_STRIDE) {
                    ROCKET_LOGE("bf16_stream: regcmd slot overflow %u > %d\n", p.task_count, BFS_RC_STRIDE);
                    return -1;
                }
                memcpy((uint64_t *)b->regcmd.ptr + (size_t)nb * BFS_RC_STRIDE, npu_regs,
                       (size_t)p.task_count * sizeof(uint64_t));
                b->tasks[nb].regcmd = (uint32_t)(b->regcmd.dma_address + (size_t)nb * BFS_RC_STRIDE * sizeof(uint64_t));
                b->tasks[nb].regcmd_count = p.task_count;
                b->bm0[nb] = m0; b->bn0[nb] = n0; b->bMtile[nb] = Mtile; b->bNtile[nb] = Ntile;
                b->boff[nb] = out_off;
                nb++; done++;

                if (nb == BFS_BATCH || done == total) {
                    if (rocket_bo_fini(fd, &b->regcmd) != 0 ||
                        rocket_bo_prep(fd, &b->out_all, 1, 0) != 0 ||
                        rocket_bo_fini(fd, &b->out_all) != 0)
                        return ROCKET_E_DEVICE;

                    uint32_t in_h[]  = { b->in_all.handle, b->wt_all.handle, b->regcmd.handle };
                    uint32_t out_h[] = { b->out_all.handle };
                    /* Resident submit scratch (b->submit_dt), no per-job calloc/free; batched=0
                     * keeps the stock gapped per-task layout (matches the prior behavior). */
                    if ((ret = rocket_submit_tasks_pre(fd, b->submit_dt, b->tasks, nb, in_h, 3, out_h, 1, 0)) != 0) return ret;
                    if ((ret = rocket_bo_prep(fd, &b->out_all, 0, rocket_fanout_wait_ns())) != 0) {
                        ROCKET_LOGE("bf16_stream: WAIT TIMEOUT (%d) M=%d K=%d N=%d batch=%d %d/%d\n",
                                ret, M, pl->K, N, nb, done, total);
                        return ret;
                    }
                    float *ob = (float *)b->out_all.ptr;
                    for (int j = 0; j < nb; j++) {
                        float *slot = ob + b->boff[j];
#define MM_ACC_(h_, nn_, v_) \
    (b->acc[(size_t)(b->bm0[j] + (h_) - 1) * N + (b->bn0[j] + (nn_) - 1)] += (double)(v_))
                        MM_CUBE_GATHER(float, 4, out_idx_i16, slot,
                                       b->bMtile[j], b->bNtile[j], MM_ACC_);
#undef MM_ACC_
                    }
                    rocket_bo_fini(fd, &b->out_all);
                    nb = 0;
                }
            }
        }
    }
    for (int m = 0; m < M; m++) {
        const double *restrict a = b->acc + (size_t)m * N;
        float *restrict c = C + (size_t)m * ldc;
        for (int n = 0; n < N; n++) c[n] = (float)a[n];
    }
    return 0;
}

/* ============================================================================
 * SECTION — Public API: multicore fan-out (rocket_matmul_bf16_mt)
 * ==========================================================================*/

typedef struct {
    int M, K, N, n0, nsub;
    const float *A, *B;
    float *C;
    int ret, idx, core_base;
} bfs_mt_arg;

static void *bfs_mt_worker(void *a)
{
    bfs_mt_arg *w = (bfs_mt_arg *)a;
    /* _based, not rocket_pin_worker: the rotation base is __thread, so a freshly created
     * worker always reads 0 and two in-process pools would collide on the same A76s. */
    rocket_pin_worker_based(w->idx, w->core_base);
    int fd = rocket_open();
    if (fd < 0) { w->ret = fd; return NULL; }
    float *Csub = malloc((size_t)w->M * w->nsub * sizeof(float));
    if (!Csub) { rocket_close(fd); w->ret = -1; return NULL; }

    w->ret = rocket_matmul_bf16(fd, w->M, w->K, w->nsub,
                                w->A, w->B + (size_t)w->n0 * w->K, Csub);
    if (w->ret == 0)
        for (int m = 0; m < w->M; m++)
            memcpy(w->C + (size_t)m * w->N + w->n0,
                   Csub + (size_t)m * w->nsub, (size_t)w->nsub * sizeof(float));
    free(Csub);
    rocket_close(fd);
    return NULL;
}

static int bfs_nstep(int N, int nthreads)
{
    return rocket_fanout_nstep(N, nthreads, 16);   /* the generator needs N%16 */
}

int rocket_matmul_bf16_mt(int M, int K, int N,
                          const float *A, const float *B, float *C, int nthreads)
{
    if (M <= 0 || K <= 0 || N <= 0 || !A || !B || !C) return ROCKET_E_SHAPE;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > BFS_MAX_WORKERS) nthreads = BFS_MAX_WORKERS;
    int Nstep = bfs_nstep(N, nthreads);

    bfs_mt_arg args[BFS_MAX_WORKERS];
    const int core_base = rocket_affinity_get_base();  /* read on the CALLING thread */
    int nt = 0;
    for (int t = 0; t < nthreads; t++) {
        int n0 = t * Nstep;
        if (n0 >= N) break;
        int n1 = n0 + Nstep; if (n1 > N) n1 = N;
        args[nt] = (bfs_mt_arg){ M, K, N, n0, n1 - n0, A, B, C, 0, nt, core_base };
        nt++;
    }
    rocket_fanout_run(nt, args, sizeof args[0], bfs_mt_worker);
    int ret = 0;
    for (int t = 0; t < nt; t++) {
        if (args[t].ret) ret = args[t].ret;
    }
    return ret;
}

/* ============================================================================
 * SECTION — Streaming context: persistent fds, resident scratch, public API
 * ==========================================================================*/

typedef struct {
    int     n0, nsub;
    bfs_plan pl;
    bfs_bos  bos;
} bfs_worker;

typedef struct {
    int M, K, N, nt;
    bfs_worker w[BFS_MAX_WORKERS];
    uint16_t *a_buf;          /* shared pre-scattered A (bf16), zeroed once; or NULL */
} bfs_scratch;

struct rocket_bf16_stream {
    int nthreads;
    int fd[BFS_MAX_WORKERS];
    rocket_slot_cache scache;
};

rocket_bf16_stream *rocket_bf16_stream_create(int nthreads)
{
    if (nthreads < 1) nthreads = 1;
    if (nthreads > BFS_MAX_WORKERS) nthreads = BFS_MAX_WORKERS;
    rocket_bf16_stream *s = calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->nthreads = nthreads;
    for (int t = 0; t < nthreads; t++) s->fd[t] = -1;
    for (int t = 0; t < nthreads; t++) {
        s->fd[t] = rocket_open();
        if (s->fd[t] < 0) {
            ROCKET_LOGE("rocket_bf16_stream_create: rocket_open worker %d failed (%d)\n", t, s->fd[t]);
            for (int u = 0; u < t; u++) rocket_close(s->fd[u]);
            free(s);
            return NULL;
        }
    }
    return s;
}

static void bfs_scratch_free(rocket_bf16_stream *s, bfs_scratch *sc)
{
    if (!sc) return;
    for (int t = 0; t < sc->nt; t++) bfs_bos_free(s->fd[t], &sc->w[t].bos);
    free(sc->a_buf);
    free(sc);
}

static bfs_scratch *bfs_scratch_alloc(rocket_bf16_stream *s, int M, int K, int N);

/* How the shared slot cache builds and releases one of our per-shape scratches. */
static void *bfs_slot_alloc(void *owner, const rocket_shape_key *k)
{
    return bfs_scratch_alloc((rocket_bf16_stream *)owner, k->M, k->K, k->N);
}
static void bfs_slot_release(void *owner, void *slot)
{
    bfs_scratch_free((rocket_bf16_stream *)owner, (bfs_scratch *)slot);
}
static const rocket_slot_ops bfs_slot_ops = { bfs_slot_alloc, bfs_slot_release };

void rocket_bf16_stream_free(rocket_bf16_stream *s)
{
    if (!s) return;
    rocket_slot_cache_clear(&s->scache, s, &bfs_slot_ops);
    for (int t = 0; t < s->nthreads; t++)
        if (s->fd[t] >= 0) rocket_close(s->fd[t]);
    free(s);
}

static bfs_scratch *bfs_scratch_alloc(rocket_bf16_stream *s, int M, int K, int N)
{
    if (M <= 0 || K <= 0 || N <= 0) return NULL;   /* else the N split yields no worker at all */
    bfs_scratch *sc = calloc(1, sizeof(*sc));
    if (!sc) return NULL;
    sc->M = M; sc->K = K; sc->N = N;

    int Nstep = bfs_nstep(N, s->nthreads);
    int t = 0;
    for (; t < s->nthreads; t++) {
        int n0 = t * Nstep;
        if (n0 >= N) break;
        int nsub = (n0 + Nstep > N) ? (N - n0) : Nstep;
        bfs_worker *ww = &sc->w[t];
        ww->n0 = n0; ww->nsub = nsub;
        if (bfs_plan_init(&ww->pl, M, K, nsub) < 0) {
            ROCKET_LOGE("bf16_stream: unsupported slice M=%d K=%d N=%d\n", M, K, nsub);
            goto fail;
        }
        if (bfs_bos_alloc(s->fd[t], &ww->pl, &ww->bos) < 0) goto fail;
    }
    sc->nt = t;
    return sc;
fail:
    for (int u = 0; u < t; u++) bfs_bos_free(s->fd[u], &sc->w[u].bos);
    free(sc);
    return NULL;
}

/* Find (or build + cache) the per-shape scratch. NULL only on an alloc failure: a full
 * cache recycles its least recently used shape rather than refusing. */
static bfs_scratch *bfs_ctx_scratch(rocket_bf16_stream *s, int M, int K, int N)
{
    const rocket_shape_key k = { M, K, N, 0, 0 };
    return rocket_slot_get(&s->scache, s, &k, &bfs_slot_ops);
}

typedef struct {
    int fd;
    bfs_worker *ww;
    const float *A;            /* full A[M,K] (per-worker pack when packed==NULL) */
    const uint16_t *packed;    /* shared pre-scattered A, or NULL                 */
    const float *B;            /* full B[N,K] to re-pack this call                */
    float *C;                  /* full C[M,N]                                      */
    int M, N, ret, idx, core_base;
} bfs_run_arg;

static void *bfs_run_worker(void *a)
{
    bfs_run_arg *t = (bfs_run_arg *)a;
    /* _based, not rocket_pin_worker: the rotation base is __thread, so a freshly created
     * worker always reads 0 and two in-process pools would collide on the same A76s. */
    rocket_pin_worker_based(t->idx, t->core_base);
    bfs_worker *ww = t->ww;

    if (bfs_pack_B(t->fd, &ww->pl, &ww->bos, t->B + (size_t)ww->n0 * ww->pl.K) < 0) {
        t->ret = -1; return NULL;
    }
    int prc = t->packed ? bfs_load_A(t->fd, &ww->pl, &ww->bos, t->packed)
                        : bfs_pack_A(t->fd, &ww->pl, &ww->bos, t->A);
    if (prc < 0) { t->ret = -1; return NULL; }

    /* Straight into this worker's columns of C: the accumulator is already the staging copy. */
    t->ret = bfs_compute(t->fd, &ww->pl, &ww->bos, t->C + ww->n0, (size_t)t->N);
    return NULL;
}

int rocket_matmul_bf16_stream(rocket_bf16_stream *s, int M, int K, int N,
                              const float *A, const float *B, float *C)
{
    if (!s || !A || !B || !C) return -1;
    bfs_scratch *sc = bfs_ctx_scratch(s, M, K, N);
    if (!sc) return -1;

    /* Share the A scatter across workers when every worker plans the SAME input
     * tiling (Mt/Kt/nMt/nKt): scatter A once, hand workers the buffer to memcpy.
     * ROCKET_NO_SHARED_PACK=1 forces per-worker packing. */
    const bfs_plan *p0 = &sc->w[0].pl;
    int shared = rocket_fanout_shared_pack();
    for (int t = 1; shared && t < sc->nt; t++) {
        const bfs_plan *pt = &sc->w[t].pl;
        if (pt->Mt != p0->Mt || pt->Kt != p0->Kt ||
            pt->nMt != p0->nMt || pt->nKt != p0->nKt || pt->in_slot != p0->in_slot) {
            shared = 0; break;
        }
    }
    const uint16_t *packed = NULL;
    if (shared) {
        if (!sc->a_buf)
            sc->a_buf = calloc((size_t)p0->nMt * p0->nKt * p0->in_slot, sizeof(uint16_t));
        if (sc->a_buf) { bfs_scatter_A(p0, sc->a_buf, A); packed = sc->a_buf; }
        /* alloc failure -> packed stays NULL -> per-worker packing fallback */
    }

    bfs_run_arg args[BFS_MAX_WORKERS];
    const int core_base = rocket_affinity_get_base();  /* read on the CALLING thread */
    for (int t = 0; t < sc->nt; t++)
        args[t] = (bfs_run_arg){ s->fd[t], &sc->w[t], A, packed, B, C, M, N, 0, t, core_base };
    rocket_fanout_run(sc->nt, args, sizeof args[0], bfs_run_worker);
    int ret = 0;
    for (int t = 0; t < sc->nt; t++) {
        if (args[t].ret) ret = args[t].ret;
    }
    return ret;
}
