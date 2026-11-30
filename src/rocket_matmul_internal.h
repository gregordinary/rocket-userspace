// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * rocket_matmul_internal.h — shared internals between rocket_matmul.c (the
 * one-shot tiled matmul) and rocket_prepacked.c (the pack-weights-once path).
 * NOT a public header; not installed.
 *
 * The tiled matmul splits into three reusable phases over a fixed tiling plan:
 *   pack weights (B) -> pack input (A) -> compute (gen+submit+wait+readback).
 * The one-shot path does all three per call and frees everything; the prepacked
 * path does the weight pack + BO alloc ONCE (into a handle) and repeats only
 * pack-input + compute, reusing resident weight/scratch BOs and a persistent fd.
 */
#ifndef ROCKET_MATMUL_INTERNAL_H
#define ROCKET_MATMUL_INTERNAL_H

#include "rocket_fanout.h"   /* rocket_rup_sz */
#include <stddef.h>
#include <stdio.h>
#include "rocket_npu.h"
#include "rocket_matmul.h"  /* rocket_mm_batch */
#include "rocket_log.h"     // centralized log channel

/* ============================================================================
 * SECTION — the dimension envelope
 * ==========================================================================*/

/* Upper bound on a single matmul dimension, shared by every part's planner. The
 * tile-count math (M+Mt-1 etc., with Mt/Nt <= MAX_TILE and Kt <= 16384) is computed in
 * signed int, so a dimension within a tile of INT_MAX would overflow BEFORE the
 * nm*nn*nk product guard catches it. This cap sits far above any real matmul dim (~64x
 * the largest model vocab/FFN) and far below that overflow edge, so it only rejects
 * pathological/adversarial inputs. */
#define ROCKET_MM_DIM_MAX (1 << 24)

/* ============================================================================
 * SECTION — regcmd-slot overflow guard
 * ==========================================================================*/

/* Unconditional regcmd-slot overflow guard. After generating a tile's regcmd we
 * memcpy `count` u64 words into a fixed `stride`-word slot of the regcmd BO; a
 * generator emitting more than the slot holds would overrun it (a BO/heap
 * corruption). An assert() guarded this, but the default Release build compiles
 * asserts out (-DNDEBUG), leaving the shipping library with NO guard — so this
 * stays a hard runtime test. Evaluates to nonzero (after logging) on overflow;
 * the caller bails with its local cleanup idiom. */
#define MM_REGCMD_OVERFLOWS(count, stride) \
    ((size_t)(count) > (size_t)(stride) && \
     (ROCKET_LOGE("rocket_matmul: regcmd slot overflow: %zu > %d words (%s:%d)\n", \
              (size_t)(count), (int)(stride), __func__, __LINE__), 1))

/* ============================================================================
 * SECTION — Tiling plan & BO-set descriptors (mm_plan / mm_bos)
 * ==========================================================================*/

/* Resolved tiling plan + the per-tile NPU-layout slot sizes (in fp16 elems). */
typedef struct {
    int M, K, N;
    int Mt, Kt, Nt;
    int nMt, nNt, nKt;
    size_t in_slot, wt_slot, out_slot;
} mm_plan;

/* Fill the DERIVED half of a plan from its tiles. The tile counts and the per-tile slot
 * sizes follow from (M,K,N,Mt,Kt,Nt) by the same arithmetic for every dtype that shares
 * the fp16/bf16 geometry, and it was written out three times (mm_plan_init,
 * mm_plan_init_pin, bfs_plan_init) with the alignments spelled out each time. The
 * alignments ARE the geometry: 4 rows, 32 along K, 16 along N. */
static inline void mm_plan_derive(mm_plan *pl, int M, int K, int N, int Mt, int Kt, int Nt)
{
    pl->M = M;  pl->K = K;  pl->N = N;
    pl->Mt = Mt; pl->Kt = Kt; pl->Nt = Nt;
    pl->nMt = (M + Mt - 1) / Mt;
    pl->nNt = (N + Nt - 1) / Nt;
    pl->nKt = (K + Kt - 1) / Kt;
    pl->in_slot  = rocket_rup_sz(Mt, 4)  * rocket_rup_sz(Kt, 32);
    pl->wt_slot  = rocket_rup_sz(Nt, 16) * rocket_rup_sz(Kt, 32);
    pl->out_slot = rocket_rup_sz(Mt, 4)  * rocket_rup_sz(Nt, 16);
}

/* The BOs a tiled matmul drives: weights (resident across calls when prepacked)
 * plus per-problem scratch (input/output/regcmd + the low-IOVA guard). */
typedef struct {
    rocket_bo guard, regcmd, in_all, wt_all, out_all;
    rocket_bo okacc0, pong; /* the NPU K-accum output ping-pong, RIGHT-SIZED to
                      * nMt*nNt tiles (not BATCH) — the kacc path uses one job per
                      * K-tile with only nMt*nNt output tiles, and PREP_BO/FINI_BO
                      * cache-sync is proportional to BO size, so this cuts the
                      * per-ki sync. Resident (alloc'd only when ROCKET_KACC) so
                      * mm_compute_kacc needn't alloc per call; out_all stays
                      * BATCH-sized for the mm_compute fallback.
                      * .handle==0 when unused. */
    int prezeroed;   /* in_all/wt_all were zeroed once at alloc: the
                      * per-call pack can then skip its full-BO memset. */
    int has_pong;    /* pong BO was allocated (ROCKET_KACC at alloc time). The compute
                      * dispatcher branches on THIS, not a fresh getenv, so the chosen
                      * path can never diverge from the allocated scratch (a KACC read
                      * after a non-KACC alloc would otherwise use a .handle==0 pong). */
    int has_pipe;    /* pipe double-buffer scratch was allocated (ROCKET_MM_PIPE at
                      * alloc time) — same alloc-time-capability rule as has_pong. */

    /* Resident host-side compute scratch, so the hot streaming/prepacked
     * path stops malloc/free-ing it every matmul (fixed per-job CPU floor). The
     * BATCH-sized per-job arrays are allocated once in mm_bos_alloc; `acc` (the
     * M*N fp32 accumulator for the CPU-accum mm_compute path) is sized lazily on
     * first use and grown only on shape change — under ROCKET_KACC it stays NULL
     * (mm_compute is only the fallback), so no RAM is wasted. A worker
     * thread owns its mm_bos and calls compute serially, so no locking is needed. */
    rocket_task_desc *tasks;                  /* BATCH task descriptors            */
    int    *bm0, *bn0, *bMtile, *bNtile;      /* BATCH each (mm_compute)           */
    int    *bmi, *bni;                        /* BATCH each (mm_compute_kacc)      */
    size_t *boff;                             /* BATCH (mm_compute)                */
    float  *acc;                              /* M*N fp32 accumulator (mm_compute) */
    size_t  acc_cap;                          /* allocated float count in acc      */
    /* This worker's dense M*nsub output slice, before it is scattered into the
     * caller's C. Same lazy sizing as `acc`, and for the same reason: it is
     * M*N/nworkers fp16 elements — megabytes at a prefill shape — and a malloc/free
     * of that on EVERY matmul call is a page-fault storm on the hot path, not a
     * pointer bump. NULL until a fan-out worker asks for one. */
    _Float16 *csub;
    size_t    csub_cap;                       /* allocated _Float16 count in csub  */
    void   *submit_dt;                        /* BATCH drm_rocket_task[] scratch for
                                               * rocket_submit_tasks_pre;
                                               * opaque (uapi type) — sized via
                                               * rocket_submit_scratch_size(BATCH). */

    /* Double-buffer scratch for mm_compute_pipe (opt-in
     * ROCKET_MM_PIPE). A 2nd regcmd BO + 2nd output BO + a 2nd task array and
     * 2-slot tile metadata let the CPU build batch N+1's regcmd and de-tile batch
     * N-1 while the NPU computes batch N. Allocated only when ROCKET_MM_PIPE is set; the
     * non-pipe mm_compute path never touches these (stays the byte-identical
     * oracle). pm0/pn0/pMtile/pNtile/poff hold BOTH slots (2*BATCH), indexed
     * [slot*BATCH + i]; pnb[slot] is that slot's live tile count. */
    rocket_bo regcmd2, out2;                  /* 2nd regcmd + 2nd output BO        */
    rocket_task_desc *tasks2;                 /* BATCH (slot-1 task array)         */
    int    *pm0, *pn0, *pMtile, *pNtile;      /* 2*BATCH each (both slots)         */
    size_t *poff;                             /* 2*BATCH                           */
    int     pnb[2];                           /* live tiles per slot               */
} mm_bos;

/* ============================================================================
 * SECTION — Plan resolution, BO allocation & cube helpers
 * ==========================================================================*/

/* Resolve the tiling plan for M,K,N (honours the ROCKET_MM_* env knobs via
 * rocket_matmul_plan). Returns 0, or <0 if the shape is unsupported. */
int mm_plan_init(mm_plan *pl, int M, int K, int N);

/* The group-wise int4 tiling, shared by the one-shot and the resident path: Kt is the largest
 * divisor of `group` that fits the CBUF. Returns the job count, or ROCKET_E_SHAPE. */
int mm_plan_int4_gw(int M, int K, int N, int group, int *pMt, int *pKt, int *pNt);

/* Like mm_plan_init but PIN the output-tile Nt and/or the contraction-tile Kt to a
 * caller-given value (0 = leave free, the planner maximizes/caps it as usual). Used by
 * the cross-op fused FFN to force a producer matmul's Nt == a consumer matmul's Kt (a
 * multiple of 32), so the producer's fp16 output cube aliases the consumer's input
 * feature cube tile-for-tile (out_slot == in_slot; see cross-op-chaining). The pinned
 * dim is fixed; the free dims shrink to fit the CBUF. The ROCKET_MM_* env overrides are
 * NOT consulted (the pin is the contract). A pinned value must be a multiple of 32 and
 * not exceed its dimension. Returns 0, or <0 if the shape is unsupported / cannot fit. */
int mm_plan_init_pin(mm_plan *pl, int M, int K, int N, int pin_Nt, int pin_Kt);

/* Total fp16 element count of the full output cube (nMt*nNt canonical tile slots) —
 * the flat span an on-cube element-wise op (activation / ew-mul) covers. */
size_t mm_cube_elems(const mm_plan *pl);

/* Scatter a per-output-channel bias[N] (broadcast over all M rows) into the matmul
 * OUTPUT cube layout — the same canonical [nMt][nNt] tiling mm_compute_kacc_cube writes.
 * A flat element-wise add of an output cube + this bias cube then adds bias[n] to every
 * (m,n), staying cube-resident (the cross-op bias epilogue for a non-gated FFN). `dst`
 * spans mm_cube_elems(pl) fp16 elems; it is fully zeroed first, so pad lanes stay 0. */
void mm_scatter_bias_cube(const mm_plan *pl, _Float16 *dst, const _Float16 *bias);

/* Allocate all five BOs on `fd` for the plan (incl. the 32-bit IOVA check).
 * Returns 0 or <0; on failure any partially-allocated BOs are freed. */
int  mm_bos_alloc(int fd, const mm_plan *pl, mm_bos *b);
void mm_bos_free(int fd, mm_bos *b);

/* ============================================================================
 * SECTION — Weight / input packing & pack-time profiling
 * ==========================================================================*/

/* Scatter the weights B[N,K] / input A[M,K] into NPU tile layout in wt_all/in_all
 * (each does its own prep/fini). Return the pack time in ms (for profiling). */
double mm_pack_weights(int fd, const mm_plan *pl, mm_bos *b, const _Float16 *B);
double mm_pack_input  (int fd, const mm_plan *pl, mm_bos *b, const _Float16 *A);

/* A segment of a concatenated-along-N weight for the fused matmul: the
 * source Bseg[Nseg,K] occupies combined-N global output columns [g0, g0+Nseg). */
typedef struct { const _Float16 *Bseg; int g0; int Nseg; } mm_wt_seg;

/* Like mm_pack_weights, but the worker's column slice (pl->N columns starting at
 * combined-N global `worker_g0`) is scattered from a CONCATENATED weight: each
 * global column is resolved to its source segment. Same tile layout; writes only
 * live lanes. Lets several static weights share one fused matmul without
 * materializing a [sumN,K] concat buffer on the host. Returns pack ms. */
double mm_pack_weights_seg(int fd, const mm_plan *pl, mm_bos *b,
                           const mm_wt_seg *segs, int nseg, int worker_g0);

/* Dedup the per-worker A-pack: scatter A ONCE into a CPU buffer (mm_input_elems
 * fp16 elems), then each worker memcpy's it into its in_all BO (mm_load_input).
 * Used when all workers share the same input tiling plan.
 *   mm_pack_input_buf  — zero `dst` then scatter (for a fresh/unzeroed buffer).
 *   mm_scatter_input   — scatter ONLY (caller guarantees `dst` padding is already
 *                        zero, e.g. a persistent calloc'd buffer reused across
 *                        calls with a fixed plan). Both return pack ms. */
size_t mm_input_elems(const mm_plan *pl);
double mm_pack_input_buf(const mm_plan *pl, _Float16 *dst, const _Float16 *A);
double mm_scatter_input(const mm_plan *pl, _Float16 *dst, const _Float16 *A);
double mm_load_input(int fd, const mm_plan *pl, mm_bos *b, const _Float16 *packed);

/* The CHANNEL-PLANES forms of the two input scatters: A is given transposed, as K planes
 * of M rows, plane k at At + k * lda (a convolution's [C][H*W] input read as a matmul's
 * A^T). Only the first m_live rows and k_live planes are read; every row and channel of
 * the plan past them is written zero. Same return as their row-major siblings. */
double mm_scatter_input_planes(const mm_plan *pl, _Float16 *dst, const _Float16 *At,
                               size_t lda, int m_live, int k_live);
double mm_pack_input_planes(int fd, const mm_plan *pl, mm_bos *b, const _Float16 *At,
                            size_t lda, int m_live, int k_live);

/* This worker's resident dense output slice, grown to `elems` and NOT zeroed (the
 * compute writes every live element). NULL if the allocation failed. */
_Float16 *mm_csub(mm_bos *b, size_t elems);

/* Add externally-measured phase time to the ROCKET_MM_PROFILE aggregate, for a path
 * that runs its own compute core rather than mm_compute*. _pack attributes to the
 * input(A) scatter, _pack_b to the weight(B) scatter (the streaming path re-packs B
 * per call, so it reports it separately); _phase takes the rest by name.
 *
 * `phase` is one of 'g' gen, 's' cache sync, 'u' submit, 'w' fence wait, 'r' readback.
 * Free when ROCKET_MM_PROFILE is unset (one relaxed load), so a caller may time
 * unconditionally only if its clock reads are also cheap — mm_prof_on() says whether
 * they are worth taking at all. */
void mm_prof_add_pack(double ms);
void mm_prof_add_pack_b(double ms);
void mm_prof_add_phase(char phase, double ms);
void mm_prof_add_call(void);
int  mm_prof_on(void);

/* ============================================================================
 * SECTION — Tile compute dispatchers (plain / kacc / cube / pipe / reuse)
 * ==========================================================================*/

/* Run the batched tile compute over already-packed in_all/wt_all, accumulate the
 * fp32 partials and write C[M,N]. `t_pack` is folded into the optional
 * ROCKET_MM_PROFILE line. Returns 0 or <0. Does NOT free any BO in `b`. */
int mm_compute(int fd, const mm_plan *pl, mm_bos *b, _Float16 *C, double t_pack);

/* NPU-side K-accumulation variant of mm_compute (ROCKET_KACC=1): accumulates
 * the nKt K-partials of each tile ON the NPU (DPU eltwise-add ping-pong) and reads
 * each output tile ONCE (read ∝ M·N, not M·N·nKt). Same signature/contract as
 * mm_compute. Any M tile accumulates (the EW read's surface stride is M). Callers
 * still treat -2 (ROCKET_E_TILING) as a routing sentinel and fall back to mm_compute,
 * which this does not return today. Accumulates in fp16 (~0.4% drift vs the fp32 host
 * sum). */
int mm_compute_kacc(int fd, const mm_plan *pl, mm_bos *b, _Float16 *C, double t_pack);

/* The same with C's rows `ldc` elements apart (ldc >= the plan's N), so a worker can write its
 * column slice of a wider C in place. */
int mm_compute_kacc_ldc(int fd, const mm_plan *pl, mm_bos *b, _Float16 *C, size_t ldc,
                        double t_pack);

/* An fp32 destination for a matmul's output: the columns, in order, belong to `nd`
 * destinations, and row m of every one is scaled by scale[m]. Rows past m_live are not
 * written. The value is exactly (float)(the fp16 output) * scale[m]. */
typedef struct {
    const rocket_f32_dst *d;
    int nd;
    int m_live;
    const float *scale;
} mm_f32_sink;

/* mm_compute_kacc into a sink. `gn0` is the plan's first column among the sink's. */
int mm_compute_kacc_f32(int fd, const mm_plan *pl, mm_bos *b, const mm_f32_sink *sink, int gn0,
                        double t_pack);
/* A dense [M][N] fp16 result, whose columns start at `gn0`, into a sink. */
void mm_f32_sink_rows(const mm_f32_sink *sink, int gn0, const _Float16 *C, int M, int N);

/* The CHANNEL-PLANES forms of mm_compute / mm_compute_kacc: the same tiles, the same
 * accumulation and the same values, but output column n is written as plane n of `Ct`
 * (row m at Ct[n * ldc + m], ldc > 0) instead of row m of a row-major C. That is the
 * layout a convolution holds its [C][H*W] tensors in, and the cube's C2=8 groups
 * deinterleave into it directly, so a caller wanting C transposed pays no row-major pass.
 * Every one of the plan's M rows is written in each of its N planes. Same return codes. */
int mm_compute_planes(int fd, const mm_plan *pl, mm_bos *b, _Float16 *Ct, size_t ldc,
                      double t_pack);
int mm_compute_kacc_planes(int fd, const mm_plan *pl, mm_bos *b, _Float16 *Ct, size_t ldc,
                           double t_pack);

/* CROSS-OP variant of mm_compute_kacc: leave the COMPLETE output cube in the caller's
 * `cube` BO instead of de-tiling it to row-major C. The result is the nMt*nNt tile
 * slots in CANONICAL order (slot (mi,ni) at offset (mi*nNt+ni)*out_slot — the same
 * [nMt][nKt] layout a consumer matmul's input cube wants when nNt==nKt), so a following
 * fp16 matmul can read `cube` directly as its input BO (alias in_all) with no host
 * de-tile/re-tile of the intermediate. On return `cube` is left CPU-visible (prepped for
 * read) so an on-cube element-wise op can run over cube->ptr; the caller flushes it back
 * to the device before the consumer matmul. K-accumulates on the NPU like mm_compute_kacc
 * (fp16 eltwise add). `cube` must be >= mm_cube_elems(pl)*sizeof(_Float16) bytes.
 *
 * Requires the whole result to be ONE NPU batch (nMt*nNt <= BATCH) so every tile co-exists
 * in `cube`; returns ROCKET_E_TILING (a routing sentinel, NOT a hard error) for shapes that
 * exceed it, and the caller falls back to the host-handoff path for those. Returns 0 or <0 on a hard error. */
int mm_compute_kacc_cube(int fd, const mm_plan *pl, mm_bos *b, rocket_bo *cube, double t_pack);

/* Software-pipelined variant of mm_compute (ROCKET_MM_PIPE=1):
 * double-buffers the regcmd/output BOs so the CPU builds batch N+1 and de-tiles
 * batch N-1 while the NPU computes batch N — hiding the host readback behind NPU
 * compute. Same signature/contract as mm_compute, and because it processes the
 * SAME (mi,ni,ki) batches in the SAME order its fp32 result is BIT-IDENTICAL to
 * mm_compute. Requires the pipe scratch in `b` (mm_bos_alloc under ROCKET_MM_PIPE);
 * returns <0 on error. */
int mm_compute_pipe(int fd, const mm_plan *pl, mm_bos *b, _Float16 *C, double t_pack);

/* CBUF operand-reuse variant of mm_compute (ROCKET_REUSE=1 weight / 2 data):
 * reorders the tile loop so consecutive tasks in a job share the weight (mode 1) or
 * input (mode 2) tile, and sets the CNA WEIGHT_REUSE / DATA_REUSE bit so the CNA
 * reads it from CBUF instead of re-fetching from DRAM. CPU fp32-accum like
 * mm_compute and BIT-IDENTICAL to it when the CBUF persists correctly (the
 * load-bearing check). `mode` is 1 (weight) or 2 (data). Returns 0 or <0. */
int mm_compute_reuse(int fd, const mm_plan *pl, mm_bos *b, _Float16 *C,
                     double t_pack, int mode);

/* ============================================================================
 * SECTION — The resident fp16 matmul in channel-planes form (rocket_prepacked.c)
 * ==========================================================================*/

struct rocket_ctx;
struct rocket_weights;

/* rocket_weights_pack with the choice of how the context's workers split the matmul.
 * split_m 0 is rocket_weights_pack's N split (each worker a column slice, every worker
 * reading all of A); split_m 1 gives each worker a row slice of M instead, every worker
 * holding ALL of B resident — nthreads copies of the weight, for a matmul whose A
 * outweighs its B, where the N split's per-call cost is each worker packing and the NPU
 * reading the whole A. An M-split weight runs only through the planes entry below, and
 * only at the M it was packed at. */
struct rocket_weights *rocket_weights_pack_split(struct rocket_ctx *ctx, int M, int K, int N,
                                                 const _Float16 *B, int split_m);

/* rocket_matmul_fp16_prepacked with A and C in channel-planes form: A is K planes of M
 * (plane k at At + k*lda; only the first m_live rows and k_live planes are read, the rest
 * of the plan's M x K computes as zero) and C is written as N planes of M (plane n at
 * Ct + n*M, all M rows of every plane). The same tiles, K-accumulation and values as the
 * row-major entry, without either row-major pass. Returns 0, -1, or ROCKET_E_TILING when
 * the weight's layout does not fit this M (re-pack). Not thread-safe, as the ctx. */
int rocket_matmul_fp16_prepacked_planes(struct rocket_ctx *ctx, int M, int K, int N,
                                        const _Float16 *At, size_t lda, int m_live,
                                        int k_live, _Float16 *Ct, struct rocket_weights *w);

/* The worker fd count a context was created with. */
int rocket_ctx_nthreads(const struct rocket_ctx *ctx);

/* ============================================================================
 * SECTION — The batched matmul with operands as plain rows in a caller's BO
 * ==========================================================================*/

/* rocket_mm_batch_run with A read from, or C written to, a BO the caller holds on the
 * context's fd, as plain rows, so a caller that hands one batched matmul's output to the
 * next (flash attention: QK's scores, rewritten as P in place by the host softmax, are
 * AV's A) pays neither the de-tile nor the pack. Pass exactly one of A / Arm and one of
 * C / Crm. Item i of a row-major A is [M][K] at element i*M*K of Arm. Item i of a C is
 * [M][N] at element i*M*N of Crm when c_block is 0; with c_block set it is the plan's
 * nNt N tiles (rocket_matmul_plan's Nt), each a [M][Nt] block, block j of item i at
 * element (i*nNt + j)*M*Nt, the last block at the Nt pitch too. The device reads and writes
 * them through the row-major form (gemm_params_t.a_row_atoms / c_row_atoms), so the
 * values are the cube path's.
 *
 * Crm needs a plan with one K tile (ROCKET_E_SHAPE otherwise). Its contract with the CPU
 * cache: Crm holds no dirty line at entry (the caller's last write to it was followed by
 * rocket_bo_fini), and on success it is synced for the CPU over the live bytes. Arm must
 * have been passed to rocket_bo_fini after the CPU last wrote it. Neither BO is synced
 * otherwise. The device cost is C's row pitch: free to a 4 KiB row, 1.4-1.6x the cube
 * program's at 16 KiB [HW sweep, tests/rowmajor_tile_probe]; a blocked C's pitch is one
 * tile's width, so it costs nothing at any N. Not thread-safe, as the context. Returns 0
 * or a negative rocket_status. */
int rocket_mm_batch_run_rows(rocket_mm_batch *b, int M, int K, int N, int nbatch,
                             const _Float16 *const *A, const rocket_bo *Arm,
                             const _Float16 *const *B,
                             _Float16 *const *C, rocket_bo *Crm, int c_block);

#endif /* ROCKET_MATMUL_INTERNAL_H */
