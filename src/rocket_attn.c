// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * rocket_attn.c — multi-head self-attention on the NPU, composed from the validated matmul and
 * a row softmax (host by default, the on-NPU softmax on request). See rocket_attn.h for the math
 * and the NPU/host work split.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#define FA_NEON 1      /* the fused softmax's NEON loops (vcvtmq / vfmaq are A64 forms) */
#endif

#include "rocket_attn.h"
#include "rocket_attn_internal.h"
#include "rocket_npu.h"       /* rocket_open / rocket_close (the mt worker fds)  */
#include "rocket_matmul.h"    /* rocket_matmul_fp16 (C = A·B^T) */
#include "rocket_matmul_internal.h"   /* rocket_mm_batch_run_rows */
#include "rocket_softmax.h"   /* rocket_softmax_fp16 (row-wise) */
#include "rocket_affinity.h"  /* rocket_pin_worker_based (keep mt workers off the A55s) */
#include "rocket_log.h"       /* centralized log channel */

/* ############################################################################
 * PART 1 — Encoder multi-head self-attention (q/k/v + on-NPU/host softmax)
 * ##########################################################################*/

/* The encoder MHA path's softmax runs on the HOST by default (ROCKET_ATTN_HOST_SOFTMAX=0 selects
 * the on-NPU softmax). The attention scores are already host-resident after the scores matmul,
 * so a host softmax skips the three NPU jobs the on-NPU softmax submits (exp / row-sum / scale)
 * and their per-call host<->NPU transfers of the [Tp,Tn] score matrix, which dominate it (it is
 * transfer-bound, not exp-bound). At d 384, 6 heads, T 101-1616 the host route makes
 * rocket_mha_self_fp16 1.54-1.83x faster [HW sweep, RK1 at 1028 MHz, SPLL programmed,
 * 2026-11-21]. With SPLL unprogrammed (928 MHz) it measured 1.63-1.78x AND used 0.68-0.69x the
 * process CPU time (user+sys), because the transfers' system time outweighs the host exp
 * [HW sweep, RK1, 2026-11-20]. It is also exact in the deep tail, where the on-NPU EXP table
 * reads 0 for scores 10+ below the row max (rocket_softmax.h). A fully on-NPU RESIDENT
 * softmax (scores kept in a BO, on-NPU row-max) would remove the transfers; it does not
 * exist. */
static _Atomic int g_attn_host_sm = -1;

/* ROCKET_ATTN_HOST_SOFTMAX reads the same on every attention path: a nonzero value runs the
 * softmax on the host and 0 runs it on the NPU. Unset, every path runs it on the host. */
static int attn_host_softmax_env(int dflt)
{
    const char *e = getenv("ROCKET_ATTN_HOST_SOFTMAX");
    return e && *e ? (atoi(e) != 0) : dflt;
}
/* One row of rkt_host_softmax_rows without the vector exponential. */
static void host_softmax_row_scalar(int N, const _Float16 *xp, _Float16 *op)
{
    float mx = -INFINITY; for (int n=0;n<N;n++){ float v=(float)xp[n]; if (v>mx) mx=v; }
    float s = 0.f; for (int n=0;n<N;n++){ float e=expf((float)xp[n]-mx); op[n]=(_Float16)e; s+=e; }
    float inv = s>0.f ? 1.f/s : 0.f; for (int n=0;n<N;n++) op[n]=(_Float16)((float)op[n]*inv);
}

/* ############################################################################
 * ROCKET_FA_PROFILE — where the flash-attention head range's time goes
 * ##########################################################################*/
/* The frontend's own bracket around rocket_flash_attn_fp16* is a CRITICAL-PATH
 * interval: the handler runs on the dispatch thread while the caller's scheduler
 * waits, so that bracket is wall. It cannot say what is INSIDE it, and the answer
 * decides whether a host-side lever (a vectorised exp, say) has anything to buy.
 * ROCKET_FA_PROFILE=1 splits one head range into six buckets and prints one
 * summary line at exit.
 *
 * HOW TO READ IT, AND HOW NOT TO. The buckets are clock_gettime intervals taken on
 * WORKER threads, and a range runs on each of the caller's worker fds at once, so
 * THE SUMS ARE NOT A SHARE OF ANYTHING -- they are a sum over concurrent threads
 * and exceed the wall by roughly the worker count. What is comparable to the
 * caller's bracket is `max-range`, the largest single range total, because the
 * dispatch thread waits for the slowest worker. So the usable quantity is a RATIO
 * inside one range -- softmax / max-range, say -- applied to the wall the caller
 * measured. Never add a bucket to a wall, and never quote a bucket as a percentage
 * of one.
 *
 * TWO lines are printed and the SECOND is the one to divide. The first carries the
 * bucket sums; the second carries the max range's OWN buckets, which is what the
 * ratio above actually asks for. Dividing a summed bucket by a summed total answers
 * a different question -- it weights every range equally and assumes descheduling
 * inflated each bucket alike -- so it is a cross-check on the second line, not a
 * substitute for it. Where they disagree, the max-range line is the claim.
 *
 * A bucket also counts time the thread spent descheduled: at the default five
 * workers on four A76s two workers already share a core, and the frontend's own
 * threads are on those cores too. That makes every bucket an upper bound on its
 * term, which is enough to CLOSE a lever and not enough to size one. */
static _Atomic int g_fa_prof = -1;
static int fa_prof_on(void) {
    if (g_fa_prof < 0) g_fa_prof = getenv("ROCKET_FA_PROFILE") != NULL;
    return g_fa_prof;
}
typedef struct { double gather, qk, mask, softmax, av, scatter; } fa_prof;
static double fa_now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
/* p != NULL only when the knob is set, so an unprofiled build reads one pointer. */
#define FA_T0(p) ((p) ? fa_now_ms() : 0.0)
#define FA_ACC(p, field, t0) do { if (p) (p)->field += fa_now_ms() - (t0); } while (0)

static pthread_mutex_t g_fa_prof_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { fa_prof sum; fa_prof max; double max_range; long ranges; } g_fa_prof_acc;
static int g_fa_prof_armed = 0;
static void fa_prof_dump(void) {
    const fa_prof *a = &g_fa_prof_acc.sum;
    const double dev  = a->qk + a->av;
    const double host = a->gather + a->mask + a->softmax + a->scatter;
    const fa_prof *x = &g_fa_prof_acc.max;
    ROCKET_LOGI("ROCKET FA profile total(ms): gather=%.0f qk=%.0f mask=%.0f softmax=%.0f "
                "av=%.0f scatter=%.0f  device=%.0f host=%.0f  max-range=%.0f  over %ld ranges "
                "(worker-thread intervals summed over CONCURRENT workers: read ratios within "
                "max-range, never as a share of the wall)\n",
                a->gather, a->qk, a->mask, a->softmax, a->av, a->scatter, dev, host,
                g_fa_prof_acc.max_range, g_fa_prof_acc.ranges);
    /* The max range's own buckets. This is the line to divide: every term here was
     * measured on ONE thread over ONE interval, so a share of max-range is a share of a
     * real interval, and the dispatch thread waited for exactly this range. */
    ROCKET_LOGI("ROCKET FA profile max-range(ms): gather=%.1f qk=%.1f mask=%.1f softmax=%.1f "
                "av=%.1f scatter=%.1f  total=%.1f\n",
                x->gather, x->qk, x->mask, x->softmax, x->av, x->scatter,
                g_fa_prof_acc.max_range);
}
static void fa_prof_merge(const fa_prof *p) {
    if (!p) return;
    const double tot = p->gather + p->qk + p->mask + p->softmax + p->av + p->scatter;
    pthread_mutex_lock(&g_fa_prof_mu);
    if (!g_fa_prof_armed) { atexit(fa_prof_dump); g_fa_prof_armed = 1; }
    g_fa_prof_acc.sum.gather  += p->gather;
    g_fa_prof_acc.sum.qk      += p->qk;
    g_fa_prof_acc.sum.mask    += p->mask;
    g_fa_prof_acc.sum.softmax += p->softmax;
    g_fa_prof_acc.sum.av      += p->av;
    g_fa_prof_acc.sum.scatter += p->scatter;
    /* Keep the max range's OWN buckets, not just its total: the ratio this instrument
     * exists to produce is a bucket's share INSIDE one range, and the sums are over
     * concurrent workers, so sum/sum answers a different question when the buckets are
     * unevenly inflated by descheduling. Both are printed; they should agree. */
    if (tot > g_fa_prof_acc.max_range) { g_fa_prof_acc.max_range = tot; g_fa_prof_acc.max = *p; }
    g_fa_prof_acc.ranges++;
    pthread_mutex_unlock(&g_fa_prof_mu);
}

/* ---- CPU fp64 reference (the golden oracle) ----------------------------------- */
void rocket_mha_self_ref_fp16(int T, int d, int n_head, const _Float16 *x,
                              const _Float16 *Wq, const _Float16 *bq,
                              const _Float16 *Wk, const _Float16 *bk,
                              const _Float16 *Wv, const _Float16 *bv,
                              const _Float16 *Wo, const _Float16 *bo, _Float16 *out)
{
    const int dh = d / n_head;
    const double scale = 1.0 / sqrt((double)dh);
    /* ONE allocation, and checked. This is the golden oracle, but it is also the fd < 0
     * host fallback, so it runs in production; five unchecked mallocs meant an OOM read
     * through NULL. The signature is void, so a failure has nowhere to go but a zeroed
     * output and a loud log. */
    const size_t td = (size_t)T * d;
    double *pool = malloc((4 * td + (size_t)T) * sizeof(double));
    if (!pool) {
        ROCKET_LOGE("rocket_mha_self_ref_fp16: no memory for the T=%d d=%d fp64 "
                    "workspace; returning a ZEROED output\n", T, d);
        memset(out, 0, td * sizeof(_Float16));
        return;
    }
    double *q = pool, *k = q + td, *v = k + td, *ctx = v + td, *sc = ctx + td;
    /* projections q/k/v = x·W^T + b */
    for (int t = 0; t < T; t++) for (int o = 0; o < d; o++) {
        double aq=0, ak=0, av=0; const _Float16 *xr = x + (size_t)t*d;
        const _Float16 *wq=Wq+(size_t)o*d,*wk=Wk+(size_t)o*d,*wv=Wv+(size_t)o*d;
        for (int i = 0; i < d; i++) { double xi=(double)xr[i]; aq+=xi*(double)wq[i]; ak+=xi*(double)wk[i]; av+=xi*(double)wv[i]; }
        q[(size_t)t*d+o]=aq+(bq?(double)bq[o]:0); k[(size_t)t*d+o]=ak+(bk?(double)bk[o]:0); v[(size_t)t*d+o]=av+(bv?(double)bv[o]:0);
    }
    for (int h = 0; h < n_head; h++) {
        int off = h*dh;
        for (int i = 0; i < T; i++) {
            double mx = -INFINITY;
            for (int j = 0; j < T; j++) {
                double s = 0; for (int c = 0; c < dh; c++) s += q[(size_t)i*d+off+c]*k[(size_t)j*d+off+c];
                s *= scale; sc[j] = s; if (s > mx) mx = s;
            }
            double sum = 0; for (int j = 0; j < T; j++){ sc[j]=exp(sc[j]-mx); sum+=sc[j]; }
            for (int c = 0; c < dh; c++) {
                double a = 0; for (int j = 0; j < T; j++) a += sc[j]*v[(size_t)j*d+off+c];
                ctx[(size_t)i*d+off+c] = a/sum;
            }
        }
    }
    /* out = ctx·Wo^T + bo */
    for (int t = 0; t < T; t++) for (int o = 0; o < d; o++) {
        double a=0; const double *cr = ctx+(size_t)t*d; const _Float16 *wo=Wo+(size_t)o*d;
        for (int i = 0; i < d; i++) a += cr[i]*(double)wo[i];
        out[(size_t)t*d+o] = (_Float16)(a + (bo?(double)bo[o]:0));
    }
    free(pool);
}

/* add bias b[N] (broadcast over the M rows) into C[M*N], in place, on the host (O(MN) glue). */
static void add_bias(_Float16 *C, const _Float16 *b, int M, int N)
{
    if (!b) return;
    for (int m = 0; m < M; m++) { _Float16 *r = C+(size_t)m*N; for (int n=0;n<N;n++) r[n]=(_Float16)((float)r[n]+(float)b[n]); }
}

int rocket_mha_self_fp16(int fd, int T, int d, int n_head, const _Float16 *x,
                         const _Float16 *Wq, const _Float16 *bq,
                         const _Float16 *Wk, const _Float16 *bk,
                         const _Float16 *Wv, const _Float16 *bv,
                         const _Float16 *Wo, const _Float16 *bo, _Float16 *out)
{
    if (T < 1 || d < 1 || n_head < 1 || d % n_head) return ROCKET_E_SHAPE;
    if (fd < 0) { rocket_mha_self_ref_fp16(T,d,n_head,x,Wq,bq,Wk,bk,Wv,bv,Wo,bo,out); return 0; }

    const int dh = d / n_head;
    const int Tp = (T + 3) & ~3;                 /* matmul M%4 (query rows)            */
    const int Tn = (T + 31) & ~31;               /* matmul N/K align (key count)       */
    const float scale = 1.f / sqrtf((float)dh);
    int rc = ROCKET_E_NOMEM;

    _Float16 *xp = NULL, *q=NULL,*k=NULL,*v=NULL,*ctx=NULL;
    _Float16 *qh=NULL,*kh=NULL,*vhT=NULL,*sc=NULL,*P=NULL;

    /* zero-pad x rows to Tp (pad rows -> garbage q/k/v rows, never read into the output) */
    xp = calloc((size_t)Tp*d, sizeof(_Float16));
    q  = malloc((size_t)Tp*d*sizeof(_Float16));
    k  = malloc((size_t)Tp*d*sizeof(_Float16));
    v  = malloc((size_t)Tp*d*sizeof(_Float16));
    ctx= calloc((size_t)Tp*d, sizeof(_Float16));
    qh = calloc((size_t)Tp*dh, sizeof(_Float16));   /* zero pad rows T..Tp (copied wholesale below) */
    kh = calloc((size_t)Tn*dh, sizeof(_Float16));   /* keys padded to Tn rows (zero pad) */
    vhT= calloc((size_t)dh*Tn, sizeof(_Float16));   /* v^T padded to Tn cols (zero pad)  */
    sc = malloc((size_t)Tp*Tn*sizeof(_Float16));
    P  = malloc((size_t)Tp*Tn*sizeof(_Float16));
    if (!xp||!q||!k||!v||!ctx||!qh||!kh||!vhT||!sc||!P) goto out;
    memcpy(xp, x, (size_t)T*d*sizeof(_Float16));

    /* 1. q/k/v = x·W^T (+bias). M=Tp, K=d, N=d. */
    if ((rc = rocket_matmul_fp16(fd, Tp, d, d, xp, Wq, q)) != 0) goto out;
    if ((rc = rocket_matmul_fp16(fd, Tp, d, d, xp, Wk, k)) != 0) goto out;
    if ((rc = rocket_matmul_fp16(fd, Tp, d, d, xp, Wv, v)) != 0) goto out;
    add_bias(q, bq, T, d); add_bias(k, bk, T, d); add_bias(v, bv, T, d);

    /* 2. per head: scores = scale·(q_h·k_h^T) -> softmax -> ctx_h = P·v_h.
     *    The key count T is padded to Tn (matmul N/K alignment); the pad key columns get a
     *    score of 0 from the zero keys, which we MASK to a large negative before softmax so
     *    they contribute ~0 (exp underflow) — and the zero pad v rows add nothing to ctx. */
    if (g_attn_host_sm < 0) g_attn_host_sm = attn_host_softmax_env(1);
    for (int h = 0; h < n_head; h++) {
        int off = h*dh;
        for (int t = 0; t < Tp; t++) memcpy(qh+(size_t)t*dh, q+(size_t)t*d+off, dh*sizeof(_Float16));
        for (int t = 0; t < T;  t++) memcpy(kh+(size_t)t*dh, k+(size_t)t*d+off, dh*sizeof(_Float16));
        /* v_h^T [dh,Tn] so the ctx matmul C=P·(v_h^T)^T = P·v_h (pad key cols stay 0) */
        for (int t = 0; t < T; t++) for (int c = 0; c < dh; c++)
            vhT[(size_t)c*Tn+t] = v[(size_t)t*d+off+c];

        /* scores[Tp,Tn] = qh·kh^T  (M=Tp,K=dh,N=Tn) */
        if ((rc = rocket_matmul_fp16(fd, Tp, dh, Tn, qh, kh, sc)) != 0) goto out;
        for (int i = 0; i < Tp; i++) {
            _Float16 *row = sc + (size_t)i*Tn;
            for (int j = 0; j < T;  j++) row[j] = (_Float16)((float)row[j]*scale);
            for (int j = T; j < Tn; j++) row[j] = (_Float16)(-30000.f);  /* mask pad keys */
        }

        /* P = softmax(scores) row-wise over the Tn columns; pad columns -> ~0. On the host by
         * default; the on-NPU softmax when ROCKET_ATTN_HOST_SOFTMAX=0 (it is transfer-bound). */
        if (g_attn_host_sm) rkt_host_softmax_rows(Tp, Tn, sc, P);
        else if ((rc = rocket_softmax_fp16(fd, Tp, Tn, sc, P)) != 0) goto out;

        /* ctx_h[Tp,dh] = P·v_h  (M=Tp,K=Tn,N=dh) -> scatter into ctx columns [off,off+dh) */
        if ((rc = rocket_matmul_fp16(fd, Tp, Tn, dh, P, vhT, qh)) != 0) goto out;  /* reuse qh */
        for (int t = 0; t < T; t++) memcpy(ctx+(size_t)t*d+off, qh+(size_t)t*dh, dh*sizeof(_Float16));
    }

    /* 3. out = ctx·Wo^T (+bo).  M=Tp,K=d,N=d; take the first T rows. */
    if ((rc = rocket_matmul_fp16(fd, Tp, d, d, ctx, Wo, q)) != 0) goto out;   /* reuse q as out buf */
    add_bias(q, bo, T, d);
    memcpy(out, q, (size_t)T*d*sizeof(_Float16));
    rc = 0;

out:
    free(P);free(sc);free(vhT);free(kh);free(qh);free(ctx);free(v);free(k);free(q);free(xp);
    return rc;
}

/* ############################################################################
 * PART 2 — Masked GQA (flash) attention: reference, knobs, scratch
 * ##########################################################################*/

/* ---- masked grouped-query (flash) attention -------------------------------------
 * Decoder attention given already-projected Q/K/V + an additive mask. See rocket_attn.h
 * for the layouts and math. Score = softcap·tanh(scale·QKᵀ/softcap) + mask (softcap==0
 * skips the tanh). The pre-softmax masked score clamps at -30000 so a masked / pad key
 * underflows to ~0 in fp16. */
static float fa_score(float qk, float scale, float softcap, float m)
{
    float s = qk * scale;
    if (softcap != 0.0f) s = softcap * tanhf(s / softcap);
    s += m;
    return s < -30000.0f ? -30000.0f : s;
}

void rocket_flash_attn_ref_fp16(int n_tokens, int n_kv, int head_dim, int dv,
                                int n_head, int n_kv_heads, float scale, float softcap,
                                const _Float16 *Q, const _Float16 *K, const _Float16 *V,
                                const _Float16 *mask, _Float16 *out)
{
    const int gqa = n_head / n_kv_heads;
    double *sc = malloc((size_t)n_kv * sizeof(double));
    if (!sc) return;
    for (int h = 0; h < n_head; h++) {
        const int hk = h / gqa;
        const _Float16 *Qh = Q + (size_t)h  * n_tokens * head_dim;   /* [n_tokens,head_dim] (dk) */
        const _Float16 *Kh = K + (size_t)hk * n_kv     * head_dim;   /* [n_kv,head_dim]     (dk) */
        const _Float16 *Vh = V + (size_t)hk * dv       * n_kv;       /* [dv,n_kv]               */
        _Float16       *Oh = out + (size_t)h * n_tokens * dv;
        for (int t = 0; t < n_tokens; t++) {
            const _Float16 *qr = Qh + (size_t)t * head_dim;
            const _Float16 *mr = mask ? mask + (size_t)t * n_kv : NULL;
            double mx = -INFINITY;
            for (int j = 0; j < n_kv; j++) {
                double qk = 0; const _Float16 *kr = Kh + (size_t)j * head_dim;
                for (int c = 0; c < head_dim; c++) qk += (double)qr[c] * (double)kr[c];
                double s = fa_score((float)qk, scale, softcap, mr ? (float)mr[j] : 0.0f);
                sc[j] = s; if (s > mx) mx = s;
            }
            double sum = 0; for (int j = 0; j < n_kv; j++) { sc[j] = exp(sc[j] - mx); sum += sc[j]; }
            const double inv = sum > 0 ? 1.0 / sum : 0.0;
            for (int c = 0; c < dv; c++) {
                double a = 0; for (int j = 0; j < n_kv; j++) a += sc[j] * (double)Vh[(size_t)c * n_kv + j];
                Oh[(size_t)t * dv + c] = (_Float16)(a * inv);
            }
        }
    }
    free(sc);
}

/* Flash-attn softmax placement. As on the encoder MHA path (g_attn_host_sm), the default is the
 * host. The FA primitive ALWAYS brings the scores to the host for the mandatory additive
 * mask + scale + soft-cap, so the on-NPU softmax is a pure round-trip here (upload scores, 3
 * submits, download P, then re-upload P for the AV matmul) — measured ~5-10% slower than a
 * host pass, the gap growing with n_kv. So the FA default is HOST softmax;
 * ROCKET_ATTN_HOST_SOFTMAX=0 forces the on-NPU path for comparison. */
static int fa_host_softmax(void)
{
    static _Atomic int v = -1;
    if (v < 0) v = attn_host_softmax_env(1);
    return v;
}

/* Per-worker QK/AV submit chaining (ROCKET_FA_CHAIN, default ON). A worker's per-head
 * QK matmuls all share one (Tp,dh,Kn) shape (and its AV matmuls one (Tp,Kn,dh)), so each
 * set batches into a SINGLE NPU job via the worker's resident rocket_mm_batch context —
 * one submit + one fence wait for the whole head range instead of one per head, and
 * (with ROCKET_BATCH_SUBMIT=1 + the kernel half) one completion IRQ instead of one per
 * head. This attacks the small-GEMM dispatch floor that makes short/mid-context FA-NPU
 * lose to CPU: per-head attention GEMMs are tiny and dispatch-bound, so collapsing the
 * per-head submit+wait serialization is the lever. With the persistent batched context
 * (BOs + score scratch held resident, prezeroed once) it nearly doubles the FA-op
 * throughput vs the per-call batch, moving the FA-NPU-vs-CPU prefill crossover from ~6K
 * down to ~2K (parity <=1K) — so it defaults ON. The softmax + additive mask sit BETWEEN
 * the batched QK and AV jobs (not inside a chained QK->softmax->AV), so this is compatible
 * with the host-softmax default — it never forces the softmax back on-NPU. Bit-identical
 * to the per-head path; ROCKET_FA_CHAIN=0 forces the per-head path back for comparison. */
static int fa_chain(void)
{
    static _Atomic int v = -1;
    if (v < 0) { const char *e = getenv("ROCKET_FA_CHAIN"); v = e && *e ? atoi(e) : 1; }
    return v;
}

/* Max score-matrix elements (Tp*Kn padded) per chained head group. Bounds the batched group
 * scratch (G heads' sc/P/k/v tiles held at once): Gmax = budget / (Tp*Kn), capped at the heads
 * in the worker's range, so the scratch stays bounded as context grows (the group shrinks
 * toward 1 at long context).
 *
 * Collapsing the per-head QK/AV submits PAYS at long context, contrary to an earlier guess that
 * each head's GEMM already fills a submit batch there: on this dispatch-bound NPU, batching a
 * worker's whole head range into one QK + one AV job (vs one submit+fence per head) measured
 * 1.10x at 4K, 1.47x at 8K, 1.32x at 16K, 1.16x at 32K at a 512-token ubatch [HW sweep
 * 2026-06-29], with no short-context change (already batched at <=2K). So the default is 32M
 * elems (not 4M): it batches a worker's ~3-head range up to ~20K context, bounding the batched
 * score scratch to ~150-200 MB/worker. Above that (or at a 2048-token ubatch, where each head's
 * score alone exceeds the budget and the win shrinks to ~1.05x anyway) it falls back to per-head
 * — raise ROCKET_FA_CHAIN_ELEMS (e.g. 64M) to chain further, at a higher resident-scratch cost. */
static long fa_chain_elems(void)
{
    static _Atomic long v = -1;
    if (v < 0) { const char *e = getenv("ROCKET_FA_CHAIN_ELEMS"); v = e && *e ? atol(e) : (32L << 20); if (v < 1) v = 1; }
    return v;
}

/* Row handoff (ROCKET_FA_ROWMAJOR, default ON). On the chained path with the fused host
 * softmax, QK writes the scores as rows into a resident BO a worker, the softmax writes P as
 * plain [Tp][Kn] rows, and AV reads its K slices of P as rows (rocket_mm_batch_run_rows).
 * That drops the scores' de-tile out of the cube and P's pack back into one, two host passes
 * over the score matrix, for one sync each way; the values are the cube path's, so the
 * output's bits are too. The device writes a row-major C at no cost to a 4 KiB row and at a
 * growing one past it (1.12-1.25x the cube program's at 8 KiB) [HW sweep,
 * tests/rowmajor_tile_probe], so while a row of scores, Kn*2 bytes, is at most
 * ROCKET_FA_RM_MAX_ROW (default 4096: 2048 keys) QK writes plain rows and the softmax
 * rewrites them as P in place; past it QK writes each of its N tiles as its own block of
 * rows, at the tile's width, and the softmax reads a row across the blocks into a second
 * BO. ROCKET_FA_ROWMAJOR=0 keeps the cube handoff, for an A/B. */
static int fa_rowmajor(void)
{
    static _Atomic int v = -1;
    if (v < 0) { const char *e = getenv("ROCKET_FA_ROWMAJOR"); v = e && *e ? atoi(e) : 1; }
    return v;
}

static long fa_rm_max_row(void)
{
    static _Atomic long v = -1;
    if (v < 0) { const char *e = getenv("ROCKET_FA_RM_MAX_ROW"); v = e && *e ? atol(e) : 4096; }
    return v;
}

/* Online/tiled long-context flash attention (ROCKET_FA_TILE_KV). The materialized path
 * computes scores over the FULL key axis in one QK matmul, holding the [Tp,Kn] score matrix
 * (32 MB/head at 32K) host-side for the mask+softmax — so the score traffic streams to DRAM
 * and back (NPU write -> host mask read -> host softmax write -> NPU AV read) and grows with
 * n_kv. The tiled path walks the key axis in blocks of width Kbp, carrying the FlashAttention-2
 * running softmax state (max m[Tp], denom l[Tp], unnormalized output acc[Tp,dh], all fp32), so
 * the working score tile is only [Tp,Kbp] and stays cache-resident across that read/modify/read
 * cycle, and the resident scratch is bounded (no 32-64 MB/worker score allocation). The total
 * MACs and the host exp/row-reduce work are unchanged; the win is cache locality + a flat
 * memory footprint at long context, traded against more (smaller) per-tile NPU submits.
 *
 * fa_tile_kv_width(Kn) returns the padded tile width (a multiple of 32 = the sc/kh/vh/P tile
 * buffer width) when the tiled path should engage, else 0 (use the materialized path). It
 * engages only above ROCKET_FA_TILE_MIN_KV (short/mid context keeps the materialized+chained
 * path, where the small-GEMM dispatch floor — not the score matrix — dominates) and when the
 * tile is a real subdivision (>1 tile). Both fa_scratch_ensure (buffer sizing) and
 * fa_heads_range (dispatch) call it with the SAME padded Kn so they always agree. Read fresh
 * each call (per heads_range, cheap) so a gate/sweep can toggle the knobs mid-process. */
#define ROCKET_FA_TILE_KV_DEFAULT     0      /* 0 = disabled (opt-in until the crossover is set) */
#define ROCKET_FA_TILE_MIN_KV_DEFAULT 8192   /* engage only above this padded key count          */
static int fa_tile_kv_width(int kv_padded)
{
    const char *ek = getenv("ROCKET_FA_TILE_KV");
    int kb = ek && *ek ? atoi(ek) : ROCKET_FA_TILE_KV_DEFAULT;
    if (kb <= 0) return 0;
    const char *em = getenv("ROCKET_FA_TILE_MIN_KV");
    int min_kv = em && *em ? atoi(em) : ROCKET_FA_TILE_MIN_KV_DEFAULT;
    if (kv_padded <= min_kv) return 0;
    int kbp = (kb + 31) & ~31;
    if (kbp < 32) kbp = 32;
    if (kbp >= kv_padded) return 0;          /* one tile == full: no subdivision, no benefit */
    return kbp;
}

/* Per-worker host scratch for one head range: the padded matmul tiles + the score/prob
 * matrices. Sized by (Tp,Kn,dh); GROW-ONLY (reallocated up, never shrunk) so a persistent
 * context reuses one allocation across calls instead of mallocing — and at long context the
 * sc/P score matrices (8-16 MB) cross glibc's mmap threshold, so a per-call malloc/free would
 * mmap+fault+munmap every layer. The per-head loop memset-zeros qh/kh/vh before filling, so
 * the buffers need no zero-init on (re)alloc; sc/P are fully written before use. */
typedef struct {
    _Float16 *qh, *kh, *vh, *sc, *P, *ctx;
    size_t c_qh, c_kh, c_vh, c_sc, c_P, c_ctx;   /* allocated element counts */

    /* Chained-batch (ROCKET_FA_CHAIN) group scratch: the host gather buffers for a
     * group of up to Gmax heads (the per-head buffers above hold one head), grown to
     * the largest (Gmax,Tp,Kn,dh) seen, plus the matmul operand-pointer arrays. Held
     * resident so the chained path stops mallocing the 8-16 MB score matrices per call
     * — the same per-call-malloc cost the per-head path avoided. */
    _Float16 *bqh, *bkh, *bsc, *bP, *bvh, *bcx;
    size_t c_bqh, c_bkh, c_bsc, c_bP, c_bvh, c_bcx;
    const _Float16 **pA, **pB;
    _Float16 **pC;
    size_t c_ptr;                                /* allocated pointer-array length     */

    /* Per-worker persistent batched-matmul contexts: one per op (QK and AV alternate, so
     * a shared context would re-zero every op) AND per size class of Tp x Kn. A context
     * grows its BOs to the largest shape it has seen, clears the whole BO on a layout
     * change, and syncs the whole BO around every pack; one context per op therefore made
     * every short call after a long one pay for the long one's buffers (+54% on a
     * 58-token encoder batch after a 726-token call, on a kernel without ranged sync).
     * A class spans 4x in Tp x Kn, so a call pays for at most 4x its own size. Created on
     * first use of a class; bfd < 0 on the stateless / single-fd paths, where the chained
     * matmul allocates its BOs per call. */
#define FA_BCLS 8
    rocket_mm_batch *qk[FA_BCLS], *av[FA_BCLS];
    /* The row handoff's BOs (fa_rowmajor), one per size class as the contexts are: Gmax
     * heads' scores, and Gmax heads' P where the scores are blocked (with plain rows P
     * overwrites the scores). Allocated on bfd on first use. */
    rocket_bo rows[FA_BCLS], prows[FA_BCLS];
    int bfd;

    /* Online/tiled (long-context) running-softmax accumulators, all fp32 for stability:
     * running max fm[Tp], running denom fl[Tp], unnormalized output facc[Tp*dh]. Small
     * (<=Tp*(dh+2) floats), so grown unconditionally; the materialized path leaves them
     * unread. When the tiled path engages, qh/kh/vh/sc/P/ctx above are sized to ONE key
     * tile [.,Kbp] rather than the full [.,Kn]. */
    float  *fm, *fl, *facc;
    size_t  c_fm, c_fl, c_facc;
} fa_scratch;

static int fa_grow(_Float16 **buf, size_t *cap, size_t need)
{
    if (*cap >= need) return 0;
    _Float16 *n = realloc(*buf, need * sizeof(_Float16));
    if (!n) return ROCKET_E_SHAPE;
    *buf = n; *cap = need;
    return 0;
}

static int fa_grow_f(float **buf, size_t *cap, size_t need)
{
    if (*cap >= need) return 0;
    float *n = realloc(*buf, need * sizeof(float));
    if (!n) return ROCKET_E_SHAPE;
    *buf = n; *cap = need;
    return 0;
}

/* Ensure the per-worker scratch for shape (Tp,Kn,dh). The score/key/value tiles (sc/P/kh/vh)
 * are sized to the FULL padded key count Kn for the materialized path, or to ONE key tile of
 * width Kbp for the online/tiled path (fa_tile_kv_width>0) — the whole point of tiling is to
 * never hold the [Tp,Kn] score matrix. fa_heads_range makes the matching dispatch from the
 * same fa_tile_kv_width(Kn), so the buffers it uses are always sized for the path it takes. The
 * fp32 running-softmax accumulators are small and grown unconditionally. */
static int fa_scratch_ensure(fa_scratch *s, int Tp, int Kn, int dk, int dv)
{
    /* Tiling assumes a single head dim; disable it for MLA (dk != dv) so the buffer
     * sizing here matches fa_heads_range's path choice (which also forces materialized). */
    const int Kbp = (dk == dv) ? fa_tile_kv_width(Kn) : 0;
    const int sw  = Kbp ? Kbp : Kn;                  /* score/key/value tile column width */
    const size_t qd = (size_t)Tp * dk, vd = (size_t)Tp * dv, tk = (size_t)Tp * sw;
    const size_t kkd = (size_t)sw * dk, vkd = (size_t)sw * dv;   /* kh: [sw,dk]; vh: [dv,sw] */
    return (fa_grow(&s->qh, &s->c_qh, qd) || fa_grow(&s->kh, &s->c_kh, kkd) ||
            fa_grow(&s->vh, &s->c_vh, vkd) || fa_grow(&s->sc, &s->c_sc, tk) ||
            fa_grow(&s->P,  &s->c_P,  tk) || fa_grow(&s->ctx,&s->c_ctx,vd) ||
            fa_grow_f(&s->fm, &s->c_fm, (size_t)Tp) || fa_grow_f(&s->fl, &s->c_fl, (size_t)Tp) ||
            fa_grow_f(&s->facc, &s->c_facc, vd)) ? -1 : 0;
}

/* Grow the chained-batch group buffers + pointer arrays for `Gmax` heads at (Tp,Kn,dh).
 * The gather steps memset their target region before filling and sc/P/cx are fully
 * written, so the buffers need no zero-init on (re)alloc. The score and P matrices are
 * grown only when `scores` is set: the row handoff keeps them in its BO. Returns 0 / -1. */
static int fa_batch_ensure(fa_scratch *s, int Gmax, int Tp, int Kn, int dh, int scores)
{
    const size_t qd = (size_t)Tp * dh, kd = (size_t)Kn * dh, tk = (size_t)Tp * Kn;
    if (fa_grow(&s->bqh, &s->c_bqh, (size_t)Gmax * qd) ||
        fa_grow(&s->bkh, &s->c_bkh, (size_t)Gmax * kd) ||
        (scores && fa_grow(&s->bsc, &s->c_bsc, (size_t)Gmax * tk)) ||
        (scores && fa_grow(&s->bP,  &s->c_bP,  (size_t)Gmax * tk)) ||
        fa_grow(&s->bvh, &s->c_bvh, (size_t)Gmax * kd) ||
        fa_grow(&s->bcx, &s->c_bcx, (size_t)Gmax * qd))
        return ROCKET_E_SHAPE;
    if (s->c_ptr < (size_t)Gmax) {
        const _Float16 **na = realloc(s->pA, (size_t)Gmax * sizeof(*na));
        const _Float16 **nb = realloc(s->pB, (size_t)Gmax * sizeof(*nb));
        _Float16       **nc = realloc(s->pC, (size_t)Gmax * sizeof(*nc));
        if (na) s->pA = na;
        if (nb) s->pB = nb;
        if (nc) s->pC = nc;
        if (!na || !nb || !nc) return ROCKET_E_SHAPE;
        s->c_ptr = Gmax;
    }
    return 0;
}

/* The size class of Tp x Kn: one per 4x. */
static int fa_bcls(int Tp, int Kn)
{
    int c = 0;
    /* repeat: c counts the quarterings of Tp x Kn above 4096 */
    for (size_t e = (size_t)Tp * Kn; e > 4096 && c < FA_BCLS - 1; e >>= 2) c++;
    return c;
}

/* The worker's batched-matmul context for this op at (Tp,Kn): one per 4x class of Tp x Kn,
 * created on first use. NULL when the worker has none (the per-call paths), or on a create
 * failure, which the caller answers with the per-call chained matmul. */
static rocket_mm_batch *fa_batch_ctx(fa_scratch *s, rocket_mm_batch **set, int Tp, int Kn)
{
    if (s->bfd < 0) return NULL;
    const int c = fa_bcls(Tp, Kn);
    if (!set[c]) set[c] = rocket_mm_batch_create(s->bfd);
    return set[c];
}

/* Grow `bo` to `bytes`; a new BO is synced once both ways, so it enters its first run with
 * no dirty line. Returns 0, or -1 with the BO freed. */
static int fa_rows_grow(int fd, rocket_bo *bo, size_t bytes)
{
    const int g = rocket_bo_ensure32(fd, bo, bytes);
    if (g < 0) return -1;
    if (g > 0 && (rocket_bo_prep(fd, bo, 1, 0) != 0 || rocket_bo_fini(fd, bo) != 0)) {
        rocket_bo_free(fd, bo);
        return -1;
    }
    return 0;
}

/* The row handoff's BOs for `G` heads at (Tp,Kn): 0 with *S (the scores), *Pb (P, the same
 * BO for plain rows) and *seg (the keys a block of scores holds: Kn for plain rows, QK's N
 * tile for blocked), or -1 when the handoff does not apply here: the knob is off, QK plans
 * more than one K tile (a row-major C takes each element from one tile), or a BO cannot be
 * had, all of which leave the cube handoff. */
static int fa_rows_bos(fa_scratch *s, int Tp, int dh, int Kn, int G,
                       rocket_bo **S, rocket_bo **Pb, int *seg)
{
    if (s->bfd < 0 || !fa_rowmajor()) return -1;
    int Mt, Kt, Nt;
    if (rocket_matmul_plan(Tp, dh, Kn, &Mt, &Kt, &Nt) < 0 || Kt < dh) return -1;
    const int nNt = (Kn + Nt - 1) / Nt;
    const int blocked = (long)Kn * 2 > fa_rm_max_row() && nNt > 1;
    const int c = fa_bcls(Tp, Kn);
    const size_t p_bytes = (size_t)G * Tp * Kn * sizeof(_Float16);
    if (fa_rows_grow(s->bfd, &s->rows[c],
                     blocked ? (size_t)G * Tp * nNt * Nt * sizeof(_Float16) : p_bytes))
        return -1;
    if (blocked && fa_rows_grow(s->bfd, &s->prows[c], p_bytes)) return -1;
    *S = &s->rows[c];
    *Pb = blocked ? &s->prows[c] : &s->rows[c];
    *seg = blocked ? Nt : Kn;
    return 0;
}

static void fa_scratch_free(fa_scratch *s)
{
    for (int c = 0; c < FA_BCLS; c++) { rocket_mm_batch_free(s->qk[c]); rocket_mm_batch_free(s->av[c]); }
    if (s->bfd >= 0)
        for (int c = 0; c < FA_BCLS; c++) {
            rocket_bo_free(s->bfd, &s->rows[c]);
            rocket_bo_free(s->bfd, &s->prows[c]);
        }
    free(s->qh); free(s->kh); free(s->vh); free(s->sc); free(s->P); free(s->ctx);
    free(s->bqh); free(s->bkh); free(s->bsc); free(s->bP); free(s->bvh); free(s->bcx);
    free(s->pA); free(s->pB); free(s->pC);
    free(s->fm); free(s->fl); free(s->facc);
    memset(s, 0, sizeof *s);
    s->bfd = -1;
}

/* ############################################################################
 * PART 3 — Per-head host glue + head-range compute (batched / tiled / per-head)
 * ##########################################################################*/

/* ---- per-head host glue (shared by the per-head and the chained-batch paths) ----
 * The gather/mask steps are identical whether a head's QK/AV runs as its own submit
 * or as one item of a chained group; factoring them keeps the two paths byte-for-byte
 * the same on these (the flash_attn gate covers both). */

/* gather head h's query rows into the padded matmul tile qh[Tp,dh] (rows T..Tp zero). */
static void fa_gather_q(_Float16 *qh, const _Float16 *Qh, int n_tokens, int Tp, int dh)
{
    memset(qh, 0, (size_t)Tp * dh * sizeof(_Float16));
    for (int t = 0; t < n_tokens; t++)
        memcpy(qh + (size_t)t * dh, Qh + (size_t)t * dh, dh * sizeof(_Float16));
}

/* gather head hk's key rows into kh[Kn,dh] (the QK B-operand; rows n_kv..Kn zero). */
static void fa_gather_k(_Float16 *kh, const _Float16 *Kh, int n_kv, int Kn, int dh)
{
    memset(kh, 0, (size_t)Kn * dh * sizeof(_Float16));
    for (int j = 0; j < n_kv; j++)
        memcpy(kh + (size_t)j * dh, Kh + (size_t)j * dh, dh * sizeof(_Float16));
}

/* gather head hk's values into vh[dh,Kn] = v^T (the AV B-operand; cols n_kv..Kn zero). */
static void fa_gather_v(_Float16 *vh, const _Float16 *Vh, int n_kv, int Kn, int dh)
{
    memset(vh, 0, (size_t)dh * Kn * sizeof(_Float16));
    for (int c = 0; c < dh; c++)
        memcpy(vh + (size_t)c * Kn, Vh + (size_t)c * n_kv, n_kv * sizeof(_Float16));
}

/* scale + soft-cap + additive mask, in place on sc[Tp,Kn]; pad key columns -> -inf. */
/* THE SCORE SURFACE OVERFLOWS. The QK contraction holds its products and their sum wide and
 * the DPU narrows the scores to fp16: a score from 65504 to 65519 is written as +-65504 and
 * one of 65520 or more as +-inf, from a single product or a sum [HW sweep 2026-11-07, RK3588,
 * tests/fp16_mm_product_overflow_probe]. The first ties the keys past the limit and the
 * second turns the row's softmax into NaN, so neither can be trusted. Each host pass over the
 * raw scores therefore reports whether a real key reached the limit (a magnitude of 65504 or
 * more, or a non-finite value), and the head range returns ROCKET_E_RANGE for it: the caller
 * holds the operands at full precision and recomputes. A score of exactly 65504 that did not
 * overflow is reported too, which costs a recompute and never a wrong answer. */
#define FA_SAT 65504.0f

static int fa_mask_scores(_Float16 *sc, const _Float16 *mask, int n_tokens, int n_kv,
                          int Tp, int Kn, float scale, float softcap)
{
    int sat = 0;
    for (int i = 0; i < Tp; i++) {
        _Float16 *row = sc + (size_t)i * Kn;
        const _Float16 *mr = (mask && i < n_tokens) ? mask + (size_t)i * n_kv : NULL;
        for (int j = 0; j < n_kv; j++) {
            const float raw = (float)row[j];
            sat |= !(fabsf(raw) < FA_SAT);
            row[j] = (_Float16)fa_score(raw, scale, softcap, mr ? (float)mr[j] : 0.0f);
        }
        for (int j = n_kv; j < Kn; j++) row[j] = (_Float16)(-30000.0f);
    }
    return sat;
}

/* ---- fused host softmax (ROCKET_FA_FUSED_SOFTMAX, default ON) ------------------------
 * fa_mask_scores + rkt_host_softmax_rows walk a head's [Tp,Kn] scores four times and round twice:
 * the scaled, masked score is stored as fp16, then each exponential is stored as fp16 and read
 * back to normalize. This does one row at a time in fp32 (score, mask, max, exp, sum, scale)
 * and rounds to fp16 once, with a vectorized exp (Cephes range reduction and a degree-6
 * polynomial, ~1 fp32 ulp, far below the fp16 output). A soft-cap keeps the scalar tanhf.
 * The vector types are GCC extensions, so this is NEON on the board and SSE elsewhere. */
typedef float    fa_f4 __attribute__((vector_size(16)));
typedef int32_t  fa_i4 __attribute__((vector_size(16)));
typedef _Float16 fa_h4 __attribute__((vector_size(8)));

static int fa_fused_softmax(void)
{
    static _Atomic int v = -1;
    if (v < 0) { const char *e = getenv("ROCKET_FA_FUSED_SOFTMAX"); v = e && *e ? atoi(e) : 1; }
    return v;
}

static inline fa_f4 fa_sel(fa_i4 m, fa_f4 a, fa_f4 b)   /* m ? a : b, lane-wise */
{
    return (fa_f4)(((fa_i4)a & m) | ((fa_i4)b & ~m));
}

static inline fa_f4 fa_vexp(fa_f4 x)
{
    const fa_f4 hi = { 88.3762626647949f, 88.3762626647949f, 88.3762626647949f, 88.3762626647949f };
    const fa_f4 lo = -hi;
    x = fa_sel(x > hi, hi, x);
    x = fa_sel(x < lo, lo, x);
    fa_f4 fx = x * 1.44269504088896341f + 0.5f;
    fa_i4 n = __builtin_convertvector(fx, fa_i4);            /* truncates toward zero */
    fa_f4 fn = __builtin_convertvector(n, fa_f4);
    n = n + (fa_i4)(fn > fx);                                /* floor: -1 where truncation rounded up */
    fn = __builtin_convertvector(n, fa_f4);
    x = x - fn * 0.693359375f - fn * -2.12194440e-4f;
    fa_f4 z = x * x;
    fa_f4 y = x * 1.9875691500e-4f + 1.3981999507e-3f;
    y = y * x + 8.3334519073e-3f;
    y = y * x + 4.1665795894e-2f;
    y = y * x + 1.6666665459e-1f;
    y = y * x + 5.0000001201e-1f;
    y = y * z + x + 1.0f;
    fa_i4 e = (n + 127) << 23;
    return y * (fa_f4)e;
}

#ifdef FA_NEON
/* fa_vexp for an argument that is never positive, which a score minus its row maximum is: the
 * same operations in the same order, so the same bits, with the lower clamp as one max, no upper
 * clamp, and the floor as one convert toward minus infinity in place of four instructions. */
static inline float32x4_t fa_vexp_nonpos(float32x4_t x)
{
    x = vmaxq_f32(x, vdupq_n_f32(-88.3762626647949f));
    const float32x4_t fx = vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.44269504088896341f));
    const int32x4_t n = vcvtmq_s32_f32(fx);
    const float32x4_t fn = vcvtq_f32_s32(n);
    x = vfmaq_f32(x, fn, vdupq_n_f32(-0.693359375f));
    x = vfmaq_f32(x, fn, vdupq_n_f32(2.12194440e-4f));
    const float32x4_t z = vmulq_f32(x, x);
    float32x4_t y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), x, vdupq_n_f32(1.9875691500e-4f));
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, x);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, x);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, x);
    y = vaddq_f32(vfmaq_f32(x, y, z), vdupq_n_f32(1.0f));
    const int32x4_t e = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(e));
}
#endif

void rkt_host_softmax_rows(int M, int N, const _Float16 *in, _Float16 *out)
{
#ifdef FA_NEON
    float stackbuf[2048];
    float *buf = N <= 2048 ? stackbuf : malloc((size_t)N * sizeof(float));
    if (buf) {
        for (int m = 0; m < M; m++) {
            const _Float16 *xp = in + (size_t)m * N;
            _Float16 *op = out + (size_t)m * N;
            float32x4_t vm = vdupq_n_f32(-INFINITY);
            int n = 0;
            for (; n + 8 <= N; n += 8) {          /* maxnm: a NaN score does not become the max */
                const float16x8_t h = vld1q_f16((const __fp16 *)(xp + n));
                vm = vmaxnmq_f32(vm, vmaxnmq_f32(vcvt_f32_f16(vget_low_f16(h)), vcvt_high_f32_f16(h)));
            }
            float mx = vmaxnmvq_f32(vm);
            for (; n < N; n++) { float v = (float)xp[n]; if (v > mx) mx = v; }
            const float32x4_t vmx = vdupq_n_f32(mx);
            float32x4_t vs = vdupq_n_f32(0.f);
            for (n = 0; n + 16 <= N; n += 16) {
                const float16x8_t h0 = vld1q_f16((const __fp16 *)(xp + n));
                const float16x8_t h1 = vld1q_f16((const __fp16 *)(xp + n + 8));
                const float32x4_t e0 = fa_vexp_nonpos(vsubq_f32(vcvt_f32_f16(vget_low_f16(h0)), vmx));
                const float32x4_t e1 = fa_vexp_nonpos(vsubq_f32(vcvt_high_f32_f16(h0), vmx));
                const float32x4_t e2 = fa_vexp_nonpos(vsubq_f32(vcvt_f32_f16(vget_low_f16(h1)), vmx));
                const float32x4_t e3 = fa_vexp_nonpos(vsubq_f32(vcvt_high_f32_f16(h1), vmx));
                vst1q_f32(buf + n, e0);     vst1q_f32(buf + n + 4, e1);
                vst1q_f32(buf + n + 8, e2); vst1q_f32(buf + n + 12, e3);
                vs = vaddq_f32(vaddq_f32(vaddq_f32(vs, e0), e1), vaddq_f32(e2, e3));
            }
            float s = vaddvq_f32(vs);
            for (; n < N; n++) s += buf[n] = expf((float)xp[n] - mx);
            const float inv = s > 0.f ? 1.f / s : 0.f;
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (n = 0; n + 8 <= N; n += 8)
                vst1q_f16((__fp16 *)(op + n),
                          vcvt_high_f16_f32(vcvt_f16_f32(vmulq_f32(vld1q_f32(buf + n), vinv)),
                                            vmulq_f32(vld1q_f32(buf + n + 4), vinv)));
            for (; n < N; n++) op[n] = (_Float16)(buf[n] * inv);
        }
        if (buf != stackbuf) free(buf);
        return;
    }
#endif
    for (int m = 0; m < M; m++)
        host_softmax_row_scalar(N, in + (size_t)m * N, out + (size_t)m * N);
}

/* Score j of query row i in a head's scores held as blocks of `seg` keys: block b is a
 * [Tp][seg] matrix at element b*Tp*seg (the blocked row handoff; see fa_rows_bos). One block,
 * seg == Kn, is plain [Tp][Kn] rows. A run of four never crosses a block (seg % 16 == 0). */
static inline const _Float16 *fa_score_at(const _Float16 *sc, int Tp, int seg, int i, int j)
{
    return sc + (size_t)(j / seg) * Tp * seg + (size_t)i * seg + j % seg;
}

/* Returns whether a real key's raw score reached the fp16 limit (see FA_SAT). The
 * scores are read as `seg`-key blocks (fa_score_at; seg == Kn for plain rows) and P is
 * written as plain [Tp][Kn] rows; with plain rows, P may be the scores themselves. */
static int fa_softmax_fused(const _Float16 *sc, _Float16 *P, const _Float16 *mask, int n_tokens,
                            int n_kv, int Tp, int Kn, int seg, float scale, float softcap)
{
    float stackbuf[4096];
    float *buf = Kn <= 4096 ? stackbuf : malloc((size_t)Kn * sizeof(float));
    if (!buf) {
        if (seg != Kn) {   /* blocked: lay the rows out in P, then run on P in place */
            for (int i = 0; i < Tp; i++)
                for (int j0 = 0; j0 < Kn; j0 += seg)
                    memcpy(P + (size_t)i * Kn + j0, fa_score_at(sc, Tp, seg, i, j0),
                           (size_t)(Kn - j0 < seg ? Kn - j0 : seg) * sizeof(_Float16));
            sc = P;
        }
        const int s = fa_mask_scores((_Float16 *)sc, mask, n_tokens, n_kv, Tp, Kn, scale, softcap);
        rkt_host_softmax_rows(Tp, Kn, sc, P); return s;
    }
    const fa_f4 floor4 = { -30000.f, -30000.f, -30000.f, -30000.f };
    const fa_f4 sat4   = { FA_SAT, FA_SAT, FA_SAT, FA_SAT };
    const fa_f4 zero4  = { 0.f, 0.f, 0.f, 0.f };
    fa_i4 satv = { 0, 0, 0, 0 };
    int sat = 0;
    const int nv = softcap != 0.0f ? 0 : (n_kv & ~3);
    for (int i = 0; i < Tp; i++) {
        const _Float16 *mr = (mask && i < n_tokens) ? mask + (size_t)i * n_kv : NULL;
        fa_f4 vmax = floor4;
        int j;
        /* One block of keys at a time (one, for plain rows): the maxima are order-free, so
         * the values are the same however the row is split. */
#ifdef FA_NEON
        /* The same values as the generic loop below. The overflow test reads a running
         * maximum of |raw|, which a NaN carries through; a NaN score may then leave a different
         * row maximum, but the call returns ROCKET_E_RANGE and P is not used. */
        {
            float32x4_t amax = vdupq_n_f32(0.f), vm = vdupq_n_f32(-30000.f);
            const float32x4_t fl = vdupq_n_f32(-30000.f);
            for (int j0 = 0; j0 < nv; j0 += seg) {
                const _Float16 *row = fa_score_at(sc, Tp, seg, i, j0) - j0;
                const int je = nv - j0 < seg ? nv : j0 + seg;
                for (j = j0; j < je; j += 4) {
                    const float32x4_t raw = vcvt_f32_f16(vld1_f16((const __fp16 *)(row + j)));
                    amax = vmaxq_f32(amax, vabsq_f32(raw));
                    float32x4_t s = vmulq_n_f32(raw, scale);
                    if (mr) s = vaddq_f32(s, vcvt_f32_f16(vld1_f16((const __fp16 *)(mr + j))));
                    s = vmaxq_f32(s, fl);
                    vst1q_f32(buf + j, s);
                    vm = vmaxq_f32(vm, s);
                }
            }
            satv |= (fa_i4)vreinterpretq_s32_u32(vmvnq_u32(vcltq_f32(amax, vdupq_n_f32(FA_SAT))));
            vst1q_f32((float *)&vmax, vm);
        }
        (void)zero4; (void)sat4;
#else
        for (int j0 = 0; j0 < nv; j0 += seg) {
            const _Float16 *row = fa_score_at(sc, Tp, seg, i, j0) - j0;
            const int je = nv - j0 < seg ? nv : j0 + seg;
            for (j = j0; j < je; j += 4) {
                fa_h4 hq; memcpy(&hq, row + j, sizeof hq);
                const fa_f4 raw = __builtin_convertvector(hq, fa_f4);
                satv |= ~(fa_i4)(fa_sel(raw < zero4, -raw, raw) < sat4);   /* |raw| >= limit, or NaN */
                fa_f4 s = raw * scale;
                if (mr) { fa_h4 hm; memcpy(&hm, mr + j, sizeof hm); s += __builtin_convertvector(hm, fa_f4); }
                s = fa_sel(s < floor4, floor4, s);
                memcpy(buf + j, &s, sizeof s);
                vmax = fa_sel(s > vmax, s, vmax);
            }
        }
#endif
        float mx = vmax[0];
        for (int k = 1; k < 4; k++) if (vmax[k] > mx) mx = vmax[k];
        for (j = nv; j < n_kv; j++) {
            const float raw = (float)*fa_score_at(sc, Tp, seg, i, j);
            sat |= !(fabsf(raw) < FA_SAT);
            float s = fa_score(raw, scale, softcap, mr ? (float)mr[j] : 0.0f);
            buf[j] = s;
            if (s > mx) mx = s;
        }
        for (; j < Kn; j++) buf[j] = -30000.0f;   /* pad keys */
        const fa_f4 m4 = { mx, mx, mx, mx };
        fa_f4 vs = { 0, 0, 0, 0 };
#ifdef FA_NEON
        /* Four exps a step, each its own dependency chain, added into the one sum in the
         * generic loop's order, so the sum's bits are the same. */
        {
            const float32x4_t mn = vdupq_n_f32(mx);
            float32x4_t vsn = vdupq_n_f32(0.f);
            for (j = 0; j < Kn; j += 16) {        /* Kn % 32 == 0 */
                const float32x4_t e0 = fa_vexp_nonpos(vsubq_f32(vld1q_f32(buf + j),      mn));
                const float32x4_t e1 = fa_vexp_nonpos(vsubq_f32(vld1q_f32(buf + j + 4),  mn));
                const float32x4_t e2 = fa_vexp_nonpos(vsubq_f32(vld1q_f32(buf + j + 8),  mn));
                const float32x4_t e3 = fa_vexp_nonpos(vsubq_f32(vld1q_f32(buf + j + 12), mn));
                vst1q_f32(buf + j, e0);     vst1q_f32(buf + j + 4, e1);
                vst1q_f32(buf + j + 8, e2); vst1q_f32(buf + j + 12, e3);
                vsn = vaddq_f32(vsn, e0); vsn = vaddq_f32(vsn, e1);
                vsn = vaddq_f32(vsn, e2); vsn = vaddq_f32(vsn, e3);
            }
            vst1q_f32((float *)&vs, vsn);
        }
        (void)m4;
#else
        for (j = 0; j < Kn; j += 4) {             /* Kn % 32 == 0 */
            fa_f4 s; memcpy(&s, buf + j, sizeof s);
            fa_f4 e = fa_vexp(s - m4);
            memcpy(buf + j, &e, sizeof e);
            vs += e;
        }
#endif
        const float sum = vs[0] + vs[1] + vs[2] + vs[3];
        const float inv = sum > 0.f ? 1.f / sum : 0.f;
        _Float16 *op = P + (size_t)i * Kn;
        for (j = 0; j < Kn; j += 4) {
            fa_f4 e; memcpy(&e, buf + j, sizeof e);
            fa_h4 h = __builtin_convertvector(e * inv, fa_h4);
            memcpy(op + j, &h, sizeof h);
        }
    }
    if (buf != stackbuf) free(buf);
    return sat || satv[0] || satv[1] || satv[2] || satv[3];
}

/* gather kv head hk's value COLUMNS [j0,j0+w) into vh[dh,wp] = v_tile^T (the AV B-operand for
 * one key tile; cols w..wp zero). Vh is [dh,n_kv] with full row stride n_kv. */
static void fa_gather_v_tile(_Float16 *vh, const _Float16 *Vh, int j0, int w, int wp,
                             int dh, int v_stride)
{
    memset(vh, 0, (size_t)dh * wp * sizeof(_Float16));
    for (int c = 0; c < dh; c++)
        memcpy(vh + (size_t)c * wp, Vh + (size_t)c * v_stride + j0, (size_t)w * sizeof(_Float16));
}

/* scale + soft-cap + additive mask for ONE key tile [j0,j0+w) into sc[Tp,wp]; pad columns
 * w..wp -> -inf. mask is the full [n_tokens,n_kv] additive mask (row i, key j0+jj). Returns
 * whether a real key's raw score reached the fp16 limit (see FA_SAT). */
static int fa_mask_scores_tile(_Float16 *sc, const _Float16 *mask, int n_tokens, int n_kv,
                               int j0, int w, int Tp, int wp, float scale, float softcap)
{
    int sat = 0;
    for (int i = 0; i < Tp; i++) {
        _Float16 *row = sc + (size_t)i * wp;
        const _Float16 *mr = (mask && i < n_tokens) ? mask + (size_t)i * n_kv + j0 : NULL;
        for (int jj = 0; jj < w; jj++) {
            const float raw = (float)row[jj];
            sat |= !(fabsf(raw) < FA_SAT);
            row[jj] = (_Float16)fa_score(raw, scale, softcap, mr ? (float)mr[jj] : 0.0f);
        }
        for (int jj = w; jj < wp; jj++) row[jj] = (_Float16)(-30000.0f);
    }
    return sat;
}

/* ---- chained-batch head range (ROCKET_FA_CHAIN=1) -------------------------------
 * Compute heads [h0,h1) on ONE fd like fa_heads_range, but batch the per-head QK
 * matmuls into a SINGLE NPU job (one submit + one fence, one IRQ under the chained
 * kernel) and, after the host softmax, the per-head AV matmuls into a second single
 * job — via rocket_matmul_fp16_batch (all of a worker's QK share one (Tp,dh,Kn), all
 * its AV one (Tp,Kn,dh)). Heads run in groups of <= Gmax (a memory bound; see
 * fa_chain_elems), all group scratch held in one allocation reused across groups.
 * The mask + softmax sit between the two batched jobs, so the host-softmax default is
 * preserved. Bit-identical to fa_heads_range (same gather/mask/softmax/scatter; the
 * batched matmul is bit-identical to per-item rocket_matmul_fp16). Returns 0 / <0. */
static int fa_heads_range_batched(int fd, int n_tokens, int n_kv, int head_dim,
                                  int n_head, int n_kv_heads, float scale, float softcap,
                                  const _Float16 *Q, const _Float16 *K, const _Float16 *V,
                                  const _Float16 *mask, _Float16 *out,
                                  fa_scratch *s, int h0, int h1, int host_sm, int Gmax,
                                  fa_prof *pf)
{
    const int gqa = n_head / n_kv_heads, dh = head_dim;
    const int Tp = (n_tokens + 3) & ~3, Kn = (n_kv + 31) & ~31;
    const size_t qd = (size_t)Tp * dh, kd = (size_t)Kn * dh, tk = (size_t)Tp * Kn;

    /* resident group scratch (Gmax heads), reused across groups AND across calls; pA/pB/
     * pC are refilled for QK then AV (qh,kh->sc ; P,vh->cx). s->qk/s->av are the resident
     * batched-matmul contexts (one per shape) on the persistent path; on the stateless /
     * single-fd path they are NULL and the matmul allocates its BOs per call. */
    /* The row handoff needs both resident contexts and the fused host softmax, which is
     * the one softmax that reads blocked scores and rewrites a row in place. */
    rocket_mm_batch *bqk = fa_batch_ctx(s, s->qk, Tp, Kn), *bav = fa_batch_ctx(s, s->av, Tp, Kn);
    rocket_bo *rows = NULL, *prow = NULL;
    int seg = Kn;
    if (bqk && bav && host_sm && fa_fused_softmax() &&
        fa_rows_bos(s, Tp, dh, Kn, Gmax, &rows, &prow, &seg) != 0)
        rows = prow = NULL;
    if (fa_batch_ensure(s, Gmax, Tp, Kn, dh, !rows)) return ROCKET_E_NOMEM;
    _Float16 *qh = s->bqh, *kh = s->bkh, *sc = s->bsc, *P = s->bP, *vh = s->bvh, *cx = s->bcx;
    /* A head's scores span its blocks, each at the tile's pitch, the last one too. */
    const size_t sk = rows ? (size_t)Tp * ((Kn + seg - 1) / seg) * seg : tk;
    if (rows) { sc = rows->ptr; P = prow->ptr; }
    const _Float16 **pA = s->pA, **pB = s->pB;
    _Float16       **pC = s->pC;
    int rc = 0;

    for (int gh = h0; gh < h1 && !rc; gh += Gmax) {
        const int G = (h1 - gh < Gmax) ? (h1 - gh) : Gmax;

        /* gather the group's QK operands; sc[g] receives qh[g]·kh[g]^T */
        double t0 = FA_T0(pf);
        for (int g = 0; g < G; g++) {
            const int h = gh + g, hk = h / gqa;
            fa_gather_q(qh + (size_t)g * qd, Q + (size_t)h  * n_tokens * dh, n_tokens, Tp, dh);
            fa_gather_k(kh + (size_t)g * kd, K + (size_t)hk * n_kv     * dh, n_kv, Kn, dh);
            pA[g] = qh + (size_t)g * qd; pB[g] = kh + (size_t)g * kd; pC[g] = sc + (size_t)g * tk;
        }
        FA_ACC(pf, gather, t0);
        t0 = FA_T0(pf);
        if (rows) rc = rocket_mm_batch_run_rows(bqk, Tp, dh, Kn, G, pA, NULL, pB, NULL, rows,
                                                seg != Kn);
        else rc = bqk ? rocket_mm_batch_run(bqk, Tp, dh, Kn, G, pA, pB, pC)
                      : rocket_matmul_fp16_batch(fd, Tp, dh, Kn, G, pA, pB, pC);
        FA_ACC(pf, qk, t0);
        if (rc) break;

        /* per head: scale+mask -> softmax -> gather V; P[g],vh[g] feed the batched AV */
        for (int g = 0; g < G; g++) {
            const int h = gh + g, hk = h / gqa;
            _Float16 *scg = sc + (size_t)g * sk, *Pg = P + (size_t)g * tk;
            t0 = FA_T0(pf);
            int sat;
            if (host_sm && fa_fused_softmax()) {
                sat = fa_softmax_fused(scg, Pg, mask, n_tokens, n_kv, Tp, Kn, seg, scale, softcap);
                FA_ACC(pf, softmax, t0);
            } else {
                sat = fa_mask_scores(scg, mask, n_tokens, n_kv, Tp, Kn, scale, softcap);
                FA_ACC(pf, mask, t0);
                t0 = FA_T0(pf);
                if (host_sm) rkt_host_softmax_rows(Tp, Kn, scg, Pg);
                else if ((rc = rocket_softmax_fp16(fd, Tp, Kn, scg, Pg)) != 0) { FA_ACC(pf, softmax, t0); break; }
                FA_ACC(pf, softmax, t0);
            }
            if (sat) { rc = ROCKET_E_RANGE; break; }   /* see FA_SAT */
            t0 = FA_T0(pf);
            fa_gather_v(vh + (size_t)g * kd, V + (size_t)hk * dh * n_kv, n_kv, Kn, dh);
            FA_ACC(pf, gather, t0);
            pA[g] = Pg; pB[g] = vh + (size_t)g * kd; pC[g] = cx + (size_t)g * qd;
        }
        t0 = FA_T0(pf);
        if (rows) {
            /* Write P back for the device on every exit, a refusal included: the next QK
             * may write these rows, and a dirty line evicted over them would corrupt it.
             * Blocked scores were only read, so they hold no dirty line. */
            const rocket_bo_range live = { 0, (uint64_t)G * tk * sizeof(_Float16) };
            if (rocket_bo_fini_ranges(s->bfd, prow, &live, 1) != 0 && !rc) rc = ROCKET_E_DEVICE;
        }
        if (rc) break;
        if (rows) rc = rocket_mm_batch_run_rows(bav, Tp, Kn, dh, G, NULL, prow, pB, pC, NULL, 0);
        else rc = bav ? rocket_mm_batch_run(bav, Tp, Kn, dh, G, pA, pB, pC)
                      : rocket_matmul_fp16_batch(fd, Tp, Kn, dh, G, pA, pB, pC);
        FA_ACC(pf, av, t0);
        if (rc) break;

        /* scatter each head's ctx into its output slice */
        t0 = FA_T0(pf);
        for (int g = 0; g < G; g++) {
            _Float16 *Oh = out + (size_t)(gh + g) * n_tokens * dh;
            const _Float16 *cg = cx + (size_t)g * qd;
            for (int t = 0; t < n_tokens; t++)
                memcpy(Oh + (size_t)t * dh, cg + (size_t)t * dh, dh * sizeof(_Float16));
        }
        FA_ACC(pf, scatter, t0);
    }
    return rc;
}

/* ---- online/tiled head range (ROCKET_FA_TILE_KV, long context) ------------------
 * Compute heads [h0,h1) on ONE fd, walking the key axis in tiles of width Kbp and carrying
 * the FlashAttention-2 running softmax (fm/fl/facc, fp32) instead of materializing the full
 * [Tp,Kn] score matrix. Per key tile [j0,j0+w): QK matmul -> tile scores sc[Tp,wp]; scale +
 * soft-cap + mask; per row, fold the tile into the running max/denom and rescale the running
 * output; AV matmul P_tile·V_tile -> add to the running output. Finalize out = acc/l.
 *
 * The softmax always runs HOST-side here: the running max/rescale is inherently sequential
 * across tiles and needs the scores in fp32, so an on-NPU per-tile softmax would be a pure
 * round-trip (this matches the materialized path's host-softmax default). A query row whose
 * every key in a tile is masked is SKIPPED for that tile (its P row zeroed so the batched AV
 * adds nothing and its running state is untouched) — required for causal / sliding-window,
 * where a tile can be wholly outside a row's visible range (then the tile's max is the mask
 * clamp and exp() of it would otherwise wrongly weight the masked keys). Numerically at least
 * as accurate as fa_heads_range (fp32 accumulation; same fp16 NPU matmuls). Returns 0 / <0. */
static int fa_heads_range_tiled(int fd, int n_tokens, int n_kv, int head_dim,
                                int n_head, int n_kv_heads, float scale, float softcap,
                                const _Float16 *Q, const _Float16 *K, const _Float16 *V,
                                const _Float16 *mask, _Float16 *out,
                                fa_scratch *s, int h0, int h1, int Kbp, fa_prof *pf)
{
    const int gqa = n_head / n_kv_heads, dh = head_dim;
    const int Tp  = (n_tokens + 3) & ~3;
    _Float16 *qh = s->qh, *kh = s->kh, *vh = s->vh, *sc = s->sc, *P = s->P, *pv = s->ctx;
    float *m = s->fm, *l = s->fl, *acc = s->facc;
    int rc;

    for (int h = h0; h < h1; h++) {
        const int hk = h / gqa;
        const _Float16 *Qh = Q + (size_t)h  * n_tokens * dh;   /* [n_tokens,dh] */
        const _Float16 *Kh = K + (size_t)hk * n_kv     * dh;   /* [n_kv,dh]     */
        const _Float16 *Vh = V + (size_t)hk * dh       * n_kv; /* [dh,n_kv]     */

        double t0 = FA_T0(pf);
        fa_gather_q(qh, Qh, n_tokens, Tp, dh);
        for (int i = 0; i < Tp; i++) { m[i] = -INFINITY; l[i] = 0.0f; }
        memset(acc, 0, (size_t)Tp * dh * sizeof(float));
        FA_ACC(pf, gather, t0);

        for (int j0 = 0; j0 < n_kv; j0 += Kbp) {
            const int w  = (n_kv - j0 < Kbp) ? (n_kv - j0) : Kbp;  /* real keys this tile */
            const int wp = (w + 31) & ~31;                         /* matmul N/K %32      */

            t0 = FA_T0(pf);
            fa_gather_k(kh, Kh + (size_t)j0 * dh, w, wp, dh);
            fa_gather_v_tile(vh, Vh, j0, w, wp, dh, n_kv);
            FA_ACC(pf, gather, t0);

            /* tile scores sc[Tp,wp] = qh·kh^T  (M=Tp,K=dh,N=wp) */
            t0 = FA_T0(pf);
            rc = rocket_matmul_fp16(fd, Tp, dh, wp, qh, kh, sc);
            FA_ACC(pf, qk, t0);
            if (rc != 0) return rc;
            t0 = FA_T0(pf);
            const int sat = fa_mask_scores_tile(sc, mask, n_tokens, n_kv, j0, w, Tp, wp, scale, softcap);
            FA_ACC(pf, mask, t0);
            if (sat) return ROCKET_E_RANGE;   /* see FA_SAT */

            /* fold the tile into the running softmax -> P[Tp,wp] (fp16, feeds the AV matmul) */
            t0 = FA_T0(pf);
            for (int i = 0; i < Tp; i++) {
                const _Float16 *sr = sc + (size_t)i * wp;
                _Float16 *pr = P + (size_t)i * wp;
                float tmax = -INFINITY;
                for (int j = 0; j < wp; j++) { float v = (float)sr[j]; if (v > tmax) tmax = v; }
                if (tmax <= -29999.0f) {           /* every key masked for this row in this tile */
                    memset(pr, 0, (size_t)wp * sizeof(_Float16));  /* P·V adds 0; state untouched */
                    continue;
                }
                float mnew = m[i] > tmax ? m[i] : tmax;
                float corr = (m[i] == -INFINITY) ? 0.0f : expf(m[i] - mnew);
                float rs = 0.0f;
                for (int j = 0; j < wp; j++) { float e = expf((float)sr[j] - mnew); pr[j] = (_Float16)e; rs += e; }
                l[i] = l[i] * corr + rs;
                if (corr != 1.0f) { float *ar = acc + (size_t)i * dh; for (int c = 0; c < dh; c++) ar[c] *= corr; }
                m[i] = mnew;
            }
            FA_ACC(pf, softmax, t0);

            /* running output += P_tile·V_tile  (M=Tp,K=wp,N=dh); B=vh[dh,wp] */
            t0 = FA_T0(pf);
            rc = rocket_matmul_fp16(fd, Tp, wp, dh, P, vh, pv);
            FA_ACC(pf, av, t0);
            if (rc != 0) return rc;
            /* The running-output accumulate is the tiled path's own scatter: it folds a
             * tile's P·V into acc, which is what the materialized path does with a memcpy
             * once per head. Charged to scatter so the two paths' buckets mean the same. */
            t0 = FA_T0(pf);
            for (int i = 0; i < Tp; i++) {
                float *ar = acc + (size_t)i * dh; const _Float16 *pr = pv + (size_t)i * dh;
                for (int c = 0; c < dh; c++) ar[c] += (float)pr[c];
            }
            FA_ACC(pf, scatter, t0);
        }

        /* finalize out_h = acc / l (rows with no visible key -> l==0 -> 0) */
        t0 = FA_T0(pf);
        _Float16 *Oh = out + (size_t)h * n_tokens * dh;
        for (int t = 0; t < n_tokens; t++) {
            float inv = l[t] > 0.0f ? 1.0f / l[t] : 0.0f;
            const float *ar = acc + (size_t)t * dh; _Float16 *orow = Oh + (size_t)t * dh;
            for (int c = 0; c < dh; c++) orow[c] = (_Float16)(ar[c] * inv);
        }
        FA_ACC(pf, scatter, t0);
    }
    return 0;
}

/* Compute attention heads [h0,h1) on ONE fd, writing each head's output slice, using the
 * caller-supplied scratch `s` (pre-ensured for this (Tp,Kn,dh)). host_sm selects the host vs
 * on-NPU softmax. Shared by the single-fd entry, each stateless mt worker, and the persistent
 * context; heads are independent (disjoint output slices) so a head subset computes in
 * isolation. Reentrant as long as each concurrent caller passes its OWN scratch. */
static int fa_heads_range(int fd, int n_tokens, int n_kv, int head_dim, int dv,
                          int n_head, int n_kv_heads, float scale, float softcap,
                          const _Float16 *Q, const _Float16 *K, const _Float16 *V,
                          const _Float16 *mask, _Float16 *out,
                          fa_scratch *s, int h0, int h1, int host_sm)
{
    const int gqa = n_head / n_kv_heads;
    const int dh  = head_dim;                /* dk: the QK contraction / query-key head dim */
    const int Tp  = (n_tokens + 3) & ~3;     /* matmul M%4 (query rows)             */
    const int Kn  = (n_kv + 31) & ~31;       /* matmul N (QK) and K (AV): %32 (=>%16) */
    _Float16 *qh = s->qh, *kh = s->kh, *vh = s->vh, *sc = s->sc, *P = s->P, *ctx = s->ctx;
    int rc;

    /* MLA (dv != dh): the chained-batch and online-tiled paths below assume a single head
     * dim (one shape for QK and AV, one scratch tile width), so they only run for dv == dh;
     * MLA takes the materialized per-head path. Correctness-first — chaining/tiling MLA is a
     * later perf follow-up. fa_scratch_ensure disables tiling on the same dv != dh condition,
     * so the scratch it sized (full Kn) matches the path taken here. */
    const int mla = (dv != dh);

    /* Long context: the online/tiled path (never materialize the [Tp,Kn] score matrix).
     * Checked FIRST — it owns the scratch sizing above (sc/kh/vh sized to one Kbp tile, not
     * Kn), so the chained-batch path below (which would grow its own Kn-wide group buffers)
     * must not run here. fa_tile_kv_width matches fa_scratch_ensure's decision exactly. */
    /* One fa_prof per RANGE, merged once on the way out, so the accumulator's mutex is
     * taken once per worker call and never inside a head loop. NULL when the knob is
     * unset, which is what makes every timer a null pointer test. */
    fa_prof prof = {0};
    fa_prof *pf = fa_prof_on() ? &prof : NULL;

    const int Kbp = mla ? 0 : fa_tile_kv_width(Kn);
    if (Kbp) {
        rc = fa_heads_range_tiled(fd, n_tokens, n_kv, head_dim, n_head, n_kv_heads,
                                  scale, softcap, Q, K, V, mask, out, s, h0, h1, Kbp, pf);
        fa_prof_merge(pf);
        return rc;
    }

    /* Dispatch a multi-head range to the chained-batch path when ROCKET_FA_CHAIN is on
     * and a group of >1 heads fits the score-matrix budget (Gmax>1) — collapsing the
     * per-head QK/AV submits into one job each. Gmax==1 (long context) gains nothing, so
     * stay on the per-head path. The batched path uses its own scratch, not `s`. */
    if (!mla && fa_chain() && (h1 - h0) > 1) {
        const long per_head = (long)Tp * Kn;
        int Gmax = per_head > 0 ? (int)(fa_chain_elems() / per_head) : (h1 - h0);
        if (Gmax > (h1 - h0)) Gmax = h1 - h0;
        /* A group of G heads asks the batched matmul for ONE score BO of G*Tp*Kn
         * elements, and a driver whose IOVA space is a single long-lived shared domain
         * can refuse a large contiguous request while smaller ones still fit. That is a
         * transient resource refusal, not an unsupported shape, so halve the group and
         * retry rather than returning a hard ROCKET_E_NOMEM that costs the caller the
         * whole offload. Measured on the vendor rknpu driver, whose fragmented domain
         * serves one 128 MB BO and no 192 MB one after a day of uptime; on mainline
         * rocket, where each fd gets a fresh 4 GB window, the first attempt always wins
         * and this loop costs nothing. Retry, never skip: the heads a failed group left
         * unwritten are rewritten from h0, because every group writes only its own
         * output slices. */
        for (; Gmax > 1; Gmax /= 2) {
            int rcb = fa_heads_range_batched(fd, n_tokens, n_kv, head_dim, n_head, n_kv_heads,
                                             scale, softcap, Q, K, V, mask, out, s, h0, h1,
                                             host_sm, Gmax, pf);
            if (rcb != ROCKET_E_NOMEM && rcb != ROCKET_E_DEVICE) { fa_prof_merge(pf); return rcb; }
            ROCKET_LOGW("rocket_flash_attn: a chained group of %d heads was refused (%d); "
                        "retrying at %d\n", Gmax, rcb, Gmax / 2);
        }
        /* Gmax==1 chains nothing, so fall through to the per-head path. */
    }

    for (int h = h0; h < h1; h++) {
        const int hk = h / gqa;
        const _Float16 *Qh = Q + (size_t)h  * n_tokens * dh;     /* [n_tokens,dh] (dk)  */
        const _Float16 *Kh = K + (size_t)hk * n_kv     * dh;     /* [n_kv,dh]     (dk)  */
        const _Float16 *Vh = V + (size_t)hk * dv       * n_kv;   /* [dv,n_kv]           */

        /* gather this head's operands into the padded matmul tiles */
        double t0 = FA_T0(pf);
        fa_gather_q(qh, Qh, n_tokens, Tp, dh);
        fa_gather_k(kh, Kh, n_kv, Kn, dh);
        fa_gather_v(vh, Vh, n_kv, Kn, dv);
        FA_ACC(pf, gather, t0);

        /* scores[Tp,Kn] = qh·kh^T  (M=Tp,K=dh,N=Kn) */
        t0 = FA_T0(pf);
        rc = rocket_matmul_fp16(fd, Tp, dh, Kn, qh, kh, sc);
        FA_ACC(pf, qk, t0);
        if (rc != 0) { fa_prof_merge(pf); return rc; }

        /* scale + soft-cap + mask + softmax over the Kn columns (pad columns -> ~0): fused
         * on the host by default, else the in-place mask pass then the softmax */
        t0 = FA_T0(pf);
        int sat;
        if (host_sm && fa_fused_softmax()) {
            sat = fa_softmax_fused(sc, P, mask, n_tokens, n_kv, Tp, Kn, Kn, scale, softcap);
            FA_ACC(pf, softmax, t0);
        } else {
            sat = fa_mask_scores(sc, mask, n_tokens, n_kv, Tp, Kn, scale, softcap);
            FA_ACC(pf, mask, t0);
            t0 = FA_T0(pf);
            if (host_sm) rkt_host_softmax_rows(Tp, Kn, sc, P);
            else if ((rc = rocket_softmax_fp16(fd, Tp, Kn, sc, P)) != 0) {
                FA_ACC(pf, softmax, t0); fa_prof_merge(pf); return rc;
            }
            FA_ACC(pf, softmax, t0);
        }
        if (sat) { fa_prof_merge(pf); return ROCKET_E_RANGE; }   /* see FA_SAT */

        /* ctx[Tp,dv] = P·v_hk  (M=Tp,K=Kn,N=dv); B=vh[dv,Kn] so B[n=c][k=j]=V[c,j] */
        t0 = FA_T0(pf);
        rc = rocket_matmul_fp16(fd, Tp, Kn, dv, P, vh, ctx);
        FA_ACC(pf, av, t0);
        if (rc != 0) { fa_prof_merge(pf); return rc; }

        t0 = FA_T0(pf);
        _Float16 *Oh = out + (size_t)h * n_tokens * dv;
        for (int t = 0; t < n_tokens; t++) memcpy(Oh + (size_t)t * dv, ctx + (size_t)t * dv, dv * sizeof(_Float16));
        FA_ACC(pf, scatter, t0);
    }
    (void)rc;
    fa_prof_merge(pf);
    return 0;
}

int rocket_flash_attn_fp16(int fd, int n_tokens, int n_kv, int head_dim, int dv,
                           int n_head, int n_kv_heads, float scale, float softcap,
                           const _Float16 *Q, const _Float16 *K, const _Float16 *V,
                           const _Float16 *mask, _Float16 *out)
{
    if (n_tokens < 1 || n_kv < 1 || head_dim < 1 || dv < 1 || n_head < 1 || n_kv_heads < 1) return ROCKET_E_SHAPE;
    if (n_head % n_kv_heads != 0 || head_dim % 32 != 0 || dv % 16 != 0) return ROCKET_E_SHAPE;   /* GQA + QK K%32 + AV N%16 */
    if (fd < 0) {
        rocket_flash_attn_ref_fp16(n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                                   scale, softcap, Q, K, V, mask, out);
        return 0;
    }
    fa_scratch s = { .bfd = -1 };
    if (fa_scratch_ensure(&s, (n_tokens + 3) & ~3, (n_kv + 31) & ~31, head_dim, dv)) {
        fa_scratch_free(&s); return ROCKET_E_NOMEM;
    }
    int rc = fa_heads_range(fd, n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                            scale, softcap, Q, K, V, mask, out, &s, 0, n_head, fa_host_softmax());
    fa_scratch_free(&s);
    return rc;
}

/* ############################################################################
 * PART 4 — Flash-attn public API: single-fd, multicore fan-out, persistent ctx
 * ##########################################################################*/

/* ---- multi-core flash attention: fan the heads across worker fds ----------------
 * Running all heads on one fd would serialize the per-head QK/softmax/AV submits
 * onto one NPU core — and attention is hundreds of small, dispatch-bound
 * per-head GEMMs, the regime where this NPU is slowest. The heads are independent (each
 * writes its own output slice and reads only Q/K/V/mask), so they fan out cleanly: split
 * the n_head heads into contiguous ranges, one worker fd per range. The rocket driver makes
 * one scheduling entity per fd and an entity pins to one core while it has queued work, so
 * independent fds let the kernel dispatch the head ranges across the NPU cores in parallel
 * (the rocket_matmul_fp16_mt fan-out, by head instead of by output column). Each worker also
 * runs its own host-side gather + softmax, so that one-core bottleneck parallelizes too. */
typedef struct {
    int fd;                /* own_fd ? unused : the persistent worker fd to use            */
    fa_scratch *s;         /* NULL -> the worker allocates+frees a local scratch (stateless) */
    int own_fd;            /* 1 -> the worker opens/closes its own fd (stateless mt path)   */
    int n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads;
    float scale, softcap;
    const _Float16 *Q, *K, *V, *mask;
    _Float16 *out;
    int h0, h1, host_sm, idx;
    int core_base;         /* big-core rotation base inherited from the CALLING thread   */
    int ret;
} fa_mt_arg;

static void *fa_mt_worker(void *a)
{
    fa_mt_arg *w = (fa_mt_arg *)a;
    /* _based, not rocket_pin_worker: the rotation base is __thread, so a freshly created
     * worker always reads 0 and two in-process pools would collide on the same A76s. */
    rocket_pin_worker_based(w->idx, w->core_base);   /* keep gather/softmax off the A55s */
    int fd = w->own_fd ? rocket_open() : w->fd;
    if (fd < 0) { w->ret = fd; return NULL; }

    fa_scratch local = { .bfd = -1 };
    fa_scratch *s = w->s;
    if (!s) {                            /* stateless: this worker's own per-call scratch */
        if (fa_scratch_ensure(&local, (w->n_tokens + 3) & ~3, (w->n_kv + 31) & ~31, w->head_dim, w->dv)) {
            w->ret = -2;
            if (w->own_fd) rocket_close(fd);
            return NULL;
        }
        s = &local;
    }
    w->ret = fa_heads_range(fd, w->n_tokens, w->n_kv, w->head_dim, w->dv, w->n_head, w->n_kv_heads,
                            w->scale, w->softcap, w->Q, w->K, w->V, w->mask, w->out,
                            s, w->h0, w->h1, w->host_sm);
    if (s == &local) fa_scratch_free(&local);
    if (w->own_fd) rocket_close(fd);
    return NULL;
}

/* Fan the heads across `nt` workers. Stateless path (fds==NULL, scratch==NULL): each worker
 * opens its own fd and allocates its own per-call scratch. Persistent path (fds + scratch
 * arrays, one per worker, scratch pre-ensured for this shape): each worker reuses them. The
 * heads split into balanced contiguous ranges; threads spawn, any pthread_create failure runs
 * inline after the spawn loop (the rocket_matmul_fp16_mt idiom — inline HERE would block every
 * not-yet-spawned worker behind its NPU wait). */
static int fa_fan_heads(const int *fds, fa_scratch *scratch, int nt,
                        int n_tokens, int n_kv, int head_dim, int dv, int n_head, int n_kv_heads,
                        float scale, float softcap, const _Float16 *Q, const _Float16 *K,
                        const _Float16 *V, const _Float16 *mask, _Float16 *out, int host_sm)
{
    pthread_t th[8];
    fa_mt_arg args[8];
    int joinable[8] = {0};
    const int base = n_head / nt, rem = n_head % nt;
    const int core_base = rocket_affinity_get_base();   /* read on the CALLING thread */
    int h0 = 0, n = 0;
    for (int t = 0; t < nt; t++) {
        const int cnt = base + (t < rem ? 1 : 0);
        if (cnt <= 0) break;
        args[n] = (fa_mt_arg){
            .fd = fds ? fds[t] : -1, .s = scratch ? &scratch[t] : NULL, .own_fd = fds ? 0 : 1,
            .n_tokens = n_tokens, .n_kv = n_kv, .head_dim = head_dim, .dv = dv,
            .n_head = n_head, .n_kv_heads = n_kv_heads, .scale = scale, .softcap = softcap,
            .Q = Q, .K = K, .V = V, .mask = mask, .out = out,
            .h0 = h0, .h1 = h0 + cnt, .host_sm = host_sm, .idx = n,
            .core_base = core_base, .ret = 0 };
        if (rocket_thread_create_pinned(&th[n], fa_mt_worker, &args[n], n, core_base) == 0)
            joinable[n] = 1;
        h0 += cnt;
        n++;
    }
    for (int t = 0; t < n; t++)
        if (!joinable[t]) fa_mt_worker(&args[t]);

    int ret = 0;
    for (int t = 0; t < n; t++) {
        if (joinable[t]) pthread_join(th[t], NULL);
        if (args[t].ret) ret = args[t].ret;
    }
    return ret;
}

int rocket_flash_attn_fp16_mt(int fd, int n_tokens, int n_kv, int head_dim, int dv,
                              int n_head, int n_kv_heads, float scale, float softcap,
                              const _Float16 *Q, const _Float16 *K, const _Float16 *V,
                              const _Float16 *mask, _Float16 *out, int nthreads)
{
    if (n_tokens < 1 || n_kv < 1 || head_dim < 1 || dv < 1 || n_head < 1 || n_kv_heads < 1) return ROCKET_E_SHAPE;
    if (n_head % n_kv_heads != 0 || head_dim % 32 != 0 || dv % 16 != 0) return ROCKET_E_SHAPE;   /* GQA + QK K%32 + AV N%16 */
    if (fd < 0) {
        rocket_flash_attn_ref_fp16(n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                                   scale, softcap, Q, K, V, mask, out);
        return 0;
    }
    const int host_sm = fa_host_softmax();

    if (nthreads < 1) nthreads = 1;
    if (nthreads > 8) nthreads = 8;
    if (nthreads > n_head) nthreads = n_head;       /* never more workers than heads */
    if (nthreads == 1) {
        fa_scratch s = { .bfd = -1 };
        if (fa_scratch_ensure(&s, (n_tokens + 3) & ~3, (n_kv + 31) & ~31, head_dim, dv)) {
            fa_scratch_free(&s); return ROCKET_E_NOMEM;
        }
        int rc = fa_heads_range(fd, n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                                scale, softcap, Q, K, V, mask, out, &s, 0, n_head, host_sm);
        fa_scratch_free(&s);
        return rc;
    }
    return fa_fan_heads(NULL, NULL, nthreads, n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                        scale, softcap, Q, K, V, mask, out, host_sm);
}

/* ---- persistent flash-attention context -----------------------------------------
 * The mt entry above opens/closes `nthreads` worker fds, spawns/joins threads, and (in each
 * worker) mallocs the per-head scratch on EVERY call — i.e. per layer per forward. At long
 * context the sc/P score matrices are 8-16 MB, so each call mmaps+faults+munmaps them; the fd
 * open also re-attaches an IOMMU domain. A persistent context holds the worker fds open and
 * keeps the per-worker scratch resident (grown to the largest shape seen), so a forward only
 * pays the thread spawn/join. This is the rocket_ctx/rocket_stream pattern applied to FA; it
 * pays off exactly where FA-NPU is competitive (long context, where the per-call mmap bites).
 * Numerically identical to rocket_flash_attn_fp16_mt — the same fa_heads_range body. */
struct rocket_fa_ctx {
    int        nthreads;
    int        fd[8];
    fa_scratch sc[8];
};

rocket_fa_ctx *rocket_fa_ctx_create(int nthreads)
{
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 8) nthreads = 8;
    rocket_fa_ctx *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->nthreads = nthreads;
    for (int t = 0; t < 8; t++) c->fd[t] = -1;
    for (int t = 0; t < nthreads; t++) {
        c->fd[t] = rocket_open();
        if (c->fd[t] < 0) { rocket_fa_ctx_free(c); return NULL; }
    }
    /* When chaining is enabled, give each worker its own resident QK and AV batched-
     * matmul contexts (one per shape — QK and AV alternate, so a shared context would
     * re-zero every op), bound to that worker's fd. They lazily allocate their BOs on
     * first use, so this only opens the small guard/regcmd BOs when ROCKET_FA_CHAIN=1;
     * the per-call paths leave them NULL. */
    for (int t = 0; t < 8; t++) c->sc[t].bfd = -1;
    if (fa_chain())
        for (int t = 0; t < nthreads; t++) c->sc[t].bfd = c->fd[t];
    return c;
}

void rocket_fa_ctx_free(rocket_fa_ctx *c)
{
    if (!c) return;
    for (int t = 0; t < c->nthreads; t++) {
        fa_scratch_free(&c->sc[t]);
        if (c->fd[t] >= 0) rocket_close(c->fd[t]);
    }
    free(c);
}

int rocket_flash_attn_fp16_ctx(rocket_fa_ctx *c, int n_tokens, int n_kv, int head_dim, int dv,
                               int n_head, int n_kv_heads, float scale, float softcap,
                               const _Float16 *Q, const _Float16 *K, const _Float16 *V,
                               const _Float16 *mask, _Float16 *out)
{
    if (!c) return ROCKET_E_SHAPE;
    if (n_tokens < 1 || n_kv < 1 || head_dim < 1 || dv < 1 || n_head < 1 || n_kv_heads < 1) return ROCKET_E_SHAPE;
    if (n_head % n_kv_heads != 0 || head_dim % 32 != 0 || dv % 16 != 0) return ROCKET_E_SHAPE;   /* GQA + QK K%32 + AV N%16 */
    const int host_sm = fa_host_softmax();

    int nt = c->nthreads;
    if (nt > n_head) nt = n_head;                   /* never more workers than heads */
    const int Tp = (n_tokens + 3) & ~3, Kn = (n_kv + 31) & ~31;
    /* Grow each worker's resident scratch up-front on this thread (each worker touches only its
     * own sc[t], so the workers never realloc concurrently). */
    for (int t = 0; t < nt; t++)
        if (fa_scratch_ensure(&c->sc[t], Tp, Kn, head_dim, dv)) return ROCKET_E_NOMEM;

    if (nt == 1)
        return fa_heads_range(c->fd[0], n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                              scale, softcap, Q, K, V, mask, out, &c->sc[0], 0, n_head, host_sm);

    return fa_fan_heads(c->fd, c->sc, nt, n_tokens, n_kv, head_dim, dv, n_head, n_kv_heads,
                        scale, softcap, Q, K, V, mask, out, host_sm);
}
