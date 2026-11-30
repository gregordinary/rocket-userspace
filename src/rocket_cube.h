// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * rocket_cube.h — the NPU tile-layout index math, and the blocked moves that invert it.
 *
 * Where an element lands in an NPU cube is a property of the SILICON, not of the entry
 * point that packs it, so it is written once. It used to live in five places: exported
 * out-of-line in npu_regcmd.c, re-implemented as static inlines in rocket_matmul.c "to
 * kill the per-element out-of-line call+divide", and copied again into
 * rocket_prepacked_int8.c, rocket_prepacked_int4.c and rocket_bf16_stream.c, each
 * carrying a comment saying it was a copy. Every copy was pinned by a bit-exactness
 * test, which is why they never diverged in VALUE — but it meant that blocking the
 * scatters, the single largest host cost of a matmul, was a five-times job.
 *
 * Two 0-based positions, cube_pos() and tile_pos(), compute it. The per-datatype wrappers
 * the loops call are 1-BASED in the channel/row index, the convention of the out-of-line
 * helpers in npu_regcmd.c (feature_index(), gemm_weight_index_*()) that they must equal.
 */
#ifndef ROCKET_CUBE_H
#define ROCKET_CUBE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

/* ── The cube moves are BLOCKED, not per element ─────────────────────────────────
 *
 * Every NPU cube in this library is the SAME shape at a different granule, and in each of
 * them a run of consecutive channel indices is a run of consecutive elements at BOTH
 * ends. Written per element — `slot[idx_fn(...)] = src[...]` — that pays an out-of-line
 * call, an integer divide and a modulo to move ONE element that was already adjacent to
 * the last, and it is the dominant host cost of a matmul: the fp16 path measured its own
 * packA at "the bulk of packA wall time" before it was blocked, the RK3576 sibling
 * measured a K*N weight scatter at "most of that shape's wall clock", and the resident
 * int8 route measured 195 ms -> 65 ms on the RK1 from exactly this change.
 *
 * The index functions belong in the loop BOUNDS. Written once here rather than per
 * dtype, because every datatype's cube is one of two shapes at its own granule (0-based,
 * the positions below):
 *
 *   FEATURE / OUTPUT   cube_pos(H, g, c, h) = ((c/g)*H + h)*g + c%g
 *                      -> along the channel axis, g neighbours are g neighbouring
 *                         elements; the next group starts H*g further on.
 *   WEIGHT             tile_pos(K, ng, kg, n, k) = ((n/ng)*K + (k/kg)*kg)*ng
 *                                                  + (n%ng)*kg + k%kg
 *                      -> along the contraction, kg neighbours are kg neighbouring
 *                         elements; the next block starts kg*ng further on.
 *
 * g / kg / ng per dtype: fp16 (8, 32, 16), int8 (16, 32, 32), int4 (32 nibbles, 32, 64),
 * int16+bf16 (8, 32, 16), tf32 (4, 16, 16); the 4-byte output cube is g=4 everywhere.
 * The contiguous run is 16 BYTES on the feature side for every one of them.
 *
 * The scalar tail is the same expression the whole loop used to be, so a tile whose
 * channel count is not a whole number of groups runs the two forms against each other
 * on every gate. Bit-identical by construction — same elements, same positions, and for
 * the converting dtypes the same per-element conversion, just without the index math. */

/* Scatter a row-major [r0.., c0..] tile into a FEATURE cube of granule G.
 * CVT converts one source element (MM_ID where the types already match). */
#define MM_ID(x) (x)

/* A scatter's group copy writes a BO mapping from host memory, so no iteration's store
 * reaches a later iteration's load. GCC at -O2 cannot prove that from a block-scope
 * restrict and will not version the loop for it, so without the marker a 32-byte int8
 * weight run or a 16-byte int8 feature run compiles to one byte load and store at a time. */
#if defined(__clang__)
#define MM_NO_OVERLAP _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define MM_NO_OVERLAP _Pragma("GCC ivdep")
#else
#define MM_NO_OVERLAP
#endif

/* Four rows together: the four atoms are one 64-byte line of the cube (every granule's atom
 * is 16 bytes), so a line is written once, whole. See cube_feat_scatter_f16. */
#define MM_CUBE_SCATTER(DT, ST, G, IDX, slot, src, sstride, r0, c0, ROWS, COLS, CVT)     \
    do {                                                                                 \
        const int mmH_ = (ROWS), mmng_ = (COLS) / (G);                                   \
        int mmh_ = 1;                                                                    \
        for (; mmh_ + 3 <= (ROWS); mmh_ += 4) {                                          \
            const ST *mms_ = (src) + (size_t)((r0) + mmh_ - 1) * (size_t)(sstride) + (c0); \
            DT *mmd_ = (DT *)(slot) + (size_t)(G) * (size_t)(mmh_ - 1);                  \
            for (int mmg_ = 0; mmg_ < mmng_; mmg_++)                                     \
                for (int mmr_ = 0; mmr_ < 4; mmr_++) {                                   \
                    DT *restrict mmdg_ = mmd_ + ((size_t)mmg_ * (size_t)mmH_ + mmr_) * (G); \
                    const ST *restrict mmsg_ = mms_ + (size_t)mmr_ * (size_t)(sstride)   \
                                                    + (size_t)mmg_ * (G);                \
                    MM_NO_OVERLAP                                                        \
                    for (int mmj_ = 0; mmj_ < (G); mmj_++) mmdg_[mmj_] = CVT(mmsg_[mmj_]); \
                }                                                                        \
            for (int mmr_ = 0; mmr_ < 4; mmr_++)                       /* COLS%G tail */ \
                for (int mmc_ = mmng_ * (G) + 1; mmc_ <= (COLS); mmc_++)                 \
                    ((DT *)(slot))[IDX(mmH_, mmc_, mmh_ + mmr_)] =                       \
                        CVT(mms_[(size_t)mmr_ * (size_t)(sstride) + mmc_ - 1]);          \
        }                                                                                \
        for (; mmh_ <= (ROWS); mmh_++) {                                                 \
            const ST *mms_ = (src) + (size_t)((r0) + mmh_ - 1) * (size_t)(sstride) + (c0); \
            DT *mmd_ = (DT *)(slot) + (size_t)(G) * (size_t)(mmh_ - 1);                  \
            for (int mmg_ = 0; mmg_ < mmng_; mmg_++) {                                   \
                DT *restrict mmdg_ = mmd_ + (size_t)mmg_ * (size_t)mmH_ * (G);           \
                const ST *restrict mmsg_ = mms_ + (size_t)mmg_ * (G);                    \
                MM_NO_OVERLAP                                                            \
                for (int mmj_ = 0; mmj_ < (G); mmj_++) mmdg_[mmj_] = CVT(mmsg_[mmj_]);   \
            }                                                                            \
            for (int mmc_ = mmng_ * (G) + 1; mmc_ <= (COLS); mmc_++)   /* COLS%G tail */ \
                ((DT *)(slot))[IDX(mmH_, mmc_, mmh_)] = CVT(mms_[mmc_ - 1]);             \
        }                                                                                \
    } while (0)

/* Scatter ONE source row into a WEIGHT cube of granule (KG, NG): `srow` is the row's first
 * element of this K-tile, `k` its 1-based row within the tile's N extent, KT the tile's K.
 * IDX is the weight index of that granule. One kernel's consecutive K blocks sit one
 * KG x NG block apart, so the row's position is taken once, at contraction index 1. */
#define MM_WT_SCATTER_ROW(DT, ST, KG, NG, IDX, slot, srow, k, KT, CVT)                   \
    do {                                                                                 \
        const int mmrC_ = (KT), mmrng_ = (KT) / (KG), mmrk_ = (k);                       \
        const ST *mmrs_ = (srow);                                                        \
        DT *mmrd_ = (DT *)(slot) + IDX(mmrC_, mmrk_, 1);                                 \
        for (int mmrg_ = 0; mmrg_ < mmrng_; mmrg_++) {                                   \
            DT *restrict mmrdg_ = mmrd_ + (size_t)mmrg_ * (KG) * (NG);                   \
            const ST *restrict mmrsg_ = mmrs_ + (size_t)mmrg_ * (KG);                    \
            MM_NO_OVERLAP                                                                \
            for (int mmrj_ = 0; mmrj_ < (KG); mmrj_++) mmrdg_[mmrj_] = CVT(mmrsg_[mmrj_]); \
        }                                                                                \
        for (int mmrc_ = mmrng_ * (KG) + 1; mmrc_ <= mmrC_; mmrc_++)  /* KT%KG tail */   \
            ((DT *)(slot))[IDX(mmrC_, mmrk_, mmrc_)] = CVT(mmrs_[mmrc_ - 1]);            \
    } while (0)

/* Scatter a row-major [n0.., k0..] tile into a WEIGHT cube of granule (KG, NG). */
#define MM_WT_SCATTER(DT, ST, KG, NG, IDX, slot, src, sstride, n0, k0, NT, KT, CVT)      \
    do {                                                                                 \
        for (int mmk_ = 1; mmk_ <= (NT); mmk_++)                                         \
            MM_WT_SCATTER_ROW(DT, ST, KG, NG, IDX, slot,                                 \
                              (src) + (size_t)((n0) + mmk_ - 1) * (size_t)(sstride) + (k0), \
                              mmk_, KT, CVT);                                            \
    } while (0)

/* Scatter a row-major conv weight W[OC][IC][KH][KW] into the conv weight cube
 * (OC/OG, IC/32, KH, KW, OG, 32), whose contiguous axis is the INPUT channel:
 *
 *   idx = ((((oc1*nIC1 + ic1)*KH + kh)*KW + kw)*OG + oc2)*32 + ic2
 *
 * OG is the output-channel group -- 16 for fp16, 32 for int8 -- and is the only thing
 * that separates the two.
 *
 * IC INNERMOST, not kw. The loop that wrote this nested oc, ic, kh, kw with kw
 * innermost, which walks the SOURCE contiguously and steps the DESTINATION by OG*32
 * elements -- a fresh cache line touched for every single element written. Reordering
 * makes the destination a 32-element run and the source a stride-KH*KW gather: about ten
 * lines read against thirty-two written.
 *
 * SIZE THE CLAIM: measured on the RK1 (RK3588, 600 MHz), best of 5, the weight scatter
 * is 28.2% of a 128-channel 28x28 k3s1 fp16 conv call, 1.4% of a 256-channel 56x56 one
 * and 1.2% of a 64-channel 112x112 one. The term INVERTS with shape -- the big-MAC
 * layers are device-bound and the small-channel ones host-bound -- so this is a lever on
 * a MobileNet-class graph's middle layers and a rounding error on a ResNet's wide ones.
 * (The RK3576's "most of that shape's wall clock" for the analogous scatter does NOT
 * transfer as a number; only the mechanism does.)
 *
 * The dead lanes of a partial ic group are not written, exactly as before, so the
 * caller's prezero still supplies them. */
#define ROCKET_CONV_WT_SCATTER(DT, OG, dst, W, OC, IC, KH, KW)                          \
    do {                                                                                \
        const int rcw_nIC1 = ((IC) + 31) / 32;                                          \
        const size_t rcw_kstep = (size_t)(KH) * (size_t)(KW);   /* source ic stride */  \
        for (int rcw_oc = 0; rcw_oc < (OC); rcw_oc++) {                                 \
            const int rcw_oc1 = rcw_oc / (OG), rcw_oc2 = rcw_oc % (OG);                 \
            for (int rcw_kh = 0; rcw_kh < (KH); rcw_kh++)                                \
                for (int rcw_kw = 0; rcw_kw < (KW); rcw_kw++)                            \
                    for (int rcw_ic1 = 0; rcw_ic1 < rcw_nIC1; rcw_ic1++) {               \
                        DT *restrict rcw_d = (DT *)(dst)                                 \
                            + (((((size_t)rcw_oc1 * rcw_nIC1 + rcw_ic1) * (KH) + rcw_kh) \
                                * (KW) + rcw_kw) * (OG) + rcw_oc2) * 32;                 \
                        const DT *restrict rcw_s = (const DT *)(W)                       \
                            + ((size_t)rcw_oc * (IC) + (size_t)rcw_ic1 * 32) * rcw_kstep \
                            + (size_t)rcw_kh * (KW) + rcw_kw;                            \
                        int rcw_n = (IC) - rcw_ic1 * 32;                                 \
                        if (rcw_n > 32) rcw_n = 32;                                      \
                        for (int rcw_j = 0; rcw_j < rcw_n; rcw_j++)                      \
                            rcw_d[rcw_j] = rcw_s[(size_t)rcw_j * rcw_kstep];             \
                    }                                                                    \
        }                                                                                \
    } while (0)

/* Gather an OUTPUT cube of granule G. ACC(h, nn, v) is the caller's accumulate, with
 * 1-based row h and column nn and the cube element v — kept as a parameter so each
 * readback's scaling stays visible at its own site. */
#define MM_CUBE_GATHER(CT, G, IDX, cube, ROWS, COLS, ACC)                                \
    do {                                                                                 \
        const int mmH_ = (ROWS), mmng_ = (COLS) / (G);                                   \
        for (int mmh_ = 1; mmh_ <= (ROWS); mmh_++) {                                     \
            const CT *mmc_ = (const CT *)(cube) + (size_t)(G) * (size_t)(mmh_ - 1);      \
            for (int mmg_ = 0; mmg_ < mmng_; mmg_++) {                                   \
                const CT *restrict mmcg_ = mmc_ + (size_t)mmg_ * (size_t)mmH_ * (G);     \
                for (int mmj_ = 0; mmj_ < (G); mmj_++)                                   \
                    ACC(mmh_, mmg_ * (G) + mmj_ + 1, mmcg_[mmj_]);                       \
            }                                                                            \
            for (int mmn_ = mmng_ * (G) + 1; mmn_ <= (COLS); mmn_++)   /* COLS%G tail */ \
                ACC(mmh_, mmn_, ((const CT *)(cube))[IDX(mmH_, mmn_, mmh_)]);            \
        }                                                                                \
    } while (0)


/* ── Where one element lands ──────────────────────────────────────────────────────
 *
 * A matmul moves two cube shapes, and every datatype's index is one of them at its own
 * granule.
 *
 * The FEATURE cube holds an operand or the result as an NC1HWC2 cube one pixel wide.
 * The channels are cut into groups of `g`, groups outermost; a group stores its H rows
 * in order, and a row is that group's g channels side by side.
 *
 * The WEIGHT cube cuts the N kernels into groups of `ng` and the contraction into groups
 * of `kg`. Each (kernel group, contraction group) pair is one ng x kg block, stored whole
 * with the contraction index fastest, and a kernel group's blocks run the length of the
 * contraction before the next kernel group starts. `klen` is the contraction length the
 * cube was laid out for.
 *
 * Both take 0-based coordinates. They return what npu_regcmd.c's feature_index() and
 * weight_*() return out of line, and tests/cube_index_gate.c holds each wrapper below to
 * its out-of-line counterpart. */
static inline size_t cube_pos(size_t H, size_t g, size_t c, size_t h)
{
    return ((c / g) * H + h) * g + c % g;
}

static inline size_t tile_pos(size_t klen, size_t ng, size_t kg, size_t n, size_t k)
{
    return ((n / ng) * klen + (k / kg) * kg) * ng + (n % ng) * kg + k % kg;
}

/* The per-datatype wrappers are 1-based: row h, channel or kernel n, contraction index
 * k, with K the contraction length. A feat_ cube is an input, an out_ cube is what the
 * DPU writes. */

/* fp16: 8-element feature atom, 16 x 32 weight blocks (gemm_weight_index_fp16). */
static inline size_t feat_idx(int H, int n, int h)  { return cube_pos(H, 8, n - 1, h - 1); }
static inline size_t wt_idx(int K, int n, int k)    { return tile_pos(K, 16, 32, n - 1, k - 1); }

/* int8: 16-element feature atom, 32 x 32 weight blocks (gemm_weight_index_int8), int32 output
 * in 4-element atoms. */
static inline size_t feat_idx_i8(int H, int n, int h) { return cube_pos(H, 16, n - 1, h - 1); }
static inline size_t wt_idx_i8(int K, int n, int k)   { return tile_pos(K, 32, 32, n - 1, k - 1); }
static inline size_t out_idx_i8(int H, int n, int h)  { return cube_pos(H, 4, n - 1, h - 1); }

/* int4: positions are NIBBLES on the input and weight side. 32-nibble feature atom,
 * 64 x 32 weight blocks over K rounded up to 32 (gemm_weight_index_int4), int16 output in
 * 8-element atoms. */
static inline size_t feat_idx_i4(int H, int n, int h) { return cube_pos(H, 32, n - 1, h - 1); }
static inline size_t wt_idx_i4(int K, int n, int k)
{
    return tile_pos((size_t)(K + 31) / 32 * 32, 64, 32, n - 1, k - 1);
}
static inline size_t out_idx_i4(int H, int n, int h)  { return cube_pos(H, 8, n - 1, h - 1); }
/* set nibble `idx` (byte idx/2; even=low, odd=high) in a packed buffer. */
static inline void put_nib(uint8_t *buf, size_t idx, int8_t v) {
    uint8_t nib = (uint8_t)(v & 0xF);
    if (idx & 1) buf[idx >> 1] = (uint8_t)((buf[idx >> 1] & 0x0F) | (nib << 4));
    else         buf[idx >> 1] = (uint8_t)((buf[idx >> 1] & 0xF0) | nib);
}

/* The int4 cubes are NIBBLE-indexed, so the blocked form is its own: G = 32 nibbles is
 * 16 WHOLE BYTES, because a group's base nibble index always carries a factor of 32 and
 * is therefore even. Packing two source elements per byte also removes put_nib's READ
 * side entirely — it was a load, a mask, an or and a store per FOUR BITS, into a slot
 * the caller had memset to zero immediately before. */
static inline void i4_pack16(uint8_t *restrict d, const int8_t *restrict s)
{
#if defined(__aarch64__)
    const uint8x16x2_t v = vld2q_u8((const uint8_t *)s);      /* even, odd elements */
    vst1q_u8(d, vsliq_n_u8(vandq_u8(v.val[0], vdupq_n_u8(0xF)), v.val[1], 4));
#else
    for (int j = 0; j < 16; j++)
        d[j] = (uint8_t)((s[2 * j] & 0xF) | ((s[2 * j + 1] & 0xF) << 4));
#endif
}

/* packA: row-major A[m0.., k0..] -> the C2=32-nibble int4 feature cube. */
static inline void i4_feat_scatter(uint8_t *restrict slot, const int8_t *restrict A,
                                   size_t Astride, int m0, int k0, int Mtile, int Ktile)
{
    const int H = Mtile, ng = Ktile / 32;
    int h = 1;
    for (; h + 3 <= Mtile; h += 4) {   /* four rows: one whole line of the cube per group */
        const int8_t *restrict arow = A + (size_t)(m0 + h - 1) * Astride + k0;
        for (int g = 0; g < ng; g++)
            for (int r = 0; r < 4; r++)
                i4_pack16(slot + (((size_t)g * H * 32 + 32 * (size_t)(h - 1 + r)) >> 1),
                          arow + (size_t)r * Astride + (size_t)g * 32);
        for (int r = 0; r < 4; r++)
            for (int c = ng * 32 + 1; c <= Ktile; c++)      /* Ktile%32 tail */
                put_nib(slot, feat_idx_i4(H, c, h + r), arow[(size_t)r * Astride + c - 1]);
    }
    for (; h <= Mtile; h++) {
        const int8_t *restrict arow = A + (size_t)(m0 + h - 1) * Astride + k0;
        for (int g = 0; g < ng; g++)   /* feat_idx_i4(H, 32g+1, h) = g*H*32 + 32*(h-1) */
            i4_pack16(slot + (((size_t)g * H * 32 + 32 * (size_t)(h - 1)) >> 1),
                      arow + (size_t)g * 32);
        for (int c = ng * 32 + 1; c <= Ktile; c++)          /* Ktile%32 tail */
            put_nib(slot, feat_idx_i4(H, c, h), arow[c - 1]);
    }
}

/* packB: row-major B[n0.., k0..] -> the (N/64,K/32,64,32)-nibble int4 weight cube. */
static inline void i4_wt_scatter(uint8_t *restrict slot, const int8_t *restrict B,
                                 size_t Bstride, int n0, int k0, int Ntile, int Ktile)
{
    const int ng = Ktile / 32;
    for (int k = 1; k <= Ntile; k++) {
        const int8_t *restrict brow = B + (size_t)(n0 + k - 1) * Bstride + k0;
        const size_t nbase = wt_idx_i4(Ktile, k, 1);
        for (int g = 0; g < ng; g++)   /* the Kgrp stride is 64*32 nibbles */
            i4_pack16(slot + ((nbase + (size_t)g * 64 * 32) >> 1), brow + (size_t)g * 32);
        for (int c = ng * 32 + 1; c <= Ktile; c++)          /* Ktile%32 tail */
            put_nib(slot, wt_idx_i4(Ktile, k, c), brow[c - 1]);
    }
}


/* fp32 -> bf16 by TRUNCATION of the low 16 bits, which is what the hardware's bf16 MAC
 * consumes -- not a round-to-nearest-even narrowing. Here rather than per path because
 * it is half of the bf16 cube's contract: the cube says where, this says what. */
static inline uint16_t f32_to_bf16(float f) {
    uint32_t b; memcpy(&b, &f, sizeof b); return (uint16_t)(b >> 16);
}

/* int16: the fp16 cube shapes (8-element feature atom, 16 x 32 weight blocks,
 * gemm_weight_index_int16), int32 output in 4-element atoms as int8's. */
static inline size_t feat_idx_i16(int H, int n, int h) { return cube_pos(H, 8, n - 1, h - 1); }
static inline size_t wt_idx_i16(int K, int n, int k)   { return tile_pos(K, 16, 32, n - 1, k - 1); }
static inline size_t out_idx_i16(int H, int n, int h)  { return cube_pos(H, 4, n - 1, h - 1); }

/* tf32: 4-element feature atom, 16 x 16 weight blocks (gemm_weight_index_tf32). The fp32 output
 * is out_idx_i16's cube, the one the int16 and bf16 fp32-out writer uses. */
static inline size_t feat_idx_tf32(int H, int n, int h) { return cube_pos(H, 4, n - 1, h - 1); }
static inline size_t wt_idx_tf32(int K, int n, int k)   { return tile_pos(K, 16, 16, n - 1, k - 1); }

/* ── Row-major <-> cube: the feature scatter and the readbacks ─────────────────────── */

/* packA scatter — the INVERSE of detile_store_f16: one row-major A[m0.., k0..] tile ->
 * NPU input cube. For a fixed row h, group g=(c-1)/8 is 8 CONTIGUOUS fp16 in the
 * row-major source (arow[g*8 .. +7]) AND 8 CONTIGUOUS fp16 in the cube at
 * slot[g*H*8 + 8*(h-1) + 0..7] -> one 128-bit fp16 load -> one 128-bit fp16 store,
 * hoisting the per-element feat_idx divide/mod out of the hot loop (it was the bulk of
 * packA wall time). Bit-identical to the scalar
 * slot[feat_idx(H,c,h)] = A[(m0+h-1)*Astride + (k0+c-1)] it replaces (same elements,
 * same values), so the cosine-sim correctness matrix gates it. */
static inline void cube_feat_scatter_f16(_Float16 *restrict slot, const _Float16 *restrict A,
                                     size_t Astride, int m0, int k0,
                                     int Mtile, int Ktile) {
    const int H = Mtile;
    int h0 = 1;
#if defined(__aarch64__)
    /* Four rows together: their four atoms are one 64-byte line of the cube, so each line
     * is written once, whole. One row at a time writes a quarter of a line per group and
     * comes back for the rest three rows later, with a group stride (H*16 bytes) that can
     * share an L1 set with all the other groups': 1.35-2.9x this order's time on an A76 at
     * H 32-256 [HW sweep 2026-11-30]. */
    const int ngq = Ktile / 8;
    for (; h0 + 3 <= Mtile; h0 += 4) {
        const __fp16 *a = (const __fp16 *)(A + (size_t)(m0 + h0 - 1) * Astride + k0);
        __fp16 *s = (__fp16 *)(slot + 8 * (size_t)(h0 - 1));
        for (int q = 0; q < ngq; q++) {
            __fp16 *d = s + (size_t)q * H * 8;
            const __fp16 *b = a + (size_t)q * 8;
            const float16x8_t v0 = vld1q_f16(b),               v1 = vld1q_f16(b + Astride);
            const float16x8_t v2 = vld1q_f16(b + 2 * Astride), v3 = vld1q_f16(b + 3 * Astride);
            vst1q_f16(d, v0);      vst1q_f16(d + 8, v1);
            vst1q_f16(d + 16, v2); vst1q_f16(d + 24, v3);
        }
        for (int r = 0; r < 4; r++)               /* Ktile%8 tail */
            for (int c = ngq * 8 + 1; c <= Ktile; c++)
                slot[feat_idx(H, c, h0 + r)] = ((const _Float16 *)a)[(size_t)r * Astride + c - 1];
    }
#endif
    for (int h = h0; h <= Mtile; h++) {
        const _Float16 *arow = A + (size_t)(m0 + h - 1) * Astride + k0;
        int g = 0;
#if defined(__aarch64__)
        _Float16 *s = slot + 8 * (size_t)(h - 1);
        const int ng = Ktile / 8;
        for (; g < ng; g++)
            vst1q_f16((__fp16 *)(s + (size_t)g * H * 8),
                      vld1q_f16((const __fp16 *)(arow + (size_t)g * 8)));
        g *= 8;   /* columns already done = ng*8 */
#endif
        for (int c = g + 1; c <= Ktile; c++)   /* scalar tail (and the non-NEON build) */
            slot[feat_idx(H, c, h)] = arow[c - 1];
    }
}

/* One group-wise tile's readback into the fp32 accumulator: facc[m][c] += a*b*(float)v for
 * every element of an Mtile x Ntile int32 output cube (C2=4: element (h, c) at
 * (c/4)*H*4 + 4h + c%4). `bsg` is this tile's columns of the worker's group-major b_scale,
 * so four adjacent columns are four adjacent floats. Per element it is the scalar loop's
 * own arithmetic, a*b rounded and then one fused multiply-add of that into the accumulator,
 * so the vector form writes the same bits. */
static inline void cube_gather_acc_gw_i32(float *restrict facc, int nsub, const int32_t *restrict cube,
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

/* One per-channel tile's readback: an H x W int32 output cube (C2=4) into row-major C, whose
 * rows are `ldc` apart. `add` adds in wrapping 32-bit arithmetic instead of storing. */
static inline void cube_gather_i32(int32_t *restrict C, size_t ldc, const int32_t *restrict cube,
                                   int H, int W, int add)
{
    const int nq = W / 4;
    for (int h = 0; h < H; h++) {
        uint32_t *restrict d = (uint32_t *)C + (size_t)h * ldc;
        const uint32_t *s = (const uint32_t *)cube + 4 * (size_t)h;
#if defined(__aarch64__)
        if (add)
            for (int q = 0; q < nq; q++)
                vst1q_u32(d + 4 * q, vaddq_u32(vld1q_u32(d + 4 * q), vld1q_u32(s + (size_t)q * H * 4)));
        else
            for (int q = 0; q < nq; q++)
                vst1q_u32(d + 4 * q, vld1q_u32(s + (size_t)q * H * 4));
#else
        for (int q = 0; q < nq; q++)
            for (int j = 0; j < 4; j++)
                d[4 * q + j] = (add ? d[4 * q + j] : 0u) + s[(size_t)q * H * 4 + j];
#endif
        for (int c = nq * 4; c < W; c++) {                     /* W%4 tail */
            const uint32_t v = (uint32_t)cube[out_idx_i8(H, c + 1, h + 1)];
            d[c] = (add ? d[c] : 0u) + v;
        }
    }
}

/* One per-channel tile's readback: an H x W int16 output cube (C2=8) added into the int64
 * accumulator, whose rows are `ldc` apart. */
static inline void cube_gather_acc_i16(int64_t *restrict acc, size_t ldc, const int16_t *restrict cube,
                                int H, int W)
{
    const int nq = W / 8;
    for (int h = 0; h < H; h++) {
        int64_t *restrict d = acc + (size_t)h * ldc;
        const int16_t *s = cube + 8 * (size_t)h;
        for (int q = 0; q < nq; q++) {
#if defined(__aarch64__)
            const int16x8_t v = vld1q_s16(s + (size_t)q * H * 8);
            const int32x4_t lo = vmovl_s16(vget_low_s16(v)), hi = vmovl_s16(vget_high_s16(v));
            int64_t *o = d + 8 * q;
            vst1q_s64(o,     vaddw_s32(vld1q_s64(o),     vget_low_s32(lo)));
            vst1q_s64(o + 2, vaddw_s32(vld1q_s64(o + 2), vget_high_s32(lo)));
            vst1q_s64(o + 4, vaddw_s32(vld1q_s64(o + 4), vget_low_s32(hi)));
            vst1q_s64(o + 6, vaddw_s32(vld1q_s64(o + 6), vget_high_s32(hi)));
#else
            for (int j = 0; j < 8; j++) d[8 * q + j] += s[(size_t)q * H * 8 + j];
#endif
        }
        for (int c = nq * 8; c < W; c++)                       /* W%8 tail */
            d[c] += cube[out_idx_i4(H, c + 1, h + 1)];
    }
}

/* One group-wise tile's readback into the fp32 accumulator: the int4 form of cube_gather_acc_gw_i32, facc[m][c] += a*b*(float)v over an int16 cube of eight-element atoms. Per
 * element it is the scalar loop's arithmetic, a*b rounded and then one fused multiply-add of
 * that into the accumulator, so the vector form writes the same bits. `bsg` is this tile's
 * columns of the worker's group-major b_scale. */
static inline void cube_gather_acc_gw_i16(float *restrict facc, int nsub, const int16_t *restrict cube,
                                   int H, int W, int m0, int c0, const float *restrict a_scale,
                                   int nG, int g, const float *restrict bsg)
{
    const int nq = W / 8;
    for (int h = 0; h < H; h++) {
        const float as = a_scale[(size_t)(m0 + h) * nG + g];
        float *restrict frow = facc + (size_t)(m0 + h) * nsub + c0;
        const int16_t *crow = cube + 8 * (size_t)h;
#if defined(__aarch64__)
        const float32x4_t va = vdupq_n_f32(as);
        for (int q = 0; q < nq; q++) {
            const int16x8_t v = vld1q_s16(crow + (size_t)q * H * 8);
            const float32x4_t v0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v)));
            const float32x4_t v1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(v)));
            float *f = frow + 8 * q;
            vst1q_f32(f,     vfmaq_f32(vld1q_f32(f),     vmulq_f32(va, vld1q_f32(bsg + 8 * q)),     v0));
            vst1q_f32(f + 4, vfmaq_f32(vld1q_f32(f + 4), vmulq_f32(va, vld1q_f32(bsg + 8 * q + 4)), v1));
        }
#else
        for (int q = 0; q < nq; q++)
            for (int j = 0; j < 8; j++)
                frow[8 * q + j] += as * bsg[8 * q + j] * (float)crow[(size_t)q * H * 8 + j];
#endif
        for (int c = nq * 8; c < W; c++)                       /* W%8 tail */
            frow[c] += as * bsg[c] * (float)cube[out_idx_i4(H, c + 1, h + 1)];
    }
}

/* One tile's readback: an H x W fp32 output cube (C2=4) added into the double accumulator,
 * whose rows are `ldc` apart. */
static inline void cube_gather_acc_f32(double *restrict acc, size_t ldc, const float *restrict cube,
                                int H, int W)
{
    const int nq = W / 4;
    for (int h = 0; h < H; h++) {
        double *restrict d = acc + (size_t)h * ldc;
        const float *s = cube + 4 * (size_t)h;
        for (int q = 0; q < nq; q++) {
#if defined(__aarch64__)
            const float32x4_t v = vld1q_f32(s + (size_t)q * H * 4);
            double *o = d + 4 * q;
            vst1q_f64(o,     vaddq_f64(vld1q_f64(o),     vcvt_f64_f32(vget_low_f32(v))));
            vst1q_f64(o + 2, vaddq_f64(vld1q_f64(o + 2), vcvt_high_f64_f32(v)));
#else
            for (int j = 0; j < 4; j++) d[4 * q + j] += (double)s[(size_t)q * H * 4 + j];
#endif
        }
        for (int c = nq * 4; c < W; c++)                       /* W%4 tail */
            d[c] += (double)cube[out_idx_i16(H, c + 1, h + 1)];
    }
}

/* ── Planes <-> one channel group of a cube ───────────────────────────────────────
 *
 * A conv entry's tensors are PLANES, [C][H*W], and a cube group holds G channels of every
 * pixel side by side, so here the two ends are a transpose rather than two runs of the
 * same order. Moved one channel at a time, each pass writes one element of every G-wide
 * line, and a line is touched G times. These move G channels of a block of pixels at
 * once: a 16x16 byte or 8x8 halfword transpose (a perfect shuffle, zip rows j and j+n/2,
 * applied log2(n) times) and a four-way de-interleave for the int32 output cube, so each
 * line of the cube is written or read once.
 *
 * `planes[j]` is channel j's plane for j < nc; lanes nc..G-1 of the cube are written 0
 * on the way in and not read on the way out. `npix` pixels are moved, starting at pixel
 * 0 of each plane and of the group. Same bytes as the per-channel loop by construction. */
#if defined(__aarch64__)
static inline void rc_tr16x16_u8(uint8x16_t v[16])
{
#pragma GCC unroll 4
    for (int st = 0; st < 4; st++) {   /* repeat: log2(16) zip stages */
        uint8x16_t n[16];
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) {
            n[2 * j]     = vzip1q_u8(v[j], v[j + 8]);
            n[2 * j + 1] = vzip2q_u8(v[j], v[j + 8]);
        }
#pragma GCC unroll 16
        for (int j = 0; j < 16; j++) v[j] = n[j];
    }
}
static inline void rc_tr8x8_u16(uint16x8_t v[8])
{
#pragma GCC unroll 3
    for (int st = 0; st < 3; st++) {   /* repeat: log2(8) zip stages */
        uint16x8_t n[8];
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
            n[2 * j]     = vzip1q_u16(v[j], v[j + 4]);
            n[2 * j + 1] = vzip2q_u16(v[j], v[j + 4]);
        }
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) v[j] = n[j];
    }
}
#endif

/* planes (bytes) -> a G=16 byte cube group: dst[p*16 + j] = planes[j][p]. */
static inline void rc_planes_to_group16_u8(uint8_t *restrict dst, const uint8_t *const *planes,
                                           int nc, size_t npix)
{
    size_t p = 0;
#if defined(__aarch64__)
    for (; p + 16 <= npix; p += 16) {
        uint8x16_t v[16];
        for (int j = 0; j < 16; j++) v[j] = j < nc ? vld1q_u8(planes[j] + p) : vdupq_n_u8(0);
        rc_tr16x16_u8(v);
        for (int k = 0; k < 16; k++) vst1q_u8(dst + (p + k) * 16, v[k]);
    }
#endif
    for (; p < npix; p++)
        for (int j = 0; j < 16; j++) dst[p * 16 + j] = j < nc ? planes[j][p] : 0;
}

/* a G=16 byte cube group -> planes: planes[j][p] = src[p*16 + j], j < nc. */
static inline void rc_group16_to_planes_u8(uint8_t *const *planes, int nc,
                                           const uint8_t *restrict src, size_t npix)
{
    size_t p = 0;
#if defined(__aarch64__)
    for (; p + 16 <= npix; p += 16) {
        uint8x16_t v[16];
        for (int k = 0; k < 16; k++) v[k] = vld1q_u8(src + (p + k) * 16);
        rc_tr16x16_u8(v);
        for (int j = 0; j < nc; j++) vst1q_u8(planes[j] + p, v[j]);
    }
#endif
    for (; p < npix; p++)
        for (int j = 0; j < nc; j++) planes[j][p] = src[p * 16 + j];
}

/* planes (halfwords) -> a G=8 halfword cube group: dst[p*8 + j] = planes[j][p]. */
static inline void rc_planes_to_group8_u16(uint16_t *restrict dst, const uint16_t *const *planes,
                                           int nc, size_t npix)
{
    size_t p = 0;
#if defined(__aarch64__)
    for (; p + 8 <= npix; p += 8) {
        uint16x8_t v[8];
        for (int j = 0; j < 8; j++) v[j] = j < nc ? vld1q_u16(planes[j] + p) : vdupq_n_u16(0);
        rc_tr8x8_u16(v);
        for (int k = 0; k < 8; k++) vst1q_u16(dst + (p + k) * 8, v[k]);
    }
#endif
    for (; p < npix; p++)
        for (int j = 0; j < 8; j++) dst[p * 8 + j] = j < nc ? planes[j][p] : 0;
}

/* a G=8 halfword cube group -> planes: planes[j][p] = src[p*8 + j], j < nc. */
static inline void rc_group8_to_planes_u16(uint16_t *const *planes, int nc,
                                           const uint16_t *restrict src, size_t npix)
{
    size_t p = 0;
#if defined(__aarch64__)
    for (; p + 8 <= npix; p += 8) {
        uint16x8_t v[8];
        for (int k = 0; k < 8; k++) v[k] = vld1q_u16(src + (p + k) * 8);
        rc_tr8x8_u16(v);
        for (int j = 0; j < nc; j++) vst1q_u16(planes[j] + p, v[j]);
    }
#endif
    for (; p < npix; p++)
        for (int j = 0; j < nc; j++) planes[j][p] = src[p * 8 + j];
}

/* a G=4 int32 cube group -> planes: planes[j][p] = src[p*4 + j], j < nc. */
static inline void rc_group4_to_planes_i32(int32_t *const *planes, int nc,
                                           const int32_t *restrict src, size_t npix)
{
    size_t p = 0;
#if defined(__aarch64__)
    for (; p + 4 <= npix; p += 4) {
        int32x4x4_t v = vld4q_s32(src + p * 4);
        if (nc > 0) vst1q_s32(planes[0] + p, v.val[0]);
        if (nc > 1) vst1q_s32(planes[1] + p, v.val[1]);
        if (nc > 2) vst1q_s32(planes[2] + p, v.val[2]);
        if (nc > 3) vst1q_s32(planes[3] + p, v.val[3]);
    }
#endif
    for (; p < npix; p++)
        for (int j = 0; j < nc; j++) planes[j][p] = src[p * 4 + j];
}

#endif /* ROCKET_CUBE_H */
