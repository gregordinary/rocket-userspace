// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * rocket_attn_internal.h — the attention paths' host softmax, exposed for its gate.
 */
#ifndef ROCKET_ATTN_INTERNAL_H
#define ROCKET_ATTN_INTERNAL_H

/* A row-wise softmax of [M][N] fp16 scores; in and out may be one buffer. The exponentials are
 * held in fp32 until the row is normalized, so each output is rounded to fp16 once. A NaN score
 * makes the row NaN only where expf would: it never becomes the row's maximum. */
void rkt_host_softmax_rows(int M, int N, const _Float16 *in, _Float16 *out);

#endif
