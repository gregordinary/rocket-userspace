// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * mock_seam.h — the whole submit seam over host memory, for host-only gates that need a
 * DEVICE rather than a stub: one that reads what the library handed it, writes an answer
 * that depends on it, and can be made to fail. Include it in exactly one translation unit;
 * with every seam symbol defined there the builtin provider never links.
 *
 * TWO COPIES OF EVERY BO. `cpu` is the mapping the library reads and writes; `dev` is what
 * the device sees. rocket_bo_prep copies dev to cpu and rocket_bo_fini copies the lines the
 * CPU changed to dev, so a missing, failed or misplaced sync is a wrong answer here exactly
 * as it is on a part whose caches are not coherent with the NPU.
 *
 * THE DEVICE IS A HASH. A job's answer is a function of its register programs and of the
 * full device copies of the BOs it reads, the regcmd BO excepted (its unused tail holds
 * whatever an earlier job left). It fills every BO the job lists as written. A stale byte in
 * a padding lane therefore moves the answer. The values are not a matmul: a gate compares
 * one run with another. mock_fill picks patterns that are finite as fp16 and as fp32
 * (MOCK_FILL_FLOAT), or integers small enough to accumulate (MOCK_FILL_INT).
 *
 * A program's address words enter the hash as (which listed BO, offset in it), so where a BO
 * landed does not move the answer.
 *
 * Faults: mock_fault_arm(kind, nth) makes the nth later call of that kind fail, once. A
 * failed sync moves no bytes.
 */
#ifndef MOCK_SEAM_H
#define MOCK_SEAM_H

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "rocket_npu.h"

#define MOCK_MAX_BO    65536
#define MOCK_MAX_FD    512
#define MOCK_FD_BASE   1000
#define MOCK_SLOT      (8ull << 20)
#define MOCK_SLOTS     400                 /* of 8 MiB: all below 4 GiB */
#define MOCK_BASE      0x2A000000ull       /* far from any value a register field takes */

enum mock_fault { MOCK_FAULT_NONE, MOCK_FAULT_PREP, MOCK_FAULT_FINI, MOCK_FAULT_ALLOC,
                  MOCK_FAULT_IOVA, MOCK_FAULT_SUBMIT, MOCK_FAULT_KINDS };
enum { MOCK_FILL_FLOAT, MOCK_FILL_INT };

struct mock_bo {
    uint8_t *cpu, *dev, *snap;
    size_t   len, size;                    /* page-rounded, as asked */
    uint64_t iova;
    int      fd, slot, nslot, live;
};
static struct mock_bo mock_bos[MOCK_MAX_BO];   /* handle h is mock_bos[h - 1] */
static _Atomic uint32_t mock_nbo;
static uint8_t  mock_slots[MOCK_MAX_FD][MOCK_SLOTS];
static int      mock_nfd;
static int      mock_fill = MOCK_FILL_FLOAT;
static uint64_t mock_submits, mock_tasks;
static uint64_t mock_calls[MOCK_FAULT_KINDS];   /* calls of each kind since mock_reset_calls */
static int      mock_fault_kind, mock_faulted;
static uint64_t mock_fault_at;
static _Atomic int mock_highiova_submits;          /* submits naming a BO past 4 GiB */
static uint64_t mock_lost;                      /* bytes a prep discarded: CPU writes never flushed */
static int      mock_ranges;                    /* answer of rocket_bo_ranges_supported */
static int      mock_batched;                   /* answer of the batched-submit probes */
static pthread_mutex_t mock_mu = PTHREAD_MUTEX_INITIALIZER;

static __attribute__((unused)) void mock_reset_calls(void)
{
    memset(mock_calls, 0, sizeof mock_calls);
    mock_fault_kind = MOCK_FAULT_NONE;
    mock_faulted = 0;
    mock_highiova_submits = 0;
    mock_lost = 0;
}
static __attribute__((unused)) void mock_fault_arm(int kind, uint64_t nth)
{
    mock_reset_calls();
    mock_fault_kind = kind;
    mock_fault_at = nth;
}
/* Free what is still allocated and start the handles and the fds over, so the next run's
 * addresses are the last one's. Returns the number of BOs that were live: what a run whose
 * contexts are all freed leaked. */
static __attribute__((unused)) int mock_restart(void)
{
    int leaked = 0;
    for (uint32_t i = 0; i < mock_nbo; i++)
        if (mock_bos[i].live) {
            munmap(mock_bos[i].cpu, 3 * mock_bos[i].len);
            mock_bos[i].live = 0;
            leaked++;
        }
    mock_nbo = 0;
    mock_nfd = 0;
    memset(mock_slots, 0, sizeof mock_slots);
    return leaked;
}
/* Count one call; 1 when it is the one armed to fail. Caller holds mock_mu. */
static int mock_hit(int kind)
{
    uint64_t n = mock_calls[kind]++;
    if (mock_fault_kind == kind && n == mock_fault_at) { mock_faulted = 1; return 1; }
    return 0;
}

int rocket_open(void)
{
    pthread_mutex_lock(&mock_mu);
    int fd = mock_nfd < MOCK_MAX_FD ? MOCK_FD_BASE + mock_nfd++ : -EMFILE;
    pthread_mutex_unlock(&mock_mu);
    return fd;
}
void rocket_close(int fd) { (void)fd; }

int rocket_bo_alloc(int fd, size_t size, rocket_bo *bo)
{
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    memset(bo, 0, sizeof *bo);
    if (fd < MOCK_FD_BASE || fd >= MOCK_FD_BASE + MOCK_MAX_FD || size == 0) return -EINVAL;
    const size_t len = (size + pg - 1) / pg * pg;
    const int need = (int)((len + MOCK_SLOT - 1) / MOCK_SLOT), f = fd - MOCK_FD_BASE;
    pthread_mutex_lock(&mock_mu);
    const int fail = mock_hit(MOCK_FAULT_ALLOC), high = mock_hit(MOCK_FAULT_IOVA);
    int at = -1;
    if (!fail && mock_nbo < MOCK_MAX_BO)
        for (int s = 0, run = 0; s < MOCK_SLOTS; s++) {
            run = mock_slots[f][s] ? 0 : run + 1;
            if (run == need) { at = s - need + 1; break; }
        }
    if (at < 0) { pthread_mutex_unlock(&mock_mu); return -ENOMEM; }
    memset(&mock_slots[f][at], 1, (size_t)need);
    const uint32_t h = ++mock_nbo;
    pthread_mutex_unlock(&mock_mu);

    uint8_t *m = mmap(NULL, 3 * len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) { perror("mock mmap"); abort(); }
    struct mock_bo *b = &mock_bos[h - 1];
    *b = (struct mock_bo){ .cpu = m, .dev = m + len, .snap = m + 2 * len, .len = len,
                           .size = size, .iova = MOCK_BASE + (uint64_t)at * MOCK_SLOT, .fd = fd,
                           .slot = at, .nslot = need, .live = 1 };
    if (high) b->iova = 0xFFFFF000ull + 0x1000ull - (len > pg ? pg : 0);
    bo->handle = h;
    bo->dma_address = b->iova;
    bo->size = size;
    bo->ptr = b->cpu;
    return 0;
}

int rocket_bo_alloc32(int fd, size_t size, rocket_bo *bo)
{
    int rc = rocket_bo_alloc(fd, size, bo);
    if (rc) return rc;
    if ((bo->dma_address + size - 1) >> 32) { rocket_bo_free(fd, bo); return ROCKET_E_DEVICE; }
    return 0;
}

int rocket_bo_ensure32(int fd, rocket_bo *bo, size_t need)
{
    if (bo->handle && bo->size >= need) return 0;
    rocket_bo_free(fd, bo);
    int rc = rocket_bo_alloc32(fd, need, bo);
    return rc == 0 ? 1 : rc;
}

void rocket_bo_free(int fd, rocket_bo *bo)
{
    (void)fd;
    if (!bo || !bo->handle) return;
    pthread_mutex_lock(&mock_mu);
    struct mock_bo *b = bo->handle <= mock_nbo ? &mock_bos[bo->handle - 1] : NULL;
    if (b && b->live) {
        memset(&mock_slots[b->fd - MOCK_FD_BASE][b->slot], 0, (size_t)b->nslot);
        munmap(b->cpu, 3 * b->len);
        b->live = 0;
    }
    pthread_mutex_unlock(&mock_mu);
    memset(bo, 0, sizeof *bo);
}

static struct mock_bo *mock_get(uint32_t h)
{
    if (h == 0 || h > mock_nbo || !mock_bos[h - 1].live) {
        fprintf(stderr, "mock: a dead or unknown BO handle %u\n", h);
        abort();
    }
    return &mock_bos[h - 1];
}

/* An invalidate. A line the CPU changed since the last sync loses the change, which is what
 * a cache invalidate does to a dirty line; mock_lost counts it. */
static void mock_sync_for_cpu(struct mock_bo *b, uint64_t off, uint64_t n)
{
    if (memcmp(b->cpu + off, b->snap + off, n)) {
        uint64_t lost = 0;
        for (uint64_t o = off; o < off + n; o++) lost += b->cpu[o] != b->snap[o];
        pthread_mutex_lock(&mock_mu);
        mock_lost += lost;
        pthread_mutex_unlock(&mock_mu);
    }
    memcpy(b->cpu + off, b->dev + off, n);
    memcpy(b->snap + off, b->dev + off, n);
}
/* Writes back the 64-byte lines the CPU changed since the last sync of them, and no other:
 * a clean never overwrites device data with a line the CPU did not touch. */
static void mock_sync_for_dev(struct mock_bo *b, uint64_t off, uint64_t n)
{
    for (uint64_t o = off; o < off + n; o += 64) {
        uint64_t k = off + n - o < 64 ? off + n - o : 64;
        if (memcmp(b->cpu + o, b->snap + o, k)) {
            memcpy(b->dev + o, b->cpu + o, k);
            memcpy(b->snap + o, b->cpu + o, k);
        }
    }
}

int rocket_bo_prep(int fd, rocket_bo *bo, int dir, uint64_t timeout_ns)
{
    (void)fd; (void)dir;
    pthread_mutex_lock(&mock_mu);
    struct mock_bo *b = mock_get(bo->handle);
    int fail = mock_hit(MOCK_FAULT_PREP);
    pthread_mutex_unlock(&mock_mu);
    if (fail) return timeout_ns ? -ETIMEDOUT : -EIO;
    mock_sync_for_cpu(b, 0, b->len);
    return 0;
}
int rocket_bo_fini(int fd, rocket_bo *bo)
{
    (void)fd;
    pthread_mutex_lock(&mock_mu);
    struct mock_bo *b = mock_get(bo->handle);
    int fail = mock_hit(MOCK_FAULT_FINI);
    pthread_mutex_unlock(&mock_mu);
    if (fail) return -EIO;
    mock_sync_for_dev(b, 0, b->len);
    return 0;
}
int rocket_bo_prep_ranges(int fd, rocket_bo *bo, const rocket_bo_range *r, unsigned n,
                          uint64_t timeout_ns)
{
    if (!n || !r || !mock_ranges) return rocket_bo_prep(fd, bo, 0, timeout_ns);
    pthread_mutex_lock(&mock_mu);
    struct mock_bo *b = mock_get(bo->handle);
    int fail = mock_hit(MOCK_FAULT_PREP);
    pthread_mutex_unlock(&mock_mu);
    if (fail) return timeout_ns ? -ETIMEDOUT : -EIO;
    for (unsigned i = 0; i < n; i++) mock_sync_for_cpu(b, r[i].offset, r[i].size);
    return 0;
}
int rocket_bo_fini_ranges(int fd, rocket_bo *bo, const rocket_bo_range *r, unsigned n)
{
    if (!n || !r || !mock_ranges) return rocket_bo_fini(fd, bo);
    pthread_mutex_lock(&mock_mu);
    struct mock_bo *b = mock_get(bo->handle);
    int fail = mock_hit(MOCK_FAULT_FINI);
    pthread_mutex_unlock(&mock_mu);
    if (fail) return -EIO;
    for (unsigned i = 0; i < n; i++) mock_sync_for_dev(b, r[i].offset, r[i].size);
    return 0;
}

int rocket_bo_ranges_supported(void)       { return mock_ranges; }
int rocket_batched_submit_supported(void)  { return mock_batched; }
int rocket_batched_submit_native(void)     { return 0; }
int rocket_ppu_done_supported(void)        { return 1; }   /* else the PPU entries take the host */
int rocket_no_dpu_done_supported(void)     { return 0; }
int rocket_batch_completion_tracked(void)  { return 1; }
int rocket_submit_batch_atomic(void)       { return 1; }

static uint64_t mock_mix(uint64_t h, uint64_t v)
{
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xFF51AFD7ED558CCDull;
    return h ^ (h >> 32);
}
/* An input BO: its nonzero words and where they sit, so that a BO of another size holding the
 * same bytes is the same input. */
static uint64_t mock_hash_bo(uint64_t h, const uint8_t *p, size_t n)
{
    for (size_t i = 0; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        if (w) h = mock_mix(mock_mix(h, i), w);
    }
    return h;
}
static __attribute__((unused)) uint64_t mock_hash(uint64_t h, const uint8_t *p, size_t n)
{
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = mock_mix(h, w); }
    for (; i < n; i++) h = mock_mix(h, p[i]);
    return h;
}

/* The job: hash the programs and the inputs, then fill the outputs. */
static int mock_submit(int fd, const rocket_task_desc *tasks, uint32_t n_tasks,
                       const uint32_t *in, uint32_t n_in, const uint32_t *out, uint32_t n_out)
{
    pthread_mutex_lock(&mock_mu);
    mock_submits++;
    mock_tasks += n_tasks;
    int fail = mock_hit(MOCK_FAULT_SUBMIT);
    uint32_t rc_h = 0;
    for (uint32_t i = 0; i < n_in + n_out; i++) {
        const struct mock_bo *b = mock_get(i < n_in ? in[i] : out[i - n_in]);
        if (b->iova + b->size > (1ull << 32)) mock_highiova_submits++;
    }
    pthread_mutex_unlock(&mock_mu);
    if (fail) return -EIO;

    uint64_t h = 0x1234567;
    for (uint32_t t = 0; t < n_tasks; t++) {
        const uint64_t at = tasks[t].regcmd, n = (uint64_t)tasks[t].regcmd_count * 8;
        const struct mock_bo *rc = NULL;
        for (uint32_t i = 0; i < n_in && !rc; i++) {
            const struct mock_bo *b = mock_get(in[i]);
            if (at >= b->iova && at + n <= b->iova + b->len) { rc = b; rc_h = in[i]; }
        }
        if (!rc) {
            if (mock_highiova_submits) return -EINVAL;
            fprintf(stderr, "mock: task %u's program at 0x%llx is in no input BO\n", t,
                    (unsigned long long)at);
            abort();
        }
        for (uint64_t k = 0; k < n; k += 8) {
            uint64_t w;
            memcpy(&w, rc->dev + (at - rc->iova) + k, 8);
            const uint32_t v = (uint32_t)(w >> 16);       /* a regcmd word's 32-bit value */
            for (uint32_t i = 0; i < n_in + n_out; i++) {
                const struct mock_bo *b = mock_get(i < n_in ? in[i] : out[i - n_in]);
                if (v >= b->iova && v < b->iova + b->len) {
                    w = (w & ~0x0000FFFFFFFF0000ull) | (uint64_t)(uint32_t)(v - b->iova) << 16;
                    h = mock_mix(h, i + 1);
                    break;
                }
            }
            h = mock_mix(h, w);
        }
    }
    for (uint32_t i = 0; i < n_in; i++)
        if (in[i] != rc_h) {
            const struct mock_bo *b = mock_get(in[i]);
            h = mock_hash_bo(mock_mix(h, i), b->dev, b->len);
        }
    for (uint32_t o = 0; o < n_out; o++) {
        struct mock_bo *b = mock_get(out[o]);
        for (size_t i = 0; i + 4 <= b->size; i += 4) {
            uint64_t w = mock_mix(h + o, i);
            uint32_t v = mock_fill == MOCK_FILL_FLOAT
                       ? ((uint32_t)w & 0x8FFF8FFFu) | 0x30003000u
                       : (uint32_t)((int32_t)(w << 40 >> 32) >> 12);
            memcpy(b->dev + i, &v, 4);
        }
    }
    (void)fd;
    return 0;
}

int rocket_submit_matmul_flags(int fd, const rocket_bo *regcmd_bo, uint32_t regcmd_count,
                               const uint32_t *in, uint32_t n_in, const uint32_t *out,
                               uint32_t n_out, uint32_t job_flags)
{
    (void)job_flags;
    rocket_task_desc t = { (uint32_t)regcmd_bo->dma_address, regcmd_count };
    return mock_submit(fd, &t, 1, in, n_in, out, n_out);
}
int rocket_submit_matmul(int fd, const rocket_bo *regcmd_bo, uint32_t regcmd_count,
                         const uint32_t *in, uint32_t n_in, const uint32_t *out,
                         uint32_t n_out, uint32_t timeout_ms)
{
    (void)timeout_ms;
    return rocket_submit_matmul_flags(fd, regcmd_bo, regcmd_count, in, n_in, out, n_out, 0u);
}
int rocket_submit_tasks_flags(int fd, const rocket_task_desc *tasks, uint32_t n_tasks,
                              const uint32_t *in, uint32_t n_in, const uint32_t *out,
                              uint32_t n_out, uint32_t job_flags)
{
    (void)job_flags;
    return mock_submit(fd, tasks, n_tasks, in, n_in, out, n_out);
}
int rocket_submit_tasks(int fd, const rocket_task_desc *tasks, uint32_t n_tasks,
                        const uint32_t *in, uint32_t n_in, const uint32_t *out, uint32_t n_out)
{
    return mock_submit(fd, tasks, n_tasks, in, n_in, out, n_out);
}
size_t rocket_submit_scratch_size(uint32_t max_tasks) { return (size_t)max_tasks * 64u + 64u; }
int rocket_submit_tasks_pre(int fd, void *scratch, const rocket_task_desc *tasks,
                            uint32_t n_tasks, const uint32_t *in, uint32_t n_in,
                            const uint32_t *out, uint32_t n_out, uint32_t job_flags)
{
    (void)scratch; (void)job_flags;
    return mock_submit(fd, tasks, n_tasks, in, n_in, out, n_out);
}
int rocket_submit_jobs(int fd, const rocket_job_desc *jobs, uint32_t n_jobs)
{
    for (uint32_t j = 0; j < n_jobs; j++) {
        int rc = mock_submit(fd, jobs[j].tasks, jobs[j].n_tasks, jobs[j].in_handles,
                             jobs[j].n_in, jobs[j].out_handles, jobs[j].n_out);
        if (rc) return rc;
    }
    return 0;
}
uint64_t rocket_submit_ioctl_count(void) { return mock_submits; }
uint64_t rocket_submit_task_count(void)  { return mock_tasks; }
void     rocket_submit_counters_reset(void)
{
    pthread_mutex_lock(&mock_mu);
    mock_submits = mock_tasks = 0;
    pthread_mutex_unlock(&mock_mu);
}

#endif /* MOCK_SEAM_H */
