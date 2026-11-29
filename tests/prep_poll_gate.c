// SPDX-License-Identifier: MIT
// Copyright (C) 2026 The rocket-userspace authors
/*
 * prep_poll_gate.c — host-only GATE: a wait in the builtin provider survives a signal and spins
 * where ROCKET_BUSY_POLL asks it to, in both of its forms.
 *
 * The kernel's fence wait is interruptible, so a PREP ioctl returns EINTR when a signal lands
 * in it, and the provider must retry. The busy poll issues that ioctl over and over with a zero
 * deadline, so it meets the signal far more often than the one blocking call it stands in for.
 *
 * ioctl() is the test's own (the link wraps it): it identifies itself as a `rocket` device at
 * interface 1.5, and answers each PREP from a script. ROCKET_DEV names /dev/null, which opens.
 *
 * No NPU and no device file. Exit 0 or 1, never skips.
 */
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libdrm/drm.h>
#include <drm/rocket_accel.h>

#include "rocket_npu.h"
#include "rocket_log.h"

#ifndef DRM_IOCTL_ROCKET_PREP_BO_RANGES
#define DRM_ROCKET_PREP_BO_RANGES 0x04
struct drm_rocket_prep_bo_ranges {
    __u32 handle, range_count;
    __u64 ranges;
    __s64 timeout_ns;
    __u64 reserved;
};
#define DRM_IOCTL_ROCKET_PREP_BO_RANGES \
    DRM_IOW(DRM_COMMAND_BASE + DRM_ROCKET_PREP_BO_RANGES, struct drm_rocket_prep_bo_ranges)
#endif

/* The interface minor stands as reported: the probe's sysfs half is not what is under test. */
int __wrap_rocket_sysfs_trusted_minor(int minor, const char *root);
int __wrap_rocket_sysfs_trusted_minor(int minor, const char *root) { (void)root; return minor; }

static int script[16], n_script, at;          /* errno per PREP, 0 to succeed */
static int n_whole, n_ranged, n_polls;        /* PREPs of each form; those with a zero deadline */

int __wrap_ioctl(int fd, unsigned long req, ...);
int __wrap_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    (void)fd;
    if (req == DRM_IOCTL_VERSION) {
        struct drm_version *v = arg;
        v->version_major = 1;
        v->version_minor = 5;
        if (v->name && v->name_len >= 6) memcpy(v->name, "rocket", 6);
        return 0;
    }
    __s64 deadline;
    if (req == DRM_IOCTL_ROCKET_PREP_BO) {
        n_whole++;
        deadline = ((struct drm_rocket_prep_bo *)arg)->timeout_ns;
    } else if (req == DRM_IOCTL_ROCKET_PREP_BO_RANGES) {
        n_ranged++;
        deadline = ((struct drm_rocket_prep_bo_ranges *)arg)->timeout_ns;
    } else {
        errno = ENOTTY;
        return -1;
    }
    if (deadline == 0) n_polls++;
    const int e = at < n_script ? script[at++] : 0;
    if (e) { errno = e; return -1; }
    return 0;
}

static int bad;
static void expect(const char *what, int ok) { if (!ok) { printf("FAIL %s\n", what); bad = 1; } }

static int run(int ranged, long spin_us, const int *s, int n)
{
    rocket_bo bo = { .handle = 7, .size = 4096 };
    const rocket_bo_range r = { 64, 128 };
    memcpy(script, s, (size_t)n * sizeof *s);
    n_script = n;
    at = n_whole = n_ranged = n_polls = 0;
    rocket_busy_poll_set_us(spin_us);
    return ranged ? rocket_bo_prep_ranges(3, &bo, &r, 1, 1000000000ull)
                  : rocket_bo_prep(3, &bo, 0, 1000000000ull);
}

static void quiet(rocket_log_level l, const char *t, void *u) { (void)l; (void)t; (void)u; }

int main(void)
{
    setenv("ROCKET_DEV", "/dev/null", 1);
    rocket_log_set_callback(quiet, NULL);
    expect("the ranged form is available", rocket_bo_ranges_supported() == 1);

    const int busy_sig_ok[] = { EBUSY, EINTR, EBUSY, 0 };
    const int sig_ok[] = { EINTR, EINTR, 0 };
    const int busy_fail[] = { EBUSY, EIO };
    for (int ranged = 0; ranged < 2; ranged++) {
        const char *f = ranged ? "ranged" : "whole";
        char w[96];
        snprintf(w, sizeof w, "%s: a signal in the blocking wait is retried", f);
        expect(w, run(ranged, 0, sig_ok, 3) == 0 && n_polls == 0);
        snprintf(w, sizeof w, "%s: a signal in the spin is retried", f);
        expect(w, run(ranged, 1000000, busy_sig_ok, 4) == 0);
        snprintf(w, sizeof w, "%s: the spin polls", f);
        expect(w, n_polls == 4);
        /* A whole-BO probe under a ranged wait would invalidate lines outside its ranges. */
        snprintf(w, sizeof w, "%s: every probe is the caller's own form", f);
        expect(w, ranged ? n_whole == 0 : n_ranged == 0);
        snprintf(w, sizeof w, "%s: a real failure in the spin is returned", f);
        expect(w, run(ranged, 1000000, busy_fail, 2) == -EIO);
    }
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}
