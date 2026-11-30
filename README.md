# rocket-userspace: `librocketnpu`

## AI disclosure

Except for the prior work it builds on, rocket-userspace was developed by AI, primarily Claude.
Human involvement was mostly limited to setting project goals and providing hardware access.
rocket-userspace is a side project for curiosity's sake, and it comes with no guarantee of
quality, accuracy, or update frequency.

## About rocket-userspace

A userspace driver, tiled/multicore matmul and on-NPU op library for Rockchip NPUs, built on
the mainline `rocket` DRM-accel driver. It is validated on the RK3588 and runs a growing
subset on the RK3576. Other Rockchip NPUs follow as their machine parameters are confirmed
on-device.

`librocketnpu` is a self-contained C library in three layers: a thin device shim over
`/dev/accel/accel0`, a tiled/multicore/resident matmul, and an on-NPU op library. It builds
and runs on its own, as the substrate for custom NPU compute. The `ggml-rocket` ggml backend,
the `tflite-rocket` delegate and the `ort-rocket` execution provider link it.

The `rocket` driver is a generic register-command submitter (`CREATE_BO` / `SUBMIT` /
`PREP_BO` / `FINI_BO`). It runs whatever register program it is handed, so op coverage is a
userspace matter. The library emits its own matmul register programs and the kernel runs
them, where a matmul is a 1×1 convolution over the NVDLA-style CNA→CORE→DPU blocks.
Gemma-4-12B prefill runs on the NPU through this path, and the frontends run decode, an M=1
GEMV, on the CPU ([Decode](#decode)).

## Operations

- **Matmul**: tiled, K-accumulating, fanned across the 3 NPU cores, weights resident. Runs
  in fp16, int8, int4, bf16 and tf32, plus bit-exact int16 via int8 byte-decomposition.
  A single int16 task writes int32 natively, saturating.
- **Convolution**: general `CONV_2D` with depthwise, transpose and resize.
- **Pooling and reductions**: Max and Average pool, spatial and feature-axis reductions,
  cumsum.
- **Activations**: the DPU LUT family (sigmoid, tanh, SiLU, GELU, sqrt, rsqrt, reciprocal,
  exp, softplus, mish, abs, ELU, SELU, LeakyReLU, PReLU), plus elementwise
  add/sub/mul/div/max/min/clip.
- **Transformer and Whisper primitives**: RMSNorm, LayerNorm, softmax, gated FFN,
  multi-head self-attention, and a full encoder block. Together they run a
  Whisper/transformer encoder block end to end on the NPU.
- **Resident encoders**: whole models with their weights packed once, for SigLIP, SAM and
  ModernBERT. The ModernBERT encoder takes a batch of variable-length sequences.

[API.md](API.md) is the function reference for the entry points a caller uses, per dtype and
op. The headers under `include/` declare every public function and state each one's full
contract.

## Terms

The register-level vocabulary the rest of this document uses. The first three count
different things, and conflating them is the common mistake:

| Term | What it means here |
|---|---|
| Submit | One `ROCKET_SUBMIT` ioctl. It costs one syscall, one fence and one IOMMU attach. |
| Task | One register program inside a submit. A submit contains one task or many. |
| Kick | One hardware start of the datapath, and one completion interrupt. On-chip state lives inside a kick and clears between kicks. |
| regcmd | The register program itself: the CNA, CORE and DPU register writes the kernel replays. |
| CNA, CORE, DPU | The three datapath blocks a program drives in sequence. Feature and weight fetch, the MAC array, then post-processing and write-out. |
| CBUF | The on-chip buffer the CNA fills. Tile sizes are chosen to fit it. |
| Cube layout | The NPU's native tensor format. The host scatters row-major data into it and de-tiles the result. |
| Resident weights | Weights left in device memory across calls, so a repeated layer packs them once. |
| Prefill, decode | The two LLM phases. Prefill processes the prompt as a batched GEMM. Decode generates one token a step, an `M=1` GEMV. |
| The submit seam | The `rocket_*` symbols every kernel interaction goes through, and the swap point for a non-mainline driver. |
| SPLL | The PLL in the RK3588's secure bus clock unit that clocks the center interconnect, the path the NPU reads DDR through. Only the boot loader programs it ([Boot loader](#boot-loader)). |

Submits, tasks and kicks vary independently, which is what makes them worth separating:

| Path | Submits | Tasks | Kicks |
|---|---:|---:|---:|
| Default convolution, one job per tile | n | n | n |
| Default matmul, up to 64 tiles a job, gapped | ⌈n/64⌉ | n | n |
| `ROCKET_BATCH_SUBMIT=1`, self-chained, fp16 matmul | ⌈n/64⌉ | n | ⌈n/64⌉ |
| `ROCKET_CONV_BATCH=1`, gapped, int8 | 1 | n | n |

The two matmul rows cost the same syscalls and run the same programs, and differ only in
kicks. On-chip state lives inside one kick, so a self-chained task can read what an earlier
task in the same kick just wrote. `ROCKET_KACC_CHAIN` depends on that read-after-write.
Independent int8 tasks are bit-exact either way, gapped or chained.

## Requirements

- An RK3588 board. It is the only fully validated target, and
  [Hardware support](#hardware-support) has the rest.
- A mainline kernel with the `rocket` DRM-accel driver, developed against ~v7.1, with
  the device node `/dev/accel/accel0` present. Confirm with `ls /dev/accel/accel0` and
  `lsmod | grep rocket`, where the module is named `rocket`.
- The `drm/rocket_accel.h` uAPI header, which is in `/usr/include/drm` on a kernel with
  `rocket`. CMake checks for it at configure time. Only the built-in submit provider needs
  it, because a BSP-kernel board has no mainline `rocket` uAPI and supplies its own provider
  instead. See [Submit provider](#submit-provider).
- libdrm and pthreads. No ML-framework dependency.
- Privilege to open the accel node. Run as a user in the node's group, or with `sudo -E`,
  where the `-E` preserves the `ROCKET_*` environment variables that plain `sudo` strips.

### The RK3576 power-management rule

Install `udev/99-rocket-npu-pm.rules` on the RK3576.

On the RK3576, a program that writes a wide output element through a partial output stage
leaves the next submit writing nothing. The next submit completes normally, and nothing
reports the missing output. On the defaults only the fp16 packed-image first convolution, at
four or fewer input channels, does it. The older int32 matmul writers
(`ROCKET_RK3576_I32_DENSE=0`) and the fp16 convolution's fp16 writer
(`ROCKET_RK3576_FP16_F32OUT=0`) do it too. The runtime-PM autosuspend clears the condition by
cycling the NPU power domain.

The library drives that cycle itself rather than waiting out the driver's 50 ms timer.
Driving it needs write access to one sysfs file. The rule gives that file to the group that
already owns `/dev/accel/accel0`, so it grants nothing to anyone who could not already submit
NPU work. Without the rule the library falls back to waiting, and an fp16 224×224 stem costs
226 ms instead of 13.8 ms. The RK3588 has no such hazard and needs no rule.

### Clock

The NPU boots at 200 MHz and the library is correct there. Above 200 MHz the RK3588's NPU
clock comes from a PVTPLL, a ring oscillator whose frequency follows the rail voltage. A
requested rate is therefore not the running clock.

Apply the `patches/rocket` clock and voltage patches and load the module with
`rocket_npu_clk_hz=900000000`. On a Turing RK1's 0.80 V rail that request runs at 928 MHz. It
held 922-928 MHz through 15 minutes of continuous load, at a 49 °C peak, with every matmul
bit-exact. A second RK1 runs the same request at 1028 MHz, so each RK3588 figure below states
the clock its board ran at. The patches also trim dispatch latency.

The share of a call's device time that scales with the NPU clock depends on the boot loader
([Boot loader](#boot-loader)). With SPLL programmed, ~70% of one core's fp16 matmul device time
at `512×3840×4096` scales with the clock at 1028 MHz. With SPLL unprogrammed, ~39% of the
whole-tile fp16 program's device time on two cores scales with it at ~816 MHz (the 600 MHz
request). A call dominated by its weight read gains 1.02x from 905 to 1028 MHz, the 600 and
900 MHz requests on the second RK1 [HW sweep 2026-11-21]. The RK3576 figures state their own
clock, which the board's device tree assigns.

> [!CAUTION]
> With the NPU cores pinned on (`power/control=on`), an `rmmod` at the 900 MHz request
> hard-locks the board, and only a power cycle recovers it. Unload the module only while all
> three cores are runtime-suspended.

### Boot loader

On the RK3588, the NPU's DDR read rate depends on the boot loader. The NPU reads DDR through
the center interconnect, whose clock, `aclk_center_root`, runs from SPLL. Linux describes SPLL as
a fixed 702 MHz clock and neither programs nor measures it. Behind a boot loader that leaves it
unprogrammed, the NPU reads DDR at half the rate. The NPU's output writes and the CPU's reads
keep their rate [HW sweep 2026-11-21].

| Boot loader | SPLL |
|---|---|
| Mainline U-Boot v2026.07 and v2026.10, Turing RK1, eMMC boot | Not programmed [HW sweep] |
| Other mainline U-Boot from v2026.01 to v2027.01-rc1, where no SPL device requests a secure bus clock | Not programmed [expected] |
| Mainline U-Boot with commit `514663543ecf`, first released in v2027.01-rc2 | Programmed [HW sweep] |
| Armbian's `2026.07_armbian` build for the Turing RK1 | Programmed [HW sweep] |

With SPLL programmed, a read-dominated call runs up to 1.98x as fast, and three cores stream
1.7x as fast. Work that host time or output writes bound gains less: LLM prefill through
`ggml-rocket` gains 1.01-1.11x, and a Whisper encoder 0.99-1.03x [HW sweep 2026-11-21].

**Conditions:** Turing RK1, kernel 7.3.3, `rocket` 1.3.0, the 900 MHz request (1028 MHz on that
board), CPU governor `performance`, DDR at 2112 MHz. Each ratio compares two boot loaders on one
board. Measured 2026-11-21.

> [!CAUTION]
> `clk_summary` reports SPLL and `aclk_center_root` at 702 MHz whether or not the boot loader
> programmed SPLL. To check a board, time a weight read on one core with
> `sudo -E build/gemv_bw_probe int8 4096 4096`. It streams about 10.4 GB/s with SPLL
> programmed, and about 5.4 GB/s without.

## Quickstart

Build the static library and run the correctness tests. They pass off-device, because the
tests that need the NPU skip:

```sh
cmake -S . -B build && cmake --build build -j
ctest --test-dir build
```

Call it from C. Open the device, run one fp16 matmul, close it:

```c
#include "rocket_npu.h"
#include "rocket_matmul.h"

int fd = rocket_open();                       /* opens /dev/accel/accel0 (needs privilege) */
/* C[M,N] = A[M,K] . B[N,K]^T, row-major fp16; requires M%4, K%32, N%16 */
rocket_matmul_fp16(fd, M, K, N, A, B, C);
rocket_close(fd);
```

Link against the `rocketnpu::rocketnpu` CMake target. [API.md](API.md) has the multicore,
resident-weight and int8/int4/bf16/tf32 entry points, and the conv, activation and
transformer op library.

## Hardware support

### RK3588

The RK3588 (rknpu v2, 3 NPU cores) is the full target: every datatype, the whole op library,
and every correctness test under `tests/` bit-exact.

### RK3576

The RK3576 (2 cores) runs a growing subset through its own encoder. `CONV_2D` is bit-exact
there, direct at int8 and fp16 and depthwise at int8. The int8 matmul,
`rocket_matmul_int8_rk3576()`, is bit-exact too. Int8 pooling and the int8 LUT activations
have their own RK3576 entries.

Three of that matmul's properties are the RK3588's inverted, and a caller porting between
the two must expect all three:

- int8 is the default matmul precision here. One int8 task contracts up to 6144 input
  channels. A caller choosing K for speed keeps it at or below 4608. Past 4992 the output
  tile drops from 1024 channels to 32, which multiplies the submit count by 32 at M 512 and
  N 2048.
- The M axis has no alignment constraint, so `M=1` is correct.
- The output is int8 through the DPU's requant rather than raw int32.

`rocket_matmul_int8_rk3576()` refuses a K of 6176 or more with `ROCKET_E_UNSUPPORTED`. For a
larger K, `rocket_matmul_int8_rk3576_i32()` returns the raw int32 product, splitting K and
summing the partials on the host. It runs on a dense writer that programs only the real
output channels and leaves the next submit unaffected. A call at 8×64×32 takes 1.0 ms, where
the older writers behind `ROCKET_RK3576_I32_DENSE=0` take 106.9 ms (`rocket` 1.6.0,
2026-09-30).

`rocket_matmul_fp16_rk3576()` is the fp16 matmul, with fp32 output. It is a different register
program from the fp16 convolution, and it contracts the whole of K in one task. It accepts K up
to 6144, N up to 8192 and M up to 2048. One task holds as many rows as fit the CBUF, 85 at
K 1536, so a larger M runs as several tasks in one submit. It is exact against a CPU reference
up to 2048×1536×256 (`tests/rk3576_mm_fp16_gate`). Its output leaves the next submit
unaffected.

`rocket_matmul_fp16_rk3576_wbo()` keeps the weight resident in a handle. Against the int8 entry
with resident weights it costs 0.86-0.94x at most shapes up to M 16. At a prefill's M it costs
about 2x: 2.0-2.1x at 512×1536×1536, and 1.8-2.6x across N at M 512 and K 1536. At K 6144 the two
tie, because the int8 entry slows there. On the device alone this program contracts at about
half the int8 program's rate (`tests/rk3576_mm_fp16_cost`, 786 MHz, warm).

The rest of the op library emits the RK3588 encoding. On the RK3576 its generators refuse
rather than submit a program the hardware will not run.

#### Prepacked convolution

Some layers run repeatedly, in a graph's forward pass or over a video stream. For those,
`rocket_conv2d_int8_pack_rk3576()` packs the weights once, and
`rocket_conv2d_int8_prepacked_rk3576()` runs the packed handle per inference.

Everything a per-call entry rebuilds from the weights alone is prepared once: the
per-output-channel filter sums, the coefficient group and the weight cube. Every buffer whose
size follows the shape is prepared once too: the feature cube, the register program and each
tile's output. An inference then allocates no buffers and does no weight arithmetic. On
MobileNetV1-224 the time per inference falls from 98.8 ms to 33.6 ms on the same 40 submits,
with the same result to the byte.

The handle is bound to the `fd` it was packed on, because a buffer belongs to the file that
created it. It freezes the output-channel tiling and the quantization contract it was packed
for. It is not thread-safe, so pack per thread or serialize.

#### Residual add

On the RK3576 a residual add is a convolution rather than an elementwise op. The DPU's
elementwise stage takes exactly one operand. A skip is therefore lowered by concatenating the
two operands along channels, then convolving with a 1×1 kernel of two diagonal blocks.
`rocket_residual_add_weights_rk3576()` fills that weight matrix, its bias and its weight
scale and stops. It is pure and touches no hardware, and the caller runs the ordinary conv
entries on the result.

Two properties of the lowering beat a dedicated elementwise program:

- **The operands can have different scales.** The weights encode the ratio as a pair of
  int8s. Searching every denominator resolves it to about one part in 127², where anchoring
  the larger term at 127 gives one part in 127.
- **Both zero points are applied exactly.** `w2*(a_zp - b_zp)` is a per-output-channel
  constant, and the bias is that constant.

The add can also fuse into a block's last convolution, which absorbs its own skip. The fused
convolution takes `C` more input channels and an identity block at the center tap of its
kernel. The add then needs no program of its own. The skip inherits that convolution's
weight scale, so the identity weight `skip_scale / (in_scale·w_scale)` must fit an int8. That
needs a requant gain above about 1/127, and none of MobileNetV2's ten residual blocks has one.
`rocket_residual_fuse_weight_rk3576()` computes the weight and refuses a block where it does
not fit.

#### Cube layout and chained runs

A tensor can stay in cube layout between two layers, so neither host transpose runs at the
join. A direct convolution's output is the next layer's feature cube byte for byte
(`rocket_conv2d_int8_cube_of_rk3576()` / `_cube_in_` / `_cube_out_`). A run of layers joined
in cube layout runs as one hardware kick through `rocket_chain_new_rk3576()`, with
`rocket_chain_plan_rk3576()` grouping already-joined nodes into the longest legal runs.

A run's members are *nodes* rather than convolution handles, because three kinds can sit in
one stream:

- A convolution.
- A pool. It has its own register program and covers the interior only.
- A placement layer. The caller states that it emits no program and leaves no host work. A
  concatenation whose operands are already slices of one buffer is one.

Without that third kind, a layer with no program breaks every run it sits in.

#### Cube slices

A cube can be a slice of a larger buffer. Its base is a plain address on both sides of a
convolution. A producer can therefore be told to write its output at a channel-group offset
inside a caller's allocation (`rocket_rk3576_cube_alloc()`, `_cube_slice()`,
`_cube_declare_tail()`, `rocket_conv2d_int8_cube_out_at_rk3576()`).

Slices make a channel concatenation free. Producers writing their own slices of one buffer
already *are* the concatenated tensor. A residual add's operands and an Inception
module's four branches therefore need no host copy. The layer that feeds the skip does not
have to leave a row-major tensor behind for it.

A slice starts every sixteen channels, which is the width one atom interleaves. A slice is
sized for what its producer *writes*, the round-32 register channel count, and a consumer's
view for what its feature DMA *walks*. `_cube_declare_tail()` states that walk along with
the constant the groups past the live channels hold.

#### Whole networks

Four whole networks run end to end. Each layer is bit-exact against a CPU model of the
RK3576's own arithmetic, and each network returns TFLite's own top-1. Each runs as one hardware
kick in one submit:

| Network | Compute layers | Topology | This library | Per-op entries, transient weights |
|---|---:|---|---:|---:|
| MobileNetV1-224 | 29 | | 5.0 ms | 98.8 ms |
| MobileNetV2-224 | 64 | Ten residual skips | 6.5-6.6 ms | 112.9 ms |
| ResNet-18-224 | 31 | | 6.6 ms | 144.9 ms |
| Inception V1-224 | 81 | Nine four-operand concatenations, thirteen pooling layers | 7.0-7.1 ms | 159.7 ms |

**Conditions:** RK3576, NPU clock 786 MHz, CPU governor `ondemand`, `tests/rk3576_net_gate.c`
with `bench 100`, measured 2026-08-03 (MobileNetV1's last column 2026-07-29). The library's
times are warm, with resident weights.

On a later image whose device tree assigns 594 MHz, with a newer library and kernel, the four
networks run 12-21% slower (2026-10-02). That difference is not isolated to the clock.

The last column runs the same graph without resident weights, cube layout, the placed slices
or the cross-layer kick, in tens of submits. Its result is the same to the byte at every step.

### RK3566 and RK3568

The library recognizes the RK3566 and RK3568 from the device tree and logs a warning. They
are named but have no hardware profile, and are not supported.

### Portability

Portability is by construction, in two layers. The RK3576 port confirmed that both are
needed:

1. **Machine parameters.** CBUF banks and size, tile caps, tile-group sizes, datatype mask
   and worker default. These live in one `rocket_hw_profile` (`include/rocket_hw_profile.h`,
   read via `rocket_hw_current()`), which the tiling planners consult instead of bare
   literals. Each value must be measured on the SoC itself: the RK3576's CBUF, matmul tile
   cap (2048, not 256) and weight N-group (32, not 16) all differ from the RK3588's.
2. **A regcmd encoder for the CNA/CORE/DPU geometry registers**, per SoC rather than a
   shared offset table. The RK3576 re-packs those blocks at the same block bases. Registers move,
   the bit-packing differs at shared offsets, and it drives offsets the RK3588 leaves at
   reset. The emission is therefore per-chip (`src/npu_regcmd_rk3576.c`). What stays shared
   is the datapath *semantics*: the precision encodings, the CNA→CORE→DPU sequence, the
   BS/BN/EW/LUT field meanings, and the block bases.

Chip selection reads the NPU's device-tree `compatible`, with a `ROCKET_CHIP` override for
bring-up, and logs which datapaths the selected chip has an encoder for. A Rockchip NPU with
no profile falls back to the RK3588's and logs a warning, rather than silently applying the
wrong parameters.

## Performance

The matmul is a prefill and batched-GEMM engine. The fp16 planner streams the weights through
the CBUF by default (`ROCKET_MM_STREAM`), which runs `512×3840×4096` in 12 tasks instead of the
whole-tile program's 512. With resident weights on three cores, that shape runs at these rates
[HW sweep 2026-11-21]:

| Program | GOP/s | Against fp16 streamed | MAC rate against fp16 |
|---|---:|---:|---:|
| fp16, streamed weights (the default) | 959-971 | 1x | 1x |
| fp16, whole-tile (`ROCKET_MM_STREAM=0`) | 754-794 | 0.78-0.83x | 1x |
| int8, streamed weights (the default) | 1482-1486 | 1.53-1.55x | 2x |
| int8, whole-tile (`ROCKET_MM_STREAM_INT8=0`) | 629-645 | 0.65-0.67x | 2x |
| int4, whole-tile (it has no streamed plan) | 1166-1214 | 1.20-1.27x | 4x |

**Conditions:** RK3588 (Turing RK1), kernel 7.3.3, `rocket` 1.3.0, the 900 MHz request (1028 MHz
on this board), a boot loader that programs SPLL, CPU governor `performance`. Five worker fds,
K-accumulation on, the fastest of seven warm calls (`tests/matmul_dtype_perf_rocket.c`).
Measured 2026-11-21.

The MAC array does not bound the three-core call. At fp16 host work does [hypothesis]: the
three-core call takes 16.6-16.8 ms, less than one core's 19.0-21.4 ms of device time for the
same call. On one core the device runs at 73-83% of the fp16 MAC rate.

As an LLM prefill through `ggml-rocket`, with the weights streamed through the CBUF, the library
runs Gemma-4-12B F16 at 24.6 t/s at pp2048. The 8-thread CPU runs 4.7 t/s there, so the speedup
is 5.2x, and 5.1x at pp512. Measured 2026-11-01 at 928 MHz (the 900 MHz request), behind a boot
loader that leaves SPLL unprogrammed, CPU governor `performance`, llama.cpp b11539. Under the same
conditions the streamed plan runs pp512 1.07-1.17x faster than the whole-tile program on four
models. [API.md](API.md#matmul-tiling-plans) has the streamed plan's per-model figures. The step
table below is the whole-tile program's.

### Gemma-4-12B fp16 prefill

The whole-tile program reached ~15 t/s on Gemma-4-12B pp2048 through these steps over the
200 MHz boot clock. Each ratio is the step from the row above:

| Step | Result |
|---|---|
| Baseline (200 MHz, tiled multicore fp16) | 7.98 t/s |
| Clock ~816 MHz, the 600 MHz request (`patches/rocket`) | 1.43x -> 11.40 |
| fp16 NPU K-accum (DPU eltwise-add, read each tile once) | 1.17x -> 13.38 |
| CBUF DATA_REUSE | 1.08x -> ~14.5 |
| Resident weights (prefill-only) | 1.04x -> ~15.1 |

**Conditions:** RK3588, Gemma-4-12B F16 through `ggml-rocket`, the whole-tile fp16 program, a
boot loader that leaves SPLL unprogrammed, the clock step measured 2026-06-15.

A76 affinity, NEON fp16 conversion and the NEON readback de-tile reduce the host time around
these steps. The remaining host work is memory-bound and gather-bound rather than
instruction-bound.

### Quantization and prefill speed

At equal residency, int8 changes prefill speed by a few percent, and int4 slows it. In a model,
`ggml-rocket`'s resident int8 path prefills at 0.98-1.10x resident fp16, with half the resident
weight bytes [HW sweep 2026-11-21]. The models are Llama-3.2-3B-Instruct, Ministral-3-3B-Instruct,
Ministral-3-8B-Instruct and Qwen3.5-9B. On Gemma-4-12B, where resident fp16 places 94% of the
weights, int8 places all of them and runs at 1.11-1.19x resident fp16 at pp2048. Resident
group-wise int4 runs Gemma-4-12B at 0.34x resident fp16 at pp512 [HW sweep 2026-11-30, 927.5 MHz].

**Conditions:** as the matmul table above. llama.cpp b11539, F16 GGUFs, `llama-bench -n 0 -r 3
-t 8` unpinned at the default `-b` and `-ub`, pp512 and pp2048 unless stated. The int8 weights
are quantized once, at the first prefill, and held resident. Measured 2026-11-21 and 2026-11-22.

The int8 matmul's 1.53-1.55x does not reach a model, because the int8 path does per-call host
work. It quantizes each activation, reads back an int32 partial for each K pass and dequantizes
the output. The int8 and int4 paths therefore mainly reduce memory, which fits larger models.
The [datatype matrix](API.md#datatype-matrix) has the per-dtype detail.

### Decode

Decode is a GEMV, bound by DDR bandwidth, which the NPU shares with the CPU. At M 4 one core
streams resident weights at 10.4-10.8 GB/s, fp16 and int8 alike. Three cores, each driven from
its own process, stream 30.0-30.2 GB/s at fp16 and 27.5-29.3 GB/s at int8 [HW sweep 2026-11-21].
The CPU decode of llama.cpp streams ~22-27 GB/s on the four A76 cores, so the NPU's stream is
1.0-1.4x the CPU's [host-computed]. Each NPU call adds a dispatch, a fence, a de-tile and a pad
of M to 4, 0.21-0.28 ms a call at Llama-3.2-3B's shapes.

One Llama-3.2-3B decode token's matmuls on resident weights take 237-238 ms in fp16 and 140-141 ms
in int8 [HW sweep 2026-11-23]. Q, K and V run as one call, and the FFN's two input projections as another.
On the same board llama.cpp b11539 decodes a whole token in 242 ms at F16 and 130 ms at Q8_0. At
equal bytes a weight, the NPU's matmuls alone take as long as the CPU's whole token. The
frontends keep decode on the CPU.

A Whisper decoder step with every matmul on the NPU, at M 4 with resident fp16 weights, runs
1.8-2.2x slower than whisper.cpp's 4-thread CPU step. It uses about 40% of that step's CPU time
[HW sweep 2026-11-21].

**Conditions:** as the matmul table above. The stream rates are `tests/gemv_bw_probe.c` at K 4096
and N 4096. The Whisper step is `tests/whisper_decode_step_probe.c` on three workers, pinned to
cores 4-7. The CPU baselines ran on another RK1: llama.cpp b11539 at `taskset 0xf0 -t 4`
(2026-11-01) and whisper.cpp v1.9.4 on 4 threads (2026-10-10). The decode token is
`tests/llm_decode_replay_probe.c` on three workers, against llama.cpp b11539's `tg128` at
`taskset 0xf0 -t 4` on the same board (2026-11-23).

## Capabilities and limitations

Everything above is validated on hardware, the RK3588 sections on the RK3588 and the RK3576
sections on the RK3576. The matmul datatypes are bit-exact at int8, int4 and the int16
decomposition, and within a floating-point tolerance at fp16, bf16 and tf32. The conv and op library each have a CTest test
against an fp64 oracle reference, and [API.md](API.md#tests) holds the full catalog. The
limits:

- **Integer K-partials accumulate on the host.** The conv accumulator reduces K only within
  one CBUF-resident tile, and the DPU eltwise adds fp16 partials across tiles on the NPU. With
  all of its precision fields set to one integer code, the eltwise ALU also adds int32 exactly
  (`tests/ew_int_probe`). The library has no integer K-accumulation mode, so the host reads
  back and sums each int32 K pass. At M 512 the streamed int8 plan takes one pass at K 3072 and
  six or seven at K 12288-14336 [host-computed]. The prefill gain of an on-NPU sum is not
  characterized.
- **Quantization mainly reduces memory.** At equal residency, int8 changes prefill speed by a
  few percent and int4 slows it ([Quantization and prefill speed](#quantization-and-prefill-speed)).
- **Decode (M=1 GEMV) does not run faster on the NPU.** At equal bytes a weight, one token's
  matmuls on resident weights take as long as llama.cpp's whole F16 token, and 1.08x its Q8_0
  token ([Decode](#decode)).
- **Weights are packed on the host.** No register converts a layout, because the datapath
  has no transpose or RUBIK engine. A matmul's activation and output need no packing. A
  stride-only register form reads A and writes C as plain rows, exact at fp16 and int8
  (`tests/rowmajor_matmul_probe`, `tests/rowmajor_tile_probe`). The flash attention hands its
  scores and probabilities between its two matmuls that way. The matmul entries pack A and
  de-tile C on the host.
- **The clock boots at 200 MHz.** A higher rate needs the `patches/rocket` clock patch
  ([Clock](#clock)).
- **A pool runs on the NPU only on a driver with the PPU completion.** A pooling program
  raises no DPU completion. A `rocket` driver without the `patches/rocket` PPU-completion
  patch (DRM interface 1.3) therefore retires each pooling job at its 500 ms job timeout, with
  a core reset. On such a driver the pool entries refuse and the global pools compute on the
  host. `rocket_pool_npu_supported()` reports which case applies.
- **One RK3588 pooling task has an output-width allowance.** Past it the PPU writes a
  complete, incorrect output. The allowance is set by `ceil(kh / stride_y)`, the output rows
  one input row feeds: 64 columns at 1-2 rows, 32 at 3-4 and 16 at 5-8. A 2×2 window at
  stride 2 has 128. The fp16, int8 and uint8 pool entries run a wider output as column
  bands in one job (`rocket_pool_fp16_max_ow()`). They refuse a window above 8×8 and a stride above
  the window: the PPU computes either incorrectly at an output width of 8 or less.
- **bf16, int16 and tf32 add datatype coverage rather than speed.** bf16 and int16 have
  fp16's nominal MAC rate and tf32 half of it. Only bf16 has an in-model use: fp32 range with
  no activation scaling.

## Build and test

No ML dependencies: libdrm and pthreads only.

```sh
cmake -S . -B build && cmake --build build -j        # -> build/librocketnpu.a
cmake -S . -B build -DBUILD_SHARED_LIBS=ON           # also emit librocketnpu.so
cmake --install build --prefix /usr/local            # export the rocketnpu::rocketnpu package
ctest --test-dir build                               # correctness tests (skip off-device)
```

The default is `-O3`, with no CPU named, so one build runs on both parts. Against `-O2` it
raises Llama-3.2-3B's prefill 1.01-1.02x at pp2048, where the flash attention runs, and leaves
pp512 level. `-mcpu=cortex-a76` on top is level at both [HW sweep 2026-11-30].
`-DROCKETNPU_OPT_FLAGS` appends flags.

Off-device the full build compiles on x86, with a portable `_Float16` and the NEON readback
intrinsics behind `__aarch64__`. The NEON microbenchmarks build only where the AArch64
intrinsics compile. `ctest` passes there, with the NPU tests skipped.
`drm/rocket_accel.h` must be present, and CMake checks at configure time.

Each file under `tests/` is a standalone executable that links the library, and most run on
the NPU. The correctness tests are registered with CTest, and the probes and benchmarks are
built but not registered. [API.md](API.md#tests) holds the full catalog.

### Key environment variables

`sudo` strips the environment, so use `sudo -E`:

| Variable | Default | Effect |
|---|---|---|
| `ROCKET_KACC` | on | fp16 NPU K-accumulation, the operating mode. `0` selects the host fp32 sum |
| `ROCKET_REUSE` | auto under KACC | CBUF operand reuse: 0 off, 1 weight, 2 data. Auto picks the longer reuse run per shape, data on a tie |
| `ROCKET_CPU_AFFINITY` | auto | Big-core set the pack and readback workers pin to |

Each switch reads its value as a number, so set `0` or `1`: `ROCKET_KACC=on` reads as 0 and
turns K-accumulation off.

[API.md](API.md#runtime-environment-variables) holds the full `ROCKET_*` reference, covering
flash-attention chaining, tiling overrides and batched submit, and the diagnostic log
channel.

### Submit provider

Every kernel interaction the library makes goes through one set of C symbols, the submit
seam. It covers device lifetime, buffer management, cache maintenance, submission and the
capability queries. The rest of the library targets the silicon, so it compiles unchanged
whichever kernel driver it runs on.

The seam has two implementations, selected at link time:

| `-DROCKETNPU_PROVIDER=` | Drives | Needs |
|---|---|---|
| `builtin` (default) | The mainline `rocket` DRM-accel driver, `/dev/accel/accel0` | `drm/rocket_accel.h` |
| `external` | Whatever you link, via `-DROCKETNPU_PROVIDER_LIB=` | Nothing from mainline |

`external` is how the library runs on a BSP kernel, where the NPU is an `rknpu` node rather
than an `accel/rocket` one. It is also the only configuration that builds at all on such a
board. The built-in provider needs a uAPI header the BSP kernel does not provide.

```sh
cmake -S . -B build -DROCKETNPU_PROVIDER=external \
      -DROCKETNPU_PROVIDER_LIB=/path/to/libyour-provider.a
```

The seam is exactly the externally-visible `rocket_*` functions defined in
`src/rocket_npu.c`, and a provider must define all of them. `tools/provider-seam.sh` prints
that list, and checks a provider against it:

```sh
tools/provider-seam.sh                          # the symbols a provider owes
tools/provider-seam.sh path/to/provider.a       # or a .o, a .so, or the .c source
```

If the provider is external and names a file, configure runs the same check and stops with
the missing symbols listed. The failure is otherwise late and misleading. A provider
*defines* these symbols rather than calling them, so a seam that grows breaks nothing at the
provider's own compile. `librocketnpu.a` is a static archive, and it links without error with
the symbol unresolved. Without the check, the first sign is every executable in the tree
failing at the end of the build.

## The rocket NPU stack

`librocketnpu` is the foundation of an open source stack for Rockchip NPUs. The stack is a
driver library, three frontends, a submit provider for the vendor kernel, and a set of
optional kernel patches:

- **`rocket-userspace`** (this repository): the userspace driver, matmul and on-NPU op library.
  It is self-contained, and the three frontends below link it.
- **[`ggml-rocket`](https://github.com/gregordinary/ggml-rocket)**: a ggml backend `.so`, a
  drop-in NPU device for stock `llama.cpp` and `whisper.cpp`. Links `librocketnpu`.
- **[`tflite-rocket`](https://github.com/gregordinary/tflite-rocket)**: a TFLite external
  delegate for detection models. Links `librocketnpu`.
- **[`ort-rocket`](https://github.com/gregordinary/ort-rocket)**: an ONNX Runtime execution
  provider for transformer encoders and per-layer convolutions. Links `librocketnpu`.
- **[`rknpu-submit`](https://github.com/gregordinary/rknpu-submit)**: a submit provider that
  runs `librocketnpu` on the vendor `rknpu` BSP kernel driver instead of mainline `rocket`.
- **[`patches`](https://github.com/gregordinary/patches)** (`rocket/` scope): optional
  out-of-tree kernel-module patches for clock, voltage, IOMMU and pool completion. They raise
  the NPU clock from its 200 MHz boot default, trim dispatch latency and let a pool run on the
  NPU.

## License and credits

`librocketnpu` is MIT-licensed. See [LICENSE](LICENSE).

It builds on prior work:

- The RK3588 NPU register interface reverse-engineered by Jasbir Matharu
  (`mtx512/rk3588-npu`), whose register headers and matmul generators this library started
  from.
- The `rocket` regcmd format established by the Mesa Teflon "rocket" gallium driver by Tomeu
  Vizoso (MIT). The RK3588 encoder in `src/npu_regcmd.c` is written on that driver's register
  map. `third_party/mesa-rocket/` contains the map, `registers.xml`, unmodified, with the
  generator of its C header.
- johanvdb/librocket, a FOSS userspace fp16 matmul on mainline `rocket` that combined the
  two above, which served as the starting point for the kernel-access layer.
- The RK3588 NPU driver by allbilly (`allbilly/npu`). The library's first DPU-only and PPU
  programs were ported from its encodings of the DPU LUT activation, the elementwise
  multiply and pooling. The pooling program and the sigmoid LUT geometry the library ships
  agree with what RKNN-Toolkit2 compiles for the RK3588. The tanh LUT geometry is the
  library's own measurement.
- The RK3576 NPU work of Jiaxing Hu. The RK3576 encoder was first built from the register
  maps in `gahingwoo/linux-rk3576-npu`. The register facts it programs are in Jiaxing Hu's
  MIT-licensed RK3576 extension of Mesa's `rocket` driver (`gahingwoo/mesa-rk3576`), or in
  this library's own captures and measurements.
- `gahingwoo/charsiu` (GPL-2.0-or-later), Jiaxing Hu's LLM runtime for the RK3576 on
  `rocket`. Its matmul-form fp16 program, read from a vendor
  `.rkllm`, showed that one task contracts the whole of K. The RK3576 whole output stage
  was found through it. `rocket_matmul_fp16_rk3576()` runs that program as
  RKLLM-Toolkit compiles it.

`librocketnpu` starts from that prior work. Its RK3588 encoder is written on Mesa's register map,
and its kernel-access layer for the mainline `rocket` DRM-accel driver. It adds
the tiled/multicore/resident/multi-dtype matmul and the on-NPU op library. Those additions
are validated bit-exact on real RK3588 hardware.
