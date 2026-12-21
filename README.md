# GB10 Flash Turbo Pack (`exp49`)

Opt-in **speculative-window-aware MoE tail pruning** + verified **NVIDIA GB10** (`DGX Spark`, `ASUS Ascent GX10`, `HP ZGX Nano`, `Dell Pro Max GB10`, `MSI`) tuning pack for running **Qwen3.8-Flash-Next (177B MoE NVFP4)** on **Basalt**.

> **Honest headline:** On the same GB10 unit, `exp49 + --mmap-experts` achieves **88.01 tok/s** average across 5 real-world tasks (**+14.6%** over stock Basalt v0.8.0 + MTP at **76.81 tok/s**, and **+59.5%** over Basalt v0.8.0 + DFlash2 at **55.18 tok/s**), passes **20/20** quality-gate tasks (`1.0095x` ppl ratio), and leaves **43.4 GiB** of unified memory free.

![GB10 A/B Benchmarks](assets/benchmark_chart.svg)

---

## Verified A/B Benchmarks (NVIDIA GB10, 128 GB Unified Memory)

All arms were run sequentially on the same GB10 machine with `--kv int8`, `--parallel 1`, and identical prompts. Raw sanitized metrics live in [`patch/gb10_v080_ab_results.json`](patch/gb10_v080_ab_results.json).

| Arm | Avg (tok/s) | Report (ES) | Python | SQL | Architecture | Reasoning | DQ20 | PPL Ratio | Token Match | Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`exp49 + --mmap-experts`** | **88.01** | **71.25** | **96.66** | **101.86** | **72.80** | **97.49** | **20/20** | `1.0095x` | `57.6%` | **43.4 GiB** |
| Basalt v0.8.0 + MTP + `--mmap-experts` | 76.81 | 61.41 | 88.33 | 82.56 | 65.59 | 86.17 | 19/20* | `1.0000x` | `100.0%` | 43.1 GiB |
| Basalt v0.8.0 + DFlash2 + `--mmap-experts` | 55.18 | 43.03 | 72.09 | 48.91 | 44.30 | 67.56 | 19/20* | `1.0000x` | `100.0%` | 43.1 GiB |
| Basalt v0.8.0 + DFlash2 (resident) | 55.05 | 43.08 | 72.04 | 48.80 | 44.30 | 67.05 | 19/20* | `1.0000x` | `100.0%` | 21.8 GiB |

*\*Stock v0.8.0 failed `math_arith_direct` on the 20-task deterministic check. DFlash2 drafter tested: `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0, 603M BF16) injected via `convert.py --drafter`.*

### Why DFlash2 was slower than native MTP on GB10
Even though DFlash2 speeds up high-bandwidth data-center GPUs (e.g. GB300), on a memory-bandwidth-bound GB10 running `Qwen3.8-Flash-Next` it dropped average decode throughput from **76.81 tok/s** (native MTP) to **55.18 tok/s** across all tested `--spec` values (6, default, 10). Native MTP remains the best default drafter on GB10 today.

---

## How `exp49` Works (Transparent Engineering Trade-off)

This patch is **approximate by design** and intended as an **opt-in** acceleration knob for bandwidth-bound GB10 systems:

1. **Speculative-window-aware MoE tail pruning (verify path, layers 4–43):**
   - Only considers low-weight tail experts at rank `>= BASALT_LAB_MOE_MIN_K` (default `5`) whose routing weight is below `BASALT_LAB_MOE_REL_EPS` (`0.55`) × max expert weight.
   - **Window reuse guard:** skips pruning any expert that is already loaded/used by another token inside the same speculative verification window (avoiding wasted cuts).
   - **Renormalization:** remaining weights are renormalized (`BASALT_LAB_MOE_RENORM=1`), and pruned slots carry sentinel markers so combine/ring kernels skip them cleanly without touching VRAM or CPU.
2. **MTP drafter MoE pruning (`BASALT_LAB_MTP_MOE_K=5`):**
   - Applies the same lightweight tail pruning inside the native MTP drafter.
3. **Zero impact when disabled:**
   - Unsetting the `BASALT_LAB_*` env vars (or setting `BASALT_LAB_MOE_PRUNE_EPS=0`) restores exact unmodified routing.

> **Trade-off note:** Because tail experts are dropped in mid-layers, greedy token streams diverge from stock (`57.6%` exact token match, `55.6%` prefix match), while aggregate perplexity stays nearly identical (`1.0095x` ratio) and practical coding/reasoning/SQL accuracy stayed **20/20** in our test suite. If you require bit-exact greedy parity with the unpruned checkpoint, keep this patch disabled.

---

## Production GB10 Server Flags (Highly Recommended)

Alongside `exp49`, these stock Basalt flags made a huge real-world difference on 128 GB GB10 machines:

- `--mmap-experts` — frees **~21 GiB** of unified memory (`21.8 -> 43.4 GiB` available) with zero throughput loss.
- `--conversation-cache-mib 4096 --conversation-cache-min-tokens 2048 --conversation-cache-min-free-mib 8192` — stops tiny auxiliary/background requests from evicting long 100K+ token KV caches (eliminating minute-long re-prefills).
- `--fit-max-tokens` — clamps `max_tokens` to remaining context room instead of returning HTTP 400 near 262K.
- `--thinking-loop-tokens 24 --answer-room auto` — closes repetitive thinking loops automatically while reserving output budget.

---

## Quick Start

### 1. Apply the patch
- **On Basalt v0.4.1 / `dingzhao100/basalt-arm-sm121-dgxspark` base (`3bb4f95`):**
  ```bash
  git apply patch/exp49.patch
  ```
- **On Basalt v0.7.1:**
  ```bash
  python3 patch/apply_exp49_v071.py /path/to/basalt-src
  ```
  *(For Basalt v0.8.0+, upstream CUDA kernels were refactored; see the discussion in `jesdga95/basalt` if you'd like to collaborate on a clean opt-in port.)*

### 2. Build
Standard CMake/CUDA release build inside your Basalt source tree for SM121 (`aarch64`).

### 3. Run
Copy and adjust the generic template:
```bash
export BASALT_BIN=/path/to/basalt-exp49
export MODEL_PATH=/path/to/Qwen3.8-FN-NVFP4-DQ6_K.basalt
bash patch/start-gb10-example.sh
```

See [`patch/gb10-exp49.env.example`](patch/gb10-exp49.env.example) for all 7 tunable `BASALT_LAB_*` knobs.

---

## Compatibility
Works on **any NVIDIA GB10 system** (same ARM64 + Blackwell SM121 + 128 GB unified memory architecture):
- NVIDIA DGX Spark
- ASUS Ascent GX10
- HP ZGX Nano
- Dell Pro Max GB10 / MSI variants

*(Environment variables are calibrated specifically for `Qwen3.8-Flash-Next`; other MoE architectures should be recalibrated before enabling.)*

## Credits & Upstream
- Upstream engine: [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
- DGX Spark / GB10 ARM reference fork: [`dingzhao100/basalt-arm-sm121-dgxspark`](https://github.com/dingzhao100/basalt-arm-sm121-dgxspark)
- DFlash2 drafter tested: `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0)

If this speeds up your GB10 / DGX Spark setup, a star or benchmark report from your own unit helps keep the tuning pack useful for the community.
