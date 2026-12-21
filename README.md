# GB10 Flash Turbo Pack (`exp49`)

Opt-in **speculative-window-aware MoE tail pruning** + verified **NVIDIA GB10** (`DGX Spark`, `ASUS Ascent GX10`, `HP ZGX Nano`, `Dell Pro Max GB10`, `MSI`) tuning pack for **Basalt** (`Qwen3.8-Flash-Next` 177B NVFP4 & `Mistral-5-Nano-Preview` 55 GB MXFP4).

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

## Basalt `main` (`ff8d63337f`) Paired Quality & Cross-Model Generalization (GB10)

Both architectures below were ported cleanly onto Basalt `main` (`ff8d63337f`, which includes the `#2321` UMA residency fix) and verified for **zero-impact parity** (`128/128` exact greedy token match on all 3 models with `BASALT_LAB_MOE_*` unset). Paired teacher-forced quality (`score=<prompt_len> score_top=256`, `PPL = exp(-mean(log(p)))`) was measured on the exact same stock `A1` token streams.

| Model (Architecture) | Preset / Env Knobs | Pooled tok/s (Δ) | `conv` / `struct` / `prose` tok/s | Quality (`KLD` / `Top-1` / `PPL ratio`) |
|---|---|---:|---|---|
| **`Qwen3.8-Flash-Next`** (177B, 512E, top-10, NVFP4, `qwen4exp`, layers `4..43`) | Stock (`A1`/`A2` avg) | `76.38` (`0.0%`) | `64.44` / `121.22` / `64.49` | `0.00000` / `100%` / `1.0000x` |
| | Conservative (`min_k=8, rel_eps=0.25`) | **`78.04` (`+2.17%`)** | `65.72` / `122.62` / `66.36` | KLD `0.0036` / `0.00001` / `0.0039` · Top-1 `96.3–100%` · PPL `1.000–1.004x` |
| | Balanced (`min_k=7, rel_eps=0.35`) | **`81.49` (`+6.69%`)** | `69.48` / `124.11` / `69.62` | KLD `0.0087` / `0.00001` / `0.0119` · Top-1 `93.7–100%` · PPL `1.000–1.009x` |
| | `exp49` verify-only (`min_k=5, rel_eps=0.55`) | **`85.09` (`+11.40%`)** | `75.04` / `131.49` / `69.80` | KLD `0.038` / `0.00011` / `0.051` · Top-1 `91.6–100%` · PPL `1.000–1.051x` |
| | `exp49` + `MTP_MOE_K=5` | **`87.47` (`+14.52%`)** | `79.20` / `131.54` / `71.09` | *(identical target logprobs; `300/300` exact on `struct`)* |
| **`Mistral-5-Nano-Preview`** (55 GB, 28 expert layers, 512E, top-10, MXFP4, `mistral5`, layers `2..25`) | Stock (`A1`/`A2` avg) | `57.80` (`0.0%`) | `43.67` / `118.65` / `48.59` | `0.00000` / `100%` / `1.0000x` |
| | Conservative (`min_k=8, rel_eps=0.25`) | `56.75` (`-1.8%`) | **`48.28` (`+10.6%`)** / `83.12` (`-29.9%`) / **`49.69` (`+2.3%`)** | Prefix KLD `0.00105` / `0.00344` / `0.00523` (`99/100` prose match) |
| | Balanced (`min_k=7, rel_eps=0.35`) | **`62.46` (`+8.1%`)** | **`53.58` (`+22.7%`)** / `110.91` (`-6.5%`) / **`49.14` (`+1.1%`)** | Prefix KLD `0.00761` / `0.01186` / `0.00587` |
| | Fast (`min_k=5, rel_eps=0.55`) | **`65.15` (`+12.7%`)** | **`56.15` (`+28.6%`)** / `98.98` (`-16.6%`) / **`55.15` (`+13.5%`)** | Prefix KLD `0.01126` / `0.03190` / `0.03343` |
| **`Qwen4-35B-A3B`** (32 GB, 256E, top-8, NVFP4, `qwen4exp`) | Negative result *(does not pay off)* | — | Stock `132` / `282` / `103` | Flat/slower throughput while costing `3.3–20.9%` PPL (`KLD 0.018–0.185`) |

*Note on `Mistral-5-Nano` `struct`: structured output slowed down due to speculative-decoding draft divergence on rigid tokens, while free-form `conv` and `prose` accelerated strongly.*

**Cross-model takeaway:** `exp49` VRAM-resident window-coalesced tail pruning pays off specifically on **bandwidth-bound 512-expert top-10 MoEs** on GB10 (`Qwen3.8-Flash-Next` and `Mistral-5-Nano`), and does not help smaller 256-expert top-8 MoEs (`Qwen4-35B-A3B`). `Qwen3.8-Flash-Next` results were also independently replicated on a second DGX Spark in [`jesdga95/basalt#3840`](https://github.com/jesdga95/basalt/issues/3840) (`+7.98%` pooled, `300/300` exact structured output).

---

## How `exp49` Works (Transparent Engineering Trade-off)

This patch is **approximate by design** and intended as an **opt-in** acceleration knob for bandwidth-bound GB10 systems:

1. **Speculative-window-aware MoE tail pruning (verify path, layers 4–43 on `Qwen3.8-Flash-Next`, layers 2–25 on `Mistral-5-Nano`):**
   - Only considers low-weight tail experts at rank `>= BASALT_LAB_MOE_MIN_K` (default `5`) whose routing weight is below `BASALT_LAB_MOE_REL_EPS` (`0.55`) × max expert weight.
   - **Window reuse guard:** skips pruning any expert that is already loaded/used by another token inside the same speculative verification window (avoiding wasted cuts).
   - **Renormalization:** remaining weights are renormalized (`BASALT_LAB_MOE_RENORM=1`), and pruned slots carry sentinel markers so combine/ring kernels skip them cleanly without touching VRAM or CPU.
2. **MTP drafter MoE pruning (`BASALT_LAB_MTP_MOE_K=5`):**
   - Applies the same lightweight tail pruning inside the native MTP drafter (`Qwen3.8-Flash-Next`).
3. **Zero impact when disabled:**
   - Unsetting the `BASALT_LAB_*` env vars (or setting `BASALT_LAB_MOE_PRUNE_EPS=0`) restores exact unmodified routing (`128/128` exact match verified on all 3 models).

> **Trade-off note:** Because tail experts are dropped in mid-layers, greedy token streams diverge from stock (`57.6%` exact token match, `55.6%` prefix match on `Qwen3.8-Flash-Next`), while aggregate perplexity stays nearly identical (`1.0095x` ratio) and practical coding/reasoning/SQL accuracy stayed **20/20** in our test suite. If you require bit-exact greedy parity with the unpruned checkpoint, keep this patch disabled.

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
- **On Basalt `main` (`ff8d63337f`) — recommended:**
  - **`Qwen3.8-Flash-Next` (`qwen4exp`, layers `4..43`):**
    ```bash
    git apply patch/exp49_main_ff8d633.patch
    ```
  - **`Mistral-5-Nano` (`mistral5`, layers `2..25`):**
    ```bash
    git apply patch/exp49_mistral5_ff8d633.patch
    ```
    Example balanced runtime env:
    ```bash
    BASALT_LAB_MOE_PRUNE_EPS=1.0 BASALT_LAB_MOE_REL_EPS=0.35 BASALT_LAB_MOE_MIN_K=7 BASALT_LAB_MOE_RENORM=1 BASALT_LAB_MOE_LAYER_MIN=2 BASALT_LAB_MOE_LAYER_MAX=25
    ```
- **Legacy Basalt v0.4.1 / `dingzhao100/basalt-arm-sm121-dgxspark` base (`3bb4f95`):**
  ```bash
  git apply patch/exp49.patch
  ```
- **Legacy Basalt v0.7.1:**
  ```bash
  python3 patch/apply_exp49_v071.py /path/to/basalt-src
  ```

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

*(Opt-in pruning is validated for 512-expert top-10 MoEs — `Qwen3.8-Flash-Next` and `Mistral-5-Nano-Preview`. It is not recommended for 256-expert top-8 models such as `Qwen4-35B-A3B`.)*

## Credits & Upstream
- Upstream engine: [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
- DGX Spark / GB10 ARM reference fork: [`dingzhao100/basalt-arm-sm121-dgxspark`](https://github.com/dingzhao100/basalt-arm-sm121-dgxspark)
- DFlash2 drafter tested: `incoai/Qwen3.8-Flash-Next-DFlash2` (Apache-2.0)

If this speeds up your GB10 / DGX Spark setup, a star or benchmark report from your own unit helps keep the tuning pack useful for the community.
