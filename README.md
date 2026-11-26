# GB10 Flash Turbo Pack — Adaptive MoE Pruning for Basalt + Hermes Zero-Slips Protocol

**Faster *and* more accurate local inference on NVIDIA Blackwell GB10 (DGX Spark, `sm_121`) + zero-slip local agentic workflows for `Qwen3.8-Flash-Next` NVFP4.**

<p align="center">
  <img src="assets/benchmark_chart.svg" alt="GB10 Basalt exp49 Benchmark Results" width="100%"/>
</p>

## TL;DR — What This Repo Gives You

After 70 controlled CUDA A/B experiments on **NVIDIA GB10 (121 GB unified memory, Arm64, CUDA 13.0, `sm_121`, measured with a strict 2200 MHz clock cap)** running **Qwen3.8-Flash-Next NVFP4 (`--kv int8`, 100% resident)** on [`basalt-arm-sm121-dgxspark`](https://github.com/dingzhao100/basalt-arm-sm121-dgxspark) (MIT, upstream Basalt by Jesús Gulfo), we found **two small CUDA optimizations (~80 lines of core logic)** that beat fixed top-7 MoE pruning on **both speed AND frontier reasoning accuracy**:

1. **Token-Adaptive Relative-Weight MoE Pruning (`REL_EPS=0.55`, `min_k=5`, layers `4..43`) with Window-Coalesced Free Reuse & Exact Renormalization:**
   - Instead of blindly chopping experts #8–10 on every token, each tail expert (`rank >= min_k`) is dropped **only if** `w_i < rel_eps * w_max` (weak relative to that token's #1 expert) **and** no other token in the same speculative verification window needs that expert (reusing VRAM loads for free!).
   - **Result:** Easy syntax/boilerplate tokens drop to `k=5` (**faster**), while uncertain math/logic/science tokens automatically keep `k=8–10` (**4× lower perplexity drift and higher Olympiad accuracy**).
2. **100% Bit-Exact MTP Draft-Layer MoE Pruning (`MTP_MOE_K=5`):**
   - Cuts routed MoE expert loads inside the speculative MTP drafter by 50%. Because the main 48-layer verifier checks every draft token, this optimization is **100% mathematically bit-exact on final output**.
3. **Hermes "Zero-Slips" Protocol + 0 ms Auto-Reasoning Router (`hermes-pack/`):**
   - Eliminates casual arithmetic, table mix-up, invented-cause, and CJK-leak slips in local agent workflows (**`87.5% → 100.0%`** on our 24-task reproducible benchmark, `+0.16s/task`).
   - Calibrated 0 ms local prompt classifier (**`73.3% → 97.8%`**, `0` under-classifications across 45 real prompts).

---

## Measured Results (DGX Spark GB10 · 2200 MHz Clock Cap · `--kv int8`)

### 1. Engine Speed & Hard Frontier Shootout (3× repeated 5-task suite + 10 AIME 2025 + 10 GPQA Diamond)

| Engine Config | 5-Task Real Avg (3×) | Thinking (`tok/s`) | Short 256 (`tok/s`) | Long 25K (`tok/s`) | AIME 2025 (10) | GPQA PhD (10) | Deep Quality (20) | PPL Ratio vs Stock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock Basalt** (`top-10`) | `77.72` | `76.20` | `70.59` | `60.65` | — | — | `19/20` | `1.0000` |
| **Fixed Top-7** (`exp40`, L4–43) | `84.61 ± 0.35` | `91.41` | `79.47` | `76.43` | `8/10` (`78.1 t/s`) | `9/10` (`93.5 t/s`) | `19/20` | `1.0365` |
| **Adaptive `exp49` (`REL_EPS=0.55, k=5, MTP=5`)** | **`87.29 ± 0.32`** *(87.99 live)* | **`97.55`** *(98.34 live)* | **`83.57`** | **`77.28`** | **`10/10` (`84.5 t/s`)** | **`10/10` (`94.1 t/s`)** | **`20/20`** | **`1.0093`** |
| **Adaptive `exp63` (`REL_EPS=0.65, k=5, MTP=6`)** | **`87.85 ± 0.23`** | `93.80` | `77.40` | **`82.78`** | **`10/10` (`84.0 t/s`)** | `9/10` (`95.4 t/s`) | **`20/20`** | **`0.9855`** |

> **Why `exp49` beats fixed top-7 on BOTH speed and accuracy:** Fixed top-7 blindly dropped experts #8–10 even on flat-router math/science tokens (`17/20` on AIME+GPQA, `+3.65%` PPL drift). Relative-weight pruning drops weak tail experts down to `k=5` on confident tokens (`+8.1%` faster on AIME, `+6.7%` faster thinking, `+13.2%` vs stock) while keeping `8–10` experts on hard reasoning tokens (`20/20` AIME+GPQA, `20/20` deep audit, `+0.93%` PPL drift).

### 2. Hermes "Zero-Slips" Pack (Measured Live on `exp49`)

| Strategy | 24-Task Zero-Slips Suite | Time | Notes |
| :--- | :---: | :---: | :--- |
| Baseline `SOUL_v2` (`minimal` no-think) | `15 / 24 (62.5%)` | `56.9 s` | Shows why sending reports/math/invoices to `minimal` fails |
| Baseline `SOUL_v2` (`low`) | `21 / 24 (87.5%)` | `113.7 s` | Missed IVA/margin calc, report audit, and box packing |
| **`SOUL_zero_slips` (`low`)** | **`24 / 24 (100.0%)`** | **`117.6 s`** | **`+12.5%` accuracy for `+0.16 s/task`** |
| `SOUL_zero_slips` + blind 2nd pass (`minimal`) | `20 / 24 (83.3%)` | `146.8 s` | **Discarded** — blind `minimal` re-pass broke 4 valid JSONs |

- **0 ms Auto-Reasoning Router (`hermes-pack/auto_reasoning_router.py`):** `73.3% (33/45)` → **`97.8% (44/45)`**, cutting under-classifications on PDFs, CSV/Excel, invoices, and reports from `11` to **`0`**.

---

## Quick Start (3 Steps)

### Part 1: Apply the CUDA Patch to Basalt (`basalt-arm-sm121-dgxspark`)

> **Safety note:** When no `BASALT_LAB_*` env var is set, the compiled binary is **100% bit-identical** to upstream stock Basalt. Note that upstream Basalt's `CONTRIBUTING.md` prefers CLI flags over env vars for official PRs — env vars are used here strictly for effortless A/B experimentation and instant rollback.

```bash
# 1. Clone upstream DGX Spark Basalt fork
git clone https://github.com/dingzhao100/basalt-arm-sm121-dgxspark.git
cd basalt-arm-sm121-dgxspark

# 2. Apply the clean 8-file patch
git apply /path/to/gb10-flash-turbo-pack/patch/basalt-gb10-adaptive-moe.patch

# 3. Build normally (Release)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 16 --target basalt
```

Run with the **`exp49` champion** settings:

```bash
export BASALT_LAB_MOE_PRUNE_EPS=1.0
export BASALT_LAB_MOE_MIN_K=5
export BASALT_LAB_MOE_REL_EPS=0.55
export BASALT_LAB_MOE_RENORM=1
export BASALT_LAB_MOE_LAYER_MIN=4
export BASALT_LAB_MOE_LAYER_MAX=43
export BASALT_LAB_MTP_MOE_K=5

./bin/basalt serve /path/to/Qwen3.8-FN-NVFP4-DQ6_K.basalt \
  --max-context 262144 --parallel 1 --kv int8 --vision dynamic
```

Or run **100% bit-exact MTP-only pruning** (zero approximation anywhere):

```bash
export BASALT_LAB_MTP_MOE_K=6
./bin/basalt serve /path/to/Qwen3.8-FN-NVFP4-DQ6_K.basalt --max-context 262144 --parallel 1 --kv int8
```

### Part 2: Run the Hermes Zero-Slips Pack & Benchmark

```bash
# Test the 0 ms router classifier (45-prompt suite)
python3 hermes-pack/auto_reasoning_router.py --self-test

# Benchmark any OpenAI-compatible local endpoint against the 24-task Zero-Slips suite
export OPENAI_API_KEY="your-local-key"
python3 hermes-pack/bench_zero_slips_24.py \
  --url http://127.0.0.1:18000 \
  --soul hermes-pack/SOUL_zero_slips.md \
  --effort low \
  --out results_zero_slips.json
```

---

## Honest Notes: What Did NOT Work (To Save You Hours)

Across 70 experiments on GB10, we explicitly tested and **discarded**:
- **Cumulative-mass MoE gating (`CUM_MASS=0.80–0.90`):** slower (`76–80 tok/s`) and regressed logic tests vs `REL_EPS`.
- **2-Zone layer schedules (`core 10..37 -> k=5/6`):** dropped deep quality to `18/20` without beating `REL_EPS`.
- **Pruning without protecting boundary layers `0..3` and `44..47`:** 16× higher drift and lower quality; opening `2..45` hurt short decode speed (`63–66 tok/s`).
- **Pruning without exact weight renormalization (`RENORM=0`):** broke standard quality checks (`5/6 → 4/6`).
- **Aggressive `--kv k8v4`:** broke math accuracy (`5/6 → 4/6`).
- **Truncating MTP draft vocab (`MTP_TIER1_CAP=8192`):** collapsed decode `-20%` (`64.5 tok/s`).
- **Blind second self-audit pass in `minimal` mode:** broke 4 valid JSON outputs (`24/24 → 20/24`).

## Hardware & Measurement Hygiene
- Measured on NVIDIA GB10 unified memory (121 GB, Ubuntu 24.04 aarch64, CUDA 13.0) with a fixed **2200 MHz GPU clock cap** (~30–31 W sustained, 56–57 °C).
  - **Why the 2200 MHz clock cap?** Many GB10 / DGX Spark owners apply a community-recommended 2200 MHz GPU clock cap to eliminate sudden power-spike shutdowns under heavy sustained GPU workloads (such as local video generation). Because all numbers in this repo were measured *with* that safety cap enabled, uncapped GB10 units or desktop Blackwell GPUs (`sm_120`) should see even higher peak throughput.
- All speed comparisons use deterministic `temperature=0`, `seed=42`, same CPU affinity, same prompt sets, and 3× repeated real-world runs on finalists.
- Note on upstream Basalt `CONTRIBUTING.md`: window-coalesced reuse in `exp49` couples token pruning to sibling tokens in the verification window (trade-off for free VRAM reuse on unified memory). If upstreaming to core Basalt, the **bit-exact MTP pruning (`MTP_MOE_K`)** and a **batch-independent `REL_EPS`** variant can be cleanly isolated behind CLI flags.

## License
MIT — see [LICENSE](LICENSE). Full credit to Jesús Gulfo for Basalt and the `basalt-arm-sm121-dgxspark` maintainers.
