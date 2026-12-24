# The `N^2.25` Barrier Is a Model, Not a Law: Exact `O(N^2 log N)` Incidence Kernels, Zero-Multiplier Engines, and Sub-2-Byte LLM Acceleration

[![Hexagon Preprint](https://img.shields.io/badge/Hexagon-2612.05096v1-1f6feb)](https://hexagonmath.org/2612.05096v1)
[![Palomar Formalization](https://img.shields.io/badge/Palomar-PALOMAR--2026--12--22--000144-2ea44f)](https://palomar-registry.org/entry.html?id=PALOMAR-2026-12-22-000144&version=1)
[![Paper Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25540542.svg)](https://doi.org/10.5281/zenodo.25364914)
[![Software Archive DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25366144.svg)](https://doi.org/10.5281/zenodo.25366144)

> **Executive Technical White Paper (6 pages):** [**PDF (`artcog-whitepaper.pdf`)**](artcog-whitepaper.pdf) · [**Markdown (`WHITE_PAPER.md`)**](WHITE_PAPER.md) · [**Deep Engineering & API Reference (`WHITE_PAPER_HOW_AND_WHY.md`)**](WHITE_PAPER_HOW_AND_WHY.md)

## We Fix What Stock Breaks — And Run Losslessly Faster Doing It

Most LLM speedups trade away model quality through lossy quantization, while standard GPU `BF16` kernels (`PyTorch` / `cuBLAS`) haul full `2.00 B/wt` duplicates out of VRAM on every token and silently mutate **88%–100%** of output logits whenever other requests join a batch. This repository ships two engines backed by **`158` zero-`sorry` Lean 4 theorems over `Mathlib4`** and one cross-platform drop-in runtime (`pip install ./rust_backend`, Linux & Windows, `SM 7.0+` Volta through `SM 8.0+` Blackwell CUDA PTX + multi-core AVX2) delivering **both** lossless GPU speed/VRAM compression **and** bit-for-bit reproducibility:

### 1. Lossless `0`-ULP Sub-2-Byte GPU Speed & VRAM Compression (`patch_hybrid_gpu_llm` + Engine I)

- **`0`-ULP Lossless Weights in `1.25–1.50 B/wt` (`-19.0%` to `-28.1%` Whole-Model Weight Memory, `0 B` Unpack Scratch):** Reconstructs **100% of original `BF16` weights bit-for-bit (`0` ULP error, `0` retraining)** directly inside GPU `.shared` SRAM (`cb10–12` sign-split codebooks + 32-lane warp-coalesced `u16` CSR outlier tail + zero-scratch `mma.sync` Tensor Cores + `FusedSwiGLU` + `CUDAGraph`).
- **Raises 10-Model Open-Weight LLM Throughput by `+88.0%` on Average (`+79.4%` Pure `B=1` Decode; Wait Cut to `62.2%` of Stock) Under One Zero-Tuning Default Call ([`cloud_gpu_l4_10models_upgraded_receipt.json`](rust_backend/cloud_gpu_l4_10models_upgraded_receipt.json)):**
  - **OpenAI `GPT-2` (`124M`) & `GPT-2-XL` (`1.56B`):** Single-user chat wait cut down to **`22.8%–23.6%` (`4.23x` pure decode `522.8` vs. `123.5 tok/s`; `4.39x` `model.generate` `482.0` vs. `109.7 tok/s`)** and **`48.5%–49.4%` (`2.02x–2.06x` faster, `64.7` vs. `32.0 tok/s`)** of Stock `cuBLAS`.
  - **Alibaba `Qwen2.5-1.5B`, `Qwen2.5-3B`, Meta `Llama-3.2-1B/3B` & Microsoft `Phi-3.5-mini`:** Wait cut down to **`41.1%–42.0%` (`2.38x–2.44x` faster, `77.5` vs. `32.6 tok/s`)** on `Qwen2.5-1.5B`, **`51.9%–58.4%` (`1.71x–1.93x` faster, `100.5 tok/s`)** on `Llama-3.2-1B`, **`59.8%–65.0%` (`1.54x–1.67x` faster, `41.4 tok/s`)** on `Qwen2.5-3B`, **`71.3%–79.0%` (`1.27x–1.40x`)** on `Llama-3.2-3B`, and **`80.5%–83.3%` (`1.20x–1.24x`)** on `Phi-3.5-mini`; 16-question shared-document batches finish **`7.00x–17.05x` faster than Stock sequential (mean `12.72x`) and `1.22x–1.92x` faster than Stock GPU-batched (mean `1.65x`)** across all 10 tested models (`GPT-2`, `Llama-3.1/3.2`, `Phi-3.5-mini`, `Mistral-7B-v0.3`, `Qwen2.5-1.5B/3B/7B`).
  - **Flagship `7B–8B` Speed & 8 GB / 12 GB Home-GPU Capacity Cliff:** Under default `codebook_bits=0`, `model.generate` rises by **`+20.5%` to `+24.2%`** (`+18.1%` to `+21.5%` pure decode, hitting `>80%` of the L4's physical `300 GB/s` GDDR6 pin ceiling; **`1.66x–1.87x` faster than Stock batched** on 16-Q workloads, and `+6.4%..+10.6%` faster even in forced max-compression `cb11`) across `Qwen2.5-7B`, `Llama-3.1-8B-Instruct`, and `Mistral-7B-Instruct-v0.3`; fits `3B` models (`4.93 GiB` peak) resident on **8 GB** cards and `Qwen2.5-7B` (`11.29–11.61 GiB` peak) resident on **12 GB** cards (where `15.86 GiB` Stock crashes or spills over PCIe); auto-streams `Qwen2.5-7B` inside **`5.93 GiB`** and `Llama-3.1-8B` inside **`7.18 GiB` peak VRAM** under a clean-card 8 GB cap (`2.01x–2.09x` faster on 16-Q batches than uncapped `16–17 GiB` Stock sequential); and flexes down to **`3.45–3.47 GiB` dedicated VRAM (`2.45x–2.55x` Stock throughput)** on a live 8 GB Windows 11 desktop GPU already loaded with desktop apps.
- **Sub-`N^2.25` Exact Matrix & Algebra Breakthroughs (`Engine I` & `CSD-Horner-T5`):** Pure-Rust `SM 7.0+` GPU PTX executes exact 64-bit `15,625 x 15,625` $\mathbb{F}_5^d$ incidence matrix products (`99.90%` fewer arithmetic steps: `7.63T -> 7.51B`) in **`54.3 ms` on Cloud NVIDIA L4 vs. `18.55 s` `cuBLAS` `FP64` (`99.71%` less time / `341.7x`; `793.8x` on RTX 3060 Ti; `14.1x–17.4x` vs. `FP32`; `1.37x` faster than Ada Tensor-Core `INT8`)**; 22-thread Rust CPU (`0.836 s`) outruns **all 11 physical Xeon Sapphire Rapids AVX-512 `DGEMM` cores (`9.46 s`) by `11.30x`**; prepared `22,595`-bit exact determinants outrun `FLINT 0.9.0` by **`29,450x`** (`6.09 s -> 0.207 ms`); degree-3 `PortSolve` outruns `FLINT` cold by **`3,259x`**; and zero-multiplier `K64` `CSD-Horner-T5` beats Classical C11 multiply by **`2.78x–12.75x`** (`6.55x` vs. 1-T AVX-512 `DGEMM` in 22-T Rust with `0` multiplications).

### 2. Same Prompt. Eight More Requests. Did the Scores Change? (`patch_exact_zero_mul_bf16`)

**Stock `BF16` failed the batch-stability test on both GPUs, while our exact zero-multiplier `BF16` engine kept all `1,519,360` scores bit-for-bit identical on each.**

We gave **Qwen2.5-1.5B** the exact same prompt alone (`batch = 1`) and as the first of nine requests (`batch = 9`), and counted how many of its `BF16` token scores (logits) changed:

| GPU | Stock PyTorch / `cuBLAS` scores changed | Our exact zero-mul scores changed |
|---|---:|---:|
| [NVIDIA L4 · published cloud run](rust_backend/cloud_gpu_l4_hybrid_receipt.json) | `1,400,827 / 1,519,360` (**92.2%**) | **`0 / 1,519,360` (0%)** |
| **GeForce RTX 3060 Ti · 8 GB desktop** | `1,336,729 / 1,519,360` (**88.0%**) | **`0 / 1,519,360` (0%)** |

On the 8 GB desktop card (`batch = 1 -> 9 -> 1`), repeating the prompt alone changed **zero scores with either method**—proving Stock's `88.0%` (`1.34M`-logit) mutation was triggered purely by eight unrelated requests joining the batch (across our 10-model suite, Stock `BF16` batching flips up to `14/16` generated answers, whereas `patch_exact_zero_mul_bf16` changes **zero**).

#### Reproduce the Batch-Invariance Audit in Two Commands

From the repo root with CUDA PyTorch installed:

```bash
python -m pip install "./rust_backend[hf]" "transformers>=4.48.1"
python rust_backend/demo_batch_invariance.py
```

Requires a `BF16`-capable NVIDIA GPU (`SM 7.0+`) and driver, Rust/Cargo `1.85+`, and `GCC` (Linux) or `MSVC` x64 Build Tools (Windows); GPU PTX kernels ship precompiled. First run downloads `~3.1 GB` of `Qwen2.5-1.5B` weights. *(Note: this zero-multiplier `T4` exact-audit path streams `~6.35 GiB` of unrounded bit-plane plans from host RAM so `1.83 GiB` peak VRAM suffices on an 8 GB GPU; for everyday chat speed and `-23%..-28.6%` VRAM compression below Stock, use `patch_hybrid_gpu_llm` / `--hybrid-gpu` below.)*

<details>
<summary>Tested versions, CUDA PyTorch setup, and how to read the audit output</summary>

| GPU | Python | PyTorch | CUDA | Transformers |
|---|---|---|---|---|
| NVIDIA L4 (`24 GB`) | 3.12.3 | 2.9.1+cu129 | 12.9 | 5.27.1 |
| RTX 3060 Ti · Windows (`8 GB`) | 3.13.1 | 2.6.0+cu124 | 12.4 | 4.48.1 |
| RTX 3060 Ti · Debian under WSL (`8 GB`) | 3.13.5 | 2.6.0+cu124 | 12.4 | 4.48.1 |

For a fresh desktop Python environment, install CUDA PyTorch before running the two commands above:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

The audit (`rust_backend/demo_batch_invariance.py`, matching `rust_backend/benchmark_cloud_gpu_l4.py`) uses eager attention with the KV cache disabled and compares each path against itself (`batch = 1` vs. row `0` of `batch = 9`, followed by a `batch = 1` repeat-alone control) on the pinned [`Qwen2.5-1.5B` snapshot](rust_backend/rust_qwen_benchmark_receipt.json). A top-1 flip means the highest-scoring token changed at a prompt position; if one occurs at the final prompt position, the script prints both next-token choices. Stock mutation counts vary slightly across GPU architectures and `cuBLAS` versions; any nonzero change on the exact zero-mul path fails the check.

</details>

### 3. Real-World Performance on an 8 GB Consumer GPU (Active Windows 11 Multitasking)

Running full `14.19 GiB` `BF16` **`Qwen2.5-7B`** on an **8 GB GeForce RTX 3060 Ti** while actively driving a Windows 11 display, browser tabs, and desktop apps (`2.09–3.77 GiB` of physical VRAM already occupied before loading), Stock PyTorch averaged **`0.92 tok/s`** (`34.80 s` per 32-token reply). Our NVML-adaptive AutoStreamer automatically sensed free physical WDDM VRAM and delivered **`2.25 tok/s` — `2.45x` the throughput (`14.22 s` per reply, `59.1%` less generation wait) while using `42.9%` less peak dedicated GPU memory (`3.47 GiB` vs. `6.08 GiB`)**.

- **Fast-Startup Separate-Normalization Configuration (`fold_rmsnorm=False`):** Loaded and prepared in **`15.04 s` (faster than Stock's `20.70 s` load!)**, delivered **`2.55x` Stock throughput (`2.27` vs. `0.89 tok/s`)** at **`43.5%` less dedicated VRAM (`3.45 GiB` vs. `6.11 GiB`)**, and completed all 11 benchmark replies **from cold load to final token in `170.41 s` vs. `417.25 s` (`59.2%` less total wall-clock time)**.
- **[Full desktop benchmark, 4-page PDF brief, 25 ms NVML telemetry & reproducible runner (`benchmarks/desktop-8gb/`)](benchmarks/desktop-8gb/README.md)**

### 4. Enterprise & Cloud Serving: Drop-In vLLM Plugin (+ Companion SGLang Adapter) With **Zero Quantization Degradation (`0`-ULP)**

Unlike lossy `INT4` / `AWQ` / `GPTQ` / `FP8` quantization—which snaps weights onto a coarser grid and permanently degrades reasoning, coding, and math accuracy—ArtCog's out-of-tree serving plugin reconstructs **100% of original `BF16` weights bit-for-bit (`0`-ULP error, `0` calibration data, `0` pre-quantized files)** directly inside GPU `.shared` SRAM (`BM = 64` 8-warp `ldmatrix -> mma.sync` Tensor Cores, `0 B` unpack scratch). Cloud operators append a single CLI flag (`--quantization artcog_cb`, `artcog_cb11`, or `artcog_exact`) to untouched `BF16` HuggingFace checkpoints inside **vLLM** (`vllm.general_plugins` auto-discovery alongside vLLM V1 `torch.compile`, `FULL_AND_PIECEWISE` CUDA Graphs, PagedAttention, FlashAttention-2, Automatic Prefix Caching, and Tensor Parallelism), with a companion **SGLang** adapter (`python -m sglang_artcog`) sharing the identical compiled Rust/PTX custom ops. Verified end-to-end in isolated subprocesses on Cloud **`NVIDIA L4` (`24 GB`, `vLLM 0.35.0`)**:

- **Nearly Doubles Concurrent User & Context Capacity (`+80.3%` to `+89.5%` More `KV` Cache at `0`-ULP):** On `Qwen2.5-7B-Instruct`, Stock vLLM `BF16` leaves only `4.37 GiB` (`77,824` tokens, `19.0x` max 4K concurrency) for active user sessions; `--quantization artcog_cb` expands `KV` memory to **`7.82 GiB` (`140,288` tokens, `+80.26%` / `1.80x`, `34.25x` max 4K concurrency)** and `--quantization artcog_cb11` expands it to **`8.20 GiB` (`147,456` tokens, `+89.47%` / `1.89x`, `36.0x` max 4K concurrency)** with **zero model degradation**.
- **Pushes Raw Lossless `tok/s` Above Both Stock HuggingFace AND Stock Compiled `vLLM` (`B = 1..16` & 48-Tenant Long Context):** Even *on top of* Stock vLLM's C++ CUDA Graphs and `FlashAttention-2`, `--quantization artcog_cb` raises throughput across **`B = 1` (`+22.27%`, `21.63` vs. `17.69 tok/s` — `+29.2%` faster than Stock HF `16.74 tok/s`), `B = 4` (`+12.41%`), `B = 8` (`+10.90%`), and `B = 16` (`+2.27%`, `266.77 tok/s` — `+85.5%` faster than Stock HF batched)** on `Qwen2.5-7B-Instruct`, reaches **`44.50 tok/s` at `B = 1` on `Qwen2.5-3B-Instruct` (`+14.43%` over Stock vLLM `38.89 tok/s`; `+66%–81%` over Stock HF `24.55–26.87 tok/s`)**, holds `97.6%` parity at `B = 32`, and finishes `48` concurrent long-context sessions (`112,512` active `KV` tokens) in **`53.22 s` vs. `66.70 s` (`+25.33%` higher throughput; `+13.50%` in `artcog_cb11`)**.
- **Unlocks Lossless `7B` Serving on `12 GB` GPUs (`Crash -> 56.56 tok/s`) & Zero-Mul Batch Determinism (`artcog_exact`):** Under a `12 GB` VRAM cap (`11.90 GiB`), Stock vLLM `BF16` crashes on boot (`-3.53 GiB` available `KV` cache), whereas `--quantization artcog_cb11` **boots cleanly in `11.06 GiB`** with FULL CUDA Graphs and serves live `B = 4` traffic at **`56.56 tok/s`**; `--quantization artcog_exact` evaluates linear layers with **zero hardware multiplications** (`16/16` exact `B = 1` vs. `B = 9` token-ID match).
- **[Full vLLM & SGLang quickstarts, scope notes, production `Dockerfile`, & Cloud `L4` serving receipt (`benchmarks/vllm-serving/`)](benchmarks/vllm-serving/README.md)**

---

## Archive Overview

Self-contained formal verification (`158` Lean 4 public theorems across `4` modules under the repository's MIT license over `Mathlib4` + `11` principal Palomar [`PALOMAR-2026-12-22-000144`](https://palomar-registry.org/entry.html?id=PALOMAR-2026-12-22-000144&version=1) `Challenge.lean` audit theorems, `0` `sorry`, `0` `native_decide`, `0` custom axioms; sharing `7` self-contained `CartesianGridBoundary` theorems with Companion Paper 1's `128` theorems for `279` distinct theorems total), dedicated Google Cloud 4th-Gen Intel Xeon Sapphire Rapids (`c3-standard-22`, `Platinum 8481C`, `GCC 11.4 -O3 -march=native`) C11 + 22-thread Pure-Rust + `FLINT 0.9.0` benchmark suite (**canonical projective-prefix pure-Rust `SM 7.0+` GPU PTX [`54.3 ms` on Cloud `NVIDIA L4`; `81.7 ms` on RTX 3060 Ti] outrunning GPU `cuBLAS` `FP64` by `341.67x–793.8x`, approximate `cuBLAS` `FP32` by `14.11x–17.42x`, and Ada Tensor-Core `INT8` [`74.4 ms`] by `1.37x` [`2.26x` on 24-bit `B`]**, **22-thread pure-Rust CPU [`0.836 s`] outrunning all 11 physical Sapphire Rapids AVX-512 OpenBLAS `DGEMM` cores combined [`9.46 s`] by `11.30x`**, and 1-thread C11 [`3.75 s`] beating 1-thread AVX-512 `DGEMM` [`107.88 s`] by `28.73x` [`5.31x` cold] and 1-thread hardware `AMX-INT8` [`4.88 s`] by `1.30x` [`11.82x` on 24-bit `B`, `25.63x` in 22-T Rust] at `N = 15,625`, `6.60x` [`2.20x` vs. 11-core in 22-T Rust] at `N = 3,125`, cutting `N = 15,625` transform additions by `3.37x` and 4-tap total ops `21.24B -> 7.51B`; block-tiled `F_5^d` padding beating unpadded 1-thread AVX-512 `DGEMM` by `1.34x-2.47x` at `n = 1,024, 2,500`; `2.35x` vs. C11 CSR, `5.22x` vs. SuperLU, and **`3,259x` cold / `63.2x` vs. cached inverse against `FLINT 0.9.0` `nmod_mat`** on degree-3 `PortAction`/`PortSolve`; prepared `O(N)`-block `22,595`-bit hidden-shuffled determinants **`29,450x` faster prepared and `3,184x` faster cold than `FLINT` `fmpz_mat.det()`** [`414,725x` vs. 814-prime C11 modular Gauss]; `44.9x` prepared / `34.2x` cold projective `4x4`-line `Q`-solves vs. `FLINT` Dixon `fmpq_mat.solve()`; 384-bit-guarded + certified `< 2^53` `FP64` SIMD unimodular unit-shear perturbations + continued updates `< (1/2) N^(9/4)` [`1.51x` faster than 1-T AVX-512 BLAS low-rank at `N = 3,125, r = s = 1`]; compact `K64` sub-panel zero-multiplier `CSD-Horner-T5` shrinking live sparse plans by `2.11x-4.44x` [`2.76x` smaller than dense `FP64`], beating Classical C11 multiply outright by `2.78x-12.75x`, and **beating 1-thread AVX-512 `DGEMM` by `6.55x` in 22-thread pure Rust [`3.03` vs. `19.84 ms`; `1.86x` at `625^2`] with `0` multiplications**; and zero-multiplier BF16 `SharedTernaryHornerT4` beating 128-bin accumulation by `2.53x-5.67x` with `2.23x-3.74x` partitioned mixed-drive speedups), plug-and-play cross-platform (**Linux & Windows**) pure-Rust multi-core AVX2 + universal `SM 7.0+` & `SM 8.0+` (`Volta V100` through `Blackwell B200`, `0` `.local` spill bytes across all `51/51` Engine I, Engine II, 2D `BCCB`, & `cb10-12` + `mma.sync` kernels) CUDA PTX (`0.87-15.62 ms`, single-rounded affine `[W | b]` `0x3f81`, infinite-precision `i576` `Z * 2^-266` residual streams, `772.1x` shift collapse on `Qwen2.5-7B` `DownProj`, and `951 GOPS` zero-mul `INT8`/`INT64` GPU GEMM through `K = 140,000`) open-weight drop-in suite (`pip install ./rust_backend`, `patch_exact_zero_mul_bf16(model)` patching all `197/197` linear layers of `Qwen2.5-1.5B` inside `1.825 GiB` peak VRAM on a shared 8 GB GPU in `18.42 s` [`~5.8 s` unshared] with `0 / 1,519,360` CPU-vs.-GPU or `b=1` vs. `9` logit mutations and `0` fallback to `F.linear`), Icarus Verilog 12.0 (`277/277` assertions) + Yosys 0.52 Xilinx 7-series `0 DSP48E1`, `0 RAMB18E1` SystemVerilog RTL (`resident_plan_tile.sv`, `t4_horner_tile.sv` [`3.69x-3.83x` fewer clocks than 2-clk RMW], and `bf16_round_exact.sv`), and LaTeX manuscript bundle.

For the companion formal audit of algebraic-circuit permanent boundaries and prose--Lean specification splits in both Claude's `VP != VNP` and OpenAI's `N^(9/4)` matrix-exponent releases (`128` Lean 4 theorems), see Companion Paper 1 ([hexagon:2612.03980v1](https://hexagonmath.org/2612.03980v1), [10.5281/zenodo.25391003](https://doi.org/10.5281/zenodo.25391003); Palomar Registry: [`PALOMAR-2026-12-21-000029`](https://palomar-registry.org/entry.html?id=PALOMAR-2026-12-21-000029&version=1); Lean 4 archive: [SteamPunkPhysics/The-Map-Is-Not-the-Territory-Lean](https://github.com/SteamPunkPhysics/The-Map-Is-Not-the-Territory-Lean), [10.5281/zenodo.25391308](https://doi.org/10.5281/zenodo.25391308)).

---

## Plug-and-Play Open-Weight LLM Quickstart (Linux & Windows)

> **Start Here for Plain-English + Deep Architectural Guide:** See [`WHITE_PAPER_HOW_AND_WHY.md`](WHITE_PAPER_HOW_AND_WHY.md) for the Executive Summary, Elevator Pitch, Headline Scoreboards, how Paper 1 & Paper 2 unite inside `rust_backend/`, and 60-second plug-and-play examples.

```bash
# 1. One-command install (from cloned repo, OR directly from GitHub; precompiled SM 7.0+ & SM 8.0+ PTX included)
pip install ./rust_backend
# Or directly without cloning: pip install "git+https://github.com/SteamPunkPhysics/Matrix-Efficiency-Zero-Mul-Engines.git#subdirectory=rust_backend"

# 2A. One-command 7-Lever Hybrid GPU LLM CLI (-23% to -37% VRAM, 0-ULP lossless weights, 0 B scratch, faster B=1..16, 8 GB auto-stream)
python -m zero_mul_bf16 --model Qwen/Qwen2.5-3B --max-new-tokens 64 --hybrid-gpu

# 2B. Drop-in vLLM & SGLang production serving on untouched BF16 checkpoints (+80%..+89% KV cache, faster B=1..16, 12 GB 7B fit)
pip install "./rust_backend[vllm]"
VLLM_WORKER_MULTIPROC_METHOD=spawn vllm serve Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --quantization artcog_cb
# SGLang server: python -m sglang_artcog --model-path Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --quantization artcog_cb

# 2C. Standalone batch=1 -> 9 -> 1 bit-invariance demo & CLI exact audit
python rust_backend/demo_batch_invariance.py
python -m zero_mul_bf16 --model Qwen/Qwen2.5-1.5B --max-new-tokens 32 --verify-batch-invariance
```

```python
# 3A. One-line 7-Lever Hybrid GPU preprocessor (1.25-1.50 B/wt cb10-12 + 0-scratch mma.sync + FusedSwiGLU + CUDAGraph + AutoStream)
from zero_mul_bf16 import patch_hybrid_gpu_llm, patch_exact_zero_mul_bf16, answer_questions_shared_owner
patch_hybrid_gpu_llm(model, device="cuda")  # Zero-tuning default: 1.5B 2.38x-2.44x (77.5 tok/s); 3B 1.54x-1.67x (4.93 GiB 8GB fit); 7B 11.29-11.61 GiB 12GB fit & 8GB auto-stream!

# 3B. Exact-accumulator 0-multiplier BF16 drop-in (empirically verified 0/1,519,360 batch=1 vs 9 & CPU-vs-GPU drift on Qwen2.5-1.5B)
patch_exact_zero_mul_bf16(exact_model)
exact_model.cuda()
```

---

## Directory Layout

- `LICENSE` & `NOTICE` — MIT License (`MIT`) covering the entire submitted repository snapshot, including all software, hardware RTL, Lean 4 formalizations, documentation, provenance manifest, and included manuscript files.
- `WHITE_PAPER_HOW_AND_WHY.md` — Companion architectural white paper (Elevator Pitch, One-Liners, Headline Scoreboards, Three-Model Paper 1 + Paper 2 synthesis, 7-lever GPU & `0-DSP` silicon walkthrough, and 60-second quickstarts).
- `AI_DISCLOSURE_AND_PROVENANCE.md` — Authorship, AI disclosure, toolchain, and verification provenance manifest.
- `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`, `comparator.json`, & `formalization.yaml` — Root Lean 4 (`leanprover/lean4:v4.37.1`) project manifest pinned identically to `leanprover-community/mathlib4` commit `58f6e1abecd1dd1ec62c854c5c1d0aa266502bcf`, plus Palomar `Challenge`/`Solution` Comparator configuration (`11` principal theorems across `3` groups) and `formalization.yaml` v0.4 metadata.
- `manuscript/`
  - `main.tex`, `main.pdf`, & `00README.json` — Complete LaTeX manuscript and compiled PDF (`\author{Shiva Meucci}`, with AI tool assistance disclosed in **Acknowledgments**; live Hexagon preprint: [`hexagon:2612.05096v1`](https://hexagonmath.org/2612.05096v1)).
- `lean/`
  - `Challenge.lean` & `Solution.lean` — Standalone `292`-line Palomar challenge module (`11` principal theorem statements) and zero-`sorry` solution entry point (verified by Comparator, with the exported declarations for the `11` selected statements accepted in verified mode by `con-ron --verified`).
  - `PaperProofs.lean` — Root import module across all four formal modules (`158` public theorems total):
    - `PaperProofs/CartesianGridBoundary.lean` (`7` theorems) — Infinite Cartesian-grid polynomial and rational-branch formal identity forcing separating Model 1 generic indeterminate circuits from Models 2 and 3.
    - `PaperProofs/HyperplaneIncidence.lean` (`73` theorems) — Projective `F_5^d` decomposition, universal-ring incidence inversion and non-vanishing `[Invertible (5 : R)]` pointwise reconstruction (`invertible5_incidence_reconstruction_exact`), 4-term forward (`AB`) and transpose (`A^T G`) products, slice-mode tap-contrast (`c(t) - c(0)`) / 5-point affine-line / Boyer-Moore reference-row blind recovery, end-to-end blind operator recovery over `[CommRing R] [Invertible (5 : R)]` for `|S| < d` under `4 |supp(E)| < 5^(d - |S|)` and `<= 2` corruptions on every 5-point affine line in every canonical direction orthogonal to `S` (selecting a common canonical kernel direction and proving uniqueness of the clean signal's zero-anchored decomposition, `blind_operator_direction_and_profile_identification_exact`), projective `4x4`-line contrast decoupling, 2-adic valuation exponent uniqueness (`odd_mul_two_pow_inj`), `F_5^d` unit-basis coordinate identification (`f5_basis_pairing_identifies_coord`), complete signed origin-plus-contrast determinant factorization (`det_total_plus_contrast_factorization_exact`), centered `4x4` slice Gram determinant (`gram4_slice_block_det_exact`), and universal multi-layer `[AddCommGroup R]` (`AddCircuit`) and `[CommRing R]` (`RingCircuit`) gate-counted circuit models.
    - `PaperProofs/Sub225Complexity.lean` (`46` theorems) — Zero-multiply 4-zero sparse and all-stage canonical projective-prefix radix-5 butterfly identities, `(Z/5Z)^x` residue lookup, and counted `AddCircuit` execution (`counted_projectivePrefix_radix5_addCircuit_exact`), layout-specialized `RingCircuit` evaluation-cost bounds for 4-tap and `(k, e)` 4-term hybrid incidence matrix products crossing strictly below `N^(9/4)` and `(1/2) N^(9/4)` (`< (1/2) N^(9/4)` multiplications at `N = 15,625` for 4-tap pure incidence and `k + e <= 2` four-term hybrid, and eventual `< (1/2) N^(9/4)` total evaluation gates for every fixed `(k, e)`; `counted_pureFourTap_ringCircuit_crossings_exact`, `counted_hybrid_incidence_ringCircuit_sub225_exact`), single-block (`K < 5n`) and block-tiled arbitrary don't-care padded-column completion (`blockTiled_arbitraryColCompletion_matmul_extract_exact`), constructive `2x2` and `3x3` unimodular unit-shear full-rank perturbation blocks for every `N >= 2`, counted online generic-base `3(r + s)N^2` continued-update `RingCircuit`s crossing setup-inclusive `< (1/2) Q N^(9/4)` up to `mean(r + s) <= N^(1/4)/8` over `Q >= 9N^(3/4)` updates (`counted_refreshed_continued_update_ringCircuit_sub225`), and degree-3 port-connector compression, bidiagonal recurrence, and rank-`r` Woodbury exact linear solves.
    - `PaperProofs/SharedTernaryHorner.lean` (`32` theorems) — Canonical length-`(F + 1)` Non-Adjacent Form (`NAF`) existence, uniqueness, and `<= (F + 2) / 2` Hamming sparsity for `|n| < 2^F` (`nafRecode_existsUnique_and_hamming_le`), exact 128-odd-BF16-mantissa trit bounds (`bf16_odd_mantissas_naf_stats`), bijective 4-column (`[-40, +40]`) and 5-column (`[-121, +121]`) ternary indexing, `[AddCommGroup R]`-typed zero-multiplier `hornerT4MatMul`, `hornerT5MatMul`, single-projection affine `hornerT4Affine` (`hornerT4Affine_exact`), multi-layer lossless dyadic residual accumulator `hornerT4ResidualAccum` (`hornerT4ResidualAccum_exact`), and `S`-subpanel `hornerT5SubpanelMatMul` (`hornerT5Subpanel_exact`), tight `(3^b - 1)/2 - b` single-gate minimax optimality of `b`-input signed-ternary block tables across all `b >= 1` (`signedTernaryTable_addCircuit_minAdds_exact`), the general-`b` padded `N x N` sub-cubic `O((F+1) N^3 / log N) = o(N^3)` weight-specialized `AddCircuit` family and zero-skipping NAF sparsity dominance over `F`-bit binary active-plane summation on `±(2^F - 1)` matrices (`counted_generalBlock_sharedTernaryHorner_subcubic_and_nafSparse_exact`), plus counted 116-addition/block (`121`-negation/block) weight-specialized shared-`T5` `AddCircuit`s strictly dominating unshared signed-digit Horner (`n >= 1`, `m(F + 1) >= 30` on binary `+/-` gates and `>= 60` including negations) and schoolbook `2 N^3 - N^2` matrix multiplication on square order `N = 5B` (`F = 7`, `|W_{i,k}| < 128`: `N = 5B >= 80` on binary `+/-` gates and `N = 5B >= 140` including negations; `counted_hornerT5_addCircuit_dominates_unshared_and_schoolbook`).
  - `verify_lean.py` & `lean_verification_receipt.json` — Automated `lake build`, theorem-signature extraction, and `#print axioms` check across all `158` public theorems (`0` `sorry`, `0` custom axioms). *(Formal scope note: Lean proofs verify the algebraic identities and specialized circuit evaluation gate counts; C11, Rust AVX2, CUDA PTX, LLM benchmark, and RTL synthesis measurements are validated empirically in `code/`, `rust_backend/`, and `benchmarks/`.)*
- `benchmarks/desktop-8gb/` — Real-world active-Windows-11 8 GB `GeForce RTX 3060 Ti` multitasking benchmark suite (`RESULTS.md`, `METHOD.md`, `Qwen-7B-desktop-benchmark.pdf`, `desktop-results.png`, portable `bench.py` / `verify.py` / `audit.py`, and archived 25 ms NVML telemetry across `engine-01`, `stock-01`, `unfolded-01`, and `stock-02`).
- `benchmarks/vllm-serving/` — Out-of-tree vLLM (`vllm.general_plugins`) & companion SGLang serving benchmark suite, production `Dockerfile` (`FROM vllm/vllm-openai:latest`), isolated-subprocess Cloud `NVIDIA L4` (`vLLM 0.35.0`) runner `benchmark_vllm_l4.py`, and verified `vllm_l4_serving_receipt.json` (`+80.26%` / `+89.47%` KV-cache token expansion, `+22.27%`..`+2.27%` faster `B = 1..16` serving, `+25.33%` 48-tenant long-context speedup, `11.06 GiB` `7B` boot under a `12 GB` cap where Stock crashes, and `artcog_exact` zero-mul determinism audit).
- `code/`
  - `matrix_minimal.h` & `matrix_minimal.c` — Standalone portable ISO C11 library (MSVC `19.50.35728` `/O2 /MT /LD /std:c11 /W4 /WX` and strict GCC `11.4.0 -O3 -march=native -std=c11 -Wall -Wextra -Wpedantic -Werror`, `0` warnings) implementing pruned radix-5 incidence, retained `Z = R B`, single-block and block-tiled arbitrary-`n` padding (`matmul_incidence_tiled_padded_c11`), 4-term transpose, 2,048-bit `O(N log N)` projective `4x4`-line rational solves, blind `O(N^2 log N)` 2-adic/`gcd` hidden-shuffled `F_5^d` chart discovery (`N^2` cells) & prepared `O(N)`-block multi-limb exact signed determinants (`22,595` bits at `N = 625`), compiled C11 multi-prime Hadamard-bounded modular Gauss & CSR/Gaussian comparators, degree-3 `PortAction` & `PortSolve` (`N = 2n^2 - n` up to `8,128`), 128-bit-guarded Boyer-Moore additive recovery, unimodular shears & 384-bit-guarded staged `3(r+s)N^2` continued updates, compact `K64` sub-panel 0-mul `CSD-Horner-T5` (`csd_horner_t5_cpu_*`, `2.78x-12.75x` faster than Classical C11), and matched 8-drive & partitioned mixed-drive exact BF16 engines (`SharedTernaryHornerT4`, `bf16_shared_ternary_horner_t4_partitioned_c11`, `CertifiedFastMul`, `Mode 0`, `128-Odd-Bin`, `Per-Cell 576b`).
  - `resident_plan_tile.sv`, `t4_horner_tile.sv`, `bf16_round_exact.sv`, `tb_resident_plan_tile.sv`, `tb_t4_horner_tile.sv`, `verify_rtl.py`, & `rtl_synthesis_receipt.json` — Zero-stall `0`-DSP, `0`-bucket-BRAM SystemVerilog RTL for both `Mode 0` and 4-slot `SharedTernaryHornerT4`, verified across `277/277` Icarus Verilog `12.0` assertions (`145` + `132`) and Yosys `0.52` Xilinx 7-series synthesis (`7/7` targets at `0 DSP48E1`, `0 RAMB18E1`).
  - `build_code.ps1`, `build_receipt.json`, `check_vectorizer_and_multicore.py`, `benchmark_against_prior_methods.py`, & `benchmark_results.json` — Native C11 build, vectorizer/multicore audit, targeted regression checks, and controlled Cloud Xeon (`c3-standard-22`, `Platinum 8481C`, `FLINT 0.9.0`) Experiments 1-7 & 9 benchmark suite.
- `rust_backend/`
  - `pyproject.toml`, `setup.py`, `build.sh`, `build_all.ps1`, `Cargo.toml`, `Cargo.lock`, `src/t4_core.rs`, `src/cb10_core.rs`, `src/cb12_core.rs`, `src/cb_gather.rs`, `src/incidence_core.rs`, `src/t5_core.rs`, `src/odd128_core.rs`, `src/lib.rs`, `src/bin/qwen_safetensors_cli.rs`, `src/bin/matrix_bench_cli.rs`, `device/` (`build/t4_zero_mul_sm70.ptx`), `device_sm80/` (`build/t4_cb_mma_sm80.ptx`), & `win_bridge.c` — Cross-platform Linux (`libzero_mul_bf16_rust.so`) & Windows (`zero_mul_bf16_rust.dll`) `#![no_std]` Rust multi-core AVX2 + zero-spill pure-Rust `nvptx64-nvidia-cuda` (`SM 7.0+` & `SM 8.0+` `mma.sync`, `0` `.local` spill bytes across all `51/51` PTX entry points) GPU PTX suite implementing Engine I (`F_5^d` radix-5, $k$-tap, 4-term hybrid through `N = 15,625`), Engine II (compact `K64` sub-panel `T5`, `640`-block `u16` `T4` with partitioned mixed-drive AVX2, single-rounded affine `[W | b]` & GPU `i576` dyadic accumulator, `Odd128` Mode 0, and `.shared`-SRAM-tiled zero-mul `INT8 -> INT32/INT64` GPU GEMM), single-CTA `.shared`-SRAM fused 2D-FFT `BCCB` PTX, and the `1.25-1.50 B/wt` lossless sign-split `cb10`/`cb11`/`cb12` + `u16` CSR tail + 4-gear on-chip Tensor-Core `mma.sync` engine.
  - `demo_batch_invariance.py`, `zero_mul_bf16.py`, `vllm_artcog.py`, `sglang_artcog.py`, `_hybrid_embed_head.py`, `_hybrid_cudagraph.py`, `_hybrid_autostreamer.py`, `_hybrid_bccb.py`, `matrix_breakthrough_solvers.py`, `benchmark_open_weight_qwen.py`, `benchmark_cloud_qwen_4way.py`, `benchmark_cloud_gpu_l4.py`, `benchmark_cloud_10models_l4.py`, `CHANGELOG_10MODEL_UPGRADE_2026_12_23.md`, `rust_qwen_benchmark_receipt.json`, `cloud_qwen_4way_benchmark_receipt.json`, `cloud_gpu_l4_hybrid_receipt.json`, & `cloud_gpu_l4_10models_upgraded_receipt.json` — `pip install ./rust_backend` package (including auto-discovered `vllm.general_plugins` `--quantization artcog_cb` / `artcog_cb11` / `artcog_exact` and `python -m sglang_artcog` serving plugins) and one-command batch-invariance demonstration verified on Cloud `NVIDIA L4` (`22.03 GiB` usable GDDR6, `SM 8.9`) and desktop `RTX 3060 Ti` (`8 GB`) across **10 untouched open-weight models in 5 major families (`OpenAI GPT-2` `124M`/`1.56B`, `Meta Llama-3.2` `1.24B`/`3.21B` & `Llama-3.1-8B` `8.03B`, `Microsoft Phi-3.5-mini` `3.82B`, `Mistral-7B-v0.3` `7.25B`, and `Qwen2.5-1.5B/3B/7B`)**.

---

## Reproduction Instructions (From Archive Root)

### 1. Verify All 158 Lean 4 Theorems (`0` `sorry`, Standard Core Axioms Only)

```powershell
lake build PaperProofs Challenge Solution
python lean/verify_lean.py
```

### 2. Compile Native C11 Kernels, Verify Icarus/Yosys RTL Synthesis, and Run Experiments 1-7 & 9

```powershell
Set-Location code
powershell -ExecutionPolicy Bypass -File build_code.ps1
python verify_rtl.py
python benchmark_against_prior_methods.py
Set-Location ..
```

### 3. Build Cross-Platform Rust AVX2 + `SM 7.0+` CUDA PTX Backend and Run LLM Benchmarks

```bash
# Linux:
cd rust_backend && ./build.sh && python3 demo_batch_invariance.py && python3 benchmark_open_weight_qwen.py && cd ..
```

```powershell
# Windows:
Set-Location rust_backend
powershell -ExecutionPolicy Bypass -File build_all.ps1
python demo_batch_invariance.py
python benchmark_open_weight_qwen.py
Set-Location ..
```

### 4. Compile Manuscript PDF

```powershell
Set-Location manuscript
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Set-Location ..
```
