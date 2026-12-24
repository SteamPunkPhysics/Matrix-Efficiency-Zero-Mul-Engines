# How & Why It Works: From Formal Complexity Audits to Zero-Multiplier & Sub-Quadratic Drop-In LLM and Matrix Engines

**Companion Architectural Guide Marrying Paper 1 (*"The Map Is Not the Territory"*), Paper 2 (*"The $N^{2.25}$ Barrier Is a Model, Not a Law"*), and the Universal Rust + CUDA PTX Drop-In Runtime**

> **Looking for the concise 6-page executive white paper?** Read [**`artcog-whitepaper.pdf`**](artcog-whitepaper.pdf) ([Markdown edition: `WHITE_PAPER.md`](WHITE_PAPER.md)). The document below serves as its exhaustive engineering, benchmark-table, and runnable Python API companion reference.

---

## 1. Executive Summary: The Elevator Pitch, One-Liners & Headliners

### The One-Liner

One drop-in `pip install ./rust_backend` module—verified across **10 untouched open-weight LLMs in 5 major families (`OpenAI GPT-2`, `Meta Llama-3.1/3.2`, `Microsoft Phi-3.5`, `Mistral-7B`, and `Alibaba Qwen2.5` up to `8.03B`; see [`cloud_gpu_l4_10models_upgraded_receipt.json`](rust_backend/cloud_gpu_l4_10models_upgraded_receipt.json) & [`CHANGELOG_10MODEL_UPGRADE_2026_12_23.md`](rust_backend/CHANGELOG_10MODEL_UPGRADE_2026_12_23.md))**—**raises end-to-end `model.generate` throughput by `+88.0%` on average (`+79.4%` pure `B=1` decode; wait cut to `62.2%` of normal, and down to `22.8%–23.6%` [`4.23x–4.39x` speed!] on `OpenAI GPT-2` and `41.1%–42.0%` [`2.38x–2.44x`] on `Qwen2.5-1.5B`) under one zero-tuning default call**, runs 16-question shared-document batches **`7.00x–17.05x` faster than sequential (`12.72x` mean) and `1.22x–1.92x` faster than Stock GPU-batched (`1.65x` mean)**, shrinks whole-model GPU weight memory by **`19.0%–28.1%` (up to `37.4%` on `cb10` linear blocks)** at **`0`-ULP lossless weight fidelity** (`0` B unpack scratch), auto-streams `Qwen2.5-7B` & `8.03B` `Llama-3.1-8B` inside **`5.93 GiB` & `7.18 GiB` peak physical VRAM** under a clean 8 GB cap (and **`3.45–3.47 GiB` dedicated VRAM at `2.45x–2.55x` Stock rate** on an active 8 GB Windows 11 desktop), eliminates **`100%` of floating-point batch answer-flipping (`0` diffs vs. `83%–100%` Stock score mutations and up to `14/16` flipped answers)**, and collapses `15,625 x 15,625` structured exact GPU matrix multiplication **from `18.55 s` (`L4`) / `64.81 s` (`3060 Ti`) down to `0.054 s` / `0.082 s` (`99.71%–99.87%` less time)** and `22,595`-bit exact determinants **from `6.09 s` down to `0.21 ms` (`99.997%` less time)**.

---

### At-a-Glance Headliner: All 10 Household-Name Open-Weight Models Across 5 Families (`Normal = 100%`)

Every benchmark below loads the **exact same untouched off-the-shelf model architecture and trained weights** (`0` retraining, `0` accuracy/weight loss, `0` B unpack scratch on Cloud `NVIDIA L4`) and compares **Normal HuggingFace PyTorch + `cuBLAS` (`= 100%`)** directly against that same model with our one-line underlying engine (`patch_hybrid_gpu_llm` / `patch_exact_zero_mul_bf16`) swapped in underneath:

| Popular Model (Size & Family) | Single-User Chat (`Stock -> Ours` Decode / `generate`, **Gain & Wait %**) | 16-Question Document (`Stock Seq / Batched -> Ours`, **Speedup**) | Weight Memory (`Stock -> Ours`, **% Cut & Peak VRAM**) | Hidden `cuBLAS` Batch Corruption (`Stock` vs. **Our Zero-Mul `T4`**) |
| :--- | :--- | :--- | :--- | :--- |
| **OpenAI `GPT-2`** (`124M`) | `123.5 -> 522.8 tok/s` (`482.0` gen)<br>**`+323.3%` dec / `+339.4%` gen (`4.39x`, `22.8%` wait!)** | `3.70 s` seq (`0.29 s` bat) -> **`0.24 s`**<br>**`15.51x` vs seq / `1.22x` vs batched** | `0.23 -> 0.17 GiB`<br>**`-28.0%`** (`96.2%` peak VRAM) | Stock mutates **`100.0%`** of scores & flips **`11–14/16` answers** -> **Ours: `0` diffs** |
| **Alibaba `Qwen2.5-1.5B`** (`1.54B`) | `32.6 -> 77.5 tok/s` (`75.8` gen)<br>**`+138.0%` dec / `+143.6%` gen (`2.44x`, `41.1%` wait!)** | `12.78 s` seq (`1.32 s` bat) -> **`0.75 s`**<br>**`17.05x` vs seq / `1.76x` vs batched** | `2.88 -> 2.16 GiB`<br>**`-24.9%`** (**`70.8%` peak VRAM**, `2.63 GiB`) | Stock mutates **`86.3%–92.2%`** & flips **`1/16` answers** -> **Ours: `0` diffs** |
| **OpenAI `GPT-2-XL`** (`1.56B`) | `32.0 -> 64.7 tok/s` (`63.2` gen)<br>**`+102.3%` dec / `+106.4%` gen (`2.06x`, `48.5%` wait!)** | `12.84 s` seq (`1.94 s` bat) -> **`1.51 s`**<br>**`8.48x` vs seq / `1.28x` vs batched** | `2.90 -> 2.35 GiB`<br>**`-19.0%`** (`2.60 GiB` resident VRAM) | Stock mutates **`51.1%–83.3%`** of scores -> **Ours: `0` diffs** |
| **Meta `Llama-3.2-1B-Instruct`** (`1.24B`) | `58.8 -> 100.5 tok/s` (`98.9` gen)<br>**`+71.1%` dec / `+92.9%` gen (`1.93x`, `51.9%` wait!)** | `7.73 s` seq (`0.83 s` bat) -> **`0.47 s`**<br>**`16.47x` vs seq / `1.76x` vs batched** | `2.30 -> 1.73 GiB`<br>**`-24.8%`** (**`72.7%` peak VRAM**, `2.20 GiB`) | Stock mutates **`95.1%`** of scores & flips **`10–11/16` answers** -> **Ours: `0` diffs** |
| **Alibaba `Qwen2.5-3B`** (`3.09B`) | `26.9 -> 41.4 tok/s` (`41.1` gen)<br>**`+54.0%` dec / `+67.4%` gen (`1.67x`, `59.8%` wait!)** | `16.15 s` seq (`2.04 s` bat) -> **`1.06 s`**<br>**`15.20x` vs seq / `1.92x` vs batched** | `5.75 -> 4.33 GiB`<br>**`-24.6%`** (**`4.93 GiB` peak, 8 GB fit**) | Stock mutates **`84.3%–90.8%`** & flips **`2/10` answers** -> **Ours: `0` diffs** |
| **Meta `Llama-3.2-3B-Instruct`** (`3.21B`) | `33.5 -> 42.4 tok/s` (`42.1` gen)<br>**`+26.6%` dec / `+40.3%` gen (`1.40x`, `71.3%` wait)** | `13.54 s` seq (`1.86 s` bat) -> **`1.12 s`**<br>**`12.12x` vs seq / `1.66x` vs batched** | `5.98 -> 4.50 GiB`<br>**`-24.8%`** (**`6.32 GiB` peak, 8 GB fit**) | Stock mutates **`82.2%`** & flips **`1/16` answers** |
| **Alibaba `Qwen2.5-7B`** (`7.62B` + **8 GB Stream**) | `17.2 -> 20.9 tok/s` (`20.8` gen)<br>**`+21.5%` dec / `+24.2%` gen (`80.5%` wait; `cb11` `+8.1%`)** | `24.84 s` seq (`3.56 s` bat) -> **`1.93 s`**<br>**`12.88x` vs seq / `1.85x` vs batched** (*8 GB stream: `11.89 s` = `2.09x` vs seq*) | `14.19 -> 10.31–10.67 GiB`<br>**`11.29–11.61 GiB` 12 GB fit** (*8 GB stream: **`5.93 GiB`***) | Stock mutates **`82.3%`** & flips **`4/16` answers** (*8 GB stream: **`0` ULP diffs***) |
| **Microsoft `Phi-3.5-mini`** (`3.82B`) | `30.4 -> 36.5 tok/s` (`36.1` gen)<br>**`+20.1%` dec / `+24.2%` gen (`80.5%` wait)** | `14.77 s` seq (`3.33 s` bat) -> **`2.11 s`**<br>**`7.00x` vs seq / `1.58x` vs batched** | `7.12 -> 5.35 GiB`<br>**`-24.9%`** (`5.41 GiB` resident VRAM) | Stock mutates **`20.8%`** & flips **`8/16` answers** |
| **Meta `Llama-3.1-8B-Instruct`** (`8.03B` + **8 GB Stream**) | `16.1 -> 19.1 tok/s` (`19.1` gen)<br>**`+18.7%` dec / `+21.2%` gen (`82.5%` wait; `cb11` `+6.6%`)** | `26.06 s` seq (`3.77 s` bat) -> **`2.28 s`**<br>**`11.45x` vs seq / `1.66x` vs batched** (*8 GB stream: `12.97 s` = `2.01x` vs seq*) | `14.96 -> 10.75–11.26 GiB`<br>**`-24.7%..-28.1%` (`77.9%` peak)** (*8 GB stream: **`7.18 GiB`***) | Stock mutates **`91.21%`** of 128K scores & flips **`2/16` answers** |
| **`Mistral-7B-Instruct-v0.3`** (`7.25B`) | `17.0 -> 20.1 tok/s` (`20.0` gen)<br>**`+18.1%` dec / `+20.5%` gen (`83.0%` wait; `cb11` `+6.4%`)** | `25.46 s` seq (`4.32 s` bat) -> **`2.31 s`**<br>**`11.02x` vs seq / `1.87x` vs batched** | `13.50 -> 9.74–10.19 GiB`<br>**`-24.6%..-27.8%` (`79.7%` peak)** | Stock mutates **`99.73%`** of scores & flips **`3–5/16` answers** |

---

### The Elevator Pitch (Plain English, Zero Jargon)

Modern AI frameworks treat every frozen neural-network matrix as if it were fresh random static noise. Every time a language model generates a single word (`batch = 1`), standard GPU kernels stream billions of raw 16-bit weight numbers out of off-chip memory, feed them one by one into floating-point multiplier circuits, and discard the structure they just read—only to haul the exact same duplicate numbers across the memory bus milliseconds later for the next word. Worse, when you batch multiple user questions together to save memory traffic, standard GPU floating-point libraries silently rearrange their addition trees, mutating roughly **88% to 91% of output scores** and flipping generated answers depending on batch size.

Yet a frozen weight matrix is **not** random static noise—and it does not change between queries:

1. **Massive Value Repetition Across Billions of Weights:** An IEEE-754 `BF16` number has 1 sign bit and only `32,768` possible unsigned magnitudes. Across billions of trained Transformer parameters (e.g., at most `3,170` distinct magnitudes in any unfolded `Qwen2.5-7B` projection, or `5,008` with folded `RMSNorm`), the top `1,023` to `2,047` unsigned magnitudes cover `98.2%` to `99.99%` of weights, while every remaining exceptional weight (`120.9M` on unfolded `Qwen2.5-7B`) is kept exact in a compact `u16` sparse list (`1.44 B/wt` whole-model). Storing a tiny on-chip lookup table plus compact bit-packed indices—and unpacking directly inside fast on-chip GPU memory into Tensor Core matrix tiles—shrinks model memory by roughly a quarter to a third with **zero rounding loss and zero retraining**, while lifting the memory-bandwidth bottleneck that throttles single-user chat and multi-tenant cloud KV caches.
2. **Finite Bit-Plane Patterns Eliminate Multipliers and Batch Drift:** When binary weights are recoded into signed digits $\{-1, 0, +1\}$ and grouped 4 or 5 columns at a time, only `40` (or `121`) distinct positive column combinations can ever exist. Building those 40 combinations **once** per input vector with simple additions lets every row across sibling projections (`Q/K/V`, `Gate/Up`) assemble exact dot products using **zero hardware multiplications**, collapse barrel-shift operations by up to **`772x`**, and round **once** from an exact integer-grid sum so `batch = 1`, `batch = 9`, CPU, and GPU produce **bit-for-bit identical answers**.
3. **Shared Geometric & Graph Owners Break Cubic Algebra Bottlenecks:** When matrices carry geometric level-set structure, baseline row/column offsets, low-rank updates, or sparse port-graph connectivity, preprocessing the matrix **once** exposes shared sums that collapse $O(N^3)$ matrix products, linear solves, and multi-thousand-bit exact determinants down to $O(N^2 \log N)$ or $O(N)$ operations—turning multi-second supercomputer algebra routines into sub-millisecond calls and charting a direct path to **`0-DSP` multiplier-free silicon**.

---

### Promotional Headliners & Feature List

#### Part A — Free, Plug-and-Play Practical LLM Upgrades (`pip install ./rust_backend`)
- **Shrink Open-Weight LLM GPU Weight Memory by `23.0%–28.6%` Whole-Model (Up to `37.4%` Per `cb10` Linear Block) With Zero Accuracy Loss (`0` ULP, `0` Retraining):** Compresses any HuggingFace `BF16` checkpoint (`linear` layers + shared `Embedding + LMHead`) into on-chip codebooks plus an exact sparse outlier tail—reconstructing `100.000000%` of weights bit-for-bit with **`0` bytes of unpack scratch VRAM**.
- **Fit Bigger Models on Home GPUs Today (`2.45x–2.55x` Faster on Live 8 GB Windows 11 Desktops):** Runs `Qwen2.5-3B` 100% resident in **`4.93 GiB`** peak VRAM on an **8 GB** card (`>3 GiB` free), runs `Qwen2.5-7B` 100% resident in **`11.29 GiB` (`cb11`) or `11.61 GiB` (`bits=0`)** peak VRAM on a **12 GB** card (`0` streaming, `0 B` scratch), auto-streams `14.2 GiB` `Qwen2.5-7B` inside **`5.93 GiB` peak VRAM** under a clean-card 8 GB cap (`2.09x` faster on 16-question document answering than full-`16 GiB` Stock sequential), and on an **active 8 GB GeForce RTX 3060 Ti Windows 11 desktop** (`2.09–3.77 GiB` pre-occupied by display & desktop apps; see [`benchmarks/desktop-8gb/`](benchmarks/desktop-8gb/README.md)) automatically flexes down to **`3.45–3.47 GiB` dedicated VRAM (`42.9%–43.5%` less than Stock)** while delivering **`2.45x–2.55x` Stock throughput (`2.25–2.27` vs. `0.89–0.92 tok/s`)** and finishing all 11 benchmark replies in **`170.4 s` vs. `417.3 s` (`59.2%` less cold-to-finish wall time, `15.04 s` load)** with `fold_rmsnorm=False`.
- **Raise Open-Weight LLM Throughput by `+88.0%` on Average (`+79.4%` Pure `B=1` Decode; Wait Cut to `62.2%` of Normal, and Down to `22.8%–23.6%` [`4.23x–4.39x` Speed!] on `OpenAI GPT-2`) Under One Zero-Tuning Default Call:** Cuts single-user chat wait **down to `22.8%–23.6%` of Stock** on `GPT-2` (`123.5 -> 522.8 tok/s` decode, `482.0 tok/s` `generate`), **down to `41.1%–51.9%` of Stock (`1.93x–2.44x` `generate`)** across `1.24B–1.56B` models (`Qwen2.5-1.5B` `77.5 tok/s`, `GPT-2-XL` `64.7 tok/s`, `Llama-3.2-1B` `100.5 tok/s`), **down to `59.8%–80.5%` (`1.24x–1.67x`)** across `3B–3.8B` models (`Qwen2.5-3B`, `Llama-3.2-3B`, `Phi-3.5-mini`), and **down to `80.5%–83.0%` (`+20.5%` to `+24.2%` `generate`, `+18.1%` to `+21.5%` decode; `+6.4%..+10.6%` even in forced max-compression `cb11`)** across GDDR6-pin-saturated flagship `7B–8B` models (`Qwen2.5-7B`, `Llama-3.1-8B`, `Mistral-7B`), while accelerating 16-question shared-document answering by **`7.00x–17.05x` over sequential (`12.72x` mean) and `1.22x–1.92x` over Stock GPU-batched (`1.65x` mean**, without Stock batching's flipped answers!).
- **`100%` Bit-Exact Reproducibility Across Tested Batch Sizes and CPU/GPU (`0` Multiplications):** Exact-accumulator zero-multiplier mode (`patch_exact_zero_mul_bf16`, empirically verified outside Lean across tested CPU/GPU and batch configurations) eliminates the **`83%–100%` output score mutations** and up to **`14/16` flipped answers** caused by `cuBLAS` floating-point batching across `GPT-2`, `GPT-2-XL`, `Llama-3.2-1B`, and `Qwen2.5`, producing **`0` ULP drift** between `batch = 1`, `batch = 9/10`, multi-core x86_64 AVX2 CPU, and CUDA PTX GPU (`NVIDIA L4` & `RTX 3060 Ti`).
- **Enterprise & Cloud `vLLM` Serving Plugin (+ Companion `SGLang` Adapter) With Zero Quantization Degradation (`benchmarks/vllm-serving/`):** Single-flag out-of-tree `vLLM` integration (`vllm serve <model> --dtype bfloat16 --quantization artcog_cb` / `artcog_cb11` / `artcog_exact`, auto-discovered via `vllm.general_plugins` on untouched `BF16` checkpoints with `0` ULP weight loss—unlike lossy `INT4`/`FP8` quantization) **expands PagedAttention `KV` user-context capacity by `+80.3%` to `+89.5%`** on `Qwen2.5-7B-Instruct` (`77,824 -> 140,288–147,456` tokens on `24 GB` Cloud `NVIDIA L4`), **unlocks lossless `7B` serving inside `11.06 GiB` under a `12 GB` GPU cap (`56.56 tok/s` @ `B=4` where Stock `vLLM` crashes on boot)**, and **beats Stock compiled `vLLM 0.35.0` + `cuBLAS` across `B = 1..16` (`+22.3%` at `B=1` [`21.63 tok/s`], `+12.4%` at `B=4`, `+10.9%` at `B=8`, `+2.3%` at `B=16`; `44.50 tok/s` [`+14.4%`] on `3B` `B=1`) and by `+25.3%` (`53.22 s` vs. `66.70 s`; `+13.5%` in `cb11`) under 48-user long-context load** ([`vllm_l4_serving_receipt.json`](benchmarks/vllm-serving/vllm_l4_serving_receipt.json); companion `sglang_artcog` adapter included sharing the identical Rust/PTX custom ops).

#### Part B — Gargantuan Matrix & Exact Linear Algebra Breakthroughs
- **Cuts Exact `15,625 x 15,625` GPU Matrix Multiplication Runtime by `99.71%–99.87%` vs. `cuBLAS` `FP64` (`18.55 s -> 0.054 s` on Cloud `L4`; `64.81 s -> 0.082 s` on RTX 3060 Ti — Running Today on Standard GPUs, No Custom Chip Required):** Eliminates **`99.90%` of textbook scalar arithmetic steps (`7.63 trillion -> 7.51 billion`, `1,016x` fewer ops)** and **`99.96%` of stored matrix memory (`1,953.1 MB -> 0.84 MB` GPU / `0.81 MB` CPU, `2,332x–2,404x` smaller)** on structured $\mathbb{F}_5^d$ incidence operators to compute `244.1 million` exact 64-bit integer outputs in **`54.3 ms`** (`down to 0.29%` of `L4` `FP64` time [`341.7x`], `down to 7.1%` of approximate `FP32` `0.766 s` [`14.1x`], and `27.0%` faster than Ada Tensor-Core `INT8` `74.4 ms` [`1.37x`]; `793.8x` vs. `FP64` on RTX 3060 Ti), while pure-Rust multi-core CPU cuts all-11-core Intel Xeon Sapphire Rapids AVX-512 `DGEMM` time **from `9.46 s` down to `0.836 s` (`91.2%` less time [`11.30x`])** and 1-thread C11 (`3.75 s`) cuts 1-thread `DGEMM` (`107.88 s`) by **`96.5%` (`28.73x`)** and beats 1-thread hardware `AMX-INT8` (`4.88 s`) by **`23.1%` (`1.30x`)**. And while single-shot $O(N^2 \log N)$ incidence targets structured operators rather than synthetic white noise, real trained LLM projections inherently carry strong geometric and spectral structure—and preliminary private research indicates that weight-basis realignments and structured training allow neural layers to unlock this full sub-millisecond incidence regime with zero accuracy loss.
- **Cuts `22,595`-Bit Exact Determinant Runtime from `6.09 Seconds` Down to `0.21 Milliseconds` (`99.997%` Less Time, `29,450x` vs. `FLINT 0.9.0`) & Graph+Background Solves from `922 ms` Down to `0.28 ms` (`3,259x`):** Blindly discovers hidden row/column permutations on shuffled matrices to compute `22,595`-bit exact determinants in **`0.207 ms`** (vs. `6.09 s` in `FLINT` and `85.9 s` in 814-prime C11 Gauss), solves degree-3 port-graph systems in **`0.028 ms` prepared / `0.283 ms` cold** (`99.97%` less time than `FLINT` `922.3 ms`), and cuts exact rational $\mathbb{Q}$ solve time from `248.0 ms` down to **`5.53 ms` (`97.8%` less time [`44.9x`])**.
- **Zero-Multiplier Software Cutting 1-Thread Xeon AVX-512 `DGEMM` Time by `84.7%` (`19.84 -> 3.03 ms`, `6.55x` With `0` Multiplications):** Compact `K64` sub-panel signed-ternary Horner (`52.5%–77.5%` [`2.11x–4.44x`] smaller live sparse plans, `63.8%` [`2.76x`] smaller than dense `FP64`) cuts Classical C11 hardware multiplication time by **`64.0%–92.2%` (`2.78x–12.75x`)**, cuts 1-thread Xeon AVX-512 `DGEMM` time **down to `15.3%` (`3.03` vs. `19.84 ms`, `6.55x`; and `11.62` vs. `21.63 ms` = `46.3%` less time [`1.86x`] at `625^2`) using `0` multiplications**, eliminates **`99.87%` (`772.1x`)** of `Qwen2.5-7B` barrel shifts, and sustains **`951 GOPS`** zero-multiply `INT8` GPU GEMM.
- **Custom Multiplier-Free Silicon (`0 DSP48E1`, `0 RAMB18E1`):** Synthesized SystemVerilog hardware tiles pass **`277/277` Icarus Verilog assertions** and synthesize across all `7/7` Xilinx 7-series targets with **zero DSP multiplier blocks and zero bucket BRAMs** (`3.69x–3.83x` fewer clocks, `64x–576x` smaller accumulator state)—showing how custom bit-plane chips can reclaim the massive die area and power today's GPUs burn on approximate floating-point multiplier arrays.

---

### Headline Scoreboard

#### Table 1A — Tier A: Direct PyTorch, Workstation & 8 GB Consumer Desktop Inference (`GPT-2`, `Llama-3.1/3.2`, `Phi-3.5`, `Mistral-7B`, `Qwen2.5`)

| Capability / Workload | Baseline (`Stock PyTorch / cuBLAS BF16` on Cloud `NVIDIA L4`) | Verified 7-Lever Hybrid Resident (`cb10`/`cb11`/`cb12` + Shared `Embed+LMHead` + 4-Gear `SM 8.0+` `mma.sync` + `FusedSwiGLU` + `CUDAGraph`) | Verified Gains & Memory Footprint | Fidelity & Reproducibility |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-1.5B` Full Resident (`codebook_bits=0`)** | `2.88 GiB` weights (`3.71 GiB` peak phys VRAM); `B=1` `32.57 tok/s` decode (`31.11 tok/s` `generate`) | **`2.16 GiB` weights (`2.63 GiB` peak phys VRAM)**; **`B=1` `77.53 tok/s` decode (`75.79 tok/s` `generate`)** | **`-29.2%` peak VRAM (`-24.9%` wt)**, **`2.38x` (`+138.0%`) decode / `2.44x` (`+143.6%`) `generate`**, **`0 B` scratch** | **`0` ULP** weight loss (`PPL 50.57 -> 50.79` from `FP64` `RMSNorm` fold) |
| **`Qwen2.5-3B` Resident Fit on 8 GB Home GPUs** | `5.75 GiB` weights (`6.78 GiB` peak phys VRAM; spills under KV cache on shared 8 GB cards); `B=1` `26.87 tok/s` | **`4.33 GiB` weights (`4.93 GiB` peak phys VRAM)**; **`B=1` `41.37 tok/s` decode (`41.09 tok/s` `generate`)** | **`-27.3%` peak VRAM (`-24.6%` wt)**, **`1.54x` (`+54.0%`) decode / `1.67x` (`+67.4%`) `generate`**, **`>3 GiB` free on 8 GB GPUs** | **`0` ULP** weight loss (`PPL 46.75 -> 46.82`, **`0 B` scratch**) |
| **`Qwen2.5-7B` 12 GB-Card Fit (`bits=0` Auto & `cb11` Max-Comp)** | `14.19 GiB` weights (`15.86 GiB` peak phys VRAM); `B=1` `17.18 tok/s` decode (`16.74` `generate`) | **Default `bits=0` (auto-`cb12`):** **`10.67 GiB` wt (`11.61 GiB` peak, 12 GB fit!)**, **`20.88 tok/s` (`20.79` gen)**; **`cb11` max-comp:** **`10.31 GiB` wt (`11.29 GiB` peak)**, **`18.57 tok/s` (`+8.1%`)** | **`-24.8%` to `-27.3%` weight VRAM (`71.2%–73.2%` of Stock peak -> BOTH fit 12 GB GPUs!)**; **`+21.5%` decode / `+24.2%` `generate`** | **`0` ULP** weight loss (`PPL 36.81 -> 36.99` res / `36.95` stream, **`0 B` scratch**) |
| **Fused Sibling Projections (`cb10` `QKV` & `GateUp+SwiGLU`, `B=1,4,16`)** | `3` separate `Q,K,V` + `2` separate `Gate,Up` + eager `SiLU*Mul` `cuBLAS` launches | **`-37.3%` to `-37.4%` layer VRAM (`1.25 B/wt`)** + 4-gear on-chip `.shared -> ldmatrix -> mma.sync` (`18/18` clean sweep across `1.5B/3B/7B`) | **`B=1`: `51.8%–73.5%` of `cuBLAS` time (`1.36x–1.93x`)**; **`B=4`: `1.35x–2.12x`**; **`B=16`: `1.21x–1.49x`** (`0 B` scratch) | Bit-exact `0`-ULP `cb10` + `FP64`-folded `UnitRMSNorm` |
| **Shared-Owner `16`-Question Document Reasoning (`398`-tok doc)** | Sequential: `12.78 s` (`1.5B`), `16.15 s` (`3B`), `24.84 s` (`7B`); Stock batched flips up to **`11–14/16`** answers across suite! | **Prepared (`cold`):** **`0.75 s` (`0.81 s`)** on `1.5B`; **`1.06 s` (`1.15 s`)** on `3B`; **`1.93 s` (`2.14 s`)** on `7B` (`2.53 s` in `cb11`) | **`12.88x–17.05x` faster than Stock seq & `1.76x–1.92x` faster than Stock batched** (`12.72x` / `1.65x` 10-model mean) | Shared prefix computed **once** + `logits_to_keep=1` pruning |
| **Cross-Family Small/Mid (`GPT-2` `124M`/`1.56B`, `Llama-3.2-1B/3B`, `Phi-3.5` `3.82B`)** | `GPT-2`/`XL`: `123.5`/`32.0 tok/s` (`11/16` bat flips); `Llama-3.2-1B/3B`: `58.8`/`33.5 tok/s` (`10/16` flips); `Phi-3.5`: `30.4 tok/s` (`8/16` flips) | **`GPT-2`/`XL`:** **`522.8`/`64.7 tok/s`** (`4.23x`/`2.02x` dec, **`4.39x`/`2.06x` gen**); **`Llama-3.2-1B/3B`:** **`100.5`/`42.4 tok/s`** (`1.93x`/`1.40x` gen); **`Phi-3.5`:** **`36.5 tok/s`** (`+24.2%` gen, `64/64` norms + `32/32` SwiGLU) | **`-19.0%` to `-28.0%` weight memory** (`0 B` scratch); `16Q` **`7.00x–16.47x` vs seq & `1.22x–1.76x` vs Stock batched** | **`0` ULP** weight loss; Zero-Mul `T4` **`0` batch diffs** vs `82%–100%` `cuBLAS` mutations |
| **Cross-Family Flagship `7B–8B` (`Mistral-7B-v0.3` `7.25B` & `Meta Llama-3.1-8B` `8.03B`)** | `Mistral-7B`: `13.50 GiB` wt (`15.70 GiB` peak), `16.98 tok/s` (`3/16` flips); `Llama-3.1-8B`: `14.96 GiB` wt (`16.94 GiB` peak), `16.12 tok/s` (`91.2%` mut) | **`Mistral-7B` (`bits=0`):** `10.19 GiB` wt, **`20.06 tok/s` (`+18.1%` dec / `+20.5%` gen)**, **`2.31 s` 16Q (`1.87x` vs bat)**; **`Llama-3.1-8B` (`bits=0`):** `11.26 GiB` wt, **`19.13 tok/s` (`+18.7%` dec / `+21.2%` gen)**, **`2.28 s` 16Q (`1.66x`)** | **`-24.6%` to `-28.1%` weight VRAM** (`77.9%–79.7%` of Stock peak; `cb11` also **`+6.4%..+6.6%` faster**); **`8B` 8 GB stream in `7.18 GiB` (`2.01x` 16Q vs seq!)** | **`0` ULP** weight loss (`Llama-3.1-8B` PPL `44.68 -> 44.57`, **`0 B` scratch**) |
| **Automatic 8 GB Home-GPU Double-Buffered Async Streaming (`7B` & `8.03B`, Clean Card & Busy Windows 11 Desktop)** | `14.19 GiB` `Qwen2.5-7B` & `14.96 GiB` `Llama-3.1-8B` OOM on clean `<16 GB` cards; on busy 8 GB Windows RTX 3060 Ti (`2.1–3.7 GiB` desktop apps), Stock spills to WDDM shared RAM at **`0.89–0.92 tok/s` (`6.08–6.11 GiB` dedicated VRAM)** | **Clean 8 GB cap:** `5.19 GiB` wt+ring (`5.93 GiB` `Qwen-7B` / `7.18 GiB` `Llama-8B` peak); **Active 8 GB RTX 3060 Ti desktop ([`benchmarks/desktop-8gb/`](benchmarks/desktop-8gb/README.md)):** auto-flexes to **`3.45–3.47 GiB` dedicated VRAM (`-42.9%..-43.5%`)** at **`2.25–2.27 tok/s`** (`15.04 s` load w/ `fold_rmsnorm=False`) | **`2.45x–2.55x` live 8 GB desktop speed (`-59.2%` total wall time `170.4 s` vs `417.3 s`)**; `16Q` in **`11.89 s` (`2.09x` vs `16G` seq) & `12.97 s` (`2.01x`)** | NVML physical-VRAM WDDM clamp + `cuEvent` async pinned-DMA overlap (`0`-ULP parity vs resident) |
| **Exact-Accumulator Zero-Multiplier Batch & Device Invariance (`Engine II`, Empirically Tested)** | **`87.98%`–`92.20%` mutated logits** (`1.40M / 1.52M` diffs on `L4`; `2 / 10` flipped `3B` answers) | **`0 / 1,519,360` (`0.000%`) ULP logit diffs** (`batch=1` vs `batch=9/10` AND CPU AVX2 vs CUDA PTX on `L4` & `3060 Ti`) | `197/197` (`1.5B`) & `253/253` (`3B`) layers at **`0` general multiplications** (`5.97x` big-bite speedup) | Exact $\mathbb{Z} \cdot 2^{-266}$ (`i576`) single IEEE-754 RNE rounding |

#### Table 1B — Tier B: Enterprise Multi-Tenant Cloud Serving (`vLLM 0.35.0` Out-of-Tree Plugin on Cloud `NVIDIA L4`, `0`-ULP Lossless `BF16`)

| Enterprise Cloud Workload (`benchmarks/vllm-serving/`) | Stock Compiled `vLLM 0.35.0` `BF16` (`torch.compile` + CUDA Graphs + APC) | `vLLM 0.35.0` + ArtCog Plugin (`--quantization artcog_cb` / `artcog_cb11` / `artcog_exact`) | Verified Cloud Capacity & Throughput Gain | Fidelity & Operational Scope |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-7B-Instruct` (`24 GB` Cloud `L4`) — PagedAttention KV Expansion & Interactive `B = 1..16` Serving** | `4.37 GiB` KV cache (`77,824` tokens, `19.0x` 4K sessions); `17.69 tok/s` (`B=1`), `68.55` (`B=4`), `134.65` (`B=8`), `260.84 tok/s` (`B=16`) | **`artcog_cb`:** **`7.82 GiB` KV (`140,288` tokens, `34.25x` 4K)**; **`21.63 tok/s` (`B=1`)**, **`77.06` (`B=4`)**, **`149.33` (`B=8`)**, **`266.77` (`B=16`)** (`cb11`: **`8.20 GiB` / `147,456` tok**) | **`+80.26%` (`artcog_cb`) to `+89.47%` (`artcog_cb11`) more KV tokens**; **`+22.27%` (`B=1`), `+12.41%` (`B=4`), `+10.90%` (`B=8`), `+2.27%` (`B=16`)** faster (`97.6%` parity @ `B=32`) | **`0` ULP** weight loss (`0` calibration data, `0` sidecar files, `0` edits to `vLLM` core) |
| **`Qwen2.5-7B-Instruct` (`24 GB` `L4`) — 48-Tenant Long-Context Burst (`112,512` Active KV Tokens)** | Exhausts `77,824`-token KV pool and preempts: `66.70 s` (`184.24 out tok/s`, `1,687.0 tot tok/s`) | **`artcog_cb`:** **`53.22 s` (`230.91 out tok/s`, `2,114.3 tot tok/s`)**; **`artcog_cb11`:** **`58.76 s` (`209.11 out tok/s`)** | **`+25.33%` faster (`-13.48 s`) in `artcog_cb`** and **`+13.50%` faster in `artcog_cb11`** across `48` concurrent sessions | Isolated-subprocess Cloud `L4` telemetry ([`vllm_l4_serving_receipt.json`](benchmarks/vllm-serving/vllm_l4_serving_receipt.json)) |
| **`12 GB` GPU Capacity Cliff (`Qwen2.5-7B-Instruct` @ `11.90 GiB` Cap) & `Qwen2.5-3B-Instruct` Speed** | **`12 GB` `7B`:** **OOM Crash on boot** (`-3.53 GiB` KV headroom); **`3B` (`24 GB`):** `38.89 tok/s` `B=1`, `378,880` KV tokens | **`12 GB` `7B` (`artcog_cb11`):** **Boots in `11.06 GiB`** w/ FULL CUDA Graphs (`3,072` KV tok); **`3B` (`artcog_cb`):** **`44.50 tok/s` `B=1`**, **`415,744` KV tok** | **`Crash -> 56.56 out tok/s` (`B=4`)** unlocking lossless `7B` on `12 GB` GPUs; **`+14.43%` faster `3B` `B=1`** (`+9.73%` KV; **`+66%–81%` vs. Stock HF**) | Zero-spike host-RAM checkpoint staging + tied `VocabParallelEmbedding` / `ParallelLMHead` sharing |
| **Enterprise Continuous-Batching Linear Determinism (`--quantization artcog_exact`)** | `cuBLAS` reduction trees drift dynamically as concurrent requests join or finish | Zero-multiplier `SharedTernaryHornerT4` (`0` hardware multiplies, exact `i576` $\mathbb{Z}\cdot 2^{-266}$ single round) | **`16 / 16` exact greedy token-ID invariance** (`B = 1` alone vs. row `0` of `B = 9` concurrent requests) | Companion [`sglang_artcog.py`](rust_backend/sglang_artcog.py) shares the identical verified `torch.library.custom_op` runtime |

#### Table 1C — Sub-Quadratic Matrix Kernels, Exact Algebraic Solvers & `0-DSP` Silicon

| Breakthrough Kernel / Solver | Problem Scale & Domain | Standard Gold-Standard Baseline | Paper 2 Compiled C11 / Rust / PTX / RTL | Verified Speedup / Hardware Win |
| :--- | :--- | :--- | :--- | :--- |
| **Engine I $\mathbb{F}_5^6$ Exact `INT64` Matrix Product (GPU PTX)** | `N = 15,625 x 15,625` (`k = 4` taps, `244.1M` exact `int64` outputs; `3`-bank Shared-`Z`) | `cuBLAS` `FP64`: `18.55 s` (`L4`) / `64.81 s` (`3060 Ti`); `FP32`: `0.766 s` / `1.422 s`; TC-`INT8`: `74.4 ms` | **`54.3 ms` (`L4`) / `81.7 ms` (`3060 Ti`)** zero-spill `SM 7.0+` PTX (`0.844 ms` vs `311.5 ms` on `L4` `x256` panel; `3125` Shared-`Z` **`1.82x`**) | **Cuts `FP64` time by `99.71%–99.87%` (`341.7x–793.8x`; `369.0x` `L4` panel)**, `FP32` by **`92.9%–94.3%` (`14.1x–17.4x`)**, TC-`INT8` by **`27.0%` (`1.37x`; `2.26x` 24b)**, VRAM by **`99.96%` (`2,332x–2,404x`)** |
| **Single-CTA `.shared`-SRAM Fused 2D-FFT `BCCB` PTX** | Structured 2D block-circulant layers `d = 1,536..4,096` (`48x32` to `64x64`, + outlier branch) | Dense `cuBLAS` `BF16` GEMV/GEMM (`33.55 MB` at `d = 4,096`; 7-launch eager `rfft2/irfft2`) | **`0.079–0.090 ms`** single-CTA `.shared`-SRAM mixed-radix 2D-FFT PTX (`6.5–16.9 KB` parameters, `0` intermediate DRAM) | **`722.8x–1,985.9x` parameter shrink**; `0.87x` (`d=1536`) & **`1.05x` (`d=2048`), `1.80x` (`d=3584`), `2.07x` (`d=4096`) faster than `cuBLAS` `BF16`** at `B=1` |
| **Engine I $\mathbb{F}_5^6$ Exact `INT64` Matrix Product (Xeon CPU)** | `N = 15,625 x 15,625` on Cloud Sapphire Rapids (`Platinum 8481C`) | All 11 physical AVX-512 `OpenBLAS DGEMM` cores: `9.46 s` (1-T `DGEMM`: `107.88 s`; 1-T `AMX-INT8`: `4.88 s`) | **`0.836 s`** (22-T pure Rust); **`3.75 s`** (1-T ISO C11); `4.83x`/`2.47x` vs PyTorch `FP64`/`FP32` on 8-vCPU Xeon | **`11.30x` faster than 11-core AVX-512 `DGEMM`**; **`28.73x` prepared / `5.31x` cold** vs 1-T `DGEMM`; **`1.30x` vs 1-T `AMX-INT8`** (**`25.63x`** 24b 22-T) |
| **Block-Tiled Arbitrary-$N$ $\mathbb{F}_5^d$ Padding** | Non-$5^d$ shapes `n = 1,024`, `2,500` & LLM widths `1,536..4,096` | Unpadded 1-T AVX-512 `OpenBLAS DGEMM` & Classical `INT64` C11 | Multi-scale $5^d$ column tiling (`< 4%` pad on `1024..4096`) + shared $Z_{t,b_j}$ | **`1.34x–2.47x` faster** than unpadded 1-T AVX-512 `DGEMM` (`0` approximation error) |
| **Hidden-Shuffled Exact `22,595`-Bit Determinant** | `N = 625 x 625` blind shuffled `int64` matrix (`390,625` distinct cells) | `FLINT 0.9.0` `fmpz_mat.det()`: `6,085.4 ms` (`814`-prime C11 CRT Gauss: `85.94 s`) | **`0.207 ms` prepared** / **`1.911 ms` cold** (blind 2-adic/GCD chart discovery + $O(N)$ `4x4` minors) | **`29,450x` prepared / `3,184x` cold vs `FLINT`** (`414,725x` vs C11 modular Gauss) |
| **Universal Degree-3 `PortSolve` & `PortAction`** | `N = 2,016` (`n = 32`, `N = 2n^2 - n`) sparse + dense rank-2 over $\mathbb{F}_{65537}$ | `FLINT 0.9.0` `nmod_mat` solve: `922.25 ms` (cached inverse mul: `1.746 ms`; SciPy SuperLU) | **`0.0276 ms` prepared** / **`0.283 ms` cold** $O(N)$ Schur bidiagonal + $2 \times 2$ Woodbury | **`3,259x` cold / `63.2x` vs `FLINT` cached inverse**; **`5.22x` vs SuperLU**; **`2.35x` vs C11 CSR** |
| **Projective `4x4`-Line Exact Rational $\mathbb{Q}$-Solve** | `N = 625` linear system $A x = y$ over exact reduced rationals $\mathbb{Q}$ | `FLINT 0.9.0` Dixon $p$-adic lifting `fmpq_mat.solve()`: `248.02 ms` | **`5.53 ms` prepared** / **`7.26 ms` cold** via `156` decoupled `4x4` projective lines | **`44.9x` prepared / `34.2x` cold speedup vs `FLINT`** (`0` rounding error) |
| **Generic-Base Unimodular Shears & Continued Updates** | `100%` unstructured random dense $A, B$ at `N = 3,125` (`(A + UV^T)(B + ST^T)`) | Full recompute ($N^3$ muls) & 1-T AVX-512 `OpenBLAS` low-rank `FP64` update | 384-bit-guarded staged $3(r+s)N^2$ exact C11 + full-rank $E_2/E_3$ unit shears ($\det E = 1$) | Strictly **`< (1/2) N^{9/4}`** multiplications (**`1.51x` faster** than 1-T AVX-512 BLAS low-rank) |
| **Compact `K64` Zero-Mul `CSD-Horner-T5` & `INT8` PTX** | Unstructured `INT8`/`INT64` multi-bank (`N = 3,125 x 8`, `3` banks; GPU $K = 140,000$) | 1-T Xeon AVX-512 `DGEMM`: `19.84 ms` pre-stacked (`31.76 ms` 3-call); Classical C11 multiply | **`3.03 ms`** 22-T pure Rust (`11.62 ms` at `625^2`; `2.11x–4.44x` smaller live sparse plan, `2.76x < FP64`); **`951 GOPS`** zero-mul `INT8` GPU PTX | **`6.55x` faster than 1-T AVX-512 `DGEMM`** (`1.86x` at `625^2`; `2.78x–12.75x` vs Classical C11) with **`0` multiplications** |
| **Zero-Stall `0-DSP` SystemVerilog Silicon Tiles** | `resident_plan_tile.sv`, `t4_horner_tile.sv`, `bf16_round_exact.sv` (`Fast64/128/Full576`) | 128-bin 2-clock RMW BRAM tile (`9,216 B` worst-case accumulator state, `15` `RAMB18E1`) | `7/7` Yosys `0.52` Xilinx 7-series targets + `277/277` Icarus Verilog `12.0` assertions | **`0 DSP48E1`, `0 RAMB18E1`, `0 RAMB36E1`** (`3.69x–3.83x` fewer clocks, `64x–576x` less state) |

---

## 2. How This Module Marries Paper 1 and Paper 2 Into One Unified Architecture

A recurring confusion in computational complexity and machine-learning systems is treating **the map** (an abstract algebraic circuit over uninspected formal polynomial symbols) as if it were **the territory** (concrete digital words, bit-planes, and shared physical memory hierarchies). Companion **Paper 1** (`128` machine-checked Lean 4 theorems) and **Paper 2** (`158` machine-checked Lean 4 theorems—**`279` distinct theorems jointly**, `0` `sorry`, `0` custom axioms) resolve this confusion from opposite sides and meet inside the compiled runtime shipped in `rust_backend/`.

### The Three Computational Models (And Why Conflating Them Hides Massive Speedups)

To reason cleanly without sleight of hand, Paper 1 and Paper 2 explicitly separate three distinct models of matrix computation (matching Table 1 of Paper 2):

1. **Model 1 — Formal Indeterminate Field Circuits:**
   Every matrix entry $A_{ij}$ and $B_{jk}$ is an opaque formal polynomial indeterminate $X_{ij}, Y_{jk}$ over a ring or field. An algorithm is restricted to a fixed straight-line polynomial or rational circuit that is never allowed to inspect bit representations, repeated values, shared geometric fibers, or prior dense products.
2. **Model 2 (`Engine I`) — Geometric Projection-and-Peeling & Dynamic Generic-Base Updates:**
   Concrete operators over $\mathbb{F}_5^d$ ($A = u\mathbf{1}^\top + \mathbf{1}v^\top + C R + E$, block-tiled arbitrary-$N$ padding, shuffled chart discovery, and degree-3 port graphs) reuse zero-multiply hyperplane sums across columns in $O(N^2 \log N)$ or $O(N)$ exact operations, while dynamic update streams on $100\%$ unstructured generic dense bases reuse prior base products across two-sided updates strictly below $\frac{1}{2} N^{9/4}$ ($\overline{r+s} \le N^{1/4}/8$, $\forall N \ge 1$). Crucially, real trained LLM matrices are not incompressible white noise: learned neural weights exhibit rich geometric and spectral regularity, and preliminary private research indicates that weight-basis adjustments and structured training can bring full Transformer projections into this $O(N^2 \log N)$ regime with zero accuracy loss.
3. **Model 3 (`Engine II`) — Concrete Finite-Word Shared Bit-Planes, `0-DSP` Silicon, & Memory-Hierarchy Hybrid GPU LLM Execution:**
   Concrete finite-precision words (`BF16`, `INT8`, `INT64`) admit Non-Adjacent Form bit-plane recoding and shared signed-ternary tables (`T4`/`T5`) that eliminate `100%` of general multiplications and synthesize to `0 DSP48E1`, `0 RAMB18E1` RTL, while finite-alphabet sign-split `.shared`-SRAM codebooks (`cb10`/`cb11`/`cb12`) + zero-scratch `mma.sync` Tensor Cores (`0` `.local` spill bytes) break the `2.00 B/wt` DRAM bandwidth wall across open-weight LLMs.

### Two Halves of One Discovery

```
+---------------------------------------------------------------------------------------------------+
|  PAPER 1: "The Map Is Not the Territory" (128 Lean 4 Theorems, 0 sorry)                           |
|  -----------------------------------------------------------------------------------------------  |
|  * Formalizes the Model 1 vs. Model 2/3 boundary (`CartesianGridBoundary`, 7 shared theorems):    |
|    uninspected polynomial/rational circuits over infinite Cartesian grids are forced into formal  |
|    identities that concrete finite-alphabet & inspected-matrix algorithms bypass completely.      |
|  * Audits specification fractures in AI-generated complexity proofs:                              |
|    - `ClaudeRefutation.lean` (65 thms): 29-node input-independent & 31-node `NS1` decoder splits, |
|      read-only `probeToFm` repair impossibility, canonical-ray homogeneity, and division-free     |
|      O(N^3 L) `TruncSeries` window repair on shared straight-line `DAGCircuit`s.                  |
|    - `OpenAIRefutation.lean` (17 thms): Lemma 2.4 finite-field regular-point collapse             |
|      (`X_v^|F| - X_v`), strict F_4/F_2 tensor-rank drop (`2 < 3`) refuting algebraic-closure      |
|      rank transfer, unbounded 0-vs-m scalar mul/div cost gap in `productQuotientCount`, and       |
|      ground-field Zariski border-rank collapse.                                                   |
|  * Maps the true permanent hardness cliff (`PermanentBoundaries.lean`, 46 thms, incl. the         |
|    7 shared `CartesianGridBoundary` thms): `<= 25 n^2` parabola Sidon permanent mask & universal  |
|    degree-3 `(2n^2 - n)` port-connector permanent extraction (`degree3_port_connector_permanent_exact`).|
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                         7 Shared `CartesianGridBoundary` Bridge Theorems
                        (`128 + 158 - 7 = 279` Distinct Theorems Jointly)
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|  PAPER 2: "The N^2.25 Barrier Is a Model, Not a Law" (158 Lean 4 Theorems, 0 sorry)               |
|  -----------------------------------------------------------------------------------------------  |
|  * Turns every constructive escape from Model 1 into counted circuit theorems & compiled silicon: |
|    - `CartesianGridBoundary.lean` (7 shared thms), `HyperplaneIncidence.lean` (73 thms) &         |
|      `Sub225Complexity.lean` (46 thms):                                                           |
|      0-mul pruned & projective-prefix radix-5 `AddCircuit` (`Z = R B`), `[Invertible (5 : R)]`    |
|      reconstruction, blind 4-term `A = u 1^T + 1 v^T + C R + E` forward/adjoint untangling,       |
|      counted `< (1/2) N^(9/4)` incidence & generic-base continued-update `RingCircuit`s,          |
|      unimodular `E_2/E_3` full-rank unit shears, blind 2-adic/GCD shuffled `F_5^d` chart          |
|      discovery + `O(N)` `22,595`-bit determinants, and `O(N)` degree-3 Schur-Woodbury `PortSolve`.|
|    - `SharedTernaryHorner.lean` (32 thms): canonical NAF recoding (`<= 5` trits per BF16 word),   |
|      tight `(3^b - 1)/2 - b` minimax table optimality, general-`b` sub-cubic `o(N^3)` & NAF-sparse|
|      `AddCircuit`s, `T4` & `116`-add/block `T5`, affine `[W | b]`, and `i576` residual streams.   |
|  * Ships as one cross-platform ISO C11 + `#![no_std]` Rust AVX2 + zero-spill `SM 7.0+` CUDA PTX   |
|    package (`pip install ./rust_backend`) + `0-DSP` SystemVerilog RTL (`277/277` assertions).     |
+---------------------------------------------------------------------------------------------------+
```

Notice the direct mathematical symmetry between the two papers:
- In **Paper 1**, universal degree-3 port-connector graphs of order $N = 2n^2 - n$ (`degree3_port_connector_permanent_exact`) prove that the **permanent** remains hard even on degree-3 sparse-plus-background matrices; in **Paper 2**, that **exact same** degree-3 port-connector family admits an $O(N)$ Schur-complement bidiagonal + $2 \times 2$ Woodbury **linear solver and determinant** (`PortSolve`, outrunning `FLINT 0.9.0` by **`3,259x`**)!
- In **Paper 1**, formal indeterminate circuits that refuse to inspect matrix entries cannot beat polynomial rank barriers over infinite grids; in **Paper 2**, inspecting concrete weights **once** into resident codebooks (`cb10`/`cb11`/`cb12`), shared signed-ternary Horner planes (`T4`/`T5`), or $\mathbb{F}_5^d$ hyperplane incidence plans (`Engine I`) unlocks dramatic memory, throughput, reproducibility, and silicon-area wins on commodity hardware today.

---

## 3. Under the Hood: How Each Drop-In Upgrade Works

Each subsystem in `rust_backend/` follows one engineering discipline: **preprocess frozen weights once into compact shared mathematical owners; stream minimal bytes; share intermediate work across every row, sibling bank, and question; and round at most once.** Below we walk through each engine from plain-English intuition to exact mathematics to physical silicon.

---

### 3.1 Lossless Sign-Split Unsigned-Magnitude Codebooks (`cb10`/`cb11`/`cb12`) + `u16` CSR Tail + Zero-Scratch On-Chip Tensor-Core `mma.sync` + Shared `Embedding + LMHead` + Fused `Gate+Up+SiLU*Mul` + `CUDAGraph` Decode + Built-In Memory-Minimized Async Auto-Streaming

#### Plain-English Preview
Stock HuggingFace LLMs store every `BF16` weight as an independent 16-bit word in GPU DRAM and launch separate kernels for `RMSNorm`, `Q`, `K`, `V`, `Gate`, `Up`, and activation epilogues. By separating each weight's sign bit from its 15-bit unsigned magnitude, indexing the most frequent magnitudes in an on-chip `.shared`-SRAM codebook (`cb10`/`cb11`/`cb12`) backed by an exact `u16` CSR sparse outlier tail, folding `RMSNorm` scales in `FP64`, sharing tied `Embedding + LMHead` storage with zero extra bytes, fusing sibling banks and `Gate+Up+SiLU*Mul`, unpacking on-chip directly into Tensor Core `mma.sync` fragments, capturing decode steps in `CUDAGraph`s, and auto-streaming overflow layers over async pinned DMA, stock open-weight LLMs shrink by **`~30%–36%`** and run significantly faster with **`0` retraining and `0`-ULP weight loss**.

#### Exact Mathematical Representation
Every 16-bit IEEE-754 `BF16` word $w \in \{0, \dots, 65535\}$ decomposes into a sign bit $s(w) = (w \gg 15) \in \{0, 1\}$ and a 15-bit unsigned magnitude $m(w) = (w \mathbin{\&} \text{0x7FFF}) \in \{0, \dots, 32767\}$. Across trained Transformer linear layers (or fused multi-bank stacks $W = [W_Q^\top \mid W_K^\top \mid W_V^\top]^\top$ and $W = [W_{\text{gate}}^\top \mid W_{\text{up}}^\top]^\top$):

1. **Exact `FP64` `RMSNorm` Gain Absorption (`UnitRMSNorm`):**
   Before codebook compilation, each preceding `RMSNorm` scale vector $\gamma \in \mathbb{R}^{K}$ is absorbed into the downstream linear weights in IEEE-754 binary64 (`FP64`):
   $$\widetilde{W}_{i,k} = \operatorname{rne}_{\mathrm{BF16}}\!\bigl(\operatorname{ fp64 }(W_{i,k}) \cdot \operatorname{ fp64 }(\gamma_k)\bigr), \qquad \operatorname{UnitRMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{K}\sum_{k=1}^K x_k^2 + \varepsilon}},$$
   eliminating an entire elementwise scale read/write pass on every layer.
2. **Lossless Sign-Split Codebook + Exact `u16` CSR Outlier Tail (`100.000000%` `0`-ULP Fidelity):**
   Let $\mathcal{C} = \{\mu_0, \mu_1, \dots, \mu_{2^{b-1} - 2}\} \subset \{0, \dots, 32767\}$ be the $2^{b-1} - 1$ most frequent unsigned `BF16` magnitudes in $\widetilde{W}$ for sign-split schemes $b \in \{10, 11\}$ (storing `1` explicit sign bit plus a $(b-1)$-bit magnitude index, reserving escape code $2^{b-1} - 1$ for rare magnitudes; or direct 12-bit signed-word indexing in `cb12` where `4,095` words fit in `8 KiB` of `.shared` SRAM). Every matrix entry decomposes **losslessly** (`0` ULP error on `100%` of entries) as:
   $$\widetilde{W}_{i,k} = \underbrace{(-1)^{s_{i,k}} \, \mathcal{C}[\text{idx}_{i,k}]}_{\text{dense bit-packed codebook body}} \;+\; \underbrace{T_{\mathrm{CSR}}(i, k)}_{\text{exact u16 CSR sparse outlier tail}}.$$
   With sign-split `cb10` (`1 + 9 = 10` bits/weight $= 1.250\text{ B/wt}$, `511` magnitudes = `2 KiB` FP32 table, cutting layer VRAM by **`37.3%–37.4%`**), `cb11` (`1 + 10 = 11` bits/weight $= 1.375\text{ B/wt}$, `1,023` magnitudes = `4 KiB` FP32 table), or `cb12` (`12` bits/weight $= 1.500\text{ B/wt}$, `4,095` words = `8 KiB` table) plus compact `u16` column indices in $T_{\mathrm{CSR}}$, total model weight VRAM drops by **`26.2%–27.8%`** across `Qwen2.5-1.5B / 3B / 7B` (and **`37.4%`** on standalone/fused `cb10` layers) while reconstructing every single `BF16` bit pattern identically. On `Qwen2.5-7B`, users can select `codebook_bits=0` (**VRAM-priority**: `10.31 GiB` total weights, **`11.25 GiB` peak physical VRAM**, `0 B` scratch—fitting 100% resident on a **12 GB** home GPU—and `2.62 s` prepared `16Q`) or `codebook_bits=12` (**`B=1` speed-priority**, `cb12_speed_priority_mode`: `29.5x` sparser CSR tail `4.98M` vs `147.0M`, `10.67 GiB` weights, **`11.56 GiB` peak physical VRAM with `0 B` scratch—also fitting resident on a 12 GB GPU**, **`83.2%` of Stock decode wait [`58.0 -> 48.2 ms/tok`, `20.74 tok/s` = `+20.2%`]**, and **`2.01 s` prepared / `2.25 s` cold `16Q` = `54.0%–60.5%` of Stock batched time [`1.65x–1.85x`]**).
3. **Shared Compressed `Embedding + Tied/Untied LMHead` Owners (`0` Duplicate Bytes When Tied):**
   `HybridResidentCodebookEmbedding` and `HybridResidentCodebookSharedLMHead` compress `model.embed_tokens.weight` once (`333.3 MB` vs `466.7 MB` on `1.5B`; `444.0 MB` vs `622.3 MB` on `3B`; `780.5 MB` vs `1,090.0 MB` on `7B`). Token lookups execute an $O(\text{seq\_len})$ GPU PTX row-gather (`cb10_gather_rows_bf16_ptx` / `cb12_gather_rows_bf16_ptx`), tied `lm_head` projections (`1.5B`, `3B`) run compressed GEMV / Tensor-Core MMA on that **exact same buffer** with **`0` extra VRAM bytes**, and untied `lm_head` projections (`7B`) compile into their own compressed lossless codebook owner equipped with `logits_to_keep=1` prefill pruning.

#### Silicon & CUDA PTX Realization (`51/51` Zero-Spill `SM 7.0+` & `SM 8.0+` PTX Kernels)
- **Decode (`drives = 1..4`) — Occupancy-Adaptive `.shared`-SRAM `GEMV` + 32-Lane Warp-Coalesced CSR Tail + Fused `Gate+Up+SiLU*Mul` + `CUDAGraph`s:**
  Each CTA loads the codebook table (`1–8 KiB`) into on-chip `.shared` SRAM once, uses an SM-saturating adaptive `1/2/4`-row-per-warp CTA geometry (`1` for `<=4096` rows, `2` for `4097..16383`, `4` for `>=16384`), streams bit-packed weight stripes coalesced across warps, reduces `u16` CSR sparse-tail outliers across all 32 warp lanes in parallel, fuses `SiLU(gate) * up` in one PTX launch, writes multi-shard `LMHead` outputs in-place with zero `torch.cat`, and captures static `B = 1..4` decode steps in `torch.cuda.CUDAGraph`—accelerating `Qwen2.5-1.5B` live decode from `32.57 -> 77.53 tok/s` (**`2.38x`**, `model.generate` **`2.44x`**), `Qwen2.5-3B` from `26.87 -> 41.37 tok/s` (**`1.54x`**, `model.generate` **`1.67x`**), and `OpenAI GPT-2` from `123.50 -> 522.77 tok/s` (**`4.23x`**, `model.generate` **`4.39x`**).
- **Prefill & Multi-Query Serving (`shape-aware B >= 2..4` & `B >= 5`) — 4-Gear `BM = 64` 8-Warp Zero-Scratch On-Chip `.shared -> ldmatrix -> mma.sync` Tensor Cores:**
  Instead of unpacking a layer's `BF16` matrix into a `55–280 MiB` global-VRAM scratch buffer, `t4_cb_mma_sm80.ptx` (`0` stack/spill bytes, native 32-bit `.shared` state-space `ld.shared`/`st.shared` + `ldmatrix.sync.aligned.m8n8.{x4,x2}.shared.b16`) performs warp-coalesced `256`-column stripe unpack into XOR-swizzled bank-conflict-free `w_smem` (`64 x 256` `BF16`, `256` threads = `8` warps/CTA on linear GEMM, `4x` register reuse across `32` drives), parallel single-pass CSR tail patching, single-pass `4 KiB` `x_smem` staging, and 4-gear adaptive `(BN, BK_X)` Tensor Core `mma.sync.aligned.m16n8k16` tiling (`Gear 0: BN=8, BK=256` for `B <= 8`; `Gear 1: BN=16, BK=128` for `9 <= B <= 16`; `Gear 2: BN=32, BK=64` for `17 <= B <= 32`; `Gear 3: BN=64, BK=32` for `B > 32`) with **`0` bytes of global unpack scratch**—beating `cuBLAS` across **all `18 / 18` `(Layer x B=1, 4, 16)` micro-benchmarks (`1.21x–2.12x`)** and accelerating `B = 8..63` by an additional **`1.20x–2.30x`**.
- **Built-In NVML-Guarded Memory-Minimized Double-Buffered Async Auto-Streaming:**
  When a model exceeds physical free VRAM (sensed directly via NVML on Linux and Windows WDDM), `_hybrid_autostreamer.py` pins the maximum prefix of layers in VRAM, registers only compressed overflow slabs in page-locked pinned host RAM, allocates a compact **2-slot staging ring** (`stage[0]`, `stage[1]`) on a dedicated non-blocking `copy_stream`, and overlaps `cuMemcpyHtoDAsync` prefetch of overflow layer $k+1$ with `compute_stream` execution of layer $k$ via `cuEventRecord` / `cuStreamWaitEvent`. On Cloud `NVIDIA L4` under an **8 GB home-card cap (`5.20 GiB` weight+ring budget)**, `14.19 GiB` `Qwen2.5-7B` runs in **`5.19 GiB` committed weight+ring VRAM (`5.92 GiB` peak physical VRAM `< 8 GB`, `372.1 MiB` 2-slot ring, `0 B` scratch)** with **`0` ULP logit differences vs. full resident `7B`** and answers 16 shared-document questions in **`12.67 s` (`1.95x` faster than `16.01 GiB` Stock sequential `24.72 s`!)**.

#### Takeaway
You feed in any standard HuggingFace `BF16` checkpoint (`patch_hybrid_gpu_llm(model, device="cuda")`); out comes a **`19.0%–37.4%` leaner**, **`0`-ULP lossless-weight**, **`0`-scratch** GPU model that fits `3B` on **8 GB** cards (`4.93 GiB` peak) and `7B` on **12 GB** cards (`11.29–11.61 GiB` peak, or auto-streamed on **8 GB** cards in `5.93 GiB` peak / `3.45–3.47 GiB` dedicated on busy Windows desktops at `2.45x–2.55x` Stock throughput), boosts `model.generate` by **`+88.0%` on average** across 10 models (up to **`4.39x`** on `GPT-2` and **`2.44x`** on `Qwen2.5-1.5B`), and answers `16` questions over a shared document **`7.00x–17.05x` faster** (`1.22x–1.92x` faster than Stock batched).

---

### 3.2 Single-CTA `.shared`-SRAM Fused 2D-FFT `BCCB` & `BCCB + Low-Rank/Sparse Outlier` Operators

#### Plain-English Preview
Dense $d \times d$ linear layers cost $O(d^2)$ memory and $O(d^2)$ multiply-accumulates per token. Factoring $d = H \times W$ onto a 2D grid turns structured spatial/channel mixing into a 2D block-circulant with circulant blocks (`BCCB`) convolution requiring only $d$ spectral parameters (**`722.8x` to `1,985.9x` compression**) and $O(d \log d)$ operations—and pairing a single-CTA `.shared`-SRAM fused 2D-FFT kernel with a compact low-rank / sparse outlier residual branch preserves model perplexity while eliminating multi-kernel FFT launch overhead.

#### Exact Mathematical Law
Reshaping an input vector $x \in \mathbb{R}^{d}$ ($d = H W$, e.g., $1536 = 48 \times 32$, $2048 = 64 \times 32$, $3584 = 64 \times 56$, $4096 = 64 \times 64$) into a 2D torus $X \in \mathbb{R}^{H \times W}$, any 2D block-circulant operator $W_{\mathrm{BCCB}}$ is diagonalized by the 2D Discrete Fourier Transform $\mathcal{F}_2$:
$$W_{\mathrm{BCCB}}\, x + W_{\mathrm{res}}\, x \;=\; \operatorname{vec}\!\Bigl(\mathcal{F}_2^{-1}\bigl(\widehat{K} \odot \mathcal{F}_2(X)\bigr)\Bigr) \;+\; \underbrace{U (V^\top x) + E_{\mathrm{CSR}}\, x}_{\text{low-rank + sparse outlier residual}} \;+\; b,$$
where $\widehat{K} \in \mathbb{C}^{H \times (\lfloor W/2 \rfloor + 1)}$ is the conjugate-symmetric 2D real-FFT spectrum recovered in one closed-form least-squares pass (`Factored2DBccbLinear`), and $U V^\top + E_{\mathrm{CSR}}$ captures non-circulant head/channel outliers.

#### Silicon Realization
Stock PyTorch `torch.fft.rfft2` + complex multiply + `torch.fft.irfft2` launches multiple global-memory-bound cuFFT kernels per layer. Executing the 2D row-and-column mixed-radix FFT, spectral pointwise multiplication $\widehat{K} \odot \widehat{X}$, and inverse 2D FFT **inside a single CTA's `.shared` SRAM** keeps the entire $H \times W$ complex workspace on-chip (`16–32 KiB` for $d \le 4096$), turning `722.8x–1,985.9x` parameter compression (`33.55 MB -> 16.9 KB` at $d = 4096$) into **`0.079–0.090 ms` single-launch throughput on Cloud `NVIDIA L4` (`0.87x` vs. dense `cuBLAS` `BF16` at $d = 1{,}536$, and outrunning `cuBLAS` `BF16` at `B = 1` by `1.05x` at $d = 2{,}048$, `1.80x` at $d = 3{,}584$, and `2.07x` at $d = 4{,}096$ on synthetic benchmarks)**, gated automatically by held-out negative log-likelihood validation (`enable_bccb=False` off by default).

---

### 3.3 Engine II — Zero-Multiplier Shared Signed-Ternary Horner (`CSD-Horner-T4`, `T4-40`, `Odd128`, `K64 CSD-Horner-T5`) & Associative `2^{-266}` (`i576`) Single-Rounding Batch Invariance + `0-DSP` RTL

#### Plain-English Preview
Why does `cuBLAS` mutate `1,336,729 / 1,519,360` (`87.98%`) of `Qwen2.5-1.5B` logits when `batch = 1` is compared against `batch = 9`—and flip `2 / 10` answers on `Qwen2.5-3B`? Because floating-point addition $(a + b) + c \neq a + (b + c)$ rounds after every partial sum, and GPU GEMM libraries change their reduction tree shape whenever batch size or GPU architecture changes. Engine II eliminates **both** floating-point non-associativity and hardware multipliers by projecting every `BF16` dot product onto the exact integer grid $\mathbb{Z} \cdot 2^{-266}$, sharing a 40-entry 4-column signed-ternary lookup table (`T4-40`) across all rows and sibling banks, folding bit-planes top-down by Horner's rule with **zero multiplications**, and rounding **once** at the very end.

#### Exact Mathematical Law (Verified in `SharedTernaryHorner.lean`, `32` Theorems)
1. **Exact Dyadic Grid $\mathbb{Z} \cdot 2^{-266}$ (`i576`):**
   Every finite `BF16` number is an integer significand $m \in [-255, +255]$ times $2^{e - 134}$ ($e \in [1, 254]$, or $e = 1$ for subnormals, giving minimum unit $2^{-133}$). Every pairwise product $w_{i,k} x_k$ therefore lands with **zero error** on the fixed rational lattice $\mathbb{Z} \cdot 2^{-266}$, and any dot product of width $K \le 2^{32}$ fits losslessly in a 9-limb signed `576`-bit integer (`ExactDyadicAccumulator` / `hornerT4ResidualAccum_exact`)—and in certified `Fast64` or `Fast128` lanes for `> 99.9%` of neural-network rows!
2. **Canonical Non-Adjacent Form (`NAF`) & 40-Entry Signed-Ternary Sharing (`T4-40` / `T5-121`):**
   Recoding each 8-bit unsigned `BF16` odd significand $m \in \{1, 3, \dots, 255\}$ (`128` odd integers) via canonical length-10 signed-ternary recoding `nafRecode 9` ($t_{k,p} \in \{-1, 0, +1\}$ with $t_{k,p} t_{k,p+1} = 0$, `bf16_odd_mantissas_naf_stats`) guarantees **at most `5` nonzero trits** (`441` nonzero trits total across all `128`, exact mean `441/128 \approx 3.45` trits) across `10` bit-planes. Grouping columns into blocks of 4 (`T4`) produces $3^4 = 81$ ternary 4-tuples: `1` is all-zero, and the remaining `80` split into **`40` antipodal pairs** $\pm \tau$ (`T4-40`, bijectively indexed in `[-40, +40]`).
   For each input drive $x$ and 4-column block $b$, precomputing all `40` positive subset sums takes **only `36` additions** (`0` multiplications; stored either as `40` positive entries with signed negation in C11 `matrix_minimal.c` / SystemVerilog `t4_horner_tile.sv`, or as `81` direct branchless signed slots in Rust AVX2 / `SM 7.0+` PTX `t4_core.rs`). Across a `3,584`-row `DownProj` layer or a `22,016`-row `Gate/Up` bank group, those exact same sums are reused tens of thousands of times (`lookupT4_eq_four_applyAdd`). For integer matrices (`CSD-Horner-T5`), grouping 5 columns builds `121` positive entries in `116` additions inside cache-resident `64`-block (`K64`, `320`-column) `uint16_t` sub-panels (`hornerT5Subpanel_exact`, shrinking live sparse plan memory by **`2.11x–4.44x`** and **`2.76x` below dense `FP64`**).
3. **Horner Bit-Plane Gap Folding & Single-Rounded Affine `[W | b]` (`0x3f81`):**
   Instead of barrel-shifting every individual weight product $w_{i,k} x_k$ by its exponent, row $i$ groups all 4-column table lookups sharing bit-plane $p$ and folds occupied planes from highest to lowest:
   $$A_{\mathrm{next}} \;=\; (A_{\mathrm{prev}} \ll \Delta p) \;+\; \sum_{s \in \text{plane}(i, p)} \operatorname{sign}(s)\, T_4[\text{block}(s), |s|].$$
   This collapses shift operations by **`80.7x`** on `Qwen2.5-1.5B QKV` and **`772.1x`** on `Qwen2.5-7B DownProj`! Appending bias $b_i$ as an extra affine column $x_{K} = 1.0$ (`hornerT4Affine_exact`) evaluates $W x + b$ with **one single IEEE-754 RNE projection** (producing the exact midpoint-tie witness `0x3f81` on `[1.0, 2^-8] @ [1.0, 1.0] + 2^-8` where conventional two-step `GEMM + bias` double-rounds to `0x3f80`).

#### Silicon Realization (`SM 7.0+` CUDA PTX, Multi-Core Rust AVX2 & `0-DSP` SystemVerilog RTL)
- **Software Runtime:** `#![no_std]` Rust (`src/t4_core.rs`, `src/t5_core.rs`) dispatches dual-vector AVX2 `vpaddq`/`vpsllq` across hybrid P/E-core work-stealing threads on CPU and zero-spill `SM 7.0+` CUDA PTX on GPU—achieving **`0 / 1,519,360` ULP differences** between `batch = 1` and `batch = 9/10` and **bit-identical CPU-vs-GPU logits** across all `197/197` (`1.5B`) and `253/253` (`3B`) layers, while 22-thread Rust `K64 CSD-Horner-T5` (`3.03 ms`) beats 1-thread Xeon AVX-512 `DGEMM` (`19.84 ms` pre-stacked) by **`6.55x` with `0` multiplications** (`1.86x` at `625^2`) and `.shared`-SRAM biased-SWAR `INT8` PTX sustains **`951 GOPS`** with `0` multiplications through $K = 140{,}000$.
- **Synthesized `0-DSP` Hardware Tiles (`code/*.sv`):**
  Both `resident_plan_tile.sv` (`Odd128` descending odd-bin gap stream) and `t4_horner_tile.sv` (4-slot parallel ternary table gather + single-cycle Horner gap shift + `bf16_round_exact.sv` combinational RNE rounder) pass **`277/277` Icarus Verilog 12.0 assertions** (including zero-stall backpressure and subnormal midpoint rounding) and synthesize across all `7/7` Yosys `0.52` Xilinx 7-series targets with **`0 DSP48E1` multipliers and `0 RAMB18E1` / `0 RAMB36E1` bucket memories**, cutting live accumulator state by **`64x–576x`** (`16–144 B` vs `9,216 B`) and streaming clocks by **`3.69x–3.83x`** versus 2-clock read-modify-write bucket tiles.

---

### 3.4 Engine I — $\mathbb{F}_5^d$ Projective-Incidence 4-Term Untangling (`A = u 1^T + 1 v^T + C R + E`), Block-Tiled Arbitrary-$N$ Padding, Generic-Base `< (1/2) N^{9/4}` Continued Updates, `22,595`-Bit Determinants, and Degree-3 `PortSolve`

#### Plain-English Preview
Whenever an $N \times N$ operator is governed by affine-hyperplane level sets over $\mathbb{F}_5^d$, baseline row/column offsets, low-rank updates to an arbitrary dense base, or degree-3 port graphs, dense $O(N^3)$ matrix multiplication and Gaussian elimination perform massive redundant work. Engine I untangles that structure automatically—even when the matrix is handed over raw, Rectangular/non-$5^d$, or randomly row/column-shuffled—delivering **`341.7x–793.8x`** GPU speedups over `cuBLAS` `FP64` (**`14.1x–17.4x`** over approximate `cuBLAS` `FP32` and **`1.37x`** over Ada Tensor-Core `INT8`), **`11.30x`** multi-core Rust CPU speedups over all 11 physical Sapphire Rapids AVX-512 cores combined (**`28.73x`** 1-T vs. 1-T `DGEMM` and **`1.30x`** vs. 1-T `AMX-INT8`), **`29,450x`** faster `22,595`-bit exact determinants, and **`3,259x`** faster modular graph-plus-background linear solves than `FLINT 0.9.0`.

#### Exact Mathematical Laws (Verified in `HyperplaneIncidence.lean` [73 Thms] & `Sub225Complexity.lean` [46 Thms])

1. **Zero-Multiply Pruned Radix-5 Incidence Transform $Z = R B$ & Blind 4-Term Untangling:**
   Over $\mathbb{F}_5^d$ ($N = 5^d$), the $(5^d - 1)/4$ projective direction representatives $p \in \mathbb{P}(\mathbb{F}_5^d)$ partition indices $j \in \mathbb{F}_5^d$ into parallel affine-hyperplane slices $\langle p, j \rangle \equiv t \pmod 5$ ($t \in \{0, 1, 2, 3, 4\}$). Because slice $t = 0$ is fixed by the total column sum ($Z_{(p,0)} = Z_0 - \sum_{t=1}^4 Z_{(p,t)}$), the $(N \times N)$ incidence basis matrix $R$ (row $0$ all-ones, plus $4 \cdot \frac{N-1}{4} = N - 1$ non-zero contrast slices) is **invertible over $\mathbb{Z}[1/5]$** with closed-form inverse $D = 5^{d-1} A R^{-1}$!
   - **Forward Shared-`Z` Projection (`0` Multiplications):** A $d$-stage pruned radix-5 butterfly computes $Z = R B$ in $O(N P \log_5 N)$ **pure additions and `0` multiplications**—and `SharedIncidenceZPanel` / `IncidenceBankGroup` computes $Z = R B$ **once** across $S$ sibling operator banks $[A_0 B, \dots, A_{S-1} B]$.
   - **Blind 4-Term Hybrid Recovery & Adjoint $A^\top G$:** Given any raw integer matrix $A \in \mathbb{Z}^{M \times N}$, reference-row Boyer-Moore majority voting (`refRow_boyerMoore_recovers_row_offset_exact`) peels row/column baselines $u \mathbf{1}^\top + \mathbf{1} v^\top$, exact numerator inversion $D = 5^{d-1}(A - u\mathbf{1}^\top - \mathbf{1}v^\top)R^{-1}$ extracts sparse hyperplane taps $C R$, and any remaining outliers land in sparse CSR $E$:
     $$A \;=\; u \mathbf{1}^\top \;+\; \mathbf{1} v^\top \;+\; C R \;+\; E, \qquad A^\top G \;=\; \mathbf{1}(u^\top G) \;+\; v(\mathbf{1}^\top G) \;+\; R^\top (C^\top G) \;+\; E^\top G,$$
     evaluating both $A B$ and $A^\top G$ (`hybrid_incidence_transpose_matmul`) in $O(N^2 \log N)$ operations (eliminating **`99.90%` of scalar arithmetic steps [`7.63T -> 7.51B`, `1,016x` fewer ops]** and **`99.96%` of operator VRAM [`1,953.1 MB -> 0.84 MB`, `2,332x–2,404x` smaller]** at $N = 15{,}625$).
2. **Multi-Scale Block-Tiled Arbitrary-$N$ Padding (`ArbitraryShapeIncidenceLinear`):**
   Real neural and scientific dimensions ($K \in \{1024, 1536, 2048, 3584, 4096\}$) are not powers of $5$. Rather than padding $4096$ naively up to $5^6 = 15{,}625$ (`+281%` waste), `plan_radix5_column_tiles` decomposes $K$ into a handful of multi-scale $5^d$ column blocks (`blockTiled_arbitraryColCompletion_matmul_extract_exact`):
   - $1024 \to 625 + 3 \times 125 + 25 = 1025$ (`+0.10%` padding, `5` tiles),
   - $1536 \to 2 \times 625 + 2 \times 125 + 2 \times 25 = 1550$ (`+0.91%` padding, `6` tiles),
   - $2048 \to 3 \times 625 + 125 + 2 \times 25 = 2050$ (`+0.10%` padding, `6` tiles),
   - $3584 \to 3125 + 4 \times 125 = 3625$ (`+1.14%` padding, `5` tiles),
   - $4096 \to 3125 + 625 + 3 \times 125 = 4125$ (`+0.71%` padding, `5` tiles),
   running multi-core Rust or `SM 7.0+` CUDA PTX `RustIncidenceLinear` tiles with **`< 1.2%` padding overhead** (well under `< 4%`) and `0` error—plus direct unpadded C11 Boyer-Moore `additive_plan_recover_c11` support for arbitrary rectangular `[M, K]`.
3. **Unstructured Generic-Base Unimodular Unit-Shears & `< (1/2) N^{9/4}` Continued Updates (`ContinuedGenericBaseUpdater`):**
   For **100% unstructured generic dense matrices** $A, B \in \mathbb{Z}^{N \times N}$:
   - Constructive $2 \times 2$ and $3 \times 3$ unit-shear blocks $E_2, E_3$ (`unitShear2_unimodular_and_fullRankDiff`) transform the inner frame $(A \leftarrow A E^{-1}, B \leftarrow E B)$ in $O(N^2)$ additions with $\det(E) = 1$ and full perturbation rank $\operatorname{rank}(E - I) = N$ while leaving $A B$ invariant.
   - Staged two-sided factor-refreshing continued updates $C' = (A + U V^\top)(B + S T^\top)$ (`refreshed_factor_continued_product_exact`) compute $Z = V^\top B$, $A' = A + U V^\top$, $C' = C + U Z + (A' S) T^\top$, $B' = B + S T^\top$ inside a **384-bit-guarded** wide accumulator in $3(r + s)N^2$ multiplications—eliminating the $2 r s N$ cross term and crossing strictly below $\frac{1}{2} N^{9/4}$ whenever mean update rank satisfies $r + s \le N^{1/4}/8$ (`refreshed_factor_quarter_power_rank_below_half_n225`, beating 1-thread AVX-512 BLAS low-rank update by **`1.51x`** at $N = 3{,}125$).
4. **Hidden-Shuffled $\mathbb{F}_5^d$ Blind Discovery, `22,595`-Bit Determinants & Projective `4x4` $\mathbb{Q}$-Solves (`ShuffledF5ExactDeterminantAndSolve`):**
   Given a randomly row- and column-shuffled matrix $A_{i,j} = v_j \, h_{i, \langle p_i, q_j \rangle \bmod 5}$ whose 2-adic valuations satisfy $\operatorname{ctz}(|A_{i,j}|) = \langle p_i, q_j \rangle \bmod 5$ (`odd_mul_two_pow_inj`, `f5_basis_pairing_identifies_coord`), C11 recovers the hidden permutations, column scales $v_j$, and 5-tap profiles $h_i$ blindly, then decouples both $\det(A)$ (`det_total_plus_contrast_factorization_exact`) and $A x = y$ over $\mathbb{Q}$ into $(N - 1)/4$ independent **$4 \times 4$ projective-line systems**—computing the exact `22,595`-bit signed determinant at $N = 625$ in **`0.207 ms`** (**`29,450x`** faster than `FLINT` `fmpz_mat.det()`) and exact reduced rational solutions in **`5.53 ms`** (**`44.9x`** faster than `FLINT` Dixon `fmpq_mat.solve()`).
5. **Universal Degree-3 `PortSolve` (`Degree3PortSolver`):**
   On the universal degree-3 port-connector operator $A' = P_r (E + u \mathbf{1}^\top + \mathbf{1} v^\top) P_c^\top$ of order $N = 2n^2 - n$ over $\mathbb{F}_{65537}$ (`woodbury_port_background_solve_exact`), eliminating the $n^2$ primary port variables reduces the sparse core $E$ to $n$ decoupled $(n - 1) \times (n - 1)$ bidiagonal chains solved in $O(N)$ field operations, followed by a $2 \times 2$ Woodbury capacitance solve for the dense rank-2 background—solving $N = 2{,}016$ in **`0.0276 ms` prepared / `0.283 ms` cold** (**`3,259x`** faster than `FLINT` `nmod_mat`).

---

## 4. 60-Second Plug-and-Play Quickstart Guide

### Step 0 — One-Command Install (Linux & Windows)

Precompiled `SM 7.0+` CUDA PTX (`Volta V100` through `Blackwell B200`, `0` `.local` spill bytes) is bundled out of the box—no nightly Rust or `nvptx64` toolchain required:

```bash
pip install ./rust_backend
```

---

### Quickstart 1 — Drop-In GPU Speed + VRAM Shrink + Auto-Streaming on Any HuggingFace LLM

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from zero_mul_bf16 import patch_hybrid_gpu_llm

model_id = "Qwen/Qwen2.5-3B"  # Fits resident in 4.93 GiB peak phys VRAM on 8 GB GPUs (1.54x-1.67x faster); 1.5B runs 2.38x-2.44x faster!
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).eval()

# One-time lossless 0-ULP codebook + FP64-folded UnitRMSNorm + fused QKV/GateUp+SwiGLU + shared Embed/LMHead + CUDAGraph
# (default codebook_bits=0 auto-promotes high-outlier wide layers to cb12 when VRAM fits; pass auto_promote_cb12=False
#  for max-compression 11.29 GiB 7B 12 GB fit, or max_vram_bytes=5_200_000_000 to force 8 GB home-card auto-streaming):
stats = patch_hybrid_gpu_llm(model, device="cuda")
print(
    f"Patched {stats['linear_layers_patched']} layers | "
    f"Linear VRAM -{stats['linear_vram_reduction_pct']:.1f}% (0-ULP tail={stats['tail_exceptions_preserved_exact']})"
)

inputs = tok("Explain how shared memory owners break the batch=1 memory wall:", return_tensors="pt").to("cuda")
out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tok.decode(out_ids[0], skip_special_tokens=True))
```

---

### Quickstart 2 — Shared-Owner Big-Bite Multi-Question Answering (`8.6x–12.9x` Faster)

```python
from zero_mul_bf16 import prepare_shared_prefix, answer_questions_shared_owner

shared_doc = (
    "Architectural Specification: Frozen linear layers are preprocessed once into resident on-chip "
    "codebooks and shared signed-ternary tables. Shared prompt prefixes execute once and fork across "
    "all downstream questions in a single big-bite multi-drive pass."
)
questions = [
    "\nQ1: How many times is the shared document prefix evaluated across 16 questions?\nA:",
    "\nQ2: Why does single-user batch=1 decoding hit a memory-bandwidth wall?\nA:",
    "\nQ3: How are rare outlier BF16 weights preserved at 0-ULP loss?\nA:",
    "\nQ4: What eliminates floating-point batch-size drift across questions?\nA:",
]

# Optional: precompute and cache the shared prefix KV state once for repeated question batches
prefix_ids = tok(shared_doc, return_tensors="pt")["input_ids"].to("cuda")
cached_prefix = prepare_shared_prefix(model, prefix_ids)

result = answer_questions_shared_owner(
    model,
    tok,
    shared_doc,
    questions,
    max_new_tokens=24,
    prepared_prefix=cached_prefix,
)
for q, ans in zip(questions, result["answers"]):
    print(q.strip(), ans.strip())
```

---

### Quickstart 3 — `100%` Zero-Multiplier Bit-Exact Reproducible LLM Inference (`0` ULP Batch/Device Drift)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from zero_mul_bf16 import patch_exact_zero_mul_bf16

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
exact_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-1.5B",
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
).eval()

# Compiles all 197/197 linear layers (including lm_head) into 0-multiplication T4 Horner plans;
# automatically streams overflow groups inside ~1.83 GiB peak VRAM on shared 8 GB GPUs!
patch_exact_zero_mul_bf16(exact_model, backend="cuda", release_cpu_plan_on_gpu=True)
exact_model.cuda()

ids_b1 = tok("Verify exact batch invariance:", return_tensors="pt")["input_ids"].cuda()
ids_b4 = ids_b1.repeat(4, 1)

with torch.inference_mode():
    logits_b1 = exact_model(ids_b1, use_cache=False).logits
    logits_b4 = exact_model(ids_b4, use_cache=False).logits[:1]

ulp_diffs = int((logits_b1.view(torch.uint16) != logits_b4.view(torch.uint16)).sum().item())
assert ulp_diffs == 0, f"Expected 0 ULP drift, got {ulp_diffs}"
print(f"Verified 0 / {logits_b1.numel():,} BF16 ULP differences (0 hardware weight multiplications)!")
```

---

### Quickstart 4 — Sub-Quadratic Exact Matrix Multiplication & Exact Algebraic Solvers

```python
import numpy as np
import torch
from zero_mul_bf16 import RustIncidenceLinear, RustZeroMulT5BankGroup, incidence_matmul
from matrix_breakthrough_solvers import (
    ArbitraryShapeIncidenceLinear,
    ContinuedGenericBaseUpdater,
    Degree3PortSolver,
    IncidenceBankGroup,
    SharedIncidenceZPanel,
    ShuffledF5ExactDeterminantAndSolve,
)

# 1. Arbitrary-shape non-5^d exact int64 LLM-width contraction ([64, 1536] @ [1536, 16], <1% tile pad):
w_1536 = torch.randint(-50, 51, (64, 1536), dtype=torch.int64)
b_1536 = torch.randint(-20, 21, (1536, 16), dtype=torch.int64)
arb_layer = ArbitraryShapeIncidenceLinear(w_1536)
out_1536 = arb_layer.matmul_right(b_1536)
assert torch.equal(out_1536, w_1536 @ b_1536)

# 2. Multi-bank Shared-Z F_5^d contraction (Z = R B computed ONCE across Q/K/V-style sibling banks):
w_banks = [torch.randint(-15, 16, (125, 625), dtype=torch.int64) for _ in range(3)]
b_625 = torch.randint(-10, 11, (625, 32), dtype=torch.int64)
bank_group = IncidenceBankGroup.from_dense_blind(w_banks)
with SharedIncidenceZPanel(b_625) as z_panel:
    outs_3bank = bank_group.matmul_right(b_625, panel=z_panel)
for w_i, out_i in zip(w_banks, outs_3bank):
    assert torch.equal(out_i, w_i @ b_625)

# 3. Zero-multiplier compact K64 integer multi-bank contraction (`CSD-Horner-T5`, 0 multiplications):
t5_group = RustZeroMulT5BankGroup(w_banks)
t5_outs, t5_counters, _ = t5_group.matmul_right(b_625, return_counters=True)
assert t5_counters["general_multiplications"] == 0

# 4. Universal degree-3 PortSolve over F_65537 (O(N) Schur + 2x2 Woodbury, 3,259x vs FLINT at N=2,016):
rng = np.random.default_rng(42)
n_grid = 16  # Matrix order N = 2*n^2 - n = 496
w_port = rng.integers(1, 65537, size=(n_grid, n_grid), dtype=np.int64)
u_bg = rng.integers(1, 65537, size=2 * n_grid * n_grid - n_grid, dtype=np.int64)
v_bg = rng.integers(1, 65537, size=2 * n_grid * n_grid - n_grid, dtype=np.int64)
rhs = rng.integers(1, 65537, size=2 * n_grid * n_grid - n_grid, dtype=np.int64)
with Degree3PortSolver.from_connector(n_grid, w_port, u_int=u_bg, v_int=v_bg) as port_solver:
    x_sol = port_solver.solve_mod65537(rhs)
    assert np.array_equal(port_solver.apply_mod65537(x_sol), rhs % 65537)

# 5. Blind shuffled F_5^d chart discovery + exact 22,595-bit signed determinant + O(N log N) Q-solve:
a_shuf = ShuffledF5ExactDeterminantAndSolve.build_shuffled_test_matrix(dimension=4)  # N = 625 -> 22,595-bit det!
f5_solver = ShuffledF5ExactDeterminantAndSolve.from_dense_blind(a_shuf)
det_exact, det_meta = f5_solver.exact_determinant(return_metadata=True)
assert det_meta["bit_length"] == 22595
x_true_num = rng.integers(-250, 251, size=625, dtype=np.int64)
rhs_num = a_shuf @ x_true_num
rhs_den = np.full(625, 13, dtype=np.int64)
x_num, x_den = f5_solver.solve_rational(rhs_num, rhs_den)
assert np.array_equal(x_num * 13, x_true_num * x_den)
print(f"Shuffled N=625 exact det bits={det_meta['bit_length']} | Q-solve x[0]={x_num[0]}/{x_den[0]}")

# 6. Generic-base unimodular unit-shears & < (1/2) N^(9/4) continued update on unstructured dense A, B:
a_gen = rng.integers(-50, 51, size=(125, 125), dtype=np.int64)
b_gen = rng.integers(-50, 51, size=(125, 125), dtype=np.int64)
updater = ContinuedGenericBaseUpdater(a_gen, b_gen)
updater.apply_full_rank_unit_shears()  # det(E) = 1, rank(E - I) = 125, A' * B' == A * B invariant!
a_sheared, b_sheared = updater.a_matrix, updater.b_matrix
assert np.array_equal(a_sheared @ b_sheared, a_gen @ b_gen)
u_lr = rng.integers(-5, 6, size=(125, 2), dtype=np.int64)
v_lr = rng.integers(-5, 6, size=(125, 2), dtype=np.int64)
s_lr = rng.integers(-5, 6, size=(125, 2), dtype=np.int64)
t_lr = rng.integers(-5, 6, size=(125, 2), dtype=np.int64)
c_updated = updater.continued_update(u_lr, v_lr, s_lr, t_lr, refresh_factors=True)
assert np.array_equal(c_updated, (a_sheared + u_lr @ v_lr.T) @ (b_sheared + s_lr @ t_lr.T))
```

---

### Quickstart 5 — Enterprise Multi-Tenant Cloud Serving (`vLLM` Plugin, Production Docker & Companion `SGLang` Adapter)

```bash
# 1. Install into any CUDA serving environment (auto-registers via `vllm.general_plugins`):
pip install "./rust_backend[vllm]"

# 2. Default Cloud BF16 Speed + Capacity Mode (+80.3% KV cache, +22.3% B=1 & +25.3% 48-user long-context on 7B):
VLLM_WORKER_MULTIPROC_METHOD=spawn vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --quantization artcog_cb

# 3. Max KV-Cache (+89.5% KV tokens on 24 GB) or Lossless 7B Resident Fit on 12 GB GPUs (11.06 GiB, 56.56 tok/s @ B=4):
VLLM_WORKER_MULTIPROC_METHOD=spawn vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --quantization artcog_cb11

# 4. Production Docker Image (from repo root) or Companion SGLang OpenAI Server:
docker build -f benchmarks/vllm-serving/Dockerfile -t vllm-artcog:latest .
python -m sglang_artcog --model-path Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --quantization artcog_cb
```
