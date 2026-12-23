<p>
  <a href="https://artcog.org">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/artcog-logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/artcog-logo-light.svg">
      <img src=".github/assets/artcog-logo-light.svg" alt="ArtCog · Artificial Cognition" height="56">
    </picture>
  </a>
</p>

# Beyond Blind Matrix Arithmetic

**Lossless Sub-2-Byte LLM Inference, Zero-Multiplier Bit-Planes, and Exact Incidence Engines Below the $N^{2.25}$ Barrier**

*ArtCog Research Technical White Paper (`WP-2026-01`, v1.3) · Shiva Meucci · December 2026 · [artcog.org](https://artcog.org) · [Download Typeset PDF (`artcog-whitepaper.pdf`)](artcog-whitepaper.pdf)*

---

| **1.44–1.50 B / weight** | **0 / 1,519,360** | **341.7×** | **279 Theorems** |
| :--- | :--- | :--- | :--- |
| Lossless `BF16` storage (`0` ULP), delivering **2.45×–2.55×** `Qwen2.5-7B` output rate on an 8 GB GPU (and **+88.0%** mean / up to **4.39×** resident `generate` across 10 LLMs) | Token scores changed across batch sizes in exact mode (vs. **88.0%–92.2%** mutated by standard `cuBLAS`) | Faster exact `15,625 × 15,625` structured matrix products on an NVIDIA L4 vs. `cuBLAS FP64` (`54.3 ms` vs. `18.55 s`) | Machine-checked in Lean 4; **23** principal theorems registered on Palomar (`Lean`, `con-ron`, `nanoda`) |

---

## 1. Executive Summary

Modern artificial intelligence software treats every frozen neural-network weight matrix as if it were fresh, incompressible noise. Whenever a language model generates a single token, standard GPU libraries stream billions of raw 16-bit floating-point values across off-chip memory buses, multiply them one by one inside power-hungry hardware multiplier arrays, and discard the structure they just read—only to haul the exact same repeated bit patterns across memory milliseconds later for the next token. When developers batch multiple user requests together to amortize that memory traffic, standard GPU libraries silently alter floating-point reduction trees, mutating 88% to 92% of output scores and occasionally flipping generated answers depending on who else is in the batch.

These bottlenecks persist because software and hardware architectures conflate an abstract complexity model—single-shot polynomial formulas over blind, uninspected variables—with the physical reality of trained weights, structured operators, and finite digital words. Across two companion preprints and an open-source runtime (`Matrix-Efficiency-Zero-Mul-Engines`, MIT License), ArtCog Research separates those models formally and translates the gap into working code and synthesizable hardware:

1. **Lossless Sub-2-Byte LLM Inference (`patch_hybrid_gpu_llm`):** By separating `BF16` sign bits from repeated 15-bit magnitudes in fast on-chip GPU SRAM and preserving rare outliers in a 32-lane warp-coalesced `u16` sparse tail (`0` ULP error, `0` bytes of global unpack scratch), existing open-weight models shrink by **19.0%–28.1%** (`1.44–1.50 bytes/weight` on `Qwen2.5-7B`) with zero retraining. Under one zero-tuning default call on a 22 GiB Cloud `NVIDIA L4` (100% whole-VRAM vs. whole-VRAM), all 10 models across 5 families accelerate by **+20.5% to +339.4%** on `model.generate` (**+88.0%** mean gain / **62.2%** mean wait; **+79.4%** mean pure `B=1` decode gain, up to **4.23×–4.39×** on `GPT-2` and **2.38×–2.44×** on `Qwen2.5-1.5B`) and **7.00×–17.05×** vs. sequential (**1.22×–1.92×** vs. GPU-batched) on 16-question shared documents. On an active 8 GB Windows 11 desktop (`GeForce RTX 3060 Ti`), `AutoStreamer` runs the full 14.19 GiB `BF16` `Qwen2.5-7B` checkpoint at **2.45×–2.55×** standard PyTorch throughput while cutting peak dedicated GPU memory by **42.9%–43.5%** (`6.08–6.11 GiB` down to `3.45–3.47 GiB`).
2. **Zero-Multiplier Bit-Planes, Batch Invariance & `0-DSP` Silicon (`Engine II`):** Recoding finite words into Canonical Non-Adjacent Form (`NAF`) signed trits $\{-1, 0, +1\}$, sharing 4- or 5-column lookup tables across rows, folding bit-planes by Horner's rule, and rounding once from an exact integer lattice ($\mathbb{Z} \cdot 2^{-266}$) eliminates **100% of general multiplications** and reduces batch-size score drift from **88.0%–92.2%** (`cuBLAS`) to **0 / 1,519,360**. The same arithmetic synthesizes in Yosys across Xilinx 7-series targets to **0 DSP slices and 0 block RAMs** (`277/277` Icarus Verilog assertions).
3. **Exact $O(N^2 \log N)$ Projective-Incidence Operators Below the $N^{2.25}$ Barrier (`Engine I`):** For $N \times N$ matrices carrying affine-hyperplane level-set structure over $\mathbb{F}_5^d$, baseline offsets, sparse residuals, or degree-3 port graphs, pruned zero-multiply radix-5 projections cut scalar arithmetic operations by **99.90%** at $N = 15{,}625$—running **341.7×** faster than `cuBLAS FP64` on an NVIDIA L4 (`54.3 ms` vs. `18.55 s`), **11.30×** faster on 22-thread Rust than 11-core Xeon AVX-512 `DGEMM`, and **3,259×–29,450×** faster than `FLINT 0.9.0` on exact modular graph solves and `22,595`-bit determinants.

Every mathematical identity and counted-circuit bound underlying these engines is machine-checked across **279 distinct zero-`sorry` Lean 4 theorems** over Mathlib4, with **23 principal statements** independently audited and registered in the **Palomar Registry** (`PALOMAR-2026-12-21-000029` and `PALOMAR-2026-12-22-000144`).

---

## 2. Three Hidden Costs of Standard Matrix and LLM Execution

Current deep-learning and scientific linear-algebra stacks pay three heavy penalties by treating concrete matrices as opaque arrays of independent numbers:

### 2.1 The 2-Byte Off-Chip Memory Wall in Interactive Inference
During interactive single-user decoding (`batch = 1`), Transformer linear layers perform only two floating-point operations per weight read from off-chip DRAM. Modern GPU Tensor Cores starve waiting on memory bandwidth while repeatedly fetching 16-bit `BF16` weights that never change after training. Standard relief—4-bit or 8-bit lossy quantization—alters model weights, degrades reasoning and calibration on edge cases, and introduces calibration dependencies.

### 2.2 Silent Batch-Size Non-Determinism
IEEE-754 floating-point addition is non-associative: $(a + b) + c \neq a + (b + c)$ because each intermediate sum rounds before the next operand arrives. High-throughput GPU libraries (`cuBLAS`) dynamically switch tile shapes and reduction trees when request batch sizes change. In controlled audits on `Qwen2.5-1.5B`, evaluating the exact same prompt alone (`batch = 1`) versus alongside eight unrelated requests (`batch = 9`) mutates **`1,336,729 / 1,519,360` (`88.0%`)** of output logits on a `GeForce RTX 3060 Ti` and **`1,400,827 / 1,519,360` (`92.2%`)** on an `NVIDIA L4`—and flips discrete greedy answers across tested checkpoints from `GPT-2` through `Qwen2.5-7B` and `Llama-3.1-8B`.

### 2.3 Multiplier-Heavy Silicon and Cubic Dense Loops
Hardware multipliers consume a disproportionate share of silicon die area, routing congestion, and dynamic power on FPGAs and custom ASICs, while software libraries default to $O(N^3)$ dense matrix multiplication or Gaussian elimination even when an operator is governed by low-complexity geometric projections, shared bit-planes, or evolving low-rank updates.

---

## 3. Why the $N^{2.25}$ Barrier Is a Model, Not a Law

Recent theoretical results studying the formal bilinear matrix multiplication exponent ($\omega_F = 9/4 = 2.25$) apply strictly to **blind, single-shot algebraic circuits over $2N^2$ formal polynomial indeterminates**. Treating that formal bound as a universal physical speed limit on matrix computation confuses the abstract polynomial map with the concrete digital territory.

| Computational Model | What an Algorithm May Inspect | Governing Complexity / Cost Regime | Practical ArtCog Realization |
| :--- | :--- | :--- | :--- |
| **Model 1: Blind Indeterminate Circuits** | Nothing—entries $X_{ij}, Y_{jk}$ are opaque formal symbols evaluated in one uninspected pass | Generic nonscalar straight-line circuit bounds ($\omega_F = 9/4$); Cartesian-grid polynomial forcing | Audited in Paper 1 (`128` Lean 4 theorems; `PALOMAR-2026-12-21-000029`) |
| **Model 2: Structured & Evolving Operators** | Hyperplane incidence fibers over $\mathbb{F}_5^d$, row/column baselines, port graphs, or cached generic-base products | **$O(N^2 \log_5 N)$** exact incidence `RingCircuit`s ($< \frac{1}{2} N^{9/4}$ for $d \ge 6$); **$O(N)$** `PortSolve` | **Engine I:** `341.7×` vs. L4 `cuBLAS FP64`; `11.30×` vs. Xeon AVX-512 `DGEMM`; `29,450×` vs. `FLINT` `det` |
| **Model 3: Finite-Word Bit-Planes & Memory Hierarchies** | Exact IEEE-754 `BF16` / integer bit-planes, repeated unsigned magnitudes, and shared `.shared`-SRAM tables | **`0` general multiplications**; tight $(3^b-1)/2 - b$ table adds; sub-cubic $o(N^3)$ `AddCircuit`s | **Hybrid LLM Runtime & Engine II:** `1.44 B/wt` (`0` ULP), `1.21×–4.39×` LLM speed, `0` batch drift, `0-DSP` RTL |

The unifying engineering principle across Models 2 and 3 is **shared source ownership**: compile static weights or operator geometry *once* into compact resident plans, precompute shared input combinations *once* per vector or panel, fan those shared sums out across all rows and sibling banks (`Q/K/V`, `Gate/Up`), and round at most once.

---

## 4. Three Engines in Practice

### 4.1 Lossless Sub-2-Byte GPU LLM Runtime (`patch_hybrid_gpu_llm`)

An IEEE-754 `BF16` word consists of `1` sign bit and `15` magnitude bits—at most `32,768` possible unsigned magnitudes across billions of parameters. In trained Transformer checkpoints, magnitude concentration is pronounced: across `Qwen2.5-7B`, at most `3,170` distinct unsigned magnitudes appear in any unfolded linear projection (`5,008` when `RMSNorm` scales are folded), with the top `1,023` (`cb11`) to `2,047` (`cb12`) magnitudes covering `98.2%` to `99.99%` of weights.

ArtCog's hybrid runtime exploits this concentration without discarding a single bit:

* **Sign-Split On-Chip Codebooks + Exact `u16` CSR Tail (`0` ULP):** Each linear group stores a tiny lookup table (`1–4 KiB` for `511`, `1,023`, or `2,047` nonzero magnitudes, fitting entirely inside GPU `.shared` SRAM) alongside bit-packed sign+magnitude indices (`cb10` at `1.25 B/wt`, `cb11` at `1.375 B/wt`, or `cb12` at `1.50 B/wt`), while every remaining exceptional magnitude is stored verbatim in a compact `u16` compressed-sparse-row (`CSR`) tail. An `O(1)` histogram selector picks the minimum-byte width per group—preserving `120.9M` exceptional linear weights bit-for-bit on unfolded `Qwen2.5-7B` while achieving **`1.44 bytes/weight`** whole-model, reconstructed inside on-chip registers/SRAM with **0 bytes of global VRAM unpack scratch**.
* **Unified Zero-Tuning PTX Fusion & Tensor-Core `mma.sync`:** One default `patch_hybrid_gpu_llm(model)` call (`codebook_bits=0`) automatically promotes wide high-outlier projections to `cb12` when physical VRAM permits while keeping constrained cards in `cb11`, folds preceding `RMSNorm` scales in `FP64` (including pre-fused `Phi-3.5` `qkv_proj`/`gate_up_proj`), shares tied `Embedding`/`LMHead` buffers or writes multi-shard `128K–152K` `LMHead` outputs in-place without `torch.cat`, fuses `Gate + Up + SiLU`, executes 32-lane warp-coalesced CSR tail reductions and adaptive `B=1` `rows_per_warp`, and unpacks prefill stripes directly in `.shared` SRAM into `SM 8.0+` Tensor Core `mma.sync` fragments across `51` zero-spill CUDA PTX kernels. On a 22 GiB Cloud `NVIDIA L4` where all 10 checkpoints fit 100% resident in VRAM for both stock and engine, pure `B=1` decode rises by **+79.4%** on average (**65.2%** mean wait) and `model.generate` rises by **+88.0%** (**62.2%** mean wait, spanning **+20.5% to +24.2%** on GDDR6-pin-saturated `7B–8B` models up to **2.38×–2.44×** on `Qwen2.5-1.5B` and **4.23×–4.39×** on `GPT-2`), while 16-question shared-document batches run **12.72×** faster than sequential (**1.65×** faster than GPU-batched).
* **NVML-Aware `AutoStreamer` for 8 GB Consumer GPUs:** When a checkpoint exceeds available physical VRAM (queried directly via NVML to prevent silent Windows WDDM paging), the runtime pins the largest possible layer prefix in VRAM and overlaps asynchronous pinned-RAM transfers (`cuMemcpyHtoDAsync`) across a compact two-slot staging ring with GPU compute. On an active 8 GB `RTX 3060 Ti` desktop with `2.1–3.8 GiB` already occupied by the OS display and applications, `14.19 GiB` `Qwen2.5-7B` runs smoothly inside **`3.45–3.47 GiB`** of dedicated process VRAM at **`2.25–2.27 tok/s`** (**2.45×–2.55×** stock PyTorch overall, and **2.44×** across the 9 of 11 replies where all `288/288` greedy token IDs matched stock identically).

### 4.2 Zero-Multiplier Signed-Ternary Horner (`Engine II`) & `0-DSP` Hardware

To eliminate both hardware multipliers and floating-point batch drift, Engine II maps `BF16` and integer contractions onto exact shared signed-ternary bit-planes:

* **Canonical NAF Recoding & Tight Minimax Table Sharing (`T4-40` / `T5-121`):** Every 8-bit odd `BF16` significand $m \in \{1, 3, \dots, 255\}$ recodes into Canonical Non-Adjacent Form (`NAF`) with $t_{k,p} \in \{-1, 0, +1\}$, $t_{k,p} t_{k,p+1} = 0$, and **at most 5 nonzero trits** (mean `3.45` trits). Grouping 4 columns at a time produces $3^4 = 81$ ternary patterns: zero plus `40` antipodal pairs $\pm\tau$. Precomputing all `40` positive combinations per 4-column input block costs **36 additions and 0 multiplications**—matching the exact $(3^b - 1)/2 - b$ single-gate addition lower bound formalized across all block widths $b \ge 1$ in `SharedTernaryHorner.lean`.
* **Horner Gap Folding & Exact $\mathbb{Z} \cdot 2^{-266}$ (`i576`) Single Rounding:** Rather than barrel-shifting every pairwise product, each row accumulates table lookups sharing a bit-plane and shifts only by the gap $\Delta p$ between occupied planes—collapsing shift operations by **`772.1×`** on `Qwen2.5-7B DownProj`. Because every finite `BF16` product lands exactly on the fixed dyadic lattice $\mathbb{Z} \cdot 2^{-266}$, accumulating in a 9-limb signed `576`-bit integer (with certified fast `64`/`128`-bit paths for `>99.9%` of rows) and rounding **once** under IEEE-754 round-to-nearest-even (`RNE`) makes output scores mathematically invariant to batch size, thread count, and CPU vs. GPU execution.
* **Multiplier-Free Silicon (`0 DSP48E1`, `0 RAMB18E1`):** In SystemVerilog (`t4_horner_tile.sv`, `resident_plan_tile.sv`, `bf16_round_exact.sv`), 4-slot parallel ternary table gathers and single-cycle Horner gap shifts pass **`277/277` Icarus Verilog assertions** and synthesize via Yosys `0.52` across all `7/7` Xilinx 7-series targets with **0 DSP multiplier blocks and 0 block RAMs**, cutting live accumulator state by **`64×–576×`** and streaming clocks by **`3.69×–3.83×`** relative to 2-clock bucket-BRAM tiles.

### 4.3 Exact $O(N^2 \log N)$ Projective-Incidence Operators (`Engine I`)

For structured $N \times N$ matrices over $\mathbb{F}_5^d$ ($N = 5^d$, extended to arbitrary dimensions such as `1024..4096` with `< 1.2%` multi-scale tile padding), Engine I decomposes operators into baseline offsets, directional hyperplane waves, and sparse residuals:
$$A \;=\; u\mathbf{1}^\top \;+\; \mathbf{1}v^\top \;+\; C R \;+\; E.$$

* **Zero-Multiply Pruned Radix-5 Incidence Butterfly ($Z = R B$):** The $(N-1)/4$ projective directions $p \in \mathbb{P}(\mathbb{F}_5^d)$ partition coordinates into parallel affine hyperplanes $\langle p, j \rangle \equiv t \pmod 5$. Because slice $t = 0$ is determined by the column sum, the $N \times N$ incidence basis $R$ is invertible over $\mathbb{Z}[1/5]$, and $Z = R B$ evaluates in $O(N P \log_5 N)$ pure additions with **0 multiplications**.
* **Blind Operator Identification & Sub-$N^{9/4}$ Counted Circuits:** Even when a raw operator's active projective directions and shift profiles are hidden (or randomly row/column-shuffled), Boyer-Moore baseline peeling and $O(1)$ structured probes recover the exact representation blindly—formalized end-to-end in Lean 4 (`blind_operator_direction_and_profile_identification_exact`), with total counted `RingCircuit` gate complexity strictly below $\frac{1}{2} N^{9/4}$ for all $d \ge 6$.

---

## 5. Representative Empirical Benchmarks

### Table 1 — Lossless `BF16` LLM Inference, 8 GB Desktop Streaming & Batch Determinism

| Workload & Hardware | Standard Baseline (`PyTorch / cuBLAS BF16`) | ArtCog Engine (`rust_backend`) | Verified Result |
| :--- | :--- | :--- | :--- |
| **`Qwen2.5-7B` (`14.19 GiB`) on Active 8 GB Desktop** (`RTX 3060 Ti`, Win 11 multitasking, `fold_rmsnorm=False`) | Spills to WDDM shared RAM: `0.89 tok/s`, `417.3 s` total (`11` replies), `6.11 GiB` dedicated VRAM | **`2.27 tok/s` (`15.04 s` load, `170.4 s` total)**, **`3.45 GiB`** dedicated VRAM (`1.44 B/wt`, `0` ULP) | **2.55× output rate**, **-59.2% total wall time**, **-43.5% dedicated VRAM** (`2.45×` / `-42.9%` folded) |
| **`Qwen2.5-7B` & `Llama-3.1-8B` Resident (12 GB) / Clean 8 GB Stream** (`NVIDIA L4`) | `14.19` / `14.96 GiB` weights (`15.86` / `16.94 GiB` peak; OOM on 8/12 GB cards); `17.18` / `16.12 tok/s` decode | **`10.67` / `11.26 GiB` wt** (`11.29–11.61 GiB` `7B` 12 GB fit; `cb11` `+8.1%`); 8 GB stream in **`5.93` / `7.18 GiB`** | **+21.5% / +18.7% decode (+24.2% / +21.2% gen)**; **1.66×–1.85×** faster 16-Q vs. batched (**11.4×–12.9×** vs. seq) |
| **`Qwen2.5-1.5B`, `Llama-3.2-1B` & `Qwen2.5-3B` Resident** (`NVIDIA L4`) | `2.88` / `2.30` / `5.75 GiB` weights; `32.57` / `58.76` / `26.87 tok/s` `B=1` decode | **`2.16` / `1.73` / `4.33 GiB` wt (`-27.3%..-29.2%` peak VRAM)**; **`77.53` / `100.54` / `41.37 tok/s`** (`0 B` scratch) | **2.38×–2.44×** (`1.5B`), **1.71×–1.93×** (`1B`), **1.54×–1.67×** (`3B`); **15.2×–17.0×** 16-Q vs. seq (`0` ULP) |
| **`OpenAI GPT-2` / `XL` & 10-Model / 5-Family Sweep** (`22 GiB L4`, all 10 resident in VRAM, default `codebook_bits=0`) | `GPT-2`: `123.5` dec / `109.7` gen `tok/s` (flips `11/16` batched answers); `XL`: `32.0 tok/s`; `10`-model wait `= 100%` | **`GPT-2`: `522.8` dec / `482.0` gen `tok/s`**, **`XL`: `64.7 tok/s`** (`2.02×`); `19.0%–28.1%` weight cut across all 10 models | **4.23× decode / 4.39× gen peak**; **+79.4% decode / +88.0% gen 10-model mean** (**62.2%** gen wait; **12.72×** / **1.65×** 16-Q) |
| **Batch-Size Logit Stability (`batch = 1 → 9 → 1`)** (`Qwen2.5-1.5B`, `RTX 3060 Ti` & `NVIDIA L4`) | Mutates **`88.0%`** (`3060 Ti`) and **`92.2%`** (`L4`) of `1,519,360` logits | Exact zero-multiplier mode (`patch_exact_zero_mul_bf16`, `i576` single RNE round) | **0 / 1,519,360 (`0.000%`) changed logits** across batch sizes and CPU vs. GPU |

### Table 2 — Structured Matrix Kernels, Zero-Multiplier Integer Engines, Solvers & `0-DSP` RTL

| Kernel / Hardware Artifact | Scale & Baseline | ArtCog Measured Performance | Verified Gain |
| :--- | :--- | :--- | :--- |
| **Engine I $\mathbb{F}_5^6$ Exact `INT64` Product (GPU PTX)** | `15,625 × 15,625` (`244.1M` exact outputs) vs. L4 `cuBLAS FP64` (`18.55 s`), `FP32` (`0.766 s`), `TC-INT8` (`74.4 ms`) | **`54.3 ms`** on Cloud L4 (**`81.7 ms`** vs. `64.81 s` `FP64` on RTX 3060 Ti); `0.84 MB` plan vs. `1,953 MB` | **341.7×** (`L4`) / **793.8×** (`3060 Ti`) vs. `FP64`; **14.1×** vs. `FP32`; **1.37×** vs. `TC-INT8`; **-99.90% ops** |
| **Engine I $\mathbb{F}_5^6$ Exact `INT64` Product (Xeon CPU)** | `15,625 × 15,625` vs. Sapphire Rapids 11-core AVX-512 `DGEMM` (`9.46 s`) & 1-T `AMX-INT8` (`4.88 s`) | **`0.836 s`** (22-T pure Rust); **`3.75 s`** (1-T ISO C11 vs. `107.88 s` 1-T `DGEMM`) | **11.30×** faster than 11-core AVX-512 `DGEMM`; **28.73×** 1-T vs. `DGEMM`; **1.30×** vs. `AMX-INT8` |
| **Zero-Mul `K64 CSD-Horner-T5` & `INT8` GPU GEMM** | Unstructured 3-bank integer GEMM vs. 1-T Xeon AVX-512 `DGEMM` (`19.84 ms`); GPU $K = 140{,}000$ | **`3.03 ms`** 22-T Rust (`2.76×` smaller than dense `FP64`); **`951 GOPS`** zero-mul `INT8` PTX | **6.55× faster** than 1-T AVX-512 `DGEMM` (`2.78×–12.75×` vs. C11 multiply) with **0 multiplications** |
| **Shuffled `22,595`-Bit `det` & Degree-3 `PortSolve`** | Blind shuffled $N = 625$ `det` (`FLINT`: `6.09 s`); $N = 2{,}016$ modular `PortSolve` (`FLINT`: `922.3 ms`) | **`0.207 ms`** prepared (`1.91 ms` cold) exact `22,595`-bit `det`; **`0.283 ms`** cold `PortSolve` | **29,450×** prepared / **3,184×** cold vs. `FLINT` `det`; **3,259×** cold vs. `FLINT` `nmod_mat` solve |
| **Synthesizable `0-DSP` SystemVerilog Tiles** | `t4_horner_tile.sv` + `resident_plan_tile.sv` + `bf16_round_exact.sv` vs. 15-`RAMB18E1` 2-clk bucket tile | Yosys `0.52` synthesis across `7/7` Xilinx 7-series FPGAs; `277/277` Icarus `12.0` assertions | **0 `DSP48E1`**, **0 `RAMB18E1`** (`3.69×–3.83×` fewer clocks, `64×–576×` smaller accumulator state) |

---

## 6. Formal Verification, Specification Fidelity, and Reproducibility

A central lesson of AI-assisted mathematics is that **"compiles in Lean with zero `sorry`" only certifies internal proof consistency—not that the encoded definitions match the mathematical question stated in prose.** Companion Paper 1 (*"The Map Is Not the Territory"*, `128` public Lean 4 theorems) demonstrates this gap concretely on two landmark November 2026 releases:

* **Tree-Machine Decoder Divergence (`VP != VNP` Case Study):** Replacing a printed strict-unary formula-tag specification with a right-spine length decoder (`Fm.ofTree`) under dynamic opcode 6 splits identical canonical programs in accepting-run count, scalar weight sum (`1` vs. `0` on explicit 31-node and input-independent 29-node programs), and halting behavior (53-node self-application).
* **Finite-Field and Gate-Counter Scope Shifts ($\omega_F = 9/4$ Case Study):** Over every finite field $\mathbb{F}_q$, nonzero polynomials $X_v^q - X_v \neq 0$ vanish identically across $\mathbb{F}_q^{2s^2}$ (separating ground-field regular-point availability from formal `MvPolynomial` identity), the ground-field Zariski topology on $\mathbb{F}_q^I$ is discrete (collapsing ground-field geometric border rank to exact rank), bilinear rank drops strictly under field extension ($\mathbb{F}_4/\mathbb{F}_2$ rank `2 < 3`), and charging $+1$ for scalar multiplications diverges unboundedly (`0` vs. $m$) from nonconstant-operand gate counts.

To hold our own formalizations to a strict public standard, both ArtCog theorem suites (**279 distinct theorems** across 7 Lean 4 modules: `158` in Paper 2 and `128` in Paper 1, sharing `7` self-contained `CartesianGridBoundary` theorems, using standard Lean core axioms `propext`, `Classical.choice`, and `Quot.sound` only) are registered in the **Palomar Registry** (incubated by the Lean FRO and ICARM):

1. **Quarantined Statement Verification:** Palomar's **Comparator** rebuilt `Challenge.lean` and `Solution.lean` in separate air-gapped sandboxes across **23 principal headline theorems** (`12` in Paper 1, `11` in Paper 2) to guarantee no definition weakening.
2. **Three Independent Proof Checkers:** Exported proof environments were replayed from scratch by **Lean 4's kernel** (`leanchecker`), **`con-ron --verified`** (Rust port of the verified `con-leche` kernel), and **`nanoda`**.
3. **Automated Specification-Fidelity Review:** Both submissions passed Palomar's multi-pass policy audit checking formal `Challenge.lean` declarations against the stated mathematical claims with zero blocking discrepancies.

### Architectural Outlook: Beyond Multiplier-Heavy Silicon

Every GPU benchmark above was achieved *despite* running on conventional hardware whose die area and instruction set are built around dense floating-point multiplier arrays, executing unmodified checkpoints trained without structural constraints. Our synthesized `0-DSP`, `0-BRAM` SystemVerilog tiles and $O(N^2 \log N)$ projective-incidence kernels point to the larger hardware horizon: custom digital and optical architectures that drop dense multiplier arrays entirely in favor of shared bit-plane fan-out and directional hyperplane-incidence geometry, paired with models trained natively to exploit that structure.

### Quick Reproduction (Linux & Windows, NVIDIA `SM 7.0+`)

```bash
git clone https://github.com/SteamPunkPhysics/Matrix-Efficiency-Zero-Mul-Engines.git
cd Matrix-Efficiency-Zero-Mul-Engines
pip install "./rust_backend[hf]" "transformers>=4.48.1"
python rust_backend/demo_batch_invariance.py
```

### Permanent Public Records & Companion Documentation

* **Research Organization:** ArtCog Research — [https://artcog.org](https://artcog.org) (`research@artcog.org`)
* **Paper 2 (Engines & Sub-$N^{2.25}$ Circuits):** [hexagon:2612.05096v1](https://hexagonmath.org/2612.05096v1) · Zenodo [`10.5281/zenodo.25540542`](https://doi.org/10.5281/zenodo.25540542) · Palomar [`PALOMAR-2026-12-22-000144` v1](https://palomar-registry.org/entry.html?id=PALOMAR-2026-12-22-000144&version=1) · Code [`SteamPunkPhysics/Matrix-Efficiency-Zero-Mul-Engines`](https://github.com/SteamPunkPhysics/Matrix-Efficiency-Zero-Mul-Engines)
* **Paper 1 (Specification-Fidelity Audit & Permanent Boundaries):** [hexagon:2612.03980v1](https://hexagonmath.org/2612.03980v1) · Zenodo [`10.5281/zenodo.25391003`](https://doi.org/10.5281/zenodo.25391003) · Palomar [`PALOMAR-2026-12-21-000029` v1](https://palomar-registry.org/entry.html?id=PALOMAR-2026-12-21-000029&version=1) · Code [`SteamPunkPhysics/The-Map-Is-Not-the-Territory-Lean`](https://github.com/SteamPunkPhysics/The-Map-Is-Not-the-Territory-Lean)
* **Deep Engineering & API Reference:** See [`WHITE_PAPER_HOW_AND_WHY.md`](WHITE_PAPER_HOW_AND_WHY.md) for the complete 10-checkpoint benchmark matrix, PTX register/tiling specifications, and runnable Python API recipes, and [`benchmarks/desktop-8gb/`](benchmarks/desktop-8gb/README.md) for the 8 GB `RTX 3060 Ti` desktop telemetry package.
