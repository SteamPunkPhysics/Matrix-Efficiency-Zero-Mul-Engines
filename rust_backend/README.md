# Pure-Rust Multi-Core AVX2 & `nvptx64` (`SM 7.0+` / `SM 8.0+`) CUDA PTX Zero-Multiplier & Lossless-Weight 7-Lever Hybrid LLM Backend

`zero-mul-bf16` is a standalone, cross-platform (**Linux & Windows**), model-agnostic **zero-multiplier exact IEEE-754 BF16 / `INT8`** (`SharedTernaryHornerT4`, `CSD-Horner-T5`), **lossless `0`-ULP sign-split codebook + Tensor-Core `mma.sync` Hybrid GPU LLM** (`cb10`/`cb11`/`cb12` + double-buffered async 8 GB auto-streaming), and **sub-$N^{2.25}$ $\mathbb{F}_5^d$ projective-incidence & exact solver** backend implemented in `#![no_std]` **Rust** (`rustc 1.85+`). See [`../WHITE_PAPER_HOW_AND_WHY.md`](../WHITE_PAPER_HOW_AND_WHY.md) for the complete architectural white paper.

Every BF16 matrix product is evaluated over the exact rational grid $\mathbb{Z} \cdot 2^{-266}$ with **0 floating-point or integer weight multiplications** and **0 ULP rounding drift** (single IEEE-754 round-to-nearest-even projection to BF16, achieving **0 / N batch-size drift** and **bit-identical CPU-vs-GPU parity** across all Transformer layers including `lm_head`).

---

## 1. One-Command Install (Linux & Windows)

From the repository root (or inside `rust_backend/`), install directly via `pip`:

```bash
pip install ./rust_backend
```

*(With HuggingFace CLI dependencies: `pip install "./rust_backend[hf]"`, with vLLM serving plugin dependencies: `pip install "./rust_backend[vllm]"`, or editable developer install: `pip install -e ./rust_backend`.)*

- **No nightly Rust or `nvptx64` toolchain is required for end-users:** Both `build/t4_zero_mul_sm70.ptx` (`.target sm_70`, Volta through Blackwell) and `build/t4_cb_mma_sm80.ptx` (`.target sm_80` 4-gear `BM = 64` 8-warp on-chip `.shared -> ldmatrix -> mma.sync` Tensor Cores, Ampere through Blackwell) are shipped precompiled with **`0` `.local` spill bytes across all `51/51` PTX entry points**, and `pip install` automatically compiles only the host x86-64 shared library (`libzero_mul_bf16_rust.so` on Linux or `zero_mul_bf16_rust.dll` on Windows) if not already present.
- **Auto-Discovered Out-of-Tree vLLM Plugin & Companion SGLang Adapter (`vllm_artcog.py`, `sglang_artcog.py` — `0`-ULP Lossless Serving With Zero Quantization Degradation):** Installing `zero-mul-bf16` automatically registers `--quantization artcog_cb` (default `0`-ULP lossless `BF16` speed + `+80.3%` `KV`-cache expansion on `Qwen2.5-7B-Instruct`, pushing raw throughput above both Stock HuggingFace and Stock compiled `vLLM 0.35.0` + `cuBLAS` across `B = 1..16` [`21.63 tok/s` `7B` `B=1`, `44.50 tok/s` `3B` `B=1`] and by `+25.3%` on 48-tenant long-context bursts without lossy `INT4`/`FP8` quality loss), `--quantization artcog_cb11` (`+89.5%` `KV`-cache expansion, `+13.5%` faster 48-tenant long context, & `11.06 GiB` `7B` fit inside `12 GB` VRAM caps where Stock vLLM crashes, serving at `56.56 tok/s`), and `--quantization artcog_exact` (`0`-mul `SharedTernaryHornerT4` batch-invariant linear layers) on untouched `BF16` HuggingFace checkpoints (`VLLM_WORKER_MULTIPROC_METHOD=spawn vllm serve <model> --dtype bfloat16 --quantization artcog_cb`; companion SGLang wrapper `python -m sglang_artcog --model-path <model> --dtype bfloat16 --quantization artcog_cb` shares the identical custom-op runtime, with published multi-concurrency cloud serving benchmarks recorded on `vLLM 0.35.0`). See [`../benchmarks/vllm-serving/README.md`](../benchmarks/vllm-serving/README.md) for the full Cloud `NVIDIA L4` receipt and production `Dockerfile`.

---

## 2. Drop-In PyTorch Components: Lossless Hybrid GPU LLMs, Certified 0-Mul LLMs, & Sub-`N^2.25` Engine I

### 2.1 Lossless Hybrid GPU LLM & Certified 0-Multiplier Exact BF16 Quick-Start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from zero_mul_bf16 import (
    patch_hybrid_gpu_llm,
    patch_exact_zero_mul_bf16,
    answer_questions_shared_owner,
    Factored2DBccbLinear,
)

shared_context = (
    "System specification: Exact dyadic integer accumulation over Z * 2^-266 eliminates "
    "floating-point reassociation drift across arbitrary batch sizes and CPU/GPU devices."
)
questions_list = [
    "\nQ1: Why does associative integer accumulation eliminate batch-size logit drift?\nA:",
    "\nQ2: How does shared-prefix preparation avoid redundant prompt projections?\nA:",
]

# A. Everyday GPU Speed + Resident VRAM Shrink + Built-In 8 GB Auto-Streaming (`patch_hybrid_gpu_llm`)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B", torch_dtype=torch.bfloat16).eval()
patch_hybrid_gpu_llm(model, device="cuda")  # Zero-tuning default: 3B 4.93 GiB peak (8 GB fit, 41.1-41.4 tok/s); 1.5B 2.38x-2.44x (77.5 tok/s); 7B 11.29-11.61 GiB (12 GB fit) or 5.93 GiB 8 GB stream!
res = answer_questions_shared_owner(model, tok, shared_context, questions_list, max_new_tokens=24)

# B. Certified 0-Multiplier Exact BF16 (`patch_exact_zero_mul_bf16` — 0 multiplications, 0/N batch-size drift)
exact_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B", torch_dtype=torch.bfloat16).eval()
patch_exact_zero_mul_bf16(exact_model, backend="cuda", release_cpu_plan_on_gpu=True)
exact_model.cuda()
```

### 2.2 Standalone Sub-`N^2.25` Engine I (`RustIncidenceLinear` & Full Blind Hybrid Discovery)

```python
import torch
from zero_mul_bf16 import RustIncidenceLinear, from_dense_recovered, incidence_matmul

dev = "cuda" if torch.cuda.is_available() else "cpu"
m_rows, n_cols = 15625, 15625  # dimension = 6 (N = 5^6 = 15,625 reduced hyperplane basis modes)
taps_per_row = 4
rp = torch.arange(0, (m_rows + 1) * taps_per_row, taps_per_row, dtype=torch.int32)
ci = (torch.arange(m_rows * taps_per_row, dtype=torch.int32) * 7) % n_cols
vv = ((torch.arange(m_rows * taps_per_row, dtype=torch.int64) % 5) - 2)
vv[vv == 0] = 1

# C. Engine I — Compiled O(N^2 log N) F_5^d Incidence Linear Layer (2,404x less CSR memory, 342x-794x vs cuBLAS FP64)
inc_layer = RustIncidenceLinear.from_ktap_csr(
    dimension=6, m_rows=m_rows, row_ptr=rp, col_idx=ci, values=vv
)
b_int64 = torch.randint(-3, 4, (n_cols, 16), dtype=torch.int64, device=dev)
out = incidence_matmul(inc_layer, b_int64)  # or nn.Linear convention: inc_layer(b_int64.t())
```

- **Lossless `1.25–1.50 B/wt` Sign-Split `.shared`-SRAM Codebooks (`cb10`/`cb11`/`cb12`) + 4-Gear Zero-Scratch On-Chip `mma.sync` + `CUDAGraph` + Async 8 GB Auto-Streaming (`patch_hybrid_gpu_llm`):** Separating sign from 15-bit unsigned BF16 magnitude (`cb10`: `1+9=10 b/wt = 1.250 B/wt`, `2 KiB` FP32 table; `cb11`: `1+10=11 b/wt = 1.375 B/wt`, `4 KiB` table; `cb12`: `12 b/wt = 1.500 B/wt`, `8 KiB` table) + 32-lane warp-coalesced `u16` CSR sparse tail preserves `100.000000%` of weights at `0` ULP with **`0` bytes of global unpack scratch**, compresses `embed_tokens` (`HybridResidentCodebookEmbedding`) and shares tied `lm_head` at `0` extra bytes (`HybridResidentCodebookSharedLMHead`, or compresses untied `7B` `lm_head` independently), folds `RMSNorm` scales in `FP64`, fuses `QKV` and `Gate+Up+SiLU*Mul`, captures static `B=1..4` decode in `CUDAGraph`s, and drives 4-gear `BM = 64` 8-warp `.shared -> ldmatrix -> mma.sync` Tensor Cores (`BN = 8, 16, 32, 64`). Verified across all 10 models on Cloud `NVIDIA L4` (`CHANGELOG_10MODEL_UPGRADE_2026_12_23.md` / `cloud_gpu_l4_10models_upgraded_receipt.json`): **`+88.0%` mean `model.generate` gain (`+79.4%` pure `B=1` decode; wait cut to `62.2%` of Stock)** and **`12.72x` vs. Stock sequential / `1.65x` vs. Stock batched** on 16-question shared-document workloads — including **`OpenAI GPT-2`** `522.8 tok/s` (`4.23x` decode / `4.39x` `generate`, `22.8%` wait) & **`GPT-2-XL`** `64.7 tok/s` (`2.02x–2.06x`), **`Qwen2.5-1.5B`** `77.53 tok/s` (`2.38x` decode / `2.44x` `generate`, `2.63 GiB` peak, `0.75 s` `16Q` = `17.05x` seq / `1.76x` bat), **`Llama-3.2-1B`** `100.54 tok/s` (`1.71x–1.93x`), **`Qwen2.5-3B`** **`41.37 tok/s` (`1.54x` decode / `1.67x` `generate`, `4.93 GiB` peak 8 GB fit**, `1.06 s` `16Q` = `15.20x` seq / `1.92x` bat), **`Llama-3.2-3B`** `42.37 tok/s` (`1.27x–1.40x`), **`Phi-3.5-mini`** `36.47 tok/s` (`+20.1%` decode / `+24.2%` `generate`), and **`Qwen2.5-7B` / `Llama-3.1-8B` / `Mistral-7B-v0.3`** **`+20.5%–+24.2%` `generate`** (`+18.1%–+21.5%` decode; `+6.4%..+10.6%` faster even in forced max-compression `cb11`; **`11.29–11.61 GiB` peak 12 GB fit** on `Qwen2.5-7B`; **`5.93 GiB` / `7.18 GiB` clean 8 GB auto-stream** and **`3.45–3.47 GiB` dedicated VRAM at `2.45x–2.55x` Stock throughput** on a live 8 GB Windows 11 desktop); plus `1.21x–2.12x` fused `cb10` micro-benchmarks across `18/18` `(Layer x B=1,4,16)` tests and single-CTA `.shared` 2D-FFT `BCCB` PTX (`722.8x–1,985.9x` shrink, `1.05x–2.07x` faster than `cuBLAS` `BF16` at `B=1` across `d=2048..4096`).

- **Why Big-Bite Panels & Shared-Owner Prefix Preprocessing Matters for LLMs:** Single-token decoding (`drives = 1`) streams every layer's weights for one vector (`memory-bandwidth-bound`). `answer_questions_shared_owner` preprocesses shared prompt context **once** (`prepare_shared_prefix`, eliminating `Q - 1` redundant prefix passes) and evaluates all `Q` questions in one big-bite panel (`drives = Q` per plan pass, amortizing plan streaming `Q`-fold) with **`0` ULP batch drift** (whereas stock `cuBLAS` mutates `~88%` of logits and flips generated answers across batch sizes).
- **Host & GPU RAM Elimination:** Incremental per-16-group PyTorch weight eviction during compilation plus `release_cpu_plan_on_gpu=True` (`release_duplicate_cpu_plans`) frees duplicate host `_cpu_plan_ptr` buffers once plans are backed by GPU VRAM or pinned DMA (`~6.8 GB` host RAM saved on `1.5B`, `~13.6 GB` on `3B`), while NVML-clamped physical-VRAM caching runs `Qwen2.5-1.5B` (`197` layers) and `Qwen2.5-3B` (`253` layers, `3.09B` weights) inside `~1.8–2.2 GiB` GPU VRAM on shared 8 GB GPUs.
- **Broad layer coverage:** Supports standard `torch.nn.Linear`, HuggingFace `transformers.pytorch_utils.Conv1D`, transparent row-sharding (`RustZeroMulT4ChunkedLinear`) for `> 1B`-weight heads, and compiled multi-core Rust `K64` zero-mul integer contraction (`RustZeroMulT5BankGroup`, `t5_zero_mul_matmul`).

---

## 3. One-Command CLI Quickstart & Batch-Invariance Verifier

Run any HuggingFace CausalLM checkpoint (remote ID or local directory) with zero-multiplier BF16 execution and live `batch=1` vs `batch=9` bit-exact logit invariance verification:

```bash
# Lossless Hybrid GPU mode (-25% linear VRAM, faster B=1 chat, 8 GB / 12 GB resident fit):
python -m zero_mul_bf16 --model Qwen/Qwen2.5-3B --max-new-tokens 64 --hybrid-gpu

# Certified Zero-Multiplier mode with live batch=1 vs batch=9 0-ULP logit invariance check:
python -m zero_mul_bf16 \
  --model Qwen/Qwen2.5-1.5B \
  --prompt "Explain why exact arithmetic matters in matrix computation:" \
  --max-new-tokens 32 \
  --verify-batch-invariance
```

*(For offline / pre-cached checkpoints, add `--local-files-only`; to run on multi-core AVX2 CPU instead of CUDA, add `--device cpu`; after `pip install`, the `zero-mul-bf16` console script is also available.)*

---

## 4. Hardware & OS Compatibility

| Target | Supported Hardware / Software | Implementation Details |
| :--- | :--- | :--- |
| **NVIDIA CUDA GPUs (`SM 7.0+` & `SM 8.0+`)** | **Volta** (`V100`), **Turing** (`T4`, `RTX 20xx`), **Ampere** (`A100`, `RTX 30xx`), **Ada** (`L4`, `L40S`, `RTX 40xx`), **Hopper** (`H100`, `H200`), **Blackwell** (`B100`, `B200`, `RTX 50xx`) | Pure-Rust `#![no_std]` `#![feature(abi_ptx)]` (`build/t4_zero_mul_sm70.ptx` + `build/t4_cb_mma_sm80.ptx`, `0` `.local` stack spill bytes across all `51/51` PTX entry points), JIT-compiled by the NVIDIA driver via dynamic `libcuda.so.1` (Linux) / `nvcuda.dll` (Windows) |
| **x86-64 Multi-Core CPUs** | All x86-64 CPUs on **Linux** & **Windows** (runtime `CPUID` + `OS XCR0` AVX2 dispatch on Haswell+ / Zen 1–5 with clean scalar fallback on pre-AVX2 hosts) | Lock-free `AtomicU32` hybrid P/E-core work-stealing, symmetric Windows 11 EcoQoS unthrottling, panel-outer L2 tile residency, independent low-4 / high-4 `Fast64` / `Fast128` 4-wide & dual-vector 8-drive AVX2 `vpaddq` / `vpsllq` Horner folding |
| **Engine I (`F_5^d` Incidence)** | Exact `INT64` / `I256` projective-pruned radix-5 $Z = R B$ (`0` multiplications), sparse $k$-tap gather $C Z / q$, and 4-term hybrid $(u, v, C, E)$ | Multi-core Rust work-stealing (`src/incidence_core.rs`) + zero-spill `SM 7.0+` CUDA PTX (`d = 1..6`, $N = 5..15{,}625$, certified device `max |B|` overflow guard) |
| **Engine II (`T5`, `i576`, `INT8`)** | Compact `K64` sub-panel zero-mul integer `CSD-Horner-T5`, single-rounded affine BF16 `[W | b] @ [x; 1]`, infinite-precision 9-limb `i576` (`ExactDyadicAccumulator`), & `INT8 -> INT32/INT64` GPU GEMM | Multi-core Rust `src/t5_core.rs` (`16/32`, `32/32`, `64/64`, `256`-bit lanes), lossless `Z * 2^-266` residual chaining, and `.shared`-SRAM-tiled biased-SWAR zero-mul `INT8` PTX |

---

## 5. Manual Native Build & Reproduction Scripts

### Linux Native Build (`build/libzero_mul_bf16_rust.so` + `build/qwen_safetensors_cli`)
```bash
./build.sh
# Optional: recompile build/t4_zero_mul_sm70.ptx from device/src/lib.rs (requires nightly/rust-src + nvptx64-nvidia-cuda):
./build.sh --rebuild-ptx
```

### Windows Native Build (`build/zero_mul_bf16_rust.dll`)
```powershell
powershell -ExecutionPolicy Bypass -File .\build_all.ps1
# Optional: recompile PTX from source:
powershell -ExecutionPolicy Bypass -File .\build_all.ps1 -RebuildPtx
```

### Standalone Pure-Rust Benchmark CLIs & Full `Qwen2.5` Receipt Suite
```bash
# Pure-Rust Engine I (CPU + CUDA PTX) & Engine II (T5, T4, Affine BF16, i576, K=2048 GPU) CLI:
./build/matrix_bench_cli --include-15625

# Pure-Rust zero-dependency safetensors Layer-0 Q/K/V benchmark:
./build/qwen_safetensors_cli /path/to/Qwen2.5-1.5B/model.safetensors 0 16

# Dedicated Cloud NVIDIA L4 GPU Hybrid Preprocessor (1.5B, 3B, 7B) + 2D BCCB + Engine I/II PTX suite:
python benchmark_cloud_gpu_l4.py

# Dedicated Cloud Xeon 4-way Qwen2.5-1.5B & 3B 10-question shared-owner + RustIncidenceLinear suite:
python benchmark_cloud_qwen_4way.py

# Full CPU AVX2 + CUDA PTX exactness, INT8/INT64 GPU GEMM, and 28-layer Qwen2.5-1.5B generation suite:
python benchmark_open_weight_qwen.py
```

---

## 6. Directory Layout

- `Cargo.toml`, `src/t4_core.rs`, `src/cb10_core.rs`, `src/cb12_core.rs`, `src/cb_gather.rs`, `src/incidence_core.rs`, `src/t5_core.rs`, `src/odd128_core.rs`, `src/lib.rs` — Core `#![no_std]` engines: zero-multiplier `SharedTernaryHornerT4` (`81`-slot branchless signed table, `640`-block / `2,560`-column `uint16_t` sub-panels, partitioned mixed-drive AVX2, single-rounded affine `[W | b] @ [x; 1]`, 9-limb `i576` dyadic accumulator), `Odd128` Mode 0, `1.25–1.50 B/wt` lossless sign-split `cb10`/`cb11`/`cb12` + `u16` CSR tail + compressed `Embed+LMHead` row-gather, `F_5^d` pruned radix-5 incidence & 4-term hybrid (`Engine I`), and compact `K64` sub-panel zero-multiplier integer `CSD-Horner-T5`.
- `src/bin/matrix_bench_cli.rs`, `src/bin/qwen_safetensors_cli.rs` — Zero-dependency pure-Rust Engine I + Engine II CPU/GPU benchmark CLIs and `.safetensors` parser.
- `device/` (`build/t4_zero_mul_sm70.ptx`) & `device_sm80/` (`build/t4_cb_mma_sm80.ptx`) — Pure-Rust `#![no_std]` `SM 7.0+` (`47` kernels, incl. `proj_prefix_ptx.rs`) & `SM 8.0+` Tensor-Core `mma.sync` (`4` 4-gear kernels) GPU PTX modules (`0` `.local` spill bytes across all `51/51` entry points, including canonical projective-prefix radix-5, single-CTA `.shared` 2D-FFT `BCCB`, GPU `i576`, GPU `K64 T5`, `cb_gather`, and `cb10`/`cb11`/`cb12` fused GEMV & zero-scratch `mma.sync`).
- `win_bridge.c` — Cross-platform (Windows Win32 & Linux POSIX `pthread` + `dlopen`) C11 thread pool and dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) PTX launcher (including non-blocking `copy_stream` + `cuEvent` async double-buffered DMA primitives) exporting identical CPU + GPU symbol tables in `zero_mul_bf16_rust.dll` and `libzero_mul_bf16_rust.so`.
- `build.sh`, `build_all.ps1` — Native Linux and Windows build scripts (preserving shipped `t4_zero_mul_sm70.ptx` & `t4_cb_mma_sm80.ptx` unless `--rebuild-ptx` / `-RebuildPtx` is specified).
- `pyproject.toml`, `setup.py`, `zero_mul_bf16.py`, `vllm_artcog.py`, `sglang_artcog.py`, `_hybrid_embed_head.py`, `_hybrid_cudagraph.py`, `_hybrid_autostreamer.py`, `_hybrid_bccb.py`, `matrix_breakthrough_solvers.py` — `pip install ./rust_backend` packaging (`v1.1.0`), auto-discovered `vllm.general_plugins` (`--quantization artcog_cb` / `artcog_cb11` / `artcog_exact`) & SGLang (`python -m sglang_artcog`) serving plugins, 7-lever lossless Hybrid GPU LLM preprocessor (`patch_hybrid_gpu_llm`), built-in NVML-guarded double-buffered async auto-streamer, `CUDAGraph` decode capture, shared compressed `Embed+LMHead`, single-CTA 2D `BCCB` + outlier layer (`Factored2DBccbLinear`, `Factored2DBccbOutlierLinear`), compiled `RustIncidenceLinear` & `ArbitraryShapeIncidenceLinear`, exact algebraic solvers (`Degree3PortSolver`, `ShuffledF5ExactDeterminantAndSolve`, `ContinuedGenericBaseUpdater`), 1-line certified zero-mul drop-in (`patch_exact_zero_mul_bf16`), shared-owner big-bite runner (`answer_questions_shared_owner`), and `python -m zero_mul_bf16` CLI.
- `benchmark_open_weight_qwen.py` — End-to-end exactness, `INT8`/`INT64` GPU GEMM, and `197/197`-layer `Qwen2.5-1.5B` GPU PTX benchmark suite generating `rust_qwen_benchmark_receipt.json`.
- `benchmark_cloud_qwen_4way.py` — Dedicated Google Cloud Sapphire Rapids (`c3-highmem-8`, `Platinum 8481C`) benchmark suite evaluating compiled `RustIncidenceLinear` (`2,403.8x` smaller CSR, `4.83x` vs. Stock PyTorch `FP64`, `2.47x` vs. Stock PyTorch `FP32` at `N = 15,625 x 256`), `RustZeroMulT5BankGroup`, and the 4-way `Qwen2.5-1.5B` (`197` layers) & `Qwen2.5-3B` (`253` layers) 10-question shared-owner big-bite & batch-invariance audit (`cloud_qwen_4way_benchmark_receipt.json`).
- `benchmark_cloud_gpu_l4.py` & `benchmark_cloud_10models_l4.py` (`CHANGELOG_10MODEL_UPGRADE_2026_12_23.md`) — Dedicated Google Cloud `NVIDIA L4` (`g2-standard-8`, `22.03 GiB` usable GDDR6, `SM 8.9`) GPU suites benchmarking canonical projective-prefix Engine I `RustIncidenceLinear` PTX (`0.844 ms` = `99.73%` less time [`369.0x`] vs. `cuBLAS` `FP64` & `89.1%` less [`9.19x`] vs. `cuBLAS` `FP32` on `15,625 x 256`; `54.30 ms` = `99.71%` less time [`341.7x`] vs. `FP64`, `92.9%` less [`14.11x`] vs. `FP32`, & `27.0%` less [`1.37x`] vs. Tensor-Core `INT8` at `15,625^2`; `1.82x` `N = 3,125` 3-bank Shared-`Z`), single-CTA `.shared` 2D-FFT `BCCB` (`722.8x-1,985.9x` shrink, `0.87x` at `d=1536` & `1.05x-2.07x` vs. `cuBLAS` `BF16` at `B=1`), fused `cb10`+`mma.sync` blocks (`1.21x-2.12x` across all `18/18` `B=1,4,16` tests, `0 B` scratch), upgraded default `codebook_bits=0` end-to-end Stock HuggingFace GPU vs. `patch_hybrid_gpu_llm` across 10 models in 5 families (`+88.0%` mean `model.generate` gain / `62.2%` wait, `+79.4%` pure `B=1` decode, `12.72x` seq / `1.65x` bat 16Q mean: `OpenAI GPT-2` `522.8 tok/s` [`4.23x` dec / `4.39x` gen] & `GPT-2-XL` `64.7 tok/s` [`2.02x-2.06x`]; `Qwen2.5-1.5B` `77.53 tok/s` [`2.38x-2.44x`, `0.75 s` `16Q` = `17.05x` seq / `1.76x` bat]; `Llama-3.2-1B/3B` `100.54`/`42.37 tok/s` [`1.71x-1.93x` / `1.27x-1.40x`]; `Qwen2.5-3B` `41.37 tok/s` [`1.54x-1.67x`, `4.93 GiB` 8 GB fit, `1.06 s` `16Q` = `1.92x` bat]; `Phi-3.5-mini` `36.47 tok/s` [`+20.1%..+24.2%`]; and `Qwen2.5-7B` / `Llama-3.1-8B` / `Mistral-7B-v0.3` `+20.5%..+24.2%` `generate`, `1.66x-1.87x` `16Q` vs. batched, `11.29-11.61 GiB` `7B` 12 GB fit, `+6.4%..+10.6%` faster even in forced `cb11`, and `5.93 GiB` / `7.18 GiB` clean 8 GB auto-stream; `cloud_gpu_l4_10models_upgraded_receipt.json` & `cloud_gpu_l4_hybrid_receipt.json`), and `SM 8.9` zero-mul `T4` batch invariance (`0` drift vs. `82.2%–100.0%` `cuBLAS` mutations and up to `14/16` flipped answers).
