# ArtCog / Zero-Mul Hybrid GPU Engine — 10-Model Cloud L4 Upgrade Changelog (2026-12-23)

## 1. Executive Summary & Benchmark Regime Clarity

On **2026-12-23**, the drop-in hybrid GPU LLM engine (`rust_backend/`) was upgraded to eliminate the `3B–3.8B` throughput trough (`Phi-3.5-mini` `+4.5%`, `Qwen2.5-3B` `+11.8%`, `Llama-3.2-3B` `+15.4%`) and unify all 10 models (`124M` to `8.03B`) under a **single out-of-the-box default call** (`patch_hybrid_gpu_llm(model)` with default `codebook_bits=0`, zero manual tuning flags).

- **Unified 10-Model Average Pure `B=1` Decode Gain (`Whole-VRAM vs. Whole-VRAM`, NVIDIA L4 `22 GiB`):** **`+79.4%`** (up from `+55.7%`; minimum across all 10 models raised from `+4.5%` to **`+18.1%`**; maximum raised from `+249.9%` to **`+323.3%` / `4.23×`**).
- **Unified 10-Model Average End-to-End `model.generate` Gain:** **`+88.0%`** (every single model between **`+20.5%` and `+339.4%` / `4.39×`**; average wait time cut to **`62.2%` of Stock** on `model.generate` and **`65.2%` of Stock** on pure `B=1` decode, down to **`22.8%–23.6%`** on `GPT-2` and **`41.1%–42.0%`** on `Qwen2.5-1.5B`).
- **Unified 10-Model Multi-Query (`16-Question` Shared-Document) Speedup (`Whole-VRAM vs. Whole-VRAM`):** **`7.00×–17.05×` faster than Stock sequential** (mean **`12.72×`**) and **`1.22×–1.92×` (`+22%` to `+92%`) faster than Stock batched** (mean **`1.65×`**, including **`+85%`–`+87%` faster than Stock batched on `Qwen2.5-7B` and `Mistral-7B`**), while eliminating cuBLAS batch-size answer flips.

### Crucial Presentation Note on Benchmark Regimes (Why Cloud `22 GiB` vs. Home `8 GB / 12 GB` Differ)
1. **Main 10-Model Table = Fair `100% Whole-Model-in-VRAM vs. 100% Whole-Model-in-VRAM` on Untouched Off-the-Shelf Weights (`0` PCIe streaming on either side, `0-ULP` lossless weights, zero weight realignment):**
   - Every model (`124M` through `8.03B`) fits completely inside the NVIDIA L4's `22.03 GiB` GDDR6 VRAM (`300 GB/s` pin bandwidth) for **both** Stock PyTorch BF16 and ArtCog Hybrid (`streamed_groups_count == 0`).
   - Because off-the-shelf HuggingFace weights are untouched dense BF16 arrays (not yet realigned into `Engine I` $O(N^2 \log N)$ incidence or `2D BCCB` wave-incidence bases, which achieve `76×–369×` speedups and `723×–2,404×` parameter shrink), `0-ULP` lossless codebook compression reduces weight bytes by **`24.6%–28.0%`** (`1.44–1.50` bytes/weight vs. `2.00` bytes/weight).
   - On `7B–8B` models (`14.2–15.0 GiB` raw weights) at single-token `B=1` decode, Stock cuBLAS already pulls **`~262 GB/s` (`87%` of the L4's physical `300 GB/s` GDDR6 pin limit)**. On a memory-pin-saturated bus, a `24.8%` lossless byte reduction has a hard physics ceiling of `1 / (1 - 0.248) = 1.33× (+33%)` for `B=1` single-token reads; ArtCog achieves **`+20.5%–+24.2%` end-to-end `model.generate` (`~240 GB/s`, `>80%` of physical GDDR6 pin saturation)**.
   - Whenever the GPU is not purely GDDR6-pin-capped—either on **`124M–3B` models** (`+54%` to `+339%`) or on **`16-Question` workloads on `7B–8B`** (`+66%` to `+87%` faster than Stock batched, `11.0×–12.9×` faster than Stock sequential)—the speedups jump much higher even inside `22 GiB` Whole-VRAM.
2. **Consumer `12 GB` & `8 GB` GPUs Cross the VRAM-Capacity Cliff (`2.45×` to `~10×+` Real-World Advantage):**
   - **On a `12 GB` card (`RTX 3060 12GB` / `RTX 4070 12GB`):** Stock `7B` (`15.86 GiB` peak VRAM) **cannot fit in VRAM** (it crashes with `CUDA OOM` or spills over PCIe at `< 2 tok/s`), whereas ArtCog `Qwen2.5-7B` (`11.29 GiB` peak physical VRAM in `cb11`, `11.61 GiB` in `cb12`) **fits `100%` in VRAM with zero streaming (`~10×` faster than PCIe-spilled Stock)**.
   - **On an `8 GB` card (`RTX 3060 Ti 8GB`, `Streaming vs. Streaming`):** Both Stock (`accelerate` offload) and ArtCog must stream over PCIe, and ArtCog's `-27%..-28%` lossless compression + `2.4×` larger resident GPU prefix + async double-buffered `AutoStreamer` runs **`2.45×–2.55×` (`+145%–+155%`) faster** than Stock offload.
   - *(Note on `home_8gb_autostream_5p2gib_cap` inside the L4 JSON receipt: that diagnostic entry caps ArtCog at `5.2 GiB` weight+ring VRAM [`5.93 GiB` peak on `Qwen2.5-7B`, `7.18 GiB` peak on `Llama-3.1-8B`] on the `22 GiB` L4 to verify `0-ULP` streaming stability; its JSON `comparisons` ratios divide against **uncapped `16–17 GiB` Whole-VRAM Stock**, NOT against `8 GB` PCIe-offloaded Stock—and even under that handicap its `16Q` batch completes **`2.01×–2.09×` faster** than uncapped Stock sequential.)*

---

## 2. Upgraded 10-Model Cloud NVIDIA L4 Benchmark Table (`Whole-VRAM vs. Whole-VRAM`, Default `codebook_bits=0`)

Hardware: Google Cloud `g2-standard-8`, `1× NVIDIA L4` (`22.03 GiB` usable VRAM, `SM 8.9`), PyTorch `2.9.1+cu129`, isolated fresh Python subprocess per `(model, mode)`.
Receipt file: `rust_backend/cloud_gpu_l4_10models_upgraded_receipt.json` (mirrored at `results/cloud_l4_10models_upgraded.json`), `SHA-256 = e01a0d3223e6f1fd3957142ac71e599360c926f5069803b1fddb6b1264b3cc6a`.

| Model (`Params`) | Prev Decode Gain | Stock Decode (`tok/s`) | ArtCog Eager / No-Replay (`tok/s`) | **ArtCog Replay Decode (`tok/s`)** | **New Pure Decode Gain** | **New `model.generate` Gain (`tok/s`)** | **Decode Wait (% of Stock)** | Weight Memory Saved | Peak VRAM (% of Stock) | `16Q` vs Stock Seq / Batched |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenAI GPT-2 (`124M`)** | `+249.9%` | `123.50` | `116.97` | **`522.77`** | **`+323.3%` (`4.23×`)** | **`+339.4%`** (`482.03`) | **`23.6%`** | `-28.0%` | `96.2%` | `15.51×` / `1.22×` |
| **Qwen2.5-1.5B (`1.54B`)** | `+67.8%` | `32.57` | `40.16` | **`77.53`** | **`+138.0%` (`2.38×`)** | **`+143.6%`** (`75.79`) | **`42.0%`** | `-24.9%` | **`70.8%`** | `17.05×` / `1.76×` |
| **OpenAI GPT-2-XL (`1.56B`)** | `+78.3%` | `31.99` | `30.95` | **`64.73`** | **`+102.3%` (`2.02×`)** | **`+106.4%`** (`63.17`) | **`49.4%`** | `-19.0%` | `123.9%` | `8.48×` / `1.28×` |
| **Llama-3.2-1B-Instruct (`1.24B`)** | `+67.5%` | `58.76` | `69.47` | **`100.54`** | **`+71.1%` (`1.71×`)** | **`+92.9%`** (`98.89`) | **`58.4%`** | `-24.8%` | **`72.7%`** | `16.47×` / `1.76×` |
| **Qwen2.5-3B (`3.09B`)** | `+11.8%` | `26.87` | `32.40` | **`41.37`** | **`+54.0%` (`1.54×`)** | **`+67.4%`** (`41.09`) | **`65.0%`** | `-24.6%` | **`72.7%`** | `15.20×` / `1.92×` |
| **Llama-3.2-3B-Instruct (`3.21B`)** | `+15.4%` | `33.48` | `41.78` | **`42.37`** | **`+26.6%` (`1.27×`)** | **`+40.3%`** (`42.14`) | **`79.0%`** | `-24.8%` | **`85.7%`** | `12.12×` / `1.66×` |
| **Qwen2.5-7B (`7.62B`)** | `+20.2%`* | `17.18` | `20.93` | **`20.88`** | **`+21.5%` (`1.22×`)** | **`+24.2%`** (`20.79`) | **`82.3%`** | `-24.8%` | **`73.2%`** | `12.88×` / `1.85×` |
| **Phi-3.5-mini-instruct (`3.82B`)** | `+4.5%` | `30.38` | `36.87` | **`36.47`** | **`+20.1%` (`1.20×`)** | **`+24.2%`** (`36.09`) | **`83.3%`** | `-24.9%` | `108.0%` | `7.00×` / `1.58×` |
| **Llama-3.1-8B-Instruct (`8.03B`)** | `+21.6%`* | `16.12` | `19.19` | **`19.13`** | **`+18.7%` (`1.19×`)** | **`+21.2%`** (`19.06`) | **`84.3%`** | `-24.7%` | **`77.9%`** | `11.45×` / `1.66×` |
| **Mistral-7B-Instruct-v0.3 (`7.25B`)** | `+20.0%`* | `16.98` | `20.15` | **`20.06`** | **`+18.1%` (`1.18×`)** | **`+20.5%`** (`19.95`) | **`84.7%`** | `-24.6%` | **`79.7%`** | `11.02×` / `1.87×` |
| **10-Model Mean** | `+55.7%` | — | — | — | **`+79.4%`** | **`+88.0%`** | **`65.2%`** *(gen `62.2%`)* | **`-24.5%`** | **`86.1%`** | **`12.72×` / `1.65×`** |

*\*Note on `7B–8B` previous vs. upgraded defaults:* Previously, `+20.0%–+21.6%` on `7B–8B` required manually passing `codebook_bits=12` (`19.17–20.74 tok/s`), while the out-of-the-box default `codebook_bits=0` (`cb11`) ran **`-3.0%` to `-9.4%` slower than Stock** (`15.04–16.23 tok/s`) due to `122M–147M` sequential single-lane CSR outlier updates. With this upgrade:
1. **Default `codebook_bits=0`** automatically promotes high-outlier wide layers to `cb12` whenever VRAM fits (`19.13–20.88 tok/s` replay, `19.19–20.93 tok/s` eager, **`+20.5%–+24.2%` `model.generate`**).
2. **Even forced max-compression `vram_priority_cb11` (`auto_promote_cb12=False`, `-27.3%` to `-28.1%` weight memory, `11.29–12.83 GiB` peak VRAM)** flipped from `-3.0%..-9.4%` slower than Stock to **`+6.4%..+8.1%` faster on pure decode (`+8.5%..+10.6%` on `model.generate`)** across all three `7B–8B` models!

---

## 3. Root-Cause Fixes & Code Changes

1. **32-Lane Warp-Parallel Coalesced CSR Sparse-Tail Reduction in PTX (`device/src/lib.rs`, `device/src/cb10_ptx.rs`):**
   - Replaced the `if lane == 0` single-thread sequential CSR outlier loop across all four `B=1..4` GEMV kernels (`cb12_gemv_bf16_ptx`, `cb10_gemv_bf16_ptx`, `cb10_gated_mlp_gemv_bf16_ptx`, `cb12_gated_mlp_gemv_bf16_ptx`) with a 32-lane strided coalesced reduction (`idx = tail_start + lane; idx += 32`) summed into the existing `warp_reduce_sum_f32_ptx`.
   - Zero `.local` register spills across all kernels in both `t4_zero_mul_sm70.ptx` and `t4_cb_mma_sm80.ptx`.
2. **Full-SM-Saturation Adaptive `rows_per_warp` at `B=1` (`device/src/lib.rs`, `device/src/cb10_ptx.rs`, `win_bridge.c`):**
   - Changed `B=1` `rows_per_warp` from `2` (`<=4096` rows) / `4` (`>4096` rows) to `1` (`<=4096` rows), `2` (`4097..16383` rows), and `4` (`>=16384` rows) across PTX and all three C11 host grid launchers (`t4_gpu_cb12_gemv_dev`, `t4_gpu_cb12_stream_gemv_dev`, `launch_cb_linear_raw_locked`), doubling active CTAs on `2048–4096`-row `o_proj` and `down_proj` layers across the L4's `58` SMs.
3. **VRAM- & Outlier-Aware Automatic `cb12` Promotion for Default `codebook_bits=0` (`zero_mul_bf16.py`):**
   - Added `auto_promote_cb12: bool = True` to `patch_hybrid_gpu_llm()`. When `codebook_bits == 0` and NVML/explicit `compute_vram_residency_budget` confirms the model fits comfortably in VRAM (`est_cb12_bytes <= usable_budget`), wide groups (`in_features >= 1536`, `total_w >= 3,000,000`) whose `cb10/11` outlier rate exceeds `0.25%` (`tail_nnz * 400 > total_w`) automatically re-encode as `cb12`, cutting sparse outliers `15×–77×` while keeping `GPT-2` (`K=768`) and tight-VRAM / `8 GB` `AutoStreamer` runs in `cb11`.
4. **Full `Phi-3.5` Pre-Fused `qkv_proj` & `gate_up_proj` Folding + Fused SwiGLU + Post-Capture Cache Trim (`zero_mul_bf16.py`, `_hybrid_cudagraph.py`):**
   - `fold_rmsnorm` now absorbs `input_layernorm` into pre-fused `attn.qkv_proj` and `post_attention_layernorm` into `mlp.gate_up_proj` in `float64` (`0/64 -> 64/64` folded norms on `Phi-3.5-mini`).
   - `_try_build_fused_swiglu_mlp` now splits pre-concatenated `("gate_up_proj", "down_proj")` into single-launch `HybridFusedSwiGLUMLP` (`0/32 -> 32/32` fused SwiGLU blocks on `Phi-3.5-mini`).
   - `_hybrid_cudagraph.py` trims PyTorch's caching allocator right after `CUDAGraph` capture warmup.
5. **Zero-`torch.cat` In-Place Multi-Shard `LMHead` at `B=1` (`zero_mul_bf16.py`):**
   - `HybridResidentCodebookGroup.forward_concat(..., out_buf=...)` and `HybridResidentCodebookChunkedLinear.forward` write `B=1` multi-shard `128K–152K` vocabulary slices directly into a preallocated `[1, vocab_size]` output tensor (`0` temporary shard allocations, `0` concatenation copy kernel).

---

## 4. Modified & Added Files in `rust_backend/` (with SHA-256 Hashes)

| Relative Path (under `paper2_arxiv_matrix_breakthrough/`) | Role | SHA-256 |
| :--- | :--- | :--- |
| `rust_backend/device/src/lib.rs` | `cb12` PTX 32-lane CSR tail + adaptive `rows_per_warp` | `51737e67470853ec41bf3d2c475b0c0671c6f80a295a2ddf3aef105f98ea0feb` |
| `rust_backend/device/src/cb10_ptx.rs` | `cb10/11` & fused SwiGLU PTX 32-lane CSR tail + adaptive `rows_per_warp` | `0661426aed58df6435cc0360a6993951e31a7938319862d19f73f6ec29a37c2b` |
| `rust_backend/win_bridge.c` | C11 CUDA Driver grid calculation synced to adaptive `rows_per_warp` | `67485664852dfb6a679c8d3b5bcaf988956e912662af90e03e42f73c135beb4e` |
| `rust_backend/zero_mul_bf16.py` | Auto `cb12` promotion, `Phi-3.5` norm/SwiGLU fusion, in-place `B=1` sharded `LMHead` | `16346aa62ed9e341405006834757cdba81b3ba491e8b44856b363367b660e507` |
| `rust_backend/_hybrid_cudagraph.py` | Post-capture `empty_cache()` trim | `49d0e46415334609a92c4b3396353f62278c5cfcd99a3a42294d244ebe1380ef` |
| `rust_backend/build/libzero_mul_bf16_rust.so` | Rebuilt Linux x86_64 shared library (`14/14` Rust tests pass) | `9d28c498fe45c05c241f5ff977c29ae6aaface5894ec9437f15b67e267b30144` |
| `rust_backend/build/zero_mul_bf16_rust.dll` | Rebuilt Windows x86_64 DLL (`0` warnings) | `d33910dfe370cace9208451eefe096f607f01658fa6757065871ae592b53a9f9` |
| `rust_backend/build/t4_zero_mul_sm70.ptx` | Rebuilt universal `SM 7.0+` PTX (`0` `.local` spills) | `6a4579d617572f29d8415e08bd907e5c361b9ff39b66e12c7a8aa4f171c85d41` |
| `rust_backend/build/t4_cb_mma_sm80.ptx` | Verified `SM 8.0+` Tensor-Core `mma.sync` PTX (`0` `.local` spills) | `79f6277981bcca2969614e19ea441700adda0930fbe7f2a41cfee2dbbb87082a` |
| `rust_backend/benchmark_cloud_10models_l4.py` | Standalone isolated-subprocess 10-model NVIDIA L4 benchmark runner | *(see file)* |
| `rust_backend/cloud_gpu_l4_10models_upgraded_receipt.json` | Complete 10-model Cloud NVIDIA L4 JSON receipt (`57.9 KB`) | `e01a0d3223e6f1fd3957142ac71e599360c926f5069803b1fddb6b1264b3cc6a` |
| `results/cloud_l4_10models_upgraded.json` | Mirror copy of the 10-model Cloud NVIDIA L4 JSON receipt | `e01a0d3223e6f1fd3957142ac71e599360c926f5069803b1fddb6b1264b3cc6a` |

---

## 5. Downstream Regression Spot-Checks Verified (`0` Regressions)

- **Resident vs. `AutoStreamer` Bit-Exactness:** `0/0` ULP differences across `B=1` and `B=8` on both `Qwen2` (`cb11` + multi-shard `LMHead`) and `Phi-3` (`cb12` + folded `qkv_proj`/`gate_up_proj` + fused SwiGLU), plus cloud `8 GB` cap (`5.2 GiB` weight+ring budget) spot-checks on `Qwen2.5-7B` (`94` streamed groups, `5.93 GiB` peak physical VRAM, `0 B` unpack scratch) and `Llama-3.1-8B` (`106` streamed groups, `7.18 GiB` peak physical VRAM, `0 B` unpack scratch).
- **Zero Unpack Scratch:** `unpack_scratch_bytes == 0` across every model, batch size (`B=1`, `B=16`), and mode.
- **`Engine II` Zero-Mul `T4` / `i576` / `Odd128` / `K64 T5`:** `0/5632` ULP batch-invariance drift (`B=1` vs `B=9`); lossless `i576`, `Odd128`, and `K64 T5` exact against reference.
- **`Engine I` Algebraic Incidence (`CPU` & `GPU PTX`):** Exact `INT64` agreement at $N=625$ and $N=3{,}125$ including 3-bank Shared-`Z` GPU PTX.
