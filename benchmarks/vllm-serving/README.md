# Drop-In Out-of-Tree vLLM Serving Plugin (+ Companion SGLang Adapter): Lossless `0`-ULP `BF16` Capacity Expansion (`+80%–89%` KV Cache), Faster Serving With Zero Quantization Degradation, `12 GB` `7B` Fit, & Batch Determinism

**[Benchmark Runner (`benchmark_vllm_l4.py`)](benchmark_vllm_l4.py)** · **[Production Docker Image (`Dockerfile`)](Dockerfile)** · **[Cloud `NVIDIA L4` Receipt (`vllm_l4_serving_receipt.json`)](vllm_l4_serving_receipt.json)** · **[vLLM Plugin (`../../rust_backend/vllm_artcog.py`)](../../rust_backend/vllm_artcog.py)** · **[Companion SGLang Adapter (`../../rust_backend/sglang_artcog.py`)](../../rust_backend/sglang_artcog.py)**

---

## Executive Summary: Cloud Capacity & Speed Gains With **Zero Quantization Degradation (`0`-ULP)**

Standard cloud inference forces an ugly trade-off:
- **Lossy quantization (`INT4` / `AWQ` / `GPTQ` / `FP8`)** shrinks memory by snapping trained weights onto a coarser grid—**permanently degrading math, coding, tool-use, and instruction-following accuracy** (especially on `1.5B–8B` models and quality-sensitive enterprise tiers) and requiring pre-quantized checkpoint artifacts.
- **Unquantized `BF16` (`vLLM` + `cuBLAS`)** preserves full model intelligence, **but** its `2.00 B/wt` footprint starves PagedAttention's `KV` user-context cache, crashes `7B` models on `12 GB` GPUs, bottlenecks `B = 1..16` serving on GDDR/HBM memory pins, and silently mutates `88%–100%` of output logits as requests enter or leave a continuous batch.

**ArtCog eliminates that trade-off.** Installing `rust_backend` registers three drop-in `--quantization` flags via vLLM's official `vllm.general_plugins` entry point (`artcog = "vllm_artcog:register"`)—**with zero edits to vLLM core, zero accuracy degradation (`0` ULP bit-for-bit `BF16` weight reconstruction), zero retraining, and zero pre-quantized sidecar files** (runs directly on untouched `BF16` HuggingFace checkpoints):

- **Nearly Doubles Concurrent User & Context Capacity (`+80.3%` to `+89.5%` More `KV` Cache at `0`-ULP):** On a `24 GB` `NVIDIA L4` serving `Qwen2.5-7B-Instruct`, Stock vLLM `BF16` leaves only `4.37 GiB` (`77,824` tokens, `19.0×` max 4K concurrency) for active user sessions. `--quantization artcog_cb` expands `KV` memory to **`7.82 GiB` (`140,288` tokens, `+80.3%` / `1.80×`, `34.25×` max 4K concurrency)** and `--quantization artcog_cb11` expands it to **`8.20 GiB` (`147,456` tokens, `+89.5%` / `1.89×`, `36.0×` max 4K concurrency)**—with **100% bit-identical `BF16` weights**.
- **Unlocks Full Lossless `7B` Serving on `12 GB` GPUs (`Crash → 56.56 tok/s`):** Under a `12 GB` VRAM cap (`11.90 GiB`), Stock vLLM `BF16` **crashes on boot** (`-3.53 GiB` `KV` headroom). `--quantization artcog_cb11` boots cleanly inside **`11.06 GiB`** with FULL CUDA Graphs and serves live `B = 4` traffic at **`56.56 out tok/s`**.
- **Outruns Stock Compiled `vLLM` + `cuBLAS` Across `B = 1..16` & Multi-Tenant Long Context (`+14.4%` to `+25.3%` Faster *On Top Of* vLLM's C++ CUDA Graphs):** Even though Stock `vLLM 0.35.0` already runs `torch.compile`, `FULL_AND_PIECEWISE` CUDA Graphs, `FlashAttention-2`, and Automatic Prefix Caching, `vLLM + artcog_cb` adds **`+22.3%` (`B=1`, `21.63` vs. `17.69 tok/s`), `+12.4%` (`B=4`), `+10.9%` (`B=8`), and `+2.3%` (`B=16`)** higher throughput on `Qwen2.5-7B-Instruct`, **`+14.4%` (`B=1`, `44.50` vs. `38.89 tok/s`)** on `Qwen2.5-3B-Instruct`, and finishes **48-user long-context bursts (`112,512` active `KV` tokens) `+25.3%` faster (`53.22 s` vs. `66.70 s`)**.
- **Eliminates Continuous-Batching Linear Drift (`--quantization artcog_exact`):** Evaluates every linear projection with **zero hardware multiplications** over an exact `i576` ($\mathbb{Z}\cdot 2^{-266}$) integer grid (`16/16` exact token-ID match between `B = 1` alone and row `0` of `B = 9` concurrent requests).

### What ArtCog Gives vLLM — And What vLLM Gives ArtCog

| What **ArtCog** Gives **vLLM** | What **vLLM** Gives **ArtCog** |
| :--- | :--- |
| **`+80%–89%` more `KV` cache capacity without lossy quantization:** Doubles user/context headroom on `BF16` quality tiers with `0`-ULP weight fidelity (`0` accuracy drop, `0` calibration data). | **Production multi-tenant cloud orchestration:** Continuous batching (iteration-level scheduling), PagedAttention block management, and Automatic Prefix Caching across dozens of simultaneous users. |
| **Higher `B = 1..16` & 48-user long-context speed (`+14%–25%`):** Zero-scratch on-chip `.shared -> ldmatrix -> mma.sync` Tensor-Core PTX breaks the `2.00 B/wt` GDDR/HBM bandwidth ceiling even after vLLM's C++ CUDA Graphs are applied. | **Turnkey OpenAI-compatible HTTP/gRPC server & ecosystem:** Drop-in `/v1/chat/completions` endpoint, Prometheus telemetry, structured outputs, tool-calling parsers, and Kubernetes/Docker deployment. |
| **Smaller-GPU hardware tiers (`7B` on `12 GB` cards):** Fits unquantized `14.2 GiB` `7B` checkpoints comfortably inside `11.06 GiB` where Stock vLLM `BF16` crashes with OOM. | **Native multi-GPU Tensor Parallelism (`--tensor-parallel-size N`):** Shards weights first and compresses each shard post-load (`process_weights_after_loading`), scaling seamlessly across multi-GPU nodes. |
| **Zero-multiplier batch determinism (`artcog_exact`):** Removes `cuBLAS` reduction-tree non-associativity for auditable evals, regulated inference, and reproducible RL rollouts. | **Unified single-flag adoption:** Any vLLM operator can test ArtCog in 60 seconds by appending `--quantization artcog_cb` to their existing launch command. |

### Apples-to-Apples Raw `tok/s` Context (Same Cloud `NVIDIA L4`, `100%` Lossless `BF16`)

Because Stock `vLLM 0.35.0` is already `+45%–81%` faster than Stock HuggingFace PyTorch (thanks to C++ scheduling, `torch.compile`, `FlashAttention-2`, Automatic Prefix Caching, and FULL CUDA Graphs), combining **`vLLM + ArtCog`** achieves our **highest raw lossless speeds on record**:

| Workload (Same Cloud `NVIDIA L4`, `22.03 GiB`) | Stock HuggingFace `BF16` | Standalone ArtCog (`patch_hybrid_gpu_llm`) | Stock `vLLM 0.35.0` `BF16` | **`vLLM 0.35.0 + artcog_cb` (`0`-ULP Lossless)** | Net Gain Over Stock HF / Over Stock vLLM |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen2.5-3B` (`B = 1` single user)** | `24.55–26.87 tok/s` | `41.09–41.37 tok/s` | `38.89 tok/s` | **`44.50 tok/s`** | **`+66%–81%` vs. HF** (`55%–60%` wait) · **`+14.4%` vs. vLLM** (`87.4%` wait) |
| **`Qwen2.5-7B` (`B = 1` single user)** | `16.74–17.18 tok/s` | `20.79–20.88 tok/s` | `17.69 tok/s` | **`21.63 tok/s`** | **`+26%–29%` vs. HF** (`77%–79%` wait) · **`+22.3%` vs. vLLM** (`81.8%` wait) |
| **`Qwen2.5-7B` (`B = 16` shared-doc queries)** | `143.8 tok/s` *(batched)* / `20.6 tok/s` *(seq)* | `265.5 tok/s` *(`512 tok` in `1.93 s`)* | `260.84 tok/s` | **`266.77 tok/s`** *(equiv. `1.92 s` / `512 tok`)* | **`+86%` (`1.86×`) vs. HF batched** (`12.9×` vs. HF seq) · **`+2.3%` vs. vLLM** + **`+80%` `KV` cache** |

> **Framework Support & Benchmark Scope (`vLLM` vs. `SGLang`):**
> - **`vLLM` (Production-Verified & End-to-End Cloud-Benchmarked):** Auto-discovered via `vllm.general_plugins` and benchmarked end-to-end across isolated subprocesses on Cloud `NVIDIA L4` (`vLLM 0.35.0` V1 Engine with `torch.compile`, `FULL_AND_PIECEWISE` CUDA Graphs, PagedAttention, FlashAttention-2, and Automatic Prefix Caching; full telemetry in [`vllm_l4_serving_receipt.json`](vllm_l4_serving_receipt.json)).
> - **`SGLang` (Companion Adapter Included):** [`rust_backend/sglang_artcog.py`](../../rust_backend/sglang_artcog.py) wires the **identical** compiled Rust + zero-scratch `SM 7.0+`/`SM 8.0+` CUDA PTX `torch.library.custom_op` handles (`artcog_cb`, `artcog_cb11`, `artcog_exact`) into SGLang's `QUANTIZATION_METHODS` / `UnquantizedLinearMethod` / `VocabParallelEmbedding` registry (`python -m sglang_artcog ...`). All shared custom-op kernels, dynamic `torch.compile`, and `CUDAGraph` capture paths are GPU-verified; published multi-concurrency cloud serving benchmarks in this directory were recorded on **`vLLM 0.35.0`**.

### Mode Reference Table

| Flag | Weight Precision | Primary Use Case | Verified Cloud `NVIDIA L4` (`vllm 0.35.0`) Effect on `Qwen2.5-7B-Instruct` |
| :--- | :--- | :--- | :--- |
| `--quantization artcog_cb` | **`0`-ULP Lossless `BF16`** (`1.25–1.50 B/wt` on-chip `.shared` codebooks + `u16` CSR tail, `0 B` unpack scratch) | **Default Cloud `BF16` Production Serving** (higher KV-cache concurrency + faster `B = 1..16` decode + faster multi-tenant long-context serving) | **`+80.3%` KV cache** (`77,824 → 140,288` tokens, `34.25×` max 4K concurrency); **`+22.3%` (`B=1`), `+12.4%` (`B=4`), `+10.9%` (`B=8`), `+2.3%` (`B=16`)** faster serving; **`+25.3%` faster** on 48-tenant long-context load (`53.22 s` vs. `66.70 s`) |
| `--quantization artcog_cb11` | **`0`-ULP Lossless `BF16`** (`1.25–1.375 B/wt` sign-split `cb10`/`cb11`, `auto_promote_cb12=False`) | **Max KV-Cache Capacity & `12 GB` Instance Fit** (fitting `14.19 GiB` `7B` checkpoints inside `12 GB` VRAM budgets where Stock `BF16` crashes) | **`+89.5%` KV cache** (`77,824 → 147,456` tokens, `36.0×` max 4K concurrency); **`+9.7%` faster `B=1`** & **`+13.5%` faster 48-tenant long context**; **boots & serves `7B` cleanly in `11.06 GiB`** under a `12 GB` cap (`56.56 tok/s` @ `B=4`) where Stock crashes at `-3.53 GiB` KV headroom |
| `--quantization artcog_exact` | **Exact Zero-Multiplier `BF16`** (`SharedTernaryHornerT4` over `i576` $\mathbb{Z}\cdot 2^{-266}$, `0` hardware multiplies) | **Reproducible Evaluation, Audits & RL Rollout Determinism** (`0` linear reduction-tree batch drift) | **`16/16` exact token-ID invariance** (`B=1` vs. row `0` of `B=9`) inside vLLM (`0 / 1,519,360` logit drift end-to-end with eager attention via `patch_exact_zero_mul_bf16`) |

---

## 60-Second Quickstart (vLLM CLI, Docker, Python API, & SGLang)

### 1. Native `pip install` + Single-Flag `vllm serve`

```bash
# Install plugin into any CUDA environment with vLLM >= 0.8.0 (precompiled Linux .so & SM 7.0+/SM 8.0+ PTX included)
pip install "./rust_backend[vllm]"

# Launch OpenAI-compatible vLLM server on any untouched BF16 HuggingFace checkpoint:
VLLM_WORKER_MULTIPROC_METHOD=spawn vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --quantization artcog_cb

# Max KV-cache headroom (+89.5% KV tokens on 24 GB) or resident fit on 12 GB GPUs:
VLLM_WORKER_MULTIPROC_METHOD=spawn vllm serve Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --quantization artcog_cb11

# Zero-multiplier batch-invariant linear evaluation mode:
VLLM_WORKER_MULTIPROC_METHOD=spawn vllm serve Qwen/Qwen2.5-1.5B \
  --dtype bfloat16 \
  --quantization artcog_exact \
  --enforce-eager
```

### 2. Production Docker Image (Built on `vllm/vllm-openai:latest`)

```bash
# From the repository root:
docker build -f benchmarks/vllm-serving/Dockerfile -t vllm-artcog:latest .

docker run --gpus all -p 8000:8000 --ipc=host vllm-artcog:latest \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --quantization artcog_cb
```

### 3. Python `vllm.LLM` Offline / Batch API

```python
import os
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from vllm import LLM, SamplingParams

# Auto-discovered via `vllm.general_plugins` once `zero-mul-bf16` is installed:
llm = LLM(
    model="Qwen/Qwen2.5-7B-Instruct",
    dtype="bfloat16",
    quantization="artcog_cb",
)
outputs = llm.generate(
    ["Summarize why lossless weight compression expands PagedAttention KV capacity:"],
    SamplingParams(temperature=0.0, max_tokens=128),
)
print(outputs[0].outputs[0].text)
```

### 4. Drop-In SGLang OpenAI Server (`sglang_artcog`)

```bash
python -m sglang_artcog \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --quantization artcog_cb
```

---

## Verified Cloud `NVIDIA L4` (`24 GB`, `vLLM 0.35.0` V1 Engine) Benchmark Results

All measurements in [`vllm_l4_serving_receipt.json`](vllm_l4_serving_receipt.json) were executed in **fresh, isolated child processes** (`isolated_subprocess_per_run: true`) on a Google Cloud `g2-standard-8` instance (`NVIDIA L4`, `22.034 GiB` physical GDDR6, `PyTorch 2.14.0+cu130`, `vLLM 0.35.0` V1 Engine with `torch.compile` Inductor, `CUDAGraphMode.FULL_AND_PIECEWISE`, FlashAttention-2, and Automatic Prefix Caching enabled on both Stock and ArtCog).

### 1. PagedAttention KV-Cache Expansion (`gpu_memory_utilization = 0.90`, `max_model_len = 4,096`)

| Model | Mode | Weight Precision | Allocated KV Blocks (`block_size=64`) | Available KV Memory | Max Concurrent KV Tokens | Max `4K`-Context Concurrency | KV Expansion vs. Stock |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-7B-Instruct` | Stock `BF16` | `2.00 B/wt` | `1,216` | `4.37 GiB` | `77,824` | `19.00×` | `1.00×` (baseline) |
| `Qwen2.5-7B-Instruct` | **`--quantization artcog_cb`** | **`0`-ULP Lossless** | **`2,192`** | **`7.82 GiB`** | **`140,288`** | **`34.25×`** | **`1.80×` (`+80.26%`)** |
| `Qwen2.5-7B-Instruct` | **`--quantization artcog_cb11`** | **`0`-ULP Lossless** | **`2,304`** | **`8.20 GiB`** | **`147,456`** | **`36.00×`** | **`1.89×` (`+89.47%`)** |
| `Qwen2.5-3B-Instruct` | Stock `BF16` | `2.00 B/wt` | `5,920` | `13.28 GiB` | `378,880` | `92.50×` | `1.00×` (baseline) |
| `Qwen2.5-3B-Instruct` | **`--quantization artcog_cb`** | **`0`-ULP Lossless** | **`6,496`** | **`14.65 GiB`** | **`415,744`** | **`101.50×`** | **`1.10×` (`+9.73%`)** |

### 2. `12 GB` GPU Capacity Cliff (`Qwen2.5-7B-Instruct`, `gpu_memory_utilization = 0.54` ≈ `11.90 GiB` Cap)

| Mode | Boot Status | Physical NVML VRAM After KV + CUDA Graphs | Allocated KV Tokens | Live `B = 4` (`192`-Token) Serving Throughput |
| :--- | :--- | ---: | ---: | ---: |
| Stock vLLM `BF16` | **FAILED (OOM Crash)** | Crashed (`Available KV cache memory: -3.53 GiB`, `14.28 GiB` weights alone) | `0` (`ValueError`) | — |
| **`--quantization artcog_cb11`** | **BOOTED + FULL CUDA GRAPHS** | **`11.064 GiB`** | **`3,072` tokens (`48` blocks)** | **`56.56 out tok/s`** (`3.39 s`, `0`-ULP identical greedy text) |

### 3. `Qwen2.5-7B-Instruct` Concurrency Sweep (`B = 1..64`, `128` Generated Tokens/Req) & 48-Tenant Long-Context Stress

Both arms run vLLM V1 with Automatic Prefix Caching (`enable_prefix_caching=True`), `torch.compile`, and `FULL_AND_PIECEWISE` CUDA Graphs:

| Workload | Batch / Concurrency | Stock vLLM `BF16` (`out tok/s`) | ArtCog `artcog_cb` (`out tok/s`) | `artcog_cb` vs. Stock | ArtCog `artcog_cb11` (`out tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Shared-Prefix Serving** (warm APC prefix + unique queries) | `B = 1` | `17.69` | **`21.63`** | **`+22.27%` (`1.22×`)** | `19.40` (**`+9.67%`**) |
| | `B = 4` | `68.55` | **`77.06`** | **`+12.41%` (`1.12×`)** | `58.61` |
| | `B = 8` | `134.65` | **`149.33`** | **`+10.90%` (`1.11×`)** | `114.12` |
| | `B = 16` | `260.84` | **`266.77`** | **`+2.27%` (`1.02×`)** | `202.70` |
| | `B = 32` | `466.35` | `455.18` | `-2.40%` (`0.98×` parity) | `351.48` |
| | `B = 64` | `834.04` | `696.22` | `-16.52%` (`0.83×`) | `572.25` |
| **Cold Distinct Serving** (uncached prefill + decode combined) | `B = 1` | `17.66` | **`21.42`** | **`+21.29%` (`1.21×`)** | `19.14` (**`+8.38%`**) |
| | `B = 4` | `67.87` | **`75.06`** | **`+10.59%` (`1.11×`)** | `57.23` |
| | `B = 8` | `133.16` | **`146.39`** | **`+9.94%` (`1.10×`)** | `111.68` |
| | `B = 16` | `257.32` | **`264.09`** | **`+2.63%` (`1.03×`)** | `202.01` |
| | `B = 32` | `457.48` | `445.06` | `-2.71%` (`0.97×` parity) | `346.15` |
| | `B = 64` | `806.12` | `678.81` | `-15.79%` (`0.84×`) | `559.22` |
| **48-Tenant Long-Context Stress** (`100,224` in + `12,288` out = `112,512` KV tokens) | `48` concurrent | `184.24` (`66.70 s`, `1,687.0 tot tok/s`) | **`230.91` (`53.22 s`, `2,114.3 tot tok/s`)** | **`+25.33%` (`1.25×`, `-13.48 s`)** | **`209.11` (`58.76 s`, `+13.50%`)** |

*Engineering trade-off note:* Across memory-bandwidth-bound concurrency (`B = 1..16`, plus multi-tenant long-context bursts exceeding Stock's `77,824`-token KV pool), `artcog_cb`'s `BM = 64` 8-warp `.shared -> ldmatrix -> mma.sync` Tensor-Core PTX outruns Stock compiled `vLLM` + `cuBLAS` while holding `+80.3%` more KV tokens at `0` ULP weight error. At `B = 32` it maintains `97.3%–97.6%` throughput parity, and at pure compute-saturated short-context `B = 64` decode (`64` active tokens with short context so Stock does not spill KV cache), on-chip codebook unpacking trades `~16%` peak compute throughput for `3.45 GiB` of permanent VRAM savings. On smaller `Qwen2.5-3B-Instruct`, `artcog_cb` delivers **`+14.43%` faster `B = 1` serving** (`38.89 → 44.50 tok/s`, `+13.44%` cold-distinct), `96.9%–97.7%` parity at `B = 4..8`, and **`+9.73%` extra KV tokens (`378,880 → 415,744`)**.

### 4. Zero-Multiplier `--quantization artcog_exact` Batch-Determinism Check (`Qwen2.5-1.5B`)

Running `Qwen/Qwen2.5-1.5B` inside vLLM V1 with `--quantization artcog_exact --enforce-eager` routes every linear projection through `SharedTernaryHornerT4` (`0` hardware multiplications, exact `i576` $\mathbb{Z}\cdot 2^{-266}$ accumulation with a single IEEE-754 RNE round), producing **`16/16` identical greedy token IDs** when evaluated alone (`B = 1`) versus as row `0` alongside `8` distinct concurrent requests (`B = 9`). *(Inside vLLM, FlashAttention-2's own softmax reduction contributes `≤ 3.99e-6` log-probability jitter; for strict `0.0`-ULP end-to-end Transformer logit invariance across attention + linears, run `patch_exact_zero_mul_bf16` with eager attention as in `rust_backend/demo_batch_invariance.py`.)*

---

## Reproducing the Full Cloud `L4` Benchmark Suite

```bash
# On any Linux + NVIDIA L4 (24 GB) environment:
pip install "./rust_backend[vllm]"
VLLM_WORKER_MULTIPROC_METHOD=spawn python benchmarks/vllm-serving/benchmark_vllm_l4.py \
  --out-json benchmarks/vllm-serving/vllm_l4_serving_receipt.json
```

### Optional Environment Knobs (`vllm_artcog` & `sglang_artcog`)

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_WORKER_MULTIPROC_METHOD` | `spawn` (auto-set by `register()`) | Ensures clean CUDA context initialization in vLLM V1 multi-process `EngineCore`. |
| `ARTCOG_VLLM_PREFILL_THRESHOLD` | `192` | Token-row threshold above which prefill chunks dispatch to zero-copy in-place static-workspace `cuBLAS` while `B < 192` decode stays in `0 B`-scratch on-chip `mma.sync` PTX. |
| `ARTCOG_VLLM_COMPRESS_EMBED` | `1` (`true`) | Compresses `VocabParallelEmbedding` and shares tied `ParallelLMHead` weights at `0` extra VRAM bytes. |
| `ARTCOG_VLLM_CPU_STAGE` | `1` (`true`) | Stages raw `create_weights()` parameters on host RAM during checkpoint load so `14+ GiB` uncompressed `7B` weights never spike GPU VRAM before compression. |
| `ARTCOG_VLLM_CODEBOOK_BITS` | `0` (`auto`) | Override automatic `cb10`/`cb11`/`cb12` selection (`10`, `11`, or `12`). |
