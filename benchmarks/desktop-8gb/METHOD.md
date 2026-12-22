# Qwen2.5-7B on a working Windows desktop

## Workload

The input is the full **Qwen/Qwen2.5-7B base model** at revision `d149729398750b98c0af14eb82c78cfe92750796`. Both processes read the same four local BF16 safetensors shards. The unique parameters total 15,231,233,024 bytes (14.185 GiB). Both use batch 1, SDPA attention, the key/value cache, and greedy argmax over the final position. Every response continues for exactly 32 token IDs, including any end-of-text token and tokens after it. This fixed-length workload measures performance and token agreement. Some replies end in mid-sentence.

1. The three forum questions are passed as raw text with no chat template, no added special tokens, and a fresh cache every time. No warm-up runs precede the questions.
2. The next eight questions start a fresh session, then keep the entire session in the key/value cache. Each turn adds a question and an answer prefix. The previous turn's last generated token goes into the next forward pass because that token has not yet been processed. The runner checks the cached length on every turn. Each path retains its own generated text, so identical later questions may have different histories. The session ends at 391 tokens including the final response.

## Engine and stock

The engine ran first. The Python sources match the [hybrid benchmark backend](https://github.com/SteamPunkPhysics/Matrix-Efficiency-Zero-Mul-Engines/tree/5294f8e97429c9ba7b75d12adaec2e70abdfe832/rust_backend). [Backend hashes](backend-files.csv) include the local DLL and PTX. This test uses `patch_hybrid_gpu_llm`, with `codebook_bits=0`, RMSNorm folding, fused projections, compressed embeddings and head, and `max_vram_bytes=None`. The streamer chooses the weight and staging budget from free physical VRAM at initialization, reserving 640 MiB for activations and cache. It keeps compressed weights on the card and streams the remaining groups from pinned system RAM. This uses the full BF16 checkpoint. Folding can affect BF16 rounding, so exact output agreement is measured directly.

Stock runs in a new process after the engine process has exited. It uses Hugging Face PyTorch with `.to('cuda:0')` and Windows' existing driver settings. Neither process uses an explicit Hugging Face CPU device map. Windows can back GPU allocations with system RAM. The two paths run sequentially on the same active desktop, with ordinary apps still in use. Their background workloads can differ. One run per path gives an observation under those conditions.

## Memory and time

* A separate process polls NVIDIA's NVML device 0 total used memory every 25 ms, beginning before model load. This includes all desktop apps and the display. The pre-load baseline is a separate `nvidia-smi` reading immediately before model loading, recorded in the baseline event. The earlier observer startup reading appears in metadata. The reported maximum takes the highest raw sample between the load marker and completion. A briefer transient between samples could be missed. No baseline subtraction or smoothing enters the maximum.
* The Windows GPU Process Memory counters identify worker PID dedicated and shared usage. Mapped pinned RAM can contribute to shared usage. Process peak RAM is the Windows peak working set, also recorded with the OS high-water counter. The process commit counter measures a different quantity. These numbers overlap, so adding them would double-count memory.
* On the same monotonic clock, load starts just before mapping the model and ends after CUDA synchronization. It includes engine preprocessing or stock transfer. Python imports, offline tokenizer preparation and observer startup are excluded. Prefill runs through selection of output token 1. Decode covers tokens 2–32. Every step synchronizes to associate a completion time with each output ID.
* Generation throughput divides all output tokens by summed generation seconds, including prefill. Pure decode divides 31 steps per reply by the summed decode seconds. The wall-clock rate additionally includes short gaps between questions. Both exclude model load. The full session time from the beginning of model load is recorded separately. There are no synthetic pauses.

## Reproduction

The recorded machine ran Windows 11 build 26300, NVIDIA driver 610.88, Python 3.13.1, PyTorch 2.6.0+cu124, CUDA runtime 12.4, Transformers 4.48.1 and psutil 7.2.2. From this directory (`benchmarks/desktop-8gb/`), `bench.py` automatically resolves the repository's `../../rust_backend` package (or an installed `zero_mul_bf16` wheel, overridable via `ZERO_MUL_BACKEND_DIR`), locates `Qwen/Qwen2.5-7B` (`d149729398750b98c0af14eb82c78cfe92750796`) in the local Hugging Face cache (downloading it automatically on first run unless `--offline` is passed, or overridable via `QWEN_7B_SNAPSHOT_DIR`), and samples CUDA device 0 via Windows GPU performance counters, NVML and `nvidia-smi`. Matplotlib 3.10.8 renders the optional chart. Each new run needs an unused output directory name.

Run from this directory, one command at a time.

```powershell
python -B bench.py engine new-engine
python -B bench.py stock new-stock
python -B analyze.py new-engine new-stock
```

For the archived pair, the following commands recalculate the derived metrics and plots from the measurements without loading the model.

```powershell
python -B analyze.py engine-01 stock-01
python -B compare.py engine-01 stock-01
python -B audit.py
python -B figure.py engine-01 stock-01
```

In each run folder, `events.jsonl` records prompts, forward-pass timing, output IDs and completion status. `samples.csv` uses monotonic nanoseconds in column `t` and bytes for memory. `phases.csv` reports per-phase peaks in MiB. `tokens.csv` has each token's latency and completion time relative to load. `responses.csv` reports throughput and context lengths. `answers.json` retains exact prompts, token arrays and text. `exit.json` records the model worker's exit code. After the first worker had exited successfully, its monitor hit a Windows character encoding error while echoing a saved progress bar to the terminal. The log, completion event and measurements were already on disk. The monitor now replaces non-ASCII characters in that final terminal echo.

## Fairness checks

The primary pair started 43 MiB apart in total device use, with less available for the engine. Each prompt in this pair began with the same token history. The first seven conversation turns matched through all 224 generated IDs. Each timed call used the same last-position logits, cache, token selection and synchronization. Both used SDPA. The streamer automatically disables CUDA graph replay when it has to stream. PyTorch's allocator cannot see all native backend memory, so process comparisons use Windows counters on both sides. During generation, the dedicated and local GPU memory counters reported identical peaks for each path. Their sample means differed by less than 0.1 MiB. Windows tracks GPU-accessible system RAM separately from dedicated VRAM, as described in [Microsoft's account of GPU memory reporting](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/).

For the primary pair, `audit.py` compares three sets of decisions. The full session contains 352 per path. Nine whole replies have identical input and output IDs. The 329 shared-history decisions include the first unequal choice on each diverging reply. All later tokens in those replies have different prior IDs, so these 23 steps are excluded only from the equal-history calculation. The two reduced sets are sensitivity checks. The headline uses all 352 outputs per path.

The original engine went first, followed by stock. Mapping the local checkpoint took 2.58 s and 1.19 s respectively. File caching may benefit the later run. The elapsed-time comparison retains these observed costs. The throughput comparison times generation after loading. Performance here measures single-user, greedy output under each observed Windows memory regime.

## Numerical reference

The [CPU replay](reference.py) reconstructs the 329 common input histories from archived prompt and generated token IDs, preserving the three independent prompts and the separate multistep session. Both references start with the unmodified BF16 weights. One runs Transformers' original Qwen2 modules in FP32 with a block-diagonal causal mask and independent positions. The other applies Qwen2 in FP64 directly to the safetensors weights, with separate attention for each sequence, grouped key/value heads, rotary positions, full RMS normalization, SwiGLU and all 152,064 output scores. Every tensor in the checkpoint index is consumed.

Both references agreed on the best ID at every common history. The largest absolute difference between their top scores was below 0.000071. Their closest FP64 winner and runner-up were 0.02126 apart. This audit checks numerical agreement at the supplied histories. It cannot establish which answer a person would prefer. CPU replay is excluded from all GPU measurements.

```powershell
python -B reference.py fp64
python -B reference.py fp32
python -B verify.py engine-01 stock-01
```

## Follow-up run and deliverables

The second comparison uses the same executable and 11 questions in a different period of desktop activity. The engine ran first in both pairs. To check the cost and numerical consequences of folding layer normalization scales into projection weights, the second engine run set `fold_rmsnorm=False`. All the original fused projections, BF16 codebooks and the automatic streamer remained active. The script passed the same 3,462,377,472-byte budget originally chosen by the engine as an explicit ceiling. The stock command and settings stayed the same. There was no driver settings change, application shutdown, paid compute or quantization step.

The observed load and output comparisons within each pair include natural variability in background activity. The second run of the engine also had a warmer checkpoint and different weights after preprocessing. Differences between the two engine runs cannot be attributed solely to this setting.

To run this variant from the archived budget, use fresh output directory names.

```powershell
python -B bench.py unfolded new-unfolded
python -B bench.py stock new-repeat
python -B analyze.py new-unfolded new-repeat
```

To check the archived second pair and rebuild the summary, run after the primary calculations above.

```powershell
python -B analyze.py unfolded-01 stock-02
python -B verify.py unfolded-01 stock-02
python -B secondary.py
python -B report.py
python -B brief.py
```

The report scripts refer to the four archived directory names and include prose specific to these measurements. `brief.py` uses ReportLab 4.4.9, pypdf 6.21.4 and Windows Segoe UI and Consolas. The separate CSV of all output IDs labels whether the second pair has identical prior histories at each step. That flag resets for each independent prompt and the first turn of the new session. It stays false after a continuing session diverges.
