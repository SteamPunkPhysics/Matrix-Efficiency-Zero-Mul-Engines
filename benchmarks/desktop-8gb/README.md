# Real-World 8 GB Consumer Desktop Benchmark: Full `BF16` `Qwen2.5-7B` on an Active Windows 11 RTX 3060 Ti

**[Full Results & Token-by-Token Analysis (`RESULTS.md`)](RESULTS.md)** · **[Methodology & Reproduction (`METHOD.md`)](METHOD.md)** · **[4-Page PDF Brief (`Qwen-7B-desktop-benchmark.pdf`)](Qwen-7B-desktop-benchmark.pdf)**

![Whole-device GPU memory over time and output per question](desktop-results.png)

## Why This Benchmark Matters

Cloud GPU benchmarks run on clean, dedicated cards with zero display servers or desktop apps. Home users run 8 GB consumer GPUs (`NVIDIA GeForce RTX 3060 Ti`, `8,192 MiB`) while **Windows 11, an active monitor, browser tabs, and desktop apps are already consuming `2.09–3.77 GiB` of physical VRAM** before the model even loads:

1. **Adaptive NVML Physical-VRAM Flexing (`0` Config Tuning):** Whereas our clean-card Cloud `L4` 8 GB-cap run used `5.92 GiB` peak physical VRAM, on a busy Windows 11 desktop with **`3,769 MiB` (`3.68 GiB`) of VRAM already occupied by desktop apps**, `_hybrid_autostreamer.py` automatically sensed free physical WDDM VRAM via NVML, flexed its resident weight + double-buffered pinned-DMA staging budget down to **`3.22 GiB` (`3.45–3.47 GiB` peak process dedicated VRAM — `42.9%–43.5%` less than Stock's `6.08–6.11 GiB`)**, kept whole-card VRAM safely below the 8 GB ceiling (`7.58–7.77 GiB` peak vs. Stock pushing the card to `7.98–8.02 GiB` and spilling heavily into WDDM shared memory), and beat Stock on **every single one of all 11 replies (`2.38x–2.53x` faster)**.
2. **2.45×–2.55× Higher Throughput (`59.1%–59.2%` Less Waiting):**
   - **Primary Busy-Desktop Pair (`fold_rmsnorm=True`, `3.68 GiB` pre-load desktop VRAM):** Stock averaged `0.92 tok/s` (`34.80 s` per 32-token reply); our engine delivered **`2.25 tok/s` (`14.22 s` per reply — `2.45x` faster, `59.1%` less generation wait)** and finished all 11 replies (3 independent prompts + 8-turn multi-turn session) in **`235.5 s` vs. `438.5 s` including load (`-46.3%` total wall time)**.
   - **Fast-Startup Separate-Normalization Pair (`fold_rmsnorm=False`, `2.18 GiB` pre-load desktop VRAM):** Keeping `RMSNorm` separate cut model load + preparation time to **`15.04 s` (faster than Stock's `20.70 s` load!)**, delivered **`2.27 tok/s` vs. `0.89 tok/s` (`2.55x` throughput)**, used **`43.5%` less peak dedicated VRAM (`3.45 GiB` vs. `6.11 GiB`)**, and finished the entire 11-reply session **from cold load to final token in `170.41 s` vs. `417.25 s` (`59.2%` less total wall-clock time)**.

## Quick Offline Audit & Live Reproduction

```powershell
# 1. Re-verify all 4 archived runs (engine-01, stock-01, unfolded-01, stock-02) from raw 25 ms NVML logs (no GPU required):
python benchmarks/desktop-8gb/audit.py
python benchmarks/desktop-8gb/secondary.py

# 2. Run a fresh side-by-side benchmark on your own Windows NVIDIA GPU (install `pip install "./rust_backend[hf]" psutil` first):
cd benchmarks/desktop-8gb
python -B bench.py engine my-engine
python -B bench.py stock my-stock
python -B analyze.py my-engine my-stock
```
