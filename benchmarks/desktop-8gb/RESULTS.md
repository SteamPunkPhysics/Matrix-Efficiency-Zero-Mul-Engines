# 2.45× the output rate with 42.9% less peak dedicated GPU memory

On an 8 GB RTX 3060 Ti driving a busy Windows desktop, **stock Qwen2.5-7B BF16 averaged 0.92 tokens/s. Our AutoStreamer delivered 2.25 tokens/s**. Stock averaged 34.80 seconds per 32-token reply. Our engine averaged 14.22 seconds, **59.1% less waiting** after load.

Our engine generated every one of the 11 replies faster. Its peak dedicated VRAM fell from 6.08 GiB for stock to 3.47 GiB. The whole card, including the display and other applications, peaked at **7.58 GiB** during our eight-turn conversation.

**How stock ran on an 8 GB card.** The original weights occupy 14.185 GiB. PyTorch placed the model on CUDA, and Windows supplied shared system memory. Stock peaked at 9.03 GiB of shared GPU memory. Our engine actively streamed compressed weight groups from system RAM and peaked at 7.53 GiB shared. The [Windows memory counters](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/) distinguish a process’s dedicated VRAM from system memory the GPU can access.

![Whole-device GPU memory over time and output per question](desktop-results.png)

**Faster startup option.** Keeping normalization separate, our engine loaded in 15.04 seconds. In a second, lighter desktop window it finished all 11 replies in 170.41 seconds including load, against 417.25 seconds for the stock repeat. [See the separate comparison](#second-pair-with-separate-normalization).

## What held up under closer comparison

- **Every question was faster.** Individual throughput ratios ranged from 2.38× to 2.53×. All 11 starting token histories matched, including the preceding conversation for turn eight.
- **Same inputs and identical output.** On the nine replies where all 288 generated IDs matched, stock took 312.91 s and our engine took 128.06 s, a 2.44× rate advantage.
- **Every decision with equal input history.** Across all 329 such decisions, stock took 357.72 s and our engine took 146.23 s, a 2.45× rate advantage. This includes both first differences and excludes only the subsequent 23 decisions with different histories.
- **From the start of loading.** Our engine overtook stock on output token 36 (the fourth token of reply two) and stayed ahead at every subsequent output position. It saved 203.0 seconds across all 11 replies, including its longer preparation.

## What the model process used

These Windows measurements track each benchmark process. The separate forum table below includes the whole desktop.

| Memory measure | Stock | Our engine | Change |
|---|---:|---:|---:|
| Peak dedicated GPU memory | 6.076 GiB | 3.469 GiB | 42.9% less |
| Mean dedicated GPU memory after load | 5.876 GiB | 3.456 GiB | 41.2% less |
| Peak shared GPU memory | 9.029 GiB | 7.527 GiB | 16.6% less |
| Mean host working set after load | 10.275 GiB | 8.647 GiB | 15.8% less |
| Peak host working set including preparation | 12.983 GiB | 22.018 GiB | 69.6% more |

The engine spent more host RAM during preparation, then averaged less during generation. These counters overlap. Each row describes a separate measurement.

## The 8 GB forum test

NVIDIA GeForce RTX 3060 Ti, 8,192 MiB, driver 610.88, display attached and active. Windows 11 was running normal desktop apps and browser tabs throughout. Both paths completed all three prompts in one load each, then continued with the eight-turn workload.

| Measurement | Our AutoStreamer | Stock PyTorch |
|---|---:|---:|
| GPU in use immediately before loading | 3,769 MiB | 3,726 MiB |
| Highest sampled total during load | 7,582.4 MiB | 7,977.5 MiB |
| Load time including preparation | 79.07 s | 55.63 s |
| Sky · prefill / decode peaks | 7,626.7 / 7,635.6 MiB | 7,961.0 / 7,973.0 MiB |
| Haiku · prefill / decode peaks | 7,591.6 / 7,621.2 MiB | 7,834.9 / 7,888.1 MiB |
| River and road · prefill / decode peaks | 7,561.1 / 7,586.6 MiB | 7,881.4 / 7,911.6 MiB |
| Peak through the three independent prompts, including load | 7,635.6 MiB | 7,977.5 MiB |
| Peak host RAM during load, sampled working set | 22.02 GiB | 12.98 GiB |
| Completion | 96 / 96 tokens | 96 / 96 tokens |

### Token comparison

**89 of 96 output positions matched.** The first two sequences matched through all 32 tokens. The third matched through token 25. At position 26, the engine continued “Rivers flow **through**” and stock continued “Rivers flow **continuously**”. The next six positions followed different histories. These are seven different positions in a single diverging continuation.

| Exact prompt | Matching positions | Our time | Stock time |
|---|---:|---:|---:|
| Explain in two sentences why the sky is blue. | 32/32 | 14.577 s | 35.992 s |
| Write a haiku about a lighthouse in winter. | 32/32 | 14.212 s | 34.950 s |
| List three differences between a river and a road. | 25/32 | 14.186 s | 34.792 s |

The [side-by-side token file](id-comparison.csv) includes every output ID. [Our responses](engine-01/answers.json) and [stock responses](stock-01/answers.json) also include input IDs, prompts and decoded text.

## Performance under desktop load

Rates include processing the prompt and returning the first token. Each rate is total output tokens divided by total generation time. The last column divides engine throughput by stock throughput.

| Workload | Replies | Tokens | Our time | Stock time | Our tokens/s | Stock tokens/s | Rate ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent prompts | 3 | 96 | 42.97 s | 105.73 s | 2.234 | 0.908 | **2.46×** |
| Continuing session | 8 | 256 | 113.44 s | 277.10 s | 2.257 | 0.924 | **2.44×** |
| Combined | 11 | 352 | 156.41 s | 382.84 s | 2.250 | 0.919 | **2.45×** |

**Including startup**, stock finished the first 32 tokens 2.03 seconds earlier. The engine finished the second reply 18.71 seconds ahead of stock. All 11 replies took 235.5 seconds with the engine and 438.5 seconds with stock (46.3% less elapsed time).

| All 11 responses | Our AutoStreamer | Stock PyTorch |
|---|---:|---:|
| Mean time to first token | 0.476 s | 1.129 s |
| Mean time for 32 tokens | 14.22 s | 34.80 s |
| Decode only, excluding first token | 2.256 tokens/s | 0.921 tokens/s |
| Elapsed from model load through completion | 235.51 s | 438.49 s |
| Total device memory, maximum sampled | 7,765.3 MiB | 8,015.7 MiB |
| Free device memory at that sample | 426.7 MiB | 176.3 MiB |
| Where the peak occurred | turn7 decode | turn5 decode |
| When the peak occurred, from start of load | 215.28 s | 319.48 s |
| Mean total device memory after load | 7.400 GiB | 7.695 GiB |
| Peak process dedicated GPU memory | 3.469 GiB | 6.076 GiB |
| Peak process shared GPU memory | 7.527 GiB | 9.029 GiB |
| Peak process host RAM, Windows working set | 22.018 GiB | 12.983 GiB |
| Device samples during load and inference | 9,416 | 17,540 |
| Median / longest gap between samples | 24.99 / 68.36 ms | 24.99 / 38.40 ms |

Our engine chose 3.22 GiB of resident weights and transfer buffers, kept 16 groups resident and streamed 104 groups from 7.45 GiB of pinned host RAM.

### Conversation with retained context

Both paths received the same eight questions and retained their own previous answers. Input context includes the current question. Prefill and decode figures are whole-device peaks in MiB.

The first difference in the continuing session occurred on turn 8. After that point each path followed its own conversation history.

| Turn | Input tokens | Our prefill / decode | Stock prefill / decode | Our tokens/s | Stock tokens/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 7,577.8 / 7,592.3 | 7,905.7 / 7,948.7 | 2.254 | 0.938 |
| 2 | 64 | 7,567.7 / 7,573.5 | 7,906.5 / 7,951.0 | 2.250 | 0.946 |
| 3 | 113 | 7,550.8 / 7,583.1 | 7,867.1 / 7,955.8 | 2.258 | 0.946 |
| 4 | 163 | 7,577.1 / 7,573.5 | 7,896.3 / 7,978.2 | 2.265 | 0.941 |
| 5 | 210 | 7,562.9 / 7,715.7 | 7,878.0 / 8,015.7 | 2.268 | 0.912 |
| 6 | 261 | 7,616.8 / 7,679.1 | 7,756.0 / 7,881.9 | 2.251 | 0.889 |
| 7 | 314 | 7,689.9 / 7,765.3 | 7,825.5 / 7,922.2 | 2.248 | 0.910 |
| 8 | 359 | 7,486.0 / 7,489.2 | 7,909.4 / 7,954.9 | 2.259 | 0.911 |

## Checking the two different choices

Each path started each of the 11 replies from identical input IDs. Nine complete replies matched. We replayed every position up to and including each first split against the original BF16 weights with two higher-precision CPU calculations. The Transformers FP32 and independent FP64 calculations chose the same token at all 329 positions. The engine matched their top choice 323 times and stock 325 times. All 329 engine choices were among the reference’s top two.

| First split | Our choice | Stock and both references | FP64 score gap |
|---|---|---|---:|
| River and road, token 26 | through | continuously | 0.10077 |
| Turn eight, token 15 | comma | interference | 0.06267 |

The check measures agreement with the original model’s arithmetic. It does not grade the meaning of either continuation. The earlier batch-size stability demonstration uses a separate engine and model. [FP64 scores](fp64-reference.csv) · [FP32 scores](fp32-reference.csv) · [Timing checks](audit.json)

## Second pair with separate normalization

**Stock took 56.75 seconds to produce the first 32 tokens from the start of loading. Our engine took 29.32 seconds.** For all 11 replies, the engine used 59.2% less elapsed time including startup. Peak dedicated process VRAM was 43.5% lower.

We reran the desktop benchmark with the built-in option to keep RMS normalization separate instead of folding its scale into the weight matrices. We kept the first engine’s 3.22 GiB capacity for weights and staging, then repeated stock during the lighter desktop window. The original and follow-up comparisons are reported separately because background usage and file caching also changed.

| Measure | Stock repeat | Separate normalization |
|---|---:|---:|
| Before load | 2,092 MiB | 2,228 MiB |
| Load time | 20.70 s | 15.04 s |
| Three forum prompts after load | 103.99 s | 42.58 s |
| Continuing session after load | 292.55 s | 112.78 s |
| Output rate over 352 IDs | 0.888 tokens/s | 2.266 tokens/s |
| Total elapsed including load | 417.25 s | 170.41 s |
| Peak total device memory | 7.789 GiB | 6.037 GiB |
| Peak dedicated process VRAM | 6.111 GiB | 3.451 GiB |
| Peak shared GPU memory | 8.811 GiB | 7.450 GiB |
| Peak process working set | 12.731 GiB | 25.160 GiB |

Stock repeated 352 of 352 generated IDs when run again at batch one. In the follow-up pair, outputs first differed on the river prompt at token 26 and the third conversation turn at token 18. The two paths retained different context after that turn. The engine produced 2.55× the stock output rate across all 352 steps and 2.45× across the 172 decisions with identical histories.

[Tokens from all four runs](all-output-ids.csv) · [Follow-up engine responses](unfolded-01/answers.json) · [Repeated stock responses](stock-02/answers.json) · [Second pair calculations](second-pair.json)

## Evidence

Two sequential pairs on the same active desktop. Each started from the same local Qwen/Qwen2.5-7B BF16 checkpoint, batch 1, greedy decoding, 32 IDs per response. The NVIDIA monitor sampled the whole device at a 25 ms target interval. A shorter transient can fall between samples. Background demand varied naturally.

Python 3.13.1 · PyTorch 2.6.0+cu124 · CUDA 12.4 · Transformers 4.48.1 · Model revision `d149729398750b98c0af14eb82c78cfe92750796`.

[Method and commands](METHOD.md) · [Engine phases](engine-01/phases.csv) · [Stock phases](stock-01/phases.csv) · [Engine samples](engine-01/samples.csv) · [Stock samples](stock-01/samples.csv) · [Engine settings](engine-01/engine.json)

## Forum output IDs

### Explain in two sentences why the sky is blue.

**AutoStreamer**

`576, 12884, 7952, 6303, 1576, 279, 9237, 594, 16566, 1136, 10175, 39020, 304, 678, 17961, 11, 448, 6303, 3100, 1660, 36967, 803, 1091, 1008, 7987, 13, 1096, 71816, 2456, 374, 3881, 438`

**Stock PyTorch**

`576, 12884, 7952, 6303, 1576, 279, 9237, 594, 16566, 1136, 10175, 39020, 304, 678, 17961, 11, 448, 6303, 3100, 1660, 36967, 803, 1091, 1008, 7987, 13, 1096, 71816, 2456, 374, 3881, 438`

### Write a haiku about a lighthouse in winter.

**AutoStreamer**

`18901, 88, 326, 57909, 13352, 345, 16686, 287, 17727, 1526, 65904, 51740, 345, 66188, 594, 3100, 11, 264, 51302, 13, 151643, 33975, 25, 2980, 498, 912, 1045, 803, 3565, 911, 279, 326`

**Stock PyTorch**

`18901, 88, 326, 57909, 13352, 345, 16686, 287, 17727, 1526, 65904, 51740, 345, 66188, 594, 3100, 11, 264, 51302, 13, 151643, 33975, 25, 2980, 498, 912, 1045, 803, 3565, 911, 279, 326`

### List three differences between a river and a road.

**AutoStreamer**

`220, 16, 13, 362, 14796, 374, 264, 5810, 3015, 11856, 11, 1393, 264, 5636, 374, 264, 883, 26877, 17903, 13737, 624, 17, 13, 35639, 6396, 1526, 85397, 323, 646, 88, 2382, 11`

**Stock PyTorch**

`220, 16, 13, 362, 14796, 374, 264, 5810, 3015, 11856, 11, 1393, 264, 5636, 374, 264, 883, 26877, 17903, 13737, 624, 17, 13, 35639, 6396, 30878, 11, 1393, 19241, 525, 1483, 369`
