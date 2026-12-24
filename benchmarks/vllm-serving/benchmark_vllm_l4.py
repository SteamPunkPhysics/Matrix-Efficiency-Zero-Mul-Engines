#!/usr/bin/env python3
"""Reproducible Isolated-Subprocess vLLM Cloud Serving Benchmark (`benchmark_vllm_l4.py`).

Compares **Stock vLLM `BF16`** (`cuBLAS` + PagedAttention + Automatic Prefix Caching + vLLM CUDA Graphs)
directly against **vLLM + `--quantization artcog_cb` / `artcog_cb11` / `artcog_exact`** on untouched
HuggingFace checkpoints (`0` retraining, `0-ULP` lossless weights).

What this suite measures (each `(model, mode)` in a fresh isolated child process):
  1. **PagedAttention KV-Cache Expansion:** Exact KV-cache blocks & maximum concurrent context tokens
     allocated by vLLM on the same GPU (`24 GB` NVIDIA L4 at `gpu_memory_utilization=0.90`).
  2. **12 GB Instance Capacity Cliff (`gpu_memory_utilization=0.54` = `11.90 GiB` budget on L4):**
     Verifies whether `14.19 GiB` `Qwen2.5-7B-Instruct` can initialize and serve live requests inside
     a `12 GB`-class VRAM ceiling (`Stock BF16` -> OOM failure vs. `artcog_cb11` -> clean boot & serve).
  3. **Concurrency Sweep (`B = 1, 4, 8, 16, 32, 64`):**
     - Shared-prefix chat/agent serving (`~380`-token shared system context + unique queries, `128` new tokens)
       with vLLM Automatic Prefix Caching enabled on both Stock and ArtCog.
     - Cold uncached batch serving (`~128`-token distinct prompts, `128` new tokens) across `B = 1..64`.
  4. **Long-Context Multi-Tenant KV Capacity Test (`48` concurrent `~2,300`-token sessions = `~110K` tokens):**
     Measures throughput when active concurrent context exceeds Stock BF16's remaining KV-cache pool
     (forcing Stock into preemption/recompute while `artcog_cb` / `artcog_cb11` serves in-memory).
  5. **Zero-Multiplier `--quantization artcog_exact` End-to-End vLLM Smoke & Determinism Check.**
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure vLLM V1 spawns EngineCore cleanly rather than `fork()`-ing after any parent CUDA/NVML query.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
RB_DIR = REPO_ROOT / "rust_backend"
if RB_DIR.exists() and str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))


SHARED_SYSTEM_BLOCK = (
    "Enterprise Inference Architecture Reference: Production language-model endpoints serve concurrent "
    "tenant sessions sharing common system instructions, tool schemas, and retrieved technical documents. "
    "Under standard two-byte BF16 execution, frozen weight matrices consume the majority of device DRAM, "
    "starving the PagedAttention key-value cache allocator and forcing premature request preemption under "
    "long-context multi-tenant load, while off-chip weight bandwidth throttles low-to-medium batch decode. "
    "Packing frozen BF16 projections once into lossless sign-split on-chip SRAM codebooks with an exact "
    "sparse outlier tail preserves 100 percent of IEEE-754 BF16 weight bits at zero ULP error while "
    "returning gigabytes of device memory directly to the PagedAttention KV cache.\n\n"
) * 3

DISTINCT_TOPICS = [
    "distributed consensus under asymmetric network partitions and leader lease expiration",
    "pipelined radix-5 butterfly projections over finite projective hyperplanes without multipliers",
    "non-associative IEEE-754 floating-point reduction trees in dynamic GPU batch schedulers",
    "paged virtual-memory key-value block allocation for variable-length autoregressive transformers",
    "thermodynamic Carnot efficiency limits in regenerative closed-cycle gas turbines",
    "compile-time register pressure and zero-spill shared-memory tiling on warp matrix units",
    "zero-copy direct memory access overlap across asynchronous device copy and compute streams",
    "canonical non-adjacent signed-digit recoding and minimax shared ternary addition tables",
]


def _build_shared_prefix_prompts(batch_size: int) -> List[str]:
    return [
        f"{SHARED_SYSTEM_BLOCK}Client Request #{i + 1}: Summarize architectural implication #{(i % 8) + 1} "
        f"regarding {DISTINCT_TOPICS[i % len(DISTINCT_TOPICS)]} in four clear sentences.\nResponse:"
        for i in range(batch_size)
    ]


def _build_distinct_prompts(batch_size: int) -> List[str]:
    out: List[str] = []
    for i in range(batch_size):
        t1 = DISTINCT_TOPICS[i % len(DISTINCT_TOPICS)]
        t2 = DISTINCT_TOPICS[(i * 3 + 1) % len(DISTINCT_TOPICS)]
        out.append(
            f"Session {i + 1001} Technical Prompt: Provide a rigorous engineering explanation comparing "
            f"{t1} against {t2}. Include concrete latency, memory-bandwidth, and hardware trade-offs "
            f"relevant to modern server deployments (variant {i + 1}).\nDetailed Analysis:"
        )
    return out


def _build_long_context_prompts(num_reqs: int, target_words: int = 1550) -> List[str]:
    out: List[str] = []
    base_para = (
        "Subsystem telemetry report: memory controller utilization, warp occupancy, L2 slice hit rate, "
        "and page-table translation latency remained within nominal bounds across sustained burst load. "
    )
    repeats = max(10, target_words // len(base_para.split()))
    filler = base_para * repeats
    for i in range(num_reqs):
        out.append(
            f"TenantTrace-{i + 1:03d} ({DISTINCT_TOPICS[i % len(DISTINCT_TOPICS)]}):\n"
            f"{filler}\nQuestion for TenantTrace-{i + 1:03d}: State three concise diagnostic conclusions:\n1."
        )
    return out


def _query_nvml_used_bytes(dev_idx: int = 0) -> int:
    """Query physical GPU memory usage via `nvidia-smi` first (works across parent + spawned EngineCore
    without initializing a duplicate CUDA context in the parent process).
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={int(dev_idx)}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        first_line = out.splitlines()[0].strip()
        if first_line:
            return int(float(first_line) * (1024.0 * 1024.0))
    except Exception:
        pass
    try:
        import zero_mul_bf16 as zm

        rt = zm.get_runtime()
        if hasattr(rt.lib, "t4_gpu_nvml_free_bytes"):
            free_b = ctypes.c_uint64(0)
            tot_b = ctypes.c_uint64(0)
            rc = rt.lib.t4_gpu_nvml_free_bytes(ctypes.c_int32(dev_idx), ctypes.byref(free_b), ctypes.byref(tot_b))
            if rc == 0 and tot_b.value > 0:
                return int(tot_b.value - free_b.value)
    except Exception:
        pass
    if torch.cuda.is_available():
        free_b, tot_b = torch.cuda.mem_get_info(dev_idx)
        return int(tot_b - free_b)
    return 0


def _extract_vllm_kv_cache_info(llm: Any) -> Dict[str, Any]:
    """Inspect vLLM engine (V0 or V1) for allocated PagedAttention KV-cache blocks & token capacity."""
    info: Dict[str, Any] = {
        "num_gpu_blocks": None,
        "block_size": None,
        "max_kv_cache_tokens": None,
    }
    engine = getattr(llm, "llm_engine", None)
    if engine is None:
        return info

    # Walk common V0 and V1 config locations
    candidates = [
        getattr(engine, "cache_config", None),
        getattr(getattr(engine, "vllm_config", None), "cache_config", None),
        getattr(getattr(engine, "engine_core", None), "cache_config", None),
    ]
    for cc in candidates:
        if cc is not None:
            nb = getattr(cc, "num_gpu_blocks", None)
            bs = getattr(cc, "block_size", None)
            if isinstance(nb, int) and nb > 0:
                info["num_gpu_blocks"] = int(nb)
                if isinstance(bs, int) and bs > 0:
                    info["block_size"] = int(bs)
                    info["max_kv_cache_tokens"] = int(nb) * int(bs)
                break

    # In vLLM V1 multi-proc EngineCore, query via `engine_core` or `collective_rpc` if not mirrored on client
    if info["num_gpu_blocks"] is None:
        ec = getattr(engine, "engine_core", None)
        for attr_nm in ("num_gpu_blocks", "available_kv_cache_memory_bytes"):
            val = getattr(ec, attr_nm, None)
            if val is not None:
                info[attr_nm] = val
    return info


def _run_worker(args: argparse.Namespace) -> int:
    import vllm
    from vllm import LLM, SamplingParams
    import vllm_artcog

    vllm_artcog.register()

    quant_arg: Optional[str] = None if args.quant == "none" else args.quant
    nvml_before = _query_nvml_used_bytes(0)
    t_init0 = time.perf_counter()

    llm_kwargs: Dict[str, Any] = {
        "model": args.model,
        "dtype": "bfloat16",
        "quantization": quant_arg,
        "gpu_memory_utilization": float(args.gpu_mem_util),
        "max_model_len": int(args.max_model_len),
        "max_num_seqs": int(args.max_num_seqs),
        "enable_prefix_caching": bool(args.prefix_caching == 1),
        "enforce_eager": bool(args.enforce_eager == 1),
        "disable_log_stats": True,
        "trust_remote_code": False,
    }

    try:
        llm = LLM(**llm_kwargs)
    except BaseException as exc:
        err_payload = {
            "boot_succeeded": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:600],
            "gpu_memory_utilization": float(args.gpu_mem_util),
        }
        Path(args.out_json).write_text(json.dumps(err_payload, indent=2), encoding="utf-8")
        return 0

    init_seconds = time.perf_counter() - t_init0
    nvml_after_init = _query_nvml_used_bytes(0)
    kv_info = _extract_vllm_kv_cache_info(llm)

    result: Dict[str, Any] = {
        "boot_succeeded": True,
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "model": args.model,
        "quantization": quant_arg or "stock_bf16",
        "gpu_memory_utilization": float(args.gpu_mem_util),
        "max_model_len": int(args.max_model_len),
        "enable_prefix_caching": bool(args.prefix_caching == 1),
        "enforce_eager": bool(args.enforce_eager == 1),
        "init_and_compile_seconds": round(init_seconds, 3),
        "nvml_used_before_gib": round(nvml_before / (1024.0 ** 3), 4),
        "nvml_used_after_kv_alloc_gib": round(nvml_after_init / (1024.0 ** 3), 4),
        "kv_cache": kv_info,
    }

    if args.task == "cap_smoke":
        sp = SamplingParams(temperature=0.0, max_tokens=48, ignore_eos=True)
        prompts = _build_shared_prefix_prompts(4)
        _ = llm.generate(prompts[:1], SamplingParams(temperature=0.0, max_tokens=4))
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        dt = time.perf_counter() - t0
        gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
        result["smoke_b4_48tok"] = {
            "elapsed_s": round(dt, 4),
            "generated_tokens": int(gen_toks),
            "aggregate_out_tok_per_s": round(gen_toks / max(1e-6, dt), 2),
            "sample_text": outs[0].outputs[0].text[:180],
        }
        Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0

    if args.task == "exact_audit":
        sp_logp = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5)
        p0 = "Explain in exact mathematical terms why integer lattice accumulation is associative:\n"
        b9_prompts = [p0] + _build_distinct_prompts(8)
        out_b1 = llm.generate([p0], sp_logp)[0].outputs[0]
        out_b9 = llm.generate(b9_prompts, sp_logp)[0].outputs[0]
        ids_b1 = list(out_b1.token_ids)
        ids_b9 = list(out_b9.token_ids)
        lp_diffs: List[float] = []
        if out_b1.logprobs and out_b9.logprobs:
            for d1, d9, tid in zip(out_b1.logprobs, out_b9.logprobs, ids_b1):
                if tid in d1 and tid in d9:
                    lp_diffs.append(abs(float(d1[tid].logprob) - float(d9[tid].logprob)))
        result["exact_batch_audit"] = {
            "b1_token_ids": ids_b1,
            "b9_row0_token_ids": ids_b9,
            "exact_token_id_match": bool(ids_b1 == ids_b9),
            "max_abs_logprob_diff": max(lp_diffs) if lp_diffs else 0.0,
            "sample_text": out_b1.text[:180],
        }
        Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0

    # Full `B = 1, 4, 8, 16, 32, 64` Concurrency Sweep + Long-Context Multi-Tenant Test
    batch_sizes = [int(x) for x in args.batches.split(",") if x.strip()]
    gen_len = int(args.gen_tokens)
    sp_bench = SamplingParams(temperature=0.0, max_tokens=gen_len, min_tokens=gen_len, ignore_eos=True)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=4, min_tokens=4, ignore_eos=True)

    # Warm CUDA Graphs across tested batch sizes
    for b_w in batch_sizes:
        _ = llm.generate([f"Warmup {i}:" for i in range(b_w)], sp_warm, use_tqdm=False)

    # A. Shared-Prefix Serving (`enable_prefix_caching=True`: warm prefix once, then measure concurrent generation)
    shared_sweep: Dict[str, Any] = {}
    max_b = max(batch_sizes)
    all_shared_prompts = _build_shared_prefix_prompts(max_b)
    # Prime the shared prefix block once in vLLM's Automatic Prefix Cache (identical for Stock & ArtCog!)
    _ = llm.generate(all_shared_prompts[:1], sp_warm, use_tqdm=False)

    for b_sz in batch_sizes:
        sub_p = all_shared_prompts[:b_sz]
        runs = 3 if b_sz <= 16 else 2
        times: List[float] = []
        tot_out_toks = 0
        sample_txt = ""
        for r_i in range(runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = llm.generate(sub_p, sp_bench, use_tqdm=False)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            if r_i == 0:
                tot_out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
                sample_txt = outs[0].outputs[0].text[:140]
        med_s = float(statistics.median(times))
        shared_sweep[f"B{b_sz}"] = {
            "batch_size": b_sz,
            "generated_tokens_per_req": gen_len,
            "total_output_tokens": int(tot_out_toks),
            "median_elapsed_s": round(med_s, 4),
            "aggregate_out_tok_per_s": round(tot_out_toks / max(1e-6, med_s), 2),
            "per_user_out_tok_per_s": round((tot_out_toks / max(1, b_sz)) / max(1e-6, med_s), 2),
            "sample_output_req0": sample_txt,
        }
        print(
            f"  [{quant_arg or 'stock_bf16'}] SharedPrefix B={b_sz:2d}: {med_s:.3f}s | "
            f"agg={shared_sweep[f'B{b_sz}']['aggregate_out_tok_per_s']:7.2f} tok/s | "
            f"per_user={shared_sweep[f'B{b_sz}']['per_user_out_tok_per_s']:6.2f} tok/s",
            flush=True,
        )
    result["shared_prefix_concurrency_sweep"] = shared_sweep

    # B. Cold Distinct-Prompt Serving (uncached prefill + decode combined)
    cold_sweep: Dict[str, Any] = {}
    for b_sz in batch_sizes:
        # Unique salt per run so Automatic Prefix Cache cannot hit on cold distinct prompts
        times_c: List[float] = []
        tot_out_c = 0
        tot_in_c = 0
        runs_c = 2
        for r_i in range(runs_c):
            base_p = _build_distinct_prompts(b_sz)
            salted_p = [f"[RunSalt-{b_sz}-{r_i}-{j}] {txt}" for j, txt in enumerate(base_p)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = llm.generate(salted_p, sp_bench, use_tqdm=False)
            torch.cuda.synchronize()
            times_c.append(time.perf_counter() - t0)
            if r_i == 0:
                tot_out_c = sum(len(o.outputs[0].token_ids) for o in outs)
                tot_in_c = sum(len(o.prompt_token_ids) for o in outs if o.prompt_token_ids is not None)
        med_cs = float(statistics.median(times_c))
        cold_sweep[f"B{b_sz}"] = {
            "batch_size": b_sz,
            "total_prompt_tokens": int(tot_in_c),
            "total_output_tokens": int(tot_out_c),
            "median_elapsed_s": round(med_cs, 4),
            "aggregate_out_tok_per_s": round(tot_out_c / max(1e-6, med_cs), 2),
            "aggregate_total_tok_per_s": round((tot_in_c + tot_out_c) / max(1e-6, med_cs), 2),
        }
        print(
            f"  [{quant_arg or 'stock_bf16'}] ColdDistinct B={b_sz:2d}: {med_cs:.3f}s | "
            f"out={cold_sweep[f'B{b_sz}']['aggregate_out_tok_per_s']:7.2f} tok/s | "
            f"tot(in+out)={cold_sweep[f'B{b_sz}']['aggregate_total_tok_per_s']:7.2f} tok/s",
            flush=True,
        )
    result["cold_distinct_concurrency_sweep"] = cold_sweep

    # C. Optional Long-Context Multi-Tenant KV Spillover Stress Test (`--long-ctx-reqs > 0`)
    if int(args.long_ctx_reqs) > 0:
        n_lc = int(args.long_ctx_reqs)
        lc_prompts = _build_long_context_prompts(n_lc, target_words=int(args.long_ctx_words))
        sp_lc = SamplingParams(temperature=0.0, max_tokens=256, min_tokens=256, ignore_eos=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs_lc = llm.generate(lc_prompts, sp_lc, use_tqdm=False)
        torch.cuda.synchronize()
        dt_lc = time.perf_counter() - t0
        in_lc = sum(len(o.prompt_token_ids) for o in outs_lc if o.prompt_token_ids is not None)
        out_lc = sum(len(o.outputs[0].token_ids) for o in outs_lc)
        result["long_context_multitenant_stress"] = {
            "concurrent_requests": n_lc,
            "total_prompt_tokens": int(in_lc),
            "total_output_tokens": int(out_lc),
            "total_active_kv_tokens": int(in_lc + out_lc),
            "elapsed_s": round(dt_lc, 4),
            "aggregate_out_tok_per_s": round(out_lc / max(1e-6, dt_lc), 2),
            "aggregate_total_tok_per_s": round((in_lc + out_lc) / max(1e-6, dt_lc), 2),
        }
        print(
            f"  [{quant_arg or 'stock_bf16'}] LongCtx {n_lc}x (~{in_lc + out_lc:,} KV toks): "
            f"{dt_lc:.3f}s | out={result['long_context_multitenant_stress']['aggregate_out_tok_per_s']:.2f} tok/s",
            flush=True,
        )

    Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    del llm
    gc.collect()
    return 0


def _spawn_isolated(
    *,
    model: str,
    quant: str,
    task: str = "sweep",
    gpu_mem_util: float = 0.90,
    max_model_len: int = 4096,
    max_num_seqs: int = 64,
    batches: str = "1,4,8,16,32,64",
    gen_tokens: int = 128,
    prefix_caching: int = 1,
    enforce_eager: int = 0,
    long_ctx_reqs: int = 0,
    long_ctx_words: int = 1550,
    timeout_s: int = 900,
) -> Dict[str, Any]:
    out_fp = Path(f"/tmp/vllm_worker_{int(time.time() * 1000)}_{os.getpid()}.json")
    if not Path("/tmp").exists():
        import tempfile

        out_fp = Path(tempfile.gettempdir()) / out_fp.name
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--model",
        model,
        "--quant",
        quant,
        "--task",
        task,
        "--gpu-mem-util",
        str(gpu_mem_util),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--batches",
        batches,
        "--gen-tokens",
        str(gen_tokens),
        "--prefix-caching",
        str(prefix_caching),
        "--enforce-eager",
        str(enforce_eager),
        "--long-ctx-reqs",
        str(long_ctx_reqs),
        "--long-ctx-words",
        str(long_ctx_words),
        "--out-json",
        str(out_fp),
    ]
    print(f"\n>>> [SPAWN] model={model} quant={quant} task={task} util={gpu_mem_util}", flush=True)
    env = dict(os.environ)
    if str(RB_DIR) not in env.get("PYTHONPATH", ""):
        env["PYTHONPATH"] = f"{RB_DIR}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    captured_lines: List[str] = []
    t_start = time.monotonic()
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            captured_lines.append(line)
            if (time.monotonic() - t_start) > timeout_s:
                proc.kill()
                raise TimeoutError(f"Worker timed out after {timeout_s}s")
        rc = proc.wait(timeout=30)
    except Exception:
        proc.kill()
        raise
    if not out_fp.exists():
        raise RuntimeError(f"Worker exited (rc={rc}) without writing {out_fp}")
    data = json.loads(out_fp.read_text(encoding="utf-8"))
    out_fp.unlink(missing_ok=True)

    full_log = "".join(captured_lines)
    kv_dict = data.setdefault("kv_cache", {})
    m_tok = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", full_log)
    if m_tok and not kv_dict.get("max_kv_cache_tokens"):
        kv_dict["max_kv_cache_tokens"] = int(m_tok.group(1).replace(",", ""))
    m_avail = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", full_log)
    if m_avail:
        kv_dict["available_kv_cache_gib"] = float(m_avail.group(1))
    m_load = re.search(r"Model loading took\s*([0-9.]+)\s*GiB\s*and\s*([0-9.]+)\s*seconds", full_log)
    if m_load:
        kv_dict["vllm_reported_model_gib"] = float(m_load.group(1))
        kv_dict["vllm_reported_load_seconds"] = float(m_load.group(2))
    m_blk = re.search(r"# GPU blocks:\s*([0-9,]+)", full_log)
    if m_blk and not kv_dict.get("num_gpu_blocks"):
        kv_dict["num_gpu_blocks"] = int(m_blk.group(1).replace(",", ""))
    highlights = [
        ln.strip()
        for ln in captured_lines
        if any(
            kw in ln
            for kw in (
                "KV cache",
                "Model loading took",
                "memory profiling",
                "Capturing CUDA graphs",
                "Graph capturing finished",
            )
        )
    ]
    if highlights:
        kv_dict["vllm_log_highlights"] = highlights[:16]
    return data


def _summarize_pair(stock: Dict[str, Any], art: Dict[str, Any]) -> Dict[str, Any]:
    comp: Dict[str, Any] = {}
    s_kv = stock.get("kv_cache", {}).get("max_kv_cache_tokens")
    a_kv = art.get("kv_cache", {}).get("max_kv_cache_tokens")
    if isinstance(s_kv, int) and s_kv > 0 and isinstance(a_kv, int) and a_kv > 0:
        comp["stock_kv_cache_tokens"] = s_kv
        comp["artcog_kv_cache_tokens"] = a_kv
        comp["kv_cache_token_expansion_x"] = round(a_kv / s_kv, 4)
        comp["kv_cache_token_gain_pct"] = round((a_kv / s_kv - 1.0) * 100.0, 2)

    for sweep_key in ("shared_prefix_concurrency_sweep", "cold_distinct_concurrency_sweep"):
        if sweep_key in stock and sweep_key in art:
            sub: Dict[str, Any] = {}
            for b_k, s_row in stock[sweep_key].items():
                if b_k in art[sweep_key]:
                    a_row = art[sweep_key][b_k]
                    sx = a_row["aggregate_out_tok_per_s"] / max(1e-6, s_row["aggregate_out_tok_per_s"])
                    sub[b_k] = {
                        "stock_out_tok_per_s": s_row["aggregate_out_tok_per_s"],
                        "artcog_out_tok_per_s": a_row["aggregate_out_tok_per_s"],
                        "speedup_x": round(sx, 4),
                        "gain_pct": round((sx - 1.0) * 100.0, 2),
                    }
            comp[sweep_key] = sub

    if "long_context_multitenant_stress" in stock and "long_context_multitenant_stress" in art:
        s_lc = stock["long_context_multitenant_stress"]["aggregate_out_tok_per_s"]
        a_lc = art["long_context_multitenant_stress"]["aggregate_out_tok_per_s"]
        comp["long_context_multitenant_speedup_x"] = round(a_lc / max(1e-6, s_lc), 4)
        comp["long_context_multitenant_gain_pct"] = round((a_lc / max(1e-6, s_lc) - 1.0) * 100.0, 2)
    return comp


def run_suite(out_path: Path) -> Dict[str, Any]:
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    tot_vram_gib = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    receipt: Dict[str, Any] = {
        "benchmark_suite": "vllm_artcog_oot_plugin_cloud_serving_suite",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "gpu_name": dev_name,
            "total_vram_gib": round(tot_vram_gib, 3),
            "pytorch_version": torch.__version__,
            "python_version": platform.python_version(),
            "os_platform": platform.platform(),
            "isolated_subprocess_per_run": True,
        },
        "experiments": {},
    }

    # 1. Qwen2.5-3B-Instruct Full B=1..64 Sweep (`Stock BF16` vs `artcog_cb`)
    s_3b = _spawn_isolated(
        model="Qwen/Qwen2.5-3B-Instruct",
        quant="none",
        batches="1,4,8,16,32,64",
        gen_tokens=128,
        max_model_len=4096,
        max_num_seqs=64,
    )
    a_3b = _spawn_isolated(
        model="Qwen/Qwen2.5-3B-Instruct",
        quant="artcog_cb",
        batches="1,4,8,16,32,64",
        gen_tokens=128,
        max_model_len=4096,
        max_num_seqs=64,
    )
    receipt["experiments"]["Qwen2.5-3B-Instruct_24GB"] = {
        "stock_bf16": s_3b,
        "artcog_cb": a_3b,
        "comparisons_cb_vs_stock": _summarize_pair(s_3b, a_3b),
    }
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if not s_3b.get("boot_succeeded") or not a_3b.get("boot_succeeded"):
        raise RuntimeError(
            f"Fail-fast abort: Qwen2.5-3B-Instruct boot failed! "
            f"stock={s_3b.get('error_message')} | artcog_cb={a_3b.get('error_message')}"
        )

    # 2. Qwen2.5-7B-Instruct Full B=1..64 Sweep + 48-User Long-Context KV-Spillover Test (`Stock` vs `artcog_cb` & `artcog_cb11`)
    s_7b = _spawn_isolated(
        model="Qwen/Qwen2.5-7B-Instruct",
        quant="none",
        batches="1,4,8,16,32,64",
        gen_tokens=128,
        max_model_len=4096,
        max_num_seqs=64,
        long_ctx_reqs=48,
        long_ctx_words=1550,
    )
    a_7b_cb = _spawn_isolated(
        model="Qwen/Qwen2.5-7B-Instruct",
        quant="artcog_cb",
        batches="1,4,8,16,32,64",
        gen_tokens=128,
        max_model_len=4096,
        max_num_seqs=64,
        long_ctx_reqs=48,
        long_ctx_words=1550,
    )
    a_7b_cb11 = _spawn_isolated(
        model="Qwen/Qwen2.5-7B-Instruct",
        quant="artcog_cb11",
        batches="1,4,8,16,32,64",
        gen_tokens=128,
        max_model_len=4096,
        max_num_seqs=64,
        long_ctx_reqs=48,
        long_ctx_words=1550,
    )
    receipt["experiments"]["Qwen2.5-7B-Instruct_24GB"] = {
        "stock_bf16": s_7b,
        "artcog_cb": a_7b_cb,
        "artcog_cb11": a_7b_cb11,
        "comparisons_cb_vs_stock": _summarize_pair(s_7b, a_7b_cb),
        "comparisons_cb11_vs_stock": _summarize_pair(s_7b, a_7b_cb11),
    }
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # 3. 12 GB Instance Capacity Cliff (`gpu_memory_utilization=0.54` = ~11.90 GiB budget on 22.03 GiB L4)
    s_7b_12g = _spawn_isolated(
        model="Qwen/Qwen2.5-7B-Instruct",
        quant="none",
        task="cap_smoke",
        gpu_mem_util=0.54,
        max_model_len=2048,
        max_num_seqs=16,
    )
    a_7b_12g = _spawn_isolated(
        model="Qwen/Qwen2.5-7B-Instruct",
        quant="artcog_cb11",
        task="cap_smoke",
        gpu_mem_util=0.54,
        max_model_len=2048,
        max_num_seqs=16,
    )
    receipt["experiments"]["Qwen2.5-7B-Instruct_12GB_Cap"] = {
        "cap_budget_gib_approx": round(tot_vram_gib * 0.54, 3),
        "stock_bf16": s_7b_12g,
        "artcog_cb11": a_7b_12g,
    }
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    # 4. Zero-Multiplier `--quantization artcog_exact` End-to-End vLLM Batch-Determinism Audit (`Qwen2.5-1.5B`)
    ex_1p5b = _spawn_isolated(
        model="Qwen/Qwen2.5-1.5B",
        quant="artcog_exact",
        task="exact_audit",
        gpu_mem_util=0.85,
        max_model_len=1024,
        max_num_seqs=16,
        enforce_eager=1,
    )
    receipt["experiments"]["Qwen2.5-1.5B_artcog_exact_vllm"] = ex_1p5b
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[COMPLETE] Saved vLLM serving benchmark receipt -> {out_path}", flush=True)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--quant", type=str, default="none")
    ap.add_argument("--task", type=str, default="sweep")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--batches", type=str, default="1,4,8,16,32,64")
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--prefix-caching", type=int, default=1)
    ap.add_argument("--enforce-eager", type=int, default=0)
    ap.add_argument("--long-ctx-reqs", type=int, default=0)
    ap.add_argument("--long-ctx-words", type=int, default=1550)
    ap.add_argument("--out-json", type=str, default=str(HERE / "vllm_l4_serving_receipt.json"))
    args = ap.parse_args()

    if args.worker:
        return _run_worker(args)
    run_suite(Path(args.out_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
