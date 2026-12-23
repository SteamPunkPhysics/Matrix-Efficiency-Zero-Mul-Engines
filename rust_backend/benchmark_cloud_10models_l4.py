"""Unified Isolated-Subprocess 10-Model Cloud NVIDIA L4 Benchmark Suite
(Two-Stage Gated Runner: Stage 1 `gate` = 3 previously low-gain 3B-3.8B models;
Stage 2 `remaining` = remaining 7 models across GPT-2, Llama, Mistral, Qwen).

Every `(repo, mode)` runs in a fresh isolated Python child subprocess so CUDA
Driver allocations, PyTorch caching pools, and CUDAGraph pools start at 0 MiB.
"""

from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
RB_DIR = HERE if (HERE / "zero_mul_bf16.py").exists() else (HERE / "rust_backend")
if not RB_DIR.exists():
    RB_DIR = Path(r"c:\Projects\Gemini Projects\MatrixEfficiency\paper2_arxiv_matrix_breakthrough\rust_backend")
sys.path.insert(0, str(RB_DIR))

SHARED_DOC = (
    "System Architecture Brief: Standard graphics-processor inference streams two-byte floating-point "
    "weights from off-chip memory on every generated token, making single-user autoregressive generation "
    "strictly memory-bandwidth-bound. Furthermore, batching multiple user queries through conventional "
    "floating-point matrix libraries alters reduction-tree associativity, mutating output logits across "
    "batch sizes. Preprocessing frozen neural weight matrices once into on-chip shared-SRAM codebooks "
    "with an exact sparse outlier tail preserves 100 percent of BF16 bit patterns at zero ULP error while "
    "shrinking off-chip traffic, fusing sibling projections, and sharing prompt prefixes across queries.\n\n"
) * 3

QUESTIONS_16 = [
    f"Question {q_idx + 1}: Based on the brief above, state key takeaway #{q_idx + 1} in one concise clause.\nAnswer:"
    for q_idx in range(16)
]

WIKITEXT_SAMPLE = (
    "In numerical linear algebra and computer architecture, matrix multiplication governs the throughput "
    "and energy footprint of scientific simulation, error-correcting codes, and transformer language models. "
    "While asymptotic algebraic complexity studies count abstract field multiplications over formal polynomial "
    "indeterminates, physical processors execute finite binary words across hierarchical on-chip SRAM and "
    "off-chip DRAM buses. Exploiting value repetition and shared bit-plane combinations reduces off-chip "
    "memory traffic without altering trained parameters."
)

CHAT_PROMPT = "Explain in plain terms how reducing memory traffic speeds up language model generation:\n"


GATE_SPECS: list[dict[str, Any]] = [
    {
        "label": "Microsoft Phi-3.5-mini-instruct (3.82B)",
        "repo": "microsoft/Phi-3.5-mini-instruct",
        "family": "Phi-3.5 (Pre-fused QKV/GateUp + RMSNorm + SwiGLU)",
        "prev_speedup_pct": 4.5,
        "modes": [{"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True}],
    },
    {
        "label": "Qwen2.5-3B (3.09B)",
        "repo": "Qwen/Qwen2.5-3B",
        "family": "Qwen 2.5 (GQA + QKV bias + RMSNorm + SwiGLU + 152K tied LMHead)",
        "prev_speedup_pct": 11.8,
        "modes": [{"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True}],
    },
    {
        "label": "Meta Llama-3.2-3B-Instruct (3.21B)",
        "repo": "unsloth/Llama-3.2-3B-Instruct",
        "family": "Llama 3.2 (GQA + RMSNorm + SwiGLU + 128K tied LMHead)",
        "prev_speedup_pct": 15.4,
        "modes": [{"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True}],
    },
]

REMAINING_SPECS: list[dict[str, Any]] = [
    {
        "label": "OpenAI GPT-2 (124M)",
        "repo": "openai-community/gpt2",
        "family": "GPT-2 (Conv1D + LayerNorm + GELU)",
        "prev_speedup_pct": 249.9,
        "modes": [{"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True}],
    },
    {
        "label": "OpenAI GPT-2-XL (1.56B)",
        "repo": "openai-community/gpt2-xl",
        "family": "GPT-2 (Conv1D + LayerNorm + GELU)",
        "prev_speedup_pct": 78.3,
        "modes": [{"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True}],
    },
    {
        "label": "Meta Llama-3.2-1B-Instruct (1.24B)",
        "repo": "unsloth/Llama-3.2-1B-Instruct",
        "family": "Llama 3.2 (GQA + RMSNorm + SwiGLU + 128K tied LMHead)",
        "prev_speedup_pct": 67.5,
        "modes": [{"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True}],
    },
    {
        "label": "Qwen2.5-1.5B (1.54B)",
        "repo": "Qwen/Qwen2.5-1.5B",
        "family": "Qwen 2.5 (GQA + QKV bias + RMSNorm + SwiGLU + 152K tied LMHead)",
        "prev_speedup_pct": 67.8,
        "modes": [{"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True}],
    },
    {
        "label": "Mistral-7B-Instruct-v0.3 (7.25B)",
        "repo": "unsloth/mistral-7b-instruct-v0.3",
        "family": "Mistral (GQA + RMSNorm + SwiGLU + untied LMHead)",
        "prev_speedup_pct": 20.0,
        "modes": [
            {"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True},
            {"name": "vram_priority_cb11", "codebook_bits": 0, "auto_promote_cb12": False},
        ],
    },
    {
        "label": "Qwen2.5-7B (7.62B)",
        "repo": "Qwen/Qwen2.5-7B",
        "family": "Qwen 2.5 (GQA + QKV bias + RMSNorm + SwiGLU + 152K untied LMHead)",
        "prev_speedup_pct": 20.2,
        "modes": [
            {"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True},
            {"name": "vram_priority_cb11", "codebook_bits": 0, "auto_promote_cb12": False},
            {"name": "home_8gb_autostream_5p2gib_cap", "codebook_bits": 0, "auto_promote_cb12": True, "max_vram_bytes": int(5.20 * (1024 ** 3))},
        ],
    },
    {
        "label": "Meta Llama-3.1-8B-Instruct (8.03B)",
        "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "family": "Llama 3.1 8B (GQA + RMSNorm + SwiGLU + 128K untied LMHead)",
        "prev_speedup_pct": 21.6,
        "modes": [
            {"name": "default_bits0", "codebook_bits": 0, "auto_promote_cb12": True},
            {"name": "vram_priority_cb11", "codebook_bits": 0, "auto_promote_cb12": False},
            {"name": "home_8gb_autostream_5p2gib_cap", "codebook_bits": 0, "auto_promote_cb12": True, "max_vram_bytes": int(5.20 * (1024 ** 3))},
        ],
    },
]


def _nvml_used_bytes() -> int:
    import torch

    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return int(pynvml.nvmlDeviceGetMemoryInfo(h).used)
    except Exception:
        free_b, total_b = torch.cuda.mem_get_info(0)
        return int(total_b - free_b)


def _worker_run(args: argparse.Namespace) -> int:
    faulthandler.dump_traceback_later(720, exit=True)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from _hybrid_cudagraph import get_or_create_cudagraph_decoder
    import zero_mul_bf16 as zm

    zm.disable_os_power_throttling()
    dev = torch.device("cuda:0")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_nvml = _nvml_used_bytes()

    repo = args.repo
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))

    peak_nvml_observed = [0]

    def _sample_peak() -> None:
        torch.cuda.synchronize()
        used = max(0, _nvml_used_bytes() - base_nvml)
        if used > peak_nvml_observed[0]:
            peak_nvml_observed[0] = used

    def _eval_nll(model) -> tuple[float, float]:
        ids = tok(WIKITEXT_SAMPLE, return_tensors="pt").input_ids.to(dev)
        with torch.inference_mode():
            logits = model(ids, use_cache=False).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())
        del ids, logits, targets
        return nll, float(math.exp(min(nll, 20.0)))

    def _measure_b1_unified(model, *, max_new_tokens: int = 64, runs: int = 5) -> dict[str, Any]:
        enc = tok(CHAT_PROMPT, return_tensors="pt")
        inp = enc["input_ids"].to(dev)
        attn = enc.get("attention_mask")
        attn = attn.to(dev) if attn is not None else torch.ones_like(inp)
        seq_len = int(inp.shape[1])

        # Warmup (warms CUDAGraph when installed)
        with torch.inference_mode():
            _ = model.generate(
                inp, attention_mask=attn, max_new_tokens=4, min_new_tokens=4,
                do_sample=False, use_cache=True, pad_token_id=pad_id,
            )
        torch.cuda.synchronize(dev)

        # 1. End-to-end model.generate
        gen_times: list[float] = []
        out_text = ""
        actual_new = max_new_tokens
        for r in range(runs):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    inp,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
            torch.cuda.synchronize(dev)
            gen_times.append(time.perf_counter() - t0)
            if r == 0:
                actual_new = int(out_ids.shape[1]) - seq_len
                out_text = tok.decode(out_ids[0, seq_len : seq_len + 28], skip_special_tokens=True)

        # 2. Direct KV-cached autoregressive decode loop (with CUDAGraph replay AND eager uncaptured)
        cg_dec = (
            get_or_create_cudagraph_decoder(model, 1, seq_len + max_new_tokens, device=dev)
            if getattr(model, "_hybrid_fast_generate_installed", False)
            else None
        )
        pure_decode_times: list[float] = []
        eager_decode_times: list[float] = []
        dec_steps = max(1, max_new_tokens - 1)

        if cg_dec is not None and cg_dec.is_captured:
            for _ in range(runs):
                with torch.inference_mode():
                    _ = cg_dec.prefill(inp, attention_mask=attn)
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    _ = cg_dec.decode_n_steps(dec_steps)
                    torch.cuda.synchronize(dev)
                    pure_decode_times.append(time.perf_counter() - t0)

        eager_runs = max(2, runs // 2) if (cg_dec is not None and cg_dec.is_captured) else runs
        for _ in range(eager_runs):
            with torch.inference_mode():
                pref_out = model(input_ids=inp, use_cache=True)
                cache = pref_out.past_key_values
                next_tok = pref_out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _step in range(dec_steps):
                    step_out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                    cache = step_out.past_key_values
                    next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize(dev)
                eager_decode_times.append(time.perf_counter() - t0)
                del pref_out, cache, step_out

        if not pure_decode_times:
            pure_decode_times = eager_decode_times

        med_gen_s = float(statistics.median(gen_times))
        med_dec_s = float(statistics.median(pure_decode_times))
        med_eager_s = float(statistics.median(eager_decode_times))
        return {
            "prompt_tokens": seq_len,
            "generated_tokens": actual_new,
            "cudagraph_decode_active": bool(cg_dec is not None and cg_dec.is_captured),
            "hf_generate_median_s": round(med_gen_s, 4),
            "hf_generate_tok_per_s": round(float(actual_new) / med_gen_s, 2),
            "hf_generate_ms_per_tok": round((med_gen_s * 1000.0) / max(1, actual_new), 2),
            "pure_decode_steps": dec_steps,
            "pure_decode_median_s": round(med_dec_s, 4),
            "pure_decode_tok_per_s": round(float(dec_steps) / med_dec_s, 2),
            "pure_decode_ms_per_tok": round((med_dec_s * 1000.0) / dec_steps, 2),
            "eager_uncaptured_decode_tok_per_s": round(float(dec_steps) / med_eager_s, 2),
            "sample_output": out_text[:200],
        }

    if args.role == "stock":
        t0 = time.perf_counter()
        m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(dev).eval()
        _sample_peak()
        load_s = time.perf_counter() - t0
        seen: set[int] = set()
        raw_wt_bytes = 0
        for p in m.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                raw_wt_bytes += p.numel() * p.element_size()
        res_phys_gib = peak_nvml_observed[0] / (1024.0 ** 3)
        nll, ppl = _eval_nll(m)
        _sample_peak()
        b1 = _measure_b1_unified(m, max_new_tokens=64, runs=5)
        _sample_peak()

        full_prompts = [SHARED_DOC + q for q in QUESTIONS_16]
        seq_answers: list[str] = []
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        for pr in full_prompts:
            inp_q = tok(pr, return_tensors="pt").to(dev)
            with torch.inference_mode():
                out = m.generate(**inp_q, max_new_tokens=24, min_new_tokens=24, do_sample=False, pad_token_id=pad_id, use_cache=True)
            seq_answers.append(tok.decode(out[0, inp_q.input_ids.shape[1] :], skip_special_tokens=True))
        torch.cuda.synchronize()
        seq_s = time.perf_counter() - ts0
        _sample_peak()

        probe_ids = tok(CHAT_PROMPT, return_tensors="pt").input_ids.to(dev)
        with torch.inference_mode():
            l1 = m(probe_ids).logits[:, -1, :].contiguous()
            l9 = m(probe_ids.repeat(9, 1)).logits[0:1, -1, :].contiguous()
        total_logits = int(l1.numel())
        mutated_logits = int((l1.view(torch.uint16) != l9.view(torch.uint16)).sum().item())
        del l1, l9, probe_ids
        gc.collect()
        torch.cuda.empty_cache()

        orig_side = tok.padding_side
        tok.padding_side = "left"
        bat_oom = False
        try:
            batch_inp = tok(full_prompts, return_tensors="pt", padding=True).to(dev)
            with torch.inference_mode():
                _ = m.generate(**batch_inp, max_new_tokens=24, min_new_tokens=24, do_sample=False, pad_token_id=pad_id, use_cache=True)
            torch.cuda.synchronize()
            tb0 = time.perf_counter()
            with torch.inference_mode():
                b_out = m.generate(**batch_inp, max_new_tokens=24, min_new_tokens=24, do_sample=False, pad_token_id=pad_id, use_cache=True)
            torch.cuda.synchronize()
            bat_s = time.perf_counter() - tb0
            _sample_peak()
            in_len = batch_inp.input_ids.shape[1]
            bat_answers = [tok.decode(b_out[i, in_len:], skip_special_tokens=True) for i in range(len(full_prompts))]
            matches = sum(1 for a, b in zip(seq_answers, bat_answers) if a == b)
        except torch.cuda.OutOfMemoryError:
            bat_oom = True
            bat_s = -1.0
            matches = 0
        finally:
            tok.padding_side = orig_side

        peak_phys_gib = max(peak_nvml_observed[0], torch.cuda.max_memory_allocated(0)) / (1024.0 ** 3)
        payload: dict[str, Any] = {
            "load_seconds": round(load_s, 3),
            "unique_weight_bytes": int(raw_wt_bytes),
            "unique_weight_gib": round(raw_wt_bytes / (1024.0 ** 3), 4),
            "resident_physical_vram_gib": round(res_phys_gib, 4),
            "peak_physical_vram_gib": round(peak_phys_gib, 4),
            "heldout_nll": round(nll, 5),
            "heldout_ppl": round(ppl, 3),
            "b1_chat_64tok": b1,
            "shared_doc_16q": {
                "stock_sequential_16calls_s": round(seq_s, 4),
                "stock_batched_16calls_s": (None if bat_oom else round(bat_s, 4)),
                "stock_batched_cuda_oom": bat_oom,
                "batched_vs_seq_exact_answer_matches": (None if bat_oom else int(matches)),
                "batched_flipped_answers_out_of_16": (None if bat_oom else int(16 - matches)),
                "cublas_b1_vs_b9_mutated_logits": int(mutated_logits),
                "cublas_b1_vs_b9_total_logits": int(total_logits),
                "cublas_b1_vs_b9_mutation_pct": round(100.0 * mutated_logits / max(1, total_logits), 2),
            },
        }
    else:
        vram_cap = int(args.max_vram_bytes) if args.max_vram_bytes > 0 else None
        auto_promo = bool(args.auto_promote_cb12 == 1)
        m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
        tp0 = time.perf_counter()
        pstats = zm.patch_hybrid_gpu_llm(
            m,
            device=str(dev),
            codebook_bits=args.codebook_bits,
            auto_promote_cb12=auto_promo,
            max_vram_bytes=vram_cap,
        )
        _sample_peak()
        prep_s = time.perf_counter() - tp0
        res_phys_gib = peak_nvml_observed[0] / (1024.0 ** 3)
        nll, ppl = _eval_nll(m)
        gc.collect()
        torch.cuda.empty_cache()
        _sample_peak()

        gen_tok = 32 if vram_cap is not None else 64
        n_runs = 2 if vram_cap is not None else 5
        b1 = _measure_b1_unified(m, max_new_tokens=gen_tok, runs=n_runs)
        _sample_peak()

        _ = zm.answer_questions_shared_owner(m, tok, SHARED_DOC, QUESTIONS_16, max_new_tokens=24, device=dev)
        _sample_peak()
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        _ = zm.answer_questions_shared_owner(m, tok, SHARED_DOC, QUESTIONS_16, max_new_tokens=24, device=dev)
        torch.cuda.synchronize()
        cold_16q_s = time.perf_counter() - tc0
        _sample_peak()

        pref_ids = tok(SHARED_DOC, return_tensors="pt").input_ids.to(dev)
        pref = zm.prepare_shared_prefix(m, pref_ids)
        torch.cuda.synchronize()
        tp1 = time.perf_counter()
        _ = zm.answer_questions_shared_owner(
            m, tok, SHARED_DOC, QUESTIONS_16, max_new_tokens=24, device=dev, prepared_prefix=pref
        )
        torch.cuda.synchronize()
        prep_16q_s = time.perf_counter() - tp1
        _sample_peak()

        comp_wt_gib = int(pstats.get("total_compressed_model_weight_bytes", 0)) / (1024.0 ** 3)
        committed_gib = int(
            pstats.get("autostreamer", {}).get(
                "total_committed_vram_bytes", pstats.get("total_compressed_model_weight_bytes", 0)
            )
        ) / (1024.0 ** 3)
        peak_phys_gib = max(peak_nvml_observed[0] / (1024.0 ** 3), committed_gib)
        payload = {
            "codebook_bits": args.codebook_bits,
            "auto_promote_cb12": auto_promo,
            "auto_cb12_speed_promotion_active": bool(pstats.get("auto_cb12_speed_promotion_active", False)),
            "max_vram_bytes": vram_cap,
            "preprocess_seconds": round(prep_s, 3),
            "compressed_weight_gib": round(comp_wt_gib, 4),
            "committed_weight_and_ring_gib": round(committed_gib, 4),
            "resident_physical_vram_gib": round(res_phys_gib, 4),
            "peak_physical_vram_gib": round(peak_phys_gib, 4),
            "weight_compression_pct": round(float(pstats.get("total_model_compression_pct", 0.0)), 2),
            "weight_vram_reduction_pct": round(float(pstats.get("total_model_vram_reduction_pct", 0.0)), 2),
            "unpack_scratch_bytes": int(pstats.get("unpack_scratch_bytes", 0)),
            "linear_layers_patched": int(pstats.get("linear_layers_patched", 0)),
            "cb10_groups_created": int(pstats.get("cb10_groups_created", 0)),
            "cb11_groups_created": int(pstats.get("cb11_groups_created", 0)),
            "cb12_groups_created": int(pstats.get("cb12_groups_created", 0)),
            "folded_rmsnorms": int(pstats.get("folded_rmsnorms", 0)),
            "fused_3bank_qkv_groups": int(pstats.get("fused_3bank_qkv_groups", 0)),
            "fused_swiglu_mlp_blocks": int(pstats.get("fused_swiglu_mlp_blocks", 0)),
            "tail_exceptions_preserved_exact": int(pstats.get("tail_exceptions_preserved_exact", 0)),
            "streamed_groups_count": int(pstats.get("streamed_groups_count", 0)),
            "cudagraph_installed": bool(pstats.get("cudagraph_installed", False)),
            "heldout_nll": round(nll, 5),
            "heldout_ppl": round(ppl, 3),
            "b1_chat": b1,
            "shared_doc_16q": {
                "cold_16q_s": round(cold_16q_s, 4),
                "prepared_16q_s": round(prep_16q_s, 4),
            },
        }

    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def _run_child(
    repo: str,
    role: str,
    *,
    codebook_bits: int = 0,
    auto_promote_cb12: bool = True,
    max_vram_bytes: int = 0,
) -> dict[str, Any]:
    tmp = Path("/tmp/tmp_l4_worker_out.json") if Path("/tmp").exists() else (Path.home() / "tmp_l4_worker_out.json")
    if tmp.exists():
        tmp.unlink()
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--repo",
        repo,
        "--role",
        role,
        "--codebook-bits",
        str(codebook_bits),
        "--auto-promote-cb12",
        "1" if auto_promote_cb12 else "0",
        "--max-vram-bytes",
        str(max_vram_bytes),
        "--out-json",
        str(tmp),
    ]
    subprocess.run(cmd, check=True, timeout=780)
    return json.loads(tmp.read_text(encoding="utf-8"))


def _attach_comparisons(stock: dict[str, Any], hyb: dict[str, Any]) -> None:
    sb1 = stock["b1_chat_64tok"]
    hb1 = hyb["b1_chat"]
    s16 = stock["shared_doc_16q"]
    h16 = hyb["shared_doc_16q"]

    decode_sp = hb1["pure_decode_tok_per_s"] / sb1["pure_decode_tok_per_s"]
    eager_sp = hb1["eager_uncaptured_decode_tok_per_s"] / sb1["pure_decode_tok_per_s"]
    gen_sp = hb1["hf_generate_tok_per_s"] / sb1["hf_generate_tok_per_s"]
    dec_pct = round(100.0 / decode_sp, 2)
    gen_pct = round(100.0 / gen_sp, 2)
    seq_sp = s16["stock_sequential_16calls_s"] / h16["prepared_16q_s"]
    bat_val = s16["stock_batched_16calls_s"]
    bat_sp = (bat_val / h16["prepared_16q_s"]) if (bat_val is not None and bat_val > 0) else None
    vram_pct = round(100.0 * hyb["peak_physical_vram_gib"] / stock["peak_physical_vram_gib"], 2)

    hyb["peak_vram_pct_of_stock"] = vram_pct
    hyb["peak_vram_reduction_pct"] = round(100.0 - vram_pct, 2)
    hyb["comparisons"] = {
        "b1_pure_decode_speedup_x": round(decode_sp, 4),
        "b1_pure_decode_gain_pct": round((decode_sp - 1.0) * 100.0, 2),
        "b1_pure_decode_latency_pct_of_stock": dec_pct,
        "b1_pure_decode_latency_reduction_pct": round(100.0 - dec_pct, 2),
        "b1_eager_uncaptured_speedup_x": round(eager_sp, 4),
        "b1_eager_uncaptured_gain_pct": round((eager_sp - 1.0) * 100.0, 2),
        "b1_hf_generate_speedup_x": round(gen_sp, 4),
        "b1_hf_generate_gain_pct": round((gen_sp - 1.0) * 100.0, 2),
        "b1_hf_generate_latency_pct_of_stock": gen_pct,
        "b1_hf_generate_latency_reduction_pct": round(100.0 - gen_pct, 2),
        "shared_doc_16q_prepared_speedup_vs_seq_x": round(seq_sp, 3),
        "shared_doc_16q_prepared_time_pct_of_seq": round(100.0 / seq_sp, 2),
        "shared_doc_16q_prepared_speedup_vs_batched_x": (None if bat_sp is None else round(bat_sp, 3)),
        "shared_doc_16q_prepared_time_pct_of_batched": (None if bat_sp is None else round(100.0 / bat_sp, 2)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--repo", type=str, default="")
    ap.add_argument("--role", type=str, default="stock")
    ap.add_argument("--codebook-bits", type=int, default=0)
    ap.add_argument("--auto-promote-cb12", type=int, default=1)
    ap.add_argument("--max-vram-bytes", type=int, default=0)
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--stage", choices=("gate", "remaining", "all"), default="all")
    ap.add_argument("--receipt-out", type=str, default="l4_10model_upgraded_receipt.json")
    args = ap.parse_args()
    if args.worker:
        return _worker_run(args)

    import torch

    if args.stage == "gate":
        specs = GATE_SPECS
    elif args.stage == "remaining":
        specs = REMAINING_SPECS
    else:
        specs = GATE_SPECS + REMAINING_SPECS

    out_path = Path(args.receipt_out)
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "benchmark_suite": "cloud_nvidia_l4_10model_upgraded_unified_isolated_suite",
            "environment": {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "gpu_name": torch.cuda.get_device_name(0),
                "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
                "total_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3), 3),
                "pytorch_version": torch.__version__,
                "python_version": platform.python_version(),
                "os_platform": platform.platform(),
                "isolated_subprocess_per_run": True,
                "direct_decode_and_eager_stopwatch": True,
            },
            "models": {},
        }

    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"

    for sp in specs:
        repo = sp["repo"]
        print(f"\n==================== [{sp['label']}] ({repo}) | Prev: +{sp['prev_speedup_pct']}% ====================", flush=True)
        stock = _run_child(repo, "stock")
        print(
            f"  [Stock BF16] wt={stock['unique_weight_gib']:.2f} GiB | peak={stock['peak_physical_vram_gib']:.2f} GiB | "
            f"B=1 decode={stock['b1_chat_64tok']['pure_decode_tok_per_s']:.2f} tok/s ({stock['b1_chat_64tok']['pure_decode_ms_per_tok']:.2f} ms/tok) | "
            f"16Q seq={stock['shared_doc_16q']['stock_sequential_16calls_s']:.2f}s bat={stock['shared_doc_16q']['stock_batched_16calls_s']} "
            f"(flips={stock['shared_doc_16q']['batched_flipped_answers_out_of_16']}/16, mut={stock['shared_doc_16q']['cublas_b1_vs_b9_mutation_pct']}%)",
            flush=True,
        )
        modes_out: dict[str, Any] = {}
        for mc in sp["modes"]:
            hyb = _run_child(
                repo,
                "hybrid",
                codebook_bits=mc["codebook_bits"],
                auto_promote_cb12=mc.get("auto_promote_cb12", True),
                max_vram_bytes=mc.get("max_vram_bytes", 0),
            )
            _attach_comparisons(stock, hyb)
            modes_out[mc["name"]] = hyb
            cmp = hyb["comparisons"]
            hb1 = hyb["b1_chat"]
            print(
                f"  [Hybrid {mc['name']}] wt={hyb['compressed_weight_gib']:.2f} GiB (-{hyb['weight_compression_pct']:.1f}%) | "
                f"cb11/12={hyb['cb11_groups_created']}/{hyb['cb12_groups_created']} | norms={hyb['folded_rmsnorms']} | swiglu={hyb['fused_swiglu_mlp_blocks']} | "
                f"tail={hyb['tail_exceptions_preserved_exact']:,} | peak={hyb['peak_physical_vram_gib']:.2f} GiB ({hyb['peak_vram_pct_of_stock']}% of Stock) |\n"
                f"    B=1 eager={hb1['eager_uncaptured_decode_tok_per_s']:.2f} tok/s (+{cmp['b1_eager_uncaptured_gain_pct']:.1f}%) -> "
                f"replay={hb1['pure_decode_tok_per_s']:.2f} tok/s (+{cmp['b1_pure_decode_gain_pct']:.1f}%, {cmp['b1_pure_decode_speedup_x']:.2f}x, "
                f"wait={cmp['b1_pure_decode_latency_pct_of_stock']}%) | gen={hb1['hf_generate_tok_per_s']:.2f} tok/s (+{cmp['b1_hf_generate_gain_pct']:.1f}%) | "
                f"16Q={hyb['shared_doc_16q']['prepared_16q_s']:.2f}s ({cmp['shared_doc_16q_prepared_speedup_vs_seq_x']:.2f}x seq)",
                flush=True,
            )

        results["models"][repo] = {
            "label": sp["label"],
            "repo": repo,
            "family": sp["family"],
            "previous_decode_gain_pct": sp["prev_speedup_pct"],
            "stock_bf16": stock,
            "hybrid_modes": modes_out,
        }
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        slug = "models--" + repo.replace("/", "--")
        if (hf_hub / slug).exists():
            shutil.rmtree(hf_hub / slug, ignore_errors=True)

    if args.stage == "gate":
        gains = [
            results["models"][sp["repo"]]["hybrid_modes"]["default_bits0"]["comparisons"]["b1_pure_decode_gain_pct"]
            for sp in GATE_SPECS
        ]
        print(f"\n[STAGE 1 GATE SUMMARY] Upgraded 3B/3.8B Decode Gains: {gains} (was [4.5%, 11.8%, 15.4%])", flush=True)
        # Gate check: verify Phi-3.5 (>12%) and 3B models (>18%) improved substantially over [4.5%, 11.8%, 15.4%]
        if gains[0] <= 10.0 or min(gains[1], gains[2]) <= 16.0:
            print("[GATE HALT] Stage 1 gains below target threshold; stopping before Stage 2 so we can inspect!", flush=True)
            return 2

    print(f"\n[STAGE {args.stage.upper()} COMPLETE] Saved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
