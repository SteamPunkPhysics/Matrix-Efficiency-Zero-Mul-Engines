"""ArtCog Out-of-Tree vLLM Quantization & Linear/Embedding Plugin (`vllm_artcog`).

Auto-discovered by vLLM across all worker / Tensor-Parallel processes via Python's
`vllm.general_plugins` entry point (`artcog = "vllm_artcog:register"`).

Registers three drop-in `--quantization` modes that operate directly on **unmodified,
unquantized BF16 HuggingFace checkpoints** (`0` pre-quantized sidecar files required):

  1. `--quantization artcog_cb` (Default Cloud Speed + Lossless VRAM Savings):
     Lossless `0-ULP` sign-split / 12-bit `.shared`-SRAM codebook + 32-lane warp-coalesced
     `u16` CSR outlier tail (`cb10` / `cb11` / auto-promoted `cb12` when VRAM permits),
     4-gear zero-scratch Tensor-Core `mma.sync` (`SM 8.0+`) / `.shared` GEMM (`SM 7.0+`),
     and CUDA-Graph-safe static-workspace Tensor-Core prefill above `prefill_cublas_threshold`.
  2. `--quantization artcog_cb11` (Max KV-Cache Headroom / 12 GB Card Fit):
     Lossless `0-ULP` sign-split `cb10`/`cb11` (`auto_promote_cb12=False`), maximizing freed
     GPU VRAM (`~27%–28%` whole-model weight shrink) so vLLM's PagedAttention allocator
     converts saved weight gigabytes directly into `+60%–80%` extra KV-cache token blocks
     (or boots `14.2 GiB` `7B` checkpoints inside `12 GB` VRAM caps).
  3. `--quantization artcog_exact` (Zero-Multiplier Batch-Invariant Evaluation / RL):
     Zero-multiplier `SharedTernaryHornerT4` (`RustZeroMulT4BankGroup`) accumulating over
     the exact dyadic lattice `Z * 2^-266` (`i576`) with a single IEEE-754 RNE projection
     (`0` general multiplications, `0` batch-size reduction-tree drift on linear layers).

Key Architectural Integrations for vLLM V0 & V1 (`torch.compile` + Piecewise CUDA Graphs):
  - **Opaque `torch.library.custom_op` Registration:** Wraps native Rust/C11/PTX launches
    in `artcog::cb_linear`, `artcog::cb_embed_gather`, and `artcog::t4_exact_linear` with
    `@register_fake` symbolic-shape meta kernels so TorchDynamo / Inductor (`torch.compile`)
    and vLLM piecewise `CUDAGraph` stream capture trace and replay every layer seamlessly.
  - **Zero-Spike CPU Weight Staging:** Allocates temporary raw `ModelWeightParameter`s on
    host CPU during `create_weights()`, letting vLLM's checkpoint loader populate TP shards
    (`QKVParallelLinear`, `MergedColumnParallelLinear`, `RowParallelLinear`,
    `VocabParallelEmbedding`, `ParallelLMHead`) without a `14–16 GiB` uncompressed GPU VRAM
    spike, then compiles and uploads only the compressed `1.25–1.50 B/wt` plan in
    `process_weights_after_loading()`.
  - **Zero-Extra-Byte Tied `VocabParallelEmbedding` + `ParallelLMHead` Sharing:** Detects
    tied embedding/head parameters and shares a single GPU codebook owner across both
    `quant_method.embedding()` (`O(seq_len)` PTX row-gather) and `quant_method.apply()`.
"""

from __future__ import annotations

import gc
import os
import threading
import weakref
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

import zero_mul_bf16 as zm
from _hybrid_embed_head import (
    HybridResidentCodebookEmbedding,
    HybridResidentCodebookSharedLMHead,
)

__all__ = [
    "register",
    "ArtCogLinearHandle",
    "ArtCogEmbedHandle",
    "ArtCogExactLinearHandle",
    "artcog_cb_linear_apply",
    "artcog_cb_embed_gather",
    "artcog_cb_head_apply",
    "artcog_exact_linear_apply",
]


# =========================================================================
# 1. Environment Helpers & Handle Registry for `torch.library.custom_op`
# =========================================================================

_HANDLE_LOCK = threading.Lock()
_NEXT_HANDLE_ID = 1
_LINEAR_HANDLES: Dict[int, "ArtCogLinearHandle"] = {}
_EMBED_HANDLES: Dict[int, "ArtCogEmbedHandle"] = {}
_EXACT_HANDLES: Dict[int, "ArtCogExactLinearHandle"] = {}
_TIED_EMBED_CACHE: "weakref.WeakKeyDictionary[torch.Tensor, ArtCogEmbedHandle]" = (
    weakref.WeakKeyDictionary()
)
_PLUGIN_REGISTERED = False


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _alloc_handle_id() -> int:
    global _NEXT_HANDLE_ID
    with _HANDLE_LOCK:
        hid = _NEXT_HANDLE_ID
        _NEXT_HANDLE_ID += 1
        return hid


class ArtCogLinearHandle:
    """Managed runtime wrapper around a single or row-sharded `HybridResidentCodebookGroup`."""

    def __init__(
        self,
        owner: nn.Module,
        in_features: int,
        out_features: int,
        *,
        baked_bias: bool = False,
    ) -> None:
        self.owner = owner
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.baked_bias = bool(baked_bias)
        self.handle_id = _alloc_handle_id()
        with _HANDLE_LOCK:
            _LINEAR_HANDLES[self.handle_id] = self

    def apply_2d(self, x_2d: torch.Tensor) -> torch.Tensor:
        if isinstance(self.owner, zm.HybridResidentCodebookGroup):
            return self.owner.forward_concat(x_2d)
        return self.owner(x_2d)

    def close(self) -> None:
        with _HANDLE_LOCK:
            _LINEAR_HANDLES.pop(self.handle_id, None)
        close_fn = getattr(self.owner, "close", None)
        if callable(close_fn):
            close_fn()
        elif hasattr(self.owner, "shards"):
            for sh in self.owner.shards:
                s_close = getattr(sh, "close", None)
                if callable(s_close):
                    s_close()


class ArtCogEmbedHandle:
    """Managed runtime wrapper sharing one compressed codebook table across `embedding()` and `apply()`."""

    def __init__(
        self,
        embed_mod: HybridResidentCodebookEmbedding,
        head_mod: HybridResidentCodebookSharedLMHead,
    ) -> None:
        self.embed_mod = embed_mod
        self.head_mod = head_mod
        self.num_embeddings = int(embed_mod.num_embeddings)
        self.embedding_dim = int(embed_mod.embedding_dim)
        self.handle_id = _alloc_handle_id()
        with _HANDLE_LOCK:
            _EMBED_HANDLES[self.handle_id] = self

    def gather_1d(self, ids_1d: torch.Tensor) -> torch.Tensor:
        return self.embed_mod(ids_1d)

    def apply_head_2d(self, x_2d: torch.Tensor) -> torch.Tensor:
        return self.head_mod(x_2d)

    def close(self) -> None:
        with _HANDLE_LOCK:
            _EMBED_HANDLES.pop(self.handle_id, None)
        self.embed_mod.close()


class ArtCogExactLinearHandle:
    """Managed runtime wrapper around zero-multiplier `RustZeroMulT4BankGroup` / `RustZeroMulT4ChunkedLinear`."""

    def __init__(
        self,
        owner: nn.Module,
        in_features: int,
        out_features: int,
        *,
        baked_bias: bool = False,
    ) -> None:
        self.owner = owner
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.baked_bias = bool(baked_bias)
        self.handle_id = _alloc_handle_id()
        with _HANDLE_LOCK:
            _EXACT_HANDLES[self.handle_id] = self

    def apply_2d(self, x_2d: torch.Tensor) -> torch.Tensor:
        if isinstance(self.owner, zm.RustZeroMulT4BankGroup):
            outs, _ = self.owner.forward_all(x_2d)
            out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)
            if self.owner.release_cpu_plan_on_gpu and (self.owner._gpu_plan_by_dev or self.owner._gpu_stream_by_dev):
                self.owner.release_cpu_plan_if_gpu_backed()
            return out
        return self.owner(x_2d)

    def close(self) -> None:
        with _HANDLE_LOCK:
            _EXACT_HANDLES.pop(self.handle_id, None)
        close_fn = getattr(self.owner, "close", None)
        if callable(close_fn):
            close_fn()


# =========================================================================
# 2. `torch.library.custom_op` Registrations (`torch.compile` + CUDAGraph Safe)
# =========================================================================

_HAS_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")

if _HAS_CUSTOM_OP:

    @torch.library.custom_op("artcog::cb_linear", mutates_args=())
    def _cb_linear_custom_op(
        x_2d: torch.Tensor,
        handle_id: int,
        out_features: int,
    ) -> torch.Tensor:
        h = _LINEAR_HANDLES[int(handle_id)]
        out = h.apply_2d(x_2d)
        return out if out.dtype == x_2d.dtype else out.to(dtype=x_2d.dtype)

    @_cb_linear_custom_op.register_fake
    def _cb_linear_custom_op_fake(
        x_2d: torch.Tensor,
        handle_id: int,
        out_features: int,
    ) -> torch.Tensor:
        return x_2d.new_empty((x_2d.shape[0], int(out_features)))

    @torch.library.custom_op("artcog::cb_embed_gather", mutates_args=())
    def _cb_embed_gather_custom_op(
        ids_1d: torch.Tensor,
        handle_id: int,
        hidden_size: int,
        out_dtype_code: int,
    ) -> torch.Tensor:
        h = _EMBED_HANDLES[int(handle_id)]
        out = h.gather_1d(ids_1d)
        target_dt = torch.float16 if int(out_dtype_code) == 1 else torch.bfloat16
        return out if out.dtype == target_dt else out.to(dtype=target_dt)

    @_cb_embed_gather_custom_op.register_fake
    def _cb_embed_gather_custom_op_fake(
        ids_1d: torch.Tensor,
        handle_id: int,
        hidden_size: int,
        out_dtype_code: int,
    ) -> torch.Tensor:
        target_dt = torch.float16 if int(out_dtype_code) == 1 else torch.bfloat16
        return ids_1d.new_empty((ids_1d.shape[0], int(hidden_size)), dtype=target_dt)

    @torch.library.custom_op("artcog::cb_head_linear", mutates_args=())
    def _cb_head_linear_custom_op(
        x_2d: torch.Tensor,
        handle_id: int,
        out_features: int,
    ) -> torch.Tensor:
        h = _EMBED_HANDLES[int(handle_id)]
        out = h.apply_head_2d(x_2d)
        return out if out.dtype == x_2d.dtype else out.to(dtype=x_2d.dtype)

    @_cb_head_linear_custom_op.register_fake
    def _cb_head_linear_custom_op_fake(
        x_2d: torch.Tensor,
        handle_id: int,
        out_features: int,
    ) -> torch.Tensor:
        return x_2d.new_empty((x_2d.shape[0], int(out_features)))

    @torch.library.custom_op("artcog::t4_exact_linear", mutates_args=())
    def _t4_exact_linear_custom_op(
        x_2d: torch.Tensor,
        handle_id: int,
        out_features: int,
    ) -> torch.Tensor:
        h = _EXACT_HANDLES[int(handle_id)]
        out = h.apply_2d(x_2d)
        return out if out.dtype == x_2d.dtype else out.to(dtype=x_2d.dtype)

    @_t4_exact_linear_custom_op.register_fake
    def _t4_exact_linear_custom_op_fake(
        x_2d: torch.Tensor,
        handle_id: int,
        out_features: int,
    ) -> torch.Tensor:
        return x_2d.new_empty((x_2d.shape[0], int(out_features)))


def artcog_cb_linear_apply(
    handle: ArtCogLinearHandle,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute lossless codebook linear projection (`torch.compile` & `CUDAGraph` compatible)."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    in_f = handle.in_features
    out_f = handle.out_features
    x_2d = x.reshape(-1, in_f)
    if int(x_2d.shape[0]) == 0:
        return x.new_empty((*orig_shape[:-1], out_f))
    x_run = x_2d if x_2d.dtype in (torch.bfloat16, torch.float16) else x_2d.to(torch.bfloat16)
    if _HAS_CUSTOM_OP:
        out_2d = torch.ops.artcog.cb_linear(x_run, handle.handle_id, out_f)
    else:
        out_2d = handle.apply_2d(x_run)
    if bias is not None and not handle.baked_bias:
        out_2d = out_2d + bias
    if out_2d.dtype != orig_dtype:
        out_2d = out_2d.to(dtype=orig_dtype)
    return out_2d.reshape(*orig_shape[:-1], out_f)


def artcog_cb_embed_gather(
    handle: ArtCogEmbedHandle,
    input_ids: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Execute lossless compressed `cb10/11/12` row-gather for `VocabParallelEmbedding`."""
    orig_shape = input_ids.shape
    ids_1d = input_ids.reshape(-1)
    if int(ids_1d.numel()) == 0:
        return torch.empty((*orig_shape, handle.embedding_dim), dtype=out_dtype, device=input_ids.device)
    dt_code = 1 if out_dtype == torch.float16 else 0
    if _HAS_CUSTOM_OP:
        out_2d = torch.ops.artcog.cb_embed_gather(ids_1d, handle.handle_id, handle.embedding_dim, dt_code)
    else:
        out_2d = handle.gather_1d(ids_1d)
        if out_2d.dtype != out_dtype:
            out_2d = out_2d.to(dtype=out_dtype)
    return out_2d.reshape(*orig_shape, handle.embedding_dim)


def artcog_cb_head_apply(
    handle: ArtCogEmbedHandle,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute lossless compressed `ParallelLMHead` projection (sharing tied embedding plan at `0` extra bytes)."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    x_2d = x.reshape(-1, handle.embedding_dim)
    if int(x_2d.shape[0]) == 0:
        return x.new_empty((*orig_shape[:-1], handle.num_embeddings))
    x_run = x_2d if x_2d.dtype in (torch.bfloat16, torch.float16) else x_2d.to(torch.bfloat16)
    if _HAS_CUSTOM_OP:
        out_2d = torch.ops.artcog.cb_head_linear(x_run, handle.handle_id, handle.num_embeddings)
    else:
        out_2d = handle.apply_head_2d(x_run)
    if bias is not None:
        out_2d = out_2d + bias
    if out_2d.dtype != orig_dtype:
        out_2d = out_2d.to(dtype=orig_dtype)
    return out_2d.reshape(*orig_shape[:-1], handle.num_embeddings)


def artcog_exact_linear_apply(
    handle: ArtCogExactLinearHandle,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute zero-multiplier `SharedTernaryHornerT4` (`i576` single-rounded) linear projection."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    in_f = handle.in_features
    out_f = handle.out_features
    x_2d = x.reshape(-1, in_f)
    if int(x_2d.shape[0]) == 0:
        return x.new_empty((*orig_shape[:-1], out_f))
    x_bf16 = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
    if _HAS_CUSTOM_OP:
        out_2d = torch.ops.artcog.t4_exact_linear(x_bf16, handle.handle_id, out_f)
    else:
        out_2d = handle.apply_2d(x_bf16)
    if bias is not None and not handle.baked_bias:
        out_2d = out_2d + bias
    if out_2d.dtype != orig_dtype:
        out_2d = out_2d.to(dtype=orig_dtype)
    return out_2d.reshape(*orig_shape[:-1], out_f)


# =========================================================================
# 3. Shared Weight Builders (Used by Both `vllm_artcog` & `sglang_artcog`)
# =========================================================================


def _resolve_target_cuda_device(layer: nn.Module, fallback_tensor: Optional[torch.Tensor] = None) -> torch.device:
    saved = getattr(layer, "_artcog_target_device", None)
    if isinstance(saved, torch.device) and saved.type == "cuda":
        return saved
    if fallback_tensor is not None and fallback_tensor.is_cuda:
        return fallback_tensor.device
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


def _can_bake_layer_bias(layer: nn.Module, bias_param: Optional[torch.Tensor]) -> bool:
    if bias_param is None or int(bias_param.numel()) == 0:
        return False
    if bool(getattr(layer, "skip_bias_add", False)):
        return False
    tp_sz = int(getattr(layer, "tp_size", 1) or 1)
    if tp_sz > 1:
        return False
    return True


def compile_codebook_linear_handle(
    layer: nn.Module,
    *,
    codebook_bits: int = 0,
    auto_promote_cb12: bool = True,
    prefill_cublas_threshold: int = 192,
    compile_threads: int = 0,
    reserve_static_workspace: bool = True,
) -> ArtCogLinearHandle:
    """Compile `layer.weight` (and eligible `layer.bias`) into a GPU-resident `ArtCogLinearHandle`
    and immediately free uncompressed parameter storage.
    """
    w_param = layer.weight
    b_param = getattr(layer, "bias", None)
    target_dev = _resolve_target_cuda_device(layer, w_param)
    dev_idx = int(target_dev.index or 0) if target_dev.type == "cuda" else None
    was_cuda = bool(w_param.is_cuda)

    out_f, in_f = int(w_param.shape[0]), int(w_param.shape[1])
    bake_bias = _can_bake_layer_bias(layer, b_param)
    b_cpu = (
        b_param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if (bake_bias and isinstance(b_param, torch.Tensor))
        else None
    )
    w_cpu = w_param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    # Release raw `2.00 B/wt` storage before uploading compressed `1.25-1.50 B/wt` plan
    layer.weight = nn.Parameter(
        torch.empty((0,), dtype=w_param.dtype, device=target_dev),
        requires_grad=False,
    )
    if bake_bias and isinstance(b_param, torch.Tensor):
        layer.register_parameter("bias", None)
    elif isinstance(b_param, torch.Tensor) and not b_param.is_cuda and target_dev.type == "cuda":
        layer.bias = nn.Parameter(b_param.detach().to(device=target_dev), requires_grad=False)
    del w_param
    if was_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()

    allow_promo = bool(auto_promote_cb12)
    if allow_promo and dev_idx is not None and int(codebook_bits) == 0:
        try:
            free_b, total_b = torch.cuda.mem_get_info(dev_idx)
            # Disable cb12 speed promotion automatically if free physical VRAM is tight (< 2.5 GiB left)
            if int(free_b) < int(2.5 * (1024 ** 3)) or int(total_b) <= int(13.0 * (1024 ** 3)):
                allow_promo = False
        except Exception:
            pass

    num_w = out_f * in_f
    if num_w > zm.MAX_SINGLE_CB12_WEIGHTS:
        owner: nn.Module = zm.HybridResidentCodebookChunkedLinear(
            w_cpu,
            b_cpu,
            codebook_bits=int(codebook_bits),
            auto_promote_cb12=allow_promo,
            max_shard_weights=zm.MAX_SINGLE_CB12_WEIGHTS,
            backend="cuda" if dev_idx is not None else "auto",
            compile_threads=int(compile_threads),
            release_cpu_plan_on_gpu=True,
            preload_cuda_device=dev_idx,
            prefill_cublas_threshold=int(prefill_cublas_threshold),
        )
    else:
        owner = zm.HybridResidentCodebookGroup(
            [w_cpu],
            [b_cpu],
            codebook_bits=int(codebook_bits),
            auto_promote_cb12=allow_promo,
            backend="cuda" if dev_idx is not None else "auto",
            compile_threads=int(compile_threads),
            release_cpu_plan_on_gpu=True,
            preload_cuda_device=dev_idx,
            prefill_cublas_threshold=int(prefill_cublas_threshold),
        )
    del w_cpu, b_cpu

    if reserve_static_workspace and dev_idx is not None and int(prefill_cublas_threshold) > 0:
        row_chunk = min(out_f, 4096)
        zm.reserve_static_prefill_workspace(dev_idx, in_f, row_chunk_max=row_chunk)

    handle = ArtCogLinearHandle(owner, in_f, out_f, baked_bias=bake_bias)
    weakref.finalize(layer, handle.close)
    return handle


def compile_codebook_embed_or_head_handle(
    layer: nn.Module,
    *,
    codebook_bits: int = 0,
    auto_promote_cb12: bool = False,
    prefill_cublas_threshold: int = 192,
    compile_threads: int = 0,
    reserve_static_workspace: bool = True,
) -> ArtCogEmbedHandle:
    """Compile `VocabParallelEmbedding` or `ParallelLMHead` into a shared `ArtCogEmbedHandle`.

    When `ParallelLMHead.tie_weights(embed_tokens)` tied `lm_head.weight = embed_tokens.weight`,
    reuses the exact same `ArtCogEmbedHandle` with `0` extra GPU VRAM bytes and `0` re-compilation!
    """
    w_param = layer.weight
    existing = getattr(w_param, "_artcog_shared_embed_handle", None)
    if isinstance(existing, ArtCogEmbedHandle):
        return existing
    cached = _TIED_EMBED_CACHE.get(w_param)
    if isinstance(cached, ArtCogEmbedHandle):
        return cached

    target_dev = _resolve_target_cuda_device(layer, w_param)
    dev_idx = int(target_dev.index or 0) if target_dev.type == "cuda" else None
    was_cuda = bool(w_param.is_cuda)
    orig_dtype = w_param.dtype

    vocab_part, hidden_sz = int(w_param.shape[0]), int(w_param.shape[1])
    w_cpu = w_param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    # Preserve `w_param` Python object identity so a downstream tied `ParallelLMHead` (`self.weight is embed.weight`)
    # immediately finds `_artcog_shared_embed_handle` while freeing the raw `[V, H]` storage right now!
    placeholder = nn.Parameter(
        torch.empty((0,), dtype=orig_dtype, device=target_dev),
        requires_grad=False,
    )
    w_param.data = placeholder.data
    if was_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()

    b_param = getattr(layer, "bias", None)
    if isinstance(b_param, torch.Tensor) and not b_param.is_cuda and target_dev.type == "cuda":
        layer.bias = nn.Parameter(b_param.detach().to(device=target_dev), requires_grad=False)

    embed_mod = HybridResidentCodebookEmbedding.from_weight(
        w_cpu,
        padding_idx=None,
        output_dtype=orig_dtype if orig_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
        backend="cuda" if dev_idx is not None else "auto",
        compile_threads=int(compile_threads),
        release_cpu_plan_on_gpu=True,
        preload_cuda_device=dev_idx,
        prefill_cublas_threshold=int(prefill_cublas_threshold),
        codebook_bits=int(codebook_bits),
        auto_promote_cb12=bool(auto_promote_cb12),
    )
    del w_cpu
    head_mod = HybridResidentCodebookSharedLMHead.from_shared_embedding(
        embed_mod,
        bias=None,
        prefill_cublas_threshold=int(prefill_cublas_threshold),
    )
    if reserve_static_workspace and dev_idx is not None and int(prefill_cublas_threshold) > 0:
        row_chunk = min(vocab_part, 4096)
        zm.reserve_static_prefill_workspace(dev_idx, hidden_sz, row_chunk_max=row_chunk)

    handle = ArtCogEmbedHandle(embed_mod, head_mod)
    try:
        setattr(w_param, "_artcog_shared_embed_handle", handle)
        _TIED_EMBED_CACHE[w_param] = handle
    except Exception:
        pass
    weakref.finalize(w_param, handle.close)
    return handle


def compile_exact_t4_linear_handle(
    layer: nn.Module,
    *,
    compile_threads: int = 0,
) -> ArtCogExactLinearHandle:
    """Compile `layer.weight` into a zero-multiplier `SharedTernaryHornerT4` (`i576`) GPU handle."""
    w_param = layer.weight
    b_param = getattr(layer, "bias", None)
    target_dev = _resolve_target_cuda_device(layer, w_param)
    dev_idx = int(target_dev.index or 0) if target_dev.type == "cuda" else None
    was_cuda = bool(w_param.is_cuda)

    out_f, in_f = int(w_param.shape[0]), int(w_param.shape[1])
    bake_bias = _can_bake_layer_bias(layer, b_param)
    b_cpu = (
        b_param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if (bake_bias and isinstance(b_param, torch.Tensor))
        else None
    )
    w_cpu = w_param.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    layer.weight = nn.Parameter(
        torch.empty((0,), dtype=w_param.dtype, device=target_dev),
        requires_grad=False,
    )
    if bake_bias and isinstance(b_param, torch.Tensor):
        layer.register_parameter("bias", None)
    elif isinstance(b_param, torch.Tensor) and not b_param.is_cuda and target_dev.type == "cuda":
        layer.bias = nn.Parameter(b_param.detach().to(device=target_dev), requires_grad=False)
    del w_param
    if was_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()

    num_w = out_f * in_f
    if num_w > zm.MAX_SINGLE_PLAN_WEIGHTS:
        owner: nn.Module = zm.RustZeroMulT4ChunkedLinear(
            w_cpu,
            b_cpu,
            max_shard_weights=zm.MAX_SINGLE_PLAN_WEIGHTS,
            backend="cuda" if dev_idx is not None else "auto",
            compile_threads=int(compile_threads),
            release_cpu_plan_on_gpu=True,
        )
        if dev_idx is not None:
            dummy_x = torch.zeros((1, in_f), dtype=torch.bfloat16, device=target_dev)
            _ = owner(dummy_x)
            del dummy_x
            for sh in owner.shards:
                if hasattr(sh, "release_cpu_plan_if_gpu_backed"):
                    sh.release_cpu_plan_if_gpu_backed()
    else:
        owner = zm.RustZeroMulT4BankGroup(
            [w_cpu],
            [b_cpu],
            backend="cuda" if dev_idx is not None else "auto",
            compile_threads=int(compile_threads),
            release_cpu_plan_on_gpu=True,
        )
        if dev_idx is not None:
            dummy_x = torch.zeros((1, in_f), dtype=torch.bfloat16, device=target_dev)
            _ = owner.forward_all(dummy_x)
            del dummy_x
            owner.release_cpu_plan_if_gpu_backed()
    del w_cpu, b_cpu

    handle = ArtCogExactLinearHandle(owner, in_f, out_f, baked_bias=bake_bias)
    weakref.finalize(layer, handle.close)
    return handle


# =========================================================================
# 4. Top-Level Picklable vLLM Config & Method Classes (`spawn`-Safe for V1 EngineCore)
# =========================================================================

_VLLM_COMPILE_COUNTER = [0]

try:
    from vllm.model_executor.layers.linear import (
        LinearBase as _VllmLinearBase,
        UnquantizedLinearMethod as _VllmUnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS as _VLLM_QUANTIZATION_METHODS,
        register_quantization_config as _vllm_register_quantization_config,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig as _VllmQuantizationConfig,
        QuantizeMethodBase as _VllmQuantizeMethodBase,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod as _VllmUnquantizedEmbeddingMethod,
        VocabParallelEmbedding as _VllmVocabParallelEmbedding,
    )

    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False


if _HAS_VLLM:

    class ArtCogVllmLinearMethod(_VllmUnquantizedLinearMethod):
        """Drop-in vLLM `LinearMethodBase` packing TP shards into `0-ULP` lossless GPU codebooks."""

        # We compile directly from CPU-staged weights into compressed GPU VRAM plans without
        # requiring vLLM's `device_loading_context` to shuttle raw weights to GPU and back.
        requires_device_loading = False

        def __init__(self, quant_config: Any, prefix: str = "") -> None:
            super().__init__()
            self.quant_config = quant_config
            self.prefix = prefix

        def create_weights(
            self,
            layer: torch.nn.Module,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            if torch.cuda.is_available():
                layer._artcog_target_device = torch.device(f"cuda:{torch.cuda.current_device()}")
            if self.quant_config.cpu_stage_weights:
                with torch.device("cpu"):
                    super().create_weights(layer, *args, **kwargs)
            else:
                super().create_weights(layer, *args, **kwargs)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            if hasattr(layer, "_artcog_linear_handle") or hasattr(layer, "_artcog_exact_handle"):
                return
            if self.quant_config.is_exact_zero_mul:
                layer._artcog_exact_handle = compile_exact_t4_linear_handle(
                    layer,
                    compile_threads=self.quant_config.compile_threads,
                )
            else:
                layer._artcog_linear_handle = compile_codebook_linear_handle(
                    layer,
                    codebook_bits=self.quant_config.codebook_bits,
                    auto_promote_cb12=self.quant_config.auto_promote_cb12,
                    prefill_cublas_threshold=self.quant_config.prefill_cublas_threshold,
                    compile_threads=self.quant_config.compile_threads,
                    reserve_static_workspace=True,
                )
            _VLLM_COMPILE_COUNTER[0] += 1
            if (_VLLM_COMPILE_COUNTER[0] % 16) == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if self.quant_config.is_exact_zero_mul:
                return artcog_exact_linear_apply(layer._artcog_exact_handle, x, bias)
            return artcog_cb_linear_apply(layer._artcog_linear_handle, x, bias)

    class ArtCogVllmEmbeddingMethod(_VllmUnquantizedEmbeddingMethod):
        """Drop-in vLLM embedding & `ParallelLMHead` method sharing `0-ULP` compressed codebook plans."""

        requires_device_loading = False

        def __init__(self, quant_config: Any, prefix: str = "") -> None:
            super().__init__()
            self.quant_config = quant_config
            self.prefix = prefix

        def create_weights(
            self,
            layer: torch.nn.Module,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            if torch.cuda.is_available():
                layer._artcog_target_device = torch.device(f"cuda:{torch.cuda.current_device()}")
            if self.quant_config.cpu_stage_weights:
                with torch.device("cpu"):
                    super().create_weights(layer, *args, **kwargs)
            else:
                super().create_weights(layer, *args, **kwargs)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            if hasattr(layer, "_artcog_embed_handle"):
                return
            layer._artcog_embed_handle = compile_codebook_embed_or_head_handle(
                layer,
                codebook_bits=self.quant_config.codebook_bits,
                auto_promote_cb12=self.quant_config.auto_promote_cb12,
                prefill_cublas_threshold=self.quant_config.prefill_cublas_threshold,
                compile_threads=self.quant_config.compile_threads,
                reserve_static_workspace=True,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
            out_dt = getattr(layer, "params_dtype", torch.bfloat16)
            if out_dt not in (torch.bfloat16, torch.float16):
                out_dt = torch.bfloat16
            return artcog_cb_embed_gather(layer._artcog_embed_handle, input_, out_dtype=out_dt)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            return artcog_cb_head_apply(layer._artcog_embed_handle, x, bias=bias)

    class _BaseArtCogQuantConfig(_VllmQuantizationConfig):
        METHOD_NAME = "artcog_cb"
        DEFAULT_BITS = 0
        DEFAULT_AUTO_PROMOTE_CB12 = True
        IS_EXACT_ZERO_MUL = False

        def __init__(
            self,
            *,
            codebook_bits: Optional[int] = None,
            auto_promote_cb12: Optional[bool] = None,
            prefill_cublas_threshold: Optional[int] = None,
            compress_embeddings: Optional[bool] = None,
            cpu_stage_weights: Optional[bool] = None,
            compile_threads: Optional[int] = None,
        ) -> None:
            super().__init__()
            self.is_exact_zero_mul = bool(self.IS_EXACT_ZERO_MUL)
            self.codebook_bits = (
                _env_int("ARTCOG_VLLM_CODEBOOK_BITS", self.DEFAULT_BITS)
                if codebook_bits is None
                else int(codebook_bits)
            )
            self.auto_promote_cb12 = (
                _env_bool("ARTCOG_VLLM_AUTO_PROMOTE_CB12", self.DEFAULT_AUTO_PROMOTE_CB12)
                if auto_promote_cb12 is None
                else bool(auto_promote_cb12)
            )
            self.prefill_cublas_threshold = (
                _env_int("ARTCOG_VLLM_PREFILL_THRESHOLD", 192)
                if prefill_cublas_threshold is None
                else int(prefill_cublas_threshold)
            )
            self.compress_embeddings = (
                _env_bool("ARTCOG_VLLM_COMPRESS_EMBED", not self.is_exact_zero_mul)
                if compress_embeddings is None
                else bool(compress_embeddings)
            )
            self.cpu_stage_weights = (
                _env_bool("ARTCOG_VLLM_CPU_STAGE", True)
                if cpu_stage_weights is None
                else bool(cpu_stage_weights)
            )
            self.compile_threads = (
                _env_int("ARTCOG_VLLM_COMPILE_THREADS", 0)
                if compile_threads is None
                else int(compile_threads)
            )

        def get_name(self) -> str:
            return self.METHOD_NAME

        def get_supported_act_dtypes(self) -> List[torch.dtype]:
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 70

        @staticmethod
        def get_config_filenames() -> List[str]:
            # Returning `[]` (matching vLLM's `Fp8Config.get_config_filenames()`) tells
            # `weight_utils.get_quant_config()` that no separate pre-quantized sidecar JSON is
            # required on disk—avoiding `endswith` collisions with `generation_config.json` and
            # `tokenizer_config.json` while passing `hf_config` straight to `from_config()`.
            return []

        @classmethod
        def from_config(cls, config: Dict[str, Any]) -> "_BaseArtCogQuantConfig":
            raw = config or {}
            sub = raw.get("quantization_config")
            cfg = sub if isinstance(sub, dict) else raw
            return cls(
                codebook_bits=cfg.get("artcog_codebook_bits", cfg.get("codebook_bits")),
                auto_promote_cb12=cfg.get("artcog_auto_promote_cb12", cfg.get("auto_promote_cb12")),
                prefill_cublas_threshold=cfg.get(
                    "artcog_prefill_cublas_threshold", cfg.get("prefill_cublas_threshold")
                ),
                compress_embeddings=cfg.get("artcog_compress_embeddings", cfg.get("compress_embeddings")),
                cpu_stage_weights=cfg.get("artcog_cpu_stage_weights", cfg.get("cpu_stage_weights")),
                compile_threads=cfg.get("artcog_compile_threads", cfg.get("compile_threads")),
            )

        def get_quant_method(
            self,
            layer: torch.nn.Module,
            prefix: str,
        ) -> Optional[_VllmQuantizeMethodBase]:
            if isinstance(layer, _VllmLinearBase):
                return ArtCogVllmLinearMethod(self, prefix=prefix)
            if (
                self.compress_embeddings
                and not self.is_exact_zero_mul
                and isinstance(layer, _VllmVocabParallelEmbedding)
            ):
                return ArtCogVllmEmbeddingMethod(self, prefix=prefix)
            return None

    class ArtCogCbQuantConfig(_BaseArtCogQuantConfig):
        METHOD_NAME = "artcog_cb"
        DEFAULT_BITS = 0
        DEFAULT_AUTO_PROMOTE_CB12 = True
        IS_EXACT_ZERO_MUL = False

    class ArtCogCb11QuantConfig(_BaseArtCogQuantConfig):
        METHOD_NAME = "artcog_cb11"
        DEFAULT_BITS = 0
        DEFAULT_AUTO_PROMOTE_CB12 = False
        IS_EXACT_ZERO_MUL = False

    class ArtCogExactQuantConfig(_BaseArtCogQuantConfig):
        METHOD_NAME = "artcog_exact"
        DEFAULT_BITS = 0
        DEFAULT_AUTO_PROMOTE_CB12 = False
        IS_EXACT_ZERO_MUL = True


def register() -> None:
    """vLLM general-plugin entry point registering `artcog_cb`, `artcog_cb11`, and `artcog_exact`."""
    global _PLUGIN_REGISTERED
    if _PLUGIN_REGISTERED:
        return

    # Ensure vLLM V1 spawns `EngineCore` cleanly even if caller queried CUDA/NVML beforehand.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    if not _HAS_VLLM:
        return

    for name, cls in (
        ("artcog_cb", ArtCogCbQuantConfig),
        ("artcog_cb11", ArtCogCb11QuantConfig),
        ("artcog_exact", ArtCogExactQuantConfig),
    ):
        if name not in _VLLM_QUANTIZATION_METHODS:
            _vllm_register_quantization_config(name)(cls)

    _PLUGIN_REGISTERED = True
