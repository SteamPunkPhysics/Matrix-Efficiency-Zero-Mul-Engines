"""ArtCog Out-of-Tree SGLang Quantization Plugin & Server Wrapper (`sglang_artcog`).

Shares the exact same `torch.library.custom_op` + zero-spike CPU-staged compressed codebook
(`artcog_cb`, `artcog_cb11`) and zero-multiplier `SharedTernaryHornerT4` (`artcog_exact`)
runtime in `vllm_artcog.py` to hook directly into SGLang's `QUANTIZATION_METHODS` registry.

Usage:
  1. Launch an SGLang OpenAI-compatible server on any unmodified BF16 HuggingFace model:
     ```bash
     python -m sglang_artcog --model-path Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --quantization artcog_cb
     ```
  2. Or programmatically before constructing `sglang.Engine`:
     ```python
     import sglang_artcog
     sglang_artcog.register()
     ```
"""

from __future__ import annotations

import gc
import runpy
import sys
from typing import Any, Dict, List, Optional

import torch

from vllm_artcog import (
    _env_bool,
    _env_int,
    artcog_cb_embed_gather,
    artcog_cb_head_apply,
    artcog_cb_linear_apply,
    artcog_exact_linear_apply,
    compile_codebook_embed_or_head_handle,
    compile_codebook_linear_handle,
    compile_exact_t4_linear_handle,
)

__all__ = ["register"]

_SGLANG_REGISTERED = False
_SGLANG_COMPILE_COUNTER = [0]

try:
    import sglang.srt.layers.quantization as _sgl_quant
    from sglang.srt.layers.linear import (
        LinearBase as _SglLinearBase,
        UnquantizedLinearMethod as _SglUnquantizedLinearMethod,
    )
    from sglang.srt.layers.quantization.base_config import (
        QuantizationConfig as _SglQuantizationConfig,
        QuantizeMethodBase as _SglQuantizeMethodBase,
    )
    from sglang.srt.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod as _SglUnquantizedEmbeddingMethod,
        VocabParallelEmbedding as _SglVocabParallelEmbedding,
    )

    _HAS_SGLANG = True
except ImportError:
    _HAS_SGLANG = False


if _HAS_SGLANG:

    class ArtCogSglangLinearMethod(_SglUnquantizedLinearMethod):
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
            _SGLANG_COMPILE_COUNTER[0] += 1
            if (_SGLANG_COMPILE_COUNTER[0] % 16) == 0:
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

    class ArtCogSglangEmbeddingMethod(_SglUnquantizedEmbeddingMethod):
        requires_device_loading = False

        def __init__(self, quant_config: Any, prefix: str = "") -> None:
            super().__init__()
            self.quant_config = quant_config
            self.prefix = prefix

        def create_weights(self, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> None:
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

    class _BaseArtCogSglangConfig(_SglQuantizationConfig):
        METHOD_NAME = "artcog_cb"
        DEFAULT_BITS = 0
        DEFAULT_AUTO_PROMOTE_CB12 = True
        IS_EXACT_ZERO_MUL = False

        def __init__(self) -> None:
            super().__init__()
            self.is_exact_zero_mul = bool(self.IS_EXACT_ZERO_MUL)
            self.codebook_bits = _env_int("ARTCOG_VLLM_CODEBOOK_BITS", self.DEFAULT_BITS)
            self.auto_promote_cb12 = _env_bool(
                "ARTCOG_VLLM_AUTO_PROMOTE_CB12", self.DEFAULT_AUTO_PROMOTE_CB12
            )
            self.prefill_cublas_threshold = _env_int("ARTCOG_VLLM_PREFILL_THRESHOLD", 192)
            self.compress_embeddings = _env_bool(
                "ARTCOG_VLLM_COMPRESS_EMBED", not self.is_exact_zero_mul
            )
            self.cpu_stage_weights = _env_bool("ARTCOG_VLLM_CPU_STAGE", True)
            self.compile_threads = _env_int("ARTCOG_VLLM_COMPILE_THREADS", 0)

        def get_name(self) -> str:
            return self.METHOD_NAME

        def get_supported_act_dtypes(self) -> List[torch.dtype]:
            return [torch.bfloat16, torch.float16]

        @classmethod
        def get_min_capability(cls) -> int:
            return 70

        @staticmethod
        def get_config_filenames() -> List[str]:
            return []

        @classmethod
        def from_config(cls, config: Dict[str, Any]) -> "_BaseArtCogSglangConfig":
            _ = config
            return cls()

        def get_quant_method(
            self,
            layer: torch.nn.Module,
            prefix: str,
        ) -> Optional[_SglQuantizeMethodBase]:
            if isinstance(layer, _SglLinearBase):
                return ArtCogSglangLinearMethod(self, prefix=prefix)
            if (
                self.compress_embeddings
                and not self.is_exact_zero_mul
                and isinstance(layer, _SglVocabParallelEmbedding)
            ):
                return ArtCogSglangEmbeddingMethod(self, prefix=prefix)
            return None

    class ArtCogSglangCbConfig(_BaseArtCogSglangConfig):
        METHOD_NAME = "artcog_cb"
        DEFAULT_BITS = 0
        DEFAULT_AUTO_PROMOTE_CB12 = True
        IS_EXACT_ZERO_MUL = False

    class ArtCogSglangCb11Config(_BaseArtCogSglangConfig):
        METHOD_NAME = "artcog_cb11"
        DEFAULT_BITS = 0
        DEFAULT_AUTO_PROMOTE_CB12 = False
        IS_EXACT_ZERO_MUL = False

    class ArtCogSglangExactConfig(_BaseArtCogSglangConfig):
        METHOD_NAME = "artcog_exact"
        DEFAULT_BITS = 0
        DEFAULT_AUTO_PROMOTE_CB12 = False
        IS_EXACT_ZERO_MUL = True


def register() -> bool:
    """Register `artcog_cb`, `artcog_cb11`, and `artcog_exact` into SGLang's quantization table."""
    global _SGLANG_REGISTERED
    if _SGLANG_REGISTERED:
        return True
    if not _HAS_SGLANG:
        return False

    reg_map = getattr(_sgl_quant, "QUANTIZATION_METHODS", None)
    if isinstance(reg_map, dict):
        reg_map["artcog_cb"] = ArtCogSglangCbConfig
        reg_map["artcog_cb11"] = ArtCogSglangCb11Config
        reg_map["artcog_exact"] = ArtCogSglangExactConfig

    _SGLANG_REGISTERED = True
    return True


def _main() -> None:
    if not register():
        raise SystemExit(
            "sglang is not installed in this Python environment. Install `pip install sglang` first."
        )
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    _main()
