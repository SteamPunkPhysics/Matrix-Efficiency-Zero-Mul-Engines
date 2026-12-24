# Production Drop-In vLLM OpenAI Server Image with Lossless ArtCog Codebook & Zero-Mul Plugins
#
# Build from repository root:
#   docker build -f benchmarks/vllm-serving/Dockerfile -t vllm-artcog:latest .
#
# Run any unmodified BF16 HuggingFace checkpoint with 0-ULP lossless weight compression
# (+80.3%..+89.5% extra PagedAttention KV-cache capacity on 7B, faster B=1..16 & 48-tenant serving, 12 GB 7B fit):
#   docker run --gpus all -p 8000:8000 --ipc=host vllm-artcog:latest \
#     --model Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --quantization artcog_cb
#
# Or max-KV-cache / 12 GB fit mode (`--quantization artcog_cb11`) or zero-multiplier
# batch-invariant eval/RL mode (`--quantization artcog_exact`):
#   docker run --gpus all -p 8000:8000 --ipc=host vllm-artcog:latest \
#     --model Qwen/Qwen2.5-3B-Instruct --dtype bfloat16 --quantization artcog_exact

FROM vllm/vllm-openai:latest

ENV VLLM_WORKER_MULTIPROC_METHOD=spawn

# Shipped precompiled SM 7.0+ / SM 8.0+ PTX installs without requiring nightly Rust or nvptx64;
# if building from a fresh git clone where `build/libzero_mul_bf16_rust.so` is gitignored,
# a minimal stable `rustup` toolchain compiles the host `.so` and cleans up in the same layer.
COPY code /opt/artcog/code
COPY rust_backend /opt/artcog/rust_backend

RUN apt-get update && apt-get install -y --no-install-recommends build-essential python3-dev curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && if [ ! -f /opt/artcog/rust_backend/build/libzero_mul_bf16_rust.so ]; then \
         curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable \
         && PATH="/root/.cargo/bin:${PATH}" bash /opt/artcog/rust_backend/build.sh \
         && rm -rf /root/.cargo /root/.rustup /opt/artcog/rust_backend/target; \
       fi \
    && python3 -m pip install --no-cache-dir "/opt/artcog/rust_backend" \
    && python3 -c "import zero_mul_bf16, vllm_artcog; vllm_artcog.register(); print('ArtCog vLLM plugin ready:', zero_mul_bf16.is_gpu_ptx_available())"
