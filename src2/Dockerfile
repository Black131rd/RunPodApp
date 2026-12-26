FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git build-essential cmake curl && \
    rm -rf /var/lib/apt/lists/*

# Build llama.cpp with CUDA
RUN git clone https://github.com/ggml-org/llama.cpp.git
WORKDIR /app/llama.cpp

# IMPORTANT: use GGML_CUDA (LLAMA_CUDA is deprecated)
RUN cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON

RUN cmake --build build -j

# RunPod persistent storage path
ENV MODEL_PATH=/workspace/model.gguf
ENV PORT=8080

EXPOSE 8080

CMD ["bash", "-lc", "./build/bin/llama-server --model ${MODEL_PATH} --host 0.0.0.0 --port ${PORT} --ctx-size 8192 --n-gpu-layers 999"]
