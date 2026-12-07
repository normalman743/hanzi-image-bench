#!/bin/bash
# 读图评测的准备：下载 Qwen3-VL-8B 各精度 GGUF，编译 llama.cpp（CUDA，RTX 4090 = sm_89）。在仓库根目录运行。
set -eu
BASE=https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/resolve/main
mkdir -p models/qwen3vl
for f in mmproj-F16 Qwen3-VL-8B-Instruct-BF16 Qwen3-VL-8B-Instruct-Q8_0 Qwen3-VL-8B-Instruct-Q4_K_M \
         Qwen3-VL-8B-Instruct-Q2_K; do
  curl -sSL -C - --retry 5 -o "models/qwen3vl/$f.gguf" "$BASE/$f.gguf"
done
ln -sf ../Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf models/qwen3vl/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf

[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build llama.cpp/build -j --target llama-server
git -C llama.cpp rev-parse HEAD
