# 推理使用说明

用 stable-diffusion.cpp 在四种 GGUF 精度（F16 / Q8_0 / Q4_K_M / Q2_K）下运行 Qwen-Image-2.1 生成中文文字图片，并用 llama.cpp 运行 Qwen3-VL-8B 读图。

## 环境

- Linux，NVIDIA GPU（我们用 RTX 4090 24 GB），CUDA 12，cmake，git，Python 3。
- 磁盘约 40 GB（四种精度的模型加文本编码器和 VAE）。

## 1. 安装

```bash
git clone <hanzi-image-bench 仓库地址> hanzi-image-bench
cd hanzi-image-bench
cp -r <本压缩包解压出的 code 目录> code
QUANTS="F16 Q8_0 Q4_K_M Q2_K" CUDA_ARCH=89 bash scripts/setup.sh
```

`setup.sh` 下载模型到 `models/`，并编译 `stable-diffusion.cpp/build/bin/sd-cli`。`CUDA_ARCH` 按显卡填写（RTX 4090 为 89）。

## 2. 生成一张图

```bash
stable-diffusion.cpp/build/bin/sd-cli \
  --diffusion-model models/qwen-image-2.1-Q4_K_M.gguf \
  --vae models/qwen_image_2.1_vae_bf16.safetensors \
  --llm models/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf \
  -p '白色背景上，用黑色楷体端正地写着一个大大的汉字“警”，字居中，画面中没有其他任何文字或图案。' \
  --steps 40 --cfg-scale 1.0 --sampling-method euler --diffusion-fa --seed 42 \
  -W 1024 -H 1024 -o jing.png
```

- 换精度：把 `Q4_K_M` 换成 `F16`、`Q8_0` 或 `Q2_K`。
- 大于 1024 的尺寸加 `--vae-tiling`；显存仍不够再加 `--clip-on-cpu`。
- 其他任务的提示词在 `data/<题库>/eval.csv` 的“提示词”列。

## 3. 跑完整基准

```bash
bash code/generate.sh
```

任务 1–4、四种精度共 2,492 张图，自动使用所有显卡（每卡一个进程）。中断后重新运行会跳过已生成的图。输出在 `out*/`，每张图的耗时记录在 `out*/manifest_g<卡号>.tsv`。

## 4. 时间和显存

```bash
python3 code/sampling_time.py          # 按日志统计每个任务、每个精度的平均采样时间
bash code/measure_vram.sh              # 1024×1024，每个精度一张图的峰值显存
bash code/measure_vram.sh 2048 --vae-tiling
```

单张 RTX 4090 上的参考值（单字 1024×1024，40 步）：

| 精度 | 权重 | 峰值显存 | 采样时间 |
| --- | --- | --- | --- |
| F16 | 14.2 GB | 22.8 GB | 21.7 s |
| Q8_0 | 7.6 GB | 16.6 GB | 20.1 s |
| Q4_K_M | 4.2 GB | 13.4 GB | 20.7 s |
| Q2_K | 2.5 GB | 11.8 GB | 25.6 s |

峰值显存包括文本编码器、扩散模型和 VAE。2048×2048 下 F16 需要 23.5 GB，接近 24 GB 显卡的上限。

## 5. Qwen3-VL 读图

```bash
bash code/setup_read.sh
llama.cpp/build/bin/llama-server \
  -m models/qwen3vl/Qwen3-VL-8B-Instruct-Q4_K_M.gguf \
  --mmproj models/qwen3vl/mmproj-F16.gguf \
  -ngl 999 -c 24576 -fa on --port 8080
```

另开一个终端提问：

```bash
IMG=$(base64 -w0 jing.png)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMG"'"}},
    {"type": "text", "text": "图中写的是什么字？\n只输出答案本身，不要解释。"}]}],
  "temperature": 0, "top_k": 1, "seed": 42, "max_tokens": 256}'
```

完整读图评测（120 题 × 5 种精度）：`python3 code/read_fetch_images.py`，然后 `python3 code/read_eval.py`、`python3 code/read_score.py`。

其余评测和分析步骤见 `code/README.md`。
