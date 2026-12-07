#!/bin/bash
# 每个精度在各自的显卡上生成一张单字图，记录 sd-cli 进程的峰值显存和采样时间。在仓库根目录运行。
# 用法：bash measure_vram.sh [边长=1024] [sd-cli 额外参数]
# 例：bash measure_vram.sh 2048 --vae-tiling
set -eu
SIZE=${1:-1024}
EXTRA=${2:-}
OUT=runs/vram
QUANTS=(F16 Q8_0 Q4_K_M Q2_K)
PROMPT='白色背景上，用黑色楷体端正地写着一个大大的汉字“警”，字居中，画面中没有其他任何文字或图案。'
mkdir -p "$OUT"

process_memory() {
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
    awk -F', ' -v pid="$1" '$1 == pid { print $2 }'
}

measure() {
  local gpu=$1 q=$2 tag="${2}_${SIZE}" peak=0 used
  CUDA_VISIBLE_DEVICES=$gpu stable-diffusion.cpp/build/bin/sd-cli \
    --diffusion-model "models/qwen-image-2.1-$q.gguf" \
    --vae models/qwen_image_2.1_vae_bf16.safetensors \
    --llm models/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf \
    -p "$PROMPT" --steps 40 --cfg-scale 1.0 --sampling-method euler \
    -W "$SIZE" -H "$SIZE" --diffusion-fa --seed 42 $EXTRA \
    -o "$OUT/$tag.png" > "$OUT/log_$tag.log" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    used=$(process_memory "$pid")
    if [ -n "$used" ] && [ "$used" -gt "$peak" ]; then peak=$used; fi
    sleep 0.1
  done
  wait "$pid"
  local secs
  secs=$(grep -o 'sampling completed, taking [0-9.]*s' "$OUT/log_$tag.log" | grep -o '[0-9.]*')
  awk -v q="$q" -v s="$SIZE" -v m="$peak" -v t="$secs" 'BEGIN { printf "%s\t%s\t%.1f\t%s\n", q, s, m / 1024, t }'
}

printf 'quant\tsize\tpeak_gb\tsampling_s\n'
for i in "${!QUANTS[@]}"; do
  measure "$i" "${QUANTS[$i]}" &
done
wait
