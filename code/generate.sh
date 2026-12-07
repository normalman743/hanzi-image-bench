#!/bin/bash
# 生成任务 1–4 的全部图片。在仓库根目录运行。
# 单字 1024×1024；招牌、多区域、整页用题库默认尺寸，并开 --vae-tiling。
set -eu
QUANTS="Q8_0 Q4_K_M Q2_K F16"

{
  echo "host: $(hostname)  gpus: $(nvidia-smi -L | sed 's/ (UUID.*//' | tr '\n' ';')"
  echo "repo commit: $(git rev-parse HEAD)"
  echo "quants: $QUANTS; seed 42; 40 steps; cfg 1.0; euler"
  echo "started: $(date)"
} > run_info.txt

QUANTS="$QUANTS" W=1024 H=1024 bash scripts/gen.sh chars/all.tsv
for bank in simple-scene-text multi-region-text full-page-text; do
  python3 scripts/gen_csv.py "data/$bank/eval.csv" --quants "$QUANTS" --extra=--vae-tiling
done

echo "finished: $(date)" >> run_info.txt
