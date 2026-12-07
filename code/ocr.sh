#!/bin/bash
# 四卡并行跑 OCR，再打分。在仓库根目录运行；PY 指向装了 paddleocr 的 Python（见 setup_ocr.sh）。
set -eu
PY=${PY:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
export PADDLE_PDX_MODEL_SOURCE=BOS
mkdir -p runs/ocr
for g in 0 1 2 3; do
  "$PY" "$HERE/ocr_run.py" "$g" 4 > "runs/ocr/log_g$g.txt" 2>&1 &
done
wait
"$PY" "$HERE/ocr_score.py"
