#!/bin/bash
# 建 OCR 环境：Python 3.10 + paddlepaddle-gpu 3.0.0（CUDA 11.8）+ paddleocr 3.0.3。需要 micromamba。
set -eu
micromamba create -y -n ocr -c conda-forge python=3.10
PY=$(micromamba run -n ocr which python)
"$PY" -m pip install https://paddle-whl.bj.bcebos.com/stable/cu118/paddlepaddle-gpu/paddlepaddle_gpu-3.0.0-cp310-cp310-linux_x86_64.whl
"$PY" -m pip install paddleocr==3.0.3
"$PY" -c "import paddle; paddle.utils.run_check()"
echo "PY=$PY"
