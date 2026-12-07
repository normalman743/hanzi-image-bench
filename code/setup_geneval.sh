#!/bin/bash
# 在 GenEval 仓库里建评测环境并下载检测器权重：bash setup_geneval.sh <GenEval 仓库目录>。需要 micromamba。
set -eu
cd "${1:?usage: setup_geneval.sh <geneval checkout>}"
micromamba create -y -n geneval -c conda-forge python=3.9
PY=$(micromamba run -n geneval which python)
"$PY" -m pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
"$PY" -m pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12/index.html
"$PY" -m pip install "numpy<1.24" pandas open-clip-torch==2.20.0 clip-benchmark "timm<0.9" "setuptools<70"
[ -d mmdetection ] || git clone -b 2.x https://github.com/open-mmlab/mmdetection
(cd mmdetection && "$PY" -m pip install -e .)
mkdir -p det
bash evaluation/download_models.sh det
