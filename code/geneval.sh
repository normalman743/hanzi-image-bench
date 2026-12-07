#!/bin/bash
# GenEval 中文子集：24 题 × 4 精度 × 4 个种子，用 GenEval 官方检测器评分。在仓库根目录运行。
# GENEVAL 指向 GenEval 仓库（已按 setup_geneval.sh 装好环境和检测器权重）。
set -eu
GENEVAL=${GENEVAL:?set GENEVAL to the GenEval checkout}
PY=$(micromamba run -n geneval which python)
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$PWD
QUANTS=(F16 Q8_0 Q4_K_M Q2_K)

python3 "$HERE/geneval_prepare.py" csv
python3 scripts/gen_csv.py runs/geneval/eval.csv --out out_geneval --size 1024x1024 \
        --quants "${QUANTS[*]}" --seeds "42 43 44 45"
python3 "$HERE/geneval_prepare.py" layout

SCORES=$ROOT/runs/geneval/scores
mkdir -p "$SCORES"
for i in "${!QUANTS[@]}"; do
  q=${QUANTS[$i]}
  (cd "$GENEVAL" && CUDA_VISIBLE_DEVICES=$i "$PY" evaluation/evaluate_images.py "$ROOT/runs/geneval/layout/$q" \
     --outfile "$SCORES/results_$q.jsonl" --model-path det > "$SCORES/eval_$q.log" 2>&1) &
done
wait
for q in "${QUANTS[@]}"; do
  echo "== $q"
  (cd "$GENEVAL" && "$PY" evaluation/summary_scores.py "$SCORES/results_$q.jsonl")
done | tee "$SCORES/summary.txt"
