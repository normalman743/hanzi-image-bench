# 代码

生成、OCR、Claude Opus 判分、读图评测、GenEval 和报告里的补充分析。服务器上的脚本都在 hanzi-image-bench 仓库根目录运行，用相对路径读写 `out*/`、`runs/`、`data/`、`chars/`、`models/`。

## 流程

| 步骤 | 命令 | 输出 |
| --- | --- | --- |
| 生成任务 1–4 | `bash code/generate.sh` | `out*/`、`run_info.txt` |
| OCR 初评 | `bash code/setup_ocr.sh`，然后 `PY=<ocr 环境的 python> bash code/ocr.sh` | `runs/ocr/score_*.tsv`、`summary_gen.json` |
| 选图 | `python3 code/opus_prepare.py --work opus` | `opus/items.json`、`list.tsv`、`batches/s1_*.json` |
| 缩图 | `python3 code/opus_resize.py . opus/list.tsv opus/imgs` | `opus/imgs/<任务>/*.jpg` |
| 盲读 | 每个批次：`python3 code/opus_prompt.py <opus 绝对路径> s1_NN` 的输出交给一个 Claude Opus 子代理 | `opus/s1/s1_NN.json` |
| 汇总盲读 | `python3 code/opus_assemble.py stage1 opus`，再 `stage2-batches opus` | `opus/stage1.jsonl`、`batches/s2_*.json` |
| 逐笔核对 | 每个 `s2_NN` 批次同上 | `opus/s2/s2_NN.json` |
| 汇总核对 | `python3 code/opus_assemble.py stage2 opus`，再 `merge opus` | `opus/stage2.jsonl`、`opus/tier2.csv` |
| 最终判定 | `python3 code/opus_final.py --work opus` | `final_verdicts.tsv`、`human_review.tsv`、`summary_tier2.json` |
| 读图评测 | `bash code/setup_read.sh`，`python3 code/read_fetch_images.py`，`python3 code/read_eval.py`，`python3 code/read_score.py` | `runs/read/pred_*.jsonl`、`summary.tsv` |
| GenEval | `bash code/setup_geneval.sh <GenEval 仓库>`，`GENEVAL=<GenEval 仓库> bash code/geneval.sh` | `runs/geneval/scores/` |
| 采样时间 | `python3 code/sampling_time.py` | 每个任务 × 精度的平均采样秒数 |
| 峰值显存 | `bash code/measure_vram.sh`，`bash code/measure_vram.sh 2048 --vae-tiling` | 每个精度一张图的峰值显存和采样秒数 |
| 任务用字 | `python3 code/task_chars.py` | 招牌和多区域题用到的汉字及其等级 |
| Holm 校正 | `python3 code/holm.py 1e-4 0.04 1.0` | 校正后的 p 值 |

`metrics.py` 是共用的编辑距离、精确 McNemar 检验和 Holm 校正。

## 核对

以下脚本用本结果包里的输入重算，输出与包内文件逐字节相同：`ocr_score.py`（`scores/generation_ocr/`）、`opus_prepare.py`（`opus_judge/scripts/items.json`、`list.tsv`）、`opus_assemble.py merge`（`opus_judge/tier2.csv`）、`opus_final.py`（`opus_judge/` 下三个输出）、`read_score.py`（`scores/reading/`）。`sampling_time.py` 在服务器上的结果与报告 Table 3 一致。

`measure_vram.sh` 按 sd-cli 进程统计显存，不受同卡其他任务影响。报告里的显存数字是在四张卡空闲时按整卡占用测的。
