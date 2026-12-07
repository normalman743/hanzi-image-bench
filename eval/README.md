# 判分与分析

报告里的所有数字、表和图都可以用本目录和 `analysis/` 的脚本，从 `results/` 里的判分结果重新算出来。不需要重新判分，也不需要图片（例图除外）。

## 目录

| 路径 | 内容 |
|---|---|
| `eval/rubric.md` | 定稿的评分细则（rubric v3）：裁判盲读每个字，打 2 = 完美、1 = 有瑕疵但认得出、0 = □（认不出） |
| `eval/codex_judge.py` | GPT-6.2 裁判（Codex CLI）；`--rubric_v3` 是定稿用的提示词；`v3_score()` 把读法和目标逐字对齐、算宽松 / 严格对错 |
| `eval/grok_judge.py` | 公共部分（哪些图、目标文字、路径），以及 Grok 裁判 |
| `eval/rubric_compare.py` | GPT 和人工逐张对比 |
| `eval/lpips_vs_f16.py` | 各精度图和同题 F16 图的 LPIPS |
| `eval/ocr/` | PP-OCRv5 识别（`ocr_run.py`）和 OCR 打分（`score_gen.py`），在生成用的服务器上跑 |
| `analysis/` | 报告用的统计分析和作图脚本，见下文 |
| `results/codex_v3/stage1.jsonl` | **最终判分**：GPT-6.2 + rubric v3，全部 2,492 张图 |
| `results/ocr_scores/` | PP-OCRv5 原始结果和打分（`score_<任务>.tsv`） |
| `results/opus/`、`results/codex/`、`results/grok*/` | 对比用的其他裁判：Claude Opus、GPT 旧提示词、Grok 4.7 |
| `results/rubric_test/` | 制定 rubric 时的试判结果（含同一批图的重复运行） |
| `results/final/lpips_vs_f16.csv` | LPIPS 结果 |
| `results/human_corrections.csv` | 人工复核记录 |

生成的图片在 [Google Drive](https://drive.google.com/drive/folders/1rzomOtXoSiPpGgGJFaKBCQhTRmcibk8P?usp=sharing)（只读）。

## 环境

- Python 3.10+，`pip install numpy scipy pillow`。
- 只在重新判分时需要：Codex CLI（能用 `gpt-6.2-sol`）；Grok 需要 Cursor Agent CLI。
- 只在算 LPIPS 时需要：`pip install torch lpips`。

路径用环境变量给，默认值都指向本仓库：

| 变量 | 内容 | 默认 |
|---|---|---|
| `HB_WORK` | 判分结果目录 | `results/` |
| `HB_T1DIR` | OCR 打分目录 | `results/ocr_scores/` |
| `HB_RES` | 图片目录，含 `1_single_char/ 2_simple_scene/ 3_multi_region/ 4_full_page/`（Drive 的结构）；只有判分、例图和 LPIPS 需要 | `hb/` |
| `HB_PAPER` | 报告（Overleaf 项目）目录，作图脚本写到它的 `figs/` 下 | `paper/` |

## 复现报告

在仓库根目录运行。

```bash
# 正文和附录的数字（打印到屏幕）
python3 analysis/analysis_task1.py         # 主结果表的单字行、McNemar、按 tier 和复杂度、逻辑回归
python3 analysis/analysis_task23.py        # 主结果表的招牌 / 多区域行
python3 analysis/analysis_task23_more.py   # 独立出错模型 p^n、错误是否扎堆
python3 analysis/analysis_task4.py         # 主结果表的整页行（Wilcoxon）
python3 analysis/analysis_pairs.py         # 简繁配对
python3 analysis/analysis_judges.py        # 裁判对比表：OCR、Claude Opus、Grok、LPIPS 和最终裁判对比

# 报告里的图（pgfplots 代码，写到 $HB_PAPER/figs/）
mkdir -p paper/figs
python3 analysis/fig_grades_by_tier.py
python3 analysis/fig_dissociation.py
python3 analysis/fig_complexity_by_tier.py
python3 analysis/appendix_extra.py         # 附录：整页、统计细节、长度、简繁和方言
HB_RES=/路径/hb python3 analysis/fig_examples.py   # 总览图和附录例图（需要图片）
HB_RES=/路径/hb python3 analysis/fig_failures.py   # 附录失败案例（需要图片）
```

以上脚本输出的 `.tex` 与报告中的版本逐字节一致（已核对）。

## 重新判分

装好并登录 Codex CLI，再设好 `HB_RES`。清单在 `results/codex_v3/`：`all.txt` 是 OCR 不能确认的图，`unsent.txt` 是 OCR 已确认的图（两者合起来是任务 1–3 的全部图），`page.txt` 是整页图。

```bash
export HB_RES=/路径/hb
for L in all unsent page; do
  python3 -u eval/codex_judge.py run --rubric_v3 --files results/codex_v3/$L.txt --out_dir results/codex_v3 --par 6
done
```

- 结果追加到 `results/codex_v3/stage1.jsonl`，每行一张图，裁判的回答在 `ai` 字段。
- 中断后重跑同一条命令即可：判过的图跳过。
- 裁判看不到目标文字和提示词；对错由 `codex_judge.v3_score()` 在代码里判定。
- 同一张难字图，不同次运行的判分可能不同（见 `results/rubric_test/gpt_v3_run*.jsonl`），所以重新判分的结果会和报告略有出入。

### 其他裁判

```bash
python3 -u eval/grok_judge.py stage1 --par 10 --files results/codex_v3/all.txt                          # Grok 4.7
python3 -u eval/codex_judge.py run --backend agy --model gemini-4-hydrogen-medium --files results/codex_v3/all.txt --out_dir results/gemini   # Gemini
```

## OCR

`eval/ocr/ocr_run.py <gpu> <ngpu>` 在生成目录上跑 PP-OCRv5，`eval/ocr/score_gen.py` 打分并写 `score_<任务>.tsv`。两者用 `HB_GEN_ROOT` 指向生成时的仓库目录（含 `out*/` 和 `data/`），默认是本仓库。
