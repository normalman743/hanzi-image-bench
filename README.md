# hanzi-image-bench

测 Qwen-Image-2.1 的中文能力在不同量化精度下怎样变化。第一步是**生成中文**：4 个生图任务，同一批题用不同精度各生成一遍，比较写对了多少。

## 总览

| 任务 | 题数 | 测什么 | 题库 | 生成命令 |
|---|---|---|---|---|
| 1. 单字 | 463 字 | 写单个汉字：按常用等级、字形复杂度、简 / 繁 / 方言分组 | `data/singlewords/` | `scripts/gen.sh` |
| 2. 简单场景 | 40 | 一块牌子上写短词：场景搭配、书面 / 口语、简繁对照 | `data/simple-scene-text/` | `scripts/gen_csv.py` |
| 3. 多区域 | 60 | 同一画面 2–5 块牌子，各写指定的词，含左右互换 | `data/multi-region-text/` | `scripts/gen_csv.py` |
| 4. 整页长文 | 60 | 一页纸印 50 / 100 / 200 字的正文，简繁各半 | `data/full-page-text/` | `scripts/gen_csv.py` |

另有两套题只在文末描述：图中文字识别（读中文）和 GenEval（通用生图参照）。

**评估**：三级判分（OCR → 强力 AI → 人工），见 [EVAL.md](EVAL.md)。

**复现报告**：最终判分（GPT-6.2 盲读 + rubric v3）在 `results/`，统计分析和作图脚本在 `analysis/`，步骤见 [eval/README.md](eval/README.md)。平台代码：[vlm_platform](https://github.com/kyle-ward/vlm_platform)。

**生成、OCR、Claude Opus 判分、采样时间和峰值显存**（WANG Yi）：脚本在 `code/`，步骤见 [code/README.md](code/README.md)。

**结果数据**（只读）：[Google Drive](https://drive.google.com/drive/folders/1rzomOtXoSiPpGgGJFaKBCQhTRmcibk8P?usp=sharing)。

## 共同设置

**模型和精度**：[Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)（7B 去噪网络 + Qwen3-VL-8B 文本编码器）。只换去噪网络，编码器和 VAE 所有精度共用同一份，所以差别只来自去噪网络的量化。

| 精度 | 文件（[unsloth/Qwen-Image-2.1-GGUF](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF)） | 大小 | 是否必测 |
|---|---|---|---|
| Q2_K | `qwen-image-2.1-Q2_K.gguf` | 2.47 GB | 必测 |
| Q4_K_M | `qwen-image-2.1-Q4_K_M.gguf` | 4.20 GB | 必测 |
| Q8_0 | `qwen-image-2.1-Q8_0.gguf` | 7.64 GB | 必测 |
| F16 | `qwen-image-2.1-F16.gguf` | 14.23 GB | 建议：不量化的参照 |

共用：文本编码器 `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf`（5.15 GB，[unsloth/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF)），VAE `qwen_image_2.1_vae_bf16.safetensors`（0.68 GB，[unsloth/Qwen-Image-2.1-FP8](https://huggingface.co/unsloth/Qwen-Image-2.1-FP8) 的 `vae/`）。

**生成设置**（官方配置）：40 步，不开 guidance（`--cfg-scale 1.0`），euler。所有题、所有精度用同一组种子（默认 `42`），所以同一道题在不同精度下可以逐张对比，对照题之间种子也相同。尺寸见各任务。

**搭建**：需要 Linux，NVIDIA 驱动，CUDA 工具包（`nvcc`，12.x），`cmake`、`g++`、`git`、`curl`；Python 3 + Pillow。

```bash
sudo apt-get install -y cmake g++ build-essential git curl
pip install pillow
bash scripts/setup.sh        # 下载模型 + 编译 stable-diffusion.cpp（固定在已验证的 commit）
```

- 模型放在 `models/`，sd.cpp 编译在 `stable-diffusion.cpp/build/bin/sd-cli`。中断后重新执行会接着下载。
- 默认下载 Q8_0、Q4_K_M、Q2_K。加 F16 参照：`QUANTS="Q8_0 Q4_K_M Q2_K F16" bash scripts/setup.sh`。
- 默认按 RTX 4090 / L4 编译（`CUDA_ARCH=89`）。其他显卡改这个变量，例如 A100 用 `CUDA_ARCH=80`、H100 用 `CUDA_ARCH=90`。
- 硬盘：三个量化版加共用文件约 20 GB，加 F16 约 35 GB。

**两个生成脚本的共同行为**：自动使用所有显卡，每张卡一个进程，按行分题；每道题依次跑完所有精度和种子再换下一题，中途停下时已出图的题各精度是齐的；已有的图跳过，中断后重跑同一条命令即可；出错不中断，失败的记为 `FAIL`，sd-cli 原始输出存在 `logs/`，跑完打印失败数量和第一个失败。显存不够（OOM）时加 `--vae-tiling`，还不够再加 `--clip-on-cpu`（编码器放到 CPU，会慢一些）。

**结果保存（建议）**：跑完上传到共享的 Google Drive 文件夹（[只读链接](https://drive.google.com/drive/folders/1rzomOtXoSiPpGgGJFaKBCQhTRmcibk8P?usp=sharing)，上传需要编辑权限），每个任务一个子文件夹，原样上传输出目录（图片、`manifest_g*.tsv`、`logs/`）：

```
<Drive 文件夹>/
  1_single_char/        ← out/
  2_simple_scene/       ← out_simple-scene-text/
  3_multi_region/       ← out_multi-region-text/
  4_full_page/          ← out_full-page-text/
```

每个子文件夹里另放一个 `run_info.txt`，写明显卡型号、本仓库的 commit（`git rev-parse HEAD`）和改过的参数（精度、种子、尺寸等），方便之后对上结果。

**耗时**：L4 上 1024×1024、40 步实测每张约 85–105 秒（Q2_K 比 Q8_0 慢）。按 2048 级别的尺寸，4090 上估计每张 2–3 分钟，4 张卡每小时约 80–120 张。

## 任务 1：单字

**字表**在 `data/singlewords/`（CSV，列：`字,复杂度,级别`）：

| 文件 | 字数 | 级别的含义 |
|---|---|---|
| `eval_simplified_120.csv` | 1 / 2 / 3 级各 40 | 大陆《通用规范汉字表》1 / 2 / 3 级 |
| `eval_traditional_120.csv` | 1 / 2 / 3 级各 40 | 台湾甲 / 乙 / 丙表（1 = 甲，2 = 乙，3 = 丙）；只收和简体字形不同的字 |
| `eval_dialect_110.csv` | 2 级 24、3 级 12、4 级 74 | 2 / 3 = 大陆字表级别；4 = 两边字表都不收 |
| `eval_simplified_traditional_pairs_60.csv` | 60 对，1 / 2 / 3 级各 20 对 | 简繁配对，两边常用程度对齐：1 = 大陆 1 级配台湾甲表，2 = 2 级配乙表，3 = 3 级配丙表 |

- 复杂度是周长复杂度（Pelli et al., 2006；算法同 [imWo](https://github.com/SebastianKorinth/imWo)）。同一文件内各级的复杂度中位数基本一致（简体约 550，繁体约 675），等级和复杂度是分开的。
- 单字表是各自随机抽的，简繁两边天然配上的只有 1 对，所以另抽了配对表，用来比较同一个字的简繁两种写法（McNemar 检验，按写对率差 20% 左右估计需要约 60 对）。配对表的前 5 对（国國、门門、书書、马馬、龙龍）是试点时手选的，其余为随机抽取。
- 待补的列：方言字所属方言。

**提示词**（固定，只换引号里的字，繁体 / 方言不额外注明）：
`白色背景上，用黑色楷体端正地写着一个大大的汉字“X”，字居中，画面中没有其他任何文字或图案。`

**尺寸**：2048×2048。

**生成**：

```bash
python3 scripts/csv2tsv.py data/singlewords/*.csv -o chars/all.tsv -p chars/pairs_index.tsv
bash scripts/gen.sh chars/all.tsv
python3 scripts/sheet.py out sheet.png      # 拼对照图：每行一个字，每列一个精度
```

- `csv2tsv.py` 把 4 个 CSV 合成一个 TSV（`组名<TAB>字<TAB>…`）。组名为字体前缀加级别：`simp_L1` … `trad_L3`、`dial_L2` … `dial_L4`；配对表的字为 `pair_L1_simp`、`pair_L1_trad` 等，每对的两个字连着排。
- 配对表里已经在单字表中的字（7 个）不重复生成。`chars/pairs_index.tsv` 记录每对的组号、级别、两个字和它们各自所在的组，分析时按字找图。
- 行的顺序：各组之间轮流排，组内按复杂度分散排。中途停下时，每组完成的字数差不多，而且已完成的字覆盖从简单到复杂的整个范围。
- `gen.sh` 的参数用环境变量（括号里是默认值）：`QUANTS`（`Q8_0 Q4_K_M Q2_K`）、`SEEDS`（`42`）、`W` / `H`（`2048`）、`STEPS`（`40`）、`CFG`（`1.0`）、`NGPU`（全部）、`OUT`（`out/`）、`EXTRA`（额外传给 sd-cli 的参数）。
- 输出：`out/<行号>_<组>_<精度>_s<种子>.png`，记录文件 `out/manifest_g<卡号>.tsv`（行号、组、字、精度、种子、文件名、耗时、状态）。
- 工作量（估算）：463 字 × 3 个精度 ≈ 1390 张，4 张 4090 约 14–15 小时，加 F16 约 19 小时。
- `chars/pilot.tsv` 是在 L4 上做可行性测试用的 19 个字（1024×1024）。结果：常用简单字各精度都写对；罕见字、复杂字和方言字上 Q2_K 明显比 Q8_0 差；模型有时会把罕见字写成长得像的常用字（冇 → 有、卬 → 印）。

**判分**：

- 指标是写对率，必须和目标字完全一致才算写对。按组 × 精度统计，看它随常用等级、复杂度怎样下降。
- 三级判分：OCR → 强力 AI → 人工，见 [EVAL.md](EVAL.md)。

## 任务 2：简单场景文字

[题库 CSV](data/simple-scene-text/eval.csv) 有 40 题。以 20 道自然场景题为基础，加上 6 道场景变体、5 对书面／口语题和 2 对简繁题。对照题用相同的种子和生成设置。场景搭配题固定目标文字，语体和简繁题固定牌子及场景。香港的两对语体题比较书面中文与书面粤语，措辞和语体一起变化。场景和文字的设计参考 [TextInVision](https://arxiv.org/html/2503.13730#S3)。

- `目标文字语体` 有正式书面、中性、口语化三个值。菜名和场馆名称归入中性。`少见但合理` 是设题判断。公开用例的链接和自拟题的标记见 `用例来源` 与 `用例说明`。
- 字形复杂度按目标文字中的汉字求和与平均，重复字逐次计入。遇到缺评分字时保留题目，复杂度两列留空。
- 判分时分别记录牌面文字是否逐字正确、目标文字是否出现在指定牌面。文字错误可记录为简繁替换、同义改写、字形缺损、漏写等。比如目标是「食得晒至好嗌」，结果写成「請按食量點餐」，逐字判错，并记录为同义改写。

**尺寸**：2048×2048（1:1，一块牌子）。**生成**：`python3 scripts/gen_csv.py data/simple-scene-text/eval.csv`

## 任务 3：多区域文字

[题库 CSV](data/multi-region-text/eval.csv) 有 60 题。青海西宁、黑龙江、四川成都、香港、台湾客家地区和通用对照各 10 题。每组各有一个餐饮场景和一个文化展览场景。地方用词有公开出处，照片场景按用例拟写。选题参考 [CVTG-2K](https://arxiv.org/html/2503.23461v6)。

- 每个场景有 2、3、4、5 区域各一题，再加一道两区互换题。题号尾缀 `-1` 是两区基准题，`-2` 是互换题，`-3` 到 `-5` 依次增加一块同用途牌子。同一场景各题用同一种子，牌子都正面横排，样式相同。
- `区域标注` 是按从左到右排列的 JSON 数组，每块牌子都有位置、目标文字、汉字数、周长复杂度和用例来源。原有左右区字段适用于两区题。
- 分别记录目标词是否写对、是否出现在指定位置，以及两区题是否发生完整互换。区域数随总字数增加，地区和用字习惯也随场景变化。按区域数和场景报告结果时，同时给出总字数。

**尺寸**：2752×1536（16:9，最多 5 块牌子横排，方图里每块会很小）。**生成**：`python3 scripts/gen_csv.py data/multi-region-text/eval.csv`

## 任务 4：整页长文

[题库 CSV](data/full-page-text/eval.csv) 有 60 题，取自 5 篇 [STRICT 公开的中文百科原文](https://github.com/tianyu-z/STRICT-Bench/blob/main/text_data/zh.json) 和 5 篇本项目自拟的生活说明。每篇各做简体、繁体，再从每个版本开头取 50、100、200 字符。各长度档 20 题，包含 10 道简体、10 道繁体。每个长度、字形、题材的组合有 5 题。

- 先清理百科原文中的抽取残留，再用 OpenCC 转写字形并核对专名。简繁使用同一版式和提示词模板，原文编号用于配对。正文长度含标点、空格、数字及英文字母，字形复杂度只计算汉字。
- 按正文顺序比对转写结果与目标正文，记录全文字符错误率和末尾漏写的长度。正文会在指定字符位置截断。

**尺寸**：1792×2400（3:4，竖版打印页）。**生成**：`python3 scripts/gen_csv.py data/full-page-text/eval.csv`

## 任务 2–4 的共同说明

- 三套题的 CSV 里有完整的 `提示词`，`gen_csv.py` 逐题原样使用（整页题的提示词含换行，所以不走 `gen.sh`）。
- 尺寸按题库目录名自动取上面的值，都是官方支持的尺寸，可以用 `--size 宽x高` 改。要和单字题、或三套题之间横向比较，可以统一用 `--size 2048x2048`。
- 参数：`--quants`（默认 `"Q8_0 Q4_K_M Q2_K"`）、`--seeds`（默认 `"42"`）、`--size`、`--steps`（40）、`--cfg`（1.0）、`--ngpu`、`--extra`（例如 `"--vae-tiling"`）。
- 输出在 `out_<题库目录名>/`，文件名 `<题号>_<精度>_s<种子>.png`，记录文件 `manifest_g<卡号>.tsv`。
- 新字的复杂度沿用 R + imWo 的周长复杂度流程：统一用 BabelStone Han 字体、48 点、600 × 600 像素，在 300 dpi 下渲染并按 `P²/A` 计分。补算值为嘥 559.4714327、粄 573.3429777、佈 458.864892、錄 638.8553187、淨 576.439256、閒 581.3959594。
- 工作量（估算）：三套共 160 题 × 3 个精度 = 480 张，4 张 4090 约 5 小时。

## 其他题（描述）

### 图中文字识别

测 Qwen-Image-2.1 读懂图中中文的能力。答题的是它自带的编码器 Qwen3-VL-8B（它本身能看图回答，编辑图片时就靠它读图）。和生成题一样比较不同精度：视觉部分固定，只换语言模型的量化（例如 Q2_K / Q4_K_M / UD-Q4_K_XL / Q8_0 / BF16，GGUF 见 [unsloth/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF)）。把原图和问题交给模型，问答题看回答是否包含标准答案，转写题看字符错误率（CER）。

- [场景文字识别](data/scene-text-recognition/eval.csv) 有 60 题，从 [ChineseOCRBench](https://huggingface.co/datasets/SWHL/ChineseOCRBench) 选出 30 道场景问答和 30 道局部文字转写。两类各有 15 道 2–5 字题和 15 道 6–12 字题。
- [手写提取与整页转写](data/handwritten-or-full-page-transcription/eval.csv) 有 60 题，来自 [OCRBench v2](https://huggingface.co/datasets/ling99/OCRBench_v2)。手写按答案去重后保留 18 道，整页从 CDLA 和 M6Doc 各取 21 道。这一套以简体为主。
- 每题附有图片预览链接、来源版本、源行号、原始问题和标准答案。`字形线索` 由答案中的字形自动标记，供抽样使用。

### 通用文生图参照（GenEval）

[GenEval 中文试测题](data/geneval/eval.jsonl) 共 24 道。单物体、双物体、计数、颜色、位置和颜色归属各 4 道。计数覆盖 2 至 4 个物体，位置题覆盖左、右、上、下。

每行对应 [GenEval 原版题库](https://github.com/djghosh13/geneval/blob/d927da8e42fde2b1b5cd743da4df5ff83c1654ff/prompts/evaluation_metadata.jsonl) 中的一道题。`prompt` 是中文提示词，`prompt_en` 是对应原文，`source_line` 从 1 开始计数。原版 `tag`、`include` 和出现时的 `exclude` 都保留，可按官方格式把每题记录与生成图片交给 [GenEval 评分脚本](https://github.com/djghosh13/geneval#evaluation)。这是抽取的中文子集，可以报告子集分数。上游署名和许可见 [MIT 许可证](data/geneval/LICENSE)。

## 参考

- Qwen-Image 技术报告（ChineseWord 三级字测试）：https://arxiv.org/abs/2508.02324
- Ideogram 4.0 的 INT8 / GGUF 量化与 OCR 写字评测：https://arxiv.org/abs/2606.12280
- Pelli, D. G., Burns, C. W., Farell, B., & Moore-Page, D. C. (2006). Feature detection and letter identification. *Vision Research*, 46(28), 4646–4674.
