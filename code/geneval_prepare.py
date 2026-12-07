"""GenEval 中文子集：把题库转成 gen_csv.py 读的 CSV，或把生成的图排成 GenEval 评测要的目录。在仓库根目录运行。

python3 geneval_prepare.py csv      data/geneval/eval.jsonl → runs/geneval/eval.csv
python3 geneval_prepare.py layout   out_geneval/ → runs/geneval/layout/<精度>/<序号>/{metadata.jsonl, samples/}
"""
import csv
import json
import os
import sys

QUANTS = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
SEEDS = [42, 43, 44, 45]
BANK = "data/geneval/eval.jsonl"
WORK = "runs/geneval"


def load_bank():
    with open(BANK, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv():
    os.makedirs(WORK, exist_ok=True)
    with open(f"{WORK}/eval.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["题号", "提示词"])
        w.writerows([item["id"], item["prompt"]] for item in load_bank())


def write_layout():
    for q in QUANTS:
        for index, item in enumerate(load_bank()):
            folder = f"{WORK}/layout/{q}/{index:05d}"
            os.makedirs(f"{folder}/samples", exist_ok=True)
            with open(f"{folder}/metadata.jsonl", "w", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False))
            for k, seed in enumerate(SEEDS):
                link = f"{folder}/samples/{k:04d}.png"
                if not os.path.islink(link):
                    os.symlink(os.path.abspath(f"out_geneval/{item['id']}_{q}_s{seed}.png"), link)


if __name__ == "__main__":
    {"csv": write_csv, "layout": write_layout}[sys.argv[1]]()
