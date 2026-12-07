"""给读图回答打分。在仓库根目录运行。

python3 read_score.py [--pred runs/read] [--data data]
问答题看归一化后的回答是否包含标准答案；所有题算 CER（编辑距离 / 标准答案长度，上限 1）。
输出 <pred>/scores_per_item.tsv 和 <pred>/summary.tsv。
"""
import argparse
import collections
import csv
import glob
import json
import re
import unicodedata

from metrics import edit_distance

BANKS = ["scene-text-recognition", "handwritten-or-full-page-transcription"]
QUANTS = ["BF16", "Q8_0", "UD-Q4_K_XL", "Q4_K_M", "Q2_K"]
ITEM_COLUMNS = ["题号", "精度", "任务", "长度档", "字形线索", "包含答案", "CER", "finish", "回答"]


def norm(s):
    return re.sub(r"[\s\W_]+", "", unicodedata.normalize("NFKC", s)).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="runs/read")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    gold = {}
    for bank in BANKS:
        with open(f"{args.data}/{bank}/eval.csv", encoding="utf-8-sig") as f:
            gold.update({r["题号"]: r for r in csv.DictReader(f)})

    items = []
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(f"{args.pred}/pred_*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for p in map(json.loads, f):
                g = gold[p["题号"]]
                truth, answer = norm(g["标准答案"]), norm(p["回答"])
                cer = min(edit_distance(answer, truth) / max(len(truth), 1), 1.0)
                hit = int(bool(truth) and truth in answer)
                items.append([p["题号"], p["精度"], g["任务"], g["长度档"], g["字形线索"], hit, round(cer, 4),
                              p["finish"], p["回答"].replace("\n", "\\n")])
                for key in (g["任务"], f"{g['任务']}|{g['长度档']}", "ALL"):
                    groups[key][p["精度"]].append((hit, cer))

    with open(f"{args.pred}/scores_per_item.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(ITEM_COLUMNS) + "\n")
        for row in items:
            f.write("\t".join(map(str, row)) + "\n")
    with open(f"{args.pred}/summary.tsv", "w", encoding="utf-8") as f:
        f.write("分组\t精度\t题数\t包含答案率\t平均CER\n")
        for key in sorted(groups):
            for q in QUANTS:
                v = groups[key].get(q)
                if v:
                    f.write(f"{key}\t{q}\t{len(v)}\t{sum(h for h, _ in v) / len(v):.3f}\t"
                            f"{sum(c for _, c in v) / len(v):.3f}\n")


if __name__ == "__main__":
    main()
