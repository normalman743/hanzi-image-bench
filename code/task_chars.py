"""招牌和多区域题用到的汉字，按单字字表的频率等级统计（6.1 节：任务之间的差距来自用字）。

python3 task_chars.py [--data data] [--chars chars/all.tsv]
"""
import argparse
import collections
import csv
import json


def cjk(text):
    return {c for c in text if "一" <= c <= "鿿"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--chars", default="chars/all.tsv")
    args = ap.parse_args()

    with open(args.chars, encoding="utf-8") as f:
        tier = {r[1]: r[3] for r in csv.reader(f, delimiter="\t") if not r[0].startswith("#")}

    used = set()
    with open(f"{args.data}/simple-scene-text/eval.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            used |= cjk(r["目标文字"])
    with open(f"{args.data}/multi-region-text/eval.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for region in json.loads(r["区域标注"]):
                used |= cjk(region["目标文字"])

    by_tier = collections.Counter(tier.get(c, "not in list") for c in used)
    rare = sorted(c for c in used if tier.get(c) in ("3", "4"))
    print(f"distinct characters: {len(used)}")
    for t in sorted(by_tier):
        print(f"  tier {t}: {by_tier[t]}")
    print(f"tier 3 or 4: {''.join(rare) or 'none'}")


if __name__ == "__main__":
    main()
