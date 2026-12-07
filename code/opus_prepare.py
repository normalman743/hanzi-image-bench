"""选出送 Claude Opus 判的图，写出清单和第 1 阶段（盲读）批次。

python3 opus_prepare.py --scores runs/ocr --data data --work opus
送判规则：
  单字：OCR 判错、目标字不在 OCR 字典里、3/4 级字，或 OCR 判对但置信度 < 0.9；
  招牌：OCR 逐字判错；多区域：OCR 判"全对且位置对"为否。
输出 <work>/items.json、<work>/list.tsv（任务、图片路径、缩放边长）和 <work>/batches/s1_NN.json。
"""
import argparse
import csv
import glob
import json
import os

OUT_DIR = {"1_single_char": "out", "2_simple_scene": "out_simple-scene-text", "3_multi_region": "out_multi-region-text"}
MAX_SIDE = {"1_single_char": 512, "2_simple_scene": 1024, "3_multi_region": 1376}
BATCH = {"1_single_char": 40, "2_simple_scene": 20, "3_multi_region": 20}
MIN_OCR_CONFIDENCE = 0.9


def read_scores(scores_dir, name):
    with open(f"{scores_dir}/score_{name}.tsv", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def ocr_confidence(scores_dir):
    conf = {}
    for path in glob.glob(f"{scores_dir}/ocr_g*.jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                scores = [x["score"] for x in d["lines"]] + ([d["crop"]["score"]] if "crop" in d else [])
                conf[d["file"].split("/")[-1]] = min(scores) if scores else 0.0
    return conf


def select(scores_dir, data_dir):
    conf = ocr_confidence(scores_dir)
    items = []
    for r in read_scores(scores_dir, "1_single_char"):
        reasons = []
        if r["写对"] == "0":
            reasons.append("OCR判错")
        if r["OCR字典内"] == "0":
            reasons.append("字典外")
        if int(r["组"].split("_L")[1][0]) >= 3:
            reasons.append("3/4级")
        if r["写对"] == "1" and conf[r["file"]] < MIN_OCR_CONFIDENCE:
            reasons.append("置信度低")
        if reasons:
            items.append({"task": "1_single_char", "file": r["file"], "target": r["字"],
                          "ocr_ok": int(r["写对"]), "why": "；".join(reasons)})
    for r in read_scores(scores_dir, "2_simple_scene"):
        if r["逐字正确"] == "0":
            items.append({"task": "2_simple_scene", "file": r["file"], "target": r["目标"],
                          "ocr_ok": 0, "why": "OCR判错"})
    with open(f"{data_dir}/multi-region-text/eval.csv", encoding="utf-8-sig") as f:
        bank = {r["题号"]: r for r in csv.DictReader(f)}
    for r in read_scores(scores_dir, "3_multi_region"):
        if r["全对且位置对"] == "0":
            regions = sorted(json.loads(bank[r["题号"]]["区域标注"]), key=lambda x: x["位置"])
            items.append({"task": "3_multi_region", "file": r["file"], "targets": [x["目标文字"] for x in regions],
                          "ocr_ok": 0, "why": "OCR判错"})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="runs/ocr")
    ap.add_argument("--data", default="data")
    ap.add_argument("--work", default="opus")
    args = ap.parse_args()

    items = select(args.scores, args.data)
    os.makedirs(f"{args.work}/batches", exist_ok=True)
    with open(f"{args.work}/items.json", "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)
    with open(f"{args.work}/list.tsv", "w", encoding="utf-8") as f:
        for it in items:
            f.write(f"{it['task']}\t{OUT_DIR[it['task']]}/{it['file']}\t{MAX_SIDE[it['task']]}\n")

    n = 0
    for task, size in BATCH.items():
        files = [it["file"].replace(".png", ".jpg") for it in items if it["task"] == task]
        for start in range(0, len(files), size):
            with open(f"{args.work}/batches/s1_{n:02d}.json", "w", encoding="utf-8") as f:
                json.dump({"task": task, "files": files[start:start + size]}, f, ensure_ascii=False)
            n += 1
    print(f"{len(items)} images, {n} stage-1 batches")


if __name__ == "__main__":
    main()
