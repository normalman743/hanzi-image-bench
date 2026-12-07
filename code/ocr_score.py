"""用 OCR 结果给任务 1–4 打分。在仓库根目录运行。

python3 ocr_score.py [--ocr runs/ocr] [--out runs/ocr] [--vocab <PP-OCRv5_server_rec/inference.yml>]
输出 score_1_single_char.tsv … score_4_full_page.tsv 和 summary_gen.json。
"""
import argparse
import collections
import csv
import glob
import json
import os
import unicodedata

import yaml

from metrics import edit_distance, mcnemar, substring_distance

QUANTS = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
DEFAULT_VOCAB = "~/.paddlex/official_models/PP-OCRv5_server_rec/inference.yml"


def clean(s):
    """只保留文字本身：去掉标点、空白、符号和控制字符（不做 NFKC，以免改动繁体和罕见字）。"""
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PZSC")


def ocr_text(record):
    return clean("".join(line["text"] for line in record["lines"]))


def reading_order(record):
    """按行（纵向中心相距超过半个行高即换行）再按横坐标拼接整页 OCR 结果。"""
    boxes = sorted(record["lines"], key=lambda l: ((l["box"][1] + l["box"][3]) / 2, l["box"][0]))
    rows, row, last = [], [], None
    for line in boxes:
        center, height = (line["box"][1] + line["box"][3]) / 2, line["box"][3] - line["box"][1]
        if last is not None and center - last > 0.5 * height:
            rows.append(row)
            row = []
        row.append(line)
        last = center
    if row:
        rows.append(row)
    return clean("".join(l["text"] for r in rows for l in sorted(r, key=lambda l: l["box"][0])))


def read_tsv_rows(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f if not line.startswith("#")]


def read_bank(name):
    with open(f"data/{name}/eval.csv", encoding="utf-8-sig") as f:
        return {r["题号"]: r for r in csv.DictReader(f)}


def manifest(out_dir):
    """文件名 → 生成记录；同一张图重跑过的取最后一条。"""
    name_col = 5 if out_dir == "out" else 4
    rows = {}
    for path in glob.glob(f"{out_dir}/manifest_g*.tsv"):
        for x in read_tsv_rows(path):
            rows[x[name_col]] = x
    return rows


def write_tsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def mean(rows, key):
    return round(sum(r[key] for r in rows) / len(rows), 3)


def rate(rows):
    return (mean(rows, "写对"), len(rows)) if rows else (None, 0)


def score_single_char(ocr, vocab):
    chars = read_tsv_rows("chars/all.tsv")
    rows = []
    for name, x in manifest("out").items():
        record = ocr.get("out/" + name)
        if not record:
            continue
        index, group, ch, q = int(x[0]), x[1], x[2], x[3]
        detected = ocr_text(record)
        cropped = clean(record.get("crop", {}).get("text", ""))
        rows.append({"file": name, "组": group, "字": ch, "精度": q,
                     "复杂度": float(chars[index - 1][2]) if chars[index - 1][1] == ch else None,
                     "OCR字典内": int(ch in vocab), "检测识别": detected, "裁切识别": cropped,
                     "写对": int(detected == ch or cropped == ch)})
    return rows


def summarize_single_char(rows):
    s = {}
    groups = sorted({r["组"] for r in rows})
    s["task1_by_group"] = {g: {q: rate([r for r in rows if r["组"] == g and r["精度"] == q]) for q in QUANTS}
                           for g in groups}
    s["task1_by_group_in_vocab"] = {
        g: {q: rate([r for r in rows if r["组"] == g and r["精度"] == q and r["OCR字典内"]]) for q in QUANTS}
        for g in groups}
    s["task1_vocab_coverage"] = {}
    for g in groups:
        f16 = [r for r in rows if r["组"] == g and r["精度"] == "F16"]
        s["task1_vocab_coverage"][g] = round(sum(r["OCR字典内"] for r in f16) / max(1, len(f16)), 3)

    for script in ["simp", "trad", "dial"]:
        sub = [r for r in rows if r["组"].startswith(script) and r["OCR字典内"] and r["复杂度"]]
        ranked = sorted({(r["字"], r["复杂度"]) for r in sub}, key=lambda t: t[1])
        cuts = [ranked[len(ranked) // 3][1], ranked[2 * len(ranked) // 3][1]] if ranked else [0, 0]

        def tertile(c):
            return "低" if c < cuts[0] else ("中" if c < cuts[1] else "高")
        s[f"task1_complexity_{script}"] = {
            "cuts": cuts,
            **{t: {q: rate([r for r in sub if tertile(r["复杂度"]) == t and r["精度"] == q]) for q in QUANTS}
               for t in "低中高"}}

    correct = {(r["字"], r["精度"]): r["写对"] for r in rows}
    pairs = read_tsv_rows("chars/pairs_index.tsv")
    s["task1_pairs"] = {}
    for q in QUANTS:
        for level in ["all", "1", "2", "3"]:
            pp = [p for p in pairs if (level == "all" or p[1] == level)
                  and (p[2], q) in correct and (p[3], q) in correct]
            simp = [correct[(p[2], q)] for p in pp]
            trad = [correct[(p[3], q)] for p in pp]
            only_simp = sum(1 for a, b in zip(simp, trad) if a and not b)
            only_trad = sum(1 for a, b in zip(simp, trad) if b and not a)
            s["task1_pairs"][f"{q}|L{level}"] = {
                "n": len(pp), "简体对": round(sum(simp) / max(1, len(simp)), 3),
                "繁体对": round(sum(trad) / max(1, len(trad)), 3), "只简体对": only_simp, "只繁体对": only_trad,
                "McNemar_p": round(mcnemar(only_simp, only_trad), 4)}

    f16 = {r["字"] + r["组"]: r["写对"] for r in rows if r["精度"] == "F16"}
    s["task1_flip_vs_F16"] = {q: {
        "F16对→错": sum(1 for r in rows if r["精度"] == q and f16.get(r["字"] + r["组"]) == 1 and not r["写对"]),
        "F16错→对": sum(1 for r in rows if r["精度"] == q and f16.get(r["字"] + r["组"]) == 0 and r["写对"])}
        for q in QUANTS[1:]}
    return s


def score_sign(ocr):
    bank = read_bank("simple-scene-text")
    rows = []
    for name, x in manifest("out_simple-scene-text").items():
        record = ocr.get("out_simple-scene-text/" + name)
        if not record:
            continue
        item = bank[x[1]]
        target, text = clean(item["目标文字"]), ocr_text(record)
        rows.append({"file": name, "题号": x[1], "精度": x[2], "文字类别": item["文字类别"],
                     "对照维度": item["对照维度"], "语体": item["目标文字语体"], "场景搭配": item["场景搭配"],
                     "目标": target, "OCR": text, "逐字正确": int(target in text),
                     "字符错误率": round(min(1, substring_distance(target, text) / len(target)), 3),
                     "多余文字": int(len(text) > len(target) + 1)})
    return rows


def summarize_sign(rows):
    def agg(sub):
        return {"n": len(sub), "逐字正确": mean(sub, "逐字正确"), "CER": mean(sub, "字符错误率")} if sub else None
    s = {"task2": {q: agg([r for r in rows if r["精度"] == q]) for q in QUANTS}}
    for key in ["文字类别", "语体", "场景搭配"]:
        s[f"task2_by_{key}"] = {v: {q: agg([r for r in rows if r["精度"] == q and r[key] == v]) for q in QUANTS}
                                for v in sorted({r[key] for r in rows})}
    return s


def score_multi_region(ocr):
    bank = read_bank("multi-region-text")
    rows = []
    for name, x in manifest("out_multi-region-text").items():
        record = ocr.get("out_multi-region-text/" + name)
        if not record:
            continue
        item = bank[x[1]]
        regions = sorted(json.loads(item["区域标注"]), key=lambda r: r["位置"])
        text = ocr_text(record)
        lines = [(clean(l["text"]), (l["box"][0] + l["box"][2]) / 2) for l in record["lines"]]
        hits, positions = [], []
        for region in regions:
            target = clean(region["目标文字"])
            hits.append(target in text)
            xs = [x_center for s, x_center in lines if target in s]
            positions.append(min(xs) if xs else None)
        found = [p for p in positions if p is not None]
        targets = [clean(r["目标文字"]) for r in regions]
        rows.append({
            "file": name, "题号": x[1], "精度": x[2], "区域数": len(regions), "地区": item["地区"],
            "汉字数": int(item["汉字数"]), "区域写对数": sum(hits), "区域写对率": round(sum(hits) / len(regions), 3),
            "全部写对": int(all(hits)),
            "全对且位置对": int(all(hits) and found == sorted(found) and len(found) == len(regions)),
            "两区互换": int(len(regions) == 2 and all(positions) and positions[0] > positions[1]),
            "OCR": text,
            "字符错误率": round(sum(min(1, substring_distance(t, text) / len(t)) for t in targets) / len(regions), 3)})
    return rows


def summarize_multi_region(rows):
    def agg(sub):
        if not sub:
            return None
        return {"n": len(sub), "区域写对率": mean(sub, "区域写对率"), "全部写对": mean(sub, "全部写对"),
                "全对且位置对": mean(sub, "全对且位置对"), "CER": mean(sub, "字符错误率")}
    return {
        "task3": {q: agg([r for r in rows if r["精度"] == q]) for q in QUANTS},
        "task3_by_regions": {n: {q: agg([r for r in rows if r["精度"] == q and r["区域数"] == n]) for q in QUANTS}
                             for n in [2, 3, 4, 5]},
        "task3_by_region_place": {v: {q: agg([r for r in rows if r["精度"] == q and r["地区"] == v]) for q in QUANTS}
                                  for v in sorted({r["地区"] for r in rows})},
        "task3_swap_items": {q: sum(r["两区互换"] for r in rows if r["精度"] == q) for q in QUANTS}}


def correct_prefix(target, text):
    """从开头起连续写对的字数：每 5 字一档，误差不超过 15%。"""
    length = 0
    for k in range(5, len(target) + 1, 5):
        if substring_distance(target[:k], text[:k + 10]) / k > 0.15:
            break
        length = k
    return length


def score_full_page(ocr):
    bank = read_bank("full-page-text")
    rows = []
    for name, x in manifest("out_full-page-text").items():
        record = ocr.get("out_full-page-text/" + name)
        if not record:
            continue
        item = bank[x[1]]
        target, text = clean(item["目标正文"]), reading_order(record)
        prefix = correct_prefix(target, text)
        rows.append({
            "file": name, "题号": x[1], "精度": x[2], "长度档": int(item["正文字符数"]), "字形": item["字形"],
            "题材": item["题材"], "目标字数": len(target), "OCR字数": len(text),
            "整页CER": round(min(1, edit_distance(text, target) / len(target)), 3),
            "正文CER": round(min(1, substring_distance(target, text) / len(target)), 3),
            "开头连续写对字数": prefix, "开头写对比例": round(min(1, prefix / len(target)), 3),
            "多余字数": max(0, len(text) - len(target)), "OCR": text})
    return rows


def summarize_full_page(rows):
    def agg(sub):
        if not sub:
            return None
        n = len(sub)
        return {"n": n, "正文CER": mean(sub, "正文CER"), "整页CER": mean(sub, "整页CER"),
                "开头写对比例": mean(sub, "开头写对比例"),
                "正文基本写对": round(sum(r["正文CER"] <= 0.05 for r in sub) / n, 3),
                "有乱码填充": round(sum(r["多余字数"] > 0.2 * r["目标字数"] for r in sub) / n, 3)}
    s = {"task4": {q: agg([r for r in rows if r["精度"] == q]) for q in QUANTS}}
    for key in ["长度档", "字形", "题材"]:
        s[f"task4_by_{key}"] = {str(v): {q: agg([r for r in rows if r["精度"] == q and r[key] == v]) for q in QUANTS}
                                for v in sorted({r[key] for r in rows})}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", default="runs/ocr")
    ap.add_argument("--out", default="runs/ocr")
    ap.add_argument("--vocab", default=DEFAULT_VOCAB)
    args = ap.parse_args()

    ocr = {}
    for path in glob.glob(f"{args.ocr}/ocr_g*.jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                ocr[record["file"]] = record
    with open(os.path.expanduser(args.vocab), encoding="utf-8") as f:
        vocab = set(yaml.safe_load(f)["PostProcess"]["character_dict"])

    t1, t2, t3, t4 = score_single_char(ocr, vocab), score_sign(ocr), score_multi_region(ocr), score_full_page(ocr)
    for name, rows in [("1_single_char", t1), ("2_simple_scene", t2), ("3_multi_region", t3), ("4_full_page", t4)]:
        write_tsv(f"{args.out}/score_{name}.tsv", rows)

    summary = {**summarize_single_char(t1), **summarize_sign(t2), **summarize_multi_region(t3),
               **summarize_full_page(t4),
               "counts": {"t1": len(t1), "t2": len(t2), "t3": len(t3), "t4": len(t4), "ocr_files": len(ocr)}}
    with open(f"{args.out}/summary_gen.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
