"""合并三级判定：OCR → Claude Opus → 人工（招牌任务中人工复核过的图）。

python3 opus_final.py --scores runs/ocr --work opus --manual manual_review/task2_manual_review.tsv \
                      --data data --chars chars
输出 <work>/final_verdicts.tsv、<work>/human_review.tsv、<work>/summary_tier2.json。
未送 AI 的图沿用 OCR；送 AI 的图用 Opus；人工复核过的以人工为准。
送 AI 的图在以下情况列入人工复核：AI 与 OCR 冲突、AI 把握 < 0.8、AI 判错且为生僻字或方言字。
"""
import argparse
import collections
import csv
import json

from metrics import mcnemar

QUANTS = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
MIN_AI_CONFIDENCE = 0.8
TASKS = ["1_single_char", "2_simple_scene", "3_multi_region"]
REVIEW_COLUMNS = ["task", "file", "精度", "目标", "OCR判定", "AI盲读", "AI判定", "AI来源", "AI把握分数",
                  "AI错误类型", "复核原因", "AI备注"]


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_tsv(path, rows, columns, **kw):
    with open(path, "w", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns, delimiter="\t", **kw)
        w.writeheader()
        w.writerows(rows)


def rate(rows, key="最终"):
    return (round(sum(int(r[key]) for r in rows) / len(rows), 3), len(rows)) if rows else (None, 0)


class Verdicts:
    def __init__(self, tier2, human):
        self.tier2, self.human = tier2, human
        self.final, self.review = [], []

    def decide(self, task, r, ocr_key, rare):
        f, ocr = r["file"], int(r[ocr_key])
        row = {"task": task, "file": f, "精度": r["精度"], "OCR判定": ocr, "送AI": 0, "送AI原因": "", "AI盲读": "",
               "AI判定": "", "AI来源": "", "AI把握分数": "", "人工判定": "", "最终判定": ocr, "最终来源": "OCR"}
        t = self.tier2.get(f)
        if t and t["AI判定"] != "":
            ai = int(t["AI判定"])
            conf = float(t["AI把握分数"]) if t["AI把握分数"] not in ("", "None") else None
            row.update({"送AI": 1, "送AI原因": t["送AI原因"], "AI盲读": t["AI盲读"], "AI判定": ai,
                        "AI来源": t["AI来源"], "AI把握分数": conf, "最终判定": ai, "最终来源": "Opus"})
            reasons = []
            if ai != ocr:
                reasons.append("AI与OCR冲突")
            if conf is None or conf < MIN_AI_CONFIDENCE:
                reasons.append("AI把握<0.8")
            if ai == 0 and rare:
                reasons.append("AI判错且为生僻/方言字")
            if reasons:
                self.review.append({**row, "目标": t["目标"], "复核原因": "；".join(reasons),
                                    "AI备注": t["AI备注"], "AI错误类型": t["AI错误类型"]})
        if f in self.human:
            row.update({"人工判定": self.human[f], "最终判定": self.human[f], "最终来源": "人工"})
        self.final.append(row)
        return row["最终判定"]


def region_rate(r, stage1):
    """多区域图的区域写对率：送 AI 的图按 Opus 盲读的各招牌重算。"""
    if r["file"] not in stage1:
        return float(r["区域写对率"])
    if r["最终"]:
        return 1.0
    record = stage1[r["file"]]
    signs = ["".join(s.split()) for s in record["ai"].get("signs") or []]
    targets = record["targets"]
    return round(sum(any("".join(t.split()) in s for s in signs) for t in targets) / len(targets), 3)


def summarize_single_char(t1, pairs):
    s = {"task1_overall": {q: {
        "OCR_字典内": rate([r for r in t1 if r["精度"] == q and r["OCR字典内"] == "1"], "写对"),
        "最终_字典内": rate([r for r in t1 if r["精度"] == q and r["OCR字典内"] == "1"]),
        "OCR_全部": rate([r for r in t1 if r["精度"] == q], "写对"),
        "最终_全部": rate([r for r in t1 if r["精度"] == q])} for q in QUANTS}}
    s["task1_by_group"] = {g: {q: rate([r for r in t1 if r["组"] == g and r["精度"] == q]) for q in QUANTS}
                           for g in sorted({r["组"] for r in t1})}

    for script in ["simp", "trad", "dial"]:
        sub = [r for r in t1 if r["组"].startswith(script) and r["复杂度"]]
        ranked = sorted({(r["字"], float(r["复杂度"])) for r in sub}, key=lambda t: t[1])
        cuts = [ranked[len(ranked) // 3][1], ranked[2 * len(ranked) // 3][1]]

        def tertile(c):
            return "低" if c < cuts[0] else ("中" if c < cuts[1] else "高")
        s[f"task1_complexity_{script}"] = {
            "cuts": cuts,
            **{t: {q: rate([r for r in sub if tertile(float(r["复杂度"])) == t and r["精度"] == q]) for q in QUANTS}
               for t in "低中高"}}

    correct = {(r["字"], r["精度"]): r["最终"] for r in t1}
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
                "n": len(pp), "简体对": round(sum(simp) / len(simp), 3), "繁体对": round(sum(trad) / len(trad), 3),
                "只简体对": only_simp, "只繁体对": only_trad, "McNemar_p": round(mcnemar(only_simp, only_trad), 4)}

    f16 = {r["字"] + r["组"]: r["最终"] for r in t1 if r["精度"] == "F16"}
    flips = {}
    for q in QUANTS[1:]:
        lost = sum(1 for r in t1 if r["精度"] == q and f16[r["字"] + r["组"]] == 1 and not r["最终"])
        gained = sum(1 for r in t1 if r["精度"] == q and f16[r["字"] + r["组"]] == 0 and r["最终"])
        flips[q] = {"F16对→错": lost, "F16错→对": gained, "McNemar_p": round(mcnemar(lost, gained), 6)}
    s["task1_flip_vs_F16"] = flips
    return s


def summarize_sign_and_regions(t2, t3, bank2):
    def agg3(rows):
        if not rows:
            return None
        n = len(rows)
        return {"n": n, "区域写对率": round(sum(r["区域写对率F"] for r in rows) / n, 3),
                "全对且位置对": round(sum(r["最终"] for r in rows) / n, 3),
                "OCR_全对且位置对": round(sum(int(r["全对且位置对"]) for r in rows) / n, 3)}
    categories = sorted({b["文字类别"] for b in bank2.values()})
    return {
        "task2": {q: {"OCR": rate([r for r in t2 if r["精度"] == q], "逐字正确"),
                      "最终": rate([r for r in t2 if r["精度"] == q])} for q in QUANTS},
        "task2_by_文字类别": {c: {q: rate([r for r in t2 if r["精度"] == q and bank2[r["题号"]]["文字类别"] == c])
                                for q in QUANTS} for c in categories},
        "task3": {q: agg3([r for r in t3 if r["精度"] == q]) for q in QUANTS},
        "task3_by_regions": {n: {q: agg3([r for r in t3 if r["精度"] == q and r["区域数"] == n]) for q in QUANTS}
                             for n in "2345"},
        "task3_by_region_place": {v: {q: agg3([r for r in t3 if r["精度"] == q and r["地区"] == v]) for q in QUANTS}
                                  for v in sorted({r["地区"] for r in t3})}}


def summarize_tiers(final, review):
    sent = [r for r in final if r["送AI"]]
    tiers = {}
    for t in TASKS:
        sent_t = [r for r in sent if r["task"] == t]
        tiers[t] = {
            "图数": sum(1 for r in final if r["task"] == t), "送AI": len(sent_t),
            "最终来源": dict(collections.Counter(r["最终来源"] for r in final if r["task"] == t)),
            "OCR对→AI错": sum(1 for r in sent_t if r["OCR判定"] == 1 and r["AI判定"] == 0),
            "OCR错→AI对": sum(1 for r in sent_t if r["OCR判定"] == 0 and r["AI判定"] == 1),
            "AI与OCR一致率": round(sum(1 for r in sent_t if r["OCR判定"] == r["AI判定"]) / max(1, len(sent_t)), 3),
            "AI来源": dict(collections.Counter(r["AI来源"] for r in sent_t)),
            "需人工复核": sum(1 for r in review if r["task"] == t)}
    tiers["送AI原因_task1"] = dict(collections.Counter(
        x for r in sent if r["task"] == "1_single_char" for x in r["送AI原因"].split("；")))
    human = [r for r in final if r["人工判定"] != ""]
    return {
        "tiers": tiers,
        "opus_vs_human_task2": {
            "n": len(human), "一致": sum(1 for r in human if r["AI判定"] == r["人工判定"]),
            "OCR与人工一致": sum(1 for r in human if r["OCR判定"] == r["人工判定"]),
            "不一致明细": [{"file": r["file"], "人工": r["人工判定"], "Opus": r["AI判定"], "Opus盲读": r["AI盲读"]}
                       for r in human if r["AI判定"] != r["人工判定"]]},
        "review_reasons": dict(collections.Counter(x for r in review for x in r["复核原因"].split("；")))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="runs/ocr")
    ap.add_argument("--work", default="opus")
    ap.add_argument("--manual", default="manual_review/task2_manual_review.tsv")
    ap.add_argument("--data", default="data")
    ap.add_argument("--chars", default="chars")
    args = ap.parse_args()

    t1 = read_tsv(f"{args.scores}/score_1_single_char.tsv")
    t2 = read_tsv(f"{args.scores}/score_2_simple_scene.tsv")
    t3 = read_tsv(f"{args.scores}/score_3_multi_region.tsv")
    tier2 = {r["file"]: r for r in read_csv(f"{args.work}/tier2.csv")}
    with open(f"{args.work}/stage1.jsonl", encoding="utf-8") as f:
        stage1 = {r["file"]: r for r in map(json.loads, f)}
    human = {r["file"]: int(r["人工判定"] == "对") for r in read_tsv(args.manual)}
    bank2 = {r["题号"]: r for r in read_csv(f"{args.data}/simple-scene-text/eval.csv")}
    with open(f"{args.chars}/pairs_index.tsv", encoding="utf-8") as f:
        pairs = [line.rstrip("\n").split("\t") for line in f if not line.startswith("#")]

    v = Verdicts(tier2, human)
    for r in t1:
        r["最终"] = v.decide("1_single_char", r, "写对", r["组"].startswith("dial") or r["OCR字典内"] == "0")
    for r in t2:
        r["最终"] = v.decide("2_simple_scene", r, "逐字正确", bank2[r["题号"]]["文字类别"] == "地方用词")
    for r in t3:
        r["最终"] = v.decide("3_multi_region", r, "全对且位置对", False)
        r["区域写对率F"] = region_rate(r, stage1)

    summary = {**summarize_single_char(t1, pairs), **summarize_sign_and_regions(t2, t3, bank2),
               **summarize_tiers(v.final, v.review)}
    write_tsv(f"{args.work}/final_verdicts.tsv", v.final, list(v.final[0]))
    write_tsv(f"{args.work}/human_review.tsv", v.review, REVIEW_COLUMNS, extrasaction="ignore")
    with open(f"{args.work}/summary_tier2.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
