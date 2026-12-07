"""用 OCR 结果给四个生图任务打分（OCR 初评，供人工复核）。输出 runs/ocr/score_*.tsv 和 summary_gen.json。"""
import csv, glob, json, math, os, re, unicodedata, collections, yaml
ROOT = os.environ.get("HB_GEN_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); R = f"{ROOT}/runs/ocr"
QS = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
ocr = {}
for f in glob.glob(f"{R}/ocr_g*.jsonl"):
    for l in open(f, encoding="utf-8"):
        j = json.loads(l); ocr[j["file"]] = j
def clean(s):  # 去掉空白、标点、符号，只比文字本身；不做 NFKC 以免改动繁体/罕见字
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PZSC")
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]
def sub_ed(pat, text):  # pat 在 text 中任意位置的最小编辑距离（近似子串匹配）
    p = [0] * (len(text) + 1)
    for i, cp in enumerate(pat, 1):
        c = [i]
        for j, ct in enumerate(text, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (cp != ct)))
        p = c
    return min(p)
def joined(j): return clean("".join(l["text"] for l in j["lines"]))
def manifest(d):
    rows = {}
    for f in glob.glob(f"{ROOT}/{d}/manifest_g*.tsv"):
        for l in open(f, encoding="utf-8"):
            x = l.rstrip("\n").split("\t"); rows[x[5] if d == "out" else x[4]] = x
    return rows
def mcnemar(b, c):  # 精确二项检验，双侧
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)
S = {}
# OCR 字典：识别模型能输出的字
d = glob.glob(os.path.expanduser("~/.paddlex/official_models/PP-OCRv5_server_rec/inference.yml"))[0]
vocab = set(yaml.safe_load(open(d, encoding="utf-8"))["PostProcess"]["character_dict"])

# ---------- 任务 1 单字 ----------
chars = [l.rstrip("\n").split("\t") for l in open(f"{ROOT}/chars/all.tsv", encoding="utf-8") if not l.startswith("#")]
t1 = []
for fn, x in manifest("out").items():
    row, grp, ch, q = int(x[0]), x[1], x[2], x[3]
    j = ocr.get("out/" + fn)
    if not j: continue
    det = joined(j); crop = clean(j.get("crop", {}).get("text", ""))
    ok = int(det == ch or crop == ch)
    comp = float(chars[row - 1][2]) if chars[row - 1][1] == ch else None
    t1.append({"file": fn, "组": grp, "字": ch, "精度": q, "复杂度": comp, "OCR字典内": int(ch in vocab),
               "检测识别": det, "裁切识别": crop, "写对": ok})
with open(f"{R}/score_1_single_char.tsv", "w", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(t1[0]), delimiter="\t"); w.writeheader(); w.writerows(t1)
def rate(rows): return (round(sum(r["写对"] for r in rows) / len(rows), 3), len(rows)) if rows else (None, 0)
groups = sorted({r["组"] for r in t1})
S["task1_by_group"] = {g: {q: rate([r for r in t1 if r["组"] == g and r["精度"] == q]) for q in QS} for g in groups}
S["task1_by_group_in_vocab"] = {g: {q: rate([r for r in t1 if r["组"] == g and r["精度"] == q and r["OCR字典内"]]) for q in QS} for g in groups}
S["task1_vocab_coverage"] = {g: round(sum(r["OCR字典内"] for r in t1 if r["组"] == g and r["精度"] == "F16") / max(1, len([r for r in t1 if r["组"] == g and r["精度"] == "F16"])), 3) for g in groups}
# 复杂度三分位（简体 / 繁体 / 方言 各自分，在字典内的字上）
for pre in ["simp", "trad", "dial"]:
    rs = [r for r in t1 if r["组"].startswith(pre) and r["OCR字典内"] and r["复杂度"]]
    cs = sorted({(r["字"], r["复杂度"]) for r in rs}, key=lambda t: t[1])
    cut = [cs[len(cs) // 3][1], cs[2 * len(cs) // 3][1]] if cs else [0, 0]
    tier = lambda c: "低" if c < cut[0] else ("中" if c < cut[1] else "高")
    S[f"task1_complexity_{pre}"] = {"cuts": cut, **{t: {q: rate([r for r in rs if tier(r["复杂度"]) == t and r["精度"] == q]) for q in QS} for t in "低中高"}}
# 简繁配对 McNemar：同一对、同一精度，简体写对 vs 繁体写对
look = collections.defaultdict(dict)
for r in t1: look[(r["字"], r["精度"])] = r["写对"]
pairs = [l.rstrip("\n").split("\t") for l in open(f"{ROOT}/chars/pairs_index.tsv", encoding="utf-8") if not l.startswith("#")]
S["task1_pairs"] = {}
for q in QS:
    for lv in ["all", "1", "2", "3"]:
        pp = [p for p in pairs if (lv == "all" or p[1] == lv) and (p[2], q) in look and (p[3], q) in look]
        a = [look[(p[2], q)] for p in pp]; b = [look[(p[3], q)] for p in pp]
        b10 = sum(1 for x, y in zip(a, b) if x and not y); b01 = sum(1 for x, y in zip(a, b) if y and not x)
        S["task1_pairs"][f"{q}|L{lv}"] = {"n": len(pp), "简体对": round(sum(a) / max(1, len(a)), 3), "繁体对": round(sum(b) / max(1, len(b)), 3),
                                          "只简体对": b10, "只繁体对": b01, "McNemar_p": round(mcnemar(b10, b01), 4)}
# 与 F16 逐字一致率
f16 = {r["字"] + r["组"]: r["写对"] for r in t1 if r["精度"] == "F16"}
S["task1_flip_vs_F16"] = {q: {"F16对→错": sum(1 for r in t1 if r["精度"] == q and f16.get(r["字"] + r["组"]) == 1 and not r["写对"]),
                              "F16错→对": sum(1 for r in t1 if r["精度"] == q and f16.get(r["字"] + r["组"]) == 0 and r["写对"])} for q in QS[1:]}

# ---------- 任务 2 简单场景 ----------
bank = {r["题号"]: r for r in csv.DictReader(open(f"{ROOT}/data/simple-scene-text/eval.csv", encoding="utf-8-sig"))}
t2 = []
for fn, x in manifest("out_simple-scene-text").items():
    j = ocr.get("out_simple-scene-text/" + fn)
    if not j: continue
    b = bank[x[1]]; tgt = clean(b["目标文字"]); txt = joined(j)
    t2.append({"file": fn, "题号": x[1], "精度": x[2], "文字类别": b["文字类别"], "对照维度": b["对照维度"], "语体": b["目标文字语体"],
               "场景搭配": b["场景搭配"], "目标": tgt, "OCR": txt, "逐字正确": int(tgt in txt),
               "字符错误率": round(min(1, sub_ed(tgt, txt) / len(tgt)), 3), "多余文字": int(len(txt) > len(tgt) + 1)})
with open(f"{R}/score_2_simple_scene.tsv", "w", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(t2[0]), delimiter="\t"); w.writeheader(); w.writerows(t2)
def agg(rows, key="逐字正确"): return {"n": len(rows), key: round(sum(r[key] for r in rows) / len(rows), 3), "CER": round(sum(r["字符错误率"] for r in rows) / len(rows), 3)} if rows else None
S["task2"] = {q: agg([r for r in t2 if r["精度"] == q]) for q in QS}
for k in ["文字类别", "语体", "场景搭配"]:
    S[f"task2_by_{k}"] = {v: {q: agg([r for r in t2 if r["精度"] == q and r[k] == v]) for q in QS} for v in sorted({r[k] for r in t2})}

# ---------- 任务 3 多区域 ----------
bank = {r["题号"]: r for r in csv.DictReader(open(f"{ROOT}/data/multi-region-text/eval.csv", encoding="utf-8-sig"))}
t3 = []
for fn, x in manifest("out_multi-region-text").items():
    j = ocr.get("out_multi-region-text/" + fn)
    if not j: continue
    b = bank[x[1]]; regs = sorted(json.loads(b["区域标注"]), key=lambda r: r["位置"])
    txt = joined(j); lines = [(clean(l["text"]), (l["box"][0] + l["box"][2]) / 2) for l in j["lines"]]
    hits, xs = [], []
    for r in regs:
        t = clean(r["目标文字"]); hit = t in txt; hits.append(hit)
        xc = [xc for s, xc in lines if t in s]
        xs.append(min(xc) if xc else None)
    found = [v for v in xs if v is not None]
    order_ok = int(all(h for h in hits) and found == sorted(found) and len(found) == len(regs))
    swapped = int(len(regs) == 2 and all(xs) and xs[0] > xs[1])
    t3.append({"file": fn, "题号": x[1], "精度": x[2], "区域数": len(regs), "地区": b["地区"], "汉字数": int(b["汉字数"]),
               "区域写对数": sum(hits), "区域写对率": round(sum(hits) / len(regs), 3), "全部写对": int(all(hits)),
               "全对且位置对": order_ok, "两区互换": swapped, "OCR": txt,
               "字符错误率": round(sum(min(1, sub_ed(clean(r["目标文字"]), txt) / len(clean(r["目标文字"]))) for r in regs) / len(regs), 3)})
with open(f"{R}/score_3_multi_region.tsv", "w", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(t3[0]), delimiter="\t"); w.writeheader(); w.writerows(t3)
def agg3(rows): return {"n": len(rows), "区域写对率": round(sum(r["区域写对率"] for r in rows) / len(rows), 3),
                        "全部写对": round(sum(r["全部写对"] for r in rows) / len(rows), 3),
                        "全对且位置对": round(sum(r["全对且位置对"] for r in rows) / len(rows), 3),
                        "CER": round(sum(r["字符错误率"] for r in rows) / len(rows), 3)} if rows else None
S["task3"] = {q: agg3([r for r in t3 if r["精度"] == q]) for q in QS}
S["task3_by_regions"] = {n: {q: agg3([r for r in t3 if r["精度"] == q and r["区域数"] == n]) for q in QS} for n in [2, 3, 4, 5]}
S["task3_by_region_place"] = {v: {q: agg3([r for r in t3 if r["精度"] == q and r["地区"] == v]) for q in QS} for v in sorted({r["地区"] for r in t3})}
S["task3_swap_items"] = {q: sum(r["两区互换"] for r in t3 if r["精度"] == q) for q in QS}

# ---------- 任务 4 整页 ----------
bank = {r["题号"]: r for r in csv.DictReader(open(f"{ROOT}/data/full-page-text/eval.csv", encoding="utf-8-sig"))}
def reading_order(j):
    ls = sorted(j["lines"], key=lambda l: ((l["box"][1] + l["box"][3]) / 2, l["box"][0]))
    rows, cur, last = [], [], None
    for l in ls:
        yc, h = (l["box"][1] + l["box"][3]) / 2, l["box"][3] - l["box"][1]
        if last is not None and yc - last > 0.5 * h: rows.append(cur); cur = []
        cur.append(l); last = yc
    if cur: rows.append(cur)
    return clean("".join(l["text"] for r in rows for l in sorted(r, key=lambda l: l["box"][0])))
t4 = []
for fn, x in manifest("out_full-page-text").items():
    j = ocr.get("out_full-page-text/" + fn)
    if not j: continue
    b = bank[x[1]]; tgt = clean(b["目标正文"]); txt = reading_order(j)
    e = ed(txt, tgt)
    sub = sub_ed(tgt, txt) / len(tgt)                      # 目标正文在图中（允许多余文字）的近似子串 CER
    k_ok = 0                                               # 从开头起连续写对的长度（每 5 字一档，误差 ≤15%）
    for k in range(5, len(tgt) + 1, 5):
        if sub_ed(tgt[:k], txt[:k + 10]) / k <= 0.15: k_ok = k
        else: break
    t4.append({"file": fn, "题号": x[1], "精度": x[2], "长度档": int(b["正文字符数"]), "字形": b["字形"], "题材": b["题材"],
               "目标字数": len(tgt), "OCR字数": len(txt), "整页CER": round(min(1, e / len(tgt)), 3), "正文CER": round(min(1, sub), 3),
               "开头连续写对字数": k_ok, "开头写对比例": round(min(1, k_ok / len(tgt)), 3), "多余字数": max(0, len(txt) - len(tgt)), "OCR": txt})
with open(f"{R}/score_4_full_page.tsv", "w", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(t4[0]), delimiter="\t"); w.writeheader(); w.writerows(t4)
def agg4(rows): return {"n": len(rows), "正文CER": round(sum(r["正文CER"] for r in rows) / len(rows), 3),
                        "整页CER": round(sum(r["整页CER"] for r in rows) / len(rows), 3),
                        "开头写对比例": round(sum(r["开头写对比例"] for r in rows) / len(rows), 3),
                        "正文基本写对": round(sum(r["正文CER"] <= 0.05 for r in rows) / len(rows), 3),
                        "有乱码填充": round(sum(r["多余字数"] > 0.2 * r["目标字数"] for r in rows) / len(rows), 3)} if rows else None
S["task4"] = {q: agg4([r for r in t4 if r["精度"] == q]) for q in QS}
for k in ["长度档", "字形", "题材"]:
    S[f"task4_by_{k}"] = {str(v): {q: agg4([r for r in t4 if r["精度"] == q and r[k] == v]) for q in QS} for v in sorted({r[k] for r in t4})}
S["counts"] = {"t1": len(t1), "t2": len(t2), "t3": len(t3), "t4": len(t4), "ocr_files": len(ocr)}
json.dump(S, open(f"{R}/summary_gen.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(S["counts"]), json.dumps(S["task2"], ensure_ascii=False), json.dumps(S["task3"], ensure_ascii=False), json.dumps(S["task4"], ensure_ascii=False))
