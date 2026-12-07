"""任务 1：其他裁判（OCR、Claude Opus、GPT 第一版、Grok）和 LPIPS，以 GPT v3 为准，各有什么问题。
运行：~/miniforge3/bin/python analysis_judges.py
  1. 总体一致率、放过率（判对但 v3 认为不完美 / 写错）、冤枉率（判错但 v3 认得出）
  2. 放过 / 冤枉按 tier、字体类别分布
  3. 结论会不会变：各裁判的各精度写对率；能不能看到复杂度的作用
  4. OCR 的典型错误
  5. LPIPS（量化图与 F16 图的感知距离）能不能看出字写坏了"""
import csv, json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import grok_judge as G  # noqa: E402
import codex_judge as C  # noqa: E402
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis_task1.py"), encoding="utf-8").read().split("for metric in")[0])


def L(p):
    d = {}
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if "ai" in r:
            d[r["file"]] = r
    return d


rows = list(csv.DictReader(open(f"{G.T1DIR}/score_1_single_char.tsv", encoding="utf-8"), delimiter="\t"))
meta = {r["file"]: r for r in rows}
f2d = {}
for r in rows:
    f2d[r["file"]] = by[((r["组"], r["字"]), r["精度"])]
sent = {it["file"] for it in G.items()}
opus, gpt1 = L(f"{G.WORK}/opus/stage1.jsonl"), L(f"{G.WORK}/codex/stage1.jsonl")
grok = {**L(f"{G.WORK}/grok/stage1.jsonl"), **L(f"{G.WORK}/grok_unsent/stage1.jsonl")}
J = {"OCR": {f: int(meta[f]["写对"]) for f in meta},
     "Opus": {f: int(G.stage1_match(opus[f])) for f in opus if f in meta},
     "GPT第一版": {f: int(G.stage1_match(gpt1[f])) for f in gpt1 if f in meta},
     "GPT第一版q2": {f: int(G.stage1_match(gpt1[f]) and gpt1[f]["ai"].get("quality") == 2) for f in gpt1 if f in meta},
     "Grok": {f: int(G.stage1_match(grok[f])) for f in grok if f in meta}}
common = sorted(f for f in sent if f in meta and all(f in j for j in J.values()))
print(f"共同集合（送 AI 的单字，五种裁判都判过）：{len(common)} 张\n")

print("1. 以 GPT v3 为准")
print("   裁判          严格一致  宽松一致  | 放过：判对但 v3 不完美  其中 v3 写错 | 冤枉：判错但 v3 认得出")
for k, j in J.items():
    fs = common
    s = np.mean([j[f] == f2d[f]["strict"] for f in fs])
    w = np.mean([j[f] == f2d[f]["loose"] for f in fs])
    pos = [f for f in fs if j[f]]
    neg = [f for f in fs if not j[f]]
    print(f"   {k:12} {s:6.0%}  {w:6.0%}   |  {np.mean([not f2d[f]['strict'] for f in pos]):5.0%} ({len(pos)})"
          f"        {np.mean([not f2d[f]['loose'] for f in pos]):5.0%}      |  {np.mean([f2d[f]['loose'] for f in neg]):5.0%} ({len(neg)})")

print("\n2. 放过（判对但 v3 写错）/ 冤枉（判错但 v3 认得出）按 tier 和字体：比例（分母 = 该组张数）")
for k in ("OCR", "Opus", "GPT第一版", "Grok"):
    j = J[k]
    line = f"   {k:10}"
    for name, cond in (("L1", lambda d: d["tier"] == 1), ("L2", lambda d: d["tier"] == 2), ("L3", lambda d: d["tier"] == 3),
                       ("L4", lambda d: d["tier"] == 4), ("简", lambda d: d["script"] == "simp"), ("繁", lambda d: d["script"] == "trad"),
                       ("方言", lambda d: d["script"] == "dial")):
        fs = [f for f in common if cond(f2d[f])]
        fp = np.mean([j[f] and not f2d[f]["loose"] for f in fs])
        fn = np.mean([(not j[f]) and f2d[f]["loose"] for f in fs])
        line += f"  {name} 放{fp:3.0%}/冤{fn:3.0%}"
    print(line)

print("\n3a. 各裁判得出的各精度写对率（共同集合内）F16 / Q8_0 / Q4_K_M / Q2_K")
for k in ["v3严格", "v3宽松"] + list(J):
    vals = []
    for q in Q:
        fs = [f for f in common if f2d[f]["q"] == q]
        if k == "v3严格":
            vals.append(np.mean([f2d[f]["strict"] for f in fs]))
        elif k == "v3宽松":
            vals.append(np.mean([f2d[f]["loose"] for f in fs]))
        else:
            vals.append(np.mean([J[k][f] for f in fs]))
    print(f"   {k:12} " + " / ".join(f"{v:.2f}" for v in vals))

print("\n3b. 能不能看到『复杂度管精度』：F16+Q8_0+Q4_K_M、共同集合内，裁判判对 ~ tier + 复杂度(z) + 繁体 + 方言，复杂度的 z")
mu, sd = np.mean([d["cx"] for d in D]), np.std([d["cx"] for d in D])
fs = [f for f in common if f2d[f]["q"] != "Q2_K"]
X = np.array([[f2d[f]["tier"], (f2d[f]["cx"] - mu) / sd, f2d[f]["script"] == "trad", f2d[f]["script"] == "dial"] for f in fs], float)
for k in ["v3严格", "v3宽松"] + list(J):
    y = [f2d[f]["strict"] if k == "v3严格" else f2d[f]["loose"] if k == "v3宽松" else J[k][f] for f in fs]
    b, se = logit(X, y)
    print(f"   {k:12} tier z={b[1] / se[1]:+.1f}   复杂度 z={b[2] / se[2]:+.1f}")

print("\n4. OCR 的问题（全部 1852 张）")
allf = list(meta)
ocr_ok_v3_bad = [f for f in allf if J["OCR"][f] and not f2d[f]["loose"]]
ocr_bad_v3_ok = [f for f in allf if not J["OCR"][f] and f2d[f]["loose"]]
print(f"   OCR 判对、v3 写错：{len(ocr_ok_v3_bad)} 张；OCR 判错、v3 认得出：{len(ocr_bad_v3_ok)} 张")
out_dict = [f for f in ocr_bad_v3_ok if meta[f]["OCR字典内"] == "0"]
print(f"   后者中目标字不在 OCR 字典里：{len(out_dict)} 张（OCR 根本输出不了这个字）")
import unicodedata
same_simp = 0
for f in ocr_bad_v3_ok:
    rd = meta[f]["检测识别"] or meta[f]["裁切识别"]
    if rd and rd != meta[f]["字"] and f2d[f]["script"] == "trad":
        same_simp += 1
print(f"   后者中繁体目标、OCR 读成了别的字（常见是读成简体）：{same_simp} 张")
ex = [(meta[f]["字"], meta[f]["检测识别"] or meta[f]["裁切识别"]) for f in ocr_bad_v3_ok if f2d[f]["script"] == "trad"][:12]
print("   例（目标→OCR）：" + "  ".join(f"{a}→{b or '∅'}" for a, b in ex))
ex = [(meta[f]["字"], meta[f]["检测识别"] or meta[f]["裁切识别"], f2d[f]["q"]) for f in ocr_ok_v3_bad][:12]
print("   OCR 判对但 v3 写错的例（目标/OCR 读到/精度）：" + "  ".join(f"{a}/{b}/{q}" for a, b, q in ex))

print("\n5. LPIPS（量化图 vs 同 prompt 的 F16 图）")
lp = {r["file"]: float(r["lpips"]) for r in csv.DictReader(open(f"{G.WORK}/final/lpips_vs_f16.csv", encoding="utf-8")) if r["task"] == "1_single_char"}
for metric, nm in (("strict", "严格"), ("loose", "宽松")):
    line = f"   {nm}：F16 对的字，在该精度下丢了 → LPIPS 能否区分（AUC）"
    for q in ("Q8_0", "Q4_K_M", "Q2_K"):
        lost, kept = [], []
        for c in chars:
            if not by[(c, "F16")][metric]:
                continue
            f = next(ff for ff, d in f2d.items() if d is by[(c, q)])
            (kept if by[(c, q)][metric] else lost).append(lp[f])
        a = stats.mannwhitneyu(lost, kept).statistic / (len(lost) * len(kept)) if lost and kept else float("nan")
        line += f"   {q}: AUC {a:.2f}（丢 {len(lost)}/保 {len(kept)}）"
    print(line)
print("   各精度 LPIPS 中位数：" + "  ".join(f"{q} {np.median([lp[f] for f in lp if f2d[f]['q'] == q]):.3f}" for q in ("Q8_0", "Q4_K_M", "Q2_K")))
