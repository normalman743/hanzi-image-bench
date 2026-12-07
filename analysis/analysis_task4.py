"""任务 4 整页分析（GPT rubric v3 为准）：只用四个精度都判完的题（30 题 × 4 = 120 张，长度 × 字形各 5 题）。
运行：~/miniforge3/bin/python analysis_task4.py
  A. 各精度逐字写对率（宽松 / 严格），题级配对 Wilcoxon（vs F16）
  B. 按长度、字形
  C. 多出来的字（读到的字数 − 目标字数）、乱码字（□）
  D. 独立出错模型：整页全对的预测 p^n
  E. 和 OCR 的正文 CER 对照"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import grok_judge as G  # noqa: E402
import codex_judge as C  # noqa: E402

Q = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
v3 = {}
for l in open(f"{G.WORK}/codex_v3/stage1.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if "ai" in r:
        v3[r["file"]] = r
bank = {r["题号"]: r for r in csv.DictReader(open(f"{G.REPO}/data/full-page-text/eval.csv", encoding="utf-8-sig"))}
rows = list(csv.DictReader(open(f"{G.T1DIR}/score_4_full_page.tsv", encoding="utf-8"), delimiter="\t"))
by = defaultdict(dict)
for r in rows:
    if r["file"] in v3:
        by[r["题号"]][r["精度"]] = r
ids = sorted(k for k, v in by.items() if len(v) == 4)
print(f"四精度齐全的题：{len(ids)}（{len(ids) * 4} 张）")

D = {}
for k in ids:
    for q in Q:
        r = by[k][q]
        rec = v3[r["file"]]
        s = C.v3_score(rec)
        n = len(rec["target"])
        reads = [x for x in rec["ai"].get("chars") or [] if isinstance(x, dict)]
        D[(k, q)] = {"lo": s["字宽松"], "st": s["字严格"], "n": n, "nread": len(reads),
                     "box": sum(1 for x in reads if (x.get("read") or "□") in ("□", "")),
                     "cer": float(r["正文CER"]) if r.get("正文CER") not in (None, "") else np.nan,
                     "len": bank[k]["正文字符数"], "script": bank[k]["字形"]}

print("\nA. 逐字写对率（题平均）：宽松 / 严格；与 F16 的配对 Wilcoxon（宽松）")
for q in Q:
    lo = [D[(k, q)]["lo"] for k in ids]
    st = [D[(k, q)]["st"] for k in ids]
    line = f"  {q:7} 宽松 {np.mean(lo):.2f}  严格 {np.mean(st):.2f}"
    if q != "F16":
        base = [D[(k, 'F16')]["lo"] for k in ids]
        diff = np.array(lo) - np.array(base)
        p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        line += f"   与 F16 差 {np.mean(diff):+.2f}  p={p:.2g}"
    print(line)

print("\nB. 按长度 / 字形：宽松（严格）  F16 / Q8_0 / Q4_K_M / Q2_K")
for key, vals in (("len", ("50", "100", "200")), ("script", ("简体", "繁体"))):
    for v in vals:
        ks = [k for k in ids if D[(k, 'F16')][key] == v]
        print(f"  {v:4} n={len(ks):2}  " + "  ".join(
            f"{np.mean([D[(k, q)]['lo'] for k in ks]):.2f}({np.mean([D[(k, q)]['st'] for k in ks]):.2f})" for q in Q))

print("\nC. 多出来的字和乱码字：读到字数/目标字数（中位）、有 □ 的页比例、□ 占读到字的比例")
for q in Q:
    ratio = [D[(k, q)]["nread"] / D[(k, q)]["n"] for k in ids]
    boxp = np.mean([D[(k, q)]["box"] > 0 for k in ids])
    boxs = sum(D[(k, q)]["box"] for k in ids) / max(1, sum(D[(k, q)]["nread"] for k in ids))
    print(f"  {q:7} 读到/目标 中位 {np.median(ratio):.2f}（最大 {max(ratio):.2f}）  有乱码的页 {boxp:.0%}  乱码占比 {boxs:.0%}")

print("\nD. 独立出错模型：整页全对预测 p^n（p = 该精度逐字宽松写对率）与观测")
for q in Q:
    p = sum(D[(k, q)]["lo"] * D[(k, q)]["n"] for k in ids) / sum(D[(k, q)]["n"] for k in ids)
    pred = np.mean([p ** D[(k, q)]["n"] for k in ids])
    obs = np.mean([D[(k, q)]["lo"] == 1 and D[(k, q)]["nread"] == D[(k, q)]["n"] for k in ids])
    print(f"  {q:7} p={p:.3f}  预测整页全对 {pred:.3f}  观测 {obs:.3f}")

print("\nE. OCR 正文 CER（题平均）与 1 − 逐字宽松写对率")
for q in Q:
    cer = np.nanmean([D[(k, q)]["cer"] for k in ids])
    print(f"  {q:7} OCR CER {cer:.2f}   1−GPT宽松 {1 - np.mean([D[(k, q)]['lo'] for k in ids]):.2f}")
