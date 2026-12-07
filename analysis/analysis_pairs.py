"""任务 1 简繁配对（60 对，两边常用程度对齐）：同一个字简体 vs 繁体，McNemar（GPT v3 为准）。
另看繁体比简体多出来的复杂度（Δ复杂度）能不能解释"简体对、繁体错"。运行：~/miniforge3/bin/python analysis_pairs.py"""
import csv, json, os, sys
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
img = {}
for r in csv.DictReader(open(f"{G.T1DIR}/score_1_single_char.tsv", encoding="utf-8"), delimiter="\t"):
    img[(r["组"], r["字"], r["精度"])] = C.v3_score(v3[r["file"]])
pairs = [l.rstrip("\n").split("\t") for l in open(f"{G.REPO}/chars/pairs_index.tsv", encoding="utf-8") if not l.startswith("#")]
P = []
for pid, lv, s, t, cs, ct, gs, gt in pairs:
    if all((gs, s, q) in img and (gt, t, q) in img for q in Q):
        P.append({"id": pid, "lv": int(lv), "s": s, "t": t, "dcx": float(ct) - float(cs), "gs": gs, "gt": gt})
print(f"配对 {len(P)} 对（四个精度都有图）")

for metric, key in (("宽松", "图宽松"), ("严格", "图严格")):
    print(f"\n== {metric}")
    for q in Q:
        a = [img[(p["gs"], p["s"], q)][key] for p in P]
        b = [img[(p["gt"], p["t"], q)][key] for p in P]
        n10 = sum(x and not y for x, y in zip(a, b))
        n01 = sum(y and not x for x, y in zip(a, b))
        pv = stats.binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1
        print(f"  {q:7} 简体 {np.mean(a):.2f}  繁体 {np.mean(b):.2f}   只简体对 {n10:2}  只繁体对 {n01:2}  p={pv:.2g}")
    print("  按级别（F16 / Q2_K）：简体 vs 繁体")
    for lv in (1, 2, 3):
        ps = [p for p in P if p["lv"] == lv]
        f = lambda q, side: np.mean([img[(p["g" + side], p[side], q)][key] for p in ps])
        print(f"    L{lv} n={len(ps)}  F16 {f('F16', 's'):.2f} vs {f('F16', 't'):.2f}   Q2_K {f('Q2_K', 's'):.2f} vs {f('Q2_K', 't'):.2f}")

print("\n== Δ复杂度（繁 − 简）能否解释『简体对、繁体错』（F16+Q8_0+Q4_K_M，简体写对的对）")
for metric, key in (("宽松", "图宽松"), ("严格", "图严格")):
    d_lost, d_kept = [], []
    for q in Q[:3]:
        for p in P:
            if img[(p["gs"], p["s"], q)][key]:
                (d_kept if img[(p["gt"], p["t"], q)][key] else d_lost).append(p["dcx"])
    if d_lost and d_kept:
        auc = stats.mannwhitneyu(d_lost, d_kept).statistic / (len(d_lost) * len(d_kept))
        print(f"  {metric}：繁体丢了 {len(d_lost)} 次，Δ中位 {np.median(d_lost):.0f}；繁体也对 {len(d_kept)} 次，Δ中位 {np.median(d_kept):.0f}；AUC {auc:.2f}")
print("\n例：F16 简体对、繁体错（宽松）：" + "  ".join(f"{p['s']}/{p['t']}" for p in P
      if img[(p['gs'], p['s'], 'F16')]['图宽松'] and not img[(p['gt'], p['t'], 'F16')]['图宽松']))
print("例：F16 繁体对、简体错（宽松）：" + "  ".join(f"{p['s']}/{p['t']}" for p in P
      if img[(p['gt'], p['t'], 'F16')]['图宽松'] and not img[(p['gs'], p['s'], 'F16')]['图宽松']))
