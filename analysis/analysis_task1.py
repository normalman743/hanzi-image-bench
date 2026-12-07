"""任务 1 分析（GPT v3 为准）：量化 × 常用度（tier）× 复杂度。
运行：~/miniforge3/bin/python analysis_task1.py（需要 numpy、scipy）
  A. 各精度写对率 + 与 F16 配对的 McNemar 精确检验
  B. 各 tier 的写对率、Q4_K_M / Q2_K 相对 F16 的保留率和检验
  C. AUC：tier、复杂度各自区分写对与否的能力（各精度）
  D. 逻辑回归（各精度）：写对 ~ tier + 复杂度(z) + 字体类别，看控制 tier 后复杂度还有没有作用
  E. tier 内复杂度三分位 × 精度：量化是不是更伤复杂字"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np
from scipy import optimize, stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))
import grok_judge as G  # noqa: E402
import codex_judge as C  # noqa: E402

Q = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
v3 = {}
for l in open(f"{G.WORK}/codex_v3/stage1.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if "ai" in r:
        v3[r["file"]] = r
rows = list(csv.DictReader(open(f"{G.T1DIR}/score_1_single_char.tsv", encoding="utf-8"), delimiter="\t"))
D = []
for r in rows:
    s = C.v3_score(v3[r["file"]])
    g = r["组"]
    D.append({"char": (g, r["字"]), "q": r["精度"], "tier": int(g.split("_L")[1][0]), "cx": float(r["复杂度"]),
              "script": "dial" if g.startswith("dial") else ("trad" if "trad" in g else "simp"),
              "strict": s["图严格"], "loose": s["图宽松"]})
chars = sorted({d["char"] for d in D})
by = {(d["char"], d["q"]): d for d in D}


def mcnemar(a, b):
    """a、b：同一批字在两个精度下的 0/1。返回 (只 a 对, 只 b 对, 双侧精确 p)"""
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, p


def auc(score, y):
    pos = [s for s, t in zip(score, y) if t]
    neg = [s for s, t in zip(score, y) if not t]
    if not pos or not neg:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg).statistic
    return u / (len(pos) * len(neg))


def logit(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    y = np.asarray(y, float)

    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z) + 1e-4 * np.sum(b[1:] ** 2)
    b = optimize.minimize(nll, np.zeros(X.shape[1]), method="BFGS").x
    p = 1 / (1 + np.exp(-(X @ b)))
    H = X.T @ (X * (p * (1 - p))[:, None]) + 2e-4 * np.eye(X.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


for metric in ("strict", "loose"):
    name = "严格" if metric == "strict" else "宽松"
    print(f"\n######## {name}写对 ########")
    # A
    print("A. 各精度写对率（463 字），与 F16 的 McNemar")
    base = [by[(c, "F16")][metric] for c in chars]
    for q in Q:
        cur = [by[(c, q)][metric] for c in chars]
        line = f"   {q:7} {np.mean(cur):.3f}"
        if q != "F16":
            n10, n01, p = mcnemar(base, cur)
            line += f"   只F16对 {n10:3}  只{q}对 {n01:3}  p={p:.3g}"
        print(line)
    # B
    print("B. 各 tier：写对率 F16/Q8_0/Q4_K_M/Q2_K；Q4_K_M、Q2_K 相对 F16 的保留率；McNemar p")
    for t in (1, 2, 3, 4):
        cs = [c for c in chars if by[(c, "F16")]["tier"] == t]
        acc = {q: np.mean([by[(c, q)][metric] for c in cs]) for q in Q}
        b0 = [by[(c, "F16")][metric] for c in cs]
        p4 = mcnemar(b0, [by[(c, "Q4_K_M")][metric] for c in cs])
        p2 = mcnemar(b0, [by[(c, "Q2_K")][metric] for c in cs])
        ret = lambda q: acc[q] / acc["F16"] if acc["F16"] else float("nan")
        print(f"   L{t} n={len(cs):3}  " + " / ".join(f"{acc[q]:.2f}" for q in Q) +
              f"   保留 Q4 {ret('Q4_K_M'):.0%} Q2 {ret('Q2_K'):.0%}   Q4 vs F16: {p4[0]}↓{p4[1]}↑ p={p4[2]:.3g}   Q2 vs F16 p={p2[2]:.2g}")
    # C
    print("C. AUC（区分写对/写错；tier 越低越好、复杂度越低越好）")
    for q in Q:
        ds = [by[(c, q)] for c in chars]
        y = [d[metric] for d in ds]
        print(f"   {q:7} tier AUC {auc([-d['tier'] for d in ds], y):.2f}   复杂度 AUC {auc([-d['cx'] for d in ds], y):.2f}"
              f"   tier∈1–3 内复杂度 AUC {auc([-d['cx'] for d in ds if d['tier'] < 4], [d[metric] for d in ds if d['tier'] < 4]):.2f}")
    # D
    print("D. 逻辑回归 写对 ~ tier(线性) + 复杂度(z) + 繁体 + 方言（对照：简体）；系数 ± SE，z 值")
    mu, sd = np.mean([d["cx"] for d in D]), np.std([d["cx"] for d in D])
    for q in Q:
        ds = [by[(c, q)] for c in chars]
        X = np.array([[d["tier"], (d["cx"] - mu) / sd, d["script"] == "trad", d["script"] == "dial"] for d in ds], float)
        y = [d[metric] for d in ds]
        if sum(y) < 5:
            print(f"   {q:7} 写对太少（{sum(y)}），不拟合")
            continue
        b, se = logit(X, y)
        nm = ["tier", "复杂度", "繁体", "方言"]
        print(f"   {q:7} " + "  ".join(f"{n} {b[i + 1]:+.2f}±{se[i + 1]:.2f}(z={b[i + 1] / se[i + 1]:+.1f})" for i, n in enumerate(nm)))
    # E
    print("E. tier 内复杂度三分位（每个 tier 内各自切）× 精度")
    bins = {}
    for t in (1, 2, 3, 4):
        cs = sorted([c for c in chars if by[(c, "F16")]["tier"] == t], key=lambda c: by[(c, "F16")]["cx"])
        n = len(cs)
        for i, c in enumerate(cs):
            bins[c] = ("低", "中", "高")[min(2, i * 3 // n)]
    for bname in ("低", "中", "高"):
        cs = [c for c in chars if bins[c] == bname and by[(c, "F16")]["tier"] < 4]
        acc = {q: np.mean([by[(c, q)][metric] for c in cs]) for q in Q}
        print(f"   复杂度{bname}（L1–L3, n={len(cs)}）  " + " / ".join(f"{acc[q]:.2f}" for q in Q) +
              f"   Q2 保留 {acc['Q2_K'] / acc['F16']:.0%}")
