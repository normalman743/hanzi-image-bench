"""任务 2（招牌）、任务 3（多区域）分析（GPT v3 为准），方法同任务 1，另加字数。
运行：~/miniforge3/bin/python analysis_task23.py
  A. 各精度：整图写对率、逐字写对率（严格 / 宽松），整图与 F16 配对的 McNemar
  B. 按设计维度（任务 2：文字类别、场景搭配；任务 3：区域数、地区）× 精度
  C. 字数：整图写对率和逐字写对率随汉字数怎么变（逐字率不变 = 只是字多机会多；逐字率也降 = 每个字本身变难）
  D. 逻辑回归（F16+Q8_0+Q4_K_M 合并，整图）：写对 ~ 汉字数 + 平均复杂度(z)
  E. 任务 3：招牌顺序错乱 / 区域串字"""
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
items = {it["file"]: it for it in G.items() + G.items_unsent(("2_simple_scene", "3_multi_region"))}


def mcnemar(a, b):
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    return n10, n01, (stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)


def logit(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    y = np.asarray(y, float)
    nll = lambda b: np.sum(np.logaddexp(0, X @ b) - y * (X @ b)) + 1e-4 * np.sum(b[1:] ** 2)
    b = optimize.minimize(nll, np.zeros(X.shape[1]), method="BFGS").x
    p = 1 / (1 + np.exp(-(X @ b)))
    H = X.T @ (X * (p * (1 - p))[:, None]) + 2e-4 * np.eye(X.shape[1])
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def load(task, bank_path, dims):
    bank = {r["题号"]: r for r in csv.DictReader(open(bank_path, encoding="utf-8-sig"))}
    rows = list(csv.DictReader(open(f"{G.T1DIR}/score_{task}.tsv", encoding="utf-8"), delimiter="\t"))
    D = []
    for r in rows:
        f = r["file"]
        rec = v3[f]
        s = C.v3_score(rec)
        b = bank[r["题号"]]
        n = len(s["字档"].replace("|", ""))
        d = {"id": r["题号"], "q": r["精度"], "n": int(b["汉字数"]), "cx": float(b["平均字形复杂度"] or "nan"),
             "img_s": s["图严格"], "img_w": s["图宽松"], "chr_s": s["字严格"] * n, "chr_w": s["字宽松"] * n, "nchar": n,
             "detail": s["字档"], "rec": rec}
        for k in dims:
            d[k] = b.get(k, r.get(k, ""))
        D.append(d)
    return D


def report(name, D, dims, nbins):
    print(f"\n################ {name}（{len(D) // 4} 题 × 4 精度）################")
    by = {(d["id"], d["q"]): d for d in D}
    ids = sorted({d["id"] for d in D})
    print("A. 各精度：整图 严格/宽松，逐字 严格/宽松；整图与 F16 的 McNemar（严格 / 宽松）")
    for q in Q:
        ds = [by[(i, q)] for i in ids]
        line = (f"   {q:7} 整图 {np.mean([d['img_s'] for d in ds]):.2f}/{np.mean([d['img_w'] for d in ds]):.2f}"
                f"   逐字 {sum(d['chr_s'] for d in ds) / sum(d['nchar'] for d in ds):.2f}/{sum(d['chr_w'] for d in ds) / sum(d['nchar'] for d in ds):.2f}")
        if q != "F16":
            for k in ("img_s", "img_w"):
                n10, n01, p = mcnemar([by[(i, 'F16')][k] for i in ids], [by[(i, q)][k] for i in ids])
                line += f"   {'严' if k == 'img_s' else '宽'} {n10}↓{n01}↑ p={p:.2g}"
        print(line)
    print("B. 设计维度 × 精度：整图宽松（严格）")
    for k in dims:
        for v in sorted({d[k] for d in D}, key=str):
            vs = [i for i in ids if by[(i, "F16")][k] == v]
            print(f"   {k}={v:10} n={len(vs):2}  " + "  ".join(
                f"{np.mean([by[(i, q)]['img_w'] for i in vs]):.2f}({np.mean([by[(i, q)]['img_s'] for i in vs]):.2f})" for q in Q))
    print("C. 按汉字数：整图宽松 | 逐字宽松 | 逐字严格（F16 / Q8_0 / Q4_K_M / Q2_K）")
    for lo, hi in nbins:
        vs = [i for i in ids if lo <= by[(i, "F16")]["n"] <= hi]
        if not vs:
            continue
        f = lambda q, k: np.mean([by[(i, q)][k] for i in vs])
        g = lambda q, k: sum(by[(i, q)][k] for i in vs) / sum(by[(i, q)]["nchar"] for i in vs)
        print(f"   {lo}–{hi} 字 n={len(vs):2}  整图宽 " + "/".join(f"{f(q, 'img_w'):.2f}" for q in Q) +
              "  | 逐字宽 " + "/".join(f"{g(q, 'chr_w'):.2f}" for q in Q) + "  | 逐字严 " + "/".join(f"{g(q, 'chr_s'):.2f}" for q in Q))
    print("D. 逻辑回归（F16+Q8_0+Q4_K_M 合并，整图）：写对 ~ 汉字数 + 平均复杂度(z)")
    ds = [d for d in D if d["q"] != "Q2_K" and not np.isnan(d["cx"])]
    mu, sd = np.mean([d["cx"] for d in ds]), np.std([d["cx"] for d in ds])
    X = np.array([[d["n"], (d["cx"] - mu) / sd] for d in ds], float)
    for k, nm in (("img_w", "宽松"), ("img_s", "严格")):
        b, se = logit(X, [d[k] for d in ds])
        print(f"   {nm}：汉字数 {b[1]:+.2f}/字 (z={b[1] / se[1]:+.1f})   复杂度 {b[2]:+.2f} (z={b[2] / se[2]:+.1f})   n={len(ds)}")
    return by, ids


base = os.path.join(G.REPO, "data")
D2 = load("2_simple_scene", f"{base}/simple-scene-text/eval.csv", ["文字类别", "场景搭配"])
report("任务 2 招牌", D2, ["文字类别", "场景搭配"], [(1, 2), (3, 3), (4, 4), (5, 9)])
D3 = load("3_multi_region", f"{base}/multi-region-text/eval.csv", ["文字区域数", "地区"])
by3, ids3 = report("任务 3 多区域", D3, ["文字区域数", "地区"], [(1, 6), (7, 9), (10, 12), (13, 30)])

print("E. 任务 3：每块招牌的情况（目标招牌数合计）")
for q in Q:
    tot = order_bad = sign_ok = sign_miss = 0
    for i in ids3:
        d = by3[(i, q)]
        s = C.v3_score(d["rec"])
        parts = d["detail"].split("|")
        tot += len(parts)
        sign_ok += sum(all(c in "12" for c in p) for p in parts)
        sign_miss += sum(all(c == "x" for c in p) for p in parts)
        order_bad += int(all(all(c in "12" for c in p) for p in parts) and not s["图宽松"])
    print(f"   {q:7} 招牌 {tot}：整块写对 {sign_ok / tot:.2f}  整块没对上 {sign_miss / tot:.2f}   每块都对但顺序/数量错的图 {order_bad}")
