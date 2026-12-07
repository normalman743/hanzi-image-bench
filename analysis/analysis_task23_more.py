"""任务 2、3 的补充分析（GPT v3 为准）。运行：~/miniforge3/bin/python analysis_task23_more.py
  1. 独立出错模型：每个字独立以概率 p 写对，整图写对率 ≈ 平均(p^字数)。按字数分档比较观测和预测；
     再看每张图的错字数是否比二项分布更分散（错误是否扎堆）。
  2. 上下文：同一个字，单独写（任务 1）和写在词里（任务 2、3）写对率是否不同（同精度、配对）。
  3. 任务 2 场景搭配：描述性列出（每类题数很少）。"""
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
base = os.path.join(G.REPO, "data")


def load(task):
    out = []
    for r in csv.DictReader(open(f"{G.T1DIR}/score_{task}.tsv", encoding="utf-8"), delimiter="\t"):
        rec = v3[r["file"]]
        s = C.v3_score(rec)
        tg = rec.get("target") or "".join(rec.get("targets", []))
        out.append({"id": r["题号"], "q": r["精度"], "rec": rec, "s": s, "codes": s["字档"],
                    "chars": G.norm(tg.replace("|", "")) if "target" in rec else "".join(G.norm(t) for t in rec["targets"])})
    return out


T = {"任务 2 招牌": load("2_simple_scene"), "任务 3 多区域": load("3_multi_region")}

print("1. 独立出错模型：观测整图写对率 vs 预测 平均(p^n)（p = 该任务该精度的逐字写对率）")
for name, D in T.items():
    for metric, ok in (("宽松", "12"), ("严格", "2")):
        print(f"  {name} · {metric}")
        for q in Q:
            ds = [d for d in D if d["q"] == q]
            codes = [d["codes"].replace("|", "") for d in ds]
            n = np.array([len(c) for c in codes])
            k = np.array([sum(ch in ok for ch in c) for c in codes])      # 写对的字数
            p = k.sum() / n.sum()
            obs = np.mean(k == n)
            pred = np.mean(p ** n)
            # 错字数的分散度：观测方差 / 二项方差（>1 = 错误扎堆在部分图上）
            e = n - k
            var_b = np.sum(n * p * (1 - p))
            disp = np.sum((e - n * (1 - p)) ** 2) / var_b if var_b > 0 else float("nan")
            # 按字数分两档
            med = np.median(n)
            lo, hi = n <= med, n > med
            print(f"    {q:7} p={p:.3f}  整图 观测 {obs:.2f} / 预测 {pred:.2f}   短(≤{med:.0f}字) {np.mean(k[lo] == n[lo]):.2f}/{np.mean(p ** n[lo]):.2f}"
                  f"   长 {np.mean(k[hi] == n[hi]):.2f}/{np.mean(p ** n[hi]):.2f}   分散度 {disp:.2f}")

print("\n2. 上下文：同一个字单独写（任务 1）vs 写在词里（任务 2、3），同精度配对")
single = {}
for r in csv.DictReader(open(f"{G.T1DIR}/score_1_single_char.tsv", encoding="utf-8"), delimiter="\t"):
    s = C.v3_score(v3[r["file"]])
    single.setdefault((r["字"], r["精度"]), []).append((s["图宽松"], s["图严格"]))
for metric, idx, ok in (("宽松", 0, "12"), ("严格", 1, "2")):
    for q in Q:
        pairs = []
        for D in T.values():
            for d in D:
                if d["q"] != q:
                    continue
                codes = d["codes"].replace("|", "")
                for ch, c in zip(d["chars"], codes):
                    if (ch, q) in single:
                        sv = np.mean([x[idx] for x in single[(ch, q)]])
                        pairs.append((sv, c in ok, ch))
        if not pairs:
            continue
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs], float)
        n10 = int(np.sum((a >= .5) & (b == 0)))
        n01 = int(np.sum((a < .5) & (b == 1)))
        pv = stats.binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1
        print(f"  {metric} {q:7} 重合字次 {len(pairs):3}（{len({p[2] for p in pairs})} 个字）  单独写 {a.mean():.2f}  在词里 {b.mean():.2f}"
              f"   只单独对 {n10} / 只词里对 {n01}  p={pv:.2g}")

print("\n3. 任务 2 场景搭配（描述）：整图宽松（严格），F16 / Q8_0 / Q4_K_M / Q2_K")
bank = {r["题号"]: r for r in csv.DictReader(open(f"{base}/simple-scene-text/eval.csv", encoding="utf-8-sig"))}
D2 = T["任务 2 招牌"]
for v in sorted({bank[d["id"]]["场景搭配"] for d in D2}):
    ids = sorted({d["id"] for d in D2 if bank[d["id"]]["场景搭配"] == v})
    line = f"  {v:6} n={len(ids):2}  "
    for q in Q:
        ds = [d for d in D2 if d["q"] == q and d["id"] in ids]
        line += f"{np.mean([d['s']['图宽松'] for d in ds]):.2f}({np.mean([d['s']['图严格'] for d in ds]):.2f})  "
    print(line + "  例：" + "、".join(bank[i]["目标文字"] for i in ids[:4]))
