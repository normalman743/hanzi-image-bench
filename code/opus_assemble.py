"""汇总 Claude Opus 子代理写出的结果。

python3 opus_assemble.py stage1 <work>          s1/*.json → stage1.jsonl
python3 opus_assemble.py stage2-batches <work>  盲读与目标一致的图 → batches/s2_NN.json
python3 opus_assemble.py stage2 <work>          s2/*.json → stage2.jsonl
python3 opus_assemble.py merge <work>           stage1 + stage2 → tier2.csv（每张图的 AI 判定）

AI 判定：盲读与目标不一致记错；一致且逐笔核对 exact 记对，否则记错。
"""
import collections
import csv
import glob
import json
import re
import sys
import unicodedata

BATCH = {"1_single_char": 40, "2_simple_scene": 20, "3_multi_region": 20}
ITEM_KEYS = ("task", "file", "target", "targets", "ocr_ok", "why")


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or ""))


def blind_read_matches(record):
    ai = record["ai"]
    if record["task"] == "1_single_char":
        return norm(ai.get("read")) == norm(record["target"]) and ai.get("real_char") is True
    if record["task"] == "2_simple_scene":
        return norm(record["target"]) in norm(ai.get("text")) and ai.get("malformed") is not True
    signs = [norm(s) for s in ai.get("signs") or []]
    pos = [next((k for k, s in enumerate(signs) if norm(t) in s), None) for t in record["targets"]]
    return None not in pos and pos == sorted(pos) and len(set(pos)) == len(pos) and ai.get("malformed") is not True


def load_items(work):
    with open(f"{work}/items.json", encoding="utf-8") as f:
        return {it["file"]: it for it in json.load(f)}


def load_answers(work, stage):
    answers = {}
    for path in sorted(glob.glob(f"{work}/{stage}/*.json")):
        with open(path, encoding="utf-8") as f:
            for a in json.load(f):
                a["file"] = a["file"].replace(".jpg", ".png")
                answers[a["file"]] = a
    return answers


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["file"]: r for r in map(json.loads, f)}


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stage1(work):
    items, answers = load_items(work), load_answers(work, "s1")
    write_jsonl(f"{work}/stage1.jsonl", [
        {**it, "stage": "stage1", "model": "claude-opus", "ai": answers[f]} for f, it in items.items() if f in answers])
    print(f"stage1: {len(answers)} of {len(items)} images")


def stage2_batches(work):
    todo = [r for r in load_jsonl(f"{work}/stage1.jsonl").values() if blind_read_matches(r)]
    n = 0
    for task, size in BATCH.items():
        batch_items = [{k: r[k] for k in ("task", "file", "target", "targets") if k in r}
                       for r in todo if r["task"] == task]
        for it in batch_items:
            it["file"] = it["file"].replace(".png", ".jpg")
        for start in range(0, len(batch_items), size):
            with open(f"{work}/batches/s2_{n:02d}.json", "w", encoding="utf-8") as f:
                json.dump({"task": task, "items": batch_items[start:start + size]}, f, ensure_ascii=False)
            n += 1
    print(f"stage2: {dict(collections.Counter(r['task'] for r in todo))}, {n} batches")


def stage2(work):
    items, answers = load_items(work), load_answers(work, "s2")
    write_jsonl(f"{work}/stage2.jsonl", [
        {**{k: items[f][k] for k in ITEM_KEYS if k in items[f]}, "stage": "stage2", "model": "claude-opus", "ai": a}
        for f, a in answers.items()])
    print(f"stage2: {len(answers)} images")


def merge(work):
    items = load_items(work).values()
    s1, s2 = load_jsonl(f"{work}/stage1.jsonl"), load_jsonl(f"{work}/stage2.jsonl")
    rows = []
    for it in items:
        f = it["file"]
        a1 = s1[f]["ai"]
        if not blind_read_matches(s1[f]):
            ok, source, conf = 0, "stage1", a1.get("confidence")
        elif f in s2:
            ok, source, conf = int(bool(s2[f]["ai"].get("exact"))), "stage2", s2[f]["ai"].get("confidence")
        else:
            ok, source, conf = 1, "stage1", a1.get("confidence")
        rows.append({
            "task": it["task"], "file": f, "目标": it.get("target") or " | ".join(it["targets"]),
            "送AI原因": it["why"], "OCR判定": it["ocr_ok"],
            "AI盲读": a1.get("read") or a1.get("text") or " | ".join(a1.get("signs") or []),
            "AI判定": ok, "AI来源": source, "AI把握分数": conf,
            "AI错误类型": s2[f]["ai"].get("error_type") if f in s2 else "",
            "AI备注": (s2[f]["ai"].get("note") if f in s2 else a1.get("note")) or ""})
    with open(f"{work}/tier2.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"tier2.csv: {len(rows)} rows")


COMMANDS = {"stage1": stage1, "stage2-batches": stage2_batches, "stage2": stage2, "merge": merge}

if __name__ == "__main__":
    COMMANDS[sys.argv[1]](sys.argv[2])
