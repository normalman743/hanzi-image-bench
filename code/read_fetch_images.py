"""下载两套读图题的原图（Hugging Face datasets-server rows API），并核对题号和问题。在仓库根目录运行。

结果存到 runs/read/images/<题号>.img，已下载的跳过。
"""
import csv
import json
import os
import time
import urllib.parse
import urllib.request

BANKS = ["scene-text-recognition", "handwritten-or-full-page-transcription"]
OUT = "runs/read/images"


def fetch(url, tries=8):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(30 * (attempt + 1))


def main():
    os.makedirs(OUT, exist_ok=True)
    mismatches = 0
    for bank in BANKS:
        with open(f"data/{bank}/eval.csv", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            dst = f"{OUT}/{r['题号']}.img"
            if os.path.exists(dst):
                continue
            query = urllib.parse.urlencode({"dataset": r["来源库"], "config": "default", "split": "test",
                                            "offset": r["源行号"], "length": 1})
            row = json.loads(fetch("https://datasets-server.huggingface.co/rows?" + query))["rows"][0]["row"]
            question = r.get("原始问题", r["问题"])
            if str(row["id"]) != r["源题号"] or row["question"].strip() != question.strip():
                mismatches += 1
                print("mismatch", r["题号"], row["id"], r["源题号"])
            with open(dst, "wb") as out:
                out.write(fetch(row["image"]["src"]))
            time.sleep(2)
    print(f"mismatches: {mismatches}")


if __name__ == "__main__":
    main()
