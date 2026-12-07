"""Qwen3-VL-8B 在不同语言模型精度下回答 120 道读图题（视觉编码器 mmproj-F16 固定）。在仓库根目录运行。

python3 read_eval.py ["BF16 Q8_0 UD-Q4_K_XL Q4_K_M Q2_K"]
每张卡起一个 llama-server，按队列领精度；回答追加到 runs/read/pred_<精度>.jsonl，已答的题跳过。
"""
import base64
import csv
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request

from PIL import Image

QUANTS = (sys.argv[1] if len(sys.argv) > 1 else "BF16 Q8_0 UD-Q4_K_XL Q4_K_M Q2_K").split()
NGPU = 4
BANKS = ["scene-text-recognition", "handwritten-or-full-page-transcription"]
SUFFIX = "\n只输出答案本身，不要解释。"
MODELS = "models/qwen3vl"
OUT = "runs/read"
print_lock = threading.Lock()


def load_questions():
    rows = []
    for bank in BANKS:
        with open(f"data/{bank}/eval.csv", encoding="utf-8-sig") as f:
            rows += [{**r, "bank": bank} for r in csv.DictReader(f)]
    return rows


def data_uri(qid):
    with open(f"{OUT}/images/{qid}.img", "rb") as f:
        raw = f.read()
    image = Image.open(io.BytesIO(raw))
    fmt = image.format.lower() if image.format in ("PNG", "JPEG") else "png"
    if image.format not in ("PNG", "JPEG"):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, "PNG")
        raw = buf.getvalue()
    return f"data:image/{fmt};base64," + base64.b64encode(raw).decode()


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def wait_until_ready(port, server):
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            return
        except OSError:
            if server.poll() is not None:
                raise SystemExit(f"llama-server on port {port} exited")
            time.sleep(2)


def answer_all(q, gpu, questions):
    port = 18080 + gpu
    out_path = f"{OUT}/pred_{q}.jsonl"
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["题号"] for line in f}
    with open(f"{OUT}/logs/server_{q}.log", "w") as log:
        server = subprocess.Popen(
            ["llama.cpp/build/bin/llama-server", "-m", f"{MODELS}/Qwen3-VL-8B-Instruct-{q}.gguf",
             "--mmproj", f"{MODELS}/mmproj-F16.gguf", "-ngl", "999", "-c", "24576", "-fa", "on",
             "--port", str(port), "--host", "127.0.0.1", "-np", "1", "--seed", "42"],
            stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
        try:
            wait_until_ready(port, server)
            for r in questions:
                if r["题号"] in done:
                    continue
                transcription = r["bank"] != "scene-text-recognition"
                body = {"messages": [{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": data_uri(r["题号"])}},
                            {"type": "text", "text": r["问题"] + SUFFIX}]}],
                        "temperature": 0, "top_k": 1, "seed": 42, "max_tokens": 6144 if transcription else 256}
                start = time.time()
                reply = post(port, body)
                choice = reply["choices"][0]
                record = {"题号": r["题号"], "精度": q, "任务": r["任务"], "回答": choice["message"]["content"],
                          "finish": choice.get("finish_reason"), "usage": reply.get("usage", {}),
                          "秒": round(time.time() - start, 1)}
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                with print_lock:
                    print(q, r["题号"], f"{record['秒']}s", flush=True)
        finally:
            server.terminate()
            server.wait()


def main():
    questions = load_questions()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    todo = queue.Queue()
    for q in QUANTS:
        todo.put(q)

    def worker(gpu):
        while True:
            try:
                q = todo.get_nowait()
            except queue.Empty:
                return
            answer_all(q, gpu, questions)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(NGPU)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
