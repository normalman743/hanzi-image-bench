"""LPIPS (AlexNet, full 1024x1024) between each quantized image and the F16 image of the same prompt and seed.
Tasks 1–3. Output: final/lpips_vs_f16.csv (file, task, precision, lpips).
Run: env -u VIRTUAL_ENV ~/miniforge3/bin/python -I scripts/lpips_vs_f16.py"""
import csv
import os
import re
import sys
import time

import lpips
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grok_judge as G  # noqa: E402

TASKS = ["1_single_char", "2_simple_scene", "3_multi_region"]
QS = ["Q8_0", "Q4_K_M", "Q2_K"]
OUT = os.path.join(G.WORK, "final", "lpips_vs_f16.csv")
PAT = re.compile(r"^(.*)_(F16|Q8_0|Q4_K_M|Q2_K)_s(\d+)\.png$")

dev = "mps" if torch.backends.mps.is_available() else "cpu"
net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()


def load(p):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 127.5 - 1.0  # [-1, 1] as LPIPS expects
    return torch.from_numpy(a).permute(2, 0, 1)[None].to(dev)


pairs = []
for t in TASKS:
    d = os.path.join(G.RES, t)
    for f in sorted(os.listdir(d)):
        m = PAT.match(f)
        if not m or m.group(2) != "F16":
            continue
        for q in QS:
            g = f"{m.group(1)}_{q}_s{m.group(3)}.png"
            if not os.path.exists(os.path.join(d, g)):
                raise SystemExit(f"missing pair: {t}/{g} for {f}")
            pairs.append((t, f, g, q))
print(f"{len(pairs)} pairs on {dev}", flush=True)

rows, t0 = [], time.time()
with torch.no_grad():
    for i, (t, f, g, q) in enumerate(pairs, 1):
        d = os.path.join(G.RES, t)
        v = net(load(os.path.join(d, f)), load(os.path.join(d, g))).item()
        rows.append({"file": g, "task": t, "precision": q, "lpips": f"{v:.5f}"})
        if i % 100 == 0 or i == len(pairs):
            el = time.time() - t0
            print(f"{i}/{len(pairs)}  {el:.0f}s  eta {el / i * (len(pairs) - i):.0f}s", flush=True)
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "task", "precision", "lpips"])
    w.writeheader()
    w.writerows(rows)
print("→", OUT)
