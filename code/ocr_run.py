"""用 PP-OCRv5 server 识别任务 1–4 的全部图片。在仓库根目录运行。

python3 ocr_run.py <卡号> <卡数>
按文件序号分片，结果追加到 runs/ocr/ocr_g<卡号>.jsonl，已识别的跳过。
单字图另把深色像素的外接框裁出来单独跑一次识别模型，补检测漏掉的大字。
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

GPU, NGPU = int(sys.argv[1]), int(sys.argv[2])
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU)
from paddleocr import PaddleOCR, TextRecognition  # noqa: E402

OUT_DIRS = ["out", "out_simple-scene-text", "out_multi-region-text", "out_full-page-text"]
RESULT = f"runs/ocr/ocr_g{GPU}.jsonl"


def crop_ink(image):
    gray = image.convert("L")
    pixels = np.array(gray)
    ys, xs = np.where(pixels < 128)
    if not len(xs):
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = max(8, (x1 - x0) // 10)
    box = (max(0, x0 - pad), max(0, y0 - pad), min(pixels.shape[1], x1 + pad), min(pixels.shape[0], y1 + pad))
    return np.array(gray.crop(box).convert("RGB"))[:, :, ::-1]


def main():
    ocr = PaddleOCR(text_detection_model_name="PP-OCRv5_server_det", text_recognition_model_name="PP-OCRv5_server_rec",
                    use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                    device="gpu:0")
    rec = TextRecognition(model_name="PP-OCRv5_server_rec", device="gpu:0")
    files = [f for d in OUT_DIRS for f in sorted(glob.glob(f"{d}/*.png"))]
    os.makedirs("runs/ocr", exist_ok=True)
    done = set()
    if os.path.exists(RESULT):
        with open(RESULT, encoding="utf-8") as f:
            done = {json.loads(line)["file"] for line in f}

    with open(RESULT, "a", encoding="utf-8") as out:
        for i, path in enumerate(files):
            if i % NGPU != GPU or path in done:
                continue
            res = ocr.predict(path)[0]
            lines = [{"text": t, "score": round(float(s), 4), "box": [int(v) for v in np.array(b).reshape(-1)[:4]]}
                     for t, s, b in zip(res["rec_texts"], res["rec_scores"], res["rec_boxes"])]
            record = {"file": path, "lines": lines}
            if path.startswith("out/"):
                crop = crop_ink(Image.open(path))
                if crop is not None:
                    r = rec.predict(crop)[0]
                    record["crop"] = {"text": r["rec_text"], "score": round(float(r["rec_score"]), 4)}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
