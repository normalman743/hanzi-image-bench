"""用 PaddleOCR PP-OCRv5_server 识别四个生图任务的全部输出图。
python ocr_run.py <gpu> <ngpu>：按文件序号分片；结果追加到 runs/ocr/ocr_g<gpu>.jsonl，已做过的跳过。
单字任务额外把深色像素的外接框裁出来、只跑识别模型（检测漏掉大字时兜底）。"""
import glob, json, os, sys
import numpy as np
from PIL import Image
gpu, ngpu = int(sys.argv[1]), int(sys.argv[2])
os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
from paddleocr import PaddleOCR, TextRecognition
ROOT = os.environ.get("HB_GEN_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # 生成时的仓库根目录（含 out*/ 和 data/）
ocr = PaddleOCR(text_detection_model_name="PP-OCRv5_server_det", text_recognition_model_name="PP-OCRv5_server_rec",
                use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False, device="gpu:0")
rec = TextRecognition(model_name="PP-OCRv5_server_rec", device="gpu:0")
files = []
for d in ["out", "out_simple-scene-text", "out_multi-region-text", "out_full-page-text"]:
    files += sorted(glob.glob(f"{ROOT}/{d}/*.png"))
os.makedirs(f"{ROOT}/runs/ocr", exist_ok=True)
outp = f"{ROOT}/runs/ocr/ocr_g{gpu}.jsonl"
done = {json.loads(l)["file"] for l in open(outp, encoding="utf-8")} if os.path.exists(outp) else set()
fo = open(outp, "a", encoding="utf-8")
for i, f in enumerate(files):
    rel = os.path.relpath(f, ROOT)
    if i % ngpu != gpu or rel in done: continue
    res = ocr.predict(f)[0]
    lines = [{"text": t, "score": round(float(s), 4), "box": [int(v) for v in np.array(b).reshape(-1)[:4]]}
             for t, s, b in zip(res["rec_texts"], res["rec_scores"], res["rec_boxes"])]
    rec_out = {"file": rel, "lines": lines}
    if rel.startswith("out/"):
        im = Image.open(f).convert("L"); a = np.array(im)
        ys, xs = np.where(a < 128)
        if len(xs):
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); p = max(8, (x1 - x0) // 10)
            crop = im.crop((max(0, x0 - p), max(0, y0 - p), min(a.shape[1], x1 + p), min(a.shape[0], y1 + p))).convert("RGB")
            r = rec.predict(np.array(crop)[:, :, ::-1])[0]
            rec_out["crop"] = {"text": r["rec_text"], "score": round(float(r["rec_score"]), 4)}
    fo.write(json.dumps(rec_out, ensure_ascii=False) + "\n"); fo.flush()
    print(rel, "|".join(l["text"] for l in lines)[:60], rec_out.get("crop", {}).get("text", ""), flush=True)
print("OCR_DONE")
