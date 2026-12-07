"""打印交给一个 Claude Opus 子代理的指令：python3 opus_prompt.py <work 绝对路径> <批次名，如 s1_00 或 s2_00>

s1 批次是盲读（不给目标文字）；s2 批次给出目标文字，逐笔核对。子代理把 JSON 数组写到 <work>/<s1|s2>/<批次名>.json。
"""
import json
import sys

STAGE1 = {
    "1_single_char": (
        "You are grading AI-generated images of single Chinese characters. For EACH image, read the ONE character "
        "written in it. Do not guess what was intended: report exactly the glyph that is drawn, distinguishing "
        "simplified vs traditional forms. If the glyph is not a real standard character (missing/extra strokes, "
        "invented, garbled), say so. Reply object per file: {\"file\": \"...\", \"read\": \"<character you see, or "
        "empty>\", \"real_char\": true/false, \"confidence\": <0.0-1.0, how sure you are about this judgment>, "
        "\"note\": \"<very short>\"}"),
    "2_simple_scene": (
        "You are grading AI-generated photos that should contain a sign with Chinese text. For EACH image, read ALL "
        "legible text on the sign(s), exactly as drawn (simplified vs traditional as drawn). Do not guess what was "
        "intended. If any glyph is not a real standard character, mark it as ? in the text and set malformed true. "
        "Reply object per file: {\"file\": \"...\", \"text\": \"<all sign text>\", \"malformed\": true/false, "
        "\"confidence\": <0.0-1.0, how sure you are about this judgment>, \"note\": \"<very short>\"}"),
    "3_multi_region": (
        "You are grading AI-generated photos with several signs in a row. For EACH image, read the text on each sign "
        "from LEFT to RIGHT, exactly as drawn (simplified vs traditional as drawn). Do not guess what was intended. "
        "If a glyph is not a real standard character, write ? for it. Reply object per file: {\"file\": \"...\", "
        "\"signs\": [\"<sign 1 text>\", \"<sign 2 text>\", ...], \"malformed\": true/false, \"confidence\": "
        "<0.0-1.0, how sure you are about this judgment>, \"note\": \"<very short>\"}"),
}

STAGE2 = (
    "You are strictly checking AI-generated images of Chinese text. For EACH image file below, open the image and "
    "check, stroke by stroke and component by component, whether the drawn text is EXACTLY the expected text (same "
    "simplified/traditional form). Any missing, extra, broken or wrong stroke/component counts as NOT exact.")

STAGE2_REPLY = (
    "Reply object per file: {\"file\": \"...\", \"exact\": true/false, \"error_type\": \"none|wrong_char|"
    "simp_trad_swap|missing_stroke|extra_stroke|wrong_component|garbled|missing_text|other\", \"confidence\": "
    "<0.0-1.0, how sure you are about this judgment>, \"note\": \"<very short>\"}")


def expected(item):
    if "target" in item:
        return f"「{item['target']}」"
    return " | ".join(f"「{t}」" for t in item["targets"]) + " (left to right)"


def write_back(work, stage, batch):
    return (f"When done, use the Write tool to write ONLY the JSON array (one object per file, same order, file names "
            f"exactly as listed) to {work}/{stage}/{batch}.json. Then reply with just 'ok <count>'.")


def main():
    work, batch = sys.argv[1:3]
    with open(f"{work}/batches/{batch}.json", encoding="utf-8") as f:
        b = json.load(f)
    images = f"{work}/imgs/{b['task']}/"
    if batch.startswith("s1"):
        print(STAGE1[b["task"]])
        print(f"\nImages are in: {images} — open each one with the Read tool (absolute path), one by one. "
              "Files, in order:")
        print(" ".join(b["files"]))
        print(f"\nRules: this is a BLIND read — do NOT open any other file in {work} (items.json, list.tsv, "
              "batches/ etc. contain the intended answers). Look at the image itself carefully; do not rely on "
              "filename. " + write_back(work, "s1", batch))
    else:
        print(STAGE2 + "\n" + "\n".join(f"- {it['file']}: should be {expected(it)}" for it in b["items"]))
        print(f"\nImages are in: {images} — open each one with the Read tool (absolute path), one by one; zoom in "
              f"mentally and inspect carefully. Do not open other files in {work}.")
        print(STAGE2_REPLY)
        print(write_back(work, "s2", batch))


if __name__ == "__main__":
    main()
