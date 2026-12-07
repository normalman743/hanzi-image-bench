"""把送判图片缩小并转成 JPEG：python3 opus_resize.py <仓库根目录> <work>/list.tsv <work>/imgs"""
import os
import sys

from PIL import Image


def main():
    root, listing, dst = sys.argv[1:4]
    with open(listing, encoding="utf-8") as f:
        for line in f:
            task, path, side = line.rstrip("\n").split("\t")
            image = Image.open(os.path.join(root, path)).convert("RGB")
            scale = int(side) / max(image.size)
            if scale < 1:
                image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
            os.makedirs(f"{dst}/{task}", exist_ok=True)
            image.save(f"{dst}/{task}/" + os.path.basename(path).replace(".png", ".jpg"), quality=90)


if __name__ == "__main__":
    main()
