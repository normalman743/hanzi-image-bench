"""从 sd-cli 日志统计每个任务、每个精度的平均采样时间（不含加载模型）。在仓库根目录运行。

python3 sampling_time.py > sampling_time.tsv
"""
import glob
import re
import statistics

TASKS = {"out": "single_char", "out_simple-scene-text": "sign",
         "out_multi-region-text": "multi_region", "out_full-page-text": "full_page"}
QUANTS = ["F16", "Q8_0", "Q4_K_M", "Q2_K"]
PATTERN = re.compile(r"sampling completed, taking ([0-9.]+)s")


def sampling_seconds(log_path):
    with open(log_path, encoding="utf-8", errors="replace") as f:
        match = PATTERN.search(f.read())
    return float(match.group(1)) if match else None


def main():
    print("task\tquant\tn\tmean_s\tmedian_s")
    for out_dir, task in TASKS.items():
        for q in QUANTS:
            times = [sampling_seconds(p) for p in glob.glob(f"{out_dir}/logs/*_{q}_s42.log")]
            times = [t for t in times if t is not None]
            print(f"{task}\t{q}\t{len(times)}\t{statistics.mean(times):.1f}\t{statistics.median(times):.1f}")


if __name__ == "__main__":
    main()
