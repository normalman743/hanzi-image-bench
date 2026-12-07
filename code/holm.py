"""Holm–Bonferroni 校正：python3 holm.py <p1> <p2> ...

例：单字 strict 三个精度对 F16 的 McNemar p 值
python3 holm.py 1e-4 0.04 1.0
"""
import sys

from metrics import holm

if __name__ == "__main__":
    pvalues = [float(p) for p in sys.argv[1:]]
    for p, adjusted in zip(pvalues, holm(pvalues)):
        print(f"{p:g}\t{adjusted:.4g}")
