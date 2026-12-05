"""Load a few videos from each manifest and report shapes and per-sample time.

    python tools/check_real_data.py --csv a.csv b.csv --n 5
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tscnet.data import SliceDataset, read_manifest  # noqa: E402
from tscnet.slices import SliceConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    for c in a.csv:
        items = read_manifest(c)[:a.n]
        for train in (False, True):
            ds = SliceDataset(items, SliceConfig(), train=train)
            t = time.time()
            b = [ds[i] for i in range(len(items))]
            r = b[0]["R"]
            print(f"{os.path.basename(c)} train={train}: R {tuple(r.shape)} range [{r.min():.3f},{r.max():.3f}] "
                  f"{(time.time() - t) / len(items):.4f}s/sample", flush=True)


if __name__ == "__main__":
    main()
