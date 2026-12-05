"""Synthetic end-to-end check of slice construction + model (no data needed).

    python tools/smoke_test.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tscnet.model import build_model  # noqa: E402
from tscnet.slices import SliceConfig, build_slices, find_valid_box  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    T, H, W = 8, 200, 320
    clip = []
    for t in range(T):
        f = np.zeros((H, W, 3), np.uint8)
        f[20:180] = rng.integers(1, 255, (160, W, 3), dtype=np.uint8)
        clip.append(f)
    box = find_valid_box(clip[0])
    assert box == (20, 179, 0, W - 1), box
    out = build_slices(clip, SliceConfig(), hflip=True, vflip=False)
    assert out["R"].shape == (3, 8, 8, 64) and out["C"].shape == (3, 8, 8, 64), out["R"].shape
    assert np.all(out["R"][1][:, 0] == 0) and np.all(out["R"][2][:, 0] == 0)
    assert build_slices([np.zeros((10, 100, 3), np.uint8)] * T, SliceConfig()) is None  # aspect ratio > 6
    m = build_model().eval()
    n = sum(p.numel() for p in m.parameters())
    print(f"params: {n:,}")
    assert n == 1_731_073, n
    with torch.no_grad():
        y = m(torch.from_numpy(out["R"])[None].repeat(2, 1, 1, 1, 1),
              torch.from_numpy(out["C"])[None].repeat(2, 1, 1, 1, 1),
              torch.from_numpy(out["freq"])[None].repeat(2, 1))
    assert y.shape == (2,)
    print("smoke test passed")


if __name__ == "__main__":
    main()
