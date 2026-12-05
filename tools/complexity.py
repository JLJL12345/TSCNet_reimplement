"""Parameters, model-forward FLOPs and latency of TSC-Net (batch size 1).

    python tools/complexity.py --gpu 0
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tscnet.model import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1000)
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    m = build_model().to(dev).eval()
    R = torch.randn(1, 3, 8, 8, 64, device=dev)
    C = torch.randn(1, 3, 8, 8, 64, device=dev)
    F = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], device=dev)
    print(f"params: {sum(p.numel() for p in m.parameters()):,}")
    try:
        from fvcore.nn import FlopCountAnalysis
        fl = FlopCountAnalysis(m, (R, C, F))
        fl.unsupported_ops_warnings(False)
        print(f"fvcore GFLOPs (1 MAC = 1 FLOP): {fl.total() / 1e9:.4f}")
    except Exception as e:  # noqa: BLE001
        print("fvcore unavailable:", e)
    try:
        from thop import profile
        macs, _ = profile(build_model().to(dev).eval(), inputs=(R, C, F), verbose=False)
        print(f"thop GMACs: {macs / 1e9:.4f}")
    except Exception as e:  # noqa: BLE001
        print("thop unavailable:", e)
    with torch.no_grad():
        for _ in range(50):
            m(R, C, F)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(a.iters):
            m(R, C, F)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    print(f"model forward: {(time.time() - t) / a.iters * 1000:.3f} ms / video")


if __name__ == "__main__":
    main()
