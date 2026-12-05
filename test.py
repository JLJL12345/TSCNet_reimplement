"""Evaluate a TSC-Net checkpoint on GenVideo or AI-Artist.

Each fake CSV is evaluated as its own class-balanced subset (see
``tscnet/metrics.py``): after dropping videos with < 8 frames, the first
n = min(#fake, #real, 1000) fake rows and the first n real rows are used.
AP / AUROC are computed on these 2n videos; ACC is the fake-only accuracy at
threshold 0.5. The reported mean is the plain average over subsets.

The two protocols differ only in their default subset lists. Per-video scores
are written to <result>.scores.csv.
"""

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from tscnet.data import SliceDataset, read_manifest
from tscnet.metrics import balanced_subset, binary_metrics, plain_mean
from tscnet.model import build_model
from tscnet.slices import SliceConfig

GENVIDEO_FAKES = ["Sora", "MorphStudio", "Gen2", "HotShot", "Lavie", "Show_1", "MoonValley", "Crafter",
                  "ModelScope", "WildScrape"]
AIARTIST_FAKES = ["seedance2.0", "seedance2.0_new", "kling3.0", "Runway_ZHIYUAN", "PixVerse", "hailuo",
                  "Firefly_Luma", "AI_artists"]


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--protocol", choices=["genvideo", "aiartist"], default="genvideo",
                    help="selects the default subset list")
    ap.add_argument("--csv_dir", help="directory with the fake CSVs")
    ap.add_argument("--fake_csvs", nargs="*", default=None, help="names (without .csv) or paths; default per protocol")
    ap.add_argument("--real_csv", required=True)
    ap.add_argument("--path_root", default=None, help="root for relative content_path in fake CSVs")
    ap.add_argument("--real_path_root", default=None, help="root for relative content_path in the real CSV")
    ap.add_argument("--max_per_class", type=int, default=1000)
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--result", required=True, help="output .txt; also writes .json and .scores.csv")
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def video_id(item):
    """<parent dir>/<video dir>, e.g. Sora/sora_21 (no absolute paths in outputs)."""
    return "/".join(item["video"].rstrip("/").split("/")[-2:])


def resolve(names, csv_dir):
    return [n if n.endswith(".csv") else os.path.join(csv_dir, n + ".csv") for n in names]


@torch.no_grad()
def score(model, items, cfg, a, device):
    loader = DataLoader(SliceDataset(items, cfg), batch_size=a.batch_size, num_workers=a.workers,
                        shuffle=False)
    out = []
    for b in loader:
        logit = model(b["R"].to(device), b["C"].to(device), b["freq"].to(device))
        out += torch.sigmoid(logit).float().cpu().tolist()
    return out


def main():
    a = get_args()
    device = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu")
    model = build_model(**ck["model_kwargs"]).to(device).eval()
    model.load_state_dict(ck["model"])
    cfg = SliceConfig(**ck["slice_cfg"])

    names = a.fake_csvs or (GENVIDEO_FAKES if a.protocol == "genvideo" else AIARTIST_FAKES)
    real_all = read_manifest(a.real_csv, a.real_path_root, label=0)
    subsets = {}
    for c in resolve(names, a.csv_dir):
        fake_all = read_manifest(c, a.path_root, label=1)
        subsets[os.path.splitext(os.path.basename(c))[0]] = balanced_subset(
            fake_all, real_all, a.max_per_class, a.min_frames)

    t0 = time.time()
    # every subset uses a prefix of the same filtered real list: score the longest prefix once
    longest_real = max((r for r, _ in subsets.values()), key=len)
    real_score = dict(zip([video_id(it) for it in longest_real], score(model, longest_real, cfg, a, device)))

    per, lines, rows = [], [], []
    for name, (real, fake) in subsets.items():
        rs = [real_score[video_id(it)] for it in real]
        fs = score(model, fake, cfg, a, device)
        rows += [(video_id(it), name, 1, s) for it, s in zip(fake, fs)]
        m = binary_metrics(rs, fs, a.threshold)
        m["name"] = name
        per.append(m)
        lines.append(f"{name:16s} n={m['n_fake']:4d}+{m['n_real']:4d}  ACC {m['acc']:.4f}  AP {m['ap']:.4f}  "
                     f"AUROC {m['auroc']:.4f}  FPR {m['fpr']:.4f}")
    rows = [(v, "real", 0, s) for v, s in real_score.items()] + rows
    mean = plain_mean(per)

    text = "\n".join(
        [f"checkpoint: {os.path.basename(a.ckpt)}", f"protocol: {a.protocol} (per subset: first n fake + first n real, "
         f"n = min(#fake, #real, {a.max_per_class}), frames >= {a.min_frames})", ""]
        + lines
        + ["", f"Mean ({len(per)} subsets)  ACC {mean['acc']:.4f}  AP {mean['ap']:.4f}  AUROC {mean['auroc']:.4f}",
           f"elapsed {time.time() - t0:.1f}s"])
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(a.result)), exist_ok=True)
    with open(a.result, "w") as f:
        f.write(text + "\n")
    with open(a.result + ".json", "w") as f:
        json.dump({"per_subset": per, "mean": mean}, f, indent=2)
    with open(a.result + ".scores.csv", "w") as f:
        f.write("video,subset,label,score\n")
        for v, n, l, s in rows:
            f.write(f"{v},{n},{l},{s:.6f}\n")


if __name__ == "__main__":
    main()
