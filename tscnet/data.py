"""Frame-manifest datasets.

Manifest format (one row per video; GenVideo-style CSV):
    content_path,image_path,type_id,label,frame_len,frame_seq
``content_path`` is a directory of numbered JPEG frames. Relative paths are
resolved against ``path_root`` (default: two levels above the CSV file).

Clip selection: T_max consecutive frames (frames sorted by their number);
training uses a random start, testing starts at the first frame. Rejected
clips (see ``build_slices``) are replaced by a random video in training and by
the next video in testing.
"""

from __future__ import annotations

import os
import random
import re
from typing import Dict, List, Optional

import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

from .slices import SliceConfig, build_slices


def default_path_root(csv_path: str) -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(csv_path))))


def read_manifest(csv_path: str, path_root: Optional[str] = None, label: Optional[int] = None) -> List[Dict]:
    """Rows -> list of dict(video, n_frames, label, source)."""
    df = pd.read_csv(csv_path, usecols=["content_path", "label", "frame_len"])
    root = path_root or default_path_root(csv_path)
    source = os.path.splitext(os.path.basename(csv_path))[0]
    items = []
    for row in df.itertuples(index=False):
        video = str(row.content_path)
        if not os.path.isabs(video):
            video = os.path.join(root, video)
        items.append({"video": video, "n_frames": int(row.frame_len),
                      "label": int(row.label) if label is None else int(label), "source": source})
    return items


def _frame_number(name: str) -> float:
    m = re.match(r"(\d+)", name)
    return int(m.group(1)) if m else float("inf")


def list_frames(video_dir: str) -> List[str]:
    return [os.path.join(video_dir, f) for f in sorted(os.listdir(video_dir), key=_frame_number)]


def balanced_indices(items: List[Dict], rng: random.Random) -> List[int]:
    """Equal numbers of real and fake videos (the smaller class size), drawn once."""
    pos = [i for i, it in enumerate(items) if it["label"] == 1]
    neg = [i for i, it in enumerate(items) if it["label"] == 0]
    n = min(len(pos), len(neg))
    idx = rng.sample(pos, n) + rng.sample(neg, n)
    rng.shuffle(idx)
    return idx


class SliceDataset(Dataset):
    def __init__(self, items: List[Dict], cfg: SliceConfig, train: bool = False):
        self.items = items
        self.cfg = cfg
        self.train = train

    def __len__(self):
        return len(self.items)

    def load(self, idx: int):
        it = self.items[idx]
        paths = list_frames(it["video"])
        t = self.cfg.t_max
        start = random.randint(0, len(paths) - t) if (self.train and len(paths) >= t) else 0
        clip = []
        for p in paths[start:start + t]:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is not None:
                clip.append(img)
        if len(clip) < 2:
            return None
        hflip = self.train and random.random() < 0.5
        vflip = self.train and random.random() < 0.5
        return build_slices(clip, self.cfg, hflip, vflip)

    def __getitem__(self, idx: int):
        out = None
        for _ in range(100):
            try:
                out = self.load(idx)
            except (OSError, cv2.error, ValueError) as e:
                print(f"[warn] {self.items[idx]['video']}: {e}", flush=True)
                out = None
            if out is not None:
                break
            idx = random.randrange(len(self.items)) if self.train else (idx + 1) % len(self.items)
        if out is None:
            raise RuntimeError("too many rejected clips in a row")
        return {
            "R": torch.from_numpy(out["R"]),
            "C": torch.from_numpy(out["C"]),
            "freq": torch.from_numpy(out["freq"]),
            "label": torch.tensor(float(self.items[idx]["label"])),
        }
