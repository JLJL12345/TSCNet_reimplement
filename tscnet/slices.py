"""Temporal slice construction.

Pipeline for one video clip of T_max consecutive frames:
  1. border box from the first frame of the clip, same crop for all frames;
     clips with an extreme aspect ratio or an empty box are rejected;
  2. reflect padding so that each side is >= P and (side - P) is a multiple
     of the search stride;
  3. key frame = the frame right after the largest mean inter-frame gray
     difference inside the clip;
  4. on the key frame, the P x P windows (stride 8) with the largest and
     smallest Sobel energy |gx| + |gy| give the high- and low-frequency patches;
  5. patches are ImageNet-normalized (optional clip-consistent flips during
     training), converted to gray, and the top-K rows / columns by mean
     absolute temporal difference (kept in spatial order) are stacked over
     time with their first- and second-order differences, centre-cropped or
     zero-padded to L_f.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class SliceConfig:
    t_max: int = 8          # clip length T_max
    n_pick: int = 8         # slices per direction (K = n_pick / 2 per frequency group)
    fixed_len: int = 64     # slice length L_f
    patch_size: int = 224   # localized patch size P
    stride: int = 8         # patch search stride


# --------------------------------------------------------------------------- #
# 1-2. Border removal and padding
# --------------------------------------------------------------------------- #
def find_valid_box(frame: np.ndarray, thresh: float = 0.1, min_size: int = 8) -> Optional[Tuple[int, int, int, int]]:
    """(top, bottom, left, right) of the content area, or None if it is too small.

    A column (row) is content when its mean value over all pixels and channels
    exceeds ``thresh``; the box runs from the first to the last content
    column (row), the last one excluded by the slicing convention.
    """
    h, w = frame.shape[:2]
    col_mean = frame.reshape(h, w, -1).mean(axis=(0, 2))
    row_mean = frame.reshape(h, w, -1).mean(axis=(1, 2))

    def first(v, default):
        idx = np.nonzero(v > thresh)[0]
        return int(idx[0]) if len(idx) else default

    def last(v, default):
        idx = np.nonzero(v[1:] > thresh)[0]  # index 0 is never taken as the last one
        return int(idx[-1]) + 1 if len(idx) else default

    left, right = first(col_mean, 0), last(col_mean, w - 1)
    top, bottom = first(row_mean, 0), last(row_mean, h - 1)
    if abs(right - left) < min_size or abs(bottom - top) < min_size:
        return None
    return top, bottom, left, right


def crop(frame: np.ndarray, box) -> np.ndarray:
    top, bottom, left, right = box
    return frame[top:bottom, left:right]


def reflect_pad(frame: np.ndarray, patch: int, stride: int) -> np.ndarray:
    h, w = frame.shape[:2]
    th, tw = max(h, patch), max(w, patch)
    th += (-(th - patch)) % stride
    tw += (-(tw - patch)) % stride
    ph, pw = th - h, tw - w
    if ph or pw:
        frame = cv2.copyMakeBorder(frame, ph // 2, ph - ph // 2, pw // 2, pw - pw // 2, cv2.BORDER_REFLECT_101)
    return frame


# --------------------------------------------------------------------------- #
# 3-4. Key frame and frequency-aware patch localization
# --------------------------------------------------------------------------- #
def key_frame_index(frames: List[np.ndarray]) -> int:
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    d = [float(np.abs(grays[t + 1] - grays[t]).mean()) for t in range(len(grays) - 1)]
    return int(np.argmax(d)) + 1


def localize_patches(key_bgr: np.ndarray, patch: int, stride: int):
    """Top-left corners of the max- and min-energy windows on a stride grid."""
    gray = cv2.cvtColor(key_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    ii = cv2.integral(g)
    h, w = g.shape
    rs = np.arange(0, h - patch + 1, stride)
    cs = np.arange(0, w - patch + 1, stride)
    r, c = np.meshgrid(rs, cs, indexing="ij")
    s = ii[r + patch, c + patch] - ii[r, c + patch] - ii[r + patch, c] + ii[r, c]
    hi = np.unravel_index(int(np.argmax(s)), s.shape)
    lo = np.unravel_index(int(np.argmin(s)), s.shape)
    return (int(rs[hi[0]]), int(cs[hi[1]])), (int(rs[lo[0]]), int(cs[lo[1]]))


# --------------------------------------------------------------------------- #
# 5. Slices
# --------------------------------------------------------------------------- #
def normalize(patch_bgr: np.ndarray, hflip: bool, vflip: bool) -> np.ndarray:
    """(P, P, 3) uint8 -> (3, P, P) float32, ImageNet statistics applied channel-wise."""
    x = patch_bgr
    if hflip:
        x = x[:, ::-1]
    if vflip:
        x = x[::-1]
    x = (x.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def _align(x: np.ndarray, length: int) -> np.ndarray:
    n = x.shape[-1]
    if n >= length:
        s = (n - length) // 2
        return x[..., s:s + length]
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, length - n)])


def _diff(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    out[:, 1:] = x[:, 1:] - x[:, :-1]
    return out


def group_slices(patches: np.ndarray, k: int, fixed_len: int):
    """patches: (T, 3, P, P) normalized -> rows, cols each (3, k, T, L_f)."""
    gray = 0.114 * patches[:, 0] + 0.587 * patches[:, 1] + 0.299 * patches[:, 2]  # (T, P, P)
    dmap = np.abs(gray[1:] - gray[:-1]).mean(axis=0)
    row_idx = np.sort(np.argsort(-dmap.mean(axis=1), kind="stable")[:k])
    col_idx = np.sort(np.argsort(-dmap.mean(axis=0), kind="stable")[:k])
    out = []
    for raw in (gray[:, row_idx, :].transpose(1, 0, 2), gray[:, :, col_idx].transpose(2, 0, 1)):  # (k, T, P)
        d1 = _diff(raw)
        d2 = _diff(d1)
        out.append(_align(np.stack([raw, d1, d2], 0), fixed_len).astype(np.float32))
    return out


def build_slices(clip: List[np.ndarray], cfg: SliceConfig, hflip: bool = False, vflip: bool = False):
    """clip: list of T_max BGR uint8 frames. Returns dict(R, C, freq) or None if rejected."""
    h, w = clip[0].shape[:2]
    if h > 6 * w or w > 6 * h:
        return None
    box = find_valid_box(clip[0])
    if box is None:
        return None
    frames = [reflect_pad(crop(f, box), cfg.patch_size, cfg.stride) for f in clip]
    key = key_frame_index(frames)
    (rh, ch), (rl, cl) = localize_patches(frames[key], cfg.patch_size, cfg.stride)
    p = cfg.patch_size
    hf = np.stack([normalize(f[rh:rh + p, ch:ch + p], hflip, vflip) for f in frames])
    lf = np.stack([normalize(f[rl:rl + p, cl:cl + p], hflip, vflip) for f in frames])
    k = cfg.n_pick // 2
    hr, hc = group_slices(hf, k, cfg.fixed_len)
    lr, lc = group_slices(lf, k, cfg.fixed_len)
    return {
        "R": np.concatenate([hr, lr], axis=1),   # (3, n_pick, T, L_f): high-frequency slices first
        "C": np.concatenate([hc, lc], axis=1),
        "freq": np.array([0] * k + [1] * k, dtype=np.int64),
    }
