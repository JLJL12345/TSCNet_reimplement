"""Evaluation protocol and metrics.

Per test subset (one generator CSV), both GenVideo and AI-Artist:
  1. drop videos with fewer than ``min_frames`` (= 8) frames in both the fake
     and the real manifest;
  2. n = min(#fake, #real, max_per_class), with max_per_class = 1000;
  3. take the first n fake rows and the first n real rows in manifest order,
     so every subset is class-balanced;
  4. AP / AUROC on these 2n videos (fake = positive); ACC is the fraction of
     the n fake videos with score > 0.5.
The benchmark mean is the plain average of the per-subset values.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def balanced_subset(fake_items: Sequence[Dict], real_items: Sequence[Dict], max_per_class: int = 1000,
                    min_frames: int = 8) -> Tuple[List[Dict], List[Dict]]:
    """Return (real[:n], fake[:n]) after the frame-count filter."""
    fake = [it for it in fake_items if it["n_frames"] >= min_frames]
    real = [it for it in real_items if it["n_frames"] >= min_frames]
    n = min(len(fake), len(real), max_per_class)
    if n == 0:
        raise RuntimeError("no valid videos after filtering")
    return real[:n], fake[:n]


def binary_metrics(real_scores: np.ndarray, fake_scores: np.ndarray, thr: float = 0.5) -> Dict[str, float]:
    """Fake is the positive class; acc = fake-only accuracy, fpr = real videos scored > thr."""
    real_scores = np.asarray(real_scores, dtype=np.float64)
    fake_scores = np.asarray(fake_scores, dtype=np.float64)
    y = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    s = np.concatenate([real_scores, fake_scores])
    return {
        "n_real": int(len(real_scores)),
        "n_fake": int(len(fake_scores)),
        "acc": float((fake_scores > thr).mean()),
        "fpr": float((real_scores > thr).mean()),
        "ap": float(average_precision_score(y, s)),
        "auroc": float(roc_auc_score(y, s)),
    }


def plain_mean(per_subset: List[Dict[str, float]], keys=("acc", "ap", "auroc")) -> Dict[str, float]:
    return {k: float(np.mean([m[k] for m in per_subset])) for k in keys}
