"""Train TSC-Net on GenVideo.

Training set: every CSV in --train_csv_dir (Real.csv and all generator CSVs),
videos with < 8 frames removed, then a class-balanced subset (the smaller
class size per class) drawn once. Each sample is a random 8-frame clip with
clip-consistent random horizontal / vertical flips.

Example:
    python train.py --train_csv_dir /path/GenVideo-100K/csv \
        --val_csv /path/GenVideo/csv/ModelScope.csv --val_real_csv /path/GenVideo/csv/real_MSRVTT.csv \
        --out_dir /path/experiments/tscnet --gpu 0
"""

import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from tscnet.data import SliceDataset, balanced_indices, read_manifest
from tscnet.metrics import balanced_subset, binary_metrics
from tscnet.model import build_model
from tscnet.slices import SliceConfig


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv_dir", default=None, help="directory whose CSVs form the training set")
    ap.add_argument("--train_csvs", nargs="*", default=None, help="explicit CSV list (overrides --train_csv_dir)")
    ap.add_argument("--path_root", default=None)
    ap.add_argument("--min_frames", type=int, default=8)
    ap.add_argument("--val_csv", nargs="*", default=None, help="fake CSV(s) monitored during training")
    ap.add_argument("--val_real_csv", default=None)
    ap.add_argument("--val_max_per_class", type=int, default=1000)
    # slice construction
    ap.add_argument("--t_max", type=int, default=8)
    ap.add_argument("--n_pick", type=int, default=8)
    ap.add_argument("--fixed_len", type=int, default=64)
    ap.add_argument("--patch_size", type=int, default=224)
    # model
    ap.add_argument("--patch_w", type=int, default=8)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_layers", type=int, default=3)
    # optimisation
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--total_iter", type=int, default=150000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    # bookkeeping
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--print_every", type=int, default=500)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def model_kwargs(a):
    return dict(n_pick=a.n_pick, t_max=a.t_max, fixed_len=a.fixed_len, patch_w=a.patch_w, d_model=a.d_model,
                n_heads=a.n_heads, n_layers=a.n_layers)


def slice_cfg(a):
    return SliceConfig(t_max=a.t_max, n_pick=a.n_pick, fixed_len=a.fixed_len, patch_size=a.patch_size)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


@torch.no_grad()
def predict(model, items, cfg, a, device):
    model.eval()
    loader = DataLoader(SliceDataset(items, cfg), batch_size=128, num_workers=a.workers, shuffle=False)
    out = []
    for b in loader:
        out += torch.sigmoid(model(b["R"].to(device), b["C"].to(device), b["freq"].to(device))).float().cpu().tolist()
    model.train()
    return out


def main():
    a = get_args()
    if not a.train_csvs and not a.train_csv_dir:
        raise SystemExit("give --train_csv_dir or --train_csvs")
    os.makedirs(os.path.join(a.out_dir, "models"), exist_ok=True)
    with open(os.path.join(a.out_dir, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)
    log = open(os.path.join(a.out_dir, "train.log"), "a")

    def say(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    device = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
    cfg = slice_cfg(a)

    csvs = a.train_csvs or sorted(glob.glob(os.path.join(a.train_csv_dir, "*")))
    items = []
    for c in csvs:
        part = read_manifest(c, a.path_root)
        say(f"train manifest {os.path.basename(c)}: {len(part)} videos")
        items += part
    items = [it for it in items if it["n_frames"] >= a.min_frames]
    idx = balanced_indices(items, random.Random(a.seed))
    n_fake = sum(it["label"] for it in items)
    say(f"after frame filter: {len(items)} (real {len(items) - n_fake}, fake {n_fake}); "
        f"balanced subset: {len(idx)} ({len(idx) // 2} per class)")

    ds = Subset(SliceDataset(items, cfg, train=True), idx)
    g = torch.Generator()
    g.manual_seed(a.seed)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True,
                        pin_memory=True, persistent_workers=a.workers > 0, worker_init_fn=seed_worker, generator=g)

    val = None
    if a.val_csv:
        real_all = read_manifest(a.val_real_csv, a.path_root, label=0)
        val = {os.path.splitext(os.path.basename(c))[0]:
               balanced_subset(read_manifest(c, a.path_root, label=1), real_all, a.val_max_per_class)
               for c in a.val_csv}

    model = build_model(**model_kwargs(a)).to(device)
    say(f"params: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.total_iter, eta_min=a.min_lr)
    crit = nn.BCEWithLogitsLoss()

    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = ck["step"]
        say(f"resumed from {a.resume} at step {step}")

    model.train()
    t0, run_loss, run_acc, n_run = time.time(), 0.0, 0.0, 0
    while step < a.total_iter:
        for b in loader:
            y = b["label"].to(device, non_blocking=True)
            logit = model(b["R"].to(device, non_blocking=True), b["C"].to(device, non_blocking=True),
                          b["freq"].to(device, non_blocking=True))
            loss = crit(logit, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if a.clip_grad > 0:
                nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad)
            opt.step()
            sched.step()
            step += 1
            run_loss += loss.item()
            run_acc += ((logit > 0).float() == y).float().mean().item()
            n_run += 1

            if step % a.print_every == 0:
                dt = (time.time() - t0) / n_run
                say(f"step {step}/{a.total_iter} loss {run_loss / n_run:.4f} acc {run_acc / n_run:.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {dt:.3f}s/it eta {dt * (a.total_iter - step) / 3600:.1f}h")
                t0, run_loss, run_acc, n_run = time.time(), 0.0, 0.0, 0

            if step % a.save_every == 0 or step == a.total_iter:
                path = os.path.join(a.out_dir, "models", f"{step}.pth")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "step": step, "model_kwargs": model_kwargs(a), "slice_cfg": vars(cfg)}, path)
                say(f"saved models/{step}.pth")
                if val:
                    for name, (real, fake) in val.items():
                        m = binary_metrics(predict(model, real, cfg, a, device), predict(model, fake, cfg, a, device))
                        say(f"  val {name} @ {step}: acc {m['acc']:.4f} ap {m['ap']:.4f} auroc {m['auroc']:.4f} "
                            f"fpr {m['fpr']:.4f}")
            if step >= a.total_iter:
                break
    say("training finished")


if __name__ == "__main__":
    main()
