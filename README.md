# TSC-Net Reimplementation

A PyTorch reimplementation of *Temporal Slice Learning for AI-Generated Video Detection with 400× Fewer FLOPs* (NeurIPS 2026). Project page: https://shangwei5.github.io/TSC-Net/

This code is written with reference to the paper. Some details may differ from the paper, so please use it for reference only.

## Results

One training run with the default settings (150K iterations, seed 42). The checkpoint is [`checkpoints/tscnet_150000.pth`](checkpoints/), and per-subset results and the training log are in [`results/`](results/).

| Benchmark | Source | ACC | AP | AUROC |
|---|---|---|---|---|
| GenVideo (10 subsets) | Paper | 0.9698 | 0.9973 | 0.9967 |
| | This repo | 0.9738 | 0.9978 | 0.9974 |
| AI-Artist (8 subsets) | Paper | 0.8558 | 0.9805 | 0.9773 |
| | This repo | 0.9073 | 0.9925 | 0.9923 |

## Data

GenVideo can be downloaded from [DeMamba](https://github.com/chenhaoxing/DeMamba), and is preprocessed (frame extraction and CSV manifests) following [D3](https://github.com/Zig-HS/D3). For AI-Artist, see the [project page](https://shangwei5.github.io/TSC-Net/).

Each video is a directory of numbered JPEG frames, listed in a CSV with the columns `content_path,label,frame_len` (label 1 = generated). Relative paths are resolved against the directory two levels above the CSV, or against `--path_root`.

## Usage

```bash
pip install -r requirements.txt

# train
python train.py --train_csv_dir <train_csv_dir> --out_dir experiments/tscnet --gpu 0

# test (use --protocol aiartist and the AI-Artist CSV directory for AI-Artist)
python test.py --ckpt checkpoints/tscnet_150000.pth --protocol genvideo \
  --csv_dir <genvideo_csv_dir> --real_csv <genvideo_csv_dir>/real_MSRVTT.csv \
  --result results/genvideo.txt
```

## Citation

```bibtex
@inproceedings{shang2026tscnet,
  title     = {Temporal Slice Learning for AI-Generated Video Detection with 400$\times$ Fewer FLOPs},
  author    = {Shang, Wei and Li, Zhiyuan and He, Shengfeng},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Acknowledgement

This code was reimplemented with the help of [Claude](https://claude.ai) (Anthropic).

## Copyright

Copyright belongs to the original authors of the paper.
