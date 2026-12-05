# TSC-Net: Temporal Slice Learning for AI-Generated Video Detection

Reimplementation of *Temporal Slice Learning for AI-Generated Video Detection with 400× Fewer FLOPs* (NeurIPS 2026).
Project page: https://shangwei5.github.io/TSC-Net/

TSC-Net reorganizes a video into compact frequency-aware temporal slices and classifies them with a 1.73M-parameter Transformer.

1. **Clip, borders, key frame.** The input is a clip of `T_max = 8` consecutive frames. Training uses a random start and testing starts at the first frame. Invalid borders are found on the first frame and the same crop is applied to every frame. Frames smaller than `P = 224` are reflect-padded. The key frame is the frame right after the largest mean inter-frame gray difference within the clip.
2. **Frequency-aware patch localization.** On the key frame, the `P × P` windows (stride 8) with the largest and smallest Sobel energy `|gx| + |gy|` give the high- and low-frequency patches.
3. **Multi-order slice assembly.** The patches are ImageNet-normalized and converted to gray. In each patch sequence, the top-`K` rows and columns (`K = n_pick / 2 = 4`) by mean absolute temporal difference are kept in spatial order. They are stacked over time with their first- and second-order temporal differences and centre-cropped to `L_f = 64`, giving `R, C ∈ R^{3 × n_pick × T_max × L_f}`.
4. **TSC-Net.** Each slice is split into `w_p = 8` wide patches, which are linearly embedded into `N = 2 · n_pick · L_f / w_p = 128` tokens. Positional encoding is a frozen sinusoidal code `[direction; slice index; patch index]` (85/85/86 dims) plus a learnable frequency embedding. A CLS token feeds a 3-layer, 4-head pre-norm Transformer (`d = 256`, FFN 512). The head is `LN → Linear(256, 256) → Linear(256, 128) → ReLU → Dropout(0.3) → Linear(128, 1) → sigmoid`.

| | Params | Model GMACs | Forward (RTX PRO 6000, batch 1) |
|---|---|---|---|
| This implementation | 1,731,073 | 0.109 (thop) | ~0.7 ms |

## Reproduced results vs. the paper

These results come from one training run of this code with the default settings (150K iterations, seed 42), evaluated at the final checkpoint, released as [`checkpoints/tscnet_150000.pth`](checkpoints/) (weights only, 6.9 MB). Each paper row is "Ours" in the corresponding table of the paper. Raw outputs, per-video scores and the training log are in [`results/`](results/).

**Mean over subsets**

| Benchmark | Source | ACC | AP | AUROC |
|---|---|---|---|---|
| GenVideo (10 subsets) | Paper | 0.9698 | 0.9973 | 0.9967 |
| | Reproduced | 0.9738 | 0.9978 | 0.9974 |
| AI-Artist (8 subsets) | Paper | 0.8558 | 0.9805 | 0.9773 |
| | Reproduced | 0.9073 | 0.9925 | 0.9923 |

**GenVideo, per subset (ACC / AP / AUROC)**

| Subset | n | Paper | Reproduced |
|---|---|---|---|
| Sora | 56 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |
| MorphStudio | 700 | 0.9886 / 0.9996 / 0.9996 | 0.9957 / 0.9999 / 0.9999 |
| Gen2 | 1000 | 0.9890 / 0.9998 / 0.9998 | 0.9910 / 0.9999 / 0.9999 |
| HotShot | 700 | 0.9929 / 0.9999 / 0.9999 | 0.9943 / 0.9999 / 0.9999 |
| Lavie | 1000 | 0.9640 / 0.9988 / 0.9988 | 0.9690 / 0.9995 / 0.9994 |
| Show-1 | 700 | 0.9800 / 0.9994 / 0.9994 | 0.9843 / 0.9997 / 0.9997 |
| MoonValley | 626 | 0.9920 / 0.9998 / 0.9998 | 0.9952 / 1.0000 / 1.0000 |
| Crafter | 1000 | 0.9910 / 0.9997 / 0.9996 | 0.9930 / 0.9999 / 0.9999 |
| ModelScope | 700 | 0.9657 / 0.9974 / 0.9969 | 0.9557 / 0.9984 / 0.9983 |
| WildScrape | 896 | 0.8348 / 0.9782 / 0.9728 | 0.8594 / 0.9811 / 0.9775 |

**AI-Artist, per subset (ACC / AP / AUROC)**

| Subset | n | Paper | Reproduced |
|---|---|---|---|
| seedance2.0 | 54 | 0.3333 / 0.8883 / 0.8735 | 0.5185 / 0.9578 / 0.9599 |
| seedance2.0_new | 34 | 0.9118 / 0.9933 / 0.9931 | 0.9706 / 0.9992 / 0.9991 |
| kling3.0 | 46 | 0.9130 / 0.9958 / 0.9957 | 0.9565 / 0.9982 / 0.9981 |
| Runway_ZHIYUAN | 40 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |
| PixVerse | 39 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |
| hailuo | 35 | 0.9714 / 0.9976 / 0.9976 | 0.9714 / 0.9992 / 0.9992 |
| Firefly_Luma | 10 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |
| AI_artists | 120 | 0.7167 / 0.9692 / 0.9587 | 0.8417 / 0.9853 / 0.9824 |

`n` is the number of generated videos in a subset; each is paired with the same number of real videos (see Metrics below). No real test video in any subset scored above 0.5 (FPR 0).

**Note.** With the settings in this repository, the results come out close to those reported in the paper. Some settings are not exactly the same as in the paper text. They are provided for reference only.

## Layout

```
tscnet/slices.py      temporal slice construction (NumPy / OpenCV, deterministic)
tscnet/model.py       TSC-Net
tscnet/data.py        manifest reading, clip selection, balanced sampling, dataset
tscnet/metrics.py     per-subset evaluation protocol, ACC / AP / AUROC
train.py              training
test.py               GenVideo and AI-Artist evaluation
tools/complexity.py   params / FLOPs / latency
tools/smoke_test.py   synthetic end-to-end check (no data needed)
tools/check_real_data.py   load a few real videos per manifest
checkpoints/          released checkpoint used for the reproduced results
results/              reproduced results (summaries, per-video scores, training log)
```

## Environment

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch 2.x, OpenCV 4.x.

## Data

GenVideo can be downloaded from [DeMamba](https://github.com/chenhaoxing/DeMamba), and is preprocessed (frame extraction and CSV manifests) following [D3](https://github.com/Zig-HS/D3). For AI-Artist, see the [project page](https://shangwei5.github.io/TSC-Net/).

Videos are decoded to numbered JPEG frames in one directory per video. Each split is described by a CSV manifest in the GenVideo format:

```
content_path,image_path,type_id,label,frame_len,frame_seq
GenVideo/frames/Sora/sora_21,GenVideo/frames/Sora/sora_21/13.jpg,AI Video,1,24,"[1, 2, ..., 24]"
```

`label` is 0 for real and 1 for generated. `content_path`, `label` and `frame_len` are used. A relative `content_path` is resolved against the directory two levels above the CSV, for example `<root>/GenVideo/csv/Sora.csv` resolves to `<root>/GenVideo/frames/...`. Override this with `--path_root`.

- **Training**: every CSV in one directory: `Real.csv` (Youku-mPLUG) and the generator CSVs.
- **GenVideo test**: `real_MSRVTT.csv` plus `Sora, MorphStudio, Gen2, HotShot, Lavie, Show_1, MoonValley, Crafter, ModelScope, WildScrape`.
- **AI-Artist**: `seedance2.0, seedance2.0_new, kling3.0, Runway_ZHIYUAN, PixVerse, hailuo, Firefly_Luma, AI_artists`, each paired with real MSR-VTT test videos.

## Usage

### 0. Sanity check

```bash
python tools/smoke_test.py
```

### 1. Train

Videos with fewer than 8 frames are removed. A class-balanced subset, with the smaller class size per class, is then drawn once. Each sample is a random 8-frame clip with clip-consistent random horizontal and vertical flips. Defaults: batch size 32, AdamW with learning rate 3e-4 and cosine annealing to 1e-6, weight decay 0, gradient clipping 1.0, BCE loss, 150K iterations.

```bash
python train.py \
  --train_csv_dir <train_csv_dir> \
  --val_csv <genvideo_test_csv_dir>/ModelScope.csv --val_real_csv <genvideo_test_csv_dir>/real_MSRVTT.csv \
  --out_dir experiments/tscnet --gpu 0
```

A checkpoint is written every 5,000 iterations to `experiments/tscnet/models/<step>.pth`, and the `--val_csv` subsets are evaluated at the same time.

### 2. Test

To evaluate the released checkpoint, pass `--ckpt checkpoints/tscnet_150000.pth`.

```bash
# GenVideo
python test.py --ckpt experiments/tscnet/models/150000.pth --protocol genvideo \
  --csv_dir <genvideo_test_csv_dir> --real_csv <genvideo_test_csv_dir>/real_MSRVTT.csv \
  --result results/genvideo.txt

# AI-Artist
python test.py --ckpt experiments/tscnet/models/150000.pth --protocol aiartist \
  --csv_dir <aiartist_csv_dir> --real_csv <genvideo_test_csv_dir>/real_MSRVTT.csv \
  --result results/aiartist.txt
```

Metrics. Both benchmarks use the same rule for every generator subset:
1. Videos with fewer than 8 frames are dropped from the fake and the real manifest.
2. Let n = min(#fake, #real, 1000). The first n fake rows and the first n real rows (manifest order) form a class-balanced set of 2n videos.
3. AP and AUROC are computed on these 2n videos, with generated videos as the positive class. ACC is the fraction of the n generated videos scored above 0.5.
4. The benchmark mean is the plain average over subsets.

Per-video scores are saved to `<result>.scores.csv`.

### 3. Complexity

```bash
python tools/complexity.py --gpu 0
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

## License

This code is released under the [MIT License](LICENSE). Copyright (c) 2026 Wei Shang, Zhiyuan Li, Shengfeng He (Singapore Management University).
