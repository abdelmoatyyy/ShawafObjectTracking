# Shawaf Object Tracking

**Person multi-object tracking on MOT17 and MOT20. A fine-tuned YOLO detector is benchmarked with four tracking-by-detection trackers (ByteTrack, TrackTrack, CAT and BoT-SORT) under one shared, reproducible protocol.**

<p align="center">
  <img src="assets/pipeline.png" width="900" alt="Pipeline overview: YOLO detector, shared detection cache and camera-motion compensation, four trackers, post-processing, TrackEval">
</p>

## Highlights

- **One detector, four trackers, identical inputs.** Detections are computed once and cached. Every tracker sees the same boxes, scores and camera-motion estimate, so the differences you see come only from the association logic.
- **Fair camera-motion compensation (CMC).** BoT-SORT's global-motion files are loaded once and injected into BoT-SORT, TrackTrack and CAT. ReID is disabled everywhere.
- **Honest half-split protocol.** Thresholds are tuned on the **first half** of each training sequence and every number below is measured on the **second half**, which tuning never sees.
- **CAT is the strongest tracker on both benchmarks.** It reaches **67.3 HOTA on MOT17** and **72.4 HOTA on MOT20** while staying among the fastest association steps.
- **Real latency numbers.** Detector, CMC and per-tracker timings were measured on a single NVIDIA T4.

## Demo

Each video shows the same clip tracked by all four trackers side by side: ByteTrack top-left, TrackTrack top-right, CAT bottom-left and BoT-SORT bottom-right.

| MOT17-04 (static camera) | MOT17-13 (moving camera) | MOT20-05 (very crowded) |
|:---:|:---:|:---:|
| <img src="assets/demo/MOT17-04_4trackers.gif" width="280"> | <img src="assets/demo/MOT17-13_4trackers.gif" width="280"> | <img src="assets/demo/MOT20-05_4trackers.gif" width="280"> |
| [full video (mp4)](assets/demo/MOT17-04_4trackers.mp4) | [full video (mp4)](assets/demo/MOT17-13_4trackers.mp4) | [full video (mp4)](assets/demo/MOT20-05_4trackers.mp4) |

## Results

All numbers are on the **second half** of the MOT17 (7 sequences) and MOT20 (4 sequences) training sets, computed with the official [TrackEval](https://github.com/JonathonLuiten/TrackEval). They use the tuned thresholds plus linear interpolation of gaps of 20 frames or fewer. Higher is better, except for FP and FN. **Bold** marks the best value in each column.

### MOT17 (val-half)

| Tracker | HOTA ↑ | DetA ↑ | AssA ↑ | MOTA ↑ | IDF1 ↑ | FP ↓ | FN ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| ByteTrack  | 64.44 | 62.23 | 67.53 | 67.37 | 74.44 | 5,087 | 12,313 |
| TrackTrack | 64.65 | 61.46 | 68.66 | 65.79 | 74.42 | 6,006 | 12,280 |
| **CAT**    | **67.27** | 63.03 | **72.51** | 67.61 | **78.45** | 6,776 | **10,521** |
| BoT-SORT   | 66.97 | **63.44** | 71.35 | **69.23** | 77.30 | **4,659** | 11,772 |

### MOT20 (val-half)

| Tracker | HOTA ↑ | DetA ↑ | AssA ↑ | MOTA ↑ | IDF1 ↑ | FP ↓ | FN ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| ByteTrack  | 69.71 | 72.60 | 67.17 | 87.61 | 83.26 | **20,496** | 54,777 |
| TrackTrack | 70.02 | 73.43 | 67.03 | 87.42 | 81.90 | 26,105 | 50,104 |
| **CAT**    | **72.44** | 73.65 | **71.49** | 88.06 | **86.56** | 29,412 | **43,213** |
| BoT-SORT   | 70.80 | **73.71** | 68.25 | **88.09** | 83.64 | 28,448 | 43,632 |

<p align="center">
  <img src="assets/hota_comparison.png" width="820" alt="HOTA per tracker on MOT17 and MOT20, default vs tuned vs tuned plus interpolation">
</p>

**Reading the results**

- **Detection quality (DetA) is nearly identical** across trackers, because they share one detector. The HOTA gap is driven by **association quality (AssA)**, where CAT leads by about 1 to 3 points.
- **CMC matters on moving-camera sequences.** BoT-SORT and CAT, which both use CMC, beat ByteTrack by 2.5 to 3 HOTA on MOT17.
- **Tuning helps a little; interpolation helps everywhere.** Threshold tuning changes HOTA by -0.15 to +0.85; the defaults were already close to optimal for ByteTrack and TrackTrack on MOT17. Interpolation adds a further +0.2 to +0.6 HOTA for every tracker.
- The full ablation (default → tuned → tuned+interp) is in [`results/mot_val_half.csv`](results/mot_val_half.csv). Per-sequence numbers are in [`results/mot_val_half_per_sequence.csv`](results/mot_val_half_per_sequence.csv).

<details>
<summary><b>Full ablation table (default / tuned / tuned+interp)</b></summary>

| Dataset | Tracker | Setting | HOTA | IDF1 | MOTA |
|---|---|---|---:|---:|---:|
| MOT17 | ByteTrack | default | 64.18 | 74.37 | 64.09 |
| MOT17 | ByteTrack | tuned | 64.03 | 74.06 | 66.59 |
| MOT17 | ByteTrack | tuned+interp | 64.44 | 74.44 | 67.37 |
| MOT17 | TrackTrack | default | 64.52 | 74.95 | 63.95 |
| MOT17 | TrackTrack | tuned | 64.40 | 74.41 | 66.09 |
| MOT17 | TrackTrack | tuned+interp | 64.65 | 74.42 | 65.79 |
| MOT17 | CAT | default | 66.68 | 78.21 | 67.32 |
| MOT17 | CAT | tuned | 66.70 | 78.06 | 67.06 |
| MOT17 | CAT | tuned+interp | 67.27 | 78.45 | 67.61 |
| MOT17 | BoT-SORT | default | 65.52 | 75.89 | 65.79 |
| MOT17 | BoT-SORT | tuned | 66.37 | 76.78 | 68.31 |
| MOT17 | BoT-SORT | tuned+interp | 66.97 | 77.30 | 69.23 |
| MOT20 | ByteTrack | default | 69.40 | 83.07 | 86.94 |
| MOT20 | ByteTrack | tuned | 69.40 | 83.07 | 86.94 |
| MOT20 | ByteTrack | tuned+interp | 69.71 | 83.26 | 87.61 |
| MOT20 | TrackTrack | default | 69.41 | 81.24 | 86.55 |
| MOT20 | TrackTrack | tuned | 69.85 | 81.96 | 86.96 |
| MOT20 | TrackTrack | tuned+interp | 70.02 | 81.90 | 87.42 |
| MOT20 | CAT | default | 71.61 | 85.90 | 86.73 |
| MOT20 | CAT | tuned | 72.24 | 86.46 | 87.66 |
| MOT20 | CAT | tuned+interp | 72.44 | 86.56 | 88.06 |
| MOT20 | BoT-SORT | default | 70.29 | 83.23 | 87.34 |
| MOT20 | BoT-SORT | tuned | 70.53 | 83.56 | 87.53 |
| MOT20 | BoT-SORT | tuned+interp | 70.80 | 83.64 | 88.09 |

</details>

### Why HOTA is the headline metric

HOTA (Higher Order Tracking Accuracy) is the geometric mean of **DetA** (are the people found?) and **AssA** (do they keep the same ID over time?), so it weighs detection and association equally. MOTA is dominated by FP and FN counts and barely reacts to identity errors. IDF1 focuses on identity but under-weights detection. Because every tracker here shares one detector, HOTA, and AssA in particular, is the fairest way to compare their association logic.

## Speed (NVIDIA T4, batch 1)

<p align="center">
  <img src="assets/latency_fps.png" width="820" alt="End-to-end FPS per tracker on MOT17-04, MOT17-13 and MOT20-05">
</p>

| Component | MOT17-04 | MOT17-13 | MOT20-05 |
|---|---:|---:|---:|
| YOLO detector, 640 px, FP32 (ms) | 12.5 | 12.5 | 13.0 |
| CMC, sparse optical flow (ms) | 21.7 | 26.9 | 22.9 |
| ByteTrack association (ms) | 6.0 | 2.0 | 27.2 |
| TrackTrack association (ms) | 16.7 | 5.0 | 121.6 |
| CAT association (ms) | **3.4** | 2.0 | **18.9** |
| BoT-SORT association (ms) | 6.1 | 2.1 | 30.0 |

End-to-end throughput (detector + CMC + tracker) in FPS:

| Tracker | MOT17-04 | MOT17-13 | MOT20-05 | MOT20-05, precomputed CMC |
|---|---:|---:|---:|---:|
| ByteTrack (no CMC) | 54.1 | 69.3 | 24.9 | 24.9 |
| TrackTrack | 19.6 | 22.5 | 6.4 | 7.4 |
| CAT | 26.5 | 24.1 | 18.3 | **31.3** |
| BoT-SORT | 24.8 | 24.1 | 15.2 | 23.3 |

When CMC is precomputed (or moved to the GPU), CAT is the fastest full pipeline in the crowded MOT20 scene, at 31 FPS. TrackTrack's association cost grows steeply with crowd density. Raw timings, including p50/p95 and FP16 vs FP32, are in [`results/latency/`](results/latency).

## Method

1. **Detection.** The fine-tuned person-only YOLO runs at 640 px with `conf=0.05` and a permissive `NMS IoU=0.95`. Raw boxes are cached per frame on two GPUs, with threaded frame prefetch.
2. **Per-tracker pre-processing.** Each tracker applies its own NMS: 0.7 for ByteTrack, BoT-SORT and CAT; 0.8 for TrackTrack, plus its 0.95 "deleted detections" branch.
3. **Camera-motion compensation.** A 2×3 affine warp per frame comes from BoT-SORT's `GMC_files/MOTChallenge` (sparse optical flow). It is shared by BoT-SORT, TrackTrack and CAT.
4. **Tracking.** The official implementations are vendored side by side by `build_trackers()` with minimal patches: import rewrites, numpy ≥ 1.24 fixes, a numpy IoU in place of `cython_bbox`, CMC injection and ReID removal.
5. **Post-processing.** Boxes are kept if area > 10 px² and w/h ≤ 1.6, then clipped to the image. Linear interpolation fills gaps of 20 frames or fewer; it is reported as a separate row.
6. **Tuning.** A small grid search per tracker (12 to 13 configurations) runs on the first half, with configurations selected by HOTA. The chosen values are in [`configs/tuned_thresholds.json`](configs/tuned_thresholds.json), and the search log is in [`results/tuning_first_half.md`](results/tuning_first_half.md).
7. **Evaluation.** TrackEval `MotChallenge2DBox` runs on the second half, with ground truth re-indexed from frame 1.

| Split | Frames used |
|---|---|
| Tune (first half) | `1 … N/2` |
| Evaluate (second half) | `N/2 + 2 … N` (one frame gap, as in ByteTrack/BoT-SORT) |

## ShawafHybrid (new tracker)

<sub>Everything for this tracker lives in [`shawaf_hybrid/`](shawaf_hybrid): code, notebook, design notes, tests and results.</sub>

**ShawafHybrid** is a motion-only tracker built on CAT, with all tracks stored in arrays. Optional parts from
TrackTrack and BoT-SORT are switched on only if they raise first-half HOTA by at least 0.10, and **FastCMC** replaces
the CPU sparse-optical-flow camera motion for live use. Same detector, detections, camera motion and half-split
protocol as the tables above.

| Val-half, tuned (online) | HOTA ↑ | AssA ↑ | MOTA ↑ | IDF1 ↑ | IDSW ↓ | Tracker FPS ↑ |
|---|---:|---:|---:|---:|---:|---:|
| MOT17 · **ShawafHybrid** | **66.86** | **72.13** | **67.51** | 77.93 | **171** | **506** |
| MOT17 · CAT | 66.70 | 72.06 | 67.06 | **78.06** | 180 | 235 |
| MOT20 · **ShawafHybrid** | **72.24** | **71.34** | **87.66** | **86.46** | **915** | **136** |
| MOT20 · CAT | 72.24 | 71.34 | 87.66 | 86.46 | 915 | 52 |

- **MOT17:** height-modulated IoU and the gate before assignment were selected. With interpolation ShawafHybrid
  reaches **67.57 HOTA**, against 67.27 for CAT.
- **MOT20:** no optional part passed, so ShawafHybrid gives exactly CAT's tracks, **2.6× faster**.
- **Live pipeline:** with FastCMC (about 5 ms per frame instead of about 23 ms), ShawafHybrid runs end to end at
  **48 FPS on MOT17-04 and 32 FPS on crowded MOT20-05** on a T4, with no loss in HOTA (67.05 on MOT17, 72.19 on MOT20).

Full results, the selection log, FastCMC checks and latency tables: [`shawaf_hybrid/README.md`](shawaf_hybrid/README.md).

## ShawafHybrid + ReID (fewer ID switches)

<sub>Everything for this version lives in [`shawaf_hybrid_reid/`](shawaf_hybrid_reid): code, both Kaggle notebooks (Version 2 full run, Version 4 fast version), tests and results.</sub>

ShawafHybrid with the ReID team's **OSNet-AIN x1.0** model (from the
[`reid-loss-study-live`](https://huggingface.co/buckets/reid-research-hub/reid-loss-study-live) bucket) added where the
motion match is in doubt. Appearance enters ambiguous matches, relinks lost tracks (MOT17) and, offline, stitches
broken tracklets. Every part and threshold is chosen on the first half, aimed at ID switches; with all parts off the
tracker gives exactly the motion-only tracks.

| Val-half, online | HOTA ↑ | AssA ↑ | IDF1 ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|
| MOT17 · ShawafHybrid | 66.86 | 72.13 | 77.93 | 171 |
| MOT17 · **ShawafHybrid + ReID** | **66.97** | **72.40** | **78.33** | **151 (−12%)** |
| MOT20 · ShawafHybrid | 72.24 | 71.34 | 86.46 | 915 |
| MOT20 · **ShawafHybrid + ReID** | **73.03** | **72.70** | **87.47** | **797 (−13%)** |

- **Offline** (interpolation + stitching): MOT17 IDSW 149 → 126; MOT20 821 → 722 with **73.36 HOTA** and 87.91 IDF1.
- **Live speed** (T4, Version 4 path, 2 GPUs): 28 FPS on MOT17-04 and 42 FPS on MOT17-13. Crowded MOT20-05 drops to
  about 5 FPS, because about 125 people per frame need features; there, use ReID offline or motion-only live.

Full results, selection log, calibration and latency tables: [`shawaf_hybrid_reid/README.md`](shawaf_hybrid_reid/README.md).

## Installation

```bash
git clone https://github.com/abdelmoatyyy/ShawafObjectTracking.git
cd ShawafObjectTracking
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# upstream trackers and evaluation code (vendored at run time)
mkdir -p repos && cd repos
git clone --depth 1 https://github.com/ifzhang/ByteTrack.git
git clone --depth 1 https://github.com/NirAharon/BoT-SORT.git
git clone --depth 1 https://github.com/kamkyu94/TrackTrack.git
git clone --depth 1 https://github.com/vukasin-stanojevic/CAT.git
git clone --depth 1 https://github.com/JonathonLuiten/TrackEval.git
cd ..
```

## Data

Download [MOT17](https://motchallenge.net/data/MOT17/) and [MOT20](https://motchallenge.net/data/MOT20/). Only the `train` splits are used, because they carry public ground truth. For MOT17, only the `*-FRCNN` copies are used; the three copies share the same images.

```
data/
├── MOT17/train/MOT17-02-FRCNN/{img1, gt, seqinfo.ini} ...
└── MOT20/train/MOT20-01/{img1, gt, seqinfo.ini} ...
weights/
└── model.pt        # fine-tuned person YOLO (not included in this repo)
```

## Usage

### Option A: Kaggle notebook (recommended)

Open [`notebooks/trackingall.ipynb`](notebooks/trackingall.ipynb) on Kaggle with **GPU T4 ×2** and internet enabled. Attach MOT17, MOT20 and your `model.pt`, then click **Run All**. The notebook covers every stage:

1. environment and upstream repos
2. sequence discovery and split GT
3. detection cache
4. CMC
5. tuning on the first half
6. evaluation on the second half
7. interpolation
8. results tables
9. demo videos
10. export
11. GPU latency benchmark

### Option B: Python

```python
import sys, mot_pipeline as mp

pkg = mp.build_trackers(repos="repos", pkg_root="pkgs"); sys.path.insert(0, pkg)
seqs = mp.discover_sequences("data")                     # {'MOT17': [...], 'MOT20': [...]}
dets = mp.detect_sequences("weights/model.pt", seqs["MOT17"], cache_dir="det_cache")

params = {**mp.DEFAULTS["CAT"]["MOT17"], "tc_threshold": 0.2, "iou_threshold": 0.15}
for s in seqs["MOT17"]:
    gmc = mp.load_gmc(s, "repos/BoT-SORT/tracker/GMC_files/MOTChallenge")
    rows, secs, n = mp.run_tracker_on_seq("CAT", params, s, dets[s.name], gmc, split="val")
    mp.write_mot(mp.linear_interpolation(rows), f"trk_val/CAT/data/{s.name}.txt")
```

Then score the tracker outputs with `mp.evaluate(gt_root, trackers_root, ["CAT"], seq_info, benchmark="MOT17")`.

### Regenerate the figures

```bash
python scripts/make_figures.py      # writes assets/*.png from results/*.csv
```

## Repository structure

```
ShawafObjectTracking/
├── mot_pipeline.py                 # detection cache, CMC, tracker adapters, post-processing, TrackEval wrapper
├── notebooks/trackingall.ipynb     # end-to-end Kaggle notebook
├── shawaf_hybrid/                 # ShawafHybrid tracker: code, notebook, design notes, tests, results
├── shawaf_hybrid_reid/            # ShawafHybrid + ReID: code, notebooks (Version 2, Version 4), tests, results
├── configs/tuned_thresholds.json   # thresholds selected on the first half
├── results/
│   ├── mot_val_half.csv            # combined metrics (default / tuned / tuned+interp)
│   ├── mot_val_half_per_sequence.csv
│   ├── tuning_first_half.md        # tuning summary
│   └── latency/                    # detector, tracker and end-to-end timings (T4)
├── assets/                         # figures and demo GIFs/videos used in this README
├── scripts/make_figures.py
└── requirements.txt
```

## Limitations

- The evaluation uses the MOT train half-split, not the official test server, so the numbers are not directly comparable to leaderboard entries.
- ReID is disabled in every tracker of the main comparison, so it is purely motion- and IoU-based; ReID is used only in [`shawaf_hybrid_reid/`](shawaf_hybrid_reid).
- CMC uses CPU sparse optical flow (~22 to 27 ms per frame), which is the main end-to-end bottleneck. A GPU or pre-computed CMC removes most of that cost.
- Latency was measured on a Kaggle T4 at batch 1. Other hardware will differ.

## Acknowledgements

This project builds directly on the official code of:

- [ByteTrack](https://github.com/ifzhang/ByteTrack): Zhang et al., ECCV 2022
- [BoT-SORT](https://github.com/NirAharon/BoT-SORT): Aharon et al., 2022
- [TrackTrack](https://github.com/kamkyu94/TrackTrack): Shim et al., CVPR 2025
- [CAT](https://github.com/vukasin-stanojevic/CAT): Stanojević et al.
- [TrackEval](https://github.com/JonathonLuiten/TrackEval): Luiten et al., HOTA metric (IJCV 2021)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [MOTChallenge](https://motchallenge.net/) for MOT17 and MOT20

Please cite the original works if you use the corresponding trackers or metrics.

```bibtex
@inproceedings{zhang2022bytetrack,
  title     = {ByteTrack: Multi-Object Tracking by Associating Every Detection Box},
  author    = {Zhang, Yifu and Sun, Peize and Jiang, Yi and Yu, Dongdong and Weng, Fucheng and Yuan, Zehuan and Luo, Ping and Liu, Wenyu and Wang, Xinggang},
  booktitle = {ECCV},
  year      = {2022}
}
@article{aharon2022botsort,
  title   = {BoT-SORT: Robust Associations Multi-Pedestrian Tracking},
  author  = {Aharon, Nir and Orfaig, Roy and Bobrovsky, Ben-Zion},
  journal = {arXiv preprint arXiv:2206.14651},
  year    = {2022}
}
@article{luiten2021hota,
  title   = {HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking},
  author  = {Luiten, Jonathon and Osep, Aljosa and Dendorfer, Patrick and Torr, Philip and Geiger, Andreas and Leal-Taix{\'e}, Laura and Leibe, Bastian},
  journal = {International Journal of Computer Vision},
  year    = {2021}
}
```
