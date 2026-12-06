# ShawafHybrid

**A motion-only multi-object tracker for crowded pedestrian scenes, built on CAT.** It runs on the same detector,
detections, camera motion and half-split protocol as the four-tracker benchmark in the
[main README](../README.md), so the numbers below can be compared row for row.

- **Core = CAT**, re-implemented with all tracks stored in arrays. With every optional part off it reproduces the
  official CAT output frame for frame ([`tests/test_equivalence.py`](tests/test_equivalence.py)) and runs 2 to 3 times
  faster.
- **Optional parts** come from TrackTrack (height-modulated IoU, confidence-projection cost, recovery of NMS-deleted
  boxes), BoT-SORT (camera motion applied to velocity and covariance), ByteTrack/BoT-SORT (gate before assignment) and
  CAT (output confidence gate). A part is switched on only if greedy forward selection on the **first half** finds a
  gain of at least 0.10 HOTA. The second half is never used for selection.
- **FastCMC** is a lighter camera-motion estimator for live use (about 5 ms per frame on CPU, against about 23 ms for
  BoT-SORT's sparse optical flow).
- No ReID. The reasons each part was or was not merged are in [`DESIGN.md`](DESIGN.md).

## Results (second half, tuned, online, no interpolation)

Kaggle run on GPU T4 ×2; TrackEval on the second half of the MOT17 (7) and MOT20 (4) training sequences.
**Bold** marks the best value in each column.

### MOT17 (val-half)

| Tracker | HOTA ↑ | DetA ↑ | AssA ↑ | MOTA ↑ | IDF1 ↑ | IDSW ↓ | Tracker FPS ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ShawafHybrid** | **66.86** | 62.54 | **72.13** | 67.51 | 77.93 | 171 | **506** |
| CAT | 66.70 | 62.34 | 72.06 | 67.06 | **78.06** | 180 | 235 |
| BoT-SORT | 66.37 | **62.59** | 71.02 | **68.31** | 76.78 | **165** | 200 |
| TrackTrack | 64.40 | 61.20 | 68.38 | 66.09 | 74.41 | 198 | 70 |
| ByteTrack | 64.03 | 61.53 | 67.40 | 66.59 | 74.06 | 190 | 199 |

### MOT20 (val-half)

| Tracker | HOTA ↑ | DetA ↑ | AssA ↑ | MOTA ↑ | IDF1 ↑ | IDSW ↓ | Tracker FPS ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ShawafHybrid** | **72.24** | **73.38** | **71.34** | **87.66** | **86.46** | **915** | **136** |
| CAT | 72.24 | 73.38 | 71.34 | 87.66 | 86.46 | 915 | 52 |
| BoT-SORT | 70.53 | 73.31 | 68.11 | 87.53 | 83.56 | 1,309 | 28 |
| TrackTrack | 69.85 | 73.14 | 66.97 | 86.96 | 81.96 | 1,452 | 8 |
| ByteTrack | 69.40 | 72.12 | 67.01 | 86.94 | 83.07 | 1,035 | 31 |

With linear interpolation (gaps of 20 frames or fewer), ShawafHybrid reaches **67.57 HOTA / 68.58 MOTA / 78.52 IDF1 on
MOT17** (CAT: 67.27 / 67.61 / 78.45) and **72.44 HOTA on MOT20** (same as CAT). The full table
(default / tuned / tuned+interp for all five trackers) is [`results/results_val_half.csv`](results/results_val_half.csv).

**Reading the results**

- **MOT17:** selection kept **height-modulated IoU** (IoU threshold 0.15, +0.27 first-half HOTA) and the **gate
  before assignment** (+0.16 on top). On the second half this gives +0.16 HOTA, +0.45 MOTA and 9 fewer ID switches
  than tuned CAT.
- **MOT20:** no part cleared the +0.10 bar on the first half, so ShawafHybrid runs as CAT there: identical tracks,
  2.6× faster.
- **Recovery of NMS-deleted boxes** hurt on both datasets (−1.5 to −2.9 HOTA) and the **confidence-projection cost**
  hurt on MOT20 (−0.5 to −0.6), so neither was used. The full selection log is
  [`results/hybrid_selection_first_half.csv`](results/hybrid_selection_first_half.csv).
- The selected settings for every tracker are in [`configs/best_params.json`](configs/best_params.json).

## Live camera motion: FastCMC

| Dataset | Tracker | CMC | HOTA | AssA | MOTA | IDF1 | IDSW |
|---|---|---|---:|---:|---:|---:|---:|
| MOT17 | ShawafHybrid | GMC files | 66.86 | 72.13 | 67.51 | 77.93 | 171 |
| MOT17 | ShawafHybrid | **FastCMC** | **67.05** | **72.50** | **67.68** | **78.45** | **167** |
| MOT17 | CAT | FastCMC | 66.51 | 71.55 | 67.26 | 77.56 | 170 |
| MOT20 | ShawafHybrid | GMC files | 72.24 | 71.34 | 87.66 | 86.46 | 915 |
| MOT20 | ShawafHybrid | FastCMC | 72.19 | 71.26 | 87.64 | 86.41 | 926 |

FastCMC costs nothing in accuracy (+0.19 HOTA on MOT17, −0.05 on MOT20) at about a quarter of the CPU time. Its mean warp
error against the BoT-SORT GMC files is below 0.7 px on 8 of the 11 sequences; the exceptions are the moving-camera
clips MOT17-05, MOT17-11 and MOT17-13 (1.6 to 3.2 px): [`results/fastcmc_vs_gmc_files.csv`](results/fastcmc_vs_gmc_files.csv),
[`results/live_fastcmc_val_half.csv`](results/live_fastcmc_val_half.csv).

## Speed (NVIDIA T4, batch 1)

Tracker update time per frame on CPU, NMS included (mean ms):

| Component | MOT17-04 | MOT17-13 | MOT20-05 |
|---|---:|---:|---:|
| CMC: BoT-SORT sparse flow | 21.80 | 26.92 | 23.21 |
| CMC: FastCMC | **5.09** | **5.74** | **6.43** |
| ByteTrack | 5.86 | 1.99 | 28.21 |
| TrackTrack | 18.27 | 5.04 | 118.05 |
| CAT | 3.68 | 2.11 | 19.04 |
| BoT-SORT | 6.36 | 2.23 | 30.07 |
| **ShawafHybrid** | **1.75** | **1.12** | **10.58** |

End-to-end FPS (YOLO FP16 + CMC + tracker, run one after the other):

| Pipeline | MOT17-04 | MOT17-13 | MOT20-05 |
|---|---:|---:|---:|
| ByteTrack (no CMC) | 50.6 | **64.0** | 23.7 |
| CAT + BoT-SORT CMC | 25.4 | 23.4 | 17.8 |
| CAT + FastCMC | 44.1 | 46.6 | 25.4 |
| ShawafHybrid + BoT-SORT CMC | 26.7 | 24.0 | 21.0 |
| **ShawafHybrid + FastCMC** | **48.2** | 48.8 | **32.3** |

In the crowded MOT20-05 scene ShawafHybrid + FastCMC is the fastest pipeline (32 FPS, or about 41 FPS if detection
and tracking overlap). On MOT17 it is the fastest pipeline with camera-motion compensation, at about twice the speed of
CAT or BoT-SORT with BoT-SORT's CMC. Raw timings,
including p50/p95 and FP16 vs FP32, are in [`results/latency/`](results/latency).

## Run it

**Kaggle (recommended).** Open [`notebooks/trackinghybrid.ipynb`](notebooks/trackinghybrid.ipynb) with **GPU T4 ×2**
and internet on, attach MOT17, MOT20 and your `model.pt`, then **Save Version → Save & Run All (Commit)** so the run
does not depend on the browser. The notebook writes `mot_pipeline.py` and `hybrid_tracker.py` itself, detects on
both GPUs in parallel, tunes, selects the Hybrid parts, evaluates, renders the demo videos and benchmarks latency.
The reference run took about 90 minutes.

**Python.**

```python
import sys
sys.path.insert(0, "shawaf_hybrid")
import mot_pipeline as mp, hybrid_tracker

# 1) as a pipeline adapter, exactly like the other trackers (NMS and min_conf applied for you)
params = {**mp.DEFAULTS["Hybrid"]["MOT17"], "tc_threshold": 0.2, "iou_threshold": 0.15,
          "hmiou": True, "gate_first": True}          # the MOT17 selection, see configs/best_params.json
rows, secs, n = mp.run_tracker_on_seq("Hybrid", params, seq, dets[seq.name], gmc, split="val")

# 2) on its own, for live video (apply your own NMS to the detections first)
trk = hybrid_tracker.HybridTracker(img_w=1920, img_h=1080, **params)
cmc = hybrid_tracker.FastCMC()
for frame, dets in stream:                            # dets: (N, 5) array of x1, y1, x2, y2, score
    H = cmc.apply(frame, dets[:, :4])                 # 2x3 warp, previous frame -> current frame
    tracks = trk.update(dets, H)                      # (M, 6): id, x1, y1, w, h, score
```

**Tests.**

```bash
cd shawaf_hybrid
python tests/test_fastcmc.py                               # FastCMC speed and accuracy, no downloads
python tests/test_equivalence.py <repos> <pkgs>            # Hybrid with all parts off == official CAT
python tests/test_selection.py <repos> <pkgs> <workdir>    # first-half selection code path
python tests/bench_speed.py <repos> <pkgs>                 # tracker latency vs CAT
```

`<repos>` holds the ByteTrack, BoT-SORT, TrackTrack, CAT and TrackEval clones (see the main
[Installation](../README.md#installation) section).

## Folder contents

```
shawaf_hybrid/
├── hybrid_tracker.py              # ShawafHybrid tracker + FastCMC
├── mot_pipeline.py                # main pipeline + Hybrid adapter and first-half part selection
├── DESIGN.md                      # how the four trackers work, what the hybrid merges, and why
├── notebooks/trackinghybrid.ipynb # end-to-end Kaggle notebook (5 trackers)
├── configs/best_params.json       # tuned thresholds and selected Hybrid parts
├── results/
│   ├── results_val_half.csv             # default / tuned / tuned+interp, all 5 trackers
│   ├── hybrid_selection_first_half.csv  # single-part ablation and greedy selection log
│   ├── fastcmc_vs_gmc_files.csv         # FastCMC warp error vs BoT-SORT GMC files
│   ├── live_fastcmc_val_half.csv        # HOTA with FastCMC vs GMC files
│   └── latency/                         # detector, tracker and end-to-end timings (T4)
└── tests/                         # equivalence with CAT, speed, synthetic ablation, selection, FastCMC
```
