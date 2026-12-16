# ShawafHybrid + ReID

**ShawafHybrid with an appearance (ReID) model added, to cut ID switches.** It runs on the same detector,
detections, camera motion and half-split protocol as [`../shawaf_hybrid`](../shawaf_hybrid) and the four-tracker
benchmark in the [main README](../README.md), so every number below can be compared row for row.

- **ReID model:** the ReID team's OSNet-AIN x1.0 (FastReID checkpoint, GeM pooling, BN neck, 512-d features) from the
  [`reid-loss-study-live`](https://huggingface.co/buckets/reid-research-hub/reid-loss-study-live) bucket:
  `03_backbones_R0/OSNet_R0/seed2/model_best.pth` (85 MB, validation score 85.65, sha256 `ab5dc77a…c5cd2`).
  It is loaded strictly (every tensor matched by name, nothing missing or extra).
- **Appearance only where motion is in doubt.** Features are computed only for detections whose motion match is
  ambiguous (`lazy`), and a track's appearance is refreshed every 3 frames. That is 0.16 features per detection on
  MOT17 and 0.48 on MOT20.
- **Every part is chosen on the first half**, aimed at ID switches: a part is kept if it cuts IDSW by at least 3% without
  losing more than 0.05 HOTA or 0.1 IDF1. The second half is used only for the final numbers.
- **All parts off = bit-identical to motion-only ShawafHybrid** ([`tests/test_reid_synthetic.py`](tests/test_reid_synthetic.py)).

## Results (second half, online, no interpolation)

Kaggle run on GPU T4 ×2 (notebook Version 2); TrackEval on the second half of the MOT17 (7) and MOT20 (4) training
sequences. **Bold** marks the better value.

| Val-half | HOTA ↑ | AssA ↑ | MOTA ↑ | IDF1 ↑ | IDSW ↓ | ID switches cut |
|---|---:|---:|---:|---:|---:|---:|
| MOT17 · ShawafHybrid (motion only) | 66.86 | 72.13 | 67.51 | 77.93 | 171 | |
| MOT17 · **ShawafHybrid + ReID** | **66.97** | **72.40** | **67.60** | **78.33** | **151** | **−12%** |
| MOT20 · ShawafHybrid (motion only) | 72.24 | 71.34 | 87.66 | 86.46 | 915 | |
| MOT20 · **ShawafHybrid + ReID** | **73.03** | **72.70** | **87.73** | **87.47** | **797** | **−13%** |

Offline (with linear interpolation, gaps up to 20 frames), plus offline tracklet stitching by appearance:

| Val-half, offline | HOTA ↑ | AssA ↑ | IDF1 ↑ | IDSW ↓ |
|---|---:|---:|---:|---:|
| MOT17 · motion only | 67.57 | 72.56 | 78.52 | 149 |
| MOT17 · **+ ReID** | **67.66** | **72.79** | **78.88** | **126** |
| MOT17 · + ReID + stitch | 67.58 | 72.63 | 78.71 | 126 |
| MOT20 · motion only | 72.44 | 71.49 | 86.56 | 821 |
| MOT20 · + ReID | 73.26 | 72.88 | 87.58 | 736 |
| MOT20 · **+ ReID + stitch** | **73.36** | **73.10** | **87.91** | **722** |

Live camera motion (FastCMC instead of the GMC files): MOT17 IDSW 167 → 151 (HOTA 67.05 → 67.10), MOT20 IDSW
926 → 782 (HOTA 72.19 → 72.95). The ReID gain holds with the live pipeline.

Every row, with DetA, FP, FN, Frag and the feature counts: [`results/results_val_half_reid_v2.csv`](results/results_val_half_reid_v2.csv).

### What was selected (first half)

| | MOT17 | MOT20 |
|---|---|---|
| Appearance in ambiguous matches (`app_center`) | 0.49 | 0.47, weight 0.4 |
| Relink lost tracks by appearance (`relink`) | on, similarity ≥ 0.49 | off (no gain) |
| Hard appearance veto | rejected (more IDSW) | rejected (more IDSW) |
| Feature schedule (`emb_every`, `ambig_margin`) | 3, 0.15 | 3, 0.08 |
| Offline stitch (similarity, max gap) | 0.75, 30 frames | 0.693, 90 frames |

The thresholds come from the calibration below, not from hand-tuning: 0.49 and 0.47 are the equal-error points
of same-person vs different-person similarity on first-half ground truth.
Full log: [`results/reid_selection_first_half.csv`](results/reid_selection_first_half.csv) and
[`results/stitch_selection_first_half.csv`](results/stitch_selection_first_half.csv). Final settings:
[`configs/best_params_reid.json`](configs/best_params_reid.json).

### Preprocessing check (first-half ground truth)

Same person 5–30 frames apart vs different people. The chosen input is 256×128, RGB, feature after the BN neck.

| | AUC | EER | same-person median | different-person median |
|---|---:|---:|---:|---:|
| MOT17 | 0.999 | 0.9% | 0.825 | 0.198 |
| MOT20 | 0.998 | 1.8% | 0.771 | 0.223 |

All 16 variants (size, colour order, before/after neck): [`results/reid_calibration_first_half.csv`](results/reid_calibration_first_half.csv);
similarity thresholds: [`configs/reid_calibration.json`](configs/reid_calibration.json).

## Speed

Live end to end (detector + NMS + FastCMC + tracker + ReID) on a T4, 200 frames after 20 warm-up, one fresh process
per row.

| Clip | Motion only, 1 GPU | Motion only, 2 GPUs | ReID, Version 2 (as run) | ReID, Version 3/4, 1 GPU | ReID, Version 3/4, 2 GPUs |
|---|---:|---:|---:|---:|---:|
| MOT17-04 | 50.9 FPS | 66.2 FPS | 23.2 FPS | 25.4 FPS | **28.3 FPS** |
| MOT17-13 (moving camera) | 51.7 FPS | 66.7 FPS | 24.1 FPS | 36.2 FPS | **42.1 FPS** |
| MOT20-05 (very crowded) | 31.2 FPS | 52.0 FPS | 2.4 FPS | 5.2 FPS | **5.4 FPS** |

- **Version 3/4 speed-up:** one feature request per frame instead of one per matching step (calls per frame 2.2 → 1.0
  on MOT20), and the ReID network replayed as CUDA graphs. Graphs cut a small batch from about 19 ms to about 5 ms;
  above 32 crops per call both modes reach the same ceiling of about 970 crops/s
  ([`results/latency/reid_eager_vs_graphs_v3.csv`](results/latency/reid_eager_vs_graphs_v3.csv)). Graph and eager
  features agree to cosine 1.00000.
- **Same tracks:** Version 3 gives the same accuracy as Version 2 (MOT17 identical; MOT20 IDSW 797 → 795 online,
  722 → 720 with stitching), see [`results/results_val_half_reid_v3.csv`](results/results_val_half_reid_v3.csv).
- **The limit is MOT20:** about 125 crops per frame need features, so ReID adds about 160 ms per frame. On crowded
  scenes, run motion-only live and use ReID offline, or use a smaller ReID model.
- Version 2 tables: [`results/latency/latency_live_v2.csv`](results/latency/latency_live_v2.csv),
  [`results/latency/reid_throughput_v2.csv`](results/latency/reid_throughput_v2.csv). Version 4:
  [`results/latency/latency_live_v4.csv`](results/latency/latency_live_v4.csv). The "V2 path" rows in the Version 4
  file were re-measured without cuDNN autotuning, so they understate Version 2; use the Version 2 file for that.

## Notebooks

| Notebook | Kaggle version | What it does |
|---|---|---|
| [`notebooks/trackinghybrid_reid_v2.ipynb`](notebooks/trackinghybrid_reid_v2.ipynb) | Version 2 | **Full run:** detection cache, ReID download and check, embedding cache on both GPUs, first-half selection, second-half evaluation (online, offline, stitching, FastCMC), latency, demo videos. All results tables above. |
| [`notebooks/trackinghybrid_reid_v4.ipynb`](notebooks/trackinghybrid_reid_v4.ipynb) | Version 4 | **Fast version:** the Version 3 feature path (one request per frame, CUDA graphs), live latency on 1 and 2 GPUs, one fresh process per configuration. |

Kaggle: [`malakgendy/shawafhybrid-reid-run`](https://www.kaggle.com/code/malakgendy/shawafhybrid-reid-run); both
versions stay in its version history. Version 3 (accuracy check of the fast path) finished its accuracy part; its
latency cell failed and was redone as Version 4.

To run: open on Kaggle with **GPU T4 ×2** and internet on, attach MOT17, MOT20 and the detector `best.pt`, then
**Run All**. The ReID checkpoint is downloaded from the public bucket and checked against its sha256.

## Files

```
shawaf_hybrid_reid/
├── hybrid_tracker.py        # ShawafHybrid + appearance parts (app_w, app_center, relink, lazy, prefetch) and stitch_tracks
├── reid_embedder.py         # checkpoint download, OSNet-AIN rebuild, strict load, ROI-align crops, CUDA graphs, calibration
├── mot_pipeline.py          # pipeline from ../shawaf_hybrid + embedding cache (2 GPUs) and ReID / stitch selection
├── bench_live.py            # one live latency measurement per process
├── notebooks/               # Kaggle Version 2 (full run) and Version 4 (fast version), with outputs
├── configs/                 # selected settings and similarity calibration
├── results/                 # second-half results, selection logs, calibration, latency/
└── tests/                   # synthetic test: equivalence, each part's effect on IDSW, prefetch = same tracks
```

Synthetic test (CPU, no model): `python tests/test_reid_synthetic.py ../shawaf_hybrid`. The appearance parts cut
synthetic ID switches 330 → 139 at higher MOTA, and one request per frame gives identical tracks.

Not in the repo: the demo videos from Version 2 (`MOT17-13` and `MOT20-05`, motion vs ReID side by side) are in the
Kaggle output; download them from there.
