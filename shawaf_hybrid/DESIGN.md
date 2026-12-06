# ShawafHybrid: design notes

Goal: better tracking than the best tracker in TrackingAll (CAT) on MOT17/MOT20, and a faster, lighter pipeline,
under the same rules as the rest of the repo: one shared detector, no ReID, tune on the first half, report on the
second half.

## 1. How each tracker is built

All four are tracking-by-detection: a Kalman filter predicts every track, predicted boxes are matched to the new
detections, matched tracks are updated, leftovers start or end tracks. They differ in every one of those steps.

| Step | ByteTrack | BoT-SORT (no ReID) | TrackTrack (no ReID) | CAT |
|---|---|---|---|---|
| Kalman state | cx, cy, **aspect**, h + velocities; noise relative to h | cx, cy, **w, h** + velocities | cx, cy, w, h; measurement noise × (1 − score) (NSA) | cx, cy, w, h, diagonal form; **adaptive Q/R** learned online; noise × (1 + crowding) and R × (1 − score + crowding) (CAKF) |
| Camera motion | none | warp applied to mean **and covariance** (incl. velocity) | warp applied to mean and covariance | warp applied to the **box position only** |
| Detection groups | high (> thr) / low (0.1 to thr) | same as ByteTrack | high / low / "deleted" (kept by NMS 0.95, removed by NMS 0.8) | one group: every box ≥ 0.1 |
| Similarity | IoU (× score on MOT17) | IoU (× score on MOT17), proximity mask | height-modulated IoU + 0.1 × confidence-projection + 0.05 × corner-velocity angle; + penalty for low/deleted boxes | EIoU (boxes grown by the track's own uncertainty) + score × track-confidence × EIoU + Mahalanobis-softmax |
| Assignment | Hungarian, high boxes; then Hungarian, low boxes vs still-tracked tracks | same two rounds | iterative mutual-best matching with a decreasing threshold (no Hungarian) | **one** Hungarian pass, then a gate that is stricter for low-score boxes (DCBA) |
| New tracks | score > thr + 0.1; confirmed after a 2nd frame | score > new_track_thresh | track-aware NMS (no overlap with live tracks), score > init_thr, tentative for 3 frames | score ≥ tc + (overlap with tracks + overlap with other boxes)/2 (CATC) |
| Track memory | 30 frames | 30 frames | 2 s | **75 frames**; earlier if the centre leaves the image |
| What is output | matched tracks | matched tracks | matched tracks | tracks whose KF confidence ≥ 0.25 × (frames missed + 1), so briefly **coasting** tracks are output too |
| Cost per frame (T4 run, MOT20-05) | 27.2 ms | 30.0 ms | 121.6 ms (Python loops) | 18.9 ms |

## 2. What your own runs say (second half, TrackingAll and Hybrid v2)

* **CAT has the best association.** AssA 72.06 (MOT17) / 71.34 (MOT20), at least 1 point ahead of the others, with the
  same detections. HOTA = sqrt(DetA × AssA), and DetA is nearly the same for everyone, so association is where the
  wins are.
* **BoT-SORT has the best detection side on MOT17** (DetA 62.59, fewest FP) and **beats CAT on MOT17-05 and MOT17-13**
  (moving camera) per sequence. Its main difference there is camera motion applied to velocity and covariance, not
  only to position.
* **TrackTrack is never best** and its association step is 2.5-6× slower than CAT's. But a few of its parts are cheap and target crowds.
* **Hybrid v2 ablation** (your PDF): a second low-score round (-0.24 / 0.00), skipping faint boxes that overlap a
  confident one (-0.29 / 0.00), OC-SORT velocity re-estimation (-0.14 / -1.08) and OC-SORT direction term
  (-0.27 / -0.50) all **hurt** CAT. Adding new association rounds or direction cues to CAT does not pay; the
  remaining room is in the similarity, the camera-motion model and what gets output.

## 3. Decision: what is merged, and why

**Core: all of CAT, unchanged.** Its parts depend on each other (EIoU, track confidence and the Mahalanobis term all
come from the same adaptive covariance), and it already wins association. Splitting it up throws that away.
With every option off the hybrid reproduces the official CAT output frame for frame (`tests/test_equivalence.py`).

**Added as switchable parts** (each is cheap, targets a weakness seen above, and is kept only if it raises
first-half HOTA):

| Part | From | Why it can help CAT | Cost |
|---|---|---|---|
| `hmiou`: IoU × vertical-overlap factor | TrackTrack | In dense crowds people at different depths overlap sideways but not over their full height; this lowers similarity between a track and the person standing in front of it. Targets CAT's weakest sequences (MOT20-02, MOT17-02). Tried with lower IoU gates, since it lowers every similarity. | one M×N array |
| `conf_cost`: abs(projected track score − box score) | TrackTrack | When two people cross, the occluded one's score drops while the occluder's stays high; the score trend separates them. | one M×N array |
| `recover_del`: second chance on boxes the 0.7 NMS removed | TrackTrack | In crowds NMS deletes real people standing close together; a track that was matched last frame can pick up its box instead of coasting. Only tracks missed this frame, high IoU, no new tracks from these boxes. | one extra NMS |
| `cmc_full`: camera motion applied to velocity and covariance | BoT-SORT / TrackTrack | BoT-SORT beats CAT on the moving-camera sequences; CAT moves the box but leaves the velocity in the old camera frame. | negligible |
| `gate_first`: gate before the Hungarian step | ByteTrack / BoT-SORT | CAT assigns first and gates after, so a pair that fails the gate can block a valid pair. | none |
| `out_gate`: CAT's output-confidence factor | CAT | Controls how long coasting boxes are output (FP vs FN trade). It was never tuned in TrackingAll, and Hybrid v2's higher DetA suggests the trade matters. | none |

**Not merged, and why:**

* ByteTrack/BoT-SORT **two-round low-score association**: CAT already uses low boxes in its single pass (stricter
  gate), and your v2 measured -0.24 for adding a low-score round.
* TrackTrack **iterative mutual-best assignment**: slower than Hungarian and not better; it is a big part of
  TrackTrack's 121 ms on MOT20-05.
* TrackTrack **track-aware initialization** and the **angle term**: CATC already blocks births next to live tracks,
  and v2's "skip faint boxes" rule (same idea) and OC-SORT direction term (same idea as the angle cost) both hurt.
* TrackTrack **NSA Kalman filter**: CAKF already scales measurement noise by (1 − score + crowding), a superset.
* **OC-SORT** pieces: measured negative in v2.
* **ReID**: out of scope by the brief (motion only).

**Selection rule.** On the first half only: start from CAT's tuned thresholds, then greedy forward selection. Each
round tries every remaining part on top of the current configuration and keeps the best one only if it adds
at least 0.10 HOTA (`ACCEPT_BAR`). Round 1 is the single-part ablation table. So on the first half the hybrid is CAT
or better by construction; the second half is the honest test.

## 4. Speed and weight

* **Tracker:** all tracks live in a handful of NumPy arrays (`X, P, PXV, Q, R, ids, tsu`), no per-track Python
  objects, no per-frame format conversions. Same maths as CAT. Measured here (CPU, synthetic scenes):
  2.1× (dense, ~180 boxes/frame) to 3.2× (light) faster than the official CAT code.
* **FastCMC:** BoT-SORT's GMC re-detects 1000 corners on a half-size frame every frame. FastCMC tracks corners from
  frame to frame at quarter size, re-detects only when too few survive, and masks out person boxes so walking people
  do not pull the estimate. On a synthetic video with known camera motion and 60 moving people:
  5.4 ms vs 17.3 ms per frame, mean corner error 0.32 px vs 0.73 px. **Real accuracy has to be checked on MOT**
  (notebook section 9b compares it with the GMC files and re-runs TrackEval with it).
* **Lighter:** the tracker needs only NumPy and SciPy (`lap` if installed). No torch, no Cython, no per-video GMC
  files for live use.
* **Robustness:** official CAT crashes on a frame with no detections after filtering
  (`max` of an empty array); the hybrid coasts through it.

## 5. What was verified here, and what only Kaggle can tell

Verified in this repo (`tests/`):

* `test_equivalence.py`: hybrid with all options off = official CAT on 5 synthetic sequences (MOT17- and MOT20-like,
  with and without camera motion): identical IDs on every row, boxes within 0.0006 px.
* `bench_speed.py`: tracker latency vs CAT.
* `synthetic_ablation.py`: every option runs through `mot_pipeline` and TrackEval without errors and changes results
  in a plausible direction. Synthetic HOTA is **not** evidence that an option helps on MOT.
* `test_selection.py`: the first-half selection code path.
* `test_fastcmc.py`: FastCMC speed and accuracy against known camera motion.

Only a Kaggle run of `notebooks/trackinghybrid.ipynb` can show whether the selected parts beat CAT on the second
half, how FastCMC changes HOTA, and the real T4 latency. That run is done (Kaggle, T4 ×2): see [`README.md`](README.md)
and [`results/`](results).

## 6. Running it

* Kaggle: open `notebooks/trackinghybrid.ipynb` with GPU T4 ×2, attach MOT17, MOT20 and `model.pt`, Run All.
  New outputs: `hybrid_selection_first_half.csv` (single-part ablation and selection log), `best_params.json`,
  `fastcmc_vs_gmc_files.csv`, `live_fastcmc_val_half.csv`, plus the usual results and latency tables with a
  Hybrid row.
* Local tests: `python tests/test_equivalence.py <repos> <pkgs>` where `<repos>` holds the ByteTrack, BoT-SORT,
  TrackTrack, CAT (and TrackEval) clones.
* Python: `mp.ADAPTERS['Hybrid']` works like the other adapters; `hybrid_tracker.HybridTracker` can be used on its own
  (`update(dets_xyxys, H) -> [id, x1, y1, w, h, conf]`).
