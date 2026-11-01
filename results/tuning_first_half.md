# Threshold tuning (first half of each train sequence)

Selected by HOTA; the paper default is always part of the grid (12–13 configurations per tracker).

| Dataset | Tracker | Default HOTA | Best HOTA | Selected thresholds |
|---|---|---|---|---|
| MOT17 | ByteTrack | 64.52 | 64.66 | track 0.5, match 0.9 |
| MOT17 | TrackTrack | 65.92 | 66.00 | det 0.5 / init 0.6, match 0.65 |
| MOT17 | CAT | 67.09 | 67.32 | track creation 0.2, IoU 0.15 |
| MOT17 | BoT-SORT | 66.26 | 66.72 | high 0.5 / new 0.6, match 0.8 |
| MOT20 | ByteTrack | 71.57 | 71.57 | default kept: track 0.6, match 0.7 |
| MOT20 | TrackTrack | 71.46 | 71.82 | det 0.6 / init 0.6, match 0.55 |
| MOT20 | CAT | 73.42 | 74.16 | track creation 0.3, IoU 0.3 |
| MOT20 | BoT-SORT | 72.61 | 72.74 | high 0.5 / new 0.6, match 0.7 |
