"""Tracker-only latency (pre-NMS'd detections, so only the association step is timed), CAT vs Hybrid,
on synthetic scenes from light to MOT20-05-like density.  usage: python tests/bench_speed.py <repos> <pkgs>"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import mot_pipeline as mp  # noqa: E402
from synth import make_sequence  # noqa: E402

repos, pkgs = sys.argv[1], sys.argv[2]
mp.ensure_lap(pkgs); mp.build_trackers(repos, pkgs)

rows = []
for label, ds, npeople in [('light (MOT17-13-like)', 'MOT17', 40), ('medium (MOT17-04-like)', 'MOT17', 150),
                           ('dense (MOT20-05-like)', 'MOT20', 900)]:
    n = 200
    dets, warps, _ = make_sequence(n_frames=n, n_people=npeople, cam_motion=True, seed=7)
    seq = mp.Seq('SYN', ds, '', n, 1920, 1080, 30)
    pre = {f: mp._prep(d, 0.1, 0.7) for f, d in dets.items()}
    boxes = np.mean([len(v) for v in pre.values()])
    res = {}
    for name in ('CAT', 'Hybrid', 'Hybrid+all'):
        p = dict(mp.DEFAULTS['CAT' if name == 'CAT' else 'Hybrid'][ds])
        if name == 'Hybrid+all':
            p.update(hmiou=True, conf_cost=0.1, cmc_full=True, gate_first=True)
        ad = mp.ADAPTERS['CAT' if name == 'CAT' else 'Hybrid'](ds, **p); ad.start(seq)
        ad.p['nms'] = 1.0  # already NMS'd
        lat = []
        for f in range(1, n + 1):
            H = np.eye(2, 3) if f == 1 else warps[f - 1]
            t0 = time.perf_counter(); ad.step(pre[f], H); lat.append((time.perf_counter() - t0) * 1000)
        res[name] = np.mean(lat[20:])
    rows.append((label, boxes, res))
    print(f'{label:24s} boxes/frame={boxes:6.1f} | CAT {res["CAT"]:6.2f} ms | Hybrid {res["Hybrid"]:6.2f} ms '
          f'({res["CAT"] / res["Hybrid"]:.1f}x) | Hybrid + all options {res["Hybrid+all"]:6.2f} ms')
