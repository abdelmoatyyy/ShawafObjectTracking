"""FastCMC vs BoT-SORT's sparse optical-flow GMC on a synthetic video with KNOWN camera motion and moving people.
Reports per-frame time and corner error (px) against the true warp.  usage: python tests/test_fastcmc.py"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_tracker import FastCMC, gmc_error_px  # noqa: E402

W, H, N = 1920, 1080, 120
rng = np.random.default_rng(0)
# large textured world
world = cv2.GaussianBlur(rng.integers(0, 255, (2600, 3600)).astype(np.uint8), (0, 0), 3)
world = cv2.addWeighted(world, 0.6, cv2.GaussianBlur(rng.integers(0, 255, (2600, 3600)).astype(np.uint8), (0, 0), 12), 0.8, 0)
for _ in range(400):
    x, y = rng.integers(0, 3500), rng.integers(0, 2500)
    cv2.rectangle(world, (int(x), int(y)), (int(x + rng.integers(10, 80)), int(y + rng.integers(10, 80))), int(rng.integers(0, 255)), -1)

def frame_and_truth():
    """camera: image = A_f @ world + t_f ; true step warp = (A_f, t_f) o (A_{f-1}, t_{f-1})^-1"""
    prev = None
    people = [dict(x=rng.uniform(200, 1700), y=rng.uniform(300, 1000), vx=rng.normal(0, 4), h=rng.uniform(120, 380))
              for _ in range(60)]
    for f in range(N):
        ang = 0.004 * np.sin(f / 15)
        s = 1 + 0.01 * np.sin(f / 25)
        A = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        t = np.array([-600 - 3 * f - 40 * np.sin(f / 10), -700 + 25 * np.sin(f / 12)])
        M = np.hstack((A, t[:, None]))
        img = cv2.warpAffine(world, M, (W, H), flags=cv2.INTER_LINEAR)
        boxes = []
        for p in people:  # people move independently of the camera (should be ignored by CMC)
            p['x'] += p['vx']
            x1, y1 = int(p['x']), int(p['y'] - p['h'])
            cv2.rectangle(img, (x1, y1), (x1 + int(0.4 * p['h']), int(p['y'])), int(rng.integers(0, 255)), -1)
            boxes.append([x1, y1, x1 + 0.4 * p['h'], p['y'], 0.9])
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if prev is None:
            step = np.eye(2, 3)
        else:
            Ap, tp = prev
            Ainv = np.linalg.inv(Ap)
            step = np.hstack((A @ Ainv, (t - A @ Ainv @ tp)[:, None]))
        prev = (A, t)
        yield img, step, np.array(boxes)

def botsort_sparse(downscale=2):
    """BoT-SORT GMC 'sparseOptFlow' (as in mot_pipeline.compute_gmc / the latency cell)."""
    state = {'prev': None, 'pts': None}
    def apply(img, boxes=None):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (g.shape[1] // downscale, g.shape[0] // downscale))
        pts = cv2.goodFeaturesToTrack(g, maxCorners=1000, qualityLevel=0.01, minDistance=1, blockSize=3)
        Hm = np.eye(2, 3)
        if state['prev'] is not None and state['pts'] is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(state['prev'], g, state['pts'], None)
            good = st.ravel() == 1
            if good.sum() > 4:
                M, _ = cv2.estimateAffinePartial2D(state['pts'][good], nxt[good], method=cv2.RANSAC)
                if M is not None:
                    M[:, 2] *= downscale; Hm = M
        state['prev'], state['pts'] = g, pts
        return Hm
    return apply

frames = list(frame_and_truth())
truth = np.stack([s for _, s, _ in frames])
for name, mk in [('BoT-SORT sparse flow (1/2 res, 1000 corners/frame)', lambda: botsort_sparse()),
                 ('FastCMC (1/4 res, tracked corners, people masked)', lambda: FastCMC().apply),
                 ('FastCMC without people mask', lambda: (lambda c: (lambda im, b=None: c.apply(im, None)))(FastCMC()))]:
    fn = mk(); est, ms = [], []
    for img, _, boxes in frames:
        t0 = time.perf_counter(); est.append(fn(img, boxes)); ms.append((time.perf_counter() - t0) * 1000)
    err = gmc_error_px(truth[1:], np.stack(est)[1:], W, H)
    print(f'{name:52s} time {np.mean(ms[5:]):6.2f} ms/frame | corner error mean {err.mean():5.2f} px, '
          f'p95 {np.percentile(err, 95):5.2f} px, max {err.max():6.2f} px')
