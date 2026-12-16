"""Synthetic MOT-like sequences for correctness and speed tests (not a substitute for MOT17/MOT20 results).

People walk on the ground plane with smooth random velocities; perspective makes far people small; a moving
camera (pan + slight rotation/zoom) warps everything; detections miss occluded people, jitter, duplicate
(so NMS matters) and include false positives. Returns detections, per-frame warps and GT in MOT format.
"""
import os
import numpy as np


def make_sequence(n_frames=400, n_people=60, W=1920, H=1080, cam_motion=True, seed=0, fp_rate=3.0, keep_nonempty=True,
                  return_ids=False):
    """return_ids=True also returns {frame: (N,) ids of the detections (0 = false positive)} and occlusion."""
    rng = np.random.default_rng(seed)
    # world tracks: (start, end, x0, y0, vx, vy, scale)
    people = []
    for pid in range(1, n_people + 1):
        start = int(rng.integers(0, n_frames * 0.7))
        length = int(rng.integers(60, n_frames))
        y = rng.uniform(0.35, 0.98) * H                     # foot point
        x = rng.uniform(-0.1, 1.1) * W
        v = rng.normal(0, 1.6, 2) * np.array([1.0, 0.35])
        people.append(dict(id=pid, start=start, end=min(n_frames, start + length), x=x, y=y, v=v))

    A = np.eye(2); t = np.zeros(2)                          # camera: image = A @ world + t
    warps = np.tile(np.eye(2, 3), (n_frames, 1, 1))
    dets, gt, det_ids, det_occ = {}, [], {}, {}
    for f in range(1, n_frames + 1):
        if cam_motion and f > 1:
            ang = 0.0008 * np.sin(f / 50.0)
            s = 1 + 0.0015 * np.sin(f / 80.0)
            R = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            tr = np.array([2.5 * np.sin(f / 40.0), 0.8 * np.cos(f / 60.0)])
            # step warp: p_f = R p_{f-1} + tr (about the image centre)
            c = np.array([W / 2, H / 2])
            M = np.hstack((R, (tr + c - R @ c)[:, None]))
            warps[f - 1] = M
            A, t = R @ A, R @ t + (tr + c - R @ c)
        boxes = []
        for p in people:
            if not (p['start'] < f <= p['end']):
                continue
            p['v'] = 0.97 * p['v'] + rng.normal(0, 0.12, 2) * np.array([1.0, 0.35])
            p['x'] += p['v'][0]; p['y'] = np.clip(p['y'] + p['v'][1], 0.33 * H, 1.0 * H)
            h = 60 + 380 * (p['y'] / H - 0.3) / 0.7              # perspective: lower = bigger
            w = 0.41 * h
            corners = np.array([[p['x'] - w / 2, p['y'] - h], [p['x'] + w / 2, p['y']]])
            img = corners @ A.T + t
            x1, y1 = img[0]; x2, y2 = img[1]
            if x2 < 0 or x1 > W or y2 < 0 or y1 > H:
                continue
            boxes.append((p['id'], x1, y1, x2, y2))
        boxes = np.array(boxes).reshape(-1, 5)
        # occlusion: fraction of a box covered by boxes whose feet are lower (closer to the camera)
        occ = np.zeros(len(boxes))
        for i in range(len(boxes)):
            for j in range(len(boxes)):
                if i == j or boxes[j, 4] <= boxes[i, 4]:
                    continue
                iw = max(0, min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1]))
                ih = max(0, min(boxes[i, 4], boxes[j, 4]) - max(boxes[i, 2], boxes[j, 2]))
                occ[i] = max(occ[i], iw * ih / ((boxes[i, 3] - boxes[i, 1]) * (boxes[i, 4] - boxes[i, 2])))
        out, oid, oocc = [], [], []
        for (pid, x1, y1, x2, y2), o in zip(boxes, occ):
            gx1, gy1, gx2, gy2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            gt.append([f, int(pid), gx1, gy1, gx2 - gx1, gy2 - gy1, 1, 1, max(0.0, 1 - o)])
            if rng.random() < 0.05 + 0.85 * o ** 2:
                continue                                       # missed detection
            h = y2 - y1
            n = rng.normal(0, 0.03 * h, 4)
            sc = float(np.clip(rng.beta(8, 2) * (1 - 0.7 * o) + rng.normal(0, 0.05), 0.06, 0.99))
            out.append([x1 + n[0], y1 + n[1], x2 + n[2], y2 + n[3], sc]); oid.append(int(pid)); oocc.append(o)
            if rng.random() < 0.3:                             # duplicate box for NMS
                n2 = rng.normal(0, 0.06 * h, 4)
                out.append([x1 + n2[0], y1 + n2[1], x2 + n2[2], y2 + n2[3], sc * rng.uniform(0.3, 0.9)]); oid.append(int(pid)); oocc.append(o)
        for _ in range(rng.poisson(fp_rate)):                  # false positives
            h = rng.uniform(60, 300); x = rng.uniform(0, W); y = rng.uniform(0.3 * H, H)
            out.append([x, y - h, x + 0.4 * h, y, float(rng.uniform(0.06, 0.55))]); oid.append(0); oocc.append(0.0)
        if keep_nonempty and (not out or max(o[4] for o in out) < 0.12):  # CAT crashes on frames without detections
            out.append([10, 10, 40, 80, 0.12]); oid.append(0); oocc.append(0.0)
        dets[f] = np.array(out, np.float32)
        det_ids[f] = np.array(oid, int); det_occ[f] = np.array(oocc)
    if return_ids:
        return dets, warps, np.array(gt), det_ids, det_occ
    return dets, warps, np.array(gt)


def write_gt(gt, n_frames, W, H, root, name):
    d = os.path.join(root, name)
    os.makedirs(os.path.join(d, 'gt'), exist_ok=True)
    with open(os.path.join(d, 'gt', 'gt.txt'), 'w') as f:
        for r in gt:
            f.write(f'{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},1,1,{r[8]:.4f}\n')
    with open(os.path.join(d, 'seqinfo.ini'), 'w') as f:
        f.write(f'[Sequence]\nname={name}\nimDir=img1\nframeRate=30\nseqLength={n_frames}\n'
                f'imWidth={W}\nimHeight={H}\nimExt=.jpg\n')
