"""Checks the appearance (ReID) parts of ShawafHybrid without a GPU or the real model.

1. Equivalence: with every appearance part off, the new tracker gives exactly the motion-only output
   (compared with a reference copy of hybrid_tracker.py, if given as argv[1]).
2. Wiring: synthetic people get synthetic appearance features (same person ~0.75 cosine, different ~0.3,
   occluded views mixed with another person); each part must cut ID switches without losing MOTA.
Synthetic numbers say whether a part works as designed, NOT how much it helps on MOT17/MOT20.
usage: python tests/test_reid_synthetic.py [reference_hybrid_tracker_dir]"""
import importlib.util
import os
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import hybrid_tracker as ht  # noqa: E402
from mot_pipeline import nms_np  # noqa: E402
from synth import make_sequence  # noqa: E402

D = 128


def synthetic_features(det_ids, det_occ, n_people, seed):
    rng = np.random.default_rng(seed)
    common = rng.normal(size=D)
    P = 0.65 * common / np.linalg.norm(common) + rng.normal(size=(n_people + 1, D)) / np.sqrt(D)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    feats = {}
    for f, ids in det_ids.items():
        F = np.empty((len(ids), D), np.float32)
        for k, (i, o) in enumerate(zip(ids, det_occ[f])):
            if i == 0:
                v = rng.normal(size=D)
            else:
                other = P[rng.integers(1, n_people + 1)]
                v = P[i] + rng.normal(size=D) * 0.045 + 1.6 * o * other     # occluded views look like the occluder
            F[k] = v / np.linalg.norm(v)
        feats[f] = F
    return feats


def prep(d, f_raw, min_conf=0.1, nms=0.7):
    keep = d[:, 4] >= min_conf
    d2, f2 = d[keep], f_raw[keep]
    if not len(d2):
        return d2, f2
    out = nms_np(np.column_stack([d2, np.arange(len(d2))]), nms)          # extra column carries the row index
    idx = out[:, 5].astype(int)
    return d2[idx], f2[idx]


def run(tracker_mod, params, dets, feats, warps, n, W=1920, H=1080, stitch=None):
    tracker_mod.HybridTracker.reset_ids()
    t = tracker_mod.HybridTracker(W, H, **params)
    rows, tsec = [], 0.0
    for f in range(1, n + 1):
        d, fe = prep(dets[f], feats[f])
        t0 = time.perf_counter()
        Hf = warps[f - 1] if f > 1 else None
        r = t.update(d, Hf, None, fe) if params.get('reid') else t.update(d, Hf)
        tsec += time.perf_counter() - t0
        if len(r):
            rows.append(np.column_stack([np.full(len(r), f), r]))
    rows = np.vstack(rows) if rows else np.zeros((0, 7))
    links = 0
    if stitch:
        rows, links = ht.stitch_tracks(rows, t.gallery, **stitch)
    return rows, t, tsec, links


def clear_mot(gt, rows, iou_thr=0.5, min_vis=0.0):
    """CLEAR MOT (MOTA, IDSW) with the usual 'keep last frame's correspondences' rule."""
    idsw = fp = fn = tp = 0
    last = {}                                                                # gt id -> tracker id
    frames = np.unique(gt[:, 0]).astype(int)
    for f in frames:
        g = gt[(gt[:, 0] == f) & (gt[:, 8] >= min_vis)]
        r = rows[rows[:, 0] == f]
        if not len(g):
            fp += len(r); continue
        if not len(r):
            fn += len(g); continue
        gb = np.column_stack([g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]])
        rb = np.column_stack([r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]])
        iou = ht.iou_matrix(gb, rb)
        cost = 1 - iou
        for gi, gid in enumerate(g[:, 1]):                                   # prefer previous correspondences
            prev = last.get(int(gid))
            if prev is not None:
                cj = np.nonzero(r[:, 1] == prev)[0]
                if len(cj) and iou[gi, cj[0]] >= iou_thr:
                    cost[gi, cj[0]] -= 10
        cost[iou < iou_thr] = 1e6
        a, b = linear_sum_assignment(cost)
        ok = cost[a, b] < 1e5
        a, b = a[ok], b[ok]
        for gi, rj in zip(a, b):
            gid, tid = int(g[gi, 1]), int(r[rj, 1])
            if gid in last and last[gid] != tid:
                idsw += 1
            last[gid] = tid
        tp += len(a); fp += len(r) - len(a); fn += len(g) - len(a)
    n_gt = tp + fn
    return dict(MOTA=100 * (1 - (fp + fn + idsw) / max(n_gt, 1)), IDSW=idsw, FP=fp, FN=fn)


def main():
    ref_dir = sys.argv[1] if len(sys.argv) > 1 else None
    base = dict(tc_threshold=0.2, match_scale=0.55, iou_threshold=0.15, max_age=75, hmiou=True, gate_first=True)
    app = dict(reid=True, app_center=0.5)
    configs = {
        'motion only (ShawafHybrid)': dict(base),
        '+ reid, no parts (features only)': {**base, **app},
        '+ veto': {**base, **app, 'app_veto': 0.45},
        '+ app_w': {**base, **app, 'app_w': 0.3},
        '+ relink': {**base, **app, 'relink': True, 'relink_sim': 0.6},
        '+ veto + app_w + relink': {**base, **app, 'app_veto': 0.45, 'app_w': 0.3, 'relink': True, 'relink_sim': 0.6},
        '  same, lazy off (all boxes)': {**base, **app, 'app_veto': 0.45, 'app_w': 0.3, 'relink': True,
                                         'relink_sim': 0.6, 'lazy': False},
    }
    seqs = []
    for seed, (n_people, cam) in enumerate([(70, True), (70, False), (160, False), (160, True)]):
        n = 300
        dets, warps, gt, ids, occ = make_sequence(n_frames=n, n_people=n_people, cam_motion=cam, seed=300 + seed,
                                                  return_ids=True)
        seqs.append((dets, warps, gt, synthetic_features(ids, occ, n_people, seed), n))

    # 1. equivalence with the reference tracker
    if ref_dir:
        spec = importlib.util.spec_from_file_location('ht_ref', os.path.join(ref_dir, 'hybrid_tracker.py'))
        ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
        for name in ['motion only (ShawafHybrid)', '+ reid, no parts (features only)']:
            same = True
            for dets, warps, gt, feats, n in seqs:
                r_new, *_ = run(ht, configs[name], dets, feats, warps, n)
                r_ref, *_ = run(ref, configs['motion only (ShawafHybrid)'], dets, feats, warps, n)
                same &= r_new.shape == r_ref.shape and np.array_equal(r_new, r_ref)
            print(f'equivalence with reference, {name:34s}: {"IDENTICAL" if same else "DIFFERENT"}')
            assert same, name

    # 2. effect of each part
    print(f'\n{"config":36s} {"MOTA":>6s} {"IDSW":>5s} {"FP":>6s} {"FN":>6s} {"feat/frame":>10s} {"feat/det":>8s} '
          f'{"relinked":>8s} {"ms/frame":>8s}')
    out = {}
    for name, p in configs.items():
        tot = dict(MOTA=0, IDSW=0, FP=0, FN=0); st = dict(frames=0, dets=0, emb_requested=0, relinked=0); ts = 0
        for dets, warps, gt, feats, n in seqs:
            rows, t, tsec, _ = run(ht, p, dets, feats, warps, n)
            m = clear_mot(gt, rows)
            for k in ('IDSW', 'FP', 'FN'):
                tot[k] += m[k]
            tot['MOTA'] += m['MOTA'] / len(seqs)
            for k in st:
                st[k] += t.stats[k]
            ts += tsec
        out[name] = tot
        print(f'{name:36s} {tot["MOTA"]:6.2f} {tot["IDSW"]:5d} {tot["FP"]:6d} {tot["FN"]:6d} '
              f'{st["emb_requested"] / st["frames"]:10.1f} {st["emb_requested"] / max(st["dets"], 1):8.2f} '
              f'{st["relinked"]:8d} {1000 * ts / st["frames"]:8.2f}')

    # 3. offline stitching
    p = configs['+ veto + app_w + relink']
    tot0 = tot1 = 0; links = 0
    for dets, warps, gt, feats, n in seqs:
        r0, *_ = run(ht, p, dets, feats, warps, n)
        r1, _, _, l = run(ht, p, dets, feats, warps, n, stitch=dict(max_gap=60, min_sim=0.7))
        tot0 += clear_mot(gt, r0)['IDSW']; tot1 += clear_mot(gt, r1)['IDSW']; links += l
    print(f'\noffline stitch on top of all parts: IDSW {tot0} -> {tot1} ({links} links)')

    # 4. one feature request per frame (prefetch) must not change any track
    same, calls = True, [0, 0, 0]
    for dets, warps, gt, feats, n in seqs:
        r0, t0, _, _ = run(ht, {**p, 'prefetch': False}, dets, feats, warps, n)
        r1, t1, _, _ = run(ht, {**p, 'prefetch': True}, dets, feats, warps, n)
        same &= r0.shape == r1.shape and np.array_equal(r0, r1)
        calls[0] += t0.stats['emb_calls']; calls[1] += t1.stats['emb_calls']; calls[2] += t1.stats['frames']
    print(f'prefetch: identical tracks = {same}; feature calls per frame {calls[0] / calls[2]:.2f} -> {calls[1] / calls[2]:.2f}')
    assert same, 'prefetch changed the tracks'

    m0, m1 = out['motion only (ShawafHybrid)'], out['+ veto + app_w + relink']
    assert m1['IDSW'] < m0['IDSW'], 'appearance parts did not reduce ID switches'
    assert m1['MOTA'] >= m0['MOTA'] - 0.5, 'appearance parts cost MOTA'
    print('\nOK: appearance parts reduce ID switches on synthetic data without hurting MOTA')


if __name__ == '__main__':
    main()
