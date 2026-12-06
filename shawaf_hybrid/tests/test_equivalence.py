"""Hybrid with every optional part off must reproduce the official CAT code (vendored by mot_pipeline).

usage: python tests/test_equivalence.py <repos_dir> <pkg_dir>
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import mot_pipeline as mp  # noqa: E402
from synth import make_sequence  # noqa: E402

repos, pkgs = sys.argv[1], sys.argv[2]
print('assignment backend:', mp.ensure_lap(pkgs))
mp.build_trackers(repos, pkgs)

CASES = [('MOT17', 60, True, 0), ('MOT17', 80, True, 1), ('MOT17', 40, False, 2),
         ('MOT20', 220, False, 3), ('MOT20', 260, True, 4)]
all_ok = True
for ds, npeople, cam, seed in CASES:
    n_frames = 300
    dets, warps, _ = make_sequence(n_frames=n_frames, n_people=npeople, cam_motion=cam, seed=seed)
    seq = mp.Seq(f'SYN-{seed}', ds, '', n_frames, 1920, 1080, 30)
    for strict in (True, False):
        p_cat = dict(mp.DEFAULTS['CAT'][ds])
        p_hyb = dict(mp.DEFAULTS['Hybrid'][ds], strict=strict)
        mp._NMS_CACHE.clear()
        r_cat, t_cat, _ = mp.run_tracker_on_seq('CAT', p_cat, seq, dets, warps, 'full')
        r_hyb, t_hyb, _ = mp.run_tracker_on_seq('Hybrid', p_hyb, seq, dets, warps, 'full')
        same_shape = r_cat.shape == r_hyb.shape
        if same_shape:
            id_eq = np.array_equal(r_cat[:, :2], r_hyb[:, :2])
            box_err = np.abs(r_cat[:, 2:6] - r_hyb[:, 2:6]).max() if len(r_cat) else 0.0
        else:
            id_eq, box_err = False, np.nan
        ok = same_shape and id_eq and box_err < 1e-2
        all_ok &= ok
        print(f'{ds} people={npeople:3d} cam={cam!s:5} strict={strict!s:5} rows CAT={len(r_cat):6d} '
              f'Hybrid={len(r_hyb):6d} ids_equal={id_eq} max_box_diff={box_err:.2e} px | '
              f'tracker ms/frame CAT={1000 * t_cat / n_frames:6.2f} Hybrid={1000 * t_hyb / n_frames:6.2f} '
              f'-> {"OK" if ok else "MISMATCH"}')
print('ALL EQUIVALENT' if all_ok else 'SOME CASES DIFFER')
