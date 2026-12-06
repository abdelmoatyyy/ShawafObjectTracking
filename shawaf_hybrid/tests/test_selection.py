"""Exercise select_hybrid_options exactly as the notebook does, on synthetic data (code-path test)."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import mot_pipeline as mp
from synth import make_sequence, write_gt
repos, pkgs, work = sys.argv[1:4]
mp.ensure_lap(pkgs); mp.build_trackers(repos, pkgs); mp.patch_trackeval(os.path.join(repos, 'TrackEval'))
ds = 'MOT17'; seqs, dets, gmcs = [], {}, {}
for k in range(3):
    n = 400; name = f'MOT17-9{k}'
    d, w, gt = make_sequence(n_frames=n, n_people=70, cam_motion=True, seed=200 + k)
    write_gt(gt, n, 1920, 1080, os.path.join(work, 'src'), name)
    seqs.append(mp.Seq(name, ds, os.path.join(work, 'src', name), n, 1920, 1080, 30)); dets[name] = d; gmcs[name] = w
gt_root = os.path.join(work, 'gt_tune'); seq_info = mp.write_split_gt(seqs, 'tune', gt_root)
mp.set_context(seqs={ds: seqs}, dets=dets, gmcs=gmcs)
best, log = mp.select_hybrid_options(mp.DEFAULTS['Hybrid'][ds], ds, gt_root, seq_info, os.path.join(work, 'sel'), processes=2)
import pandas as pd
print(pd.DataFrame(log).round(3).to_string(index=False))
print('selected:', {k: v for k, v in best.items() if mp.DEFAULTS['Hybrid'][ds].get(k) != v})
