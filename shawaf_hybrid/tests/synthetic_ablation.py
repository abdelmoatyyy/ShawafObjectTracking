"""Bug check for the optional parts: synthetic GT -> run each config -> TrackEval through mot_pipeline.evaluate.
Synthetic HOTA says whether a part is wired correctly, NOT whether it helps on MOT17/MOT20.
usage: python tests/synthetic_ablation.py <repos> <pkgs> <workdir>"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import mot_pipeline as mp  # noqa: E402
from synth import make_sequence, write_gt  # noqa: E402

repos, pkgs, work = sys.argv[1:4]
mp.ensure_lap(pkgs); mp.build_trackers(repos, pkgs); mp.patch_trackeval(os.path.join(repos, 'TrackEval'))

CONFIGS = {'CAT (official)': ('CAT', {}), 'Hybrid (= CAT)': ('Hybrid', {}),
           '+hmiou': ('Hybrid', dict(hmiou=True)), '+conf_cost': ('Hybrid', dict(conf_cost=0.1)),
           '+cmc_full': ('Hybrid', dict(cmc_full=True)), '+gate_first': ('Hybrid', dict(gate_first=True)),
           '+recover_del': ('Hybrid', dict(recover_del=True))}
for ds, npeople, cam in [('MOT17', 70, True), ('MOT20', 260, False)]:
    gt_root = os.path.join(work, f'syn_gt_{ds}'); trk_root = os.path.join(work, f'syn_trk_{ds}')
    data, seq_info = {}, {}
    for seed in range(4):
        n = 300
        dets, warps, gt = make_sequence(n_frames=n, n_people=npeople, cam_motion=cam, seed=100 + seed)
        name = f'{ds}-S{seed}'
        write_gt(gt, n, 1920, 1080, gt_root, name)
        data[name] = (mp.Seq(name, ds, '', n, 1920, 1080, 30), dets, warps); seq_info[name] = n
    for tag, (trk, extra) in CONFIGS.items():
        p = {**mp.DEFAULTS[trk][ds], **extra}
        for name, (seq, dets, warps) in data.items():
            mp._NMS_CACHE.clear()
            rows, _, _ = mp.run_tracker_on_seq(trk, p, seq, dets, warps, 'full')
            mp.write_mot(rows, os.path.join(trk_root, tag.replace(' ', '_').replace('(', '').replace(')', '')
                                            .replace('+', 'p').replace('=', 'eq'), 'data', f'{name}.txt'))
    names = [t.replace(' ', '_').replace('(', '').replace(')', '').replace('+', 'p').replace('=', 'eq') for t in CONFIGS]
    res = mp.evaluate(gt_root, trk_root, names, seq_info, ds, num_cores=1)
    print(f'\n{ds}-like synthetic ({npeople} people, camera motion={cam})')
    print(f'{"config":18s} {"HOTA":>6s} {"DetA":>6s} {"AssA":>6s} {"IDF1":>6s} {"IDSW":>5s}')
    for tag, nm in zip(CONFIGS, names):
        m = res[nm]['COMBINED_SEQ']
        print(f'{tag:18s} {m["HOTA"]:6.2f} {m["DetA"]:6.2f} {m["AssA"]:6.2f} {m["IDF1"]:6.2f} {m["IDSW"]:5d}')
