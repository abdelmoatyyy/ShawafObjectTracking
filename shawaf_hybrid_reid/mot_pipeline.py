"""
mot_pipeline.py - shared code for the TrackingAll notebook.

Detector (Ultralytics YOLO model.pt) -> cached detections -> four trackers
(ByteTrack, TrackTrack, CAT, BoT-SORT with camera-motion compensation, no ReID)
-> TrackEval (HOTA / MOTA / IDF1) on the MOT17 and MOT20 half-split protocol.

The four trackers are the official implementations, vendored from their GitHub
repos by `build_trackers()` with minimal patches:
  * imports rewritten so the four codebases can live side by side,
  * numpy>=1.24 aliases (np.float, np.int, np.float_) replaced,
  * cython_bbox replaced by a vectorised numpy IoU (same formula, +1 convention),
  * camera-motion compensation (CMC) injected per frame from the BoT-SORT GMC
    files, so BoT-SORT, TrackTrack and CAT all use exactly the same camera motion,
  * ReID removed (BoT-SORT with_reid=False, TrackTrack appearance term removed).
"""
from __future__ import annotations

import configparser
import glob
import itertools
import json
import os
import pickle
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
# 0. lap fallback (lap has no wheels for some Python versions)
# ----------------------------------------------------------------------------------------------------------------------
LAP_SHIM = '''
"""Minimal drop-in replacement for lap.lapjv(cost, extend_cost=True, cost_limit=L) using scipy."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def lapjv(cost, extend_cost=True, cost_limit=np.inf, return_cost=True):
    cost = np.asarray(cost, dtype=np.float64)
    n, m = cost.shape
    x = -np.ones(n, dtype=int)
    y = -np.ones(m, dtype=int)
    if n == 0 or m == 0:
        return 0.0, x, y
    if np.isfinite(cost_limit):
        big = max(1e6, float(np.abs(cost[np.isfinite(cost)]).max(initial=0)) * 10 + cost_limit * 10)
        A = np.full((n + m, n + m), big)
        A[:n, :m] = np.where(np.isfinite(cost), cost, big)
        A[:n, m:][np.arange(n), np.arange(n)] = cost_limit / 2.0
        A[n:, :m][np.arange(m), np.arange(m)] = cost_limit / 2.0
        A[n:, m:] = 0.0
        r, c = linear_sum_assignment(A)
        tot = 0.0
        for i, j in zip(r, c):
            if i < n and j < m and A[i, j] < big:
                x[i] = j
                y[j] = i
                tot += cost[i, j]
        return tot, x, y
    r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
    x[r] = c
    y[c] = r
    return float(cost[r, c].sum()), x, y
'''


def ensure_lap(pkg_root: str):
    try:
        import lap  # noqa: F401
        lap.lapjv(np.zeros((2, 2)), extend_cost=True, cost_limit=1.0)
        return 'lap'
    except Exception:
        os.makedirs(os.path.join(pkg_root, 'lap'), exist_ok=True)
        with open(os.path.join(pkg_root, 'lap', '__init__.py'), 'w') as f:
            f.write(LAP_SHIM)
        if pkg_root not in sys.path:
            sys.path.insert(0, pkg_root)
        sys.modules.pop('lap', None)
        return 'scipy-shim'


# ----------------------------------------------------------------------------------------------------------------------
# 1. Vendor the four official trackers into one importable package `mottrk`
# ----------------------------------------------------------------------------------------------------------------------
NUMPY_FIXES = [
    (r'np\.float_\b', 'np.float64'),
    (r'np\.float\b', 'float'),
    (r'np\.int\b', 'int'),
    (r'np\.bool\b', 'bool'),
]

FAST_IOU = '''
def _fast_ious(atlbrs, btlbrs):
    """Vectorised IoU with the same +1 convention as cython_bbox.bbox_overlaps."""
    a = np.ascontiguousarray(atlbrs, dtype=np.float64).reshape(-1, 4)
    b = np.ascontiguousarray(btlbrs, dtype=np.float64).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    area_a = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    area_b = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    ua = area_a[:, None] + area_b[None, :] - inter
    return np.where(inter > 0, inter / np.maximum(ua, 1e-12), 0.0)
'''


def _patch_text(src: str, replacements: List[Tuple[str, str]], regex_fixes=True) -> str:
    for old, new in replacements:
        if old not in src:
            raise RuntimeError(f'patch anchor not found: {old[:80]!r}')
        src = src.replace(old, new)
    if regex_fixes:
        for pat, rep in NUMPY_FIXES:
            src = re.sub(pat, rep, src)
    return src


def _write(path: str, text: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def build_trackers(repos: str, pkg_root: str) -> str:
    """repos: folder containing ByteTrack/, BoT-SORT/, TrackTrack/, CAT/ clones.
    Writes <pkg_root>/mottrk and returns pkg_root (added to sys.path)."""
    P = os.path.join(pkg_root, 'mottrk')
    if os.path.exists(P):
        shutil.rmtree(P)
    _write(os.path.join(P, '__init__.py'), '')

    # ---------------- ByteTrack (ifzhang/ByteTrack, yolox/tracker) ----------------
    bt = os.path.join(repos, 'ByteTrack', 'yolox', 'tracker')
    d = os.path.join(P, 'bytetrack')
    _write(os.path.join(d, '__init__.py'), '')
    _write(os.path.join(d, 'basetrack.py'), _patch_text(_read(os.path.join(bt, 'basetrack.py')), []))
    _write(os.path.join(d, 'kalman_filter.py'), _patch_text(_read(os.path.join(bt, 'kalman_filter.py')), []))
    src = _read(os.path.join(bt, 'matching.py'))
    src = _patch_text(src, [
        ('from cython_bbox import bbox_overlaps as bbox_ious\n', FAST_IOU + '\nbbox_ious = _fast_ious\n'),
        ('from yolox.tracker import kalman_filter', 'from . import kalman_filter'),
    ])
    _write(os.path.join(d, 'matching.py'), src)
    src = _read(os.path.join(bt, 'byte_tracker.py'))
    src = _patch_text(src, [
        ('import torch\nimport torch.nn.functional as F\n', ''),
        ('from yolox.tracker import matching', 'from . import matching'),
    ])
    _write(os.path.join(d, 'byte_tracker.py'), src)

    # ---------------- BoT-SORT (NirAharon/BoT-SORT, tracker/) ----------------
    bs = os.path.join(repos, 'BoT-SORT', 'tracker')
    d = os.path.join(P, 'botsort')
    _write(os.path.join(d, '__init__.py'), '')
    _write(os.path.join(d, 'basetrack.py'), _patch_text(_read(os.path.join(bs, 'basetrack.py')), []))
    _write(os.path.join(d, 'kalman_filter.py'), _patch_text(_read(os.path.join(bs, 'kalman_filter.py')), []))
    src = _patch_text(_read(os.path.join(bs, 'matching.py')), [
        ('from cython_bbox import bbox_overlaps as bbox_ious\n', FAST_IOU + '\nbbox_ious = _fast_ious\n'),
        ('from tracker import kalman_filter', 'from . import kalman_filter'),
    ])
    _write(os.path.join(d, 'matching.py'), src)
    # GMC: the warp matrix is injected per frame (identical CMC for every tracker)
    _write(os.path.join(d, 'gmc.py'), '''
import numpy as np

class GMC:
    """Injected global motion compensation: the caller sets `self.H` (2x3, previous->current frame)."""
    def __init__(self, method='injected', downscale=2, verbose=None):
        self.method = method
        self.H = np.eye(2, 3)

    def apply(self, raw_frame, detections=None):
        return self.H.copy()
''')
    src = _patch_text(_read(os.path.join(bs, 'bot_sort.py')), [
        ('import matplotlib.pyplot as plt\n', ''),
        ('from tracker import matching', 'from . import matching'),
        ('from tracker.gmc import GMC', 'from .gmc import GMC'),
        ('from tracker.basetrack import BaseTrack, TrackState', 'from .basetrack import BaseTrack, TrackState'),
        ('from tracker.kalman_filter import KalmanFilter', 'from .kalman_filter import KalmanFilter'),
        ('from fast_reid.fast_reid_interfece import FastReIDInterface\n', 'FastReIDInterface = None  # ReID disabled\n'),
    ])
    _write(os.path.join(d, 'bot_sort.py'), src)

    # ---------------- TrackTrack (kamkyu94/TrackTrack, "3. Tracker/trackers") ----------------
    tt = os.path.join(repos, 'TrackTrack', '3. Tracker', 'trackers')
    d = os.path.join(P, 'tracktrack')
    _write(os.path.join(d, '__init__.py'), '')
    _write(os.path.join(d, 'kalman_filter.py'), _patch_text(_read(os.path.join(tt, 'kalman_filter.py')), []))
    src = _read(os.path.join(tt, 'utils.py'))
    # vectorised bbox_overlaps (identical maths, ~100x faster than the python double loop)
    src = re.sub(r'def bbox_overlaps\(a_x1y1x2y2, b_x1y1x2y2\):.*?return overlaps\n',
                 FAST_IOU + '\n\ndef bbox_overlaps(a_x1y1x2y2, b_x1y1x2y2):\n    return _fast_ious(a_x1y1x2y2, b_x1y1x2y2)\n',
                 src, count=1, flags=re.S)
    # motion-only association: the ReID cosine term is replaced by the IoU term (no appearance model)
    src = _patch_text(src, [
        ('    cos_dist = cos_distance(tracks, dets)\n', '    cos_dist = iou_dist if NO_REID else cos_distance(tracks, dets)\n'),
        ('import numpy as np\n', 'import numpy as np\nNO_REID = True\n'),
    ])
    _write(os.path.join(d, 'utils.py'), src)
    src = _patch_text(_read(os.path.join(tt, 'track.py')), [
        ('from trackers.utils import get_prev_box', 'from .utils import get_prev_box'),
        ('from trackers.kalman_filter import KalmanFilter', 'from .kalman_filter import KalmanFilter'),
    ])
    _write(os.path.join(d, 'track.py'), src)
    _write(os.path.join(d, 'cmc.py'), _patch_text(
        re.sub(r'class CMC:.*?return warp_matrix\n', '''class CMC:
    """Injected global motion compensation: caller sets `self.H` (2x3)."""
    def __init__(self, vid_name=None):
        self.H = np.eye(2, 3)

    def get_warp_matrix(self):
        return self.H.copy()
''', _read(os.path.join(tt, 'cmc.py')), count=1, flags=re.S), []))
    src = _patch_text(_read(os.path.join(tt, 'tracker.py')), [
        ('from trackers.cmc import *', 'from .cmc import *'),
        ('from trackers.utils import *', 'from .utils import *'),
        ('from trackers.track import *', 'from .track import *'),
    ])
    _write(os.path.join(d, 'tracker.py'), src)

    # ---------------- CAT (vukasin-stanojevic/CAT, tracker/ + utils/) ----------------
    ct = os.path.join(repos, 'CAT')
    d = os.path.join(P, 'cat')
    _write(os.path.join(d, '__init__.py'), '')
    for sub, files in [('tracker', ['assoc.py', 'cat.py', 'ecc.py', 'kalmanfilter.py', 'kf_tracker.py']),
                       ('utils', ['bbox.py', 'settings.py', 'utils.py'])]:
        _write(os.path.join(d, sub, '__init__.py'), '')
        for fn in files:
            s = _read(os.path.join(ct, sub, fn))
            s = re.sub(r'^from (tracker|utils)\.', r'from mottrk.cat.\1.', s, flags=re.M)
            for pat, rep in NUMPY_FIXES:
                s = re.sub(pat, rep, s)
            _write(os.path.join(d, sub, fn), s)

    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)
    for k in [k for k in sys.modules if k == 'mottrk' or k.startswith('mottrk.')]:
        del sys.modules[k]
    return pkg_root


# ----------------------------------------------------------------------------------------------------------------------
# 2. Datasets: discovery, half split, GT and GMC
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Seq:
    name: str            # e.g. MOT17-02 / MOT20-01
    dataset: str         # MOT17 / MOT20
    path: str            # folder with img1/, gt/, seqinfo.ini
    length: int
    width: int
    height: int
    fps: int
    im_ext: str = '.jpg'

    def frame_path(self, f: int) -> str:
        return os.path.join(self.path, 'img1', f'{f:06d}{self.im_ext}')

    def split_frames(self, split: str) -> Tuple[int, int]:
        """1-based inclusive frame range. ByteTrack/BoT-SORT/TrackTrack ablation protocol:
        'tune' = first half, 'val' = second half (frames N//2+2 .. N)."""
        half = self.length // 2
        if split == 'tune':
            return 1, half
        if split == 'val':
            return half + 2, self.length
        if split == 'full':
            return 1, self.length
        raise ValueError(split)


def read_seqinfo(path: str) -> Dict[str, str]:
    cp = configparser.ConfigParser()
    cp.read(os.path.join(path, 'seqinfo.ini'))
    return dict(cp['Sequence'])


def discover_sequences(input_root: str = '/kaggle/input') -> Dict[str, List[Seq]]:
    """Find MOT17 (FRCNN copy only - the 3 copies share images and GT) and MOT20 *train* sequences
    (only train has public GT)."""
    found: Dict[str, Dict[str, Seq]] = {'MOT17': {}, 'MOT20': {}}
    for ini in glob.glob(os.path.join(input_root, '**', 'seqinfo.ini'), recursive=True):
        path = os.path.dirname(ini)
        if not os.path.exists(os.path.join(path, 'gt', 'gt.txt')):
            continue  # test sequences have no GT
        info = read_seqinfo(path)
        name = info.get('name', os.path.basename(path))
        m = re.match(r'(MOT17|MOT20)-(\d+)', name)
        if not m:
            continue
        ds = m.group(1)
        if ds == 'MOT17' and 'FRCNN' not in name:
            continue
        key = f'{ds}-{m.group(2)}'
        if key in found[ds]:
            continue
        found[ds][key] = Seq(key, ds, path, int(info['seqlength']), int(info['imwidth']),
                             int(info['imheight']), int(round(float(info['framerate']))), info.get('imext', '.jpg'))
    return {ds: [found[ds][k] for k in sorted(found[ds])] for ds in found}


def write_split_gt(seqs: List[Seq], split: str, gt_root: str) -> Dict[str, int]:
    """Write <gt_root>/<seq>/gt/gt.txt + seqinfo.ini with frames renumbered from 1 for `split`."""
    seq_info = {}
    for s in seqs:
        a, b = s.split_frames(split)
        gt = np.loadtxt(os.path.join(s.path, 'gt', 'gt.txt'), delimiter=',', ndmin=2)
        keep = (gt[:, 0] >= a) & (gt[:, 0] <= b)
        g = gt[keep].copy()
        g[:, 0] -= (a - 1)
        out = os.path.join(gt_root, s.name)
        os.makedirs(os.path.join(out, 'gt'), exist_ok=True)
        with open(os.path.join(out, 'gt', 'gt.txt'), 'w') as f:
            for r in g:
                f.write(f'{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},'
                        f'{int(r[6])},{int(r[7])},{r[8]:.6f}\n')
        n = b - a + 1
        with open(os.path.join(out, 'seqinfo.ini'), 'w') as f:
            f.write(f'[Sequence]\nname={s.name}\nimDir=img1\nframeRate={s.fps}\nseqLength={n}\n'
                    f'imWidth={s.width}\nimHeight={s.height}\nimExt={s.im_ext}\n')
        seq_info[s.name] = n
    return seq_info


def load_gmc(seq: Seq, gmc_dir: str) -> Optional[np.ndarray]:
    """BoT-SORT sparse-optical-flow GMC file -> array (length, 2, 3); row k = warp from frame k to k+1 (1-based)."""
    fn = os.path.join(gmc_dir, f'GMC-{seq.name}.txt')
    if not os.path.exists(fn):
        return None
    H = np.tile(np.eye(2, 3), (seq.length, 1, 1))
    with open(fn) as f:
        for line in f:
            t = line.strip().split('\t')
            if len(t) < 7:
                continue
            k = int(t[0])
            if k < seq.length:
                H[k] = np.array(t[1:7], dtype=np.float64).reshape(2, 3)
    return H


def compute_gmc(seq: Seq, downscale: int = 2) -> np.ndarray:
    """Fallback when no GMC file exists: BoT-SORT's sparse optical-flow method computed from the images."""
    import cv2
    H = np.tile(np.eye(2, 3), (seq.length, 1, 1))
    prev, prev_pts = None, None
    for f in range(1, seq.length + 1):
        img = cv2.imread(seq.frame_path(f), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (img.shape[1] // downscale, img.shape[0] // downscale))
        pts = cv2.goodFeaturesToTrack(img, maxCorners=1000, qualityLevel=0.01, minDistance=1, blockSize=3,
                                      useHarrisDetector=False, k=0.04)
        if prev is not None and prev_pts is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, img, prev_pts, None)
            good = st.ravel() == 1
            if good.sum() > 4:
                M, _ = cv2.estimateAffinePartial2D(prev_pts[good], nxt[good], method=cv2.RANSAC)
                if M is not None:
                    M[:, 2] *= downscale
                    H[f - 1] = M
        prev, prev_pts = img, pts
    return H


# ----------------------------------------------------------------------------------------------------------------------
# 3. Detection caching
# ----------------------------------------------------------------------------------------------------------------------
def nms_np(dets: np.ndarray, thr: float) -> np.ndarray:
    """Greedy NMS on (N,5) x1y1x2y2s; returns kept rows sorted by score."""
    if len(dets) == 0:
        return dets
    order = np.argsort(-dets[:, 4])
    d = dets[order]
    x1, y1, x2, y2 = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    keep = []
    idx = np.arange(len(d))
    while idx.size:
        i = idx[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[idx[1:]]); yy1 = np.maximum(y1[i], y1[idx[1:]])
        xx2 = np.minimum(x2[i], x2[idx[1:]]); yy2 = np.minimum(y2[i], y2[idx[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[idx[1:]] - inter + 1e-9)
        idx = idx[1:][iou <= thr]
    return d[keep]


def detect_sequences(model_path: str, seqs: List[Seq], cache_dir: str, imgsz: int = 640, conf: float = 0.05,
                     iou: float = 0.95, half: bool = True, device=0, batch: int = 16, max_det: int = 1000,
                     person_class: Optional[int] = None) -> Dict[str, Dict[int, np.ndarray]]:
    """Runs the detector once per frame with a permissive NMS (iou=0.95) and stores raw boxes.
    Each tracker later applies its own NMS (0.7 for ByteTrack/BoT-SORT/CAT, 0.8 + 0.95 for TrackTrack).
    Returns {seq: {frame: (N,5) float32 x1y1x2y2score}} and pickles one file per sequence."""
    os.makedirs(cache_dir, exist_ok=True)
    # Multi-GPU: split the not-yet-cached sequences over the GPUs (one worker process per GPU)
    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except Exception:
        n_gpu = 0
    todo = [s for s in seqs if not os.path.exists(os.path.join(cache_dir, f'{s.name}.pkl'))]
    if n_gpu > 1 and len(todo) > 1 and device == 0:
        import subprocess
        groups = [[] for _ in range(n_gpu)]
        loads = [0] * n_gpu
        for s in sorted(todo, key=lambda q: -q.length):  # greedy balance by frame count
            g = int(np.argmin(loads)); groups[g].append(s); loads[g] += s.length
        procs = []
        for g, grp in enumerate(groups):
            if not grp:
                continue
            arg = pickle.dumps(dict(model_path=model_path, seqs=grp, cache_dir=cache_dir, imgsz=imgsz, conf=conf,
                                    iou=iou, half=half, batch=batch, max_det=max_det, person_class=person_class))
            code = ('import sys, pickle; sys.path.insert(0, %r); import mot_pipeline as m; '
                    'a = pickle.loads(sys.stdin.buffer.read()); m.detect_sequences(device=0, **a)'
                    % os.path.dirname(os.path.abspath(__file__)))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            p = subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.PIPE, env=env)
            p.stdin.write(arg); p.stdin.close()
            procs.append(p)
            print(f'[det] GPU{g}: {[s.name for s in grp]} ({loads[g]} frames)')
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError('detection worker failed')
    model = None
    out = {}
    for s in seqs:
        fn = os.path.join(cache_dir, f'{s.name}.pkl')
        if os.path.exists(fn):
            with open(fn, 'rb') as f:
                out[s.name] = pickle.load(f)
            print(f'[det] {s.name}: cached')
            continue
        if model is None:
            from ultralytics import YOLO
            model = YOLO(model_path)
            names = getattr(model, 'names', {}) or {}
            if person_class is None and len(names) > 1:
                person_class = [k for k, v in names.items() if str(v).lower() in ('person', 'pedestrian')][0]
            print(f'[det] model task={model.task} classes={names} -> using class {person_class}')
        frames = {}
        t0 = time.time()
        # one streamed call per sequence (a predict() call per batch rebuilds the predictor every time)
        kw = dict(imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False, max_det=max_det, batch=batch,
                  classes=None if person_class is None else [person_class], agnostic_nms=True)
        if half:
            kw['half'] = True
        import warnings, logging, cv2
        from concurrent.futures import ThreadPoolExecutor
        logging.getLogger('ultralytics').setLevel(logging.ERROR)
        # /kaggle/input is a network mount: reading frames one by one leaves the GPU idle, so frames are read
        # by a thread pool one batch ahead of inference.
        fids = list(range(1, s.length + 1))
        chunks = [fids[i:i + batch] for i in range(0, len(fids), batch)]
        with warnings.catch_warnings(), ThreadPoolExecutor(16) as ex:
            warnings.simplefilter('ignore')
            nxt = [ex.submit(cv2.imread, s.frame_path(f)) for f in chunks[0]]
            for ci, ch in enumerate(chunks):
                imgs = [fu.result() for fu in nxt]
                if ci + 1 < len(chunks):
                    nxt = [ex.submit(cv2.imread, s.frame_path(f)) for f in chunks[ci + 1]]
                for f, r in zip(ch, model.predict(imgs, **kw)):
                    b = r.boxes
                    arr = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], 1).astype(np.float32) \
                        if len(b) else np.zeros((0, 5), np.float32)
                    frames[f] = arr
        assert len(frames) == s.length, (s.name, len(frames), s.length)
        dt = time.time() - t0
        print(f'[det] {s.name}: {s.length} frames in {dt:.1f}s ({s.length / dt:.1f} FPS), '
              f'mean {np.mean([len(v) for v in frames.values()]):.1f} boxes/frame')
        with open(fn, 'wb') as f:
            pickle.dump(frames, f)
        out[s.name] = frames
    return out


# ----------------------------------------------------------------------------------------------------------------------
# 4. Uniform tracker adapters
# ----------------------------------------------------------------------------------------------------------------------
# Every adapter: start(seq) then step(frame_dets, H) -> (M,6) [id, x1, y1, w, h, score] per frame.
# frame_dets is the raw cached array (permissive NMS); H is the 2x3 camera warp prev->current.

DEFAULTS = {
    # official MOT17 / MOT20 settings of each paper (no ReID); tuned values replace these
    'ByteTrack': {'MOT17': dict(track_thresh=0.6, match_thresh=0.8, track_buffer=30, min_conf=0.1, nms=0.7),
                  'MOT20': dict(track_thresh=0.6, match_thresh=0.7, track_buffer=30, min_conf=0.1, nms=0.7)},
    'TrackTrack': {'MOT17': dict(det_thr=0.60, init_thr=0.70, match_thr=0.70, tai_thr=0.55, penalty_p=0.20,
                                 penalty_q=0.40, reduce_step=0.05, min_len=3, min_conf=0.1, nms=0.8, nms_del=0.95),
                   'MOT20': dict(det_thr=0.40, init_thr=0.40, match_thr=0.55, tai_thr=0.55, penalty_p=0.20,
                                 penalty_q=0.40, reduce_step=0.05, min_len=3, min_conf=0.1, nms=0.8, nms_del=0.95)},
    'CAT': {'MOT17': dict(tc_threshold=0.25, match_scale=0.55, iou_threshold=0.2, max_age=75, min_conf=0.1, nms=0.7),
            'MOT20': dict(tc_threshold=0.20, match_scale=0.40, iou_threshold=0.2, max_age=75, min_conf=0.1, nms=0.7)},
    'BoT-SORT': {'MOT17': dict(track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7, match_thresh=0.8,
                               track_buffer=30, proximity_thresh=0.5, appearance_thresh=0.25, min_conf=0.1, nms=0.7),
                 'MOT20': dict(track_high_thresh=0.6, track_low_thresh=0.1, new_track_thresh=0.7, match_thresh=0.7,
                               track_buffer=30, proximity_thresh=0.5, appearance_thresh=0.25, min_conf=0.1, nms=0.7)},
}
# Hybrid starts from CAT's paper settings with every optional part off (= CAT); tuning turns parts on.
_HYB_EXTRA = dict(hmiou=False, conf_cost=0.0, cmc_full=False, gate_first=False, recover_del=False,
                  recover_iou=0.5, recover_score=0.3, nms_del=0.95, out_gate=0.25)
DEFAULTS['Hybrid'] = {ds: {**DEFAULTS['CAT'][ds], **_HYB_EXTRA} for ds in ('MOT17', 'MOT20')}
TRACKERS = ['ByteTrack', 'TrackTrack', 'CAT', 'BoT-SORT', 'Hybrid']


_NMS_CACHE: Dict[tuple, np.ndarray] = {}


def _nms_fast(d: np.ndarray, thr: float) -> np.ndarray:
    try:
        import torch, torchvision
        keep = torchvision.ops.nms(torch.from_numpy(d[:, :4].astype(np.float32)),
                                   torch.from_numpy(d[:, 4].astype(np.float32)), thr).numpy()
        return d[keep]
    except ImportError:
        return nms_np(d, thr)


def _prep_raw(dets, min_conf, nms):
    """Score filter + NMS, no memo (use for frame arrays that do not live for the whole run)."""
    if len(dets) == 0:
        return dets
    d = dets[dets[:, 4] >= min_conf]
    return _nms_fast(d, nms) if (nms < 1.0 and len(d)) else d


def _prep(dets, min_conf, nms):
    """Score filter + NMS, memoised per cached frame array (the same frame is re-used by every config).
    The memo is keyed by the array's id and keeps the array alive, so a freed array's id can never be reused
    for a different frame."""
    if len(dets) == 0:
        return dets
    key = (id(dets), min_conf, nms)
    hit = _NMS_CACHE.get(key)
    if hit is not None and hit[0] is dets:
        return hit[1]
    out = _prep_raw(dets, min_conf, nms)
    _NMS_CACHE[key] = (dets, out)
    return out


def warm_nms_cache(dets: Dict[str, Dict[int, np.ndarray]], settings: List[Tuple[float, float]]):
    """Pre-compute every (min_conf, nms) variant once in the parent so forked workers inherit it."""
    for per_seq in dets.values():
        for arr in per_seq.values():
            for mc, nm in settings:
                _prep(arr, mc, nm)


class ByteTrackAdapter:
    uses_cmc = False

    def __init__(self, dataset, **p):
        self.ds, self.p = dataset, p

    def start(self, seq: Seq):
        from mottrk.bytetrack.byte_tracker import BYTETracker
        from mottrk.bytetrack.basetrack import BaseTrack
        BaseTrack._count = 0
        a = SimpleNamespace(track_thresh=self.p['track_thresh'], match_thresh=self.p['match_thresh'],
                            track_buffer=self.p['track_buffer'], mot20=(self.ds == 'MOT20'))
        self.t = BYTETracker(a, frame_rate=seq.fps)
        self.hw = (seq.height, seq.width)

    def step(self, dets, H):
        d = _prep(dets, self.p['min_conf'], self.p['nms'])
        if len(d) == 0:
            d = np.zeros((0, 5), np.float32)
        out = self.t.update(d.astype(np.float64), self.hw, self.hw)
        return np.array([[t.track_id, *t.tlwh, t.score] for t in out]).reshape(-1, 6)


class BoTSORTAdapter:
    uses_cmc = True

    def __init__(self, dataset, **p):
        self.ds, self.p = dataset, p

    def start(self, seq: Seq):
        from mottrk.botsort.bot_sort import BoTSORT
        from mottrk.botsort.basetrack import BaseTrack
        BaseTrack.clear_count()
        a = SimpleNamespace(track_high_thresh=self.p['track_high_thresh'], track_low_thresh=self.p['track_low_thresh'],
                            new_track_thresh=self.p['new_track_thresh'], track_buffer=self.p['track_buffer'],
                            match_thresh=self.p['match_thresh'], proximity_thresh=self.p['proximity_thresh'],
                            appearance_thresh=self.p['appearance_thresh'], with_reid=False, cmc_method='injected',
                            name=seq.name, ablation=False, mot20=(self.ds == 'MOT20'))
        self.t = BoTSORT(a, frame_rate=seq.fps)

    def step(self, dets, H):
        d = _prep(dets, self.p['min_conf'], self.p['nms'])
        self.t.gmc.H = H
        out = self.t.update(d.astype(np.float64) if len(d) else np.zeros((0, 5)), None)
        return np.array([[t.track_id, *t.tlwh, t.score] for t in out]).reshape(-1, 6)


class TrackTrackAdapter:
    uses_cmc = True

    def __init__(self, dataset, **p):
        self.ds, self.p = dataset, p

    def start(self, seq: Seq):
        from mottrk.tracktrack.tracker import Tracker
        a = SimpleNamespace(min_len=self.p['min_len'], max_time_lost=seq.fps * 2, penalty_p=self.p['penalty_p'],
                            penalty_q=self.p['penalty_q'], reduce_step=self.p['reduce_step'],
                            tai_thr=self.p['tai_thr'], det_thr=self.p['det_thr'], init_thr=self.p['init_thr'],
                            match_thr=self.p['match_thr'], data_path='', img_w=seq.width, img_h=seq.height)
        self.t = Tracker(a, seq.name)

    def step(self, dets, H):
        self.t.cmc.H = H
        d = _prep(dets, self.p['min_conf'], self.p['nms'])
        if len(d) == 0:
            self.t.update_without_detections()
            return np.zeros((0, 6))
        d95 = _prep(dets, self.p['min_conf'], self.p['nms_del'])
        # TrackTrack expects [x1,y1,x2,y2,score,cls, feat...]; a constant unit feature (ReID disabled)
        to_tt = lambda x: np.hstack([x[:, :5], np.zeros((len(x), 1)), np.ones((len(x), 1))]).astype(np.float64)
        out = self.t.update(to_tt(d), to_tt(d95))
        return np.array([[t.track_id, *t.x1y1wh, t.score] for t in out if t.track_id > 0]).reshape(-1, 6)


class CATAdapter:
    uses_cmc = True

    def __init__(self, dataset, **p):
        self.ds, self.p = dataset, p

    def start(self, seq: Seq):
        from mottrk.cat.utils.settings import Settings
        from mottrk.cat.tracker import cat as cat_mod
        from mottrk.cat.tracker.kf_tracker import KalmanTracker
        Settings.values['dataset'] = self.ds.lower()
        Settings.values['test_dataset'] = False
        Settings.dataset_specific_settings[self.ds.lower()] = {
            'tc_threshold': self.p['tc_threshold'], 'match_scale': self.p['match_scale'],
            'iou_threshold': self.p['iou_threshold'], 'max_age': self.p['max_age']}
        KalmanTracker.count = 0
        self.t = cat_mod.CAT(video_name=None)
        self._H3 = np.eye(3)
        self.t.ecc = lambda img, frame_count, tag: self._H3  # injected CMC
        self.dummy = np.empty((seq.height, seq.width, 0), np.uint8)

    def step(self, dets, H):
        d = _prep(dets, self.p['min_conf'], self.p['nms'])
        self._H3 = np.vstack([H, [0, 0, 1]])
        out = self.t.update(d.astype(np.float32) if len(d) else np.zeros((0, 5), np.float32), self.dummy, '')
        if out.size == 0:
            return np.zeros((0, 6))
        x1y1x2y2 = out[:, 1:5]
        return np.column_stack([out[:, 0], x1y1x2y2[:, 0], x1y1x2y2[:, 1], x1y1x2y2[:, 2] - x1y1x2y2[:, 0],
                                x1y1x2y2[:, 3] - x1y1x2y2[:, 1], out[:, 5]])


class CachedEmb:
    """Feature provider for one frame from the embedding cache: callable idx -> (len(idx), D) float32,
    NaN rows for boxes that were not embedded (score below the cache's min_score)."""

    def __init__(self, entry):
        n, idx, emb = entry[0], entry[1], entry[2]
        self.pos = np.full(n, -1, np.int64)
        self.pos[idx] = np.arange(len(idx))
        self.emb = emb

    def __call__(self, want):
        want = np.asarray(want, int)
        out = np.full((len(want), self.emb.shape[1] if len(self.emb) else 512), np.nan, np.float32)
        p = self.pos[want]
        ok = p >= 0
        if ok.any():
            out[ok] = self.emb[p[ok]].astype(np.float32)
        return out


class HybridAdapter:
    """ShawafHybrid (hybrid_tracker.py): vectorised CAT core + optional TrackTrack / BoT-SORT / appearance parts."""
    uses_cmc = True
    uses_emb = True

    def __init__(self, dataset, **p):
        self.ds, self.p = dataset, p

    def start(self, seq: Seq):
        from hybrid_tracker import HybridTracker
        HybridTracker.reset_ids()
        self.t = HybridTracker(seq.width, seq.height, **self.p)

    def step(self, dets, H, emb_entry=None):
        d = _prep(dets, self.p['min_conf'], self.p['nms'])
        dd = None
        if self.p.get('recover_del'):
            from hybrid_tracker import deleted_detections
            dd = deleted_detections(d, _prep(dets, self.p['min_conf'], self.p.get('nms_del', 0.95)))
        emb = None
        if self.p.get('reid') and emb_entry is not None and len(d):
            if callable(emb_entry):                      # live: a function idx -> features of d[idx]
                emb = (lambda f, boxes: (lambda idx: f(boxes[idx])))(emb_entry, d)
            else:                                        # cache: rows must be exactly this frame's boxes
                n, _, _, chk = emb_entry
                if n != len(d) or abs(chk - float(d[:, :4].sum(dtype=np.float64))) > 1e-3 * max(1.0, abs(chk)):
                    raise RuntimeError('embedding cache does not match the tracker boxes '
                                       '(different min_conf / nms than the cache was built with?)')
                emb = CachedEmb(emb_entry)
        return self.t.update(d, H, dd, emb) if emb is not None else self.t.update(d, H, dd)


ADAPTERS = {'ByteTrack': ByteTrackAdapter, 'TrackTrack': TrackTrackAdapter, 'CAT': CATAdapter,
            'BoT-SORT': BoTSORTAdapter, 'Hybrid': HybridAdapter}


def postfilter(res: np.ndarray, seq: Seq, min_area: float = 10, max_ratio: float = 1.6) -> np.ndarray:
    """Identical output filter for all trackers (ByteTrack's): drop tiny and wider-than-tall boxes, clip to image."""
    if len(res) == 0:
        return res
    w, h = res[:, 3], res[:, 4]
    keep = (w * h > min_area) & (w / np.maximum(h, 1e-6) <= max_ratio)
    r = res[keep].copy()
    x1 = np.clip(r[:, 1], 0, seq.width); y1 = np.clip(r[:, 2], 0, seq.height)
    x2 = np.clip(r[:, 1] + r[:, 3], 0, seq.width); y2 = np.clip(r[:, 2] + r[:, 4], 0, seq.height)
    r[:, 1], r[:, 2], r[:, 3], r[:, 4] = x1, y1, x2 - x1, y2 - y1
    return r[(r[:, 3] > 1) & (r[:, 4] > 1)]


LAST_STATS: Dict[str, dict] = {}   # tracker statistics of the last run per sequence (features used, relinks...)


def run_tracker_on_seq(tracker: str, params: dict, seq: Seq, dets: Dict[int, np.ndarray],
                       gmc: Optional[np.ndarray], split: str,
                       embs: Optional[Dict[int, tuple]] = None) -> Tuple[np.ndarray, float, int]:
    """Returns (rows [frame,id,x,y,w,h,score] with frames renumbered from 1, tracking seconds, n_frames).
    embs: per-frame embedding cache entries (embed_sequences) for trackers that use appearance."""
    a, b = seq.split_frames(split)
    ad = ADAPTERS[tracker](seq.dataset, **params)
    ad.start(seq)
    use_emb = getattr(ad, 'uses_emb', False) and params.get('reid') and embs is not None
    if params.get('reid') and not use_emb:
        raise RuntimeError(f'{tracker} with reid=True needs the embedding cache for {seq.name}')
    rows, t_total = [], 0.0
    for f in range(a, b + 1):
        H = np.eye(2, 3) if (gmc is None or f == a) else gmc[f - 1]
        d = dets.get(f, np.zeros((0, 5), np.float32))
        e = embs.get(f) if use_emb else None
        t0 = time.perf_counter()
        r = ad.step(d, H, e) if use_emb else ad.step(d, H)
        t_total += time.perf_counter() - t0
        r = postfilter(r, seq)
        if len(r):
            rows.append(np.column_stack([np.full(len(r), f - a + 1), r]))
    rows = np.vstack(rows) if rows else np.zeros((0, 7))
    st = dict(getattr(getattr(ad, 't', None), 'stats', {}) or {})
    if params.get('stitch') and hasattr(ad, 't'):
        from hybrid_tracker import stitch_tracks
        rows, st['stitched'] = stitch_tracks(rows, ad.t.gallery, max_gap=params.get('stitch_gap', 60),
                                             min_sim=params.get('stitch_sim', 0.7))
    LAST_STATS[seq.name] = st
    return rows, t_total, b - a + 1


def write_mot(rows: np.ndarray, fn: str):
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, 'w') as f:
        for r in rows:
            f.write(f'{int(r[0])},{int(r[1])},{r[2]:.1f},{r[3]:.1f},{r[4]:.1f},{r[5]:.1f},{r[6]:.3f},-1,-1,-1\n')


def linear_interpolation(rows: np.ndarray, max_gap: int = 20) -> np.ndarray:
    """ByteTrack-style post-processing: fill gaps <= max_gap frames inside each track by linear interpolation."""
    if len(rows) == 0:
        return rows
    out = [rows]
    for tid in np.unique(rows[:, 1]):
        t = rows[rows[:, 1] == tid]
        t = t[np.argsort(t[:, 0])]
        for p, q in zip(t[:-1], t[1:]):
            gap = int(q[0] - p[0])
            if 1 < gap <= max_gap:
                for k in range(1, gap):
                    a = k / gap
                    r = p + (q - p) * a
                    r[0], r[1], r[6] = p[0] + k, tid, min(p[6], q[6])
                    out.append(r[None])
    res = np.vstack(out)
    return res[np.lexsort((res[:, 1], res[:, 0]))]


# ----------------------------------------------------------------------------------------------------------------------
# 5. TrackEval
# ----------------------------------------------------------------------------------------------------------------------
def patch_trackeval(trackeval_repo: str):
    """numpy>=1.24 removed np.float / np.int / np.bool used by TrackEval."""
    for fn in glob.glob(os.path.join(trackeval_repo, 'trackeval', '**', '*.py'), recursive=True):
        s = _read(fn)
        s2 = s
        for pat, rep in NUMPY_FIXES:
            s2 = re.sub(pat, rep, s2)
        if s2 != s:
            _write(fn, s2)
    if trackeval_repo not in sys.path:
        sys.path.insert(0, trackeval_repo)


def evaluate(gt_root: str, trackers_root: str, tracker_names: List[str], seq_info: Dict[str, int],
             benchmark: str, num_cores: int = 4, per_seq: bool = False):
    """Returns {tracker: {seq_or_COMBINED: {metric: value}}} with HOTA/DetA/AssA/MOTA/IDF1/IDSW/FP/FN in %."""
    if num_cores > 1 and len(tracker_names) > 1:
        # TrackEval parallelises over sequences only; with many configs it is faster to evaluate one config per core
        import multiprocessing as mpc
        args = [(gt_root, trackers_root, [t], seq_info, benchmark, 1, per_seq) for t in tracker_names]
        with mpc.get_context('fork').Pool(min(num_cores, len(tracker_names))) as pool:
            parts = pool.starmap(evaluate, args, chunksize=1)
        out = {}
        for p in parts:
            out.update(p)
        return out
    import trackeval
    ec = trackeval.Evaluator.get_default_eval_config()
    ec.update(dict(USE_PARALLEL=num_cores > 1, NUM_PARALLEL_CORES=num_cores, PRINT_RESULTS=False,
                   PRINT_CONFIG=False, TIME_PROGRESS=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False,
                   PLOT_CURVES=False, DISPLAY_LESS_PROGRESS=True, BREAK_ON_ERROR=True, LOG_ON_ERROR=None))
    dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(dict(GT_FOLDER=gt_root, TRACKERS_FOLDER=trackers_root, OUTPUT_FOLDER=os.path.join(trackers_root, '_eval'),
                   TRACKERS_TO_EVAL=tracker_names, CLASSES_TO_EVAL=['pedestrian'], BENCHMARK=benchmark,
                   SPLIT_TO_EVAL='val', SKIP_SPLIT_FOL=True, TRACKER_SUB_FOLDER='data', SEQ_INFO=dict(seq_info),
                   PRINT_CONFIG=False, DO_PREPROC=True))
    mc = {'METRICS': ['HOTA', 'CLEAR', 'Identity'], 'THRESHOLD': 0.5, 'PRINT_CONFIG': False}
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator = trackeval.Evaluator(ec)
        metrics = [trackeval.metrics.HOTA(mc), trackeval.metrics.CLEAR(mc), trackeval.metrics.Identity(mc)]
        raw, _ = evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(dc)], metrics)
    out = {}
    for tname, seqs in raw['MotChallenge2DBox'].items():
        out[tname] = {}
        keys = list(seqs.keys()) if per_seq else ['COMBINED_SEQ']
        for k in keys:
            r = seqs[k]['pedestrian']
            out[tname][k] = {
                'HOTA': 100 * float(np.mean(r['HOTA']['HOTA'])), 'DetA': 100 * float(np.mean(r['HOTA']['DetA'])),
                'AssA': 100 * float(np.mean(r['HOTA']['AssA'])), 'MOTA': 100 * float(r['CLEAR']['MOTA']),
                'IDF1': 100 * float(r['Identity']['IDF1']), 'IDSW': int(r['CLEAR']['IDSW']),
                'FP': int(r['CLEAR']['CLR_FP']), 'FN': int(r['CLEAR']['CLR_FN']), 'Frag': int(r['CLEAR']['Frag'])}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# 6. Experiment drivers (tuning grid and final evaluation)
# ----------------------------------------------------------------------------------------------------------------------
_G = {}  # process-global context for multiprocessing workers (set before forking)


def set_context(**kw):
    _G.update(kw)


def _run_config(job):
    """Worker: run one (tracker, params) on all sequences of a dataset/split, write MOT files."""
    tracker, params, ds, split, out_root, tag, interp = job
    seqs, dets, gmcs = _G['seqs'][ds], _G['dets'], _G['gmcs']
    embs = _G.get('embs') or {}
    tsec, nfr, stats = 0.0, 0, {}
    for s in seqs:
        rows, t, n = run_tracker_on_seq(tracker, params, s, dets[s.name], gmcs.get(s.name), split,
                                        embs.get(s.name) if params.get('reid') else None)
        if interp:
            rows = linear_interpolation(rows, interp)
        write_mot(rows, os.path.join(out_root, tag, 'data', f'{s.name}.txt'))
        tsec += t; nfr += n
        for k, v in LAST_STATS.get(s.name, {}).items():
            stats[k] = stats.get(k, 0) + v
    stats['track_seconds'], stats['frames_run'] = tsec, nfr
    with open(os.path.join(out_root, tag, 'stats.json'), 'w') as f:
        json.dump(stats, f)
    return tag, nfr / max(tsec, 1e-9)


def read_stats(out_root: str, tag: str) -> dict:
    fn = os.path.join(out_root, tag, 'stats.json')
    return json.load(open(fn)) if os.path.exists(fn) else {}


def run_jobs(jobs, processes=4):
    if processes <= 1:
        return [_run_config(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(processes) as pool:
        return pool.map(_run_config, jobs, chunksize=1)


def grid(base: dict, space: dict) -> List[dict]:
    keys = list(space)
    combos = []
    for vals in itertools.product(*[space[k] for k in keys]):
        p = dict(base)
        p.update(dict(zip(keys, vals)))
        # coupled thresholds (keep the papers' offsets)
        if 'det_thr' in space and 'init_thr' not in space:
            p['init_thr'] = round(p['det_thr'] + (base['init_thr'] - base['det_thr']), 3)
        if 'track_high_thresh' in space and 'new_track_thresh' not in space:
            p['new_track_thresh'] = round(p['track_high_thresh'] + 0.1, 3)
        combos.append(p)
    uniq = []
    for c in combos:
        if c not in uniq:
            uniq.append(c)
    if base not in uniq:
        uniq.insert(0, dict(base))
    return uniq


# ----------------------------------------------------------------------------------------------------------------------
# 7. Hybrid: option selection on the first half (greedy forward selection, HOTA bar)
# ----------------------------------------------------------------------------------------------------------------------
def hybrid_candidates(base: dict) -> Dict[str, List[dict]]:
    """Each optional part with a few settings. HM-IoU lowers every similarity (factor <= 1), so it is tried
    together with lower IoU gates."""
    thr = base['iou_threshold']
    return {
        'hmiou': [dict(hmiou=True, iou_threshold=round(v, 3)) for v in sorted({thr, max(0.05, thr - 0.05), max(0.05, thr - 0.1)})],
        'conf_cost': [dict(conf_cost=0.05), dict(conf_cost=0.1)],
        'cmc_full': [dict(cmc_full=True)],
        'gate_first': [dict(gate_first=True)],
        'recover_del': [dict(recover_del=True, recover_iou=0.5), dict(recover_del=True, recover_iou=0.6)],
        'out_gate': [dict(out_gate=0.2), dict(out_gate=0.3)],
    }


def select_hybrid_options(base: dict, ds: str, gt_root: str, seq_info: Dict[str, int], out_root: str,
                          processes: int = 4, bar: float = 0.10, split: str = 'tune', max_rounds: int = 6):
    """Greedy forward selection on `split` (the first half): each round tries every remaining part on top of the
    current configuration and keeps the best one only if it adds >= `bar` HOTA. Returns (best_params, log rows).
    Round 1 is also the single-part ablation (each part alone vs the CAT-equivalent base)."""
    cur = dict(base)
    log = []
    tag0 = 'r0_base'
    run_jobs([('Hybrid', cur, ds, split, out_root, tag0, 0)], 1)
    cur_hota = evaluate(gt_root, out_root, [tag0], seq_info, ds, num_cores=1)[tag0]['COMBINED_SEQ']['HOTA']
    log.append(dict(round=0, part='base (= CAT)', setting='', HOTA=cur_hota, gain=0.0, accepted=True))
    remaining = hybrid_candidates(base)
    for rnd in range(1, max_rounds + 1):
        jobs, meta = [], []
        for part, variants in remaining.items():
            for k, v in enumerate(variants):
                tag = f'r{rnd}_{part}_{k}'
                jobs.append(('Hybrid', {**cur, **v}, ds, split, out_root, tag, 0)); meta.append((part, v, tag))
        if not jobs:
            break
        run_jobs(jobs, processes)
        res = evaluate(gt_root, out_root, [m[2] for m in meta], seq_info, ds, num_cores=processes)
        best = None
        for part, v, tag in meta:
            h = res[tag]['COMBINED_SEQ']['HOTA']
            log.append(dict(round=rnd, part=part, setting=str(v), HOTA=h, gain=h - cur_hota, accepted=False))
            if best is None or h > best[0]:
                best = (h, part, v, len(log) - 1)
        if best[0] - cur_hota < bar:
            break
        cur.update(best[2]); cur_hota = best[0]; log[best[3]]['accepted'] = True
        remaining.pop(best[1])
    return cur, log


def gmc_for_split(seq: Seq, split: str, dets: Optional[Dict[int, np.ndarray]] = None, **kw) -> np.ndarray:
    """FastCMC warps for the frames of one split, in load_gmc layout (identity elsewhere)."""
    from hybrid_tracker import compute_fastcmc
    a, b = seq.split_frames(split)
    return compute_fastcmc(seq, dets, frames=range(a, b + 1), **kw)


# ----------------------------------------------------------------------------------------------------------------------
# 8. Appearance (ReID): embedding cache and selection of the appearance parts
# ----------------------------------------------------------------------------------------------------------------------
def embed_sequences(ckpt: str, seqs: List[Seq], det_cache: str, cache_dir: str, min_conf: float = 0.1,
                    nms: float = 0.7, min_score: float = 0.3, reid_kw: Optional[dict] = None,
                    device=0) -> Dict[str, Dict[int, tuple]]:
    """Embeds, once, every box the Hybrid tracker will see (score filter + NMS exactly as HybridAdapter does)
    whose score is >= min_score, spreading sequences over all GPUs like detect_sequences.
    Per frame: (n_boxes, idx of embedded boxes, float16 features (k, D), checksum of the boxes).
    Low-score boxes are left out: the tracker matches them by motion only."""
    os.makedirs(cache_dir, exist_ok=True)
    reid_kw = dict(reid_kw or {})
    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except Exception:
        n_gpu = 0
    todo = [s for s in seqs if not os.path.exists(os.path.join(cache_dir, f'{s.name}.pkl'))]
    if n_gpu > 1 and len(todo) > 1 and device == 0:
        import subprocess
        groups, loads = [[] for _ in range(n_gpu)], [0] * n_gpu
        for s in sorted(todo, key=lambda q: -q.length):
            g = int(np.argmin(loads)); groups[g].append(s); loads[g] += s.length
        procs = []
        for g, grp in enumerate(groups):
            if not grp:
                continue
            arg = pickle.dumps(dict(ckpt=ckpt, seqs=grp, det_cache=det_cache, cache_dir=cache_dir, min_conf=min_conf,
                                    nms=nms, min_score=min_score, reid_kw=reid_kw))
            code = ('import sys, pickle; sys.path.insert(0, %r); import mot_pipeline as m; '
                    'a = pickle.loads(sys.stdin.buffer.read()); m.embed_sequences(device=0, **a)'
                    % os.path.dirname(os.path.abspath(__file__)))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            p = subprocess.Popen([sys.executable, '-c', code], stdin=subprocess.PIPE, env=env)
            p.stdin.write(arg); p.stdin.close()
            procs.append(p)
            print(f'[emb] GPU{g}: {[s.name for s in grp]} ({loads[g]} frames)')
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError('embedding worker failed')
    out, emb = {}, None
    for s in seqs:
        fn = os.path.join(cache_dir, f'{s.name}.pkl')
        if os.path.exists(fn):
            with open(fn, 'rb') as f:
                out[s.name] = pickle.load(f)
            continue
        if emb is None:
            from reid_embedder import ReIDEmbedder
            emb = ReIDEmbedder(ckpt, **reid_kw)
        with open(os.path.join(det_cache, f'{s.name}.pkl'), 'rb') as f:
            raw = pickle.load(f)
        import cv2
        from concurrent.futures import ThreadPoolExecutor
        frames, t0, n_crops = {}, time.time(), 0
        fids = list(range(1, s.length + 1))
        with ThreadPoolExecutor(8) as ex:
            futs = {fr: ex.submit(cv2.imread, s.frame_path(fr)) for fr in fids[:16]}
            for i, fr in enumerate(fids):
                if i + 16 < len(fids):
                    futs[fids[i + 16]] = ex.submit(cv2.imread, s.frame_path(fids[i + 16]))
                img = futs.pop(fr).result()
                d = _prep_raw(raw.get(fr, np.zeros((0, 5), np.float32)), min_conf, nms)
                idx = np.nonzero(d[:, 4] >= min_score)[0].astype(np.int32) if len(d) else np.zeros(0, np.int32)
                e = emb.embed(img, d[idx]).astype(np.float16) if len(idx) else np.zeros((0, 512), np.float16)
                frames[fr] = (len(d), idx, e, float(d[:, :4].sum(dtype=np.float64)) if len(d) else 0.0)
                n_crops += len(idx)
        dt = time.time() - t0
        print(f'[emb] {s.name}: {n_crops} crops in {dt:.1f}s ({n_crops / dt:.0f} crops/s, {s.length / dt:.1f} FPS)')
        with open(fn, 'wb') as f:
            pickle.dump(frames, f)
        out[s.name] = frames
    return out


def reid_candidates(cal: dict) -> Dict[str, List[dict]]:
    """Appearance parts with settings on the similarity scale measured by reid_embedder.calibrate (first half):
    veto below the 5th / 10th percentile of same-person similarity, appearance weight centred on the equal-error
    threshold, relink only above the 99th percentile of different-person similarity."""
    r = lambda v: round(float(v), 3)
    relink_lo = max(cal['neg_p99'], cal['eer_threshold'])
    return {
        'app_veto': [dict(app_veto=r(cal['pos_p05'])), dict(app_veto=r(cal['pos_p10']))],
        'app_w': [dict(app_w=0.2), dict(app_w=0.4)],
        'relink': [dict(relink=True, relink_sim=r(relink_lo)),
                   dict(relink=True, relink_sim=r((relink_lo + cal['pos_median']) / 2))],
    }


def _better_idsw(res: dict, cur: dict, idsw_drop: float, hota_tol: float, idf1_tol: float, bar: float) -> bool:
    fewer = res['IDSW'] <= (1 - idsw_drop) * cur['IDSW'] and res['HOTA'] >= cur['HOTA'] - hota_tol \
        and res['IDF1'] >= cur['IDF1'] - idf1_tol
    more_acc = res['HOTA'] >= cur['HOTA'] + bar and res['IDSW'] <= cur['IDSW']
    return fewer or more_acc


def select_reid_options(base: dict, cal: dict, ds: str, gt_root: str, seq_info: Dict[str, int], out_root: str,
                        processes: int = 4, split: str = 'tune', idsw_drop: float = 0.03, hota_tol: float = 0.05,
                        idf1_tol: float = 0.1, bar: float = 0.10):
    """Greedy forward selection of the appearance parts on the FIRST half, aimed at ID switches:
    a candidate qualifies if it removes >= idsw_drop of the remaining ID switches without costing more than
    hota_tol HOTA or idf1_tol IDF1 (or if it adds >= bar HOTA without adding ID switches); the qualifying candidate
    with the fewest ID switches is kept. Then a speed stage picks the cheapest feature schedule (refresh interval,
    ambiguity margin) that keeps HOTA within hota_tol and ID switches within +2%.
    Returns (params, log rows)."""
    keys = ['HOTA', 'AssA', 'IDF1', 'MOTA', 'IDSW']

    def run(cfgs):
        jobs = [('Hybrid', p, ds, split, out_root, tag, 0) for tag, p in cfgs]
        run_jobs(jobs, processes)
        res = evaluate(gt_root, out_root, [j[5] for j in jobs], seq_info, ds, num_cores=processes)
        out = {}
        for tag, p in cfgs:
            st = read_stats(out_root, tag)
            out[tag] = {**{k: res[tag]['COMBINED_SEQ'][k] for k in keys},
                        'feat_per_det': st.get('emb_requested', 0) / max(st.get('dets', 1), 1),
                        'feat_per_frame': st.get('emb_requested', 0) / max(st.get('frames', 1), 1),
                        'relinked': st.get('relinked', 0)}
        return out

    log = []
    r0 = run([('m0_motion', {**base, 'reid': False}), ('a0_features', {**base, 'reid': True})])
    log.append(dict(stage='base', part='motion only', setting='', **r0['m0_motion'], accepted=True))
    log.append(dict(stage='base', part='features, no parts', setting='', **r0['a0_features'], accepted=True))
    cur, cur_m = {**base, 'reid': True, 'app_center': round(cal['eer_threshold'], 3)}, r0['a0_features']
    remaining = reid_candidates(cal)
    rnd = 0
    while remaining:
        rnd += 1
        cfgs, meta = [], []
        for part, variants in remaining.items():
            for k, v in enumerate(variants):
                tag = f'a{rnd}_{part}_{k}'
                cfgs.append((tag, {**cur, **v})); meta.append((part, v, tag))
        res = run(cfgs)
        best = None
        for part, v, tag in meta:
            m = res[tag]
            log.append(dict(stage=f'round {rnd}', part=part, setting=str(v), **m, accepted=False))
            if _better_idsw(m, cur_m, idsw_drop, hota_tol, idf1_tol, bar):
                if best is None or (m['IDSW'], -m['HOTA']) < (best[0]['IDSW'], -best[0]['HOTA']):
                    best = (m, part, v, len(log) - 1)
        if best is None:
            break
        cur.update(best[2]); cur_m = best[0]; log[best[3]]['accepted'] = True
        remaining.pop(best[1])
    # speed stage: fewer features for the same result
    speed = [dict(emb_every=e, ambig_margin=a) for e in (1, 3, 5) for a in (0.15, 0.08)]
    res = run([(f's_{i}', {**cur, **v}) for i, v in enumerate(speed)])
    ok = []
    for i, v in enumerate(speed):
        m = res[f's_{i}']
        log.append(dict(stage='speed', part='feature schedule', setting=str(v), **m, accepted=False))
        if m['HOTA'] >= cur_m['HOTA'] - hota_tol and m['IDSW'] <= 1.02 * cur_m['IDSW']:
            ok.append((m['feat_per_det'], -m['HOTA'], i))
    if ok:
        i = min(ok)[2]
        cur.update(speed[i]); log[len(log) - len(speed) + i]['accepted'] = True
    return cur, log


def select_stitch(params: dict, cal: dict, ds: str, gt_root: str, seq_info: Dict[str, int], out_root: str,
                  processes: int = 4, interp: int = 20, split: str = 'tune'):
    """Offline: picks stitch_sim / stitch_gap on the first half (with interpolation, as offline output is used)."""
    r = lambda v: round(float(v), 3)
    cands = [dict(stitch=False)] + [dict(stitch=True, stitch_sim=r(s), stitch_gap=g)
                                    for s in (max(cal['neg_p99'], cal['eer_threshold']), cal['pos_p25'])
                                    for g in (30, 90)]
    jobs = [('Hybrid', {**params, **c}, ds, split, out_root, f'st_{i}', interp) for i, c in enumerate(cands)]
    run_jobs(jobs, processes)
    res = evaluate(gt_root, out_root, [j[5] for j in jobs], seq_info, ds, num_cores=processes)
    rows = []
    for i, c in enumerate(cands):
        m = res[f'st_{i}']['COMBINED_SEQ']
        rows.append(dict(setting=str(c), **{k: m[k] for k in ['HOTA', 'AssA', 'IDF1', 'MOTA', 'IDSW']},
                         links=read_stats(out_root, f'st_{i}').get('stitched', 0)))
    base = rows[0]
    best = 0
    for i in range(1, len(rows)):
        m = rows[i]
        if m['HOTA'] < base['HOTA'] - 0.05 or m['IDF1'] < base['IDF1'] - 0.1 or not m['links']:
            continue
        if m['IDSW'] < rows[best]['IDSW'] or (m['IDSW'] == rows[best]['IDSW'] and m['HOTA'] > rows[best]['HOTA'] + 0.01):
            best = i
    return {**params, **cands[best]}, rows
