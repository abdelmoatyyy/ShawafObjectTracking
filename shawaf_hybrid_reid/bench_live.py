"""One live-latency measurement per process (fresh CUDA state, ReID graphs captured before the detector loads).
usage: python bench_live.py '<json config>'  -> prints one JSON line with the result.
config: clip, dataset, pipeline, params (tracker), reid (bool), graphs (bool), prefetch (bool), pipelined (bool),
        model_path, ckpt, reid_kw, n_frames, warmup.
For two GPUs the caller sets CUDA_VISIBLE_DEVICES='1,0': inside this process cuda:0 (= physical GPU 1) runs ReID
and cuda:1 (= physical GPU 0) runs the detector."""
import json
import sys
import time

import numpy as np

cfg = json.loads(sys.argv[1])
import torch  # noqa: E402
import mot_pipeline as mp  # noqa: E402
import reid_embedder  # noqa: E402
from hybrid_tracker import FastCMC, HybridTracker  # noqa: E402

two = cfg['pipelined']
reid_dev = 'cuda:0'
det_dev = 1 if two else 0
emb = None
if cfg['reid']:                                       # capture first, before anything else uses the GPU
    emb = reid_embedder.ReIDEmbedder(cfg['ckpt'], device=reid_dev, half=True, graphs=cfg['graphs'],
                                     **{**cfg['reid_kw'], 'size': tuple(cfg['reid_kw']['size'])})
graphs_ok = bool(emb is not None and emb._graphs)
import cv2  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from ultralytics import YOLO  # noqa: E402

seq = [q for q in mp.discover_sequences('/kaggle/input')[cfg['dataset']] if q.name == cfg['clip']][0]
a, _ = seq.split_frames('val')
N, W = cfg['n_frames'], cfg['warmup']
imgs = [cv2.imread(seq.frame_path(f)) for f in range(a, a + N + W)]
yolo = YOLO(cfg['model_path'])
KW = dict(imgsz=640, conf=0.05, iou=0.95, verbose=False, max_det=1000, half=False, device=det_dev)


def detect(im):
    r = yolo.predict(im, **KW)[0]
    b = r.boxes
    return (np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], 1).astype(np.float32)
            if len(b) else np.zeros((0, 5), np.float32))


p = dict(cfg['params'])
p['prefetch'] = cfg.get('prefetch', True)
HybridTracker.reset_ids()
trk, cmc = HybridTracker(seq.width, seq.height, **p), FastCMC()


def step(im, raw):
    d = mp._prep_raw(raw, p['min_conf'], p['nms'])
    H = cmc.apply(im, d[d[:, 4] > 0.5])
    if cfg['reid']:
        trk.update(d, H, None, (lambda idx, im=im, d=d: emb.embed(im, d[idx])))
    else:
        trk.update(d, H)


def loop(frames):
    if not two:
        for im in frames:
            step(im, detect(im))
        return
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(detect, frames[0])
        for k, im in enumerate(frames):
            raw = fut.result()
            if k + 1 < len(frames):
                fut = ex.submit(detect, frames[k + 1])
            step(im, raw)


loop(imgs[:W])
c0, n0 = (emb.n_crops, emb.n_calls) if emb else (0, 0)
for g in range(torch.cuda.device_count()):
    torch.cuda.synchronize(g)
t0 = time.perf_counter()
loop(imgs[W:])
for g in range(torch.cuda.device_count()):
    torch.cuda.synchronize(g)
dt = time.perf_counter() - t0
print(json.dumps({'clip': cfg['clip'], 'pipeline': cfg['pipeline'], 'FPS (measured)': round(N / dt, 1),
                  'ms/frame': round(1000 * dt / N, 1),
                  'ReID crops/frame': round(((emb.n_crops - c0) / N) if emb else 0, 1),
                  'ReID calls/frame': round(((emb.n_calls - n0) / N) if emb else 0, 2),
                  'CUDA graphs': graphs_ok}))
