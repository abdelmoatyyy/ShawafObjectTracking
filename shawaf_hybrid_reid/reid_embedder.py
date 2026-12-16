"""
reid_embedder.py - appearance features for ShawafHybrid from the ReID team's checkpoints.

Source: Hugging Face bucket reid-research-hub/reid-loss-study-live (v3 50-epoch ReID loss study, FastReID format).
Default model: 03_backbones_R0/OSNet_R0/seed2/model_best.pth (validation metric 85.65; ResNet R0 is 86.25 but its
checkpoint is 6x larger and the backbone ~10x heavier, so OSNet is the speed pick).

Architecture, read from the checkpoint's parameter names (FastReID "Baseline"):
  backbone  = OSNet-AIN x1.0 (torchreid osnet_ain_x1_0 layout, channels 64/256/384/512, no fc)
  heads     = GeM pooling (learned p) -> BatchNorm neck -> 512-d embedding   (classifier weights ignored)
The weights load with strict=True, so any architecture mismatch stops the run instead of producing bad features.

Preprocessing is not stored in the checkpoint. FastReID's defaults are RGB, ImageNet mean/std and 256x128, and
FastReID returns the feature after the BN neck only if NECK_FEAT="after". `calibrate()` picks colour order, input
height and before/after-neck feature on ground-truth identities of the FIRST half only (verification ROC AUC).

Crops are cut on the GPU with roi_align (one upload per frame), so a frame with hundreds of people costs one
small kernel instead of hundreds of CPU resizes.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

BUCKET_URL = 'https://huggingface.co/buckets/reid-research-hub/reid-loss-study-live/resolve/'
DEFAULT_CKPT = '03_backbones_R0/OSNet_R0/seed2/model_best.pth'
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------------------------------
# download
# ----------------------------------------------------------------------------------------------------------------------
def download(rel_path: str = DEFAULT_CKPT, dst_dir: str = '/kaggle/working/reid', token: Optional[str] = None) -> str:
    """Downloads a checkpoint from the bucket and checks its size and sha256 against the run's best.json."""
    import requests
    os.makedirs(dst_dir, exist_ok=True)
    hdr = {'Authorization': f'Bearer {token}'} if token else {}
    meta_url = BUCKET_URL + os.path.dirname(rel_path) + '/best.json'
    meta = requests.get(meta_url, headers=hdr, timeout=60).json()
    dst = os.path.join(dst_dir, rel_path.replace('/', '__'))
    if not (os.path.exists(dst) and os.path.getsize(dst) == meta['size']):
        with requests.get(BUCKET_URL + rel_path, headers=hdr, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(dst + '.part', 'wb') as f:
                for chunk in r.iter_content(1 << 22):
                    f.write(chunk)
        os.replace(dst + '.part', dst)
    h = hashlib.sha256()
    with open(dst, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    if h.hexdigest() != meta['sha256']:
        raise RuntimeError(f'sha256 mismatch for {rel_path}: {h.hexdigest()} != {meta["sha256"]}')
    with open(dst + '.json', 'w') as f:
        json.dump(meta, f, indent=1)
    return dst


# ----------------------------------------------------------------------------------------------------------------------
# OSNet-AIN x1.0 (same module names as torchreid osnet_ain / FastReID osnet, so the checkpoint loads strictly)
# ----------------------------------------------------------------------------------------------------------------------
def build_osnet_ain_x1_0():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ConvLayer(nn.Module):
        def __init__(self, cin, cout, k, stride=1, padding=0, IN=False):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False)
            self.bn = nn.InstanceNorm2d(cout, affine=True) if IN else nn.BatchNorm2d(cout)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, 1, bias=False)
            self.bn = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class Conv1x1Linear(nn.Module):
        def __init__(self, cin, cout, bn=True):
            super().__init__()
            self.conv = nn.Conv2d(cin, cout, 1, bias=False)
            self.bn = nn.BatchNorm2d(cout) if bn else None

        def forward(self, x):
            x = self.conv(x)
            return self.bn(x) if self.bn is not None else x

    class LightConv3x3(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
            self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
            self.bn = nn.BatchNorm2d(cout)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.bn(self.conv2(self.conv1(x))))

    class LightConvStream(nn.Module):
        def __init__(self, cin, cout, depth):
            super().__init__()
            self.layers = nn.Sequential(*([LightConv3x3(cin, cout)] + [LightConv3x3(cout, cout) for _ in range(depth - 1)]))

        def forward(self, x):
            return self.layers(x)

    class ChannelGate(nn.Module):
        def __init__(self, c, reduction=16):
            super().__init__()
            self.global_avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Conv2d(c, c // reduction, 1, bias=True)
            self.relu = nn.ReLU()
            self.fc2 = nn.Conv2d(c // reduction, c, 1, bias=True)
            self.gate_activation = nn.Sigmoid()

        def forward(self, x):
            g = self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))
            return x * g

    class OSBlock(nn.Module):
        def __init__(self, cin, cout, reduction=4, T=4):
            super().__init__()
            mid = cout // reduction
            self.conv1 = Conv1x1(cin, mid)
            self.conv2 = nn.ModuleList([LightConvStream(mid, mid, t) for t in range(1, T + 1)])
            self.gate = ChannelGate(mid)
            self.conv3 = Conv1x1Linear(mid, cout)
            self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None

        def forward(self, x):
            identity = x
            x1 = self.conv1(x)
            x2 = 0
            for c in self.conv2:
                x2 = x2 + self.gate(c(x1))
            x3 = self.conv3(x2)
            if self.downsample is not None:
                identity = self.downsample(identity)
            return F.relu(x3 + identity)

    class OSBlockINin(nn.Module):
        def __init__(self, cin, cout, reduction=4, T=4):
            super().__init__()
            mid = cout // reduction
            self.conv1 = Conv1x1(cin, mid)
            self.conv2 = nn.ModuleList([LightConvStream(mid, mid, t) for t in range(1, T + 1)])
            self.gate = ChannelGate(mid)
            self.conv3 = Conv1x1Linear(mid, cout, bn=False)
            self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
            self.IN = nn.InstanceNorm2d(cout, affine=True)

        def forward(self, x):
            identity = x
            x1 = self.conv1(x)
            x2 = 0
            for c in self.conv2:
                x2 = x2 + self.gate(c(x1))
            x3 = self.IN(self.conv3(x2))
            if self.downsample is not None:
                identity = self.downsample(identity)
            return F.relu(x3 + identity)

    class OSNetAIN(nn.Module):
        def __init__(self, channels=(64, 256, 384, 512)):
            super().__init__()
            blocks = [[OSBlockINin, OSBlockINin], [OSBlock, OSBlockINin], [OSBlockINin, OSBlock]]
            self.conv1 = ConvLayer(3, channels[0], 7, stride=2, padding=3, IN=True)
            self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
            self.conv2 = self._layer(blocks[0], channels[0], channels[1])
            self.pool2 = nn.Sequential(Conv1x1(channels[1], channels[1]), nn.AvgPool2d(2, stride=2))
            self.conv3 = self._layer(blocks[1], channels[1], channels[2])
            self.pool3 = nn.Sequential(Conv1x1(channels[2], channels[2]), nn.AvgPool2d(2, stride=2))
            self.conv4 = self._layer(blocks[2], channels[2], channels[3])
            self.conv5 = Conv1x1(channels[3], channels[3])

        @staticmethod
        def _layer(blocks, cin, cout):
            return nn.Sequential(*([blocks[0](cin, cout)] + [b(cout, cout) for b in blocks[1:]]))

        def forward(self, x):
            x = self.maxpool(self.conv1(x))
            x = self.pool2(self.conv2(x))
            x = self.pool3(self.conv3(x))
            return self.conv5(self.conv4(x))

    return OSNetAIN()


def load_checkpoint(path: str):
    """Returns (backbone, gem_p, neck_bn) with the checkpoint's weights; raises on any key/shape mismatch."""
    import torch
    from torch import nn
    ck = torch.load(path, map_location='cpu', weights_only=False)   # the team's own FastReID checkpoint
    state = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    bb = {k[len('backbone.'):]: v for k, v in state.items() if k.startswith('backbone.')}
    backbone = build_osnet_ain_x1_0()
    backbone.load_state_dict(bb, strict=True)
    p = state['heads.pool_layer.p'].float().reshape(1)
    neck = nn.BatchNorm2d(int(state['heads.bottleneck.0.weight'].numel()))
    neck.load_state_dict({k[len('heads.bottleneck.0.'):]: v for k, v in state.items()
                          if k.startswith('heads.bottleneck.0.')}, strict=True)
    other = sorted({k.split('.')[0] + '.' + k.split('.')[1] for k in state if not k.startswith('backbone.')})
    print(f'[reid] loaded {path}: {len(bb)} backbone tensors, GeM p={float(p):.3f}, '
          f'neck dim {neck.num_features}; other keys: {other}')
    return backbone, p, neck


# ----------------------------------------------------------------------------------------------------------------------
# embedder
# ----------------------------------------------------------------------------------------------------------------------
class ReIDEmbedder:
    """embed(frame_bgr, boxes_xyxy) -> (k, 512) float32 L2-normalised features.

    size=(H, W) network input; rgb: feed RGB (FastReID default) or BGR; neck: 'after' (BN-neck output) or 'before'
    (pooled feature); half: FP16 backbone (pooling and neck in FP32)."""

    def __init__(self, ckpt: str, device: str = 'cuda', half: bool = True, size: Tuple[int, int] = (256, 128),
                 rgb: bool = True, neck: str = 'after', max_batch: int = 512, graphs: bool = False,
                 buckets=(4, 8, 16, 32, 64, 128), channels_last: bool = True):
        import torch
        self.torch = torch
        self.dev = torch.device(device if torch.cuda.is_available() or device == 'cpu' else 'cpu')
        self.half = bool(half and self.dev.type == 'cuda')
        self.backbone, p, self.neck = load_checkpoint(ckpt)
        self.backbone = self.backbone.to(self.dev).eval()
        if self.half:
            self.backbone = self.backbone.half()
        self.channels_last = bool(channels_last and self.dev.type == 'cuda')
        if self.channels_last:
            self.backbone = self.backbone.to(memory_format=torch.channels_last)
        self.neck = self.neck.to(self.dev).eval()
        self.p = p.to(self.dev)
        self.size, self.rgb, self.neck_mode, self.max_batch = tuple(size), rgb, neck, max_batch
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.dev).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(IMAGENET_STD, device=self.dev).view(1, 3, 1, 1) * 255
        self.n_crops = 0
        self.n_calls = 0
        self._graphs = {}
        if graphs and self.dev.type == 'cuda':
            torch.backends.cudnn.benchmark = True
            try:
                self._capture(sorted(buckets))
            except Exception as e:                                      # never fail the run because of graphs
                print(f'[reid] CUDA graph capture failed ({type(e).__name__}: {e}); using eager mode')
                self._graphs = {}

    # ---- CUDA graphs: one captured network per batch size bucket (removes Python / launch overhead) ----
    def _net(self, x):
        """normalised input (B,3,H,W) -> (B,512) L2-normalised features of self.neck_mode."""
        torch = self.torch
        fmap = self.backbone(x).float()
        p = self.p.clamp(min=1.0)
        pooled = fmap.clamp(min=1e-6).pow(p).mean(dim=(2, 3), keepdim=True).pow(1.0 / p)
        f = self.neck(pooled) if self.neck_mode == 'after' else pooled
        return torch.nn.functional.normalize(f.flatten(1), dim=1)

    def _capture(self, buckets):
        torch = self.torch
        dt = torch.float16 if self.half else torch.float32
        H, W = self.size
        with torch.cuda.device(self.dev), torch.no_grad():
            for B in buckets:
                x = torch.zeros(B, 3, H, W, device=self.dev, dtype=dt)          # no RNG near the capture
                if self.channels_last:
                    x = x.contiguous(memory_format=torch.channels_last)
                s = torch.cuda.Stream(self.dev)
                s.wait_stream(torch.cuda.current_stream(self.dev))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._net(x)
                torch.cuda.current_stream(self.dev).wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = self._net(x)
                self._graphs[B] = (g, x, out)
            # equality check: graph replay vs eager on the same random input
            B = buckets[len(buckets) // 2]
            g, x, out = self._graphs[B]
            ramp = torch.arange(x.numel(), device=self.dev, dtype=torch.float32).reshape(x.shape)
            x.copy_(torch.sin(ramp * 0.37).to(x.dtype))
            g.replay(); torch.cuda.synchronize(self.dev)
            ref = self._net(x)
            diff = float((out - ref).abs().max())
        print(f'[reid] CUDA graphs captured for batch sizes {buckets}; max |graph - eager| = {diff:.2e}')
        if diff > 1e-2:
            raise RuntimeError(f'graph output differs from eager by {diff}')

    def _run_graph(self, x):
        """x: (k,3,H,W) normalised; pads into the smallest bucket >= k (bigger k: split into max buckets)."""
        torch = self.torch
        outs, i, k = [], 0, len(x)
        bmax = max(self._graphs)
        while i < k:
            n = min(k - i, bmax)
            B = min(b for b in self._graphs if b >= n)
            g, xin, out = self._graphs[B]
            xin[:n].copy_(x[i:i + n])
            g.replay()
            outs.append(out[:n].clone())
            i += n
        return torch.cat(outs)

    def _crops(self, frame_bgr: np.ndarray, boxes: np.ndarray, size=None, rgb=None):
        """(k, 3, H, W) float32 crops, cut and resized on the GPU (roi_align, bilinear)."""
        import torchvision
        torch = self.torch
        size = size or self.size
        rgb = self.rgb if rgb is None else rgb
        # the tracker may ask for features several times per frame: upload each frame to the GPU only once
        key = (id(frame_bgr), frame_bgr.shape, int(frame_bgr[::97, ::89].sum()), rgb)
        if getattr(self, '_img_key', None) == key:
            img = self._img
        else:
            img = torch.from_numpy(np.ascontiguousarray(frame_bgr)).to(self.dev, non_blocking=True)
            img = img.permute(2, 0, 1).unsqueeze(0).float()                # 1x3xHxW, BGR, 0..255
            if rgb:
                img = img[:, [2, 1, 0]]
            self._img_key, self._img = key, img
        h, w = frame_bgr.shape[:2]
        b = np.asarray(boxes, np.float32)[:, :4].copy()
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w - 1)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h - 1)
        b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 2)
        b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 2)
        rois = torch.from_numpy(np.hstack([np.zeros((len(b), 1), np.float32), b])).to(self.dev)
        return torchvision.ops.roi_align(img, rois, output_size=size, spatial_scale=1.0, sampling_ratio=2,
                                         aligned=True)

    def _features(self, crops, neck_mode=None):
        torch = self.torch
        x = (crops - self.mean) / self.std
        if self.half:
            x = x.half()
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        fmap = self.backbone(x).float()
        p = self.p.clamp(min=1.0)
        pooled = fmap.clamp(min=1e-6).pow(p).mean(dim=(2, 3), keepdim=True).pow(1.0 / p)   # GeM
        neck_mode = neck_mode or self.neck_mode
        out = {}
        if neck_mode in ('before', 'both'):
            out['before'] = torch.nn.functional.normalize(pooled.flatten(1), dim=1)
        if neck_mode in ('after', 'both'):
            out['after'] = torch.nn.functional.normalize(self.neck(pooled).flatten(1), dim=1)
        return out

    def embed(self, frame_bgr: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        torch = self.torch
        if len(boxes) == 0:
            return np.zeros((0, 512), np.float32)
        self.n_calls += 1
        self.n_crops += len(boxes)
        if self._graphs:
            with torch.cuda.device(self.dev), torch.no_grad():
                crops = self._crops(frame_bgr, boxes)
                x = (crops - self.mean) / self.std
                x = x.half() if self.half else x
                if self.channels_last:
                    x = x.contiguous(memory_format=torch.channels_last)
                return self._run_graph(x).float().cpu().numpy()
        outs = []
        with torch.inference_mode():
            for i in range(0, len(boxes), self.max_batch):
                f = self._features(self._crops(frame_bgr, boxes[i:i + self.max_batch]))
                outs.append(f[self.neck_mode])
        return torch.cat(outs).float().cpu().numpy()

    def embed_variants(self, frame_bgr, boxes, sizes, colours) -> Dict[tuple, np.ndarray]:
        """All preprocessing variants at once, for calibration: {(size, rgb, neck): (k, 512)}."""
        torch = self.torch
        res = {}
        with torch.inference_mode():
            for size in sizes:
                for rgb in colours:
                    f = self._features(self._crops(frame_bgr, boxes, size=size, rgb=rgb), 'both')
                    for nk, v in f.items():
                        res[(tuple(size), rgb, nk)] = v.float().cpu().numpy()
        return res


# ----------------------------------------------------------------------------------------------------------------------
# calibration on first-half ground truth
# ----------------------------------------------------------------------------------------------------------------------
def _read_gt(seq_path: str) -> np.ndarray:
    g = np.loadtxt(os.path.join(seq_path, 'gt', 'gt.txt'), delimiter=',', ndmin=2)
    keep = (g[:, 6] == 1) & (g[:, 7] == 1) & (g[:, 8] >= 0.6) & (g[:, 5] >= 64)     # visible pedestrians
    return g[keep]


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    s = np.concatenate([pos, neg])
    r = np.empty(len(s)); r[np.argsort(s, kind='mergesort')] = np.arange(1, len(s) + 1)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibrate(emb: ReIDEmbedder, seqs, split: str = 'tune', every: int = 15, max_per_frame: int = 40,
              gaps=(5, 30), sizes=((256, 128), (384, 128)), colours=(True, False), seed: int = 0):
    """Verification test of every preprocessing variant on GT people of `split` (first half only).
    Returns (table rows, {(size, colour, neck): similarity statistics}); the caller picks the variant with the
    highest AUC and uses its statistics to place the tracker's appearance thresholds.
    Positive pair = same identity 5..30 frames apart (what a track sees after a short occlusion);
    negative pair = two different identities from the same sequence."""
    import cv2
    rng = np.random.default_rng(seed)
    feats: Dict[tuple, List[np.ndarray]] = {}
    meta = []                                                          # (seq index, frame, id)
    for si, s in enumerate(seqs):
        a, b = s.split_frames(split)
        g = _read_gt(s.path)
        g = g[(g[:, 0] >= a) & (g[:, 0] <= b)]
        for f in range(a, b + 1, every):
            r = g[g[:, 0] == f]
            if len(r) > max_per_frame:
                r = r[rng.choice(len(r), max_per_frame, replace=False)]
            for ff, rr in [(f, r), (f + gaps[0], g[(g[:, 0] == f + gaps[0]) & np.isin(g[:, 1], r[:, 1])]),
                           (f + gaps[1], g[(g[:, 0] == f + gaps[1]) & np.isin(g[:, 1], r[:, 1])])]:
                if not len(rr) or ff > b:
                    continue
                img = cv2.imread(s.frame_path(int(ff)))
                boxes = np.column_stack([rr[:, 2], rr[:, 3], rr[:, 2] + rr[:, 4], rr[:, 3] + rr[:, 5]])
                for k, v in emb.embed_variants(img, boxes, sizes, colours).items():
                    feats.setdefault(k, []).append(v)
                meta += [(si, int(ff), int(i)) for i in rr[:, 1]]
    meta = np.array(meta)
    key = meta[:, 0] * 100000 + meta[:, 2]                              # identity key per sequence
    pos_i, pos_j = [], []
    for u in np.unique(key):
        idx = np.nonzero(key == u)[0]
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if gaps[0] <= abs(meta[idx[j], 1] - meta[idx[i], 1]) <= gaps[1]:
                    pos_i.append(idx[i]); pos_j.append(idx[j])
    pos_i, pos_j = np.array(pos_i), np.array(pos_j)
    n_neg = max(5 * len(pos_i), 20000)
    ni, nj = rng.integers(0, len(meta), n_neg), rng.integers(0, len(meta), n_neg)
    ok = (meta[ni, 0] == meta[nj, 0]) & (key[ni] != key[nj])
    ni, nj = ni[ok], nj[ok]
    rows, all_stats = [], {}
    for k, parts in feats.items():
        F = np.vstack(parts)
        sp = (F[pos_i] * F[pos_j]).sum(1)
        sn = (F[ni] * F[nj]).sum(1)
        st = _sim_stats(sp, sn)
        name = (f'{k[0][0]}x{k[0][1]}', 'RGB' if k[1] else 'BGR', k[2])
        all_stats[name] = st
        rows.append(dict(size=name[0], colour=name[1], feature=name[2] + ' neck', AUC=round(st['auc'], 4),
                         EER=round(st['eer'], 4), pos_median=round(st['pos_median'], 3),
                         neg_median=round(st['neg_median'], 3), n_pos=len(sp), n_neg=len(sn)))
    return rows, all_stats


def _sim_stats(sp: np.ndarray, sn: np.ndarray) -> dict:
    """AUC, equal-error threshold and percentiles of same-person (sp) / different-person (sn) similarities."""
    ths = np.linspace(-0.2, 1.0, 241)
    far = np.array([(sn >= t).mean() for t in ths]); frr = np.array([(sp < t).mean() for t in ths])
    i = int(np.argmin(np.abs(far - frr)))
    return dict(auc=_auc(sp, sn), eer_threshold=float(ths[i]), eer=float((far[i] + frr[i]) / 2),
                pos_p05=float(np.percentile(sp, 5)), pos_p10=float(np.percentile(sp, 10)),
                pos_p25=float(np.percentile(sp, 25)), pos_median=float(np.median(sp)),
                neg_p90=float(np.percentile(sn, 90)), neg_p99=float(np.percentile(sn, 99)),
                neg_median=float(np.median(sn)))
