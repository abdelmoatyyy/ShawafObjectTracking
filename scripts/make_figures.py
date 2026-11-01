import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
INK, INK2, GRID, ACC, GREY = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#a9a8a3'
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'assets')
TR = ['ByteTrack', 'TrackTrack', 'CAT', 'BoT-SORT']
shade = {'ByteTrack': '#c9c8c3', 'TrackTrack': '#a9a8a3', 'BoT-SORT': '#7d7c77', 'CAT': ACC}

# 1. pipeline diagram
fig, ax = plt.subplots(figsize=(11.5, 4.2)); ax.set_xlim(0, 115); ax.set_ylim(-8, 36); ax.axis('off')
def box(x, y, w, h, title, sub='', fc='#f4f3f0', ec='#c9c8c3', tc=INK, fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2 + (2 if sub else 0), title, ha='center', va='center', fontsize=fs, fontweight='bold', color=tc)
    if sub: ax.text(x + w / 2, y + h / 2 - 2.6, sub, ha='center', va='center', fontsize=8.3, color=INK2)
def arrow(x0, y0, x1, y1, ls='-'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.3, ls=ls))
box(1, 13, 14, 10, 'Frames', 'MOT17 / MOT20')
box(20, 13, 17, 10, 'YOLO detector', 'person, 640 px, T4')
box(42, 13, 18, 10, 'Detection cache', 'conf ≥ 0.05, NMS 0.95')
for i, t in enumerate(TR):
    y = 29 - i * 7.5
    box(67, y, 17, 5.5, t, fc='#e8f1fb' if t == 'CAT' else '#f4f3f0', ec=ACC if t == 'CAT' else '#c9c8c3')
    arrow(60.8, 18, 66.4, y + 2.75); arrow(84.6, y + 2.75, 89.4, 18)
box(64, -7, 23, 6.5, 'Shared CMC', 'sparse optical flow', fc='#ffffff', fs=9.5)
arrow(75.5, 0, 75.5, 6.6, ls='--')
ax.text(89, -3.8, 'used by TrackTrack, CAT, BoT-SORT', fontsize=8.3, color=INK2, va='center')
box(90, 13, 23, 10, 'TrackEval', 'HOTA · MOTA · IDF1')
arrow(15.6, 18, 19.4, 18); arrow(37.6, 18, 41.4, 18)
ax.text(1, 33, 'Every tracker receives identical detections and camera-motion estimates', fontsize=9.5, color=INK2)
plt.savefig(f'{OUT}/pipeline.png', dpi=160, bbox_inches='tight', facecolor='white'); plt.close()

# 2. HOTA comparison (tuned, online) - dot plot (axis does not start at zero, so no bars)
rows = list(csv.DictReader(open(os.path.join(ROOT, 'results', 'mot_val_half.csv'))))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, ds in zip(axes, ['MOT17', 'MOT20']):
    vals = {r['tracker']: float(r['HOTA']) for r in rows if r['dataset'] == ds and r['setting'] == 'tuned'}
    order = sorted(TR, key=lambda t: vals[t])
    for i, t in enumerate(order):
        ax.plot([min(vals.values()) - 1.5, vals[t]], [i, i], color=GRID, lw=1.5, zorder=1)
        ax.scatter(vals[t], i, s=110 if t == 'CAT' else 80, color=shade[t], zorder=3, edgecolor='white', lw=1.5)
        ax.text(vals[t] + 0.25, i, f'{vals[t]:.2f}', va='center', fontsize=10, color=INK, fontweight='bold' if t == 'CAT' else 'normal')
    ax.set_xlim(min(vals.values()) - 1.5, max(vals.values()) + 1.6)
    ax.set_yticks(range(4), order); ax.tick_params(length=0); ax.set_ylim(-0.6, 3.6)
    ax.set_title(f'{ds} (validation half)', loc='left', fontsize=11, color=INK)
    ax.spines['left'].set_visible(False); ax.set_xlabel('HOTA', color=INK2, fontsize=9)
fig.suptitle('CAT has the highest HOTA on both datasets (tuned thresholds, online)', x=0.01, ha='left', fontsize=12.5, fontweight='bold', color=INK)
plt.tight_layout(rect=(0, 0, 1, 0.92)); plt.savefig(f'{OUT}/hota_comparison.png', dpi=160, facecolor='white'); plt.close()

# 3. latency end-to-end FPS
lat = list(csv.DictReader(open(os.path.join(ROOT, 'results', 'latency', 'latency_end_to_end.csv'))))
clips = ['MOT17-04', 'MOT17-13', 'MOT20-05']
fig, ax = plt.subplots(figsize=(11, 3.8)); bw = 0.19
for j, t in enumerate(TR):
    v = [float(next(r for r in lat if r['clip'] == c and r['tracker'] == t)['end_to_end_fps']) for c in clips]
    xs = [i + (j - 1.5) * bw for i in range(3)]
    ax.bar(xs, v, bw * 0.92, color=shade[t], label=t)
    for x, val in zip(xs, v): ax.text(x, val + 0.8, f'{val:.0f}', ha='center', fontsize=8.5, color=INK)
ax.set_xticks(range(3), ['MOT17-04\nstatic crowd', 'MOT17-13\nmoving camera', 'MOT20-05\ndense crowd']); ax.set_ylim(0, 78)
ax.axhline(25, color=INK2, lw=1, ls='--'); ax.text(-0.5, 26, '25 FPS', fontsize=8.5, color=INK2, ha='left')
ax.set_ylabel('end-to-end FPS', color=INK2); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(frameon=False, ncol=4, loc='upper right', bbox_to_anchor=(1, 1.02))
ax.set_title('End-to-end speed on a Tesla T4: detector (FP32) + live CMC + tracker, batch 1 (ByteTrack has no CMC)', loc='left', fontsize=12, fontweight='bold', color=INK)
plt.tight_layout(); plt.savefig(f'{OUT}/latency_fps.png', dpi=160, facecolor='white'); plt.close()
print('ok')
