"""Compute D3 scores for every video of every subset and save them to CSV.

Frame loading mirrors official data/datasets.py (read_video + set_preprocessing):
  * frames sorted by number; videos with < 8 frames are skipped (official code raises);
  * use the first 16 frames (or the first 8 if the clip has 8-15 frames);
  * crop 10 % from both ends of the longer edge, Resize(224, 224);
  * cv2.imread -> BGR order is kept (the official code never converts to RGB);
  * Normalize with ImageNet mean/std (also for CLIP/XCLIP), as in the official code.
Options for the extra experiments: --rgb (convert to RGB), --perturb blur:S | jpeg:Q,
--frames N (number of frames used).

One pass of the encoder gives zero-order features; both L2 and cosine first-order features,
and both 1st-order and 2nd-order scores, are derived from them, so a single run fills
Tables 1, 7 and 8 for that encoder.

Usage: python src/score_videos.py --frame-root F --encoder XCLIP-16 --out results/x.csv
"""
import argparse, os, re, time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from d3 import D3

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def num_key(name):
    m = re.match(r'(\d+)', name)
    return int(m.group(1)) if m else float('inf')


def crop_center_by_percentage(img, p=0.1):
    h, w = img.shape[:2]
    if w > h:
        return img[:, int(w * p): w - int(w * p)]
    return img[int(h * p): h - int(h * p), :]


def build_transform(perturb):
    ops = [A.Resize(224, 224)]
    if perturb:
        kind, val = perturb.split(':')
        val = float(val)
        if kind == 'blur' and val > 0:          # sigma = 0 means "clean" (Table 6, first column)
            ops.append(A.GaussianBlur(blur_limit=(3, 7), sigma_limit=(val, val), p=1.0))
        elif kind == 'jpeg' and val < 100:
            # official code passes quality_lower/upper, which albumentations 2.x ignores
            # (falls back to quality 99-100); quality_range applies the intended quality.
            ops.append(A.ImageCompression(quality_range=(int(val), int(val)), p=1.0))
    ops.append(A.Normalize(mean=MEAN, std=STD, max_pixel_value=255.0, p=1.0))
    return A.Compose(ops)


class Clips(Dataset):
    def __init__(self, items, perturb=None, rgb=False, n_frames=16):
        self.items, self.t, self.rgb, self.n = items, build_transform(perturb), rgb, n_frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path = self.items[i]['path']
        names = sorted(os.listdir(path), key=num_key)
        names = [n for n in names if n.endswith('.jpg')]
        k = self.n if len(names) >= self.n else 8
        frames = []
        for n in names[:k]:
            img = cv2.imread(os.path.join(path, n))
            if self.rgb:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = self.t(image=crop_center_by_percentage(img, 0.1))['image']
            frames.append(img.transpose(2, 0, 1))
        return torch.from_numpy(np.stack(frames)), i


def list_items(frame_root, real, fakes, min_frames=8, cap=None):
    """cap: keep only the same seeded sample of `cap` videos per subset that metrics.sample()
    draws (pandas .sample(n=cap, random_state=0)), so capped runs give identical metrics faster."""
    items, skipped = [], {}
    for subset in [real] + fakes:
        d = Path(frame_root) / subset
        sub = []
        for v in sorted(p for p in d.iterdir() if p.is_dir()):
            n = sum(1 for f in os.listdir(v) if f.endswith('.jpg'))
            if n < min_frames:
                skipped[subset] = skipped.get(subset, 0) + 1
                continue
            sub.append({'subset': subset, 'video': v.name, 'label': int(subset != real),
                        'path': str(v), 'n_frames': n})
        if cap and len(sub) > cap:
            sub = pd.DataFrame(sub).sample(n=cap, random_state=0).to_dict('records')
        items += sub
    return items, skipped


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame-root', required=True)
    ap.add_argument('--real', default='real_MSRVTT')
    ap.add_argument('--fakes', nargs='+', default=['Crafter', 'Gen2', 'HotShot', 'Lavie', 'ModelScope',
                                                   'MoonValley', 'MorphStudio', 'Show_1', 'Sora', 'WildScrape'])
    ap.add_argument('--encoder', default='XCLIP-16')
    ap.add_argument('--perturb', default=None)
    ap.add_argument('--rgb', action='store_true')
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--cap', type=int, default=None, help='max videos per subset (official max_len=1000)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    items, skipped = list_items(a.frame_root, a.real, a.fakes, min_frames=8, cap=a.cap)
    print(f'{len(items)} videos; skipped (<8 frames): {skipped}', flush=True)

    model = D3(a.encoder, 'l2').cuda()
    loader = DataLoader(Clips(items, a.perturb, a.rgb, a.frames), batch_size=1, shuffle=False,
                        num_workers=a.workers, pin_memory=True,
                        worker_init_fn=lambda w: np.random.seed(a.seed + w))
    rows = []
    torch.cuda.synchronize(); t0 = time.time()
    for x, idx in loader:
        f0 = model.features(x.cuda(non_blocking=True))
        r = dict(items[int(idx)])
        for dist in ('l2', 'cos'):
            f1 = D3.first_order(f0, dist)
            f2 = f1[:, 1:] - f1[:, :-1]
            r[f'score2_{dist}'] = float(f2.std(dim=1))
            r[f'score1_{dist}'] = float(f1.std(dim=1))
        r['frames_used'] = x.shape[1]
        rows.append(r)
        if len(rows) % 1000 == 0:
            print(f'{len(rows)}/{len(items)}  {time.time() - t0:.0f}s', flush=True)
    torch.cuda.synchronize(); elapsed = time.time() - t0
    df = pd.DataFrame(rows).drop(columns=['path'])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f'saved {a.out}: {len(df)} videos in {elapsed:.1f}s '
          f'({1000 * elapsed / len(df):.1f}s per 1000 videos, incl. JPEG decoding)', flush=True)
