"""Frozen foundation-model embeddings for the baseline detectors of the conference paper.

For every format-matched clip (256x256, 24 fps, same clips as the noise features) we decode the first 32
frames and keep 8 evenly spaced ones (0, 4, ..., 28). Three frozen encoders are applied:
  clip   openai/clip-vit-base-patch16   projected image embedding per frame        (8 x 512)
  dino   facebook/dinov2-base           CLS token per frame                        (8 x 768)
  xclip  microsoft/xclip-base-patch16   video embedding of the 8 frames (MIT pooled) (512)
Output: results/emb_<cond>.npz with subset, stem and the three arrays (float16).
Run (thesis venv):  python conference_paper/code/embed_baselines.py --clips <a3_clips> --cond crf23
"""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, CLIPVisionModelWithProjection, XCLIPModel

N, IDX, S = 32, list(range(0, 32, 4)), 256
HUB = Path.home() / '.cache' / 'huggingface' / 'hub'
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def local(name):
    """Directory with config.json + model.safetensors (the cache keeps them in different snapshots)."""
    snaps = HUB / f'models--{name.replace("/", "--")}' / 'snapshots'
    d = Path(__file__).resolve().parents[1] / 'results' / '.models' / name.replace('/', '--')
    d.mkdir(parents=True, exist_ok=True)
    for f in ('config.json', 'model.safetensors'):
        src = next(snaps.glob(f'*/{f}'))
        if not (d / f).exists():
            (d / f).symlink_to(src.resolve())
    return d


def prep(frames, mode, dev):
    """frames: uint8 (B,256,256,3). clip: bicubic resize to 224 (shortest side; clips are square).
    dino: centre crop 224 (DINOv2 processor: resize 256, crop 224). Both normalised."""
    x = torch.from_numpy(frames).to(dev).permute(0, 3, 1, 2).float() / 255
    if mode == 'clip':
        x = F.interpolate(x, size=224, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
        m, s = CLIP_MEAN, CLIP_STD
    else:
        x = x[:, :, 16:240, 16:240]
        m, s = IN_MEAN, IN_STD
    m, s = torch.tensor(m, device=dev).view(1, 3, 1, 1), torch.tensor(s, device=dev).view(1, 3, 1, 1)
    return ((x - m) / s).half()


def read_rgb(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-frames:v', str(N), '-f', 'rawvideo',
                          '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8)
    n = fr.size // (S * S * 3)
    if n < N:
        return None
    return fr[:n * S * S * 3].reshape(n, S, S, 3)[IDX]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', type=Path, required=True)
    ap.add_argument('--cond', default='crf23')
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'results')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = 'cuda'
    man = pd.read_csv(a.clips / 'manifest.csv')
    man = man[man.ok == True]                                             # noqa: E712
    items = [(r.subset, r.stem, a.clips / a.cond / r.subset / f'{r.stem}.mp4') for r in man.itertuples()]
    items = [it for it in items if it[2].exists()]
    if a.limit:
        items = items[:a.limit]
    print(a.cond, len(items), 'clips', flush=True)

    clip_m = CLIPVisionModelWithProjection.from_pretrained(local('openai/clip-vit-base-patch16')).to(dev).half().eval()
    dino_m = AutoModel.from_pretrained(local('facebook/dinov2-base')).to(dev).half().eval()
    xc_m = XCLIPModel.from_pretrained(local('microsoft/xclip-base-patch16')).to(dev).half().eval()

    keep, E = [], {'clip': [], 'dino': [], 'xclip': []}
    with ThreadPoolExecutor(16) as pool:
        for b0 in range(0, len(items), a.batch):
            chunk = items[b0:b0 + a.batch]
            frames = list(pool.map(lambda it: read_rgb(it[2]), chunk))
            ok = [(it, f) for it, f in zip(chunk, frames) if f is not None]
            if not ok:
                continue
            imgs = np.concatenate([f for _, f in ok])                    # B*8 frames
            with torch.no_grad():
                px = prep(imgs, 'clip', dev)
                ce = clip_m(pixel_values=px).image_embeds.float().cpu().numpy().reshape(len(ok), 8, -1)
                xe = xc_m.get_video_features(pixel_values=px.view(len(ok), 8, *px.shape[1:]))
                xe = (xe.pooler_output if hasattr(xe, 'pooler_output') else xe).float().cpu().numpy()
                dp = prep(imgs, 'dino', dev)
                de = dino_m(pixel_values=dp).pooler_output.float().cpu().numpy().reshape(len(ok), 8, -1)
            keep += [it[:2] for it, _ in ok]
            E['clip'].append(ce.astype(np.float16))
            E['dino'].append(de.astype(np.float16))
            E['xclip'].append(xe.astype(np.float16))
            if (b0 // a.batch) % 20 == 0:
                print(f'{b0 + len(chunk)}/{len(items)}', flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / f'emb_{a.cond}.npz', subset=np.array([k[0] for k in keep]),
             stem=np.array([k[1] for k in keep]), **{k: np.concatenate(v) for k, v in E.items()})
    print('done', len(keep), flush=True)


if __name__ == '__main__':
    main()
