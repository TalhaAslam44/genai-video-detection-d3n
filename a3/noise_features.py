"""Assignment 3, step 3: training-free sensor-noise consistency features per clip (research proposal Sec. 7.3).

Input: format-matched clips (256x256, 24 fps, from make_clips.py). The first 32 frames are converted to grey,
each is denoised once with the wavelet filter of the PRNU reference implementation (Politecnico di Milano,
third_party/prnu-python) and the residual R_t = I_t - F(I_t) is kept.

Features (one row per clip):
  fp_stab     NCC of the MLE fixed-pattern estimates K_A (frames 0-15) and K_B (frames 16-31)
  fp_peak     peak / median of the power spectrum of K (all 32 frames); periodic peaks = up-sampling grids
  fp_flat     spectral flatness of K (white sensor noise is flat)
  tn_ratio    median_t var(R_t - R_t+1) / (var R_t + var R_t+1): share of the residual that is new each frame
  ni_slope    median_t slope of log residual variance vs log intensity over 8 intensity bins (shot noise > 0)
  ni_var      proposal Eq. 2: per bin std/mean of the residual variance inside 8-frame windows, mean over bins,
              median over windows
  res_std     median_t residual standard deviation (noise level)
  pix_motion  median_t mean |F(I_t) - F(I_t+1)| of the denoised frames (scene motion)
"""
import argparse
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'third_party' / 'prnu-python'))
import prnu  # noqa: E402

N, SZ = 32, 256
f = np.fft.fftfreq(SZ)
NOT_DC = (np.abs(f)[:, None] + np.abs(f)[None, :]) > 0
BINS = np.linspace(16, 240, 9)


def read_grey(path, n=N):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-frames:v', str(n), '-f', 'rawvideo',
                          '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    k = len(raw) // (SZ * SZ)
    return np.frombuffer(raw[:k * SZ * SZ], np.uint8).reshape(k, SZ, SZ)


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def fixed_pattern(res, ims):
    """MLE fixed-pattern estimate K = sum(R I) / sum(I^2), zero-mean + Wiener filtered (as prnu-python)."""
    k = (res * ims).sum(0) / ((ims * ims).sum(0) + 1)
    k = prnu.zero_mean_total(k)
    return prnu.wiener_dft(k, k.std(ddof=1)).astype(np.float32)


def bin_var(im_smooth, r):
    """Residual variance and mean intensity in each intensity bin (NaN if < 200 pixels)."""
    idx = np.digitize(im_smooth, BINS) - 1
    v, m = np.full(8, np.nan), np.full(8, np.nan)
    for b in range(8):
        sel = idx == b
        if sel.sum() >= 200:
            v[b], m[b] = r[sel].var(), im_smooth[sel].mean()
    return v, m


def features(path):
    fr = read_grey(path)
    if len(fr) < N:
        return {'n_frames': len(fr)}
    ims = fr.astype(np.float32)
    res = np.stack([prnu.noise_extract(np.ascontiguousarray(f)[..., None], 4, 5) for f in fr])
    smooth = ims - res
    out = {'n_frames': len(fr)}
    ka, kb = fixed_pattern(res[:N // 2], ims[:N // 2] / 255), fixed_pattern(res[N // 2:], ims[N // 2:] / 255)
    out['fp_stab'] = ncc(ka, kb)
    k = fixed_pattern(res, ims / 255)
    p = (np.abs(np.fft.fft2(k)) ** 2)[NOT_DC]
    out['fp_peak'] = float(p.max() / (np.median(p) + 1e-12))
    out['fp_flat'] = float(np.exp(np.mean(np.log(p + 1e-12))) / (p.mean() + 1e-12))
    v = res.reshape(N, -1).var(1)
    d = (res[1:] - res[:-1]).reshape(N - 1, -1).var(1)
    out['tn_ratio'] = float(np.median(d / (v[1:] + v[:-1] + 1e-12)))
    out['res_std'] = float(np.median(np.sqrt(v)))
    out['pix_motion'] = float(np.median(np.abs(smooth[1:] - smooth[:-1]).mean((1, 2))))
    bv = np.array([bin_var(smooth[t], res[t]) for t in range(N)])          # (N, 2, 8)
    var, mu = bv[:, 0], bv[:, 1]
    slopes = []
    for t in range(N):
        ok = np.isfinite(var[t]) & (var[t] > 0)
        if ok.sum() >= 3:
            slopes.append(np.polyfit(np.log(mu[t, ok]), np.log(var[t, ok]), 1)[0])
    out['ni_slope'] = float(np.median(slopes)) if slopes else np.nan
    win = []
    for s in range(0, N - 7, 8):
        w = var[s:s + 8]
        ok = np.isfinite(w).all(0)
        if ok.any():
            win.append(np.mean(w[:, ok].std(0) / (w[:, ok].mean(0) + 1e-12)))
    out['ni_var'] = float(np.median(win)) if win else np.nan
    return out


def job(row):
    try:
        return {**row, **features(row['clip'])}
    except Exception as e:                                                   # keep going, log the clip
        return {**row, 'error': str(e)[:200]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', type=Path, default=Path.home() / 'd3_work' / 'a3_clips')
    ap.add_argument('--cond', default='crf23')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    man = pd.read_csv(a.clips / 'manifest.csv')
    rows = []
    for r in man.itertuples():
        c = a.clips / a.cond / r.subset / f'{r.stem}.mp4'
        if c.exists():
            rows.append({'subset': r.subset, 'stem': r.stem, 'clip': str(c)})
    with Pool(a.workers) as pool:
        out = pool.map(job, rows, chunksize=4)
    df = pd.DataFrame(out).drop(columns='clip')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f'{a.cond}: {len(df)} clips, {df.get("error", pd.Series(dtype=str)).notna().sum()} errors -> {a.out}')
