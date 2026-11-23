"""Assignment 3, step 1: manifest + format-matched clips.

Every source video becomes the same kind of clip so that no detector can separate the classes by
resolution, frame rate or codec (research proposal, Sec. 7.2):
    1 s offset, 4 s long, centre crop 256x256 of native pixels (no resizing), 24 fps, x264 CRF 23, grey-safe yuv420p.
Re-shared copies of the camera/test clips: the CRF-23 clip re-encoded at CRF 28 and 35.

Output: <out>/<cond>/<subset>/<stem>.mp4 (the layout src/prepare_frames.py expects) and <out>/manifest.csv.
"""
import argparse
import hashlib
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

DS = Path.home() / 'DATASETS'
EXT = Path.home() / 'd3_work' / 'ext_videos'
GB = DS / 'synthetic/extracted/GenBuster-200K-mini/train'
GENS = ['cogvideox', 'easyanimate', 'hunyuanvideo', 'ltxvideo']
VF = 'crop=256:256:(iw-256)/2:(ih-256)/2,fps=24,format=yuv420p'


def split_of(name, seed=0):
    """Deterministic 50/50 train/test split by file name."""
    return 'train' if int(hashlib.md5(f'{seed}:{name}'.encode()).hexdigest(), 16) % 2 == 0 else 'test'


def manifest(n_real=1000, n_fake=500, n_flore=600, seed=0):
    rng = random.Random(seed)
    rows = []
    reals = sorted(GB.glob('real/*.mp4'))
    for p in rng.sample(reals, n_real):
        rows.append(dict(subset='gb_real', label=0, group='web', path=str(p)))
    for g in GENS:
        vids = sorted((GB / 'fake' / g).glob('*.mp4'))
        for p in rng.sample(vids, min(n_fake, len(vids))):
            rows.append(dict(subset=f'gb_{g}', label=1, group=g, path=str(p)))
    vids = lambda d: sorted(p for p in (EXT / d).iterdir() if p.suffix.lower() in ('.mp4', '.mov', '.3gp'))
    for p in vids('VISION_native'):
        rows.append(dict(subset='vision', label=0, group=p.name[:3], path=str(p.resolve())))
    for sub, d in [('vision_wa', 'VISION_WA'), ('vision_yt', 'VISION_YT')]:
        for p in vids(d):
            rows.append(dict(subset=sub, label=0, group=p.name[:3], path=str(p.resolve())))
    # FloreView: every HEVC video + H.264 videos spread evenly over devices, up to n_flore in total
    root = DS / 'FloreView'
    fv = sorted(p for p in root.rglob('*') if p.suffix.lower() in ('.mp4', '.mov'))
    rel = lambda p: p.relative_to(root).parts                                   # (device, Flat|Nat, codec, ...)
    hevc = [p for p in fv if 'h265' in rel(p)[2]]
    h264 = [p for p in fv if 'h265' not in rel(p)[2]]
    by_dev = {}
    for p in h264:
        by_dev.setdefault(rel(p)[0], []).append(p)
    for v in by_dev.values():
        rng.shuffle(v)
    pick, i = [], 0
    while len(pick) + len(hevc) < n_flore and any(i < len(v) for v in by_dev.values()):
        pick += [v[i] for v in by_dev.values() if i < len(v)]
        i += 1
    hevc = rng.sample(hevc, min(len(hevc), n_flore // 2))
    for p in hevc + pick[:max(0, n_flore - len(hevc))]:
        rows.append(dict(subset='floreview', label=0, group=rel(p)[0], path=str(p),
                         flore_scene=rel(p)[1] + '/' + rel(p)[2]))
    df = pd.DataFrame(rows)
    df['stem'] = [Path(p).stem + ('_hevc' if 'heic-h265' in p else '') for p in df.path]
    df['split'] = [split_of(s, seed) for s in df.stem]
    df['scene'] = ''
    vis = df.subset.str.startswith('vision')
    df.loc[vis, 'scene'] = df.loc[vis, 'stem'].str.split('_').str[3]          # still / move / panrot
    fl = df.subset == 'floreview'
    df.loc[fl, 'scene'] = df.loc[fl, 'flore_scene']
    df = df.drop(columns='flore_scene')
    return df


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stderr[-300:]


def make(row, out):
    dst = out / 'crf23' / row.subset / f'{row.stem}.mp4'
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        code, err = run(['ffmpeg', '-v', 'error', '-y', '-ss', '1', '-t', '4', '-i', row.path, '-an', '-vf', VF,
                         '-c:v', 'libx264', '-preset', 'medium', '-crf', '23', str(dst)])
        if code:
            dst.unlink(missing_ok=True)
            return row.stem, 'fail: ' + err
    if row.split == 'test' or row.subset.startswith('vision') or row.subset == 'floreview':
        for q in (28, 35):
            d2 = out / f'crf{q}' / row.subset / f'{row.stem}.mp4'
            if not d2.exists():
                d2.parent.mkdir(parents=True, exist_ok=True)
                run(['ffmpeg', '-v', 'error', '-y', '-i', str(dst), '-c:v', 'libx264', '-preset', 'medium',
                     '-crf', str(q), str(d2)])
    return row.stem, 'ok'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path.home() / 'd3_work' / 'a3_clips')
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = manifest()
    with ThreadPoolExecutor(a.workers) as ex:
        res = dict(ex.map(lambda r: make(r, a.out), df.itertuples()))
    df['status'] = df.stem.map(res)
    df['ok'] = [(a.out / 'crf23' / s / f'{t}.mp4').exists() for s, t in zip(df.subset, df.stem)]
    df.to_csv(a.out / 'manifest.csv', index=False)
    print(df.groupby('subset').agg(n=('ok', 'size'), ok=('ok', 'sum')))
    print(df[~df.ok].status.value_counts().head())
