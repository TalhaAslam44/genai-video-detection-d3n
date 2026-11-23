"""Frame extraction for D3, following official utils/video2frame.py.

Official behaviour (kept):  a 3 s window is cut at a random start
    start = floor(U(0, duration-3)) if duration > 3 else 0
and decoded at 8 fps with ffmpeg into 1.jpg, 2.jpg, ... (ffmpeg default JPEG quality).

Changes (documented in the report):
  * the random start is seeded per video (seed, video name) so a run is repeatable;
    the official script seeds once in the parent and then forks 32 workers, so which
    start time a video gets depends on worker scheduling (not repeatable);
  * duration via ffprobe instead of moviepy (same value, much faster);
  * output path built from pathlib instead of split('/')[2:-1], which only works when
    --dataset-path is a single relative folder name.

Usage: python src/prepare_frames.py --video-root V --frame-root F --seed 0 [--workers 24]
       videos in V/<subset>/*.mp4  ->  frames in F/<subset>/<video_id>/<n>.jpg
"""
import argparse, hashlib, json, math, random, subprocess
from multiprocessing import Pool
from pathlib import Path

EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.gif', '.webm')
FPS, WINDOW = 8, 3


def duration(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                          '-of', 'json', str(path)], capture_output=True, text=True)
    try:
        return float(json.loads(out.stdout)['format']['duration'])
    except Exception:
        return None


def start_time(name, dur, seed):
    if dur is None or dur <= WINDOW:
        return 0
    h = int(hashlib.md5(f'{seed}:{name}'.encode()).hexdigest()[:8], 16)
    return math.floor(random.Random(h).uniform(0, dur - WINDOW))


def work(job):
    video, out_dir, seed = job
    if out_dir.exists() and any(out_dir.iterdir()):
        return video.name, 'exists', None
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = duration(video)
    st = start_time(video.stem, dur, seed)
    r = subprocess.run(['ffmpeg', '-loglevel', 'quiet', '-ss', str(st), '-t', str(WINDOW),
                        '-i', str(video), '-vf', f'fps={FPS}', str(out_dir / '%d.jpg')])
    n = len(list(out_dir.glob('*.jpg')))
    return video.name, 'ok' if r.returncode == 0 and n else 'error', {'dur': dur, 'start': st, 'n': n}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--video-root', required=True, type=Path)
    ap.add_argument('--frame-root', required=True, type=Path)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--subsets', nargs='*', default=None)
    a = ap.parse_args()

    subsets = a.subsets or sorted(p.name for p in a.video_root.iterdir() if p.is_dir())
    jobs = []
    for s in subsets:
        for v in sorted((a.video_root / s).rglob('*')):
            if v.suffix.lower() in EXTS:
                jobs.append((v, a.frame_root / s / v.stem, a.seed))
    print(f'{len(jobs)} videos in {len(subsets)} subsets, seed {a.seed}', flush=True)
    log = {}
    with Pool(a.workers) as pool:
        for i, (name, status, info) in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            log[name] = {'status': status, **(info or {})}
            if i % 500 == 0:
                print(f'{i}/{len(jobs)}', flush=True)
    a.frame_root.mkdir(parents=True, exist_ok=True)
    (a.frame_root / f'extract_log_seed{a.seed}.json').write_text(json.dumps(log, indent=0))
    bad = sum(v['status'] == 'error' for v in log.values())
    print(f'done: {len(log)} videos, {bad} errors', flush=True)
