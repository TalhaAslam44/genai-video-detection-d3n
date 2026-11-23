#!/usr/bin/env bash
# Assignment 3: every experiment end to end. Skips any output that already exists.
# D3 runs with the unchanged Assignment 2 code (.venv311); noise features need PyWavelets (thesis venv).
set -u
cd "$(dirname "$0")/.."
PY=.venv311/bin/python
PYN=${PYN:-../.venv/bin/python}
W=$HOME/d3_work
C=$W/a3_clips
SUBS="gb_real gb_cogvideox gb_easyanimate gb_hunyuanvideo gb_ltxvideo vision vision_wa vision_yt floreview"
mkdir -p a3/results logs

# 1. format-matched clips (+ CRF 28/35 copies)
$PY a3/make_clips.py --out $C > logs/a3_make_clips.log 2>&1

# 2. original GenBuster files (official D3 protocol, no format matching): symlink tree
if [ ! -d $W/a3_gb_orig ]; then
  $PY - <<'EOF'
import pandas as pd, os
from pathlib import Path
W = Path.home() / 'd3_work'
m = pd.read_csv(W / 'a3_clips/manifest.csv')
for r in m[m.subset.str.startswith('gb_')].itertuples():
    d = W / 'a3_gb_orig' / r.subset
    d.mkdir(parents=True, exist_ok=True)
    os.symlink(r.path, d / f'{r.stem}.mp4')
EOF
fi

# 3. noise features
for c in crf23 crf28 crf35; do
  [ -f a3/results/noise_$c.csv ] || $PYN a3/noise_features.py --clips $C --cond $c \
      --out a3/results/noise_$c.csv > logs/a3_noise_$c.log 2>&1
done

# 4. D3 (XCLIP-B/16, official settings, seed 0): frames at 8 fps from a 3-s window, then scores
d3 () {  # name video_root
  local fr=$W/a3_frames_$1
  # idempotent: videos whose frame folder exists are skipped
  $PY src/prepare_frames.py --video-root $2 --frame-root $fr --seed 0 --workers 24 >> logs/a3_frames_$1.log 2>&1
  local present=$(find $fr -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort)
  local fakes=$(echo $present | tr ' ' '\n' | grep -v '^gb_real$' | tr '\n' ' ')
  [ -f a3/results/d3_$1.csv ] || $PY src/score_videos.py --frame-root $fr --real gb_real --fakes $fakes \
      --workers 20 --out a3/results/d3_$1.csv 2>&1 | grep -v Warning > logs/a3_d3_$1.log
}
d3 gborig $W/a3_gb_orig
for c in crf23 crf28 crf35; do d3 $c $C/$c; done

# 5. experiments, tables, figures
$PYN a3/experiments.py > logs/a3_experiments.log 2>&1
echo EXIT $?
