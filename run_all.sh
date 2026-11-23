#!/bin/bash
# Full reproduction of D3 (ICCV 2025) on GenVideo-Val + extra cross-dataset test.
# Every run writes a per-video score CSV in results/ and a log in logs/.
# Paths: GenVideo-Val videos in $GV/video/<subset>/, frames go to $WORK.
set -e
cd "$(dirname "$0")"
PY=.venv311/bin/python
GV=${GV:-$HOME/d3_work/GenVideo}
WORK=${WORK:-$HOME/d3_work}
mkdir -p logs results/genvideo results/ext

# 1) frame extraction: 3 seeds of the random 3-s window (official: 1 unseeded draw)
for s in 0 1 2; do
  [ -d $WORK/gv_frames_s$s ] || $PY src/prepare_frames.py --video-root $GV/video \
      --frame-root $WORK/gv_frames_s$s --seed $s --workers 20 2>&1 | tee logs/prepare_gv_seed$s.log
done

score () {  # score <frame-root> <out-name> [extra args]
  local fr=$1 name=$2; shift 2
  [ -f results/genvideo/$name.csv ] || $PY src/score_videos.py --frame-root $fr --out results/genvideo/$name.csv --workers 20 "$@" \
      2>&1 | grep -v Warning | tee logs/score_$name.log
}

# 2) main result (Table 1) with 3 frame-sampling seeds
score $WORK/gv_frames_s0 xclip16_s0 --encoder XCLIP-16          # all 18.6k videos
for s in 1 2; do score $WORK/gv_frames_s$s xclip16_s$s --encoder XCLIP-16 --cap 1000; done

# 3) encoder ablation (Tables 7, 8): one pass per encoder gives L2/cos and 1st/2nd order
for e in XCLIP-32 CLIP-16 CLIP-32 DINO-base DINO-large ResNet-18 VGG-16 EfficientNet-b4 MobileNet-v3; do
  score $WORK/gv_frames_s0 ${e}_s0 --encoder $e --cap 1000
done

# 4) robustness (Table 6) for the default encoder (+ MobileNet-v3, the lightweight variant)
for e in XCLIP-16 MobileNet-v3; do
  for b in 1 2 3 4;      do score $WORK/gv_frames_s0 ${e}_blur$b --encoder $e --perturb blur:$b --cap 1000; done
  for q in 90 80 70 60;  do score $WORK/gv_frames_s0 ${e}_jpeg$q --encoder $e --perturb jpeg:$q --cap 1000; done
done

# 5) implementation-detail ablations: RGB input, number of frames
score $WORK/gv_frames_s0 xclip16_rgb --encoder XCLIP-16 --rgb --cap 1000
for n in 8 12; do score $WORK/gv_frames_s0 xclip16_f$n --encoder XCLIP-16 --frames $n --cap 1000; done

# 6) extra: camera-original VISION real videos vs GenVidBench/VidProM fakes
[ -d $WORK/ext_frames_s0 ] || $PY src/prepare_frames.py --video-root $WORK/ext_videos \
    --frame-root $WORK/ext_frames_s0 --seed 0 --workers 20 2>&1 | tee logs/prepare_ext_seed0.log
[ -f results/ext/xclip16_seed0.csv ] || $PY src/score_videos.py --frame-root $WORK/ext_frames_s0 \
    --real VISION_native --fakes VISION_WA VISION_YT ms pika t2vz vc2 svd mora OpenSora cogvideo Sora keling \
    --encoder XCLIP-16 --out results/ext/xclip16_seed0.csv 2>&1 | grep -v Warning | tee logs/score_ext_xclip16_seed0.log

# 7) tables + figures
$PY src/analyze.py 2>&1 | tee logs/analyze.log
