# Reproducing D3 (ICCV 2025): Training-Free AI-Generated Video Detection

Assignment 2, Advanced Topics in Generative AI (MG 3010), FAST-NUCES. Talha Aslam (24I-8067).

Paper: C. Zheng et al., *D3: Training-Free AI-Generated Video Detection Using Second-Order Features*,
ICCV 2025 ([arXiv 2508.00701](https://arxiv.org/abs/2508.00701)). Official code: <https://github.com/Zig-HS/D3>
(cloned into `official_D3/` at commit `c798fbc`, unmodified).

## What D3 does (one paragraph)
For a 2-second clip (16 frames at 8 fps), a frozen pretrained encoder (XCLIP-B/16 by default) gives one
feature vector per frame (zero-order). The L2 distance between consecutive vectors is the first-order
feature (a "speed"). The difference of consecutive speeds is the second-order feature (an "acceleration").
The standard deviation of the 16 - 2 = 14 accelerations is the score. Real videos have more irregular
acceleration than generated videos, so a **high score means real**. Nothing is trained; AP and AUC
rank the raw scores.

## Layout
| Path | Content |
|---|---|
| `official_D3/` | authors' repository (reference, not modified) |
| `src/d3.py` | D3 model; mirrors `official_D3/models/D3_model.py` |
| `src/prepare_frames.py` | frame extraction; mirrors `utils/video2frame.py` + seeded start time |
| `src/score_videos.py` | per-video scores; loading mirrors `data/datasets.py`; adds blur/JPEG, RGB, frame-count options |
| `src/metrics.py` | AP/AUC exactly as `eval.py` (real = positive class, max 1000 videos per class) + bootstrap CI |
| `src/analyze.py` | all tables (`results/tables/`) and figures (`report/figures/`) |
| `run_all.sh` | runs every experiment end to end |
| `results/` | per-video score CSVs (one row per video, all score variants) |
| `logs/` | one log per experiment (experiment logs required by the assignment) |
| `report/` | report source (`build_report.py`, HTML) and the final PDF |
| `requirements.txt` | authors' pins, with numpy changed 2.3.3 -> 2.2.6 (the original pins are unsatisfiable) |

## Setup (what was used)
- Ubuntu 26.04, NVIDIA RTX 4000 Ada (20 GB), 28 CPU cores, 30 GB RAM.
- **Python 3.11** (`uv venv -p 3.11 .venv311`) + `requirements.txt`. Do not use Python 3.14 or
  transformers 5.x: see "Pitfalls" below.

```bash
uv venv -p 3.11 .venv311 && VIRTUAL_ENV=.venv311 uv pip install -r requirements.txt
```

## Data
GenVideo-Val (13.9 GB) from the link in the official README:
`https://modelscope.cn/datasets/cccnju/Gen-Video/resolve/master/GenVideo-Val.zip`.
Arranged as `~/d3_work/GenVideo/video/{real_MSRVTT, Crafter, Gen2, HotShot, Lavie, ModelScope,
MoonValley, MorphStudio, Show_1, Sora, WildScrape}`.
Extra test: VISION (camera-original phone videos) vs GenVidBench / VidProM fakes, linked into
`~/d3_work/ext_videos/` (see `run_all.sh`, step 6).

## Run
```bash
./run_all.sh          # ~4 h on the GPU above; skips any result that already exists
.venv311/bin/python src/analyze.py   # tables + figures only
```

## Pitfalls found while reproducing (details in the report)
1. `requirements.txt` cannot be installed: numpy==2.3.3 conflicts with opencv 4.12 (needs numpy<2.3).
2. With transformers 5.x, `XCLIPVisionModel.from_pretrained('microsoft/xclip-base-patch16')` loads **no
   vision weights** (key prefix changed) and only prints a load report, so D3 runs on a random encoder.
3. With transformers 4.57 on Python 3.14, the same call crashes (deferred annotations hide `config_class`).
4. With the pinned albumentations 2.0.8, the official JPEG transform `ImageCompression(quality_lower=q,
   quality_upper=q)` ignores both arguments and compresses at quality 99-100.
5. Frames are read with OpenCV (BGR) and normalised with ImageNet statistics, also for CLIP/XCLIP.
6. The 3-s window start is random and not repeatable (seed set before a 32-process pool);
   `eval.py` scores the *first* 1000 CSV rows, whose order comes from `os.walk`.

---

# Assignment 3: Experimentation and Expansion (`a3/`)

Extends the reproduction above with **D3-N** (D3 + training-free sensor-noise consistency features from the
research proposal, combined by a logistic regression; D3-N+cam also trains on camera-original reals) and
**two new datasets** (GenBuster-200K-mini, FloreView) plus VISION with a device-disjoint split.
Report: `a3/report/D3N_extension_report.pdf` (11 pages). Design: `a3/PLAN.md`. Requirement check: `a3/CHECKLIST.md`.

| Path | Content |
|---|---|
| `a3/make_clips.py` | manifest + format-matched clips (256x256 native crop, 24 fps, 4 s, x264 CRF 23; CRF 28/35 copies) |
| `a3/noise_features.py` | 8 noise/motion features per clip (PRNU wavelet residuals, 32 frames) |
| `a3/experiments.py` | H1, P1 (leave-one-generator-out), P2 (unseen cameras), P3 (re-compression), ablation, motion strata, DeLong/McNemar/bootstrap, figures |
| `a3/run_a3.sh` | everything end to end (D3 via the unchanged `src/` code) |
| `a3/results/` | per-clip features (`noise_*.csv`), D3 scores (`d3_*.csv`), tables (`tables/`) |
| `a3/report/build_report.py` | report from the tables (A2 + A3), printed to PDF with headless Chrome |
| `logs/a3_*` | experiment logs |

Run (D3 needs `.venv311`; noise features need PyWavelets and `third_party/prnu-python`, here the thesis venv):
```bash
PYN=../.venv/bin/python ./a3/run_a3.sh
../.venv/bin/python a3/report/build_report.py
```
Data: GenBuster-200K-mini (`synthetic/extracted/GenBuster-200K-mini/train`), FloreView and VISION under `~/DATASETS`.
`a3/results/run1_mp4only/` is a superseded first run that missed the 254 VISION `.mov`/`.3gp` files (kept for the record).
