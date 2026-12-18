# Detecting AI-Generated Video with Sensor-Noise Physics

**From proposal to paper:** a reproduction of the training-free detector **D3** (ICCV 2025) and its extension **D3-N**, which adds sensor-noise consistency features so the detector works on newer generators and on real phone video.

Coursework for *Advanced Topics in Generative AI (MG 3010)*, MS Data Science, FAST-NUCES Islamabad. Author: **Talha Aslam (24I-8067)**. Instructor: Dr. Qurat Ul Ain.

| | Deliverable | File |
|---|---|---|
| **A1** | Research proposal: spatio-temporal sensor-noise consistency for detecting diffusion-generated video | [`docs/A1_research_proposal.pdf`](docs/A1_research_proposal.pdf) |
| **A2** | Reproduction of D3 on GenVideo, with six problems found in the public release | [`report/D3_reproduction_report.pdf`](report/D3_reproduction_report.pdf) |
| **A3** | Extension D3-N, tested on new generators and unseen phones | [`a3/report/D3N_extension_report.pdf`](a3/report/D3N_extension_report.pdf) |
| **Paper** | IEEE-format research paper combining A1–A3 (8 pages) | [`docs/A3_research_paper_IEEE.pdf`](docs/A3_research_paper_IEEE.pdf), source in [`research_paper/`](research_paper/) |
| **Conference version** | 8-page paper (Aslam, Mujtaba, Ishtiaq): sensor-noise consistency (SNC) vs. frozen CLIP/DINOv2/X-CLIP probes, calibration on camera-original footage | [`conference_paper/main.pdf`](conference_paper/main.pdf), code and README in [`conference_paper/`](conference_paper/) |

---

## The idea in one paragraph

D3 ([Zheng et al., ICCV 2025](https://arxiv.org/abs/2508.00701)) encodes video frames with a frozen X-CLIP model and scores a clip by how irregular the "acceleration" of its embeddings is: real camera motion is jerky, generated motion is smooth. It needs no training and reports 98.46% mAP on GenVideo. This project asks whether it still works **outside its benchmark**: on generators released after 2024, and on **camera-original phone video** instead of web-compressed clips. It doesn't. So D3-N adds a second, physical cue: a real sensor adds *fresh* noise to every frame on top of a fixed pixel pattern, while a generator's noise residual is smooth and repeats from frame to frame.

```
            ┌─ frozen X-CLIP ─ 2nd-order motion ─ D3 score ──────┐
video clip ─┤                                                    ├─ logistic regression ─ fake / real
            └─ wavelet noise residual ─ 8 sensor-noise features ─┘   (10 weights, threshold fixed at 5% FPR)
```

## Key results

| Test | D3 (base) | D3-N | D3-N+cam |
|---|---|---|---|
| **A2** replication on GenVideo (mAP, 3 seeds) | 97.79 ± 0.08% (paper: 98.46%) | – | – |
| **Unseen generators**, leave-one-generator-out on GenBuster (AUC) | 63.2% | **80.1%** | – |
| **Unseen phones**, VISION + FloreView vs. GenBuster fakes (AUC) | 47.2% | 80.7% | **85.3%** |
| False-positive rate on unseen phones (target 5%) | 20.8% | 7.2% | **3.8%** |
| AUC after H.264 re-encoding at CRF 35 | 50.6% | 83.6% | 85.7% |

All improvements over D3 are significant (DeLong and McNemar, p < 0.001). The gains hold within motion-matched groups, so they are not a motion shortcut. **Limitation:** at the 5% false-positive operating point only about 44% of fakes are caught, so D3-N is a triage tool, not a verdict.

<p align="center">
  <img src="research_paper/figures/fig_roc.png" width="38%" alt="ROC curves on unseen phones">
  <img src="research_paper/figures/fig_logo.png" width="56%" alt="AUC per held-out generator">
</p>

## Repository structure

```
.
├── docs/                   A1 proposal, final paper PDF, technical notes (pitfalls, details)
├── src/                    A2: D3 re-implementation mirroring the official code
│   ├── d3.py                 model (frozen encoder + 1st/2nd-order features)
│   ├── prepare_frames.py     frame extraction (seeded)
│   ├── score_videos.py       per-video scores, blur/JPEG robustness options
│   ├── metrics.py            AP/AUC exactly as the official eval.py + bootstrap CI
│   └── analyze.py            A2 tables and figures
├── run_all.sh              A2 end to end
├── results/                A2 per-video scores and tables
├── report/                 A2 report (PDF + generator script)
├── a3/                     A3: the extension
│   ├── make_clips.py         format-matched clips (256×256 crop, 24 fps, H.264 CRF 23/28/35)
│   ├── noise_features.py     8 sensor-noise features per clip (CPU)
│   ├── experiments.py        protocols P1–P3, ablation, motion strata, statistical tests
│   ├── run_a3.sh             A3 end to end
│   ├── results/              per-clip features, D3 scores, all result tables
│   └── report/               A3 report (PDF + generator script)
├── research_paper/         IEEE paper: LaTeX, BibTeX, TikZ diagrams, figure script, codebook
├── conference_paper/       conference version: baselines, calibration analysis, LaTeX, blind PDF
└── logs/                   one log per experiment
```

## Reproducing

Two Python environments are needed, because D3's pinned libraries don't run on Python 3.14 (see [`docs/technical_notes.md`](docs/technical_notes.md)).

```bash
# 1. D3 environment (Python 3.11, the authors' pins with one fix)
uv venv -p 3.11 .venv311 && VIRTUAL_ENV=.venv311 uv pip install -r requirements.txt

# 2. Feature / analysis environment
uv venv .venv && VIRTUAL_ENV=.venv uv pip install -r research_paper/requirements-features.txt
```

`a3/noise_features.py` also needs [prnu-python](https://github.com/polimi-ispl/prnu-python) in `../third_party/prnu-python`.

```bash
./run_all.sh                                   # A2: D3 on GenVideo-Val (~4 h on one GPU)
PYN=.venv/bin/python ./a3/run_a3.sh            # A3: clips, features, D3 scores, P1–P3, tables
.venv/bin/python research_paper/paper_figures.py   # paper figures (vector PDF + 400-DPI PNG)
cd research_paper && latexmk -pdf main.tex     # paper
```

All random steps use seed 0. Every script skips outputs that already exist. To redo only the statistics and plots from the saved per-clip CSVs in `a3/results/`, run `a3/experiments.py`; no videos are needed for that.

## Data

The datasets are public but **not redistributed here**. Get them from their owners:

| Dataset | Used for | Source |
|---|---|---|
| GenVideo-Val | A2 replication (10 generators + MSR-VTT reals) | [DeMamba / GenVideo](https://arxiv.org/abs/2405.19707) |
| GenBuster-200K-mini | 4 newer generators: CogVideoX, EasyAnimate, HunyuanVideo, LTX-Video | [BusterX](https://arxiv.org/abs/2505.12620) |
| VISION | camera-original video from 35 phones, plus WhatsApp/YouTube copies | [LESC, Univ. of Florence](https://lesc.dinfo.unifi.it/en/datasets) |
| FloreView | camera-original video from 46 phones (test only) | [LESC, Univ. of Florence](https://lesc.dinfo.unifi.it/en/datasets) |

The column definitions for the per-clip CSVs are in [`research_paper/CODEBOOK.md`](research_paper/CODEBOOK.md).

## Problems found in the official D3 release (A2)

1. `requirements.txt` cannot be installed (numpy 2.3.3 conflicts with opencv 4.12).
2. With transformers 5.x the X-CLIP encoder silently loads **without weights**, so D3 runs on a random network.
3. It crashes on Python 3.14.
4. The JPEG robustness attack never compresses (quality stays at 99–100).
5. BGR input and ImageNet normalisation are used but not documented.
6. Path handling only works for one folder layout, and X-CLIP accepts only multiples of 8 frames.

Details and fixes are in [`docs/technical_notes.md`](docs/technical_notes.md) and the A2 report.

## Acknowledgements

The base method and the official code are by Zheng et al.: [Zig-HS/D3](https://github.com/Zig-HS/D3) (MIT licence; the code in `src/` mirrors commit `c798fbc`). Thanks also to the authors of the datasets above. Generative AI (Claude) helped with code, figures and drafting, as declared in the paper.

## Citation

```bibtex
@misc{aslam2026d3n,
  author = {Aslam, Talha},
  title  = {Sensor-Noise Consistency Meets Second-Order Motion: Extending a Training-Free
            AI-Generated Video Detector to Newer Generators and Camera-Original Phone Video},
  year   = {2026},
  note   = {Course project, Advanced Topics in Generative AI, FAST-NUCES Islamabad}
}
```
