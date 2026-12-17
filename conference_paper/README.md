# Conference version: "Calibrated on the Web, Wrong on the Phone"

Conference version of the Assignment 3 paper (the assignment version in `../research_paper/` is unchanged).

## What changed compared with the A3 paper
- **New baselines** on exactly the same clips, splits and threshold rule: frozen CLIP ViT-B/16, CLIP-Δ (DeCoF-style),
  DINOv2-B and X-CLIP-B/16 linear probes, plus CLIP+SNC fusion.
- **New analyses:** nominal-vs-realised FPR curves, FPR per capture condition, threshold recalibration with camera
  reals, and re-encoding/sharing and motion strata for all methods.
- **Reframed story:** the 8 noise features (now called SNC) are the contribution, and D3 is the base detector that
  fails. The probes win on unseen generators and whenever camera reals are available. SNC is the only web-trained
  detector that keeps its FPR on camera-original phone video.
- **Assignment wording removed:** H1–H4, the construct and base-vs-extended tables, the case study, the course
  details and CRediT.
- **References:** 32 entries; D3 now cites the ICCV proceedings (DOI) and Ojha cites the CVF page. Every entry has a
  DOI or an official link.
- **Double-blind switch:** set `\blindtrue` in `main.tex`. `main_blind_review.pdf` is the anonymous build.

## Files
- `main.tex`, `tab_*.tex`, `references.bib`, `figures/`: the paper sources. `main.pdf` is the camera-ready build and
  `overleaf_conference.zip` is ready to upload to Overleaf.
- `code/embed_baselines.py`: frozen CLIP, DINOv2 and X-CLIP embeddings of every clip (GPU), saved to
  `results/emb_<crf>.npz`.
- `code/conference_experiments.py`: P1, P2, P3 and motion strata for all methods, saved to `results/tables/c_*.csv`.
- `code/calibration_analysis.py`: calibration curve, per-group FPR and recalibration.
- `code/make_figures.py`: `fig_calibration`, `fig_fpr_groups` and the three `tab_*.tex` tables.
- `code/paper_figures_a3.py`: the A3 figure script (source of `fig_features.pdf`).

## Run (thesis venv, from `genai_a2_d3/`)
```bash
C="/run/media/$USER/New Volume/Thesis/D3/d3_work/a3_clips"
for c in crf23 crf28 crf35; do HF_HUB_OFFLINE=1 python conference_paper/code/embed_baselines.py --clips "$C" --cond $c; done
python conference_paper/code/conference_experiments.py --clips "$C"
python conference_paper/code/calibration_analysis.py --clips "$C"
python conference_paper/code/make_figures.py
cd conference_paper && latexmk -pdf main.tex
```
All seeds are 0. The embeddings take about 15 min on an RTX 4000 Ada, and the experiments about 40 min on CPU.
