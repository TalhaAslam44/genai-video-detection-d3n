# Research paper (Assignment 3): D3-N, sensor-noise consistency + D3

**Author:** Talha Aslam (24I-8067), MS Data Science, FAST-NUCES Islamabad
**Course:** Advanced Topics in Generative AI (MG 3010), Dr. Qurat Ul Ain

## Contents
| Path | What |
|---|---|
| `main.tex`, `references.bib`, `figures/` | IEEE conference paper (IEEEtran); diagrams are TikZ inside `main.tex` (editable source) |
| `IEEEtran.cls`, `IEEEtran.bst` | IEEE class files from CTAN (Overleaf already has them) |
| `paper_figures.py` | regenerates every result figure (vector PDF + 400-DPI PNG) |
| `CODEBOOK.md` | variables of the per-clip data files |
| `requirements-features.txt` | environment 2 (features / analysis); `../requirements.txt` is environment 1 (D3) |

## Run order (file structure mirrors the paper)
1. **Base model replication (P0, Sec. VII-A):** `bash ../run_all.sh` (Assignment 2; GenVideo-Val, 3 seeds)
2. **Data preparation, base and extended models, robustness (Sec. VI-VIII):** `bash ../a3/run_a3.sh`
   (format-matched clips, noise features, D3 scores, P1-P3, ablation, strata; tables in `../a3/results/tables/`)
3. **Plots:** `../../.venv/bin/python paper_figures.py`
4. **Paper:** `latexmk -pdf main.tex` (or upload `overleaf_source.zip` to Overleaf)

All random steps use seed 0 (clip sampling, splits, frame windows, bootstrap with 1,000 resamples).
Datasets are public and are not redistributed: GenVideo, GenBuster-200K, VISION, FloreView.
