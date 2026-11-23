# Assignment 3: requirement checklist (checked 18 Nov 2026 against the final PDF, 11 pages)

## A. Brief: tasks
| # | Requirement | Where it is met | OK |
|---|---|---|---|
| 1 | Research proposal: one or more improvements (architecture, loss, extra data, cross-domain, efficiency, multimodal) | D3-N (architecture: D3 + noise features), D3-N+cam (additional training data), camera-original + re-compression tests (cross-domain) | ✅ |
| 2 | Experimental design: hypothesis, setup, baselines, metrics | Report Sec. 4-5, H1-H4, protocols P1-P3 | ✅ |
| 3 | Compare original model, reproduced baseline, proposed method (bonus), at least one additional dataset (must) | Paper numbers vs A2 reproduction (GenVideo); D3 vs D3-N on GenBuster (new), FloreView (new), VISION | ✅ |
| 4 | Results: comparison tables, graphs, confusion matrices, significance tests | Tables + Figs; confusion matrices; DeLong, McNemar, bootstrap CIs | ✅ |
| 5 | Discussion: improvements achieved, why it works/fails, limitations | Report Sec. 7 | ✅ |

## B. Brief: deliverables
| Requirement | OK |
|---|---|
| 10-12 pages | ✅ |
| Sections: Introduction, Background and Paper Summary, Reproduction Summary, Proposed Method, Experimental Setup, Results and Analysis, Discussion, Conclusion, References | ✅ |
| Updated code repository (README updated for A3) | ✅ |
| Experiment documentation (PLAN.md, logs/a3_*, results/*.csv, run_a3.sh) | ✅ |

## C. Consistency with Assignment 2
| Item | A2 value / setting | OK |
|---|---|---|
| D3 code | src/d3.py, src/score_videos.py, src/prepare_frames.py unchanged | ✅ |
| D3 settings | XCLIP-B/16, 16 frames at 8 fps from a 3-s window, L2, std of 2nd order, BGR + ImageNet norm, seed 0 | ✅ |
| GenVideo reproduction | 97.79 ± 0.08 % mAP (3 seeds), seed 0 97.74 %, mean AUC 96.82 % over 3 seeds (seed 0: 96.71 %), as in A2 Table 2; paper 98.46 % / AUC 97.72 % | ✅ |
| A2 camera test | VISION vs GenVidBench mean AUC 41.9 %; still 27.1 / move 48.9 / panrot 49.0 | ✅ |
| A2 issues | 6 reproducibility problems + 12-frame XCLIP limit | ✅ |
| Metric convention | A2: AP with real = positive (paper); A3: AUC with fake = positive (proposal); both stated | ✅ |
