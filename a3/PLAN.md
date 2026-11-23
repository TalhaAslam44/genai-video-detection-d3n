# Assignment 3 plan: extending the D3 reproduction

Due 21 Nov 2026. Builds on Assignment 1 (research proposal: spatio-temporal sensor-noise consistency) and
Assignment 2 (D3 reproduction: 97.79 % mAP vs 98.46 % on GenVideo-Val; D3 at chance on camera-original
VISION videos, worst on static scenes).

## 1. Proposal (what is new)
**D3-N**: D3's motion score plus a few training-free **sensor-noise consistency** features (from proposal
Sec. 7.3), combined by a small logistic regression. Motivation from Assignment 2: D3 fails on real camera
footage with little motion, which is exactly where a camera's fixed sensor pattern is easiest to see.

Noise features (per clip, 32 consecutive frames of a 256 x 256 centre crop, grey):
| Name | Definition | Idea |
|---|---|---|
| `fp_stab` | NCC of PRNU estimates K_A, K_B from two disjoint halves of the frames | fixed pattern stays locked to the pixel grid |
| `fp_peak` | peak-to-median ratio of the spectrum of K | generator up-sampling leaves periodic peaks |
| `tn_ratio` | var(W_t - W_t+1) / (2 var W_t), median over t | share of residual that is fresh temporal noise |
| `ni_slope` | slope of residual variance vs. intensity bin | shot noise grows with brightness |
| `ni_var` | S_NI of proposal Eq. 2 (windows of 8 frames) | stability of the noise-intensity curve |
| `res_std` | residual standard deviation | overall noise level |
| `motion` | mean D3 first-order feature | lets the model weigh D3 by motion |

## 2. Hypotheses
- **H1 (new dataset).** D3's accuracy carries over to newer generators (GenBuster-200K-mini: CogVideoX,
  EasyAnimate, HunyuanVideo, LTX-Video).
- **H2 (cross-domain).** On camera-original phone video (VISION, FloreView) with format-matched fakes, D3
  loses accuracy, mostly on low-motion clips (Assignment 2's test had a resolution/codec confound; removed here).
- **H3 (method).** Noise features are complementary to D3: D3-N gives a higher AUC than D3 on unseen
  generators (leave-one-generator-out) and fewer false positives on real camera video.
- **H4 (limitation).** The noise cue weakens under re-compression (CRF 28/35, WhatsApp/YouTube) more than D3.

## 3. Data
| Set | Real | Fake | Role |
|---|---|---|---|
| GenVideo-Val (A2) | MSR-VTT | 10 generators | original paper / reproduced baseline |
| **GenBuster-200K-mini** (new) | 1000 web videos | CogVideoX, EasyAnimate, HunyuanVideo, LTX-Video (500 each) | new benchmark, LOGO training |
| **Camera-original** (new) | VISION native (627) + FloreView (~600, 2019-22 phones, H.264 and HEVC) | GenBuster fakes, test half | false positives on real phone video |
| Shared VISION | VISION WhatsApp / YouTube | - | robustness (real after sharing) |

**Format matching (shortcut control, proposal 7.2):** every video becomes the same kind of clip: centre crop
256 x 256 of native pixels (no resizing), 24 fps, 4 s, x264 CRF 23. D3 and D3-N both see these clips.
D3 is also run on the original GenBuster files (official protocol number).

## 4. Protocols and baselines
- **Original model:** paper numbers (GenVideo). **Reproduced baseline:** our D3 (XCLIP-B/16, official settings).
- **Noise-only LR** and **D3-N** (D3 score + noise features, LR) - proposed.
- **P1 GenBuster LOGO:** real videos split 50/50 (fixed seed); train on real-train + 3 generators, test on
  real-test + held-out generator; repeat for 4 generators.
- **P2 camera-original:** model trained on all of GenBuster-train, applied unchanged; threshold fixed at 5 %
  FPR on GenBuster validation reals, never tuned on test.
- **P3 robustness:** P2 test clips re-encoded at CRF 28 / 35; VISION WhatsApp/YouTube as extra reals.

## 5. Metrics and statistics
AUC, AP, balanced accuracy, FPR / TPR at the fixed threshold, confusion matrices; 95 % bootstrap CIs
(1000 resamples); DeLong test for paired AUC differences (D3 vs D3-N); McNemar on paired decisions;
results split by motion (VISION still / move / panrot).

## 6. Execution order
1. `a3/make_clips.py` - format-matched clips (all sets, + CRF 28/35 copies of the test set).
2. Frames at 8 fps for D3 -> `src/score_videos.py` (unchanged A2 code) for D3 scores.
3. `a3/noise_features.py` - noise features (CPU pool).
4. `a3/experiments.py` - P1-P3, tests, tables, figures.
5. Report (10-12 pages, required sections) -> `a3/report/`, PDF.

## 7. Risks
- Static fakes also give stable residuals (content leaks into K): handled by zero-mean / Wiener filtering
  and by reporting by motion; the LR decides the direction of each feature.
- GenBuster reals are web video (weak sensor traces): this is why P2 uses camera-original reals.
- If D3-N does not help, that is reported as a negative result with reasons (allowed by the brief).
