# Codebook: per-clip data files

No personal data: every clip comes from a public research dataset (GenBuster-200K, VISION, FloreView,
GenVideo). Rows are identified only by dataset subset and file stem.

## a3/results/noise_crf{23,28,35}.csv: one row per format-matched clip (re-encoded at CRF 23 / 28 / 35)
| Variable | Type | Meaning |
|---|---|---|
| subset | text | gb_real, gb_cogvideox, gb_easyanimate, gb_hunyuanvideo, gb_ltxvideo (GenBuster); vision, vision_wa, vision_yt (VISION native / WhatsApp / YouTube); floreview |
| stem | text | file name without extension (`_hevc` appended for FloreView HEVC files) |
| n_frames | int | decoded frames (32 = complete; fewer: excluded) |
| fp_stab | float | S_FP, NCC of fixed-pattern estimates from frames 1-16 and 17-32 (Eq. 5) |
| fp_peak | float | peak / median of the power spectrum of the fixed pattern |
| fp_flat | float | spectral flatness of the fixed pattern (0-1) |
| tn_ratio | float | T_N, share of the residual renewed between frames (Eq. 6), 0-1 |
| res_std | float | median residual standard deviation (grey levels) |
| ni_slope | float | slope of log residual variance vs log intensity (8 bins) |
| ni_var | float | S_NI, within-window variability of the noise-intensity curve (Eq. 7) |
| pix_motion | float | median absolute difference of consecutive denoised frames (grey levels) |
| error | text | decoding error message, if any |

## a3/results/d3_{gborig,crf23,crf28,crf35}.csv: D3 scores (Assignment 2 code)
| Variable | Meaning |
|---|---|
| subset, stem | as above (`video` column = frame folder) |
| score1_l2 / score2_l2 | std of 1st- / 2nd-order L2 differences of X-CLIP embeddings; high = real |
| label | 0 real, 1 generated |

## Derived variables (a3/experiments.py)
| Variable | Definition |
|---|---|
| label | 1 if subset starts with gb_ and is not gb_real |
| d3, d3_first | -log(score2_l2), -log(score1_l2) |
| split | md5(`0:<stem>`) mod 2 (GenBuster); md5 of the device id (VISION) |
| group | VISION still/move/panrot from the file name; FloreView Flat/Nat and H.264/HEVC from the path |
