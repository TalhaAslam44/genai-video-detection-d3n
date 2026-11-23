"""Builds report/report.html from results/tables/* and prints it to report/D3_reproduction_report.pdf.

Run after src/analyze.py:   .venv311/bin/python report/build_report.py
"""
import re
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'results/tables'
REP = ROOT / 'report'
S = json.loads((T / 'summary.json').read_text())


def rd(name, **kw):
    p = T / name
    return pd.read_csv(p, **kw) if p.exists() else None


def f2(x):
    return '–' if pd.isna(x) else f'{x:.2f}'


def svg(name):
    p = REP / 'figures' / name
    return p.read_text() if p.exists() else f'<p><i>[{name} missing]</i></p>'


def table(df, caption, num, cls=''):
    head = ''.join(f'<th>{c}</th>' for c in df.columns)
    body = ''
    for _, r in df.iterrows():
        body += '<tr>' + ''.join(f'<td>{v}</td>' for v in r.values) + '</tr>'
    return (f'<table class="{cls}"><caption><b>Table {num}.</b> {caption}</caption>'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


# ------------------------------------------------------------------ numbers
t1 = rd('table1_genvideo.csv', index_col=0)
main = S['main']
mAP, mAP_sd, mAUC = main['mAP_mean'], main['mAP_std'], main['mAUC_mean']
ci_lo, ci_hi = main['ci_ap_s0']
n_seeds = sum(bool(re.fullmatch(r'AP s\d+', c)) for c in t1.columns)
cap = S['cap_sampling_mAP']
counts = S['counts']
n_real = counts['real_MSRVTT']
n_fake = sum(v for k, v in counts.items() if k != 'real_MSRVTT')
t_main = S['timing_s_per_1000'].get('xclip16_s0', float('nan'))

seed_cols = [c for c in t1.columns if re.fullmatch(r'AP s\d+', c)]
tab1 = pd.DataFrame({
    'Subset': t1.index,
    'Paper AP': t1['Paper AP'].map(f2),
    **{f'Seed {c[-1]}': t1[c].map(f2) for c in seed_cols},
    'Mean ± sd': [f'{a:.2f} ± {b:.2f}' if not pd.isna(b) else f2(a) for a, b in zip(t1['AP mean'], t1['AP std'])],
    'Δ (ours − paper)': t1['Diff'].map(lambda v: f'{v:+.2f}'),
    'AUC (ours)': t1['AUC mean'].map(f2),
})
hard = t1.drop('mAP')['Diff'].idxmin()

t7 = rd('table7_encoders.csv', index_col=0)
if t7 is not None:
    tab7 = pd.DataFrame({
        'Encoder': t7.index,
        'Paper L2': t7['Paper L2'].map(f2), 'Ours L2 (AUC)': t7['L2 AUC'].map(f2), 'Ours L2 (AP)': t7['L2 mAP'].map(f2),
        'Paper Cos': t7['Paper Cos'].map(f2), 'Ours Cos (AUC)': t7['Cos AUC'].map(f2),
        '1st-order L2 (AP)': t7['1st L2 mAP'].map(f2),
    })
    corr7 = t7['Paper L2'].corr(t7['L2 AUC'], method='spearman')
    gap7 = (t7['L2 AUC'] - t7['Paper L2']).abs().mean()
    best_enc = t7['L2 AUC'].idxmax()
    l2_better = int((t7['L2 AUC'] > t7['Cos AUC']).sum())
    so_better = int((t7['L2 mAP'] > t7['1st L2 mAP']).sum())
    n_enc = len(t7)
else:
    tab7 = None

rob = rd('table6_robustness.csv')
imp = rd('table_impl_ablation.csv', index_col=0)
ext = rd('table_ext_vision.csv', index_col=0)
extrr = rd('table_ext_vision_realreal.csv', index_col=0)
ext = ext.T if ext is not None else None
extrr = extrr.T if extrr is not None else None
mot = S.get('ext_auc_by_motion', {})

xc = t7.loc['XCLIP-16'] if t7 is not None else None

# ------------------------------------------------------------------ tables as html
html_t1 = table(tab1, f'Reproduction of the paper\'s Table 1 (AP %, GenVideo-Val, XCLIP-B/16 + L2). '
                f'"Seed" is the seed of the random 3-s frame window; each subset uses at most 1000 real '
                f'and 1000 fake videos, as in the official <code>eval.py</code>. The last row is the mean over '
                f'the 10 subsets (mAP).', 2, 'wide')

html_t7 = ''
if tab7 is not None:
    html_t7 = table(tab7, 'Encoder ablation (paper Table 7, GenVideo column) and first- vs second-order '
                    'features (paper Table 8). The paper\'s Table 7 values match its own AUC numbers '
                    '(e.g. XCLIP-B/16 L2 = 97.72 = "Avg. AUC" in Table 8), so they are compared with our '
                    'mean AUC; our mAP is also listed.', 4, 'wide')

html_rob = ''
if rob is not None and len(rob):
    r = rob.copy()
    r['Level'] = [('σ=' if o == 'blur' else 'q=') + str(int(l)) for o, l in zip(r.Op, r.Level)]
    piv = []
    for enc in r.Encoder.unique():
        for who in ['Paper', 'Ours']:
            g = r[r.Encoder == enc]
            piv.append({'Encoder': enc, 'Source': who, **{lv: f2(v) for lv, v in zip(g.Level, g[who])}})
    html_rob = table(pd.DataFrame(piv).fillna('–'), 'Robustness to post-processing (paper Table 6): mAP (%) on '
                     'GenVideo-Val after Gaussian blur (σ) or JPEG compression (quality q) of every frame. '
                     'σ = 0 and q = 100 are the clean results.', 5, 'wide')

html_imp = ''
if imp is not None:
    i2 = imp.reset_index().rename(columns={'index': 'Setting'})
    i2['mAP'] = i2['mAP'].map(f2); i2['mean AUC'] = i2['mean AUC'].map(f2)
    html_imp = table(i2, 'Effect of implementation details that the paper does not state (XCLIP-B/16, seed 0).', 6)

html_ext = ''
if ext is not None:
    e = ext.reset_index().rename(columns={'index': 'Metric'})
    for c in e.columns[1:]:
        e[c] = e[c].map(f2)
    html_ext = table(e, 'Extra test (not in the paper): D3 (XCLIP-B/16) with camera-original VISION phone '
                     'videos as the real class and GenVidBench fakes (MSE, Pika, T2VZ, VC2 come from VidProM, '
                     'as in the paper\'s Table 4). AP depends on the class ratio (627 real vs 51–400 fake), '
                     'so AUC is the main number here; AUC = 50 is chance.', 7, 'wide')

# ------------------------------------------------------------------ text helpers
def rob_sentence():
    if rob is None or not len(rob):
        return ''
    g = rob[rob.Encoder == 'XCLIP-16']
    b4 = g[(g.Op == 'blur') & (g.Level == 4)]
    q60 = g[(g.Op == 'jpeg') & (g.Level == 60)]
    s = ''
    if len(b4):
        s += (f'Under the strongest blur (σ = 4) XCLIP-B/16 falls to {b4.Ours.iloc[0]:.2f} % mAP '
              f'(paper {b4.Paper.iloc[0]:.2f} %). ')
    if len(q60):
        s += (f'Under JPEG quality 60 it reaches {q60.Ours.iloc[0]:.2f} % (paper {q60.Paper.iloc[0]:.2f} %). ')
    return s


def imp_sentence():
    if imp is None:
        return ''
    out = []
    for k in imp.index[1:]:
        out.append(f'{k}: {imp.loc[k, "mAP"]:.2f} % mAP')
    return ('Changing these details moves the result only slightly (' + '; '.join(out) +
            f'; official setting {imp.iloc[0]["mAP"]:.2f} %).') if out else ''


ext_auc = ext.loc['AUC', 'mean'] if ext is not None else float('nan')
ext_t2vz = ext.loc['AUC', 't2vz'] if ext is not None else float('nan')
rr_auc = extrr.loc['AUC', 'mean'] if extrr is not None else float('nan')

# ------------------------------------------------------------------ document
CSS = (REP / 'style.css').read_text()
doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>D3 Reproduction Report</title>
<style>{CSS}</style></head><body>

<div class="title">
<div class="inst">FAST-NUCES Islamabad · Department of Artificial Intelligence &amp; Data Science</div>
<div class="course">Advanced Topics in Generative AI (MG 3010) — Assignment 2: Reproducibility Study</div>
<h1>Reproducing D3: Training-Free AI-Generated Video Detection Using Second-Order Features (ICCV 2025)</h1>
<div class="auth">Talha Aslam (24I-8067), MS Data Science · Submitted to Dr. Qurat ul Ain</div>
</div>

<div class="abstract"><b>Abstract.</b> We reproduce D3 [1], a training-free detector of AI-generated video that
scores a clip by the volatility of second-order differences of frame features. Using the authors' official
code as reference, the same test set (GenVideo-Val, {n_real:,} real and {n_fake:,} generated videos from 10
generators), the same encoder (XCLIP-B/16) and the same metric (AP), we obtain
<b>{mAP:.2f} ± {mAP_sd:.2f} % mAP</b> over {n_seeds} frame-sampling seeds, against <b>98.46 %</b> reported, a gap of
{mAP - 98.46:+.2f} points; the paper's ranking of subsets, encoders and feature variants and its blur robustness are reproduced, while under real JPEG compression D3 loses no accuracy, unlike the drop the paper reports. We also
document six reproducibility problems in the public release, two of which silently change the method
(an encoder loaded without its weights under current library versions, and a JPEG attack that never
compresses), and show in an extra test that D3 does not transfer to camera-original phone videos (mean AUC
{ext_auc:.1f} %), which matters for the research proposal this study supports.</div>

<h2>1&nbsp;&nbsp;Introduction</h2>
<p>Text-to-video diffusion models now produce clips that people find hard to tell apart from camera footage,
so detectors that work on generators they were never trained on are needed. Most detectors learn generator
artefacts from labelled data and must be retrained when new generators appear. D3 [1] takes a different route:
it uses no training at all and relies on a physical intuition — real motion follows Newtonian dynamics with
irregular accelerations, while generated motion is smoother. The paper reports 98.46 % mean AP on GenVideo and
state-of-the-art results on 40 test subsets.</p>
<p>D3 is one of the three baselines in my research proposal (spatio-temporal sensor-noise consistency for
detecting diffusion-generated video). Reproducing it therefore has two purposes: (i) to check that the
published numbers hold, as this assignment asks, and (ii) to obtain a trusted, working baseline whose
behaviour on camera-original footage I understand before comparing my own method with it.</p>
<p><b>Contributions of this study.</b> (1) A clean re-implementation that mirrors the official code line by
line, with seeded frame sampling and per-video score logs. (2) Reproduction of the paper's main table
(Table 1), encoder ablation (Table 7), first- vs second-order ablation (Table 8), robustness study (Table 6)
and efficiency claim (Table 5) on GenVideo-Val. (3) A list of concrete reproducibility issues with their
effect on the numbers. (4) An extra out-of-distribution test with real phone videos (VISION).</p>

<h2>2&nbsp;&nbsp;Paper Overview</h2>
<p><b>Problem.</b> Detect whether a video is AI-generated, and generalise to unseen generators.</p>
<p><b>Idea.</b> Model video motion as a second-order dynamical system (Eq. 1 of [1]):
<math display="block"><msub><mi>A</mi><mn>2</mn></msub><mfrac><mrow><msup><mi>d</mi><mn>2</mn></msup><mi>x</mi></mrow><mrow><mi>d</mi><msup><mi>t</mi><mn>2</mn></msup></mrow></mfrac><mo>+</mo><msub><mi>A</mi><mn>1</mn></msub><mfrac><mrow><mi>d</mi><mi>x</mi></mrow><mrow><mi>d</mi><mi>t</mi></mrow></mfrac><mo>+</mo><msub><mi>A</mi><mn>0</mn></msub><mi>x</mi><mo>=</mo><mi>u</mi><mo>(</mo><mi>t</mi><mo>)</mo></math>
and approximate the acceleration with the second-order central difference. The authors observe with RAFT
optical flow that accelerations in real videos fluctuate strongly, while those of generated videos are flat.</p>
<p><b>Method (D3).</b> A clip is sampled at 8 fps for up to 2 s (T = 16 frames). A frozen pretrained encoder
maps each frame to a vector <i>F</i><sub>0</sub><sup>k</sup> (zero-order feature). Then</p>
<math display="block"><msub><mi>F</mi><mn>1</mn></msub><mo>(</mo><mi>k</mi><mo>)</mo><mo>=</mo><mo>‖</mo><msubsup><mi>F</mi><mn>0</mn><mrow><mi>k</mi><mo>+</mo><mn>1</mn></mrow></msubsup><mo>−</mo><msubsup><mi>F</mi><mn>0</mn><mi>k</mi></msubsup><msub><mo>‖</mo><mn>2</mn></msub><mo>,</mo><mspace width="1em"/><msub><mi>F</mi><mn>2</mn></msub><mo>(</mo><mi>k</mi><mo>)</mo><mo>=</mo><msub><mi>F</mi><mn>1</mn></msub><mo>(</mo><mi>k</mi><mo>)</mo><mo>−</mo><msub><mi>F</mi><mn>1</mn></msub><mo>(</mo><mi>k</mi><mo>−</mo><mn>1</mn><mo>)</mo><mo>,</mo><mspace width="1em"/><mtext>score</mtext><mo>=</mo><mi>σ</mi><mo>(</mo><msub><mi>F</mi><mn>2</mn></msub><mo>)</mo></math>
<p>(first-order "speed", second-order "acceleration", standard deviation of the 14 accelerations). A high score
means real. There is no classifier and no threshold: AP and AUC are computed on the raw scores. The default
encoder is XCLIP-B/16 [2] with L2 distance; cosine similarity and nine other encoders are ablations.</p>
<p><b>Evaluation in [1].</b> Four datasets (GenVideo [3], EvalCrafter, VideoPhy, VidProM; 40 subsets).
On GenVideo each of the 10 fake subsets is paired with real MSR-VTT videos and AP is reported per subset
(Table 1, mAP 98.46 %), plus robustness to blur/JPEG (Table 6), encoder and distance ablations (Table 7),
first- vs second-order features (Table 8) and inference time (Table 5: 56 s per 1000 videos on an RTX 4090).
Baselines were trained by the authors; D3 itself needs no training data.</p>
<p><b>Scope of this reproduction.</b> We reproduce everything the paper reports on GenVideo, which is the
dataset the official README prepares and the one with the most results. EvalCrafter, VideoPhy and
VidProM need separate downloads and their real-video sets are not specified in the paper or the code;
instead we add our own cross-dataset test (Section 5.6). We do not retrain the baselines, since they are
other papers; we compare D3's own numbers.</p>

<h2>3&nbsp;&nbsp;Implementation Details</h2>
<p><b>Official repository.</b> The authors' code (github.com/Zig-HS/D3, commit c798fbc, MIT licence) contains
the model (<code>models/D3_model.py</code>, about 80 lines), a data loader, frame-extraction and CSV utilities,
and <code>eval.py</code>, which computes AP for one real/fake CSV pair. It was cloned unmodified and used as the
reference implementation. Running the cloned scripts directly was blocked by my machine's sandbox policy
for code downloaded from the internet, so I wrote a re-implementation that mirrors each official function
and imports nothing from the clone. Table 1 lists the correspondence. The core of D3 is short enough to check
by hand: <code>src/d3.py</code> computes the same tensors as the official <code>forward()</code>
(<code>torch.norm</code> on consecutive features, difference, <code>torch.std</code> with Bessel's
correction).</p>
{table(pd.DataFrame([
    ['Frame extraction', 'utils/video2frame.py', 'src/prepare_frames.py', 'start seeded per video; ffprobe instead of moviepy'],
    ['Dataset index', 'utils/folder2csv.py', 'list_items() in score_videos.py', 'same skip rule; no path-splitting bug'],
    ['Frame loading', 'data/datasets.py: read_video', 'Clips.__getitem__', 'identical (BGR, 10 % crop, 224², ImageNet norm.)'],
    ['Post-processing', 'set_preprocessing()', 'build_transform()', 'JPEG uses quality_range (see §6)'],
    ['Model', 'models/D3_model.py', 'src/d3.py', 'identical maths; one pass gives L2, cos, 1st and 2nd order'],
    ['Metric', 'eval.py', 'src/metrics.py', 'same AP (real = positive); + AUC, bootstrap CI'],
], columns=['Step', 'Official file', 'This work', 'Difference']), 'Mapping from the official code to this re-implementation.', 1)}
<p><b>Faithfulness choices.</b> Behaviour that the paper does not mention but the code has was kept on
purpose: frames are read with OpenCV in BGR order and normalised with ImageNet mean/std even for CLIP-family
encoders; 10 % of the longer side is cropped on each end before resizing to 224 × 224; the first 16 frames
of the 3-s extracted window are used (8 if the clip has 8–15 frames); clips with fewer than 8 frames are
dropped (the official loader raises an error on them — 10 WildScrape items, mostly GIFs, are affected). For
XCLIP, Hugging Face's <code>XCLIPVisionModel</code> applies its cross-frame "message" attention in groups of
<code>num_frames = 8</code>, so a 16-frame clip is encoded as two 8-frame groups; this is the official behaviour
and we keep it.</p>
<p><b>Added for rigour.</b> (i) The random start of the 3-s window is seeded per video, and the whole
pipeline is run with three seeds. (ii) The official evaluation takes the first 1000 rows of each CSV, whose
order comes from <code>os.walk</code>; we take a fixed random sample of 1000 instead and also study how much
the choice of sample matters. (iii) AUC and 95 % bootstrap confidence intervals (1000 resamples) are reported
next to AP. (iv) Every run saves one row per video with all score variants, so all tables can be rebuilt
without the GPU.</p>

<h2>4&nbsp;&nbsp;Experimental Setup</h2>
<p><b>Hardware.</b> NVIDIA RTX 4000 Ada Generation (20 GB), 28 CPU cores, 30 GB RAM, Ubuntu 26.04.
The paper used an RTX 4090 and an AMD EPYC 7763.</p>
<p><b>Software.</b> Python 3.11.18 with the authors' pinned versions: torch 2.8.0 (CUDA 12.8),
transformers 4.57.0, albumentations 2.0.8, timm 1.0.20, opencv 4.12, scikit-learn 1.7.2 — except numpy,
pinned at 2.2.6 instead of 2.3.3 because the original pins cannot be installed together (Section 6).</p>
<p><b>Dataset.</b> GenVideo-Val [3], downloaded from the ModelScope link in the official README (13.9 GB).
Real: {n_real:,} MSR-VTT videos. Fake: Crafter {counts['Crafter']}, Gen2 {counts['Gen2']}, HotShot {counts['HotShot']},
Lavie {counts['Lavie']}, ModelScope {counts['ModelScope']}, MoonValley {counts['MoonValley']},
MorphStudio {counts['MorphStudio']}, Show-1 {counts['Show_1']}, Sora {counts['Sora']}, WildScrape {counts['WildScrape']}
(after dropping clips with fewer than 8 frames).</p>
<p><b>Preprocessing.</b> FFmpeg cuts a 3-s window at a random start (start = ⌊U(0, duration − 3)⌋, or 0 for
clips ≤ 3 s) and decodes it at 8 fps to JPEG; the loader takes the first 16 frames, crops 10 % of the long side
at each end, resizes to 224 × 224 and normalises with ImageNet statistics.</p>
<p><b>Hyperparameters and configuration.</b> D3 has no trainable parameters, no training set, no epochs and no
threshold. Its settings are: encoder (XCLIP-B/16), first-order distance (L2), frame rate (8 fps), clip length
(16 frames), crop (10 %), input size (224). Batch size 1 as in <code>eval.py</code>; 20 data-loader workers.
Global seed 42 (as official); frame-window seeds 0, 1, 2.</p>
<p><b>Protocol and metrics.</b> For each fake subset, up to 1000 real and 1000 fake videos are scored, and
AP = <code>average_precision_score(1 − y, score)</code> (real is the positive class, exactly as in
<code>eval.py</code>), plus ROC-AUC. mAP is the mean over the 10 subsets. Robustness: Gaussian blur with
σ ∈ {{1, 2, 3, 4}} (kernel 3–7) and JPEG with quality ∈ {{90, 80, 70, 60}}, applied to every frame after
resizing, with the paper's Table 6 transforms. Ablations use seed 0 and the same 1000-video samples.</p>
<p><b>Training curves.</b> The assignment asks for training curves, but D3 has no training stage, so there is
no loss to plot. In their place we report the curves that do apply to a training-free detector: how the
mAP estimate converges with the number of evaluated videos (Fig. 4), ROC curves (Fig. 3), the score
distributions (Fig. 2) and the robustness curves (Fig. 5). All runs are logged in <code>logs/</code>.</p>

<h2>5&nbsp;&nbsp;Reproduced Results</h2>
<h3>5.1&nbsp;&nbsp;Main result (paper Table 1)</h3>
{html_t1}
<p>The reproduced mAP is <b>{mAP:.2f} %</b> (seed 0: 95 % CI {ci_lo:.2f}–{ci_hi:.2f} %), {98.46 - mAP:.2f} points
below the reported 98.46 %. Nine of the ten subsets are within about one point of the paper; the largest gap
is on {hard} ({t1.loc[hard, 'Diff']:+.2f}). The detector clearly works as described: the hard subsets for
trained baselines in the paper (HotShot, Lavie, Show-1, Sora) are easy for D3 in our run too, and the mean
AUC is {mAUC:.2f} % (paper Table 8: 97.72 %).</p>
<div class="fig">{svg('fig_table1_bars.svg')}<div class="cap"><b>Figure 1.</b> Per-subset AP: paper vs.
reproduction (bars: mean over frame seeds, error bars: standard deviation).</div></div>
<div class="row"><div class="fig half">{svg('fig_score_hist.svg')}<div class="cap"><b>Figure 2.</b> D3 scores
σ(F<sub>2</sub>) of all real and fake videos (seed 0). Real clips have larger second-order volatility.</div></div>
<div class="fig half">{svg('fig_roc.svg')}<div class="cap"><b>Figure 3.</b> ROC curves per subset (real =
positive), seed 0.</div></div></div>

<h3>5.2&nbsp;&nbsp;Evaluation stability ("curves" for a training-free method)</h3>
<p>Because nothing is trained, the only sources of variation are which frames are extracted and which videos
are evaluated. Over {n_seeds} frame-window seeds the mAP standard deviation is {mAP_sd:.2f} points. Keeping the
frames fixed but drawing 20 different 1000-video samples (the official code's <code>max_len = 1000</code>)
gives mAP between {cap[2]:.2f} and {cap[3]:.2f} % (mean {cap[0]:.2f}). Using <i>all</i> {n_real:,} real videos instead
of 1000 inflates AP to {S['full_data_mAP']:.2f} %, because AP depends on the share of positives (real is the positive
class and the real set is ten times larger than any fake set) — AUC, which does not, stays at
{f2(pd.read_csv(T / 'table1_genvideo.csv', index_col=0).loc['mAP', 'AUC mean'])} %. Figure 4 shows the estimate
converging as more videos are evaluated.</p>
<div class="fig half center">{svg('fig_convergence.svg')}<div class="cap"><b>Figure 4.</b> mAP vs. number
of videos per class (mean and range over 10 random samples, per frame seed). Dashed: paper.</div></div>

<h3>5.3&nbsp;&nbsp;Encoders, distance and feature order (paper Tables 7 and 8)</h3>
{html_t7}
{f'''<p>Across the {n_enc} encoders our numbers are close to the paper's (mean absolute difference {gap7:.2f}
points, Spearman rank correlation {corr7:.2f}). The paper's two qualitative conclusions are reproduced:
L2 distance beats cosine similarity for {l2_better} of {n_enc} encoders, and second-order features beat
first-order ones for {so_better} of {n_enc} encoders. With XCLIP-B/16, first-order features reach
{xc['1st L2 mAP']:.2f} % mAP (paper 95.69 %) and second-order {xc['L2 mAP']:.2f} % (paper 98.46 %).
The best encoder in our run is {best_enc}.</p>''' if tab7 is not None else ''}

<h3>5.4&nbsp;&nbsp;Robustness to post-processing (paper Table 6)</h3>
{html_rob}
<p>{rob_sentence()}The blur results reproduce closely for both encoders (within about 1.3 points at every
level), including the much larger drop for the lightweight MobileNet-v3. The JPEG results do <b>not</b> reproduce:
the paper reports a steady loss (XCLIP-B/16 to 94.50 %, MobileNet-v3 to 85.95 % at q = 60), whereas with real
per-frame compression our mAP stays flat or even rises slightly (Figure 5). A likely reason is that D3's score
depends on how semantic features change between frames; per-frame JPEG removes high-frequency detail but
changes all frames of a clip in the same way, so the frame-to-frame differences barely move. The paper's numbers
cannot come from the public transform either, since that one does not compress at all (Section 6.3); the
authors probably used an older library version or a different procedure (e.g. re-encoding the video), which is
not described. So D3 is at least as robust to JPEG as claimed, but the exact Table 6 JPEG figures cannot be
reproduced from the paper and code.</p>
<div class="fig">{svg('fig_robustness.svg')}<div class="cap"><b>Figure 5.</b> Robustness curves (solid:
reproduced, dashed: paper).</div></div>

<h3>5.5&nbsp;&nbsp;Implementation details and efficiency (paper Table 5)</h3>
{html_imp}
<p>{imp_sentence()} Inference took {t_main:.0f} s per 1000 videos on the RTX 4000 Ada including JPEG decoding
and data loading, against 56 s per 1000 reported on an RTX 4090 (which has roughly twice the compute).
The efficiency claim — about a minute per thousand videos with no training and no pre-processing beyond frame
extraction — holds.</p>

<h3>5.6&nbsp;&nbsp;Extra test: camera-original phone videos (VISION)</h3>
<p>GenVideo's real class is web video (MSR-VTT). My proposal argues that real camera footage must be
tested, so I ran D3 unchanged with the 627 native (camera-original) videos of VISION [4]
(35 phones, flat / indoor / outdoor scenes, still, moving or panning camera) as the real class and
GenVidBench [5] fakes as the AI class.</p>
{html_ext}
<p>The result is very different from GenVideo: mean AUC is <b>{ext_auc:.1f} %</b>, i.e. no better than
chance, and on Text2Video-Zero (T2VZ) the score is inverted (AUC {ext_t2vz:.1f} %; the paper also reports its
weakest result, 45.11 % AP, on VidProM-T2VZ, whose frames are almost unrelated to each other and therefore have
very high volatility). By camera motion, AUC is {mot.get('still', float('nan')):.1f} % for VISION clips filmed
from a fixed position, {mot.get('move', float('nan')):.1f} % for walking and {mot.get('panrot', float('nan')):.1f} %
for panning clips: a static real scene has almost no feature-space acceleration and looks "generated" to D3.
As a control, real-vs-real (native vs. the WhatsApp/YouTube copies of the same VISION videos) gives
AUC {rr_auc:.1f} %, so platform compression does not change the score. This test is not a reproduction of a
paper number, but it shows that D3's high GenVideo accuracy partly reflects the type of real video used
(edited, moving web clips), which is exactly the kind of assumption my proposal sets out to test.</p>

<h2>6&nbsp;&nbsp;Reproducibility Discussion</h2>
<h3>6.1&nbsp;&nbsp;Differences from the original results</h3>
<p>The headline number reproduces to within {abs(mAP - 98.46):.2f} points and all the paper's qualitative claims
hold on GenVideo. The remaining gap is small compared with the variation that the evaluation protocol itself
produces (±{(cap[3] - cap[2]) / 2:.2f} points from the choice of 1000 videos; ±{mAP_sd:.2f} from frame sampling),
so it is best read as "reproduced within protocol noise". The paper's own tables are not fully consistent
either: XCLIP-B/16 + L2 on GenVideo is 98.46 in Tables 1 and 6 but 97.72 in Table 7 (which equals its AUC in
Table 8), and MobileNet-v3 is given as 95.47 (Table 7), 96.86 (Table 6) and 96.31 % (text). We therefore
compare Table 7 with our AUC.</p>
<h3>6.2&nbsp;&nbsp;Possible reasons for the discrepancies</h3>
<ul>
<li><b>Random frame window.</b> The official extractor draws a random 3-s window per video after seeding once
and forking 32 workers, so each run sees different frames and the exact frames of the paper cannot be recovered.</li>
<li><b>Which 1000 videos.</b> <code>eval.py</code> keeps the first 1000 CSV rows, and the order comes from
<code>os.walk</code> (file-system dependent). Different samples move mAP by up to {cap[3] - cap[2]:.2f} points.</li>
<li><b>Hardware and libraries.</b> Different GPU (non-deterministic matmul kernels), FFmpeg build and JPEG
encoder; their effect is small because the score is a standard deviation over 14 values.</li>
<li><b>Dataset version.</b> GenVideo-Val on ModelScope may have been updated after the paper (e.g. WildScrape
contains GIF, MOV, JPG and PNG files, some unusable).</li>
</ul>
<h3>6.3&nbsp;&nbsp;Implementation challenges (issues found in the public release)</h3>
<ol>
<li><b>Unsatisfiable requirements.</b> <code>requirements.txt</code> pins numpy 2.3.3, but the pinned
opencv-python 4.12.0.88 requires numpy &lt; 2.3, so <code>pip install -r requirements.txt</code> fails.
Fix: numpy 2.2.6.</li>
<li><b>Encoder silently loaded without weights (transformers 5.x).</b> With a current transformers (5.22),
<code>XCLIPVisionModel.from_pretrained("microsoft/xclip-base-patch16")</code> no longer matches the checkpoint's
key names: every vision weight is reported "unexpected" and the model is randomly initialised, yet the code
runs and produces scores. Anyone installing the latest libraries would evaluate D3 with a random encoder.</li>
<li><b>Crash on Python 3.14.</b> With the pinned transformers 4.57, the same call fails on Python 3.14 because
deferred annotations hide the model's <code>config_class</code>. Python 3.11 works; the README only says
"≥ 3.11.13".</li>
<li><b>JPEG attack is a no-op.</b> The official robustness transform is
<code>ImageCompression(quality_lower=q, quality_upper=q)</code>. In the pinned albumentations 2.0.8 these
arguments no longer exist; they are ignored with a warning and the default quality range 99–100 is used, so
"JPEG q = 60" would actually be q ≈ 99. We used <code>quality_range=(q, q)</code>. (The public
<code>eval.py</code> does not expose the robustness options at all.)</li>
<li><b>Undocumented preprocessing.</b> BGR input and ImageNet normalisation for CLIP encoders, the 16-of-24
frame selection, and XCLIP's 8-frame message grouping are in the code but not in the paper.</li>
<li><b>Fragile utilities.</b> The frame extractor and CSV builder split paths with
<code>split('/')[2:-1]</code>, which only works if the dataset folder is a single relative name, and
<code>eval.py</code> crashes on any clip with fewer than 8 frames.</li>
<li><b>Frame count is fixed by XCLIP.</b> XCLIP's vision model groups frames in sets of 8 for its
cross-frame message attention, so only multiples of 8 work. Our planned 12-frame ablation failed with a
reshape error (<code>logs/score_xclip16_f12.log</code>); the 8-frame variant is reported instead.</li>
</ol>
<h3>6.4&nbsp;&nbsp;Dataset and environment differences</h3>
<p>Only GenVideo-Val is reproduced; the other three datasets need separate downloads and their real-video
counterparts are not specified, so Tables 2–4 could not be reproduced exactly. The GPU (RTX 4000 Ada vs.
4090) affects time but not the scores. All other settings follow the paper and code.</p>

<h2>7&nbsp;&nbsp;Conclusion</h2>
<p>D3's main claim reproduces: with the official settings, a training-free score — the standard deviation of
second-order differences of XCLIP features — separates real MSR-VTT videos from ten generators with
{mAP:.2f} % mAP (paper 98.46 %), and the ablation trends (L2 &gt; cosine, second-order &gt; first-order, gradual loss
under blur) hold; under real JPEG compression D3 loses nothing, which is better than the paper reports. Reproducing it, however, required fixing an unsatisfiable environment and avoiding
two silent failures (a weightless encoder under new library versions and a JPEG attack that does not
compress); results also vary by about ±{(cap[3] - cap[2]) / 2:.1f} points with the choice of evaluation subset.
Outside GenVideo, on camera-original phone videos, D3 drops to chance level, mainly because static real scenes
have little motion. For my research this makes D3 a fast and well-understood baseline, and it motivates the
proposal's use of sensor-level rather than motion-level evidence for real camera footage.</p>
<p><b>Code and logs.</b> The re-implementation, all per-video scores, the experiment logs and the scripts that
build every table and figure are in the submitted repository (<code>run_all.sh</code> reruns everything).</p>

<h2>8&nbsp;&nbsp;References</h2>
<ol class="refs">
<li>C. Zheng, R. Suo, C. Lin, Z. Zhao, L. Yang, S. Liu, M. Yang, C. Wang, C. Shen. "D3: Training-free
AI-generated video detection using second-order features." <i>Proc. IEEE/CVF ICCV</i>, pp. 12852–12862, 2025.
arXiv:2508.00701. Code: github.com/Zig-HS/D3.</li>
<li>B. Ni, H. Peng, M. Chen, S. Zhang, G. Meng, J. Fu, S. Xiang, H. Ling. "Expanding language-image pretrained
models for general video recognition." <i>ECCV</i>, 2022.</li>
<li>H. Chen, Y. Hong, Z. Huang, Z. Xu, Z. Gu, Y. Li, J. Lan, H. Zhu, J. Zhang, W. Wang, H. Li. "DeMamba:
AI-generated video detection on million-scale GenVideo benchmark." arXiv:2405.19707, 2024.</li>
<li>D. Shullani, M. Fontani, M. Iuliani, O. Al Shaya, A. Piva. "VISION: a video and image dataset for source
identification." <i>EURASIP J. on Information Security</i>, 2017:15, 2017.</li>
<li>Z. Ni, Q. Yan, M. Huang, T. Yuan, Y. Tang, H. Hu, X. Chen, Y. Wang. "GenVidBench: A 6-million benchmark for
AI-generated video detection." <i>Proc. AAAI</i>, vol. 40, 2026.</li>
<li>W. Wang, Y. Yang. "VidProM: A million-scale real prompt-gallery dataset for text-to-video diffusion
models." <i>NeurIPS</i> 37, 2024.</li>
<li>T. Aslam. "Detecting diffusion-generated videos through spatio-temporal sensor-noise consistency."
Research proposal, MG 3010, FAST-NUCES, 2026.</li>
</ol>
</body></html>
"""
(REP / 'report.html').write_text(doc)
pdf = REP / 'D3_reproduction_report.pdf'
subprocess.run(['google-chrome', '--headless=new', '--no-sandbox', '--disable-gpu', '--no-pdf-header-footer',
                f'--print-to-pdf={pdf}', str(REP / 'report.html')], check=True, capture_output=True)
pages = subprocess.run(['pdfinfo', str(pdf)], capture_output=True, text=True).stdout
print([l for l in pages.splitlines() if l.startswith('Pages')], pdf)
