"""Builds a3/report/report.html from the A2 and A3 result tables and prints it to
a3/report/D3N_extension_report.pdf (headless Chrome).

Run after a3/experiments.py:   ../.venv/bin/python a3/report/build_report.py
"""
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

A3 = Path(__file__).resolve().parents[1]
ROOT = A3.parent
T2, T3 = ROOT / 'results/tables', A3 / 'results/tables'
REP = A3 / 'report'
S2 = json.loads((T2 / 'summary.json').read_text())
S3 = json.loads((T3 / 'summary.json').read_text())


def rd(p, **kw):
    return pd.read_csv(p, **kw)


def f1(x):
    return '–' if pd.isna(x) else f'{x:.1f}'


def f2(x):
    return '–' if pd.isna(x) else f'{x:.2f}'


def pv(p):
    return '–' if pd.isna(p) else ('&lt; 0.001' if p < 0.001 else f'{p:.3f}')


def svg(name):
    s = (REP / 'figures' / f'{name}.svg').read_text()
    s = re.sub(r'<\?xml[^>]*\?>', '', s)
    s = re.sub(r'<!DOCTYPE[^>]*>', '', s)
    return s


def table(df, caption, num, cls=''):
    head = ''.join(f'<th>{c}</th>' for c in df.columns)
    body = ''.join('<tr>' + ''.join(f'<td>{v}</td>' for v in r.values) + '</tr>' for _, r in df.iterrows())
    return (f'<table class="{cls}"><caption><b>Table {num}.</b> {caption}</caption>'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def fmt(df, cols, f=f1):
    df = df.copy()
    for c in cols:
        df[c] = df[c].map(f)
    return df


# ------------------------------------------------------------------ numbers
a2t1 = rd(T2 / 'table1_genvideo.csv', index_col=0)
a2main = S2['main']
a2ext = rd(T2 / 'table_ext_vision.csv', index_col=0)
a2_cam_auc = a2ext.loc['mean', 'AUC']
a2_motion = S2['ext_auc_by_motion']

h1 = rd(T3 / 'h1_genbuster_d3.csv').set_index('Generator')
p1 = rd(T3 / 'p1_logo.csv').set_index('Generator')
p2 = rd(T3 / 'p2_camera.csv').set_index('Method')
p2t = rd(T3 / 'p2_tests.csv')
p2g = rd(T3 / 'p2_fpr_groups.csv')
coef = rd(T3 / 'p2_coefficients.csv')
p3 = rd(T3 / 'p3_robustness.csv')
p3s = rd(T3 / 'p3_shared_fpr.csv').set_index('Real set')
abl = rd(T3 / 'ablation.csv').set_index('Features')
single = rd(T3 / 'single_features.csv').set_index('Feature')
strata = rd(T3 / 'motion_strata.csv')
C = S3['counts']
C2 = S3['counts_p2_test']

h1_auc, h1_ap = h1.loc['Mean', 'AUC orig'], h1.loc['Mean', 'AP orig']
p1_d3, p1_n, p1_dn = (p1.loc['Mean', k] for k in ['D3', 'Noise-LR', 'D3-N'])
p1_p_max = p1.drop('Mean')['p_DeLong'].max()
m = {k: p2.loc[k] for k in p2.index}
d3c, dnc, dcc, nlc = m['D3'], m['D3-N'], m['D3-N+cam'], m['Noise-LR']
tst = p2t.set_index('Comparison')
cam_strata = strata[strata['Test set'] == 'Camera test (P2)'].set_index('Motion quartile')
gb_strata = strata[strata['Test set'] == 'GenBuster test'].set_index('Motion quartile')
q1 = cam_strata.iloc[0]
abl_nomo = abl.loc['Noise, no motion (A+B)']
abl_mo = abl.loc['Motion only (M)']
rob = p3.set_index('Condition')
n_cam_real = C2['vision'] + C2['floreview']

# ------------------------------------------------------------------ tables
a2tab = a2t1[['Paper AP', 'AP mean', 'AP std', 'AUC mean', 'Diff']].T
a2tab.insert(0, ' ', ['Paper [1]', 'Reproduced (mean of 3 seeds)', 'Std over seeds', 'Reproduced AUC', 'Δ AP'])
a2tab = a2tab.reset_index(drop=True)
for c in a2tab.columns[1:]:
    a2tab[c] = a2tab[c].map(f2)
html_a2 = table(a2tab, 'Assignment 2 result (GenVideo-Val, XCLIP-B/16 + L2, official protocol: AP with real = '
                'positive, at most 1000 videos per class). "Original model" = numbers reported in [1]; '
                '"reproduced" = our run of the official settings.', 1, 'wide')

data = pd.DataFrame([
    ['GenVideo-Val [3] (A2)', 'MSR-VTT web video (10 000)', '10 generators (8 396)', 'original vs. reproduced'],
    ['<b>GenBuster-200K-mini</b> [5] (new)', f'web video, 1024², 24 fps ({C["gb_real"]})',
     f'CogVideoX, EasyAnimate, HunyuanVideo, LTX-Video ({sum(C[f"gb_{g}"] for g in ["cogvideox", "easyanimate", "hunyuanvideo", "ltxvideo"])})',
     'H1, P1 (leave-one-generator-out)'],
    ['<b>VISION</b> [4] native (A2 + new split)', f'35 phones, camera-original ({C["vision"]})', '–',
     'P2 (half of the devices in D3-N+cam training)'],
    ['<b>FloreView</b> [6] (new)', f'{C["floreview"]} videos of 45 phones (2019–22), H.264 + HEVC', '–',
     'P2 (never used in training)'],
    ['VISION WhatsApp / YouTube [4]', f're-shared copies ({C["vision_wa"]} / {C["vision_yt"]})', '–',
     'P3 (false positives after sharing)'],
], columns=['Dataset', 'Real class', 'Fake class', 'Used in'])
html_data = table(data, 'Datasets. Counts are clips after format matching (Section 5.2).', 4, 'wide')

feat = pd.DataFrame([
    ['A', '<i>S</i><sub>FP</sub> (fp_stab)', 'NCC of K̂ from frames 1–16 and 17–32', 'fixed pattern locked to the pixel grid'],
    ['A', 'fp_peak', 'max / median of |FFT(K̂)|²', 'periodic up-sampling grids'],
    ['A', 'fp_flat', 'spectral flatness of K̂', 'white sensor noise has a flat spectrum'],
    ['B', 'tn_ratio', 'med<sub>t</sub> var(R<sub>t</sub> − R<sub>t+1</sub>) / (var R<sub>t</sub> + var R<sub>t+1</sub>)',
     'share of the residual that is new in every frame'],
    ['B', 'res_std', 'med<sub>t</sub> std(R<sub>t</sub>)', 'noise level'],
    ['B', 'ni_slope', 'slope of log var(R) vs log intensity, 8 bins', 'shot noise grows with brightness'],
    ['B', '<i>S</i><sub>NI</sub> (ni_var)', 'Eq. (3), windows of 8 frames', 'stable noise–intensity curve over time'],
    ['M', 'pix_motion', 'med<sub>t</sub> mean |F(I<sub>t</sub>) − F(I<sub>t+1</sub>)|', 'scene motion (control)'],
    ['D', 'd3, d3_first', '−log σ(F<sub>2</sub>), −log σ(F<sub>1</sub>) of D3', 'second- and first-order motion'],
], columns=['Group', 'Feature', 'Definition', 'Rationale'])
html_feat = table(feat, 'Features of D3-N. Groups A (fixed pattern) and B (noise–intensity and temporal noise) '
                  'follow the research proposal (Sec. 7.3); M is a motion control; D is D3.', 3, 'wide')

h1t = h1.reset_index()
h1t = fmt(h1t, h1t.columns[1:], f2)
h1t.columns = ['Generator', 'AP, original files', 'AUC, original files', 'AP, matched clips', 'AUC, matched clips']
html_h1 = table(h1t, 'H1 – reproduced D3 (official settings, no training) on GenBuster-200K-mini. AP uses the '
                'paper\'s convention (real = positive) so it is comparable with Table 1; AUC is the same for '
                'either convention. "Matched clips" = the 256 × 256 format-matched clips that all methods see.', 5)

p1t = p1.reset_index()
p1t['n_test'] = p1t['n_test'].fillna('')
p1t['p (DeLong)'] = p1t['p_DeLong'].map(pv)
p1t = fmt(p1t, ['D3', 'Noise-LR', 'D3-N', 'dAUC'], f2)
p1t = p1t[['Generator', 'n_test', 'D3', 'Noise-LR', 'D3-N', 'dAUC', 'p (DeLong)']]
p1t.columns = ['Held-out generator', 'n real/fake', 'D3', 'Noise-LR', 'D3-N', 'Δ AUC (D3-N − D3)', 'p (DeLong)']
html_p1 = table(p1t, 'P1 – leave-one-generator-out on GenBuster (AUC %, fake = positive). Training uses the '
                'train half of the reals and the other three generators; the held-out generator is never seen.', 6)

p2tab = p2.reset_index()
p2tab = fmt(p2tab, ['AUC', 'AUC VISION (test devices)', 'AUC FloreView', 'TPR', 'FPR', 'BAcc'])
p2tab = p2tab[['Method', 'AUC', 'CI', 'AUC VISION (test devices)', 'AUC FloreView', 'TPR', 'FPR', 'BAcc']]
p2tab.columns = ['Method', 'AUC', '95 % CI', 'AUC VISION', 'AUC FloreView', 'TPR', 'FPR', 'BAcc']
html_p2 = table(p2tab, f'P2 – camera-original reals ({C2["vision"]} VISION clips from unseen devices + '
                f'{C2["floreview"]} FloreView clips) vs {C2["fake"]} GenBuster test fakes (%). TPR/FPR/BAcc at the '
                'threshold fixed beforehand at 5 % FPR on out-of-fold training reals.', 7, 'wide')

tt = p2t.copy()
tt['p (DeLong)'] = tt['p_DeLong'].map(pv)
tt['p (McNemar)'] = tt['p_McNemar'].map(pv)
tt['Δ AUC'] = tt['dAUC'].map(f2)
tt['z'] = tt['z'].map(f2)
tt = tt[['Comparison', 'Δ AUC', 'z', 'p (DeLong)', 'only A correct', 'only B correct', 'p (McNemar)']]
tt.columns = ['B vs A', 'Δ AUC', 'z', 'p (DeLong)', 'only A right', 'only B right', 'p (McNemar)']
html_tests = table(tt, 'Significance tests on P2 (paired, same clips). DeLong compares AUCs; McNemar compares '
                   'decisions at the fixed thresholds.', 8)

ab = abl.reset_index()
ab = fmt(ab, ab.columns[1:], f2)
html_abl = table(ab, 'Ablation by feature group (AUC %). P1 = mean over the four held-out generators; P2 = camera '
                 'test with models trained on GenBuster only (web) or with VISION training devices added (+cam).', 9)

st = strata.copy()
st = fmt(st, ['D3', 'Motion only (M)', 'Noise, no motion (A+B)', 'D3-N'], f2)
st['Test set'] = st['Test set'].where(~st['Test set'].duplicated(), '')
html_strata = table(st, 'AUC (%) inside motion quartiles of each test set (quartiles of pix_motion). Within a '
                    'quartile, motion can no longer separate the classes, so what remains is other evidence.', 10,
                    'wide')

r3 = p3.copy()
cols = []
for k in ['D3', 'Noise-LR', 'D3-N', 'D3-N+cam']:
    r3[k] = [f'{a:.1f} / {f:.1f}' + ('' if pd.isna(s) else f' / {s:.1f}')
             for a, f, s in zip(r3[f'AUC {k}'], r3[f'FPR {k}'], r3[f'ASR {k}'] if f'ASR {k}' in r3 else [None] * 3)]
    cols.append(k)
r3 = r3[['Condition'] + cols]
html_p3 = table(r3, 'P3 – re-encoding the P2 test clips (both classes) with H.264 at CRF 28 and 35. Cells: AUC / '
                'FPR / attack success rate (ASR = share of fakes detected at CRF 23 that are missed after '
                're-encoding), %. Models and thresholds are the CRF-23 ones.', 11, 'wide')
sh = p3s.reset_index()
sh = fmt(sh, ['D3', 'Noise-LR', 'D3-N', 'D3-N+cam'])
html_shared = table(sh, 'False-positive rate (%) on VISION test-device reals before and after sharing.', 12)

# ------------------------------------------------------------------ text helpers
def better(a, b):
    return 'higher' if a > b else 'lower'


rob23, rob35 = rob.loc['CRF 23'], rob.loc['CRF 35']
best_single = single['Camera test (P2)'].sub(50).abs().idxmax()
coef_top = coef.set_index('feature')['D3-N+cam'].abs().sort_values(ascending=False).index[:3].tolist()
gb_q_min = gb_strata['Noise, no motion (A+B)'].min()
cam_q_min = cam_strata['Noise, no motion (A+B)'].min()
mo_q_max = max(gb_strata['Motion only (M)'].max(), cam_strata['Motion only (M)'].max())
wa = p3s.loc['VISION WhatsApp']
nat = p3s.loc['VISION native']
flat = p2g.set_index('Group').loc['FloreView Flat']
still = p2g.set_index('Group').loc['VISION still']

CSS = (ROOT / 'report' / 'style.css').read_text()
doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>D3-N Extension Report</title>
<style>{CSS}</style></head><body>
<div class="title">
<div class="inst">FAST-NUCES Islamabad · Department of Artificial Intelligence &amp; Data Science</div>
<div class="course">Advanced Topics in Generative AI (MG 3010) — Assignment 3: Experimentation and Expansion</div>
<h1>Beyond Motion: Adding Sensor-Noise Consistency to the Training-Free D3 Detector,
with Two New Datasets and Camera-Original Video</h1>
<div class="auth">Talha Aslam (24I-8067), MS Data Science · Submitted to Dr. Qurat ul Ain</div>
</div>

<div class="abstract"><b>Abstract.</b> Assignment 2 reproduced D3 [1], a training-free detector of AI-generated
video, at {a2main['mAP_mean']:.2f} % mAP on GenVideo (paper: 98.46 %), but found it at chance on camera-original
phone video, worst on static scenes. This study extends that work in three ways. (i) <b>Two new datasets:</b>
GenBuster-200K-mini [5] (four 2024–25 generators) and FloreView [6] (45 recent smartphones), plus VISION [4]
with a device-disjoint split; all videos are format-matched so that resolution and codec cannot act as shortcuts.
(ii) <b>A proposed method, D3-N:</b> D3's motion score combined with seven training-free sensor-noise
consistency features from my research proposal [7] in a logistic regression, optionally trained with
camera-original reals (D3-N+cam). (iii) <b>Cross-domain and robustness tests</b> with paired significance tests.
D3 does not carry over to the new generators (AUC {h1_auc:.1f} %, AP {h1_ap:.1f} %) or to phone video (AUC
{d3c['AUC']:.1f} %). D3-N raises the leave-one-generator-out AUC from {p1_d3:.1f} to {p1_dn:.1f} %, and D3-N+cam raises
the camera-original AUC from {d3c['AUC']:.1f} to {dcc['AUC']:.1f} % (DeLong p &lt; 0.001), with
{dcc['FPR']:.1f} % false positives on unseen phones against {d3c['FPR']:.1f} % for D3. The ablation shows that
the gain comes from the noise features rather than from D3 itself. A motion-stratified
analysis shows that the gain comes from the noise evidence, not from generated clips simply moving less; it is
largest exactly where D3 fails, on the least-moving clips (AUC {q1['Noise, no motion (A+B)']:.1f} vs
{q1['D3']:.1f} %). The detection rate at 5 % FPR stays modest ({dcc['TPR']:.0f} %), and false positives rise on
re-shared WhatsApp video.</div>

<h2>1&nbsp;&nbsp;Introduction</h2>
<p>Detectors of AI-generated video must work on generators they have never seen and must not flag genuine
footage. D3 [1] is attractive because it needs no training: it scores how irregular the "acceleration" of a
clip's semantic features is, on the premise that real motion fluctuates more than generated motion. In
Assignment 2 I reproduced its main result on GenVideo [3] to within 0.7 points (Table 1). The same reproduction
also exposed a weakness that matters for my research proposal [7]: on camera-original phone videos (VISION [4])
D3 fell to a mean AUC of {a2_cam_auc:.1f} %, and to {a2_motion['still']:.1f} % on clips filmed from a fixed
position, because a static real scene has almost no feature-space acceleration and therefore "looks generated".</p>
<p>A camera, however, leaves evidence that does not depend on motion: the sensor's fixed noise pattern
(photo-response non-uniformity, PRNU [8]) and temporal noise that behaves like shot noise. My proposal argues
that this evidence must stay <i>physically consistent over time</i> in genuine video. A static scene is the case
where a fixed pattern is easiest to measure, i.e. exactly where D3 is weakest. This suggests the two cues are
complementary.</p>
<p><b>Contributions.</b> (1) An evaluation of the reproduced D3 on two datasets that were not used in [1]:
GenBuster-200K-mini [5] with four recent generators, and camera-original FloreView [6] video, together with
VISION. All of them are format-matched to remove resolution/codec shortcuts that affected the extra test of
Assignment 2. (2) <b>D3-N</b>, which adds seven training-free sensor-noise consistency features to D3, and
<b>D3-N+cam</b>, which also uses camera-original reals for training (two of the improvement types listed in the
brief: an architecture change and additional training data). (3) Leave-one-generator-out, unseen-camera and
re-compression protocols with bootstrap confidence intervals, DeLong and McNemar tests, and an ablation that
separates noise evidence from motion. (4) An honest account of what does not work.</p>

<h2>2&nbsp;&nbsp;Background and Paper Summary</h2>
<p><b>D3 [1] (ICCV 2025).</b> For a clip sampled at 8 fps (T = 16 frames), a frozen encoder (XCLIP-B/16 by
default) maps every frame to a feature vector <i>F</i><sub>0</sub><sup>k</sup>. The first-order feature is the
distance between consecutive frames and the second-order feature its change:</p>
<math display="block"><msub><mi>F</mi><mn>1</mn></msub><mo>(</mo><mi>k</mi><mo>)</mo><mo>=</mo><mo>‖</mo><msubsup><mi>F</mi><mn>0</mn><mrow><mi>k</mi><mo>+</mo><mn>1</mn></mrow></msubsup><mo>−</mo><msubsup><mi>F</mi><mn>0</mn><mi>k</mi></msubsup><msub><mo>‖</mo><mn>2</mn></msub><mo>,</mo><mspace width="1em"/><msub><mi>F</mi><mn>2</mn></msub><mo>(</mo><mi>k</mi><mo>)</mo><mo>=</mo><msub><mi>F</mi><mn>1</mn></msub><mo>(</mo><mi>k</mi><mo>)</mo><mo>−</mo><msub><mi>F</mi><mn>1</mn></msub><mo>(</mo><mi>k</mi><mo>−</mo><mn>1</mn><mo>)</mo><mo>,</mo><mspace width="1em"/><mtext>score</mtext><mo>=</mo><mi>σ</mi><mo>(</mo><msub><mi>F</mi><mn>2</mn></msub><mo>)</mo><mspace width="2em"/><mo>(</mo><mn>1</mn><mo>)</mo></math>
<p>A high score means real. There is no training and no threshold; the paper reports AP per generator (real =
positive) and mean AP over subsets: 98.46 % on GenVideo, plus results on three more datasets, encoder and
distance ablations, robustness to blur/JPEG and efficiency (56 s per 1000 videos on an RTX 4090).</p>
<p><b>Sensor noise.</b> A camera image can be modelled as <i>I</i> = <i>I</i><sup>(0)</sup>(1 + <i>K</i>) +
<i>Θ</i>, where <i>K</i> is the sensor's fixed PRNU pattern and <i>Θ</i> random noise (shot, read, quantisation).
A denoising filter <i>F</i> gives the residual <i>R</i> = <i>I</i> − <i>F</i>(<i>I</i>), and <i>K</i> is estimated
from several frames by the maximum-likelihood estimator [8]</p>
<math display="block"><mover><mi>K</mi><mo>^</mo></mover><mo>=</mo><mfrac><mrow><msub><mo>∑</mo><mi>t</mi></msub><msub><mi>R</mi><mi>t</mi></msub><msub><mi>I</mi><mi>t</mi></msub></mrow><mrow><msub><mo>∑</mo><mi>t</mi></msub><msubsup><mi>I</mi><mi>t</mi><mn>2</mn></msubsup></mrow></mfrac><mo>.</mo><mspace width="2em"/><mo>(</mo><mn>2</mn><mo>)</mo></math>
<p>Generators do not capture light through a sensor, but they leave their own traces (up-sampling grids, smooth
textures) and some can reproduce a stable pattern; the proposal therefore treats no single noise statistic as
decisive and lets a small classifier combine several of them.</p>
<p><b>GenBuster-200K</b> [5] (BusterX, 2025) contains high-resolution clips from recent generators together with
real videos, all delivered in the same format (1024 × 1024, 24 fps, HEVC, 5 s), which makes it a convenient
format-matched benchmark. We use its public "mini" training split.</p>

<h2>3&nbsp;&nbsp;Reproduction Summary (Assignment 2)</h2>
{html_a2}
<p>The official D3 settings were reproduced with a clean re-implementation that mirrors the authors' code
(XCLIP-B/16, L2, 16 frames at 8 fps from a 3-s window, BGR input with ImageNet normalisation). Over three
frame-sampling seeds the mean AP is <b>{a2main['mAP_mean']:.2f} ± {a2main['mAP_std']:.2f} %</b> against 98.46 %
reported (seed 0: 97.74 %); 9 of 10 subsets are within about 0.4 points and WildScrape is the outlier
(−4.4). The paper's ablation trends (L2 &gt; cosine, second &gt; first order, gradual loss under blur) were
reproduced; the JPEG drop was not (D3 lost nothing under real JPEG compression). Six reproducibility problems
were documented, two of them silent: an unsatisfiable <code>requirements.txt</code>, an XCLIP encoder that loads
<i>without its weights</i> under transformers 5.x, a crash on Python 3.14, a JPEG attack that does not
compress with the pinned albumentations, undocumented preprocessing, and fragile utilities; XCLIP also only
accepts frame counts that are multiples of 8. The extra test — camera-original VISION reals against
GenVidBench/VidProM fakes — gave a mean AUC of {a2_cam_auc:.1f} % (still {a2_motion['still']:.1f}, move
{a2_motion['move']:.1f}, pan/rotate {a2_motion['panrot']:.1f} %). That test had a caveat that this study removes:
reals were 720p/1080p camera files and fakes low-resolution web clips, so resolution and codec differed between
classes. Everything in this report uses the Assignment 2 D3 code without changes.</p>

<h2>4&nbsp;&nbsp;Proposed Method: D3-N</h2>
<p><b>Idea.</b> Keep D3's motion evidence and add evidence about <i>how the noise behaves</i>, which a genuine
camera produces regardless of motion. All noise features are training-free statistics; only their combination
is learned, by a logistic regression with ten inputs (cheap, interpretable, CPU only).</p>
<p><b>Step 1 – residuals.</b> From each format-matched clip (Section 5.2) the first 32 frames are converted to
grey, and each frame is denoised once with the wavelet filter of the standard PRNU implementation
(Daubechies-8, 4 levels, σ = 5 [8]), giving <i>R</i><sub>t</sub>.</p>
<p><b>Step 2 – fixed-pattern features (group A).</b> <i>K̂</i> is computed with Eq. (2), zero-meaned and Wiener
filtered as in [8], separately from frames 1–16 (<i>K̂</i><sub>A</sub>) and 17–32 (<i>K̂</i><sub>B</sub>). Their
normalised cross-correlation <i>S</i><sub>FP</sub> = ρ(<i>K̂</i><sub>A</sub>, <i>K̂</i><sub>B</sub>) measures
whether a pattern stays locked to the pixel grid over time; spectral peakiness and flatness of <i>K̂</i> describe
its <i>type</i> (generator up-sampling produces periodic peaks; sensor noise is close to white).</p>
<p><b>Step 3 – noise–intensity and temporal features (group B).</b> Pixels are grouped into 8 intensity bins
μ<sub>k</sub> of the denoised frame and the residual variance σ<sub>t</sub><sup>2</sup>(μ<sub>k</sub>) is
measured. Its log–log slope captures signal-dependent (shot) noise, and its stability over windows <i>w</i> of 8
frames is the proposal's statistic</p>
<math display="block"><msub><mi>S</mi><mtext>NI</mtext></msub><mo>=</mo><munder><mtext>median</mtext><mi>w</mi></munder><mrow><mo>(</mo><mfrac><mn>1</mn><mi>K</mi></mfrac><munderover><mo>∑</mo><mrow><mi>k</mi><mo>=</mo><mn>1</mn></mrow><mi>K</mi></munderover><mfrac><mrow><msub><mtext>std</mtext><mrow><mi>t</mi><mo>∈</mo><mi>w</mi></mrow></msub><msubsup><mi>σ</mi><mi>t</mi><mn>2</mn></msubsup><mo>(</mo><msub><mi>μ</mi><mi>k</mi></msub><mo>)</mo></mrow><mrow><msub><mtext>mean</mtext><mrow><mi>t</mi><mo>∈</mo><mi>w</mi></mrow></msub><msubsup><mi>σ</mi><mi>t</mi><mn>2</mn></msubsup><mo>(</mo><msub><mi>μ</mi><mi>k</mi></msub><mo>)</mo></mrow></mfrac><mo>)</mo></mrow><mo>.</mo><mspace width="2em"/><mo>(</mo><mn>3</mn><mo>)</mo></math>
<p>The temporal-noise ratio compares the residual difference between consecutive frames with the residual
itself: fresh, independent sensor noise in every frame pushes it up, a frozen or synthesised residual pushes it
down.</p>
<p><b>Step 4 – combination.</b> Group M (pixel motion of the denoised frames) is added as a control, and group D
is D3's second- and first-order scores. A standardised logistic regression (class-balanced, C = 1, median
imputation for the rare undefined slope) combines all ten features (Table 3); no direction is assumed for any
feature. <b>D3-N+cam</b> is the same model trained with camera-original reals from half of the VISION devices
added to the training set (additional training data).</p>
{html_feat}
<p><b>Hypotheses.</b> <b>H1</b>: D3's accuracy carries over to newer generators (GenBuster). <b>H2</b>: on
camera-original video with format-matched fakes D3 loses accuracy, mostly on low-motion clips. <b>H3</b>: the
noise features are complementary to D3, so D3-N has a higher AUC than D3 on unseen generators and fewer false
positives on unseen phones. <b>H4</b>: the noise cue weakens under re-compression more than D3.</p>

<h2>5&nbsp;&nbsp;Experimental Setup</h2>
<h3>5.1&nbsp;&nbsp;Data</h3>
{html_data}
<h3>5.2&nbsp;&nbsp;Format matching (shortcut control)</h3>
<p>Following proposal Sec. 7.2, every video — real or fake — is turned into the same kind of clip with FFmpeg:
1-s offset, 4 s long, <b>centre crop of 256 × 256 native pixels (no resizing, which would destroy sensor
noise)</b>, 24 fps, x264 CRF 23. Classes therefore cannot be told apart by resolution, frame rate or codec. D3 and
D3-N both see exactly these clips (D3 additionally on the original GenBuster files, the official protocol).
One VISION file (D33, YouTube copy) is corrupt and was dropped; clips with fewer than 32 frames are excluded.</p>
<h3>5.3&nbsp;&nbsp;Baselines, protocols and splits</h3>
<ul>
<li><b>Original model</b>: the numbers reported in [1] (GenVideo only; [1] does not report the new datasets).
<b>Reproduced baseline</b>: our D3 (Assignment 2 code, seed 0). <b>Proposed</b>: Noise-LR (groups A+B+M only),
D3-N and D3-N+cam.</li>
<li><b>P1 – unseen generators.</b> GenBuster reals are split 50/50 by a hash of the file name. For each of the
four generators: train on the train reals and the train half of the other three generators, test on the test
reals and the test half of the held-out one.</li>
<li><b>P2 – unseen cameras.</b> Train on all of GenBuster-train (D3-N) or on it plus the VISION devices of the
training half (D3-N+cam; devices split by hash, so no phone is in both halves). Test: VISION test-device and all
FloreView clips (never used in training) as reals vs the GenBuster test fakes. The decision threshold is fixed
<i>before</i> testing at 5 % FPR on out-of-fold (5-fold) training reals; for D3 at the 95th percentile of the
training reals.</li>
<li><b>P3 – re-compression.</b> The P2 test clips of both classes re-encoded at CRF 28 and 35 (simulated
sharing), and VISION's own WhatsApp/YouTube copies as additional reals; models and thresholds unchanged.</li>
</ul>
<h3>5.4&nbsp;&nbsp;Metrics and statistics</h3>
<p>AUC with fake = positive (the proposal's definition; AUC is convention-free), AP, TPR, FPR and balanced
accuracy at the fixed threshold, confusion matrices, and attack success rate (share of fakes detected before
re-encoding that are missed after it). 95 % bootstrap confidence intervals (1000 resamples, stratified by
class); paired <b>DeLong</b> tests for AUC differences on the same clips; exact <b>McNemar</b> tests for
paired decisions; motion-stratified AUC to separate noise evidence from motion. Note that Assignment 2 used AP
with real = positive (the paper's convention); Table 5 reports both so that the numbers connect.</p>
<h3>5.5&nbsp;&nbsp;Implementation</h3>
<p>Same machine as Assignment 2 (RTX 4000 Ada 20 GB, 28 cores, Ubuntu 26.04). D3 runs in the Assignment 2
environment (Python 3.11, torch 2.8, transformers 4.57); noise features in Python 3.14 with PyWavelets and
the Politecnico di Milano PRNU code; scikit-learn 1.9 for the classifier. Noise features cost about 1–2 s per
clip on one CPU core (about 10 min for all clips on 24 cores); D3 about 1–2 min per 1000 clips on the GPU; the
classifier trains in under a second. Everything is run by <code>a3/run_a3.sh</code>; per-clip features and
scores are in <code>a3/results/</code>, logs in <code>logs/a3_*</code>.</p>

<h2>6&nbsp;&nbsp;Results and Analysis</h2>
<h3>6.1&nbsp;&nbsp;H1 – reproduced D3 on a new dataset (GenBuster)</h3>
{html_h1}
<p>D3 transfers poorly to the 2024–25 generators: mean AP {h1_ap:.1f} % and AUC {h1_auc:.1f} % on the original
files, against 97.79 % mAP on GenVideo. <b>H1 is rejected.</b> D3 is weakest on CogVideoX and LTX-Video. A plausible reason, not tested
here, is that recent generators produce less regular feature-space motion than GenVideo's older models, which
removes the gap that D3's second-order statistic relies on. Cropping to the matched
256 × 256 clips costs a further {h1_auc - h1.loc['Mean', 'AUC matched']:.1f} AUC points (the encoder sees a
zoomed-in region), so all comparisons below use the matched clips for every method.</p>
<div class="fig">{svg('a3_fig_genbuster')}<div class="cap"><b>Figure 1.</b> AUC per held-out generator on
GenBuster: D3 on the original files and on matched clips, and the proposed models under leave-one-generator-out
training.</div></div>
<h3>6.2&nbsp;&nbsp;P1 – unseen generators</h3>
{html_p1}
<p>On every held-out generator D3-N has a higher AUC than D3 (mean {p1_dn:.1f} vs {p1_d3:.1f} %, +{p1_dn - p1_d3:.1f}
points; largest DeLong p = {pv(p1_p_max)}). Most of the gain is already in Noise-LR ({p1_n:.1f} %): adding D3 to
the noise features changes little ({p1_dn - p1_n:+.1f}). EasyAnimate is almost perfectly separated by the noise
features ({p1.loc['EasyAnimate', 'D3-N']:.1f} %), CogVideoX remains the hardest
({p1.loc['CogVideoX', 'D3-N']:.1f} %).</p>

<h3>6.3&nbsp;&nbsp;P2 – unseen cameras (camera-original phone video)</h3>
{html_p2}
<p>With format matching, D3 is at chance on camera-original video (AUC {d3c['AUC']:.1f} %) and, at a threshold
that gives 5 % FPR on its own training reals, it flags <b>{d3c['FPR']:.1f} %</b> of genuine phone videos while
detecting only {d3c['TPR']:.1f} % of fakes. <b>H2 is supported</b>, and Figure 4 shows the failure is worst on
static scenes (VISION still {still['D3']:.0f} %, FloreView "Flat" — walls and skies — {flat['D3']:.0f} % FPR).
D3-N reaches {dnc['AUC']:.1f} % and D3-N+cam <b>{dcc['AUC']:.1f} %</b> (95 % CI {dcc['CI']}), with false-positive
rates of {dnc['FPR']:.1f} % and {dcc['FPR']:.1f} % on phones never seen in training, i.e. the threshold set on
training data holds on unseen devices. The improvements over D3 are significant under both tests (Table 8); adding
camera reals to training helps further (Δ AUC {tst.loc['D3-N+cam vs D3-N', 'dAUC']:+.2f}, DeLong
p {pv(tst.loc['D3-N+cam vs D3-N', 'p_DeLong'])}), mostly on VISION. <b>H3 is supported</b>, with two
qualifications. First, the detection rate at 5 % FPR is modest ({dcc['TPR']:.0f} %), so D3-N is a much better
ranker than D3 but not a reliable stand-alone detector. Second, the gain comes from the noise features: trained
on web reals only, D3-N ({dnc['AUC']:.1f} %) is even <i>below</i> Noise-LR ({nlc['AUC']:.1f} %), because the D3
weights learned on web video do not transfer to camera video, where static real scenes look "generated" to D3.
Only when camera reals are in the training set does D3 contribute a little (D3-N+cam {dcc['AUC']:.1f} % vs
{abl.loc['Noise-LR (A+B+M)', 'P2 AUC (+cam)']:.1f} % for the noise features alone with camera training, Table 9).</p>
<div class="row"><div class="fig" style="width:36%">{svg('a3_fig_roc_camera')}<div class="cap"><b>Figure 2.</b>
ROC on the camera-original test set (AUC in brackets).</div></div>
<div style="width:62%">{html_tests}</div></div>
<div class="fig">{svg('a3_fig_confusion')}<div class="cap"><b>Figure 3.</b> Confusion matrices on the
camera-original test set at the fixed thresholds (counts and row %). Rows: true class.</div></div>
<div class="fig">{svg('a3_fig_fpr_groups')}<div class="cap"><b>Figure 4.</b> False-positive rate on genuine
phone video by scene and codec (dotted line: the 5 % target). VISION: still / walking / pan-rotate; FloreView:
H.264 vs HEVC, Flat (walls, sky) vs Nat (natural scenes).</div></div>

<h3>6.4&nbsp;&nbsp;Where does the gain come from?</h3>
{html_abl}
<p>The ablation (Table 9) raises an obvious concern: <b>motion alone</b> already reaches
{abl_mo['P1 mean AUC (LOGO)']:.1f} % (P1) and {abl_mo['P2 AUC (web-trained)']:.1f} % (P2), because generated clips
move less than real ones. If D3-N only learned "little motion = fake", it would be a dataset shortcut, not sensor
evidence. Two results argue against that. First, the noise features <i>without</i> motion (A+B) reach
{abl_nomo['P1 mean AUC (LOGO)']:.1f} % and {abl_nomo['P2 AUC (web-trained)']:.1f} %. Second, and more directly,
inside motion quartiles (Table 10) motion can no longer separate the classes (at most {mo_q_max:.0f} %, around
chance in several quartiles), whereas the noise-only model stays at {gb_q_min:.0f}–{gb_strata['Noise, no motion (A+B)'].max():.0f} %
on GenBuster and {cam_q_min:.0f}–{cam_strata['Noise, no motion (A+B)'].max():.0f} % on camera video. Its best
quartile is the <b>least-moving</b> one on camera video ({q1['Noise, no motion (A+B)']:.1f} % vs
{q1['D3']:.1f} % for D3): exactly the static scenes where D3 fails and where a fixed sensor pattern is easiest to
measure. Fixed-pattern features alone (A) are weaker than the noise–intensity/temporal group (B).</p>
{html_strata}
<div class="fig">{svg('a3_fig_features')}<div class="cap"><b>Figure 5.</b> Left, middle: distribution of two noise
features for web reals, camera reals and fakes. Right: standardised logistic-regression weights (positive =
pushes towards "fake").</div></div>
<p>The learned directions are informative. The fixed-pattern stability <i>S</i><sub>FP</sub> is <i>higher</i>
for fakes (single-feature AUC {single.loc['fp_stab', 'Camera test (P2)']:.1f} % on the camera test): generated
clips — often near-static and smooth — have residuals that repeat from frame to frame, so "a stable pattern" is
not evidence of a camera, as the proposal anticipated [7]. What distinguishes real cameras is the
<b>temporal-noise ratio</b> (single-feature AUC {single.loc['tn_ratio', 'Camera test (P2)']:.1f} %; an AUC below 50 %
means the feature is <i>higher</i> for reals): a sensor adds fresh noise to every frame, which a generator — or an encoder that smooths it —
does not reproduce. The strongest weights of D3-N+cam are on {', '.join(coef_top)}.</p>

<h3>6.5&nbsp;&nbsp;P3 – robustness to re-compression</h3>
{html_p3}
<p>Contrary to <b>H4</b>, re-encoding at CRF 28 and 35 does not hurt the noise-based models: D3-N+cam goes from
{rob23['AUC D3-N+cam']:.1f} % to {rob35['AUC D3-N+cam']:.1f} % AUC with FPR {rob23['FPR D3-N+cam']:.1f} →
{rob35['FPR D3-N+cam']:.1f} %, and only {rob35['ASR D3-N+cam']:.1f} % of previously detected fakes escape at
CRF 35 (D3: {rob35['ASR D3']:.1f} %, from a much smaller detected set). The reason is that the clips were
already compressed at CRF 23 for both classes, so the features rely on noise that survives H.264 (temporal
behaviour across frames) rather than on fine detail, and re-encoding degrades both classes alike. Real
re-sharing is harsher (Table 12): on VISION's WhatsApp copies the FPR of D3-N+cam rises from {nat['D3-N+cam']:.1f}
to {wa['D3-N+cam']:.1f} % (D3: {wa['D3']:.1f} %), because WhatsApp re-encodes at a much lower bit rate (and usually lower
resolution), removing much of the sensor noise. YouTube copies are handled well.</p>
<div class="fig">{svg('a3_fig_robustness')}<div class="cap"><b>Figure 6.</b>
Left: AUC after re-encoding. Right: FPR on VISION test-device reals, native vs shared.</div></div>
{html_shared}

<h2>7&nbsp;&nbsp;Discussion</h2>
<h3>7.1&nbsp;&nbsp;What improved</h3>
<ul>
<li>On unseen generators the AUC rose from {p1_d3:.1f} % (D3) to {p1_dn:.1f} % (D3-N), significant for every
held-out generator.</li>
<li>On unseen phones the AUC rose from {d3c['AUC']:.1f} % to {dcc['AUC']:.1f} % and the false-positive rate fell
from {d3c['FPR']:.1f} % to {dcc['FPR']:.1f} %, with the threshold fixed in advance. On static scenes the FPR fell
from {flat['D3']:.0f} to {flat['D3-N+cam']:.0f} % (FloreView Flat) and from {still['D3']:.0f} to
{still['D3-N+cam']:.0f} % (VISION still), the latter still above the 5 % target.</li>
<li>Using camera-original reals for training (D3-N+cam) gave a further significant gain, at no extra cost.</li>
<li>The method adds about 1–2 s of CPU time per clip and a 10-parameter linear model, so D3's efficiency claim
is largely preserved.</li>
</ul>
<h3>7.2&nbsp;&nbsp;Why it works — and where it fails</h3>
<p>D3 measures <i>what</i> moves; D3-N adds <i>how the pixels are produced</i>. A genuine sensor adds new,
signal-dependent noise to every frame, independent of scene content, so the temporal-noise and noise–intensity
statistics carry evidence even when nothing moves. Generated clips are synthesised as a whole: their residuals
are smoother and more repetitive over time, which is why the fixed-pattern stability turned out to be a
<i>fake</i> indicator, not a camera indicator. The motion-stratified analysis shows this is not a shortcut.
D3's own contribution inside D3-N is small: on matched 256 × 256 crops its second-order statistic is close to
chance for recent generators and inverted on static camera scenes, so the gain comes from the noise features, and
the honest summary is that the noise evidence <i>replaces</i> rather than complements D3 on these data (H3 holds
for the combined model, but not because of D3). The method fails where the
noise is gone or does not look like a camera's: re-shared WhatsApp video, very bright or dark scenes (few
pixels per intensity bin), and generators whose output already contains plausible temporal noise
(CogVideoX is the hardest). At 5 % FPR, more than half of the fakes are still missed.</p>
<h3>7.3&nbsp;&nbsp;Limitations</h3>
<ul>
<li><b>Real-class domain.</b> GenBuster reals are web videos with weak sensor traces, so the web-trained models
learn "web vs generated" as much as "camera vs generated"; adding camera reals helped, but the fake class has no
camera-original counterpart in the same scenes.</li>
<li><b>Coverage.</b> D3-N needs at least 256 × 256 native pixels and 32 frames at 24 fps, so it was not applied
to GenVideo, whose clips are often smaller or 8 fps; the original-vs-reproduced comparison therefore remains on
GenVideo only.</li>
<li><b>Adaptive attackers.</b> Noise injection or PRNU transfer (proposal Sec. 7.4) were not tested; a generator
or post-process that adds realistic temporal noise could defeat the features.</li>
<li><b>Single crop and split.</b> One centre crop per clip and one hash split; bootstrap CIs cover sampling of
clips, not of splits. One seed for D3's frame window (Assignment 2 showed ±0.08 mAP across seeds).</li>
<li><b>No modern phone modes.</b> FloreView phones date from 2019–22; night or portrait video modes with synthetic
noise (proposal RQ3) were not available.</li>
</ul>

<h2>8&nbsp;&nbsp;Conclusion</h2>
<p>The reproduced D3 is accurate on the benchmark it was designed for (GenVideo, 97.79 % mAP vs 98.46 %) but
not on newer generators (GenBuster AUC {h1_auc:.1f} %) or on genuine phone video (AUC {d3c['AUC']:.1f} %,
{d3c['FPR']:.1f} % false positives), and it fails worst on static scenes. Adding seven training-free sensor-noise
consistency features — the core idea of my research proposal — raises the AUC to {p1_dn:.1f} % on unseen
generators and to {dcc['AUC']:.1f} % on unseen phones with {dcc['FPR']:.1f} % false positives, significantly
better than D3, and a motion-stratified analysis shows that this comes from noise evidence, strongest exactly
where D3 is weakest. The evidence that separates cameras from generators is fresh temporal noise, not a stable
pattern. The detection rate at low FPR and re-shared WhatsApp video remain open problems, which the thesis will
address with the attack and smartphone experiments of the proposal.</p>
<p><b>Code and documentation.</b> <code>a3/PLAN.md</code> (design), <code>a3/run_a3.sh</code> (all
experiments), <code>a3/make_clips.py</code>, <code>a3/noise_features.py</code>, <code>a3/experiments.py</code>,
per-clip CSVs in <code>a3/results/</code>, logs in <code>logs/a3_*</code>, requirement checklist in
<code>a3/CHECKLIST.md</code>.</p>

<h2>9&nbsp;&nbsp;References</h2>
<ol class="refs">
<li>C. Zheng, R. Suo, C. Lin, Z. Zhao, L. Yang, S. Liu, M. Yang, C. Wang, C. Shen. "D3: Training-free
AI-generated video detection using second-order features." <i>Proc. IEEE/CVF ICCV</i>, 2025. arXiv:2508.00701.</li>
<li>B. Ni, H. Peng, M. Chen, S. Zhang, G. Meng, J. Fu, S. Xiang, H. Ling. "Expanding language-image pretrained
models for general video recognition." <i>ECCV</i>, 2022.</li>
<li>H. Chen, Y. Hong, Z. Huang, Z. Xu, Z. Gu, Y. Li, J. Lan, H. Zhu, J. Zhang, W. Wang, H. Li. "DeMamba:
AI-generated video detection on million-scale GenVideo benchmark." arXiv:2405.19707, 2024.</li>
<li>D. Shullani, M. Fontani, M. Iuliani, O. Al Shaya, A. Piva. "VISION: a video and image dataset for source
identification." <i>EURASIP J. on Information Security</i>, 2017:15, 2017.</li>
<li>H. Wen, Y. He, Z. Huang, et al., G. Cheng. "BusterX: MLLM-powered AI-generated video forgery detection and
explanation." arXiv:2505.12620, 2025 (GenBuster-200K dataset).</li>
<li>D. Baracchi, D. Shullani, M. Iuliani, A. Piva. "FloreView: An image and video dataset for forensic analysis."
<i>IEEE Access</i>, vol. 11, pp. 109267–109282, 2023.</li>
<li>T. Aslam. "Detecting diffusion-generated videos through spatio-temporal sensor-noise consistency."
Research proposal (Assignment 1), MG 3010, FAST-NUCES, 2026.</li>
<li>M. Chen, J. Fridrich, M. Goljan, J. Lukáš. "Determining image origin and integrity using sensor noise."
<i>IEEE Trans. Information Forensics and Security</i>, 3(1):74–90, 2008. Implementation: Politecnico di Milano,
prnu-python.</li>
<li>E. R. DeLong, D. M. DeLong, D. L. Clarke-Pearson. "Comparing the areas under two or more correlated receiver
operating characteristic curves: a nonparametric approach." <i>Biometrics</i>, 44(3):837–845, 1988.</li>
</ol>
</body></html>
"""
(REP / 'report.html').write_text(doc)
pdf = REP / 'D3N_extension_report.pdf'
subprocess.run(['google-chrome', '--headless=new', '--no-sandbox', '--disable-gpu', '--no-pdf-header-footer',
                f'--print-to-pdf={pdf}', str(REP / 'report.html')], check=True, capture_output=True)
pages = subprocess.run(['pdfinfo', str(pdf)], capture_output=True, text=True).stdout
print([l for l in pages.splitlines() if l.startswith('Pages')], pdf)
