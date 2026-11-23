"""Build all tables (CSV + LaTeX snippets) and figures from the per-video score files."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from metrics import FAKES, PAPER_NAMES, bootstrap_map, subset_table, sample

ROOT = Path(__file__).resolve().parents[1]
R, OUT, FIG = ROOT / 'results/genvideo', ROOT / 'results/tables', ROOT / 'report/figures'
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150, 'savefig.bbox': 'tight'})

# ---- numbers reported in the paper (arXiv 2508.00701v2) ----
PAPER_T1 = dict(zip(FAKES, [98.53, 99.39, 98.52, 97.22, 97.12, 99.52, 98.68, 99.18, 99.91, 96.49]))
PAPER_T1_MAP = 98.46
PAPER_T7 = {  # GenVideo column of Table 7: (L2, Cos)
    'DINO-base': (95.84, 87.17), 'DINO-large': (94.92, 85.33), 'CLIP-16': (97.00, 87.82),
    'XCLIP-16': (97.72, 91.30), 'CLIP-32': (96.73, 87.87), 'XCLIP-32': (96.99, 90.43),
    'ResNet-18': (96.39, 89.73), 'VGG-16': (96.97, 92.63), 'EfficientNet-b4': (94.28, 85.51),
    'MobileNet-v3': (95.47, 87.14)}
PAPER_T6 = {  # Table 6 (mAP on GenVideo): blur sigma 0..4, jpeg q 100..60
    'XCLIP-16': ([98.46, 97.63, 94.43, 93.19, 92.69], [98.46, 97.11, 96.24, 95.63, 94.50]),
    'MobileNet-v3': ([96.86, 95.92, 87.91, 84.66, 84.38], [96.86, 94.58, 91.29, 88.31, 85.95])}
PAPER_T8 = {'1st': (95.69, 93.45), '2nd': (98.46, 97.72)}  # GenVideo (mAP, mean AUC)
PAPER_TIME_PER_1000 = 56.0


def load(name):
    p = R / f'{name}.csv'
    return pd.read_csv(p) if p.exists() else None


def mean_ap_auc(df, col='score2_l2', seed=0):
    t = subset_table(df, col, seed=seed)
    return t.loc['mean', 'AP'], t.loc['mean', 'AUC']


summary = {}

# ---------------- Table 1: per-subset AP, three frame-sampling seeds ----------------
seeds = [s for s in range(3) if load(f'xclip16_s{s}') is not None]
per_seed = {s: subset_table(load(f'xclip16_s{s}'), 'score2_l2', seed=0) for s in seeds}
t1 = pd.DataFrame({'Paper AP': pd.Series(PAPER_T1)})
for s in seeds:
    t1[f'AP s{s}'] = per_seed[s]['AP']
t1['AP mean'] = t1[[f'AP s{s}' for s in seeds]].mean(1)
t1['AP std'] = t1[[f'AP s{s}' for s in seeds]].std(1)
t1['AUC mean'] = pd.concat([per_seed[s]['AUC'] for s in seeds], axis=1).mean(1)
t1.loc['mean', 'Paper AP'] = PAPER_T1_MAP
for c in t1.columns[1:]:
    t1.loc['mean', c] = t1.loc[FAKES, c].mean() if c != 'AP std' else np.std(
        [per_seed[s].loc['mean', 'AP'] for s in seeds], ddof=1)
t1['Diff'] = t1['AP mean'] - t1['Paper AP']
t1.index = [PAPER_NAMES.get(i, 'mAP') for i in t1.index]
t1.round(2).to_csv(OUT / 'table1_genvideo.csv')
ci_ap, ci_auc = bootstrap_map(load('xclip16_s0'), n_boot=1000)
summary['main'] = {'mAP_mean': t1.loc['mAP', 'AP mean'], 'mAP_std': t1.loc['mAP', 'AP std'],
                   'mAUC_mean': t1.loc['mAP', 'AUC mean'], 'ci_ap_s0': list(ci_ap), 'ci_auc_s0': list(ci_auc)}

# full-data result (no 1000-video cap) and cap-sampling variance
df0 = load('xclip16_s0')
full = subset_table(df0, max_len=10 ** 9)
caps = [subset_table(df0, seed=k).loc['mean', 'AP'] for k in range(20)]
summary['full_data_mAP'] = full.loc['mean', 'AP']
summary['cap_sampling_mAP'] = [float(np.mean(caps)), float(np.std(caps)), float(np.min(caps)), float(np.max(caps))]
summary['counts'] = df0.groupby('subset').size().to_dict()

# ---------------- Tables 7 + 8: encoders, L2/cos, 1st/2nd order ----------------
rows = []
for enc in PAPER_T7:
    df = load('xclip16_s0' if enc == 'XCLIP-16' else f'{enc}_s0')
    if df is None:
        continue
    r = {'Encoder': enc, 'Paper L2': PAPER_T7[enc][0], 'Paper Cos': PAPER_T7[enc][1]}
    for col, key in [('score2_l2', 'L2'), ('score2_cos', 'Cos'), ('score1_l2', '1st L2')]:
        ap, auc = mean_ap_auc(df, col)
        r[f'{key} mAP'], r[f'{key} AUC'] = ap, auc
    rows.append(r)
t7 = pd.DataFrame(rows).set_index('Encoder')
t7.round(2).to_csv(OUT / 'table7_encoders.csv')

# ---------------- Table 6: robustness ----------------
rob = []
for enc in PAPER_T6:
    clean = load('xclip16_s0' if enc == 'XCLIP-16' else f'{enc}_s0')
    if clean is None:
        continue
    c_ap = mean_ap_auc(clean)[0]
    for kind, levels, paper in [('blur', [0, 1, 2, 3, 4], PAPER_T6[enc][0]), ('jpeg', [100, 90, 80, 70, 60], PAPER_T6[enc][1])]:
        for lv, p in zip(levels, paper):
            d = clean if lv in (0, 100) else load(f'{enc}_{kind}{lv}')
            if d is None:
                continue
            rob.append({'Encoder': enc, 'Op': kind, 'Level': lv, 'Paper': p, 'Ours': mean_ap_auc(d)[0]})
rob = pd.DataFrame(rob)
rob.round(2).to_csv(OUT / 'table6_robustness.csv', index=False)

# ---------------- implementation ablations ----------------
abl = {}
for name, label in [('xclip16_s0', 'Official (BGR, 16 frames)'), ('xclip16_rgb', 'RGB input'),
                    ('xclip16_f12', '12 frames'), ('xclip16_f8', '8 frames')]:
    d = load(name)
    if d is not None:
        abl[label] = mean_ap_auc(d)
pd.DataFrame(abl, index=['mAP', 'mean AUC']).T.round(2).to_csv(OUT / 'table_impl_ablation.csv')

# ---------------- timing ----------------
timing = {}
for f in sorted((ROOT / 'logs').glob('score_*.log')):
    for line in f.read_text().splitlines():
        if 'per 1000 videos' in line:
            timing[f.stem.replace('score_', '')] = float(line.split('(')[1].split('s per')[0])
summary['timing_s_per_1000'] = timing

# ---------------- extra: VISION vs GenVidBench ----------------
ext = pd.read_csv(ROOT / 'results/ext/xclip16_seed0.csv') if (ROOT / 'results/ext/xclip16_seed0.csv').exists() else None
if ext is not None:
    EF = ['ms', 'pika', 't2vz', 'vc2', 'svd', 'mora', 'OpenSora', 'cogvideo', 'Sora', 'keling']
    te = subset_table(ext, real_name='VISION_native', fakes=EF)
    te.round(2).to_csv(OUT / 'table_ext_vision.csv')
    tr = subset_table(ext, real_name='VISION_native', fakes=['VISION_WA', 'VISION_YT'])
    tr.round(2).to_csv(OUT / 'table_ext_vision_realreal.csv')
    v = ext[ext.subset == 'VISION_native'].copy()
    v['motion'] = v.video.str.extract(r'_(still|move|panrot)_')[0]
    mot = {}
    for m, g in v.groupby('motion'):
        e2 = pd.concat([g.assign(subset='VISION_native'), ext[ext.subset.isin(EF)]])
        mot[m] = subset_table(e2, real_name='VISION_native', fakes=EF).loc['mean', 'AUC']
    summary['ext_auc_by_motion'] = mot

Path(OUT / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))

# =============================== figures ===============================
# Fig A: reproduced vs paper per subset
fig, ax = plt.subplots(figsize=(6.6, 2.4))
x = np.arange(len(FAKES)); names = [PAPER_NAMES[f] for f in FAKES]
ax.bar(x - 0.2, [PAPER_T1[f] for f in FAKES], 0.4, label='Paper', color='#9aa5b1')
ap_mean = [t1.loc[PAPER_NAMES[f], 'AP mean'] for f in FAKES]
ap_std = [t1.loc[PAPER_NAMES[f], 'AP std'] for f in FAKES]
ax.bar(x + 0.2, ap_mean, 0.4, yerr=ap_std, capsize=2, label='Reproduced (3 seeds)', color='#2b6cb0')
ax.set_xticks(x, names); ax.set_ylabel('AP (%)'); ax.set_ylim(min(60, min(ap_mean) - 5), 100)
ax.legend(loc='lower left', fontsize=7, ncol=2); ax.grid(axis='y', alpha=.3)
fig.savefig(FIG / 'fig_table1_bars.svg'); plt.close(fig)

# Fig B: score distributions real vs fake (seed 0)
fig, ax = plt.subplots(figsize=(3.3, 2.4))
bins = np.linspace(0, np.percentile(df0.score2_l2, 99.5), 60)
ax.hist(df0[df0.label == 0].score2_l2, bins, density=True, alpha=.6, label='Real (MSR-VTT)', color='#2f855a')
ax.hist(df0[df0.label == 1].score2_l2, bins, density=True, alpha=.6, label='AI-generated (all)', color='#c53030')
ax.set_xlabel(r'D3 score $\sigma(F_2)$'); ax.set_ylabel('density'); ax.legend(fontsize=7)
fig.savefig(FIG / 'fig_score_hist.svg'); plt.close(fig)

# Fig C: ROC per subset (seed 0)
fig, ax = plt.subplots(figsize=(3.3, 2.6))
real = sample(df0[df0.subset == 'real_MSRVTT'], 1000, 0)
for f in FAKES:
    fk = sample(df0[df0.subset == f], 1000, 0)
    y = np.r_[np.ones(len(real)), np.zeros(len(fk))]; s = np.r_[real.score2_l2, fk.score2_l2]
    fpr, tpr, _ = roc_curve(y, s); ax.plot(fpr, tpr, lw=1, label=PAPER_NAMES[f])
ax.plot([0, 1], [0, 1], 'k:', lw=.7); ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.legend(fontsize=5.5, ncol=2, loc='lower right')
fig.savefig(FIG / 'fig_roc.svg'); plt.close(fig)

# Fig D: "convergence" curve - mAP vs number of evaluated videos per class (stand-in for training curves)
ns = [25, 50, 100, 200, 400, 700, 1000]
fig, ax = plt.subplots(figsize=(3.3, 2.4))
for s in seeds:
    d = load(f'xclip16_s{s}')
    m, lo, hi = [], [], []
    for n in ns:
        v = [subset_table(d, max_len=n, seed=k).loc['mean', 'AP'] for k in range(10)]
        m.append(np.mean(v)); lo.append(np.min(v)); hi.append(np.max(v))
    ax.plot(ns, m, marker='o', ms=3, label=f'frame seed {s}'); ax.fill_between(ns, lo, hi, alpha=.15)
ax.axhline(PAPER_T1_MAP, color='k', ls='--', lw=.8, label='paper')
ax.set_xscale('log'); ax.set_xlabel('videos per class'); ax.set_ylabel('mAP (%)'); ax.legend(fontsize=6)
fig.savefig(FIG / 'fig_convergence.svg'); plt.close(fig)

# Fig E: robustness curves
if len(rob):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    for ax, kind, xl in [(axes[0], 'blur', r'Gaussian blur $\sigma$'), (axes[1], 'jpeg', 'JPEG quality')]:
        for enc, c in [('XCLIP-16', '#2b6cb0'), ('MobileNet-v3', '#dd6b20')]:
            g = rob[(rob.Encoder == enc) & (rob.Op == kind)]
            ax.plot(g.Level, g.Paper, ls='--', marker='s', ms=3, color=c, alpha=.6, label=f'{enc} paper')
            ax.plot(g.Level, g.Ours, ls='-', marker='o', ms=3, color=c, label=f'{enc} ours')
        ax.set_xlabel(xl); ax.grid(alpha=.3)
        if kind == 'jpeg':
            ax.invert_xaxis()
    axes[0].set_ylabel('mAP (%)'); axes[1].legend(fontsize=6)
    fig.savefig(FIG / 'fig_robustness.svg'); plt.close(fig)

print(t1.round(2).to_string()); print(t7.round(2).to_string()); print(rob.round(2).to_string())
print(json.dumps(summary, indent=1, default=float))
