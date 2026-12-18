"""Figures and LaTeX tables of the conference paper (vector PDF + 400-DPI PNG, IEEE column width).

Inputs: conference_paper/results/tables/c_*.csv (conference_experiments.py, calibration_analysis.py) and
a3/results/tables/single_features.csv. fig_features.pdf is produced by research_paper/paper_figures.py and
copied unchanged. Run (thesis venv, from genai_a2_d3/): python conference_paper/code/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TAB, OUT = HERE / 'results' / 'tables', HERE / 'figures'
W1 = 3.45
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'legend.fontsize': 6.5,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7})
COL = {'D3': '#4C72B0', 'CLIP-LP': '#8172B3', 'CLIP-Delta': '#B39DDB', 'DINOv2-LP': '#937860',
       'X-CLIP-LP': '#64B5CD', 'SNC': '#C44E52', 'D3+SNC': '#DD8452', 'CLIP+SNC': '#55A868'}
LAB = {'CLIP-Delta': r'CLIP-$\Delta$'}
MARK = {'SNC': 'o', 'D3': 's'}


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def fig_calibration():
    c = pd.read_csv(TAB / 'c_calibration_curve.csv')
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for m in ['CLIP-LP', 'CLIP-Delta', 'DINOv2-LP', 'X-CLIP-LP', 'CLIP+SNC', 'D3', 'D3+SNC', 'SNC']:
        d = c[c.Method == m]
        ax.plot(d.target, d['FPR camera'], marker=MARK.get(m, '.'), ms=3, color=COL[m],
                lw=1.8 if m == 'SNC' else 1.0, label=LAB.get(m, m), zorder=3 if m == 'SNC' else 2)
    ax.plot([0, 20], [0, 20], 'k:', lw=0.8)
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 80)
    ax.set_xticks([1, 2, 5, 10, 15, 20])
    ax.set_xlabel('nominal FPR (%), set on web training reals')
    ax.set_ylabel('realised FPR on phones (%)')
    ax.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
              columnspacing=0.8)
    save(fig, 'fig_calibration')


def fig_groups():
    g = pd.read_csv(TAB / 'c_fpr_groups.csv').set_index('Method')
    n = pd.read_csv(TAB / 'c_fpr_groups_n.csv', index_col=0).iloc[:, 0]
    meths = ['D3', 'CLIP-LP', 'DINOv2-LP', 'X-CLIP-LP', 'SNC']
    cols = list(g.columns)
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    yy = np.arange(len(cols))[::-1]
    h = 0.16
    for i, m in enumerate(meths):
        ax.barh(yy + (2 - i) * h, g.loc[m, cols], h, color=COL[m], label=LAB.get(m, m))
    ax.set_yticks(yy, [f'{c} ({n[c]})' for c in cols])
    ax.axvline(5, color='k', lw=0.6, ls=':')
    ax.set_xlim(0, 100)
    ax.set_xlabel('FPR at nominal 5 % (%)  [dotted: target]')
    ax.legend(frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(0.35, 1.12), handlelength=1,
              columnspacing=0.6)
    save(fig, 'fig_fpr_groups')


# ------------------------------------------------------------------ LaTeX tables
NAMES = {'D3': 'D3~\\cite{zheng2025d3}', 'CLIP-LP': 'CLIP-LP', 'CLIP-Delta': 'CLIP-$\\Delta$',
         'DINOv2-LP': 'DINOv2-LP', 'X-CLIP-LP': 'X-CLIP-LP', 'SNC': '\\textbf{SNC (ours)}',
         'D3+SNC': 'D3+SNC', 'CLIP+SNC': 'CLIP+SNC'}
ORDER = ['D3', 'CLIP-LP', 'CLIP-Delta', 'DINOv2-LP', 'X-CLIP-LP', 'SNC', 'D3+SNC', 'CLIP+SNC']


def f1(x):
    return '--' if pd.isna(x) else f'{x:.1f}'


def tab_main():
    p1 = pd.read_csv(TAB / 'c_p1_logo.csv').set_index('Generator').loc['Mean']
    p2 = pd.read_csv(TAB / 'c_p2_camera.csv').set_index('Method')
    rc = pd.read_csv(TAB / 'c_recalibration.csv').set_index('Method')
    rows = []
    for m in ORDER:
        w = p2.loc[m]
        cam = p2.loc[m + '+cam'] if m + '+cam' in p2.index else None
        r = [NAMES[m], f1(p1[m]), f'{w.AUC:.1f}', f'{w["TPR@5"]:.1f}', f'{w["FPR@5"]:.1f}',
             f'{rc.loc[m, "TPR (cam thr)"]:.1f}', f'{rc.loc[m, "FPR (cam thr)"]:.1f}']
        r += ['--'] * 3 if cam is None else [f'{cam.AUC:.1f}', f'{cam["TPR@5"]:.1f}', f'{cam["FPR@5"]:.1f}']
        rows.append(r)
    body = ' \\\\\n'.join(' & '.join(r) for r in rows)
    tex = r"""\begin{table*}[t]
\centering
\caption{Main results. P1: mean leave-one-generator-out AUC (\%). P2: unseen phones (876 real, 967 fake); TPR and FPR (\%) at the threshold set for a nominal 5\% FPR before testing. \emph{Web}: trained on web reals; \emph{recal.}: same model, threshold re-set on 372 camera reals of the training phones; \emph{+cam}: retrained with them. FPRs within 2 points of the 5\% target are underlined.}
\label{tab:main}
\scriptsize
\begin{tabular}{@{}lr|rrr|rr|rrr@{}}
\toprule
 & P1 & \multicolumn{3}{c|}{P2, web training} & \multicolumn{2}{c|}{P2, recal.} & \multicolumn{3}{c}{P2, +cam training} \\
Method & AUC & AUC & TPR & FPR & TPR & FPR & AUC & TPR & FPR \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}
\end{table*}
"""
    # underline calibrated FPRs (|FPR-5| <= 2)
    import re
    out = []
    for line in tex.split('\n'):
        if line.startswith(tuple(NAMES.values())):
            cells = line.rstrip(' \\').split(' & ')
            for j in (4, 6, 9):
                try:
                    if abs(float(cells[j]) - 5) <= 2:
                        cells[j] = f'\\underline{{{cells[j]}}}'
                except ValueError:
                    pass
            line = ' & '.join(cells) + (' \\\\' if not line.endswith('\\\\') else ' \\\\')
        out.append(line)
    tex = '\n'.join(out)
    tex = re.sub(r'\\\\ \\\\', r'\\\\', tex)
    (HERE / 'tab_main.tex').write_text(tex)


def tab_p3():
    rr = pd.read_csv(TAB / 'c_p3_reencode.csv').set_index('Method')
    sh = pd.read_csv(TAB / 'c_p3_shared_fpr.csv').set_index('Method')
    rows = []
    for m in ['D3', 'CLIP-LP', 'DINOv2-LP', 'X-CLIP-LP', 'SNC', 'X-CLIP-LP+cam', 'DINOv2-LP+cam', 'SNC+cam']:
        nm = {'D3': 'D3', 'SNC': '\\textbf{SNC (ours)}', 'SNC+cam': '\\textbf{SNC+cam}'}.get(m, m)
        rows.append(' & '.join([nm] + [f1(rr.loc[m, c]) for c in ['CRF 23', 'CRF 28', 'CRF 35']] +
                               [f1(sh.loc[m, c]) for c in ['native', 'WhatsApp', 'YouTube']]))
    body = ' \\\\\n'.join(rows)
    (HERE / 'tab_p3.tex').write_text(r"""\begin{table}[t]
\centering
\caption{Re-encoding and sharing (P3). AUC (\%) of the P2 test set re-encoded with H.264, and FPR (\%) at the nominal 5\% threshold on the VISION test-device reals in native, WhatsApp and YouTube versions.}
\label{tab:p3}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}l|rrr|rrr@{}}
\toprule
 & \multicolumn{3}{c|}{AUC at CRF} & \multicolumn{3}{c}{FPR on VISION} \\
Method & 23 & 28 & 35 & native & WhatsApp & YouTube \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")


def tab_strata():
    s = pd.read_csv(TAB / 'c_motion_strata.csv')
    cols = ['D3', 'CLIP-LP', 'DINOv2-LP', 'X-CLIP-LP', 'SNC w/o motion', 'SNC']
    rows = [' & '.join([f'{r.Quartile} ({r["n real/fake"]})'] + [f1(r[c]) for c in cols]) for _, r in s.iterrows()]
    body = ' \\\\\n'.join(rows)
    (HERE / 'tab_strata.tex').write_text(r"""\begin{table}[t]
\centering
\caption{AUC (\%) within motion quartiles of the P2 test set (web training). Q1: least motion. SNC w/o M: groups A+B only.}
\label{tab:strata}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Quartile (real/fake) & D3 & CLIP & DINOv2 & X-CLIP & SNC w/o M & SNC \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")


# ------------------------------------------------------------------ additions for the 8-page version
A3T = HERE.parent / 'a3' / 'results' / 'tables'
A2T = HERE.parent / 'results' / 'tables'


def fig_roc():
    from sklearn.metrics import roc_curve
    d = np.load(HERE / 'results' / 'c_p2_scores.npz')
    y = d['y']
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.85), sharey=True)
    for ax, suf, ttl in [(axs[0], '', 'web training'), (axs[1], '_cam', '+cam training')]:
        for m in ['D3', 'CLIP-LP', 'DINOv2-LP', 'X-CLIP-LP', 'SNC']:
            k = m + suf if m + suf in d.files else (m if suf == '' or m == 'D3' else None)
            if k is None:
                continue
            f, t, _ = roc_curve(y, d[k])
            ax.plot(100 * f, 100 * t, color=COL[m], lw=1.6 if m == 'SNC' else 0.9, label=LAB.get(m, m),
                    zorder=3 if m == 'SNC' else 2)
        ax.axvline(5, color='k', lw=0.5, ls=':')
        ax.set_xscale('symlog', linthresh=1)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 1, 5, 20, 100], ['0', '1', '5', '20', '100'])
        ax.set_title(ttl, fontsize=7.5)
        ax.set_xlabel('FPR (%)')
    axs[0].set_ylabel('TPR (%)')
    axs[0].legend(frameon=False, ncol=5, loc='lower center', bbox_to_anchor=(1.05, 1.13), handlelength=1.2,
                  columnspacing=0.7)
    save(fig, 'fig_roc')


def tab_p1():
    t = pd.read_csv(TAB / 'c_p1_logo.csv').set_index('Generator')
    cols = ['D3', 'CLIP-LP', 'CLIP-Delta', 'DINOv2-LP', 'X-CLIP-LP', 'SNC', 'D3+SNC', 'CLIP+SNC']
    rows = []
    for g, r in t.iterrows():
        best = max(r[c] for c in cols)
        cells = [f'\\textbf{{{r[c]:.1f}}}' if abs(r[c] - best) < 1e-9 else f'{r[c]:.1f}' for c in cols]
        rows.append(' & '.join([g if g != 'Mean' else '\\midrule Mean'] + cells))
    body = ' \\\\\n'.join(rows).replace('\\\\\n\\midrule', '\\\\\n\\midrule\n')
    (HERE / 'tab_p1.tex').write_text(r"""\begin{table}[t]
\centering
\caption{P1, leave-one-generator-out AUC (\%) on GenBuster (web reals). Each row is a held-out generator.}
\label{tab:p1}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Held out & D3 & CLIP & CLIP-$\Delta$ & DINOv2 & X-CLIP & SNC & D3+ & CLIP+ \\
 & & & & & & & SNC & SNC \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")


def tab_replication():
    t = pd.read_csv(A2T / 'table1_genvideo.csv', index_col=0)
    rows = [' & '.join([g, f'{r["Paper AP"]:.2f}', f'{r["AP mean"]:.2f}$\\pm${r["AP std"]:.2f}', f'{r["Diff"]:+.2f}'])
            for g, r in t.iterrows()]
    rows[-1] = '\\midrule ' + rows[-1]
    body = ' \\\\\n'.join(rows).replace('\\\\\n\\midrule', '\\\\\n\\midrule\n')
    (HERE / 'tab_replication.tex').write_text(r"""\begin{table}[t]
\centering
\caption{Replication of D3 (X-CLIP-B/16, $L_2$) on GenVideo-Val: AP (\%) per generator, mean $\pm$ std over three seeds.}
\label{tab:repl}
\scriptsize
\begin{tabular}{@{}lrrr@{}}
\toprule
Generator & Reported~\cite{zheng2025d3} & Ours & $\Delta$ \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")


def tab_features():
    s = pd.read_csv(A3T / 'single_features.csv').set_index('Feature')
    c = pd.read_csv(A3T / 'p2_coefficients.csv').set_index('feature')
    nm = {'fp_stab': ('A', r'pattern stability $S_{FP}$'), 'fp_peak': ('A', 'spectral peak ratio'),
          'fp_flat': ('A', 'spectral flatness'), 'tn_ratio': ('B', r'temporal-noise ratio $T_N$'),
          'res_std': ('B', 'residual std'), 'ni_slope': ('B', 'noise--intensity slope'),
          'ni_var': ('B', r'noise--intensity var.\ $S_{NI}$'), 'pix_motion': ('M', 'pixel motion')}
    rows = []
    for f, (g, lab) in nm.items():
        a1, a2 = s.loc[f, 'GenBuster test'], s.loc[f, 'Camera test (P2)']
        rows.append(' & '.join([g, lab, f'{max(a1, 100 - a1):.1f}', f'{max(a2, 100 - a2):.1f}',
                                '$-$' if a2 < 50 else '$+$', f'${c.loc[f, "D3-N"]:+.2f}$', f'${c.loc[f, "D3-N+cam"]:+.2f}$']))
    body = ' \\\\\n'.join(rows)
    (HERE / 'tab_features.tex').write_text(r"""\begin{table}[t]
\centering
\caption{Single SNC statistics: AUC (\%) as a stand-alone score on the GenBuster test split and on P2 (direction-free, i.e.\ $\max(\mathrm{AUC},100-\mathrm{AUC})$), the sign of the association with \emph{fake} on P2, and the standardised coefficients of the D3+SNC model (web / +cam training).}
\label{tab:feat}
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}llrrcrr@{}}
\toprule
 & Statistic & AUC web & AUC P2 & sign & $w$ web & $w$ +cam \\
\midrule
""" + body + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == '__main__':
    fig_calibration()
    fig_groups()
    fig_roc()
    for f in (tab_main, tab_p3, tab_strata, tab_p1, tab_replication, tab_features):
        try:
            f()
        except FileNotFoundError as e:
            print('skip', f.__name__, e)
    print('done')
