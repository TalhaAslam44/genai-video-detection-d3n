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


if __name__ == '__main__':
    fig_calibration()
    fig_groups()
    for f in (tab_main, tab_p3, tab_strata):
        try:
            f()
        except FileNotFoundError as e:
            print('skip', f.__name__, e)
    print('done')
