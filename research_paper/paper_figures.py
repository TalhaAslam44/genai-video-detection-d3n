"""Result figures for the IEEE paper (vector PDF + 400-DPI PNG, sized for IEEE column / page width).

All numbers come from the Assignment 2 and Assignment 3 pipelines:
  * Assignment 2 reproduction table   ../results/tables/table1_genvideo.csv
  * Assignment 3 protocols P1-P3       recomputed here with a3/experiments.py (fixed seeds, same output)
Run:  ../.venv/bin/python research_paper/paper_figures.py      (from genai_a2_d3/, thesis venv)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'a3'))
import experiments as ex  # noqa: E402  (fixed seeds: identical results to the A3 report)

OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
COL = ex.COL
W1, W2 = 3.45, 7.0                       # IEEE column / page width in inches
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'legend.fontsize': 7,
                     'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7})


def save(fig, name):
    """Every figure is written twice: vector PDF (used by LaTeX) and a 400-DPI PNG (rubric requirement)."""
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', dpi=400, bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------- base model replication (Assignment 2)
def fig_replication():
    t = pd.read_csv(ROOT / 'results' / 'tables' / 'table1_genvideo.csv', index_col=0).drop('mAP')
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    x = np.arange(len(t))
    ax.bar(x - 0.2, t['Paper AP'], 0.4, color='#BBBBBB', label='D3 paper [3]')
    ax.bar(x + 0.2, t['AP mean'], 0.4, yerr=t['AP std'], color=COL['D3'], label='Our replication (3 seeds)')
    ax.set_xticks(x, t.index, rotation=40, ha='right')
    ax.set_ylim(88, 100.5)
    ax.set_ylabel('AP (%)')
    ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.2))
    save(fig, 'fig_replication')


# ---------------------------------------------------------------- Assignment 3 results
def main():
    fig_replication()
    dfs = {c: ex.load(c) for c in ['crf23', 'crf28', 'crf35']}
    df = dfs['crf23']
    t1, _ = ex.p1(df)
    t2, tt, fp, coef, scores, y, test, (tw, tc) = ex.p2(df)
    rob, shared = ex.p3(dfs, tw, tc, test.index)
    abl, _ = ex.ablation(df)

    # unseen generators (P1)
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    t = t1.set_index('Generator')
    gens = [g for g in t.index if g != 'Mean'] + ['Mean']
    x = np.arange(len(gens))
    for i, k in enumerate(['D3', 'Noise-LR', 'D3-N']):
        ax.bar(x + (i - 1) * 0.27, t.loc[gens, k], 0.27, color=COL[k], label=k)
    ax.axhline(50, color='k', lw=0.5, ls=':')
    short = {'CogVideoX': 'CogVid.', 'EasyAnimate': 'EasyAni.', 'HunyuanVideo': 'Hunyuan', 'LTX-Video': 'LTX',
             'Mean': 'Mean'}
    ax.set_xticks(x, [short[g] for g in gens])
    ax.set_ylim(40, 100)
    ax.set_ylabel('AUC (%)')
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.18))
    save(fig, 'fig_logo')

    # ROC on unseen camera-original phones (P2)
    fig, ax = plt.subplots(figsize=(W1 * 0.62, 2.0))
    for k, (s, thr) in scores.items():
        f, tp, _ = roc_curve(y, s)
        ax.plot(100 * f, 100 * tp, color=COL[k], lw=1.1, label=f'{k} ({ex.auc(y, s):.1f})')
    ax.plot([0, 100], [0, 100], 'k:', lw=0.5)
    ax.set_xlabel('FPR (%)')
    ax.set_ylabel('TPR (%)')
    ax.legend(frameon=False, loc='lower right', fontsize=6, handlelength=1.2)
    save(fig, 'fig_roc')

    # confusion matrices at the pre-fixed 5 % FPR threshold
    fig, axs = plt.subplots(1, 4, figsize=(W2, 1.55))
    for ax, (k, (s, thr)) in zip(axs, scores.items()):
        p = (s > thr).astype(int)
        cm = np.array([[((y == a) & (p == b)).sum() for b in (0, 1)] for a in (0, 1)])
        r = cm / cm.sum(1, keepdims=True)
        ax.imshow(r, cmap='Blues', vmin=0, vmax=1)
        for a in (0, 1):
            for b in (0, 1):
                ax.text(b, a, f'{cm[a, b]}\n({100 * r[a, b]:.1f}%)', ha='center', va='center', fontsize=7,
                        color='white' if r[a, b] > 0.5 else 'black')
        ax.set_xticks([0, 1], ['real', 'fake'])
        ax.set_yticks([0, 1], ['real', 'fake'] if ax is axs[0] else ['', ''])
        ax.set_title(k, fontsize=8)
        ax.set_xlabel('predicted')
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].set_ylabel('true')
    save(fig, 'fig_confusion')

    # false-positive rate per capture group
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    g = fp.set_index('Group')
    yy = np.arange(len(g))[::-1]
    for i, k in enumerate(scores):
        ax.barh(yy + (1.5 - i) * 0.2, g[k], 0.2, color=COL[k], label=k)
    ax.set_yticks(yy, [f'{a} ({n})' for a, n in zip(g.index, g.n)])
    ax.axvline(5, color='k', lw=0.5, ls=':')
    ax.set_xlabel('false-positive rate (%)  [dotted: 5 % target]')
    ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.4, 1.1), fontsize=6.5)
    save(fig, 'fig_fpr_groups')

    # robustness: re-encoding strength and sharing platforms (P3)
    fig, axs = plt.subplots(1, 2, figsize=(W1, 2.0), gridspec_kw={'wspace': 0.45})
    lv = [23, 28, 35]
    for k in scores:
        axs[0].plot(lv, rob[f'AUC {k}'], 'o-', color=COL[k], label=k, ms=2.5, lw=1)
    axs[0].set_xticks(lv)
    axs[0].set_ylim(40, 95)
    axs[0].set_xlabel('H.264 CRF (re-encoding)')
    axs[0].set_ylabel('AUC (%)')
    sh = shared.set_index('Real set')
    x = np.arange(len(sh))
    for i, k in enumerate(scores):
        axs[1].bar(x + (i - 1.5) * 0.2, sh[k], 0.2, color=COL[k])
    axs[1].set_xticks(x, ['native', 'WhatsApp', 'YouTube'], rotation=25)
    axs[1].set_ylabel('FPR on VISION (%)')
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, ncol=4, loc='upper center',
               bbox_to_anchor=(0.5, 1.04), fontsize=6.5)
    save(fig, 'fig_robustness')

    # nested-model robustness (ablation)
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    a = abl.set_index('Features')
    yy = np.arange(len(a))[::-1]
    ax.barh(yy + 0.2, a['P1 mean AUC (LOGO)'], 0.4, color='#8DA0CB', label='unseen generators (P1)')
    ax.barh(yy - 0.2, a['P2 AUC (+cam)'], 0.4, color=COL['D3-N+cam'], label='unseen phones (P2, +cam)')
    ax.set_yticks(yy, a.index)
    ax.axvline(50, color='k', lw=0.5, ls=':')
    ax.set_xlim(40, 92)
    ax.set_xlabel('AUC (%)')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.35, 1.16), ncol=2)
    save(fig, 'fig_ablation')

    # feature behaviour by source
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.6))
    src = {'web real': df.subset == 'gb_real', 'camera real': df.subset.isin(['vision', 'floreview']),
           'generated': df.label == 1}
    cs = ['#55A868', '#4C72B0', '#C44E52']
    for ax, f, lab in [(axs[0], 'fp_stab', r'fixed-pattern stability $S_{FP}$'),
                       (axs[1], 'tn_ratio', r'temporal-noise ratio $T_N$')]:
        lo, hi = np.nanpercentile(df[f], [1, 99])
        for (n, m), c in zip(src.items(), cs):
            ax.hist(df.loc[m, f].clip(lo, hi), bins=40, range=(lo, hi), density=True, alpha=0.55, color=c,
                    label=n)
        ax.set_xlabel(lab)
        ax.set_yticks([])
    axs[0].set_ylabel('density')
    axs[1].legend(frameon=False, fontsize=6)
    save(fig, 'fig_features')
    print('figures written to', OUT)


if __name__ == '__main__':
    main()
