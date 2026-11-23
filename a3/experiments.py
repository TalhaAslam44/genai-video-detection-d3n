"""Assignment 3, step 5: protocols P1-P3, statistical tests, tables and figures.

Scores everywhere are "fake-likeness" (higher = more likely generated); D3 enters as -score2_l2 because a
high D3 score means real. AUC = P(fake scores above real), the proposal's definition.

Methods
  D3          reproduced D3 (XCLIP-B/16, official settings, no training)
  Noise-LR    logistic regression on the noise features only
  D3-N        logistic regression on D3 (2nd- and 1st-order L2 scores) + noise features   (proposed)
  D3-N+cam    D3-N with camera-original reals (VISION, half of the devices) added to training (proposed)

Protocols
  P1  GenBuster leave-one-generator-out (train: real-train + 3 generators, test: real-test + held-out one)
  P2  camera-original: models trained on GenBuster-train (and VISION train devices for D3-N+cam), tested on
      VISION test devices + FloreView (unseen phones) vs GenBuster test fakes; threshold fixed at 5 % FPR on
      out-of-fold training reals
  P3  robustness: P2 test clips re-encoded at CRF 28/35; VISION WhatsApp/YouTube copies as extra reals
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RES, TAB, FIG = ROOT / 'results', ROOT / 'results' / 'tables', ROOT / 'report' / 'figures'
for d in (TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)
CLIPS = Path.home() / 'd3_work' / 'a3_clips'
GENS = ['cogvideox', 'easyanimate', 'hunyuanvideo', 'ltxvideo']
GEN_NAMES = {'cogvideox': 'CogVideoX', 'easyanimate': 'EasyAnimate', 'hunyuanvideo': 'HunyuanVideo',
             'ltxvideo': 'LTX-Video'}
NOISE = ['fp_stab', 'fp_peak', 'fp_flat', 'tn_ratio', 'res_std', 'ni_slope', 'ni_var', 'pix_motion']
LOGF = ['fp_peak', 'res_std', 'pix_motion']
D3F = ['d3', 'd3_first']
COL = {'D3': '#4C72B0', 'Noise-LR': '#999999', 'D3-N': '#DD8452', 'D3-N+cam': '#C44E52'}
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False,
                     'axes.spines.right': False, 'svg.fonttype': 'none'})
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ data
def load(cond):
    man = pd.read_csv(CLIPS / 'manifest.csv')
    nz = pd.read_csv(RES / f'noise_{cond}.csv')
    d3 = pd.read_csv(RES / f'd3_{cond}.csv').rename(columns={'video': 'stem'})
    d3 = d3[['subset', 'stem', 'score2_l2', 'score1_l2']]
    df = man.merge(nz, on=['subset', 'stem']).merge(d3, on=['subset', 'stem'], how='left')
    df['d3'] = -np.log(df.score2_l2)                       # fake-likeness
    df['d3_first'] = -np.log(df.score1_l2)
    for c in LOGF:
        df[c] = np.log(df[c] + 1e-6)
    df = df[(df.n_frames >= 32) & df.d3.notna()].copy()
    df['vision_split'] = ''
    v = df.subset.str.startswith('vision')
    df.loc[v, 'vision_split'] = ['train' if int(hashlib.md5(f'dev:{g}'.encode()).hexdigest(), 16) % 2 == 0
                                 else 'test' for g in df.loc[v, 'group']]
    return df


def model():
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000))


def auc(y, s):
    return 100 * roc_auc_score(y, s)


def boot_ci(y, s, n=1000):
    y, s = np.asarray(y), np.asarray(s)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    v = [roc_auc_score(np.r_[np.ones(len(i1)), np.zeros(len(i0))],
                       np.r_[s[RNG.choice(i1, len(i1))], s[RNG.choice(i0, len(i0))]]) for _ in range(n)]
    return 100 * np.percentile(v, 2.5), 100 * np.percentile(v, 97.5)


def delong(y, s1, s2):
    """Two-sided DeLong test for two correlated AUCs (Sun & Xu 2014 fast version). Returns (dAUC, z, p)."""
    y = np.asarray(y)
    x, z = np.vstack([s1, s2])[:, y == 1], np.vstack([s1, s2])[:, y == 0]
    m, n = x.shape[1], z.shape[1]

    def midrank(a):
        return stats.rankdata(a)
    tx = np.array([midrank(r) for r in x])
    tz = np.array([midrank(r) for r in z])
    tall = np.array([midrank(r) for r in np.hstack([x, z])])
    aucs = (tall[:, :m].sum(1) / m - (m + 1) / 2) / n
    v01 = (tall[:, :m] - tx) / n
    v10 = 1 - (tall[:, m:] - tz) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    d = aucs[1] - aucs[0]
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    zz = d / se if se > 0 else 0.0
    return 100 * d, zz, 2 * stats.norm.sf(abs(zz))


def mcnemar(c1, c2):
    """Exact McNemar test on paired correct/incorrect decisions."""
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    return b, c, (stats.binomtest(b, b + c).pvalue if b + c else 1.0)


def fit_scores(train, tests, feats):
    """Fit LR on train, return test scores and the threshold at 5 % FPR on out-of-fold training reals."""
    m = model()
    oof = cross_val_predict(model(), train[feats], train.label, cv=StratifiedKFold(5, shuffle=True,
                            random_state=0), method='decision_function')
    thr = np.percentile(oof[train.label.values == 0], 95)
    m.fit(train[feats], train.label)
    return [m.decision_function(t[feats]) for t in tests], thr, m


def d3_threshold(train):
    return np.percentile(train.loc[train.label == 0, 'd3'], 95)


# ------------------------------------------------------------------ P1: GenBuster LOGO
def p1(df):
    gb = df[df.subset.str.startswith('gb_')]
    rows, rocs = [], {}
    for g in GENS:
        tr = gb[(gb.split == 'train') & (gb.subset != f'gb_{g}')]
        te = gb[(gb.split == 'test') & gb.subset.isin(['gb_real', f'gb_{g}'])]
        (s_n,), _, _ = fit_scores(tr, [te], NOISE)
        (s_dn,), _, _ = fit_scores(tr, [te], NOISE + D3F)
        y = te.label.values
        r = {'Generator': GEN_NAMES[g], 'n_test': f'{(y == 0).sum()}/{(y == 1).sum()}',
             'D3': auc(y, te.d3), 'Noise-LR': auc(y, s_n), 'D3-N': auc(y, s_dn)}
        r['dAUC'], _, r['p_DeLong'] = delong(y, te.d3.values, s_dn)
        rows.append(r)
        rocs[g] = (y, te.d3.values, s_dn)
    t = pd.DataFrame(rows)
    mean = {'Generator': 'Mean', 'n_test': ''}
    mean.update({c: t[c].mean() for c in ['D3', 'Noise-LR', 'D3-N', 'dAUC']})
    mean['p_DeLong'] = np.nan
    t = pd.concat([t, pd.DataFrame([mean])], ignore_index=True)
    t.to_csv(TAB / 'p1_logo.csv', index=False)
    return t, rocs


def h1(gborig, gbm):
    """D3 on GenBuster: original files (official protocol, AP with real = positive) and matched clips."""
    rows = []
    for g in GENS:
        r = {'Generator': GEN_NAMES[g]}
        for name, d in [('orig', gborig), ('matched', gbm)]:
            sub = d[d.subset.isin(['gb_real', f'gb_{g}'])]
            y = (sub.subset != 'gb_real').astype(int).values
            r[f'AP {name}'] = 100 * average_precision_score(1 - y, sub.score2_l2)
            r[f'AUC {name}'] = auc(y, -sub.score2_l2)
        rows.append(r)
    t = pd.DataFrame(rows)
    t = pd.concat([t, pd.DataFrame([{'Generator': 'Mean', **t.drop(columns='Generator').mean()}])],
                  ignore_index=True)
    t.to_csv(TAB / 'h1_genbuster_d3.csv', index=False)
    return t


# ------------------------------------------------------------------ P2: camera-original
def p2_sets(df):
    gb = df[df.subset.str.startswith('gb_')]
    train_web = gb[gb.split == 'train']
    vis_tr = df[(df.subset == 'vision') & (df.vision_split == 'train')]
    train_cam = pd.concat([train_web, vis_tr])
    fakes_te = gb[(gb.split == 'test') & (gb.label == 1)]
    reals_te = df[((df.subset == 'vision') & (df.vision_split == 'test')) | (df.subset == 'floreview')]
    return train_web, train_cam, pd.concat([reals_te, fakes_te])


def p2(df):
    train_web, train_cam, test = p2_sets(df)
    (s_n,), t_n, _ = fit_scores(train_web, [test], NOISE)
    (s_dn,), t_dn, m_dn = fit_scores(train_web, [test], NOISE + D3F)
    (s_dc,), t_dc, m_dc = fit_scores(train_cam, [test], NOISE + D3F)
    scores = {'D3': (test.d3.values, d3_threshold(train_web)), 'Noise-LR': (s_n, t_n),
              'D3-N': (s_dn, t_dn), 'D3-N+cam': (s_dc, t_dc)}
    y = test.label.values
    rows, groups = [], {}
    masks = {'VISION (test devices)': test.subset == 'vision', 'FloreView': test.subset == 'floreview'}
    for name, (s, thr) in scores.items():
        pred = (s > thr).astype(int)
        r = {'Method': name, 'AUC': auc(y, s)}
        r['CI'] = '%.1f-%.1f' % boot_ci(y, s)
        for mn, mk in masks.items():
            sel = mk.values | (y == 1)
            r[f'AUC {mn}'] = auc(y[sel], s[sel])
        r['TPR'] = 100 * pred[y == 1].mean()
        r['FPR'] = 100 * pred[y == 0].mean()
        r['BAcc'] = (r['TPR'] + 100 - r['FPR']) / 2
        rows.append(r)
        groups[name] = pred
    t = pd.DataFrame(rows)
    tests = []
    for a, b in [('D3', 'D3-N'), ('D3', 'D3-N+cam'), ('D3-N', 'D3-N+cam')]:
        d, z, p = delong(y, scores[a][0], scores[b][0])
        cor_a, cor_b = groups[a] == y, groups[b] == y
        nb, nc, pm = mcnemar(cor_a, cor_b)
        tests.append({'Comparison': f'{b} vs {a}', 'dAUC': d, 'z': z, 'p_DeLong': p,
                      'only A correct': nb, 'only B correct': nc, 'p_McNemar': pm})
    tt = pd.DataFrame(tests)
    # FPR by scene / codec (reals only), plus the web reals of GenBuster test
    test = test.assign(**{f'pred_{k}': v for k, v in groups.items()})
    cats = []
    for mn, sel in [('VISION still', (test.subset == 'vision') & (test.scene == 'still')),
                    ('VISION move', (test.subset == 'vision') & (test.scene == 'move')),
                    ('VISION panrot', (test.subset == 'vision') & (test.scene == 'panrot')),
                    ('FloreView H.264', (test.subset == 'floreview') & test.scene.str.contains('h264')),
                    ('FloreView HEVC', (test.subset == 'floreview') & test.scene.str.contains('h265')),
                    ('FloreView Flat', (test.subset == 'floreview') & test.scene.str.startswith('Flat')),
                    ('FloreView Nat', (test.subset == 'floreview') & test.scene.str.startswith('Nat'))]:
        cats.append({'Group': mn, 'n': int(sel.sum()),
                     **{k: 100 * test.loc[sel, f'pred_{k}'].mean() for k in groups}})
    fp = pd.DataFrame(cats)
    t.to_csv(TAB / 'p2_camera.csv', index=False)
    tt.to_csv(TAB / 'p2_tests.csv', index=False)
    fp.to_csv(TAB / 'p2_fpr_groups.csv', index=False)
    coef = pd.DataFrame({'feature': NOISE + D3F,
                         'D3-N': m_dn[-1].coef_[0], 'D3-N+cam': m_dc[-1].coef_[0]})
    coef.to_csv(TAB / 'p2_coefficients.csv', index=False)
    return t, tt, fp, coef, scores, y, test, (train_web, train_cam)


# ------------------------------------------------------------------ P3: robustness
def p3(dfs, train_web, train_cam, p2_test_index):
    out, wa = [], []
    models = {}
    for name, feats, tr in [('Noise-LR', NOISE, train_web), ('D3-N', NOISE + D3F, train_web),
                            ('D3-N+cam', NOISE + D3F, train_cam)]:
        _, thr, m = fit_scores(tr, [tr.iloc[:2]], feats)
        models[name] = (m, feats, thr)
    thr_d3 = d3_threshold(train_web)
    base = {}
    for cond, d in dfs.items():
        _, _, test = p2_sets(d)
        if cond == 'crf23':
            test = test.loc[test.index.isin(p2_test_index)]
        y = test.label.values
        r = {'Condition': cond.upper().replace('CRF', 'CRF '), 'n': len(test)}
        sc = {'D3': (test.d3.values, thr_d3)}
        for k, (m, f, thr) in models.items():
            sc[k] = (m.decision_function(test[f]), thr)
        for k, (s, thr) in sc.items():
            r[f'AUC {k}'] = auc(y, s)
            r[f'FPR {k}'] = 100 * (s[y == 0] > thr).mean()
            r[f'TPR {k}'] = 100 * (s[y == 1] > thr).mean()
            det = pd.Series(s[y == 1] > thr, index=test.stem.values[y == 1])
            if cond == 'crf23':
                base[k] = det
            else:                                                     # attack success rate of re-encoding
                b = base[k].reindex(det.index)
                caught = b[b == True].index                           # noqa: E712
                r[f'ASR {k}'] = 100 * (~det.loc[caught]).mean() if len(caught) else np.nan
        out.append(r)
        if cond == 'crf23':
            for sub, nm in [('vision', 'VISION native'), ('vision_wa', 'VISION WhatsApp'),
                            ('vision_yt', 'VISION YouTube')]:
                rr = d[(d.subset == sub) & (d.vision_split == 'test')]
                row = {'Real set': nm, 'n': len(rr), 'D3': 100 * (rr.d3 > thr_d3).mean()}
                for k, (m, f, thr) in models.items():
                    row[k] = 100 * (m.decision_function(rr[f]) > thr).mean()
                wa.append(row)
    t, w = pd.DataFrame(out), pd.DataFrame(wa)
    t.to_csv(TAB / 'p3_robustness.csv', index=False)
    w.to_csv(TAB / 'p3_shared_fpr.csv', index=False)
    return t, w


# ------------------------------------------------------------------ ablation: which evidence carries the gain
GROUPS = {'A': ['fp_stab', 'fp_peak', 'fp_flat'], 'B': ['tn_ratio', 'res_std', 'ni_slope', 'ni_var'],
          'M': ['pix_motion'], 'D': D3F}
VARIANTS = [('D3 score (no training)', None), ('D3 features in LR (D)', 'D'), ('Motion only (M)', 'M'),
            ('Fixed pattern (A)', 'A'), ('Noise-intensity / temporal (B)', 'B'), ('Noise, no motion (A+B)', 'AB'),
            ('Noise-LR (A+B+M)', 'ABM'), ('D3-N without motion (A+B+D)', 'ABD'), ('D3-N (A+B+M+D)', 'ABMD')]


def feats_of(code):
    return [f for c in code for f in GROUPS[c]]


def ablation(df):
    gb = df[df.subset.str.startswith('gb_')]
    train_web, train_cam, test = p2_sets(df)
    y2 = test.label.values
    rows = []
    for name, code in VARIANTS:
        r = {'Features': name}
        logo = []
        for g in GENS:
            tr = gb[(gb.split == 'train') & (gb.subset != f'gb_{g}')]
            te = gb[(gb.split == 'test') & gb.subset.isin(['gb_real', f'gb_{g}'])]
            s = te.d3.values if code is None else fit_scores(tr, [te], feats_of(code))[0][0]
            logo.append(auc(te.label.values, s))
        r['P1 mean AUC (LOGO)'] = np.mean(logo)
        if code is None:
            r['P2 AUC (web-trained)'] = r['P2 AUC (+cam)'] = auc(y2, test.d3.values)
        else:
            r['P2 AUC (web-trained)'] = auc(y2, fit_scores(train_web, [test], feats_of(code))[0][0])
            r['P2 AUC (+cam)'] = auc(y2, fit_scores(train_cam, [test], feats_of(code))[0][0])
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / 'ablation.csv', index=False)
    # single features: AUC of the raw value (fake = positive); < 50 means the feature is lower for fakes
    single = []
    gbt = gb[gb.split == 'test']
    for f in NOISE + D3F:
        single.append({'Feature': f, 'GenBuster test': auc(gbt.label, gbt[f].fillna(gbt[f].median())),
                       'Camera test (P2)': auc(y2, test[f].fillna(test[f].median()))})
    sg = pd.DataFrame(single)
    sg.to_csv(TAB / 'single_features.csv', index=False)
    return t, sg


def motion_strata(df):
    """AUC inside motion quartiles (pix_motion quartiles of each test set): removes motion as a shortcut."""
    gb = df[df.subset.str.startswith('gb_')]
    sets = {'GenBuster test': (gb[gb.split == 'train'], gb[gb.split == 'test']),
            'Camera test (P2)': (p2_sets(df)[0], p2_sets(df)[2])}
    rows = []
    for sname, (tr, te) in sets.items():
        sc = {'D3': te.d3.values, 'Motion only (M)': fit_scores(tr, [te], feats_of('M'))[0][0],
              'Noise, no motion (A+B)': fit_scores(tr, [te], feats_of('AB'))[0][0],
              'D3-N': fit_scores(tr, [te], feats_of('ABMD'))[0][0]}
        q = pd.qcut(te.pix_motion, 4, labels=['Q1 (least motion)', 'Q2', 'Q3', 'Q4 (most motion)'])
        for qq in q.cat.categories:
            m = (q == qq).values
            y = te.label.values[m]
            r = {'Test set': sname, 'Motion quartile': qq, 'n real/fake': f'{(y == 0).sum()}/{(y == 1).sum()}'}
            for k, v in sc.items():
                r[k] = auc(y, v[m]) if 0 < y.sum() < len(y) else np.nan
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / 'motion_strata.csv', index=False)
    return t


# ------------------------------------------------------------------ figures
def save(fig, name):
    fig.savefig(FIG / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def figures(t1, h, rocs, scores, y, fp, coef, rob, shared, df):
    # F1: per-generator AUC on GenBuster
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    gens = [GEN_NAMES[g] for g in GENS]
    hh = h.set_index('Generator')
    tt = t1.set_index('Generator')
    bars = [('D3 (original files)', hh.loc[gens, 'AUC orig'], '#8DA0CB'),
            ('D3 (matched clips)', tt.loc[gens, 'D3'], COL['D3']),
            ('Noise-LR (LOGO)', tt.loc[gens, 'Noise-LR'], COL['Noise-LR']),
            ('D3-N (LOGO)', tt.loc[gens, 'D3-N'], COL['D3-N'])]
    x = np.arange(len(gens))
    for i, (lab, v, c) in enumerate(bars):
        ax.bar(x + (i - 1.5) * 0.2, v, 0.2, label=lab, color=c)
    ax.set_xticks(x, gens)
    ax.set_ylabel('AUC (%)')
    ax.set_ylim(40, 100)
    ax.axhline(50, color='k', lw=0.5, ls=':')
    ax.legend(ncol=4, fontsize=7, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.18))
    save(fig, 'a3_fig_genbuster')
    # F2: ROC on camera-original test (P2)
    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    for k, (s, thr) in scores.items():
        f, tp, _ = roc_curve(y, s)
        ax.plot(100 * f, 100 * tp, color=COL[k], lw=1.2, label=f'{k} ({auc(y, s):.1f})')
    ax.plot([0, 100], [0, 100], 'k:', lw=0.5)
    ax.set_xlabel('FPR on camera-original reals (%)')
    ax.set_ylabel('TPR on fakes (%)')
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    save(fig, 'a3_fig_roc_camera')
    # F3: confusion matrices at the fixed threshold
    fig, axs = plt.subplots(1, 4, figsize=(6.4, 1.75))
    for ax, (k, (s, thr)) in zip(axs, scores.items()):
        p = (s > thr).astype(int)
        cm = np.array([[((y == a) & (p == b)).sum() for b in (0, 1)] for a in (0, 1)])
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap='Blues', vmin=0, vmax=1)
        for a in (0, 1):
            for b in (0, 1):
                ax.text(b, a, f'{cm[a, b]}\n{100 * cm[a, b] / cm[a].sum():.0f}%', ha='center', va='center',
                        fontsize=7, color='white' if cm[a, b] / cm[a].sum() > 0.5 else 'black')
        ax.set_xticks([0, 1], ['real', 'fake'])
        ax.set_yticks([0, 1], ['real', 'fake'] if ax is axs[0] else ['', ''])
        ax.set_title(k, fontsize=8)
        ax.set_xlabel('predicted')
    axs[0].set_ylabel('true')
    save(fig, 'a3_fig_confusion')
    # F4: FPR by group
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    g = fp.set_index('Group')
    x = np.arange(len(g))
    for i, k in enumerate(scores):
        ax.bar(x + (i - 1.5) * 0.2, g[k], 0.2, color=COL[k], label=k)
    ax.set_xticks(x, [f'{a.replace("FloreView ", "FloreView\n").replace("VISION ", "VISION\n")}\n(n={n})' for a, n in zip(g.index, g.n)], fontsize=7)
    ax.set_ylabel('false-positive rate (%)')
    ax.axhline(5, color='k', lw=0.5, ls=':')
    ax.legend(ncol=4, fontsize=7, frameon=False)
    save(fig, 'a3_fig_fpr_groups')
    # F5: robustness
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.2))
    lv = [23, 28, 35]
    for k in scores:
        axs[0].plot(lv, rob[f'AUC {k}'], 'o-', color=COL[k], label=k, ms=3)
    axs[0].set_ylim(40, 95)
    axs[0].set_xticks(lv)
    axs[0].set_xlabel('H.264 CRF of re-encoding')
    axs[0].set_ylabel('AUC (%)')
    axs[0].legend(fontsize=7, frameon=False, loc='center right')
    sh = shared.set_index('Real set')
    x = np.arange(len(sh))
    for i, k in enumerate(scores):
        axs[1].bar(x + (i - 1.5) * 0.2, sh[k], 0.2, color=COL[k])
    axs[1].set_xticks(x, [s.replace('VISION ', '') for s in sh.index])
    axs[1].set_ylabel('FPR on VISION test devices (%)')
    save(fig, 'a3_fig_robustness')
    # F6: two noise features by source + LR coefficients
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.0), gridspec_kw={'width_ratios': [1, 1, 1.2]})
    src = {'web real (GenBuster)': df.subset == 'gb_real', 'camera real (VISION+FloreView)':
           df.subset.isin(['vision', 'floreview']), 'generated (GenBuster)': df.label == 1}
    cs = ['#55A868', '#4C72B0', '#C44E52']
    for ax, f, lab in [(axs[0], 'fp_stab', 'fixed-pattern stability $S_{FP}$'),
                       (axs[1], 'tn_ratio', 'temporal-noise ratio')]:
        lo, hi = np.nanpercentile(df[f], [1, 99])
        for (n, m), c in zip(src.items(), cs):
            ax.hist(df.loc[m, f].clip(lo, hi), bins=40, range=(lo, hi), density=True, alpha=0.55, color=c,
                    label=n)
        ax.set_xlabel(lab)
        ax.set_yticks([])
    axs[0].legend(fontsize=6, frameon=False)
    cc = coef.set_index('feature')
    yy = np.arange(len(cc))
    axs[2].barh(yy + 0.2, cc['D3-N'], 0.4, color=COL['D3-N'], label='D3-N')
    axs[2].barh(yy - 0.2, cc['D3-N+cam'], 0.4, color=COL['D3-N+cam'], label='D3-N+cam')
    axs[2].set_yticks(yy, cc.index, fontsize=7)
    axs[2].axvline(0, color='k', lw=0.5)
    axs[2].set_xlabel('LR weight (standardised; + = fake)')
    axs[2].legend(fontsize=6, frameon=False)
    save(fig, 'a3_fig_features')


# ------------------------------------------------------------------ main
if __name__ == '__main__':
    dfs = {c: load(c) for c in ['crf23', 'crf28', 'crf35']}
    df = dfs['crf23']
    gborig = pd.read_csv(RES / 'd3_gborig.csv')
    gbm = df[df.subset.str.startswith('gb_')]
    h = h1(gborig, gbm)
    t1, rocs = p1(df)
    t2, tt, fp, coef, scores, y, test, (tw, tc) = p2(df)
    rob, shared = p3(dfs, tw, tc, test.index)
    abl, single = ablation(df)
    strata = motion_strata(df)
    figures(t1, h, rocs, scores, y, fp, coef, rob, shared, df)
    summary = {
        'counts': df.groupby('subset').size().to_dict(),
        'counts_p2_test': {'vision': int((test.subset == 'vision').sum()),
                           'floreview': int((test.subset == 'floreview').sum()), 'fake': int(test.label.sum())},
        'counts_train': {'web': len(tw), 'cam': len(tc)},
        'feature_corr_with_label': {f: float(stats.spearmanr(df[f], df.label, nan_policy='omit')[0])
                                    for f in NOISE + D3F},
    }
    (TAB / 'summary.json').write_text(json.dumps(summary, indent=1))
    pd.set_option('display.width', 200)
    for name, t in [('H1', h), ('P1', t1), ('P2', t2), ('P2 tests', tt), ('P2 FPR', fp), ('coef', coef),
                    ('P3', rob), ('P3 shared', shared), ('Ablation', abl), ('Single', single), ('Strata', strata)]:
        print(f'== {name}\n{t.round(2).to_string()}\n')
    print(json.dumps(summary, indent=1))
